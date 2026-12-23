//! Zero-Dependency Windows x64 `PE32+` (`IMAGE_FILE_MACHINE_AMD64`) Container, Import/Export
//! Directory Builder, ASLR `.reloc`, Win32/Winsock2 Errno Translation & Structural Validator
//! (`AotTarget::X86_64Windows`).
//!
//! Emits ready-to-run, `W^X`-compliant, ASLR-compatible `PE32+` standalone executables (`.exe`)
//! and C-ABI shared libraries (`.dll`) on any host OS without invoking `link.exe`, `lld-link`,
//! `clang`, or external crates.

use std::collections::BTreeMap;

use crate::aot::AotError;
use crate::bytecode::{FfiImport, FfiMetadata, FfiParamKind, FfiRetKind};

/// `IMAGE_DOS_SIGNATURE` (`"MZ"` little-endian).
pub(crate) const PE_DOS_MAGIC: u16 = 0x5A4D;
/// Offset of `"PE\0\0"` NT headers (`e_lfanew = 0x80`, preserving a standard 64-byte DOS stub).
pub(crate) const PE_LFANEW: u32 = 0x80;
/// `IMAGE_NT_SIGNATURE` (`"PE\0\0"`).
pub(crate) const PE_NT_SIGNATURE: u32 = 0x0000_4550;
/// `IMAGE_FILE_MACHINE_AMD64` (`0x8664`).
pub(crate) const IMAGE_FILE_MACHINE_AMD64: u16 = 0x8664;
/// `IMAGE_NT_OPTIONAL_HDR64_MAGIC` (`0x020B`, `PE32+`).
pub(crate) const PE32PLUS_MAGIC: u16 = 0x020B;

/// `IMAGE_FILE_EXECUTABLE_IMAGE | IMAGE_FILE_LARGE_ADDRESS_AWARE` (`0x0022`).
pub(crate) const IMAGE_FILE_CHAR_EXE: u16 = 0x0022;
/// `IMAGE_FILE_EXECUTABLE_IMAGE | IMAGE_FILE_LARGE_ADDRESS_AWARE | IMAGE_FILE_DLL` (`0x2022`).
pub(crate) const IMAGE_FILE_CHAR_DLL: u16 = 0x2022;
/// `IMAGE_FILE_DLL` bit (`0x2000`).
pub(crate) const IMAGE_FILE_DLL: u16 = 0x2000;

/// Default `ImageBase` for 64-bit Windows `.exe` (`0x0000_0001_4000_0000`).
pub(crate) const PE_EXE_IMAGE_BASE: u64 = 0x0000_0001_4000_0000;
/// Default `ImageBase` for 64-bit Windows `.dll` (`0x0000_0001_8000_0000`).
pub(crate) const PE_DLL_IMAGE_BASE: u64 = 0x0000_0001_8000_0000;

/// Virtual section alignment (`0x1000` = 4 KiB).
pub(crate) const PE_SECTION_ALIGNMENT: u32 = 0x1000;
/// Raw file section alignment (`0x0200` = 512 B).
pub(crate) const PE_FILE_ALIGNMENT: u32 = 0x0200;
/// `SizeOfHeaders` (`0x80 + 4 + 20 + 240 + 4 * 40 = 0x228`, aligned up to `0x0400`).
pub(crate) const PE_SIZE_OF_HEADERS: u32 = 0x0400;
/// Starting RVA of `.text` section (`0x1000`).
pub(crate) const PE_TEXT_RVA: u32 = 0x1000;

/// `IMAGE_SUBSYSTEM_WINDOWS_CUI` (`3`, console subsystem).
pub(crate) const IMAGE_SUBSYSTEM_WINDOWS_CUI: u16 = 3;
/// `HIGH_ENTROPY_VA (0x0020) | DYNAMIC_BASE (0x0040) | NX_COMPAT (0x0100)` (`0x0160`).
pub(crate) const IMAGE_DLLCHAR_ASLR_NX: u16 = 0x0160;

/// `.text` characteristics: `CNT_CODE | MEM_EXECUTE | MEM_READ` (`0x6000_0020`).
pub(crate) const IMAGE_SCN_TEXT: u32 = 0x6000_0020;
/// `.rdata` characteristics: `CNT_INITIALIZED_DATA | MEM_READ` (`0x4000_0040`).
pub(crate) const IMAGE_SCN_RDATA: u32 = 0x4000_0040;
/// `.data` characteristics: `CNT_INITIALIZED_DATA | MEM_READ | MEM_WRITE` (`0xC000_0040`).
pub(crate) const IMAGE_SCN_DATA: u32 = 0xC000_0040;
/// `.reloc` characteristics: `CNT_INITIALIZED_DATA | MEM_READ | MEM_DISCARDABLE` (`0x4200_0040`).
pub(crate) const IMAGE_SCN_RELOC: u32 = 0x4200_0040;

pub(crate) const IMAGE_SCN_MEM_EXECUTE: u32 = 0x2000_0000;
pub(crate) const IMAGE_SCN_MEM_READ: u32 = 0x4000_0000;
pub(crate) const IMAGE_SCN_MEM_WRITE: u32 = 0x8000_0000;

// =========================================================================
// Win32 / Winsock2 Runtime Constants
// =========================================================================

pub(crate) const WIN_MEM_COMMIT_RESERVE: u32 = 0x0000_3000;
pub(crate) const WIN_MEM_RELEASE: u32 = 0x0000_8000;
pub(crate) const WIN_PAGE_NOACCESS: u32 = 0x01;
pub(crate) const WIN_PAGE_READWRITE: u32 = 0x04;

pub(crate) const WIN_STD_INPUT_HANDLE: i32 = -10;
pub(crate) const WIN_STD_OUTPUT_HANDLE: i32 = -11;
pub(crate) const WIN_STD_ERROR_HANDLE: i32 = -12;

pub(crate) const WIN_CP_UTF8: u32 = 65001;
pub(crate) const WIN_MB_ERR_INVALID_CHARS: u32 = 0x0000_0008;

pub(crate) const WIN_GENERIC_READ: u32 = 0x8000_0000;
pub(crate) const WIN_GENERIC_WRITE: u32 = 0x4000_0000;
pub(crate) const WIN_FILE_APPEND_DATA: u32 = 0x0000_0004;
pub(crate) const WIN_FILE_READ_ATTRIBUTES: u32 = 0x0000_0080;
pub(crate) const WIN_SYNCHRONIZE: u32 = 0x0010_0000;
pub(crate) const WIN_FILE_SHARE_ALL: u32 = 0x0000_0007;
pub(crate) const WIN_FILE_ATTRIBUTE_DIRECTORY: u32 = 0x0000_0010;
pub(crate) const WIN_FILE_ATTRIBUTE_NORMAL: u32 = 0x0000_0080;
pub(crate) const WIN_FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0000_0400;
pub(crate) const WIN_FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;

/// `100-ns` ticks between Windows FILETIME epoch (`1601-01-01`) and Unix epoch (`1970-01-01`).
pub(crate) const WIN_FILETIME_UNIX_EPOCH_TICKS: u64 = 116_444_736_000_000_000;

pub(crate) const WIN_AF_INET: u16 = 2;
pub(crate) const WIN_AF_INET6: u16 = 23;
pub(crate) const WIN_SOL_SOCKET: u32 = 0xFFFF;
pub(crate) const WIN_SO_REUSEADDR: u32 = 0x0004;
pub(crate) const WIN_SO_EXCLUSIVEADDRUSE: u32 = !WIN_SO_REUSEADDR; // -5i32 (0xFFFF_FFFB)
pub(crate) const WIN_SO_RCVTIMEO: u32 = 0x1006;
pub(crate) const WIN_IPPROTO_TCP: u32 = 6;
pub(crate) const WIN_TCP_NODELAY: u32 = 0x0001;
pub(crate) const WIN_FIONBIO: u32 = 0x8004_667E;

pub(crate) const WIN_POLLRDNORM: u16 = 0x0100;
pub(crate) const WIN_POLLRDBAND: u16 = 0x0200;
pub(crate) const WIN_POLLWRNORM: u16 = 0x0010;
pub(crate) const WIN_POLLERR: u16 = 0x0001;
pub(crate) const WIN_POLLHUP: u16 = 0x0002;
pub(crate) const WIN_POLLNVAL: u16 = 0x0004;

/// Windows VFD table entry size (`32` bytes per slot, `1024 * 32 = 32768` bytes total):
/// - `[+0..+8]`  `os_handle: u64` (`HANDLE` / `SOCKET` / `epoll_table_ptr`)
/// - `[+8..+12]` `tag_flags: u32`
/// - `[+12..+16]` `bound_af_port: u32` (`(af << 16) | port_be`)
/// - `[+16..+24]` `aux64_a: u64` (atomic `eventfd` counter OR `ReusePortGroup` pointer for `SOCKET`)
/// - `[+24..+32]` `aux64_b: u64` (low `u32` `[+24]` spinlock for `eventfd`; high `u32` `[+28]` per-slot `WSAPoll` `poll_lock`)
pub(crate) const WIN_VFD_SLOT_BYTES: i32 = 32;
pub(crate) const WIN_WPATH_SCRATCH_OFF: i32 = 8192;
pub(crate) const WIN_VFD_TABLE_OFF: i32 = 16384;
/// Offset from `vfd_base` to the 64-entry `ReusePortGroup` table (`1024 * 32 = 32768`).
pub(crate) const WIN_REUSEPORT_GROUPS_OFF: i32 = 32768;
pub(crate) const WIN_REUSEPORT_MAX_GROUPS: u32 = 64;
pub(crate) const WIN_REUSEPORT_GROUP_BYTES: i32 = 64;
pub(crate) const WIN_META_BYTES_BASE: u32 = 4096;
pub(crate) const WIN_META_BYTES_PATH: u32 = 16384;
pub(crate) const WIN_META_BYTES_VFD: u32 = 53248; // 16384 + 1024 * 32 + 64 * 64 (4 KiB aligned)
pub(crate) const WIN_RP_GRP_LISTENING: u32 = 0x01;
pub(crate) const WIN_RP_GRP_NONBLOCK: u32 = 0x02;

pub(crate) const WIN_VFD_NONBLOCK: u32 = 0x0100;
pub(crate) const WIN_VFD_IS_DIR: u32 = 0x0200;
pub(crate) const WIN_VFD_TCP_CONNECTED: u32 = 0x0400;
pub(crate) const WIN_VFD_TCP_LISTENING: u32 = 0x0800;
pub(crate) const WIN_VFD_TCP_BOUND: u32 = 0x1000;
pub(crate) const WIN_VFD_TCP_CONNECTING: u32 = 0x2000;
/// TCP sockets that may carry data: connected, or a non-blocking connect in flight / finished but
/// not yet collected by a re-issued `SysConnect` (`CONNECTING`).
pub(crate) const WIN_VFD_TCP_ACTIVE: u32 = WIN_VFD_TCP_CONNECTED | WIN_VFD_TCP_CONNECTING;
pub(crate) const WIN_VFD_REUSEPORT: u32 = 0x4000;

/// Per-epoll-VFD registration table capacity (`512` entries * `24` bytes + `16` header = `12304 <= 16384`).
pub(crate) const WIN_EPOLL_TABLE_BYTES: u32 = 16384;
pub(crate) const WIN_EPOLL_MAX_ENTRIES: u32 = 512;
pub(crate) const WIN_EPOLL_ENTRY_BYTES: u32 = 24;

/// Built-in Win32 / Shell32 / Synch / Winsock2 runtime imports referenced via `call [rip + iat]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) enum WinImportKind {
    // kernel32.dll
    ExitProcess,
    VirtualAlloc,
    VirtualProtect,
    VirtualFree,
    GetStdHandle,
    ReadFile,
    WriteFile,
    CloseHandle,
    CreateFileW,
    GetFileSizeEx,
    GetFileInformationByHandle,
    GetFileAttributesExW,
    GetFinalPathNameByHandleW,
    MultiByteToWideChar,
    WideCharToMultiByte,
    GetCommandLineW,
    LocalFree,
    GetLastError,
    GetSystemTimePreciseAsFileTime,
    QueryPerformanceCounter,
    QueryPerformanceFrequency,
    GetActiveProcessorCount,
    CreateThread,
    WaitForSingleObject,
    Sleep,
    GetTickCount64,
    // shell32.dll
    CommandLineToArgvW,
    // api-ms-win-core-synch-l1-2-0.dll
    WaitOnAddress,
    WakeByAddressAll,
    // ws2_32.dll
    WsaStartup,
    WsaGetLastError,
    Socket,
    Closesocket,
    Setsockopt,
    Ioctlsocket,
    Bind,
    Listen,
    Accept,
    Connect,
    Getsockname,
    Send,
    Recv,
    Sendto,
    Recvfrom,
    WsaPoll,
    // sqlite3.dll (only emitted when user FFI metadata imports from sqlite3.dll)
    Sqlite3Initialize,
}

impl WinImportKind {
    #[must_use]
    pub(crate) const fn dll_name(self) -> &'static str {
        match self {
            Self::ExitProcess
            | Self::VirtualAlloc
            | Self::VirtualProtect
            | Self::VirtualFree
            | Self::GetStdHandle
            | Self::ReadFile
            | Self::WriteFile
            | Self::CloseHandle
            | Self::CreateFileW
            | Self::GetFileSizeEx
            | Self::GetFileInformationByHandle
            | Self::GetFileAttributesExW
            | Self::GetFinalPathNameByHandleW
            | Self::MultiByteToWideChar
            | Self::WideCharToMultiByte
            | Self::GetCommandLineW
            | Self::LocalFree
            | Self::GetLastError
            | Self::GetSystemTimePreciseAsFileTime
            | Self::QueryPerformanceCounter
            | Self::QueryPerformanceFrequency
            | Self::GetActiveProcessorCount
            | Self::CreateThread
            | Self::WaitForSingleObject
            | Self::Sleep
            | Self::GetTickCount64 => "kernel32.dll",
            Self::CommandLineToArgvW => "shell32.dll",
            Self::WaitOnAddress | Self::WakeByAddressAll => "api-ms-win-core-synch-l1-2-0.dll",
            Self::WsaStartup
            | Self::WsaGetLastError
            | Self::Socket
            | Self::Closesocket
            | Self::Setsockopt
            | Self::Ioctlsocket
            | Self::Bind
            | Self::Listen
            | Self::Accept
            | Self::Connect
            | Self::Getsockname
            | Self::Send
            | Self::Recv
            | Self::Sendto
            | Self::Recvfrom
            | Self::WsaPoll => "ws2_32.dll",
            Self::Sqlite3Initialize => "sqlite3.dll",
        }
    }

    #[must_use]
    pub(crate) const fn symbol_name(self) -> &'static str {
        match self {
            Self::ExitProcess => "ExitProcess",
            Self::VirtualAlloc => "VirtualAlloc",
            Self::VirtualProtect => "VirtualProtect",
            Self::VirtualFree => "VirtualFree",
            Self::GetStdHandle => "GetStdHandle",
            Self::ReadFile => "ReadFile",
            Self::WriteFile => "WriteFile",
            Self::CloseHandle => "CloseHandle",
            Self::CreateFileW => "CreateFileW",
            Self::GetFileSizeEx => "GetFileSizeEx",
            Self::GetFileInformationByHandle => "GetFileInformationByHandle",
            Self::GetFileAttributesExW => "GetFileAttributesExW",
            Self::GetFinalPathNameByHandleW => "GetFinalPathNameByHandleW",
            Self::MultiByteToWideChar => "MultiByteToWideChar",
            Self::WideCharToMultiByte => "WideCharToMultiByte",
            Self::GetCommandLineW => "GetCommandLineW",
            Self::LocalFree => "LocalFree",
            Self::GetLastError => "GetLastError",
            Self::GetSystemTimePreciseAsFileTime => "GetSystemTimePreciseAsFileTime",
            Self::QueryPerformanceCounter => "QueryPerformanceCounter",
            Self::QueryPerformanceFrequency => "QueryPerformanceFrequency",
            Self::GetActiveProcessorCount => "GetActiveProcessorCount",
            Self::CreateThread => "CreateThread",
            Self::WaitForSingleObject => "WaitForSingleObject",
            Self::Sleep => "Sleep",
            Self::GetTickCount64 => "GetTickCount64",
            Self::CommandLineToArgvW => "CommandLineToArgvW",
            Self::WaitOnAddress => "WaitOnAddress",
            Self::WakeByAddressAll => "WakeByAddressAll",
            Self::WsaStartup => "WSAStartup",
            Self::WsaGetLastError => "WSAGetLastError",
            Self::Socket => "socket",
            Self::Closesocket => "closesocket",
            Self::Setsockopt => "setsockopt",
            Self::Ioctlsocket => "ioctlsocket",
            Self::Bind => "bind",
            Self::Listen => "listen",
            Self::Accept => "accept",
            Self::Connect => "connect",
            Self::Getsockname => "getsockname",
            Self::Send => "send",
            Self::Recv => "recv",
            Self::Sendto => "sendto",
            Self::Recvfrom => "recvfrom",
            Self::WsaPoll => "WSAPoll",
            Self::Sqlite3Initialize => "sqlite3_initialize",
        }
    }
}

/// Writable `.data` globals referenced RIP-relatively by `X86_64Windows` `.text`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum WinDataKind {
    /// Atomic `u32` state (`0 = uninit, 1 = initializing, 2 = WSAStartup completed`).
    WsaInitState,
    /// 8-byte session authentication token for the Windows `Tier0FfiBridge` worker `.exe`.
    FfiBridgeSessionToken,
    /// Atomic `u32` state (`0 = uninit, 1 = initializing, 2 = sqlite3_initialize completed`).
    SqliteInitState,
    /// Atomic `u32` active connection count for the Windows `Tier0FfiBridge` worker `.exe`.
    FfiBridgeActiveConns,
    /// 64-slot, 64-byte cache-line-padded (`4096` B) lock-free `(meta, guarded_stack)` context pool
    /// embedded in `PE32+` `.dll` `.data` (`is_dll == true` only).
    SharedCtxPool,
}

/// Slot count of the per-library lock-free `(meta, guarded_stack)` context pool.
pub(crate) const SHARED_CTX_POOL_SLOTS: usize = 64;
/// Cache-line stride (`64` bytes) between pool slots to eliminate cross-core false sharing.
pub(crate) const SHARED_CTX_POOL_STRIDE: usize = 64;
/// Total virtual size (`4096` bytes) of the lock-free `(meta, guarded_stack)` context pool.
pub(crate) const SHARED_CTX_POOL_BYTES: usize = SHARED_CTX_POOL_SLOTS * SHARED_CTX_POOL_STRIDE;

#[inline]
pub(crate) const fn align_up_u32(val: u32, align: u32) -> u32 {
    if align <= 1 {
        return val;
    }
    let mask = align - 1;
    val.saturating_add(mask) & !mask
}

#[inline]
const fn align_up_usize(val: usize, align: usize) -> usize {
    if align <= 1 {
        return val;
    }
    let mask = align - 1;
    val.saturating_add(mask) & !mask
}

// =========================================================================
// Deterministic Section 5c Bare-SONAME & POSIX Symbol Alias Mapping
// =========================================================================

/// Deterministically maps a platform-independent Section 5c (`RLFF`) library name (Linux SONAME,
/// macOS `.dylib`, or Windows `.dll`) to a canonical Windows DLL import name.
#[must_use]
pub(crate) fn map_soname_to_windows_dll(lib: &str) -> String {
    let lower = lib.to_ascii_lowercase();
    match lower.as_str() {
        "libc.so.6" | "libm.so.6" | "libdl.so.2" | "librt.so.1" | "libpthread.so.0"
        | "ucrtbase.dll" | "msvcrt.dll" | "libsystem.b.dylib" => "ucrtbase.dll".to_owned(),
        "libsqlite3.so.0" | "libsqlite3.so" | "libsqlite3.dylib" | "sqlite3.dll" => {
            "sqlite3.dll".to_owned()
        }
        "libcrypto.so.3" | "libcrypto.3.dylib" | "libcrypto-3-x64.dll" => {
            "libcrypto-3-x64.dll".to_owned()
        }
        "libssl.so.3" | "libssl.3.dylib" | "libssl-3-x64.dll" => "libssl-3-x64.dll".to_owned(),
        "libz.so.1" | "libz.1.dylib" | "zlib1.dll" => "zlib1.dll".to_owned(),
        _ => {
            if lower.ends_with(".dll") {
                return lib.to_owned();
            }
            let base = lib.rsplit(['/', '\\']).next().unwrap_or(lib);
            let stripped = base.strip_prefix("lib").unwrap_or(base);
            if let Some((stem, _)) = stripped.split_once(".so") {
                if !stem.is_empty() {
                    return format!("{stem}.dll");
                }
            }
            if let Some((stem, _)) = stripped.split_once(".dylib") {
                let stem_clean = stem
                    .rsplit_once('.')
                    .filter(|(_, ver)| !ver.is_empty() && ver.bytes().all(|b| b.is_ascii_digit()))
                    .map_or(stem, |(s, _)| s);
                if !stem_clean.is_empty() {
                    return format!("{stem_clean}.dll");
                }
            }
            format!("{stripped}.dll")
        }
    }
}

/// Maps POSIX C runtime symbol names onto their Windows Universal CRT (`ucrtbase.dll`) exports
/// so portable `.rl` FFI binaries execute identically on Windows without wire-format changes.
#[must_use]
pub(crate) fn map_symbol_to_windows(dll_name: &str, sym: &str) -> String {
    if dll_name.eq_ignore_ascii_case("ucrtbase.dll") {
        match sym {
            "getpid" => return "_getpid".to_owned(),
            "hypot" => return "_hypot".to_owned(),
            _ => {}
        }
    }
    sym.to_owned()
}

/// Returns `true` when `imp` resolves via [`map_soname_to_windows_dll`] to `"sqlite3.dll"`
/// (ASCII case-insensitive).
#[must_use]
pub(crate) fn ffi_import_targets_sqlite3_dll(ffi_meta: &FfiMetadata, imp: &FfiImport) -> bool {
    let raw_lib = ffi_meta
        .libs
        .get(usize::from(imp.lib_idx))
        .map_or("", String::as_str);
    !raw_lib.is_empty() && map_soname_to_windows_dll(raw_lib).eq_ignore_ascii_case("sqlite3.dll")
}

/// Returns `true` when any import in `ffi_meta` targets `"sqlite3.dll"` on Windows.
#[must_use]
pub(crate) fn ffi_meta_targets_sqlite3_dll(ffi_meta: &FfiMetadata) -> bool {
    ffi_meta
        .imports
        .iter()
        .any(|imp| ffi_import_targets_sqlite3_dll(ffi_meta, imp))
}

// =========================================================================
// Win32 / Winsock2 -> Canonical Portable Negative ISA Errno Mapping
// =========================================================================

/// Translates a Windows Win32 (`GetLastError`) or Winsock2 (`WSAGetLastError`) error code into
/// Rul's canonical positive portable (`asm-generic/errno.h`) errno value.
#[must_use]
#[cfg(any(windows, test))]
pub(crate) const fn win32_err_to_portable_errno(code: i32) -> i32 {
    match code {
        0 => 0,
        // Win32 file/process errors
        2 | 3 | 123 => 2, // ERROR_FILE_NOT_FOUND / PATH_NOT_FOUND / INVALID_NAME -> ENOENT
        4 => 24,          // ERROR_TOO_MANY_OPEN_FILES -> EMFILE
        5 | 32 | 33 => 13, // ERROR_ACCESS_DENIED / SHARING_VIOLATION -> EACCES
        6 => 9,           // ERROR_INVALID_HANDLE -> EBADF
        8 | 14 | 1455 => 12, // ERROR_NOT_ENOUGH_MEMORY / OUTOFMEMORY -> ENOMEM
        15 => 2,          // ERROR_INVALID_DRIVE -> ENOENT
        17 => 18,         // ERROR_NOT_SAME_DEVICE -> EXDEV
        19 => 30,         // ERROR_WRITE_PROTECT -> EROFS
        23 | 29 | 30 | 31 => 5, // I/O errors -> EIO
        39 | 112 => 28,   // ERROR_HANDLE_DISK_FULL / DISK_FULL -> ENOSPC
        50 | 120 => 38,   // ERROR_NOT_SUPPORTED / CALL_NOT_IMPLEMENTED -> ENOSYS
        80 | 183 => 17,   // ERROR_FILE_EXISTS / ALREADY_EXISTS -> EEXIST
        87 => 22,         // ERROR_INVALID_PARAMETER -> EINVAL
        109 | 232 => 32,  // ERROR_BROKEN_PIPE / NO_DATA -> EPIPE
        145 => 39,        // ERROR_DIR_NOT_EMPTY -> ENOTEMPTY
        206 => 36,        // ERROR_FILENAME_EXCED_RANGE -> ENAMETOOLONG
        267 => 20,        // ERROR_DIRECTORY -> ENOTDIR
        // Winsock2 errors (10000+)
        10004 => 4,   // WSAEINTR -> EINTR
        10009 => 9,   // WSAEBADF -> EBADF
        10013 => 13,  // WSAEACCES -> EACCES
        10014 => 14,  // WSAEFAULT -> EFAULT
        10022 => 22,  // WSAEINVAL -> EINVAL
        10024 => 24,  // WSAEMFILE -> EMFILE
        10035 => 11,  // WSAEWOULDBLOCK -> EAGAIN
        10036 => 115, // WSAEINPROGRESS -> EINPROGRESS
        10037 => 114, // WSAEALREADY -> EALREADY
        10038 => 88,  // WSAENOTSOCK -> ENOTSOCK
        10039 => 89,  // WSAEDESTADDRREQ -> EDESTADDRREQ
        10040 => 90,  // WSAEMSGSIZE -> EMSGSIZE
        10041 => 91,  // WSAEPROTOTYPE -> EPROTOTYPE
        10042 => 92,  // WSAENOPROTOOPT -> ENOPROTOOPT
        10043 => 93,  // WSAEPROTONOSUPPORT -> EPROTONOSUPPORT
        10044 => 94,  // WSAESOCKTNOSUPPORT -> ESOCKTNOSUPPORT
        10045 => 95,  // WSAEOPNOTSUPP -> EOPNOTSUPP
        10046 => 96,  // WSAEPFNOSUPPORT -> EPFNOSUPPORT
        10047 => 97,  // WSAEAFNOSUPPORT -> EAFNOSUPPORT
        10048 => 98,  // WSAEADDRINUSE -> EADDRINUSE
        10049 => 99,  // WSAEADDRNOTAVAIL -> EADDRNOTAVAIL
        10050 => 100, // WSAENETDOWN -> ENETDOWN
        10051 => 101, // WSAENETUNREACH -> ENETUNREACH
        10052 => 102, // WSAENETRESET -> ENETRESET
        10053 => 103, // WSAECONNABORTED -> ECONNABORTED
        10054 => 104, // WSAECONNRESET -> ECONNRESET
        10055 => 105, // WSAENOBUFS -> ENOBUFS
        10056 => 106, // WSAEISCONN -> EISCONN
        10057 => 107, // WSAENOTCONN -> ENOTCONN
        10058 => 108, // WSAESHUTDOWN -> ESHUTDOWN
        10060 => 110, // WSAETIMEDOUT -> ETIMEDOUT
        10061 => 111, // WSAECONNREFUSED -> ECONNREFUSED
        10064 => 112, // WSAEHOSTDOWN -> EHOSTDOWN
        10065 => 113, // WSAEHOSTUNREACH -> EHOSTUNREACH
        _ => 5,       // EIO fallback
    }
}

/// Translates a `std::io::Error` on Windows into Rul's canonical negative portable ISA errno.
/// Uses `win32_err_to_portable_errno` when a raw Win32/Winsock2 error code is present, and maps
/// synthetic Rust stdlib `ErrorKind` values (`raw_os_error() == None`) directly without passing a
/// fallback `5` (`ERROR_ACCESS_DENIED`) through the Win32 error table.
#[must_use]
#[cfg(any(windows, test))]
pub(crate) fn windows_io_err_to_neg_errno(err: &std::io::Error) -> i64 {
    match err.raw_os_error() {
        Some(raw) => -i64::from(win32_err_to_portable_errno(raw)),
        None => match err.kind() {
            std::io::ErrorKind::NotFound => -2,          // -ENOENT
            std::io::ErrorKind::PermissionDenied => -13, // -EACCES
            std::io::ErrorKind::AlreadyExists => -17,    // -EEXIST
            std::io::ErrorKind::WouldBlock => -11,       // -EAGAIN
            std::io::ErrorKind::InvalidInput => -22,     // -EINVAL
            std::io::ErrorKind::BrokenPipe => -32,       // -EPIPE
            _ => -5,                                     // -EIO
        },
    }
}

/// Emits a compact x86_64 machine-code subroutine mapping `eax` (Win32 `GetLastError` or Winsock2
/// `WSAGetLastError`) to `rax` (canonical negative portable ISA `-errno`), preserving all
/// non-volatile registers. Clobbers `rax`, `ecx`.
pub(crate) fn emit_win32_err_to_neg_errno_stub(code: &mut Vec<u8>) -> Result<(), AotError> {
    const PAIRS: &[(u32, i32)] = &[
        (2, -2),
        (3, -2),
        (123, -2),
        (4, -24),
        (5, -13),
        (32, -13),
        (33, -13),
        (6, -9),
        (8, -12),
        (14, -12),
        (80, -17),
        (183, -17),
        (87, -22),
        (109, -32),
        (232, -32),
        (145, -39),
        (206, -36),
        (267, -20),
        (10004, -4),
        (10009, -9),
        (10013, -13),
        (10014, -14),
        (10022, -22),
        (10024, -24),
        (10035, -11),
        (10036, -115),
        (10037, -114),
        (10038, -88),
        (10039, -89),
        (10040, -90),
        (10041, -91),
        (10042, -92),
        (10043, -93),
        (10044, -94),
        (10045, -95),
        (10046, -96),
        (10047, -97),
        (10048, -98),
        (10049, -99),
        (10050, -100),
        (10051, -101),
        (10052, -102),
        (10053, -103),
        (10054, -104),
        (10055, -105),
        (10056, -106),
        (10057, -107),
        (10058, -108),
        (10060, -110),
        (10061, -111),
        (10064, -112),
        (10065, -113),
    ];
    for &(win_code, neg_errno) in PAIRS {
        // cmp eax, win_code
        code.push(0x3D);
        code.extend_from_slice(&win_code.to_le_bytes());
        // jne +8 (skip `mov rax, sign_ext(imm32); ret` = 7 + 1 = 8 bytes)
        code.extend_from_slice(&[0x75, 0x08]);
        // mov rax, neg_errno (48 C7 C0 imm32) + ret (C3)
        code.extend_from_slice(&[0x48, 0xC7, 0xC0]);
        code.extend_from_slice(&neg_errno.to_le_bytes());
        code.push(0xC3);
    }
    // Default fallback: mov rax, -5 (-EIO); ret
    code.extend_from_slice(&[0x48, 0xC7, 0xC0]);
    code.extend_from_slice(&(-5_i32).to_le_bytes());
    code.push(0xC3);
    Ok(())
}

// =========================================================================
// Win64 x64 Machine-Code Encoding Helpers
// =========================================================================

/// Emits a Win64 16-byte-aligned indirect IAT call (`call qword ptr [rip + iat_disp32]`) with
/// 32-byte shadow space for functions taking `0..=4` arguments already loaded in
/// `(rcx/xmm0, rdx/xmm1, r8/xmm2, r9/xmm3)`. Saves/restores `rsp` via `[rsp + 40]`, preserving
/// `rax`/`xmm0` return values. Clobbers `r11`.
pub(crate) fn emit_win64_iat_call(
    code: &mut Vec<u8>,
    win_iat_patches: &mut Vec<(usize, WinImportKind)>,
    kind: WinImportKind,
) {
    // mov r11, rsp (49 89 E3? NO: REX.W|REX.B = 0x49, 0x89, ModRM(11, rsp=4, r11=3) = 0xE3 -> mov r11, rsp!)
    code.extend_from_slice(&[0x49, 0x89, 0xE3]);
    // and rsp, -16
    code.extend_from_slice(&[0x48, 0x83, 0xE4, 0xF0]);
    // sub rsp, 48 (32B shadow + 8B pad + 8B saved orig_rsp at [rsp + 40])
    code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x30]);
    // mov [rsp + 40], r11
    code.extend_from_slice(&[0x4C, 0x89, 0x5C, 0x24, 0x28]);
    // call qword ptr [rip + disp32]
    code.extend_from_slice(&[0xFF, 0x15, 0x00, 0x00, 0x00, 0x00]);
    win_iat_patches.push((code.len() - 4, kind));
    // mov rsp, [rsp + 40]
    code.extend_from_slice(&[0x48, 0x8B, 0x64, 0x24, 0x28]);
}

/// Emits `movdqu [rsp + base_disp + (x - 6) * 16], xmm{x}` for all Win64 non-volatile
/// `XMM6..=XMM15` registers (`160` bytes total).
pub(crate) fn emit_win64_save_xmm6_15(code: &mut Vec<u8>, base_disp: i32) {
    for xmm in 6u8..=15u8 {
        let disp = base_disp.saturating_add(i32::from(xmm - 6).saturating_mul(16));
        if xmm < 8 {
            code.extend_from_slice(&[0xF3, 0x0F, 0x7F, 0x84 | ((xmm & 7) << 3), 0x24]);
        } else {
            code.extend_from_slice(&[0xF3, 0x44, 0x0F, 0x7F, 0x84 | ((xmm & 7) << 3), 0x24]);
        }
        code.extend_from_slice(&disp.to_le_bytes());
    }
}

/// Emits `movdqu xmm{x}, [rsp + base_disp + (x - 6) * 16]` for all Win64 non-volatile
/// `XMM6..=XMM15` registers (`160` bytes total).
pub(crate) fn emit_win64_restore_xmm6_15(code: &mut Vec<u8>, base_disp: i32) {
    for xmm in 6u8..=15u8 {
        let disp = base_disp.saturating_add(i32::from(xmm - 6).saturating_mul(16));
        if xmm < 8 {
            code.extend_from_slice(&[0xF3, 0x0F, 0x6F, 0x84 | ((xmm & 7) << 3), 0x24]);
        } else {
            code.extend_from_slice(&[0xF3, 0x44, 0x0F, 0x6F, 0x84 | ((xmm & 7) << 3), 0x24]);
        }
        code.extend_from_slice(&disp.to_le_bytes());
    }
}

/// Emits a thread-safe one-time `WSAStartup(0x0202, &wsa_data)` subroutine using an atomic `u32`
/// state slot in `.data` (`0 = uninit, 1 = initing, 2 = ready`). Preserves all callee-saved GPRs.
pub(crate) fn emit_win_ensure_wsa_stub(
    code: &mut Vec<u8>,
    win_iat_patches: &mut Vec<(usize, WinImportKind)>,
    win_data_patches: &mut Vec<(usize, WinDataKind)>,
) -> Result<(), AotError> {
    // lea r10, [rip + wsa_state]
    code.extend_from_slice(&[0x4C, 0x8D, 0x15, 0, 0, 0, 0]);
    win_data_patches.push((code.len() - 4, WinDataKind::WsaInitState));
    // Fast path: cmp dword ptr [r10], 2; jne slow; ret
    code.extend_from_slice(&[0x41, 0x83, 0x3A, 0x02, 0x75, 0x01, 0xC3]);

    // Slow path loop: try CAS 0 -> 1.
    let retry_pos = code.len();
    code.extend_from_slice(&[0x31, 0xC0]); // xor eax, eax (expected = 0)
    code.extend_from_slice(&[0xBA, 0x01, 0x00, 0x00, 0x00]); // mov edx, 1
    code.extend_from_slice(&[0xF0, 0x41, 0x0F, 0xB1, 0x12]); // lock cmpxchg dword ptr [r10], edx
    code.extend_from_slice(&[0x74, 0x10]); // je won_init (skip 16 bytes below)
                                           // Lost CAS: if eax == 2 -> ret; else pause; jmp retry
    code.extend_from_slice(&[0x83, 0xF8, 0x02, 0x75, 0x01, 0xC3]); // cmp eax, 2; jne +1; ret (6B)
    code.extend_from_slice(&[0xF3, 0x90]); // pause (2B)
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]); // jmp retry (5B)
    let retry_patch = code.len() - 4;
    code.extend_from_slice(&[0x90, 0x90, 0x90]); // 3B pad -> total 16B!
    patch_rel32_local(code, retry_patch, retry_pos)?;

    // Won init: allocate 512B stack frame (48B shadow/save + 448B WSADATA), call WSAStartup(0x0202, &wsadata).
    code.extend_from_slice(&[0x53]); // push rbx
    code.extend_from_slice(&[0x4C, 0x89, 0xD3]); // mov rbx, r10 (save &wsa_state in callee-saved rbx)
    code.extend_from_slice(&[0x49, 0x89, 0xE3]); // mov r11, rsp
    code.extend_from_slice(&[0x48, 0x83, 0xE4, 0xF0]); // and rsp, -16
    code.extend_from_slice(&[0x48, 0x81, 0xEC, 0x00, 0x02, 0x00, 0x00]); // sub rsp, 512
    code.extend_from_slice(&[0x4C, 0x89, 0x5C, 0x24, 0x20]); // mov [rsp + 32], r11
    code.extend_from_slice(&[0xB9, 0x02, 0x02, 0x00, 0x00]); // mov ecx, 0x0202 (MAKEWORD(2, 2))
    code.extend_from_slice(&[0x48, 0x8D, 0x54, 0x24, 0x30]); // lea rdx, [rsp + 48] (&wsadata, 464B available)
    code.extend_from_slice(&[0xFF, 0x15, 0, 0, 0, 0]); // call [rip + WSAStartup]
    win_iat_patches.push((code.len() - 4, WinImportKind::WsaStartup));
    code.extend_from_slice(&[0x48, 0x8B, 0x64, 0x24, 0x20]); // mov rsp, [rsp + 32]
                                                             // Publish state = 2 with mfence.
    code.extend_from_slice(&[0x0F, 0xAE, 0xF0]); // mfence
    code.extend_from_slice(&[0xC7, 0x03, 0x02, 0x00, 0x00, 0x00]); // mov dword ptr [rbx], 2
    code.extend_from_slice(&[0x5B, 0xC3]); // pop rbx; ret
    Ok(())
}

/// Emits a thread-safe one-time `sqlite3_initialize()` subroutine using an atomic `u32` state slot
/// in `.data` (`0 = uninit, 1 = initing, 2 = ready`). Preserves all callee-saved GPRs so Windows
/// `sqlite3.dll` builds compiled with `-DSQLITE_OMIT_AUTOINIT` initialize allocator vtables before
/// `sqlite3_open_v2` without `DllMain` loader-lock hazards.
pub(crate) fn emit_win_ensure_sqlite_init_stub(
    code: &mut Vec<u8>,
    win_iat_patches: &mut Vec<(usize, WinImportKind)>,
    win_data_patches: &mut Vec<(usize, WinDataKind)>,
) -> Result<(), AotError> {
    // lea r10, [rip + sqlite_init_state]
    code.extend_from_slice(&[0x4C, 0x8D, 0x15, 0, 0, 0, 0]);
    win_data_patches.push((code.len() - 4, WinDataKind::SqliteInitState));
    // Fast path: cmp dword ptr [r10], 2; jne slow; ret
    code.extend_from_slice(&[0x41, 0x83, 0x3A, 0x02, 0x75, 0x01, 0xC3]);

    // Slow path loop: try CAS 0 -> 1.
    let retry_pos = code.len();
    code.extend_from_slice(&[0x31, 0xC0]); // xor eax, eax (expected = 0)
    code.extend_from_slice(&[0xBA, 0x01, 0x00, 0x00, 0x00]); // mov edx, 1
    code.extend_from_slice(&[0xF0, 0x41, 0x0F, 0xB1, 0x12]); // lock cmpxchg dword ptr [r10], edx
    code.extend_from_slice(&[0x74, 0x10]); // je won_init (skip 16 bytes below)
                                           // Lost CAS: if eax == 2 -> ret; else pause; jmp retry
    code.extend_from_slice(&[0x83, 0xF8, 0x02, 0x75, 0x01, 0xC3]); // cmp eax, 2; jne +1; ret (6B)
    code.extend_from_slice(&[0xF3, 0x90]); // pause (2B)
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]); // jmp retry (5B)
    let retry_patch = code.len() - 4;
    code.extend_from_slice(&[0x90, 0x90, 0x90]); // 3B pad -> total 16B!
    patch_rel32_local(code, retry_patch, retry_pos)?;

    // Won init: 16-byte-aligned Win64 call with 32-byte shadow space to `sqlite3_initialize()`.
    code.extend_from_slice(&[0x53]); // push rbx
    code.extend_from_slice(&[0x4C, 0x89, 0xD3]); // mov rbx, r10 (save &sqlite_init_state in callee-saved rbx)
    code.extend_from_slice(&[0x49, 0x89, 0xE3]); // mov r11, rsp
    code.extend_from_slice(&[0x48, 0x83, 0xE4, 0xF0]); // and rsp, -16
    code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x30]); // sub rsp, 48 (32B shadow + 8B pad + 8B saved r11)
    code.extend_from_slice(&[0x4C, 0x89, 0x5C, 0x24, 0x28]); // mov [rsp + 40], r11
    code.extend_from_slice(&[0xFF, 0x15, 0, 0, 0, 0]); // call [rip + sqlite3_initialize]
    win_iat_patches.push((code.len() - 4, WinImportKind::Sqlite3Initialize));
    code.extend_from_slice(&[0x48, 0x8B, 0x64, 0x24, 0x28]); // mov rsp, [rsp + 40]
                                                             // Publish state = 2 with mfence.
    code.extend_from_slice(&[0x0F, 0xAE, 0xF0]); // mfence
    code.extend_from_slice(&[0xC7, 0x03, 0x02, 0x00, 0x00, 0x00]); // mov dword ptr [rbx], 2
    code.extend_from_slice(&[0x5B, 0xC3]); // pop rbx; ret
    Ok(())
}

/// Emits a Win64 startup subroutine that parses `GetCommandLineW()` via `CommandLineToArgvW()` and
/// `WideCharToMultiByte(CP_UTF8)` into a Linux-compatible `[argc: u64, argv[0], argv[1], ..., NULL]`
/// block allocated via `VirtualAlloc`, storing its base pointer into `[r15 + SC_INIT_RSP_OFF]`.
/// Preserves `r15` and all callee-saved registers.
#[expect(
    clippy::too_many_lines,
    reason = "complete UTF-16 CommandLineToArgvW to UTF-8 synthetic argc/argv builder"
)]
pub(crate) fn emit_win_init_argv_stub(
    code: &mut Vec<u8>,
    win_iat_patches: &mut Vec<(usize, WinImportKind)>,
) -> Result<(), AotError> {
    // Save callee-saved regs: rbx, rbp, rdi, rsi, r12, r13, r14, then dynamically align rsp to 16B.
    code.extend_from_slice(&[0x53, 0x55, 0x57, 0x56, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56]);
    // Allocate 112B 16-byte-aligned local frame:
    // [rsp + 0..32)  shadow space
    // [rsp + 32..64) stack args 4..7 for WideCharToMultiByte
    // [rsp + 64]     argc_i32 (4B)
    // [rsp + 72]     argv_w_ptr (8B)
    // [rsp + 80]     total_utf8_bytes (8B)
    // [rsp + 88]     alloc_buf_ptr (8B)
    // [rsp + 96]     saved_r11 (8B)
    code.extend_from_slice(&[0x49, 0x89, 0xE3]); // mov r11, rsp
    code.extend_from_slice(&[0x48, 0x83, 0xE4, 0xF0]); // and rsp, -16
    code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x70]); // sub rsp, 112
    code.extend_from_slice(&[0x4C, 0x89, 0x5C, 0x24, 0x60]); // mov [rsp + 96], r11

    // 1. cmdline_w = GetCommandLineW()
    code.extend_from_slice(&[0xFF, 0x15, 0, 0, 0, 0]);
    win_iat_patches.push((code.len() - 4, WinImportKind::GetCommandLineW));

    // 2. argv_w = CommandLineToArgvW(rcx = cmdline_w, rdx = &[rsp + 64])
    code.extend_from_slice(&[0x48, 0x89, 0xC1]); // mov rcx, rax
    code.extend_from_slice(&[0x48, 0x8D, 0x54, 0x24, 0x40]); // lea rdx, [rsp + 64]
    code.extend_from_slice(&[0xC7, 0x44, 0x24, 0x40, 0, 0, 0, 0]); // mov dword ptr [rsp + 64], 0
    code.extend_from_slice(&[0xFF, 0x15, 0, 0, 0, 0]);
    win_iat_patches.push((code.len() - 4, WinImportKind::CommandLineToArgvW));
    code.extend_from_slice(&[0x48, 0x85, 0xC0, 0x0F, 0x84, 0, 0, 0, 0]); // test rax, rax; jz fail_zero
    let fail_zero_1 = code.len() - 4;
    code.extend_from_slice(&[0x48, 0x89, 0x44, 0x24, 0x48]); // mov [rsp + 72], rax (argv_w)

    // r12 = argc (u64), rbx = argv_w
    code.extend_from_slice(&[0x4C, 0x63, 0x64, 0x24, 0x40]); // movsxd r12, dword ptr [rsp + 64]
    code.extend_from_slice(&[0x4D, 0x85, 0xE4, 0x0F, 0x8E, 0, 0, 0, 0]); // test r12, r12; jle fail_free_argv
    let fail_free_1 = code.len() - 4;
    code.extend_from_slice(&[0x48, 0x89, 0xC3]); // mov rbx, rax

    // 3. Pass 1: compute total UTF-8 bytes across argv_w[0..r12] in r13.
    code.extend_from_slice(&[0x45, 0x31, 0xED]); // xor r13d, r13d (total_utf8 = 0)
    code.extend_from_slice(&[0x45, 0x31, 0xF6]); // xor r14d, r14d (i = 0)
    let pass1_loop = code.len();
    code.extend_from_slice(&[0x4D, 0x39, 0xE6, 0x0F, 0x83, 0, 0, 0, 0]); // cmp r14, r12; jae pass1_done
    let pass1_done_patch = code.len() - 4;
    // WideCharToMultiByte(65001, 0, argv_w[i], -1, NULL, 0, NULL, NULL)
    code.extend_from_slice(&[0xB9]);
    code.extend_from_slice(&WIN_CP_UTF8.to_le_bytes()); // mov ecx, 65001
    code.extend_from_slice(&[0x31, 0xD2]); // xor edx, edx
    code.extend_from_slice(&[0x4E, 0x8B, 0x04, 0xF3]); // mov r8, [rbx + r14*8]
    code.extend_from_slice(&[0x41, 0xB9, 0xFF, 0xFF, 0xFF, 0xFF]); // mov r9d, -1
    code.extend_from_slice(&[0x48, 0xC7, 0x44, 0x24, 0x20, 0, 0, 0, 0]); // [rsp+32] = NULL
    code.extend_from_slice(&[0x48, 0xC7, 0x44, 0x24, 0x28, 0, 0, 0, 0]); // [rsp+40] = 0
    code.extend_from_slice(&[0x48, 0xC7, 0x44, 0x24, 0x30, 0, 0, 0, 0]); // [rsp+48] = NULL
    code.extend_from_slice(&[0x48, 0xC7, 0x44, 0x24, 0x38, 0, 0, 0, 0]); // [rsp+56] = NULL
    code.extend_from_slice(&[0xFF, 0x15, 0, 0, 0, 0]);
    win_iat_patches.push((code.len() - 4, WinImportKind::WideCharToMultiByte));
    code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x8E, 0, 0, 0, 0]); // test eax, eax; jle fail_free_argv
    let fail_free_2 = code.len() - 4;
    code.extend_from_slice(&[0x48, 0x63, 0xC0, 0x49, 0x01, 0xC5]); // movsxd rax, eax; add r13, rax
    code.extend_from_slice(&[0x49, 0xFF, 0xC6, 0xE9, 0, 0, 0, 0]); // inc r14; jmp pass1_loop
    let pass1_back = code.len() - 4;
    patch_rel32_local(code, pass1_back, pass1_loop)?;

    let pass1_done_pos = code.len();
    patch_rel32_local(code, pass1_done_patch, pass1_done_pos)?;

    // 4. Allocate header `(argc + 2) * 8` + `total_utf8` bytes via VirtualAlloc.
    // rdi = (r12 + 2) * 8, rdx = rdi + r13
    code.extend_from_slice(&[0x4A, 0x8D, 0x3C, 0xE5, 0x10, 0x00, 0x00, 0x00]); // lea rdi, [r12*8 + 16]
    code.extend_from_slice(&[0x4A, 0x8D, 0x14, 0x2F]); // lea rdx, [rdi + r13]
    code.extend_from_slice(&[0x31, 0xC9]); // xor ecx, ecx (NULL)
    code.extend_from_slice(&[0x41, 0xB8]);
    code.extend_from_slice(&WIN_MEM_COMMIT_RESERVE.to_le_bytes());
    code.extend_from_slice(&[0x41, 0xB9]);
    code.extend_from_slice(&WIN_PAGE_READWRITE.to_le_bytes());
    code.extend_from_slice(&[0xFF, 0x15, 0, 0, 0, 0]);
    win_iat_patches.push((code.len() - 4, WinImportKind::VirtualAlloc));
    code.extend_from_slice(&[0x48, 0x85, 0xC0, 0x0F, 0x84, 0, 0, 0, 0]); // test rax, rax; jz fail_free_argv
    let fail_free_3 = code.len() - 4;

    // rbp = alloc_buf_ptr; [rbp + 0] = argc; rsi = string cursor = rbp + (r12 + 2) * 8; r13 = remaining bytes
    code.extend_from_slice(&[0x48, 0x89, 0xC5]); // mov rbp, rax
    code.extend_from_slice(&[0x4C, 0x89, 0x65, 0x00]); // mov [rbp + 0], r12
    code.extend_from_slice(&[0x48, 0x8D, 0x34, 0x3D]); // lea rsi, [rbp + rdi]
                                                       // Wait: SIB with base=rbp(5), index=rdi(7), scale=0 -> ModRM=0x34, SIB=0x3D is [rbp + rdi*1]?
                                                       // Let's use explicit `mov rsi, rbp; add rsi, rdi` to be 100% unambiguous!
    code.truncate(code.len() - 4);
    code.extend_from_slice(&[0x48, 0x89, 0xEE, 0x48, 0x01, 0xFE]); // mov rsi, rbp; add rsi, rdi

    // 5. Pass 2: convert each argv_w[i] into UTF-8 at rsi and store pointer into [rbp + 8 + i*8].
    code.extend_from_slice(&[0x45, 0x31, 0xF6]); // xor r14d, r14d (i = 0)
    let pass2_loop = code.len();
    code.extend_from_slice(&[0x4D, 0x39, 0xE6, 0x0F, 0x83, 0, 0, 0, 0]); // cmp r14, r12; jae pass2_done
    let pass2_done_patch = code.len() - 4;
    // [rbp + r14*8 + 8] = rsi
    code.extend_from_slice(&[0x4A, 0x89, 0x74, 0xF5, 0x08]); // mov [rbp + r14*8 + 8], rsi
    code.extend_from_slice(&[0xB9]);
    code.extend_from_slice(&WIN_CP_UTF8.to_le_bytes()); // mov ecx, 65001
    code.extend_from_slice(&[0x31, 0xD2]); // xor edx, edx
    code.extend_from_slice(&[0x4E, 0x8B, 0x04, 0xF3]); // mov r8, [rbx + r14*8]
    code.extend_from_slice(&[0x41, 0xB9, 0xFF, 0xFF, 0xFF, 0xFF]); // mov r9d, -1
    code.extend_from_slice(&[0x48, 0x89, 0x74, 0x24, 0x20]); // [rsp+32] = rsi
    code.extend_from_slice(&[0x4C, 0x89, 0x6C, 0x24, 0x28]); // [rsp+40] = r13 (remaining cap)
    code.extend_from_slice(&[0x48, 0xC7, 0x44, 0x24, 0x30, 0, 0, 0, 0]); // [rsp+48] = NULL
    code.extend_from_slice(&[0x48, 0xC7, 0x44, 0x24, 0x38, 0, 0, 0, 0]); // [rsp+56] = NULL
    code.extend_from_slice(&[0xFF, 0x15, 0, 0, 0, 0]);
    win_iat_patches.push((code.len() - 4, WinImportKind::WideCharToMultiByte));
    code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x8E, 0, 0, 0, 0]); // test eax, eax; jle pass2_done
    let pass2_early = code.len() - 4;
    code.extend_from_slice(&[0x48, 0x63, 0xC0]); // movsxd rax, eax
    code.extend_from_slice(&[0x48, 0x01, 0xC6]); // add rsi, rax
    code.extend_from_slice(&[0x49, 0x29, 0xC5]); // sub r13, rax
    code.extend_from_slice(&[0x49, 0xFF, 0xC6, 0xE9, 0, 0, 0, 0]); // inc r14; jmp pass2_loop
    let pass2_back = code.len() - 4;
    patch_rel32_local(code, pass2_back, pass2_loop)?;

    let pass2_done_pos = code.len();
    patch_rel32_local(code, pass2_done_patch, pass2_done_pos)?;
    patch_rel32_local(code, pass2_early, pass2_done_pos)?;

    // Store rbp into [r15 + SC_INIT_RSP_OFF].
    code.extend_from_slice(&[0x49, 0x89, 0xAF]); // mov [r15 + disp32], rbp
    code.extend_from_slice(&crate::aot::SC_INIT_RSP_OFF.to_le_bytes());

    // LocalFree(argv_w)
    code.extend_from_slice(&[0x48, 0x89, 0xD9]); // mov rcx, rbx
    code.extend_from_slice(&[0xFF, 0x15, 0, 0, 0, 0]);
    win_iat_patches.push((code.len() - 4, WinImportKind::LocalFree));
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]); // jmp done
    let done_patch_ok = code.len() - 4;

    // Fallback: free argv_w, then point SC_INIT_RSP_OFF to SC_SHARED_ZERO_ARGC_OFF.
    let fail_free_pos = code.len();
    patch_rel32_local(code, fail_free_1, fail_free_pos)?;
    patch_rel32_local(code, fail_free_2, fail_free_pos)?;
    patch_rel32_local(code, fail_free_3, fail_free_pos)?;
    code.extend_from_slice(&[0x48, 0x8B, 0x4C, 0x24, 0x48]); // mov rcx, [rsp + 72]
    code.extend_from_slice(&[0xFF, 0x15, 0, 0, 0, 0]);
    win_iat_patches.push((code.len() - 4, WinImportKind::LocalFree));

    let fail_zero_pos = code.len();
    patch_rel32_local(code, fail_zero_1, fail_zero_pos)?;
    code.extend_from_slice(&[0x49, 0x8D, 0x87]); // lea rax, [r15 + SC_SHARED_ZERO_ARGC_OFF]
    code.extend_from_slice(&crate::aot::SC_SHARED_ZERO_ARGC_OFF.to_le_bytes());
    code.extend_from_slice(&[0x49, 0x89, 0x87]); // mov [r15 + SC_INIT_RSP_OFF], rax
    code.extend_from_slice(&crate::aot::SC_INIT_RSP_OFF.to_le_bytes());

    let done_pos = code.len();
    patch_rel32_local(code, done_patch_ok, done_pos)?;
    code.extend_from_slice(&[0x48, 0x8B, 0x64, 0x24, 0x60]); // mov rsp, [rsp + 96]
    code.extend_from_slice(&[
        0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0x5E, 0x5F, 0x5D, 0x5B, 0xC3,
    ]);
    Ok(())
}

// =========================================================================
// PE32+ Container Builder (`.exe` & `.dll`)
// =========================================================================

/// Export entry for a `PE32+` `.dll` (`Section 5d RLFX`).
#[derive(Debug, Clone)]
pub(crate) struct Pe64Export {
    pub(crate) name: String,
    pub(crate) text_offset: usize,
}

/// Complete input bundle for constructing a standalone `PE32+` `.exe` or `.dll` byte image.
pub(crate) struct Pe64BuildInput<'a> {
    pub(crate) text_code: Vec<u8>,
    pub(crate) entry_point_text_offset: u32,
    pub(crate) const_data: &'a [u8],
    pub(crate) rodata_patches: &'a [(usize, u32)],
    pub(crate) ffi_meta: &'a FfiMetadata,
    pub(crate) got_patches: &'a [(usize, u16)],
    pub(crate) win_iat_patches: &'a [(usize, WinImportKind)],
    pub(crate) win_data_patches: &'a [(usize, WinDataKind)],
    pub(crate) exports: Option<(&'a str, &'a [Pe64Export])>,
}

/// Minimal 64-byte DOS stub placed at `0x40..0x80` (`"This program cannot be run in DOS mode.\r\n$"`).
const DOS_STUB_64: [u8; 64] = [
    0x0E, 0x1F, 0xBA, 0x0E, 0x00, 0xB4, 0x09, 0xCD, 0x21, 0xB8, 0x01, 0x4C, 0xCD, 0x21, 0x54, 0x68,
    0x69, 0x73, 0x20, 0x70, 0x72, 0x6F, 0x67, 0x72, 0x61, 0x6D, 0x20, 0x63, 0x61, 0x6E, 0x6E, 0x6F,
    0x74, 0x20, 0x62, 0x65, 0x20, 0x72, 0x75, 0x6E, 0x20, 0x69, 0x6E, 0x20, 0x44, 0x4F, 0x53, 0x20,
    0x6D, 0x6F, 0x64, 0x65, 0x2E, 0x0D, 0x0D, 0x0A, 0x24, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
];

fn patch_rel32_local(code: &mut [u8], patch_pos: usize, target_pos: usize) -> Result<(), AotError> {
    let next_ip = i64::try_from(patch_pos + 4).unwrap_or(0);
    let target = i64::try_from(target_pos).unwrap_or(0);
    let rel = i32::try_from(target - next_ip)
        .map_err(|_e| AotError::UnsupportedGraph("PE32+ rel32 jump displacement overflow"))?;
    let dst = code
        .get_mut(patch_pos..patch_pos + 4)
        .ok_or(AotError::UnsupportedGraph(
            "PE32+ invalid rel32 patch offset",
        ))?;
    dst.copy_from_slice(&rel.to_le_bytes());
    Ok(())
}

fn patch_rva_rel32(code: &mut [u8], patch_pos: usize, target_rva: u32) -> Result<(), AotError> {
    let next_rip_rva = i64::from(PE_TEXT_RVA)
        .saturating_add(i64::try_from(patch_pos).unwrap_or(0))
        .saturating_add(4);
    let rel = i32::try_from(i64::from(target_rva) - next_rip_rva)
        .map_err(|_e| AotError::UnsupportedGraph("PE32+ RIP-relative RVA displacement overflow"))?;
    let dst = code
        .get_mut(patch_pos..patch_pos + 4)
        .ok_or(AotError::UnsupportedGraph(
            "PE32+ invalid RIP-relative patch offset",
        ))?;
    dst.copy_from_slice(&rel.to_le_bytes());
    Ok(())
}

/// Builds a complete, deterministic, `W^X`-compliant, ASLR-compatible `PE32+` `.exe` or `.dll`
/// image in memory.
#[expect(
    clippy::too_many_lines,
    reason = "single-pass PE32+ header, .text, .rdata (const/import/export), .data (IAT/globals), and .reloc builder"
)]
pub(crate) fn build_pe64_image(input: Pe64BuildInput<'_>) -> Result<Vec<u8>, AotError> {
    let is_dll = input.exports.is_some();
    let mut text = input.text_code;
    if text.is_empty() {
        text.push(0xC3);
    }

    // 1. Collect all imported (dll_name, sym_name) pairs deterministically, grouped by DLL.
    //    Ensure at least one kernel32.dll import so the PE import directory is always non-empty.
    let mut dll_order: Vec<String> = Vec::new();
    let mut dll_index: BTreeMap<String, usize> = BTreeMap::new();
    let mut dll_syms: Vec<Vec<String>> = Vec::new();

    let mut ensure_import = |dll_name: &str, sym_name: &str| -> (usize, usize) {
        let key = dll_name.to_ascii_lowercase();
        let d_idx = if let Some(&idx) = dll_index.get(&key) {
            idx
        } else {
            let idx = dll_order.len();
            dll_order.push(dll_name.to_owned());
            dll_syms.push(Vec::new());
            dll_index.insert(key, idx);
            idx
        };
        if let Some(syms) = dll_syms.get_mut(d_idx) {
            if let Some(s_idx) = syms.iter().position(|s| s == sym_name) {
                return (d_idx, s_idx);
            }
            let s_idx = syms.len();
            syms.push(sym_name.to_owned());
            (d_idx, s_idx)
        } else {
            (d_idx, 0)
        }
    };

    // Map user Section 5c FFI imports first so every `got_patches` ID resolves cleanly.
    let mut user_ffi_slots: Vec<(usize, usize)> = Vec::with_capacity(input.ffi_meta.imports.len());
    for imp in &input.ffi_meta.imports {
        let raw_lib = input
            .ffi_meta
            .libs
            .get(usize::from(imp.lib_idx))
            .map_or("ucrtbase.dll", String::as_str);
        let win_dll = map_soname_to_windows_dll(raw_lib);
        let win_sym = map_symbol_to_windows(&win_dll, &imp.sym);
        user_ffi_slots.push(ensure_import(&win_dll, &win_sym));
    }

    // Map all referenced built-in Win32/Winsock2/Synch/Shell32 imports.
    let mut win_import_slots: BTreeMap<WinImportKind, (usize, usize)> = BTreeMap::new();
    for &(_, kind) in input.win_iat_patches {
        win_import_slots
            .entry(kind)
            .or_insert_with(|| ensure_import(kind.dll_name(), kind.symbol_name()));
    }
    if user_ffi_slots.is_empty() && win_import_slots.is_empty() {
        let _ = ensure_import("kernel32.dll", "ExitProcess");
    }

    // 2. Compute section virtual addresses and raw offsets.
    let text_vsize = u32::try_from(text.len())
        .map_err(|_e| AotError::UnsupportedGraph("PE32+ .text exceeds u32"))?;
    let text_raw_size = align_up_u32(text_vsize, PE_FILE_ALIGNMENT).max(PE_FILE_ALIGNMENT);
    let text_raw_off = PE_SIZE_OF_HEADERS;

    let rdata_rva = PE_TEXT_RVA
        .checked_add(align_up_u32(text_vsize, PE_SECTION_ALIGNMENT).max(PE_SECTION_ALIGNMENT))
        .ok_or(AotError::UnsupportedGraph("PE32+ .rdata RVA overflow"))?;

    // Build `.rdata` layout first to know exact `rdata_vsize` -> `data_rva` (IAT base!).
    // Layout of `.rdata`:
    //   [0..const_data.len()]          : program.const_data (aligned to 8 after)
    //   [import_dir_off..]             : (dll_count + 1) * 20 bytes IMAGE_IMPORT_DESCRIPTORs
    //   [ilt_off..]                    : per-DLL ILT (each (sym_count + 1) * 8 bytes, 8B aligned)
    //   [dll_names_off..]              : NUL-terminated DLL names
    //   [hint_names_off..]             : 2B-aligned Hint/Name entries (u16 hint=0 + ASCII + NUL)
    //   [export_dir_off..] (DLL only)  : IMAGE_EXPORT_DIRECTORY (40B) + EAT + ENPT + EOT + names
    let mut rdata: Vec<u8> = Vec::with_capacity(input.const_data.len() + 1024);
    rdata.extend_from_slice(input.const_data);
    let padded_const = align_up_usize(rdata.len(), 8);
    rdata.resize(padded_const, 0);

    let import_dir_off = rdata.len();
    let dll_count = dll_order.len();
    let import_dir_size = (dll_count + 1) * 20;
    rdata.resize(import_dir_off + import_dir_size, 0);
    let ilts_start = align_up_usize(rdata.len(), 8);
    rdata.resize(ilts_start, 0);

    // Reserve per-DLL ILTs in `.rdata` and compute per-DLL IAT offsets inside `.data`.
    let mut ilt_offs: Vec<usize> = Vec::with_capacity(dll_count);
    let mut iat_offs: Vec<usize> = Vec::with_capacity(dll_count);
    let mut iat_cursor: usize = 0;
    for syms in &dll_syms {
        ilt_offs.push(rdata.len());
        iat_offs.push(iat_cursor);
        let table_bytes = (syms.len() + 1) * 8;
        rdata.resize(rdata.len() + table_bytes, 0);
        iat_cursor += table_bytes;
    }
    let iat_total_bytes = iat_cursor;

    // Append DLL name strings in `.rdata`.
    let mut dll_name_rvas: Vec<u32> = Vec::with_capacity(dll_count);
    for dll in &dll_order {
        let name_rva = rdata_rva
            .checked_add(
                u32::try_from(rdata.len())
                    .map_err(|_e| AotError::UnsupportedGraph("PE32+ .rdata overflow"))?,
            )
            .ok_or(AotError::UnsupportedGraph("PE32+ DLL name RVA overflow"))?;
        dll_name_rvas.push(name_rva);
        rdata.extend_from_slice(dll.as_bytes());
        rdata.push(0);
    }

    // Append 2-byte-aligned Hint/Name entries and fill ILTs (and parallel `.data` IAT buffer).
    let mut data: Vec<u8> = vec![0u8; iat_total_bytes];
    for (d_idx, syms) in dll_syms.iter().enumerate() {
        let ilt_base = ilt_offs.get(d_idx).copied().unwrap_or(0);
        let iat_base = iat_offs.get(d_idx).copied().unwrap_or(0);
        for (s_idx, sym) in syms.iter().enumerate() {
            let hn_off = align_up_usize(rdata.len(), 2);
            rdata.resize(hn_off, 0);
            let hn_rva =
                rdata_rva
                    .checked_add(u32::try_from(hn_off).map_err(|_e| {
                        AotError::UnsupportedGraph("PE32+ Hint/Name offset overflow")
                    })?)
                    .ok_or(AotError::UnsupportedGraph("PE32+ Hint/Name RVA overflow"))?;
            // u16 hint = 0, ASCII symbol + NUL
            rdata.extend_from_slice(&0u16.to_le_bytes());
            rdata.extend_from_slice(sym.as_bytes());
            rdata.push(0);

            let thunk_val = u64::from(hn_rva).to_le_bytes();
            let ilt_entry_off = ilt_base + s_idx * 8;
            if let Some(dst) = rdata.get_mut(ilt_entry_off..ilt_entry_off + 8) {
                dst.copy_from_slice(&thunk_val);
            }
            let iat_entry_off = iat_base + s_idx * 8;
            if let Some(dst) = data.get_mut(iat_entry_off..iat_entry_off + 8) {
                dst.copy_from_slice(&thunk_val);
            }
        }
    }

    // Append writable globals in `.data` right after the IAT (8-byte aligned, 32 bytes total):
    //   [+0]  WsaInitState (u32)
    //   [+8]  FfiBridgeSessionToken (u64)
    //   [+16] SqliteInitState (u32)
    //   [+24] FfiBridgeActiveConns (u32)
    let globals_off = align_up_usize(data.len(), 8);
    let wsa_state_data_off = globals_off;
    let bridge_token_data_off = globals_off + 8;
    let sqlite_state_data_off = globals_off + 16;
    let bridge_conns_data_off = globals_off + 24;
    data.resize(globals_off + 32, 0);
    // For RLFX `.dll` images only, reserve the 64-byte-aligned 4096-byte lock-free context pool
    // inside `.data`, leaving standalone `.exe` `.data` VirtualSize unchanged.
    let shared_ctx_pool_off = if is_dll {
        let pool_off = align_up_usize(data.len(), SHARED_CTX_POOL_STRIDE);
        data.resize(pool_off.saturating_add(SHARED_CTX_POOL_BYTES), 0);
        Some(pool_off)
    } else {
        None
    };

    // Build optional `.dll` `IMAGE_EXPORT_DIRECTORY` inside `.rdata` (lexicographically sorted!).
    let (export_dir_rva, export_dir_size) =
        if let Some((dll_export_name, raw_exports)) = input.exports {
            let mut sorted: Vec<&Pe64Export> = raw_exports.iter().collect();
            sorted.sort_by(|a, b| a.name.as_bytes().cmp(b.name.as_bytes()));
            let exp_count = sorted.len();

            let exp_off = align_up_usize(rdata.len(), 4);
            rdata.resize(exp_off, 0);
            let exp_rva = rdata_rva
                .checked_add(
                    u32::try_from(exp_off)
                        .map_err(|_e| AotError::UnsupportedGraph("PE32+ export offset overflow"))?,
                )
                .ok_or(AotError::UnsupportedGraph("PE32+ export RVA overflow"))?;

            // Reserve 40-byte IMAGE_EXPORT_DIRECTORY.
            rdata.resize(exp_off + 40, 0);

            let eat_off = rdata.len();
            let eat_rva = rdata_rva + u32::try_from(eat_off).unwrap_or(0);
            for exp in &sorted {
                let fn_rva = PE_TEXT_RVA
                    .checked_add(u32::try_from(exp.text_offset).unwrap_or(0))
                    .ok_or(AotError::UnsupportedGraph("PE32+ export fn RVA overflow"))?;
                rdata.extend_from_slice(&fn_rva.to_le_bytes());
            }

            let enpt_off = rdata.len();
            let enpt_rva = rdata_rva + u32::try_from(enpt_off).unwrap_or(0);
            rdata.resize(enpt_off + exp_count * 4, 0);

            let eot_off = rdata.len();
            let eot_rva = rdata_rva + u32::try_from(eot_off).unwrap_or(0);
            for ord in 0..exp_count {
                let ord_u16 = u16::try_from(ord)
                    .map_err(|_e| AotError::UnsupportedGraph("PE32+ export ordinal exceeds u16"))?;
                rdata.extend_from_slice(&ord_u16.to_le_bytes());
            }

            let dll_name_off = rdata.len();
            let exp_dll_name_rva = rdata_rva + u32::try_from(dll_name_off).unwrap_or(0);
            rdata.extend_from_slice(dll_export_name.as_bytes());
            rdata.push(0);

            for (i, exp) in sorted.iter().enumerate() {
                let sym_rva = rdata_rva + u32::try_from(rdata.len()).unwrap_or(0);
                rdata.extend_from_slice(exp.name.as_bytes());
                rdata.push(0);
                let slot_off = enpt_off + i * 4;
                if let Some(dst) = rdata.get_mut(slot_off..slot_off + 4) {
                    dst.copy_from_slice(&sym_rva.to_le_bytes());
                }
            }

            let exp_end = rdata.len();
            let exp_size = u32::try_from(exp_end.saturating_sub(exp_off)).unwrap_or(0);
            let exp_count_u32 = u32::try_from(exp_count).unwrap_or(0);

            // Populate 40-byte IMAGE_EXPORT_DIRECTORY:
            // [0] Characteristics(0), [4] TimeDateStamp(0), [8] Major(0), [10] Minor(0),
            // [12] Name, [16] Base(1), [20] NumberOfFunctions, [24] NumberOfNames,
            // [28] AddressOfFunctions, [32] AddressOfNames, [36] AddressOfNameOrdinals
            let write_u32 = |buf: &mut [u8], rel: usize, v: u32| {
                if let Some(dst) = buf.get_mut(exp_off + rel..exp_off + rel + 4) {
                    dst.copy_from_slice(&v.to_le_bytes());
                }
            };
            write_u32(&mut rdata, 12, exp_dll_name_rva);
            write_u32(&mut rdata, 16, 1);
            write_u32(&mut rdata, 20, exp_count_u32);
            write_u32(&mut rdata, 24, exp_count_u32);
            write_u32(&mut rdata, 28, eat_rva);
            write_u32(&mut rdata, 32, enpt_rva);
            write_u32(&mut rdata, 36, eot_rva);

            (exp_rva, exp_size)
        } else {
            (0u32, 0u32)
        };

    // Finalize `.rdata` and compute `.data` and `.reloc` RVAs/offsets.
    let rdata_vsize = u32::try_from(rdata.len())
        .map_err(|_e| AotError::UnsupportedGraph("PE32+ .rdata exceeds u32"))?;
    let rdata_raw_off = text_raw_off + text_raw_size;
    let rdata_raw_size = align_up_u32(rdata_vsize, PE_FILE_ALIGNMENT).max(PE_FILE_ALIGNMENT);

    let data_rva = rdata_rva
        .checked_add(align_up_u32(rdata_vsize, PE_SECTION_ALIGNMENT).max(PE_SECTION_ALIGNMENT))
        .ok_or(AotError::UnsupportedGraph("PE32+ .data RVA overflow"))?;
    let data_vsize = u32::try_from(data.len())
        .map_err(|_e| AotError::UnsupportedGraph("PE32+ .data exceeds u32"))?;
    let data_raw_off = rdata_raw_off + rdata_raw_size;
    let data_raw_size = align_up_u32(data_vsize, PE_FILE_ALIGNMENT).max(PE_FILE_ALIGNMENT);

    // Fill `IMAGE_IMPORT_DESCRIPTOR`s now that `data_rva` is known.
    for d_idx in 0..dll_count {
        let desc_off = import_dir_off + d_idx * 20;
        let ilt_rva =
            rdata_rva + u32::try_from(ilt_offs.get(d_idx).copied().unwrap_or(0)).unwrap_or(0);
        let name_rva = dll_name_rvas.get(d_idx).copied().unwrap_or(0);
        let iat_rva =
            data_rva + u32::try_from(iat_offs.get(d_idx).copied().unwrap_or(0)).unwrap_or(0);
        if let Some(dst) = rdata.get_mut(desc_off..desc_off + 20) {
            let mut desc = [0u8; 20];
            if let Some(s) = desc.get_mut(0..4) {
                s.copy_from_slice(&ilt_rva.to_le_bytes());
            }
            if let Some(s) = desc.get_mut(12..16) {
                s.copy_from_slice(&name_rva.to_le_bytes());
            }
            if let Some(s) = desc.get_mut(16..20) {
                s.copy_from_slice(&iat_rva.to_le_bytes());
            }
            dst.copy_from_slice(&desc);
        }
    }

    // Minimal valid 12-byte ASLR `.reloc` block (`PageRVA = 0x1000`, `BlockSize = 12`, two `ABSOLUTE` pad entries).
    let mut reloc: Vec<u8> = Vec::with_capacity(12);
    reloc.extend_from_slice(&PE_TEXT_RVA.to_le_bytes());
    reloc.extend_from_slice(&12u32.to_le_bytes());
    reloc.extend_from_slice(&0u16.to_le_bytes());
    reloc.extend_from_slice(&0u16.to_le_bytes());

    let reloc_rva = data_rva
        .checked_add(align_up_u32(data_vsize, PE_SECTION_ALIGNMENT).max(PE_SECTION_ALIGNMENT))
        .ok_or(AotError::UnsupportedGraph("PE32+ .reloc RVA overflow"))?;
    let reloc_vsize = u32::try_from(reloc.len()).unwrap_or(12);
    let reloc_raw_off = data_raw_off + data_raw_size;
    let reloc_raw_size = align_up_u32(reloc_vsize, PE_FILE_ALIGNMENT).max(PE_FILE_ALIGNMENT);

    let size_of_image = reloc_rva
        .checked_add(align_up_u32(reloc_vsize, PE_SECTION_ALIGNMENT).max(PE_SECTION_ALIGNMENT))
        .ok_or(AotError::UnsupportedGraph("PE32+ SizeOfImage overflow"))?;

    // 3. Patch all RIP-relative references inside `.text`.
    for &(patch_pos, seg_off) in input.rodata_patches {
        let target_rva = rdata_rva
            .checked_add(seg_off)
            .ok_or(AotError::UnsupportedGraph(
                "PE32+ rodata patch RVA overflow",
            ))?;
        patch_rva_rel32(&mut text, patch_pos, target_rva)?;
    }

    for &(patch_pos, ffi_id) in input.got_patches {
        let &(d_idx, s_idx) = user_ffi_slots
            .get(usize::from(ffi_id))
            .ok_or(AotError::UnsupportedGraph("PE32+ unresolved FFI import ID"))?;
        let slot_off = iat_offs.get(d_idx).copied().unwrap_or(0) + s_idx * 8;
        let slot_rva = data_rva
            .checked_add(u32::try_from(slot_off).unwrap_or(0))
            .ok_or(AotError::UnsupportedGraph(
                "PE32+ FFI IAT slot RVA overflow",
            ))?;
        patch_rva_rel32(&mut text, patch_pos, slot_rva)?;
    }

    for &(patch_pos, kind) in input.win_iat_patches {
        let &(d_idx, s_idx) = win_import_slots
            .get(&kind)
            .ok_or(AotError::UnsupportedGraph("PE32+ unresolved Win32 import"))?;
        let slot_off = iat_offs.get(d_idx).copied().unwrap_or(0) + s_idx * 8;
        let slot_rva = data_rva
            .checked_add(u32::try_from(slot_off).unwrap_or(0))
            .ok_or(AotError::UnsupportedGraph(
                "PE32+ Win32 IAT slot RVA overflow",
            ))?;
        patch_rva_rel32(&mut text, patch_pos, slot_rva)?;
    }

    for &(patch_pos, dkind) in input.win_data_patches {
        let off = match dkind {
            WinDataKind::WsaInitState => wsa_state_data_off,
            WinDataKind::FfiBridgeSessionToken => bridge_token_data_off,
            WinDataKind::SqliteInitState => sqlite_state_data_off,
            WinDataKind::FfiBridgeActiveConns => bridge_conns_data_off,
            WinDataKind::SharedCtxPool => shared_ctx_pool_off.ok_or(AotError::UnsupportedGraph(
                "PE32+ SharedCtxPool referenced in non-DLL image",
            ))?,
        };
        let target_rva = data_rva
            .checked_add(u32::try_from(off).unwrap_or(0))
            .ok_or(AotError::UnsupportedGraph(
                "PE32+ .data global RVA overflow",
            ))?;
        patch_rva_rel32(&mut text, patch_pos, target_rva)?;
    }

    // 4. Assemble final `PE32+` file bytes.
    let total_file_len = usize::try_from(reloc_raw_off + reloc_raw_size)
        .map_err(|_e| AotError::UnsupportedGraph("PE32+ file size exceeds usize"))?;
    let mut out = Vec::with_capacity(total_file_len);

    // 4a. IMAGE_DOS_HEADER (64 bytes) + 64-byte DOS stub -> 0x80 bytes.
    let mut dos_hdr = [0u8; 64];
    dos_hdr[0..2].copy_from_slice(&PE_DOS_MAGIC.to_le_bytes());
    dos_hdr[2..4].copy_from_slice(&0x0090u16.to_le_bytes()); // e_cblp
    dos_hdr[4..6].copy_from_slice(&0x0003u16.to_le_bytes()); // e_cp
    dos_hdr[8..10].copy_from_slice(&0x0004u16.to_le_bytes()); // e_cparhdr
    dos_hdr[12..14].copy_from_slice(&0xFFFFu16.to_le_bytes()); // e_maxalloc
    dos_hdr[16..18].copy_from_slice(&0x00B8u16.to_le_bytes()); // e_sp
    dos_hdr[24..26].copy_from_slice(&0x0040u16.to_le_bytes()); // e_lfarlc
    dos_hdr[60..64].copy_from_slice(&PE_LFANEW.to_le_bytes()); // e_lfanew = 0x80
    out.extend_from_slice(&dos_hdr);
    out.extend_from_slice(&DOS_STUB_64);

    // 4b. NT Signature + IMAGE_FILE_HEADER (24 bytes).
    out.extend_from_slice(&PE_NT_SIGNATURE.to_le_bytes());
    out.extend_from_slice(&IMAGE_FILE_MACHINE_AMD64.to_le_bytes()); // Machine
    out.extend_from_slice(&4u16.to_le_bytes()); // NumberOfSections = 4
    out.extend_from_slice(&0u32.to_le_bytes()); // TimeDateStamp = 0 (deterministic)
    out.extend_from_slice(&0u32.to_le_bytes()); // PointerToSymbolTable
    out.extend_from_slice(&0u32.to_le_bytes()); // NumberOfSymbols
    out.extend_from_slice(&240u16.to_le_bytes()); // SizeOfOptionalHeader
    let characteristics = if is_dll {
        IMAGE_FILE_CHAR_DLL
    } else {
        IMAGE_FILE_CHAR_EXE
    };
    out.extend_from_slice(&characteristics.to_le_bytes());

    // 4c. IMAGE_OPTIONAL_HEADER64 (240 bytes).
    let entry_rva = PE_TEXT_RVA
        .checked_add(input.entry_point_text_offset)
        .ok_or(AotError::UnsupportedGraph("PE32+ entry point RVA overflow"))?;
    let image_base = if is_dll {
        PE_DLL_IMAGE_BASE
    } else {
        PE_EXE_IMAGE_BASE
    };
    let size_of_init_data = rdata_raw_size
        .saturating_add(data_raw_size)
        .saturating_add(reloc_raw_size);

    out.extend_from_slice(&PE32PLUS_MAGIC.to_le_bytes()); // Magic = 0x020B
    out.push(14); // MajorLinkerVersion
    out.push(0); // MinorLinkerVersion
    out.extend_from_slice(&text_raw_size.to_le_bytes()); // SizeOfCode
    out.extend_from_slice(&size_of_init_data.to_le_bytes()); // SizeOfInitializedData
    out.extend_from_slice(&0u32.to_le_bytes()); // SizeOfUninitializedData
    out.extend_from_slice(&entry_rva.to_le_bytes()); // AddressOfEntryPoint
    out.extend_from_slice(&PE_TEXT_RVA.to_le_bytes()); // BaseOfCode
    out.extend_from_slice(&image_base.to_le_bytes()); // ImageBase
    out.extend_from_slice(&PE_SECTION_ALIGNMENT.to_le_bytes()); // SectionAlignment
    out.extend_from_slice(&PE_FILE_ALIGNMENT.to_le_bytes()); // FileAlignment
    out.extend_from_slice(&6u16.to_le_bytes()); // MajorOperatingSystemVersion
    out.extend_from_slice(&0u16.to_le_bytes()); // MinorOperatingSystemVersion
    out.extend_from_slice(&1u16.to_le_bytes()); // MajorImageVersion
    out.extend_from_slice(&0u16.to_le_bytes()); // MinorImageVersion
    out.extend_from_slice(&6u16.to_le_bytes()); // MajorSubsystemVersion
    out.extend_from_slice(&0u16.to_le_bytes()); // MinorSubsystemVersion
    out.extend_from_slice(&0u32.to_le_bytes()); // Win32VersionValue
    out.extend_from_slice(&size_of_image.to_le_bytes()); // SizeOfImage
    out.extend_from_slice(&PE_SIZE_OF_HEADERS.to_le_bytes()); // SizeOfHeaders
    out.extend_from_slice(&0u32.to_le_bytes()); // CheckSum
    out.extend_from_slice(&IMAGE_SUBSYSTEM_WINDOWS_CUI.to_le_bytes()); // Subsystem
    out.extend_from_slice(&IMAGE_DLLCHAR_ASLR_NX.to_le_bytes()); // DllCharacteristics
    out.extend_from_slice(&0x0020_0000_u64.to_le_bytes()); // SizeOfStackReserve (2 MiB)
    out.extend_from_slice(&0x0001_0000_u64.to_le_bytes()); // SizeOfStackCommit (64 KiB)
    out.extend_from_slice(&0x0010_0000_u64.to_le_bytes()); // SizeOfHeapReserve (1 MiB)
    out.extend_from_slice(&0x0000_1000_u64.to_le_bytes()); // SizeOfHeapCommit (4 KiB)
    out.extend_from_slice(&0u32.to_le_bytes()); // LoaderFlags
    out.extend_from_slice(&16u32.to_le_bytes()); // NumberOfRvaAndSizes

    // DataDirectory[16] (128 bytes).
    let import_dir_rva = rdata_rva + u32::try_from(import_dir_off).unwrap_or(0);
    let import_dir_size_u32 = u32::try_from(import_dir_size).unwrap_or(0);
    let iat_size_u32 = u32::try_from(iat_total_bytes).unwrap_or(0);
    let mut dirs = [(0u32, 0u32); 16];
    dirs[0] = (export_dir_rva, export_dir_size); // Export Table
    dirs[1] = (import_dir_rva, import_dir_size_u32); // Import Table
    dirs[5] = (reloc_rva, reloc_vsize); // Base Relocation Table
    dirs[12] = (data_rva, iat_size_u32); // IAT
    for (rva, size) in dirs {
        out.extend_from_slice(&rva.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
    }

    // 4d. 4 IMAGE_SECTION_HEADERs (4 * 40 = 160 bytes).
    let push_section_hdr = |buf: &mut Vec<u8>,
                            name: &[u8; 8],
                            vsize: u32,
                            rva: u32,
                            raw_size: u32,
                            raw_off: u32,
                            chars: u32| {
        buf.extend_from_slice(name);
        buf.extend_from_slice(&vsize.to_le_bytes());
        buf.extend_from_slice(&rva.to_le_bytes());
        buf.extend_from_slice(&raw_size.to_le_bytes());
        buf.extend_from_slice(&raw_off.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes()); // PointerToRelocations
        buf.extend_from_slice(&0u32.to_le_bytes()); // PointerToLinenumbers
        buf.extend_from_slice(&0u16.to_le_bytes()); // NumberOfRelocations
        buf.extend_from_slice(&0u16.to_le_bytes()); // NumberOfLinenumbers
        buf.extend_from_slice(&chars.to_le_bytes());
    };
    push_section_hdr(
        &mut out,
        b".text\0\0\0",
        text_vsize,
        PE_TEXT_RVA,
        text_raw_size,
        text_raw_off,
        IMAGE_SCN_TEXT,
    );
    push_section_hdr(
        &mut out,
        b".rdata\0\0",
        rdata_vsize,
        rdata_rva,
        rdata_raw_size,
        rdata_raw_off,
        IMAGE_SCN_RDATA,
    );
    push_section_hdr(
        &mut out,
        b".data\0\0\0",
        data_vsize,
        data_rva,
        data_raw_size,
        data_raw_off,
        IMAGE_SCN_DATA,
    );
    push_section_hdr(
        &mut out,
        b".reloc\0\0",
        reloc_vsize,
        reloc_rva,
        reloc_raw_size,
        reloc_raw_off,
        IMAGE_SCN_RELOC,
    );

    // Pad headers to PE_SIZE_OF_HEADERS (0x0400).
    out.resize(PE_SIZE_OF_HEADERS as usize, 0);

    // 4e. Append aligned section payloads.
    out.extend_from_slice(&text);
    out.resize((text_raw_off + text_raw_size) as usize, 0);
    out.extend_from_slice(&rdata);
    out.resize((rdata_raw_off + rdata_raw_size) as usize, 0);
    out.extend_from_slice(&data);
    out.resize((data_raw_off + data_raw_size) as usize, 0);
    out.extend_from_slice(&reloc);
    out.resize((reloc_raw_off + reloc_raw_size) as usize, 0);

    Ok(out)
}

// =========================================================================
// Independent Structural PE32+ Validator
// =========================================================================

fn read_u16_le(bytes: &[u8], off: usize) -> Option<u16> {
    let slice = bytes.get(off..off + 2)?;
    let arr: [u8; 2] = slice.try_into().ok()?;
    Some(u16::from_le_bytes(arr))
}

fn read_u32_le(bytes: &[u8], off: usize) -> Option<u32> {
    let slice = bytes.get(off..off + 4)?;
    let arr: [u8; 4] = slice.try_into().ok()?;
    Some(u32::from_le_bytes(arr))
}

fn read_u64_le(bytes: &[u8], off: usize) -> Option<u64> {
    let slice = bytes.get(off..off + 8)?;
    let arr: [u8; 8] = slice.try_into().ok()?;
    Some(u64::from_le_bytes(arr))
}

#[derive(Debug, Clone, Copy)]
struct ParsedPeSection {
    name: [u8; 8],
    vsize: u32,
    rva: u32,
    raw_size: u32,
    raw_off: u32,
    chars: u32,
}

fn rva_to_file_offset(sections: &[ParsedPeSection], rva: u32) -> Option<usize> {
    for sec in sections {
        let span = sec.vsize.max(sec.raw_size);
        let end = sec.rva.checked_add(span)?;
        if rva >= sec.rva && rva < end {
            let delta = rva - sec.rva;
            if delta < sec.raw_size {
                return usize::try_from(sec.raw_off.checked_add(delta)?).ok();
            }
        }
    }
    None
}

fn read_cstr_ascii(bytes: &[u8], off: usize) -> Option<String> {
    let tail = bytes.get(off..)?;
    let nul = tail.iter().position(|&b| b == 0)?;
    let s = std::str::from_utf8(tail.get(..nul)?).ok()?;
    if s.is_empty() || !s.is_ascii() {
        return None;
    }
    Some(s.to_owned())
}

/// Independently validates a `PE32+` (`IMAGE_FILE_MACHINE_AMD64`) binary image:
/// - DOS (`MZ`) & NT (`PE\0\0`) signatures and `PE32+` (`0x020B`) optional header
/// - `EXE` vs `DLL` characteristics and `HIGH_ENTROPY_VA | DYNAMIC_BASE | NX_COMPAT` flags
/// - Strict `W^X` section permissions (zero sections simultaneously writable and executable)
/// - Monotonically ordered page-aligned virtual RVAs and 512B-aligned in-bounds raw ranges
/// - Valid `IMAGE_IMPORT_DESCRIPTOR`, `ILT`, `IAT` (`DataDirectory[12]`), and Hint/Name chains
/// - Valid `.reloc` ASLR base relocation block (`DataDirectory[5]`)
/// - When `expect_dll == true`, valid `IMAGE_EXPORT_DIRECTORY` (`DataDirectory[0]`) with strictly
///   ascending lexicographically sorted export names and `.text`-resident function RVAs.
///
/// # Errors
/// Returns a descriptive diagnostic `String` if any structural invariant is violated.
#[expect(
    clippy::too_many_lines,
    reason = "comprehensive independent PE32+ structural validator covering headers, W^X sections, imports, exports, and .reloc"
)]
pub(crate) fn validate_pe64_image(
    bytes: &[u8],
    expect_dll: bool,
    label: &str,
) -> Result<(), String> {
    if bytes.len() < PE_SIZE_OF_HEADERS as usize {
        return Err(format!(
            "{label}: PE32+ image too small ({} B)",
            bytes.len()
        ));
    }
    if read_u16_le(bytes, 0) != Some(PE_DOS_MAGIC) {
        return Err(format!("{label}: missing MZ DOS signature"));
    }
    let lfanew =
        read_u32_le(bytes, 60).ok_or_else(|| format!("{label}: missing e_lfanew"))? as usize;
    if read_u32_le(bytes, lfanew) != Some(PE_NT_SIGNATURE) {
        return Err(format!(
            "{label}: missing PE\\0\\0 signature at {lfanew:#x}"
        ));
    }

    let coff = lfanew + 4;
    let machine = read_u16_le(bytes, coff).ok_or_else(|| format!("{label}: truncated COFF"))?;
    if machine != IMAGE_FILE_MACHINE_AMD64 {
        return Err(format!(
            "{label}: unexpected Machine {machine:#x}, expected 0x8664"
        ));
    }
    let num_sections =
        read_u16_le(bytes, coff + 2).ok_or_else(|| format!("{label}: missing NumberOfSections"))?;
    if num_sections < 4 {
        return Err(format!(
            "{label}: expected >= 4 sections, got {num_sections}"
        ));
    }
    let opt_size = read_u16_le(bytes, coff + 16)
        .ok_or_else(|| format!("{label}: missing SizeOfOptionalHeader"))?;
    if opt_size != 240 {
        return Err(format!(
            "{label}: expected SizeOfOptionalHeader 240, got {opt_size}"
        ));
    }
    let chars =
        read_u16_le(bytes, coff + 18).ok_or_else(|| format!("{label}: missing Characteristics"))?;
    let is_dll_flag = (chars & IMAGE_FILE_DLL) != 0;
    if is_dll_flag != expect_dll {
        return Err(format!(
            "{label}: IMAGE_FILE_DLL mismatch (got {is_dll_flag}, expected {expect_dll})"
        ));
    }

    let opt = coff + 20;
    let magic =
        read_u16_le(bytes, opt).ok_or_else(|| format!("{label}: truncated optional hdr"))?;
    if magic != PE32PLUS_MAGIC {
        return Err(format!(
            "{label}: expected PE32+ magic 0x020B, got {magic:#x}"
        ));
    }
    let entry_rva = read_u32_le(bytes, opt + 16).unwrap_or(0);
    let sec_align = read_u32_le(bytes, opt + 32).unwrap_or(0);
    let file_align = read_u32_le(bytes, opt + 36).unwrap_or(0);
    let size_of_image = read_u32_le(bytes, opt + 56).unwrap_or(0);
    let size_of_headers = read_u32_le(bytes, opt + 60).unwrap_or(0);
    let dll_chars = read_u16_le(bytes, opt + 70).unwrap_or(0);
    let num_dirs = read_u32_le(bytes, opt + 108).unwrap_or(0);

    if sec_align != PE_SECTION_ALIGNMENT || file_align != PE_FILE_ALIGNMENT {
        return Err(format!(
            "{label}: unexpected alignments (sec={sec_align:#x}, file={file_align:#x})"
        ));
    }
    if (dll_chars & IMAGE_DLLCHAR_ASLR_NX) != IMAGE_DLLCHAR_ASLR_NX {
        return Err(format!(
            "{label}: missing HIGH_ENTROPY_VA|DYNAMIC_BASE|NX_COMPAT in DllCharacteristics ({dll_chars:#x})"
        ));
    }
    if num_dirs != 16 {
        return Err(format!(
            "{label}: expected 16 data directories, got {num_dirs}"
        ));
    }
    if size_of_headers == 0 || !size_of_headers.is_multiple_of(file_align) {
        return Err(format!(
            "{label}: invalid SizeOfHeaders {size_of_headers:#x}"
        ));
    }
    if size_of_image == 0 || !size_of_image.is_multiple_of(sec_align) {
        return Err(format!("{label}: invalid SizeOfImage {size_of_image:#x}"));
    }

    let read_dir = |idx: usize| -> (u32, u32) {
        let base = opt + 112 + idx * 8;
        (
            read_u32_le(bytes, base).unwrap_or(0),
            read_u32_le(bytes, base + 4).unwrap_or(0),
        )
    };
    let (exp_rva, exp_size) = read_dir(0);
    let (imp_rva, imp_size) = read_dir(1);
    let (reloc_rva, reloc_size) = read_dir(5);
    let (iat_rva, iat_size) = read_dir(12);

    // Parse & validate section table.
    let sec_table = opt + usize::from(opt_size);
    let mut sections: Vec<ParsedPeSection> = Vec::with_capacity(usize::from(num_sections));
    let mut prev_rva_end = size_of_headers;
    let mut prev_raw_end = size_of_headers;
    for i in 0..usize::from(num_sections) {
        let off = sec_table + i * 40;
        let name_slice = bytes
            .get(off..off + 8)
            .ok_or_else(|| format!("{label}: truncated section header {i}"))?;
        let mut name = [0u8; 8];
        name.copy_from_slice(name_slice);
        let vsize = read_u32_le(bytes, off + 8).unwrap_or(0);
        let rva = read_u32_le(bytes, off + 12).unwrap_or(0);
        let raw_size = read_u32_le(bytes, off + 16).unwrap_or(0);
        let raw_off = read_u32_le(bytes, off + 20).unwrap_or(0);
        let sc = read_u32_le(bytes, off + 36).unwrap_or(0);

        if (sc & IMAGE_SCN_MEM_WRITE) != 0 && (sc & IMAGE_SCN_MEM_EXECUTE) != 0 {
            return Err(format!(
                "{label}: W^X violation in section {i} (chars={sc:#x})"
            ));
        }
        if rva == 0 || !rva.is_multiple_of(sec_align) || rva < prev_rva_end {
            return Err(format!(
                "{label}: non-monotonic/unaligned section {i} RVA {rva:#x}"
            ));
        }
        if raw_off < prev_raw_end
            || !raw_off.is_multiple_of(file_align)
            || !raw_size.is_multiple_of(file_align)
        {
            return Err(format!(
                "{label}: invalid section {i} raw range ({raw_off:#x}..+{raw_size:#x})"
            ));
        }
        let raw_end = raw_off
            .checked_add(raw_size)
            .ok_or_else(|| format!("{label}: section {i} raw end overflow"))?;
        if (raw_end as usize) > bytes.len() {
            return Err(format!("{label}: section {i} exceeds file length"));
        }
        prev_rva_end = rva
            .checked_add(align_up_u32(vsize.max(1), sec_align))
            .ok_or_else(|| format!("{label}: section {i} virtual end overflow"))?;
        prev_raw_end = raw_end;
        sections.push(ParsedPeSection {
            name,
            vsize,
            rva,
            raw_size,
            raw_off,
            chars: sc,
        });
    }
    if prev_rva_end != size_of_image {
        return Err(format!(
            "{label}: SizeOfImage {size_of_image:#x} != end of last section {prev_rva_end:#x}"
        ));
    }

    // Verify `.text` exists and covers `AddressOfEntryPoint`.
    let text_sec = sections
        .iter()
        .find(|s| &s.name[..5] == b".text")
        .ok_or_else(|| format!("{label}: missing .text section"))?;
    if (text_sec.chars & IMAGE_SCN_MEM_EXECUTE) == 0 || (text_sec.chars & IMAGE_SCN_MEM_READ) == 0 {
        return Err(format!("{label}: .text missing RX permissions"));
    }
    if entry_rva < text_sec.rva || entry_rva >= text_sec.rva + text_sec.vsize {
        return Err(format!(
            "{label}: AddressOfEntryPoint {entry_rva:#x} outside .text ({:#x}..{:#x})",
            text_sec.rva,
            text_sec.rva + text_sec.vsize
        ));
    }

    // Verify Import Directory + ILT/IAT chains.
    if imp_rva == 0 || imp_size < 40 {
        return Err(format!("{label}: missing or empty Import Directory"));
    }
    let imp_off = rva_to_file_offset(&sections, imp_rva)
        .ok_or_else(|| format!("{label}: Import Directory RVA {imp_rva:#x} unmapped"))?;
    let mut desc_idx = 0usize;
    let mut total_imports = 0usize;
    loop {
        let off = imp_off + desc_idx * 20;
        let orig_first = read_u32_le(bytes, off)
            .ok_or_else(|| format!("{label}: truncated import descriptor {desc_idx}"))?;
        let name_rva = read_u32_le(bytes, off + 12).unwrap_or(0);
        let first_thunk = read_u32_le(bytes, off + 16).unwrap_or(0);
        if orig_first == 0 && name_rva == 0 && first_thunk == 0 {
            break;
        }
        let name_off = rva_to_file_offset(&sections, name_rva)
            .ok_or_else(|| format!("{label}: import DLL name RVA {name_rva:#x} unmapped"))?;
        let _dll_name = read_cstr_ascii(bytes, name_off)
            .ok_or_else(|| format!("{label}: invalid ASCII DLL name at {name_off:#x}"))?;
        let ilt_off = rva_to_file_offset(&sections, orig_first)
            .ok_or_else(|| format!("{label}: ILT RVA {orig_first:#x} unmapped"))?;
        let iat_sec_off = rva_to_file_offset(&sections, first_thunk)
            .ok_or_else(|| format!("{label}: IAT FirstThunk RVA {first_thunk:#x} unmapped"))?;
        if first_thunk < iat_rva || first_thunk >= iat_rva.saturating_add(iat_size) {
            return Err(format!(
                "{label}: FirstThunk {first_thunk:#x} outside DataDirectory[12] ({iat_rva:#x}..+{iat_size:#x})"
            ));
        }
        let mut sym_idx = 0usize;
        loop {
            let ilt_v = read_u64_le(bytes, ilt_off + sym_idx * 8)
                .ok_or_else(|| format!("{label}: truncated ILT"))?;
            let iat_v = read_u64_le(bytes, iat_sec_off + sym_idx * 8)
                .ok_or_else(|| format!("{label}: truncated IAT"))?;
            if ilt_v != iat_v {
                return Err(format!(
                    "{label}: ILT/IAT mismatch for DLL #{desc_idx} sym #{sym_idx}"
                ));
            }
            if ilt_v == 0 {
                break;
            }
            let hn_rva = u32::try_from(ilt_v)
                .map_err(|_e| format!("{label}: non-RVA Hint/Name entry {ilt_v:#x}"))?;
            let hn_off = rva_to_file_offset(&sections, hn_rva)
                .ok_or_else(|| format!("{label}: Hint/Name RVA {hn_rva:#x} unmapped"))?;
            let _sym_name = read_cstr_ascii(bytes, hn_off + 2)
                .ok_or_else(|| format!("{label}: invalid Hint/Name symbol at {hn_off:#x}"))?;
            total_imports += 1;
            sym_idx += 1;
        }
        if sym_idx == 0 {
            return Err(format!("{label}: empty import DLL descriptor #{desc_idx}"));
        }
        desc_idx += 1;
    }
    if desc_idx == 0 || total_imports == 0 {
        return Err(format!("{label}: zero imports in PE32+ image"));
    }

    // Verify ASLR `.reloc` directory (`DataDirectory[5]`).
    if reloc_rva == 0 || reloc_size < 8 {
        return Err(format!("{label}: missing .reloc directory"));
    }
    let reloc_off = rva_to_file_offset(&sections, reloc_rva)
        .ok_or_else(|| format!("{label}: .reloc RVA {reloc_rva:#x} unmapped"))?;
    let blk_size = read_u32_le(bytes, reloc_off + 4).unwrap_or(0);
    if blk_size < 8 || blk_size > reloc_size || !blk_size.is_multiple_of(4) {
        return Err(format!("{label}: invalid .reloc BlockSize {blk_size}"));
    }

    // Verify Export Directory (`DataDirectory[0]`) for `.dll` images.
    if expect_dll {
        if exp_rva == 0 || exp_size < 40 {
            return Err(format!("{label}: DLL missing IMAGE_EXPORT_DIRECTORY"));
        }
        let exp_off = rva_to_file_offset(&sections, exp_rva)
            .ok_or_else(|| format!("{label}: Export Directory RVA {exp_rva:#x} unmapped"))?;
        let num_funcs = read_u32_le(bytes, exp_off + 20).unwrap_or(0) as usize;
        let num_names = read_u32_le(bytes, exp_off + 24).unwrap_or(0) as usize;
        let eat_rva = read_u32_le(bytes, exp_off + 28).unwrap_or(0);
        let enpt_rva = read_u32_le(bytes, exp_off + 32).unwrap_or(0);
        let eot_rva = read_u32_le(bytes, exp_off + 36).unwrap_or(0);
        if num_funcs == 0 || num_funcs != num_names {
            return Err(format!(
                "{label}: invalid DLL export counts (funcs={num_funcs}, names={num_names})"
            ));
        }
        let eat_off = rva_to_file_offset(&sections, eat_rva)
            .ok_or_else(|| format!("{label}: EAT RVA {eat_rva:#x} unmapped"))?;
        let enpt_off = rva_to_file_offset(&sections, enpt_rva)
            .ok_or_else(|| format!("{label}: ENPT RVA {enpt_rva:#x} unmapped"))?;
        let eot_off = rva_to_file_offset(&sections, eot_rva)
            .ok_or_else(|| format!("{label}: EOT RVA {eot_rva:#x} unmapped"))?;

        let mut prev_name: Option<String> = None;
        for i in 0..num_names {
            let name_rva = read_u32_le(bytes, enpt_off + i * 4).unwrap_or(0);
            let name_off = rva_to_file_offset(&sections, name_rva)
                .ok_or_else(|| format!("{label}: export name #{i} RVA unmapped"))?;
            let sym = read_cstr_ascii(bytes, name_off)
                .ok_or_else(|| format!("{label}: invalid export name #{i}"))?;
            if let Some(ref prev) = prev_name {
                if sym.as_bytes() <= prev.as_bytes() {
                    return Err(format!(
                        "{label}: export names not strictly sorted (`{prev}` >= `{sym}`)"
                    ));
                }
            }
            prev_name = Some(sym);

            let ord = read_u16_le(bytes, eot_off + i * 2).unwrap_or(u16::MAX) as usize;
            if ord >= num_funcs {
                return Err(format!("{label}: export ordinal {ord} out of range"));
            }
            let fn_rva = read_u32_le(bytes, eat_off + ord * 4).unwrap_or(0);
            if fn_rva < text_sec.rva || fn_rva >= text_sec.rva + text_sec.vsize {
                return Err(format!(
                    "{label}: export #{i} function RVA {fn_rva:#x} outside .text"
                ));
            }
        }
    }

    Ok(())
}

/// Extracts all imported `(dll_name, sym_name)` pairs from a `PE32+` image (for tests/inspection).
#[cfg(test)]
pub(crate) fn list_pe64_imports(bytes: &[u8]) -> Result<Vec<(String, String)>, String> {
    let lfanew = read_u32_le(bytes, 60).ok_or("missing e_lfanew")? as usize;
    let coff = lfanew + 4;
    let num_sections = read_u16_le(bytes, coff + 2).ok_or("missing num_sections")?;
    let opt_size = read_u16_le(bytes, coff + 16).ok_or("missing opt_size")?;
    let opt = coff + 20;
    let imp_rva = read_u32_le(bytes, opt + 112 + 8).unwrap_or(0);
    let sec_table = opt + usize::from(opt_size);
    let mut sections = Vec::with_capacity(usize::from(num_sections));
    for i in 0..usize::from(num_sections) {
        let off = sec_table + i * 40;
        let mut name = [0u8; 8];
        if let Some(s) = bytes.get(off..off + 8) {
            name.copy_from_slice(s);
        }
        sections.push(ParsedPeSection {
            name,
            vsize: read_u32_le(bytes, off + 8).unwrap_or(0),
            rva: read_u32_le(bytes, off + 12).unwrap_or(0),
            raw_size: read_u32_le(bytes, off + 16).unwrap_or(0),
            raw_off: read_u32_le(bytes, off + 20).unwrap_or(0),
            chars: read_u32_le(bytes, off + 36).unwrap_or(0),
        });
    }
    let imp_off = rva_to_file_offset(&sections, imp_rva).ok_or("import dir unmapped")?;
    let mut out = Vec::new();
    let mut d = 0usize;
    loop {
        let off = imp_off + d * 20;
        let ilt_rva = read_u32_le(bytes, off).unwrap_or(0);
        let name_rva = read_u32_le(bytes, off + 12).unwrap_or(0);
        if ilt_rva == 0 && name_rva == 0 {
            break;
        }
        let dll = read_cstr_ascii(
            bytes,
            rva_to_file_offset(&sections, name_rva).ok_or("dll name unmapped")?,
        )
        .ok_or("invalid dll name")?;
        let ilt_off = rva_to_file_offset(&sections, ilt_rva).ok_or("ilt unmapped")?;
        let mut s = 0usize;
        loop {
            let v = read_u64_le(bytes, ilt_off + s * 8).unwrap_or(0);
            if v == 0 {
                break;
            }
            let hn_off = rva_to_file_offset(&sections, u32::try_from(v).unwrap_or(0))
                .ok_or("hint/name unmapped")?;
            let sym = read_cstr_ascii(bytes, hn_off + 2).ok_or("invalid sym")?;
            out.push((dll.clone(), sym));
            s += 1;
        }
        d += 1;
    }
    Ok(out)
}

/// Extracts all exported symbol names from a `PE32+` `.dll` image (for tests/inspection).
#[cfg(test)]
pub(crate) fn list_pe64_exports(bytes: &[u8]) -> Result<Vec<String>, String> {
    let lfanew = read_u32_le(bytes, 60).ok_or("missing e_lfanew")? as usize;
    let coff = lfanew + 4;
    let num_sections = read_u16_le(bytes, coff + 2).ok_or("missing num_sections")?;
    let opt_size = read_u16_le(bytes, coff + 16).ok_or("missing opt_size")?;
    let opt = coff + 20;
    let exp_rva = read_u32_le(bytes, opt + 112).unwrap_or(0);
    if exp_rva == 0 {
        return Ok(Vec::new());
    }
    let sec_table = opt + usize::from(opt_size);
    let mut sections = Vec::with_capacity(usize::from(num_sections));
    for i in 0..usize::from(num_sections) {
        let off = sec_table + i * 40;
        let mut name = [0u8; 8];
        if let Some(s) = bytes.get(off..off + 8) {
            name.copy_from_slice(s);
        }
        sections.push(ParsedPeSection {
            name,
            vsize: read_u32_le(bytes, off + 8).unwrap_or(0),
            rva: read_u32_le(bytes, off + 12).unwrap_or(0),
            raw_size: read_u32_le(bytes, off + 16).unwrap_or(0),
            raw_off: read_u32_le(bytes, off + 20).unwrap_or(0),
            chars: read_u32_le(bytes, off + 36).unwrap_or(0),
        });
    }
    let exp_off = rva_to_file_offset(&sections, exp_rva).ok_or("export dir unmapped")?;
    let num_names = read_u32_le(bytes, exp_off + 24).unwrap_or(0) as usize;
    let enpt_rva = read_u32_le(bytes, exp_off + 32).unwrap_or(0);
    let enpt_off = rva_to_file_offset(&sections, enpt_rva).ok_or("enpt unmapped")?;
    let mut out = Vec::with_capacity(num_names);
    for i in 0..num_names {
        let nrva = read_u32_le(bytes, enpt_off + i * 4).unwrap_or(0);
        let noff = rva_to_file_offset(&sections, nrva).ok_or("exp name unmapped")?;
        out.push(read_cstr_ascii(bytes, noff).ok_or("invalid exp name")?);
    }
    Ok(out)
}

// =========================================================================
// Windows x64 PE32+ Tier 0 FFI Bridge Worker (Loopback TCP + Session Token)
// =========================================================================

/// Compiles a standalone Windows x64 `PE32+` `.exe` FFI bridge worker for `Tier 0` from `ffi_meta`.
///
/// Protocol:
/// - Invoked with `argv[1]` = 16-character lowercase/uppercase hex encoding of an 8-byte session
///   token (`u64` big-endian bytes).
/// - Calls `WSAStartup(0x0202)` (and `sqlite3_initialize()` when `ffi_meta` imports from
///   `sqlite3.dll`), sets `SO_EXCLUSIVEADDRUSE` on the listener, binds `127.0.0.1:0`, calls
///   `getsockname` + `listen(128)`, writes 3 ready bytes `[b'R', port_be_hi, port_be_lo]` to
///   `stdout`, and loops on `accept()`.
/// - In `accept_loop`, enforces a 64-connection atomic cap (`FfiBridgeActiveConns`), sets
///   `SO_RCVTIMEO = 2000ms`, synchronously reads and verifies the 8-byte session token BEFORE
///   spawning a detached `CreateThread` or allocating any per-connection state page, then resets
///   `SO_RCVTIMEO = 0` for authenticated long-lived worker threads.
/// - Thereafter executes the exact same 64-byte framed binary RPC protocol as Linux/macOS
///   (`ffi_id == 0xFFFF` -> `ExitProcess(0)`), dispatching user FFI symbols via Win64 ABI!
#[expect(
    clippy::too_many_lines,
    reason = "self-contained Windows x64 PE32+ Tier 0 FFI bridge worker with loopback TCP, session auth, CreateThread, and Win64 dispatch"
)]
pub(crate) fn compile_windows_x86_64_ffi_bridge_worker_pe64(
    ffi_meta: &FfiMetadata,
) -> Result<Vec<u8>, AotError> {
    let mut code: Vec<u8> = Vec::with_capacity(2048 + ffi_meta.imports.len() * 96);
    let mut got_patches: Vec<(usize, u16)> = Vec::new();
    let mut win_iat_patches: Vec<(usize, WinImportKind)> = Vec::new();
    let mut win_data_patches: Vec<(usize, WinDataKind)> = Vec::new();
    let mut read_exact_calls: Vec<usize> = Vec::new();
    let mut write_all_calls: Vec<usize> = Vec::new();
    let mut err_exit_patches: Vec<usize> = Vec::new();
    let mut conn_cleanup_patches: Vec<usize> = Vec::new();

    // _start: align rsp, allocate 1024B stack frame:
    //   [rsp+0..64)   shadow + stack args
    //   [rsp+64..512) WSADATA (448B)
    //   [rsp+512..544) sockaddr_in (16B) + namelen (4B) + argc_i32 (4B) + written (4B) + ready[3]
    code.extend_from_slice(&[0x48, 0x83, 0xE4, 0xF0]); // and rsp, -16
    code.extend_from_slice(&[0x48, 0x81, 0xEC, 0x00, 0x04, 0x00, 0x00]); // sub rsp, 1024

    // 1. Parse 16-hex-char session token from argv[1] via GetCommandLineW + CommandLineToArgvW.
    code.extend_from_slice(&[0xFF, 0x15, 0, 0, 0, 0]);
    win_iat_patches.push((code.len() - 4, WinImportKind::GetCommandLineW));
    code.extend_from_slice(&[0x48, 0x89, 0xC1]); // mov rcx, rax
    code.extend_from_slice(&[0x48, 0x8D, 0x94, 0x24, 0x20, 0x02, 0x00, 0x00]); // lea rdx, [rsp + 544] (&argc)
    code.extend_from_slice(&[0xFF, 0x15, 0, 0, 0, 0]);
    win_iat_patches.push((code.len() - 4, WinImportKind::CommandLineToArgvW));
    code.extend_from_slice(&[0x48, 0x85, 0xC0, 0x0F, 0x84, 0, 0, 0, 0]); // test rax, rax; jz err_exit
    err_exit_patches.push(code.len() - 4);
    code.extend_from_slice(&[
        0x83, 0xBC, 0x24, 0x20, 0x02, 0x00, 0x00, 0x02, 0x0F, 0x8C, 0, 0, 0, 0,
    ]); // cmp [rsp+544], 2; jl err_exit
    err_exit_patches.push(code.len() - 4);
    // rsi = argv_w[1] (*const u16), parse 16 hex chars into 8 bytes at [rip + FfiBridgeSessionToken]
    code.extend_from_slice(&[0x48, 0x8B, 0x70, 0x08]); // mov rsi, [rax + 8]
    code.extend_from_slice(&[0x48, 0x8D, 0x3D, 0, 0, 0, 0]); // lea rdi, [rip + token_global]
    win_data_patches.push((code.len() - 4, WinDataKind::FfiBridgeSessionToken));
    code.extend_from_slice(&[0x31, 0xC9]); // xor ecx, ecx (byte_idx = 0..8)
    let tok_loop = code.len();
    code.extend_from_slice(&[0x83, 0xF9, 0x08, 0x0F, 0x83, 0, 0, 0, 0]); // cmp ecx, 8; jae tok_done
    let tok_done_patch = code.len() - 4;
    // Read two UTF-16 hex nibbles at rsi[0] and rsi[2], advance rsi by 4.
    code.extend_from_slice(&[0x0F, 0xB7, 0x06]); // movzx eax, word ptr [rsi]
    code.extend_from_slice(&[0xE8, 0, 0, 0, 0]); // call hex_nibble
    let hex_call_1 = code.len() - 4;
    code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x88, 0, 0, 0, 0]); // js err_exit
    err_exit_patches.push(code.len() - 4);
    code.extend_from_slice(&[0xC1, 0xE0, 0x04, 0x41, 0x89, 0xC0]); // shl eax, 4; mov r8d, eax (preserved across hex_nibble)
    code.extend_from_slice(&[0x0F, 0xB7, 0x46, 0x02]); // movzx eax, word ptr [rsi + 2]
    code.extend_from_slice(&[0xE8, 0, 0, 0, 0]); // call hex_nibble
    let hex_call_2 = code.len() - 4;
    code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x88, 0, 0, 0, 0]); // js err_exit
    err_exit_patches.push(code.len() - 4);
    code.extend_from_slice(&[0x44, 0x09, 0xC0]); // or eax, r8d
    code.extend_from_slice(&[0x88, 0x04, 0x0F]); // mov byte ptr [rdi + rcx], al
    code.extend_from_slice(&[0x48, 0x83, 0xC6, 0x04, 0xFF, 0xC1]); // add rsi, 4; inc ecx
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    let tok_back = code.len() - 4;
    patch_rel32_local(&mut code, tok_back, tok_loop)?;
    let tok_done_pos = code.len();
    patch_rel32_local(&mut code, tok_done_patch, tok_done_pos)?;

    // 2. WSAStartup(0x0202, &[rsp + 64])
    code.extend_from_slice(&[0xB9, 0x02, 0x02, 0x00, 0x00]); // mov ecx, 0x0202
    code.extend_from_slice(&[0x48, 0x8D, 0x54, 0x24, 0x40]); // lea rdx, [rsp + 64]
    code.extend_from_slice(&[0xFF, 0x15, 0, 0, 0, 0]);
    win_iat_patches.push((code.len() - 4, WinImportKind::WsaStartup));
    code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x85, 0, 0, 0, 0]); // test eax, eax; jnz err_exit
    err_exit_patches.push(code.len() - 4);

    // 2b. Initialize SQLite once when `ffi_meta` references `sqlite3.dll` (required for
    //     `-DSQLITE_OMIT_AUTOINIT` builds such as CPython's `sqlite3.dll`).
    if ffi_meta_targets_sqlite3_dll(ffi_meta) {
        code.extend_from_slice(&[0xFF, 0x15, 0, 0, 0, 0]);
        win_iat_patches.push((code.len() - 4, WinImportKind::Sqlite3Initialize));
        code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x85, 0, 0, 0, 0]); // test eax, eax; jnz err_exit
        err_exit_patches.push(code.len() - 4);
    }

    // 3. listen_sock = socket(AF_INET=2, SOCK_STREAM=1, IPPROTO_TCP=6) -> r13
    code.extend_from_slice(&[0xB9, 0x02, 0x00, 0x00, 0x00]); // mov ecx, 2
    code.extend_from_slice(&[0xBA, 0x01, 0x00, 0x00, 0x00]); // mov edx, 1
    code.extend_from_slice(&[0x41, 0xB8, 0x06, 0x00, 0x00, 0x00]); // mov r8d, 6
    code.extend_from_slice(&[0xFF, 0x15, 0, 0, 0, 0]);
    win_iat_patches.push((code.len() - 4, WinImportKind::Socket));
    code.extend_from_slice(&[0x48, 0x83, 0xF8, 0xFF, 0x0F, 0x84, 0, 0, 0, 0]); // cmp rax, -1; je err_exit
    err_exit_patches.push(code.len() - 4);
    code.extend_from_slice(&[0x49, 0x89, 0xC5]); // mov r13, rax

    // 3b. Prevent local port hijacking: setsockopt(r13, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, &1u32, 4).
    code.extend_from_slice(&[0xC7, 0x84, 0x24, 0x48, 0x02, 0x00, 0x00, 1, 0, 0, 0]); // dword [rsp+584] = 1
    code.extend_from_slice(&[0x4C, 0x89, 0xE9]); // mov rcx, r13
    code.extend_from_slice(&[0xBA]); // mov edx, WIN_SOL_SOCKET
    code.extend_from_slice(&WIN_SOL_SOCKET.to_le_bytes());
    code.extend_from_slice(&[0x41, 0xB8]); // mov r8d, WIN_SO_EXCLUSIVEADDRUSE (-5i32)
    code.extend_from_slice(&WIN_SO_EXCLUSIVEADDRUSE.to_le_bytes());
    code.extend_from_slice(&[0x4C, 0x8D, 0x8C, 0x24, 0x48, 0x02, 0x00, 0x00]); // lea r9, [rsp+584]
    code.extend_from_slice(&[0x48, 0xC7, 0x44, 0x24, 0x20, 4, 0, 0, 0]); // [rsp+32] = 4
    code.extend_from_slice(&[0xFF, 0x15, 0, 0, 0, 0]);
    win_iat_patches.push((code.len() - 4, WinImportKind::Setsockopt));
    code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x85, 0, 0, 0, 0]); // test eax, eax; jnz err_exit
    err_exit_patches.push(code.len() - 4);

    // 4. bind(r13, 127.0.0.1:0, 16) at [rsp + 512..528]
    code.extend_from_slice(&[0x48, 0xC7, 0x84, 0x24, 0x00, 0x02, 0x00, 0x00, 0, 0, 0, 0]);
    code.extend_from_slice(&[0x48, 0xC7, 0x84, 0x24, 0x08, 0x02, 0x00, 0x00, 0, 0, 0, 0]);
    code.extend_from_slice(&[0x66, 0xC7, 0x84, 0x24, 0x00, 0x02, 0x00, 0x00, 0x02, 0x00]); // AF_INET
    code.extend_from_slice(&[0xC7, 0x84, 0x24, 0x04, 0x02, 0x00, 0x00, 127, 0, 0, 1]); // 127.0.0.1
    code.extend_from_slice(&[0x4C, 0x89, 0xE9]); // mov rcx, r13
    code.extend_from_slice(&[0x48, 0x8D, 0x94, 0x24, 0x00, 0x02, 0x00, 0x00]); // lea rdx, [rsp+512]
    code.extend_from_slice(&[0x41, 0xB8, 16, 0, 0, 0]); // mov r8d, 16
    code.extend_from_slice(&[0xFF, 0x15, 0, 0, 0, 0]);
    win_iat_patches.push((code.len() - 4, WinImportKind::Bind));
    code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x85, 0, 0, 0, 0]);
    err_exit_patches.push(code.len() - 4);

    // 5. getsockname(r13, [rsp+512], &[rsp+536]=16) -> bound port_be at [rsp+514..516]
    code.extend_from_slice(&[0xC7, 0x84, 0x24, 0x18, 0x02, 0x00, 0x00, 16, 0, 0, 0]); // namelen = 16
    code.extend_from_slice(&[0x4C, 0x89, 0xE9]);
    code.extend_from_slice(&[0x48, 0x8D, 0x94, 0x24, 0x00, 0x02, 0x00, 0x00]);
    code.extend_from_slice(&[0x4C, 0x8D, 0x84, 0x24, 0x18, 0x02, 0x00, 0x00]);
    code.extend_from_slice(&[0xFF, 0x15, 0, 0, 0, 0]);
    win_iat_patches.push((code.len() - 4, WinImportKind::Getsockname));
    code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x85, 0, 0, 0, 0]);
    err_exit_patches.push(code.len() - 4);

    // 6. listen(r13, 128)
    code.extend_from_slice(&[0x4C, 0x89, 0xE9]);
    code.extend_from_slice(&[0xBA, 128, 0, 0, 0]);
    code.extend_from_slice(&[0xFF, 0x15, 0, 0, 0, 0]);
    win_iat_patches.push((code.len() - 4, WinImportKind::Listen));
    code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x85, 0, 0, 0, 0]);
    err_exit_patches.push(code.len() - 4);

    // 7. Write 3-byte ready banner ['R', port_be_hi, port_be_lo] at [rsp+560..563] to stdout.
    code.extend_from_slice(&[0xC6, 0x84, 0x24, 0x30, 0x02, 0x00, 0x00, b'R']); // [rsp+560] = 'R'
    code.extend_from_slice(&[0x0F, 0xB7, 0x84, 0x24, 0x02, 0x02, 0x00, 0x00]); // movzx eax, word [rsp+514]
    code.extend_from_slice(&[0x66, 0x89, 0x84, 0x24, 0x31, 0x02, 0x00, 0x00]); // mov [rsp+561], ax
    code.extend_from_slice(&[0xB9]);
    code.extend_from_slice(&WIN_STD_OUTPUT_HANDLE.to_le_bytes());
    code.extend_from_slice(&[0xFF, 0x15, 0, 0, 0, 0]);
    win_iat_patches.push((code.len() - 4, WinImportKind::GetStdHandle));
    code.extend_from_slice(&[0x48, 0x89, 0xC1]); // rcx = stdout_handle
    code.extend_from_slice(&[0x48, 0x8D, 0x94, 0x24, 0x30, 0x02, 0x00, 0x00]); // rdx = [rsp+560]
    code.extend_from_slice(&[0x41, 0xB8, 3, 0, 0, 0]); // r8d = 3
    code.extend_from_slice(&[0x4C, 0x8D, 0x8C, 0x24, 0x38, 0x02, 0x00, 0x00]); // r9 = &[rsp+568]
    code.extend_from_slice(&[0x48, 0xC7, 0x44, 0x24, 0x20, 0, 0, 0, 0]); // [rsp+32] = NULL
    code.extend_from_slice(&[0xFF, 0x15, 0, 0, 0, 0]);
    win_iat_patches.push((code.len() - 4, WinImportKind::WriteFile));
    code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x84, 0, 0, 0, 0]);
    err_exit_patches.push(code.len() - 4);

    // 8. Hardened accept loop:
    //    - Atomically cap concurrent connections at 64 (`FfiBridgeActiveConns`).
    //    - Set `SO_RCVTIMEO = 2000ms` and synchronously authenticate the 8-byte session token into
    //      `[rsp + 576..584]` BEFORE calling `CreateThread` or `VirtualAlloc`.
    //    - Reset `SO_RCVTIMEO = 0` on authenticated sockets, then spawn `conn_thread_fn`.
    let accept_loop = code.len();
    code.extend_from_slice(&[0x4C, 0x89, 0xE9]); // rcx = r13
    code.extend_from_slice(&[0x31, 0xD2, 0x45, 0x31, 0xC0]); // rdx=0, r8=0
    code.extend_from_slice(&[0xFF, 0x15, 0, 0, 0, 0]);
    win_iat_patches.push((code.len() - 4, WinImportKind::Accept));
    code.extend_from_slice(&[0x48, 0x83, 0xF8, 0xFF, 0x0F, 0x84, 0, 0, 0, 0]); // INVALID_SOCKET -> err_exit
    err_exit_patches.push(code.len() - 4);
    code.extend_from_slice(&[0x49, 0x89, 0xC6]); // mov r14, rax (conn_sock)

    let mut reject_conn_patches: Vec<usize> = Vec::new();

    // 8a. Atomically reserve a connection slot (`old < 64`).
    code.extend_from_slice(&[0xB8, 1, 0, 0, 0]); // mov eax, 1
    code.extend_from_slice(&[0xF0, 0x0F, 0xC1, 0x05, 0, 0, 0, 0]); // lock xadd dword ptr [rip + FfiBridgeActiveConns], eax
    win_data_patches.push((code.len() - 4, WinDataKind::FfiBridgeActiveConns));
    code.extend_from_slice(&[0x83, 0xF8, 64, 0x0F, 0x83, 0, 0, 0, 0]); // cmp eax, 64; jae reject_conn
    reject_conn_patches.push(code.len() - 4);

    // 8b. Set SO_RCVTIMEO = 2000ms on `r14`.
    code.extend_from_slice(&[0xC7, 0x84, 0x24, 0x48, 0x02, 0x00, 0x00]); // mov dword ptr [rsp+584], 2000
    code.extend_from_slice(&2000u32.to_le_bytes());
    code.extend_from_slice(&[0x4C, 0x89, 0xF1]); // mov rcx, r14
    code.extend_from_slice(&[0xBA]);
    code.extend_from_slice(&WIN_SOL_SOCKET.to_le_bytes());
    code.extend_from_slice(&[0x41, 0xB8]);
    code.extend_from_slice(&WIN_SO_RCVTIMEO.to_le_bytes());
    code.extend_from_slice(&[0x4C, 0x8D, 0x8C, 0x24, 0x48, 0x02, 0x00, 0x00]); // lea r9, [rsp+584]
    code.extend_from_slice(&[0x48, 0xC7, 0x44, 0x24, 0x20, 4, 0, 0, 0]); // [rsp+32] = 4
    code.extend_from_slice(&[0xFF, 0x15, 0, 0, 0, 0]);
    win_iat_patches.push((code.len() - 4, WinImportKind::Setsockopt));
    code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x85, 0, 0, 0, 0]); // test eax, eax; jnz reject_conn
    reject_conn_patches.push(code.len() - 4);

    // 8c. Synchronously read exact 8-byte session token into `[rsp + 576..584]` (`rbx = got`).
    code.extend_from_slice(&[0x31, 0xDB]); // xor ebx, ebx
    let auth_recv_loop = code.len();
    code.extend_from_slice(&[0x83, 0xFB, 8, 0x0F, 0x83, 0, 0, 0, 0]); // cmp ebx, 8; jae auth_recv_done
    let auth_recv_done_patch = code.len() - 4;
    code.extend_from_slice(&[0x4C, 0x89, 0xF1]); // mov rcx, r14
    code.extend_from_slice(&[0x48, 0x8D, 0x94, 0x1C, 0x40, 0x02, 0x00, 0x00]); // lea rdx, [rsp + rbx + 576]
    code.extend_from_slice(&[0x41, 0xB8, 8, 0, 0, 0]); // mov r8d, 8
    code.extend_from_slice(&[0x41, 0x29, 0xD8]); // sub r8d, ebx
    code.extend_from_slice(&[0x45, 0x31, 0xC9]); // xor r9d, r9d
    code.extend_from_slice(&[0xFF, 0x15, 0, 0, 0, 0]);
    win_iat_patches.push((code.len() - 4, WinImportKind::Recv));
    code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x8E, 0, 0, 0, 0]); // test eax, eax; jle reject_conn
    reject_conn_patches.push(code.len() - 4);
    code.extend_from_slice(&[0x01, 0xC3, 0xE9, 0, 0, 0, 0]); // add ebx, eax; jmp auth_recv_loop
    let auth_recv_back = code.len() - 4;
    patch_rel32_local(&mut code, auth_recv_back, auth_recv_loop)?;

    let auth_recv_done_pos = code.len();
    patch_rel32_local(&mut code, auth_recv_done_patch, auth_recv_done_pos)?;
    code.extend_from_slice(&[0x48, 0x8B, 0x84, 0x24, 0x40, 0x02, 0x00, 0x00]); // mov rax, [rsp + 576]
    code.extend_from_slice(&[0x48, 0x3B, 0x05, 0, 0, 0, 0]); // cmp rax, [rip + FfiBridgeSessionToken]
    win_data_patches.push((code.len() - 4, WinDataKind::FfiBridgeSessionToken));
    code.extend_from_slice(&[0x0F, 0x85, 0, 0, 0, 0]); // jne reject_conn
    reject_conn_patches.push(code.len() - 4);

    // 8d. Reset SO_RCVTIMEO = 0 so authenticated idle worker threads do not time out.
    code.extend_from_slice(&[0xC7, 0x84, 0x24, 0x48, 0x02, 0x00, 0x00, 0, 0, 0, 0]); // dword [rsp+584] = 0
    code.extend_from_slice(&[0x4C, 0x89, 0xF1]); // mov rcx, r14
    code.extend_from_slice(&[0xBA]);
    code.extend_from_slice(&WIN_SOL_SOCKET.to_le_bytes());
    code.extend_from_slice(&[0x41, 0xB8]);
    code.extend_from_slice(&WIN_SO_RCVTIMEO.to_le_bytes());
    code.extend_from_slice(&[0x4C, 0x8D, 0x8C, 0x24, 0x48, 0x02, 0x00, 0x00]); // lea r9, [rsp+584]
    code.extend_from_slice(&[0x48, 0xC7, 0x44, 0x24, 0x20, 4, 0, 0, 0]); // [rsp+32] = 4
    code.extend_from_slice(&[0xFF, 0x15, 0, 0, 0, 0]);
    win_iat_patches.push((code.len() - 4, WinImportKind::Setsockopt));
    code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x85, 0, 0, 0, 0]); // test eax, eax; jnz reject_conn
    reject_conn_patches.push(code.len() - 4);

    // 8e. Spawn authenticated per-connection worker thread.
    code.extend_from_slice(&[0x31, 0xC9, 0x31, 0xD2]); // rcx=NULL, rdx=0
    code.extend_from_slice(&[0x4C, 0x8D, 0x05, 0, 0, 0, 0]); // lea r8, [rip + conn_thread_fn]
    let conn_fn_lea_patch = code.len() - 4;
    code.extend_from_slice(&[0x4D, 0x89, 0xF1]); // mov r9, r14 (conn_sock)
    code.extend_from_slice(&[0x48, 0xC7, 0x44, 0x24, 0x20, 0, 0, 0, 0]); // dwCreationFlags = 0
    code.extend_from_slice(&[0x48, 0xC7, 0x44, 0x24, 0x28, 0, 0, 0, 0]); // lpThreadId = NULL
    code.extend_from_slice(&[0xFF, 0x15, 0, 0, 0, 0]);
    win_iat_patches.push((code.len() - 4, WinImportKind::CreateThread));
    code.extend_from_slice(&[0x48, 0x85, 0xC0, 0x0F, 0x84, 0, 0, 0, 0]); // jz reject_conn
    reject_conn_patches.push(code.len() - 4);
    code.extend_from_slice(&[0x48, 0x89, 0xC1]); // mov rcx, rax
    code.extend_from_slice(&[0xFF, 0x15, 0, 0, 0, 0]);
    win_iat_patches.push((code.len() - 4, WinImportKind::CloseHandle));
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    let acc_back1 = code.len() - 4;
    patch_rel32_local(&mut code, acc_back1, accept_loop)?;

    // Reject path: release atomic slot, close socket, continue accepting.
    let reject_conn_pos = code.len();
    for p in reject_conn_patches {
        patch_rel32_local(&mut code, p, reject_conn_pos)?;
    }
    code.extend_from_slice(&[0xF0, 0xFF, 0x0D, 0, 0, 0, 0]); // lock dec dword ptr [rip + FfiBridgeActiveConns]
    win_data_patches.push((code.len() - 4, WinDataKind::FfiBridgeActiveConns));
    code.extend_from_slice(&[0x4C, 0x89, 0xF1]); // mov rcx, r14
    code.extend_from_slice(&[0xFF, 0x15, 0, 0, 0, 0]);
    win_iat_patches.push((code.len() - 4, WinImportKind::Closesocket));
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    let acc_back2 = code.len() - 4;
    patch_rel32_local(&mut code, acc_back2, accept_loop)?;

    // Helper: hex_nibble(eax = UTF-16 char) -> eax in 0..=15 or -1.
    let hex_nibble_pos = code.len();
    patch_rel32_local(&mut code, hex_call_1, hex_nibble_pos)?;
    patch_rel32_local(&mut code, hex_call_2, hex_nibble_pos)?;
    // '0'..='9'
    code.extend_from_slice(&[
        0x8D, 0x50, 0xD0, 0x83, 0xFA, 0x09, 0x77, 0x03, 0x89, 0xD0, 0xC3,
    ]);
    // 'a'..='f'
    code.extend_from_slice(&[
        0x8D, 0x50, 0x9F, 0x83, 0xFA, 0x05, 0x77, 0x04, 0x8D, 0x42, 0x0A, 0xC3,
    ]);
    // 'A'..='F'
    code.extend_from_slice(&[
        0x8D, 0x50, 0xBF, 0x83, 0xFA, 0x05, 0x77, 0x04, 0x8D, 0x42, 0x0A, 0xC3,
    ]);
    code.extend_from_slice(&[0xB8, 0xFF, 0xFF, 0xFF, 0xFF, 0xC3]); // mov eax, -1; ret

    // Per-connection worker thread: `DWORD WINAPI conn_thread_fn(LPVOID conn_sock)`.
    while (code.len() & 15) != 0 {
        code.push(0x90);
    }
    let conn_fn_pos = code.len();
    patch_rel32_local(&mut code, conn_fn_lea_patch, conn_fn_pos)?;
    // Push all 8 Win64 non-volatile GPRs (64B) + sub rsp, 40 -> (8 + 64 + 40 = 112 = 7*16 -> rsp % 16 == 0).
    code.extend_from_slice(&[
        0x53, 0x55, 0x57, 0x56, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57,
    ]);
    code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x28]); // sub rsp, 40 (32B shadow + 8B align)
    code.extend_from_slice(&[0x48, 0x89, 0xCB]); // mov rbx, rcx (conn_sock)

    // Allocate 4096-byte per-thread state page via VirtualAlloc -> r15.
    code.extend_from_slice(&[0x31, 0xC9]); // NULL
    code.extend_from_slice(&[0xBA, 0x00, 0x10, 0x00, 0x00]); // 4096
    code.extend_from_slice(&[0x41, 0xB8]);
    code.extend_from_slice(&WIN_MEM_COMMIT_RESERVE.to_le_bytes());
    code.extend_from_slice(&[0x41, 0xB9]);
    code.extend_from_slice(&WIN_PAGE_READWRITE.to_le_bytes());
    code.extend_from_slice(&[0xFF, 0x15, 0, 0, 0, 0]);
    win_iat_patches.push((code.len() - 4, WinImportKind::VirtualAlloc));
    code.extend_from_slice(&[0x48, 0x85, 0xC0, 0x0F, 0x84, 0, 0, 0, 0]); // jz conn_alloc_fail
    let conn_alloc_fail_patch = code.len() - 4;
    code.extend_from_slice(&[0x49, 0x89, 0xC7]); // mov r15, rax
    code.extend_from_slice(&[0x49, 0x89, 0x9F, 224, 0, 0, 0]); // mov [r15 + 224], rbx (conn_sock)

    // main_loop: session token was already authenticated synchronously in `accept_loop`.
    // Read 64-byte request header into `[r15 + 0..64]`.
    let main_loop_pos = code.len();
    code.extend_from_slice(&[0x4C, 0x89, 0xFF]); // mov rdi, r15
    code.extend_from_slice(&[0xBE, 64, 0, 0, 0]); // mov esi, 64
    code.extend_from_slice(&[0xE8, 0, 0, 0, 0]);
    read_exact_calls.push(code.len() - 4);
    code.extend_from_slice(&[0x48, 0x83, 0xF8, 0x01, 0x0F, 0x85, 0, 0, 0, 0]);
    conn_cleanup_patches.push(code.len() - 4);

    // r12 = u16 [r15 + 0] (ffi_id)
    code.extend_from_slice(&[0x45, 0x0F, 0xB7, 0x27]); // movzx r12d, word ptr [r15]
    code.extend_from_slice(&[0x49, 0x81, 0xFC, 0xFF, 0xFF, 0x00, 0x00, 0x75, 0x0C]); // cmp r12, 0xFFFF; jne +12
                                                                                     // ExitProcess(0) (12B: xor ecx,ecx (2) + call [rip+ExitProcess] (6) + ud2 (2) + nop (2))
    code.extend_from_slice(&[0x31, 0xC9]);
    code.extend_from_slice(&[0xFF, 0x15, 0, 0, 0, 0]);
    win_iat_patches.push((code.len() - 4, WinImportKind::ExitProcess));
    code.extend_from_slice(&[0x0F, 0x0B, 0x90, 0x90]);

    let import_count = ffi_meta.imports.len();
    code.extend_from_slice(&[0x48, 0xB8]);
    code.extend_from_slice(&(import_count as u64).to_le_bytes());
    code.extend_from_slice(&[0x49, 0x39, 0xC4, 0x0F, 0x83, 0, 0, 0, 0]); // cmp r12, rax; jae err_exit
    err_exit_patches.push(code.len() - 4);

    // Prepare 6 arguments (`r13 = 0..6`): exact same layout as Linux bridge (`[r15+64..112]` resolved_args,
    // `[r15+112..208]` 6 x (base, cap) cached VirtualAlloc slots, `[r15+208]` ret_val, `[r15+216]` dummy_empty).
    code.extend_from_slice(&[0x45, 0x31, 0xED]); // xor r13d, r13d
    let arg_loop_pos = code.len();
    code.extend_from_slice(&[0x49, 0x83, 0xFD, 6, 0x0F, 0x83, 0, 0, 0, 0]);
    let arg_loop_done_patch = code.len() - 4;
    code.extend_from_slice(&[0x43, 0x0F, 0xB6, 0x44, 0x2F, 0x02]); // movzx eax, [r15 + r13 + 2]
    code.extend_from_slice(&[0x4B, 0x8B, 0x5C, 0xEF, 0x08]); // mov rbx, [r15 + r13*8 + 8]

    // Case 0: scalar or NULL
    code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x85, 0, 0, 0, 0]);
    let not_k0 = code.len() - 4;
    code.extend_from_slice(&[0x4B, 0x89, 0x5C, 0xEF, 0x40, 0xE9, 0, 0, 0, 0]);
    let next_arg0 = code.len() - 4;

    // Case 1: empty slice
    let not_k0_pos = code.len();
    patch_rel32_local(&mut code, not_k0, not_k0_pos)?;
    code.extend_from_slice(&[0x83, 0xF8, 1, 0x0F, 0x85, 0, 0, 0, 0]);
    let kbuf_patch = code.len() - 4;
    code.extend_from_slice(&[0x49, 0x8D, 0x87, 216, 0, 0, 0]); // lea rax, [r15 + 216]
    code.extend_from_slice(&[0x4B, 0x89, 0x44, 0xEF, 0x40, 0xE9, 0, 0, 0, 0]);
    let next_arg1 = code.len() - 4;

    // Case 2 or 3: buffer payload of `rbx` bytes
    let kbuf_pos = code.len();
    patch_rel32_local(&mut code, kbuf_patch, kbuf_pos)?;
    code.extend_from_slice(&[
        0x4D, 0x89, 0xEE, 0x49, 0xC1, 0xE6, 4, 0x4D, 0x01, 0xFE, 0x49, 0x83, 0xC6, 112,
    ]); // r14 = r15 + 112 + r13*16
    code.extend_from_slice(&[0x49, 0x8B, 0x3E, 0x49, 0x8B, 0x76, 0x08]); // rdi=[r14], rsi=[r14+8]
    code.extend_from_slice(&[0x48, 0x39, 0xF3, 0x0F, 0x86, 0, 0, 0, 0]); // cmp rbx, rsi; jbe reuse
    let reuse_patch = code.len() - 4;
    code.extend_from_slice(&[0x48, 0x85, 0xF6, 0x0F, 0x84, 0, 0, 0, 0]); // test rsi, rsi; jz skip_free
    let skip_free_patch = code.len() - 4;
    code.extend_from_slice(&[0x48, 0x89, 0xF9, 0x31, 0xD2]); // mov rcx, rdi; xor edx, edx
    code.extend_from_slice(&[0x41, 0xB8]);
    code.extend_from_slice(&WIN_MEM_RELEASE.to_le_bytes());
    code.extend_from_slice(&[0xFF, 0x15, 0, 0, 0, 0]);
    win_iat_patches.push((code.len() - 4, WinImportKind::VirtualFree));
    code.extend_from_slice(&[0x31, 0xC0, 0x49, 0x89, 0x06, 0x49, 0x89, 0x46, 0x08]);
    let skip_free_pos = code.len();
    patch_rel32_local(&mut code, skip_free_patch, skip_free_pos)?;

    // Align rbx up to 4096 -> rsi -> VirtualAlloc
    code.extend_from_slice(&[
        0x48, 0x89, 0xDE, 0x48, 0x81, 0xC6, 0xFF, 0x0F, 0, 0, 0x0F, 0x82, 0, 0, 0, 0,
    ]);
    conn_cleanup_patches.push(code.len() - 4);
    code.extend_from_slice(&[
        0x48, 0x81, 0xE6, 0x00, 0xF0, 0xFF, 0xFF, 0x48, 0x85, 0xF6, 0x0F, 0x84, 0, 0, 0, 0,
    ]);
    conn_cleanup_patches.push(code.len() - 4);
    code.extend_from_slice(&[0x49, 0x89, 0x76, 0x08]); // [r14+8] = cap
    code.extend_from_slice(&[0x31, 0xC9, 0x48, 0x89, 0xF2]); // rcx=NULL, rdx=cap
    code.extend_from_slice(&[0x41, 0xB8]);
    code.extend_from_slice(&WIN_MEM_COMMIT_RESERVE.to_le_bytes());
    code.extend_from_slice(&[0x41, 0xB9]);
    code.extend_from_slice(&WIN_PAGE_READWRITE.to_le_bytes());
    code.extend_from_slice(&[0xFF, 0x15, 0, 0, 0, 0]);
    win_iat_patches.push((code.len() - 4, WinImportKind::VirtualAlloc));
    code.extend_from_slice(&[0x48, 0x85, 0xC0, 0x0F, 0x84, 0, 0, 0, 0]);
    conn_cleanup_patches.push(code.len() - 4);
    code.extend_from_slice(&[0x49, 0x89, 0x06, 0x48, 0x89, 0xC7]); // [r14]=rax, rdi=rax

    let reuse_pos = code.len();
    patch_rel32_local(&mut code, reuse_patch, reuse_pos)?;
    code.extend_from_slice(&[0x4B, 0x89, 0x7C, 0xEF, 0x40]); // resolved_args[r13] = rdi
    code.extend_from_slice(&[0x48, 0x89, 0xDE, 0xE8, 0, 0, 0, 0]); // mov rsi, rbx; call read_exact
    read_exact_calls.push(code.len() - 4);
    code.extend_from_slice(&[0x48, 0x83, 0xF8, 0x01, 0x0F, 0x85, 0, 0, 0, 0]);
    conn_cleanup_patches.push(code.len() - 4);

    let next_arg_pos = code.len();
    patch_rel32_local(&mut code, next_arg0, next_arg_pos)?;
    patch_rel32_local(&mut code, next_arg1, next_arg_pos)?;
    code.extend_from_slice(&[0x49, 0xFF, 0xC5, 0xE9, 0, 0, 0, 0]);
    let arg_back = code.len() - 4;
    patch_rel32_local(&mut code, arg_back, arg_loop_pos)?;

    let arg_done_pos = code.len();
    patch_rel32_local(&mut code, arg_loop_done_patch, arg_done_pos)?;

    // Dispatch C call via PC-relative stub table (`r12 = ffi_id`).
    code.extend_from_slice(&[0x48, 0x8D, 0x0D, 0, 0, 0, 0]); // lea rcx, [rip + table]
    let table_lea_patch = code.len() - 4;
    code.extend_from_slice(&[0x4A, 0x63, 0x14, 0xA1, 0x48, 0x01, 0xD1, 0xFF, 0xD1]); // movsxd rdx, [rcx+r12*4]; add rcx, rdx; call rcx

    // Write 8-byte return value at [r15 + 208].
    code.extend_from_slice(&[0x49, 0x89, 0x87, 208, 0, 0, 0]);
    code.extend_from_slice(&[0x49, 0x8D, 0xBF, 208, 0, 0, 0]); // rdi = r15 + 208
    code.extend_from_slice(&[0xBE, 8, 0, 0, 0, 0xE8, 0, 0, 0, 0]); // mov esi, 8; call write_all
    write_all_calls.push(code.len() - 4);
    code.extend_from_slice(&[0x48, 0x85, 0xC0, 0x0F, 0x84, 0, 0, 0, 0]);
    conn_cleanup_patches.push(code.len() - 4);

    // Writeback PtrMut (arg_kinds[r13] == 3).
    code.extend_from_slice(&[0x45, 0x31, 0xED]);
    let wb_loop = code.len();
    code.extend_from_slice(&[0x49, 0x83, 0xFD, 6, 0x0F, 0x83, 0, 0, 0, 0]);
    let wb_done_patch = code.len() - 4;
    code.extend_from_slice(&[0x43, 0x0F, 0xB6, 0x44, 0x2F, 0x02]);
    code.extend_from_slice(&[0x83, 0xF8, 3, 0x0F, 0x85, 0, 0, 0, 0]);
    let wb_next_patch = code.len() - 4;
    code.extend_from_slice(&[0x4B, 0x8B, 0x7C, 0xEF, 0x40, 0x4B, 0x8B, 0x74, 0xEF, 0x08]);
    code.extend_from_slice(&[0xE8, 0, 0, 0, 0]);
    write_all_calls.push(code.len() - 4);
    code.extend_from_slice(&[0x48, 0x85, 0xC0, 0x0F, 0x84, 0, 0, 0, 0]);
    conn_cleanup_patches.push(code.len() - 4);
    let wb_next_pos = code.len();
    patch_rel32_local(&mut code, wb_next_patch, wb_next_pos)?;
    code.extend_from_slice(&[0x49, 0xFF, 0xC5, 0xE9, 0, 0, 0, 0]);
    let wb_back = code.len() - 4;
    patch_rel32_local(&mut code, wb_back, wb_loop)?;

    let wb_done_pos = code.len();
    patch_rel32_local(&mut code, wb_done_patch, wb_done_pos)?;
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    let main_back = code.len() - 4;
    patch_rel32_local(&mut code, main_back, main_loop_pos)?;

    // Connection cleanup: VirtualFree cached buffers, closesocket, VirtualFree state page, return 0.
    let conn_cleanup_pos = code.len();
    for p in conn_cleanup_patches {
        patch_rel32_local(&mut code, p, conn_cleanup_pos)?;
    }
    code.extend_from_slice(&[0x45, 0x31, 0xED]);
    let cl_loop = code.len();
    code.extend_from_slice(&[0x49, 0x83, 0xFD, 6, 0x0F, 0x83, 0, 0, 0, 0]);
    let cl_done_patch = code.len() - 4;
    code.extend_from_slice(&[
        0x4D, 0x89, 0xEE, 0x49, 0xC1, 0xE6, 4, 0x4D, 0x01, 0xFE, 0x49, 0x83, 0xC6, 112,
    ]);
    code.extend_from_slice(&[
        0x49, 0x8B, 0x4E, 0x00, 0x48, 0x85, 0xC9, 0x0F, 0x84, 0, 0, 0, 0,
    ]);
    let cl_skip = code.len() - 4;
    code.extend_from_slice(&[0x31, 0xD2, 0x41, 0xB8]);
    code.extend_from_slice(&WIN_MEM_RELEASE.to_le_bytes());
    code.extend_from_slice(&[0xFF, 0x15, 0, 0, 0, 0]);
    win_iat_patches.push((code.len() - 4, WinImportKind::VirtualFree));
    let cl_skip_pos = code.len();
    patch_rel32_local(&mut code, cl_skip, cl_skip_pos)?;
    code.extend_from_slice(&[0x49, 0xFF, 0xC5, 0xE9, 0, 0, 0, 0]);
    let cl_back = code.len() - 4;
    patch_rel32_local(&mut code, cl_back, cl_loop)?;

    let cl_done_pos = code.len();
    patch_rel32_local(&mut code, cl_done_patch, cl_done_pos)?;
    code.extend_from_slice(&[0x49, 0x8B, 0x8F, 224, 0, 0, 0]); // rcx = conn_sock
    code.extend_from_slice(&[0xFF, 0x15, 0, 0, 0, 0]);
    win_iat_patches.push((code.len() - 4, WinImportKind::Closesocket));
    code.extend_from_slice(&[0x4C, 0x89, 0xF9, 0x31, 0xD2, 0x41, 0xB8]);
    code.extend_from_slice(&WIN_MEM_RELEASE.to_le_bytes());
    code.extend_from_slice(&[0xFF, 0x15, 0, 0, 0, 0]);
    win_iat_patches.push((code.len() - 4, WinImportKind::VirtualFree));
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    let conn_ret_patch = code.len() - 4;

    let conn_alloc_fail_pos = code.len();
    patch_rel32_local(&mut code, conn_alloc_fail_patch, conn_alloc_fail_pos)?;
    code.extend_from_slice(&[0x48, 0x89, 0xD9]); // mov rcx, rbx
    code.extend_from_slice(&[0xFF, 0x15, 0, 0, 0, 0]);
    win_iat_patches.push((code.len() - 4, WinImportKind::Closesocket));

    let conn_ret_pos = code.len();
    patch_rel32_local(&mut code, conn_ret_patch, conn_ret_pos)?;
    code.extend_from_slice(&[0xF0, 0xFF, 0x0D, 0, 0, 0, 0]); // lock dec dword ptr [rip + FfiBridgeActiveConns]
    win_data_patches.push((code.len() - 4, WinDataKind::FfiBridgeActiveConns));
    code.extend_from_slice(&[0x48, 0x83, 0xC4, 0x28]);
    code.extend_from_slice(&[
        0x41, 0x5F, 0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0x5E, 0x5F, 0x5D, 0x5B, 0x31, 0xC0, 0xC3,
    ]);

    // Fatal error exit (79).
    let err_exit_pos = code.len();
    for p in err_exit_patches {
        patch_rel32_local(&mut code, p, err_exit_pos)?;
    }
    code.extend_from_slice(&[
        0xB9, 79, 0, 0, 0, 0x48, 0x83, 0xE4, 0xF0, 0x48, 0x83, 0xEC, 0x20,
    ]);
    code.extend_from_slice(&[0xFF, 0x15, 0, 0, 0, 0, 0x0F, 0x0B]);
    win_iat_patches.push((code.len() - 6, WinImportKind::ExitProcess));

    // Helper: read_exact(rdi=buf, rsi=len) -> rax (0 = EOF at byte 0, 1 = OK, -1 = err).
    // Uses Winsock recv(conn_sock, ptr, min(rem, 0x7FFF_0000), 0).
    while (code.len() & 15) != 0 {
        code.push(0x90);
    }
    let read_exact_pos = code.len();
    for p in read_exact_calls {
        patch_rel32_local(&mut code, p, read_exact_pos)?;
    }
    code.extend_from_slice(&[0x53, 0x57, 0x56, 0x48, 0x83, 0xEC, 0x20]); // 3 pushes (24B)+8+32=64 -> aligned!
    code.extend_from_slice(&[0x31, 0xDB]); // xor ebx, ebx (got = 0)
    let rd_loop = code.len();
    code.extend_from_slice(&[0x48, 0x39, 0xF3, 0x0F, 0x83, 0, 0, 0, 0]); // cmp rbx, rsi; jae rd_ok
    let rd_ok_patch = code.len() - 4;
    code.extend_from_slice(&[0x49, 0x8B, 0x8F, 224, 0, 0, 0]); // rcx = conn_sock
    code.extend_from_slice(&[0x48, 0x8D, 0x14, 0x1F]); // rdx = rdi + rbx
    code.extend_from_slice(&[0x49, 0x89, 0xF0, 0x49, 0x29, 0xD8]); // r8 = rsi - rbx
    code.extend_from_slice(&[
        0x49, 0x81, 0xF8, 0x00, 0x00, 0xFF, 0x7F, 0x76, 0x06, 0x41, 0xB8, 0x00, 0x00, 0xFF, 0x7F,
    ]);
    code.extend_from_slice(&[0x45, 0x31, 0xC9]); // r9d = 0 (flags)
    code.extend_from_slice(&[0xFF, 0x15, 0, 0, 0, 0]);
    win_iat_patches.push((code.len() - 4, WinImportKind::Recv));
    code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x8F, 0, 0, 0, 0]); // test eax, eax; jg rd_adv
    let rd_adv_patch = code.len() - 4;
    code.extend_from_slice(&[0x0F, 0x88, 0, 0, 0, 0]); // js rd_err
    let rd_err_patch = code.len() - 4;
    // eax == 0 (EOF): if rbx == 0 return 0 else return -1
    code.extend_from_slice(&[0x48, 0x85, 0xDB, 0x0F, 0x85, 0, 0, 0, 0]);
    let rd_err_patch2 = code.len() - 4;
    code.extend_from_slice(&[0x31, 0xC0, 0x48, 0x83, 0xC4, 0x20, 0x5E, 0x5F, 0x5B, 0xC3]);

    let rd_adv_pos = code.len();
    patch_rel32_local(&mut code, rd_adv_patch, rd_adv_pos)?;
    code.extend_from_slice(&[0x48, 0x63, 0xC0, 0x48, 0x01, 0xC3, 0xE9, 0, 0, 0, 0]);
    let rd_back = code.len() - 4;
    patch_rel32_local(&mut code, rd_back, rd_loop)?;

    let rd_ok_pos = code.len();
    patch_rel32_local(&mut code, rd_ok_patch, rd_ok_pos)?;
    code.extend_from_slice(&[
        0xB8, 1, 0, 0, 0, 0x48, 0x83, 0xC4, 0x20, 0x5E, 0x5F, 0x5B, 0xC3,
    ]);

    let rd_err_pos = code.len();
    patch_rel32_local(&mut code, rd_err_patch, rd_err_pos)?;
    patch_rel32_local(&mut code, rd_err_patch2, rd_err_pos)?;
    code.extend_from_slice(&[
        0x48, 0xC7, 0xC0, 0xFF, 0xFF, 0xFF, 0xFF, 0x48, 0x83, 0xC4, 0x20, 0x5E, 0x5F, 0x5B, 0xC3,
    ]);

    // Helper: write_all(rdi=buf, rsi=len) -> rax (1 = OK, 0 = err).
    while (code.len() & 15) != 0 {
        code.push(0x90);
    }
    let write_all_pos = code.len();
    for p in write_all_calls {
        patch_rel32_local(&mut code, p, write_all_pos)?;
    }
    code.extend_from_slice(&[0x53, 0x57, 0x56, 0x48, 0x83, 0xEC, 0x20]);
    code.extend_from_slice(&[0x31, 0xDB]);
    let wr_loop = code.len();
    code.extend_from_slice(&[0x48, 0x39, 0xF3, 0x0F, 0x83, 0, 0, 0, 0]);
    let wr_ok_patch = code.len() - 4;
    code.extend_from_slice(&[0x49, 0x8B, 0x8F, 224, 0, 0, 0]); // rcx = conn_sock
    code.extend_from_slice(&[0x48, 0x8D, 0x14, 0x1F]); // rdx = rdi + rbx
    code.extend_from_slice(&[0x49, 0x89, 0xF0, 0x49, 0x29, 0xD8]); // r8 = rsi - rbx
    code.extend_from_slice(&[
        0x49, 0x81, 0xF8, 0x00, 0x00, 0xFF, 0x7F, 0x76, 0x06, 0x41, 0xB8, 0x00, 0x00, 0xFF, 0x7F,
    ]);
    code.extend_from_slice(&[0x45, 0x31, 0xC9]); // r9d = 0
    code.extend_from_slice(&[0xFF, 0x15, 0, 0, 0, 0]);
    win_iat_patches.push((code.len() - 4, WinImportKind::Send));
    code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x8E, 0, 0, 0, 0]); // test eax, eax; jle wr_err
    let wr_err_patch = code.len() - 4;
    code.extend_from_slice(&[0x48, 0x63, 0xC0, 0x48, 0x01, 0xC3, 0xE9, 0, 0, 0, 0]);
    let wr_back = code.len() - 4;
    patch_rel32_local(&mut code, wr_back, wr_loop)?;

    let wr_ok_pos = code.len();
    patch_rel32_local(&mut code, wr_ok_patch, wr_ok_pos)?;
    code.extend_from_slice(&[
        0xB8, 1, 0, 0, 0, 0x48, 0x83, 0xC4, 0x20, 0x5E, 0x5F, 0x5B, 0xC3,
    ]);

    let wr_err_pos = code.len();
    patch_rel32_local(&mut code, wr_err_patch, wr_err_pos)?;
    code.extend_from_slice(&[0x31, 0xC0, 0x48, 0x83, 0xC4, 0x20, 0x5E, 0x5F, 0x5B, 0xC3]);

    // Per-import Win64 ABI dispatch stubs (`0..import_count`).
    let mut stub_offsets: Vec<usize> = Vec::with_capacity(import_count);
    for (idx, imp) in ffi_meta.imports.iter().enumerate() {
        while (code.len() & 15) != 0 {
            code.push(0x90);
        }
        stub_offsets.push(code.len());
        // Entry rsp % 16 == 8 -> sub rsp, 56 -> rsp % 16 == 0!
        // [rsp+0..32) shadow space, [rsp+32] arg4, [rsp+40] arg5, [rsp+48] pad
        code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x38]);
        let arity = usize::from(imp.arity);
        // Load stack args 4, 5 first (using rax).
        if arity >= 5 {
            code.extend_from_slice(&[0x49, 0x8B, 0x47, 64 + 32]); // mov rax, [r15 + 96]
            code.extend_from_slice(&[0x48, 0x89, 0x44, 0x24, 0x20]); // mov [rsp + 32], rax
        }
        if arity >= 6 {
            code.extend_from_slice(&[0x49, 0x8B, 0x47, 64 + 40]); // mov rax, [r15 + 104]
            code.extend_from_slice(&[0x48, 0x89, 0x44, 0x24, 0x28]); // mov [rsp + 40], rax
        }
        // Load register args 0..min(arity, 4) into (rcx/xmm0, rdx/xmm1, r8/xmm2, r9/xmm3).
        for i in 0..arity.min(4) {
            let off = u8::try_from(64 + i * 8).unwrap_or(64);
            let is_f64 = imp.params.get(i).copied() == Some(FfiParamKind::F64);
            match i {
                0 => {
                    code.extend_from_slice(&[0x49, 0x8B, 0x4F, off]); // mov rcx, [r15 + off]
                    if is_f64 {
                        code.extend_from_slice(&[0x66, 0x48, 0x0F, 0x6E, 0xC1]);
                        // movq xmm0, rcx
                    }
                }
                1 => {
                    code.extend_from_slice(&[0x49, 0x8B, 0x57, off]); // mov rdx, [r15 + off]
                    if is_f64 {
                        code.extend_from_slice(&[0x66, 0x48, 0x0F, 0x6E, 0xCA]);
                        // movq xmm1, rdx
                    }
                }
                2 => {
                    code.extend_from_slice(&[0x4D, 0x8B, 0x47, off]); // mov r8, [r15 + off]
                    if is_f64 {
                        code.extend_from_slice(&[0x66, 0x49, 0x0F, 0x6E, 0xD0]);
                        // movq xmm2, r8
                    }
                }
                _ => {
                    code.extend_from_slice(&[0x4D, 0x8B, 0x4F, off]); // mov r9, [r15 + off]
                    if is_f64 {
                        code.extend_from_slice(&[0x66, 0x49, 0x0F, 0x6E, 0xD9]);
                        // movq xmm3, r9
                    }
                }
            }
        }
        let ffi_id = u16::try_from(idx)
            .map_err(|_e| AotError::UnsupportedGraph("PE32+ bridge FFI ID exceeds u16"))?;
        code.extend_from_slice(&[0xFF, 0x15, 0, 0, 0, 0]);
        got_patches.push((code.len() - 4, ffi_id));
        match imp.ret {
            FfiRetKind::Void => code.extend_from_slice(&[0x31, 0xC0]),
            FfiRetKind::I64 => {}
            FfiRetKind::F64 => code.extend_from_slice(&[0x66, 0x48, 0x0F, 0x7E, 0xC0]), // movq rax, xmm0
        }
        code.extend_from_slice(&[0x48, 0x83, 0xC4, 0x38, 0xC3]); // add rsp, 56; ret
    }

    // PC-relative i32 dispatch table.
    while (code.len() & 3) != 0 {
        code.push(0x00);
    }
    let table_pos = code.len();
    patch_rel32_local(&mut code, table_lea_patch, table_pos)?;
    for stub_off in stub_offsets {
        let rel = i32::try_from(
            i64::try_from(stub_off).unwrap_or(0) - i64::try_from(table_pos).unwrap_or(0),
        )
        .map_err(|_e| AotError::UnsupportedGraph("PE32+ bridge dispatch offset overflow"))?;
        code.extend_from_slice(&rel.to_le_bytes());
    }

    build_pe64_image(Pe64BuildInput {
        text_code: code,
        entry_point_text_offset: 0,
        const_data: &[],
        rodata_patches: &[],
        ffi_meta,
        got_patches: &got_patches,
        win_iat_patches: &win_iat_patches,
        win_data_patches: &win_data_patches,
        exports: None,
    })
}
