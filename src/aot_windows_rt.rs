//! Windows x64 (`AotTarget::X86_64Windows`) Out-of-Line Runtime Machine-Code Subroutines:
//! Win32 Memory/Files/Clock/CPU/Threads, `WaitOnAddress` MPMC Channels, Loopback UDP `Eventfd`,
//! and Winsock2 / `WSAPoll` Readiness Runtime.
//!
//! Every subroutine in this module is emitted at most once at the tail of `.text` (only when
//! actually referenced) and invoked via a 5-byte `call rel32`, strictly obeying the Microsoft
//! Win64 x64 ABI (16-byte stack alignment before `call`, 32-byte shadow space, non-volatile
//! preservation) and emitting zero raw Linux `syscall` (`0F 05`) instructions.

use crate::aot::{
    AotError, AOT_EXIT_REGION_OOM, SC_PATH_SCRATCH_OFF, SC_SYS_ARG0_OFF, SC_SYS_ARG3_OFF,
    SC_VFD_BASE_OFF,
};
use crate::aot_windows::{
    emit_win32_err_to_neg_errno_stub, emit_win64_iat_call, emit_win_ensure_sqlite_init_stub,
    emit_win_ensure_wsa_stub, emit_win_init_argv_stub, WinDataKind, WinImportKind, WIN_AF_INET,
    WIN_AF_INET6, WIN_CP_UTF8, WIN_EPOLL_ENTRY_BYTES, WIN_EPOLL_MAX_ENTRIES, WIN_EPOLL_TABLE_BYTES,
    WIN_FILETIME_UNIX_EPOCH_TICKS, WIN_FILE_APPEND_DATA, WIN_FILE_ATTRIBUTE_DIRECTORY,
    WIN_FILE_ATTRIBUTE_NORMAL, WIN_FILE_ATTRIBUTE_REPARSE_POINT, WIN_FILE_FLAG_BACKUP_SEMANTICS,
    WIN_FILE_READ_ATTRIBUTES, WIN_FILE_SHARE_ALL, WIN_FIONBIO, WIN_GENERIC_READ, WIN_GENERIC_WRITE,
    WIN_IPPROTO_TCP, WIN_MB_ERR_INVALID_CHARS, WIN_MEM_COMMIT_RESERVE, WIN_MEM_RELEASE,
    WIN_PAGE_NOACCESS, WIN_PAGE_READWRITE, WIN_POLLERR, WIN_POLLHUP, WIN_POLLNVAL, WIN_POLLRDBAND,
    WIN_POLLRDNORM, WIN_POLLWRNORM, WIN_REUSEPORT_GROUPS_OFF, WIN_REUSEPORT_GROUP_BYTES,
    WIN_REUSEPORT_MAX_GROUPS, WIN_RP_GRP_LISTENING, WIN_RP_GRP_NONBLOCK, WIN_STD_ERROR_HANDLE,
    WIN_STD_INPUT_HANDLE, WIN_STD_OUTPUT_HANDLE, WIN_SYNCHRONIZE, WIN_TCP_NODELAY, WIN_VFD_IS_DIR,
    WIN_VFD_NONBLOCK, WIN_VFD_REUSEPORT, WIN_VFD_SLOT_BYTES, WIN_VFD_TCP_ACTIVE, WIN_VFD_TCP_BOUND,
    WIN_VFD_TCP_CONNECTED, WIN_VFD_TCP_CONNECTING, WIN_VFD_TCP_LISTENING, WIN_WPATH_SCRATCH_OFF,
};
use crate::bytecode::{
    ALLOWED_EPOLL_CREATE_FLAGS, ALLOWED_EPOLL_EVENTS, ALLOWED_EVENTFD_FLAGS, ALLOWED_SOCK_FLAGS,
    CAP_FS_READ, CAP_FS_WRITE, CAP_NET, CAP_STDIO, SYS_AF_INET, SYS_AF_INET6, SYS_AT_FDCWD,
    SYS_AT_SYMLINK_NOFOLLOW, SYS_CLOCK_MONOTONIC, SYS_CLOCK_REALTIME, SYS_EFD_NONBLOCK,
    SYS_EPOLLERR, SYS_EPOLLHUP, SYS_EPOLLIN, SYS_EPOLLOUT, SYS_EPOLL_CTL_ADD, SYS_EPOLL_CTL_DEL,
    SYS_EPOLL_CTL_MOD, SYS_O_APPEND, SYS_O_CREAT, SYS_O_DIRECTORY, SYS_O_EXCL, SYS_O_RDWR,
    SYS_O_TRUNC, SYS_SOCKOPT_REUSEADDR, SYS_SOCKOPT_REUSEPORT, SYS_SOCKOPT_TCP_NODELAY,
    SYS_SOCK_DGRAM, SYS_SOCK_NONBLOCK, SYS_SOCK_STREAM,
};

const VFD_MAX_FDS: i32 = 1024;
const VFD_KIND_MASK: u8 = 0x0F;
const VFD_KIND_FILE: u8 = 1;
const VFD_KIND_SOCKET: u8 = 2;
const VFD_KIND_EPOLL: u8 = 3;
const VFD_KIND_EVENTFD: u8 = 4;
const VFD_CAN_READ: u8 = 0x10;
const VFD_CAN_WRITE: u8 = 0x20;
const VFD_SOCK_IPV6: u8 = 0x40;
const VFD_SOCK_DGRAM: u8 = 0x80;
const VFD_TAG_CLAIMING: u32 = 0x8000_0000;

/// Catalog of out-of-line Windows x64 runtime helper stubs emitted at the tail of `.text`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum WinHelperStubKind {
    ExitProcess = 0,
    ErrToNegErrno = 1,
    EnsureWsa = 2,
    InitArgv = 3,
    AllocRwOrTrap = 4,
    FreeMem = 5,
    ProtectGuardPage = 6,
    StdoutWriteAll = 7,
    Utf8ToUtf16Path = 8,
    SysOpenAt = 9,
    SysRead = 10,
    SysWrite = 11,
    SysClose = 12,
    SysStatPath = 13,
    SysStatFd = 14,
    SysClockGettime = 15,
    SysCpuCount = 16,
    SysSocket = 17,
    SysSetsockopt = 18,
    SysBind = 19,
    SysConnect = 20,
    SysListen = 21,
    SysAccept = 22,
    SysGetsockname = 23,
    SysSendTo = 24,
    SysRecvFrom = 25,
    SysEpollCreate = 26,
    SysEpollCtl = 27,
    SysEpollWait = 28,
    SysEventfd = 29,
    ChanWakeupEventfd = 30,
    ChanWaitOnAddress = 31,
    ChanWakeByAddressAll = 32,
    EnsureSqliteInit = 33,
}

pub(crate) const WIN_HELPER_STUB_COUNT: usize = 34;

pub(crate) const ALL_WIN_HELPER_STUBS: [WinHelperStubKind; WIN_HELPER_STUB_COUNT] = [
    WinHelperStubKind::ExitProcess,
    WinHelperStubKind::ErrToNegErrno,
    WinHelperStubKind::EnsureWsa,
    WinHelperStubKind::InitArgv,
    WinHelperStubKind::AllocRwOrTrap,
    WinHelperStubKind::FreeMem,
    WinHelperStubKind::ProtectGuardPage,
    WinHelperStubKind::StdoutWriteAll,
    WinHelperStubKind::Utf8ToUtf16Path,
    WinHelperStubKind::SysOpenAt,
    WinHelperStubKind::SysRead,
    WinHelperStubKind::SysWrite,
    WinHelperStubKind::SysClose,
    WinHelperStubKind::SysStatPath,
    WinHelperStubKind::SysStatFd,
    WinHelperStubKind::SysClockGettime,
    WinHelperStubKind::SysCpuCount,
    WinHelperStubKind::SysSocket,
    WinHelperStubKind::SysSetsockopt,
    WinHelperStubKind::SysBind,
    WinHelperStubKind::SysConnect,
    WinHelperStubKind::SysListen,
    WinHelperStubKind::SysAccept,
    WinHelperStubKind::SysGetsockname,
    WinHelperStubKind::SysSendTo,
    WinHelperStubKind::SysRecvFrom,
    WinHelperStubKind::SysEpollCreate,
    WinHelperStubKind::SysEpollCtl,
    WinHelperStubKind::SysEpollWait,
    WinHelperStubKind::SysEventfd,
    WinHelperStubKind::ChanWakeupEventfd,
    WinHelperStubKind::ChanWaitOnAddress,
    WinHelperStubKind::ChanWakeByAddressAll,
    WinHelperStubKind::EnsureSqliteInit,
];

/// Patch lists accumulated while emitting Windows x64 runtime helpers.
pub(crate) struct WinStubPatchSink<'a> {
    pub(crate) iat: &'a mut Vec<(usize, WinImportKind)>,
    pub(crate) data: &'a mut Vec<(usize, WinDataKind)>,
    pub(crate) helper_calls: &'a mut Vec<(usize, WinHelperStubKind)>,
    pub(crate) exit_jumps: &'a mut Vec<usize>,
}

impl WinStubPatchSink<'_> {
    fn call_helper(&mut self, code: &mut Vec<u8>, kind: WinHelperStubKind) {
        code.extend_from_slice(&[0xE8, 0, 0, 0, 0]);
        self.helper_calls.push((code.len() - 4, kind));
    }

    fn call_iat(&mut self, code: &mut Vec<u8>, kind: WinImportKind) {
        emit_win64_iat_call(code, self.iat, kind);
    }

    fn call_iat_raw(&mut self, code: &mut Vec<u8>, kind: WinImportKind) {
        code.extend_from_slice(&[0xFF, 0x15, 0, 0, 0, 0]);
        self.iat.push((code.len() - 4, kind));
    }

    fn trap_exit(&mut self, code: &mut Vec<u8>, status: u32, shared_lib: bool) {
        code.push(0xBF);
        code.extend_from_slice(&status.to_le_bytes());
        if shared_lib {
            code.extend_from_slice(&[0x41, 0xFF, 0xA7]);
            code.extend_from_slice(&crate::aot::SC_LANDING_IP_OFF.to_le_bytes());
        } else {
            code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
            self.exit_jumps.push(code.len() - 4);
            code.extend_from_slice(&[0x66, 0x90]);
        }
    }
}

fn patch_rel32(code: &mut [u8], patch_pos: usize, target_pos: usize) -> Result<(), AotError> {
    let next_ip = i64::try_from(patch_pos + 4).unwrap_or(0);
    let target = i64::try_from(target_pos).unwrap_or(0);
    let rel = i32::try_from(target - next_ip)
        .map_err(|_e| AotError::UnsupportedGraph("Win64 helper rel32 overflow"))?;
    let dst = code
        .get_mut(patch_pos..patch_pos + 4)
        .ok_or(AotError::UnsupportedGraph(
            "Win64 helper invalid patch offset",
        ))?;
    dst.copy_from_slice(&rel.to_le_bytes());
    Ok(())
}

// Compact register constants matching `src/aot.rs`
const RAX: u8 = 0;
const RCX: u8 = 1;
const RDX: u8 = 2;
const RBX: u8 = 3;
const RSP: u8 = 4;
const RBP: u8 = 5;
const RSI: u8 = 6;
const RDI: u8 = 7;
const R8: u8 = 8;
const R9: u8 = 9;
const R11: u8 = 11;
const R12: u8 = 12;
const R13: u8 = 13;
const R14: u8 = 14;
const R15: u8 = 15;

fn mov_rr(code: &mut Vec<u8>, dst: u8, src: u8) {
    let rex = 0x48 | ((src >> 3) << 2) | (dst >> 3);
    let modrm = 0xC0 | ((src & 7) << 3) | (dst & 7);
    code.extend_from_slice(&[rex, 0x89, modrm]);
}

fn mov_r32_imm32(code: &mut Vec<u8>, dst: u8, imm: u32) {
    if imm == 0 {
        if dst >= 8 {
            code.push(0x45);
        }
        let m = 0xC0 | ((dst & 7) << 3) | (dst & 7);
        code.extend_from_slice(&[0x31, m]);
        return;
    }
    if dst >= 8 {
        code.push(0x41);
    }
    code.push(0xB8 + (dst & 7));
    code.extend_from_slice(&imm.to_le_bytes());
}

fn mov_r64_imm64(code: &mut Vec<u8>, dst: u8, imm: u64) {
    let rex = 0x48 | (dst >> 3);
    code.extend_from_slice(&[rex, 0xB8 + (dst & 7)]);
    code.extend_from_slice(&imm.to_le_bytes());
}

fn mov_r64_sext32(code: &mut Vec<u8>, dst: u8, imm: i32) {
    let rex = 0x48 | (dst >> 3);
    let modrm = 0xC0 | (dst & 7);
    code.extend_from_slice(&[rex, 0xC7, modrm]);
    code.extend_from_slice(&imm.to_le_bytes());
}

fn load_r15_q(code: &mut Vec<u8>, dst: u8, disp: i32) {
    let rex = 0x49 | ((dst >> 3) << 2);
    let modrm = 0x80 | ((dst & 7) << 3) | 7;
    code.extend_from_slice(&[rex, 0x8B, modrm]);
    code.extend_from_slice(&disp.to_le_bytes());
}

fn lea_r15(code: &mut Vec<u8>, dst: u8, disp: i32) {
    let rex = 0x49 | ((dst >> 3) << 2);
    let modrm = 0x80 | ((dst & 7) << 3) | 7;
    code.extend_from_slice(&[rex, 0x8D, modrm]);
    code.extend_from_slice(&disp.to_le_bytes());
}

fn load_rsp_q(code: &mut Vec<u8>, dst: u8, disp: i32) {
    let rex = 0x48 | ((dst >> 3) << 2);
    let modrm = 0x80 | ((dst & 7) << 3) | 4;
    code.extend_from_slice(&[rex, 0x8B, modrm, 0x24]);
    code.extend_from_slice(&disp.to_le_bytes());
}

fn store_rsp_q(code: &mut Vec<u8>, disp: i32, src: u8) {
    let rex = 0x48 | ((src >> 3) << 2);
    let modrm = 0x80 | ((src & 7) << 3) | 4;
    code.extend_from_slice(&[rex, 0x89, modrm, 0x24]);
    code.extend_from_slice(&disp.to_le_bytes());
}

fn load_rsp_d(code: &mut Vec<u8>, dst: u8, disp: i32) {
    if dst >= 8 {
        code.push(0x44);
    }
    let modrm = 0x80 | ((dst & 7) << 3) | 4;
    code.extend_from_slice(&[0x8B, modrm, 0x24]);
    code.extend_from_slice(&disp.to_le_bytes());
}

fn load_rsp_w_zx(code: &mut Vec<u8>, dst: u8, disp: i32) {
    if dst >= 8 {
        code.push(0x44);
    }
    let modrm = 0x80 | ((dst & 7) << 3) | 4;
    code.extend_from_slice(&[0x0F, 0xB7, modrm, 0x24]);
    code.extend_from_slice(&disp.to_le_bytes());
}

fn store_rsp_d(code: &mut Vec<u8>, disp: i32, src: u8) {
    if src >= 8 {
        code.push(0x44);
    }
    let modrm = 0x80 | ((src & 7) << 3) | 4;
    code.extend_from_slice(&[0x89, modrm, 0x24]);
    code.extend_from_slice(&disp.to_le_bytes());
}

fn lea_rsp(code: &mut Vec<u8>, dst: u8, disp: i32) {
    let rex = 0x48 | ((dst >> 3) << 2);
    let modrm = 0x80 | ((dst & 7) << 3) | 4;
    code.extend_from_slice(&[rex, 0x8D, modrm, 0x24]);
    code.extend_from_slice(&disp.to_le_bytes());
}

/// Prologue saving Win64 callee-saved `rbx, rbp, rdi, rsi, r12, r13, r14` and dynamically aligning
/// `rsp` to 16 bytes (preserving original post-push `rsp` at `[rsp + frame_bytes]`) so every
/// `call_iat_raw` inside the stub enters Windows DLLs with `rsp % 16 == 8` regardless of caller
/// stack parity. `frame_bytes` must be a non-negative multiple of 16. Clobbers `r11`.
fn emit_stub_prologue(code: &mut Vec<u8>, frame_bytes: i32) {
    code.extend_from_slice(&[0x53, 0x55, 0x57, 0x56, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56]);
    code.extend_from_slice(&[0x49, 0x89, 0xE3]); // mov r11, rsp
    code.extend_from_slice(&[0x48, 0x83, 0xE4, 0xF0]); // and rsp, -16
    let alloc_bytes = frame_bytes.saturating_add(16);
    if alloc_bytes > 4096 {
        let mut probed = 4096i32;
        while probed < alloc_bytes {
            let neg = -probed;
            code.extend_from_slice(&[0x85, 0x84, 0x24]); // test dword ptr [rsp - probed], eax
            code.extend_from_slice(&neg.to_le_bytes());
            probed = probed.saturating_add(4096);
        }
    }
    code.extend_from_slice(&[0x48, 0x81, 0xEC]); // sub rsp, frame_bytes + 16
    code.extend_from_slice(&alloc_bytes.to_le_bytes());
    store_rsp_q(code, frame_bytes, R11); // [rsp + frame_bytes] = saved post-push rsp
}

fn emit_stub_epilogue(code: &mut Vec<u8>, frame_bytes: i32) {
    load_rsp_q(code, RSP, frame_bytes); // mov rsp, [rsp + frame_bytes]
    code.extend_from_slice(&[
        0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0x5E, 0x5F, 0x5D, 0x5B, 0xC3,
    ]);
}

/// Atomically claims a free Windows VFD slot `3..1024` (`tag_flags` at `[slot + 8]` CAS `0 -> CLAIMING`).
/// Outputs `r8 = vfd_index` (`3..1024`), `r9 = slot_ptr = vfd_base + r8 * 32`, or jumps to `emfile_patches`.
fn emit_win_vfd_alloc(code: &mut Vec<u8>, emfile_patches: &mut Vec<usize>) -> Result<(), AotError> {
    load_r15_q(code, R9, SC_VFD_BASE_OFF);
    code.extend_from_slice(&[0x4D, 0x85, 0xC9, 0x0F, 0x84, 0, 0, 0, 0]); // test r9, r9; jz emfile
    emfile_patches.push(code.len() - 4);
    mov_r32_imm32(code, R8, 3);
    code.extend_from_slice(&[0x49, 0x83, 0xC1, (3 * WIN_VFD_SLOT_BYTES) as u8]); // add r9, 96
    let lp = code.len();
    mov_r32_imm32(code, RAX, 0);
    mov_r32_imm32(code, RDX, VFD_TAG_CLAIMING);
    // lock cmpxchg dword ptr [r9 + 8], edx
    code.extend_from_slice(&[0xF0, 0x41, 0x0F, 0xB1, 0x51, 0x08]);
    code.extend_from_slice(&[0x0F, 0x84, 0, 0, 0, 0]); // jz claimed
    let claimed_patch = code.len() - 4;
    code.extend_from_slice(&[0x49, 0x83, 0xC1, WIN_VFD_SLOT_BYTES as u8]); // add r9, 32
    code.extend_from_slice(&[0x49, 0xFF, 0xC0]); // inc r8
    code.extend_from_slice(&[0x49, 0x81, 0xF8]);
    code.extend_from_slice(&VFD_MAX_FDS.to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x82, 0, 0, 0, 0]); // jb lp
    let back = code.len() - 4;
    patch_rel32(code, back, lp)?;
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    emfile_patches.push(code.len() - 4);
    let claimed_pos = code.len();
    patch_rel32(code, claimed_patch, claimed_pos)?;
    // Zero os_handle, bound_af_port, and aux64_a while CLAIMING.
    // Do NOT touch `[r9 + 24]` (per-slot EVENTFD spinlock) or `[r9 + 28]` (per-slot WSAPoll
    // `poll_lock`): the VFD table starts zero-initialized and both locks are drained/zeroed by
    // `SysClose` before releasing `[slot + 8] = 0`, so stale waiters never lose mutual exclusion.
    code.extend_from_slice(&[0x49, 0xC7, 0x01, 0, 0, 0, 0]); // [r9+0] = 0
    code.extend_from_slice(&[0x41, 0xC7, 0x41, 12, 0, 0, 0, 0]); // [r9+12] = 0
    code.extend_from_slice(&[0x49, 0xC7, 0x41, 16, 0, 0, 0, 0]); // [r9+16] = 0
    Ok(())
}

/// Atomically ORs `flag` into `dword ptr [rbx + 8]` (`tag_flags`) ONLY while `old_tag > 0`
/// (aborting if a concurrent `SysClose` already transitioned `[rbx + 8]` to `<= 0` /
/// `VFD_TAG_CLAIMING`). Clobbers `rax`, `rdx`.
fn emit_win_vfd_or_flag_rbx(code: &mut Vec<u8>, flag: u32) -> Result<(), AotError> {
    code.extend_from_slice(&[0x8B, 0x43, 0x08]); // mov eax, dword ptr [rbx + 8]
    let cas_lp = code.len();
    code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x8E, 0, 0, 0, 0]); // test eax, eax; jle cas_done
    let cas_done_p = code.len() - 4;
    code.extend_from_slice(&[0x89, 0xC2]); // mov edx, eax
    code.extend_from_slice(&[0x81, 0xCA]); // or edx, flag
    code.extend_from_slice(&flag.to_le_bytes());
    code.extend_from_slice(&[0xF0, 0x0F, 0xB1, 0x53, 0x08]); // lock cmpxchg dword ptr [rbx + 8], edx
    code.extend_from_slice(&[0x0F, 0x85, 0, 0, 0, 0]); // jne cas_lp
    let cas_back = code.len() - 4;
    patch_rel32(code, cas_back, cas_lp)?;
    let cas_done_pos = code.len();
    patch_rel32(code, cas_done_p, cas_done_pos)?;
    Ok(())
}

/// Atomically replaces `dword ptr [rbx + 8]` (`tag_flags`) with `(old & !clear) | set` ONLY while
/// `old_tag > 0` (same abort rule as [`emit_win_vfd_or_flag_rbx`]). Clobbers `rax`, `rdx`.
fn emit_win_vfd_update_flags_rbx(code: &mut Vec<u8>, set: u32, clear: u32) -> Result<(), AotError> {
    code.extend_from_slice(&[0x8B, 0x43, 0x08]); // mov eax, dword ptr [rbx + 8]
    let cas_lp = code.len();
    code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x8E, 0, 0, 0, 0]); // test eax, eax; jle cas_done
    let cas_done_p = code.len() - 4;
    code.extend_from_slice(&[0x89, 0xC2]); // mov edx, eax
    code.extend_from_slice(&[0x81, 0xE2]); // and edx, !clear
    code.extend_from_slice(&(!clear).to_le_bytes());
    code.extend_from_slice(&[0x81, 0xCA]); // or edx, set
    code.extend_from_slice(&set.to_le_bytes());
    code.extend_from_slice(&[0xF0, 0x0F, 0xB1, 0x53, 0x08]); // lock cmpxchg dword ptr [rbx + 8], edx
    code.extend_from_slice(&[0x0F, 0x85, 0, 0, 0, 0]); // jne cas_lp
    let cas_back = code.len() - 4;
    patch_rel32(code, cas_back, cas_lp)?;
    let cas_done_pos = code.len();
    patch_rel32(code, cas_done_p, cas_done_pos)?;
    Ok(())
}

/// Resolves VFD `vfd_reg` (`>= 3 && < 1024`) into `slot_reg = vfd_base + vfd * 32`, loading
/// `eax = dword [slot_reg + 8]` (`tag_flags`). Jumps to `ebadf_patches` if out of range, unused,
/// or `CLAIMING` (`eax <= 0`).
fn emit_win_vfd_lookup(
    code: &mut Vec<u8>,
    vfd_reg: u8,
    slot_reg: u8,
    ebadf_patches: &mut Vec<usize>,
) {
    // cmp vfd_reg, 3; jl ebadf
    let rex_v = 0x48 | (vfd_reg >> 3);
    code.extend_from_slice(&[rex_v, 0x83, 0xF8 | (vfd_reg & 7), 3, 0x0F, 0x8C, 0, 0, 0, 0]);
    ebadf_patches.push(code.len() - 4);
    // cmp vfd_reg, 1024; jge ebadf
    code.extend_from_slice(&[rex_v, 0x81, 0xF8 | (vfd_reg & 7)]);
    code.extend_from_slice(&VFD_MAX_FDS.to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x8D, 0, 0, 0, 0]);
    ebadf_patches.push(code.len() - 4);
    // slot_reg = vfd_base; if NULL -> ebadf
    load_r15_q(code, slot_reg, SC_VFD_BASE_OFF);
    let rex_s = 0x48 | ((slot_reg >> 3) << 2) | (slot_reg >> 3);
    let modrm_s = 0xC0 | ((slot_reg & 7) << 3) | (slot_reg & 7);
    code.extend_from_slice(&[rex_s, 0x85, modrm_s, 0x0F, 0x84, 0, 0, 0, 0]);
    ebadf_patches.push(code.len() - 4);
    // rax = vfd_reg << 5; add slot_reg, rax
    mov_rr(code, RAX, vfd_reg);
    code.extend_from_slice(&[0x48, 0xC1, 0xE0, 0x05]);
    let rex_add = 0x48 | (slot_reg >> 3);
    code.extend_from_slice(&[rex_add, 0x01, 0xC0 | (slot_reg & 7)]);
    // eax = dword ptr [slot_reg + 8]; test eax, eax; jle ebadf
    if slot_reg >= 8 {
        code.push(0x41);
    }
    if (slot_reg & 7) == 4 {
        code.extend_from_slice(&[0x8B, 0x44, 0x24, 0x08]);
    } else {
        code.extend_from_slice(&[0x8B, 0x40 | (slot_reg & 7), 0x08]);
    }
    code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x8E, 0, 0, 0, 0]);
    ebadf_patches.push(code.len() - 4);
}

/// Acquires the process-wide VFD epoll-lifecycle spinlock stored in unused VFD slot 0 (`[vfd_base + 0]`).
/// Clobbers `rcx`.
fn emit_lock_vfd_epoll_rcx(code: &mut Vec<u8>) -> Result<(), AotError> {
    load_r15_q(code, RCX, SC_VFD_BASE_OFF);
    let lp = code.len();
    // lock bts dword ptr [rcx], 0; jnc +7; pause; jmp lp
    code.extend_from_slice(&[
        0xF0, 0x0F, 0xBA, 0x29, 0x00, 0x73, 0x07, 0xF3, 0x90, 0xE9, 0, 0, 0, 0,
    ]);
    let back = code.len() - 4;
    patch_rel32(code, back, lp)?;
    Ok(())
}

/// Releases `[vfd_base + 0]`. Clobbers `rax`.
fn emit_unlock_vfd_epoll_rax(code: &mut Vec<u8>) {
    load_r15_q(code, RAX, SC_VFD_BASE_OFF);
    // mov dword ptr [rax], 0
    code.extend_from_slice(&[0xC7, 0x00, 0, 0, 0, 0]);
}

/// Acquires the process-wide VFD reuseport spinlock stored in unused VFD slot 1 (`[vfd_base + 32]`).
/// Distinct from `[vfd_base + 0]` (epoll spinlock) and never nested with it. Clobbers `rcx`.
fn emit_lock_vfd_reuseport_rcx(code: &mut Vec<u8>) -> Result<(), AotError> {
    load_r15_q(code, RCX, SC_VFD_BASE_OFF);
    let lp = code.len();
    // lock bts dword ptr [rcx + 32], 0; jnc +7; pause; jmp lp
    code.extend_from_slice(&[
        0xF0, 0x0F, 0xBA, 0x69, 32, 0x00, 0x73, 0x07, 0xF3, 0x90, 0xE9, 0, 0, 0, 0,
    ]);
    let back = code.len() - 4;
    patch_rel32(code, back, lp)?;
    Ok(())
}

/// Releases `[vfd_base + 32]`, preserving `rax`. Clobbers `rcx`.
fn emit_unlock_vfd_reuseport_rcx(code: &mut Vec<u8>) {
    load_r15_q(code, RCX, SC_VFD_BASE_OFF);
    // mov dword ptr [rcx + 32], 0
    code.extend_from_slice(&[0xC7, 0x41, 32, 0, 0, 0, 0]);
}

/// When `eax == WSAEWOULDBLOCK (10035)` and `(tag_reg & WIN_VFD_NONBLOCK) == 0` (a blocking VFD
/// operating on a shared `SO_REUSEPORT` group socket whose kernel `FIONBIO` became `1`), acquires
/// the per-socket single-poller `poll_lock` (`[group + 16]` if `[rbx + 16] != 0`, else `[rbx + 28]`)
/// non-blockingly and waits via `WSAPoll(poll_events, 5)` using the 16-byte `WSAPOLLFD` at
/// `[rsp + pollfd_disp]` and the 8-byte `saved_lock_ptr` slot at `[rsp + pollfd_disp + 16]`.
/// When another thread currently holds `poll_lock`, sleeps 1 ms, re-validates `[rbx + 8] > 0`, and
/// retries. Fails closed to `ebadf_p` on `WSAPoll < 0`, `(WSAPoll > 0 && WIN_POLLNVAL)`, or closed
/// VFD slot `[rbx + 8] <= 0`. Falls through with `eax` preserved when not `WSAEWOULDBLOCK` or when
/// `WIN_VFD_NONBLOCK != 0`.
fn emit_win_blocking_wouldblock_wait<F>(
    code: &mut Vec<u8>,
    sink: &mut WinStubPatchSink<'_>,
    tag_reg: u8,
    pollfd_disp: i32,
    poll_events: u16,
    ebadf_p: &mut Vec<usize>,
    emit_retry_jump: F,
) -> Result<(), AotError>
where
    F: FnOnce(&mut Vec<u8>) -> Result<(), AotError>,
{
    // cmp eax, 10035 (WSAEWOULDBLOCK); jne fallthrough
    code.extend_from_slice(&[0x3D]);
    code.extend_from_slice(&10_035u32.to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x85, 0, 0, 0, 0]);
    let not_wb_1 = code.len() - 4;
    // test tag_reg_32, WIN_VFD_NONBLOCK; jnz fallthrough (preserves eax = 10035)
    if tag_reg >= 8 {
        code.push(0x41);
    }
    code.extend_from_slice(&[0xF7, 0xC0 | (tag_reg & 7)]);
    code.extend_from_slice(&WIN_VFD_NONBLOCK.to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x85, 0, 0, 0, 0]);
    let not_wb_2 = code.len() - 4;

    // Compute canonical poll_lock_ptr in rdx: ([rbx + 16] != 0) ? ([rbx + 16] + 16) : (rbx + 28).
    code.extend_from_slice(&[0x48, 0x8B, 0x53, 16]); // mov rdx, qword ptr [rbx + 16]
    code.extend_from_slice(&[0x48, 0x85, 0xD2, 0x74, 0x06]); // test rdx, rdx; jz +6
    code.extend_from_slice(&[0x48, 0x83, 0xC2, 16, 0xEB, 0x04]); // add rdx, 16 (4B); jmp +4 (2B)
    code.extend_from_slice(&[0x48, 0x8D, 0x53, 28]); // lea rdx, [rbx + 28] (4B)

    // Non-blocking try-acquire: lock bts dword ptr [rdx], 0
    code.extend_from_slice(&[0xF0, 0x0F, 0xBA, 0x2A, 0x00]);
    code.extend_from_slice(&[0x0F, 0x83, 0, 0, 0, 0]); // jnc got_lock
    let got_lock_p = code.len() - 4;

    // Contended: another thread holds poll_lock for a <= 5 ms slice -> Sleep(1), re-check slot, retry.
    mov_r32_imm32(code, RCX, 1);
    sink.call_iat_raw(code, WinImportKind::Sleep);
    code.extend_from_slice(&[0x8B, 0x43, 0x08]); // mov eax, dword ptr [rbx + 8]
    code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x8E, 0, 0, 0, 0]); // <= 0 -> -EBADF
    ebadf_p.push(code.len() - 4);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]); // jmp do_retry
    let contended_retry_p = code.len() - 4;

    // Acquired poll_lock: save pointer at [rsp + pollfd_disp + 16] and re-validate slot before WSAPoll.
    let got_lock_pos = code.len();
    patch_rel32(code, got_lock_p, got_lock_pos)?;
    store_rsp_q(code, pollfd_disp + 16, RDX);
    code.extend_from_slice(&[0x8B, 0x43, 0x08]); // mov eax, dword ptr [rbx + 8]
    code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x8E, 0, 0, 0, 0]); // <= 0 -> unlock_ebadf
    let ulk_ebadf_1 = code.len() - 4;
    code.extend_from_slice(&[0x48, 0x8B, 0x0B]); // mov rcx, qword ptr [rbx + 0]
    code.extend_from_slice(&[0x48, 0x85, 0xC9, 0x0F, 0x84, 0, 0, 0, 0]); // == 0 -> unlock_ebadf
    let ulk_ebadf_2 = code.len() - 4;

    // WSAPOLLFD { fd: rcx, events: poll_events, revents: 0 } at [rsp + pollfd_disp]
    store_rsp_q(code, pollfd_disp, RCX);
    mov_r32_imm32(code, RAX, u32::from(poll_events));
    store_rsp_d(code, pollfd_disp + 8, RAX);
    mov_r32_imm32(code, RAX, 0);
    store_rsp_d(code, pollfd_disp + 12, RAX);
    lea_rsp(code, RCX, pollfd_disp);
    mov_r32_imm32(code, RDX, 1);
    mov_r32_imm32(code, R8, 5);
    sink.call_iat_raw(code, WinImportKind::WsaPoll);
    // Immediately release poll_lock while preserving eax (WSAPoll return value).
    load_rsp_q(code, RDX, pollfd_disp + 16);
    code.extend_from_slice(&[0xC7, 0x02, 0, 0, 0, 0]); // mov dword ptr [rdx], 0
                                                       // WSAPoll < 0 -> -EBADF; WSAPoll == 0 -> re-check VFD slot & retry; WSAPoll > 0 -> check WIN_POLLNVAL.
    code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x88, 0, 0, 0, 0]);
    ebadf_p.push(code.len() - 4);
    code.extend_from_slice(&[0x0F, 0x84, 0, 0, 0, 0]);
    let poll_timeout_p = code.len() - 4;
    // pollfd.revents & WIN_POLLNVAL != 0 -> -EBADF
    load_rsp_w_zx(code, RDX, pollfd_disp + 10);
    code.extend_from_slice(&[0xF7, 0xC2]);
    code.extend_from_slice(&u32::from(WIN_POLLNVAL).to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x85, 0, 0, 0, 0]);
    ebadf_p.push(code.len() - 4);
    let recheck_slot_pos = code.len();
    patch_rel32(code, poll_timeout_p, recheck_slot_pos)?;
    // Re-check VFD slot is still open ([rbx + 8] > 0) after WSAPoll wakeup or 5 ms timeout.
    code.extend_from_slice(&[0x8B, 0x43, 0x08]);
    code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x8E, 0, 0, 0, 0]);
    ebadf_p.push(code.len() - 4);

    let do_retry_pos = code.len();
    patch_rel32(code, contended_retry_p, do_retry_pos)?;
    emit_retry_jump(code)?;

    let ulk_ebadf_pos = code.len();
    patch_rel32(code, ulk_ebadf_1, ulk_ebadf_pos)?;
    patch_rel32(code, ulk_ebadf_2, ulk_ebadf_pos)?;
    load_rsp_q(code, RDX, pollfd_disp + 16);
    code.extend_from_slice(&[0xC7, 0x02, 0, 0, 0, 0]); // mov dword ptr [rdx], 0
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    ebadf_p.push(code.len() - 4);

    let fallthrough_pos = code.len();
    patch_rel32(code, not_wb_1, fallthrough_pos)?;
    patch_rel32(code, not_wb_2, fallthrough_pos)?;
    Ok(())
}

/// Emits the body of one out-of-line [`WinHelperStubKind`] subroutine.
pub(crate) fn emit_win_helper_stub(
    code: &mut Vec<u8>,
    kind: WinHelperStubKind,
    shared_lib: bool,
    sink: &mut WinStubPatchSink<'_>,
) -> Result<(), AotError> {
    match kind {
        WinHelperStubKind::ExitProcess => {
            // edi = exit_code -> ExitProcess(ecx = edi)
            code.extend_from_slice(&[0x89, 0xF9]); // mov ecx, edi
            code.extend_from_slice(&[0x48, 0x83, 0xE4, 0xF0]); // and rsp, -16
            code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x20]); // sub rsp, 32
            sink.call_iat_raw(code, WinImportKind::ExitProcess);
            code.extend_from_slice(&[0x0F, 0x0B]); // ud2
            Ok(())
        }
        WinHelperStubKind::ErrToNegErrno => emit_win32_err_to_neg_errno_stub(code),
        WinHelperStubKind::EnsureWsa => emit_win_ensure_wsa_stub(code, sink.iat, sink.data),
        WinHelperStubKind::InitArgv => emit_win_init_argv_stub(code, sink.iat),
        WinHelperStubKind::AllocRwOrTrap => {
            // rsi = byte_size -> rax = VirtualAlloc(NULL, rsi, MEM_COMMIT|MEM_RESERVE, PAGE_READWRITE) or trap 74
            mov_r32_imm32(code, RCX, 0);
            mov_rr(code, RDX, RSI);
            mov_r32_imm32(code, R8, WIN_MEM_COMMIT_RESERVE);
            mov_r32_imm32(code, R9, WIN_PAGE_READWRITE);
            sink.call_iat(code, WinImportKind::VirtualAlloc);
            code.extend_from_slice(&[0x48, 0x85, 0xC0, 0x75, 0x0C]); // test rax, rax; jnz +12
            sink.trap_exit(code, AOT_EXIT_REGION_OOM as u32, shared_lib);
            code.push(0xC3);
            Ok(())
        }
        WinHelperStubKind::FreeMem => {
            // rdi = base (NULL-safe) -> VirtualFree(rdi, 0, MEM_RELEASE)
            code.extend_from_slice(&[0x48, 0x85, 0xFF, 0x75, 0x01, 0xC3]); // test rdi, rdi; jnz +1; ret
            mov_rr(code, RCX, RDI);
            mov_r32_imm32(code, RDX, 0);
            mov_r32_imm32(code, R8, WIN_MEM_RELEASE);
            sink.call_iat(code, WinImportKind::VirtualFree);
            code.push(0xC3);
            Ok(())
        }
        WinHelperStubKind::ProtectGuardPage => {
            // rdi = base -> VirtualProtect(rdi, 4096, PAGE_NOACCESS, &old_prot) -> eax (nonzero OK, 0 fail)
            code.extend_from_slice(&[0x49, 0x89, 0xE3]); // mov r11, rsp
            code.extend_from_slice(&[0x48, 0x83, 0xE4, 0xF0]); // and rsp, -16
            code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x30]); // sub rsp, 48
            code.extend_from_slice(&[0x4C, 0x89, 0x5C, 0x24, 0x28]); // [rsp+40] = orig_rsp
            mov_rr(code, RCX, RDI);
            mov_r32_imm32(code, RDX, 4096);
            mov_r32_imm32(code, R8, WIN_PAGE_NOACCESS);
            code.extend_from_slice(&[0x4C, 0x8D, 0x4C, 0x24, 0x20]); // lea r9, [rsp+32] (&old_prot)
            sink.call_iat_raw(code, WinImportKind::VirtualProtect);
            code.extend_from_slice(&[0x48, 0x8B, 0x64, 0x24, 0x28, 0xC3]); // mov rsp, [rsp+40]; ret
            Ok(())
        }
        WinHelperStubKind::StdoutWriteAll => emit_stub_stdout_write_all(code, sink),
        WinHelperStubKind::Utf8ToUtf16Path => emit_stub_utf8_to_utf16_path(code, sink),
        WinHelperStubKind::SysOpenAt => emit_stub_sys_openat(code, sink),
        WinHelperStubKind::SysRead => emit_stub_sys_read(code, sink),
        WinHelperStubKind::SysWrite => emit_stub_sys_write(code, sink),
        WinHelperStubKind::SysClose => emit_stub_sys_close(code, sink),
        WinHelperStubKind::SysStatPath => emit_stub_sys_stat_path(code, sink),
        WinHelperStubKind::SysStatFd => emit_stub_sys_stat_fd(code, sink),
        WinHelperStubKind::SysClockGettime => emit_stub_sys_clock_gettime(code, sink),
        WinHelperStubKind::SysCpuCount => emit_stub_sys_cpu_count(code, sink),
        WinHelperStubKind::SysSocket => emit_stub_sys_socket(code, sink),
        WinHelperStubKind::SysSetsockopt => emit_stub_sys_setsockopt(code, sink),
        WinHelperStubKind::SysBind => emit_stub_sys_bind(code, sink),
        WinHelperStubKind::SysConnect => emit_stub_sys_connect(code, sink),
        WinHelperStubKind::SysListen => emit_stub_sys_listen(code, sink),
        WinHelperStubKind::SysAccept => emit_stub_sys_accept(code, sink),
        WinHelperStubKind::SysGetsockname => emit_stub_sys_getsockname(code, sink),
        WinHelperStubKind::SysSendTo => emit_stub_sys_sendto(code, sink),
        WinHelperStubKind::SysRecvFrom => emit_stub_sys_recvfrom(code, sink),
        WinHelperStubKind::SysEpollCreate => emit_stub_sys_epoll_create(code, sink),
        WinHelperStubKind::SysEpollCtl => emit_stub_sys_epoll_ctl(code, sink),
        WinHelperStubKind::SysEpollWait => emit_stub_sys_epoll_wait(code, sink),
        WinHelperStubKind::SysEventfd => emit_stub_sys_eventfd(code, sink),
        WinHelperStubKind::ChanWakeupEventfd => emit_stub_chan_wakeup_eventfd(code, sink),
        WinHelperStubKind::ChanWaitOnAddress => emit_stub_chan_wait_on_address(code, sink),
        WinHelperStubKind::ChanWakeByAddressAll => {
            // rcx = &seq_u32
            sink.call_iat(code, WinImportKind::WakeByAddressAll);
            code.push(0xC3);
            Ok(())
        }
        WinHelperStubKind::EnsureSqliteInit => {
            emit_win_ensure_sqlite_init_stub(code, sink.iat, sink.data)
        }
    }
}

/// `StdoutWriteAll(rsi = ptr, rdx = len) -> rax (0 OK, -1 fail)`.
fn emit_stub_stdout_write_all(
    code: &mut Vec<u8>,
    sink: &mut WinStubPatchSink<'_>,
) -> Result<(), AotError> {
    emit_stub_prologue(code, 64); // [rsp+0..32) shadow, [rsp+32] lpOverlapped, [rsp+48] written_u32
    mov_rr(code, R12, RSI); // ptr
    mov_rr(code, R13, RDX); // rem
    mov_r32_imm32(code, RCX, WIN_STD_OUTPUT_HANDLE.cast_unsigned());
    sink.call_iat_raw(code, WinImportKind::GetStdHandle);
    mov_rr(code, RBX, RAX); // h_out
    code.extend_from_slice(&[0x48, 0x83, 0xFB, 0xFF, 0x0F, 0x84, 0, 0, 0, 0]);
    let fail_1 = code.len() - 4;
    code.extend_from_slice(&[0x48, 0x85, 0xDB, 0x0F, 0x84, 0, 0, 0, 0]);
    let fail_2 = code.len() - 4;

    let lp = code.len();
    code.extend_from_slice(&[0x4D, 0x85, 0xED, 0x0F, 0x84, 0, 0, 0, 0]); // test r13, r13; jz ok
    let ok_patch = code.len() - 4;
    mov_rr(code, RCX, RBX);
    mov_rr(code, RDX, R12);
    mov_rr(code, R8, R13);
    // clamp chunk to 0x7FFF_0000
    code.extend_from_slice(&[
        0x49, 0x81, 0xF8, 0x00, 0x00, 0xFF, 0x7F, 0x76, 0x06, 0x41, 0xB8, 0x00, 0x00, 0xFF, 0x7F,
    ]);
    lea_rsp(code, R9, 48);
    code.extend_from_slice(&[0xC7, 0x44, 0x24, 0x30, 0, 0, 0, 0]); // written = 0
    code.extend_from_slice(&[0x48, 0xC7, 0x44, 0x24, 0x20, 0, 0, 0, 0]); // lpOverlapped = NULL
    sink.call_iat_raw(code, WinImportKind::WriteFile);
    code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x84, 0, 0, 0, 0]);
    let fail_3 = code.len() - 4;
    code.extend_from_slice(&[0x8B, 0x44, 0x24, 0x30]); // mov eax, [rsp+48]
    code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x84, 0, 0, 0, 0]);
    let fail_4 = code.len() - 4;
    code.extend_from_slice(&[0x49, 0x01, 0xC4, 0x49, 0x29, 0xC5]); // add r12, rax; sub r13, rax
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    let back = code.len() - 4;
    patch_rel32(code, back, lp)?;

    let ok_pos = code.len();
    patch_rel32(code, ok_patch, ok_pos)?;
    mov_r32_imm32(code, RAX, 0);
    emit_stub_epilogue(code, 64);

    let fail_pos = code.len();
    for p in [fail_1, fail_2, fail_3, fail_4] {
        patch_rel32(code, p, fail_pos)?;
    }
    mov_r64_sext32(code, RAX, -1);
    emit_stub_epilogue(code, 64);
    Ok(())
}

/// `Utf8ToUtf16Path(rdi = dirfd)`: converts NUL-terminated UTF-8 path at `[r15 + SC_PATH_SCRATCH_OFF]`
/// into NUL-terminated UTF-16LE at `[r15 + WIN_WPATH_SCRATCH_OFF]`, resolving relative paths against
/// `dirfd` (`AT_FDCWD` or a `WIN_VFD_IS_DIR` directory handle). Returns `rax = 0` or negative errno.
#[expect(
    clippy::too_many_lines,
    reason = "handles UTF-8 validation, absolute path detection, AT_FDCWD, and GetFinalPathNameByHandleW relative path join"
)]
fn emit_stub_utf8_to_utf16_path(
    code: &mut Vec<u8>,
    sink: &mut WinStubPatchSink<'_>,
) -> Result<(), AotError> {
    // Frame: 64B (shadow+args) + 8192B temp relative UTF-16 buffer (4096 u16s) at [rsp+64..8256]
    // = 8256B (multiple of 16; prologue emits stack guard-page probes every 4096B).
    let frame = 8256i32;
    emit_stub_prologue(code, frame);
    mov_rr(code, R12, RDI); // dirfd

    let mut einval_p = Vec::new();
    let mut ebadf_p = Vec::new();
    let mut enotdir_p = Vec::new();
    let mut nametoolong_p = Vec::new();

    // 1. Convert UTF-8 at [r15 + SC_PATH_SCRATCH_OFF] into UTF-16 at [r15 + WIN_WPATH_SCRATCH_OFF] (max 4096 u16s).
    mov_r32_imm32(code, RCX, WIN_CP_UTF8);
    mov_r32_imm32(code, RDX, WIN_MB_ERR_INVALID_CHARS);
    lea_r15(code, R8, SC_PATH_SCRATCH_OFF);
    mov_r32_imm32(code, R9, (-1_i32).cast_unsigned());
    lea_r15(code, RAX, WIN_WPATH_SCRATCH_OFF);
    store_rsp_q(code, 32, RAX);
    mov_r32_imm32(code, RAX, 4096);
    store_rsp_q(code, 40, RAX);
    sink.call_iat_raw(code, WinImportKind::MultiByteToWideChar);
    code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x8E, 0, 0, 0, 0]); // <= 0 -> -EINVAL
    einval_p.push(code.len() - 4);
    mov_rr(code, R13, RAX); // r13 = rel_wchars (including NUL)

    // 2. Check if path is absolute: w[0] == '/' || w[0] == '\\' || (ascii_alpha(w[0]) && w[1] == ':')
    lea_r15(code, RBX, WIN_WPATH_SCRATCH_OFF);
    code.extend_from_slice(&[0x0F, 0xB7, 0x03]); // movzx eax, word [rbx]
    code.extend_from_slice(&[0x83, 0xF8, b'/', 0x0F, 0x84, 0, 0, 0, 0]);
    let abs_1 = code.len() - 4;
    code.extend_from_slice(&[0x83, 0xF8, b'\\', 0x0F, 0x84, 0, 0, 0, 0]);
    let abs_2 = code.len() - 4;
    // Check drive letter: ((eax | 0x20) - 'a') <= 25 && word [rbx+2] == ':'
    code.extend_from_slice(&[
        0x83, 0xC8, 0x20, 0x83, 0xE8, b'a', 0x83, 0xF8, 25, 0x0F, 0x87, 0, 0, 0, 0,
    ]);
    let not_drive = code.len() - 4;
    code.extend_from_slice(&[
        0x0F, 0xB7, 0x43, 0x02, 0x83, 0xF8, b':', 0x0F, 0x84, 0, 0, 0, 0,
    ]);
    let abs_3 = code.len() - 4;
    let not_drive_pos = code.len();
    patch_rel32(code, not_drive, not_drive_pos)?;

    // 3. Relative path: check dirfd == AT_FDCWD (-100) -> done!
    code.extend_from_slice(&[
        0x49,
        0x83,
        0xFC,
        (SYS_AT_FDCWD as i8).cast_unsigned(),
        0x0F,
        0x84,
        0,
        0,
        0,
        0,
    ]);
    let at_cwd_ok = code.len() - 4;
    // dirfd < 0 -> -EBADF; dirfd < 3 -> -ENOTDIR
    code.extend_from_slice(&[0x4D, 0x85, 0xE4, 0x0F, 0x88, 0, 0, 0, 0]);
    ebadf_p.push(code.len() - 4);
    code.extend_from_slice(&[0x49, 0x83, 0xFC, 3, 0x0F, 0x8C, 0, 0, 0, 0]);
    enotdir_p.push(code.len() - 4);

    // Lookup VFD slot -> r14; must be KIND_FILE and WIN_VFD_IS_DIR (else -ENOTDIR).
    emit_win_vfd_lookup(code, R12, R14, &mut ebadf_p);
    code.extend_from_slice(&[
        0x89,
        0xC1,
        0x83,
        0xE1,
        VFD_KIND_MASK,
        0x83,
        0xF9,
        VFD_KIND_FILE,
        0x0F,
        0x85,
        0,
        0,
        0,
        0,
    ]);
    enotdir_p.push(code.len() - 4);
    code.extend_from_slice(&[0xA9]);
    code.extend_from_slice(&WIN_VFD_IS_DIR.to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x84, 0, 0, 0, 0]);
    enotdir_p.push(code.len() - 4);

    // 4. Copy relative UTF-16 (`r13` u16s including NUL) into stack `[rsp+64..8256]`, then fetch
    //    the verbatim `\\?\` directory base directly into `[r15 + WIN_WPATH_SCRATCH_OFF]` (`rbx`).
    mov_rr(code, RSI, RBX);
    lea_rsp(code, RDI, 64);
    mov_rr(code, RCX, R13);
    code.extend_from_slice(&[0xFC, 0x66, 0xF3, 0xA5]); // cld; rep movsw

    // GetFinalPathNameByHandleW([r14+0], rbx, 4096, 0) -> eax = dir_len (u16s without NUL)
    code.extend_from_slice(&[0x49, 0x8B, 0x0E]); // mov rcx, [r14]
    mov_rr(code, RDX, RBX);
    mov_r32_imm32(code, R8, 4096);
    mov_r32_imm32(code, R9, 0);
    sink.call_iat_raw(code, WinImportKind::GetFinalPathNameByHandleW);
    code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x84, 0, 0, 0, 0]); // 0 -> -EBADF
    ebadf_p.push(code.len() - 4);
    code.extend_from_slice(&[0x3D, 0x00, 0x10, 0x00, 0x00, 0x0F, 0x83, 0, 0, 0, 0]); // >= 4096 -> -ENAMETOOLONG
    nametoolong_p.push(code.len() - 4);

    // 5. Lexically canonicalize `out[0..rbp]` (`\\?\` verbatim base) + relative `[rsp+64]` because
    //    the `\\?\` prefix disables Win32's `.`, `..`, `/`, and redundant `\` normalization.
    //    First compute immutable `root_len` in `r14` (`<= rbp`):
    //    - `\\?\X:\...`           -> `root_len = 7`
    //    - `\\?\UNC\srv\shr[\...]` -> `root_len` through trailing `\` (or `dir_len` if no trailing `\`)
    //    - `\\?\Volume{...}\...`  -> `root_len` through first `\` after index 4 (or `dir_len`)
    //    - fallback               -> `root_len = dir_len`
    mov_rr(code, RBP, RAX); // rbp = out_len
    mov_rr(code, R14, RBP); // r14 = root_len (default = out_len)
    let mut root_done_p = Vec::new();

    // Require out_len >= 4 && out[0..4] == "\\\\?\\" (UTF-16LE u64 = 0x005C_003F_005C_005C).
    code.extend_from_slice(&[0x48, 0x83, 0xFD, 4, 0x0F, 0x82, 0, 0, 0, 0]);
    root_done_p.push(code.len() - 4);
    mov_r64_imm64(code, RAX, 0x005C_003F_005C_005C_u64);
    code.extend_from_slice(&[0x48, 0x39, 0x03, 0x0F, 0x85, 0, 0, 0, 0]); // cmp [rbx], rax; jne root_done
    root_done_p.push(code.len() - 4);

    // Case A: Drive root `\\?\X:\` -> out_len >= 7 && out[5..7] == ":\\" (0x005C_003A at [rbx+10]).
    code.extend_from_slice(&[0x48, 0x83, 0xFD, 7, 0x0F, 0x82, 0, 0, 0, 0]);
    let check_unc_1 = code.len() - 4;
    code.extend_from_slice(&[
        0x81, 0x7B, 10, 0x3A, 0x00, 0x5C, 0x00, 0x0F, 0x85, 0, 0, 0, 0,
    ]);
    let check_unc_2 = code.len() - 4;
    mov_r32_imm32(code, R14, 7);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    root_done_p.push(code.len() - 4);

    // Case B: UNC root `\\?\UNC\server\share[\]` -> out_len >= 8 && case-insensitive out[4..8] == "UNC\\".
    let check_unc_pos = code.len();
    patch_rel32(code, check_unc_1, check_unc_pos)?;
    patch_rel32(code, check_unc_2, check_unc_pos)?;
    code.extend_from_slice(&[0x48, 0x83, 0xFD, 8, 0x0F, 0x82, 0, 0, 0, 0]);
    let check_vol_1 = code.len() - 4;
    code.extend_from_slice(&[0x48, 0x8B, 0x43, 8]); // mov rax, [rbx + 8]
    mov_r64_imm64(code, RCX, 0x0000_0020_0020_0020_u64);
    code.extend_from_slice(&[0x48, 0x09, 0xC8]); // or rax, rcx
    mov_r64_imm64(code, RCX, 0x005C_0063_006E_0075_u64); // "unc\\"
    code.extend_from_slice(&[0x48, 0x39, 0xC8, 0x0F, 0x85, 0, 0, 0, 0]); // cmp rax, rcx; jne check_vol
    let check_vol_2 = code.len() - 4;
    mov_r32_imm32(code, RCX, 8);
    let unc_s1_lp = code.len();
    code.extend_from_slice(&[0x48, 0x39, 0xE9, 0x0F, 0x83, 0, 0, 0, 0]); // cmp rcx, rbp; jae root_done
    root_done_p.push(code.len() - 4);
    code.extend_from_slice(&[0x0F, 0xB7, 0x04, 0x4B, 0x48, 0xFF, 0xC1]); // movzx eax, [rbx+rcx*2]; inc rcx
    code.extend_from_slice(&[0x83, 0xF8, b'\\', 0x0F, 0x85, 0, 0, 0, 0]); // cmp eax, '\\'; jne unc_s1_lp
    let unc_s1_back = code.len() - 4;
    patch_rel32(code, unc_s1_back, unc_s1_lp)?;
    let unc_s2_lp = code.len();
    code.extend_from_slice(&[0x48, 0x39, 0xE9, 0x0F, 0x83, 0, 0, 0, 0]); // cmp rcx, rbp; jae root_done
    root_done_p.push(code.len() - 4);
    code.extend_from_slice(&[0x0F, 0xB7, 0x04, 0x4B, 0x48, 0xFF, 0xC1]); // movzx eax, [rbx+rcx*2]; inc rcx
    code.extend_from_slice(&[0x83, 0xF8, b'\\', 0x0F, 0x85, 0, 0, 0, 0]); // cmp eax, '\\'; jne unc_s2_lp
    let unc_s2_back = code.len() - 4;
    patch_rel32(code, unc_s2_back, unc_s2_lp)?;
    mov_rr(code, R14, RCX);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    root_done_p.push(code.len() - 4);

    // Case C: Other `\\?\...` prefix (e.g. `\\?\Volume{guid}\`): scan from index 4 for first `\`.
    let check_vol_pos = code.len();
    patch_rel32(code, check_vol_1, check_vol_pos)?;
    patch_rel32(code, check_vol_2, check_vol_pos)?;
    mov_r32_imm32(code, RCX, 4);
    let vol_lp = code.len();
    code.extend_from_slice(&[0x48, 0x39, 0xE9, 0x0F, 0x83, 0, 0, 0, 0]); // cmp rcx, rbp; jae root_done
    root_done_p.push(code.len() - 4);
    code.extend_from_slice(&[0x0F, 0xB7, 0x04, 0x4B, 0x48, 0xFF, 0xC1]); // movzx eax, [rbx+rcx*2]; inc rcx
    code.extend_from_slice(&[0x83, 0xF8, b'\\', 0x0F, 0x85, 0, 0, 0, 0]); // cmp eax, '\\'; jne vol_lp
    let vol_back = code.len() - 4;
    patch_rel32(code, vol_back, vol_lp)?;
    mov_rr(code, R14, RCX);

    let root_done_pos = code.len();
    for p in root_done_p {
        patch_rel32(code, p, root_done_pos)?;
    }

    // 6. Trim any trailing `\` beyond `root_len` (`r14`).
    let trim_lp = code.len();
    code.extend_from_slice(&[0x4C, 0x39, 0xF5, 0x0F, 0x86, 0, 0, 0, 0]); // cmp rbp, r14; jbe trim_done
    let trim_done_1 = code.len() - 4;
    code.extend_from_slice(&[0x0F, 0xB7, 0x44, 0x6B, 0xFE]); // movzx eax, word [rbx + rbp*2 - 2]
    code.extend_from_slice(&[0x83, 0xF8, b'\\', 0x0F, 0x85, 0, 0, 0, 0]); // cmp eax, '\\'; jne trim_done
    let trim_done_2 = code.len() - 4;
    code.extend_from_slice(&[0x48, 0xFF, 0xCD, 0xE9, 0, 0, 0, 0]); // dec rbp; jmp trim_lp
    let trim_back = code.len() - 4;
    patch_rel32(code, trim_back, trim_lp)?;
    let trim_done_pos = code.len();
    patch_rel32(code, trim_done_1, trim_done_pos)?;
    patch_rel32(code, trim_done_2, trim_done_pos)?;

    // 7. Walk relative UTF-16 at `rsi = [rsp + 64]` segment-by-segment splitting on `/` and `\`:
    //    skip empty and `.`, pop one segment (never past `r14`) on `..`, and append normal segments
    //    with a single `\` separator when `out` does not already end in `\`.
    lea_rsp(code, RSI, 64);
    let seg_loop = code.len();
    code.extend_from_slice(&[0x0F, 0xB7, 0x06]); // movzx eax, word [rsi]
    code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x84, 0, 0, 0, 0]); // test eax, eax; jz seg_done
    let seg_done_p = code.len() - 4;
    code.extend_from_slice(&[0x83, 0xF8, b'/', 0x0F, 0x84, 0, 0, 0, 0]); // cmp eax, '/'; je skip_sep_adv
    let skip_sep_1 = code.len() - 4;
    code.extend_from_slice(&[0x83, 0xF8, b'\\', 0x0F, 0x85, 0, 0, 0, 0]); // cmp eax, '\\'; jne seg_measure
    let seg_measure_p = code.len() - 4;
    let skip_sep_adv_pos = code.len();
    patch_rel32(code, skip_sep_1, skip_sep_adv_pos)?;
    code.extend_from_slice(&[0x48, 0x83, 0xC6, 0x02, 0xE9, 0, 0, 0, 0]); // add rsi, 2; jmp seg_loop
    let skip_sep_back = code.len() - 4;
    patch_rel32(code, skip_sep_back, seg_loop)?;

    let seg_measure_pos = code.len();
    patch_rel32(code, seg_measure_p, seg_measure_pos)?;
    mov_rr(code, R8, RSI);
    let meas_lp = code.len();
    code.extend_from_slice(&[0x41, 0x0F, 0xB7, 0x00]); // movzx eax, word [r8]
    code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x84, 0, 0, 0, 0]); // test eax, eax; jz meas_done
    let meas_done_1 = code.len() - 4;
    code.extend_from_slice(&[0x83, 0xF8, b'/', 0x0F, 0x84, 0, 0, 0, 0]); // cmp eax, '/'; je meas_done
    let meas_done_2 = code.len() - 4;
    code.extend_from_slice(&[0x83, 0xF8, b'\\', 0x0F, 0x84, 0, 0, 0, 0]); // cmp eax, '\\'; je meas_done
    let meas_done_3 = code.len() - 4;
    code.extend_from_slice(&[0x49, 0x83, 0xC0, 0x02, 0xE9, 0, 0, 0, 0]); // add r8, 2; jmp meas_lp
    let meas_back = code.len() - 4;
    patch_rel32(code, meas_back, meas_lp)?;

    let meas_done_pos = code.len();
    patch_rel32(code, meas_done_1, meas_done_pos)?;
    patch_rel32(code, meas_done_2, meas_done_pos)?;
    patch_rel32(code, meas_done_3, meas_done_pos)?;
    mov_rr(code, RCX, R8);
    code.extend_from_slice(&[0x48, 0x29, 0xF1, 0x48, 0xD1, 0xE9]); // sub rcx, rsi; shr rcx, 1

    // Check "." segment: rcx == 1 && word [rsi] == '.' -> skip.
    code.extend_from_slice(&[0x48, 0x83, 0xF9, 1, 0x0F, 0x85, 0, 0, 0, 0]); // cmp rcx, 1; jne check_dotdot
    let check_dotdot_p = code.len() - 4;
    code.extend_from_slice(&[0x66, 0x83, 0x3E, b'.', 0x0F, 0x85, 0, 0, 0, 0]); // cmp word [rsi], '.'; jne seg_normal
    let seg_normal_1 = code.len() - 4;
    mov_rr(code, RSI, R8);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]); // jmp seg_loop
    let dot_back = code.len() - 4;
    patch_rel32(code, dot_back, seg_loop)?;

    // Check ".." segment: rcx == 2 && dword [rsi] == 0x002E_002E -> pop back toward r14.
    let check_dotdot_pos = code.len();
    patch_rel32(code, check_dotdot_p, check_dotdot_pos)?;
    code.extend_from_slice(&[0x48, 0x83, 0xF9, 2, 0x0F, 0x85, 0, 0, 0, 0]); // cmp rcx, 2; jne seg_normal
    let seg_normal_2 = code.len() - 4;
    code.extend_from_slice(&[0x81, 0x3E, b'.', 0x00, b'.', 0x00, 0x0F, 0x85, 0, 0, 0, 0]); // cmp dword [rsi], ".."; jne seg_normal
    let seg_normal_3 = code.len() - 4;

    let pop_lp = code.len();
    code.extend_from_slice(&[0x4C, 0x39, 0xF5, 0x0F, 0x86, 0, 0, 0, 0]); // cmp rbp, r14; jbe pop_done
    let pop_done_1 = code.len() - 4;
    code.extend_from_slice(&[0x0F, 0xB7, 0x44, 0x6B, 0xFE]); // movzx eax, word [rbx + rbp*2 - 2]
    code.extend_from_slice(&[0x83, 0xF8, b'\\', 0x0F, 0x84, 0, 0, 0, 0]); // cmp eax, '\\'; je pop_sep
    let pop_sep_p = code.len() - 4;
    code.extend_from_slice(&[0x48, 0xFF, 0xCD, 0xE9, 0, 0, 0, 0]); // dec rbp; jmp pop_lp
    let pop_back = code.len() - 4;
    patch_rel32(code, pop_back, pop_lp)?;
    let pop_sep_pos = code.len();
    patch_rel32(code, pop_sep_p, pop_sep_pos)?;
    code.extend_from_slice(&[0x48, 0xFF, 0xCD]); // dec rbp (drop separator beyond root_len)
    let pop_done_pos = code.len();
    patch_rel32(code, pop_done_1, pop_done_pos)?;
    mov_rr(code, RSI, R8);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]); // jmp seg_loop
    let dotdot_back = code.len() - 4;
    patch_rel32(code, dotdot_back, seg_loop)?;

    // Normal segment: append optional `\` + `rcx` u16s from `[rsi]`, checking 4096-u16 limit.
    let seg_normal_pos = code.len();
    patch_rel32(code, seg_normal_1, seg_normal_pos)?;
    patch_rel32(code, seg_normal_2, seg_normal_pos)?;
    patch_rel32(code, seg_normal_3, seg_normal_pos)?;
    mov_r32_imm32(code, RDX, 0); // edx = need_sep = 0
    code.extend_from_slice(&[0x48, 0x85, 0xED, 0x0F, 0x84, 0, 0, 0, 0]); // test rbp, rbp; jz chk_cap
    let chk_cap_1 = code.len() - 4;
    code.extend_from_slice(&[0x0F, 0xB7, 0x44, 0x6B, 0xFE]); // movzx eax, word [rbx + rbp*2 - 2]
    code.extend_from_slice(&[0x83, 0xF8, b'\\', 0x0F, 0x84, 0, 0, 0, 0]); // cmp eax, '\\'; je chk_cap
    let chk_cap_2 = code.len() - 4;
    mov_r32_imm32(code, RDX, 1);
    let chk_cap_pos = code.len();
    patch_rel32(code, chk_cap_1, chk_cap_pos)?;
    patch_rel32(code, chk_cap_2, chk_cap_pos)?;
    code.extend_from_slice(&[0x48, 0x8D, 0x44, 0x15, 0x01, 0x48, 0x01, 0xC8]); // lea rax, [rbp+rdx+1]; add rax, rcx
    code.extend_from_slice(&[0x48, 0x3D, 0x00, 0x10, 0x00, 0x00, 0x0F, 0x87, 0, 0, 0, 0]); // > 4096 -> -ENAMETOOLONG
    nametoolong_p.push(code.len() - 4);
    code.extend_from_slice(&[0x85, 0xD2, 0x0F, 0x84, 0, 0, 0, 0]); // test edx, edx; jz do_copy
    let do_copy_p = code.len() - 4;
    code.extend_from_slice(&[0x66, 0xC7, 0x04, 0x6B, b'\\', 0x00, 0x48, 0xFF, 0xC5]); // mov word [rbx+rbp*2], '\\'; inc rbp
    let do_copy_pos = code.len();
    patch_rel32(code, do_copy_p, do_copy_pos)?;
    code.extend_from_slice(&[0x48, 0x8D, 0x3C, 0x6B, 0x48, 0x01, 0xCD]); // lea rdi, [rbx+rbp*2]; add rbp, rcx
    code.extend_from_slice(&[0xFC, 0x66, 0xF3, 0xA5, 0xE9, 0, 0, 0, 0]); // cld; rep movsw; jmp seg_loop
    let normal_back = code.len() - 4;
    patch_rel32(code, normal_back, seg_loop)?;

    // Write final UTF-16 NUL terminator at `out[rbp]`.
    let seg_done_pos = code.len();
    patch_rel32(code, seg_done_p, seg_done_pos)?;
    code.extend_from_slice(&[0x66, 0xC7, 0x04, 0x6B, 0x00, 0x00]); // mov word [rbx+rbp*2], 0

    let ok_pos = code.len();
    for p in [abs_1, abs_2, abs_3, at_cwd_ok] {
        patch_rel32(code, p, ok_pos)?;
    }
    mov_r32_imm32(code, RAX, 0);
    emit_stub_epilogue(code, frame);

    let mut emit_err = |patches: &[usize], err: i32| -> Result<(), AotError> {
        let pos = code.len();
        for &p in patches {
            patch_rel32(code, p, pos)?;
        }
        mov_r64_sext32(code, RAX, err);
        emit_stub_epilogue(code, frame);
        Ok(())
    };
    emit_err(&einval_p, -22)?;
    emit_err(&ebadf_p, -9)?;
    emit_err(&enotdir_p, -20)?;
    emit_err(&nametoolong_p, -36)?;
    Ok(())
}

/// `SysOpenAt`: inputs in `[r15 + SC_SYS_ARG0_OFF] = dirfd`, `[r15 + SC_SYS_ARG3_OFF] = flags`,
/// path already copied & NUL-terminated into `[r15 + SC_PATH_SCRATCH_OFF]`. Returns `vfd` or `-errno`.
#[expect(
    clippy::too_many_lines,
    reason = "maps POSIX O_* flags to CreateFileW with directory/EISDIR/ENOTDIR/VFD semantics"
)]
fn emit_stub_sys_openat(
    code: &mut Vec<u8>,
    sink: &mut WinStubPatchSink<'_>,
) -> Result<(), AotError> {
    // Frame 160B: [0..56) shadow+args4..6, [64..116) BY_HANDLE_FILE_INFORMATION (52B), [120..156) WIN32_FILE_ATTRIBUTE_DATA (36B)
    let frame = 160i32;
    emit_stub_prologue(code, frame);

    let mut emfile_p = Vec::new();
    let mut done_p = Vec::new();

    // 1. Convert UTF-8 path + resolve dirfd into [r15 + WIN_WPATH_SCRATCH_OFF].
    load_r15_q(code, RDI, SC_SYS_ARG0_OFF);
    sink.call_helper(code, WinHelperStubKind::Utf8ToUtf16Path);
    code.extend_from_slice(&[0x48, 0x85, 0xC0, 0x0F, 0x88, 0, 0, 0, 0]); // js done
    done_p.push(code.len() - 4);

    // 2. Claim a free VFD slot (`r8 = vfd`, `r9 = slot_ptr`) -> save in `r12 = vfd`, `r13 = slot_ptr`.
    emit_win_vfd_alloc(code, &mut emfile_p)?;
    mov_rr(code, R12, R8);
    mov_rr(code, R13, R9);

    // 3. Map Rul POSIX flags (`r14`) -> dwDesiredAccess (`edx`) and dwCreationDisposition (`eax`).
    load_r15_q(code, R14, SC_SYS_ARG3_OFF);
    // acc = r14d & 3 -> rbp
    mov_rr(code, RBP, R14);
    code.extend_from_slice(&[0x83, 0xE5, 0x03]); // and ebp, 3

    // 3a. Mirror Windows `Tier 0` (`src/engine.rs`): probe existing-path attributes via
    //     `GetFileAttributesExW` before `CreateFileW` so existing directories with write flags
    //     (including `O_WRONLY|O_CREAT|O_TRUNC|O_APPEND`) return `-EISDIR` (or `-EEXIST` when
    //     `O_CREAT|O_EXCL`) and existing non-directories with `O_DIRECTORY` return `-ENOTDIR`
    //     (or `-EEXIST` when `O_CREAT|O_EXCL`) without truncating or hitting Win32 error quirks.
    const WIN_OPEN_CREAT_EXCL: u32 = (SYS_O_CREAT | SYS_O_EXCL) as u32;
    const WIN_OPEN_WRITE_FLAGS: u32 = (SYS_O_CREAT | SYS_O_TRUNC | SYS_O_APPEND) as u32;
    lea_r15(code, RCX, WIN_WPATH_SCRATCH_OFF);
    mov_r32_imm32(code, RDX, 0);
    lea_rsp(code, R8, 120);
    sink.call_iat_raw(code, WinImportKind::GetFileAttributesExW);
    code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x84, 0, 0, 0, 0]); // eax == 0 (missing) -> pre_attr_done
    let pre_attr_done_1 = code.len() - 4;

    code.extend_from_slice(&[0xF7, 0x44, 0x24, 120]);
    code.extend_from_slice(&WIN_FILE_ATTRIBUTE_DIRECTORY.to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x84, 0, 0, 0, 0]); // !is_dir -> pre_not_dir
    let pre_not_dir = code.len() - 4;

    // Target exists and is a directory:
    code.extend_from_slice(&[0x44, 0x89, 0xF0, 0x25]); // mov eax, r14d; and eax, CREAT|EXCL
    code.extend_from_slice(&WIN_OPEN_CREAT_EXCL.to_le_bytes());
    code.extend_from_slice(&[0x3D]); // cmp eax, CREAT|EXCL; je pre_eexist
    code.extend_from_slice(&WIN_OPEN_CREAT_EXCL.to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x84, 0, 0, 0, 0]);
    let pre_eexist_1 = code.len() - 4;
    code.extend_from_slice(&[0x85, 0xED, 0x0F, 0x85, 0, 0, 0, 0]); // ebp != 0 -> pre_eisdir
    let pre_eisdir_1 = code.len() - 4;
    code.extend_from_slice(&[0x41, 0xF7, 0xC6]);
    code.extend_from_slice(&WIN_OPEN_WRITE_FLAGS.to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x85, 0, 0, 0, 0]); // write flags -> pre_eisdir
    let pre_eisdir_2 = code.len() - 4;
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]); // read-only open of existing dir -> pre_attr_done
    let pre_attr_done_2 = code.len() - 4;

    // Target exists and is NOT a directory:
    let pre_not_dir_pos = code.len();
    patch_rel32(code, pre_not_dir, pre_not_dir_pos)?;
    code.extend_from_slice(&[0x41, 0xF7, 0xC6]);
    code.extend_from_slice(&(SYS_O_DIRECTORY as u32).to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x84, 0, 0, 0, 0]); // !O_DIRECTORY -> pre_attr_done
    let pre_attr_done_3 = code.len() - 4;
    code.extend_from_slice(&[0x44, 0x89, 0xF0, 0x25]); // mov eax, r14d; and eax, CREAT|EXCL
    code.extend_from_slice(&WIN_OPEN_CREAT_EXCL.to_le_bytes());
    code.extend_from_slice(&[0x3D]); // cmp eax, CREAT|EXCL; je pre_eexist
    code.extend_from_slice(&WIN_OPEN_CREAT_EXCL.to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x84, 0, 0, 0, 0]);
    let pre_eexist_2 = code.len() - 4;
    // Release VFD slot and return -20 (-ENOTDIR).
    code.extend_from_slice(&[0x41, 0xC7, 0x45, 0x08, 0, 0, 0, 0]);
    mov_r64_sext32(code, RAX, -20);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    done_p.push(code.len() - 4);

    // Release VFD slot and return -17 (-EEXIST).
    let pre_eexist_pos = code.len();
    patch_rel32(code, pre_eexist_1, pre_eexist_pos)?;
    patch_rel32(code, pre_eexist_2, pre_eexist_pos)?;
    code.extend_from_slice(&[0x41, 0xC7, 0x45, 0x08, 0, 0, 0, 0]);
    mov_r64_sext32(code, RAX, -17);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    done_p.push(code.len() - 4);

    // Release VFD slot and return -21 (-EISDIR).
    let pre_eisdir_pos = code.len();
    patch_rel32(code, pre_eisdir_1, pre_eisdir_pos)?;
    patch_rel32(code, pre_eisdir_2, pre_eisdir_pos)?;
    code.extend_from_slice(&[0x41, 0xC7, 0x45, 0x08, 0, 0, 0, 0]);
    mov_r64_sext32(code, RAX, -21);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    done_p.push(code.len() - 4);

    let pre_attr_done_pos = code.len();
    for p in [pre_attr_done_1, pre_attr_done_2, pre_attr_done_3] {
        patch_rel32(code, p, pre_attr_done_pos)?;
    }
    // dwDesiredAccess in edx:
    // O_RDONLY(0) -> GENERIC_READ
    // O_WRONLY(1) -> (O_APPEND ? FILE_APPEND_DATA : GENERIC_WRITE)
    // O_RDWR(2)   -> GENERIC_READ | (O_APPEND ? FILE_APPEND_DATA : GENERIC_WRITE)
    mov_r32_imm32(code, RDX, WIN_GENERIC_READ);
    code.extend_from_slice(&[0x85, 0xED, 0x0F, 0x85, 0, 0, 0, 0]); // acc != 0 -> acc_non_ro
    let acc_non_ro = code.len() - 4;
    // O_RDONLY | O_TRUNC requires WIN_GENERIC_WRITE for TRUNCATE_EXISTING on Windows (matching Tier 0).
    code.extend_from_slice(&[0x41, 0xF7, 0xC6]);
    code.extend_from_slice(&(SYS_O_TRUNC as u32).to_le_bytes());
    code.extend_from_slice(&[0x74, 0x06]); // jz +6
    code.extend_from_slice(&[0x81, 0xCA]); // 6B: or edx, WIN_GENERIC_WRITE
    code.extend_from_slice(&WIN_GENERIC_WRITE.to_le_bytes());
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]); // jmp acc_done
    let acc_done_0 = code.len() - 4;
    let acc_non_ro_pos = code.len();
    patch_rel32(code, acc_non_ro, acc_non_ro_pos)?;
    mov_r32_imm32(code, RDX, WIN_GENERIC_WRITE);
    code.extend_from_slice(&[0x41, 0xF7, 0xC6]);
    code.extend_from_slice(&(SYS_O_APPEND as u32).to_le_bytes());
    code.extend_from_slice(&[0x74, 0x05]); // jz +5
    mov_r32_imm32(
        code,
        RDX,
        WIN_FILE_APPEND_DATA | WIN_FILE_READ_ATTRIBUTES | WIN_SYNCHRONIZE,
    );
    code.extend_from_slice(&[0x83, 0xFD, SYS_O_RDWR as u8, 0x75, 0x06]); // cmp ebp, 2; jne +6
    code.extend_from_slice(&[0x81, 0xCA]);
    code.extend_from_slice(&WIN_GENERIC_READ.to_le_bytes());
    let acc_done_pos = code.len();
    patch_rel32(code, acc_done_0, acc_done_pos)?;

    // dwCreationDisposition in eax:
    // CREAT|EXCL -> 1 (CREATE_NEW), CREAT|TRUNC -> 2 (CREATE_ALWAYS), CREAT -> 4 (OPEN_ALWAYS),
    // TRUNC -> 5 (TRUNCATE_EXISTING), else -> 3 (OPEN_EXISTING)
    mov_r32_imm32(code, RAX, 3); // OPEN_EXISTING
    code.extend_from_slice(&[0x41, 0xF7, 0xC6]);
    code.extend_from_slice(&(SYS_O_CREAT as u32).to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x84, 0, 0, 0, 0]); // jz no_creat
    let no_creat = code.len() - 4;
    mov_r32_imm32(code, RAX, 4); // OPEN_ALWAYS
    code.extend_from_slice(&[0x41, 0xF7, 0xC6]);
    code.extend_from_slice(&(SYS_O_EXCL as u32).to_le_bytes());
    code.extend_from_slice(&[0x74, 0x07]);
    mov_r32_imm32(code, RAX, 1); // CREATE_NEW
    code.extend_from_slice(&[0xEB, 0x10]); // jmp disp_done (16B below)
    code.extend_from_slice(&[0x41, 0xF7, 0xC6]); // 7B
    code.extend_from_slice(&(SYS_O_TRUNC as u32).to_le_bytes());
    code.extend_from_slice(&[0x74, 0x05]); // 2B
    mov_r32_imm32(code, RAX, 2); // 5B (CREATE_ALWAYS)
    code.extend_from_slice(&[0x90, 0x90]); // 2B -> total 16B!
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    let disp_done_1 = code.len() - 4;

    let no_creat_pos = code.len();
    patch_rel32(code, no_creat, no_creat_pos)?;
    code.extend_from_slice(&[0x41, 0xF7, 0xC6]);
    code.extend_from_slice(&(SYS_O_TRUNC as u32).to_le_bytes());
    code.extend_from_slice(&[0x74, 0x05]);
    mov_r32_imm32(code, RAX, 5); // TRUNCATE_EXISTING

    let disp_done_pos = code.len();
    patch_rel32(code, disp_done_1, disp_done_pos)?;

    // 3b. When `acc != O_RDONLY` with `O_TRUNC | O_APPEND` and `!(O_CREAT && O_EXCL)` (i.e.,
    // `dwCreationDisposition != CREATE_NEW [1]`):
    // Both `TRUNCATE_EXISTING (5)` and `CREATE_ALWAYS (2)` on an existing file require
    // `GENERIC_WRITE` (`FILE_WRITE_DATA`), which would disable atomic append if kept on the final
    // handle. Create/truncate first with a transient `GENERIC_WRITE` handle using `RAX`
    // (`CREATE_ALWAYS` when `O_CREAT`, `TRUNCATE_EXISTING` when `!O_CREAT`), `CloseHandle`, then
    // open with `OPEN_EXISTING (3)` and pure `FILE_APPEND_DATA` (without `FILE_WRITE_DATA`),
    // matching Windows `Tier 0` (`src/engine.rs`).
    code.extend_from_slice(&[0x85, 0xED, 0x0F, 0x84, 0, 0, 0, 0]); // acc == O_RDONLY -> skip
    let skip_pt_1 = code.len() - 4;
    code.extend_from_slice(&[0x41, 0xF7, 0xC6]);
    code.extend_from_slice(&(SYS_O_APPEND as u32).to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x84, 0, 0, 0, 0]); // !O_APPEND -> skip
    let skip_pt_2 = code.len() - 4;
    code.extend_from_slice(&[0x41, 0xF7, 0xC6]);
    code.extend_from_slice(&(SYS_O_TRUNC as u32).to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x84, 0, 0, 0, 0]); // !O_TRUNC -> skip
    let skip_pt_3 = code.len() - 4;
    code.extend_from_slice(&[0x83, 0xF8, 0x01, 0x0F, 0x84, 0, 0, 0, 0]); // eax == CREATE_NEW (1) -> skip
    let skip_pt_4 = code.len() - 4;

    store_rsp_q(code, 56, RDX); // save pure FILE_APPEND_DATA (+ optional GENERIC_READ) mask
    store_rsp_q(code, 32, RAX); // arg4 = CREATE_ALWAYS (2) or TRUNCATE_EXISTING (5)
    lea_r15(code, RCX, WIN_WPATH_SCRATCH_OFF);
    mov_r32_imm32(code, RDX, WIN_GENERIC_WRITE);
    mov_r32_imm32(code, R8, WIN_FILE_SHARE_ALL);
    mov_r32_imm32(code, R9, 0);
    mov_r32_imm32(
        code,
        RAX,
        WIN_FILE_ATTRIBUTE_NORMAL | WIN_FILE_FLAG_BACKUP_SEMANTICS,
    );
    store_rsp_q(code, 40, RAX);
    mov_r32_imm32(code, RAX, 0);
    store_rsp_q(code, 48, RAX);
    sink.call_iat_raw(code, WinImportKind::CreateFileW);
    code.extend_from_slice(&[0x48, 0x83, 0xF8, 0xFF, 0x0F, 0x84, 0, 0, 0, 0]); // INVALID_HANDLE_VALUE -> open_failed
    let open_failed_pretrunc = code.len() - 4;
    mov_rr(code, RCX, RAX);
    sink.call_iat_raw(code, WinImportKind::CloseHandle);
    load_rsp_q(code, RDX, 56); // restore pure FILE_APPEND_DATA access mask
    mov_r32_imm32(code, RAX, 3); // OPEN_EXISTING

    let skip_pt_pos = code.len();
    for p in [skip_pt_1, skip_pt_2, skip_pt_3, skip_pt_4] {
        patch_rel32(code, p, skip_pt_pos)?;
    }

    // 4. CreateFileW(wpath, dwDesiredAccess, FILE_SHARE_ALL, NULL, dwCreationDisposition, NORMAL|BACKUP_SEMANTICS, NULL)
    lea_r15(code, RCX, WIN_WPATH_SCRATCH_OFF);
    // rdx already dwDesiredAccess
    mov_r32_imm32(code, R8, WIN_FILE_SHARE_ALL);
    mov_r32_imm32(code, R9, 0);
    store_rsp_q(code, 32, RAX); // arg4 = dwCreationDisposition
    mov_r32_imm32(
        code,
        RAX,
        WIN_FILE_ATTRIBUTE_NORMAL | WIN_FILE_FLAG_BACKUP_SEMANTICS,
    );
    store_rsp_q(code, 40, RAX); // arg5 = dwFlagsAndAttributes
    mov_r32_imm32(code, RAX, 0);
    store_rsp_q(code, 48, RAX); // arg6 = NULL
    sink.call_iat_raw(code, WinImportKind::CreateFileW);
    code.extend_from_slice(&[0x48, 0x83, 0xF8, 0xFF, 0x0F, 0x84, 0, 0, 0, 0]); // INVALID_HANDLE_VALUE -> open_failed
    let open_failed = code.len() - 4;

    mov_rr(code, RBX, RAX); // rbx = file HANDLE

    // 5. Inspect attributes via GetFileInformationByHandle(rbx, &[rsp+64]).
    mov_rr(code, RCX, RBX);
    lea_rsp(code, RDX, 64);
    sink.call_iat_raw(code, WinImportKind::GetFileInformationByHandle);
    code.extend_from_slice(&[0x31, 0xF6]); // esi = is_dir = 0
    code.extend_from_slice(&[0x85, 0xC0, 0x74, 0x0C]); // if fail skip check
    code.extend_from_slice(&[0xF7, 0x44, 0x24, 0x40]);
    code.extend_from_slice(&WIN_FILE_ATTRIBUTE_DIRECTORY.to_le_bytes());
    code.extend_from_slice(&[0x74, 0x02, 0xFF, 0xC6]); // jz +2; inc esi

    // If O_DIRECTORY set and !is_dir -> CloseHandle, release slot, -20 (-ENOTDIR).
    code.extend_from_slice(&[0x41, 0xF7, 0xC6]);
    code.extend_from_slice(&(SYS_O_DIRECTORY as u32).to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x84, 0, 0, 0, 0]);
    let skip_dir_chk = code.len() - 4;
    code.extend_from_slice(&[0x85, 0xF6, 0x0F, 0x84, 0, 0, 0, 0]); // is_dir == 0 -> fail_enotdir
    let fail_enotdir = code.len() - 4;
    let skip_dir_chk_pos = code.len();
    patch_rel32(code, skip_dir_chk, skip_dir_chk_pos)?;

    // If is_dir && needs_write (`acc != O_RDONLY || (flags & (O_CREAT|O_TRUNC|O_APPEND)) != 0`)
    // -> CloseHandle, release slot, -21 (-EISDIR), matching Tier 0.
    code.extend_from_slice(&[0x85, 0xF6, 0x0F, 0x84, 0, 0, 0, 0]);
    let skip_eisdir = code.len() - 4;
    code.extend_from_slice(&[0x85, 0xED, 0x0F, 0x85, 0, 0, 0, 0]);
    let fail_eisdir_1 = code.len() - 4;
    code.extend_from_slice(&[0x41, 0xF7, 0xC6]);
    code.extend_from_slice(&WIN_OPEN_WRITE_FLAGS.to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x85, 0, 0, 0, 0]);
    let fail_eisdir_2 = code.len() - 4;
    let skip_eisdir_pos = code.len();
    patch_rel32(code, skip_eisdir, skip_eisdir_pos)?;

    // 6. Publish VFD slot: [r13+0] = handle, [r13+8] = tag_flags.
    code.extend_from_slice(&[0x49, 0x89, 0x5D, 0x00]); // mov [r13], rbx
    mov_r32_imm32(code, RAX, u32::from(VFD_KIND_FILE));
    // can_read if acc == 0 || acc == 2 -> (ebp & 1) == 0
    code.extend_from_slice(&[
        0xF7,
        0xC5,
        0x01,
        0x00,
        0x00,
        0x00,
        0x75,
        0x03,
        0x83,
        0xC8,
        VFD_CAN_READ,
    ]);
    // can_write if acc == 1 || acc == 2 -> ebp != 0
    code.extend_from_slice(&[0x85, 0xED, 0x74, 0x03, 0x83, 0xC8, VFD_CAN_WRITE]);
    // WIN_VFD_IS_DIR if esi != 0
    code.extend_from_slice(&[0x85, 0xF6, 0x74, 0x05, 0x0D]);
    code.extend_from_slice(&WIN_VFD_IS_DIR.to_le_bytes());
    code.extend_from_slice(&[0x0F, 0xAE, 0xF0]); // mfence
    code.extend_from_slice(&[0x41, 0x89, 0x45, 0x08]); // mov [r13 + 8], eax
    mov_rr(code, RAX, R12); // return vfd
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    done_p.push(code.len() - 4);

    // CloseHandle + release slot error paths:
    let fail_enotdir_pos = code.len();
    patch_rel32(code, fail_enotdir, fail_enotdir_pos)?;
    mov_rr(code, RCX, RBX);
    sink.call_iat_raw(code, WinImportKind::CloseHandle);
    code.extend_from_slice(&[0x41, 0xC7, 0x45, 0x08, 0, 0, 0, 0]);
    mov_r64_sext32(code, RAX, -20);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    done_p.push(code.len() - 4);

    let fail_eisdir_pos = code.len();
    patch_rel32(code, fail_eisdir_1, fail_eisdir_pos)?;
    patch_rel32(code, fail_eisdir_2, fail_eisdir_pos)?;
    mov_rr(code, RCX, RBX);
    sink.call_iat_raw(code, WinImportKind::CloseHandle);
    code.extend_from_slice(&[0x41, 0xC7, 0x45, 0x08, 0, 0, 0, 0]);
    mov_r64_sext32(code, RAX, -21);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    done_p.push(code.len() - 4);

    // CreateFileW failed: release VFD slot, check if ERROR_ACCESS_DENIED(5) or
    // ERROR_INVALID_PARAMETER(87) (NTFS/FAT `TRUNCATE_EXISTING`/`CREATE_ALWAYS` on a directory
    // with `FILE_FLAG_BACKUP_SEMANTICS`) when `!(O_CREAT && O_EXCL)` and `needs_write`
    // (`acc != O_RDONLY || (flags & (O_CREAT|O_TRUNC|O_APPEND)) != 0`) -> -21 EISDIR!
    let open_failed_pos = code.len();
    patch_rel32(code, open_failed, open_failed_pos)?;
    patch_rel32(code, open_failed_pretrunc, open_failed_pos)?;
    sink.call_iat_raw(code, WinImportKind::GetLastError);
    mov_rr(code, RBX, RAX); // save Win32 error
    code.extend_from_slice(&[0x41, 0xC7, 0x45, 0x08, 0, 0, 0, 0]); // release slot
    code.extend_from_slice(&[0x83, 0xFB, 5, 0x0F, 0x84, 0, 0, 0, 0]); // cmp ebx, 5; je err_candidate
    let err_candidate = code.len() - 4;
    code.extend_from_slice(&[0x83, 0xFB, 87, 0x0F, 0x85, 0, 0, 0, 0]); // cmp ebx, 87; jne map_err
    let map_err_1 = code.len() - 4;
    let err_candidate_pos = code.len();
    patch_rel32(code, err_candidate, err_candidate_pos)?;
    // Skip -EISDIR override when O_CREAT && O_EXCL (existing directory -> -EEXIST).
    code.extend_from_slice(&[0x44, 0x89, 0xF0, 0x25]); // mov eax, r14d; and eax, CREAT|EXCL
    code.extend_from_slice(&WIN_OPEN_CREAT_EXCL.to_le_bytes());
    code.extend_from_slice(&[0x3D]); // cmp eax, CREAT|EXCL; je map_err
    code.extend_from_slice(&WIN_OPEN_CREAT_EXCL.to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x84, 0, 0, 0, 0]);
    let map_err_excl = code.len() - 4;
    code.extend_from_slice(&[0x85, 0xED, 0x0F, 0x85, 0, 0, 0, 0]); // acc != O_RDONLY -> check_dir_attr
    let check_dir_attr = code.len() - 4;
    code.extend_from_slice(&[0x41, 0xF7, 0xC6]);
    code.extend_from_slice(&WIN_OPEN_WRITE_FLAGS.to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x84, 0, 0, 0, 0]); // !needs_write -> map_err
    let map_err_2 = code.len() - 4;
    let check_dir_attr_pos = code.len();
    patch_rel32(code, check_dir_attr, check_dir_attr_pos)?;
    lea_r15(code, RCX, WIN_WPATH_SCRATCH_OFF);
    mov_r32_imm32(code, RDX, 0);
    lea_rsp(code, R8, 120);
    sink.call_iat_raw(code, WinImportKind::GetFileAttributesExW);
    code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x84, 0, 0, 0, 0]);
    let map_err_3 = code.len() - 4;
    code.extend_from_slice(&[0xF7, 0x44, 0x24, 120]);
    code.extend_from_slice(&WIN_FILE_ATTRIBUTE_DIRECTORY.to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x84, 0, 0, 0, 0]);
    let map_err_4 = code.len() - 4;
    mov_r64_sext32(code, RAX, -21); // -EISDIR
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    done_p.push(code.len() - 4);

    let map_err_pos = code.len();
    for p in [map_err_1, map_err_excl, map_err_2, map_err_3, map_err_4] {
        patch_rel32(code, p, map_err_pos)?;
    }
    mov_rr(code, RAX, RBX);
    sink.call_helper(code, WinHelperStubKind::ErrToNegErrno);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    done_p.push(code.len() - 4);

    let emfile_pos = code.len();
    for p in emfile_p {
        patch_rel32(code, p, emfile_pos)?;
    }
    mov_r64_sext32(code, RAX, -24);

    let done_pos = code.len();
    for p in done_p {
        patch_rel32(code, p, done_pos)?;
    }
    emit_stub_epilogue(code, frame);
    Ok(())
}

/// `SysRead(rdi=vfd, rsi=buf_ptr, rdx=len, rcx=cap_mask) -> rax`.
#[expect(
    clippy::too_many_lines,
    reason = "dispatches stdin, file ReadFile, socket recv, and loopback-UDP eventfd counter read"
)]
fn emit_stub_sys_read(code: &mut Vec<u8>, sink: &mut WinStubPatchSink<'_>) -> Result<(), AotError> {
    // Frame 176B: [0..40) shadow+overlapped, [48] nread_u32, [56] saved_sock, [64..80) EVENTFD WSAPOLLFD (16B), [80..144) 64B UDP drain buf, [144..160) socket WSAPOLLFD (16B), [160..168) saved_lock_ptr
    let frame = 176i32;
    emit_stub_prologue(code, frame);
    mov_rr(code, R12, RDI); // vfd
    mov_rr(code, R13, RSI); // buf
    mov_rr(code, R14, RDX); // len
    mov_rr(code, RBP, RCX); // cap_mask

    let mut ebadf_p = Vec::new();
    let mut eperm_p = Vec::new();
    let mut einval_p = Vec::new();
    let mut eisdir_p = Vec::new();
    let mut done_p = Vec::new();

    // vfd < 0 || vfd == 1 || vfd == 2 -> -EBADF
    code.extend_from_slice(&[0x4D, 0x85, 0xE4, 0x0F, 0x88, 0, 0, 0, 0]);
    ebadf_p.push(code.len() - 4);
    code.extend_from_slice(&[0x49, 0x83, 0xFC, 1, 0x0F, 0x84, 0, 0, 0, 0]);
    ebadf_p.push(code.len() - 4);
    code.extend_from_slice(&[0x49, 0x83, 0xFC, 2, 0x0F, 0x84, 0, 0, 0, 0]);
    ebadf_p.push(code.len() - 4);

    // vfd == 0 (stdin)
    code.extend_from_slice(&[0x4D, 0x85, 0xE4, 0x0F, 0x85, 0, 0, 0, 0]);
    let not_stdin = code.len() - 4;
    code.extend_from_slice(&[0x48, 0xF7, 0xC5]);
    code.extend_from_slice(&(CAP_STDIO as u32).to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x84, 0, 0, 0, 0]);
    eperm_p.push(code.len() - 4);
    mov_r32_imm32(code, RCX, WIN_STD_INPUT_HANDLE.cast_unsigned());
    sink.call_iat_raw(code, WinImportKind::GetStdHandle);
    mov_rr(code, RBX, RAX);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    let do_readfile_from_stdin = code.len() - 4;

    // vfd >= 3: check (CAP_FS_READ | CAP_NET) BEFORE VFD lookup (matching Tier 0), then lookup VFD slot -> rbx = slot_ptr, eax = tag_flags
    let not_stdin_pos = code.len();
    patch_rel32(code, not_stdin, not_stdin_pos)?;
    code.extend_from_slice(&[0x48, 0xF7, 0xC5]);
    code.extend_from_slice(&((CAP_FS_READ | CAP_NET) as u32).to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x84, 0, 0, 0, 0]);
    eperm_p.push(code.len() - 4);
    emit_win_vfd_lookup(code, R12, RBX, &mut ebadf_p);
    mov_rr(code, RSI, RAX); // esi = tag_flags
    code.extend_from_slice(&[0x83, 0xE0, VFD_KIND_MASK]); // eax = kind

    // KIND_FILE (1)
    code.extend_from_slice(&[0x83, 0xF8, VFD_KIND_FILE, 0x0F, 0x85, 0, 0, 0, 0]);
    let not_file = code.len() - 4;
    code.extend_from_slice(&[0x48, 0xF7, 0xC5]);
    code.extend_from_slice(&(CAP_FS_READ as u32).to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x84, 0, 0, 0, 0]);
    eperm_p.push(code.len() - 4);
    code.extend_from_slice(&[0xF7, 0xC6, VFD_CAN_READ, 0, 0, 0, 0x0F, 0x84, 0, 0, 0, 0]);
    ebadf_p.push(code.len() - 4);
    code.extend_from_slice(&[0xF7, 0xC6]);
    code.extend_from_slice(&WIN_VFD_IS_DIR.to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x85, 0, 0, 0, 0]);
    eisdir_p.push(code.len() - 4);
    code.extend_from_slice(&[0x48, 0x8B, 0x1B]); // rbx = handle

    // Common ReadFile path (rbx = HANDLE, r13 = buf, r14 = len)
    let readfile_pos = code.len();
    patch_rel32(code, do_readfile_from_stdin, readfile_pos)?;
    code.extend_from_slice(&[0x4D, 0x85, 0xF6, 0x0F, 0x85, 0, 0, 0, 0]); // len == 0 -> return 0
    let rf_nonzero = code.len() - 4;
    mov_r32_imm32(code, RAX, 0);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    done_p.push(code.len() - 4);
    let rf_nonzero_pos = code.len();
    patch_rel32(code, rf_nonzero, rf_nonzero_pos)?;
    mov_rr(code, RCX, RBX);
    mov_rr(code, RDX, R13);
    mov_rr(code, R8, R14);
    code.extend_from_slice(&[
        0x49, 0x81, 0xF8, 0x00, 0x00, 0xFF, 0x7F, 0x76, 0x06, 0x41, 0xB8, 0x00, 0x00, 0xFF, 0x7F,
    ]);
    lea_rsp(code, R9, 48);
    code.extend_from_slice(&[0xC7, 0x44, 0x24, 0x30, 0, 0, 0, 0]);
    code.extend_from_slice(&[0x48, 0xC7, 0x44, 0x24, 0x20, 0, 0, 0, 0]);
    sink.call_iat_raw(code, WinImportKind::ReadFile);
    code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x84, 0, 0, 0, 0]);
    let rf_err = code.len() - 4;
    code.extend_from_slice(&[0x8B, 0x44, 0x24, 0x30]); // eax = nread (zero-extended to rax)
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    done_p.push(code.len() - 4);
    let rf_err_pos = code.len();
    patch_rel32(code, rf_err, rf_err_pos)?;
    sink.call_iat_raw(code, WinImportKind::GetLastError);
    // ERROR_BROKEN_PIPE (109) or ERROR_HANDLE_EOF (38) -> return 0 (EOF)
    code.extend_from_slice(&[0x83, 0xF8, 109, 0x74, 0x05, 0x83, 0xF8, 38, 0x75, 0x07]);
    mov_r32_imm32(code, RAX, 0); // 2B
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]); // 5B -> total 7B!
    done_p.push(code.len() - 4);
    sink.call_helper(code, WinHelperStubKind::ErrToNegErrno);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    done_p.push(code.len() - 4);

    // KIND_SOCKET (2)
    let not_file_pos = code.len();
    patch_rel32(code, not_file, not_file_pos)?;
    code.extend_from_slice(&[0x83, 0xF8, VFD_KIND_SOCKET, 0x0F, 0x85, 0, 0, 0, 0]);
    let not_sock = code.len() - 4;
    code.extend_from_slice(&[0x48, 0xF7, 0xC5]);
    code.extend_from_slice(&(CAP_NET as u32).to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x84, 0, 0, 0, 0]);
    eperm_p.push(code.len() - 4);
    // Check unbound/non-connected TCP -> -107 (-ENOTCONN)
    code.extend_from_slice(&[0xF7, 0xC6, VFD_SOCK_DGRAM, 0, 0, 0, 0x75, 0x16]); // if DGRAM skip 22B
    code.extend_from_slice(&[0xF7, 0xC6]); // 6B
                                           // A `SOCK_NONBLOCK` connect that returned -EINPROGRESS leaves `CONNECTING` set until the
                                           // caller re-issues `SysConnect`; the socket is already usable once the handshake finished.
    code.extend_from_slice(&WIN_VFD_TCP_ACTIVE.to_le_bytes());
    code.extend_from_slice(&[0x75, 0x0E]); // 2B -> skip 14B
    mov_r64_sext32(code, RAX, -107); // 7B
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]); // 5B
    done_p.push(code.len() - 4);
    code.extend_from_slice(&[0x90, 0x90]); // 2B -> 14B; 6+2+14 = 22B!
                                           // recv(sock, buf, clamped_len, 0); retry via WSAPoll on WSAEWOULDBLOCK for blocking VFDs
    let recv_retry = code.len();
    code.extend_from_slice(&[0x48, 0x8B, 0x0B]); // rcx = sock
    mov_rr(code, RDX, R13);
    mov_rr(code, R8, R14);
    code.extend_from_slice(&[
        0x49, 0x81, 0xF8, 0x00, 0x00, 0xFF, 0x7F, 0x76, 0x06, 0x41, 0xB8, 0x00, 0x00, 0xFF, 0x7F,
    ]);
    mov_r32_imm32(code, R9, 0);
    sink.call_iat_raw(code, WinImportKind::Recv);
    code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x88, 0, 0, 0, 0]); // < 0 -> WSAGetLastError
    let recv_err = code.len() - 4;
    code.extend_from_slice(&[0x48, 0x63, 0xC0, 0xE9, 0, 0, 0, 0]);
    done_p.push(code.len() - 4);
    let recv_err_pos = code.len();
    patch_rel32(code, recv_err, recv_err_pos)?;
    sink.call_iat_raw(code, WinImportKind::WsaGetLastError);
    emit_win_blocking_wouldblock_wait(
        code,
        sink,
        RSI,
        144,
        WIN_POLLRDNORM,
        &mut ebadf_p,
        |code| {
            code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
            let back = code.len() - 4;
            patch_rel32(code, back, recv_retry)
        },
    )?;
    // Unbound nonblocking UDP recv on Windows returns WSAEINVAL (10022); map to -11 (-EAGAIN) only when BOTH DGRAM and NONBLOCK are set!
    code.extend_from_slice(&[0x3D]);
    code.extend_from_slice(&10022u32.to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x85, 0, 0, 0, 0]);
    let recv_map_err = code.len() - 4;
    let dgram_nb_mask = u32::from(VFD_SOCK_DGRAM) | WIN_VFD_NONBLOCK;
    code.extend_from_slice(&[0x89, 0xF1]); // mov ecx, esi
    code.extend_from_slice(&[0x81, 0xE1]); // and ecx, dgram_nb_mask
    code.extend_from_slice(&dgram_nb_mask.to_le_bytes());
    code.extend_from_slice(&[0x81, 0xF9]); // cmp ecx, dgram_nb_mask
    code.extend_from_slice(&dgram_nb_mask.to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x85, 0, 0, 0, 0]); // jne recv_map_err_pos
    let recv_map_err2 = code.len() - 4;
    mov_r64_sext32(code, RAX, -11);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    done_p.push(code.len() - 4);
    let recv_map_err_pos = code.len();
    patch_rel32(code, recv_map_err, recv_map_err_pos)?;
    patch_rel32(code, recv_map_err2, recv_map_err_pos)?;
    sink.call_helper(code, WinHelperStubKind::ErrToNegErrno);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    done_p.push(code.len() - 4);

    // KIND_EPOLL (3) -> -EINVAL (if CAP_NET) else -EPERM
    let not_sock_pos = code.len();
    patch_rel32(code, not_sock, not_sock_pos)?;
    code.extend_from_slice(&[0x48, 0xF7, 0xC5]);
    code.extend_from_slice(&(CAP_NET as u32).to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x84, 0, 0, 0, 0]);
    eperm_p.push(code.len() - 4);
    code.extend_from_slice(&[0x83, 0xF8, VFD_KIND_EVENTFD, 0x0F, 0x85, 0, 0, 0, 0]);
    einval_p.push(code.len() - 4);

    // KIND_EVENTFD (4): requires len >= 8.
    code.extend_from_slice(&[0x49, 0x83, 0xFE, 8, 0x0F, 0x82, 0, 0, 0, 0]);
    einval_p.push(code.len() - 4);
    // [rsp + 56] tracks the initial SOCKET handle captured under [rbx + 24] to detect ABA slot reuse.
    mov_r32_imm32(code, RAX, 0);
    store_rsp_q(code, 56, RAX);
    // Spin loop on [rbx + 24]
    let efd_retry = code.len();
    let efd_lock = code.len();
    code.extend_from_slice(&[
        0xF0, 0x0F, 0xBA, 0x6B, 24, 0x00, 0x73, 0x07, 0xF3, 0x90, 0xE9, 0, 0, 0, 0,
    ]);
    let efd_lock_back = code.len() - 4;
    patch_rel32(code, efd_lock_back, efd_lock)?;
    // Re-validate [rbx + 8] (`tag_flags > 0 && kind == VFD_KIND_EVENTFD`) and `[rbx + 0] == saved_sock`
    // under [rbx + 24] so concurrent SysClose + slot reuse cannot livelock or read an unrelated socket.
    code.extend_from_slice(&[0x8B, 0x43, 8]); // eax = tag_flags
    code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x8E, 0, 0, 0, 0]);
    let efd_ulk_ebadf_1 = code.len() - 4;
    code.extend_from_slice(&[
        0x89,
        0xC1,
        0x83,
        0xE1,
        VFD_KIND_MASK,
        0x83,
        0xF9,
        VFD_KIND_EVENTFD,
        0x0F,
        0x85,
        0,
        0,
        0,
        0,
    ]);
    let efd_ulk_ebadf_2 = code.len() - 4;
    code.extend_from_slice(&[0x48, 0x8B, 0x13]); // rdx = cur_sock ([rbx + 0])
    code.extend_from_slice(&[0x48, 0x85, 0xD2, 0x0F, 0x84, 0, 0, 0, 0]);
    let efd_ulk_ebadf_3 = code.len() - 4;
    load_rsp_q(code, RCX, 56); // saved_sock
    code.extend_from_slice(&[0x48, 0x85, 0xC9, 0x0F, 0x85, 0, 0, 0, 0]); // saved_sock != 0 -> chk_saved
    let efd_chk_saved = code.len() - 4;
    store_rsp_q(code, 56, RDX); // first locked pass: capture initial SOCKET handle
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    let efd_sock_ok_p = code.len() - 4;
    let efd_chk_saved_pos = code.len();
    patch_rel32(code, efd_chk_saved, efd_chk_saved_pos)?;
    code.extend_from_slice(&[0x48, 0x39, 0xD1, 0x0F, 0x85, 0, 0, 0, 0]); // saved_sock != cur_sock -> EBADF
    let efd_ulk_ebadf_4 = code.len() - 4;
    let efd_sock_ok_pos = code.len();
    patch_rel32(code, efd_sock_ok_p, efd_sock_ok_pos)?;

    code.extend_from_slice(&[0x4C, 0x8B, 0x43, 16]); // mov r8, [rbx + 16] (counter)
    code.extend_from_slice(&[0x4D, 0x85, 0xC0, 0x0F, 0x84, 0, 0, 0, 0]); // counter == 0 -> efd_empty
    let efd_empty = code.len() - 4;
    // Non-zero counter: save in r14, clear counter to 0, drain UDP self-socket, unlock, write 8B to [r13], return 8.
    mov_rr(code, R14, R8);
    code.extend_from_slice(&[0x48, 0xC7, 0x43, 16, 0, 0, 0, 0]);
    let drain_lp = code.len();
    code.extend_from_slice(&[0x48, 0x8B, 0x0B]); // rcx = sock
    lea_rsp(code, RDX, 80);
    mov_r32_imm32(code, R8, 64);
    mov_r32_imm32(code, R9, 0);
    sink.call_iat_raw(code, WinImportKind::Recv);
    code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x8F, 0, 0, 0, 0]);
    let drain_back = code.len() - 4;
    patch_rel32(code, drain_back, drain_lp)?;
    code.extend_from_slice(&[0xC7, 0x43, 24, 0, 0, 0, 0]); // unlock
    code.extend_from_slice(&[0x4D, 0x89, 0x75, 0x00]); // mov [r13], r14
    mov_r32_imm32(code, RAX, 8);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    done_p.push(code.len() - 4);

    let efd_empty_pos = code.len();
    patch_rel32(code, efd_empty, efd_empty_pos)?;
    // Capture `cur_sock` (`rdx`) and `tag_flags` (`eax`) BEFORE releasing [rbx + 24].
    store_rsp_q(code, 64, RDX); // WSAPOLLFD.fd
    code.extend_from_slice(&[0x89, 0xC1]); // ecx = tag_flags
    code.extend_from_slice(&[0xC7, 0x43, 24, 0, 0, 0, 0]); // unlock
    code.extend_from_slice(&[0xF7, 0xC1]);
    code.extend_from_slice(&WIN_VFD_NONBLOCK.to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x84, 0, 0, 0, 0]);
    let efd_block = code.len() - 4;
    mov_r64_sext32(code, RAX, -11); // -EAGAIN
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    done_p.push(code.len() - 4);
    let efd_block_pos = code.len();
    patch_rel32(code, efd_block, efd_block_pos)?;
    // Acquire per-slot single-poller lock `[rbx + 28]` non-blockingly before `WSAPoll`:
    // if contended, sleep 1 ms and retry `efd_retry`; otherwise re-check `[rbx + 8] > 0` and
    // `[rbx + 0] == [rsp + 56]`, run `WSAPoll(..., 1, 5)`, and immediately release `[rbx + 28]`.
    code.extend_from_slice(&[0xF0, 0x0F, 0xBA, 0x6B, 28, 0x00]); // lock bts dword ptr [rbx + 28], 0
    code.extend_from_slice(&[0x0F, 0x83, 0, 0, 0, 0]); // jnc efd_got_plk
    let efd_got_plk_p = code.len() - 4;
    mov_r32_imm32(code, RCX, 1);
    sink.call_iat_raw(code, WinImportKind::Sleep);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    let efd_contended_back = code.len() - 4;
    patch_rel32(code, efd_contended_back, efd_retry)?;

    let efd_got_plk_pos = code.len();
    patch_rel32(code, efd_got_plk_p, efd_got_plk_pos)?;
    code.extend_from_slice(&[0x8B, 0x43, 8]); // eax = tag_flags
    code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x8E, 0, 0, 0, 0]); // <= 0 -> efd_plk_ulk_ebadf
    let efd_plk_ulk_ebadf_1 = code.len() - 4;
    code.extend_from_slice(&[0x48, 0x8B, 0x13]); // rdx = [rbx + 0]
    load_rsp_q(code, RCX, 56); // saved_sock
    code.extend_from_slice(&[0x48, 0x39, 0xD1, 0x0F, 0x85, 0, 0, 0, 0]); // saved_sock != cur_sock -> efd_plk_ulk_ebadf
    let efd_plk_ulk_ebadf_2 = code.len() - 4;

    mov_r32_imm32(code, RAX, u32::from(WIN_POLLRDNORM));
    store_rsp_d(code, 72, RAX);
    mov_r32_imm32(code, RAX, 0);
    store_rsp_d(code, 76, RAX);
    lea_rsp(code, RCX, 64);
    mov_r32_imm32(code, RDX, 1);
    mov_r32_imm32(code, R8, 5);
    sink.call_iat_raw(code, WinImportKind::WsaPoll);
    code.extend_from_slice(&[0xC7, 0x43, 28, 0, 0, 0, 0]); // release [rbx + 28] (preserves eax!)
    code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x88, 0, 0, 0, 0]); // < 0 -> -EBADF
    ebadf_p.push(code.len() - 4);
    code.extend_from_slice(&[0x0F, 0x84, 0, 0, 0, 0]); // == 0 -> efd_retry
    let efd_timeout_back = code.len() - 4;
    patch_rel32(code, efd_timeout_back, efd_retry)?;
    code.extend_from_slice(&[0x0F, 0xB7, 0x54, 0x24, 74]); // edx = pollfd.revents
    code.extend_from_slice(&[0xF7, 0xC2]);
    code.extend_from_slice(&u32::from(WIN_POLLNVAL | WIN_POLLERR | WIN_POLLHUP).to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x85, 0, 0, 0, 0]); // invalid/closed -> -EBADF
    ebadf_p.push(code.len() - 4);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    let efd_retry_back = code.len() - 4;
    patch_rel32(code, efd_retry_back, efd_retry)?;

    let efd_plk_ulk_ebadf_pos = code.len();
    patch_rel32(code, efd_plk_ulk_ebadf_1, efd_plk_ulk_ebadf_pos)?;
    patch_rel32(code, efd_plk_ulk_ebadf_2, efd_plk_ulk_ebadf_pos)?;
    code.extend_from_slice(&[0xC7, 0x43, 28, 0, 0, 0, 0]); // release [rbx + 28]
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    ebadf_p.push(code.len() - 4);

    let efd_ulk_ebadf_pos = code.len();
    for p in [
        efd_ulk_ebadf_1,
        efd_ulk_ebadf_2,
        efd_ulk_ebadf_3,
        efd_ulk_ebadf_4,
    ] {
        patch_rel32(code, p, efd_ulk_ebadf_pos)?;
    }
    code.extend_from_slice(&[0xC7, 0x43, 24, 0, 0, 0, 0]); // unlock
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    ebadf_p.push(code.len() - 4);

    let mut emit_err = |patches: &[usize], err: i32| -> Result<(), AotError> {
        if patches.is_empty() {
            return Ok(());
        }
        let pos = code.len();
        for &p in patches {
            patch_rel32(code, p, pos)?;
        }
        mov_r64_sext32(code, RAX, err);
        code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
        done_p.push(code.len() - 4);
        Ok(())
    };
    emit_err(&ebadf_p, -9)?;
    emit_err(&eperm_p, -1)?;
    emit_err(&einval_p, -22)?;
    emit_err(&eisdir_p, -21)?;

    let done_pos = code.len();
    for p in done_p {
        patch_rel32(code, p, done_pos)?;
    }
    emit_stub_epilogue(code, frame);
    Ok(())
}

/// `SysWrite(rdi=vfd, rsi=buf_ptr, rdx=len, rcx=cap_mask) -> rax`.
#[expect(
    clippy::too_many_lines,
    reason = "dispatches stdout/stderr, file WriteFile, socket send, and loopback-UDP eventfd counter write"
)]
fn emit_stub_sys_write(
    code: &mut Vec<u8>,
    sink: &mut WinStubPatchSink<'_>,
) -> Result<(), AotError> {
    let frame = 128i32; // [0..40) shadow+overlapped, [48] nwritten, [56] 1-byte wake, [64] saved_sock, [80..96) WSAPOLLFD, [96..104) saved_lock_ptr
    emit_stub_prologue(code, frame);
    mov_rr(code, R12, RDI); // vfd
    mov_rr(code, R13, RSI); // buf
    mov_rr(code, R14, RDX); // len
    mov_rr(code, RBP, RCX); // cap_mask

    let mut ebadf_p = Vec::new();
    let mut eperm_p = Vec::new();
    let mut einval_p = Vec::new();
    let mut done_p = Vec::new();

    // vfd <= 0 -> -EBADF
    code.extend_from_slice(&[0x4D, 0x85, 0xE4, 0x0F, 0x8E, 0, 0, 0, 0]);
    ebadf_p.push(code.len() - 4);

    // vfd == 1 || vfd == 2 -> stdout/stderr
    code.extend_from_slice(&[0x49, 0x83, 0xFC, 2, 0x0F, 0x87, 0, 0, 0, 0]);
    let not_stdio = code.len() - 4;
    code.extend_from_slice(&[0x48, 0xF7, 0xC5]);
    code.extend_from_slice(&(CAP_STDIO as u32).to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x84, 0, 0, 0, 0]);
    eperm_p.push(code.len() - 4);
    mov_r32_imm32(code, RCX, WIN_STD_OUTPUT_HANDLE.cast_unsigned());
    code.extend_from_slice(&[0x49, 0x83, 0xFC, 2, 0x75, 0x05]);
    mov_r32_imm32(code, RCX, WIN_STD_ERROR_HANDLE.cast_unsigned());
    sink.call_iat_raw(code, WinImportKind::GetStdHandle);
    mov_rr(code, RBX, RAX);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    let do_writefile_stdio = code.len() - 4;

    // vfd >= 3: check (CAP_FS_WRITE | CAP_NET) BEFORE VFD lookup (matching Tier 0), then lookup VFD slot -> rbx, eax = tag_flags
    let not_stdio_pos = code.len();
    patch_rel32(code, not_stdio, not_stdio_pos)?;
    code.extend_from_slice(&[0x48, 0xF7, 0xC5]);
    code.extend_from_slice(&((CAP_FS_WRITE | CAP_NET) as u32).to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x84, 0, 0, 0, 0]);
    eperm_p.push(code.len() - 4);
    emit_win_vfd_lookup(code, R12, RBX, &mut ebadf_p);
    mov_rr(code, RSI, RAX);
    code.extend_from_slice(&[0x83, 0xE0, VFD_KIND_MASK]);

    // KIND_FILE (1)
    code.extend_from_slice(&[0x83, 0xF8, VFD_KIND_FILE, 0x0F, 0x85, 0, 0, 0, 0]);
    let not_file = code.len() - 4;
    code.extend_from_slice(&[0x48, 0xF7, 0xC5]);
    code.extend_from_slice(&(CAP_FS_WRITE as u32).to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x84, 0, 0, 0, 0]);
    eperm_p.push(code.len() - 4);
    code.extend_from_slice(&[0xF7, 0xC6, VFD_CAN_WRITE, 0, 0, 0, 0x0F, 0x84, 0, 0, 0, 0]);
    ebadf_p.push(code.len() - 4);
    code.extend_from_slice(&[0x48, 0x8B, 0x1B]); // rbx = handle

    let wf_pos = code.len();
    patch_rel32(code, do_writefile_stdio, wf_pos)?;
    code.extend_from_slice(&[0x4D, 0x85, 0xF6, 0x0F, 0x85, 0, 0, 0, 0]);
    let wf_nonzero = code.len() - 4;
    mov_r32_imm32(code, RAX, 0);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    done_p.push(code.len() - 4);
    let wf_nonzero_pos = code.len();
    patch_rel32(code, wf_nonzero, wf_nonzero_pos)?;
    mov_rr(code, RCX, RBX);
    mov_rr(code, RDX, R13);
    mov_rr(code, R8, R14);
    code.extend_from_slice(&[
        0x49, 0x81, 0xF8, 0x00, 0x00, 0xFF, 0x7F, 0x76, 0x06, 0x41, 0xB8, 0x00, 0x00, 0xFF, 0x7F,
    ]);
    lea_rsp(code, R9, 48);
    code.extend_from_slice(&[0xC7, 0x44, 0x24, 0x30, 0, 0, 0, 0]);
    code.extend_from_slice(&[0x48, 0xC7, 0x44, 0x24, 0x20, 0, 0, 0, 0]);
    sink.call_iat_raw(code, WinImportKind::WriteFile);
    code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x84, 0, 0, 0, 0]);
    let wf_err = code.len() - 4;
    code.extend_from_slice(&[0x8B, 0x44, 0x24, 0x30, 0xE9, 0, 0, 0, 0]);
    done_p.push(code.len() - 4);
    let wf_err_pos = code.len();
    patch_rel32(code, wf_err, wf_err_pos)?;
    sink.call_iat_raw(code, WinImportKind::GetLastError);
    sink.call_helper(code, WinHelperStubKind::ErrToNegErrno);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    done_p.push(code.len() - 4);

    // KIND_SOCKET (2)
    let not_file_pos = code.len();
    patch_rel32(code, not_file, not_file_pos)?;
    code.extend_from_slice(&[0x83, 0xF8, VFD_KIND_SOCKET, 0x0F, 0x85, 0, 0, 0, 0]);
    let not_sock = code.len() - 4;
    code.extend_from_slice(&[0x48, 0xF7, 0xC5]);
    code.extend_from_slice(&(CAP_NET as u32).to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x84, 0, 0, 0, 0]);
    eperm_p.push(code.len() - 4);
    // Unconnected TCP -> -32 (-EPIPE); unconnected UDP -> -89 (-EDESTADDRREQ).
    // `CONNECTING` (non-blocking connect in flight or finished but not yet collected) is active.
    code.extend_from_slice(&[0xF7, 0xC6]);
    code.extend_from_slice(&WIN_VFD_TCP_ACTIVE.to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x85, 0, 0, 0, 0]); // connected -> do send
    let sock_connected = code.len() - 4;
    mov_r64_sext32(code, RAX, -32);
    code.extend_from_slice(&[0xF7, 0xC6, VFD_SOCK_DGRAM, 0, 0, 0, 0x74, 0x07]);
    mov_r64_sext32(code, RAX, -89);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    done_p.push(code.len() - 4);

    let sock_conn_pos = code.len();
    patch_rel32(code, sock_connected, sock_conn_pos)?;
    let send_retry = code.len();
    code.extend_from_slice(&[0x48, 0x8B, 0x0B]); // rcx = sock
    mov_rr(code, RDX, R13);
    mov_rr(code, R8, R14);
    code.extend_from_slice(&[
        0x49, 0x81, 0xF8, 0x00, 0x00, 0xFF, 0x7F, 0x76, 0x06, 0x41, 0xB8, 0x00, 0x00, 0xFF, 0x7F,
    ]);
    mov_r32_imm32(code, R9, 0);
    sink.call_iat_raw(code, WinImportKind::Send);
    code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x88, 0, 0, 0, 0]);
    let send_err = code.len() - 4;
    code.extend_from_slice(&[0x48, 0x63, 0xC0, 0xE9, 0, 0, 0, 0]);
    done_p.push(code.len() - 4);
    let send_err_pos = code.len();
    patch_rel32(code, send_err, send_err_pos)?;
    sink.call_iat_raw(code, WinImportKind::WsaGetLastError);
    emit_win_blocking_wouldblock_wait(code, sink, RSI, 80, WIN_POLLWRNORM, &mut ebadf_p, |code| {
        code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
        let back = code.len() - 4;
        patch_rel32(code, back, send_retry)
    })?;
    sink.call_helper(code, WinHelperStubKind::ErrToNegErrno);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    done_p.push(code.len() - 4);

    // KIND_EVENTFD (4)
    let not_sock_pos = code.len();
    patch_rel32(code, not_sock, not_sock_pos)?;
    code.extend_from_slice(&[0x48, 0xF7, 0xC5]);
    code.extend_from_slice(&(CAP_NET as u32).to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x84, 0, 0, 0, 0]);
    eperm_p.push(code.len() - 4);
    code.extend_from_slice(&[0x83, 0xF8, VFD_KIND_EVENTFD, 0x0F, 0x85, 0, 0, 0, 0]);
    einval_p.push(code.len() - 4);
    code.extend_from_slice(&[0x49, 0x83, 0xFE, 8, 0x0F, 0x85, 0, 0, 0, 0]);
    einval_p.push(code.len() - 4);
    code.extend_from_slice(&[0x4D, 0x8B, 0x75, 0x00]); // r14 = add_val
    code.extend_from_slice(&[0x49, 0x83, 0xFE, 0xFF, 0x0F, 0x84, 0, 0, 0, 0]); // u64::MAX -> -EINVAL
    einval_p.push(code.len() - 4);

    // [rsp + 64] tracks the initial SOCKET handle captured under [rbx + 24] to detect ABA slot reuse.
    mov_r32_imm32(code, RAX, 0);
    store_rsp_q(code, 64, RAX);

    let efd_w_retry = code.len();
    let efd_w_lock = code.len();
    code.extend_from_slice(&[
        0xF0, 0x0F, 0xBA, 0x6B, 24, 0x00, 0x73, 0x07, 0xF3, 0x90, 0xE9, 0, 0, 0, 0,
    ]);
    let efd_w_lock_back = code.len() - 4;
    patch_rel32(code, efd_w_lock_back, efd_w_lock)?;
    // Re-validate [rbx + 8] (`tag_flags > 0 && kind == VFD_KIND_EVENTFD`) and `[rbx + 0] == saved_sock`
    // under [rbx + 24] so concurrent SysClose + slot reuse cannot corrupt or inject into another socket.
    code.extend_from_slice(&[0x8B, 0x43, 8]); // eax = tag_flags
    code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x8E, 0, 0, 0, 0]);
    let efd_w_ulk_ebadf_1 = code.len() - 4;
    code.extend_from_slice(&[0x89, 0xC6]); // esi = tag_flags (preserved until unlock)
    code.extend_from_slice(&[
        0x83,
        0xE0,
        VFD_KIND_MASK,
        0x83,
        0xF8,
        VFD_KIND_EVENTFD,
        0x0F,
        0x85,
        0,
        0,
        0,
        0,
    ]);
    let efd_w_ulk_ebadf_2 = code.len() - 4;
    code.extend_from_slice(&[0x48, 0x8B, 0x13]); // rdx = cur_sock ([rbx + 0])
    code.extend_from_slice(&[0x48, 0x85, 0xD2, 0x0F, 0x84, 0, 0, 0, 0]);
    let efd_w_ulk_ebadf_3 = code.len() - 4;
    load_rsp_q(code, RCX, 64); // saved_sock
    code.extend_from_slice(&[0x48, 0x85, 0xC9, 0x0F, 0x85, 0, 0, 0, 0]);
    let efd_w_chk_saved = code.len() - 4;
    store_rsp_q(code, 64, RDX); // first locked pass: capture initial SOCKET handle
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    let efd_w_sock_ok_p = code.len() - 4;
    let efd_w_chk_saved_pos = code.len();
    patch_rel32(code, efd_w_chk_saved, efd_w_chk_saved_pos)?;
    code.extend_from_slice(&[0x48, 0x39, 0xD1, 0x0F, 0x85, 0, 0, 0, 0]);
    let efd_w_ulk_ebadf_4 = code.len() - 4;
    let efd_w_sock_ok_pos = code.len();
    patch_rel32(code, efd_w_sock_ok_p, efd_w_sock_ok_pos)?;

    code.extend_from_slice(&[0x48, 0x8B, 0x43, 16]); // rax = old
    mov_rr(code, RDX, RAX);
    code.extend_from_slice(&[0x4C, 0x01, 0xF2]); // add rdx, r14
    code.extend_from_slice(&[0x0F, 0x82, 0, 0, 0, 0]); // carry -> overflow
    let efd_ovf_1 = code.len() - 4;
    code.extend_from_slice(&[0x48, 0x83, 0xFA, 0xFF, 0x0F, 0x84, 0, 0, 0, 0]); // == u64::MAX -> overflow
    let efd_ovf_2 = code.len() - 4;
    code.extend_from_slice(&[0x48, 0x89, 0x53, 16]); // [rbx+16] = new_val
                                                     // If old == 0 && add_val > 0 -> send 1 wake byte on loopback UDP self-socket
    code.extend_from_slice(&[0x48, 0x85, 0xC0, 0x0F, 0x85, 0, 0, 0, 0]);
    let skip_wake_1 = code.len() - 4;
    code.extend_from_slice(&[0x4D, 0x85, 0xF6, 0x0F, 0x84, 0, 0, 0, 0]);
    let skip_wake_2 = code.len() - 4;
    code.extend_from_slice(&[0xC6, 0x44, 0x24, 56, 0x01]);
    code.extend_from_slice(&[0x48, 0x8B, 0x0B]); // rcx = sock
    lea_rsp(code, RDX, 56);
    mov_r32_imm32(code, R8, 1);
    mov_r32_imm32(code, R9, 0);
    sink.call_iat_raw(code, WinImportKind::Send);
    let skip_wake_pos = code.len();
    patch_rel32(code, skip_wake_1, skip_wake_pos)?;
    patch_rel32(code, skip_wake_2, skip_wake_pos)?;
    code.extend_from_slice(&[0xC7, 0x43, 24, 0, 0, 0, 0]); // unlock
    mov_r32_imm32(code, RAX, 8);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    done_p.push(code.len() - 4);

    let efd_ovf_pos = code.len();
    patch_rel32(code, efd_ovf_1, efd_ovf_pos)?;
    patch_rel32(code, efd_ovf_2, efd_ovf_pos)?;
    code.extend_from_slice(&[0xC7, 0x43, 24, 0, 0, 0, 0]); // unlock
                                                           // Test NONBLOCK from `esi` captured under [rbx + 24].
    code.extend_from_slice(&[0xF7, 0xC6]);
    code.extend_from_slice(&WIN_VFD_NONBLOCK.to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x84, 0, 0, 0, 0]);
    let efd_w_sleep = code.len() - 4;
    mov_r64_sext32(code, RAX, -11);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    done_p.push(code.len() - 4);
    let efd_w_sleep_pos = code.len();
    patch_rel32(code, efd_w_sleep, efd_w_sleep_pos)?;
    mov_r32_imm32(code, RCX, 1);
    sink.call_iat_raw(code, WinImportKind::Sleep);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    let efd_w_back = code.len() - 4;
    patch_rel32(code, efd_w_back, efd_w_retry)?;

    let efd_w_ulk_ebadf_pos = code.len();
    for p in [
        efd_w_ulk_ebadf_1,
        efd_w_ulk_ebadf_2,
        efd_w_ulk_ebadf_3,
        efd_w_ulk_ebadf_4,
    ] {
        patch_rel32(code, p, efd_w_ulk_ebadf_pos)?;
    }
    code.extend_from_slice(&[0xC7, 0x43, 24, 0, 0, 0, 0]); // unlock
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    ebadf_p.push(code.len() - 4);

    for (patches, err) in [(&ebadf_p, -9), (&eperm_p, -1), (&einval_p, -22)] {
        if !patches.is_empty() {
            let pos = code.len();
            for &p in patches {
                patch_rel32(code, p, pos)?;
            }
            mov_r64_sext32(code, RAX, err);
            code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
            done_p.push(code.len() - 4);
        }
    }
    let done_pos = code.len();
    for p in done_p {
        patch_rel32(code, p, done_pos)?;
    }
    emit_stub_epilogue(code, frame);
    Ok(())
}

/// `SysClose(rdi = vfd, esi = preclaimed_tag) -> rax (0 or -EBADF)`.
/// When `esi != 0`, the caller (`emit_sc_sys_close_body`) already atomically claimed
/// `[vfd_slot + 8] -> VFD_TAG_CLAIMING` before unbinding `CHAN_OFF_WAKEUP_FD` and passes the
/// previous live `tag_flags` (`> 0`) in `esi`. When `esi == 0`, this stub performs the lookup
/// and `lock cmpxchg` claim itself.
#[expect(
    clippy::too_many_lines,
    reason = "atomic VFD_TAG_CLAIMING claim loop (or preclaimed handoff), eventfd lock drain, synchronized epoll table deactivation, OS handle close, and post-close slot release"
)]
fn emit_stub_sys_close(
    code: &mut Vec<u8>,
    sink: &mut WinStubPatchSink<'_>,
) -> Result<(), AotError> {
    // Frame 64B: [0..48) shadow/scratch, [48] saved_last_group_ptr (u64 = 0 or draining ReusePortGroup ptr)
    let frame = 64i32;
    emit_stub_prologue(code, frame);
    mov_rr(code, R12, RDI);
    mov_r32_imm32(code, RAX, 0);
    store_rsp_q(code, 48, RAX); // saved_last_group_ptr = 0
    let mut ebadf_p = Vec::new();
    let mut release_p = Vec::new();
    let mut done_p = Vec::new();

    code.extend_from_slice(&[0x85, 0xF6, 0x0F, 0x85, 0, 0, 0, 0]); // test esi, esi; jnz preclaimed
    let preclaimed_p = code.len() - 4;

    emit_win_vfd_lookup(code, R12, RBX, &mut ebadf_p);
    // Atomically claim live tag_flags (`eax > 0`) -> VFD_TAG_CLAIMING (`0x8000_0000`) via
    // `lock cmpxchg` so concurrent allocators cannot reuse the slot before handle close and
    // concurrent closes/lookups observe `<= 0` and return `-EBADF` without clobbering CLAIMING.
    mov_r32_imm32(code, RDX, VFD_TAG_CLAIMING);
    let claim_lp = code.len();
    code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x8E, 0, 0, 0, 0]); // test eax, eax; jle ebadf
    ebadf_p.push(code.len() - 4);
    code.extend_from_slice(&[0xF0, 0x0F, 0xB1, 0x53, 0x08]); // lock cmpxchg dword ptr [rbx + 8], edx
    code.extend_from_slice(&[0x0F, 0x85, 0, 0, 0, 0]); // jnz claim_lp
    let claim_back = code.len() - 4;
    patch_rel32(code, claim_back, claim_lp)?;
    mov_rr(code, R13, RAX);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    let claimed_done_p = code.len() - 4;

    let preclaimed_pos = code.len();
    patch_rel32(code, preclaimed_p, preclaimed_pos)?;
    load_r15_q(code, RBX, SC_VFD_BASE_OFF);
    mov_rr(code, RAX, R12);
    code.extend_from_slice(&[0x48, 0xC1, 0xE0, 0x05, 0x48, 0x01, 0xC3]); // rbx = vfd_base + vfd * 32
    mov_rr(code, R13, RSI);

    let claimed_done_pos = code.len();
    patch_rel32(code, claimed_done_p, claimed_done_pos)?;
    code.extend_from_slice(&[0x41, 0x83, 0xE5, VFD_KIND_MASK]); // r13d = kind
                                                                // If closing an EVENTFD, briefly acquire its slot spinlock `[rbx + 24]` so any in-flight
                                                                // `ChanWakeupEventfd` that observed `tag_flags > 0` finishes `send()` before we close the socket.
    code.extend_from_slice(&[0x41, 0x83, 0xFD, VFD_KIND_EVENTFD, 0x0F, 0x85, 0, 0, 0, 0]);
    let not_efd_drain = code.len() - 4;
    let efd_lk = code.len();
    code.extend_from_slice(&[
        0xF0, 0x0F, 0xBA, 0x6B, 24, 0x00, 0x73, 0x07, 0xF3, 0x90, 0xE9, 0, 0, 0, 0,
    ]);
    let efd_lk_back = code.len() - 4;
    patch_rel32(code, efd_lk_back, efd_lk)?;
    let not_efd_drain_pos = code.len();
    patch_rel32(code, not_efd_drain, not_efd_drain_pos)?;

    // For VFD_KIND_SOCKET, synchronize ReusePortGroup refcount decrement under `[vfd_base + 32]`
    // BEFORE zeroing slot fields and BEFORE acquiring `[vfd_base + 0]`:
    // - If `group_ptr != 0` and `--refcount > 0`, sibling VFDs still own `os_sock`, so clear `rsi = 0`
    //   (skipping `closesocket`).
    // - If `group_ptr != 0` and `--refcount == 0`, mark `refcount = -1` (draining sentinel) and
    //   save `group_ptr` at `[rsp + 48]` so OS close drains `[group + 16]` (`poll_lock`) first.
    code.extend_from_slice(&[0x41, 0x83, 0xFD, VFD_KIND_SOCKET, 0x0F, 0x85, 0, 0, 0, 0]);
    let not_sock_close = code.len() - 4;
    emit_lock_vfd_reuseport_rcx(code)?;
    code.extend_from_slice(&[0x48, 0x8B, 0x33]); // rsi = os_sock ([rbx + 0])
    code.extend_from_slice(&[0x48, 0x8B, 0x53, 16]); // rdx = group_ptr ([rbx + 16])
    code.extend_from_slice(&[0x48, 0xC7, 0x03, 0, 0, 0, 0]); // [rbx+0] = 0
    code.extend_from_slice(&[0xC7, 0x43, 12, 0, 0, 0, 0]); // [rbx+12] = 0
    code.extend_from_slice(&[0x48, 0xC7, 0x43, 16, 0, 0, 0, 0]); // [rbx+16] = 0
    code.extend_from_slice(&[0x48, 0x85, 0xD2, 0x0F, 0x84, 0, 0, 0, 0]); // group_ptr == 0 -> sock_rp_done
    let sock_rp_done_1 = code.len() - 4;
    code.extend_from_slice(&[0x83, 0x6A, 8, 1]); // sub dword ptr [rdx + 8], 1
    code.extend_from_slice(&[0x0F, 0x8F, 0, 0, 0, 0]); // jg sock_rp_still_live
    let sock_rp_still_live_p = code.len() - 4;
    code.extend_from_slice(&[0xC7, 0x42, 8, 0xFF, 0xFF, 0xFF, 0xFF]); // mov dword ptr [rdx + 8], -1 (draining)
    store_rsp_q(code, 48, RDX); // saved_last_group_ptr = rdx
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    let sock_rp_done_2 = code.len() - 4;
    let sock_rp_still_live_pos = code.len();
    patch_rel32(code, sock_rp_still_live_p, sock_rp_still_live_pos)?;
    mov_r32_imm32(code, RSI, 0); // sibling VFDs still own os_sock -> skip closesocket!
    let sock_rp_done_pos = code.len();
    patch_rel32(code, sock_rp_done_1, sock_rp_done_pos)?;
    patch_rel32(code, sock_rp_done_2, sock_rp_done_pos)?;
    emit_unlock_vfd_reuseport_rcx(code);
    code.extend_from_slice(&[0x0F, 0xAE, 0xF0]); // mfence
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    let after_field_clear_p = code.len() - 4;

    let not_sock_close_pos = code.len();
    patch_rel32(code, not_sock_close, not_sock_close_pos)?;
    code.extend_from_slice(&[0x48, 0x8B, 0x33]); // rsi = os_handle / table_ptr
    code.extend_from_slice(&[0x48, 0xC7, 0x03, 0, 0, 0, 0]); // [rbx+0] = 0
    code.extend_from_slice(&[0xC7, 0x43, 12, 0, 0, 0, 0]); // [rbx+12] = 0
    code.extend_from_slice(&[0x48, 0xC7, 0x43, 16, 0, 0, 0, 0]); // [rbx+16] = 0
    code.extend_from_slice(&[0x0F, 0xAE, 0xF0]); // mfence
                                                 // Release `[rbx + 24]` ONLY on the `VFD_KIND_EVENTFD` branch where `[rbx + 24]` was acquired.
    code.extend_from_slice(&[0x41, 0x83, 0xFD, VFD_KIND_EVENTFD, 0x75, 0x07]); // cmp r13d, 4; jne +7
    code.extend_from_slice(&[0xC7, 0x43, 24, 0, 0, 0, 0]); // 7B: mov dword ptr [rbx+24], 0

    let after_field_clear_pos = code.len();
    patch_rel32(code, after_field_clear_p, after_field_clear_pos)?;

    // Acquire VFD epoll-lifecycle spinlock `[vfd_base + 0]`:
    // - For non-epoll closes: synchronizes scanning active `KIND_EPOLL` tables against concurrent
    //   `SysClose(epfd)` freeing a table, while locking each table's spinlock `[table + 0]`.
    // - For `KIND_EPOLL` closes: acquiring/releasing `[vfd_base + 0]` after unpublishing `[rbx + 8]`
    //   guarantees no concurrent `SysEpollCtl`/`SysEpollWait`/`SysClose` holds `rsi` (`table_ptr`)
    //   before `VirtualFree`.
    emit_lock_vfd_epoll_rcx(code)?;
    code.extend_from_slice(&[0x41, 0x83, 0xFD, VFD_KIND_EPOLL, 0x0F, 0x84, 0, 0, 0, 0]);
    let ep_scan_done_p = code.len() - 4;

    // Auto-remove closed target_vfd from any active KIND_EPOLL tables.
    load_r15_q(code, R14, SC_VFD_BASE_OFF);
    code.extend_from_slice(&[0x49, 0x83, 0xC6, (3 * WIN_VFD_SLOT_BYTES) as u8]);
    mov_r32_imm32(code, RBP, 3);
    let ep_scan = code.len();
    code.extend_from_slice(&[0x41, 0x8B, 0x46, 8]); // tag_flags
    code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x8E, 0, 0, 0, 0]);
    let ep_next_1 = code.len() - 4;
    code.extend_from_slice(&[
        0x83,
        0xE0,
        VFD_KIND_MASK,
        0x83,
        0xF8,
        VFD_KIND_EPOLL,
        0x0F,
        0x85,
        0,
        0,
        0,
        0,
    ]);
    let ep_next_2 = code.len() - 4;
    code.extend_from_slice(&[0x49, 0x8B, 0x0E, 0x48, 0x85, 0xC9, 0x0F, 0x84, 0, 0, 0, 0]); // rcx = table
    let ep_next_3 = code.len() - 4;
    // Acquire epoll table spinlock `[r8 + 0]` while deactivating entries matching `r12d`.
    mov_rr(code, R8, RCX);
    let tbl_lk = code.len();
    code.extend_from_slice(&[
        0xF0, 0x41, 0x0F, 0xBA, 0x28, 0x00, 0x73, 0x07, 0xF3, 0x90, 0xE9, 0, 0, 0, 0,
    ]); // lock bts dword ptr [r8], 0; jnc +7; pause; jmp tbl_lk
    let tbl_lk_back = code.len() - 4;
    patch_rel32(code, tbl_lk_back, tbl_lk)?;
    // Scan 512 entries in table (rcx + 16 + i*24): if active && target_vfd == r12d -> active = 0
    code.extend_from_slice(&[0x48, 0x83, 0xC1, 16]);
    mov_r32_imm32(code, RDX, WIN_EPOLL_MAX_ENTRIES);
    let ent_lp = code.len();
    code.extend_from_slice(&[0x83, 0x39, 0x00, 0x74, 0x0C]); // 5B -> skip 12B
    code.extend_from_slice(&[0x44, 0x39, 0x61, 0x04, 0x75, 0x06]); // 6B -> skip 6B
    code.extend_from_slice(&[0xC7, 0x01, 0, 0, 0, 0]); // 6B! (6+6 = 12B exact!)
    code.extend_from_slice(&[
        0x48,
        0x83,
        0xC1,
        WIN_EPOLL_ENTRY_BYTES as u8,
        0xFF,
        0xCA,
        0x0F,
        0x85,
        0,
        0,
        0,
        0,
    ]);
    let ent_back = code.len() - 4;
    patch_rel32(code, ent_back, ent_lp)?;
    // Release epoll table spinlock `[r8 + 0]`.
    code.extend_from_slice(&[0x41, 0xC7, 0x00, 0, 0, 0, 0]);

    let ep_next_pos = code.len();
    for p in [ep_next_1, ep_next_2, ep_next_3] {
        patch_rel32(code, p, ep_next_pos)?;
    }
    code.extend_from_slice(&[0x49, 0x83, 0xC6, WIN_VFD_SLOT_BYTES as u8, 0xFF, 0xC5]);
    code.extend_from_slice(&[0x81, 0xFD]);
    code.extend_from_slice(&VFD_MAX_FDS.to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x82, 0, 0, 0, 0]);
    let ep_back = code.len() - 4;
    patch_rel32(code, ep_back, ep_scan)?;

    let ep_scan_done_pos = code.len();
    patch_rel32(code, ep_scan_done_p, ep_scan_done_pos)?;
    emit_unlock_vfd_epoll_rax(code);

    // Dispatch OS close by kind (`r13d`), handle in `rsi` (holding VFD_TAG_CLAIMING in `[rbx+8]`).
    code.extend_from_slice(&[0x41, 0x83, 0xFD, VFD_KIND_FILE, 0x0F, 0x85, 0, 0, 0, 0]);
    let not_file = code.len() - 4;
    mov_rr(code, RCX, RSI);
    sink.call_iat_raw(code, WinImportKind::CloseHandle);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    release_p.push(code.len() - 4);

    let not_file_pos = code.len();
    patch_rel32(code, not_file, not_file_pos)?;
    code.extend_from_slice(&[0x41, 0x83, 0xFD, VFD_KIND_EPOLL, 0x0F, 0x85, 0, 0, 0, 0]);
    let not_epoll = code.len() - 4;
    mov_rr(code, RCX, RSI);
    mov_r32_imm32(code, RDX, 0);
    mov_r32_imm32(code, R8, WIN_MEM_RELEASE);
    sink.call_iat_raw(code, WinImportKind::VirtualFree);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    release_p.push(code.len() - 4);

    // SOCKET or EVENTFD -> drain single-poller WSAPoll lease before closesocket (skip if rsi == 0).
    let not_epoll_pos = code.len();
    patch_rel32(code, not_epoll, not_epoll_pos)?;
    code.extend_from_slice(&[0x48, 0x85, 0xF6, 0x0F, 0x84, 0, 0, 0, 0]); // rsi == 0 -> release_pos
    release_p.push(code.len() - 4);
    load_rsp_q(code, R8, 48); // saved_last_group_ptr
    code.extend_from_slice(&[0x4D, 0x85, 0xC0, 0x0F, 0x84, 0, 0, 0, 0]); // == 0 -> close_standalone
    let close_standalone_p = code.len() - 4;

    // Last ReusePortGroup reference: spin-wait on `[r8 + 16]` (`poll_lock`), call `closesocket(rsi)`,
    // clear group payload `[0]` & `[12..64)`, `mfence`, and finally free slot `[r8 + 8] = 0`.
    let grp_plk = code.len();
    code.extend_from_slice(&[
        0xF0, 0x41, 0x0F, 0xBA, 0x68, 16, 0x00, 0x73, 0x07, 0xF3, 0x90, 0xE9, 0, 0, 0, 0,
    ]);
    let grp_plk_back = code.len() - 4;
    patch_rel32(code, grp_plk_back, grp_plk)?;
    mov_rr(code, RCX, RSI);
    sink.call_iat_raw(code, WinImportKind::Closesocket);
    load_rsp_q(code, R8, 48); // reload caller-saved r8 = saved_last_group_ptr
    code.extend_from_slice(&[0x49, 0xC7, 0x00, 0, 0, 0, 0]); // [r8+0] = 0
    code.extend_from_slice(&[0x41, 0xC7, 0x40, 12, 0, 0, 0, 0]); // [r8+12] = 0
    code.extend_from_slice(&[0x49, 0xC7, 0x40, 16, 0, 0, 0, 0]); // [r8+16] = 0 (clears poll_lock)
    code.extend_from_slice(&[0x49, 0xC7, 0x40, 24, 0, 0, 0, 0]); // [r8+24] = 0
    code.extend_from_slice(&[0x49, 0xC7, 0x40, 32, 0, 0, 0, 0]); // [r8+32] = 0
    code.extend_from_slice(&[0x49, 0xC7, 0x40, 40, 0, 0, 0, 0]); // [r8+40] = 0
    code.extend_from_slice(&[0x49, 0xC7, 0x40, 48, 0, 0, 0, 0]); // [r8+48] = 0
    code.extend_from_slice(&[0x49, 0xC7, 0x40, 56, 0, 0, 0, 0]); // [r8+56] = 0
    code.extend_from_slice(&[0x0F, 0xAE, 0xF0]); // mfence
    code.extend_from_slice(&[0x41, 0xC7, 0x40, 8, 0, 0, 0, 0]); // [r8+8] = 0 (free group slot)
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    release_p.push(code.len() - 4);

    // Standalone SOCKET or EVENTFD: spin-wait on `[rbx + 28]` (`poll_lock`), call `closesocket(rsi)`,
    // then clear `[rbx + 28] = 0` before releasing the VFD slot.
    let close_standalone_pos = code.len();
    patch_rel32(code, close_standalone_p, close_standalone_pos)?;
    let slot_plk = code.len();
    code.extend_from_slice(&[
        0xF0, 0x0F, 0xBA, 0x6B, 28, 0x00, 0x73, 0x07, 0xF3, 0x90, 0xE9, 0, 0, 0, 0,
    ]);
    let slot_plk_back = code.len() - 4;
    patch_rel32(code, slot_plk_back, slot_plk)?;
    mov_rr(code, RCX, RSI);
    sink.call_iat_raw(code, WinImportKind::Closesocket);
    code.extend_from_slice(&[0xC7, 0x43, 28, 0, 0, 0, 0]); // mov dword ptr [rbx + 28], 0

    // Release VFD slot (`[rbx + 8] = 0`) only after fields are zeroed, epoll tables are cleaned,
    // and the OS handle has been closed.
    let release_pos = code.len();
    for p in release_p {
        patch_rel32(code, p, release_pos)?;
    }
    code.extend_from_slice(&[0x0F, 0xAE, 0xF0]); // mfence
    code.extend_from_slice(&[0xC7, 0x43, 0x08, 0, 0, 0, 0]); // mov dword ptr [rbx + 8], 0
    mov_r32_imm32(code, RAX, 0);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    done_p.push(code.len() - 4);

    let ebadf_pos = code.len();
    for p in ebadf_p {
        patch_rel32(code, p, ebadf_pos)?;
    }
    mov_r64_sext32(code, RAX, -9);

    let done_pos = code.len();
    for p in done_p {
        patch_rel32(code, p, done_pos)?;
    }
    emit_stub_epilogue(code, frame);
    Ok(())
}

/// Emits shared stat-field packer writing `[size, mode, mtime_sec, mtime_nsec, 0, 0, 1, 0]` to
/// `[r14 + 0..64)` from `ebx = dwFileAttributes`, `rcx = ftLastWriteTime (u64)`, `rdx = size (u64)`,
/// `esi = is_nofollow_flag`.
fn emit_pack_win_stat_fields(code: &mut Vec<u8>) -> Result<(), AotError> {
    // [r14 + 0] = size (rdx)
    code.extend_from_slice(&[0x49, 0x89, 0x16]);
    // Compute mode in eax:
    // if (esi != 0 && (ebx & REPARSE_POINT)) -> 0o120777
    // else if (ebx & DIRECTORY) -> 0o040755
    // else -> 0o100644
    mov_r32_imm32(code, RAX, 0o100644);
    code.extend_from_slice(&[0xF7, 0xC3]);
    code.extend_from_slice(&WIN_FILE_ATTRIBUTE_DIRECTORY.to_le_bytes());
    code.extend_from_slice(&[0x74, 0x05]);
    mov_r32_imm32(code, RAX, 0o040755);
    code.extend_from_slice(&[0x85, 0xF6, 0x74, 0x0D]); // test esi, esi; jz +13
    code.extend_from_slice(&[0xF7, 0xC3]); // 6B
    code.extend_from_slice(&WIN_FILE_ATTRIBUTE_REPARSE_POINT.to_le_bytes());
    code.extend_from_slice(&[0x74, 0x05]); // 2B
    mov_r32_imm32(code, RAX, 0o120777); // 5B -> 6+2+5 = 13B!
    code.extend_from_slice(&[0x49, 0x89, 0x46, 0x08]); // [r14 + 8] = mode

    // mtime_sec / mtime_nsec from rcx = ftLastWriteTime (100ns ticks since 1601)
    mov_r64_imm64(code, R8, WIN_FILETIME_UNIX_EPOCH_TICKS);
    code.extend_from_slice(&[0x4C, 0x29, 0xC1]); // sub rcx, r8
    code.extend_from_slice(&[0x73, 0x02, 0x31, 0xC9]); // jae +2; xor ecx, ecx (saturate at 0)
    mov_rr(code, RAX, RCX);
    code.extend_from_slice(&[0x31, 0xD2]); // xor edx, edx
    mov_r32_imm32(code, R8, 10_000_000);
    code.extend_from_slice(&[0x49, 0xF7, 0xF0]); // div r8 -> rax = sec, rdx = rem_100ns
    code.extend_from_slice(&[0x49, 0x89, 0x46, 16]); // [r14 + 16] = mtime_sec
    code.extend_from_slice(&[0x48, 0x6B, 0xD2, 100]); // imul rdx, rdx, 100
    code.extend_from_slice(&[0x49, 0x89, 0x56, 24]); // [r14 + 24] = mtime_nsec
                                                     // ino=0, dev=0, nlink=1, uid_gid=0
    code.extend_from_slice(&[0x49, 0xC7, 0x46, 32, 0, 0, 0, 0]);
    code.extend_from_slice(&[0x49, 0xC7, 0x46, 40, 0, 0, 0, 0]);
    code.extend_from_slice(&[0x49, 0xC7, 0x46, 48, 1, 0, 0, 0]);
    code.extend_from_slice(&[0x49, 0xC7, 0x46, 56, 0, 0, 0, 0]);
    Ok(())
}

/// `SysStatPath(rdi = dirfd, rsi = flags, rdx = out_i64_ptr) -> rax (0 or -errno)`.
fn emit_stub_sys_stat_path(
    code: &mut Vec<u8>,
    sink: &mut WinStubPatchSink<'_>,
) -> Result<(), AotError> {
    // Frame 160B: [64..100) WIN32_FILE_ATTRIBUTE_DATA (36B), [104..156) BY_HANDLE_FILE_INFORMATION (52B)
    let frame = 160i32;
    emit_stub_prologue(code, frame);
    mov_rr(code, R12, RDI); // dirfd
    mov_rr(code, R13, RSI); // flags
    mov_rr(code, R14, RDX); // out_i64_ptr

    let mut done_p = Vec::new();
    mov_rr(code, RDI, R12);
    sink.call_helper(code, WinHelperStubKind::Utf8ToUtf16Path);
    code.extend_from_slice(&[0x48, 0x85, 0xC0, 0x0F, 0x88, 0, 0, 0, 0]);
    done_p.push(code.len() - 4);

    lea_r15(code, RCX, WIN_WPATH_SCRATCH_OFF);
    mov_r32_imm32(code, RDX, 0);
    lea_rsp(code, R8, 64);
    sink.call_iat_raw(code, WinImportKind::GetFileAttributesExW);
    code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x84, 0, 0, 0, 0]);
    let stat_err = code.len() - 4;

    // Extract attrs (ebx), ftLastWriteTime (rcx), size (rdx) from WIN32_FILE_ATTRIBUTE_DATA at [rsp+64]:
    // [+0] attrs, [+20] ftLastWriteTime (8B), [+28] size_hi (4B), [+32] size_lo (4B)
    code.extend_from_slice(&[0x8B, 0x5C, 0x24, 64]); // ebx = attrs
    code.extend_from_slice(&[0x48, 0x8B, 0x4C, 0x24, 84]); // rcx = ftLastWriteTime
    code.extend_from_slice(&[0x8B, 0x54, 0x24, 92, 0x48, 0xC1, 0xE2, 32]); // rdx = size_hi << 32
    code.extend_from_slice(&[0x8B, 0x44, 0x24, 96, 0x48, 0x09, 0xC2]); // rdx |= size_lo
                                                                       // esi = (r13 & SYS_AT_SYMLINK_NOFOLLOW) != 0
    mov_rr(code, RSI, R13);
    code.extend_from_slice(&[0x81, 0xE6]);
    code.extend_from_slice(&(SYS_AT_SYMLINK_NOFOLLOW as u32).to_le_bytes());

    // If !nofollow && (attrs & REPARSE_POINT), follow symlink via CreateFileW + GetFileInformationByHandle.
    code.extend_from_slice(&[0x85, 0xF6, 0x0F, 0x85, 0, 0, 0, 0]);
    let pack_now_1 = code.len() - 4;
    code.extend_from_slice(&[0xF7, 0xC3]);
    code.extend_from_slice(&WIN_FILE_ATTRIBUTE_REPARSE_POINT.to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x84, 0, 0, 0, 0]);
    let pack_now_2 = code.len() - 4;

    // Follow symlink: CreateFileW(wpath, 0, FILE_SHARE_ALL, NULL, OPEN_EXISTING=3, BACKUP_SEMANTICS, NULL)
    lea_r15(code, RCX, WIN_WPATH_SCRATCH_OFF);
    mov_r32_imm32(code, RDX, 0);
    mov_r32_imm32(code, R8, WIN_FILE_SHARE_ALL);
    mov_r32_imm32(code, R9, 0);
    mov_r32_imm32(code, RAX, 3);
    store_rsp_q(code, 32, RAX);
    mov_r32_imm32(code, RAX, WIN_FILE_FLAG_BACKUP_SEMANTICS);
    store_rsp_q(code, 40, RAX);
    mov_r32_imm32(code, RAX, 0);
    store_rsp_q(code, 48, RAX);
    sink.call_iat_raw(code, WinImportKind::CreateFileW);
    code.extend_from_slice(&[0x48, 0x83, 0xF8, 0xFF, 0x0F, 0x84, 0, 0, 0, 0]);
    let stat_err_2 = code.len() - 4;
    mov_rr(code, RBP, RAX); // handle
    mov_rr(code, RCX, RBP);
    lea_rsp(code, RDX, 104);
    sink.call_iat_raw(code, WinImportKind::GetFileInformationByHandle);
    code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x84, 0, 0, 0, 0]); // test eax, eax; jz stat_err_close
    let stat_err_close = code.len() - 4;
    mov_rr(code, RCX, RBP);
    sink.call_iat_raw(code, WinImportKind::CloseHandle);
    // Extract from BY_HANDLE_FILE_INFORMATION at [rsp+104]: [+0] attrs, [+20] ftLastWriteTime, [+32] size_hi, [+36] size_lo
    code.extend_from_slice(&[0x8B, 0x5C, 0x24, 104]);
    code.extend_from_slice(&[0x48, 0x8B, 0x4C, 0x24, 124]);
    code.extend_from_slice(&[0x8B, 0x94, 0x24, 136, 0, 0, 0, 0x48, 0xC1, 0xE2, 32]);
    code.extend_from_slice(&[0x8B, 0x84, 0x24, 140, 0, 0, 0, 0x48, 0x09, 0xC2]);
    mov_r32_imm32(code, RSI, 0);

    let pack_pos = code.len();
    patch_rel32(code, pack_now_1, pack_pos)?;
    patch_rel32(code, pack_now_2, pack_pos)?;
    emit_pack_win_stat_fields(code)?;
    mov_r32_imm32(code, RAX, 0);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    done_p.push(code.len() - 4);

    let stat_err_close_pos = code.len();
    patch_rel32(code, stat_err_close, stat_err_close_pos)?;
    sink.call_iat_raw(code, WinImportKind::GetLastError);
    mov_rr(code, R12, RAX);
    mov_rr(code, RCX, RBP);
    sink.call_iat_raw(code, WinImportKind::CloseHandle);
    mov_rr(code, RAX, R12);
    sink.call_helper(code, WinHelperStubKind::ErrToNegErrno);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    done_p.push(code.len() - 4);

    let err_pos = code.len();
    for p in [stat_err, stat_err_2] {
        patch_rel32(code, p, err_pos)?;
    }
    sink.call_iat_raw(code, WinImportKind::GetLastError);
    sink.call_helper(code, WinHelperStubKind::ErrToNegErrno);

    let done_pos = code.len();
    for p in done_p {
        patch_rel32(code, p, done_pos)?;
    }
    emit_stub_epilogue(code, frame);
    Ok(())
}

/// `SysStatFd(rdi = vfd, rdx = out_i64_ptr) -> rax (0 or -errno)`.
fn emit_stub_sys_stat_fd(
    code: &mut Vec<u8>,
    sink: &mut WinStubPatchSink<'_>,
) -> Result<(), AotError> {
    let frame = 128i32; // [64..116) BY_HANDLE_FILE_INFORMATION
    emit_stub_prologue(code, frame);
    mov_rr(code, R12, RDI);
    mov_rr(code, R14, RDX);
    let mut ebadf_p = Vec::new();
    let mut done_p = Vec::new();

    emit_win_vfd_lookup(code, R12, RBX, &mut ebadf_p);
    code.extend_from_slice(&[
        0x83,
        0xE0,
        VFD_KIND_MASK,
        0x83,
        0xF8,
        VFD_KIND_FILE,
        0x0F,
        0x85,
        0,
        0,
        0,
        0,
    ]);
    ebadf_p.push(code.len() - 4);

    code.extend_from_slice(&[0x48, 0x8B, 0x0B]); // rcx = handle
    lea_rsp(code, RDX, 64);
    sink.call_iat_raw(code, WinImportKind::GetFileInformationByHandle);
    code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x84, 0, 0, 0, 0]);
    let err_p = code.len() - 4;

    code.extend_from_slice(&[0x8B, 0x5C, 0x24, 64]); // attrs
    code.extend_from_slice(&[0x48, 0x8B, 0x4C, 0x24, 84]); // ftLastWriteTime
    code.extend_from_slice(&[0x8B, 0x54, 0x24, 96, 0x48, 0xC1, 0xE2, 32]); // size_hi << 32
    code.extend_from_slice(&[0x8B, 0x44, 0x24, 100, 0x48, 0x09, 0xC2]); // |= size_lo
    mov_r32_imm32(code, RSI, 0);
    emit_pack_win_stat_fields(code)?;
    mov_r32_imm32(code, RAX, 0);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    done_p.push(code.len() - 4);

    let err_pos = code.len();
    patch_rel32(code, err_p, err_pos)?;
    sink.call_iat_raw(code, WinImportKind::GetLastError);
    sink.call_helper(code, WinHelperStubKind::ErrToNegErrno);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    done_p.push(code.len() - 4);

    let ebadf_pos = code.len();
    for p in ebadf_p {
        patch_rel32(code, p, ebadf_pos)?;
    }
    mov_r64_sext32(code, RAX, -9);

    let done_pos = code.len();
    for p in done_p {
        patch_rel32(code, p, done_pos)?;
    }
    emit_stub_epilogue(code, frame);
    Ok(())
}

/// `SysClockGettime(rdi = clock_id) -> rax (ns or -22)`.
fn emit_stub_sys_clock_gettime(
    code: &mut Vec<u8>,
    sink: &mut WinStubPatchSink<'_>,
) -> Result<(), AotError> {
    let frame = 64i32; // [48] qword0, [56] qword1
    emit_stub_prologue(code, frame);
    // clock_id == REALTIME (0)
    code.extend_from_slice(&[
        0x48,
        0x83,
        0xFF,
        SYS_CLOCK_REALTIME as u8,
        0x0F,
        0x85,
        0,
        0,
        0,
        0,
    ]);
    let not_rt = code.len() - 4;
    lea_rsp(code, RCX, 48);
    sink.call_iat_raw(code, WinImportKind::GetSystemTimePreciseAsFileTime);
    load_rsp_q(code, RAX, 48);
    mov_r64_imm64(code, RDX, WIN_FILETIME_UNIX_EPOCH_TICKS);
    code.extend_from_slice(&[0x48, 0x29, 0xD0]); // sub rax, rdx
    code.extend_from_slice(&[0x48, 0x6B, 0xC0, 100]); // imul rax, rax, 100
    emit_stub_epilogue(code, frame);

    // clock_id == MONOTONIC (1)
    let not_rt_pos = code.len();
    patch_rel32(code, not_rt, not_rt_pos)?;
    code.extend_from_slice(&[
        0x48,
        0x83,
        0xFF,
        SYS_CLOCK_MONOTONIC as u8,
        0x0F,
        0x85,
        0,
        0,
        0,
        0,
    ]);
    let einval_p = code.len() - 4;
    lea_rsp(code, RCX, 48);
    sink.call_iat_raw(code, WinImportKind::QueryPerformanceCounter);
    lea_rsp(code, RCX, 56);
    sink.call_iat_raw(code, WinImportKind::QueryPerformanceFrequency);
    // Overflow-free 128-bit conversion: q = cnt / freq; r = cnt % freq; ns = q * 1e9 + (r * 1e9) / freq
    load_rsp_q(code, RAX, 48);
    load_rsp_q(code, RCX, 56);
    code.extend_from_slice(&[0x48, 0x85, 0xC9, 0x0F, 0x84, 0, 0, 0, 0]);
    let zero_freq = code.len() - 4;
    code.extend_from_slice(&[0x31, 0xD2, 0x48, 0xF7, 0xF1]); // xor edx, edx; div rcx -> rax=q, rdx=r
    mov_r32_imm32(code, R8, 1_000_000_000);
    code.extend_from_slice(&[0x49, 0x0F, 0xAF, 0xC0]); // imul rax, r8 (q * 1e9)
    mov_rr(code, R9, RAX);
    mov_rr(code, RAX, RDX);
    code.extend_from_slice(&[0x49, 0xF7, 0xE0]); // mul r8 (rdx:rax = r * 1e9, exact 128-bit!)
    code.extend_from_slice(&[0x48, 0xF7, 0xF1]); // div rcx
    code.extend_from_slice(&[0x4C, 0x01, 0xC8]); // add rax, r9
    emit_stub_epilogue(code, frame);

    let zero_freq_pos = code.len();
    patch_rel32(code, zero_freq, zero_freq_pos)?;
    mov_r32_imm32(code, RAX, 0);
    emit_stub_epilogue(code, frame);

    let einval_pos = code.len();
    patch_rel32(code, einval_p, einval_pos)?;
    mov_r64_sext32(code, RAX, -22);
    emit_stub_epilogue(code, frame);
    Ok(())
}

/// `SysCpuCount() -> rax (>= 1)`.
fn emit_stub_sys_cpu_count(
    code: &mut Vec<u8>,
    sink: &mut WinStubPatchSink<'_>,
) -> Result<(), AotError> {
    mov_r32_imm32(code, RCX, 0xFFFF); // ALL_PROCESSOR_GROUPS
    sink.call_iat(code, WinImportKind::GetActiveProcessorCount);
    code.extend_from_slice(&[0x85, 0xC0, 0x75, 0x05]); // test eax, eax; jnz +5
    mov_r32_imm32(code, RAX, 1);
    code.push(0xC3);
    Ok(())
}

/// `SysSocket(rdi=domain, rsi=sock_type, rdx=flags) -> rax (vfd or -errno)`.
fn emit_stub_sys_socket(
    code: &mut Vec<u8>,
    sink: &mut WinStubPatchSink<'_>,
) -> Result<(), AotError> {
    let frame = 64i32; // [48] nonblock u32
    emit_stub_prologue(code, frame);
    mov_rr(code, R12, RDI); // domain
    mov_rr(code, R13, RSI); // sock_type
    mov_rr(code, R14, RDX); // flags
    let mut eaf_p = Vec::new();
    let mut einval_p = Vec::new();
    let mut emfile_p = Vec::new();
    let mut done_p = Vec::new();

    // Validate domain in {2, 10} -> map 10 -> 23 (WIN_AF_INET6).
    mov_r32_imm32(code, RBP, u32::from(WIN_AF_INET));
    code.extend_from_slice(&[0x49, 0x83, 0xFC, SYS_AF_INET as u8, 0x0F, 0x84, 0, 0, 0, 0]);
    let dom_ok_1 = code.len() - 4;
    code.extend_from_slice(&[0x49, 0x83, 0xFC, SYS_AF_INET6 as u8, 0x0F, 0x85, 0, 0, 0, 0]);
    eaf_p.push(code.len() - 4);
    mov_r32_imm32(code, RBP, u32::from(WIN_AF_INET6));
    let dom_ok_pos = code.len();
    patch_rel32(code, dom_ok_1, dom_ok_pos)?;

    // Validate flags & !ALLOWED_SOCK_FLAGS == 0.
    #[expect(clippy::cast_sign_loss, reason = "bitmask two's complement")]
    let disallowed = (!ALLOWED_SOCK_FLAGS) as u64;
    mov_r64_imm64(code, RAX, disallowed);
    code.extend_from_slice(&[0x49, 0x85, 0xC6, 0x0F, 0x85, 0, 0, 0, 0]);
    einval_p.push(code.len() - 4);

    // base_type = r13 & !ALLOWED_SOCK_FLAGS; effective_flags = (r13 & ALLOWED_SOCK_FLAGS) | r14
    mov_rr(code, RAX, R13);
    code.extend_from_slice(&[0x48, 0x25]);
    code.extend_from_slice(&(ALLOWED_SOCK_FLAGS as u32).to_le_bytes());
    code.extend_from_slice(&[0x49, 0x09, 0xC6]); // r14 |= (r13 & ALLOWED_SOCK_FLAGS)
    mov_r64_imm64(code, RAX, disallowed);
    code.extend_from_slice(&[0x49, 0x21, 0xC5]); // r13 &= !ALLOWED_SOCK_FLAGS
    code.extend_from_slice(&[
        0x49,
        0x83,
        0xFD,
        SYS_SOCK_STREAM as u8,
        0x0F,
        0x84,
        0,
        0,
        0,
        0,
    ]);
    let stype_ok = code.len() - 4;
    code.extend_from_slice(&[
        0x49,
        0x83,
        0xFD,
        SYS_SOCK_DGRAM as u8,
        0x0F,
        0x85,
        0,
        0,
        0,
        0,
    ]);
    einval_p.push(code.len() - 4);
    let stype_ok_pos = code.len();
    patch_rel32(code, stype_ok, stype_ok_pos)?;

    // Ensure WSAStartup initialized.
    sink.call_helper(code, WinHelperStubKind::EnsureWsa);

    // Claim VFD slot (`r8 = vfd`, `r9 = slot_ptr`) -> save in `[rsp+56]` = vfd, `rbx` = slot_ptr.
    emit_win_vfd_alloc(code, &mut emfile_p)?;
    store_rsp_q(code, 56, R8);
    mov_rr(code, RBX, R9);

    // socket(af=ebp, type=r13d, proto=0)
    mov_rr(code, RCX, RBP);
    mov_rr(code, RDX, R13);
    mov_r32_imm32(code, R8, 0);
    sink.call_iat_raw(code, WinImportKind::Socket);
    code.extend_from_slice(&[0x48, 0x83, 0xF8, 0xFF, 0x0F, 0x84, 0, 0, 0, 0]);
    let sock_err = code.len() - 4;
    mov_rr(code, RSI, RAX); // rsi = SOCKET

    // Apply SYS_SOCK_NONBLOCK via ioctlsocket(rsi, FIONBIO, &one).
    code.extend_from_slice(&[0x41, 0xF7, 0xC6]);
    code.extend_from_slice(&(SYS_SOCK_NONBLOCK as u32).to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x84, 0, 0, 0, 0]);
    let skip_nb = code.len() - 4;
    code.extend_from_slice(&[0xC7, 0x44, 0x24, 48, 1, 0, 0, 0]);
    mov_rr(code, RCX, RSI);
    mov_r32_imm32(code, RDX, WIN_FIONBIO);
    lea_rsp(code, R8, 48);
    sink.call_iat_raw(code, WinImportKind::Ioctlsocket);
    let skip_nb_pos = code.len();
    patch_rel32(code, skip_nb, skip_nb_pos)?;

    // Publish VFD slot: [rbx+0] = SOCKET, [rbx+8] = tag_flags.
    code.extend_from_slice(&[0x48, 0x89, 0x33]);
    mov_r32_imm32(
        code,
        RAX,
        u32::from(VFD_KIND_SOCKET | VFD_CAN_READ | VFD_CAN_WRITE),
    );
    code.extend_from_slice(&[
        0x49,
        0x83,
        0xFC,
        SYS_AF_INET6 as u8,
        0x75,
        0x03,
        0x83,
        0xC8,
        VFD_SOCK_IPV6,
    ]);
    code.extend_from_slice(&[0x49, 0x83, 0xFD, SYS_SOCK_DGRAM as u8, 0x75, 0x05, 0x0D]);
    code.extend_from_slice(&u32::from(VFD_SOCK_DGRAM).to_le_bytes());
    code.extend_from_slice(&[0x41, 0xF7, 0xC6]);
    code.extend_from_slice(&(SYS_SOCK_NONBLOCK as u32).to_le_bytes());
    code.extend_from_slice(&[0x74, 0x05, 0x0D]);
    code.extend_from_slice(&WIN_VFD_NONBLOCK.to_le_bytes());
    code.extend_from_slice(&[0x0F, 0xAE, 0xF0, 0x89, 0x43, 0x08]);
    load_rsp_q(code, RAX, 56);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    done_p.push(code.len() - 4);

    let sock_err_pos = code.len();
    patch_rel32(code, sock_err, sock_err_pos)?;
    code.extend_from_slice(&[0xC7, 0x43, 0x08, 0, 0, 0, 0]);
    sink.call_iat_raw(code, WinImportKind::WsaGetLastError);
    sink.call_helper(code, WinHelperStubKind::ErrToNegErrno);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    done_p.push(code.len() - 4);

    for (patches, err) in [(&eaf_p, -97), (&einval_p, -22), (&emfile_p, -24)] {
        if !patches.is_empty() {
            let pos = code.len();
            for &p in patches {
                patch_rel32(code, p, pos)?;
            }
            mov_r64_sext32(code, RAX, err);
            code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
            done_p.push(code.len() - 4);
        }
    }
    let done_pos = code.len();
    for p in done_p {
        patch_rel32(code, p, done_pos)?;
    }
    emit_stub_epilogue(code, frame);
    Ok(())
}

/// `SysSetsockopt(rdi=vfd, rsi=opt_kind, rdx=val) -> rax`.
fn emit_stub_sys_setsockopt(
    code: &mut Vec<u8>,
    sink: &mut WinStubPatchSink<'_>,
) -> Result<(), AotError> {
    let frame = 64i32; // [32] optlen=4, [48] optval_i32
    emit_stub_prologue(code, frame);
    mov_rr(code, R12, RDI);
    mov_rr(code, R13, RSI);
    mov_rr(code, R14, RDX);
    let mut ebadf_p = Vec::new();
    let mut enotsock_p = Vec::new();
    let mut enoprotoopt_p = Vec::new();
    let mut eopnotsupp_p = Vec::new();
    let mut done_p = Vec::new();

    // vfd < 0 -> -EBADF; vfd <= 2 -> -ENOTSOCK
    code.extend_from_slice(&[0x4D, 0x85, 0xE4, 0x0F, 0x88, 0, 0, 0, 0]);
    ebadf_p.push(code.len() - 4);
    code.extend_from_slice(&[0x49, 0x83, 0xFC, 2, 0x0F, 0x8E, 0, 0, 0, 0]);
    enotsock_p.push(code.len() - 4);
    emit_win_vfd_lookup(code, R12, RBX, &mut ebadf_p);
    mov_rr(code, RBP, RAX); // tag_flags
    code.extend_from_slice(&[
        0x83,
        0xE0,
        VFD_KIND_MASK,
        0x83,
        0xF8,
        VFD_KIND_SOCKET,
        0x0F,
        0x85,
        0,
        0,
        0,
        0,
    ]);
    enotsock_p.push(code.len() - 4);

    // optval = (r14 != 0) ? 1 : 0 at [rsp+48]
    code.extend_from_slice(&[0x31, 0xC0, 0x4D, 0x85, 0xF6, 0x0F, 0x95, 0xC0]); // setne al
    store_rsp_d(code, 48, RAX);

    // REUSEADDR (1) -> no-op success after VFD socket validation (matching Tier 0 on Windows;
    // avoid passing Winsock SO_REUSEADDR so active-port hijacking still returns -EADDRINUSE).
    let mut ret_zero_p = Vec::new();
    code.extend_from_slice(&[
        0x49,
        0x83,
        0xFD,
        SYS_SOCKOPT_REUSEADDR as u8,
        0x0F,
        0x84,
        0,
        0,
        0,
        0,
    ]);
    ret_zero_p.push(code.len() - 4);
    // REUSEPORT (3) -> atomically toggle WIN_VFD_REUSEPORT on unbound socket slots.
    code.extend_from_slice(&[
        0x49,
        0x83,
        0xFD,
        SYS_SOCKOPT_REUSEPORT as u8,
        0x0F,
        0x84,
        0,
        0,
        0,
        0,
    ]);
    let is_reuseport = code.len() - 4;
    // TCP_NODELAY (2) -> reject DGRAM with -EOPNOTSUPP (-95)
    code.extend_from_slice(&[
        0x49,
        0x83,
        0xFD,
        SYS_SOCKOPT_TCP_NODELAY as u8,
        0x0F,
        0x85,
        0,
        0,
        0,
        0,
    ]);
    enoprotoopt_p.push(code.len() - 4);
    code.extend_from_slice(&[0xF7, 0xC5, VFD_SOCK_DGRAM, 0, 0, 0, 0x0F, 0x85, 0, 0, 0, 0]);
    eopnotsupp_p.push(code.len() - 4);
    mov_r32_imm32(code, RDX, WIN_IPPROTO_TCP);
    mov_r32_imm32(code, R8, WIN_TCP_NODELAY);
    code.extend_from_slice(&[0x48, 0x8B, 0x0B]); // rcx = sock
    lea_rsp(code, R9, 48);
    mov_r32_imm32(code, RAX, 4);
    store_rsp_q(code, 32, RAX);
    sink.call_iat_raw(code, WinImportKind::Setsockopt);
    code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x85, 0, 0, 0, 0]);
    let err_p = code.len() - 4;
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    ret_zero_p.push(code.len() - 4);

    // REUSEPORT (3): if unbound (`!(BOUND | CONNECTED | LISTENING)`), atomically set/clear
    // `WIN_VFD_REUSEPORT` (`0x4000`) while `old_tag > 0` via `lock cmpxchg`, then return 0.
    let reuseport_pos = code.len();
    patch_rel32(code, is_reuseport, reuseport_pos)?;
    let bound_or_active = WIN_VFD_TCP_BOUND | WIN_VFD_TCP_CONNECTED | WIN_VFD_TCP_LISTENING;
    code.extend_from_slice(&[0x8B, 0x43, 0x08]); // mov eax, dword ptr [rbx + 8]
    let rp_cas_lp = code.len();
    code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x8E, 0, 0, 0, 0]); // <= 0 -> ret_zero
    ret_zero_p.push(code.len() - 4);
    code.extend_from_slice(&[0xA9]); // test eax, bound_or_active
    code.extend_from_slice(&bound_or_active.to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x85, 0, 0, 0, 0]); // already bound/active -> ret_zero
    ret_zero_p.push(code.len() - 4);
    code.extend_from_slice(&[0x89, 0xC2]); // mov edx, eax
    code.extend_from_slice(&[0x4D, 0x85, 0xF6, 0x74, 0x08]); // test r14, r14; jz +8 (6B or + 2B jmp)
    code.extend_from_slice(&[0x81, 0xCA]); // 6B: or edx, WIN_VFD_REUSEPORT
    code.extend_from_slice(&WIN_VFD_REUSEPORT.to_le_bytes());
    code.extend_from_slice(&[0xEB, 0x06]); // 2B: jmp +6 (skip 6B and)
    code.extend_from_slice(&[0x81, 0xE2]); // 6B: and edx, !WIN_VFD_REUSEPORT
    code.extend_from_slice(&(!WIN_VFD_REUSEPORT).to_le_bytes());
    code.extend_from_slice(&[0xF0, 0x0F, 0xB1, 0x53, 0x08]); // lock cmpxchg dword ptr [rbx + 8], edx
    code.extend_from_slice(&[0x0F, 0x85, 0, 0, 0, 0]); // jne rp_cas_lp
    let rp_cas_back = code.len() - 4;
    patch_rel32(code, rp_cas_back, rp_cas_lp)?;

    let ret_zero_pos = code.len();
    for p in ret_zero_p {
        patch_rel32(code, p, ret_zero_pos)?;
    }
    mov_r32_imm32(code, RAX, 0);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    done_p.push(code.len() - 4);

    let err_pos = code.len();
    patch_rel32(code, err_p, err_pos)?;
    sink.call_iat_raw(code, WinImportKind::WsaGetLastError);
    sink.call_helper(code, WinHelperStubKind::ErrToNegErrno);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    done_p.push(code.len() - 4);

    for (patches, err) in [
        (&ebadf_p, -9),
        (&enotsock_p, -88),
        (&enoprotoopt_p, -92),
        (&eopnotsupp_p, -95),
    ] {
        if !patches.is_empty() {
            let pos = code.len();
            for &p in patches {
                patch_rel32(code, p, pos)?;
            }
            mov_r64_sext32(code, RAX, err);
            code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
            done_p.push(code.len() - 4);
        }
    }
    let done_pos = code.len();
    for p in done_p {
        patch_rel32(code, p, done_pos)?;
    }
    emit_stub_epilogue(code, frame);
    Ok(())
}

/// Validates and copies a portable `sockaddr_in` (16B, AF=2) or `sockaddr_in6` (28B, AF=10) from
/// `(rsi=addr_ptr, rdx=addr_len)` into `[rsp + dst_disp]` (translating AF 10 -> 23 for Winsock2)
/// and matching `tag_flags` (`rbp` bit `VFD_SOCK_IPV6`). Jumps to `einval_p` on mismatch.
fn emit_win_copy_translate_sockaddr(
    code: &mut Vec<u8>,
    dst_disp: i32,
    einval_p: &mut Vec<usize>,
) -> Result<(), AotError> {
    // Check IPv6 vs IPv4 from `rbp & VFD_SOCK_IPV6`.
    code.extend_from_slice(&[0xF7, 0xC5, VFD_SOCK_IPV6, 0, 0, 0, 0x0F, 0x85, 0, 0, 0, 0]);
    let is_v6 = code.len() - 4;

    // IPv4: addr_len == 16 && u16[rsi] == 2 (SYS_AF_INET). Copy 16B to [rsp + dst_disp].
    code.extend_from_slice(&[0x48, 0x83, 0xFA, 16, 0x0F, 0x85, 0, 0, 0, 0]);
    einval_p.push(code.len() - 4);
    code.extend_from_slice(&[
        0x0F,
        0xB7,
        0x06,
        0x83,
        0xF8,
        SYS_AF_INET as u8,
        0x0F,
        0x85,
        0,
        0,
        0,
        0,
    ]);
    einval_p.push(code.len() - 4);
    code.extend_from_slice(&[0x48, 0x8B, 0x06]);
    store_rsp_q(code, dst_disp, RAX);
    code.extend_from_slice(&[0x48, 0x8B, 0x46, 8]);
    store_rsp_q(code, dst_disp + 8, RAX);
    mov_r32_imm32(code, R8, 16);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    let ok_1 = code.len() - 4;

    // IPv6: addr_len == 28 && u16[rsi] == 10 (SYS_AF_INET6). Copy 28B and rewrite family to 23 (WIN_AF_INET6).
    let is_v6_pos = code.len();
    patch_rel32(code, is_v6, is_v6_pos)?;
    code.extend_from_slice(&[0x48, 0x83, 0xFA, 28, 0x0F, 0x85, 0, 0, 0, 0]);
    einval_p.push(code.len() - 4);
    code.extend_from_slice(&[
        0x0F,
        0xB7,
        0x06,
        0x83,
        0xF8,
        SYS_AF_INET6 as u8,
        0x0F,
        0x85,
        0,
        0,
        0,
        0,
    ]);
    einval_p.push(code.len() - 4);
    code.extend_from_slice(&[0x48, 0x8B, 0x06]);
    store_rsp_q(code, dst_disp, RAX);
    code.extend_from_slice(&[0x48, 0x8B, 0x46, 8]);
    store_rsp_q(code, dst_disp + 8, RAX);
    code.extend_from_slice(&[0x48, 0x8B, 0x46, 16]);
    store_rsp_q(code, dst_disp + 16, RAX);
    code.extend_from_slice(&[0x8B, 0x46, 24]);
    store_rsp_d(code, dst_disp + 24, RAX);
    // Rewrite sa_family -> WIN_AF_INET6 (23)
    code.extend_from_slice(&[0x66, 0xC7, 0x84, 0x24]);
    code.extend_from_slice(&dst_disp.to_le_bytes());
    code.extend_from_slice(&WIN_AF_INET6.to_le_bytes());
    mov_r32_imm32(code, R8, 28);

    let ok_pos = code.len();
    patch_rel32(code, ok_1, ok_pos)?;
    Ok(())
}

/// `SysBind(rdi=vfd, rsi=addr_ptr, rdx=addr_len) -> rax`.
#[expect(
    clippy::too_many_lines,
    reason = "handles unbound validation, in-process refcounted ReusePortGroup joining/creation under [vfd_base + 32], and native Winsock bind"
)]
fn emit_stub_sys_bind(code: &mut Vec<u8>, sink: &mut WinStubPatchSink<'_>) -> Result<(), AotError> {
    // Frame 144B (16B aligned):
    //   [0..48)    shadow + scratch
    //   [48..80)   translated target sockaddr (`af` u16 +48, `port_be` u16 +50, ipv4 +52, ipv6 +56..72)
    //   [80..112)  getsockname buffer (`af` u16 +80, `port_be` u16 +82, ipv4 +84, ipv6 +88..104)
    //   [112]      namelen (u32)
    //   [116]      nonblock_one (u32)
    //   [120]      addr_len (u64: 16 or 28)
    //   [128]      lock_held (u64: 0 or 1 for [vfd_base + 32])
    let frame = 144i32;
    emit_stub_prologue(code, frame);
    mov_rr(code, R12, RDI);
    mov_rr(code, R13, RSI);
    mov_rr(code, R14, RDX);
    mov_r32_imm32(code, RAX, 0);
    store_rsp_q(code, 128, RAX); // lock_held = 0
    let mut ebadf_p = Vec::new();
    let mut enotsock_p = Vec::new();
    let mut einval_p = Vec::new();
    let mut wsa_err_p = Vec::new();
    let mut done_p = Vec::new();

    code.extend_from_slice(&[0x4D, 0x85, 0xE4, 0x0F, 0x88, 0, 0, 0, 0]);
    ebadf_p.push(code.len() - 4);
    code.extend_from_slice(&[0x49, 0x83, 0xFC, 2, 0x0F, 0x8E, 0, 0, 0, 0]);
    enotsock_p.push(code.len() - 4);
    emit_win_vfd_lookup(code, R12, RBX, &mut ebadf_p);
    mov_rr(code, RBP, RAX);
    code.extend_from_slice(&[
        0x83,
        0xE0,
        VFD_KIND_MASK,
        0x83,
        0xF8,
        VFD_KIND_SOCKET,
        0x0F,
        0x85,
        0,
        0,
        0,
        0,
    ]);
    enotsock_p.push(code.len() - 4);

    // Reject already-bound, connected, or listening sockets with -22 (-EINVAL), matching Tier 0.
    let bound_or_active = WIN_VFD_TCP_BOUND | WIN_VFD_TCP_CONNECTED | WIN_VFD_TCP_LISTENING;
    code.extend_from_slice(&[0xF7, 0xC5]); // test ebp, bound_or_active
    code.extend_from_slice(&bound_or_active.to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x85, 0, 0, 0, 0]);
    einval_p.push(code.len() - 4);

    mov_rr(code, RSI, R13);
    mov_rr(code, RDX, R14);
    emit_win_copy_translate_sockaddr(code, 48, &mut einval_p)?;
    store_rsp_q(code, 120, R8); // save addr_len (16 or 28)

    // Non-REUSEPORT sockets skip the group lock/scan and call Winsock bind() directly.
    let mut do_native_bind_p = Vec::new();
    code.extend_from_slice(&[0xF7, 0xC5]); // test ebp, WIN_VFD_REUSEPORT
    code.extend_from_slice(&WIN_VFD_REUSEPORT.to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x84, 0, 0, 0, 0]);
    do_native_bind_p.push(code.len() - 4);

    // Acquire [vfd_base + 32] (reuseport spinlock); unified `done` path guarantees release.
    emit_lock_vfd_reuseport_rcx(code)?;
    mov_r32_imm32(code, RAX, 1);
    store_rsp_q(code, 128, RAX); // lock_held = 1

    // Re-validate self slot under [vfd_base + 32] against concurrent close/bind/setsockopt.
    code.extend_from_slice(&[0x8B, 0x43, 0x08]); // eax = [rbx + 8]
    code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x8E, 0, 0, 0, 0]); // <= 0 -> -EBADF
    ebadf_p.push(code.len() - 4);
    mov_rr(code, RBP, RAX); // refresh tag_flags
    code.extend_from_slice(&[0xF7, 0xC5]); // test ebp, bound_or_active
    code.extend_from_slice(&bound_or_active.to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x85, 0, 0, 0, 0]); // already bound/active -> -EINVAL
    einval_p.push(code.len() - 4);
    code.extend_from_slice(&[0xF7, 0xC5]); // test ebp, WIN_VFD_REUSEPORT
    code.extend_from_slice(&WIN_VFD_REUSEPORT.to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x84, 0, 0, 0, 0]); // cleared concurrently -> native bind
    do_native_bind_p.push(code.len() - 4);

    // Ephemeral port 0 always binds a fresh OS socket (and creates a ReusePortGroup entry).
    load_rsp_w_zx(code, RAX, 50); // target sin_port / sin6_port
    code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x84, 0, 0, 0, 0]); // port == 0 -> native bind
    do_native_bind_p.push(code.len() - 4);

    // Scan the 64 ReusePortGroup entries (`vfd_base + 32768 + idx * 64`) for a live (`refcount > 0`)
    // matching group with the exact same (fam_type_bits, sa_family, port_be, ip_bytes).
    load_r15_q(code, R12, SC_VFD_BASE_OFF);
    code.extend_from_slice(&[0x49, 0x81, 0xC4]); // add r12, WIN_REUSEPORT_GROUPS_OFF
    code.extend_from_slice(&WIN_REUSEPORT_GROUPS_OFF.to_le_bytes());
    mov_rr(code, R13, R12);
    let grp_table_bytes = i32::try_from(WIN_REUSEPORT_MAX_GROUPS)
        .unwrap_or(64)
        .saturating_mul(WIN_REUSEPORT_GROUP_BYTES);
    code.extend_from_slice(&[0x49, 0x81, 0xC5]); // add r13, 64 * 64
    code.extend_from_slice(&grp_table_bytes.to_le_bytes());
    let rp_type_fam_mask = u32::from(VFD_SOCK_DGRAM | VFD_SOCK_IPV6);
    let mut scan_next_p = Vec::new();
    let mut found_group_p = Vec::new();

    let scan_lp = code.len();
    code.extend_from_slice(&[0x4D, 0x39, 0xEC, 0x0F, 0x83, 0, 0, 0, 0]); // cmp r12, r13; jae do_native_bind
    do_native_bind_p.push(code.len() - 4);
    // Only match active groups (`refcount > 0`, skipping 0 = free and -1 = draining).
    code.extend_from_slice(&[0x41, 0x83, 0x7C, 0x24, 8, 0, 0x0F, 0x8E, 0, 0, 0, 0]); // cmp dword [r12+8], 0; jle scan_next
    scan_next_p.push(code.len() - 4);
    // Match fam_type_bits ([r12 + 20] == ebp & (DGRAM | IPV6)).
    code.extend_from_slice(&[0x89, 0xE8, 0x25]); // mov eax, ebp; and eax, rp_type_fam_mask
    code.extend_from_slice(&rp_type_fam_mask.to_le_bytes());
    code.extend_from_slice(&[0x41, 0x39, 0x44, 0x24, 20, 0x0F, 0x85, 0, 0, 0, 0]); // cmp [r12+20], eax; jne scan_next
    scan_next_p.push(code.len() - 4);
    // Match af (`u16[r12 + 24] == u16[rsp + 48]`) and port_be (`u16[r12 + 26] == u16[rsp + 50]`).
    code.extend_from_slice(&[0x41, 0x0F, 0xB7, 0x44, 0x24, 24]); // movzx eax, word ptr [r12 + 24]
    load_rsp_w_zx(code, RDX, 48);
    code.extend_from_slice(&[0x39, 0xD0, 0x0F, 0x85, 0, 0, 0, 0]);
    scan_next_p.push(code.len() - 4);
    code.extend_from_slice(&[0x41, 0x0F, 0xB7, 0x44, 0x24, 26]); // movzx eax, word ptr [r12 + 26]
    load_rsp_w_zx(code, RDX, 50);
    code.extend_from_slice(&[0x39, 0xD0, 0x0F, 0x85, 0, 0, 0, 0]);
    scan_next_p.push(code.len() - 4);

    // Exact IP match: IPv4 u32 at [r12 + 28] vs [rsp + 52], or IPv6 16B at [r12 + 32..48) vs [rsp + 56..72).
    code.extend_from_slice(&[0xF7, 0xC5]); // test ebp, VFD_SOCK_IPV6
    code.extend_from_slice(&u32::from(VFD_SOCK_IPV6).to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x85, 0, 0, 0, 0]); // jnz cmp_v6
    let cmp_v6_p = code.len() - 4;
    code.extend_from_slice(&[0x41, 0x8B, 0x44, 0x24, 28]); // mov eax, dword ptr [r12 + 28]
    load_rsp_d(code, RDX, 52);
    code.extend_from_slice(&[0x39, 0xD0, 0x0F, 0x85, 0, 0, 0, 0]);
    scan_next_p.push(code.len() - 4);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    found_group_p.push(code.len() - 4);

    let cmp_v6_pos = code.len();
    patch_rel32(code, cmp_v6_p, cmp_v6_pos)?;
    code.extend_from_slice(&[0x49, 0x8B, 0x44, 0x24, 32]); // mov rax, qword ptr [r12 + 32]
    load_rsp_q(code, RDX, 56);
    code.extend_from_slice(&[0x48, 0x39, 0xD0, 0x0F, 0x85, 0, 0, 0, 0]);
    scan_next_p.push(code.len() - 4);
    code.extend_from_slice(&[0x49, 0x8B, 0x44, 0x24, 40]); // mov rax, qword ptr [r12 + 40]
    load_rsp_q(code, RDX, 64);
    code.extend_from_slice(&[0x48, 0x39, 0xD0, 0x0F, 0x85, 0, 0, 0, 0]);
    scan_next_p.push(code.len() - 4);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    found_group_p.push(code.len() - 4);

    let scan_next_pos = code.len();
    for p in scan_next_p {
        patch_rel32(code, p, scan_next_pos)?;
    }
    code.extend_from_slice(&[
        0x49,
        0x83,
        0xC4,
        WIN_REUSEPORT_GROUP_BYTES as u8,
        0xE9,
        0,
        0,
        0,
        0,
    ]);
    let scan_back = code.len() - 4;
    patch_rel32(code, scan_back, scan_lp)?;

    // Matching ReusePortGroup found (`r12 = group_ptr`): share its single `os_sock` (`r14`),
    // ensure kernel `FIONBIO = 1` (since refcount >= 2 may mix blocking/nonblocking VFDs),
    // increment refcount, install `[rbx + 0] = r14` and `[rbx + 16] = r12`, and close old unused socket.
    let found_group_pos = code.len();
    for p in found_group_p {
        patch_rel32(code, p, found_group_pos)?;
    }
    code.extend_from_slice(&[0x4D, 0x8B, 0x34, 0x24]); // mov r14, qword ptr [r12 + 0] (os_sock)
    code.extend_from_slice(&[0x41, 0xF7, 0x44, 0x24, 12]); // test dword ptr [r12 + 12], WIN_RP_GRP_NONBLOCK
    code.extend_from_slice(&WIN_RP_GRP_NONBLOCK.to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x85, 0, 0, 0, 0]); // already FIONBIO=1 -> skip_grp_nb
    let skip_grp_nb = code.len() - 4;
    mov_r32_imm32(code, RAX, 1);
    store_rsp_d(code, 116, RAX);
    mov_rr(code, RCX, R14);
    mov_r32_imm32(code, RDX, WIN_FIONBIO);
    lea_rsp(code, R8, 116);
    sink.call_iat_raw(code, WinImportKind::Ioctlsocket);
    code.extend_from_slice(&[0x41, 0x81, 0x4C, 0x24, 12]); // or dword ptr [r12 + 12], WIN_RP_GRP_NONBLOCK
    code.extend_from_slice(&WIN_RP_GRP_NONBLOCK.to_le_bytes());
    let skip_grp_nb_pos = code.len();
    patch_rel32(code, skip_grp_nb, skip_grp_nb_pos)?;

    code.extend_from_slice(&[0x41, 0x83, 0x44, 0x24, 8, 1]); // add dword ptr [r12 + 8], 1 (refcount++)
    code.extend_from_slice(&[0x48, 0x8B, 0x33]); // mov rsi, qword ptr [rbx + 0] (old_unused_sock)
    code.extend_from_slice(&[0x4C, 0x89, 0x33]); // mov qword ptr [rbx + 0], r14 (shared os_sock)
    code.extend_from_slice(&[0x4C, 0x89, 0x63, 16]); // mov qword ptr [rbx + 16], r12 (group_ptr)
    load_rsp_w_zx(code, RAX, 48); // af
    code.extend_from_slice(&[0xC1, 0xE0, 16]); // shl eax, 16
    load_rsp_w_zx(code, RCX, 50); // port_be
    code.extend_from_slice(&[0x09, 0xC8, 0x89, 0x43, 12]); // or eax, ecx; mov [rbx + 12], eax
    emit_win_vfd_or_flag_rbx(code, WIN_VFD_TCP_BOUND)?;
    emit_unlock_vfd_reuseport_rcx(code);
    mov_r32_imm32(code, RAX, 0);
    store_rsp_q(code, 128, RAX); // lock_held = 0
    code.extend_from_slice(&[0x48, 0x85, 0xF6, 0x0F, 0x84, 0, 0, 0, 0]); // old_sock == 0 -> skip close
    let skip_old_close = code.len() - 4;
    mov_rr(code, RCX, RSI);
    sink.call_iat_raw(code, WinImportKind::Closesocket);
    let skip_old_close_pos = code.len();
    patch_rel32(code, skip_old_close, skip_old_close_pos)?;
    mov_r32_imm32(code, RAX, 0);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    done_p.push(code.len() - 4);

    // Native Winsock bind (non-REUSEPORT, port == 0, or first REUSEPORT listener on this address).
    let do_native_bind_pos = code.len();
    for p in do_native_bind_p {
        patch_rel32(code, p, do_native_bind_pos)?;
    }
    code.extend_from_slice(&[0x48, 0x8B, 0x0B]); // rcx = sock
    lea_rsp(code, RDX, 48);
    load_rsp_q(code, R8, 120); // addr_len (16 or 28)
    sink.call_iat_raw(code, WinImportKind::Bind);
    code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x85, 0, 0, 0, 0]);
    wsa_err_p.push(code.len() - 4);

    // Zero [rsp + 80..112), call getsockname, and record bound (af << 16) | port_be in [rbx + 12].
    mov_r32_imm32(code, RAX, 0);
    store_rsp_q(code, 80, RAX);
    store_rsp_q(code, 88, RAX);
    store_rsp_q(code, 96, RAX);
    store_rsp_q(code, 104, RAX);
    mov_r32_imm32(code, RAX, 28);
    store_rsp_d(code, 112, RAX);
    code.extend_from_slice(&[0x48, 0x8B, 0x0B]);
    lea_rsp(code, RDX, 80);
    lea_rsp(code, R8, 112);
    sink.call_iat_raw(code, WinImportKind::Getsockname);
    code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x85, 0, 0, 0, 0]);
    let skip_rec_gsn = code.len() - 4;
    load_rsp_w_zx(code, RAX, 80); // af
    code.extend_from_slice(&[0xC1, 0xE0, 16]);
    load_rsp_w_zx(code, RCX, 82); // port_be
    code.extend_from_slice(&[0x09, 0xC8, 0x89, 0x43, 12]);

    // If WIN_VFD_REUSEPORT is set (and we hold [vfd_base + 32]), allocate a free ReusePortGroup slot
    // (`refcount == 0`, strictly skipping `-1` draining slots) and populate it with the bound address.
    code.extend_from_slice(&[0xF7, 0xC5]); // test ebp, WIN_VFD_REUSEPORT
    code.extend_from_slice(&WIN_VFD_REUSEPORT.to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x84, 0, 0, 0, 0]);
    let skip_grp_alloc_1 = code.len() - 4;
    load_r15_q(code, R12, SC_VFD_BASE_OFF);
    code.extend_from_slice(&[0x49, 0x81, 0xC4]); // add r12, WIN_REUSEPORT_GROUPS_OFF
    code.extend_from_slice(&WIN_REUSEPORT_GROUPS_OFF.to_le_bytes());
    mov_rr(code, R13, R12);
    code.extend_from_slice(&[0x49, 0x81, 0xC5]); // add r13, 64 * 64
    code.extend_from_slice(&grp_table_bytes.to_le_bytes());
    let alloc_lp = code.len();
    code.extend_from_slice(&[0x4D, 0x39, 0xEC, 0x0F, 0x83, 0, 0, 0, 0]); // cmp r12, r13; jae skip_grp_alloc
    let skip_grp_alloc_2 = code.len() - 4;
    code.extend_from_slice(&[0x41, 0x83, 0x7C, 0x24, 8, 0, 0x0F, 0x84, 0, 0, 0, 0]); // cmp dword [r12+8], 0; je found_free_grp
    let found_free_grp_p = code.len() - 4;
    code.extend_from_slice(&[
        0x49,
        0x83,
        0xC4,
        WIN_REUSEPORT_GROUP_BYTES as u8,
        0xE9,
        0,
        0,
        0,
        0,
    ]);
    let alloc_back = code.len() - 4;
    patch_rel32(code, alloc_back, alloc_lp)?;

    let found_free_grp_pos = code.len();
    patch_rel32(code, found_free_grp_p, found_free_grp_pos)?;
    // Zero 64-byte group slot `[r12 + 0..64)` (`8 * 8B`).
    mov_rr(code, RDI, R12);
    mov_r32_imm32(code, RCX, 8);
    mov_r32_imm32(code, RAX, 0);
    code.extend_from_slice(&[0xFC, 0xF3, 0x48, 0xAB]); // cld; rep stosq
                                                       // [r12 + 0] = [rbx + 0] (os_sock)
    code.extend_from_slice(&[0x48, 0x8B, 0x03, 0x49, 0x89, 0x04, 0x24]);
    // [r12 + 12] = (([rbx + 8] & WIN_VFD_NONBLOCK) != 0) ? WIN_RP_GRP_NONBLOCK : 0
    mov_r32_imm32(code, RAX, 0);
    code.extend_from_slice(&[0xF7, 0x43, 0x08]);
    code.extend_from_slice(&WIN_VFD_NONBLOCK.to_le_bytes());
    code.extend_from_slice(&[0x74, 0x05]);
    mov_r32_imm32(code, RAX, WIN_RP_GRP_NONBLOCK);
    code.extend_from_slice(&[0x41, 0x89, 0x44, 0x24, 12]);
    // [r12 + 20] = ebp & (VFD_SOCK_DGRAM | VFD_SOCK_IPV6)
    code.extend_from_slice(&[0x89, 0xE8, 0x25]);
    code.extend_from_slice(&rp_type_fam_mask.to_le_bytes());
    code.extend_from_slice(&[0x41, 0x89, 0x44, 0x24, 20]);
    // Copy [rsp + 80..112) (32B getsockname) into [r12 + 24..56).
    load_rsp_q(code, RAX, 80);
    code.extend_from_slice(&[0x49, 0x89, 0x44, 0x24, 24]);
    load_rsp_q(code, RAX, 88);
    code.extend_from_slice(&[0x49, 0x89, 0x44, 0x24, 32]);
    load_rsp_q(code, RAX, 96);
    code.extend_from_slice(&[0x49, 0x89, 0x44, 0x24, 40]);
    load_rsp_q(code, RAX, 104);
    code.extend_from_slice(&[0x49, 0x89, 0x44, 0x24, 48]);
    // [r12 + 8] = 1 (refcount = 1), [rbx + 16] = r12 (group_ptr)
    code.extend_from_slice(&[0x41, 0xC7, 0x44, 0x24, 8, 1, 0, 0, 0]);
    code.extend_from_slice(&[0x4C, 0x89, 0x63, 16]);

    let skip_rec_gsn_pos = code.len();
    patch_rel32(code, skip_rec_gsn, skip_rec_gsn_pos)?;
    patch_rel32(code, skip_grp_alloc_1, skip_rec_gsn_pos)?;
    patch_rel32(code, skip_grp_alloc_2, skip_rec_gsn_pos)?;
    emit_win_vfd_or_flag_rbx(code, WIN_VFD_TCP_BOUND)?;
    mov_r32_imm32(code, RAX, 0);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    done_p.push(code.len() - 4);

    let err_pos = code.len();
    for p in wsa_err_p {
        patch_rel32(code, p, err_pos)?;
    }
    sink.call_iat_raw(code, WinImportKind::WsaGetLastError);
    sink.call_helper(code, WinHelperStubKind::ErrToNegErrno);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    done_p.push(code.len() - 4);

    for (patches, err) in [(&ebadf_p, -9), (&enotsock_p, -88), (&einval_p, -22)] {
        if !patches.is_empty() {
            let pos = code.len();
            for &p in patches {
                patch_rel32(code, p, pos)?;
            }
            mov_r64_sext32(code, RAX, err);
            code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
            done_p.push(code.len() - 4);
        }
    }
    let done_pos = code.len();
    for p in done_p {
        patch_rel32(code, p, done_pos)?;
    }
    // Release [vfd_base + 32] if still held (preserves return value in rax).
    load_rsp_q(code, RCX, 128);
    code.extend_from_slice(&[0x48, 0x85, 0xC9, 0x0F, 0x84, 0, 0, 0, 0]);
    let skip_final_ulk = code.len() - 4;
    emit_unlock_vfd_reuseport_rcx(code);
    let skip_final_ulk_pos = code.len();
    patch_rel32(code, skip_final_ulk, skip_final_ulk_pos)?;
    emit_stub_epilogue(code, frame);
    Ok(())
}

/// `SysConnect(rdi=vfd, rsi=addr_ptr, rdx=addr_len) -> rax`.
#[expect(
    clippy::too_many_lines,
    reason = "handles two-pass getsockname non-listening TCP fast-refusal (with SO_REUSEADDR sibling-listener override), Winsock connect, and checked WSAPoll+SO_ERROR completion for non-blocking sockets"
)]
fn emit_stub_sys_connect(
    code: &mut Vec<u8>,
    sink: &mut WinStubPatchSink<'_>,
) -> Result<(), AotError> {
    // Frame 160B:
    //   [0..40)   shadow + arg4
    //   [48..80)  target sockaddr (af u16 at +48, port u16 at +50, ipv4 at +52, ipv6 at +56..72)
    //   [80..96)  WSAPOLLFD
    //   [96]      so_error (u32)
    //   [100]     optlen (u32)
    //   [112..144) candidate bound sockaddr from getsockname
    //   [144]     namelen (u32)
    let frame = 160i32;
    emit_stub_prologue(code, frame);
    mov_rr(code, R12, RDI);
    mov_rr(code, R13, RSI);
    mov_rr(code, R14, RDX);
    let mut ebadf_p = Vec::new();
    let mut enotsock_p = Vec::new();
    let mut einval_p = Vec::new();
    let mut done_p = Vec::new();

    code.extend_from_slice(&[0x4D, 0x85, 0xE4, 0x0F, 0x88, 0, 0, 0, 0]);
    ebadf_p.push(code.len() - 4);
    code.extend_from_slice(&[0x49, 0x83, 0xFC, 2, 0x0F, 0x8E, 0, 0, 0, 0]);
    enotsock_p.push(code.len() - 4);
    emit_win_vfd_lookup(code, R12, RBX, &mut ebadf_p);
    mov_rr(code, RBP, RAX);
    code.extend_from_slice(&[
        0x83,
        0xE0,
        VFD_KIND_MASK,
        0x83,
        0xF8,
        VFD_KIND_SOCKET,
        0x0F,
        0x85,
        0,
        0,
        0,
        0,
    ]);
    enotsock_p.push(code.len() - 4);

    mov_rr(code, RSI, R13);
    mov_rr(code, RDX, R14);
    emit_win_copy_translate_sockaddr(code, 48, &mut einval_p)?;
    mov_rr(code, R14, R8); // save addr_len (16 or 28)

    // In-process non-listening bound TCP pre-scan (aligned with Tier 0 `has_non_listening_tcp_bound_at`
    // and AArch64Macos `emit_a64_darwin_check_non_listening_tcp_bound`):
    // Only run when `self` is an unconnected, non-listening TCP socket AND target port != 0.
    let mut skip_nolisten_patches = Vec::new();
    // A socket with a non-blocking connect in flight (`CONNECTING`) is re-issuing `SysConnect`: it
    // must reach Winsock `connect()` (`WSAEALREADY` / `WSAEISCONN`) instead of the sibling pre-scan.
    let self_skip_mask = u32::from(VFD_SOCK_DGRAM) | WIN_VFD_TCP_ACTIVE | WIN_VFD_TCP_LISTENING;
    code.extend_from_slice(&[0xF7, 0xC5]); // test ebp, self_skip_mask
    code.extend_from_slice(&self_skip_mask.to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x85, 0, 0, 0, 0]); // jnz skip_nolisten_scan
    skip_nolisten_patches.push(code.len() - 4);
    load_rsp_w_zx(code, RAX, 50); // target sin_port / sin6_port
    code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x84, 0, 0, 0, 0]); // port == 0 -> skip
    skip_nolisten_patches.push(code.len() - 4);

    // Pass 1 (zero-syscall L1 pre-scan over vfd = 3..1024, skipping self slot `rbx`):
    // Look for any live same-family sibling TCP socket that is BOUND and neither LISTENING nor CONNECTED.
    // If none exist, jump directly to Winsock `connect()` with zero extra syscalls.
    load_r15_q(code, R12, SC_VFD_BASE_OFF);
    mov_rr(code, RDI, R12);
    code.extend_from_slice(&[0x48, 0x81, 0xC7]); // add rdi, VFD_MAX_FDS * WIN_VFD_SLOT_BYTES
    code.extend_from_slice(&(VFD_MAX_FDS * WIN_VFD_SLOT_BYTES).to_le_bytes());
    code.extend_from_slice(&[0x49, 0x83, 0xC4, (3 * WIN_VFD_SLOT_BYTES) as u8]); // r12 = &vfd[3]
    let p1_lp = code.len();
    code.extend_from_slice(&[0x49, 0x39, 0xFC, 0x0F, 0x83, 0, 0, 0, 0]); // cmp r12, rdi; jae skip
    skip_nolisten_patches.push(code.len() - 4);
    code.extend_from_slice(&[0x49, 0x39, 0xDC, 0x0F, 0x84, 0, 0, 0, 0]); // cmp r12, rbx; je p1_next (skip self!)
    let p1_next_1 = code.len() - 4;
    code.extend_from_slice(&[0x41, 0x8B, 0x54, 0x24, 0x08]); // mov edx, dword ptr [r12 + 8]
    code.extend_from_slice(&[0x85, 0xD2, 0x0F, 0x8E, 0, 0, 0, 0]); // <= 0 -> p1_next
    let p1_next_2 = code.len() - 4;
    code.extend_from_slice(&[
        0x89,
        0xD0,
        0x83,
        0xE0,
        VFD_KIND_MASK,
        0x83,
        0xF8,
        VFD_KIND_SOCKET,
        0x0F,
        0x85,
        0,
        0,
        0,
        0,
    ]);
    let p1_next_3 = code.len() - 4;
    code.extend_from_slice(&[0xF7, 0xC2]); // test edx, DGRAM|LISTENING|CONNECTED
    code.extend_from_slice(&self_skip_mask.to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x85, 0, 0, 0, 0]);
    let p1_next_4 = code.len() - 4;
    code.extend_from_slice(&[0xF7, 0xC2]); // test edx, BOUND
    code.extend_from_slice(&WIN_VFD_TCP_BOUND.to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x84, 0, 0, 0, 0]);
    let p1_next_5 = code.len() - 4;
    // Same IPv6 family bit: ((edx ^ ebp) & VFD_SOCK_IPV6) == 0 -> found candidate, enter Pass 2!
    code.extend_from_slice(&[0x89, 0xD0, 0x31, 0xE8, 0xA9]);
    code.extend_from_slice(&u32::from(VFD_SOCK_IPV6).to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x84, 0, 0, 0, 0]); // jz pass2_start
    let pass2_enter_p = code.len() - 4;

    let p1_next_pos = code.len();
    for p in [p1_next_1, p1_next_2, p1_next_3, p1_next_4, p1_next_5] {
        patch_rel32(code, p, p1_next_pos)?;
    }
    code.extend_from_slice(&[0x49, 0x83, 0xC4, WIN_VFD_SLOT_BYTES as u8, 0xE9, 0, 0, 0, 0]);
    let p1_back = code.len() - 4;
    patch_rel32(code, p1_back, p1_lp)?;

    // Pass 2: Full scan over ALL vfd slots 3..1024 (skipping self slot `rbx`), querying `getsockname`
    // to match family + port + IP (wildcard 0.0.0.0/:: or exact match). Records `esi = 1` on any
    // matching non-listening bound socket, but if ANY sibling VFD has `WIN_VFD_TCP_LISTENING` at a
    // matching address (`SO_REUSEADDR` sibling listener), immediately overrides and proceeds to `connect()`.
    let pass2_start = code.len();
    patch_rel32(code, pass2_enter_p, pass2_start)?;
    code.extend_from_slice(&[0x31, 0xF6]); // xor esi, esi (saw_non_listening = 0)
    load_r15_q(code, R12, SC_VFD_BASE_OFF);
    code.extend_from_slice(&[0x49, 0x83, 0xC4, (3 * WIN_VFD_SLOT_BYTES) as u8]); // r12 = &vfd[3]
                                                                                 // rdi still holds &vfd[1024] (Win64 callee-saved!).
    let p2_lp = code.len();
    code.extend_from_slice(&[0x49, 0x39, 0xFC, 0x0F, 0x83, 0, 0, 0, 0]); // cmp r12, rdi; jae p2_done
    let p2_done_p = code.len() - 4;
    code.extend_from_slice(&[0x49, 0x39, 0xDC, 0x0F, 0x84, 0, 0, 0, 0]); // cmp r12, rbx; je p2_next (skip self!)
    let p2_next_self = code.len() - 4;
    // Load `other_tag` into callee-saved `r13d` so it survives `getsockname`.
    code.extend_from_slice(&[0x45, 0x8B, 0x6C, 0x24, 0x08]); // mov r13d, dword ptr [r12 + 8]
    code.extend_from_slice(&[0x45, 0x85, 0xED, 0x0F, 0x8E, 0, 0, 0, 0]); // test r13d, r13d; jle p2_next
    let p2_next_dead = code.len() - 4;
    code.extend_from_slice(&[
        0x44,
        0x89,
        0xE8,
        0x83,
        0xE0,
        VFD_KIND_MASK,
        0x83,
        0xF8,
        VFD_KIND_SOCKET,
        0x0F,
        0x85,
        0,
        0,
        0,
        0,
    ]);
    let p2_next_kind = code.len() - 4;
    code.extend_from_slice(&[0x41, 0xF7, 0xC5]); // test r13d, VFD_SOCK_DGRAM
    code.extend_from_slice(&u32::from(VFD_SOCK_DGRAM).to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x85, 0, 0, 0, 0]);
    let p2_next_dgram = code.len() - 4;
    code.extend_from_slice(&[0x44, 0x89, 0xE8, 0x31, 0xE8, 0xA9]); // ((r13d ^ ebp) & VFD_SOCK_IPV6) == 0
    code.extend_from_slice(&u32::from(VFD_SOCK_IPV6).to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x85, 0, 0, 0, 0]);
    let p2_next_fam = code.len() - 4;
    // Inspect candidate if LISTENING, or if BOUND && !CONNECTED (skip connected non-listeners and unbound sockets).
    code.extend_from_slice(&[0x41, 0xF7, 0xC5]);
    code.extend_from_slice(&WIN_VFD_TCP_LISTENING.to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x85, 0, 0, 0, 0]); // jnz p2_check_gsn
    let p2_check_gsn_p = code.len() - 4;
    code.extend_from_slice(&[0x41, 0xF7, 0xC5]);
    code.extend_from_slice(&WIN_VFD_TCP_CONNECTED.to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x85, 0, 0, 0, 0]); // connected -> p2_next
    let p2_next_conn = code.len() - 4;
    code.extend_from_slice(&[0x41, 0xF7, 0xC5]);
    code.extend_from_slice(&WIN_VFD_TCP_BOUND.to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x84, 0, 0, 0, 0]); // !bound -> p2_next
    let p2_next_unbound = code.len() - 4;

    let p2_check_gsn_pos = code.len();
    patch_rel32(code, p2_check_gsn_p, p2_check_gsn_pos)?;
    code.extend_from_slice(&[0x49, 0x8B, 0x0C, 0x24]); // mov rcx, qword ptr [r12 + 0] (other_sock)
    code.extend_from_slice(&[0x48, 0x85, 0xC9, 0x0F, 0x84, 0, 0, 0, 0]); // null sock -> p2_next
    let p2_next_nullsock = code.len() - 4;
    mov_r32_imm32(code, RAX, 0);
    store_rsp_q(code, 112, RAX);
    store_rsp_q(code, 120, RAX);
    store_rsp_q(code, 128, RAX);
    store_rsp_q(code, 136, RAX);
    mov_r32_imm32(code, RAX, 28);
    store_rsp_d(code, 144, RAX);
    lea_rsp(code, RDX, 112);
    lea_rsp(code, R8, 144);
    sink.call_iat_raw(code, WinImportKind::Getsockname);
    code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x85, 0, 0, 0, 0]); // getsockname != 0 -> p2_next
    let p2_next_gsn = code.len() - 4;
    // Verify sa_family and port match target sockaddr at [rsp + 48].
    load_rsp_w_zx(code, RAX, 112);
    load_rsp_w_zx(code, RDX, 48);
    code.extend_from_slice(&[0x39, 0xD0, 0x0F, 0x85, 0, 0, 0, 0]);
    let p2_next_safam = code.len() - 4;
    load_rsp_w_zx(code, RAX, 114);
    load_rsp_w_zx(code, RDX, 50);
    code.extend_from_slice(&[0x39, 0xD0, 0x0F, 0x85, 0, 0, 0, 0]);
    let p2_next_port = code.len() - 4;

    // Verify IP address match (bound IP is wildcard, target IP is wildcard, or bound IP == target IP).
    let mut p2_ip_matched_p = Vec::new();
    let mut p2_ip_mismatch_p = Vec::new();
    code.extend_from_slice(&[0xF7, 0xC5]); // test ebp, VFD_SOCK_IPV6
    code.extend_from_slice(&u32::from(VFD_SOCK_IPV6).to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x85, 0, 0, 0, 0]); // jnz p2_v6
    let p2_v6_p = code.len() - 4;
    // IPv4: u32 at +4 ([rsp + 116] vs [rsp + 52])
    load_rsp_d(code, RAX, 116);
    code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x84, 0, 0, 0, 0]); // bound == 0.0.0.0
    p2_ip_matched_p.push(code.len() - 4);
    load_rsp_d(code, RDX, 52);
    code.extend_from_slice(&[0x85, 0xD2, 0x0F, 0x84, 0, 0, 0, 0]); // target == 0.0.0.0
    p2_ip_matched_p.push(code.len() - 4);
    code.extend_from_slice(&[0x39, 0xD0, 0x0F, 0x85, 0, 0, 0, 0]); // cmp eax, edx; jne p2_next
    p2_ip_mismatch_p.push(code.len() - 4);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]); // jmp p2_ip_matched
    p2_ip_matched_p.push(code.len() - 4);

    // IPv6: 16 bytes at +8 ([rsp + 120..136) vs [rsp + 56..72))
    let p2_v6_pos = code.len();
    patch_rel32(code, p2_v6_p, p2_v6_pos)?;
    load_rsp_q(code, RAX, 120);
    load_rsp_q(code, RDX, 128);
    mov_rr(code, RCX, RAX);
    code.extend_from_slice(&[0x48, 0x09, 0xD1, 0x0F, 0x84, 0, 0, 0, 0]); // bound == ::
    p2_ip_matched_p.push(code.len() - 4);
    load_rsp_q(code, R8, 56);
    load_rsp_q(code, R9, 64);
    mov_rr(code, RCX, R8);
    code.extend_from_slice(&[0x4C, 0x09, 0xC9, 0x0F, 0x84, 0, 0, 0, 0]); // target == ::
    p2_ip_matched_p.push(code.len() - 4);
    code.extend_from_slice(&[0x4C, 0x39, 0xC0, 0x0F, 0x85, 0, 0, 0, 0]); // cmp rax, r8; jne p2_next
    p2_ip_mismatch_p.push(code.len() - 4);
    code.extend_from_slice(&[0x4C, 0x39, 0xCA, 0x0F, 0x85, 0, 0, 0, 0]); // cmp rdx, r9; jne p2_next
    p2_ip_mismatch_p.push(code.len() - 4);

    let p2_ip_matched_pos = code.len();
    for p in p2_ip_matched_p {
        patch_rel32(code, p, p2_ip_matched_pos)?;
    }
    // If a sibling socket IS listening on this matching address (`SO_REUSEADDR` sibling listener),
    // immediately override and proceed to Winsock `connect()`.
    code.extend_from_slice(&[0x41, 0xF7, 0xC5]);
    code.extend_from_slice(&WIN_VFD_TCP_LISTENING.to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x85, 0, 0, 0, 0]); // jnz skip_nolisten_scan
    skip_nolisten_patches.push(code.len() - 4);
    mov_r32_imm32(code, RSI, 1); // saw_non_listening = true

    let p2_next_pos = code.len();
    for p in [
        p2_next_self,
        p2_next_dead,
        p2_next_kind,
        p2_next_dgram,
        p2_next_fam,
        p2_next_conn,
        p2_next_unbound,
        p2_next_nullsock,
        p2_next_gsn,
        p2_next_safam,
        p2_next_port,
    ] {
        patch_rel32(code, p, p2_next_pos)?;
    }
    for p in p2_ip_mismatch_p {
        patch_rel32(code, p, p2_next_pos)?;
    }
    code.extend_from_slice(&[0x49, 0x83, 0xC4, WIN_VFD_SLOT_BYTES as u8, 0xE9, 0, 0, 0, 0]);
    let p2_back = code.len() - 4;
    patch_rel32(code, p2_back, p2_lp)?;

    let p2_done_pos = code.len();
    patch_rel32(code, p2_done_p, p2_done_pos)?;
    code.extend_from_slice(&[0x85, 0xF6, 0x0F, 0x84, 0, 0, 0, 0]); // !saw_non_listening -> connect
    skip_nolisten_patches.push(code.len() - 4);
    mov_r64_sext32(code, RAX, -111); // -ECONNREFUSED
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    done_p.push(code.len() - 4);

    let skip_nl_pos = code.len();
    for p in skip_nolisten_patches {
        patch_rel32(code, p, skip_nl_pos)?;
    }

    // Winsock connect(sock, &[rsp+48], r14d)
    code.extend_from_slice(&[0x48, 0x8B, 0x0B]); // rcx = sock
    lea_rsp(code, RDX, 48);
    mov_rr(code, R8, R14);
    sink.call_iat_raw(code, WinImportKind::Connect);
    code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x84, 0, 0, 0, 0]); // == 0 -> connected_ok
    let connected_ok_1 = code.len() - 4;

    sink.call_iat_raw(code, WinImportKind::WsaGetLastError);
    store_rsp_d(code, 96, RAX); // keep the Winsock error across the flag update below
                                // `SOCK_NONBLOCK` sockets: WSAEWOULDBLOCK (10035) / WSAEINPROGRESS (10036) mean the handshake is
                                // under way. Return -EINPROGRESS (-115) immediately (docs/rul_spec_v1.md `SysConnect`); the
                                // caller waits via a bounded `SysEpollWait` (WSAPoll) and re-issues `SysConnect`.
                                // Blocking sockets block inside Winsock `connect()` and never reach this branch.
    code.extend_from_slice(&[0x3D]);
    code.extend_from_slice(&10035u32.to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x84, 0, 0, 0, 0]);
    let in_progress_1 = code.len() - 4;
    code.extend_from_slice(&[0x3D]);
    code.extend_from_slice(&10036u32.to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x84, 0, 0, 0, 0]);
    let in_progress_2 = code.len() - 4;
    // Re-issued `SysConnect` on a socket with `CONNECTING` set:
    //   WSAEISCONN (10056): the handshake finished -> report success once (like Linux and Tier 0).
    //   WSAEALREADY (10037): still pending -> -EALREADY, flags unchanged.
    //   any other error: the attempt failed -> report it once and leave the socket reusable.
    code.extend_from_slice(&[0x3D]);
    code.extend_from_slice(&10037u32.to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x84, 0, 0, 0, 0]); // WSAEALREADY -> plain_err
    let plain_err_1 = code.len() - 4;
    code.extend_from_slice(&[0x3D]);
    code.extend_from_slice(&10056u32.to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x85, 0, 0, 0, 0]); // not WSAEISCONN -> clear_err
    let clear_err = code.len() - 4;
    code.extend_from_slice(&[0xF7, 0x43, 0x08]); // test dword ptr [rbx + 8], CONNECTING
    code.extend_from_slice(&WIN_VFD_TCP_CONNECTING.to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x84, 0, 0, 0, 0]); // not CONNECTING -> plain_err (-EISCONN)
    let plain_err_2 = code.len() - 4;
    emit_win_vfd_update_flags_rbx(code, WIN_VFD_TCP_CONNECTED, WIN_VFD_TCP_CONNECTING)?;
    mov_r32_imm32(code, RAX, 0);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    done_p.push(code.len() - 4);

    let clear_err_pos = code.len();
    patch_rel32(code, clear_err, clear_err_pos)?;
    emit_win_vfd_update_flags_rbx(code, 0, WIN_VFD_TCP_CONNECTING)?;
    let plain_err_pos = code.len();
    patch_rel32(code, plain_err_1, plain_err_pos)?;
    patch_rel32(code, plain_err_2, plain_err_pos)?;
    load_rsp_d(code, RAX, 96);
    sink.call_helper(code, WinHelperStubKind::ErrToNegErrno);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    done_p.push(code.len() - 4);

    let in_progress_pos = code.len();
    patch_rel32(code, in_progress_1, in_progress_pos)?;
    patch_rel32(code, in_progress_2, in_progress_pos)?;
    // Mark the socket as connecting so `SysEpollWait` does not synthesize EPOLLHUP for it.
    emit_win_vfd_or_flag_rbx(code, WIN_VFD_TCP_CONNECTING)?;
    mov_r64_sext32(code, RAX, -115); // -EINPROGRESS
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    done_p.push(code.len() - 4);

    let conn_ok_pos = code.len();
    patch_rel32(code, connected_ok_1, conn_ok_pos)?;
    emit_win_vfd_update_flags_rbx(code, WIN_VFD_TCP_CONNECTED, WIN_VFD_TCP_CONNECTING)?;
    mov_r32_imm32(code, RAX, 0);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    done_p.push(code.len() - 4);

    for (patches, err) in [(&ebadf_p, -9), (&enotsock_p, -88), (&einval_p, -22)] {
        if !patches.is_empty() {
            let pos = code.len();
            for &p in patches {
                patch_rel32(code, p, pos)?;
            }
            mov_r64_sext32(code, RAX, err);
            code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
            done_p.push(code.len() - 4);
        }
    }
    let done_pos = code.len();
    for p in done_p {
        patch_rel32(code, p, done_pos)?;
    }
    emit_stub_epilogue(code, frame);
    Ok(())
}

/// `SysListen(rdi=vfd, rsi=backlog) -> rax`.
#[expect(
    clippy::too_many_lines,
    reason = "validates TCP socket kind, deduplicates Winsock listen() across shared ReusePortGroup members under [vfd_base + 32], and sets per-VFD LISTENING state"
)]
fn emit_stub_sys_listen(
    code: &mut Vec<u8>,
    sink: &mut WinStubPatchSink<'_>,
) -> Result<(), AotError> {
    let frame = 48i32;
    emit_stub_prologue(code, frame);
    mov_rr(code, R12, RDI);
    mov_rr(code, R13, RSI);
    let mut ebadf_p = Vec::new();
    let mut enotsock_p = Vec::new();
    let mut eopnotsupp_p = Vec::new();
    let mut done_p = Vec::new();

    code.extend_from_slice(&[0x4D, 0x85, 0xE4, 0x0F, 0x88, 0, 0, 0, 0]);
    ebadf_p.push(code.len() - 4);
    code.extend_from_slice(&[0x49, 0x83, 0xFC, 2, 0x0F, 0x8E, 0, 0, 0, 0]);
    enotsock_p.push(code.len() - 4);
    emit_win_vfd_lookup(code, R12, RBX, &mut ebadf_p);
    code.extend_from_slice(&[0x89, 0xC2]); // mov edx, eax (preserve full tag_flags)
    code.extend_from_slice(&[
        0x83,
        0xE0,
        VFD_KIND_MASK,
        0x83,
        0xF8,
        VFD_KIND_SOCKET,
        0x0F,
        0x85,
        0,
        0,
        0,
        0,
    ]);
    enotsock_p.push(code.len() - 4);
    // Reject UDP (SOCK_DGRAM) immediately with -95 (-EOPNOTSUPP).
    code.extend_from_slice(&[0xF7, 0xC2, VFD_SOCK_DGRAM, 0, 0, 0, 0x0F, 0x85, 0, 0, 0, 0]);
    eopnotsupp_p.push(code.len() - 4);

    // Clamp backlog to [1, 4096]
    code.extend_from_slice(&[0x49, 0x83, 0xFD, 1, 0x7D, 0x06, 0x41, 0xBD, 1, 0, 0, 0]);
    code.extend_from_slice(&[
        0x49, 0x81, 0xFD, 0x00, 0x10, 0, 0, 0x7E, 0x06, 0x41, 0xBD, 0x00, 0x10, 0, 0,
    ]);

    // Synchronize ReusePortGroup listen transition under [vfd_base + 32] so Winsock listen()
    // is invoked at most once on a shared SO_REUSEPORT endpoint (preventing WSAEINVAL -22).
    emit_lock_vfd_reuseport_rcx(code)?;
    code.extend_from_slice(&[0x8B, 0x43, 0x08]); // mov eax, dword ptr [rbx + 8]
    code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x8E, 0, 0, 0, 0]); // <= 0 -> unlock + -EBADF
    let ulk_ebadf_p = code.len() - 4;
    code.extend_from_slice(&[0x4C, 0x8B, 0x73, 16]); // mov r14, qword ptr [rbx + 16] (group_ptr)
    code.extend_from_slice(&[0x4D, 0x85, 0xF6, 0x0F, 0x84, 0, 0, 0, 0]); // == 0 -> standalone_listen
    let standalone_p = code.len() - 4;

    // Grouped SO_REUSEPORT listener (`r14 != 0`):
    code.extend_from_slice(&[0x41, 0xF7, 0x46, 12]); // test dword ptr [r14 + 12], WIN_RP_GRP_LISTENING
    code.extend_from_slice(&WIN_RP_GRP_LISTENING.to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x85, 0, 0, 0, 0]); // already listening -> grp_mark_listening
    let grp_already_p = code.len() - 4;

    // First SysListen on this ReusePortGroup: call Winsock listen([r14 + 0], r13d).
    code.extend_from_slice(&[0x49, 0x8B, 0x0E]); // mov rcx, qword ptr [r14 + 0]
    mov_rr(code, RDX, R13);
    sink.call_iat_raw(code, WinImportKind::Listen);
    code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x85, 0, 0, 0, 0]); // != 0 -> grp_err
    let grp_err_p = code.len() - 4;
    code.extend_from_slice(&[0x41, 0x81, 0x4E, 12]); // or dword ptr [r14 + 12], WIN_RP_GRP_LISTENING
    code.extend_from_slice(&WIN_RP_GRP_LISTENING.to_le_bytes());

    let grp_mark_pos = code.len();
    patch_rel32(code, grp_already_p, grp_mark_pos)?;
    emit_win_vfd_or_flag_rbx(code, WIN_VFD_TCP_LISTENING)?;
    emit_unlock_vfd_reuseport_rcx(code);
    mov_r32_imm32(code, RAX, 0);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    done_p.push(code.len() - 4);

    let grp_err_pos = code.len();
    patch_rel32(code, grp_err_p, grp_err_pos)?;
    sink.call_iat_raw(code, WinImportKind::WsaGetLastError);
    emit_unlock_vfd_reuseport_rcx(code); // preserves eax!
    sink.call_helper(code, WinHelperStubKind::ErrToNegErrno);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    done_p.push(code.len() - 4);

    let ulk_ebadf_pos = code.len();
    patch_rel32(code, ulk_ebadf_p, ulk_ebadf_pos)?;
    emit_unlock_vfd_reuseport_rcx(code);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    ebadf_p.push(code.len() - 4);

    // Standalone TCP socket (`group_ptr == 0`): unlock [vfd_base + 32] and call Winsock listen().
    let standalone_pos = code.len();
    patch_rel32(code, standalone_p, standalone_pos)?;
    emit_unlock_vfd_reuseport_rcx(code);
    code.extend_from_slice(&[0x48, 0x8B, 0x0B]);
    mov_rr(code, RDX, R13);
    sink.call_iat_raw(code, WinImportKind::Listen);
    code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x85, 0, 0, 0, 0]);
    let err_p = code.len() - 4;
    emit_win_vfd_or_flag_rbx(code, WIN_VFD_TCP_LISTENING)?;
    mov_r32_imm32(code, RAX, 0);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    done_p.push(code.len() - 4);

    let err_pos = code.len();
    patch_rel32(code, err_p, err_pos)?;
    sink.call_iat_raw(code, WinImportKind::WsaGetLastError);
    sink.call_helper(code, WinHelperStubKind::ErrToNegErrno);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    done_p.push(code.len() - 4);

    for (patches, err) in [(&ebadf_p, -9), (&enotsock_p, -88), (&eopnotsupp_p, -95)] {
        if !patches.is_empty() {
            let pos = code.len();
            for &p in patches {
                patch_rel32(code, p, pos)?;
            }
            mov_r64_sext32(code, RAX, err);
            code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
            done_p.push(code.len() - 4);
        }
    }
    let done_pos = code.len();
    for p in done_p {
        patch_rel32(code, p, done_pos)?;
    }
    emit_stub_epilogue(code, frame);
    Ok(())
}

/// `SysAccept(rdi=vfd, rsi=addr_ptr_or_0, rdx=addr_len, rcx=flags) -> rax (new_vfd or -errno)`.
fn emit_stub_sys_accept(
    code: &mut Vec<u8>,
    sink: &mut WinStubPatchSink<'_>,
) -> Result<(), AotError> {
    // Frame 144B: [48..80) peer_addr (32B), [80] peer_len_i32, [84] nonblock_u32, [88] new_vfd, [96] new_slot_ptr, [112..128) WSAPOLLFD, [128..136) saved_lock_ptr
    let frame = 144i32;
    emit_stub_prologue(code, frame);
    mov_rr(code, R12, RDI); // listen_vfd
    mov_rr(code, R13, RSI); // addr_ptr (or 0)
    mov_rr(code, R14, RDX); // addr_len
    mov_rr(code, RBP, RCX); // flags
    let mut ebadf_p = Vec::new();
    let mut enotsock_p = Vec::new();
    let mut eopnotsupp_p = Vec::new();
    let mut einval_p = Vec::new();
    let mut emfile_p = Vec::new();
    let mut done_p = Vec::new();

    #[expect(clippy::cast_sign_loss, reason = "bitmask two's complement")]
    let disallowed = (!ALLOWED_SOCK_FLAGS) as u64;
    mov_r64_imm64(code, RAX, disallowed);
    code.extend_from_slice(&[0x48, 0x85, 0xC5, 0x0F, 0x85, 0, 0, 0, 0]);
    einval_p.push(code.len() - 4);

    code.extend_from_slice(&[0x4D, 0x85, 0xE4, 0x0F, 0x88, 0, 0, 0, 0]);
    ebadf_p.push(code.len() - 4);
    code.extend_from_slice(&[0x49, 0x83, 0xFC, 2, 0x0F, 0x8E, 0, 0, 0, 0]);
    enotsock_p.push(code.len() - 4);
    emit_win_vfd_lookup(code, R12, RBX, &mut ebadf_p);
    mov_rr(code, RSI, RAX); // listen tag_flags
    code.extend_from_slice(&[
        0x83,
        0xE0,
        VFD_KIND_MASK,
        0x83,
        0xF8,
        VFD_KIND_SOCKET,
        0x0F,
        0x85,
        0,
        0,
        0,
        0,
    ]);
    enotsock_p.push(code.len() - 4);
    // Reject UDP (SOCK_DGRAM) socket with -95 (-EOPNOTSUPP) to match Tier 0 / Linux.
    code.extend_from_slice(&[0xF7, 0xC6, VFD_SOCK_DGRAM, 0, 0, 0, 0x0F, 0x85, 0, 0, 0, 0]);
    eopnotsupp_p.push(code.len() - 4);
    // Reject non-listening socket with -22 (-EINVAL)
    code.extend_from_slice(&[0xF7, 0xC6]);
    code.extend_from_slice(&WIN_VFD_TCP_LISTENING.to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x84, 0, 0, 0, 0]);
    einval_p.push(code.len() - 4);

    // Reserve VFD slot for accepted client.
    emit_win_vfd_alloc(code, &mut emfile_p)?;
    store_rsp_q(code, 88, R8);
    store_rsp_q(code, 96, R9);

    // Zero [rsp+48..80) before accept so IPv4 peers zero-pad trailing bytes [16..28), then call accept(listen_sock, &[rsp+48], &[rsp+80]=28).
    let accept_retry = code.len();
    mov_r32_imm32(code, RAX, 0);
    store_rsp_q(code, 48, RAX);
    store_rsp_q(code, 56, RAX);
    store_rsp_q(code, 64, RAX);
    store_rsp_q(code, 72, RAX);
    code.extend_from_slice(&[0xC7, 0x44, 0x24, 80, 28, 0, 0, 0]);
    code.extend_from_slice(&[0x48, 0x8B, 0x0B]);
    lea_rsp(code, RDX, 48);
    lea_rsp(code, R8, 80);
    sink.call_iat_raw(code, WinImportKind::Accept);
    code.extend_from_slice(&[0x48, 0x83, 0xF8, 0xFF, 0x0F, 0x84, 0, 0, 0, 0]);
    let acc_err = code.len() - 4;
    mov_rr(code, R12, RAX); // r12 = accepted SOCKET

    // Explicitly set non-blocking state on accepted socket (do NOT inherit listener's FIONBIO!).
    code.extend_from_slice(&[0x31, 0xC0, 0xF7, 0xC5]);
    code.extend_from_slice(&(SYS_SOCK_NONBLOCK as u32).to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x95, 0xC0]);
    store_rsp_d(code, 84, RAX);
    mov_rr(code, RCX, R12);
    mov_r32_imm32(code, RDX, WIN_FIONBIO);
    lea_rsp(code, R8, 84);
    sink.call_iat_raw(code, WinImportKind::Ioctlsocket);

    // Copy 28B peer sockaddr (zero-padded for IPv4, clamped to addr_len `r14`) to r13 if r13 != 0 (translating AF 23 -> 10).
    code.extend_from_slice(&[0x4D, 0x85, 0xED, 0x0F, 0x84, 0, 0, 0, 0]);
    let skip_addr_copy = code.len() - 4;
    code.extend_from_slice(&[0x66, 0x83, 0x7C, 0x24, 48, WIN_AF_INET6 as u8, 0x75, 0x07]);
    code.extend_from_slice(&[0x66, 0xC7, 0x44, 0x24, 48, SYS_AF_INET6 as u8, 0x00]); // 7B exact!
    mov_r32_imm32(code, RCX, 28);
    code.extend_from_slice(&[0x4C, 0x39, 0xF1, 0x49, 0x0F, 0x47, 0xCE]); // if rcx > r14 { rcx = r14 }
    lea_rsp(code, RSI, 48);
    mov_rr(code, RDI, R13);
    code.extend_from_slice(&[0xFC, 0xF3, 0xA4]); // cld; rep movsb
    let skip_addr_pos = code.len();
    patch_rel32(code, skip_addr_copy, skip_addr_pos)?;

    // Publish new VFD slot.
    load_rsp_q(code, R9, 96);
    code.extend_from_slice(&[0x4D, 0x89, 0x21]); // [r9] = accepted SOCKET
    mov_r32_imm32(
        code,
        RAX,
        u32::from(VFD_KIND_SOCKET | VFD_CAN_READ | VFD_CAN_WRITE) | WIN_VFD_TCP_CONNECTED,
    );
    // Preserve IPV6 bit from listener [rbx+8]
    code.extend_from_slice(&[
        0xF7,
        0x43,
        8,
        VFD_SOCK_IPV6,
        0,
        0,
        0,
        0x74,
        0x03,
        0x83,
        0xC8,
        VFD_SOCK_IPV6,
    ]);
    code.extend_from_slice(&[0xF7, 0xC5]);
    code.extend_from_slice(&(SYS_SOCK_NONBLOCK as u32).to_le_bytes());
    code.extend_from_slice(&[0x74, 0x05, 0x0D]);
    code.extend_from_slice(&WIN_VFD_NONBLOCK.to_le_bytes());
    code.extend_from_slice(&[0x0F, 0xAE, 0xF0, 0x41, 0x89, 0x41, 0x08]);
    load_rsp_q(code, RAX, 88);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    done_p.push(code.len() - 4);

    let acc_err_pos = code.len();
    patch_rel32(code, acc_err, acc_err_pos)?;
    sink.call_iat_raw(code, WinImportKind::WsaGetLastError);
    let mut acc_wb_ebadf_p = Vec::new();
    emit_win_blocking_wouldblock_wait(
        code,
        sink,
        RSI,
        112,
        WIN_POLLRDNORM,
        &mut acc_wb_ebadf_p,
        |code| {
            code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
            let back = code.len() - 4;
            patch_rel32(code, back, accept_retry)
        },
    )?;
    load_rsp_q(code, R9, 96);
    code.extend_from_slice(&[0x41, 0xC7, 0x41, 0x08, 0, 0, 0, 0]);
    sink.call_helper(code, WinHelperStubKind::ErrToNegErrno);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    done_p.push(code.len() - 4);

    let acc_wb_ebadf_pos = code.len();
    for p in acc_wb_ebadf_p {
        patch_rel32(code, p, acc_wb_ebadf_pos)?;
    }
    load_rsp_q(code, R9, 96);
    code.extend_from_slice(&[0x41, 0xC7, 0x41, 0x08, 0, 0, 0, 0]);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    ebadf_p.push(code.len() - 4);

    for (patches, err) in [
        (&ebadf_p, -9),
        (&enotsock_p, -88),
        (&eopnotsupp_p, -95),
        (&einval_p, -22),
        (&emfile_p, -24),
    ] {
        if !patches.is_empty() {
            let pos = code.len();
            for &p in patches {
                patch_rel32(code, p, pos)?;
            }
            mov_r64_sext32(code, RAX, err);
            code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
            done_p.push(code.len() - 4);
        }
    }
    let done_pos = code.len();
    for p in done_p {
        patch_rel32(code, p, done_pos)?;
    }
    emit_stub_epilogue(code, frame);
    Ok(())
}

/// `SysGetsockname(rdi=vfd, rsi=addr_ptr, rdx=addr_len) -> rax (out_len or -errno)`.
fn emit_stub_sys_getsockname(
    code: &mut Vec<u8>,
    sink: &mut WinStubPatchSink<'_>,
) -> Result<(), AotError> {
    let frame = 96i32; // [48..80) addr, [80] namelen
    emit_stub_prologue(code, frame);
    mov_rr(code, R12, RDI);
    mov_rr(code, R13, RSI);
    mov_rr(code, R14, RDX);
    let mut ebadf_p = Vec::new();
    let mut enotsock_p = Vec::new();
    let mut einval_p = Vec::new();
    let mut done_p = Vec::new();

    code.extend_from_slice(&[0x4D, 0x85, 0xE4, 0x0F, 0x88, 0, 0, 0, 0]);
    ebadf_p.push(code.len() - 4);
    code.extend_from_slice(&[0x49, 0x83, 0xFC, 2, 0x0F, 0x8E, 0, 0, 0, 0]);
    enotsock_p.push(code.len() - 4);
    emit_win_vfd_lookup(code, R12, RBX, &mut ebadf_p);
    mov_rr(code, RBP, RAX); // tag_flags
    code.extend_from_slice(&[
        0x83,
        0xE0,
        VFD_KIND_MASK,
        0x83,
        0xF8,
        VFD_KIND_SOCKET,
        0x0F,
        0x85,
        0,
        0,
        0,
        0,
    ]);
    enotsock_p.push(code.len() - 4);

    // Enforce addr_len >= expected_len (16 for IPv4, 28 for IPv6), else -22 (-EINVAL) matching Tier 0.
    mov_r32_imm32(code, RCX, 16);
    code.extend_from_slice(&[0xF7, 0xC5, VFD_SOCK_IPV6, 0, 0, 0, 0x74, 0x05]);
    mov_r32_imm32(code, RCX, 28);
    code.extend_from_slice(&[0x49, 0x39, 0xCE, 0x0F, 0x82, 0, 0, 0, 0]); // cmp r14, rcx; jb einval
    einval_p.push(code.len() - 4);

    code.extend_from_slice(&[0xC7, 0x44, 0x24, 80, 28, 0, 0, 0]);
    code.extend_from_slice(&[0x48, 0x8B, 0x0B]);
    lea_rsp(code, RDX, 48);
    lea_rsp(code, R8, 80);
    sink.call_iat_raw(code, WinImportKind::Getsockname);
    code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x85, 0, 0, 0, 0]);
    let err_p = code.len() - 4;

    code.extend_from_slice(&[0x66, 0x83, 0x7C, 0x24, 48, WIN_AF_INET6 as u8, 0x75, 0x07]);
    code.extend_from_slice(&[0x66, 0xC7, 0x44, 0x24, 48, SYS_AF_INET6 as u8, 0x00]);
    code.extend_from_slice(&[0x8B, 0x44, 0x24, 80]); // eax = out_len
    mov_rr(code, RCX, RAX);
    code.extend_from_slice(&[0x4C, 0x39, 0xF1, 0x49, 0x0F, 0x47, 0xCE]); // min(out_len, addr_len)
    lea_rsp(code, RSI, 48);
    mov_rr(code, RDI, R13);
    code.extend_from_slice(&[0xFC, 0xF3, 0xA4]);
    code.extend_from_slice(&[0x8B, 0x44, 0x24, 80, 0xE9, 0, 0, 0, 0]);
    done_p.push(code.len() - 4);

    let err_pos = code.len();
    patch_rel32(code, err_p, err_pos)?;
    sink.call_iat_raw(code, WinImportKind::WsaGetLastError);
    sink.call_helper(code, WinHelperStubKind::ErrToNegErrno);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    done_p.push(code.len() - 4);

    for (patches, err) in [(&ebadf_p, -9), (&enotsock_p, -88), (&einval_p, -22)] {
        if !patches.is_empty() {
            let pos = code.len();
            for &p in patches {
                patch_rel32(code, p, pos)?;
            }
            mov_r64_sext32(code, RAX, err);
            code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
            done_p.push(code.len() - 4);
        }
    }
    let done_pos = code.len();
    for p in done_p {
        patch_rel32(code, p, done_pos)?;
    }
    emit_stub_epilogue(code, frame);
    Ok(())
}

/// `SysSendTo(rdi=vfd, rsi=buf, rdx=len, rcx=addr_ptr, r8=addr_len) -> rax`.
fn emit_stub_sys_sendto(
    code: &mut Vec<u8>,
    sink: &mut WinStubPatchSink<'_>,
) -> Result<(), AotError> {
    let frame = 144i32; // [0..48) shadow+args4..5, [48..80) sockaddr, [80] addr_ptr, [88] addr_len, [96] tolen_or_0, [112..128) WSAPOLLFD, [128..136) saved_lock_ptr
    emit_stub_prologue(code, frame);
    mov_rr(code, R12, RDI); // vfd
    mov_rr(code, R13, RSI); // buf
    mov_rr(code, R14, RDX); // len
    store_rsp_q(code, 80, RCX); // addr_ptr
    store_rsp_q(code, 88, R8); // addr_len
    let mut ebadf_p = Vec::new();
    let mut enotsock_p = Vec::new();
    let mut einval_p = Vec::new();
    let mut edestaddrreq_p = Vec::new();
    let mut enotconn_p = Vec::new();
    let mut done_p = Vec::new();

    code.extend_from_slice(&[0x4D, 0x85, 0xE4, 0x0F, 0x88, 0, 0, 0, 0]);
    ebadf_p.push(code.len() - 4);
    code.extend_from_slice(&[0x49, 0x83, 0xFC, 2, 0x0F, 0x8E, 0, 0, 0, 0]);
    enotsock_p.push(code.len() - 4);
    emit_win_vfd_lookup(code, R12, RBX, &mut ebadf_p);
    mov_rr(code, RBP, RAX);
    code.extend_from_slice(&[
        0x83,
        0xE0,
        VFD_KIND_MASK,
        0x83,
        0xF8,
        VFD_KIND_SOCKET,
        0x0F,
        0x85,
        0,
        0,
        0,
        0,
    ]);
    enotsock_p.push(code.len() - 4);

    // Branch on addr_ptr == 0 (`CALL_ARG_SENTINEL`): call `send()` on connected sockets,
    // else `-89 (-EDESTADDRREQ)` for unconnected UDP or `-107 (-ENOTCONN)` for unconnected TCP.
    load_rsp_q(code, RSI, 80);
    load_rsp_q(code, RDX, 88);
    code.extend_from_slice(&[0x48, 0x85, 0xF6, 0x0F, 0x84, 0, 0, 0, 0]); // test rsi, rsi; jz no_addr
    let no_addr_p = code.len() - 4;

    emit_win_copy_translate_sockaddr(code, 48, &mut einval_p)?;
    // Unconnected TCP with explicit destination address -> -107 (-ENOTCONN), matching Tier 0.
    code.extend_from_slice(&[0xF7, 0xC5]);
    code.extend_from_slice(&(u32::from(VFD_SOCK_DGRAM) | WIN_VFD_TCP_ACTIVE).to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x84, 0, 0, 0, 0]);
    enotconn_p.push(code.len() - 4);

    // sendto(sock, buf, clamped_len, 0, &[rsp+48], tolen); retry on WSAEWOULDBLOCK for blocking VFDs
    store_rsp_q(code, 96, R8); // save tolen (16 or 28; non-zero selects sendto_retry)
    let sendto_retry = code.len();
    load_rsp_q(code, RAX, 96);
    store_rsp_q(code, 40, RAX); // arg5 = tolen
    lea_rsp(code, RAX, 48);
    store_rsp_q(code, 32, RAX); // arg4 = to
    code.extend_from_slice(&[0x48, 0x8B, 0x0B]); // rcx = sock
    mov_rr(code, RDX, R13); // buf
    mov_rr(code, R8, R14); // len
    code.extend_from_slice(&[
        0x49, 0x81, 0xF8, 0x00, 0x00, 0xFF, 0x7F, 0x76, 0x06, 0x41, 0xB8, 0x00, 0x00, 0xFF, 0x7F,
    ]);
    mov_r32_imm32(code, R9, 0); // flags = 0
    sink.call_iat_raw(code, WinImportKind::Sendto);
    code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x88, 0, 0, 0, 0]);
    let err_p1 = code.len() - 4;
    code.extend_from_slice(&[0x48, 0x63, 0xC0, 0xE9, 0, 0, 0, 0]);
    done_p.push(code.len() - 4);

    // no_addr path (`addr_ptr == 0`)
    let no_addr_pos = code.len();
    patch_rel32(code, no_addr_p, no_addr_pos)?;
    code.extend_from_slice(&[0xF7, 0xC5]);
    code.extend_from_slice(&WIN_VFD_TCP_ACTIVE.to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x85, 0, 0, 0, 0]); // connected -> do_send
    let do_send_p = code.len() - 4;
    code.extend_from_slice(&[0xF7, 0xC5, VFD_SOCK_DGRAM, 0, 0, 0, 0x0F, 0x85, 0, 0, 0, 0]);
    edestaddrreq_p.push(code.len() - 4);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    enotconn_p.push(code.len() - 4);

    let do_send_pos = code.len();
    patch_rel32(code, do_send_p, do_send_pos)?;
    mov_r32_imm32(code, RAX, 0);
    store_rsp_q(code, 96, RAX); // 0 selects send_retry
    let send_retry = code.len();
    code.extend_from_slice(&[0x48, 0x8B, 0x0B]); // rcx = sock
    mov_rr(code, RDX, R13); // buf
    mov_rr(code, R8, R14); // len
    code.extend_from_slice(&[
        0x49, 0x81, 0xF8, 0x00, 0x00, 0xFF, 0x7F, 0x76, 0x06, 0x41, 0xB8, 0x00, 0x00, 0xFF, 0x7F,
    ]);
    mov_r32_imm32(code, R9, 0); // flags = 0
    sink.call_iat_raw(code, WinImportKind::Send);
    code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x88, 0, 0, 0, 0]);
    let err_p2 = code.len() - 4;
    code.extend_from_slice(&[0x48, 0x63, 0xC0, 0xE9, 0, 0, 0, 0]);
    done_p.push(code.len() - 4);

    let err_pos = code.len();
    patch_rel32(code, err_p1, err_pos)?;
    patch_rel32(code, err_p2, err_pos)?;
    sink.call_iat_raw(code, WinImportKind::WsaGetLastError);
    emit_win_blocking_wouldblock_wait(
        code,
        sink,
        RBP,
        112,
        WIN_POLLWRNORM,
        &mut ebadf_p,
        |code| {
            load_rsp_q(code, RAX, 96);
            code.extend_from_slice(&[0x48, 0x85, 0xC0, 0x0F, 0x85, 0, 0, 0, 0]);
            let back_sendto = code.len() - 4;
            patch_rel32(code, back_sendto, sendto_retry)?;
            code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
            let back_send = code.len() - 4;
            patch_rel32(code, back_send, send_retry)
        },
    )?;
    sink.call_helper(code, WinHelperStubKind::ErrToNegErrno);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    done_p.push(code.len() - 4);

    for (patches, err) in [
        (&ebadf_p, -9),
        (&enotsock_p, -88),
        (&einval_p, -22),
        (&edestaddrreq_p, -89),
        (&enotconn_p, -107),
    ] {
        if !patches.is_empty() {
            let pos = code.len();
            for &p in patches {
                patch_rel32(code, p, pos)?;
            }
            mov_r64_sext32(code, RAX, err);
            code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
            done_p.push(code.len() - 4);
        }
    }
    let done_pos = code.len();
    for p in done_p {
        patch_rel32(code, p, done_pos)?;
    }
    emit_stub_epilogue(code, frame);
    Ok(())
}

/// `SysRecvFrom(rdi=vfd, rsi=buf, rdx=len, rcx=addr_ptr_or_0, r8=addr_len) -> rax`.
fn emit_stub_sys_recvfrom(
    code: &mut Vec<u8>,
    sink: &mut WinStubPatchSink<'_>,
) -> Result<(), AotError> {
    let frame = 144i32; // [48..80) from_addr, [80] from_len, [88] addr_ptr, [96] addr_len, [112..128) WSAPOLLFD, [128..136) saved_lock_ptr
    emit_stub_prologue(code, frame);
    mov_rr(code, R12, RDI);
    mov_rr(code, R13, RSI);
    mov_rr(code, R14, RDX);
    store_rsp_q(code, 88, RCX);
    store_rsp_q(code, 96, R8);
    let mut ebadf_p = Vec::new();
    let mut enotsock_p = Vec::new();
    let mut einval_p = Vec::new();
    let mut enotconn_p = Vec::new();
    let mut done_p = Vec::new();

    code.extend_from_slice(&[0x4D, 0x85, 0xE4, 0x0F, 0x88, 0, 0, 0, 0]);
    ebadf_p.push(code.len() - 4);
    code.extend_from_slice(&[0x49, 0x83, 0xFC, 2, 0x0F, 0x8E, 0, 0, 0, 0]);
    enotsock_p.push(code.len() - 4);
    emit_win_vfd_lookup(code, R12, RBX, &mut ebadf_p);
    mov_rr(code, RBP, RAX); // tag_flags
    code.extend_from_slice(&[
        0x83,
        0xE0,
        VFD_KIND_MASK,
        0x83,
        0xF8,
        VFD_KIND_SOCKET,
        0x0F,
        0x85,
        0,
        0,
        0,
        0,
    ]);
    enotsock_p.push(code.len() - 4);

    // If addr_ptr != 0, enforce addr_len >= expected_len (16 for IPv4, 28 for IPv6) -> else -22 (-EINVAL).
    load_rsp_q(code, RAX, 88);
    code.extend_from_slice(&[0x48, 0x85, 0xC0, 0x0F, 0x84, 0, 0, 0, 0]);
    let skip_addr_len_chk = code.len() - 4;
    mov_r32_imm32(code, RCX, 16);
    code.extend_from_slice(&[0xF7, 0xC5, VFD_SOCK_IPV6, 0, 0, 0, 0x74, 0x05]);
    mov_r32_imm32(code, RCX, 28);
    load_rsp_q(code, RAX, 96);
    code.extend_from_slice(&[0x48, 0x39, 0xC8, 0x0F, 0x82, 0, 0, 0, 0]); // cmp rax, rcx; jb einval
    einval_p.push(code.len() - 4);
    let skip_addr_len_pos = code.len();
    patch_rel32(code, skip_addr_len_chk, skip_addr_len_pos)?;

    // Reject unconnected TCP sockets with -107 (-ENOTCONN) matching Tier 0.
    code.extend_from_slice(&[0xF7, 0xC5]);
    code.extend_from_slice(&(u32::from(VFD_SOCK_DGRAM) | WIN_VFD_TCP_ACTIVE).to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x84, 0, 0, 0, 0]);
    enotconn_p.push(code.len() - 4);

    let recvfrom_retry = code.len();
    mov_r32_imm32(code, RAX, 0);
    store_rsp_q(code, 48, RAX);
    store_rsp_q(code, 56, RAX);
    store_rsp_q(code, 64, RAX);
    store_rsp_q(code, 72, RAX);
    code.extend_from_slice(&[0xC7, 0x44, 0x24, 80, 28, 0, 0, 0]);
    lea_rsp(code, RAX, 48);
    store_rsp_q(code, 32, RAX);
    lea_rsp(code, RAX, 80);
    store_rsp_q(code, 40, RAX);
    code.extend_from_slice(&[0x48, 0x8B, 0x0B]);
    mov_rr(code, RDX, R13);
    mov_rr(code, R8, R14);
    code.extend_from_slice(&[
        0x49, 0x81, 0xF8, 0x00, 0x00, 0xFF, 0x7F, 0x76, 0x06, 0x41, 0xB8, 0x00, 0x00, 0xFF, 0x7F,
    ]);
    mov_r32_imm32(code, R9, 0);
    sink.call_iat_raw(code, WinImportKind::Recvfrom);
    code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x88, 0, 0, 0, 0]);
    let err_p = code.len() - 4;
    code.extend_from_slice(&[0x48, 0x63, 0xE8]); // rbp = recvd_bytes

    load_rsp_q(code, RDI, 88);
    code.extend_from_slice(&[0x48, 0x85, 0xFF, 0x0F, 0x84, 0, 0, 0, 0]);
    let skip_copy = code.len() - 4;
    code.extend_from_slice(&[0x66, 0x83, 0x7C, 0x24, 48, WIN_AF_INET6 as u8, 0x75, 0x07]);
    code.extend_from_slice(&[0x66, 0xC7, 0x44, 0x24, 48, SYS_AF_INET6 as u8, 0x00]);
    code.extend_from_slice(&[0x8B, 0x4C, 0x24, 80]);
    load_rsp_q(code, RAX, 96);
    code.extend_from_slice(&[0x48, 0x39, 0xC1, 0x48, 0x0F, 0x47, 0xC8]);
    lea_rsp(code, RSI, 48);
    code.extend_from_slice(&[0xFC, 0xF3, 0xA4]);
    let skip_copy_pos = code.len();
    patch_rel32(code, skip_copy, skip_copy_pos)?;
    mov_rr(code, RAX, RBP);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    done_p.push(code.len() - 4);

    let err_pos = code.len();
    patch_rel32(code, err_p, err_pos)?;
    sink.call_iat_raw(code, WinImportKind::WsaGetLastError);
    emit_win_blocking_wouldblock_wait(
        code,
        sink,
        RBP,
        112,
        WIN_POLLRDNORM,
        &mut ebadf_p,
        |code| {
            code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
            let back = code.len() - 4;
            patch_rel32(code, back, recvfrom_retry)
        },
    )?;
    // Unbound nonblocking UDP recvfrom returns WSAEINVAL (10022); map to -11 (-EAGAIN) when BOTH DGRAM and NONBLOCK are set!
    code.extend_from_slice(&[0x3D]);
    code.extend_from_slice(&10022u32.to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x85, 0, 0, 0, 0]);
    let rf_map_err1 = code.len() - 4;
    let rf_dgram_nb_mask = u32::from(VFD_SOCK_DGRAM) | WIN_VFD_NONBLOCK;
    code.extend_from_slice(&[0x89, 0xE9]); // mov ecx, ebp
    code.extend_from_slice(&[0x81, 0xE1]); // and ecx, rf_dgram_nb_mask
    code.extend_from_slice(&rf_dgram_nb_mask.to_le_bytes());
    code.extend_from_slice(&[0x81, 0xF9]); // cmp ecx, rf_dgram_nb_mask
    code.extend_from_slice(&rf_dgram_nb_mask.to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x85, 0, 0, 0, 0]);
    let rf_map_err2 = code.len() - 4;
    mov_r64_sext32(code, RAX, -11);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    done_p.push(code.len() - 4);
    let rf_map_err_pos = code.len();
    patch_rel32(code, rf_map_err1, rf_map_err_pos)?;
    patch_rel32(code, rf_map_err2, rf_map_err_pos)?;
    sink.call_helper(code, WinHelperStubKind::ErrToNegErrno);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    done_p.push(code.len() - 4);

    for (patches, err) in [
        (&ebadf_p, -9),
        (&enotsock_p, -88),
        (&einval_p, -22),
        (&enotconn_p, -107),
    ] {
        if !patches.is_empty() {
            let pos = code.len();
            for &p in patches {
                patch_rel32(code, p, pos)?;
            }
            mov_r64_sext32(code, RAX, err);
            code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
            done_p.push(code.len() - 4);
        }
    }
    let done_pos = code.len();
    for p in done_p {
        patch_rel32(code, p, done_pos)?;
    }
    emit_stub_epilogue(code, frame);
    Ok(())
}

/// `SysEpollCreate(rdi = flags) -> rax (epfd or -errno)`.
fn emit_stub_sys_epoll_create(
    code: &mut Vec<u8>,
    sink: &mut WinStubPatchSink<'_>,
) -> Result<(), AotError> {
    let frame = 48i32;
    emit_stub_prologue(code, frame);
    let mut einval_p = Vec::new();
    let mut emfile_p = Vec::new();
    let mut enomem_p = Vec::new();
    let mut done_p = Vec::new();

    #[expect(clippy::cast_sign_loss, reason = "bitmask two's complement")]
    let disallowed = (!ALLOWED_EPOLL_CREATE_FLAGS) as u64;
    mov_r64_imm64(code, RAX, disallowed);
    code.extend_from_slice(&[0x48, 0x85, 0xC7, 0x0F, 0x85, 0, 0, 0, 0]);
    einval_p.push(code.len() - 4);

    sink.call_helper(code, WinHelperStubKind::EnsureWsa);
    emit_win_vfd_alloc(code, &mut emfile_p)?;
    mov_rr(code, R12, R8);
    mov_rr(code, R13, R9);

    mov_r32_imm32(code, RCX, 0);
    mov_r32_imm32(code, RDX, WIN_EPOLL_TABLE_BYTES);
    mov_r32_imm32(code, R8, WIN_MEM_COMMIT_RESERVE);
    mov_r32_imm32(code, R9, WIN_PAGE_READWRITE);
    sink.call_iat_raw(code, WinImportKind::VirtualAlloc);
    code.extend_from_slice(&[0x48, 0x85, 0xC0, 0x0F, 0x84, 0, 0, 0, 0]);
    let oom_p = code.len() - 4;

    code.extend_from_slice(&[0x49, 0x89, 0x45, 0x00]); // [r13+0] = table_ptr
    code.extend_from_slice(&[0x0F, 0xAE, 0xF0]);
    code.extend_from_slice(&[0x41, 0xC7, 0x45, 0x08, VFD_KIND_EPOLL, 0, 0, 0]);
    mov_rr(code, RAX, R12);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    done_p.push(code.len() - 4);

    let oom_pos = code.len();
    patch_rel32(code, oom_p, oom_pos)?;
    code.extend_from_slice(&[0x41, 0xC7, 0x45, 0x08, 0, 0, 0, 0]);
    enomem_p.push(0); // fall through
    mov_r64_sext32(code, RAX, -12);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    done_p.push(code.len() - 4);

    for (patches, err) in [(&einval_p, -22), (&emfile_p, -24)] {
        if !patches.is_empty() {
            let pos = code.len();
            for &p in patches {
                patch_rel32(code, p, pos)?;
            }
            mov_r64_sext32(code, RAX, err);
            code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
            done_p.push(code.len() - 4);
        }
    }
    let done_pos = code.len();
    for p in done_p {
        patch_rel32(code, p, done_pos)?;
    }
    emit_stub_epilogue(code, frame);
    Ok(())
}

/// `SysEpollCtl(rdi=epfd, rsi=op, rdx=target_fd, rcx=events, r8=token) -> rax`.
#[expect(
    clippy::too_many_lines,
    reason = "enforces exact Linux epoll_ctl error codes (EBADF/EINVAL/EPERM/EEXIST/ENOENT/ENOMEM) on per-epfd registration table"
)]
fn emit_stub_sys_epoll_ctl(
    code: &mut Vec<u8>,
    _sink: &mut WinStubPatchSink<'_>,
) -> Result<(), AotError> {
    let frame = 48i32; // [32] token
    emit_stub_prologue(code, frame);
    mov_rr(code, R12, RDI); // epfd
    mov_rr(code, R13, RSI); // op
    mov_rr(code, R14, RDX); // target_fd
    mov_rr(code, RBP, RCX); // events
    store_rsp_q(code, 32, R8); // token

    let mut ebadf_p = Vec::new();
    let mut einval_p = Vec::new();
    let mut eexist_p = Vec::new();
    let mut enoent_p = Vec::new();
    let mut enomem_p = Vec::new();
    let mut done_p = Vec::new();

    // Validate epfd
    code.extend_from_slice(&[0x4D, 0x85, 0xE4, 0x0F, 0x88, 0, 0, 0, 0]);
    ebadf_p.push(code.len() - 4);
    code.extend_from_slice(&[0x49, 0x83, 0xFC, 2, 0x0F, 0x8E, 0, 0, 0, 0]);
    einval_p.push(code.len() - 4);
    emit_win_vfd_lookup(code, R12, RBX, &mut ebadf_p);
    code.extend_from_slice(&[
        0x83,
        0xE0,
        VFD_KIND_MASK,
        0x83,
        0xF8,
        VFD_KIND_EPOLL,
        0x0F,
        0x85,
        0,
        0,
        0,
        0,
    ]);
    einval_p.push(code.len() - 4);

    // target_fd == epfd -> -EINVAL
    code.extend_from_slice(&[0x4D, 0x39, 0xE6, 0x0F, 0x84, 0, 0, 0, 0]);
    einval_p.push(code.len() - 4);

    // Validate target_fd: <0 -> -EBADF, <=2 -> -EINVAL, lookup -> must be SOCKET or EVENTFD (else -EINVAL).
    code.extend_from_slice(&[0x4D, 0x85, 0xF6, 0x0F, 0x88, 0, 0, 0, 0]);
    ebadf_p.push(code.len() - 4);
    code.extend_from_slice(&[0x49, 0x83, 0xFE, 2, 0x0F, 0x8E, 0, 0, 0, 0]);
    einval_p.push(code.len() - 4);
    emit_win_vfd_lookup(code, R14, RSI, &mut ebadf_p);
    code.extend_from_slice(&[0x83, 0xE0, VFD_KIND_MASK]);
    code.extend_from_slice(&[0x83, 0xF8, VFD_KIND_SOCKET, 0x74, 0x09]); // je +9
    code.extend_from_slice(&[0x83, 0xF8, VFD_KIND_EVENTFD, 0x0F, 0x85, 0, 0, 0, 0]);
    einval_p.push(code.len() - 4);

    // Validate op in {1, 2, 3}; for ADD/MOD validate events & !ALLOWED_EPOLL_EVENTS == 0.
    code.extend_from_slice(&[
        0x49,
        0x83,
        0xFD,
        SYS_EPOLL_CTL_ADD as u8,
        0x0F,
        0x8C,
        0,
        0,
        0,
        0,
    ]);
    einval_p.push(code.len() - 4);
    code.extend_from_slice(&[
        0x49,
        0x83,
        0xFD,
        SYS_EPOLL_CTL_MOD as u8,
        0x0F,
        0x8F,
        0,
        0,
        0,
        0,
    ]);
    einval_p.push(code.len() - 4);
    code.extend_from_slice(&[
        0x49,
        0x83,
        0xFD,
        SYS_EPOLL_CTL_DEL as u8,
        0x0F,
        0x84,
        0,
        0,
        0,
        0,
    ]);
    let skip_ev_chk = code.len() - 4;
    #[expect(clippy::cast_sign_loss, reason = "bitmask two's complement")]
    let dis_ev = (!ALLOWED_EPOLL_EVENTS) as u64;
    mov_r64_imm64(code, RAX, dis_ev);
    code.extend_from_slice(&[0x48, 0x85, 0xC5, 0x0F, 0x85, 0, 0, 0, 0]);
    einval_p.push(code.len() - 4);
    let skip_ev_pos = code.len();
    patch_rel32(code, skip_ev_chk, skip_ev_pos)?;

    // Acquire VFD epoll-lifecycle spinlock `[vfd_base + 0]` before dereferencing `epfd` table
    // pointer so concurrent `SysClose(epfd)` cannot `VirtualFree` the table under us.
    emit_lock_vfd_epoll_rcx(code)?;
    code.extend_from_slice(&[0x8B, 0x43, 8]); // eax = [rbx + 8]
    code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x8E, 0, 0, 0, 0]);
    let ulk_vfd_ebadf_1 = code.len() - 4;
    code.extend_from_slice(&[
        0x83,
        0xE0,
        VFD_KIND_MASK,
        0x83,
        0xF8,
        VFD_KIND_EPOLL,
        0x0F,
        0x85,
        0,
        0,
        0,
        0,
    ]);
    let ulk_vfd_ebadf_2 = code.len() - 4;
    // Acquire epoll table spinlock at [table + 0] (rbx = table_ptr).
    code.extend_from_slice(&[0x48, 0x8B, 0x1B]); // rbx = table_ptr
    code.extend_from_slice(&[0x48, 0x85, 0xDB, 0x0F, 0x84, 0, 0, 0, 0]);
    let ulk_vfd_ebadf_3 = code.len() - 4;
    // Re-validate `target_fd` (`r14`) under `[vfd_base + 0]` so concurrent `SysClose(target_fd)`
    // (which claims `VFD_TAG_CLAIMING` before acquiring `[vfd_base + 0]`) cannot race with ADD/MOD/DEL
    // and leave a closed or non-pollable VFD registered in `epfd`.
    load_r15_q(code, RAX, SC_VFD_BASE_OFF);
    mov_rr(code, RDX, R14);
    code.extend_from_slice(&[0x48, 0xC1, 0xE2, 0x05]); // rdx = r14 * 32
    code.extend_from_slice(&[0x8B, 0x44, 0x10, 0x08]); // eax = [vfd_base + r14*32 + 8] (tag_flags)
    code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x8E, 0, 0, 0, 0]); // <= 0 -> unlock & -EBADF
    let ulk_vfd_ebadf_4 = code.len() - 4;
    code.extend_from_slice(&[0x83, 0xE0, VFD_KIND_MASK]);
    code.extend_from_slice(&[0x83, 0xF8, VFD_KIND_SOCKET, 0x74, 0x09]); // je +9 (3 + 6 = 9B)
    code.extend_from_slice(&[0x83, 0xF8, VFD_KIND_EVENTFD, 0x0F, 0x85, 0, 0, 0, 0]); // != EVENTFD -> unlock & -EINVAL
    let ulk_vfd_einval = code.len() - 4;
    let lock_lp = code.len();
    code.extend_from_slice(&[
        0xF0, 0x0F, 0xBA, 0x2B, 0x00, 0x73, 0x07, 0xF3, 0x90, 0xE9, 0, 0, 0, 0,
    ]);
    let lock_back = code.len() - 4;
    patch_rel32(code, lock_back, lock_lp)?;

    // Scan 512 entries at rbx + 16: find matching active entry (`rdi`) and first free entry (`rsi`).
    code.extend_from_slice(&[0x31, 0xFF, 0x31, 0xF6]); // rdi=0 (found), rsi=0 (free)
    code.extend_from_slice(&[0x48, 0x8D, 0x4B, 16]); // rcx = entry ptr
    mov_r32_imm32(code, RDX, WIN_EPOLL_MAX_ENTRIES);
    let scan_lp = code.len();
    code.extend_from_slice(&[0x83, 0x39, 0x00, 0x0F, 0x85, 0, 0, 0, 0]); // active != 0 -> check_match
    let check_match = code.len() - 4;
    code.extend_from_slice(&[0x48, 0x85, 0xF6, 0x75, 0x03, 0x48, 0x89, 0xCE]); // if !rsi { rsi = rcx }
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    let scan_next_1 = code.len() - 4;

    let check_match_pos = code.len();
    patch_rel32(code, check_match, check_match_pos)?;
    code.extend_from_slice(&[0x44, 0x39, 0x71, 0x04, 0x75, 0x03, 0x48, 0x89, 0xCF]); // if [rcx+4]==r14d { rdi = rcx }

    let scan_next_pos = code.len();
    patch_rel32(code, scan_next_1, scan_next_pos)?;
    code.extend_from_slice(&[
        0x48,
        0x83,
        0xC1,
        WIN_EPOLL_ENTRY_BYTES as u8,
        0xFF,
        0xCA,
        0x0F,
        0x85,
        0,
        0,
        0,
        0,
    ]);
    let scan_back = code.len() - 4;
    patch_rel32(code, scan_back, scan_lp)?;

    // Dispatch op:
    // ADD (1)
    code.extend_from_slice(&[
        0x49,
        0x83,
        0xFD,
        SYS_EPOLL_CTL_ADD as u8,
        0x0F,
        0x85,
        0,
        0,
        0,
        0,
    ]);
    let not_add = code.len() - 4;
    code.extend_from_slice(&[0x48, 0x85, 0xFF, 0x0F, 0x85, 0, 0, 0, 0]); // already present -> EEXIST
    let ulk_eexist = code.len() - 4;
    code.extend_from_slice(&[0x48, 0x85, 0xF6, 0x0F, 0x84, 0, 0, 0, 0]); // no free -> ENOMEM
    let ulk_enomem = code.len() - 4;
    code.extend_from_slice(&[0xC7, 0x06, 1, 0, 0, 0]); // active = 1
    code.extend_from_slice(&[0x44, 0x89, 0x76, 4]); // target_vfd = r14d
    code.extend_from_slice(&[0x89, 0x6E, 8]); // events = ebp
    load_rsp_q(code, RAX, 32);
    code.extend_from_slice(&[0x48, 0x89, 0x46, 16]); // token = rax
    code.extend_from_slice(&[0xC7, 0x03, 0, 0, 0, 0]); // unlock table
    emit_unlock_vfd_epoll_rax(code);
    mov_r32_imm32(code, RAX, 0);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    done_p.push(code.len() - 4);

    // DEL (2)
    let not_add_pos = code.len();
    patch_rel32(code, not_add, not_add_pos)?;
    code.extend_from_slice(&[
        0x49,
        0x83,
        0xFD,
        SYS_EPOLL_CTL_DEL as u8,
        0x0F,
        0x85,
        0,
        0,
        0,
        0,
    ]);
    let is_mod = code.len() - 4;
    code.extend_from_slice(&[0x48, 0x85, 0xFF, 0x0F, 0x84, 0, 0, 0, 0]);
    let ulk_enoent_1 = code.len() - 4;
    code.extend_from_slice(&[0xC7, 0x07, 0, 0, 0, 0]); // active = 0
    code.extend_from_slice(&[0xC7, 0x03, 0, 0, 0, 0]); // unlock table
    emit_unlock_vfd_epoll_rax(code);
    mov_r32_imm32(code, RAX, 0);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    done_p.push(code.len() - 4);

    // MOD (3)
    let is_mod_pos = code.len();
    patch_rel32(code, is_mod, is_mod_pos)?;
    code.extend_from_slice(&[0x48, 0x85, 0xFF, 0x0F, 0x84, 0, 0, 0, 0]);
    let ulk_enoent_2 = code.len() - 4;
    code.extend_from_slice(&[0x89, 0x6F, 8]); // events = ebp
    load_rsp_q(code, RAX, 32);
    code.extend_from_slice(&[0x48, 0x89, 0x47, 16]); // token = rax
    code.extend_from_slice(&[0xC7, 0x03, 0, 0, 0, 0]); // unlock table
    emit_unlock_vfd_epoll_rax(code);
    mov_r32_imm32(code, RAX, 0);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    done_p.push(code.len() - 4);

    // Unlock + error exits
    let ulk_vfd_ebadf_pos = code.len();
    for p in [
        ulk_vfd_ebadf_1,
        ulk_vfd_ebadf_2,
        ulk_vfd_ebadf_3,
        ulk_vfd_ebadf_4,
    ] {
        patch_rel32(code, p, ulk_vfd_ebadf_pos)?;
    }
    emit_unlock_vfd_epoll_rax(code);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    ebadf_p.push(code.len() - 4);

    let ulk_vfd_einval_pos = code.len();
    patch_rel32(code, ulk_vfd_einval, ulk_vfd_einval_pos)?;
    emit_unlock_vfd_epoll_rax(code);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    einval_p.push(code.len() - 4);

    let ulk_eexist_pos = code.len();
    patch_rel32(code, ulk_eexist, ulk_eexist_pos)?;
    code.extend_from_slice(&[0xC7, 0x03, 0, 0, 0, 0]);
    emit_unlock_vfd_epoll_rax(code);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    eexist_p.push(code.len() - 4);

    let ulk_enomem_pos = code.len();
    patch_rel32(code, ulk_enomem, ulk_enomem_pos)?;
    code.extend_from_slice(&[0xC7, 0x03, 0, 0, 0, 0]);
    emit_unlock_vfd_epoll_rax(code);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    enomem_p.push(code.len() - 4);

    let ulk_enoent_pos = code.len();
    patch_rel32(code, ulk_enoent_1, ulk_enoent_pos)?;
    patch_rel32(code, ulk_enoent_2, ulk_enoent_pos)?;
    code.extend_from_slice(&[0xC7, 0x03, 0, 0, 0, 0]);
    emit_unlock_vfd_epoll_rax(code);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    enoent_p.push(code.len() - 4);

    for (patches, err) in [
        (&ebadf_p, -9),
        (&einval_p, -22),
        (&eexist_p, -17),
        (&enoent_p, -2),
        (&enomem_p, -12),
    ] {
        if !patches.is_empty() {
            let pos = code.len();
            for &p in patches {
                patch_rel32(code, p, pos)?;
            }
            mov_r64_sext32(code, RAX, err);
            code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
            done_p.push(code.len() - 4);
        }
    }
    let done_pos = code.len();
    for p in done_p {
        patch_rel32(code, p, done_pos)?;
    }
    emit_stub_epilogue(code, frame);
    Ok(())
}

/// `SysEpollWait(rdi=epfd, rsi=out_i64_ptr, rdx=max_events, rcx=timeout_ms) -> rax`.
#[expect(
    clippy::too_many_lines,
    reason = "builds WSAPOLLFD array up to WIN_EPOLL_MAX_ENTRIES, synthesizes EPOLLHUP for unbound/non-listening TCP, handles nfds==0 via Sleep, and avoids busy-spinning on masked-out clean WIN_POLLHUP"
)]
fn emit_stub_sys_epoll_wait(
    code: &mut Vec<u8>,
    sink: &mut WinStubPatchSink<'_>,
) -> Result<(), AotError> {
    // Frame layout (20640B, multiple of 16; emit_stub_prologue emits 4 KiB stack probes):
    //   [0..48)           shadow + scratch
    //   [48]              out_i64_ptr
    //   [56]              max_events (capped to WIN_EPOLL_MAX_ENTRIES = 512)
    //   [64]              orig_timeout_ms (i64, clamped to [-1, i32::MAX])
    //   [72]              nfds (u64)
    //   [80]              emitted (u64)
    //   [88]              deadline_ms (u64, GetTickCount64() + orig_timeout_ms computed once at entry when > 0)
    //   [96]              slice_ms (u64, bounded 0..=5 ms wait slice for current iteration)
    //   [104]             epfd_slot_ptr (saved VFD slot pointer for snap_retry re-probes)
    //   [112]             saved_table_ptr (captured initial epoll table pointer to detect ABA slot reuse)
    //   [120]             expired (u64: 1 if non-blocking or deadline elapsed, 0 otherwise)
    //   [128]             held_count (u64: number of per-socket poll_locks held across current WSAPoll)
    //   [136]             contended_any (u64: 1 if any socket/eventfd poll_lock was busy in this snapshot)
    //   [144]             zero_probe_retries (u64: bounded 0..8 retries when expired && contended_any)
    //   [160..8352)       WSAPOLLFD[512] (512 * 16 = 8192B)
    //   [8352..16544)     meta[512] (512 * 16 = 8192B: [+0] events_mask: u32, [+4] vfd: i32, [+8] token: i64)
    //   [16544..20640)    held_locks[512] (512 * 8 = 4096B: u64 pointers to acquired u32 poll_locks)
    const POLLFDS_OFF: i32 = 160;
    const META_OFF: i32 = 8352;
    const HELD_LOCKS_OFF: i32 = 16544;
    let frame = 20_640i32;
    emit_stub_prologue(code, frame);
    mov_rr(code, R12, RDI); // epfd
    store_rsp_q(code, 48, RSI); // out_i64_ptr
                                // Cap max_events to WIN_EPOLL_MAX_ENTRIES (512).
    code.extend_from_slice(&[0x48, 0x81, 0xFA]); // cmp rdx, 512
    code.extend_from_slice(&WIN_EPOLL_MAX_ENTRIES.to_le_bytes());
    code.extend_from_slice(&[0x7E, 0x05, 0xBA]); // jle +5; mov edx, 512
    code.extend_from_slice(&WIN_EPOLL_MAX_ENTRIES.to_le_bytes());
    store_rsp_q(code, 56, RDX);
    // Clamp timeout_ms to [-1, i32::MAX]
    mov_r64_sext32(code, RAX, -1);
    code.extend_from_slice(&[0x48, 0x83, 0xF9, 0xFF, 0x48, 0x0F, 0x4C, 0xC8]);
    mov_r32_imm32(code, RAX, 0x7FFF_FFFF);
    code.extend_from_slice(&[0x48, 0x39, 0xC1, 0x48, 0x0F, 0x4F, 0xC8]);
    store_rsp_q(code, 64, RCX);

    let mut ebadf_p = Vec::new();
    let mut einval_p = Vec::new();
    let mut done_p = Vec::new();

    code.extend_from_slice(&[0x4D, 0x85, 0xE4, 0x0F, 0x88, 0, 0, 0, 0]);
    ebadf_p.push(code.len() - 4);
    code.extend_from_slice(&[0x49, 0x83, 0xFC, 2, 0x0F, 0x8E, 0, 0, 0, 0]);
    einval_p.push(code.len() - 4);
    emit_win_vfd_lookup(code, R12, RBX, &mut ebadf_p);
    code.extend_from_slice(&[
        0x83,
        0xE0,
        VFD_KIND_MASK,
        0x83,
        0xF8,
        VFD_KIND_EPOLL,
        0x0F,
        0x85,
        0,
        0,
        0,
        0,
    ]);
    einval_p.push(code.len() - 4);

    store_rsp_q(code, 104, RBX); // save epfd_slot_ptr across snap_retry re-probes
    mov_r32_imm32(code, RAX, 0);
    store_rsp_q(code, 112, RAX); // saved_table_ptr = 0 (captured on first locked snapshot)
    store_rsp_q(code, 88, RAX); // deadline_ms = 0
    store_rsp_q(code, 144, RAX); // zero_probe_retries = 0

    // If orig_timeout_ms > 0, compute a single monotonic deadline_ms = GetTickCount64() + orig_timeout_ms
    // once at entry (shared across both nfds == 0 and nfds > 0).
    load_rsp_q(code, RCX, 64); // orig_timeout_ms
    code.extend_from_slice(&[0x48, 0x85, 0xC9, 0x0F, 0x8E, 0, 0, 0, 0]); // test rcx, rcx; jle skip_init_dl
    let skip_init_dl = code.len() - 4;
    sink.call_iat_raw(code, WinImportKind::GetTickCount64);
    load_rsp_q(code, RDX, 64); // orig_timeout_ms (> 0)
    code.extend_from_slice(&[0x48, 0x01, 0xD0]); // add rax, rdx
    store_rsp_q(code, 88, RAX); // deadline_ms
    let skip_init_dl_pos = code.len();
    patch_rel32(code, skip_init_dl, skip_init_dl_pos)?;

    let snap_retry = code.len();
    load_rsp_q(code, RBX, 104); // reload epfd_slot_ptr
                                // Zero nfds, emitted, held_count, and contended_any.
    mov_r32_imm32(code, RAX, 0);
    store_rsp_q(code, 72, RAX);
    store_rsp_q(code, 80, RAX);
    store_rsp_q(code, 128, RAX);
    store_rsp_q(code, 136, RAX);

    // Acquire VFD epoll-lifecycle spinlock `[vfd_base + 0]` during the bounded snapshot phase only
    // (released before blocking in `WSAPoll`/`Sleep`) so `SysClose(epfd)` cannot `VirtualFree`
    // the table while we snapshot it.
    emit_lock_vfd_epoll_rcx(code)?;
    code.extend_from_slice(&[0x8B, 0x43, 8]); // eax = [rbx + 8]
    code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x8E, 0, 0, 0, 0]);
    let ulk_vfd_ebadf_1 = code.len() - 4;
    code.extend_from_slice(&[
        0x83,
        0xE0,
        VFD_KIND_MASK,
        0x83,
        0xF8,
        VFD_KIND_EPOLL,
        0x0F,
        0x85,
        0,
        0,
        0,
        0,
    ]);
    let ulk_vfd_ebadf_2 = code.len() - 4;
    // Lock epoll table (`rbx = [rbx]`), snapshot up to WIN_EPOLL_MAX_ENTRIES active entries into WSAPOLLFD / immediate EPOLLHUP.
    code.extend_from_slice(&[0x48, 0x8B, 0x1B]);
    code.extend_from_slice(&[0x48, 0x85, 0xDB, 0x0F, 0x84, 0, 0, 0, 0]);
    let ulk_vfd_ebadf_3 = code.len() - 4;
    // Capture/verify `saved_table_ptr` so closing `epfd` and reusing the slot returns `-EBADF`.
    load_rsp_q(code, RAX, 112);
    code.extend_from_slice(&[0x48, 0x85, 0xC0, 0x0F, 0x85, 0, 0, 0, 0]); // saved != 0 -> chk_tbl
    let chk_tbl_p = code.len() - 4;
    store_rsp_q(code, 112, RBX);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    let tbl_ok_p = code.len() - 4;
    let chk_tbl_pos = code.len();
    patch_rel32(code, chk_tbl_p, chk_tbl_pos)?;
    code.extend_from_slice(&[0x48, 0x39, 0xD8, 0x0F, 0x85, 0, 0, 0, 0]); // saved != cur -> -EBADF
    let ulk_vfd_ebadf_4 = code.len() - 4;
    let tbl_ok_pos = code.len();
    patch_rel32(code, tbl_ok_p, tbl_ok_pos)?;
    let lk = code.len();
    code.extend_from_slice(&[
        0xF0, 0x0F, 0xBA, 0x2B, 0x00, 0x73, 0x07, 0xF3, 0x90, 0xE9, 0, 0, 0, 0,
    ]);
    let lk_back = code.len() - 4;
    patch_rel32(code, lk_back, lk)?;

    code.extend_from_slice(&[0x4C, 0x8D, 0x6B, 16]); // r13 = entry_ptr
    mov_r32_imm32(code, R14, WIN_EPOLL_MAX_ENTRIES);
    load_r15_q(code, RBP, SC_VFD_BASE_OFF);

    let snap_lp = code.len();
    code.extend_from_slice(&[0x41, 0x83, 0x7D, 0x00, 0x00, 0x0F, 0x84, 0, 0, 0, 0]); // !active -> next
    let sn_next_1 = code.len() - 4;
    // Lookup target_vfd = [r13 + 4] in VFD table (`rbp`)
    code.extend_from_slice(&[0x41, 0x63, 0x45, 0x04]); // movsxd rax, dword [r13+4]
    code.extend_from_slice(&[0x48, 0xC1, 0xE0, 0x05, 0x48, 0x01, 0xE8]); // rax = vfd_slot_ptr
    code.extend_from_slice(&[0x8B, 0x50, 8]); // edx = tag_flags
    code.extend_from_slice(&[0x85, 0xD2, 0x0F, 0x8F, 0, 0, 0, 0]);
    let vfd_alive = code.len() - 4;
    // Target closed: deactivate entry and skip.
    code.extend_from_slice(&[0x41, 0xC7, 0x45, 0x00, 0, 0, 0, 0, 0xE9, 0, 0, 0, 0]);
    let sn_next_2 = code.len() - 4;

    let vfd_alive_pos = code.len();
    patch_rel32(code, vfd_alive, vfd_alive_pos)?;
    // Check unbound / bound-non-listening TCP socket:
    // KIND_SOCKET && !DGRAM && !(CONNECTED | LISTENING | CONNECTING) -> synthesize immediate EPOLLHUP (16)!
    code.extend_from_slice(&[
        0x89,
        0xD1,
        0x83,
        0xE1,
        VFD_KIND_MASK,
        0x83,
        0xF9,
        VFD_KIND_SOCKET,
        0x0F,
        0x85,
        0,
        0,
        0,
        0,
    ]);
    let not_synth_1 = code.len() - 4;
    code.extend_from_slice(&[0xF7, 0xC2]);
    code.extend_from_slice(
        &(u32::from(VFD_SOCK_DGRAM)
            | WIN_VFD_TCP_CONNECTED
            | WIN_VFD_TCP_LISTENING
            | WIN_VFD_TCP_CONNECTING)
            .to_le_bytes(),
    );
    code.extend_from_slice(&[0x0F, 0x85, 0, 0, 0, 0]);
    let not_synth_2 = code.len() - 4;

    // Synthesize immediate [EPOLLHUP (16), token] if emitted < max_events!
    load_rsp_q(code, RCX, 80); // emitted
    load_rsp_q(code, RSI, 56); // max_events
    code.extend_from_slice(&[0x48, 0x39, 0xF1, 0x0F, 0x83, 0, 0, 0, 0]);
    let sn_next_3 = code.len() - 4;
    load_rsp_q(code, RDI, 48); // out_i64_ptr
    code.extend_from_slice(&[0x48, 0x89, 0xCE, 0x48, 0xC1, 0xE6, 0x04, 0x48, 0x01, 0xF7]); // rdi += emitted * 16
    code.extend_from_slice(&[0x48, 0xC7, 0x07]);
    code.extend_from_slice(&(SYS_EPOLLHUP as i32).to_le_bytes());
    code.extend_from_slice(&[0x49, 0x8B, 0x75, 16, 0x48, 0x89, 0x77, 8]); // [rdi+8] = token
    code.extend_from_slice(&[0x48, 0xFF, 0xC1]); // emitted++
    store_rsp_q(code, 80, RCX);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    let sn_next_4 = code.len() - 4;

    // Check VFD_KIND_EVENTFD (4): inspect the authoritative 64-bit counter `[rax + 16]` directly
    // during the locked snapshot so `timeout = 0` probes never race loopback-UDP packet delivery.
    // Ready mask: `((counter != 0) ? EPOLLIN : 0) | ((counter < u64::MAX - 1) ? EPOLLOUT : 0)`,
    // masked by `entry.events` (`[r13 + 8]`). Emit `[masked_ready, token]` immediately when non-zero;
    // only add `[rax + 0]` (`self_udp_sock`) to `pollfds` when `masked_ready == 0`.
    let check_efd_pos = code.len();
    patch_rel32(code, not_synth_1, check_efd_pos)?;
    code.extend_from_slice(&[0x83, 0xF9, VFD_KIND_EVENTFD, 0x0F, 0x85, 0, 0, 0, 0]);
    let not_efd = code.len() - 4;
    code.extend_from_slice(&[0x48, 0x8B, 0x70, 16]); // mov rsi, qword ptr [rax + 16] (counter)
    mov_r32_imm32(code, RCX, 0); // ready = 0
    code.extend_from_slice(&[0x48, 0x85, 0xF6, 0x74, 0x03, 0x83, 0xC9, SYS_EPOLLIN as u8]);
    mov_r64_sext32(code, RDI, -2); // rdi = 0xFFFF_FFFF_FFFF_FFFE (u64::MAX - 1)
    code.extend_from_slice(&[0x48, 0x39, 0xFE, 0x73, 0x03, 0x83, 0xC9, SYS_EPOLLOUT as u8]);
    code.extend_from_slice(&[0x41, 0x23, 0x4D, 8]); // and ecx, dword ptr [r13 + 8] (entry.events)
    code.extend_from_slice(&[0x85, 0xC9, 0x0F, 0x84, 0, 0, 0, 0]); // masked_ready == 0 -> add_to_pollfds (rax intact)
    let efd_not_ready = code.len() - 4;
    code.extend_from_slice(&[0x41, 0x89, 0xC8]); // mov r8d, ecx (zero-extended masked_ready)
    load_rsp_q(code, RCX, 80); // emitted
    load_rsp_q(code, RSI, 56); // max_events
    code.extend_from_slice(&[0x48, 0x39, 0xF1, 0x0F, 0x83, 0, 0, 0, 0]); // emitted >= max_events -> sn_next
    let sn_next_efd_full = code.len() - 4;
    load_rsp_q(code, RDI, 48); // out_i64_ptr
    code.extend_from_slice(&[0x48, 0x89, 0xCE, 0x48, 0xC1, 0xE6, 0x04, 0x48, 0x01, 0xF7]); // rdi += emitted * 16
    code.extend_from_slice(&[0x4C, 0x89, 0x07]); // mov qword ptr [rdi], r8
    code.extend_from_slice(&[0x49, 0x8B, 0x75, 16, 0x48, 0x89, 0x77, 8]); // [rdi + 8] = token
    code.extend_from_slice(&[0x48, 0xFF, 0xC1]); // emitted++
    store_rsp_q(code, 80, RCX);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    let sn_next_efd_done = code.len() - 4;

    // Otherwise acquire the per-socket/eventfd single-poller lease (`poll_lock`) non-blockingly
    // and add to WSAPOLLFD array (if nfds < WIN_EPOLL_MAX_ENTRIES).
    let not_synth_pos = code.len();
    patch_rel32(code, not_synth_2, not_synth_pos)?;
    patch_rel32(code, not_efd, not_synth_pos)?;
    patch_rel32(code, efd_not_ready, not_synth_pos)?;
    load_rsp_q(code, RCX, 72); // nfds
    code.extend_from_slice(&[0x48, 0x81, 0xF9]); // cmp rcx, 512
    code.extend_from_slice(&WIN_EPOLL_MAX_ENTRIES.to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x83, 0, 0, 0, 0]); // jae sn_next_5
    let sn_next_5 = code.len() - 4;

    // Canonical poll_lock_ptr in r9:
    // if (edx & VFD_KIND_MASK) == VFD_KIND_SOCKET && [rax + 16] != 0 -> [rax + 16] + 16
    // else -> rax + 28
    code.extend_from_slice(&[
        0x89,
        0xD6,
        0x83,
        0xE6,
        VFD_KIND_MASK,
        0x83,
        0xFE,
        VFD_KIND_SOCKET,
        0x0F,
        0x85,
        0,
        0,
        0,
        0,
    ]);
    let use_slot_plk_1 = code.len() - 4;
    code.extend_from_slice(&[0x4C, 0x8B, 0x48, 16]); // mov r9, qword ptr [rax + 16]
    code.extend_from_slice(&[0x4D, 0x85, 0xC9, 0x0F, 0x84, 0, 0, 0, 0]); // test r9, r9; jz use_slot_plk
    let use_slot_plk_2 = code.len() - 4;
    code.extend_from_slice(&[0x49, 0x83, 0xC1, 16, 0xE9, 0, 0, 0, 0]); // add r9, 16; jmp have_plk
    let have_plk_p = code.len() - 4;
    let use_slot_plk_pos = code.len();
    patch_rel32(code, use_slot_plk_1, use_slot_plk_pos)?;
    patch_rel32(code, use_slot_plk_2, use_slot_plk_pos)?;
    code.extend_from_slice(&[0x4C, 0x8D, 0x48, 28]); // lea r9, [rax + 28]
    let have_plk_pos = code.len();
    patch_rel32(code, have_plk_p, have_plk_pos)?;

    // Check if THIS thread already holds r9 in held_locks[0..held_count].
    let mut plk_ready_p = Vec::new();
    load_rsp_q(code, R8, 128); // held_count
    code.extend_from_slice(&[0x4D, 0x85, 0xC0, 0x0F, 0x84, 0, 0, 0, 0]); // == 0 -> try_acq_plk
    let try_acq_plk_p = code.len() - 4;
    lea_rsp(code, RDI, HELD_LOCKS_OFF);
    mov_rr(code, RSI, R8);
    let hl_scan_lp = code.len();
    code.extend_from_slice(&[0x4C, 0x39, 0x0F, 0x0F, 0x84, 0, 0, 0, 0]); // cmp [rdi], r9; je plk_ready
    plk_ready_p.push(code.len() - 4);
    code.extend_from_slice(&[
        0x48, 0x83, 0xC7, 8, 0x48, 0xFF, 0xCE, 0x0F, 0x85, 0, 0, 0, 0,
    ]);
    let hl_scan_back = code.len() - 4;
    patch_rel32(code, hl_scan_back, hl_scan_lp)?;

    // Not yet held by this thread: non-blocking `lock bts dword ptr [r9], 0`.
    let try_acq_plk_pos = code.len();
    patch_rel32(code, try_acq_plk_p, try_acq_plk_pos)?;
    code.extend_from_slice(&[0xF0, 0x41, 0x0F, 0xBA, 0x29, 0x00]); // lock bts dword ptr [r9], 0
    code.extend_from_slice(&[0x0F, 0x83, 0, 0, 0, 0]); // jnc acq_ok
    let acq_ok_p = code.len() - 4;
    // Contended (CF == 1): mark contended_any = 1 and skip this fd in this slice.
    mov_r32_imm32(code, RDX, 1);
    store_rsp_q(code, 136, RDX);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    let sn_next_6 = code.len() - 4;

    // Acquired (CF == 0): re-verify slot is still open and has non-zero os_sock, else unlock & skip.
    let acq_ok_pos = code.len();
    patch_rel32(code, acq_ok_p, acq_ok_pos)?;
    code.extend_from_slice(&[0x8B, 0x50, 8, 0x85, 0xD2, 0x0F, 0x8E, 0, 0, 0, 0]); // [rax+8] <= 0 -> acq_abort
    let acq_abort_1 = code.len() - 4;
    code.extend_from_slice(&[0x48, 0x8B, 0x10, 0x48, 0x85, 0xD2, 0x0F, 0x84, 0, 0, 0, 0]); // [rax+0] == 0 -> acq_abort
    let acq_abort_2 = code.len() - 4;
    // Record r9 in held_locks[held_count++].
    load_rsp_q(code, R8, 128);
    lea_rsp(code, RDI, HELD_LOCKS_OFF);
    code.extend_from_slice(&[0x4E, 0x89, 0x0C, 0xC7]); // mov qword ptr [rdi + r8 * 8], r9
    code.extend_from_slice(&[0x49, 0xFF, 0xC0]); // inc r8
    store_rsp_q(code, 128, R8);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    plk_ready_p.push(code.len() - 4);

    let acq_abort_pos = code.len();
    patch_rel32(code, acq_abort_1, acq_abort_pos)?;
    patch_rel32(code, acq_abort_2, acq_abort_pos)?;
    code.extend_from_slice(&[0x41, 0xC7, 0x01, 0, 0, 0, 0]); // mov dword ptr [r9], 0
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    let sn_next_7 = code.len() - 4;

    let plk_ready_pos = code.len();
    for p in plk_ready_p {
        patch_rel32(code, p, plk_ready_pos)?;
    }
    // Compute pollfd slot = rsp + POLLFDS_OFF + rcx * 16 (`rdi`) and meta slot = rsp + META_OFF + rcx * 16 (`rsi`).
    mov_rr(code, R8, RCX);
    code.extend_from_slice(&[0x49, 0xC1, 0xE0, 0x04]); // r8 = nfds * 16
    lea_rsp(code, RDI, POLLFDS_OFF);
    code.extend_from_slice(&[0x4C, 0x01, 0xC7]); // rdi = &pollfds[nfds]
    lea_rsp(code, RSI, META_OFF);
    code.extend_from_slice(&[0x4C, 0x01, 0xC6]); // rsi = &meta[nfds]
                                                 // pollfd.fd = [rax + 0] (SOCKET)
    code.extend_from_slice(&[0x48, 0x8B, 0x10, 0x48, 0x89, 0x17]);
    // Translate entry.events ([r13 + 8]) -> Winsock POLLRDNORM / POLLWRNORM (NEVER POLLERR/POLLHUP!).
    code.extend_from_slice(&[0x41, 0x8B, 0x55, 8]); // edx = entry.events
    mov_r32_imm32(code, RAX, 0);
    code.extend_from_slice(&[0xF7, 0xC2, SYS_EPOLLIN as u8, 0, 0, 0, 0x74, 0x05, 0x0D]);
    code.extend_from_slice(&u32::from(WIN_POLLRDNORM).to_le_bytes());
    code.extend_from_slice(&[0xF7, 0xC2, SYS_EPOLLOUT as u8, 0, 0, 0, 0x74, 0x05, 0x0D]);
    code.extend_from_slice(&u32::from(WIN_POLLWRNORM).to_le_bytes());
    code.extend_from_slice(&[0x89, 0x47, 8]); // pollfd.events = ax, pollfd.revents = 0
                                              // Fill meta: [+0] events_mask (edx), [+4] vfd ([r13+4]), [+8] token ([r13+16])
    code.extend_from_slice(&[0x89, 0x16]);
    code.extend_from_slice(&[0x41, 0x8B, 0x45, 4, 0x89, 0x46, 4]);
    code.extend_from_slice(&[0x49, 0x8B, 0x45, 16, 0x48, 0x89, 0x46, 8]);
    code.extend_from_slice(&[0x48, 0xFF, 0xC1]); // nfds++
    store_rsp_q(code, 72, RCX);

    let sn_next_pos = code.len();
    for p in [
        sn_next_1,
        sn_next_2,
        sn_next_3,
        sn_next_4,
        sn_next_efd_full,
        sn_next_efd_done,
        sn_next_5,
        sn_next_6,
        sn_next_7,
    ] {
        patch_rel32(code, p, sn_next_pos)?;
    }
    code.extend_from_slice(&[
        0x49,
        0x83,
        0xC5,
        WIN_EPOLL_ENTRY_BYTES as u8,
        0x41,
        0xFF,
        0xCE,
        0x0F,
        0x85,
        0,
        0,
        0,
        0,
    ]);
    let sn_back = code.len() - 4;
    patch_rel32(code, sn_back, snap_lp)?;

    // Unlock epoll table and VFD epoll-lifecycle spinlock before calling WSAPoll/Sleep!
    code.extend_from_slice(&[0xC7, 0x03, 0, 0, 0, 0]);
    emit_unlock_vfd_epoll_rax(code);

    // Load snapshot counts: r12 = nfds, r13 = emitted.
    load_rsp_q(code, R12, 72); // nfds
    load_rsp_q(code, R13, 80); // emitted

    // Determine (slice_ms -> [rsp + 96], expired -> [rsp + 120]):
    // - If emitted > 0: slice_ms = 0, expired = 1 (nfds == 0 returns emitted immediately;
    //   nfds > 0 performs one non-blocking 0 ms WSAPoll then returns emitted).
    // - Else if orig_timeout_ms == 0: slice_ms = 0, expired = 1.
    // - Else if orig_timeout_ms < 0 (infinite): slice_ms = 5, expired = 0.
    // - Else (orig_timeout_ms > 0): now = GetTickCount64();
    //     if now >= deadline_ms: slice_ms = 0, expired = 1 (nfds > 0 runs one final 0 ms probe);
    //     else: slice_ms = min(deadline_ms - now, 5), expired = 0.
    code.extend_from_slice(&[0x4D, 0x85, 0xED, 0x0F, 0x85, 0, 0, 0, 0]); // emitted != 0 -> set_exp_zero
    let set_exp_zero_1 = code.len() - 4;
    load_rsp_q(code, RCX, 64); // orig_timeout_ms
    code.extend_from_slice(&[0x48, 0x85, 0xC9, 0x0F, 0x84, 0, 0, 0, 0]); // == 0 -> set_exp_zero
    let set_exp_zero_2 = code.len() - 4;
    code.extend_from_slice(&[0x0F, 0x88, 0, 0, 0, 0]); // < 0 (infinite) -> set_slice_5
    let set_slice_5_p = code.len() - 4;

    // orig_timeout_ms > 0: compare GetTickCount64() against deadline_ms ([rsp + 88]).
    sink.call_iat_raw(code, WinImportKind::GetTickCount64);
    load_rsp_q(code, RDX, 88); // deadline_ms
    code.extend_from_slice(&[0x48, 0x39, 0xD0, 0x0F, 0x83, 0, 0, 0, 0]); // now >= deadline -> set_exp_zero
    let set_exp_zero_3 = code.len() - 4;
    code.extend_from_slice(&[0x48, 0x29, 0xC2]); // rdx = deadline_ms - now (>= 1)
    mov_r32_imm32(code, RAX, 5);
    code.extend_from_slice(&[0x48, 0x39, 0xC2, 0x48, 0x0F, 0x47, 0xD0]); // cmp rdx, rax; cmova rdx, rax -> min(rem, 5)
    store_rsp_q(code, 96, RDX); // slice_ms (1..=5)
    mov_r32_imm32(code, RAX, 0);
    store_rsp_q(code, 120, RAX); // expired = 0
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    let slice_ready_1 = code.len() - 4;

    let set_slice_5_pos = code.len();
    patch_rel32(code, set_slice_5_p, set_slice_5_pos)?;
    mov_r32_imm32(code, RAX, 5);
    store_rsp_q(code, 96, RAX); // slice_ms = 5
    mov_r32_imm32(code, RAX, 0);
    store_rsp_q(code, 120, RAX); // expired = 0
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    let slice_ready_2 = code.len() - 4;

    let set_exp_zero_pos = code.len();
    patch_rel32(code, set_exp_zero_1, set_exp_zero_pos)?;
    patch_rel32(code, set_exp_zero_2, set_exp_zero_pos)?;
    patch_rel32(code, set_exp_zero_3, set_exp_zero_pos)?;
    mov_r32_imm32(code, RAX, 0);
    store_rsp_q(code, 96, RAX); // slice_ms = 0
    mov_r32_imm32(code, RAX, 1);
    store_rsp_q(code, 120, RAX); // expired = 1

    let slice_ready_pos = code.len();
    patch_rel32(code, slice_ready_1, slice_ready_pos)?;
    patch_rel32(code, slice_ready_2, slice_ready_pos)?;

    // Dispatch on nfds (`r12`):
    code.extend_from_slice(&[0x4D, 0x85, 0xE4, 0x0F, 0x85, 0, 0, 0, 0]); // nfds != 0 -> do_wsapoll
    let do_wsapoll = code.len() - 4;

    // nfds == 0 (`held_count == 0`):
    // - If emitted > 0 -> return emitted immediately.
    // - Else if expired != 0 -> if contended_any && zero_probe_retries < 8, retry after Sleep(1); else return 0.
    // - Else (expired == 0) -> Sleep(contended_any != 0 ? 1 : slice_ms) and jump to snap_retry.
    code.extend_from_slice(&[0x4D, 0x85, 0xED, 0x0F, 0x85, 0, 0, 0, 0]); // emitted != 0 -> ret_emitted
    let ret_emitted_1 = code.len() - 4;
    load_rsp_q(code, RAX, 120); // expired
    code.extend_from_slice(&[0x48, 0x85, 0xC0, 0x0F, 0x85, 0, 0, 0, 0]); // expired != 0 -> expired_zero_check
    let nfds_zero_exp_p = code.len() - 4;
    load_rsp_q(code, RCX, 96); // slice_ms (1..=5)
    load_rsp_q(code, RAX, 136); // contended_any
    code.extend_from_slice(&[0x48, 0x85, 0xC0, 0x74, 0x05]); // test rax, rax; jz +5
    mov_r32_imm32(code, RCX, 1); // 5B: 1 ms fast rotation when contended
    sink.call_iat_raw(code, WinImportKind::Sleep);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    let snap_retry_empty_back = code.len() - 4;
    patch_rel32(code, snap_retry_empty_back, snap_retry)?;

    // nfds > 0: call WSAPoll(pollfds, nfds, slice_ms) under the acquired single-poller leases,
    // and IMMEDIATELY release every pointer in held_locks[0..held_count] before taking any branch.
    let do_wsapoll_pos = code.len();
    patch_rel32(code, do_wsapoll, do_wsapoll_pos)?;
    lea_rsp(code, RCX, POLLFDS_OFF); // &pollfds[0]
    mov_rr(code, RDX, R12); // nfds
    load_rsp_q(code, R8, 96); // slice_ms (0..=5)
    sink.call_iat_raw(code, WinImportKind::WsaPoll);
    // Preserve WSAPoll return value in callee-saved r14d across pure-memory unlock loop (WSAGetLastError untouched).
    code.extend_from_slice(&[0x41, 0x89, 0xC6]); // mov r14d, eax
    load_rsp_q(code, RCX, 128); // held_count
    code.extend_from_slice(&[0x48, 0x85, 0xC9, 0x0F, 0x84, 0, 0, 0, 0]); // == 0 -> ulk_done
    let ulk_done_p = code.len() - 4;
    lea_rsp(code, RDI, HELD_LOCKS_OFF);
    let ulk_lp = code.len();
    code.extend_from_slice(&[0x48, 0x8B, 0x17]); // mov rdx, qword ptr [rdi]
    code.extend_from_slice(&[0xC7, 0x02, 0, 0, 0, 0]); // mov dword ptr [rdx], 0
    code.extend_from_slice(&[
        0x48, 0x83, 0xC7, 8, 0x48, 0xFF, 0xC9, 0x0F, 0x85, 0, 0, 0, 0,
    ]);
    let ulk_back = code.len() - 4;
    patch_rel32(code, ulk_back, ulk_lp)?;
    mov_r32_imm32(code, RAX, 0);
    store_rsp_q(code, 128, RAX); // held_count = 0
    let ulk_done_pos = code.len();
    patch_rel32(code, ulk_done_p, ulk_done_pos)?;
    code.extend_from_slice(&[0x44, 0x89, 0xF0]); // mov eax, r14d
    code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x8F, 0, 0, 0, 0]); // > 0 -> collect
    let collect_pos_p = code.len() - 4;
    code.extend_from_slice(&[0x0F, 0x84, 0, 0, 0, 0]); // == 0 -> wsapoll_zero
    let wsapoll_zero_p = code.len() - 4;
    // WSAPoll < 0: if emitted > 0 return emitted, else map WSAGetLastError -> ErrToNegErrno.
    code.extend_from_slice(&[0x4D, 0x85, 0xED, 0x0F, 0x85, 0, 0, 0, 0]);
    let ret_emitted_2 = code.len() - 4;
    sink.call_iat_raw(code, WinImportKind::WsaGetLastError);
    sink.call_helper(code, WinHelperStubKind::ErrToNegErrno);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    done_p.push(code.len() - 4);

    // WSAPoll == 0: if !expired jump to snap_retry; if emitted > 0 return emitted; else check bounded retry if contended_any.
    let wsapoll_zero_pos = code.len();
    patch_rel32(code, wsapoll_zero_p, wsapoll_zero_pos)?;
    load_rsp_q(code, RAX, 120); // expired
    code.extend_from_slice(&[0x48, 0x85, 0xC0, 0x0F, 0x84, 0, 0, 0, 0]); // expired == 0 -> snap_retry
    let snap_retry_poll_back = code.len() - 4;
    patch_rel32(code, snap_retry_poll_back, snap_retry)?;
    code.extend_from_slice(&[0x4D, 0x85, 0xED, 0x0F, 0x85, 0, 0, 0, 0]); // emitted != 0 -> ret_emitted
    let ret_emitted_3 = code.len() - 4;

    // Shared expired && emitted == 0 path: if contended_any != 0 && zero_probe_retries < 8, Sleep(1) and retry snap_retry.
    let expired_zero_check_pos = code.len();
    patch_rel32(code, nfds_zero_exp_p, expired_zero_check_pos)?;
    load_rsp_q(code, RAX, 136); // contended_any
    code.extend_from_slice(&[0x48, 0x85, 0xC0, 0x0F, 0x84, 0, 0, 0, 0]); // contended_any == 0 -> ret_emitted (0)
    let ret_emitted_cont_0 = code.len() - 4;
    load_rsp_q(code, RAX, 144); // zero_probe_retries
    code.extend_from_slice(&[0x48, 0x83, 0xF8, 8, 0x0F, 0x83, 0, 0, 0, 0]); // >= 8 -> ret_emitted (0)
    let ret_emitted_cont_cap = code.len() - 4;
    code.extend_from_slice(&[0x48, 0xFF, 0xC0]); // inc rax
    store_rsp_q(code, 144, RAX);
    mov_r32_imm32(code, RCX, 1);
    sink.call_iat_raw(code, WinImportKind::Sleep);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    let snap_retry_cont_back = code.len() - 4;
    patch_rel32(code, snap_retry_cont_back, snap_retry)?;

    // Collect revents from pollfds[0..nfds] into out_i64_ptr[emitted..max_events].
    let collect_pos = code.len();
    patch_rel32(code, collect_pos_p, collect_pos)?;
    lea_rsp(code, RDI, POLLFDS_OFF); // pollfd ptr
    lea_rsp(code, RSI, META_OFF); // meta ptr
    load_rsp_q(code, R14, 56); // max_events
    load_rsp_q(code, RBP, 48); // out_i64_ptr
    let col_lp = code.len();
    code.extend_from_slice(&[0x4D, 0x39, 0xF5, 0x0F, 0x83, 0, 0, 0, 0]); // emitted >= max_events -> done
    let ret_emitted_4 = code.len() - 4;
    code.extend_from_slice(&[0x0F, 0xB7, 0x57, 10]); // edx = pollfd.revents (u16)
    code.extend_from_slice(&[0x85, 0xD2, 0x0F, 0x84, 0, 0, 0, 0]);
    let col_next_1 = code.len() - 4;
    // Translate revents -> Rul EPOLLIN/OUT/ERR/HUP in eax.
    mov_r32_imm32(code, RAX, 0);
    code.extend_from_slice(&[0xF7, 0xC2]);
    code.extend_from_slice(&u32::from(WIN_POLLRDNORM | WIN_POLLRDBAND).to_le_bytes());
    code.extend_from_slice(&[0x74, 0x03, 0x83, 0xC8, SYS_EPOLLIN as u8]);
    code.extend_from_slice(&[0xF7, 0xC2]);
    code.extend_from_slice(&u32::from(WIN_POLLWRNORM).to_le_bytes());
    code.extend_from_slice(&[0x74, 0x03, 0x83, 0xC8, SYS_EPOLLOUT as u8]);
    code.extend_from_slice(&[0xF7, 0xC2]);
    code.extend_from_slice(&u32::from(WIN_POLLERR | WIN_POLLNVAL).to_le_bytes());
    code.extend_from_slice(&[0x74, 0x03, 0x83, 0xC8, SYS_EPOLLERR as u8]);
    // Clean WIN_POLLHUP (peer TCP FIN without POLLERR/POLLNVAL) maps to EPOLLIN (1), matching
    // Linux tcp_poll, Tier 0, and macOS kqueue (and yields 0 when silenced with events_mask = 0).
    // Error-accompanied WIN_POLLHUP sets EPOLLIN | EPOLLERR | EPOLLHUP.
    code.extend_from_slice(&[0xF7, 0xC2]);
    code.extend_from_slice(&u32::from(WIN_POLLHUP).to_le_bytes());
    code.extend_from_slice(&[0x74, 0x0A]); // jz +10 (3 + 2 + 2 + 3 = 10B)
    code.extend_from_slice(&[0x83, 0xC8, SYS_EPOLLIN as u8]); // 3B: or eax, EPOLLIN
    code.extend_from_slice(&[0xA8, SYS_EPOLLERR as u8]); // 2B: test al, EPOLLERR
    code.extend_from_slice(&[0x74, 0x03]); // 2B: jz +3
    code.extend_from_slice(&[0x83, 0xC8, SYS_EPOLLHUP as u8]); // 3B: or eax, EPOLLHUP
                                                               // Mask by (meta.events_mask | EPOLLERR | EPOLLHUP).
    code.extend_from_slice(&[
        0x8B,
        0x0E,
        0x83,
        0xC9,
        (SYS_EPOLLERR | SYS_EPOLLHUP) as u8,
        0x21,
        0xC8,
    ]);
    code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x84, 0, 0, 0, 0]);
    let col_next_2 = code.len() - 4;
    // Write [rax (events), meta.token] to [rbp + r13*16].
    mov_rr(code, R8, R13);
    code.extend_from_slice(&[0x49, 0xC1, 0xE0, 0x04, 0x49, 0x01, 0xE8]); // r8 = rbp + emitted*16
    code.extend_from_slice(&[0x49, 0x89, 0x00]); // [r8] = events
    code.extend_from_slice(&[0x48, 0x8B, 0x4E, 8, 0x49, 0x89, 0x48, 8]); // [r8+8] = token
    code.extend_from_slice(&[0x49, 0xFF, 0xC5]); // emitted++

    let col_next_pos = code.len();
    patch_rel32(code, col_next_1, col_next_pos)?;
    patch_rel32(code, col_next_2, col_next_pos)?;
    code.extend_from_slice(&[
        0x48, 0x83, 0xC7, 16, 0x48, 0x83, 0xC6, 16, 0x49, 0xFF, 0xCC, 0x0F, 0x85, 0, 0, 0, 0,
    ]);
    let col_back = code.len() - 4;
    patch_rel32(code, col_back, col_lp)?;

    // If any event was emitted, return immediately.
    code.extend_from_slice(&[0x4D, 0x85, 0xED, 0x0F, 0x85, 0, 0, 0, 0]); // test r13, r13; jnz ret_emitted
    let ret_emitted_5 = code.len() - 4;

    // WSAPoll returned > 0 but emitted == 0 (all signaled descriptors had masked-out clean WIN_POLLHUP).
    // If expired != 0, return 0 immediately; otherwise Sleep(1) and jump back to snap_retry
    // (avoiding any secondary unlocked WSAPoll call).
    load_rsp_q(code, RAX, 120); // expired
    code.extend_from_slice(&[0x48, 0x85, 0xC0, 0x0F, 0x85, 0, 0, 0, 0]); // expired != 0 -> ret_emitted (0)
    let ret_emitted_6 = code.len() - 4;
    mov_r32_imm32(code, RCX, 1);
    sink.call_iat_raw(code, WinImportKind::Sleep);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    let snap_retry_masked_back = code.len() - 4;
    patch_rel32(code, snap_retry_masked_back, snap_retry)?;

    let ret_emitted_pos = code.len();
    for p in [
        ret_emitted_1,
        ret_emitted_2,
        ret_emitted_3,
        ret_emitted_cont_0,
        ret_emitted_cont_cap,
        ret_emitted_4,
        ret_emitted_5,
        ret_emitted_6,
    ] {
        patch_rel32(code, p, ret_emitted_pos)?;
    }
    mov_rr(code, RAX, R13);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    done_p.push(code.len() - 4);

    let ulk_vfd_ebadf_pos = code.len();
    for p in [
        ulk_vfd_ebadf_1,
        ulk_vfd_ebadf_2,
        ulk_vfd_ebadf_3,
        ulk_vfd_ebadf_4,
    ] {
        patch_rel32(code, p, ulk_vfd_ebadf_pos)?;
    }
    emit_unlock_vfd_epoll_rax(code);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    ebadf_p.push(code.len() - 4);

    for (patches, err) in [(&ebadf_p, -9), (&einval_p, -22)] {
        if !patches.is_empty() {
            let pos = code.len();
            for &p in patches {
                patch_rel32(code, p, pos)?;
            }
            mov_r64_sext32(code, RAX, err);
            code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
            done_p.push(code.len() - 4);
        }
    }
    let done_pos = code.len();
    for p in done_p {
        patch_rel32(code, p, done_pos)?;
    }
    emit_stub_epilogue(code, frame);
    Ok(())
}

/// `SysEventfd(rdi = initval, rsi = flags) -> rax (vfd or -errno)`.
/// Creates a non-blocking self-connected loopback UDP socket (`127.0.0.1:0`) paired with an atomic
/// 64-bit counter in `[vfd_slot + 16]` so `WSAPoll` polls `EVENTFD` VFDs natively!
fn emit_stub_sys_eventfd(
    code: &mut Vec<u8>,
    sink: &mut WinStubPatchSink<'_>,
) -> Result<(), AotError> {
    // Frame 96B: [48..64) sockaddr_in, [64] namelen, [68] nonblock_one, [72] wake_byte, [80] vfd
    let frame = 96i32;
    emit_stub_prologue(code, frame);
    mov_rr(code, R12, RDI); // initval
    mov_rr(code, R13, RSI); // flags
    let mut einval_p = Vec::new();
    let mut emfile_p = Vec::new();
    let mut done_p = Vec::new();

    // Validate 0 <= initval <= u32::MAX and (flags & !ALLOWED_EVENTFD_FLAGS) == 0
    mov_r64_imm64(code, RAX, u64::from(u32::MAX));
    code.extend_from_slice(&[0x49, 0x39, 0xC4, 0x0F, 0x87, 0, 0, 0, 0]); // unsigned > u32::MAX -> EINVAL
    einval_p.push(code.len() - 4);
    #[expect(clippy::cast_sign_loss, reason = "bitmask two's complement")]
    let dis_fl = (!ALLOWED_EVENTFD_FLAGS) as u64;
    mov_r64_imm64(code, RAX, dis_fl);
    code.extend_from_slice(&[0x49, 0x85, 0xC5, 0x0F, 0x85, 0, 0, 0, 0]);
    einval_p.push(code.len() - 4);

    sink.call_helper(code, WinHelperStubKind::EnsureWsa);
    emit_win_vfd_alloc(code, &mut emfile_p)?;
    store_rsp_q(code, 80, R8);
    mov_rr(code, RBX, R9);

    // socket(AF_INET=2, SOCK_DGRAM=2, 0) -> r14
    mov_r32_imm32(code, RCX, u32::from(WIN_AF_INET));
    mov_r32_imm32(code, RDX, 2);
    mov_r32_imm32(code, R8, 0);
    sink.call_iat_raw(code, WinImportKind::Socket);
    code.extend_from_slice(&[0x48, 0x83, 0xF8, 0xFF, 0x0F, 0x84, 0, 0, 0, 0]);
    let sock_fail_0 = code.len() - 4;
    mov_rr(code, R14, RAX);

    // bind(127.0.0.1:0)
    code.extend_from_slice(&[0x48, 0xC7, 0x44, 0x24, 48, 0, 0, 0, 0]);
    code.extend_from_slice(&[0x48, 0xC7, 0x44, 0x24, 56, 0, 0, 0, 0]);
    code.extend_from_slice(&[0x66, 0xC7, 0x44, 0x24, 48, 2, 0]);
    code.extend_from_slice(&[0xC7, 0x44, 0x24, 52, 127, 0, 0, 1]);
    mov_rr(code, RCX, R14);
    lea_rsp(code, RDX, 48);
    mov_r32_imm32(code, R8, 16);
    sink.call_iat_raw(code, WinImportKind::Bind);
    code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x85, 0, 0, 0, 0]);
    let sock_fail_1 = code.len() - 4;

    // getsockname -> self-connect
    code.extend_from_slice(&[0xC7, 0x44, 0x24, 64, 16, 0, 0, 0]);
    mov_rr(code, RCX, R14);
    lea_rsp(code, RDX, 48);
    lea_rsp(code, R8, 64);
    sink.call_iat_raw(code, WinImportKind::Getsockname);
    code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x85, 0, 0, 0, 0]);
    let sock_fail_2 = code.len() - 4;

    mov_rr(code, RCX, R14);
    lea_rsp(code, RDX, 48);
    mov_r32_imm32(code, R8, 16);
    sink.call_iat_raw(code, WinImportKind::Connect);
    code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x85, 0, 0, 0, 0]);
    let sock_fail_3 = code.len() - 4;

    // Set non-blocking on the self-UDP socket (always nonblocking internally so drain never blocks!).
    code.extend_from_slice(&[0xC7, 0x44, 0x24, 68, 1, 0, 0, 0]);
    mov_rr(code, RCX, R14);
    mov_r32_imm32(code, RDX, WIN_FIONBIO);
    lea_rsp(code, R8, 68);
    sink.call_iat_raw(code, WinImportKind::Ioctlsocket);

    // If initval > 0 -> send 1 wake byte so WSAPoll reports POLLRDNORM immediately!
    code.extend_from_slice(&[0x4D, 0x85, 0xE4, 0x0F, 0x84, 0, 0, 0, 0]);
    let skip_init_wake = code.len() - 4;
    code.extend_from_slice(&[0xC6, 0x44, 0x24, 72, 1]);
    mov_rr(code, RCX, R14);
    lea_rsp(code, RDX, 72);
    mov_r32_imm32(code, R8, 1);
    mov_r32_imm32(code, R9, 0);
    sink.call_iat_raw(code, WinImportKind::Send);
    let skip_init_pos = code.len();
    patch_rel32(code, skip_init_wake, skip_init_pos)?;

    // Publish VFD slot under [rbx + 24] spinlock so any stale waiter observing CLAIMING releases
    // [rbx + 24] cleanly before we publish [rbx + 8] = tag_flags.
    let pub_lk = code.len();
    code.extend_from_slice(&[
        0xF0, 0x0F, 0xBA, 0x6B, 24, 0x00, 0x73, 0x07, 0xF3, 0x90, 0xE9, 0, 0, 0, 0,
    ]);
    let pub_lk_back = code.len() - 4;
    patch_rel32(code, pub_lk_back, pub_lk)?;
    code.extend_from_slice(&[0x4C, 0x89, 0x33]); // [rbx+0] = r14
    code.extend_from_slice(&[0x4C, 0x89, 0x63, 16]); // [rbx+16] = initval
    mov_r32_imm32(
        code,
        RAX,
        u32::from(VFD_KIND_EVENTFD | VFD_CAN_READ | VFD_CAN_WRITE),
    );
    code.extend_from_slice(&[0x41, 0xF7, 0xC5]);
    code.extend_from_slice(&(SYS_EFD_NONBLOCK as u32).to_le_bytes());
    code.extend_from_slice(&[0x74, 0x05, 0x0D]);
    code.extend_from_slice(&WIN_VFD_NONBLOCK.to_le_bytes());
    code.extend_from_slice(&[0x0F, 0xAE, 0xF0, 0x89, 0x43, 0x08]); // mfence; [rbx+8] = tag_flags
    code.extend_from_slice(&[0xC7, 0x43, 24, 0, 0, 0, 0]); // unlock [rbx+24]
    load_rsp_q(code, RAX, 80);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    done_p.push(code.len() - 4);

    let sock_fail_close_pos = code.len();
    for p in [sock_fail_1, sock_fail_2, sock_fail_3] {
        patch_rel32(code, p, sock_fail_close_pos)?;
    }
    mov_rr(code, RCX, R14);
    sink.call_iat_raw(code, WinImportKind::Closesocket);

    let sock_fail_0_pos = code.len();
    patch_rel32(code, sock_fail_0, sock_fail_0_pos)?;
    code.extend_from_slice(&[0xC7, 0x43, 0x08, 0, 0, 0, 0]);
    sink.call_iat_raw(code, WinImportKind::WsaGetLastError);
    sink.call_helper(code, WinHelperStubKind::ErrToNegErrno);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    done_p.push(code.len() - 4);

    for (patches, err) in [(&einval_p, -22), (&emfile_p, -24)] {
        if !patches.is_empty() {
            let pos = code.len();
            for &p in patches {
                patch_rel32(code, p, pos)?;
            }
            mov_r64_sext32(code, RAX, err);
            code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
            done_p.push(code.len() - 4);
        }
    }
    let done_pos = code.len();
    for p in done_p {
        patch_rel32(code, p, done_pos)?;
    }
    emit_stub_epilogue(code, frame);
    Ok(())
}

/// `ChanWakeupEventfd(r13d = eventfd_vfd)`: increments the bound `EVENTFD` VFD's atomic 64-bit
/// counter by 1 and sends a 1-byte UDP wake datagram on its self-socket if `old == 0`.
fn emit_stub_chan_wakeup_eventfd(
    code: &mut Vec<u8>,
    sink: &mut WinStubPatchSink<'_>,
) -> Result<(), AotError> {
    let frame = 64i32; // [48] wake_byte
    emit_stub_prologue(code, frame);
    // r13d is VFD index (`3..1024`).
    code.extend_from_slice(&[0x4D, 0x63, 0xE5]); // movsxd r12, r13d
    let mut skip_p = Vec::new();
    emit_win_vfd_lookup(code, R12, RBX, &mut skip_p);
    code.extend_from_slice(&[
        0x83,
        0xE0,
        VFD_KIND_MASK,
        0x83,
        0xF8,
        VFD_KIND_EVENTFD,
        0x0F,
        0x85,
        0,
        0,
        0,
        0,
    ]);
    skip_p.push(code.len() - 4);
    // Lock [rbx+24], re-validate [rbx+8] (`> 0 && kind == VFD_KIND_EVENTFD`), increment [rbx+16]
    // (if < u64::MAX - 1), send 1 wake byte if old == 0, unlock.
    let lk = code.len();
    code.extend_from_slice(&[
        0xF0, 0x0F, 0xBA, 0x6B, 24, 0x00, 0x73, 0x07, 0xF3, 0x90, 0xE9, 0, 0, 0, 0,
    ]);
    let lk_back = code.len() - 4;
    patch_rel32(code, lk_back, lk)?;
    code.extend_from_slice(&[0x8B, 0x43, 8]); // eax = [rbx + 8] (tag_flags)
    code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x8E, 0, 0, 0, 0]); // <= 0 -> unlock & skip
    let ulk_skip_1 = code.len() - 4;
    code.extend_from_slice(&[
        0x83,
        0xE0,
        VFD_KIND_MASK,
        0x83,
        0xF8,
        VFD_KIND_EVENTFD,
        0x0F,
        0x85,
        0,
        0,
        0,
        0,
    ]);
    let ulk_skip_2 = code.len() - 4;
    code.extend_from_slice(&[0x48, 0x8B, 0x0B, 0x48, 0x85, 0xC9, 0x0F, 0x84, 0, 0, 0, 0]); // rcx = [rbx+0]; null -> unlock & skip
    let ulk_skip_3 = code.len() - 4;
    code.extend_from_slice(&[0x48, 0x8B, 0x43, 16]); // old
    code.extend_from_slice(&[0x48, 0x83, 0xF8, 0xFE, 0x74, 0x04, 0x48, 0xFF, 0x43, 16]); // if old != -2 { inc [rbx+16] }
    code.extend_from_slice(&[0x48, 0x85, 0xC0, 0x0F, 0x85, 0, 0, 0, 0]);
    let no_send = code.len() - 4;
    code.extend_from_slice(&[0xC6, 0x44, 0x24, 48, 1]);
    // rcx already holds live [rbx+0] socket handle
    lea_rsp(code, RDX, 48);
    mov_r32_imm32(code, R8, 1);
    mov_r32_imm32(code, R9, 0);
    sink.call_iat_raw(code, WinImportKind::Send);
    let no_send_pos = code.len();
    patch_rel32(code, no_send, no_send_pos)?;
    patch_rel32(code, ulk_skip_1, no_send_pos)?;
    patch_rel32(code, ulk_skip_2, no_send_pos)?;
    patch_rel32(code, ulk_skip_3, no_send_pos)?;
    code.extend_from_slice(&[0xC7, 0x43, 24, 0, 0, 0, 0]); // unlock

    let skip_pos = code.len();
    for p in skip_p {
        patch_rel32(code, p, skip_pos)?;
    }
    emit_stub_epilogue(code, frame);
    Ok(())
}

/// `ChanWaitOnAddress(rcx = &seq_u32, edx = expected_seq)`: calls Windows `WaitOnAddress(rcx, &expected, 4, INFINITE)`.
fn emit_stub_chan_wait_on_address(
    code: &mut Vec<u8>,
    sink: &mut WinStubPatchSink<'_>,
) -> Result<(), AotError> {
    // Align stack, store expected_seq at [rsp+32], saved orig_rsp at [rsp+40].
    code.extend_from_slice(&[0x49, 0x89, 0xE3]); // mov r11, rsp
    code.extend_from_slice(&[0x48, 0x83, 0xE4, 0xF0]); // and rsp, -16
    code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x30]); // sub rsp, 48
    code.extend_from_slice(&[0x4C, 0x89, 0x5C, 0x24, 0x28]); // [rsp+40] = orig_rsp
    code.extend_from_slice(&[0x89, 0x54, 0x24, 0x20]); // [rsp+32] = expected_seq (u32)
                                                       // rcx already &seq_u32
    code.extend_from_slice(&[0x48, 0x8D, 0x54, 0x24, 0x20]); // lea rdx, [rsp+32]
    mov_r32_imm32(code, R8, 4); // AddressSize = 4 bytes
    mov_r32_imm32(code, R9, 0xFFFF_FFFF); // INFINITE
    sink.call_iat_raw(code, WinImportKind::WaitOnAddress);
    code.extend_from_slice(&[0x48, 0x8B, 0x64, 0x24, 0x28, 0xC3]); // mov rsp, [rsp+40]; ret
    Ok(())
}

/// Emits the Windows `PE32+` columnar `.exe` prologue that replaces Linux `open/lseek/mmap/close`
/// of `argv[1]`: parses `GetCommandLineW()` via `CommandLineToArgvW()`, verifies `argc >= 2`
/// (else `ExitProcess(64)`), opens `argv_w[1]` via `CreateFileW`, verifies `file_size >= total_arena_bytes`
/// via `GetFileSizeEx` (else `ExitProcess(66)`), allocates `VirtualAlloc(total_arena_bytes)` into `r12`,
/// reads all `total_arena_bytes` via `ReadFile` loop, and closes the file handle (`CloseHandle`).
pub(crate) fn emit_win_columnar_arena_loader(
    code: &mut Vec<u8>,
    total_arena_bytes: u64,
    sink: &mut WinStubPatchSink<'_>,
) -> Result<(), AotError> {
    // Save rbp (already set to 32B-aligned frame base), allocate temporary aligned call area on stack.
    // We can safely push rbx/rsi/rdi (or allocate 128B below rsp, preserving rbp!).
    code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x70]); // sub rsp, 112 (rbp is still valid; frame is above rsp)
                                                       // Align rsp to 16B inside scratch using r15 as saved rsp (r15 is free in columnar prologue!).
    mov_rr(code, R15, RSP);
    code.extend_from_slice(&[0x48, 0x83, 0xE4, 0xF0]);
    code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x60]); // sub rsp, 96: [0..56) shadow+args, [64] argc, [72] file_size, [80] nread, [88] argv_w

    // 1. GetCommandLineW + CommandLineToArgvW -> verify argc >= 2 else exit(64).
    sink.call_iat_raw(code, WinImportKind::GetCommandLineW);
    mov_rr(code, RCX, RAX);
    lea_rsp(code, RDX, 64);
    sink.call_iat_raw(code, WinImportKind::CommandLineToArgvW);
    code.extend_from_slice(&[0x48, 0x85, 0xC0, 0x75, 0x0C]); // test rax, rax; jnz +12
    sink.trap_exit(code, 64, false);
    store_rsp_q(code, 88, RAX);
    code.extend_from_slice(&[0x83, 0x7C, 0x24, 64, 2, 0x7D, 0x0C]); // cmp dword [rsp+64], 2; jge +12
    sink.trap_exit(code, 64, false);

    // 2. CreateFileW(argv_w[1], GENERIC_READ, FILE_SHARE_ALL, NULL, OPEN_EXISTING=3, NORMAL, NULL) -> r13
    code.extend_from_slice(&[0x48, 0x8B, 0x48, 8]); // rcx = argv_w[1]
    mov_r32_imm32(code, RDX, WIN_GENERIC_READ);
    mov_r32_imm32(code, R8, WIN_FILE_SHARE_ALL);
    mov_r32_imm32(code, R9, 0);
    mov_r32_imm32(code, RAX, 3);
    store_rsp_q(code, 32, RAX);
    mov_r32_imm32(code, RAX, WIN_FILE_ATTRIBUTE_NORMAL);
    store_rsp_q(code, 40, RAX);
    mov_r32_imm32(code, RAX, 0);
    store_rsp_q(code, 48, RAX);
    sink.call_iat_raw(code, WinImportKind::CreateFileW);
    code.extend_from_slice(&[0x48, 0x83, 0xF8, 0xFF, 0x75, 0x0C]);
    sink.trap_exit(code, 66, false);
    mov_rr(code, R13, RAX); // file handle

    // 3. GetFileSizeEx(r13, &[rsp+72]) -> verify >= total_arena_bytes else exit(66).
    mov_rr(code, RCX, R13);
    lea_rsp(code, RDX, 72);
    sink.call_iat_raw(code, WinImportKind::GetFileSizeEx);
    code.extend_from_slice(&[0x85, 0xC0, 0x75, 0x0C]);
    sink.trap_exit(code, 66, false);
    load_rsp_q(code, RAX, 72);
    mov_r64_imm64(code, RCX, total_arena_bytes);
    code.extend_from_slice(&[0x48, 0x39, 0xC8, 0x73, 0x0C]); // cmp rax, total_arena_bytes; jae +12
    sink.trap_exit(code, 66, false);

    // 4. VirtualAlloc(NULL, total_arena_bytes, MEM_COMMIT|MEM_RESERVE, PAGE_READWRITE) -> r12.
    mov_r32_imm32(code, RCX, 0);
    mov_r64_imm64(code, RDX, total_arena_bytes);
    mov_r32_imm32(code, R8, WIN_MEM_COMMIT_RESERVE);
    mov_r32_imm32(code, R9, WIN_PAGE_READWRITE);
    sink.call_iat_raw(code, WinImportKind::VirtualAlloc);
    code.extend_from_slice(&[0x48, 0x85, 0xC0, 0x75, 0x0C]);
    sink.trap_exit(code, 66, false);
    mov_rr(code, R12, RAX);

    // 5. ReadFile loop reading exact `total_arena_bytes` into r12 (using rbx = offset, r14 = total).
    mov_r32_imm32(code, RBX, 0);
    mov_r64_imm64(code, R14, total_arena_bytes);
    let rd_lp = code.len();
    code.extend_from_slice(&[0x4C, 0x39, 0xF3, 0x0F, 0x83, 0, 0, 0, 0]); // cmp rbx, r14; jae rd_done
    let rd_done_patch = code.len() - 4;
    mov_rr(code, RCX, R13);
    // rdx = r12 + rbx
    mov_rr(code, RDX, R12);
    code.extend_from_slice(&[0x48, 0x01, 0xDA]);
    // r8 = min(r14 - rbx, 0x7FFF_0000)
    mov_rr(code, R8, R14);
    code.extend_from_slice(&[0x49, 0x29, 0xD8]);
    code.extend_from_slice(&[
        0x49, 0x81, 0xF8, 0x00, 0x00, 0xFF, 0x7F, 0x76, 0x06, 0x41, 0xB8, 0x00, 0x00, 0xFF, 0x7F,
    ]);
    lea_rsp(code, R9, 80);
    code.extend_from_slice(&[0xC7, 0x44, 0x24, 80, 0, 0, 0, 0]);
    code.extend_from_slice(&[0x48, 0xC7, 0x44, 0x24, 32, 0, 0, 0, 0]);
    sink.call_iat_raw(code, WinImportKind::ReadFile);
    code.extend_from_slice(&[0x85, 0xC0, 0x75, 0x0C]);
    sink.trap_exit(code, 66, false);
    code.extend_from_slice(&[0x8B, 0x44, 0x24, 80, 0x85, 0xC0, 0x75, 0x0C]);
    sink.trap_exit(code, 66, false);
    code.extend_from_slice(&[0x48, 0x01, 0xC3, 0xE9, 0, 0, 0, 0]);
    let rd_back = code.len() - 4;
    patch_rel32(code, rd_back, rd_lp)?;
    let rd_done_pos = code.len();
    patch_rel32(code, rd_done_patch, rd_done_pos)?;

    // 6. CloseHandle(r13), LocalFree(argv_w), restore rsp.
    mov_rr(code, RCX, R13);
    sink.call_iat_raw(code, WinImportKind::CloseHandle);
    load_rsp_q(code, RCX, 88);
    sink.call_iat_raw(code, WinImportKind::LocalFree);
    mov_rr(code, RSP, R15);
    code.extend_from_slice(&[0x48, 0x83, 0xC4, 0x70]);
    Ok(())
}

/// Emits the Windows `PE32+` columnar `.exe` epilogue writing the 8-byte `f64` at `[rbp - 72]`
/// to `GetStdHandle(STD_OUTPUT_HANDLE)` via `WriteFile` and exiting `ExitProcess(0)`.
pub(crate) fn emit_win_columnar_stdout_exit(code: &mut Vec<u8>, sink: &mut WinStubPatchSink<'_>) {
    code.extend_from_slice(&[0x48, 0x8D, 0x75, 0xB8]); // lea rsi, [rbp - 72]
    mov_r32_imm32(code, RDX, 8);
    sink.call_helper(code, WinHelperStubKind::StdoutWriteAll);
    sink.trap_exit(code, 0, false);
}
