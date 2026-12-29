//! Linux `io_uring` batched/fixed-buffer runtime backend for `x86_64` and `AArch64` AOT binaries.
//!
//! Hidden completely beneath Rul's existing networking syscalls (`SysEpollCreate`, `SysEpollCtl`,
//! `SysEpollWait`, `SysRead`, `SysWrite`, `SysClose`, `SysExit`) with zero new opcodes, zero `.rl`
//! format changes, zero verifier changes, and automatic fail-safe fallback to standard `epoll`
//! whenever `RUL_IO_URING=0|off|false` is set or kernel setup fails (`-EPERM`, `-ENOSYS`, missing
//! `IORING_FEAT_SINGLE_MMAP | IORING_FEAT_EXT_ARG`, or restricted sandbox/seccomp).

use crate::aot::{AotError, SC_INIT_RSP_OFF, SC_SHARED_ZERO_ARGC_OFF, SC_VFD_BASE_OFF};

// =========================================================================
// Linux io_uring UAPI & Runtime Layout Constants (shared x86_64 & AArch64)
// =========================================================================

/// Linux `io_uring_setup(2)` syscall number (`x86_64` & `AArch64`).
pub(crate) const SYS_IO_URING_SETUP: u32 = 425;
/// Linux `io_uring_enter(2)` syscall number (`x86_64` & `AArch64`).
pub(crate) const SYS_IO_URING_ENTER: u32 = 426;
/// Linux `io_uring_register(2)` syscall number (`x86_64` & `AArch64`).
pub(crate) const SYS_IO_URING_REGISTER: u32 = 427;

/// VFD `tag_flags` bit 11: accepted/created socket has `SOCK_NONBLOCK`.
pub(crate) const VFD_SOCK_NONBLOCK_BIT: u8 = 11;
/// VFD `tag_flags` bit 12: socket was returned by `SysAccept` (already TCP-connected).
pub(crate) const VFD_SOCK_ACCEPTED_BIT: u8 = 12;
/// Bitmask for `VFD_SOCK_NONBLOCK_BIT`.
pub(crate) const VFD_SOCK_NONBLOCK: u32 = 1 << VFD_SOCK_NONBLOCK_BIT;
/// Bitmask for `VFD_SOCK_ACCEPTED_BIT`.
pub(crate) const VFD_SOCK_ACCEPTED: u32 = 1 << VFD_SOCK_ACCEPTED_BIT;
/// Combined mask identifying an accepted non-blocking TCP client socket eligible for buffered I/O.
const VFD_ACCEPTED_NONBLOCK_MASK: u32 = VFD_SOCK_NONBLOCK | VFD_SOCK_ACCEPTED;

/// Sentinel returned by `IoUringCtl`/`IoUringWait`/`IoUringRead`/`IoUringWrite` meaning
/// "not handled by `io_uring` — fall through to standard `epoll`/syscall path".
pub(crate) const IOURING_FALLTHROUGH: u64 = i64::MIN.cast_unsigned();

// Linux io_uring_params / SQE / CQE constants (verified against <linux/io_uring.h>)
const IORING_SETUP_CQSIZE: u32 = 1 << 3;
const IORING_FEAT_SINGLE_MMAP: u32 = 1 << 0;
const IORING_FEAT_EXT_ARG: u32 = 1 << 8;
const IORING_FEAT_REQUIRED: u32 = IORING_FEAT_SINGLE_MMAP | IORING_FEAT_EXT_ARG;
const IORING_ENTER_GETEVENTS: u32 = 1 << 0;
const IORING_ENTER_EXT_ARG: u32 = 1 << 3;
const IORING_REGISTER_BUFFERS: u32 = 0;

const IORING_OFF_SQ_RING: u64 = 0;
const IORING_OFF_SQES: u64 = 0x1000_0000;

const IORING_OP_READ_FIXED: u8 = 4;
const IORING_OP_POLL_ADD: u8 = 6;
const IORING_OP_ASYNC_CANCEL: u8 = 14;
const IORING_OP_SEND: u8 = 26;
const IORING_OP_RECV: u8 = 27;

// `MSG_NOSIGNAL (0x4000) | MSG_DONTWAIT (0x40)` for non-blocking, SIGPIPE-safe deferred sends.
const MSG_NOSIGNAL_DONTWAIT: u32 = 0x4040;
const LINUX_MADV_NOHUGEPAGE: u32 = 15;
const LINUX_F_DUPFD_CLOEXEC: u32 = 1030;

// Ring & fixed-buffer pool sizing (~1.07 MiB total per active epfd -> Peak VmHWM < 10 MiB)
const IORING_SQ_ENTRIES: u32 = 256;
const IORING_CQ_ENTRIES: u32 = 512;
const IORING_SQ_FLUSH_THRESH: u32 = 192;
const IORING_SLOT_BYTES: u32 = 4096;
const IORING_SLOT_SHIFT: u8 = 12;
const IORING_RD_POOL_BYTES: u32 = 128 * IORING_SLOT_BYTES; // 512 KiB

// Shared VFD header fields stored in the unused `vfd_table[0..3]` slots (24 bytes at `[vfd_base + 0..24)`):
const VFD_HDR_GLOBAL_PTR_OFF: i32 = 0; // u64 *IoUringGlobal (0 until first io_uring epfd)
const VFD_HDR_GLOBAL_LOCK_OFF: i32 = 8; // u32 spinlock for lazy IoUringGlobal creation
const VFD_HDR_ENV_STATE_OFF: i32 = 12; // u32: 0=unprobed, 1=enabled, 2=disabled by RUL_IO_URING
const VFD_HDR_WR_PENDING_OFF: i32 = 16; // u32 atomic count of unsubmitted SEND SQEs across all rings

// `IoUringGlobal` layout (16 KiB, MADV_NOHUGEPAGE):
const GLOBAL_MMAP_BYTES: u32 = 16384;
const GLOBAL_EP_INST_OFF: i32 = 0; // [u64; 1024] epfd -> *IoUringInst
const GLOBAL_FD_OWNER_OFF: i32 = 8192; // [u64; 1024] target vfd -> *IoUringInst

// `IoUringInst` layout (1,122,304 bytes = 0x112000, MADV_NOHUGEPAGE):
const INST_RING_FD_OFF: i32 = 0; // i32
const INST_LOCK_OFF: i32 = 4; // u32 spinlock
const INST_SQ_RING_PTR_OFF: i32 = 8; // u64
const INST_SQ_RING_SZ_OFF: i32 = 16; // u64
const INST_SQES_PTR_OFF: i32 = 24; // u64
const INST_SQES_SZ_OFF: i32 = 32; // u64
const INST_SQ_HEAD_PTR_OFF: i32 = 40; // u64
const INST_SQ_TAIL_PTR_OFF: i32 = 48; // u64
const INST_SQ_MASK_OFF: i32 = 56; // u32
const INST_SQ_ENTRIES_OFF: i32 = 60; // u32
const INST_SQ_ARRAY_PTR_OFF: i32 = 64; // u64
const INST_CQ_HEAD_PTR_OFF: i32 = 72; // u64
const INST_CQ_TAIL_PTR_OFF: i32 = 80; // u64
const INST_CQ_MASK_OFF: i32 = 88; // u32
const INST_CQ_ENTRIES_OFF: i32 = 92; // u32
const INST_CQES_PTR_OFF: i32 = 96; // u64
const INST_SQ_PENDING_OFF: i32 = 104; // u32
const INST_FEATURES_OFF: i32 = 108; // u32
const INST_RD_FREE_BM0_OFF: i32 = 112; // u64
const INST_RD_FREE_BM1_OFF: i32 = 120; // u64
const INST_WR_FREE_BM0_OFF: i32 = 128; // u64
const INST_WR_FREE_BM1_OFF: i32 = 136; // u64
const INST_HAS_FIXED_BUFS_OFF: i32 = 144; // u32
const INST_TOTAL_INFLIGHT_OFF: i32 = 148; // u32
const INST_READY_HEAD_OFF: i32 = 152; // u32
const INST_READY_TAIL_OFF: i32 = 156; // u32
const INST_REARM_HEAD_OFF: i32 = 160; // u32
const INST_REARM_TAIL_OFF: i32 = 164; // u32
const INST_GEN_COUNTER_OFF: i32 = 168; // u32
const INST_WR_PENDING_OFF: i32 = 172; // u32
const INST_SQ_TAIL_SHADOW_OFF: i32 = 180; // u32
const INST_AUX_EPFD_OFF: i32 = 184; // i32 (-1 = uncreated, >= 0 = lazy aux epoll fd for pre-7.x POLL_ADD EPOLLRDHUP quirk)
const INST_AUX_POLL_INFLIGHT_OFF: i32 = 188; // u32 (0/1: POLL_ADD(aux_epfd, POLLIN) inflight)
const INST_AUX_COUNT_OFF: i32 = 192; // u32 (active FDF_AUX_POLL_OUT members in aux_epfd)
const INST_IOVEC_OFF: i32 = 232; // 16B iovec scratch during setup
const INST_PARAMS_OFF: i32 = 256; // 128B io_uring_params scratch during setup
const INST_AUX_EV_BUF_OFF: i32 = 512; // 256B scratch for 16 epoll_event structs (512..768)

const INST_READY_Q_OFF: i32 = 2048; // [u16; 1024] = 2048B (2048..4096)
const INST_REARM_Q_OFF: i32 = 4096; // [u16; 1024] = 2048B (4096..6144)
const INST_ENTRIES_OFF: i32 = 8192; // [FdEntry; 1024] = 65536B (8192..73728)
const INST_RD_POOL_OFF: i32 = 73728; // 512 KiB (0x12000..0x92000)
const INST_WR_POOL_OFF: i32 = 598016; // 512 KiB (0x92000..0x112000)
const INST_MMAP_BYTES: u32 = 1_122_304; // 0x112000 (~1.07 MiB)

// `FdEntry` layout (64 bytes per VFD, stride = 1 << 6):
const FDE_TOKEN_OFF: i32 = 0; // u64
const FDE_OS_FD_OFF: i32 = 8; // i32
const FDE_REG_EVENTS_OFF: i32 = 12; // u32 (bit 31 = REGISTERED, low bits = EPOLLIN..EPOLLHUP)
const FDE_READY_EVENTS_OFF: i32 = 16; // u32
const FDE_FLAGS_OFF: i32 = 20; // u32
const FDE_RD_SLOT_OFF: i32 = 24; // i16 (-1 = none, 0..127)
const FDE_WR_SLOT_OFF: i32 = 26; // i16 (-1 = none, 0..127)
const FDE_RD_OFF_OFF: i32 = 28; // u16
const FDE_RD_LEN_OFF: i32 = 30; // u16
const FDE_WR_OFF_OFF: i32 = 32; // u16
const FDE_WR_LEN_OFF: i32 = 34; // u16
const FDE_RD_ERR_OFF: i32 = 36; // i32
const FDE_WR_ERR_OFF: i32 = 40; // i32
const FDE_RD_UD_GEN_OFF: i32 = 48; // u32
const FDE_WR_UD_GEN_OFF: i32 = 52; // u32
const FDE_PIN_UD_GEN_OFF: i32 = 56; // u32
const FDE_POUT_UD_GEN_OFF: i32 = 60; // u32

const FDE_REG_REGISTERED: u32 = 0x8000_0000;

const FDF_CAN_BUF_IO: u32 = 1 << 0;
const FDF_IN_READY_Q: u32 = 1 << 1;
const FDF_RD_INFLIGHT: u32 = 1 << 2;
const FDF_RD_EOF: u32 = 1 << 3;
const FDF_WR_INFLIGHT: u32 = 1 << 4;
const FDF_POLL_IN_INFLIGHT: u32 = 1 << 5;
const FDF_POLL_OUT_INFLIGHT: u32 = 1 << 6;
const FDF_CLOSING: u32 = 1 << 7;
const FDF_IN_REARM_Q: u32 = 1 << 8;
const FDF_NEED_REARM_POLL_IN: u32 = 1 << 9;
const FDF_NEED_REARM_POLL_OUT: u32 = 1 << 10;
const FDF_WR_WAITING_POLLOUT: u32 = 1 << 11;
const FDF_AUX_POLL_OUT: u32 = 1 << 12;
const FDF_PEER_RDHUP: u32 = 1 << 13;
const FDF_ANY_INFLIGHT: u32 =
    FDF_RD_INFLIGHT | FDF_WR_INFLIGHT | FDF_POLL_IN_INFLIGHT | FDF_POLL_OUT_INFLIGHT;

// `user_data` operation kind tags (bits 16..23):
const UD_OP_READ: u32 = 1;
const UD_OP_WRITE: u32 = 2;
const UD_OP_POLL_IN: u32 = 3;
const UD_OP_POLL_OUT: u32 = 4;
const UD_OP_CANCEL: u32 = 5;
const UD_OP_AUX_EPOLL: u32 = 6;

const VFD_KIND_MASK: u32 = 0x0F;
const VFD_KIND_SOCKET: u32 = 2;
const VFD_KIND_EPOLL: u32 = 3;
const VFD_KIND_EVENTFD: u32 = 4;
const VFD_SOCK_DGRAM: u32 = 0x80;

// Compile-time layout sanity proofs
const _IO_URING_LAYOUT_PROOF: [(); 1] = [(); (INST_PARAMS_OFF + 128 <= INST_AUX_EV_BUF_OFF
    && INST_AUX_EV_BUF_OFF + 256 <= INST_READY_Q_OFF
    && INST_READY_Q_OFF + 2048 == INST_REARM_Q_OFF
    && INST_REARM_Q_OFF + 2048 <= INST_ENTRIES_OFF
    && INST_ENTRIES_OFF + 1024 * 64 == INST_RD_POOL_OFF
    && INST_RD_POOL_OFF + IORING_RD_POOL_BYTES as i32 == INST_WR_POOL_OFF
    && INST_WR_POOL_OFF + (128 * IORING_SLOT_BYTES) as i32 == INST_MMAP_BYTES as i32
    && (INST_RD_POOL_OFF & 4095) == 0
    && (INST_WR_POOL_OFF & 4095) == 0
    && (INST_MMAP_BYTES & 4095) == 0) as usize];

/// Offsets of the 7 public `io_uring` runtime helper stubs inside `.text`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct IoUringStubOffsets {
    pub(crate) create: usize,
    pub(crate) ctl: usize,
    pub(crate) wait: usize,
    pub(crate) read: usize,
    pub(crate) write: usize,
    pub(crate) close: usize,
    pub(crate) flush_all: usize,
}

// =========================================================================
// Part 1: Compact x86_64 Mini-Assembler (`X64Buf`)
// =========================================================================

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
const R10: u8 = 10;
const R11: u8 = 11;
const R12: u8 = 12;
const R13: u8 = 13;
const R14: u8 = 14;
const R15: u8 = 15;

#[derive(Clone, Copy)]
#[repr(u8)]
enum Jcc {
    Je = 0x84,
    Jne = 0x85,
    Jb = 0x82,
    Jae = 0x83,
    Jbe = 0x86,
    Ja = 0x87,
    Js = 0x88,
    Jns = 0x89,
    Jl = 0x8C,
    Jge = 0x8D,
    Jle = 0x8E,
    Jg = 0x8F,
}

struct X64Buf<'a> {
    code: &'a mut Vec<u8>,
}

impl<'a> X64Buf<'a> {
    fn new(code: &'a mut Vec<u8>) -> Self {
        Self { code }
    }

    #[inline]
    fn pos(&self) -> usize {
        self.code.len()
    }

    #[inline]
    fn align16(&mut self) {
        while (self.code.len() & 15) != 0 {
            self.code.push(0x90);
        }
    }

    #[inline]
    fn rex(&mut self, w: bool, r: u8, x: u8, b: u8) {
        let byte = 0x40 | if w { 0x08 } else { 0 } | ((r >> 3) << 2) | ((x >> 3) << 1) | (b >> 3);
        if byte != 0x40 {
            self.code.push(byte);
        }
    }

    #[inline]
    fn modrm_mem(&mut self, reg: u8, base: u8, disp: i32) {
        let r = reg & 7;
        let b = base & 7;
        let need_sib = b == 4; // RSP or R12
        if disp == 0 && b != 5 {
            self.code.push((r << 3) | b);
            if need_sib {
                self.code.push(0x24);
            }
        } else if (-128..=127).contains(&disp) {
            self.code.push(0x40 | (r << 3) | b);
            if need_sib {
                self.code.push(0x24);
            }
            self.code.push(disp as u8);
        } else {
            self.code.push(0x80 | (r << 3) | b);
            if need_sib {
                self.code.push(0x24);
            }
            self.code.extend_from_slice(&disp.to_le_bytes());
        }
    }

    #[inline]
    fn modrm_sib(&mut self, reg: u8, base: u8, idx: u8, scale_shift: u8, disp: i32) {
        let r = reg & 7;
        let b = base & 7;
        let x = idx & 7;
        let sib = ((scale_shift & 3) << 6) | (x << 3) | b;
        if disp == 0 && b != 5 {
            self.code.push((r << 3) | 4);
            self.code.push(sib);
        } else if (-128..=127).contains(&disp) {
            self.code.push(0x40 | (r << 3) | 4);
            self.code.push(sib);
            self.code.push(disp as u8);
        } else {
            self.code.push(0x80 | (r << 3) | 4);
            self.code.push(sib);
            self.code.extend_from_slice(&disp.to_le_bytes());
        }
    }

    #[inline]
    fn push(&mut self, reg: u8) {
        if reg >= 8 {
            self.code.push(0x41);
        }
        self.code.push(0x50 | (reg & 7));
    }

    #[inline]
    fn pop(&mut self, reg: u8) {
        if reg >= 8 {
            self.code.push(0x41);
        }
        self.code.push(0x58 | (reg & 7));
    }

    #[inline]
    fn ret(&mut self) {
        self.code.push(0xC3);
    }

    #[inline]
    fn syscall(&mut self) {
        self.code.extend_from_slice(&[0x0F, 0x05]);
    }

    #[inline]
    fn pause(&mut self) {
        self.code.extend_from_slice(&[0xF3, 0x90]);
    }

    #[inline]
    fn rep_movsb(&mut self) {
        self.code.extend_from_slice(&[0xFC, 0xF3, 0xA4]);
    }

    #[inline]
    fn mov_rr(&mut self, dst: u8, src: u8) {
        if dst != src {
            self.rex(true, src, 0, dst);
            self.code.push(0x89);
            self.code.push(0xC0 | ((src & 7) << 3) | (dst & 7));
        }
    }

    #[inline]
    fn mov_rr32(&mut self, dst: u8, src: u8) {
        self.rex(false, src, 0, dst);
        self.code.push(0x89);
        self.code.push(0xC0 | ((src & 7) << 3) | (dst & 7));
    }

    #[inline]
    fn xor_rr32(&mut self, dst: u8, src: u8) {
        self.rex(false, src, 0, dst);
        self.code.push(0x31);
        self.code.push(0xC0 | ((src & 7) << 3) | (dst & 7));
    }

    #[inline]
    fn mov_ri32(&mut self, dst: u8, imm: u32) {
        if imm == 0 {
            self.xor_rr32(dst, dst);
            return;
        }
        if dst >= 8 {
            self.code.push(0x41);
        }
        self.code.push(0xB8 | (dst & 7));
        self.code.extend_from_slice(&imm.to_le_bytes());
    }

    #[inline]
    fn mov_ri64(&mut self, dst: u8, imm: u64) {
        if imm <= u64::from(u32::MAX) {
            self.mov_ri32(dst, imm as u32);
            return;
        }
        self.rex(true, 0, 0, dst);
        self.code.push(0xB8 | (dst & 7));
        self.code.extend_from_slice(&imm.to_le_bytes());
    }

    #[inline]
    fn mov_rm64(&mut self, dst: u8, base: u8, disp: i32) {
        self.rex(true, dst, 0, base);
        self.code.push(0x8B);
        self.modrm_mem(dst, base, disp);
    }

    #[inline]
    fn mov_mr64(&mut self, base: u8, disp: i32, src: u8) {
        self.rex(true, src, 0, base);
        self.code.push(0x89);
        self.modrm_mem(src, base, disp);
    }

    #[inline]
    fn mov_rm32(&mut self, dst: u8, base: u8, disp: i32) {
        self.rex(false, dst, 0, base);
        self.code.push(0x8B);
        self.modrm_mem(dst, base, disp);
    }

    #[inline]
    fn mov_mr32(&mut self, base: u8, disp: i32, src: u8) {
        self.rex(false, src, 0, base);
        self.code.push(0x89);
        self.modrm_mem(src, base, disp);
    }

    #[inline]
    fn mov_mi32(&mut self, base: u8, disp: i32, imm: u32) {
        self.rex(false, 0, 0, base);
        self.code.push(0xC7);
        self.modrm_mem(0, base, disp);
        self.code.extend_from_slice(&imm.to_le_bytes());
    }

    #[inline]
    fn movsx_rm32(&mut self, dst: u8, base: u8, disp: i32) {
        self.rex(true, dst, 0, base);
        self.code.push(0x63);
        self.modrm_mem(dst, base, disp);
    }

    #[inline]
    fn movsx_rm16(&mut self, dst: u8, base: u8, disp: i32) {
        self.rex(true, dst, 0, base);
        self.code.extend_from_slice(&[0x0F, 0xBF]);
        self.modrm_mem(dst, base, disp);
    }

    #[inline]
    fn movzx_rm16(&mut self, dst: u8, base: u8, disp: i32) {
        self.rex(false, dst, 0, base);
        self.code.extend_from_slice(&[0x0F, 0xB7]);
        self.modrm_mem(dst, base, disp);
    }

    #[inline]
    fn mov_mr16(&mut self, base: u8, disp: i32, src: u8) {
        self.code.push(0x66);
        self.rex(false, src, 0, base);
        self.code.push(0x89);
        self.modrm_mem(src, base, disp);
    }

    #[inline]
    fn movzx_rm8(&mut self, dst: u8, base: u8, disp: i32) {
        self.rex(false, dst, 0, base);
        self.code.extend_from_slice(&[0x0F, 0xB6]);
        self.modrm_mem(dst, base, disp);
    }

    #[inline]
    fn mov_mi8(&mut self, base: u8, disp: i32, imm: u8) {
        self.rex(false, 0, 0, base);
        self.code.push(0xC6);
        self.modrm_mem(0, base, disp);
        self.code.push(imm);
    }

    #[inline]
    fn mov_rm64_sib(&mut self, dst: u8, base: u8, idx: u8, scale_shift: u8, disp: i32) {
        self.rex(true, dst, idx, base);
        self.code.push(0x8B);
        self.modrm_sib(dst, base, idx, scale_shift, disp);
    }

    #[inline]
    fn mov_mr64_sib(&mut self, base: u8, idx: u8, scale_shift: u8, disp: i32, src: u8) {
        self.rex(true, src, idx, base);
        self.code.push(0x89);
        self.modrm_sib(src, base, idx, scale_shift, disp);
    }

    #[inline]
    fn mov_mr32_sib(&mut self, base: u8, idx: u8, scale_shift: u8, disp: i32, src: u8) {
        self.rex(false, src, idx, base);
        self.code.push(0x89);
        self.modrm_sib(src, base, idx, scale_shift, disp);
    }

    #[inline]
    fn movzx_rm16_sib(&mut self, dst: u8, base: u8, idx: u8, scale_shift: u8, disp: i32) {
        self.rex(false, dst, idx, base);
        self.code.extend_from_slice(&[0x0F, 0xB7]);
        self.modrm_sib(dst, base, idx, scale_shift, disp);
    }

    #[inline]
    fn mov_mr16_sib(&mut self, base: u8, idx: u8, scale_shift: u8, disp: i32, src: u8) {
        self.code.push(0x66);
        self.rex(false, src, idx, base);
        self.code.push(0x89);
        self.modrm_sib(src, base, idx, scale_shift, disp);
    }

    #[inline]
    fn lea_disp(&mut self, dst: u8, base: u8, disp: i32) {
        self.rex(true, dst, 0, base);
        self.code.push(0x8D);
        self.modrm_mem(dst, base, disp);
    }

    #[inline]
    fn lea_sib(&mut self, dst: u8, base: u8, idx: u8, scale_shift: u8, disp: i32) {
        self.rex(true, dst, idx, base);
        self.code.push(0x8D);
        self.modrm_sib(dst, base, idx, scale_shift, disp);
    }

    #[inline]
    fn alu64_rr(&mut self, op: u8, dst: u8, src: u8) {
        // op: 0x01=ADD, 0x29=SUB, 0x21=AND, 0x09=OR, 0x39=CMP, 0x85=TEST
        self.rex(true, src, 0, dst);
        self.code.push(op);
        self.code.push(0xC0 | ((src & 7) << 3) | (dst & 7));
    }

    #[inline]
    fn alu32_rr(&mut self, op: u8, dst: u8, src: u8) {
        self.rex(false, src, 0, dst);
        self.code.push(op);
        self.code.push(0xC0 | ((src & 7) << 3) | (dst & 7));
    }

    #[inline]
    fn alu64_ri(&mut self, ext: u8, dst: u8, imm: i32) {
        // ext: 0=ADD, 1=OR, 4=AND, 5=SUB, 7=CMP
        self.rex(true, 0, 0, dst);
        if (-128..=127).contains(&imm) {
            self.code.push(0x83);
            self.code.push(0xC0 | ((ext & 7) << 3) | (dst & 7));
            self.code.push(imm as u8);
        } else {
            self.code.push(0x81);
            self.code.push(0xC0 | ((ext & 7) << 3) | (dst & 7));
            self.code.extend_from_slice(&imm.to_le_bytes());
        }
    }

    #[inline]
    fn alu32_ri(&mut self, ext: u8, dst: u8, imm: i32) {
        self.rex(false, 0, 0, dst);
        if (-128..=127).contains(&imm) {
            self.code.push(0x83);
            self.code.push(0xC0 | ((ext & 7) << 3) | (dst & 7));
            self.code.push(imm as u8);
        } else {
            self.code.push(0x81);
            self.code.push(0xC0 | ((ext & 7) << 3) | (dst & 7));
            self.code.extend_from_slice(&imm.to_le_bytes());
        }
    }

    #[inline]
    fn test32_ri(&mut self, dst: u8, imm: u32) {
        self.rex(false, 0, 0, dst);
        self.code.push(0xF7);
        self.code.push(0xC0 | (dst & 7));
        self.code.extend_from_slice(&imm.to_le_bytes());
    }

    #[inline]
    fn shl64_ri(&mut self, dst: u8, shift: u8) {
        self.rex(true, 0, 0, dst);
        self.code.push(0xC1);
        self.code.push(0xE0 | (dst & 7));
        self.code.push(shift & 63);
    }

    #[inline]
    fn shr64_ri(&mut self, dst: u8, shift: u8) {
        self.rex(true, 0, 0, dst);
        self.code.push(0xC1);
        self.code.push(0xE8 | (dst & 7));
        self.code.push(shift & 63);
    }

    #[inline]
    fn bsf64(&mut self, dst: u8, src: u8) {
        self.rex(true, dst, 0, src);
        self.code.extend_from_slice(&[0x0F, 0xBC]);
        self.code.push(0xC0 | ((dst & 7) << 3) | (src & 7));
    }

    #[inline]
    fn btr64_mr(&mut self, base: u8, disp: i32, bit_reg: u8) {
        self.rex(true, bit_reg, 0, base);
        self.code.extend_from_slice(&[0x0F, 0xB3]);
        self.modrm_mem(bit_reg, base, disp);
    }

    #[inline]
    fn bts64_mr(&mut self, base: u8, disp: i32, bit_reg: u8) {
        self.rex(true, bit_reg, 0, base);
        self.code.extend_from_slice(&[0x0F, 0xAB]);
        self.modrm_mem(bit_reg, base, disp);
    }

    /// `lock cmpxchg dword ptr [base + disp], src` (compares against `eax`, swaps with `src`).
    #[inline]
    fn lock_cmpxchg32(&mut self, base: u8, disp: i32, src: u8) {
        self.code.push(0xF0);
        self.rex(false, src, 0, base);
        self.code.extend_from_slice(&[0x0F, 0xB1]);
        self.modrm_mem(src, base, disp);
    }

    /// `lock cmpxchg qword ptr [base + disp], src` (compares against `rax`, swaps with `src`).
    #[inline]
    fn lock_cmpxchg64(&mut self, base: u8, disp: i32, src: u8) {
        self.code.push(0xF0);
        self.rex(true, src, 0, base);
        self.code.extend_from_slice(&[0x0F, 0xB1]);
        self.modrm_mem(src, base, disp);
    }

    /// `lock xadd dword ptr [base + disp], src`.
    #[inline]
    fn lock_xadd32(&mut self, base: u8, disp: i32, src: u8) {
        self.code.push(0xF0);
        self.rex(false, src, 0, base);
        self.code.extend_from_slice(&[0x0F, 0xC1]);
        self.modrm_mem(src, base, disp);
    }

    #[inline]
    fn div64_r(&mut self, divisor: u8) {
        // Unsigned divide rdx:rax / divisor -> rax=quot, rdx=rem
        self.rex(true, 0, 0, divisor);
        self.code.push(0xF7);
        self.code.push(0xF0 | (divisor & 7));
    }

    #[inline]
    fn imul64_ri(&mut self, dst: u8, src: u8, imm: i32) {
        self.rex(true, dst, 0, src);
        self.code.push(0x69);
        self.code.push(0xC0 | ((dst & 7) << 3) | (src & 7));
        self.code.extend_from_slice(&imm.to_le_bytes());
    }

    #[inline]
    fn jmp_fwd(&mut self) -> usize {
        self.code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
        self.code.len() - 4
    }

    #[inline]
    fn jcc_fwd(&mut self, cc: Jcc) -> usize {
        self.code.extend_from_slice(&[0x0F, cc as u8, 0, 0, 0, 0]);
        self.code.len() - 4
    }

    #[inline]
    fn call_fwd(&mut self) -> usize {
        self.code.extend_from_slice(&[0xE8, 0, 0, 0, 0]);
        self.code.len() - 4
    }

    fn jmp_to(&mut self, target: usize) -> Result<(), AotError> {
        let p = self.jmp_fwd();
        self.patch(p, target)
    }

    fn jcc_to(&mut self, cc: Jcc, target: usize) -> Result<(), AotError> {
        let p = self.jcc_fwd(cc);
        self.patch(p, target)
    }

    fn call_to(&mut self, target: usize) -> Result<(), AotError> {
        let p = self.call_fwd();
        self.patch(p, target)
    }

    fn patch(&mut self, patch_pos: usize, target: usize) -> Result<(), AotError> {
        let next = patch_pos.checked_add(4).ok_or(AotError::UnsupportedGraph(
            "io_uring branch relocation overflow",
        ))?;
        let disp = (target as isize).wrapping_sub(next as isize);
        let disp32 = i32::try_from(disp)
            .map_err(|_err| AotError::UnsupportedGraph("io_uring branch relocation overflow"))?;
        let slot = self
            .code
            .get_mut(patch_pos..next)
            .ok_or(AotError::UnsupportedGraph(
                "io_uring branch relocation overflow",
            ))?;
        slot.copy_from_slice(&disp32.to_le_bytes());
        Ok(())
    }

    fn patch_all(&mut self, list: &[usize], target: usize) -> Result<(), AotError> {
        for &p in list {
            self.patch(p, target)?;
        }
        Ok(())
    }

    /// Emits `lea dst, [inst + INST_ENTRIES_OFF + (vfd << 6)]`. Clobbers `tmp`.
    fn lea_fde(&mut self, dst: u8, inst: u8, vfd: u8, tmp: u8) {
        self.mov_rr(tmp, vfd);
        self.shl64_ri(tmp, 6);
        self.lea_sib(dst, inst, tmp, 0, INST_ENTRIES_OFF);
    }

    /// Emits `mmap(NULL, len, PROT_READ|PROT_WRITE, MAP_PRIVATE|MAP_ANONYMOUS, -1, 0)` + `madvise(MADV_NOHUGEPAGE)`.
    /// Input: `rsi` = byte length. Output: `rax` = mapped ptr or negative errno (`rax >= -4095`).
    fn emit_mmap_anon_nohuge(&mut self) -> Result<(), AotError> {
        self.xor_rr32(RDI, RDI);
        self.mov_ri32(RDX, 3); // PROT_READ | PROT_WRITE
        self.mov_ri32(R10, 0x22); // MAP_PRIVATE | MAP_ANONYMOUS
        self.mov_ri64(R8, u64::MAX); // fd = -1
        self.xor_rr32(R9, R9); // off = 0
        self.mov_ri32(RAX, 9); // SYS_mmap
        self.syscall();
        self.mov_ri64(RCX, (-4095_i64).cast_unsigned());
        self.alu64_rr(0x39, RAX, RCX); // cmp rax, -4095
        let fail = self.jcc_fwd(Jcc::Jae);
        // Best-effort madvise(rax, rsi, MADV_NOHUGEPAGE)
        self.mov_rr(RDI, RAX);
        self.mov_ri32(RDX, LINUX_MADV_NOHUGEPAGE);
        self.mov_ri32(RAX, 28); // SYS_madvise
        self.syscall();
        self.mov_rr(RAX, RDI);
        let done = self.pos();
        self.patch(fail, done)?;
        Ok(())
    }
}

/// Core ring & bitmap helper offsets inside the x86_64 `io_uring` bundle.
struct X64CoreHelpers {
    lock_inst: usize,
    unlock_inst: usize,
    flush_sq: usize,
    alloc_sqe: usize,
    enqueue_ready: usize,
    enqueue_rearm: usize,
    alloc_rd_slot: usize,
    free_rd_slot: usize,
    alloc_wr_slot: usize,
    free_wr_slot: usize,
}

/// Internal helper offsets inside the x86_64 `io_uring` bundle.
struct X64Helpers {
    lock_inst: usize,
    unlock_inst: usize,
    flush_sq: usize,
    alloc_sqe: usize,
    enqueue_ready: usize,
    enqueue_rearm: usize,
    free_rd_slot: usize,
    alloc_wr_slot: usize,
    free_wr_slot: usize,
    queue_poll_in: usize,
    queue_poll_out: usize,
    queue_read: usize,
    queue_send: usize,
    reap_cqes: usize,
    cancel_and_drain: usize,
    probe_env: usize,
    flush_all: usize,
}

/// Emits the complete Linux `x86_64` `io_uring` runtime helper bundle into `code`
/// and returns the entry offsets of the 7 public hooks.
pub(crate) fn emit_x86_64_io_uring_bundle(
    code: &mut Vec<u8>,
) -> Result<IoUringStubOffsets, AotError> {
    let mut a = X64Buf::new(code);
    let c = emit_x64_core_helpers(&mut a)?;
    let (queue_poll_in, queue_poll_out, queue_read, queue_send) = emit_x64_op_helpers(&mut a, &c)?;
    let reap_cqes = emit_x64_reap_cqes(&mut a, &c, queue_poll_in, queue_poll_out, queue_send)?;
    let (cancel_and_drain, probe_env, flush_all) =
        emit_x64_cancel_env_flush(&mut a, &c, reap_cqes)?;
    let h = X64Helpers {
        lock_inst: c.lock_inst,
        unlock_inst: c.unlock_inst,
        flush_sq: c.flush_sq,
        alloc_sqe: c.alloc_sqe,
        enqueue_ready: c.enqueue_ready,
        enqueue_rearm: c.enqueue_rearm,
        free_rd_slot: c.free_rd_slot,
        alloc_wr_slot: c.alloc_wr_slot,
        free_wr_slot: c.free_wr_slot,
        queue_poll_in,
        queue_poll_out,
        queue_read,
        queue_send,
        reap_cqes,
        cancel_and_drain,
        probe_env,
        flush_all,
    };
    let create = emit_x64_stub_create(&mut a, &h)?;
    let ctl = emit_x64_stub_ctl(&mut a, &h)?;
    let wait = emit_x64_stub_wait(&mut a, &h)?;
    let read = emit_x64_stub_read(&mut a, &h)?;
    let write = emit_x64_stub_write(&mut a, &h)?;
    let close = emit_x64_stub_close(&mut a, &h)?;
    Ok(IoUringStubOffsets {
        create,
        ctl,
        wait,
        read,
        write,
        close,
        flush_all,
    })
}

fn emit_x64_core_helpers(a: &mut X64Buf<'_>) -> Result<X64CoreHelpers, AotError> {
    // ---------------------------------------------------------------------
    // Helper 1: lock_inst (rbx = inst). Preserves rbx, r12..r15, rdi, rsi, r8..r10. Clobbers rax, rcx, rdx.
    // ---------------------------------------------------------------------
    a.align16();
    let lock_inst = a.pos();
    a.mov_ri32(RDX, 1);
    let spin_lp = a.pos();
    a.xor_rr32(RAX, RAX);
    a.lock_cmpxchg32(RBX, INST_LOCK_OFF, RDX);
    let locked = a.jcc_fwd(Jcc::Je);
    a.pause();
    a.jmp_to(spin_lp)?;
    let locked_pos = a.pos();
    a.patch(locked, locked_pos)?;
    a.ret();

    // ---------------------------------------------------------------------
    // Helper 2: unlock_inst (rbx = inst). Preserves all regs.
    // ---------------------------------------------------------------------
    a.align16();
    let unlock_inst = a.pos();
    a.mov_mi32(RBX, INST_LOCK_OFF, 0);
    a.ret();

    // ---------------------------------------------------------------------
    // Helper 3: flush_sq (rbx = inst, r15 = meta; caller holds inst.lock).
    // Submits all `sq_pending` SQEs with `min_complete = 0`, `IORING_ENTER_GETEVENTS`.
    // Preserves rbx, rbp, r12..r15, rdi, rsi, rdx, r8, r9, r10.
    // ---------------------------------------------------------------------
    a.align16();
    let flush_sq = a.pos();
    a.mov_rm32(RAX, RBX, INST_SQ_PENDING_OFF);
    a.alu32_rr(0x85, RAX, RAX);
    let fl_none = a.jcc_fwd(Jcc::Je);
    a.push(RDI);
    a.push(RSI);
    a.push(RDX);
    a.push(R8);
    a.push(R9);
    a.push(R10);
    // Subtract inst.wr_pending from global [vfd_base + VFD_HDR_WR_PENDING_OFF]
    a.mov_rm32(RCX, RBX, INST_WR_PENDING_OFF);
    a.alu32_rr(0x85, RCX, RCX);
    let no_wrp = a.jcc_fwd(Jcc::Je);
    a.mov_mi32(RBX, INST_WR_PENDING_OFF, 0);
    a.mov_rm64(RDX, R15, SC_VFD_BASE_OFF);
    a.xor_rr32(R8, R8);
    a.alu32_rr(0x29, R8, RCX); // r8d = -wr_pending
    a.lock_xadd32(RDX, VFD_HDR_WR_PENDING_OFF, R8);
    let no_wrp_pos = a.pos();
    a.patch(no_wrp, no_wrp_pos)?;
    // Publish sq_tail_shadow -> *sq_tail_ptr and clear sq_pending
    a.mov_rr32(RSI, RAX); // rsi = to_submit
    a.mov_mi32(RBX, INST_SQ_PENDING_OFF, 0);
    a.mov_rm32(RCX, RBX, INST_SQ_TAIL_SHADOW_OFF);
    a.mov_rm64(RDX, RBX, INST_SQ_TAIL_PTR_OFF);
    a.mov_mr32(RDX, 0, RCX);
    // io_uring_enter(ring_fd, to_submit, 0, IORING_ENTER_GETEVENTS, NULL, 0)
    a.movsx_rm32(RDI, RBX, INST_RING_FD_OFF);
    a.xor_rr32(RDX, RDX); // min_complete = 0
    a.mov_ri32(R10, IORING_ENTER_GETEVENTS);
    a.xor_rr32(R8, R8);
    a.xor_rr32(R9, R9);
    let fl_retry = a.pos();
    a.mov_ri32(RAX, SYS_IO_URING_ENTER);
    a.syscall();
    a.alu64_ri(7, RAX, -4);
    a.jcc_to(Jcc::Je, fl_retry)?;
    a.pop(R10);
    a.pop(R9);
    a.pop(R8);
    a.pop(RDX);
    a.pop(RSI);
    a.pop(RDI);
    let fl_done = a.pos();
    a.patch(fl_none, fl_done)?;
    a.ret();

    // ---------------------------------------------------------------------
    // Helper 4: alloc_sqe (rbx = inst, r15 = meta; caller holds inst.lock).
    // Returns zeroed 64-byte SQE pointer in `rax`. Preserves rbx, rbp, r12..r15, rdi, rsi, rdx, r8, r9, r10.
    // ---------------------------------------------------------------------
    a.align16();
    let alloc_sqe = a.pos();
    a.mov_rm32(RAX, RBX, INST_SQ_PENDING_OFF);
    a.alu32_ri(7, RAX, IORING_SQ_FLUSH_THRESH as i32);
    let sq_ok = a.jcc_fwd(Jcc::Jb);
    a.call_to(flush_sq)?;
    let sq_ok_pos = a.pos();
    a.patch(sq_ok, sq_ok_pos)?;
    // tail = sq_tail_shadow; idx = tail & sq_mask
    a.mov_rm32(RAX, RBX, INST_SQ_TAIL_SHADOW_OFF);
    a.mov_rr32(RCX, RAX);
    a.alu32_ri(0, RCX, 1);
    a.mov_mr32(RBX, INST_SQ_TAIL_SHADOW_OFF, RCX);
    a.mov_rm32(RCX, RBX, INST_SQ_PENDING_OFF);
    a.alu32_ri(0, RCX, 1);
    a.mov_mr32(RBX, INST_SQ_PENDING_OFF, RCX);
    a.mov_rm32(RCX, RBX, INST_SQ_MASK_OFF);
    a.alu32_rr(0x21, RAX, RCX); // idx = tail & sq_mask
    a.shl64_ri(RAX, 6); // idx * 64
    a.mov_rm64(RCX, RBX, INST_SQES_PTR_OFF);
    a.alu64_rr(0x01, RAX, RCX); // rax = &sqes[idx]
                                // Zero 64 bytes (8 qwords)
    a.xor_rr32(RCX, RCX);
    for off in (0..64).step_by(8) {
        a.mov_mr64(RAX, off, RCX);
    }
    a.ret();

    // ---------------------------------------------------------------------
    // Helper 5: enqueue_ready (rbx = inst, rdi = vfd). Preserves rbx, rbp, r12..r15, rdi, rsi, rdx, r8, r9, r10.
    // ---------------------------------------------------------------------
    a.align16();
    let enqueue_ready = a.pos();
    a.lea_fde(RAX, RBX, RDI, RCX);
    a.mov_rm32(RCX, RAX, FDE_FLAGS_OFF);
    a.test32_ri(RCX, FDF_IN_READY_Q);
    let er_already = a.jcc_fwd(Jcc::Jne);
    a.alu32_ri(1, RCX, FDF_IN_READY_Q as i32);
    a.mov_mr32(RAX, FDE_FLAGS_OFF, RCX);
    a.mov_rm32(RCX, RBX, INST_READY_TAIL_OFF);
    a.mov_rr32(RAX, RCX);
    a.alu32_ri(0, RAX, 1);
    a.mov_mr32(RBX, INST_READY_TAIL_OFF, RAX);
    a.alu32_ri(4, RCX, 1023);
    a.mov_mr16_sib(RBX, RCX, 1, INST_READY_Q_OFF, RDI);
    let er_done = a.pos();
    a.patch(er_already, er_done)?;
    a.ret();

    // ---------------------------------------------------------------------
    // Helper 6: enqueue_rearm (rbx = inst, rdi = vfd). Preserves rbx, rbp, r12..r15, rdi, rsi, rdx, r8, r9, r10.
    // ---------------------------------------------------------------------
    a.align16();
    let enqueue_rearm = a.pos();
    a.lea_fde(RAX, RBX, RDI, RCX);
    a.mov_rm32(RCX, RAX, FDE_FLAGS_OFF);
    a.test32_ri(RCX, FDF_IN_REARM_Q);
    let ea_already = a.jcc_fwd(Jcc::Jne);
    a.alu32_ri(1, RCX, FDF_IN_REARM_Q as i32);
    a.mov_mr32(RAX, FDE_FLAGS_OFF, RCX);
    a.mov_rm32(RCX, RBX, INST_REARM_TAIL_OFF);
    a.mov_rr32(RAX, RCX);
    a.alu32_ri(0, RAX, 1);
    a.mov_mr32(RBX, INST_REARM_TAIL_OFF, RAX);
    a.alu32_ri(4, RCX, 1023);
    a.mov_mr16_sib(RBX, RCX, 1, INST_REARM_Q_OFF, RDI);
    let ea_done = a.pos();
    a.patch(ea_already, ea_done)?;
    a.ret();

    // ---------------------------------------------------------------------
    // Helper 7: alloc_rd_slot (rbx = inst) -> rax = 0..127 or -1. Clobbers rcx.
    // ---------------------------------------------------------------------
    a.align16();
    let alloc_rd_slot = a.pos();
    a.mov_rm64(RCX, RBX, INST_RD_FREE_BM0_OFF);
    a.alu64_rr(0x85, RCX, RCX);
    let rd_try1 = a.jcc_fwd(Jcc::Je);
    a.bsf64(RAX, RCX);
    a.btr64_mr(RBX, INST_RD_FREE_BM0_OFF, RAX);
    a.ret();
    let rd_try1_pos = a.pos();
    a.patch(rd_try1, rd_try1_pos)?;
    a.mov_rm64(RCX, RBX, INST_RD_FREE_BM1_OFF);
    a.alu64_rr(0x85, RCX, RCX);
    let rd_full = a.jcc_fwd(Jcc::Je);
    a.bsf64(RAX, RCX);
    a.btr64_mr(RBX, INST_RD_FREE_BM1_OFF, RAX);
    a.alu64_ri(0, RAX, 64);
    a.ret();
    let rd_full_pos = a.pos();
    a.patch(rd_full, rd_full_pos)?;
    a.mov_ri64(RAX, u64::MAX);
    a.ret();

    // ---------------------------------------------------------------------
    // Helper 8: free_rd_slot (rbx = inst, rdi = slot i64; no-op if < 0 or >= 128). Clobbers rax.
    // ---------------------------------------------------------------------
    a.align16();
    let free_rd_slot = a.pos();
    a.alu64_rr(0x85, RDI, RDI);
    let fr_skip1 = a.jcc_fwd(Jcc::Js);
    a.alu64_ri(7, RDI, 128);
    let fr_skip2 = a.jcc_fwd(Jcc::Jae);
    a.alu64_ri(7, RDI, 64);
    let fr_hi = a.jcc_fwd(Jcc::Jae);
    a.bts64_mr(RBX, INST_RD_FREE_BM0_OFF, RDI);
    a.ret();
    let fr_hi_pos = a.pos();
    a.patch(fr_hi, fr_hi_pos)?;
    a.mov_rr(RAX, RDI);
    a.alu64_ri(5, RAX, 64);
    a.bts64_mr(RBX, INST_RD_FREE_BM1_OFF, RAX);
    let fr_done = a.pos();
    a.patch(fr_skip1, fr_done)?;
    a.patch(fr_skip2, fr_done)?;
    a.ret();

    // ---------------------------------------------------------------------
    // Helper 9: alloc_wr_slot (rbx = inst) -> rax = 0..127 or -1. Clobbers rcx.
    // ---------------------------------------------------------------------
    a.align16();
    let alloc_wr_slot = a.pos();
    a.mov_rm64(RCX, RBX, INST_WR_FREE_BM0_OFF);
    a.alu64_rr(0x85, RCX, RCX);
    let wr_try1 = a.jcc_fwd(Jcc::Je);
    a.bsf64(RAX, RCX);
    a.btr64_mr(RBX, INST_WR_FREE_BM0_OFF, RAX);
    a.ret();
    let wr_try1_pos = a.pos();
    a.patch(wr_try1, wr_try1_pos)?;
    a.mov_rm64(RCX, RBX, INST_WR_FREE_BM1_OFF);
    a.alu64_rr(0x85, RCX, RCX);
    let wr_full = a.jcc_fwd(Jcc::Je);
    a.bsf64(RAX, RCX);
    a.btr64_mr(RBX, INST_WR_FREE_BM1_OFF, RAX);
    a.alu64_ri(0, RAX, 64);
    a.ret();
    let wr_full_pos = a.pos();
    a.patch(wr_full, wr_full_pos)?;
    a.mov_ri64(RAX, u64::MAX);
    a.ret();

    // ---------------------------------------------------------------------
    // Helper 10: free_wr_slot (rbx = inst, rdi = slot i64; no-op if < 0 or >= 128). Clobbers rax.
    // ---------------------------------------------------------------------
    a.align16();
    let free_wr_slot = a.pos();
    a.alu64_rr(0x85, RDI, RDI);
    let fw_skip1 = a.jcc_fwd(Jcc::Js);
    a.alu64_ri(7, RDI, 128);
    let fw_skip2 = a.jcc_fwd(Jcc::Jae);
    a.alu64_ri(7, RDI, 64);
    let fw_hi = a.jcc_fwd(Jcc::Jae);
    a.bts64_mr(RBX, INST_WR_FREE_BM0_OFF, RDI);
    a.ret();
    let fw_hi_pos = a.pos();
    a.patch(fw_hi, fw_hi_pos)?;
    a.mov_rr(RAX, RDI);
    a.alu64_ri(5, RAX, 64);
    a.bts64_mr(RBX, INST_WR_FREE_BM1_OFF, RAX);
    let fw_done = a.pos();
    a.patch(fw_skip1, fw_done)?;
    a.patch(fw_skip2, fw_done)?;
    a.ret();

    Ok(X64CoreHelpers {
        lock_inst,
        unlock_inst,
        flush_sq,
        alloc_sqe,
        enqueue_ready,
        enqueue_rearm,
        alloc_rd_slot,
        free_rd_slot,
        alloc_wr_slot,
        free_wr_slot,
    })
}

fn emit_x64_op_helpers(
    a: &mut X64Buf<'_>,
    c: &X64CoreHelpers,
) -> Result<(usize, usize, usize, usize), AotError> {
    let alloc_sqe = c.alloc_sqe;
    let alloc_rd_slot = c.alloc_rd_slot;

    // ---------------------------------------------------------------------
    // Helper 11: queue_poll_in (rbx = inst, rdi = vfd, rsi = entry_ptr, r15 = meta).
    // Preserves rbx, rbp, r12..r15, rdi, rsi.
    // ---------------------------------------------------------------------
    a.align16();
    let queue_poll_in = a.pos();
    a.mov_rm32(RAX, RSI, FDE_FLAGS_OFF);
    a.test32_ri(RAX, FDF_POLL_IN_INFLIGHT | FDF_CLOSING);
    let qpi_skip = a.jcc_fwd(Jcc::Jne);
    a.call_to(alloc_sqe)?; // rax = sqe
    a.mov_mi8(RAX, 0, IORING_OP_POLL_ADD);
    a.mov_rm32(RCX, RSI, FDE_OS_FD_OFF);
    a.mov_mr32(RAX, 4, RCX); // sqe.fd
                             // poll_events = (reg_events & EPOLLIN) | POLLERR | POLLHUP (0x18)
    a.mov_rm32(RCX, RSI, FDE_REG_EVENTS_OFF);
    a.alu32_ri(4, RCX, 1);
    a.alu32_ri(1, RCX, 0x18);
    a.mov_mr32(RAX, 28, RCX); // sqe.poll32_events
                              // gen = ++inst.gen_counter
    a.mov_rm32(RCX, RBX, INST_GEN_COUNTER_OFF);
    a.alu32_ri(0, RCX, 1);
    a.mov_mr32(RBX, INST_GEN_COUNTER_OFF, RCX);
    a.mov_mr32(RSI, FDE_PIN_UD_GEN_OFF, RCX);
    // ud = (gen << 32) | (0xFF << 24) | (UD_OP_POLL_IN << 16) | vfd
    a.shl64_ri(RCX, 32);
    a.mov_ri32(RDX, (0xFF << 24) | (UD_OP_POLL_IN << 16));
    a.alu64_rr(0x09, RDX, RDI);
    a.alu64_rr(0x09, RCX, RDX);
    a.mov_mr64(RAX, 32, RCX); // sqe.user_data
    a.mov_rm32(RCX, RSI, FDE_FLAGS_OFF);
    a.alu32_ri(1, RCX, FDF_POLL_IN_INFLIGHT as i32);
    a.mov_mr32(RSI, FDE_FLAGS_OFF, RCX);
    a.mov_rm32(RCX, RBX, INST_TOTAL_INFLIGHT_OFF);
    a.alu32_ri(0, RCX, 1);
    a.mov_mr32(RBX, INST_TOTAL_INFLIGHT_OFF, RCX);
    let qpi_done = a.pos();
    a.patch(qpi_skip, qpi_done)?;
    a.ret();

    // ---------------------------------------------------------------------
    // Helper 12: queue_poll_out (rbx = inst, rdi = vfd, rsi = entry_ptr, r15 = meta).
    // Preserves rbx, rbp, r12..r15, rdi, rsi.
    // On Linux 5.x/6.x kernels where IORING_OP_POLL_ADD forcibly unmasks EPOLLRDHUP (0x2000),
    // half-closed sockets (FDF_PEER_RDHUP) route POLLOUT through a lazily created aux epoll fd
    // monitored inside io_uring via POLL_ADD(aux_epfd, POLLIN) -> 0 busy-spin, 0 hang.
    // ---------------------------------------------------------------------
    a.align16();
    let queue_poll_out = a.pos();
    a.mov_rm32(RAX, RSI, FDE_FLAGS_OFF);
    a.test32_ri(RAX, FDF_POLL_OUT_INFLIGHT | FDF_AUX_POLL_OUT | FDF_CLOSING);
    let qpo_skip = a.jcc_fwd(Jcc::Jne);
    a.test32_ri(RAX, FDF_PEER_RDHUP);
    let qpo_use_aux = a.jcc_fwd(Jcc::Jne);
    a.call_to(alloc_sqe)?;
    a.mov_mi8(RAX, 0, IORING_OP_POLL_ADD);
    a.mov_rm32(RCX, RSI, FDE_OS_FD_OFF);
    a.mov_mr32(RAX, 4, RCX);
    a.mov_mi32(RAX, 28, 0x1C); // POLLOUT | POLLERR | POLLHUP
    a.mov_rm32(RCX, RBX, INST_GEN_COUNTER_OFF);
    a.alu32_ri(0, RCX, 1);
    a.mov_mr32(RBX, INST_GEN_COUNTER_OFF, RCX);
    a.mov_mr32(RSI, FDE_POUT_UD_GEN_OFF, RCX);
    a.shl64_ri(RCX, 32);
    a.mov_ri32(RDX, (0xFF << 24) | (UD_OP_POLL_OUT << 16));
    a.alu64_rr(0x09, RDX, RDI);
    a.alu64_rr(0x09, RCX, RDX);
    a.mov_mr64(RAX, 32, RCX);
    a.mov_rm32(RCX, RSI, FDE_FLAGS_OFF);
    a.alu32_ri(1, RCX, FDF_POLL_OUT_INFLIGHT as i32);
    a.mov_mr32(RSI, FDE_FLAGS_OFF, RCX);
    a.mov_rm32(RCX, RBX, INST_TOTAL_INFLIGHT_OFF);
    a.alu32_ri(0, RCX, 1);
    a.mov_mr32(RBX, INST_TOTAL_INFLIGHT_OFF, RCX);
    let qpo_done_fast = a.jmp_fwd();

    // Aux epoll path for half-closed (FDF_PEER_RDHUP) sockets
    let qpo_use_aux_pos = a.pos();
    a.patch(qpo_use_aux, qpo_use_aux_pos)?;
    a.push(RDI); // [rsp+8] = vfd
    a.push(RSI); // [rsp+0] = entry
    a.movsx_rm32(RDI, RBX, INST_AUX_EPFD_OFF);
    a.alu64_rr(0x85, RDI, RDI);
    let qpo_has_aux = a.jcc_fwd(Jcc::Jns);
    // SYS_epoll_create1(EPOLL_CLOEXEC = 0x80000)
    a.mov_ri32(RDI, 0x80000);
    a.mov_ri32(RAX, 291);
    a.syscall();
    a.alu64_rr(0x85, RAX, RAX);
    let qpo_aux_fail1 = a.jcc_fwd(Jcc::Js);
    a.mov_mr32(RBX, INST_AUX_EPFD_OFF, RAX);
    a.mov_rr(RDI, RAX);
    let qpo_has_aux_pos = a.pos();
    a.patch(qpo_has_aux, qpo_has_aux_pos)?;
    // Build packed x86_64 epoll_event at [rbx + INST_AUX_EV_BUF_OFF]: events=EPOLLONESHOT|EPOLLOUT, data=vfd
    a.lea_disp(R10, RBX, INST_AUX_EV_BUF_OFF);
    a.mov_mi32(R10, 0, 0x4000_0004);
    a.mov_rm64(RCX, RSP, 8); // vfd
    a.mov_mr64(R10, 4, RCX);
    a.mov_rm64(RSI, RSP, 0); // entry
    a.mov_rm32(RDX, RSI, FDE_OS_FD_OFF);
    a.mov_ri32(RSI, 1); // EPOLL_CTL_ADD
    a.mov_ri32(RAX, 233); // SYS_epoll_ctl
    a.syscall();
    a.alu64_ri(7, RAX, -17); // -EEXIST -> retry EPOLL_CTL_MOD
    let qpo_aux_not_eexist = a.jcc_fwd(Jcc::Jne);
    a.movsx_rm32(RDI, RBX, INST_AUX_EPFD_OFF);
    a.mov_ri32(RSI, 3); // EPOLL_CTL_MOD
    a.mov_rm64(RCX, RSP, 0);
    a.mov_rm32(RDX, RCX, FDE_OS_FD_OFF);
    a.lea_disp(R10, RBX, INST_AUX_EV_BUF_OFF);
    a.mov_ri32(RAX, 233);
    a.syscall();
    let qpo_aux_not_eexist_pos = a.pos();
    a.patch(qpo_aux_not_eexist, qpo_aux_not_eexist_pos)?;
    a.alu64_rr(0x85, RAX, RAX);
    let qpo_aux_fail2 = a.jcc_fwd(Jcc::Js);
    a.mov_rm64(RSI, RSP, 0); // entry
    a.mov_rm32(RCX, RSI, FDE_FLAGS_OFF);
    a.alu32_ri(1, RCX, FDF_AUX_POLL_OUT as i32);
    a.mov_mr32(RSI, FDE_FLAGS_OFF, RCX);
    a.mov_rm32(RCX, RBX, INST_AUX_COUNT_OFF);
    a.alu32_ri(0, RCX, 1);
    a.mov_mr32(RBX, INST_AUX_COUNT_OFF, RCX);
    a.mov_rm32(RCX, RBX, INST_AUX_POLL_INFLIGHT_OFF);
    a.alu32_rr(0x85, RCX, RCX);
    let qpo_aux_already_armed = a.jcc_fwd(Jcc::Jne);
    a.call_to(alloc_sqe)?;
    a.mov_mi8(RAX, 0, IORING_OP_POLL_ADD);
    a.mov_rm32(RCX, RBX, INST_AUX_EPFD_OFF);
    a.mov_mr32(RAX, 4, RCX);
    a.mov_mi32(RAX, 28, 0x19); // POLLIN | POLLERR | POLLHUP
    a.mov_ri32(RCX, UD_OP_AUX_EPOLL << 16);
    a.mov_mr64(RAX, 32, RCX);
    a.mov_mi32(RBX, INST_AUX_POLL_INFLIGHT_OFF, 1);
    a.mov_rm32(RCX, RBX, INST_TOTAL_INFLIGHT_OFF);
    a.alu32_ri(0, RCX, 1);
    a.mov_mr32(RBX, INST_TOTAL_INFLIGHT_OFF, RCX);
    let qpo_aux_pop = a.pos();
    a.patch(qpo_aux_fail1, qpo_aux_pop)?;
    a.patch(qpo_aux_fail2, qpo_aux_pop)?;
    a.patch(qpo_aux_already_armed, qpo_aux_pop)?;
    a.pop(RSI);
    a.pop(RDI);
    let qpo_done = a.pos();
    a.patch(qpo_skip, qpo_done)?;
    a.patch(qpo_done_fast, qpo_done)?;
    a.ret();

    // ---------------------------------------------------------------------
    // Helper 13: queue_read (rbx = inst, rdi = vfd, rsi = entry_ptr, r15 = meta).
    // Arms READ_FIXED/RECV if slot available, else falls back to queue_poll_in.
    // Preserves rbx, rbp, r12..r15, rdi, rsi.
    // ---------------------------------------------------------------------
    a.align16();
    let queue_read = a.pos();
    a.mov_rm32(RAX, RSI, FDE_FLAGS_OFF);
    a.test32_ri(RAX, FDF_RD_INFLIGHT | FDF_CLOSING | FDF_RD_EOF);
    let qr_skip = a.jcc_fwd(Jcc::Jne);
    a.movsx_rm16(RDX, RSI, FDE_RD_SLOT_OFF);
    a.alu64_rr(0x85, RDX, RDX);
    let qr_has_slot = a.jcc_fwd(Jcc::Jns);
    a.call_to(alloc_rd_slot)?;
    a.alu64_rr(0x85, RAX, RAX);
    let qr_no_slot = a.jcc_fwd(Jcc::Js);
    a.mov_mr16(RSI, FDE_RD_SLOT_OFF, RAX);
    a.mov_rr(RDX, RAX);
    let qr_has_slot_pos = a.pos();
    a.patch(qr_has_slot, qr_has_slot_pos)?;
    // rdx = rd_slot (0..127)
    a.push(RDX);
    a.call_to(alloc_sqe)?; // rax = sqe
    a.pop(RDX);
    // opcode = has_fixed_bufs ? IORING_OP_READ_FIXED : IORING_OP_RECV
    a.mov_rm32(RCX, RBX, INST_HAS_FIXED_BUFS_OFF);
    a.alu32_rr(0x85, RCX, RCX);
    let qr_recv_op = a.jcc_fwd(Jcc::Je);
    a.mov_mi8(RAX, 0, IORING_OP_READ_FIXED);
    let qr_op_done = a.jmp_fwd();
    let qr_recv_pos = a.pos();
    a.patch(qr_recv_op, qr_recv_pos)?;
    a.mov_mi8(RAX, 0, IORING_OP_RECV);
    let qr_op_done_pos = a.pos();
    a.patch(qr_op_done, qr_op_done_pos)?;
    // fd, addr = inst + INST_RD_POOL_OFF + (slot << 12), len = 4096, buf_index = 0
    a.mov_rm32(RCX, RSI, FDE_OS_FD_OFF);
    a.mov_mr32(RAX, 4, RCX);
    a.mov_rr(RCX, RDX);
    a.shl64_ri(RCX, IORING_SLOT_SHIFT);
    a.lea_sib(RCX, RBX, RCX, 0, INST_RD_POOL_OFF);
    a.mov_mr64(RAX, 16, RCX); // sqe.addr
    a.mov_mi32(RAX, 24, IORING_SLOT_BYTES); // sqe.len
                                            // ud = (gen << 32) | (slot << 24) | (UD_OP_READ << 16) | vfd
    a.mov_rm32(RCX, RBX, INST_GEN_COUNTER_OFF);
    a.alu32_ri(0, RCX, 1);
    a.mov_mr32(RBX, INST_GEN_COUNTER_OFF, RCX);
    a.mov_mr32(RSI, FDE_RD_UD_GEN_OFF, RCX);
    a.shl64_ri(RCX, 32);
    a.shl64_ri(RDX, 24);
    a.alu64_rr(0x09, RCX, RDX);
    a.mov_ri32(RDX, UD_OP_READ << 16);
    a.alu64_rr(0x09, RDX, RDI);
    a.alu64_rr(0x09, RCX, RDX);
    a.mov_mr64(RAX, 32, RCX); // sqe.user_data
    a.mov_rm32(RCX, RSI, FDE_FLAGS_OFF);
    a.alu32_ri(1, RCX, FDF_RD_INFLIGHT as i32);
    a.mov_mr32(RSI, FDE_FLAGS_OFF, RCX);
    a.mov_rm32(RCX, RBX, INST_TOTAL_INFLIGHT_OFF);
    a.alu32_ri(0, RCX, 1);
    a.mov_mr32(RBX, INST_TOTAL_INFLIGHT_OFF, RCX);
    let qr_done = a.jmp_fwd();
    // Pool full fallback -> queue_poll_in
    let qr_no_slot_pos = a.pos();
    a.patch(qr_no_slot, qr_no_slot_pos)?;
    a.call_to(queue_poll_in)?;
    let qr_done_pos = a.pos();
    a.patch(qr_skip, qr_done_pos)?;
    a.patch(qr_done, qr_done_pos)?;
    a.ret();

    // ---------------------------------------------------------------------
    // Helper 14: queue_send (rbx = inst, rdi = vfd, rsi = entry_ptr, r15 = meta).
    // Queues IORING_OP_SEND(MSG_NOSIGNAL | MSG_DONTWAIT) for entry.wr_slot[wr_off..+wr_len].
    // Preserves rbx, rbp, r12..r15, rdi, rsi.
    // ---------------------------------------------------------------------
    a.align16();
    let queue_send = a.pos();
    a.call_to(alloc_sqe)?; // rax = sqe
    a.mov_mi8(RAX, 0, IORING_OP_SEND);
    a.mov_rm32(RCX, RSI, FDE_OS_FD_OFF);
    a.mov_mr32(RAX, 4, RCX);
    a.movsx_rm16(RDX, RSI, FDE_WR_SLOT_OFF);
    a.mov_rr(RCX, RDX);
    a.shl64_ri(RCX, IORING_SLOT_SHIFT);
    a.lea_sib(RCX, RBX, RCX, 0, INST_WR_POOL_OFF);
    a.movzx_rm16(R8, RSI, FDE_WR_OFF_OFF);
    a.alu64_rr(0x01, RCX, R8);
    a.mov_mr64(RAX, 16, RCX); // sqe.addr
    a.movzx_rm16(RCX, RSI, FDE_WR_LEN_OFF);
    a.mov_mr32(RAX, 24, RCX); // sqe.len
    a.mov_mi32(RAX, 28, MSG_NOSIGNAL_DONTWAIT); // sqe.msg_flags
                                                // ud = (gen << 32) | (wr_slot << 24) | (UD_OP_WRITE << 16) | vfd
    a.mov_rm32(RCX, RBX, INST_GEN_COUNTER_OFF);
    a.alu32_ri(0, RCX, 1);
    a.mov_mr32(RBX, INST_GEN_COUNTER_OFF, RCX);
    a.mov_mr32(RSI, FDE_WR_UD_GEN_OFF, RCX);
    a.shl64_ri(RCX, 32);
    a.shl64_ri(RDX, 24);
    a.alu64_rr(0x09, RCX, RDX);
    a.mov_ri32(RDX, UD_OP_WRITE << 16);
    a.alu64_rr(0x09, RDX, RDI);
    a.alu64_rr(0x09, RCX, RDX);
    a.mov_mr64(RAX, 32, RCX);
    // flags |= FDF_WR_INFLIGHT; total_inflight++; wr_pending++; global_wr_pending++
    a.mov_rm32(RCX, RSI, FDE_FLAGS_OFF);
    a.alu32_ri(1, RCX, FDF_WR_INFLIGHT as i32);
    a.mov_mr32(RSI, FDE_FLAGS_OFF, RCX);
    a.mov_rm32(RCX, RBX, INST_TOTAL_INFLIGHT_OFF);
    a.alu32_ri(0, RCX, 1);
    a.mov_mr32(RBX, INST_TOTAL_INFLIGHT_OFF, RCX);
    a.mov_rm32(RCX, RBX, INST_WR_PENDING_OFF);
    a.alu32_ri(0, RCX, 1);
    a.mov_mr32(RBX, INST_WR_PENDING_OFF, RCX);
    a.mov_rm64(RDX, R15, SC_VFD_BASE_OFF);
    a.mov_ri32(RCX, 1);
    a.lock_xadd32(RDX, VFD_HDR_WR_PENDING_OFF, RCX);
    a.ret();

    Ok((queue_poll_in, queue_poll_out, queue_read, queue_send))
}

fn emit_x64_reap_cqes(
    a: &mut X64Buf<'_>,
    c: &X64CoreHelpers,
    queue_poll_in: usize,
    queue_poll_out: usize,
    queue_send: usize,
) -> Result<usize, AotError> {
    let enqueue_ready = c.enqueue_ready;
    let enqueue_rearm = c.enqueue_rearm;
    let free_wr_slot = c.free_wr_slot;

    // ---------------------------------------------------------------------
    // Helper 15: reap_cqes (rbx = inst, r15 = meta; caller holds inst.lock).
    // Preserves rbx, rbp, r12..r15.
    // ---------------------------------------------------------------------
    a.align16();
    let reap_cqes = a.pos();
    a.push(R12);
    a.push(R13);
    a.push(R14);
    let reap_lp = a.pos();
    a.mov_rm64(RAX, RBX, INST_CQ_HEAD_PTR_OFF);
    a.mov_rm32(RCX, RAX, 0); // head
    a.mov_rm64(RDX, RBX, INST_CQ_TAIL_PTR_OFF);
    a.mov_rm32(RDX, RDX, 0); // tail (x86 TSO load-acquire)
    a.alu32_rr(0x39, RCX, RDX);
    let reap_done = a.jcc_fwd(Jcc::Je);
    // cqe = cqes + ((head & cq_mask) << 4)
    a.mov_rr32(R8, RCX);
    a.mov_rm32(R9, RBX, INST_CQ_MASK_OFF);
    a.alu32_rr(0x21, R8, R9);
    a.shl64_ri(R8, 4);
    a.mov_rm64(R9, RBX, INST_CQES_PTR_OFF);
    a.alu64_rr(0x01, R8, R9);
    a.mov_rm64(R12, R8, 0); // r12 = user_data
    a.movsx_rm32(R13, R8, 8); // r13 = res (i64 sign-extended)
                              // Advance *cq_head_ptr = head + 1
    a.alu32_ri(0, RCX, 1);
    a.mov_mr32(RAX, 0, RCX);

    // Decode op_kind = (r12 >> 16) & 0xFF
    a.mov_rr(RAX, R12);
    a.shr64_ri(RAX, 16);
    a.alu32_ri(4, RAX, 0xFF);
    a.alu32_ri(7, RAX, UD_OP_CANCEL as i32);
    a.jcc_to(Jcc::Je, reap_lp)?;

    // Decrement total_inflight (guard > 0)
    a.mov_rm32(RCX, RBX, INST_TOTAL_INFLIGHT_OFF);
    a.alu32_rr(0x85, RCX, RCX);
    let ti_zero = a.jcc_fwd(Jcc::Je);
    a.alu32_ri(5, RCX, 1);
    a.mov_mr32(RBX, INST_TOTAL_INFLIGHT_OFF, RCX);
    let ti_zero_pos = a.pos();
    a.patch(ti_zero, ti_zero_pos)?;

    // rdi = vfd = r12 & 0xFFFF; guard vfd < 1024
    a.mov_rr(RDI, R12);
    a.alu32_ri(4, RDI, 0xFFFF);
    a.alu32_ri(7, RDI, 1024);
    a.jcc_to(Jcc::Jae, reap_lp)?;
    // rsi = &entries[vfd]; r14 = ud_gen = r12 >> 32
    a.lea_fde(RSI, RBX, RDI, RCX);
    a.mov_rr(R14, R12);
    a.shr64_ri(R14, 32);

    // Dispatch on op_kind in eax
    a.alu32_ri(7, RAX, UD_OP_READ as i32);
    let is_rd = a.jcc_fwd(Jcc::Je);
    a.alu32_ri(7, RAX, UD_OP_WRITE as i32);
    let is_wr = a.jcc_fwd(Jcc::Je);
    a.alu32_ri(7, RAX, UD_OP_POLL_IN as i32);
    let is_pin = a.jcc_fwd(Jcc::Je);
    a.alu32_ri(7, RAX, UD_OP_POLL_OUT as i32);
    let is_pout = a.jcc_fwd(Jcc::Je);
    a.alu32_ri(7, RAX, UD_OP_AUX_EPOLL as i32);
    let is_aux = a.jcc_fwd(Jcc::Je);
    a.jmp_to(reap_lp)?;

    // --- CQE: OP_KIND_READ ---
    let is_rd_pos = a.pos();
    a.patch(is_rd, is_rd_pos)?;
    a.mov_rm32(RCX, RSI, FDE_FLAGS_OFF);
    a.test32_ri(RCX, FDF_RD_INFLIGHT);
    a.jcc_to(Jcc::Je, reap_lp)?;
    a.mov_rm32(RDX, RSI, FDE_RD_UD_GEN_OFF);
    a.alu32_rr(0x39, RDX, R14);
    a.jcc_to(Jcc::Jne, reap_lp)?;
    // Clear FDF_RD_INFLIGHT
    a.alu32_ri(4, RCX, !(FDF_RD_INFLIGHT as i32));
    a.mov_mr32(RSI, FDE_FLAGS_OFF, RCX);
    // If closing or -ECANCELED (-125), done
    a.test32_ri(RCX, FDF_CLOSING);
    a.jcc_to(Jcc::Jne, reap_lp)?;
    a.alu64_ri(7, R13, -125);
    a.jcc_to(Jcc::Je, reap_lp)?;
    // res > 0 -> buffered bytes ready
    a.alu64_rr(0x85, R13, R13);
    let rd_le0 = a.jcc_fwd(Jcc::Jle);
    a.mov_mi32(RSI, FDE_RD_OFF_OFF, 0); // clears rd_off & rd_len
    a.mov_mr16(RSI, FDE_RD_LEN_OFF, R13);
    a.mov_rm32(RCX, RSI, FDE_READY_EVENTS_OFF);
    a.alu32_ri(1, RCX, 1); // EPOLLIN
    a.mov_mr32(RSI, FDE_READY_EVENTS_OFF, RCX);
    a.mov_rm32(RCX, RSI, FDE_REG_EVENTS_OFF);
    a.alu32_ri(4, RCX, (FDE_REG_REGISTERED | 1) as i32);
    a.alu32_ri(7, RCX, (FDE_REG_REGISTERED | 1) as i32);
    a.jcc_to(Jcc::Jne, reap_lp)?;
    a.call_to(enqueue_ready)?;
    a.jmp_to(reap_lp)?;
    // res == 0 -> EOF
    let rd_le0_pos = a.pos();
    a.patch(rd_le0, rd_le0_pos)?;
    let rd_neg = a.jcc_fwd(Jcc::Jl);
    a.mov_rm32(RCX, RSI, FDE_FLAGS_OFF);
    a.alu32_ri(1, RCX, FDF_RD_EOF as i32);
    a.mov_mr32(RSI, FDE_FLAGS_OFF, RCX);
    a.mov_rm32(RCX, RSI, FDE_READY_EVENTS_OFF);
    a.alu32_ri(1, RCX, 1); // EPOLLIN
    a.mov_mr32(RSI, FDE_READY_EVENTS_OFF, RCX);
    a.mov_rm32(RCX, RSI, FDE_REG_EVENTS_OFF);
    a.alu32_ri(4, RCX, (FDE_REG_REGISTERED | 1) as i32);
    a.alu32_ri(7, RCX, (FDE_REG_REGISTERED | 1) as i32);
    a.jcc_to(Jcc::Jne, reap_lp)?;
    a.call_to(enqueue_ready)?;
    a.jmp_to(reap_lp)?;
    // res < 0
    let rd_neg_pos = a.pos();
    a.patch(rd_neg, rd_neg_pos)?;
    a.alu64_ri(7, R13, -11); // -EAGAIN -> arm POLL_IN directly (do not spin READ_FIXED)
    let rd_real_err = a.jcc_fwd(Jcc::Jne);
    a.mov_rm32(RCX, RSI, FDE_REG_EVENTS_OFF);
    a.alu32_ri(4, RCX, (FDE_REG_REGISTERED | 1) as i32);
    a.alu32_ri(7, RCX, (FDE_REG_REGISTERED | 1) as i32);
    a.jcc_to(Jcc::Jne, reap_lp)?;
    a.call_to(queue_poll_in)?;
    a.jmp_to(reap_lp)?;
    let rd_real_err_pos = a.pos();
    a.patch(rd_real_err, rd_real_err_pos)?;
    a.mov_mr32(RSI, FDE_RD_ERR_OFF, R13);
    a.mov_rm32(RCX, RSI, FDE_READY_EVENTS_OFF);
    a.alu32_ri(1, RCX, 0x19); // EPOLLIN | EPOLLERR | EPOLLHUP
    a.mov_mr32(RSI, FDE_READY_EVENTS_OFF, RCX);
    a.mov_rm32(RCX, RSI, FDE_REG_EVENTS_OFF);
    a.test32_ri(RCX, FDE_REG_REGISTERED);
    a.jcc_to(Jcc::Je, reap_lp)?;
    a.call_to(enqueue_ready)?;
    a.jmp_to(reap_lp)?;

    // --- CQE: OP_KIND_WRITE ---
    let is_wr_pos = a.pos();
    a.patch(is_wr, is_wr_pos)?;
    a.mov_rm32(RCX, RSI, FDE_FLAGS_OFF);
    a.test32_ri(RCX, FDF_WR_INFLIGHT);
    a.jcc_to(Jcc::Je, reap_lp)?;
    a.mov_rm32(RDX, RSI, FDE_WR_UD_GEN_OFF);
    a.alu32_rr(0x39, RDX, R14);
    a.jcc_to(Jcc::Jne, reap_lp)?;
    // Clear FDF_WR_INFLIGHT
    a.alu32_ri(4, RCX, !(FDF_WR_INFLIGHT as i32));
    a.mov_mr32(RSI, FDE_FLAGS_OFF, RCX);
    a.test32_ri(RCX, FDF_CLOSING);
    let wr_not_closing = a.jcc_fwd(Jcc::Je);
    a.mov_mi32(RSI, FDE_WR_OFF_OFF, 0);
    a.jmp_to(reap_lp)?;
    let wr_not_closing_pos = a.pos();
    a.patch(wr_not_closing, wr_not_closing_pos)?;
    // res > 0?
    a.alu64_rr(0x85, R13, R13);
    let wr_le0 = a.jcc_fwd(Jcc::Jle);
    a.movzx_rm16(RCX, RSI, FDE_WR_LEN_OFF);
    a.alu64_rr(0x39, R13, RCX); // cmp res, wr_len
    let wr_short = a.jcc_fwd(Jcc::Jb);
    // Complete send! Free wr_slot.
    a.mov_mi32(RSI, FDE_WR_OFF_OFF, 0);
    a.push(RDI);
    a.movsx_rm16(RDI, RSI, FDE_WR_SLOT_OFF);
    a.mov_ri32(RAX, 0xFFFF);
    a.mov_mr16(RSI, FDE_WR_SLOT_OFF, RAX);
    a.call_to(free_wr_slot)?;
    a.pop(RDI);
    // If user is watching EPOLLOUT, schedule rearm_poll_out
    a.mov_rm32(RCX, RSI, FDE_REG_EVENTS_OFF);
    a.alu32_ri(4, RCX, (FDE_REG_REGISTERED | 4) as i32);
    a.alu32_ri(7, RCX, (FDE_REG_REGISTERED | 4) as i32);
    a.jcc_to(Jcc::Jne, reap_lp)?;
    a.mov_rm32(RCX, RSI, FDE_FLAGS_OFF);
    a.alu32_ri(1, RCX, FDF_NEED_REARM_POLL_OUT as i32);
    a.mov_mr32(RSI, FDE_FLAGS_OFF, RCX);
    a.call_to(enqueue_rearm)?;
    a.jmp_to(reap_lp)?;
    // Short write: advance wr_off, decrement wr_len, wait for POLLOUT
    let wr_short_pos = a.pos();
    a.patch(wr_short, wr_short_pos)?;
    a.movzx_rm16(RAX, RSI, FDE_WR_OFF_OFF);
    a.alu32_rr(0x01, RAX, R13);
    a.mov_mr16(RSI, FDE_WR_OFF_OFF, RAX);
    a.alu32_rr(0x29, RCX, R13);
    a.mov_mr16(RSI, FDE_WR_LEN_OFF, RCX);
    let wr_wait_pout = a.pos();
    a.mov_rm32(RCX, RSI, FDE_FLAGS_OFF);
    a.alu32_ri(1, RCX, FDF_WR_WAITING_POLLOUT as i32);
    a.mov_mr32(RSI, FDE_FLAGS_OFF, RCX);
    a.call_to(queue_poll_out)?;
    a.jmp_to(reap_lp)?;
    // res <= 0
    let wr_le0_pos = a.pos();
    a.patch(wr_le0, wr_le0_pos)?;
    a.alu64_ri(7, R13, -11); // -EAGAIN
    a.jcc_to(Jcc::Je, wr_wait_pout)?;
    a.alu64_ri(7, R13, -4); // -EINTR
    a.jcc_to(Jcc::Je, wr_wait_pout)?;
    // Fatal write error (-EPIPE, -ECONNRESET, etc.)
    a.mov_mi32(RSI, FDE_WR_OFF_OFF, 0);
    a.push(RDI);
    a.movsx_rm16(RDI, RSI, FDE_WR_SLOT_OFF);
    a.mov_ri32(RAX, 0xFFFF);
    a.mov_mr16(RSI, FDE_WR_SLOT_OFF, RAX);
    a.call_to(free_wr_slot)?;
    a.pop(RDI);
    a.mov_mr32(RSI, FDE_WR_ERR_OFF, R13);
    a.mov_rm32(RCX, RSI, FDE_READY_EVENTS_OFF);
    a.alu32_ri(1, RCX, 0x18); // EPOLLERR | EPOLLHUP
    a.mov_mr32(RSI, FDE_READY_EVENTS_OFF, RCX);
    a.mov_rm32(RCX, RSI, FDE_REG_EVENTS_OFF);
    a.test32_ri(RCX, FDE_REG_REGISTERED);
    a.jcc_to(Jcc::Je, reap_lp)?;
    a.call_to(enqueue_ready)?;
    a.jmp_to(reap_lp)?;

    // --- CQE: OP_KIND_POLL_IN ---
    let is_pin_pos = a.pos();
    a.patch(is_pin, is_pin_pos)?;
    a.mov_rm32(RCX, RSI, FDE_FLAGS_OFF);
    a.test32_ri(RCX, FDF_POLL_IN_INFLIGHT);
    a.jcc_to(Jcc::Je, reap_lp)?;
    a.mov_rm32(RDX, RSI, FDE_PIN_UD_GEN_OFF);
    a.alu32_rr(0x39, RDX, R14);
    a.jcc_to(Jcc::Jne, reap_lp)?;
    a.alu32_ri(4, RCX, !(FDF_POLL_IN_INFLIGHT as i32));
    a.mov_mr32(RSI, FDE_FLAGS_OFF, RCX);
    a.test32_ri(RCX, FDF_CLOSING);
    a.jcc_to(Jcc::Jne, reap_lp)?;
    a.alu64_ri(7, R13, -125); // -ECANCELED
    a.jcc_to(Jcc::Je, reap_lp)?;
    a.alu64_ri(7, R13, -4); // -EINTR
    let pin_rearm_eintr = a.jcc_fwd(Jcc::Je);
    a.alu64_ri(7, R13, -11); // -EAGAIN
    let pin_rearm_eagain = a.jcc_fwd(Jcc::Je);
    a.alu64_rr(0x85, R13, R13);
    a.jcc_to(Jcc::Jle, reap_lp)?; // fatal errno (e.g. -EBADF/-EINVAL): never spin
    a.alu32_ri(4, R13, 0x1D);
    a.alu32_rr(0x85, R13, R13);
    let pin_rearm2 = a.jcc_fwd(Jcc::Je);
    a.mov_rm32(RCX, RSI, FDE_READY_EVENTS_OFF);
    a.alu32_rr(0x09, RCX, R13);
    a.mov_mr32(RSI, FDE_READY_EVENTS_OFF, RCX);
    a.mov_rm32(RDX, RSI, FDE_REG_EVENTS_OFF);
    a.test32_ri(RDX, FDE_REG_REGISTERED);
    a.jcc_to(Jcc::Je, reap_lp)?;
    a.alu32_ri(4, RDX, 0x1D);
    a.alu32_ri(1, RDX, 0x18);
    a.alu32_rr(0x85, RCX, RDX);
    a.jcc_to(Jcc::Je, reap_lp)?;
    a.call_to(enqueue_ready)?;
    a.jmp_to(reap_lp)?;
    // Spurious/non-0x1D POLL_IN completion: re-arm if still watching EPOLLIN or events==0.
    let pin_rearm_pos = a.pos();
    a.patch(pin_rearm_eintr, pin_rearm_pos)?;
    a.patch(pin_rearm_eagain, pin_rearm_pos)?;
    a.patch(pin_rearm2, pin_rearm_pos)?;
    a.mov_rm32(RDX, RSI, FDE_REG_EVENTS_OFF);
    a.test32_ri(RDX, FDE_REG_REGISTERED);
    a.jcc_to(Jcc::Je, reap_lp)?;
    a.test32_ri(RDX, 1);
    let pin_do_rearm = a.jcc_fwd(Jcc::Jne);
    a.test32_ri(RDX, 5);
    a.jcc_to(Jcc::Jne, reap_lp)?;
    let pin_do_rearm_pos = a.pos();
    a.patch(pin_do_rearm, pin_do_rearm_pos)?;
    a.mov_rm32(RCX, RSI, FDE_FLAGS_OFF);
    a.alu32_ri(1, RCX, FDF_NEED_REARM_POLL_IN as i32);
    a.mov_mr32(RSI, FDE_FLAGS_OFF, RCX);
    a.call_to(enqueue_rearm)?;
    a.jmp_to(reap_lp)?;

    // --- CQE: OP_KIND_POLL_OUT ---
    let is_pout_pos = a.pos();
    a.patch(is_pout, is_pout_pos)?;
    a.mov_rm32(RCX, RSI, FDE_FLAGS_OFF);
    a.test32_ri(RCX, FDF_POLL_OUT_INFLIGHT);
    a.jcc_to(Jcc::Je, reap_lp)?;
    a.mov_rm32(RDX, RSI, FDE_POUT_UD_GEN_OFF);
    a.alu32_rr(0x39, RDX, R14);
    a.jcc_to(Jcc::Jne, reap_lp)?;
    a.alu32_ri(4, RCX, !(FDF_POLL_OUT_INFLIGHT as i32));
    a.mov_mr32(RSI, FDE_FLAGS_OFF, RCX);
    a.test32_ri(RCX, FDF_CLOSING);
    a.jcc_to(Jcc::Jne, reap_lp)?;
    a.alu64_ri(7, R13, -125); // -ECANCELED
    a.jcc_to(Jcc::Je, reap_lp)?;
    a.alu64_ri(7, R13, -4); // -EINTR
    let po_rearm_eintr = a.jcc_fwd(Jcc::Je);
    a.alu64_ri(7, R13, -11); // -EAGAIN
    let po_rearm_eagain = a.jcc_fwd(Jcc::Je);
    a.alu64_rr(0x85, R13, R13);
    a.jcc_to(Jcc::Jle, reap_lp)?; // fatal errno (e.g. -EBADF/-EINVAL): never spin
                                  // Linux 5.x/6.x io_uring POLL_ADD unconditionally unmasks EPOLLRDHUP (0x2000).
                                  // If a half-closed socket with a full send buffer wakes with EPOLLRDHUP only
                                  // (no POLLOUT|POLLERR|POLLHUP), latch FDF_PEER_RDHUP and route to aux_epfd.
    a.test32_ri(R13, 0x1C);
    let po_has_out_or_err = a.jcc_fwd(Jcc::Jne);
    a.test32_ri(R13, 0x2000);
    a.jcc_to(Jcc::Je, reap_lp)?;
    a.alu32_ri(1, RCX, FDF_PEER_RDHUP as i32);
    a.mov_mr32(RSI, FDE_FLAGS_OFF, RCX);
    let po_rearm_rdhup = a.jmp_fwd();
    let po_has_out_or_err_pos = a.pos();
    a.patch(po_has_out_or_err, po_has_out_or_err_pos)?;
    // Internal staged write waiting for POLLOUT?
    a.test32_ri(RCX, FDF_WR_WAITING_POLLOUT);
    let po_user = a.jcc_fwd(Jcc::Je);
    a.movzx_rm16(RAX, RSI, FDE_WR_LEN_OFF);
    a.alu32_rr(0x85, RAX, RAX);
    let po_user2 = a.jcc_fwd(Jcc::Je);
    // If POLLOUT -> resubmit staged write; else POLLERR|POLLHUP -> fail with -EPIPE.
    a.test32_ri(R13, 0x04);
    let po_resubmit = a.jcc_fwd(Jcc::Jne);
    a.alu32_ri(4, RCX, !(FDF_WR_WAITING_POLLOUT as i32));
    a.mov_mr32(RSI, FDE_FLAGS_OFF, RCX);
    a.mov_mi32(RSI, FDE_WR_OFF_OFF, 0);
    a.push(RDI);
    a.movsx_rm16(RDI, RSI, FDE_WR_SLOT_OFF);
    a.mov_ri32(RAX, 0xFFFF);
    a.mov_mr16(RSI, FDE_WR_SLOT_OFF, RAX);
    a.call_to(free_wr_slot)?;
    a.pop(RDI);
    a.mov_mi32(RSI, FDE_WR_ERR_OFF, (-32_i32).cast_unsigned());
    a.alu32_ri(4, R13, 0x18);
    a.mov_rm32(RCX, RSI, FDE_READY_EVENTS_OFF);
    a.alu32_rr(0x09, RCX, R13);
    a.mov_mr32(RSI, FDE_READY_EVENTS_OFF, RCX);
    a.mov_rm32(RDX, RSI, FDE_REG_EVENTS_OFF);
    a.test32_ri(RDX, FDE_REG_REGISTERED);
    a.jcc_to(Jcc::Je, reap_lp)?;
    a.call_to(enqueue_ready)?;
    a.jmp_to(reap_lp)?;
    let po_resubmit_pos = a.pos();
    a.patch(po_resubmit, po_resubmit_pos)?;
    a.alu32_ri(4, RCX, !(FDF_WR_WAITING_POLLOUT as i32));
    a.mov_mr32(RSI, FDE_FLAGS_OFF, RCX);
    a.call_to(queue_send)?;
    a.jmp_to(reap_lp)?;
    // Normal user EPOLLOUT completion
    let po_user_pos = a.pos();
    a.patch(po_user, po_user_pos)?;
    a.patch(po_user2, po_user_pos)?;
    a.alu32_ri(4, R13, 0x1C);
    a.mov_rm32(RDX, RSI, FDE_REG_EVENTS_OFF);
    a.test32_ri(RDX, 4);
    let po_keep_out_bit = a.jcc_fwd(Jcc::Jne);
    a.alu32_ri(4, R13, 0x18);
    let po_keep_out_bit_pos = a.pos();
    a.patch(po_keep_out_bit, po_keep_out_bit_pos)?;
    a.alu32_rr(0x85, R13, R13);
    a.jcc_to(Jcc::Je, reap_lp)?;
    a.mov_rm32(RCX, RSI, FDE_READY_EVENTS_OFF);
    a.alu32_rr(0x09, RCX, R13);
    a.mov_mr32(RSI, FDE_READY_EVENTS_OFF, RCX);
    a.test32_ri(RDX, FDE_REG_REGISTERED);
    a.jcc_to(Jcc::Je, reap_lp)?;
    a.alu32_ri(4, RDX, 0x1D);
    a.alu32_ri(1, RDX, 0x18);
    a.alu32_rr(0x85, RCX, RDX);
    a.jcc_to(Jcc::Je, reap_lp)?;
    a.call_to(enqueue_ready)?;
    a.jmp_to(reap_lp)?;
    // Transient -EINTR/-EAGAIN or EPOLLRDHUP (now FDF_PEER_RDHUP): re-arm via queue_poll_out / rearm_q.
    let po_rearm_pos = a.pos();
    a.patch(po_rearm_eintr, po_rearm_pos)?;
    a.patch(po_rearm_eagain, po_rearm_pos)?;
    a.patch(po_rearm_rdhup, po_rearm_pos)?;
    a.mov_rm32(RCX, RSI, FDE_FLAGS_OFF);
    a.test32_ri(RCX, FDF_WR_WAITING_POLLOUT);
    let po_ra_chk_usr = a.jcc_fwd(Jcc::Je);
    a.movzx_rm16(RAX, RSI, FDE_WR_LEN_OFF);
    a.alu32_rr(0x85, RAX, RAX);
    let po_ra_chk_usr2 = a.jcc_fwd(Jcc::Je);
    a.call_to(queue_poll_out)?;
    a.jmp_to(reap_lp)?;
    let po_ra_chk_usr_pos = a.pos();
    a.patch(po_ra_chk_usr, po_ra_chk_usr_pos)?;
    a.patch(po_ra_chk_usr2, po_ra_chk_usr_pos)?;
    a.mov_rm32(RDX, RSI, FDE_REG_EVENTS_OFF);
    a.alu32_ri(4, RDX, (FDE_REG_REGISTERED | 4) as i32);
    a.alu32_ri(7, RDX, (FDE_REG_REGISTERED | 4) as i32);
    a.jcc_to(Jcc::Jne, reap_lp)?;
    a.movzx_rm16(RAX, RSI, FDE_WR_LEN_OFF);
    a.alu32_rr(0x85, RAX, RAX);
    a.jcc_to(Jcc::Jne, reap_lp)?;
    a.test32_ri(RCX, FDF_WR_INFLIGHT);
    a.jcc_to(Jcc::Jne, reap_lp)?;
    a.alu32_ri(1, RCX, FDF_NEED_REARM_POLL_OUT as i32);
    a.mov_mr32(RSI, FDE_FLAGS_OFF, RCX);
    a.call_to(enqueue_rearm)?;
    a.jmp_to(reap_lp)?;

    // --- CQE: UD_OP_AUX_EPOLL ---
    let is_aux_pos = a.pos();
    a.patch(is_aux, is_aux_pos)?;
    emit_x64_reap_aux_epoll(a, c, queue_send, reap_lp)?;

    let reap_done_pos = a.pos();
    a.patch(reap_done, reap_done_pos)?;
    a.pop(R14);
    a.pop(R13);
    a.pop(R12);
    a.ret();

    Ok(reap_cqes)
}

fn emit_x64_reap_aux_epoll(
    a: &mut X64Buf<'_>,
    c: &X64CoreHelpers,
    queue_send: usize,
    reap_lp: usize,
) -> Result<(), AotError> {
    let alloc_sqe = c.alloc_sqe;
    let enqueue_ready = c.enqueue_ready;
    let free_wr_slot = c.free_wr_slot;

    a.mov_mi32(RBX, INST_AUX_POLL_INFLIGHT_OFF, 0);
    a.alu64_ri(7, R13, -125); // -ECANCELED
    a.jcc_to(Jcc::Je, reap_lp)?;
    a.movsx_rm32(RDI, RBX, INST_AUX_EPFD_OFF);
    a.alu64_rr(0x85, RDI, RDI);
    a.jcc_to(Jcc::Js, reap_lp)?;

    let aux_drain_lp = a.pos();
    a.movsx_rm32(RDI, RBX, INST_AUX_EPFD_OFF);
    a.lea_disp(RSI, RBX, INST_AUX_EV_BUF_OFF);
    a.mov_ri32(RDX, 16);
    a.xor_rr32(R10, R10); // timeout = 0
    a.mov_ri32(RAX, 232); // SYS_epoll_wait
    a.syscall();
    a.alu64_rr(0x85, RAX, RAX);
    let aux_drain_done = a.jcc_fwd(Jcc::Jle);
    a.mov_rr(R12, RAX); // r12 = n (1..=16)
    a.xor_rr32(R13, R13); // r13 = idx
    a.lea_disp(R14, RBX, INST_AUX_EV_BUF_OFF); // r14 = ev_ptr

    let aux_ev_lp = a.pos();
    a.alu64_rr(0x39, R13, R12);
    let aux_batch_done = a.jcc_fwd(Jcc::Jae);
    a.mov_rm32(R8, R14, 0); // r8d = ev.events
    a.mov_rm64(RDI, R14, 4); // rdi = vfd
    a.alu64_ri(0, R14, 12); // sizeof(packed epoll_event) == 12
    a.alu64_ri(0, R13, 1);
    a.alu64_ri(7, RDI, 1024);
    a.jcc_to(Jcc::Jae, aux_ev_lp)?;
    a.lea_fde(RSI, RBX, RDI, RCX);
    a.mov_rm32(RCX, RSI, FDE_FLAGS_OFF);
    a.test32_ri(RCX, FDF_AUX_POLL_OUT);
    a.jcc_to(Jcc::Je, aux_ev_lp)?;
    a.alu32_ri(4, RCX, !(FDF_AUX_POLL_OUT as i32));
    a.mov_mr32(RSI, FDE_FLAGS_OFF, RCX);
    a.mov_rm32(RAX, RBX, INST_AUX_COUNT_OFF);
    a.alu32_rr(0x85, RAX, RAX);
    let aux_cnt_z = a.jcc_fwd(Jcc::Je);
    a.alu32_ri(5, RAX, 1);
    a.mov_mr32(RBX, INST_AUX_COUNT_OFF, RAX);
    let aux_cnt_z_pos = a.pos();
    a.patch(aux_cnt_z, aux_cnt_z_pos)?;
    // Remove fired oneshot fd from aux_epfd (preserves R8, R12..R14, RDI/RSI saved on stack)
    a.push(R8);
    a.push(RDI);
    a.push(RSI);
    a.mov_rm32(RDX, RSI, FDE_OS_FD_OFF);
    a.movsx_rm32(RDI, RBX, INST_AUX_EPFD_OFF);
    a.mov_ri32(RSI, 2); // EPOLL_CTL_DEL
    a.xor_rr32(R10, R10);
    a.mov_ri32(RAX, 233); // SYS_epoll_ctl
    a.syscall();
    a.pop(RSI);
    a.pop(RDI);
    a.pop(R8);
    a.mov_rm32(RCX, RSI, FDE_FLAGS_OFF);
    a.test32_ri(RCX, FDF_CLOSING);
    a.jcc_to(Jcc::Jne, aux_ev_lp)?;
    a.alu32_ri(4, R8, 0x1C);
    a.alu32_rr(0x85, R8, R8);
    a.jcc_to(Jcc::Je, aux_ev_lp)?;
    // Internal staged write waiting for POLLOUT?
    a.test32_ri(RCX, FDF_WR_WAITING_POLLOUT);
    let aux_user = a.jcc_fwd(Jcc::Je);
    a.movzx_rm16(RAX, RSI, FDE_WR_LEN_OFF);
    a.alu32_rr(0x85, RAX, RAX);
    let aux_user2 = a.jcc_fwd(Jcc::Je);
    a.alu32_ri(4, RCX, !(FDF_WR_WAITING_POLLOUT as i32));
    a.mov_mr32(RSI, FDE_FLAGS_OFF, RCX);
    a.test32_ri(R8, 0x04);
    let aux_resub = a.jcc_fwd(Jcc::Jne);
    a.mov_mi32(RSI, FDE_WR_OFF_OFF, 0);
    a.push(R8);
    a.push(RDI);
    a.movsx_rm16(RDI, RSI, FDE_WR_SLOT_OFF);
    a.mov_ri32(RAX, 0xFFFF);
    a.mov_mr16(RSI, FDE_WR_SLOT_OFF, RAX);
    a.call_to(free_wr_slot)?;
    a.pop(RDI);
    a.pop(R8);
    a.mov_mi32(RSI, FDE_WR_ERR_OFF, (-32_i32).cast_unsigned());
    a.alu32_ri(4, R8, 0x18);
    a.mov_rm32(RCX, RSI, FDE_READY_EVENTS_OFF);
    a.alu32_rr(0x09, RCX, R8);
    a.mov_mr32(RSI, FDE_READY_EVENTS_OFF, RCX);
    a.mov_rm32(RDX, RSI, FDE_REG_EVENTS_OFF);
    a.test32_ri(RDX, FDE_REG_REGISTERED);
    a.jcc_to(Jcc::Je, aux_ev_lp)?;
    a.call_to(enqueue_ready)?;
    a.jmp_to(aux_ev_lp)?;
    let aux_resub_pos = a.pos();
    a.patch(aux_resub, aux_resub_pos)?;
    a.call_to(queue_send)?;
    a.jmp_to(aux_ev_lp)?;

    // User EPOLLOUT completion
    let aux_user_pos = a.pos();
    a.patch(aux_user, aux_user_pos)?;
    a.patch(aux_user2, aux_user_pos)?;
    a.mov_rm32(RDX, RSI, FDE_REG_EVENTS_OFF);
    a.test32_ri(RDX, 4);
    let aux_keep_out = a.jcc_fwd(Jcc::Jne);
    a.alu32_ri(4, R8, 0x18);
    let aux_keep_out_pos = a.pos();
    a.patch(aux_keep_out, aux_keep_out_pos)?;
    a.alu32_rr(0x85, R8, R8);
    a.jcc_to(Jcc::Je, aux_ev_lp)?;
    a.mov_rm32(RCX, RSI, FDE_READY_EVENTS_OFF);
    a.alu32_rr(0x09, RCX, R8);
    a.mov_mr32(RSI, FDE_READY_EVENTS_OFF, RCX);
    a.test32_ri(RDX, FDE_REG_REGISTERED);
    a.jcc_to(Jcc::Je, aux_ev_lp)?;
    a.alu32_ri(4, RDX, 0x1D);
    a.alu32_ri(1, RDX, 0x18);
    a.alu32_rr(0x85, RCX, RDX);
    a.jcc_to(Jcc::Je, aux_ev_lp)?;
    a.call_to(enqueue_ready)?;
    a.jmp_to(aux_ev_lp)?;

    let aux_batch_done_pos = a.pos();
    a.patch(aux_batch_done, aux_batch_done_pos)?;
    a.alu64_ri(7, R12, 16);
    a.jcc_to(Jcc::Je, aux_drain_lp)?;

    let aux_drain_done_pos = a.pos();
    a.patch(aux_drain_done, aux_drain_done_pos)?;
    a.mov_rm32(RCX, RBX, INST_AUX_COUNT_OFF);
    a.alu32_rr(0x85, RCX, RCX);
    a.jcc_to(Jcc::Je, reap_lp)?;
    a.mov_rm32(RCX, RBX, INST_AUX_POLL_INFLIGHT_OFF);
    a.alu32_rr(0x85, RCX, RCX);
    a.jcc_to(Jcc::Jne, reap_lp)?;
    a.call_to(alloc_sqe)?;
    a.mov_mi8(RAX, 0, IORING_OP_POLL_ADD);
    a.mov_rm32(RCX, RBX, INST_AUX_EPFD_OFF);
    a.mov_mr32(RAX, 4, RCX);
    a.mov_mi32(RAX, 28, 0x19);
    a.mov_ri32(RCX, UD_OP_AUX_EPOLL << 16);
    a.mov_mr64(RAX, 32, RCX);
    a.mov_mi32(RBX, INST_AUX_POLL_INFLIGHT_OFF, 1);
    a.mov_rm32(RCX, RBX, INST_TOTAL_INFLIGHT_OFF);
    a.alu32_ri(0, RCX, 1);
    a.mov_mr32(RBX, INST_TOTAL_INFLIGHT_OFF, RCX);
    a.jmp_to(reap_lp)?;
    Ok(())
}

fn emit_x64_cancel_env_flush(
    a: &mut X64Buf<'_>,
    c: &X64CoreHelpers,
    reap_cqes: usize,
) -> Result<(usize, usize, usize), AotError> {
    let lock_inst = c.lock_inst;
    let unlock_inst = c.unlock_inst;
    let flush_sq = c.flush_sq;
    let alloc_sqe = c.alloc_sqe;

    // ---------------------------------------------------------------------
    // Helper 16: cancel_and_drain (rbx = inst, rdi = vfd, rsi = entry_ptr, edx = flush_wr_first, r15 = meta).
    // Sets FDF_CLOSING, flushes pending WR if requested, cancels & reaps ALL inflight ops on `vfd`
    // until (entry.flags & FDF_ANY_INFLIGHT) == 0, then clears FDF_CLOSING.
    // Preserves rbx, rbp, r12..r15, rdi, rsi.
    // ---------------------------------------------------------------------
    a.align16();
    let cancel_and_drain = a.pos();
    a.push(R12);
    a.push(R13);
    a.push(RDI);
    a.push(RSI);
    a.mov_rr(R12, RDI); // vfd
    a.mov_rr(R13, RSI); // entry
                        // If flush_wr_first != 0 and (flags & FDF_WR_INFLIGHT) != 0, flush SQ & reap BEFORE setting FDF_CLOSING
                        // so pending MSG_DONTWAIT sends actually transmit bytes!
    a.alu32_rr(0x85, RDX, RDX);
    let cd_no_fl = a.jcc_fwd(Jcc::Je);
    a.mov_rm32(RAX, R13, FDE_FLAGS_OFF);
    a.test32_ri(RAX, FDF_WR_INFLIGHT);
    let cd_no_fl2 = a.jcc_fwd(Jcc::Je);
    a.call_to(flush_sq)?;
    a.call_to(reap_cqes)?;
    let cd_no_fl_pos = a.pos();
    a.patch(cd_no_fl, cd_no_fl_pos)?;
    a.patch(cd_no_fl2, cd_no_fl_pos)?;

    // Set FDF_CLOSING and remove from aux_epfd if FDF_AUX_POLL_OUT is set
    a.mov_rm32(RAX, R13, FDE_FLAGS_OFF);
    a.alu32_ri(1, RAX, FDF_CLOSING as i32);
    a.test32_ri(RAX, FDF_AUX_POLL_OUT);
    let cd_no_aux = a.jcc_fwd(Jcc::Je);
    a.alu32_ri(4, RAX, !(FDF_AUX_POLL_OUT as i32));
    a.mov_mr32(R13, FDE_FLAGS_OFF, RAX);
    a.mov_rm32(RCX, RBX, INST_AUX_COUNT_OFF);
    a.alu32_rr(0x85, RCX, RCX);
    let cd_aux_cnt_z = a.jcc_fwd(Jcc::Je);
    a.alu32_ri(5, RCX, 1);
    a.mov_mr32(RBX, INST_AUX_COUNT_OFF, RCX);
    let cd_aux_cnt_z_pos = a.pos();
    a.patch(cd_aux_cnt_z, cd_aux_cnt_z_pos)?;
    a.movsx_rm32(RDI, RBX, INST_AUX_EPFD_OFF);
    a.alu64_rr(0x85, RDI, RDI);
    let cd_aux_closed = a.jcc_fwd(Jcc::Js);
    a.mov_ri32(RSI, 2); // EPOLL_CTL_DEL
    a.mov_rm32(RDX, R13, FDE_OS_FD_OFF);
    a.xor_rr32(R10, R10);
    a.mov_ri32(RAX, 233); // SYS_epoll_ctl
    a.syscall();
    let cd_aux_done = a.jmp_fwd();
    let cd_no_aux_pos = a.pos();
    a.patch(cd_no_aux, cd_no_aux_pos)?;
    a.mov_mr32(R13, FDE_FLAGS_OFF, RAX);
    let cd_aux_done_pos = a.pos();
    a.patch(cd_aux_closed, cd_aux_done_pos)?;
    a.patch(cd_aux_done, cd_aux_done_pos)?;
    // Flush any unsubmitted ops first so kernel knows about them before ASYNC_CANCEL
    a.call_to(flush_sq)?;
    a.call_to(reap_cqes)?;

    // Queue targeted IORING_OP_ASYNC_CANCEL for every still-inflight op on this entry
    let cd_emit_cancel = |a: &mut X64Buf<'_>,
                          flag_bit: u32,
                          op_kind: u32,
                          gen_off: i32,
                          slot_off: Option<i32>|
     -> Result<(), AotError> {
        a.mov_rm32(RAX, R13, FDE_FLAGS_OFF);
        a.test32_ri(RAX, flag_bit);
        let skip = a.jcc_fwd(Jcc::Je);
        a.call_to(alloc_sqe)?; // rax = sqe
        a.mov_mi8(RAX, 0, IORING_OP_ASYNC_CANCEL);
        // Reconstruct exact target user_data in rcx
        a.mov_rm32(RCX, R13, gen_off);
        a.shl64_ri(RCX, 32);
        if let Some(soff) = slot_off {
            a.movzx_rm16(RDX, R13, soff);
            a.alu32_ri(4, RDX, 0xFF);
            a.shl64_ri(RDX, 24);
        } else {
            a.mov_ri32(RDX, 0xFF << 24);
        }
        a.alu64_rr(0x09, RCX, RDX);
        a.mov_ri32(RDX, op_kind << 16);
        a.alu64_rr(0x09, RDX, R12);
        a.alu64_rr(0x09, RCX, RDX);
        a.mov_mr64(RAX, 16, RCX); // sqe.addr = target user_data
        a.mov_ri32(RDX, UD_OP_CANCEL << 16);
        a.mov_mr64(RAX, 32, RDX); // sqe.user_data = CANCEL
        let done = a.pos();
        a.patch(skip, done)?;
        Ok(())
    };
    cd_emit_cancel(
        a,
        FDF_RD_INFLIGHT,
        UD_OP_READ,
        FDE_RD_UD_GEN_OFF,
        Some(FDE_RD_SLOT_OFF),
    )?;
    cd_emit_cancel(
        a,
        FDF_WR_INFLIGHT,
        UD_OP_WRITE,
        FDE_WR_UD_GEN_OFF,
        Some(FDE_WR_SLOT_OFF),
    )?;
    cd_emit_cancel(
        a,
        FDF_POLL_IN_INFLIGHT,
        UD_OP_POLL_IN,
        FDE_PIN_UD_GEN_OFF,
        None,
    )?;
    cd_emit_cancel(
        a,
        FDF_POLL_OUT_INFLIGHT,
        UD_OP_POLL_OUT,
        FDE_POUT_UD_GEN_OFF,
        None,
    )?;

    a.call_to(flush_sq)?;
    a.call_to(reap_cqes)?;

    // Wait loop until all inflight bits on this entry are 0!
    let cd_wait_lp = a.pos();
    a.mov_rm32(RAX, R13, FDE_FLAGS_OFF);
    a.test32_ri(RAX, FDF_ANY_INFLIGHT);
    let cd_done = a.jcc_fwd(Jcc::Je);
    // io_uring_enter(ring_fd, 0, 1, GETEVENTS, NULL, 0)
    a.movsx_rm32(RDI, RBX, INST_RING_FD_OFF);
    a.xor_rr32(RSI, RSI);
    a.mov_ri32(RDX, 1);
    a.mov_ri32(R10, IORING_ENTER_GETEVENTS);
    a.xor_rr32(R8, R8);
    a.xor_rr32(R9, R9);
    a.mov_ri32(RAX, SYS_IO_URING_ENTER);
    a.syscall();
    a.call_to(reap_cqes)?;
    a.jmp_to(cd_wait_lp)?;

    let cd_done_pos = a.pos();
    a.patch(cd_done, cd_done_pos)?;
    // Clear FDF_CLOSING
    a.mov_rm32(RAX, R13, FDE_FLAGS_OFF);
    a.alu32_ri(4, RAX, !(FDF_CLOSING as i32));
    a.mov_mr32(R13, FDE_FLAGS_OFF, RAX);
    a.pop(RSI);
    a.pop(RDI);
    a.pop(R13);
    a.pop(R12);
    a.ret();

    // ---------------------------------------------------------------------
    // Helper 17: probe_env (r15 = meta) -> eax = 1 (enabled) or 2 (disabled).
    // Scans `init_rsp` envp once for `RUL_IO_URING=0|off|OFF|false|FALSE`, caches in `[vfd_base + 12]`.
    // Preserves rbx, rbp, r12..r15.
    // ---------------------------------------------------------------------
    a.align16();
    let probe_env = a.pos();
    a.mov_rm64(RDX, R15, SC_VFD_BASE_OFF);
    a.mov_rm32(RAX, RDX, VFD_HDR_ENV_STATE_OFF);
    a.alu32_rr(0x85, RAX, RAX);
    let env_cached = a.jcc_fwd(Jcc::Jne);

    // Default result = 1 (enabled) unless `RUL_IO_URING=0|off|false` is found.
    let mut env_enable_patches = Vec::new();
    let mut env_disable_patches = Vec::new();
    a.mov_rm64(RAX, R15, SC_INIT_RSP_OFF);
    a.alu64_rr(0x85, RAX, RAX);
    env_enable_patches.push(a.jcc_fwd(Jcc::Je));
    a.lea_disp(RCX, R15, SC_SHARED_ZERO_ARGC_OFF);
    a.alu64_rr(0x39, RAX, RCX);
    env_enable_patches.push(a.jcc_fwd(Jcc::Je));
    // argc = [rax]; validate <= 0x10_0000 and argv[argc] == NULL
    a.mov_rm64(RCX, RAX, 0);
    a.alu64_ri(7, RCX, 0x10_0000);
    env_enable_patches.push(a.jcc_fwd(Jcc::Ja));
    a.lea_sib(RSI, RAX, RCX, 3, 8); // &argv[argc]
    a.mov_rm64(RAX, RSI, 0);
    a.alu64_rr(0x85, RAX, RAX);
    env_enable_patches.push(a.jcc_fwd(Jcc::Jne));
    a.alu64_ri(0, RSI, 8); // &envp[0]

    // Scan up to 65536 envp entries for prefix "RUL_IO_URING=" (13 bytes)
    a.mov_ri32(RCX, 65536);
    let env_lp = a.pos();
    a.alu32_rr(0x85, RCX, RCX);
    env_enable_patches.push(a.jcc_fwd(Jcc::Je));
    a.alu32_ri(5, RCX, 1);
    a.mov_rm64(RDI, RSI, 0);
    a.alu64_ri(0, RSI, 8);
    a.alu64_rr(0x85, RDI, RDI);
    env_enable_patches.push(a.jcc_fwd(Jcc::Je));
    // Check first byte 'R' before reading 8 bytes (avoids page-crossing read on short strings!)
    a.movzx_rm8(RAX, RDI, 0);
    a.alu32_ri(7, RAX, b'R' as i32);
    a.jcc_to(Jcc::Jne, env_lp)?;
    // Byte-by-byte match "RUL_IO_URING=" (safe against short strings at page end!)
    for (idx, &ch) in b"RUL_IO_URING=".iter().enumerate().skip(1) {
        a.movzx_rm8(RAX, RDI, idx as i32);
        a.alu32_ri(7, RAX, i32::from(ch));
        a.jcc_to(Jcc::Jne, env_lp)?;
    }
    // Matched "RUL_IO_URING="! Inspect value at [rdi + 13..]:
    // "0\0"
    a.movzx_rm8(RAX, RDI, 13);
    a.alu32_ri(7, RAX, b'0' as i32);
    let not_zero = a.jcc_fwd(Jcc::Jne);
    a.movzx_rm8(RAX, RDI, 14);
    a.alu32_rr(0x85, RAX, RAX);
    env_disable_patches.push(a.jcc_fwd(Jcc::Je));
    env_enable_patches.push(a.jmp_fwd());
    // "off\0" / "OFF\0"
    let not_zero_pos = a.pos();
    a.patch(not_zero, not_zero_pos)?;
    a.alu32_ri(1, RAX, 0x20); // lowercase ASCII
    a.alu32_ri(7, RAX, b'o' as i32);
    let not_off = a.jcc_fwd(Jcc::Jne);
    a.movzx_rm8(RAX, RDI, 14);
    a.alu32_ri(1, RAX, 0x20);
    a.alu32_ri(7, RAX, b'f' as i32);
    env_enable_patches.push(a.jcc_fwd(Jcc::Jne));
    a.movzx_rm8(RAX, RDI, 15);
    a.alu32_ri(1, RAX, 0x20);
    a.alu32_ri(7, RAX, b'f' as i32);
    env_enable_patches.push(a.jcc_fwd(Jcc::Jne));
    a.movzx_rm8(RAX, RDI, 16);
    a.alu32_rr(0x85, RAX, RAX);
    env_disable_patches.push(a.jcc_fwd(Jcc::Je));
    env_enable_patches.push(a.jmp_fwd());
    // "false\0" / "FALSE\0"
    let not_off_pos = a.pos();
    a.patch(not_off, not_off_pos)?;
    a.alu32_ri(7, RAX, b'f' as i32);
    env_enable_patches.push(a.jcc_fwd(Jcc::Jne));
    for (idx, &ch) in b"alse".iter().enumerate() {
        a.movzx_rm8(RAX, RDI, 14 + idx as i32);
        a.alu32_ri(1, RAX, 0x20);
        a.alu32_ri(7, RAX, i32::from(ch));
        env_enable_patches.push(a.jcc_fwd(Jcc::Jne));
    }
    a.movzx_rm8(RAX, RDI, 18);
    a.alu32_rr(0x85, RAX, RAX);
    env_disable_patches.push(a.jcc_fwd(Jcc::Je));
    env_enable_patches.push(a.jmp_fwd());

    let env_en_pos = a.pos();
    a.patch_all(&env_enable_patches, env_en_pos)?;
    a.mov_ri32(RAX, 1);
    let env_store = a.jmp_fwd();
    let env_dis_pos = a.pos();
    a.patch_all(&env_disable_patches, env_dis_pos)?;
    a.mov_ri32(RAX, 2);
    let env_store_pos = a.pos();
    a.patch(env_store, env_store_pos)?;
    a.mov_mr32(RDX, VFD_HDR_ENV_STATE_OFF, RAX);
    let env_cached_pos = a.pos();
    a.patch(env_cached, env_cached_pos)?;
    a.ret();

    // =====================================================================
    // Public Stub 7 (emitted before Read so Read can call it): IoUringFlushAll
    // In: r15 = meta. Preserves ALL regs except rax, r11.
    // =====================================================================
    a.align16();
    let flush_all = a.pos();
    a.mov_rm64(RAX, R15, SC_VFD_BASE_OFF);
    a.alu64_rr(0x85, RAX, RAX);
    let fa_ret0 = a.jcc_fwd(Jcc::Je);
    a.mov_rm32(RAX, RAX, VFD_HDR_WR_PENDING_OFF);
    a.alu32_rr(0x85, RAX, RAX);
    let fa_ret1 = a.jcc_fwd(Jcc::Je);
    a.push(RBX);
    a.push(RCX);
    a.push(RDX);
    a.push(RSI);
    a.push(RDI);
    a.push(R8);
    a.push(R9);
    a.push(R10);
    a.push(R12);
    a.push(R13);
    a.mov_rm64(RAX, R15, SC_VFD_BASE_OFF);
    a.mov_rm64(R12, RAX, VFD_HDR_GLOBAL_PTR_OFF);
    a.alu64_rr(0x85, R12, R12);
    let fa_done = a.jcc_fwd(Jcc::Je);
    a.mov_ri32(R13, 3);
    let fa_lp = a.pos();
    a.mov_rm64_sib(RBX, R12, R13, 3, GLOBAL_EP_INST_OFF);
    a.alu64_rr(0x85, RBX, RBX);
    let fa_next = a.jcc_fwd(Jcc::Je);
    a.call_to(lock_inst)?;
    a.call_to(flush_sq)?;
    a.call_to(unlock_inst)?;
    let fa_next_pos = a.pos();
    a.patch(fa_next, fa_next_pos)?;
    a.alu32_ri(0, R13, 1);
    a.alu32_ri(7, R13, 1024);
    a.jcc_to(Jcc::Jb, fa_lp)?;
    let fa_done_pos = a.pos();
    a.patch(fa_done, fa_done_pos)?;
    a.pop(R13);
    a.pop(R12);
    a.pop(R10);
    a.pop(R9);
    a.pop(R8);
    a.pop(RDI);
    a.pop(RSI);
    a.pop(RDX);
    a.pop(RCX);
    a.pop(RBX);
    let fa_ret_pos = a.pos();
    a.patch(fa_ret0, fa_ret_pos)?;
    a.patch(fa_ret1, fa_ret_pos)?;
    a.ret();

    Ok((cancel_and_drain, probe_env, flush_all))
}

fn emit_x64_stub_create(a: &mut X64Buf<'_>, h: &X64Helpers) -> Result<usize, AotError> {
    // =====================================================================
    // Public Stub 1: IoUringCreate
    // In: rdi = epfd vfd (3..1023), r15 = meta.
    // Out: rax = ring_fd >= 3 on success, or -1 on fallback/error (all partial resources freed!).
    // Preserves: rbx, rbp, r8, r9, r10, r12, r13, r14, r15.
    // =====================================================================
    a.align16();
    let create = a.pos();
    for &r in &[RBX, RBP, R8, R9, R10, R12, R13, R14] {
        a.push(r);
    }
    a.mov_rr(R12, RDI); // r12 = guest epfd vfd

    // 1. Check RUL_IO_URING env var
    a.call_to(h.probe_env)?;
    a.alu32_ri(7, RAX, 1);
    let cr_fail_early = a.jcc_fwd(Jcc::Jne);

    // 2. Allocate IoUringInst (1,122,304 B, MADV_NOHUGEPAGE)
    a.mov_ri32(RSI, INST_MMAP_BYTES);
    a.emit_mmap_anon_nohuge()?;
    a.mov_ri64(RCX, (-4095_i64).cast_unsigned());
    a.alu64_rr(0x39, RAX, RCX);
    let cr_fail_early2 = a.jcc_fwd(Jcc::Jae);
    a.mov_rr(RBX, RAX); // rbx = inst

    // 3. Call SYS_io_uring_setup(256, &inst.params) with IORING_SETUP_CQSIZE
    a.lea_disp(RSI, RBX, INST_PARAMS_OFF);
    a.mov_mi32(RSI, 4, IORING_CQ_ENTRIES); // cq_entries
    a.mov_mi32(RSI, 8, IORING_SETUP_CQSIZE); // flags
    a.mov_ri32(RDI, IORING_SQ_ENTRIES);
    a.mov_ri32(RAX, SYS_IO_URING_SETUP);
    a.syscall();
    a.alu64_rr(0x85, RAX, RAX);
    let cr_fail_unmap_inst1 = a.jcc_fwd(Jcc::Js);
    a.mov_rr(R13, RAX); // r13 = ring_fd

    // Relocate ring_fd >= 3 if 0..=2 (same safety invariant as SysEpollCreate)
    a.alu64_ri(7, R13, 3);
    let cr_fd_ge3 = a.jcc_fwd(Jcc::Jge);
    a.mov_rr(RDI, R13);
    a.mov_ri32(RSI, LINUX_F_DUPFD_CLOEXEC);
    a.mov_ri32(RDX, 3);
    a.mov_ri32(RAX, 72); // SYS_fcntl
    a.syscall();
    a.push(RAX);
    a.mov_rr(RDI, R13);
    a.mov_ri32(RAX, 3); // SYS_close(old)
    a.syscall();
    a.pop(RAX);
    a.alu64_rr(0x85, RAX, RAX);
    let cr_fail_unmap_inst3 = a.jcc_fwd(Jcc::Js);
    a.mov_rr(R13, RAX);
    let cr_fd_ge3_pos = a.pos();
    a.patch(cr_fd_ge3, cr_fd_ge3_pos)?;
    a.mov_mr32(RBX, INST_RING_FD_OFF, R13);

    // 4. Verify required kernel features: IORING_FEAT_SINGLE_MMAP | IORING_FEAT_EXT_ARG
    a.lea_disp(R14, RBX, INST_PARAMS_OFF);
    a.mov_rm32(RAX, R14, 20); // params.features
    a.mov_mr32(RBX, INST_FEATURES_OFF, RAX);
    a.alu32_ri(4, RAX, IORING_FEAT_REQUIRED as i32);
    a.alu32_ri(7, RAX, IORING_FEAT_REQUIRED as i32);
    let cr_fail_close_fd1 = a.jcc_fwd(Jcc::Jne);

    // 5. Compute single-mmap ring size = max(sq_off.array + sq_entries*4, cq_off.cqes + cq_entries*16)
    a.mov_rm32(RAX, R14, 0); // sq_entries
    a.mov_mr32(RBX, INST_SQ_ENTRIES_OFF, RAX);
    a.shl64_ri(RAX, 2);
    a.mov_rm32(RCX, R14, 64); // sq_off.array
    a.alu64_rr(0x01, RAX, RCX); // sq_sz
    a.mov_rm32(RDX, R14, 4); // cq_entries
    a.mov_mr32(RBX, INST_CQ_ENTRIES_OFF, RDX);
    a.shl64_ri(RDX, 4);
    a.mov_rm32(RCX, R14, 100); // cq_off.cqes
    a.alu64_rr(0x01, RDX, RCX); // cq_sz
    a.alu64_rr(0x39, RDX, RAX);
    let cr_keep_sq_sz = a.jcc_fwd(Jcc::Jbe);
    a.mov_rr(RAX, RDX);
    let cr_keep_sq_sz_pos = a.pos();
    a.patch(cr_keep_sq_sz, cr_keep_sq_sz_pos)?;
    a.mov_mr64(RBX, INST_SQ_RING_SZ_OFF, RAX);

    // mmap(NULL, sq_ring_sz, PROT_READ|PROT_WRITE, MAP_SHARED|MAP_POPULATE, ring_fd, 0)
    a.xor_rr32(RDI, RDI);
    a.mov_rr(RSI, RAX);
    a.mov_ri32(RDX, 3);
    a.mov_ri32(R10, 0x8001); // MAP_SHARED | MAP_POPULATE
    a.mov_rr(R8, R13);
    a.mov_ri64(R9, IORING_OFF_SQ_RING);
    a.mov_ri32(RAX, 9);
    a.syscall();
    a.mov_ri64(RCX, (-4095_i64).cast_unsigned());
    a.alu64_rr(0x39, RAX, RCX);
    let cr_fail_close_fd2 = a.jcc_fwd(Jcc::Jae);
    a.mov_mr64(RBX, INST_SQ_RING_PTR_OFF, RAX);

    // 6. mmap SQEs: sq_entries * 64 at IORING_OFF_SQES
    a.mov_rm32(RSI, RBX, INST_SQ_ENTRIES_OFF);
    a.shl64_ri(RSI, 6);
    a.mov_mr64(RBX, INST_SQES_SZ_OFF, RSI);
    a.xor_rr32(RDI, RDI);
    a.mov_ri32(RDX, 3);
    a.mov_ri32(R10, 0x8001);
    a.mov_rr(R8, R13);
    a.mov_ri64(R9, IORING_OFF_SQES);
    a.mov_ri32(RAX, 9);
    a.syscall();
    a.mov_ri64(RCX, (-4095_i64).cast_unsigned());
    a.alu64_rr(0x39, RAX, RCX);
    let cr_fail_unmap_ring1 = a.jcc_fwd(Jcc::Jae);
    a.mov_mr64(RBX, INST_SQES_PTR_OFF, RAX);

    // 7. Populate ring pointers & masks from `params` (r14) and `sq_ring_ptr` (r8)
    a.mov_rm64(R8, RBX, INST_SQ_RING_PTR_OFF);
    // sq_head_ptr = r8 + sq_off.head(40)
    a.mov_rm32(RAX, R14, 40);
    a.alu64_rr(0x01, RAX, R8);
    a.mov_mr64(RBX, INST_SQ_HEAD_PTR_OFF, RAX);
    // sq_tail_ptr = r8 + sq_off.tail(44)
    a.mov_rm32(RAX, R14, 44);
    a.alu64_rr(0x01, RAX, R8);
    a.mov_mr64(RBX, INST_SQ_TAIL_PTR_OFF, RAX);
    a.mov_rm32(RCX, RAX, 0);
    a.mov_mr32(RBX, INST_SQ_TAIL_SHADOW_OFF, RCX);
    // sq_mask = *(u32*)(r8 + sq_off.ring_mask(48))
    a.mov_rm32(RAX, R14, 48);
    a.alu64_rr(0x01, RAX, R8);
    a.mov_rm32(RAX, RAX, 0);
    a.mov_mr32(RBX, INST_SQ_MASK_OFF, RAX);
    // sq_array_ptr = r8 + sq_off.array(64); pre-populate identity mapping sq_array[i] = i
    a.mov_rm32(RAX, R14, 64);
    a.alu64_rr(0x01, RAX, R8);
    a.mov_mr64(RBX, INST_SQ_ARRAY_PTR_OFF, RAX);
    a.mov_rm32(RCX, RBX, INST_SQ_ENTRIES_OFF);
    a.xor_rr32(RDX, RDX);
    let sq_arr_lp = a.pos();
    a.mov_mr32_sib(RAX, RDX, 2, 0, RDX);
    a.alu32_ri(0, RDX, 1);
    a.alu32_rr(0x39, RDX, RCX);
    a.jcc_to(Jcc::Jb, sq_arr_lp)?;
    // cq_head_ptr = r8 + cq_off.head(80)
    a.mov_rm32(RAX, R14, 80);
    a.alu64_rr(0x01, RAX, R8);
    a.mov_mr64(RBX, INST_CQ_HEAD_PTR_OFF, RAX);
    // cq_tail_ptr = r8 + cq_off.tail(84)
    a.mov_rm32(RAX, R14, 84);
    a.alu64_rr(0x01, RAX, R8);
    a.mov_mr64(RBX, INST_CQ_TAIL_PTR_OFF, RAX);
    // cq_mask = *(u32*)(r8 + cq_off.ring_mask(88))
    a.mov_rm32(RAX, R14, 88);
    a.alu64_rr(0x01, RAX, R8);
    a.mov_rm32(RAX, RAX, 0);
    a.mov_mr32(RBX, INST_CQ_MASK_OFF, RAX);
    // cqes_ptr = r8 + cq_off.cqes(100)
    a.mov_rm32(RAX, R14, 100);
    a.alu64_rr(0x01, RAX, R8);
    a.mov_mr64(RBX, INST_CQES_PTR_OFF, RAX);

    // 8. Initialize free bitmaps = all 1s (128 read slots + 128 write slots), aux_epfd = -1, & all FdEntry slots = -1
    a.mov_mi32(RBX, INST_AUX_EPFD_OFF, (-1_i32).cast_unsigned());
    a.mov_ri64(RAX, u64::MAX);
    a.mov_mr64(RBX, INST_RD_FREE_BM0_OFF, RAX);
    a.mov_mr64(RBX, INST_RD_FREE_BM1_OFF, RAX);
    a.mov_mr64(RBX, INST_WR_FREE_BM0_OFF, RAX);
    a.mov_mr64(RBX, INST_WR_FREE_BM1_OFF, RAX);
    // Initialize rd_slot = -1, wr_slot = -1 (0xFFFF_FFFF at +24) for all 1024 FdEntry records
    a.lea_disp(RCX, RBX, INST_ENTRIES_OFF);
    a.mov_ri32(RDX, 1024);
    let fde_init_lp = a.pos();
    a.mov_mi32(RCX, FDE_RD_SLOT_OFF, u32::MAX);
    a.alu64_ri(0, RCX, 64);
    a.alu32_ri(5, RDX, 1);
    a.jcc_to(Jcc::Jne, fde_init_lp)?;

    // 9. Best-effort IORING_REGISTER_BUFFERS for the contiguous 512 KiB read pool (buf_index = 0).
    // If RLIMIT_MEMLOCK blocks registration, has_fixed_bufs stays 0 and IORING_OP_RECV is used instead.
    a.lea_disp(RAX, RBX, INST_RD_POOL_OFF);
    a.mov_mr64(RBX, INST_IOVEC_OFF, RAX);
    a.mov_ri64(RAX, u64::from(IORING_RD_POOL_BYTES));
    a.mov_mr64(RBX, INST_IOVEC_OFF + 8, RAX);
    a.mov_rr(RDI, R13);
    a.mov_ri32(RSI, IORING_REGISTER_BUFFERS);
    a.lea_disp(RDX, RBX, INST_IOVEC_OFF);
    a.mov_ri32(R10, 1);
    a.mov_ri32(RAX, SYS_IO_URING_REGISTER);
    a.syscall();
    a.alu64_rr(0x85, RAX, RAX);
    let cr_reg_fail = a.jcc_fwd(Jcc::Jne);
    a.mov_mi32(RBX, INST_HAS_FIXED_BUFS_OFF, 1);
    let cr_reg_done = a.pos();
    a.patch(cr_reg_fail, cr_reg_done)?;

    // 10. Lazily allocate shared IoUringGlobal (16 KiB) at `[vfd_base + 0]` under `[vfd_base + 8]` spinlock.
    a.mov_rm64(R14, R15, SC_VFD_BASE_OFF);
    a.mov_rm64(R8, R14, VFD_HDR_GLOBAL_PTR_OFF);
    a.alu64_rr(0x85, R8, R8);
    let cr_has_global = a.jcc_fwd(Jcc::Jne);
    a.mov_ri32(RDX, 1);
    let g_spin = a.pos();
    a.xor_rr32(RAX, RAX);
    a.lock_cmpxchg32(R14, VFD_HDR_GLOBAL_LOCK_OFF, RDX);
    let g_locked = a.jcc_fwd(Jcc::Je);
    a.pause();
    a.jmp_to(g_spin)?;
    let g_locked_pos = a.pos();
    a.patch(g_locked, g_locked_pos)?;
    a.mov_rm64(R8, R14, VFD_HDR_GLOBAL_PTR_OFF);
    a.alu64_rr(0x85, R8, R8);
    let g_already = a.jcc_fwd(Jcc::Jne);
    a.mov_ri32(RSI, GLOBAL_MMAP_BYTES);
    a.emit_mmap_anon_nohuge()?;
    a.mov_ri64(RCX, (-4095_i64).cast_unsigned());
    a.alu64_rr(0x39, RAX, RCX);
    let cr_g_oom = a.jcc_fwd(Jcc::Jae);
    a.mov_mr64(R14, VFD_HDR_GLOBAL_PTR_OFF, RAX);
    a.mov_rr(R8, RAX);
    let g_already_pos = a.pos();
    a.patch(g_already, g_already_pos)?;
    a.mov_mi32(R14, VFD_HDR_GLOBAL_LOCK_OFF, 0);

    let cr_has_global_pos = a.pos();
    a.patch(cr_has_global, cr_has_global_pos)?;
    // Publish global.ep_inst[epfd] = inst
    a.mov_mr64_sib(R8, R12, 3, GLOBAL_EP_INST_OFF, RBX);
    a.mov_rr(RAX, R13); // return ring_fd >= 3
    let cr_ret_ok = a.jmp_fwd();

    // Error cleanup cascade (frees every partial allocation cleanly, zero leaks!)
    let cr_g_oom_pos = a.pos();
    a.patch(cr_g_oom, cr_g_oom_pos)?;
    a.mov_mi32(R14, VFD_HDR_GLOBAL_LOCK_OFF, 0);
    // munmap sqes
    a.mov_rm64(RDI, RBX, INST_SQES_PTR_OFF);
    a.mov_rm64(RSI, RBX, INST_SQES_SZ_OFF);
    a.mov_ri32(RAX, 11);
    a.syscall();
    let cr_fail_unmap_ring_pos = a.pos();
    a.patch(cr_fail_unmap_ring1, cr_fail_unmap_ring_pos)?;
    a.mov_rm64(RDI, RBX, INST_SQ_RING_PTR_OFF);
    a.mov_rm64(RSI, RBX, INST_SQ_RING_SZ_OFF);
    a.mov_ri32(RAX, 11);
    a.syscall();
    let cr_fail_close_fd_pos = a.pos();
    a.patch(cr_fail_close_fd1, cr_fail_close_fd_pos)?;
    a.patch(cr_fail_close_fd2, cr_fail_close_fd_pos)?;
    a.mov_rr(RDI, R13);
    a.mov_ri32(RAX, 3);
    a.syscall();
    let cr_fail_unmap_inst_pos = a.pos();
    a.patch(cr_fail_unmap_inst1, cr_fail_unmap_inst_pos)?;
    a.patch(cr_fail_unmap_inst3, cr_fail_unmap_inst_pos)?;
    a.mov_rr(RDI, RBX);
    a.mov_ri32(RSI, INST_MMAP_BYTES);
    a.mov_ri32(RAX, 11);
    a.syscall();
    let cr_fail_early_pos = a.pos();
    a.patch(cr_fail_early, cr_fail_early_pos)?;
    a.patch(cr_fail_early2, cr_fail_early_pos)?;
    a.mov_ri64(RAX, u64::MAX); // -1 -> fallback to epoll_create1

    let cr_ret_pos = a.pos();
    a.patch(cr_ret_ok, cr_ret_pos)?;
    for &r in [RBX, RBP, R8, R9, R10, R12, R13, R14].iter().rev() {
        a.pop(r);
    }
    a.ret();
    Ok(create)
}

fn emit_x64_stub_ctl(a: &mut X64Buf<'_>, h: &X64Helpers) -> Result<usize, AotError> {
    // =====================================================================
    // Public Stub 2: IoUringCtl
    // In: rdi=epfd, rsi=op(1..3), rdx=target_vfd, rcx=os_target_fd, r8=events, r9=token, r10=target_tag_flags, r15=meta.
    // Out: rax = 0 / -errno if handled, or IOURING_FALLTHROUGH if epfd is standard epoll.
    // =====================================================================
    a.align16();
    let ctl = a.pos();
    for &r in &[RBX, RBP, R8, R9, R10, R12, R13, R14] {
        a.push(r);
    }
    a.mov_rm64(RAX, R15, SC_VFD_BASE_OFF);
    a.mov_rm64(R11, RAX, VFD_HDR_GLOBAL_PTR_OFF);
    a.alu64_rr(0x85, R11, R11);
    let ctl_ft1 = a.jcc_fwd(Jcc::Je);
    a.mov_rm64_sib(RBX, R11, RDI, 3, GLOBAL_EP_INST_OFF);
    a.alu64_rr(0x85, RBX, RBX);
    let ctl_ft2 = a.jcc_fwd(Jcc::Je);

    // Save args on callee-saved / stack:
    // r12 = target_vfd, r13 = entry_ptr, r14 = op; stack: [0]=global, [8]=os_fd, [16]=events, [24]=token, [32]=tag_flags
    a.push(R10); // [rsp+32] tag_flags
    a.push(R9); // [rsp+24] token
    a.push(R8); // [rsp+16] events
    a.push(RCX); // [rsp+8] os_fd
    a.push(R11); // [rsp+0] global
    a.mov_rr(R12, RDX); // target_vfd
    a.mov_rr(R14, RSI); // op (1=ADD, 2=DEL, 3=MOD)
    a.lea_fde(R13, RBX, R12, RAX);

    a.call_to(h.lock_inst)?;
    a.call_to(h.reap_cqes)?;

    // Branch on op == 1 (ADD), 2 (DEL), 3 (MOD)
    a.alu32_ri(7, R14, 1);
    let ctl_is_add = a.jcc_fwd(Jcc::Je);
    a.alu32_ri(7, R14, 2);
    let ctl_is_del = a.jcc_fwd(Jcc::Je);

    // --- MOD (op == 3) ---
    a.mov_rm32(R8, R13, FDE_REG_EVENTS_OFF); // r8d = old_events
    a.test32_ri(R8, FDE_REG_REGISTERED);
    let ctl_enoent1 = a.jcc_fwd(Jcc::Je);
    // Update token & reg_events
    a.mov_rm64(RCX, RSP, 24); // token
    a.mov_mr64(R13, FDE_TOKEN_OFF, RCX);
    a.mov_rm32(RDX, RSP, 16); // new_events
    a.mov_rr32(RAX, RDX);
    a.alu32_ri(1, RAX, FDE_REG_REGISTERED as i32);
    a.mov_mr32(R13, FDE_REG_EVENTS_OFF, RAX);
    // If transitioning from !EPOLLIN -> EPOLLIN while a POLL_ADD(POLLERR|POLLHUP) is in-flight,
    // cancel the stale poll-in op so ctl_arm_common arms READ_FIXED / POLL_ADD(POLLIN) immediately.
    a.test32_ri(R8, 1);
    let mod_no_cancel_pin1 = a.jcc_fwd(Jcc::Jne);
    a.test32_ri(RDX, 1);
    let mod_no_cancel_pin2 = a.jcc_fwd(Jcc::Je);
    a.mov_rm32(RCX, R13, FDE_FLAGS_OFF);
    a.test32_ri(RCX, FDF_POLL_IN_INFLIGHT);
    let mod_no_cancel_pin3 = a.jcc_fwd(Jcc::Je);
    a.alu32_ri(4, RCX, !(FDF_POLL_IN_INFLIGHT as i32));
    a.mov_mr32(R13, FDE_FLAGS_OFF, RCX);
    a.call_to(h.alloc_sqe)?;
    a.mov_mi8(RAX, 0, IORING_OP_ASYNC_CANCEL);
    a.mov_rm32(RCX, R13, FDE_PIN_UD_GEN_OFF);
    a.shl64_ri(RCX, 32);
    a.mov_ri32(RDX, (0xFF << 24) | (UD_OP_POLL_IN << 16));
    a.alu64_rr(0x09, RDX, R12);
    a.alu64_rr(0x09, RCX, RDX);
    a.mov_mr64(RAX, 16, RCX); // sqe.addr = stale poll_in user_data
    a.mov_ri32(RDX, UD_OP_CANCEL << 16);
    a.mov_mr64(RAX, 32, RDX);
    a.mov_rm32(RDX, RSP, 16); // reload new_events after alloc_sqe
    let mod_no_cancel_pin_pos = a.pos();
    a.patch(mod_no_cancel_pin1, mod_no_cancel_pin_pos)?;
    a.patch(mod_no_cancel_pin2, mod_no_cancel_pin_pos)?;
    a.patch(mod_no_cancel_pin3, mod_no_cancel_pin_pos)?;
    // Clear stale EPOLLOUT if not requested; detach from aux_epfd if not waiting on staged write
    a.test32_ri(RDX, 4);
    let mod_keep_out = a.jcc_fwd(Jcc::Jne);
    a.mov_rm32(RCX, R13, FDE_READY_EVENTS_OFF);
    a.alu32_ri(4, RCX, !4);
    a.mov_mr32(R13, FDE_READY_EVENTS_OFF, RCX);
    a.mov_rm32(RCX, R13, FDE_FLAGS_OFF);
    a.test32_ri(RCX, FDF_AUX_POLL_OUT);
    let mod_no_aux_del = a.jcc_fwd(Jcc::Je);
    a.test32_ri(RCX, FDF_WR_WAITING_POLLOUT);
    let mod_no_aux_del2 = a.jcc_fwd(Jcc::Jne);
    a.alu32_ri(4, RCX, !(FDF_AUX_POLL_OUT as i32));
    a.mov_mr32(R13, FDE_FLAGS_OFF, RCX);
    a.mov_rm32(RAX, RBX, INST_AUX_COUNT_OFF);
    a.alu32_rr(0x85, RAX, RAX);
    let mod_aux_cz = a.jcc_fwd(Jcc::Je);
    a.alu32_ri(5, RAX, 1);
    a.mov_mr32(RBX, INST_AUX_COUNT_OFF, RAX);
    let mod_aux_cz_pos = a.pos();
    a.patch(mod_aux_cz, mod_aux_cz_pos)?;
    a.movsx_rm32(RDI, RBX, INST_AUX_EPFD_OFF);
    a.alu64_rr(0x85, RDI, RDI);
    let mod_no_aux_del3 = a.jcc_fwd(Jcc::Js);
    a.mov_ri32(RSI, 2); // EPOLL_CTL_DEL
    a.mov_rm32(RDX, R13, FDE_OS_FD_OFF);
    a.xor_rr32(R10, R10);
    a.mov_ri32(RAX, 233);
    a.syscall();
    a.mov_rm32(RDX, RSP, 16); // reload new_events after syscall
    let mod_keep_out_pos = a.pos();
    a.patch(mod_keep_out, mod_keep_out_pos)?;
    a.patch(mod_no_aux_del, mod_keep_out_pos)?;
    a.patch(mod_no_aux_del2, mod_keep_out_pos)?;
    a.patch(mod_no_aux_del3, mod_keep_out_pos)?;
    a.test32_ri(RDX, 1);
    let mod_keep_in = a.jcc_fwd(Jcc::Jne);
    a.mov_rm32(RCX, R13, FDE_FLAGS_OFF);
    a.test32_ri(RCX, FDF_CAN_BUF_IO);
    let mod_keep_in2 = a.jcc_fwd(Jcc::Jne);
    a.mov_rm32(RCX, R13, FDE_READY_EVENTS_OFF);
    a.alu32_ri(4, RCX, !1);
    a.mov_mr32(R13, FDE_READY_EVENTS_OFF, RCX);
    let mod_keep_in_pos = a.pos();
    a.patch(mod_keep_in, mod_keep_in_pos)?;
    a.patch(mod_keep_in2, mod_keep_in_pos)?;
    // Arm IN/OUT ops as needed and enqueue ready if already matching
    let ctl_arm_common = a.pos();
    // Re-latch EPOLLIN if buffered unread data, EOF, or read error already exists (e.g. re-ADD after DEL).
    a.movzx_rm16(RAX, R13, FDE_RD_LEN_OFF);
    a.alu32_rr(0x85, RAX, RAX);
    let ctl_relatch1 = a.jcc_fwd(Jcc::Jne);
    a.mov_rm32(RAX, R13, FDE_FLAGS_OFF);
    a.test32_ri(RAX, FDF_RD_EOF);
    let ctl_relatch2 = a.jcc_fwd(Jcc::Jne);
    a.mov_rm32(RAX, R13, FDE_RD_ERR_OFF);
    a.alu32_rr(0x85, RAX, RAX);
    let ctl_no_relatch = a.jcc_fwd(Jcc::Je);
    let ctl_relatch_pos = a.pos();
    a.patch(ctl_relatch1, ctl_relatch_pos)?;
    a.patch(ctl_relatch2, ctl_relatch_pos)?;
    a.mov_rm32(RAX, R13, FDE_READY_EVENTS_OFF);
    a.alu32_ri(1, RAX, 1);
    a.mov_mr32(R13, FDE_READY_EVENTS_OFF, RAX);
    let ctl_no_relatch_pos = a.pos();
    a.patch(ctl_no_relatch, ctl_no_relatch_pos)?;
    a.mov_rr(RDI, R12);
    a.mov_rr(RSI, R13);
    a.mov_rm32(RDX, R13, FDE_REG_EVENTS_OFF);
    // If EPOLLIN requested and no buffered data/eof/err and no inflight RD/POLL_IN:
    a.test32_ri(RDX, 1);
    let arm_no_in = a.jcc_fwd(Jcc::Je);
    a.movzx_rm16(RAX, R13, FDE_RD_LEN_OFF);
    a.alu32_rr(0x85, RAX, RAX);
    let arm_no_in2 = a.jcc_fwd(Jcc::Jne);
    a.mov_rm32(RAX, R13, FDE_RD_ERR_OFF);
    a.alu32_rr(0x85, RAX, RAX);
    let arm_no_in3 = a.jcc_fwd(Jcc::Jne);
    a.mov_rm32(RAX, R13, FDE_FLAGS_OFF);
    a.test32_ri(RAX, FDF_RD_INFLIGHT | FDF_POLL_IN_INFLIGHT | FDF_RD_EOF);
    let arm_no_in4 = a.jcc_fwd(Jcc::Jne);
    a.test32_ri(RAX, FDF_CAN_BUF_IO);
    let arm_poll_in = a.jcc_fwd(Jcc::Je);
    a.call_to(h.queue_read)?;
    let arm_in_done = a.jmp_fwd();
    let arm_poll_in_pos = a.pos();
    a.patch(arm_poll_in, arm_poll_in_pos)?;
    a.call_to(h.queue_poll_in)?;
    let arm_in_done_pos = a.pos();
    a.patch(arm_in_done, arm_in_done_pos)?;
    a.patch(arm_no_in, arm_in_done_pos)?;
    a.patch(arm_no_in2, arm_in_done_pos)?;
    a.patch(arm_no_in3, arm_in_done_pos)?;
    a.patch(arm_no_in4, arm_in_done_pos)?;

    // If EPOLLOUT requested and wr_len==0 and no inflight WR/POLL_OUT and EPOLLOUT not already latched:
    a.mov_rm32(RDX, R13, FDE_REG_EVENTS_OFF);
    a.test32_ri(RDX, 4);
    let arm_no_out = a.jcc_fwd(Jcc::Je);
    a.movzx_rm16(RAX, R13, FDE_WR_LEN_OFF);
    a.alu32_rr(0x85, RAX, RAX);
    let arm_no_out2 = a.jcc_fwd(Jcc::Jne);
    a.mov_rm32(RAX, R13, FDE_FLAGS_OFF);
    a.test32_ri(
        RAX,
        FDF_WR_INFLIGHT | FDF_POLL_OUT_INFLIGHT | FDF_AUX_POLL_OUT,
    );
    let arm_no_out3 = a.jcc_fwd(Jcc::Jne);
    a.mov_rm32(RAX, R13, FDE_READY_EVENTS_OFF);
    a.test32_ri(RAX, 4);
    let arm_no_out4 = a.jcc_fwd(Jcc::Jne);
    a.call_to(h.queue_poll_out)?;
    let arm_out_done = a.pos();
    a.patch(arm_no_out, arm_out_done)?;
    a.patch(arm_no_out2, arm_out_done)?;
    a.patch(arm_no_out3, arm_out_done)?;
    a.patch(arm_no_out4, arm_out_done)?;

    // If events == 0 (neither IN nor OUT) and no RD/POLL_IN inflight: arm POLL_ADD(POLLERR|POLLHUP)
    a.mov_rm32(RDX, R13, FDE_REG_EVENTS_OFF);
    a.test32_ri(RDX, 5);
    let arm_not_zero = a.jcc_fwd(Jcc::Jne);
    a.mov_rm32(RAX, R13, FDE_FLAGS_OFF);
    a.test32_ri(RAX, FDF_RD_INFLIGHT | FDF_POLL_IN_INFLIGHT);
    let arm_not_zero2 = a.jcc_fwd(Jcc::Jne);
    a.call_to(h.queue_poll_in)?;
    let arm_zero_done = a.pos();
    a.patch(arm_not_zero, arm_zero_done)?;
    a.patch(arm_not_zero2, arm_zero_done)?;

    // If ready_events already matches (reg_events | EPOLLERR | EPOLLHUP), enqueue_ready!
    a.mov_rm32(RAX, R13, FDE_READY_EVENTS_OFF);
    a.mov_rm32(RCX, R13, FDE_REG_EVENTS_OFF);
    a.alu32_ri(4, RCX, 0x1D);
    a.alu32_ri(1, RCX, 0x18);
    a.alu32_rr(0x85, RAX, RCX);
    let ctl_no_imm = a.jcc_fwd(Jcc::Je);
    a.call_to(h.enqueue_ready)?;
    let ctl_no_imm_pos = a.pos();
    a.patch(ctl_no_imm, ctl_no_imm_pos)?;
    a.xor_rr32(RAX, RAX);
    let ctl_ok1 = a.jmp_fwd();

    // --- ADD (op == 1) ---
    let ctl_is_add_pos = a.pos();
    a.patch(ctl_is_add, ctl_is_add_pos)?;
    a.mov_rm32(RAX, R13, FDE_REG_EVENTS_OFF);
    a.test32_ri(RAX, FDE_REG_REGISTERED);
    let ctl_eexist = a.jcc_fwd(Jcc::Jne);
    // Preserve any leftover rd_len/wr_len if re-adding same os_fd after DEL without closing;
    // otherwise ensure clean entry fields.
    a.mov_rm32(RCX, RSP, 8); // os_fd
    a.mov_mr32(R13, FDE_OS_FD_OFF, RCX);
    a.mov_rm64(RCX, RSP, 24); // token
    a.mov_mr64(R13, FDE_TOKEN_OFF, RCX);
    a.mov_rm32(RDX, RSP, 16); // events
    a.alu32_ri(1, RDX, FDE_REG_REGISTERED as i32);
    a.mov_mr32(R13, FDE_REG_EVENTS_OFF, RDX);
    // Check if eligible for buffered I/O: accepted non-blocking TCP stream socket & claim fd_owner[vfd]
    a.mov_rm32(RAX, RSP, 32); // tag_flags
    a.mov_rr32(RCX, RAX);
    a.alu32_ri(4, RCX, VFD_KIND_MASK as i32);
    a.alu32_ri(7, RCX, VFD_KIND_SOCKET as i32);
    let add_no_buf1 = a.jcc_fwd(Jcc::Jne);
    a.test32_ri(RAX, VFD_SOCK_DGRAM);
    let add_no_buf2 = a.jcc_fwd(Jcc::Jne);
    a.alu32_ri(4, RAX, VFD_ACCEPTED_NONBLOCK_MASK as i32);
    a.alu32_ri(7, RAX, VFD_ACCEPTED_NONBLOCK_MASK as i32);
    let add_no_buf3 = a.jcc_fwd(Jcc::Jne);
    // Try claiming global.fd_owner[vfd] (0 -> inst, or already == inst)
    a.mov_rm64(R8, RSP, 0); // global
    a.lea_sib(R9, R8, R12, 3, GLOBAL_FD_OWNER_OFF);
    a.xor_rr32(RAX, RAX);
    a.lock_cmpxchg64(R9, 0, RBX);
    let add_owner_ok1 = a.jcc_fwd(Jcc::Je);
    a.alu64_rr(0x39, RAX, RBX);
    let add_no_buf4 = a.jcc_fwd(Jcc::Jne);
    let add_owner_ok_pos = a.pos();
    a.patch(add_owner_ok1, add_owner_ok_pos)?;
    a.mov_rm32(RAX, R13, FDE_FLAGS_OFF);
    a.alu32_ri(1, RAX, FDF_CAN_BUF_IO as i32);
    a.mov_mr32(R13, FDE_FLAGS_OFF, RAX);
    a.jmp_to(ctl_arm_common)?;
    // Non-buffered socket/eventfd: still try to claim fd_owner[vfd] if 0 so SysClose cancels our POLL_ADD!
    let add_no_buf_pos = a.pos();
    a.patch(add_no_buf1, add_no_buf_pos)?;
    a.patch(add_no_buf2, add_no_buf_pos)?;
    a.patch(add_no_buf3, add_no_buf_pos)?;
    a.patch(add_no_buf4, add_no_buf_pos)?;
    a.mov_rm64(R8, RSP, 0);
    a.lea_sib(R9, R8, R12, 3, GLOBAL_FD_OWNER_OFF);
    a.xor_rr32(RAX, RAX);
    a.lock_cmpxchg64(R9, 0, RBX);
    a.mov_rm32(RAX, R13, FDE_FLAGS_OFF);
    a.alu32_ri(4, RAX, !(FDF_CAN_BUF_IO as i32));
    a.mov_mr32(R13, FDE_FLAGS_OFF, RAX);
    a.jmp_to(ctl_arm_common)?;

    // --- DEL (op == 2) ---
    let ctl_is_del_pos = a.pos();
    a.patch(ctl_is_del, ctl_is_del_pos)?;
    a.mov_rm32(RAX, R13, FDE_REG_EVENTS_OFF);
    a.test32_ri(RAX, FDE_REG_REGISTERED);
    let ctl_enoent2 = a.jcc_fwd(Jcc::Je);
    a.mov_mi32(R13, FDE_REG_EVENTS_OFF, 0);
    a.mov_mi32(R13, FDE_READY_EVENTS_OFF, 0);
    // Cancel & drain inflight ops (flushing any pending write first!)
    a.mov_rr(RDI, R12);
    a.mov_rr(RSI, R13);
    a.mov_ri32(RDX, 1); // flush_wr_first = 1
    a.call_to(h.cancel_and_drain)?;
    // Free rd_slot only if rd_len == 0 (preserve buffered unread bytes across DEL -> SysRead!)
    a.movzx_rm16(RAX, R13, FDE_RD_LEN_OFF);
    a.alu32_rr(0x85, RAX, RAX);
    let del_keep_rd = a.jcc_fwd(Jcc::Jne);
    a.movsx_rm16(RDI, R13, FDE_RD_SLOT_OFF);
    a.mov_ri32(RAX, 0xFFFF);
    a.mov_mr16(R13, FDE_RD_SLOT_OFF, RAX);
    a.call_to(h.free_rd_slot)?;
    // If wr_len == 0 as well, release wr_slot & clear fd_owner[vfd] if == inst
    a.movzx_rm16(RAX, R13, FDE_WR_LEN_OFF);
    a.alu32_rr(0x85, RAX, RAX);
    let del_keep_wr = a.jcc_fwd(Jcc::Jne);
    a.movsx_rm16(RDI, R13, FDE_WR_SLOT_OFF);
    a.mov_ri32(RAX, 0xFFFF);
    a.mov_mr16(R13, FDE_WR_SLOT_OFF, RAX);
    a.call_to(h.free_wr_slot)?;
    a.mov_mi32(R13, FDE_RD_ERR_OFF, 0);
    a.mov_mi32(R13, FDE_WR_ERR_OFF, 0);
    a.mov_rm32(RAX, R13, FDE_FLAGS_OFF);
    a.alu32_ri(4, RAX, (FDF_IN_READY_Q | FDF_IN_REARM_Q) as i32);
    a.mov_mr32(R13, FDE_FLAGS_OFF, RAX);
    a.mov_rm64(R8, RSP, 0);
    a.lea_sib(R9, R8, R12, 3, GLOBAL_FD_OWNER_OFF);
    a.mov_rr(RAX, RBX);
    a.xor_rr32(RCX, RCX);
    a.lock_cmpxchg64(R9, 0, RCX);
    let del_done = a.pos();
    a.patch(del_keep_rd, del_done)?;
    a.patch(del_keep_wr, del_done)?;
    a.xor_rr32(RAX, RAX);
    let ctl_ok2 = a.jmp_fwd();

    // Error returns
    let ctl_eexist_pos = a.pos();
    a.patch(ctl_eexist, ctl_eexist_pos)?;
    a.mov_ri64(RAX, (-17_i64).cast_unsigned()); // -EEXIST
    let ctl_err1 = a.jmp_fwd();
    let ctl_enoent_pos = a.pos();
    a.patch(ctl_enoent1, ctl_enoent_pos)?;
    a.patch(ctl_enoent2, ctl_enoent_pos)?;
    a.mov_ri64(RAX, (-2_i64).cast_unsigned()); // -ENOENT

    let ctl_unlock_pos = a.pos();
    a.patch(ctl_ok1, ctl_unlock_pos)?;
    a.patch(ctl_ok2, ctl_unlock_pos)?;
    a.patch(ctl_err1, ctl_unlock_pos)?;
    a.call_to(h.unlock_inst)?;
    a.alu64_ri(0, RSP, 40); // pop 5 stack slots
    let ctl_ret = a.jmp_fwd();

    let ctl_ft_pos = a.pos();
    a.patch(ctl_ft1, ctl_ft_pos)?;
    a.patch(ctl_ft2, ctl_ft_pos)?;
    a.mov_ri64(RAX, IOURING_FALLTHROUGH);

    let ctl_ret_pos = a.pos();
    a.patch(ctl_ret, ctl_ret_pos)?;
    for &r in [RBX, RBP, R8, R9, R10, R12, R13, R14].iter().rev() {
        a.pop(r);
    }
    a.ret();
    Ok(ctl)
}

fn emit_x64_stub_wait(a: &mut X64Buf<'_>, h: &X64Helpers) -> Result<usize, AotError> {
    // =====================================================================
    // Public Stub 3: IoUringWait
    // In: rdi=epfd, rsi=out_ptr, rdx=max_events(1..=1024), rcx=timeout_ms([-1, i32::MAX]), r15=meta.
    // Out: rax = n_ready >= 0 / -errno, or IOURING_FALLTHROUGH if epfd is standard epoll.
    // =====================================================================
    a.align16();
    let wait = a.pos();
    for &r in &[RBX, RBP, R8, R9, R10, R12, R13, R14] {
        a.push(r);
    }
    a.mov_rm64(RAX, R15, SC_VFD_BASE_OFF);
    a.mov_rm64(R11, RAX, VFD_HDR_GLOBAL_PTR_OFF);
    a.alu64_rr(0x85, R11, R11);
    let wt_ft1 = a.jcc_fwd(Jcc::Je);
    a.mov_rm64_sib(RBX, R11, RDI, 3, GLOBAL_EP_INST_OFF);
    a.alu64_rr(0x85, RBX, RBX);
    let wt_ft2 = a.jcc_fwd(Jcc::Je);

    // Reserve 48B on stack:
    // [rsp+0..24]  = io_uring_getevents_arg (24B)
    // [rsp+24..40] = __kernel_timespec (16B)
    // [rsp+40..44] = did_enter (u32, for timeout_ms == 0 single-probe guard)
    a.alu64_ri(5, RSP, 48);
    a.mov_mi32(RSP, 40, 0);
    a.mov_rr(R12, RSI); // out_ptr
    a.mov_rr(R13, RDX); // max_events
    a.mov_rr(R14, RCX); // timeout_ms

    a.call_to(h.lock_inst)?;

    let wt_outer_lp = a.pos();
    // 1. Reap any already-completed CQEs first so rearm requests queued by reap_cqes
    //    (e.g. FDF_NEED_REARM_POLL_OUT after SEND completion, or POLL_IN after -EAGAIN)
    //    are drained into the SQ immediately before checking ready_q / entering io_uring_enter.
    a.call_to(h.reap_cqes)?;
    // 2. Drain rearm_q
    let rearm_lp = a.pos();
    a.mov_rm32(RAX, RBX, INST_REARM_HEAD_OFF);
    a.mov_rm32(RCX, RBX, INST_REARM_TAIL_OFF);
    a.alu32_rr(0x39, RAX, RCX);
    let rearm_done = a.jcc_fwd(Jcc::Je);
    a.mov_rr32(RDX, RAX);
    a.alu32_ri(0, RAX, 1);
    a.mov_mr32(RBX, INST_REARM_HEAD_OFF, RAX);
    a.alu32_ri(4, RDX, 1023);
    a.movzx_rm16_sib(RDI, RBX, RDX, 1, INST_REARM_Q_OFF); // vfd
    a.lea_fde(RSI, RBX, RDI, RCX);
    a.mov_rm32(RAX, RSI, FDE_FLAGS_OFF);
    a.alu32_ri(4, RAX, !(FDF_IN_REARM_Q as i32));
    a.mov_mr32(RSI, FDE_FLAGS_OFF, RAX);
    a.test32_ri(RAX, FDF_CLOSING);
    a.jcc_to(Jcc::Jne, rearm_lp)?;
    a.mov_rm32(RDX, RSI, FDE_REG_EVENTS_OFF);
    a.test32_ri(RDX, FDE_REG_REGISTERED);
    a.jcc_to(Jcc::Je, rearm_lp)?;
    // Need rearm POLL_IN / READ?
    a.test32_ri(RAX, FDF_NEED_REARM_POLL_IN);
    let ra_skip_in = a.jcc_fwd(Jcc::Je);
    a.alu32_ri(4, RAX, !(FDF_NEED_REARM_POLL_IN as i32));
    a.mov_mr32(RSI, FDE_FLAGS_OFF, RAX);
    a.test32_ri(RAX, FDF_RD_INFLIGHT | FDF_POLL_IN_INFLIGHT);
    let ra_skip_in2 = a.jcc_fwd(Jcc::Jne);
    a.test32_ri(RDX, 1);
    let ra_in_not_epollin = a.jcc_fwd(Jcc::Je);
    a.movzx_rm16(RCX, RSI, FDE_RD_LEN_OFF);
    a.alu32_rr(0x85, RCX, RCX);
    let ra_skip_in3 = a.jcc_fwd(Jcc::Jne);
    a.test32_ri(RAX, FDF_RD_EOF);
    let ra_skip_in4 = a.jcc_fwd(Jcc::Jne);
    a.mov_rm32(RCX, RSI, FDE_RD_ERR_OFF);
    a.alu32_rr(0x85, RCX, RCX);
    let ra_skip_in5 = a.jcc_fwd(Jcc::Jne);
    a.test32_ri(RAX, FDF_CAN_BUF_IO);
    let ra_use_poll = a.jcc_fwd(Jcc::Je);
    a.call_to(h.queue_read)?;
    let ra_in_end = a.jmp_fwd();
    let ra_in_not_epollin_pos = a.pos();
    a.patch(ra_in_not_epollin, ra_in_not_epollin_pos)?;
    a.test32_ri(RDX, 5);
    let ra_skip_in6 = a.jcc_fwd(Jcc::Jne);
    let ra_use_poll_pos = a.pos();
    a.patch(ra_use_poll, ra_use_poll_pos)?;
    a.call_to(h.queue_poll_in)?;
    let ra_in_done_pos = a.pos();
    a.patch(ra_in_end, ra_in_done_pos)?;
    a.patch(ra_skip_in, ra_in_done_pos)?;
    a.patch(ra_skip_in2, ra_in_done_pos)?;
    a.patch(ra_skip_in3, ra_in_done_pos)?;
    a.patch(ra_skip_in4, ra_in_done_pos)?;
    a.patch(ra_skip_in5, ra_in_done_pos)?;
    a.patch(ra_skip_in6, ra_in_done_pos)?;
    // Need rearm POLL_OUT?
    a.mov_rm32(RAX, RSI, FDE_FLAGS_OFF);
    a.test32_ri(RAX, FDF_NEED_REARM_POLL_OUT);
    a.jcc_to(Jcc::Je, rearm_lp)?;
    a.alu32_ri(4, RAX, !(FDF_NEED_REARM_POLL_OUT as i32));
    a.mov_mr32(RSI, FDE_FLAGS_OFF, RAX);
    a.mov_rm32(RDX, RSI, FDE_REG_EVENTS_OFF);
    a.test32_ri(RDX, 4);
    a.jcc_to(Jcc::Je, rearm_lp)?;
    a.movzx_rm16(RCX, RSI, FDE_WR_LEN_OFF);
    a.alu32_rr(0x85, RCX, RCX);
    a.jcc_to(Jcc::Jne, rearm_lp)?;
    a.test32_ri(
        RAX,
        FDF_WR_INFLIGHT | FDF_POLL_OUT_INFLIGHT | FDF_AUX_POLL_OUT,
    );
    a.jcc_to(Jcc::Jne, rearm_lp)?;
    a.call_to(h.queue_poll_out)?;
    a.jmp_to(rearm_lp)?;

    let rearm_done_pos = a.pos();
    a.patch(rearm_done, rearm_done_pos)?;

    // 3. If ready_q is non-empty AND sq_pending > 0, flush SQ non-blocking first so
    //    queued SENDs transmit promptly and newly arrived READs join this batch!
    a.mov_rm32(RAX, RBX, INST_READY_HEAD_OFF);
    a.mov_rm32(RCX, RBX, INST_READY_TAIL_OFF);
    a.alu32_rr(0x39, RAX, RCX);
    let wt_no_pre_flush = a.jcc_fwd(Jcc::Je);
    a.mov_rm32(RAX, RBX, INST_SQ_PENDING_OFF);
    a.alu32_rr(0x85, RAX, RAX);
    let wt_no_pre_flush2 = a.jcc_fwd(Jcc::Je);
    a.call_to(h.flush_sq)?;
    a.call_to(h.reap_cqes)?;
    let wt_no_pre_flush_pos = a.pos();
    a.patch(wt_no_pre_flush, wt_no_pre_flush_pos)?;
    a.patch(wt_no_pre_flush2, wt_no_pre_flush_pos)?;

    // 4. Try delivering up to max_events (r13) from ready_q into out_ptr (r12).
    //    r8 = n_ready, r9 = remaining initial_ready_count (prevents delivering same vfd twice!)
    let wt_deliver_entry = a.pos();
    a.xor_rr32(R8, R8);
    a.mov_rm32(R9, RBX, INST_READY_TAIL_OFF);
    a.mov_rm32(RAX, RBX, INST_READY_HEAD_OFF);
    a.alu32_rr(0x29, R9, RAX);
    a.alu32_ri(4, R9, 1023);
    let deliv_lp = a.pos();
    a.alu32_rr(0x85, R9, R9);
    let deliv_done1 = a.jcc_fwd(Jcc::Je);
    a.alu64_rr(0x39, R8, R13);
    let deliv_done2 = a.jcc_fwd(Jcc::Jae);
    a.alu32_ri(5, R9, 1);
    // Pop vfd
    a.mov_rm32(RAX, RBX, INST_READY_HEAD_OFF);
    a.mov_rr32(RDX, RAX);
    a.alu32_ri(0, RAX, 1);
    a.mov_mr32(RBX, INST_READY_HEAD_OFF, RAX);
    a.alu32_ri(4, RDX, 1023);
    a.movzx_rm16_sib(RDI, RBX, RDX, 1, INST_READY_Q_OFF);
    a.lea_fde(RSI, RBX, RDI, RCX);
    a.mov_rm32(RAX, RSI, FDE_FLAGS_OFF);
    a.alu32_ri(4, RAX, !(FDF_IN_READY_Q as i32));
    a.mov_mr32(RSI, FDE_FLAGS_OFF, RAX);
    a.test32_ri(RAX, FDF_CLOSING);
    a.jcc_to(Jcc::Jne, deliv_lp)?;
    a.mov_rm32(RCX, RSI, FDE_REG_EVENTS_OFF);
    a.test32_ri(RCX, FDE_REG_REGISTERED);
    a.jcc_to(Jcc::Je, deliv_lp)?;
    // deliver = ready_events & ((reg_events & 0x1D) | 0x18)
    a.mov_rr32(RDX, RCX);
    a.alu32_ri(4, RDX, 0x1D);
    a.alu32_ri(1, RDX, 0x18);
    a.mov_rm32(R10, RSI, FDE_READY_EVENTS_OFF);
    a.alu32_rr(0x21, R10, RDX); // r10d = deliver
    a.alu32_rr(0x85, R10, R10);
    a.jcc_to(Jcc::Je, deliv_lp)?;
    // Write [deliver: u64, token: u64] to out_ptr + n_ready * 16
    a.mov_rr(RAX, R8);
    a.shl64_ri(RAX, 4);
    a.mov_mr64_sib(R12, RAX, 0, 0, R10);
    a.mov_rm64(RDX, RSI, FDE_TOKEN_OFF);
    a.mov_mr64_sib(R12, RAX, 0, 8, RDX);
    a.alu64_ri(0, R8, 1);

    // Check if EPOLLIN should persist (buffered rd_len > 0 || FD_RD_EOF || rd_err != 0)
    a.xor_rr32(R11, R11); // r11d = persist_in
    a.test32_ri(R10, 1);
    let dlv_chk_in_clear = a.jcc_fwd(Jcc::Je);
    a.movzx_rm16(RAX, RSI, FDE_RD_LEN_OFF);
    a.alu32_rr(0x85, RAX, RAX);
    let dlv_persist = a.jcc_fwd(Jcc::Jne);
    a.mov_rm32(RAX, RSI, FDE_FLAGS_OFF);
    a.test32_ri(RAX, FDF_RD_EOF);
    let dlv_persist2 = a.jcc_fwd(Jcc::Jne);
    a.mov_rm32(RAX, RSI, FDE_RD_ERR_OFF);
    a.alu32_rr(0x85, RAX, RAX);
    let dlv_persist3 = a.jcc_fwd(Jcc::Jne);
    // Non-persistent EPOLLIN: clear EPOLLIN and schedule rearm_poll_in if still wanted
    a.mov_rm32(RAX, RSI, FDE_READY_EVENTS_OFF);
    a.alu32_ri(4, RAX, !1);
    a.mov_mr32(RSI, FDE_READY_EVENTS_OFF, RAX);
    a.test32_ri(RCX, 1);
    let dlv_no_ra_in = a.jcc_fwd(Jcc::Je);
    a.mov_rm32(RAX, RSI, FDE_FLAGS_OFF);
    a.test32_ri(RAX, FDF_RD_INFLIGHT | FDF_POLL_IN_INFLIGHT);
    let dlv_no_ra_in2 = a.jcc_fwd(Jcc::Jne);
    a.alu32_ri(1, RAX, FDF_NEED_REARM_POLL_IN as i32);
    a.mov_mr32(RSI, FDE_FLAGS_OFF, RAX);
    a.call_to(h.enqueue_rearm)?;
    let dlv_in_done = a.jmp_fwd();
    let dlv_persist_pos = a.pos();
    a.patch(dlv_persist, dlv_persist_pos)?;
    a.patch(dlv_persist2, dlv_persist_pos)?;
    a.patch(dlv_persist3, dlv_persist_pos)?;
    a.mov_ri32(R11, 1);
    let dlv_in_done_pos = a.pos();
    a.patch(dlv_in_done, dlv_in_done_pos)?;
    a.patch(dlv_chk_in_clear, dlv_in_done_pos)?;
    a.patch(dlv_no_ra_in, dlv_in_done_pos)?;
    a.patch(dlv_no_ra_in2, dlv_in_done_pos)?;

    // Clear EPOLLOUT & EPOLLERR|EPOLLHUP from ready_events, schedule rearm as needed
    a.mov_rm32(RCX, RSI, FDE_REG_EVENTS_OFF); // reload after enqueue_rearm
    a.mov_rm32(RAX, RSI, FDE_READY_EVENTS_OFF);
    a.alu32_ri(4, RAX, !(0x1C_i32));
    a.mov_mr32(RSI, FDE_READY_EVENTS_OFF, RAX);
    // EPOLLOUT rearm?
    a.test32_ri(R10, 4);
    let dlv_no_ra_out = a.jcc_fwd(Jcc::Je);
    a.test32_ri(RCX, 4);
    let dlv_no_ra_out2 = a.jcc_fwd(Jcc::Je);
    a.movzx_rm16(RAX, RSI, FDE_WR_LEN_OFF);
    a.alu32_rr(0x85, RAX, RAX);
    let dlv_no_ra_out3 = a.jcc_fwd(Jcc::Jne);
    a.mov_rm32(RAX, RSI, FDE_FLAGS_OFF);
    a.test32_ri(
        RAX,
        FDF_WR_INFLIGHT | FDF_POLL_OUT_INFLIGHT | FDF_AUX_POLL_OUT,
    );
    let dlv_no_ra_out4 = a.jcc_fwd(Jcc::Jne);
    a.alu32_ri(1, RAX, FDF_NEED_REARM_POLL_OUT as i32);
    a.mov_mr32(RSI, FDE_FLAGS_OFF, RAX);
    a.call_to(h.enqueue_rearm)?;
    let dlv_out_done = a.pos();
    a.patch(dlv_no_ra_out, dlv_out_done)?;
    a.patch(dlv_no_ra_out2, dlv_out_done)?;
    a.patch(dlv_no_ra_out3, dlv_out_done)?;
    a.patch(dlv_no_ra_out4, dlv_out_done)?;
    // events == 0 socket got EPOLLERR|EPOLLHUP -> rearm poll_in(POLLERR|POLLHUP)
    a.mov_rm32(RCX, RSI, FDE_REG_EVENTS_OFF); // reload after enqueue_rearm
    a.test32_ri(R10, 0x18);
    let dlv_no_ra_err = a.jcc_fwd(Jcc::Je);
    a.test32_ri(RCX, 5);
    let dlv_no_ra_err2 = a.jcc_fwd(Jcc::Jne);
    a.mov_rm32(RAX, RSI, FDE_FLAGS_OFF);
    a.test32_ri(RAX, FDF_RD_INFLIGHT | FDF_POLL_IN_INFLIGHT);
    let dlv_no_ra_err3 = a.jcc_fwd(Jcc::Jne);
    a.alu32_ri(1, RAX, FDF_NEED_REARM_POLL_IN as i32);
    a.mov_mr32(RSI, FDE_FLAGS_OFF, RAX);
    a.call_to(h.enqueue_rearm)?;
    let dlv_err_done = a.pos();
    a.patch(dlv_no_ra_err, dlv_err_done)?;
    a.patch(dlv_no_ra_err2, dlv_err_done)?;
    a.patch(dlv_no_ra_err3, dlv_err_done)?;
    // If persist_in != 0, re-enqueue for the NEXT SysEpollWait call!
    a.alu32_rr(0x85, R11, R11);
    a.jcc_to(Jcc::Je, deliv_lp)?;
    a.call_to(h.enqueue_ready)?;
    a.jmp_to(deliv_lp)?;

    let deliv_done_pos = a.pos();
    a.patch(deliv_done1, deliv_done_pos)?;
    a.patch(deliv_done2, deliv_done_pos)?;
    // If n_ready > 0 -> return n_ready!
    a.alu64_rr(0x85, R8, R8);
    let wt_have_events = a.jcc_fwd(Jcc::Jne);
    // If did_enter == 2 (final reap after timeout=0 or -ETIME), return 0!
    a.mov_rm32(RAX, RSP, 40);
    a.alu32_ri(7, RAX, 2);
    let wt_ret_zero = a.jcc_fwd(Jcc::Je);

    // 5. No ready events yet -> prepare SQ submission & release inst.lock before io_uring_enter!
    a.mov_rm32(RSI, RBX, INST_SQ_PENDING_OFF); // rsi = to_submit
    a.alu32_rr(0x85, RSI, RSI);
    let wt_no_pub = a.jcc_fwd(Jcc::Je);
    a.mov_mi32(RBX, INST_SQ_PENDING_OFF, 0);
    a.mov_rm32(RCX, RBX, INST_WR_PENDING_OFF);
    a.alu32_rr(0x85, RCX, RCX);
    let wt_no_wrp = a.jcc_fwd(Jcc::Je);
    a.mov_mi32(RBX, INST_WR_PENDING_OFF, 0);
    a.mov_rm64(RDX, R15, SC_VFD_BASE_OFF);
    a.xor_rr32(RAX, RAX);
    a.alu32_rr(0x29, RAX, RCX);
    a.lock_xadd32(RDX, VFD_HDR_WR_PENDING_OFF, RAX);
    let wt_no_wrp_pos = a.pos();
    a.patch(wt_no_wrp, wt_no_wrp_pos)?;
    a.mov_rm32(RCX, RBX, INST_SQ_TAIL_SHADOW_OFF);
    a.mov_rm64(RDX, RBX, INST_SQ_TAIL_PTR_OFF);
    a.mov_mr32(RDX, 0, RCX);
    let wt_no_pub_pos = a.pos();
    a.patch(wt_no_pub, wt_no_pub_pos)?;
    a.movsx_rm32(RDI, RBX, INST_RING_FD_OFF);
    a.call_to(h.unlock_inst)?;

    // Branch on timeout_ms (r14): == 0, < 0, > 0
    a.alu64_rr(0x85, R14, R14);
    let wt_to_neg = a.jcc_fwd(Jcc::Js);
    let wt_to_pos = a.jcc_fwd(Jcc::Jg);

    // timeout_ms == 0: io_uring_enter(ring_fd, to_submit, 0, GETEVENTS, NULL, 0), then final reap
    a.xor_rr32(RDX, RDX);
    a.mov_ri32(R10, IORING_ENTER_GETEVENTS);
    a.xor_rr32(R8, R8);
    a.xor_rr32(R9, R9);
    a.mov_ri32(RAX, SYS_IO_URING_ENTER);
    a.syscall();
    a.mov_mi32(RSP, 40, 2); // final check after reap
    a.call_to(h.lock_inst)?;
    a.call_to(h.reap_cqes)?;
    a.jmp_to(wt_deliver_entry)?;

    // timeout_ms < 0: blocking io_uring_enter(ring_fd, to_submit, 1, GETEVENTS, NULL, 0)
    let wt_to_neg_pos = a.pos();
    a.patch(wt_to_neg, wt_to_neg_pos)?;
    a.mov_ri32(RDX, 1);
    a.mov_ri32(R10, IORING_ENTER_GETEVENTS);
    a.xor_rr32(R8, R8);
    a.xor_rr32(R9, R9);
    a.mov_ri32(RAX, SYS_IO_URING_ENTER);
    a.syscall();
    a.push(RAX);
    a.call_to(h.lock_inst)?;
    a.pop(RAX);
    a.alu64_ri(7, RAX, -4); // -EINTR
    a.jcc_to(Jcc::Je, wt_outer_lp)?;
    a.alu64_rr(0x85, RAX, RAX);
    let wt_err1 = a.jcc_fwd(Jcc::Js);
    a.jmp_to(wt_outer_lp)?;

    // timeout_ms > 0: EXT_ARG with __kernel_timespec on stack
    let wt_to_pos_pos = a.pos();
    a.patch(wt_to_pos, wt_to_pos_pos)?;
    a.push(RDI);
    a.push(RSI);
    // tv_sec = r14 / 1000, tv_nsec = (r14 % 1000) * 1_000_000
    a.mov_rr(RAX, R14);
    a.xor_rr32(RDX, RDX);
    a.mov_ri32(RCX, 1000);
    a.div64_r(RCX);
    a.mov_mr64(RSP, 24 + 16, RAX); // ts.tv_sec (offset +16 for 2 pushes)
    a.imul64_ri(RDX, RDX, 1_000_000);
    a.mov_mr64(RSP, 32 + 16, RDX); // ts.tv_nsec
                                   // getevents_arg = { 0, 0, 0, &ts }
    a.xor_rr32(RAX, RAX);
    a.mov_mr64(RSP, 16, RAX);
    a.mov_mr64(RSP, 8 + 16, RAX);
    a.lea_disp(RAX, RSP, 24 + 16);
    a.mov_mr64(RSP, 16 + 16, RAX);
    a.pop(RSI);
    a.pop(RDI);
    a.mov_ri32(RDX, 1);
    a.mov_ri32(R10, IORING_ENTER_GETEVENTS | IORING_ENTER_EXT_ARG);
    a.mov_rr(R8, RSP); // &getevents_arg
    a.mov_ri32(R9, 24);
    a.mov_ri32(RAX, SYS_IO_URING_ENTER);
    a.syscall();
    a.push(RAX);
    a.call_to(h.lock_inst)?;
    a.pop(RAX);
    a.alu64_ri(7, RAX, -4); // -EINTR
    a.jcc_to(Jcc::Je, wt_outer_lp)?;
    a.alu64_ri(7, RAX, -62); // -ETIME
    let wt_not_etime = a.jcc_fwd(Jcc::Jne);
    a.mov_mi32(RSP, 40, 2); // final check after reap -> return 0 if none
    a.call_to(h.reap_cqes)?;
    a.jmp_to(wt_deliver_entry)?;
    let wt_not_etime_pos = a.pos();
    a.patch(wt_not_etime, wt_not_etime_pos)?;
    a.alu64_rr(0x85, RAX, RAX);
    let wt_err2 = a.jcc_fwd(Jcc::Js);
    a.jmp_to(wt_outer_lp)?;

    let wt_have_events_pos = a.pos();
    a.patch(wt_have_events, wt_have_events_pos)?;
    a.mov_rr(RAX, R8);
    let wt_unlock_jmp1 = a.jmp_fwd();
    let wt_ret_zero_pos = a.pos();
    a.patch(wt_ret_zero, wt_ret_zero_pos)?;
    a.xor_rr32(RAX, RAX);
    let wt_unlock_pos = a.pos();
    a.patch(wt_unlock_jmp1, wt_unlock_pos)?;
    a.patch(wt_err1, wt_unlock_pos)?;
    a.patch(wt_err2, wt_unlock_pos)?;
    a.call_to(h.unlock_inst)?;
    a.alu64_ri(0, RSP, 48);
    let wt_ret = a.jmp_fwd();

    let wt_ft_pos = a.pos();
    a.patch(wt_ft1, wt_ft_pos)?;
    a.patch(wt_ft2, wt_ft_pos)?;
    a.mov_ri64(RAX, IOURING_FALLTHROUGH);

    let wt_ret_pos = a.pos();
    a.patch(wt_ret, wt_ret_pos)?;
    for &r in [RBX, RBP, R8, R9, R10, R12, R13, R14].iter().rev() {
        a.pop(r);
    }
    a.ret();
    Ok(wait)
}

fn emit_x64_stub_read(a: &mut X64Buf<'_>, h: &X64Helpers) -> Result<usize, AotError> {
    // =====================================================================
    // Public Stub 4: IoUringRead
    // In: rdi=vfd, rsi=dst_ptr, rdx=len, rcx=vfd_tag_flags, r15=meta.
    // Out: rax = bytes read / 0 / -errno, or IOURING_FALLTHROUGH -> direct SYS_read.
    // =====================================================================
    a.align16();
    let read = a.pos();
    // Ultra-fast check before saving callee regs: if [vfd_base + 0] == 0 -> fallthrough in 3 insns!
    a.mov_rm64(RAX, R15, SC_VFD_BASE_OFF);
    a.mov_rm64(R11, RAX, VFD_HDR_GLOBAL_PTR_OFF);
    a.alu64_rr(0x85, R11, R11);
    let rd_fast_ft = a.jcc_fwd(Jcc::Je);
    a.mov_rm64_sib(R11, R11, RDI, 3, GLOBAL_FD_OWNER_OFF);
    a.alu64_rr(0x85, R11, R11);
    let rd_not_owned = a.jcc_fwd(Jcc::Je);

    for &r in &[RBX, RBP, R8, R9, R10, R12, R13, R14] {
        a.push(r);
    }
    a.mov_rr(RBX, R11); // inst
    a.mov_rr(R12, RDI); // vfd
    a.mov_rr(R13, RSI); // dst_ptr
    a.mov_rr(R14, RDX); // len
    a.lea_fde(RBP, RBX, R12, RAX); // rbp = entry

    a.call_to(h.lock_inst)?;

    let rd_check_buf = a.pos();
    // 1. Buffered bytes available (`rd_len > 0`) -> 0-syscall memcpy!
    a.movzx_rm16(RCX, RBP, FDE_RD_LEN_OFF);
    a.alu32_rr(0x85, RCX, RCX);
    let rd_no_buf = a.jcc_fwd(Jcc::Je);
    // take = min(len, rd_len)
    a.mov_rr(R8, R14);
    a.alu64_rr(0x39, R8, RCX);
    let rd_take_ok = a.jcc_fwd(Jcc::Jbe);
    a.mov_rr(R8, RCX);
    let rd_take_ok_pos = a.pos();
    a.patch(rd_take_ok, rd_take_ok_pos)?;
    // memcpy(dst = r13, src = inst + RD_POOL + (rd_slot << 12) + rd_off, count = r8)
    a.mov_rr(RDI, R13);
    a.movsx_rm16(RSI, RBP, FDE_RD_SLOT_OFF);
    a.shl64_ri(RSI, IORING_SLOT_SHIFT);
    a.lea_sib(RSI, RBX, RSI, 0, INST_RD_POOL_OFF);
    a.movzx_rm16(RAX, RBP, FDE_RD_OFF_OFF);
    a.alu64_rr(0x01, RSI, RAX);
    a.mov_rr(RCX, R8);
    a.rep_movsb();
    // Update rd_off += take, rd_len -= take
    a.movzx_rm16(RAX, RBP, FDE_RD_OFF_OFF);
    a.alu32_rr(0x01, RAX, R8);
    a.mov_mr16(RBP, FDE_RD_OFF_OFF, RAX);
    a.movzx_rm16(RCX, RBP, FDE_RD_LEN_OFF);
    a.alu32_rr(0x29, RCX, R8);
    a.mov_mr16(RBP, FDE_RD_LEN_OFF, RCX);
    // If rd_len > 0 (partial read): keep EPOLLIN latched & ensure in ready_q!
    a.alu32_rr(0x85, RCX, RCX);
    let rd_drained = a.jcc_fwd(Jcc::Je);
    a.mov_rm32(RAX, RBP, FDE_REG_EVENTS_OFF);
    a.alu32_ri(4, RAX, (FDE_REG_REGISTERED | 1) as i32);
    a.alu32_ri(7, RAX, (FDE_REG_REGISTERED | 1) as i32);
    let rd_part_ret = a.jcc_fwd(Jcc::Jne);
    a.mov_rr(RDI, R12);
    a.call_to(h.enqueue_ready)?;
    let rd_part_ret_pos = a.pos();
    a.patch(rd_part_ret, rd_part_ret_pos)?;
    a.mov_rr(RAX, R8);
    let rd_unlock1 = a.jmp_fwd();

    // rd_len == 0: clear EPOLLIN (unless EOF/err), re-arm READ_FIXED if registered, else free slot!
    let rd_drained_pos = a.pos();
    a.patch(rd_drained, rd_drained_pos)?;
    a.mov_mi32(RBP, FDE_RD_OFF_OFF, 0);
    a.mov_rm32(RAX, RBP, FDE_FLAGS_OFF);
    a.test32_ri(RAX, FDF_RD_EOF);
    let rd_keep_ev = a.jcc_fwd(Jcc::Jne);
    a.mov_rm32(RDX, RBP, FDE_RD_ERR_OFF);
    a.alu32_rr(0x85, RDX, RDX);
    let rd_keep_ev2 = a.jcc_fwd(Jcc::Jne);
    a.mov_rm32(RDX, RBP, FDE_READY_EVENTS_OFF);
    a.alu32_ri(4, RDX, !1);
    a.mov_mr32(RBP, FDE_READY_EVENTS_OFF, RDX);
    let rd_keep_ev_pos = a.pos();
    a.patch(rd_keep_ev, rd_keep_ev_pos)?;
    a.patch(rd_keep_ev2, rd_keep_ev_pos)?;
    // If still registered with EPOLLIN and CAN_BUF_IO -> re-arm READ_FIXED (0 syscalls!)
    a.mov_rm32(RDX, RBP, FDE_REG_EVENTS_OFF);
    a.test32_ri(RDX, FDE_REG_REGISTERED);
    let rd_after_del = a.jcc_fwd(Jcc::Je);
    a.test32_ri(RDX, 1);
    let rd_done_ret1 = a.jcc_fwd(Jcc::Je);
    a.test32_ri(RAX, FDF_CAN_BUF_IO);
    let rd_done_ret2 = a.jcc_fwd(Jcc::Je);
    a.mov_rr(RDI, R12);
    a.mov_rr(RSI, RBP);
    a.call_to(h.queue_read)?;
    a.mov_rr(RAX, R8);
    let rd_unlock2 = a.jmp_fwd();
    // Drained after DEL: free rd_slot (and clear fd_owner if wr_len == 0)
    let rd_after_del_pos = a.pos();
    a.patch(rd_after_del, rd_after_del_pos)?;
    a.movsx_rm16(RDI, RBP, FDE_RD_SLOT_OFF);
    a.mov_ri32(RAX, 0xFFFF);
    a.mov_mr16(RBP, FDE_RD_SLOT_OFF, RAX);
    a.call_to(h.free_rd_slot)?;
    a.movzx_rm16(RAX, RBP, FDE_WR_LEN_OFF);
    a.alu32_rr(0x85, RAX, RAX);
    let rd_done_ret3 = a.jcc_fwd(Jcc::Jne);
    a.mov_rm64(RAX, R15, SC_VFD_BASE_OFF);
    a.mov_rm64(R9, RAX, VFD_HDR_GLOBAL_PTR_OFF);
    a.lea_sib(R9, R9, R12, 3, GLOBAL_FD_OWNER_OFF);
    a.mov_rr(RAX, RBX);
    a.xor_rr32(RCX, RCX);
    a.lock_cmpxchg64(R9, 0, RCX);
    let rd_done_ret_pos = a.pos();
    a.patch(rd_done_ret1, rd_done_ret_pos)?;
    a.patch(rd_done_ret2, rd_done_ret_pos)?;
    a.patch(rd_done_ret3, rd_done_ret_pos)?;
    a.mov_rr(RAX, R8);
    let rd_unlock3 = a.jmp_fwd();

    // 2. No buffered bytes: check rd_err, FD_RD_EOF, or FD_RD_INFLIGHT
    let rd_no_buf_pos = a.pos();
    a.patch(rd_no_buf, rd_no_buf_pos)?;
    a.movsx_rm32(RAX, RBP, FDE_RD_ERR_OFF);
    a.alu64_rr(0x85, RAX, RAX);
    let rd_no_err = a.jcc_fwd(Jcc::Je);
    a.mov_mi32(RBP, FDE_RD_ERR_OFF, 0);
    // Mark EOF so subsequent reads after fatal error don't re-enter kernel unnecessarily
    a.mov_rm32(RCX, RBP, FDE_FLAGS_OFF);
    a.alu32_ri(1, RCX, FDF_RD_EOF as i32);
    a.mov_mr32(RBP, FDE_FLAGS_OFF, RCX);
    let rd_unlock4 = a.jmp_fwd();

    let rd_no_err_pos = a.pos();
    a.patch(rd_no_err, rd_no_err_pos)?;
    a.mov_rm32(RCX, RBP, FDE_FLAGS_OFF);
    a.test32_ri(RCX, FDF_RD_EOF);
    let rd_not_eof = a.jcc_fwd(Jcc::Je);
    a.xor_rr32(RAX, RAX); // return 0 (EOF)
    let rd_unlock5 = a.jmp_fwd();

    let rd_not_eof_pos = a.pos();
    a.patch(rd_not_eof, rd_not_eof_pos)?;
    // Reap any already-completed CQEs in userspace (0 syscalls!), and if sq_pending > 0 flush SQ once!
    // Use r10d as retry flag (0 -> try reap/flush once, 1 -> already flushed).
    a.test32_ri(RCX, FDF_RD_INFLIGHT);
    let rd_not_inflight = a.jcc_fwd(Jcc::Je);
    a.call_to(h.reap_cqes)?;
    a.movzx_rm16(RAX, RBP, FDE_RD_LEN_OFF);
    a.alu32_rr(0x85, RAX, RAX);
    a.jcc_to(Jcc::Jne, rd_check_buf)?;
    a.mov_rm32(RAX, RBP, FDE_RD_ERR_OFF);
    a.alu32_rr(0x85, RAX, RAX);
    a.jcc_to(Jcc::Jne, rd_check_buf)?;
    a.mov_rm32(RAX, RBP, FDE_FLAGS_OFF);
    a.test32_ri(RAX, FDF_RD_EOF);
    a.jcc_to(Jcc::Jne, rd_check_buf)?;
    // If sq_pending > 0 (e.g., loopback SEND or freshly re-armed READ_FIXED), flush once and re-check!
    a.mov_rm32(RAX, RBX, INST_SQ_PENDING_OFF);
    a.alu32_rr(0x85, RAX, RAX);
    let rd_eagain = a.jcc_fwd(Jcc::Je);
    a.call_to(h.flush_sq)?;
    a.call_to(h.reap_cqes)?;
    a.movzx_rm16(RAX, RBP, FDE_RD_LEN_OFF);
    a.alu32_rr(0x85, RAX, RAX);
    a.jcc_to(Jcc::Jne, rd_check_buf)?;
    a.mov_rm32(RAX, RBP, FDE_RD_ERR_OFF);
    a.alu32_rr(0x85, RAX, RAX);
    a.jcc_to(Jcc::Jne, rd_check_buf)?;
    a.mov_rm32(RAX, RBP, FDE_FLAGS_OFF);
    a.test32_ri(RAX, FDF_RD_EOF);
    a.jcc_to(Jcc::Jne, rd_check_buf)?;
    let rd_eagain_pos = a.pos();
    a.patch(rd_eagain, rd_eagain_pos)?;
    a.mov_ri64(RAX, (-11_i64).cast_unsigned()); // -EAGAIN (0 syscalls when sq_pending == 0!)
    let rd_unlock6 = a.jmp_fwd();

    // Not inflight (poll-only socket/eventfd): flush pending SQ so loopback writes are visible, then fallthrough!
    let rd_not_inflight_pos = a.pos();
    a.patch(rd_not_inflight, rd_not_inflight_pos)?;
    a.call_to(h.flush_sq)?;
    a.mov_ri64(RAX, IOURING_FALLTHROUGH);

    let rd_unlock_pos = a.pos();
    a.patch(rd_unlock1, rd_unlock_pos)?;
    a.patch(rd_unlock2, rd_unlock_pos)?;
    a.patch(rd_unlock3, rd_unlock_pos)?;
    a.patch(rd_unlock4, rd_unlock_pos)?;
    a.patch(rd_unlock5, rd_unlock_pos)?;
    a.patch(rd_unlock6, rd_unlock_pos)?;
    a.call_to(h.unlock_inst)?;
    for &r in [RBX, RBP, R8, R9, R10, R12, R13, R14].iter().rev() {
        a.pop(r);
    }
    a.ret();

    // Not owned by any io_uring inst: if reading a socket while global_wr_pending > 0, flush all rings!
    let rd_not_owned_pos = a.pos();
    a.patch(rd_not_owned, rd_not_owned_pos)?;
    a.mov_rr32(RAX, RCX);
    a.alu32_ri(4, RAX, VFD_KIND_MASK as i32);
    a.alu32_ri(7, RAX, VFD_KIND_SOCKET as i32);
    let rd_fast_ft2 = a.jcc_fwd(Jcc::Jne);
    a.call_to(h.flush_all)?;
    let rd_fast_ft_pos = a.pos();
    a.patch(rd_fast_ft, rd_fast_ft_pos)?;
    a.patch(rd_fast_ft2, rd_fast_ft_pos)?;
    a.mov_ri64(RAX, IOURING_FALLTHROUGH);
    a.ret();
    Ok(read)
}

fn emit_x64_stub_write(a: &mut X64Buf<'_>, h: &X64Helpers) -> Result<usize, AotError> {
    // =====================================================================
    // Public Stub 5: IoUringWrite
    // In: rdi=vfd, rsi=src_ptr, rdx=len, rcx=vfd_tag_flags, r15=meta.
    // Out: rax = bytes written / -errno, or IOURING_FALLTHROUGH -> direct SYS_sendto.
    // =====================================================================
    a.align16();
    let write = a.pos();
    a.mov_rm64(RAX, R15, SC_VFD_BASE_OFF);
    a.mov_rm64(R11, RAX, VFD_HDR_GLOBAL_PTR_OFF);
    a.alu64_rr(0x85, R11, R11);
    let wr_fast_ft1 = a.jcc_fwd(Jcc::Je);
    a.mov_rm64_sib(R11, R11, RDI, 3, GLOBAL_FD_OWNER_OFF);
    a.alu64_rr(0x85, R11, R11);
    let wr_fast_ft2 = a.jcc_fwd(Jcc::Je);

    for &r in &[RBX, RBP, R8, R9, R10, R12, R13, R14] {
        a.push(r);
    }
    a.mov_rr(RBX, R11); // inst
    a.mov_rr(R12, RDI); // vfd
    a.mov_rr(R13, RSI); // src_ptr
    a.mov_rr(R14, RDX); // len
    a.lea_fde(RBP, RBX, R12, RAX);

    a.call_to(h.lock_inst)?;

    // Only buffered TCP client sockets (`FDF_CAN_BUF_IO`) use deferred write staging.
    a.mov_rm32(RCX, RBP, FDE_FLAGS_OFF);
    a.test32_ri(RCX, FDF_CAN_BUF_IO);
    let wr_ft_unlock1 = a.jcc_fwd(Jcc::Je);

    // 1. Report any latched async write error (-EPIPE / -ECONNRESET) immediately!
    a.movsx_rm32(RAX, RBP, FDE_WR_ERR_OFF);
    a.alu64_rr(0x85, RAX, RAX);
    let wr_no_err = a.jcc_fwd(Jcc::Je);
    a.mov_mi32(RBP, FDE_WR_ERR_OFF, 0);
    let wr_unlock1 = a.jmp_fwd();

    let wr_no_err_pos = a.pos();
    a.patch(wr_no_err, wr_no_err_pos)?;
    // 2. If previous write is in-flight, reap CQ (and flush SQ once if still inflight & sq_pending > 0).
    a.test32_ri(RCX, FDF_WR_INFLIGHT);
    let wr_not_inflight = a.jcc_fwd(Jcc::Je);
    a.call_to(h.reap_cqes)?;
    a.mov_rm32(RCX, RBP, FDE_FLAGS_OFF);
    a.test32_ri(RCX, FDF_WR_INFLIGHT);
    let wr_not_inflight2 = a.jcc_fwd(Jcc::Je);
    a.mov_rm32(RAX, RBX, INST_SQ_PENDING_OFF);
    a.alu32_rr(0x85, RAX, RAX);
    let wr_not_inflight3 = a.jcc_fwd(Jcc::Je);
    a.call_to(h.flush_sq)?;
    a.call_to(h.reap_cqes)?;
    let wr_not_inflight_pos = a.pos();
    a.patch(wr_not_inflight, wr_not_inflight_pos)?;
    a.patch(wr_not_inflight2, wr_not_inflight_pos)?;
    a.patch(wr_not_inflight3, wr_not_inflight_pos)?;

    // Re-check wr_err after reaping!
    a.movsx_rm32(RAX, RBP, FDE_WR_ERR_OFF);
    a.alu64_rr(0x85, RAX, RAX);
    let wr_no_err2 = a.jcc_fwd(Jcc::Je);
    a.mov_mi32(RBP, FDE_WR_ERR_OFF, 0);
    let wr_unlock2 = a.jmp_fwd();

    let wr_no_err2_pos = a.pos();
    a.patch(wr_no_err2, wr_no_err2_pos)?;
    // If wr_len > 0 or still FDF_WR_INFLIGHT -> backpressure: return -EAGAIN (-11)!
    a.mov_rm32(RCX, RBP, FDE_FLAGS_OFF);
    a.test32_ri(RCX, FDF_WR_INFLIGHT);
    let wr_eagain1 = a.jcc_fwd(Jcc::Jne);
    a.movzx_rm16(RAX, RBP, FDE_WR_LEN_OFF);
    a.alu32_rr(0x85, RAX, RAX);
    let wr_eagain2 = a.jcc_fwd(Jcc::Jne);

    // 3. len == 0 -> return 0 (0 syscalls)
    a.alu64_rr(0x85, R14, R14);
    let wr_nonzero = a.jcc_fwd(Jcc::Jne);
    a.xor_rr32(RAX, RAX);
    let wr_unlock3 = a.jmp_fwd();

    let wr_nonzero_pos = a.pos();
    a.patch(wr_nonzero, wr_nonzero_pos)?;
    // 4. If peer already hit EOF/ERR/HUP, fall through to synchronous SYS_sendto for immediate -EPIPE!
    a.test32_ri(RCX, FDF_RD_EOF);
    let wr_ft_unlock2 = a.jcc_fwd(Jcc::Jne);
    a.mov_rm32(RAX, RBP, FDE_READY_EVENTS_OFF);
    a.test32_ri(RAX, 0x18);
    let wr_ft_unlock3 = a.jcc_fwd(Jcc::Jne);

    // 5. If len > 4096 (e.g., 1 MB Gate 3 response) or no free wr_slot -> fall through to direct SYS_sendto!
    a.alu64_ri(7, R14, IORING_SLOT_BYTES as i32);
    let wr_ft_unlock4 = a.jcc_fwd(Jcc::Ja);
    a.call_to(h.alloc_wr_slot)?;
    a.alu64_rr(0x85, RAX, RAX);
    let wr_ft_unlock5 = a.jcc_fwd(Jcc::Js);

    // Copy len bytes from guest src_ptr (r13) -> wr_pool[slot << 12]
    a.mov_mr16(RBP, FDE_WR_SLOT_OFF, RAX);
    a.mov_mi32(RBP, FDE_WR_OFF_OFF, 0);
    a.mov_mr16(RBP, FDE_WR_LEN_OFF, R14);
    a.shl64_ri(RAX, IORING_SLOT_SHIFT);
    a.lea_sib(RDI, RBX, RAX, 0, INST_WR_POOL_OFF);
    a.mov_rr(RSI, R13);
    a.mov_rr(RCX, R14);
    a.rep_movsb();
    // Queue IORING_OP_SEND into SQ (0 syscalls!)
    a.mov_rr(RDI, R12);
    a.mov_rr(RSI, RBP);
    a.call_to(h.queue_send)?;
    a.mov_rr(RAX, R14); // return len
    let wr_unlock4 = a.jmp_fwd();

    let wr_eagain_pos = a.pos();
    a.patch(wr_eagain1, wr_eagain_pos)?;
    a.patch(wr_eagain2, wr_eagain_pos)?;
    a.mov_ri64(RAX, (-11_i64).cast_unsigned()); // -EAGAIN
    let wr_unlock5 = a.jmp_fwd();

    let wr_ft_unlock_pos = a.pos();
    a.patch(wr_ft_unlock1, wr_ft_unlock_pos)?;
    a.patch(wr_ft_unlock2, wr_ft_unlock_pos)?;
    a.patch(wr_ft_unlock3, wr_ft_unlock_pos)?;
    a.patch(wr_ft_unlock4, wr_ft_unlock_pos)?;
    a.patch(wr_ft_unlock5, wr_ft_unlock_pos)?;
    a.mov_ri64(RAX, IOURING_FALLTHROUGH);

    let wr_unlock_pos = a.pos();
    a.patch(wr_unlock1, wr_unlock_pos)?;
    a.patch(wr_unlock2, wr_unlock_pos)?;
    a.patch(wr_unlock3, wr_unlock_pos)?;
    a.patch(wr_unlock4, wr_unlock_pos)?;
    a.patch(wr_unlock5, wr_unlock_pos)?;
    a.call_to(h.unlock_inst)?;
    for &r in [RBX, RBP, R8, R9, R10, R12, R13, R14].iter().rev() {
        a.pop(r);
    }
    a.ret();

    let wr_fast_ft_pos = a.pos();
    a.patch(wr_fast_ft1, wr_fast_ft_pos)?;
    a.patch(wr_fast_ft2, wr_fast_ft_pos)?;
    a.mov_ri64(RAX, IOURING_FALLTHROUGH);
    a.ret();
    Ok(write)
}

fn emit_x64_stub_close(a: &mut X64Buf<'_>, h: &X64Helpers) -> Result<usize, AotError> {
    // =====================================================================
    // Public Stub 6: IoUringClose
    // In: rdi = guest vfd (already claimed with VFD_TAG_CLAIMING), rsi = old tag_flags, r15 = meta.
    // Out: rax = 1 if ring_fd was already closed (skip SYS_close), 0 if caller must call SYS_close.
    // Preserves: rbx, rbp, r8, r9, r10, r12, r13, r14, r15.
    // =====================================================================
    a.align16();
    let close = a.pos();
    a.mov_rm64(RAX, R15, SC_VFD_BASE_OFF);
    a.mov_rm64(R11, RAX, VFD_HDR_GLOBAL_PTR_OFF);
    a.alu64_rr(0x85, R11, R11);
    let cl_ret0_fast = a.jcc_fwd(Jcc::Je);

    for &r in &[RBX, RBP, R8, R9, R10, R12, R13, R14] {
        a.push(r);
    }
    a.mov_rr(R12, RDI); // vfd
    a.mov_rr(R13, R11); // global
    a.mov_rr32(RAX, RSI);
    a.alu32_ri(4, RAX, VFD_KIND_MASK as i32);
    a.alu32_ri(7, RAX, VFD_KIND_EPOLL as i32);
    let cl_is_epoll = a.jcc_fwd(Jcc::Je);

    // --- Closing SOCKET or EVENTFD ---
    a.alu32_ri(7, RAX, VFD_KIND_SOCKET as i32);
    let cl_is_sock = a.jcc_fwd(Jcc::Je);
    a.alu32_ri(7, RAX, VFD_KIND_EVENTFD as i32);
    let cl_done_zero1 = a.jcc_fwd(Jcc::Jne);
    let cl_is_sock_pos = a.pos();
    a.patch(cl_is_sock, cl_is_sock_pos)?;
    a.mov_rm64_sib(RBX, R13, R12, 3, GLOBAL_FD_OWNER_OFF);
    a.alu64_rr(0x85, RBX, RBX);
    let cl_done_zero2 = a.jcc_fwd(Jcc::Je);
    a.call_to(h.lock_inst)?;
    // Re-check owner under lock in case epfd was torn down concurrently
    a.mov_rm64_sib(RAX, R13, R12, 3, GLOBAL_FD_OWNER_OFF);
    a.alu64_rr(0x39, RAX, RBX);
    let cl_race = a.jcc_fwd(Jcc::Jne);
    a.lea_fde(R14, RBX, R12, RAX);
    a.mov_mi32(R14, FDE_REG_EVENTS_OFF, 0);
    a.mov_mi32(R14, FDE_READY_EVENTS_OFF, 0);
    a.mov_rr(RDI, R12);
    a.mov_rr(RSI, R14);
    a.mov_ri32(RDX, 1); // flush pending writes BEFORE cancelling read/poll!
    a.call_to(h.cancel_and_drain)?;
    a.movsx_rm16(RDI, R14, FDE_RD_SLOT_OFF);
    a.call_to(h.free_rd_slot)?;
    a.movsx_rm16(RDI, R14, FDE_WR_SLOT_OFF);
    a.call_to(h.free_wr_slot)?;
    // Reset entry cleanly
    a.mov_mi32(R14, FDE_RD_SLOT_OFF, u32::MAX);
    a.mov_mi32(R14, FDE_RD_OFF_OFF, 0);
    a.mov_mi32(R14, FDE_WR_OFF_OFF, 0);
    a.mov_mi32(R14, FDE_RD_ERR_OFF, 0);
    a.mov_mi32(R14, FDE_WR_ERR_OFF, 0);
    a.mov_rm32(RAX, R14, FDE_FLAGS_OFF);
    a.alu32_ri(4, RAX, (FDF_IN_READY_Q | FDF_IN_REARM_Q) as i32);
    a.mov_mr32(R14, FDE_FLAGS_OFF, RAX);
    // Clear fd_owner[vfd]
    a.lea_sib(R9, R13, R12, 3, GLOBAL_FD_OWNER_OFF);
    a.mov_rr(RAX, RBX);
    a.xor_rr32(RCX, RCX);
    a.lock_cmpxchg64(R9, 0, RCX);
    let cl_race_pos = a.pos();
    a.patch(cl_race, cl_race_pos)?;
    a.call_to(h.unlock_inst)?;
    a.xor_rr32(RAX, RAX);
    let cl_ret_jmp1 = a.jmp_fwd();

    // --- Closing EPOLL VFD ---
    let cl_is_epoll_pos = a.pos();
    a.patch(cl_is_epoll, cl_is_epoll_pos)?;
    a.mov_rm64_sib(RBX, R13, R12, 3, GLOBAL_EP_INST_OFF);
    a.alu64_rr(0x85, RBX, RBX);
    let cl_done_zero3 = a.jcc_fwd(Jcc::Je);
    a.call_to(h.lock_inst)?;
    // Detach global.ep_inst[epfd] = 0
    a.xor_rr32(RAX, RAX);
    a.mov_mr64_sib(R13, R12, 3, GLOBAL_EP_INST_OFF, RAX);
    // Cancel & drain every VFD 3..1024 owned by or inflight in this inst!
    a.mov_ri32(R14, 3);
    let ep_cl_lp = a.pos();
    a.lea_fde(RBP, RBX, R14, RAX);
    a.mov_rm32(RAX, RBP, FDE_FLAGS_OFF);
    a.test32_ri(RAX, FDF_ANY_INFLIGHT | FDF_AUX_POLL_OUT);
    let ep_cl_do = a.jcc_fwd(Jcc::Jne);
    a.mov_rm64_sib(RAX, R13, R14, 3, GLOBAL_FD_OWNER_OFF);
    a.alu64_rr(0x39, RAX, RBX);
    let ep_cl_skip = a.jcc_fwd(Jcc::Jne);
    let ep_cl_do_pos = a.pos();
    a.patch(ep_cl_do, ep_cl_do_pos)?;
    a.mov_rr(RDI, R14);
    a.mov_rr(RSI, RBP);
    a.mov_ri32(RDX, 1); // flush_wr_first = 1
    a.call_to(h.cancel_and_drain)?;
    a.lea_sib(R9, R13, R14, 3, GLOBAL_FD_OWNER_OFF);
    a.mov_rr(RAX, RBX);
    a.xor_rr32(RCX, RCX);
    a.lock_cmpxchg64(R9, 0, RCX);
    let ep_cl_skip_pos = a.pos();
    a.patch(ep_cl_skip, ep_cl_skip_pos)?;
    a.alu32_ri(0, R14, 1);
    a.alu32_ri(7, R14, 1024);
    a.jcc_to(Jcc::Jb, ep_cl_lp)?;

    // Cancel any inflight aux_epfd POLL_ADD before draining total_inflight to 0!
    a.mov_rm32(RAX, RBX, INST_AUX_POLL_INFLIGHT_OFF);
    a.alu32_rr(0x85, RAX, RAX);
    let ep_no_aux_cancel = a.jcc_fwd(Jcc::Je);
    a.call_to(h.alloc_sqe)?;
    a.mov_mi8(RAX, 0, IORING_OP_ASYNC_CANCEL);
    a.mov_ri32(RCX, UD_OP_AUX_EPOLL << 16);
    a.mov_mr64(RAX, 16, RCX);
    a.mov_ri32(RCX, UD_OP_CANCEL << 16);
    a.mov_mr64(RAX, 32, RCX);
    let ep_no_aux_cancel_pos = a.pos();
    a.patch(ep_no_aux_cancel, ep_no_aux_cancel_pos)?;

    // Flush any remaining SQ (e.g. CANCEL CQEs) and wait until total_inflight == 0
    a.call_to(h.flush_sq)?;
    a.call_to(h.reap_cqes)?;
    let ep_drain_lp = a.pos();
    a.mov_rm32(RAX, RBX, INST_TOTAL_INFLIGHT_OFF);
    a.alu32_rr(0x85, RAX, RAX);
    let ep_drained = a.jcc_fwd(Jcc::Je);
    a.movsx_rm32(RDI, RBX, INST_RING_FD_OFF);
    a.xor_rr32(RSI, RSI);
    a.mov_ri32(RDX, 1);
    a.mov_ri32(R10, IORING_ENTER_GETEVENTS);
    a.xor_rr32(R8, R8);
    a.xor_rr32(R9, R9);
    a.mov_ri32(RAX, SYS_IO_URING_ENTER);
    a.syscall();
    a.call_to(h.reap_cqes)?;
    a.jmp_to(ep_drain_lp)?;

    let ep_drained_pos = a.pos();
    a.patch(ep_drained, ep_drained_pos)?;
    // Close lazy aux_epfd if opened (zero inflight POLL_ADD refs remain)
    a.movsx_rm32(RDI, RBX, INST_AUX_EPFD_OFF);
    a.alu64_rr(0x85, RDI, RDI);
    let ep_no_aux_close = a.jcc_fwd(Jcc::Js);
    a.mov_ri32(RAX, 3);
    a.syscall();
    let ep_no_aux_close_pos = a.pos();
    a.patch(ep_no_aux_close, ep_no_aux_close_pos)?;
    // Safe teardown: munmap(sqes), munmap(sq_ring), close(ring_fd), munmap(inst) — ZERO inflight DMA!
    a.mov_rm64(RDI, RBX, INST_SQES_PTR_OFF);
    a.mov_rm64(RSI, RBX, INST_SQES_SZ_OFF);
    a.mov_ri32(RAX, 11);
    a.syscall();
    a.mov_rm64(RDI, RBX, INST_SQ_RING_PTR_OFF);
    a.mov_rm64(RSI, RBX, INST_SQ_RING_SZ_OFF);
    a.mov_ri32(RAX, 11);
    a.syscall();
    a.movsx_rm32(RDI, RBX, INST_RING_FD_OFF);
    a.mov_ri32(RAX, 3);
    a.syscall();
    a.mov_rr(RDI, RBX);
    a.mov_ri32(RSI, INST_MMAP_BYTES);
    a.mov_ri32(RAX, 11);
    a.syscall();
    a.mov_ri32(RAX, 1); // ring_fd already closed -> skip SYS_close in caller!
    let cl_ret_jmp2 = a.jmp_fwd();

    let cl_done_zero_pos = a.pos();
    a.patch(cl_done_zero1, cl_done_zero_pos)?;
    a.patch(cl_done_zero2, cl_done_zero_pos)?;
    a.patch(cl_done_zero3, cl_done_zero_pos)?;
    a.xor_rr32(RAX, RAX);

    let cl_ret_pos = a.pos();
    a.patch(cl_ret_jmp1, cl_ret_pos)?;
    a.patch(cl_ret_jmp2, cl_ret_pos)?;
    for &r in [RBX, RBP, R8, R9, R10, R12, R13, R14].iter().rev() {
        a.pop(r);
    }
    a.ret();

    let cl_ret0_fast_pos = a.pos();
    a.patch(cl_ret0_fast, cl_ret0_fast_pos)?;
    a.xor_rr32(RAX, RAX);
    a.ret();

    Ok(close)
}

// =========================================================================
// Part 2: Compact AArch64 Mini-Assembler (`A64Buf`) & Linux AArch64 Bundle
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
const X28: u8 = 28; // X28_META
const X29: u8 = 29;
const X30: u8 = 30;
const XZR: u8 = 31;
const SP: u8 = 31;

const CC_EQ: u8 = 0x0;
const CC_NE: u8 = 0x1;
const CC_HS: u8 = 0x2;
const CC_LO: u8 = 0x3;
const CC_HI: u8 = 0x8;
const CC_LS: u8 = 0x9;
const CC_GE: u8 = 0xA;
const CC_LT: u8 = 0xB;
const CC_GT: u8 = 0xC;
const CC_LE: u8 = 0xD;

const A64_SYS_EPOLL_CREATE1: u16 = 20;
const A64_SYS_EPOLL_CTL: u16 = 21;
const A64_SYS_EPOLL_PWAIT: u16 = 22;
const A64_SYS_FCNTL: u16 = 25;
const A64_SYS_CLOSE: u16 = 57;
const A64_SYS_MUNMAP: u16 = 215;
const A64_SYS_MMAP: u16 = 222;
const A64_SYS_MADVISE: u16 = 233;

struct A64Buf<'a> {
    code: &'a mut Vec<u8>,
}

impl<'a> A64Buf<'a> {
    fn new(code: &'a mut Vec<u8>) -> Self {
        Self { code }
    }

    #[inline]
    fn pos(&self) -> usize {
        self.code.len()
    }

    #[inline]
    fn emit(&mut self, w: u32) {
        self.code.extend_from_slice(&w.to_le_bytes());
    }

    #[inline]
    fn align16(&mut self) {
        while (self.code.len() & 15) != 0 {
            self.emit(0xD503_201F); // nop
        }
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
    fn yield_ins(&mut self) {
        self.emit(0xD503_203F);
    }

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

    fn mov_imm64(&mut self, rd: u8, val: u64) {
        if val == 0 {
            self.movz(rd, 0, 0);
            return;
        }
        let inv = !val;
        for hw in 0..4u8 {
            let shift = u32::from(hw) * 16;
            if (inv & !(0xFFFF_u64 << shift)) == 0 {
                self.movn(rd, ((inv >> shift) & 0xFFFF) as u16, hw);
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

    #[inline]
    fn mov_x(&mut self, rd: u8, rm: u8) {
        if rd != rm {
            self.emit(0xAA00_03E0 | (u32::from(rm & 31) << 16) | u32::from(rd & 31));
        }
    }

    #[inline]
    fn add_imm(&mut self, rd: u8, rn: u8, imm12: u16) {
        self.emit(
            0x9100_0000
                | (u32::from(imm12 & 0xFFF) << 10)
                | (u32::from(rn & 31) << 5)
                | u32::from(rd & 31),
        );
    }

    #[inline]
    fn add_imm_lsl12(&mut self, rd: u8, rn: u8, imm12: u16) {
        self.emit(
            0x9140_0000
                | (u32::from(imm12 & 0xFFF) << 10)
                | (u32::from(rn & 31) << 5)
                | u32::from(rd & 31),
        );
    }

    #[inline]
    fn sub_imm(&mut self, rd: u8, rn: u8, imm12: u16) {
        self.emit(
            0xD100_0000
                | (u32::from(imm12 & 0xFFF) << 10)
                | (u32::from(rn & 31) << 5)
                | u32::from(rd & 31),
        );
    }

    fn add_u32_off(&mut self, rd: u8, rn: u8, off: u32) {
        if off == 0 {
            self.mov_x(rd, rn);
        } else if off < 4096 {
            self.add_imm(rd, rn, off as u16);
        } else if off < 4096 * 4096 {
            let hi = (off >> 12) as u16;
            let lo = (off & 0xFFF) as u16;
            self.add_imm_lsl12(rd, rn, hi);
            if lo != 0 {
                self.add_imm(rd, rd, lo);
            }
        } else {
            self.mov_imm64(X17, u64::from(off));
            self.add_x(rd, rn, X17);
        }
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
    fn sub_w(&mut self, rd: u8, rn: u8, rm: u8) {
        self.emit(
            0x4B00_0000
                | (u32::from(rm & 31) << 16)
                | (u32::from(rn & 31) << 5)
                | u32::from(rd & 31),
        );
    }

    #[inline]
    fn add_w_imm(&mut self, rd: u8, rn: u8, imm12: u16) {
        self.emit(
            0x1100_0000
                | (u32::from(imm12 & 0xFFF) << 10)
                | (u32::from(rn & 31) << 5)
                | u32::from(rd & 31),
        );
    }

    #[inline]
    fn sub_w_imm(&mut self, rd: u8, rn: u8, imm12: u16) {
        self.emit(
            0x5100_0000
                | (u32::from(imm12 & 0xFFF) << 10)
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
    fn bic_x(&mut self, rd: u8, rn: u8, rm: u8) {
        self.emit(
            0x8A20_0000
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
    fn tst_x(&mut self, rn: u8, rm: u8) {
        self.emit(0xEA00_001F | (u32::from(rm & 31) << 16) | (u32::from(rn & 31) << 5));
    }

    #[inline]
    fn lsl_imm(&mut self, rd: u8, rn: u8, sh: u8) {
        let shift = sh & 63;
        let immr = (64 - shift) & 63;
        let imms = 63 - shift;
        self.emit(
            0xD340_0000
                | (u32::from(immr) << 16)
                | (u32::from(imms) << 10)
                | (u32::from(rn & 31) << 5)
                | u32::from(rd & 31),
        );
    }

    #[inline]
    fn lsr_imm(&mut self, rd: u8, rn: u8, sh: u8) {
        self.emit(
            0xD340_FC00
                | (u32::from(sh & 63) << 16)
                | (u32::from(rn & 31) << 5)
                | u32::from(rd & 31),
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
    fn rbit_x(&mut self, rd: u8, rn: u8) {
        self.emit(0xDAC0_0000 | (u32::from(rn & 31) << 5) | u32::from(rd & 31));
    }

    #[inline]
    fn clz_x(&mut self, rd: u8, rn: u8) {
        self.emit(0xDAC0_1000 | (u32::from(rn & 31) << 5) | u32::from(rd & 31));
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
    fn mul_x(&mut self, rd: u8, rn: u8, rm: u8) {
        self.emit(
            0x9B00_7C00
                | (u32::from(rm & 31) << 16)
                | (u32::from(rn & 31) << 5)
                | u32::from(rd & 31),
        );
    }

    #[inline]
    fn cmp_x(&mut self, rn: u8, rm: u8) {
        self.emit(0xEB00_001F | (u32::from(rm & 31) << 16) | (u32::from(rn & 31) << 5));
    }

    #[inline]
    fn cmp_w(&mut self, rn: u8, rm: u8) {
        self.emit(0x6B00_001F | (u32::from(rm & 31) << 16) | (u32::from(rn & 31) << 5));
    }

    #[inline]
    fn cmp_imm(&mut self, rn: u8, imm12: u16) {
        self.emit(0xF100_001F | (u32::from(imm12 & 0xFFF) << 10) | (u32::from(rn & 31) << 5));
    }

    #[inline]
    fn cmn_imm(&mut self, rn: u8, imm12: u16) {
        self.emit(0xB100_001F | (u32::from(imm12 & 0xFFF) << 10) | (u32::from(rn & 31) << 5));
    }

    #[inline]
    fn ldr_x(&mut self, rt: u8, rn: u8, off: u32) {
        let imm12 = (off >> 3) & 0xFFF;
        self.emit(0xF940_0000 | (imm12 << 10) | (u32::from(rn & 31) << 5) | u32::from(rt & 31));
    }

    #[inline]
    fn str_x(&mut self, rt: u8, rn: u8, off: u32) {
        let imm12 = (off >> 3) & 0xFFF;
        self.emit(0xF900_0000 | (imm12 << 10) | (u32::from(rn & 31) << 5) | u32::from(rt & 31));
    }

    #[inline]
    fn ldr_w(&mut self, rt: u8, rn: u8, off: u32) {
        let imm12 = (off >> 2) & 0xFFF;
        self.emit(0xB940_0000 | (imm12 << 10) | (u32::from(rn & 31) << 5) | u32::from(rt & 31));
    }

    #[inline]
    fn ldrsw(&mut self, rt: u8, rn: u8, off: u32) {
        let imm12 = (off >> 2) & 0xFFF;
        self.emit(0xB980_0000 | (imm12 << 10) | (u32::from(rn & 31) << 5) | u32::from(rt & 31));
    }

    #[inline]
    fn str_w(&mut self, rt: u8, rn: u8, off: u32) {
        let imm12 = (off >> 2) & 0xFFF;
        self.emit(0xB900_0000 | (imm12 << 10) | (u32::from(rn & 31) << 5) | u32::from(rt & 31));
    }

    #[inline]
    fn ldrh(&mut self, rt: u8, rn: u8, off: u32) {
        let imm12 = (off >> 1) & 0xFFF;
        self.emit(0x7940_0000 | (imm12 << 10) | (u32::from(rn & 31) << 5) | u32::from(rt & 31));
    }

    #[inline]
    fn ldrsh_x(&mut self, rt: u8, rn: u8, off: u32) {
        let imm12 = (off >> 1) & 0xFFF;
        self.emit(0x7980_0000 | (imm12 << 10) | (u32::from(rn & 31) << 5) | u32::from(rt & 31));
    }

    #[inline]
    fn strh(&mut self, rt: u8, rn: u8, off: u32) {
        let imm12 = (off >> 1) & 0xFFF;
        self.emit(0x7900_0000 | (imm12 << 10) | (u32::from(rn & 31) << 5) | u32::from(rt & 31));
    }

    #[inline]
    fn ldrb(&mut self, rt: u8, rn: u8, off: u32) {
        let imm12 = off & 0xFFF;
        self.emit(0x3940_0000 | (imm12 << 10) | (u32::from(rn & 31) << 5) | u32::from(rt & 31));
    }

    #[inline]
    fn strb(&mut self, rt: u8, rn: u8, off: u32) {
        let imm12 = off & 0xFFF;
        self.emit(0x3900_0000 | (imm12 << 10) | (u32::from(rn & 31) << 5) | u32::from(rt & 31));
    }

    #[inline]
    fn stp_x(&mut self, rt: u8, rt2: u8, rn: u8, off: i32) {
        let imm7 = ((off >> 3) as u32) & 0x7F;
        self.emit(
            0xA900_0000
                | (imm7 << 15)
                | (u32::from(rt2 & 31) << 10)
                | (u32::from(rn & 31) << 5)
                | u32::from(rt & 31),
        );
    }

    #[inline]
    fn ldp_x(&mut self, rt: u8, rt2: u8, rn: u8, off: i32) {
        let imm7 = ((off >> 3) as u32) & 0x7F;
        self.emit(
            0xA940_0000
                | (imm7 << 15)
                | (u32::from(rt2 & 31) << 10)
                | (u32::from(rn & 31) << 5)
                | u32::from(rt & 31),
        );
    }

    #[inline]
    fn ldar_w(&mut self, rt: u8, rn: u8) {
        self.emit(0x88DF_FC00 | (u32::from(rn & 31) << 5) | u32::from(rt & 31));
    }

    #[inline]
    fn stlr_w(&mut self, rt: u8, rn: u8) {
        self.emit(0x889F_FC00 | (u32::from(rn & 31) << 5) | u32::from(rt & 31));
    }

    #[inline]
    fn ldaxr_w(&mut self, rt: u8, rn: u8) {
        self.emit(0x885F_FC00 | (u32::from(rn & 31) << 5) | u32::from(rt & 31));
    }

    #[inline]
    fn stlxr_w(&mut self, rs: u8, rt: u8, rn: u8) {
        self.emit(
            0x8800_FC00
                | (u32::from(rs & 31) << 16)
                | (u32::from(rn & 31) << 5)
                | u32::from(rt & 31),
        );
    }

    #[inline]
    fn ldaxr_x(&mut self, rt: u8, rn: u8) {
        self.emit(0xC85F_FC00 | (u32::from(rn & 31) << 5) | u32::from(rt & 31));
    }

    #[inline]
    fn stlxr_x(&mut self, rs: u8, rt: u8, rn: u8) {
        self.emit(
            0xC800_FC00
                | (u32::from(rs & 31) << 16)
                | (u32::from(rn & 31) << 5)
                | u32::from(rt & 31),
        );
    }

    #[inline]
    fn clrex(&mut self) {
        self.emit(0xD503_3F5F);
    }

    #[inline]
    fn b_fwd(&mut self) -> usize {
        let p = self.pos();
        self.emit(0x1400_0000);
        p
    }

    #[inline]
    fn bl_fwd(&mut self) -> usize {
        let p = self.pos();
        self.emit(0x9400_0000);
        p
    }

    #[inline]
    fn b_cond_fwd(&mut self, cc: u8) -> usize {
        let p = self.pos();
        self.emit(0x5400_0000 | u32::from(cc & 15));
        p
    }

    #[inline]
    fn cbz_fwd(&mut self, rt: u8) -> usize {
        let p = self.pos();
        self.emit(0xB400_0000 | u32::from(rt & 31));
        p
    }

    #[inline]
    fn cbnz_fwd(&mut self, rt: u8) -> usize {
        let p = self.pos();
        self.emit(0xB500_0000 | u32::from(rt & 31));
        p
    }

    fn patch_b(&mut self, pos: usize, target: usize) -> Result<(), AotError> {
        let diff = (target as isize).wrapping_sub(pos as isize);
        if (diff & 3) != 0 {
            return Err(AotError::UnsupportedGraph(
                "io_uring branch relocation overflow",
            ));
        }
        let imm26 = diff >> 2;
        if !(-(1 << 25)..(1 << 25)).contains(&imm26) {
            return Err(AotError::UnsupportedGraph(
                "io_uring branch relocation overflow",
            ));
        }
        let slot = self
            .code
            .get_mut(pos..pos + 4)
            .ok_or(AotError::UnsupportedGraph(
                "io_uring branch relocation overflow",
            ))?;
        let arr: [u8; 4] = slot
            .as_ref()
            .try_into()
            .map_err(|_err| AotError::UnsupportedGraph("io_uring branch relocation overflow"))?;
        let word = u32::from_le_bytes(arr);
        let patched = (word & 0xFC00_0000) | ((imm26 as u32) & 0x03FF_FFFF);
        slot.copy_from_slice(&patched.to_le_bytes());
        Ok(())
    }

    fn patch_cond(&mut self, pos: usize, target: usize) -> Result<(), AotError> {
        let diff = (target as isize).wrapping_sub(pos as isize);
        if (diff & 3) != 0 {
            return Err(AotError::UnsupportedGraph(
                "io_uring branch relocation overflow",
            ));
        }
        let imm19 = diff >> 2;
        if !(-(1 << 18)..(1 << 18)).contains(&imm19) {
            return Err(AotError::UnsupportedGraph(
                "io_uring branch relocation overflow",
            ));
        }
        let slot = self
            .code
            .get_mut(pos..pos + 4)
            .ok_or(AotError::UnsupportedGraph(
                "io_uring branch relocation overflow",
            ))?;
        let arr: [u8; 4] = slot
            .as_ref()
            .try_into()
            .map_err(|_err| AotError::UnsupportedGraph("io_uring branch relocation overflow"))?;
        let word = u32::from_le_bytes(arr);
        let patched = (word & 0xFF00_001F) | (((imm19 as u32) & 0x7_FFFF) << 5);
        slot.copy_from_slice(&patched.to_le_bytes());
        Ok(())
    }

    fn patch_all_cond(&mut self, list: &[usize], target: usize) -> Result<(), AotError> {
        for &p in list {
            self.patch_cond(p, target)?;
        }
        Ok(())
    }

    fn b_to(&mut self, target: usize) -> Result<(), AotError> {
        let p = self.b_fwd();
        self.patch_b(p, target)
    }

    fn bl_to(&mut self, target: usize) -> Result<(), AotError> {
        let p = self.bl_fwd();
        self.patch_b(p, target)
    }

    fn b_cond_to(&mut self, cc: u8, target: usize) -> Result<(), AotError> {
        let p = self.b_cond_fwd(cc);
        self.patch_cond(p, target)
    }

    fn cbz_to(&mut self, rt: u8, target: usize) -> Result<(), AotError> {
        let p = self.cbz_fwd(rt);
        self.patch_cond(p, target)
    }

    fn cbnz_to(&mut self, rt: u8, target: usize) -> Result<(), AotError> {
        let p = self.cbnz_fwd(rt);
        self.patch_cond(p, target)
    }

    fn save_callee(&mut self) {
        self.sub_imm(SP, SP, 80);
        self.stp_x(X19, X20, SP, 0);
        self.stp_x(X21, X22, SP, 16);
        self.stp_x(X23, X24, SP, 32);
        self.stp_x(X25, X26, SP, 48);
        self.stp_x(X29, X30, SP, 64);
    }

    fn restore_callee(&mut self) {
        self.ldp_x(X19, X20, SP, 0);
        self.ldp_x(X21, X22, SP, 16);
        self.ldp_x(X23, X24, SP, 32);
        self.ldp_x(X25, X26, SP, 48);
        self.ldp_x(X29, X30, SP, 64);
        self.add_imm(SP, SP, 80);
    }

    fn addr_fde(&mut self, rd: u8, inst: u8, vfd: u8) {
        self.add_imm_lsl12(rd, inst, (INST_ENTRIES_OFF as u32 >> 12) as u16);
        self.add_x_lsl(rd, rd, vfd, 6);
    }

    fn emit_mmap_anon_nohuge(&mut self) -> Result<(), AotError> {
        // In: X1 = byte len. Out: X0 = ptr or negative errno (>= -4095).
        self.movz(X0, 0, 0);
        self.movz(X2, 3, 0); // PROT_READ | PROT_WRITE
        self.movz(X3, 0x22, 0); // MAP_PRIVATE | MAP_ANONYMOUS
        self.movn(X4, 0, 0); // -1
        self.movz(X5, 0, 0);
        self.movz(X8, A64_SYS_MMAP, 0);
        self.svc0();
        self.mov_imm64(X9, (-4095_i64).cast_unsigned());
        self.cmp_x(X0, X9);
        let fail = self.b_cond_fwd(CC_HS);
        // Best-effort madvise(X0, X1, MADV_NOHUGEPAGE)
        self.mov_x(X15, X0);
        self.movz(X2, LINUX_MADV_NOHUGEPAGE as u16, 0);
        self.movz(X8, A64_SYS_MADVISE, 0);
        self.svc0();
        self.mov_x(X0, X15);
        let done = self.pos();
        self.patch_cond(fail, done)?;
        Ok(())
    }

    /// Atomic add `delta_reg` (W) to `*(u32*)(addr_reg)`. Clobbers `X15, X16, X17`.
    fn atomic_add_w(&mut self, addr_reg: u8, delta_reg: u8) -> Result<(), AotError> {
        let lp = self.pos();
        self.ldaxr_w(X15, addr_reg);
        self.add_x(X16, X15, delta_reg);
        self.stlxr_w(X17, X16, addr_reg);
        self.cbnz_to(X17, lp)
    }

    /// Atomic cmpxchg64 at `[addr_reg]`: if `*addr == expected_reg`, store `new_reg`.
    /// Leaves previous value in `X0`, sets `X1 = 1` on success, `0` on failure. Clobbers `X16`.
    fn atomic_cmpxchg64(
        &mut self,
        addr_reg: u8,
        expected_reg: u8,
        new_reg: u8,
    ) -> Result<(), AotError> {
        let lp = self.pos();
        self.ldaxr_x(X0, addr_reg);
        self.cmp_x(X0, expected_reg);
        let fail = self.b_cond_fwd(CC_NE);
        self.stlxr_x(X16, new_reg, addr_reg);
        self.cbnz_to(X16, lp)?;
        self.movz(X1, 1, 0);
        let ok = self.b_fwd();
        let fail_pos = self.pos();
        self.patch_cond(fail, fail_pos)?;
        self.clrex();
        self.movz(X1, 0, 0);
        let done = self.pos();
        self.patch_b(ok, done)?;
        Ok(())
    }

    /// Byte-copy loop `X0` (dst), `X1` (src), `X2` (len). Clobbers `X0, X1, X2, X9`.
    fn emit_memcpy_loop(&mut self) -> Result<(), AotError> {
        let done = self.cbz_fwd(X2);
        let lp = self.pos();
        self.ldrb(X9, X1, 0);
        self.strb(X9, X0, 0);
        self.add_imm(X0, X0, 1);
        self.add_imm(X1, X1, 1);
        self.sub_imm(X2, X2, 1);
        self.cbnz_to(X2, lp)?;
        let done_pos = self.pos();
        self.patch_cond(done, done_pos)?;
        Ok(())
    }
}

/// Core ring & bitmap helper offsets inside the AArch64 `io_uring` bundle.
struct A64CoreHelpers {
    lock_inst: usize,
    unlock_inst: usize,
    flush_sq: usize,
    alloc_sqe: usize,
    enqueue_ready: usize,
    enqueue_rearm: usize,
    alloc_rd_slot: usize,
    free_rd_slot: usize,
    alloc_wr_slot: usize,
    free_wr_slot: usize,
}

/// Internal helper offsets inside the AArch64 `io_uring` bundle.
struct A64Helpers {
    lock_inst: usize,
    unlock_inst: usize,
    flush_sq: usize,
    alloc_sqe: usize,
    enqueue_ready: usize,
    enqueue_rearm: usize,
    free_rd_slot: usize,
    alloc_wr_slot: usize,
    free_wr_slot: usize,
    queue_poll_in: usize,
    queue_poll_out: usize,
    queue_read: usize,
    queue_send: usize,
    reap_cqes: usize,
    cancel_and_drain: usize,
    probe_env: usize,
    flush_all: usize,
}

/// Emits the complete Linux `AArch64` `io_uring` runtime helper bundle into `code`
/// and returns the entry offsets of the 7 public hooks.
///
/// Mirrors the exact state machine, DMA/CQE lifetime invariants, and fallback rules
/// of [`emit_x86_64_io_uring_bundle`].
pub(crate) fn emit_aarch64_io_uring_bundle(
    code: &mut Vec<u8>,
) -> Result<IoUringStubOffsets, AotError> {
    let mut a = A64Buf::new(code);
    let c = emit_a64_core_helpers(&mut a)?;
    let (queue_poll_in, queue_poll_out, queue_read, queue_send) = emit_a64_op_helpers(&mut a, &c)?;
    let reap_cqes = emit_a64_reap_cqes(&mut a, &c, queue_poll_in, queue_poll_out, queue_send)?;
    let (cancel_and_drain, probe_env, flush_all) =
        emit_a64_cancel_env_flush(&mut a, &c, reap_cqes)?;
    let h = A64Helpers {
        lock_inst: c.lock_inst,
        unlock_inst: c.unlock_inst,
        flush_sq: c.flush_sq,
        alloc_sqe: c.alloc_sqe,
        enqueue_ready: c.enqueue_ready,
        enqueue_rearm: c.enqueue_rearm,
        free_rd_slot: c.free_rd_slot,
        alloc_wr_slot: c.alloc_wr_slot,
        free_wr_slot: c.free_wr_slot,
        queue_poll_in,
        queue_poll_out,
        queue_read,
        queue_send,
        reap_cqes,
        cancel_and_drain,
        probe_env,
        flush_all,
    };
    let create = emit_a64_stub_create(&mut a, &h)?;
    let ctl = emit_a64_stub_ctl(&mut a, &h)?;
    let wait = emit_a64_stub_wait(&mut a, &h)?;
    let read = emit_a64_stub_read(&mut a, &h)?;
    let write = emit_a64_stub_write(&mut a, &h)?;
    let close = emit_a64_stub_close(&mut a, &h)?;
    Ok(IoUringStubOffsets {
        create,
        ctl,
        wait,
        read,
        write,
        close,
        flush_all,
    })
}

fn emit_a64_core_helpers(a: &mut A64Buf<'_>) -> Result<A64CoreHelpers, AotError> {
    // ---------------------------------------------------------------------
    // Helper 1: lock_inst (X19 = inst). Clobbers X9, X10, X11.
    // ---------------------------------------------------------------------
    a.align16();
    let lock_inst = a.pos();
    a.add_imm(X9, X19, INST_LOCK_OFF as u16);
    a.movz(X10, 1, 0);
    let lp_lock = a.pos();
    a.ldaxr_w(X11, X9);
    let busy = a.cbnz_fwd(X11);
    a.stlxr_w(X11, X10, X9);
    let got_lock = a.cbz_fwd(X11);
    let busy_pos = a.pos();
    a.patch_cond(busy, busy_pos)?;
    a.yield_ins();
    a.b_to(lp_lock)?;
    let got_pos = a.pos();
    a.patch_cond(got_lock, got_pos)?;
    a.ret();

    // ---------------------------------------------------------------------
    // Helper 2: unlock_inst (X19 = inst). Clobbers X9.
    // ---------------------------------------------------------------------
    a.align16();
    let unlock_inst = a.pos();
    a.add_imm(X9, X19, INST_LOCK_OFF as u16);
    a.stlr_w(XZR, X9);
    a.ret();

    // ---------------------------------------------------------------------
    // Helper 3: flush_sq (X19 = inst, X28 = meta; caller holds inst.lock).
    // Preserves X19..X26, X28, X29, X30.
    // ---------------------------------------------------------------------
    a.align16();
    let flush_sq = a.pos();
    a.ldr_w(X9, X19, INST_SQ_PENDING_OFF as u32);
    let fl_none = a.cbz_fwd(X9);
    a.sub_imm(SP, SP, 32);
    a.stp_x(X0, X1, SP, 0);
    a.stp_x(X2, X30, SP, 16);
    // Subtract wr_pending from global [vfd_base + 16]
    a.ldr_w(X10, X19, INST_WR_PENDING_OFF as u32);
    let no_wrp = a.cbz_fwd(X10);
    a.str_w(XZR, X19, INST_WR_PENDING_OFF as u32);
    a.ldr_x(X11, X28, SC_VFD_BASE_OFF as u32);
    a.add_imm(X11, X11, VFD_HDR_WR_PENDING_OFF as u16);
    a.sub_w(X10, XZR, X10);
    a.atomic_add_w(X11, X10)?;
    let no_wrp_pos = a.pos();
    a.patch_cond(no_wrp, no_wrp_pos)?;
    // Publish sq_tail_shadow -> *sq_tail_ptr with release semantics
    a.mov_x(X1, X9); // to_submit
    a.str_w(XZR, X19, INST_SQ_PENDING_OFF as u32);
    a.ldr_w(X10, X19, INST_SQ_TAIL_SHADOW_OFF as u32);
    a.ldr_x(X11, X19, INST_SQ_TAIL_PTR_OFF as u32);
    a.stlr_w(X10, X11);
    a.ldrsw(X0, X19, INST_RING_FD_OFF as u32);
    a.movz(X2, 0, 0);
    a.movz(X3, IORING_ENTER_GETEVENTS as u16, 0);
    a.movz(X4, 0, 0);
    a.movz(X5, 0, 0);
    let fl_retry = a.pos();
    a.movz(X8, SYS_IO_URING_ENTER as u16, 0);
    a.svc0();
    a.cmn_imm(X0, 4);
    a.b_cond_to(CC_EQ, fl_retry)?;
    a.ldp_x(X0, X1, SP, 0);
    a.ldp_x(X2, X30, SP, 16);
    a.add_imm(SP, SP, 32);
    let fl_done = a.pos();
    a.patch_cond(fl_none, fl_done)?;
    a.ret();

    // ---------------------------------------------------------------------
    // Helper 4: alloc_sqe (X19 = inst, X28 = meta) -> X0 = zeroed SQE ptr.
    // Preserves X1, X2, X19..X26, X28, X29.
    // ---------------------------------------------------------------------
    a.align16();
    let alloc_sqe = a.pos();
    a.sub_imm(SP, SP, 16);
    a.stp_x(X1, X30, SP, 0);
    a.ldr_w(X9, X19, INST_SQ_PENDING_OFF as u32);
    a.cmp_imm(X9, IORING_SQ_FLUSH_THRESH as u16);
    let sq_ok = a.b_cond_fwd(CC_LO);
    a.bl_to(flush_sq)?;
    let sq_ok_pos = a.pos();
    a.patch_cond(sq_ok, sq_ok_pos)?;
    a.ldr_w(X0, X19, INST_SQ_TAIL_SHADOW_OFF as u32);
    a.add_w_imm(X9, X0, 1);
    a.str_w(X9, X19, INST_SQ_TAIL_SHADOW_OFF as u32);
    a.ldr_w(X9, X19, INST_SQ_PENDING_OFF as u32);
    a.add_w_imm(X9, X9, 1);
    a.str_w(X9, X19, INST_SQ_PENDING_OFF as u32);
    a.ldr_w(X9, X19, INST_SQ_MASK_OFF as u32);
    a.and_x(X0, X0, X9);
    a.ldr_x(X9, X19, INST_SQES_PTR_OFF as u32);
    a.add_x_lsl(X0, X9, X0, 6);
    for off in (0..64u32).step_by(8) {
        a.str_x(XZR, X0, off);
    }
    a.ldp_x(X1, X30, SP, 0);
    a.add_imm(SP, SP, 16);
    a.ret();

    // ---------------------------------------------------------------------
    // Helper 5: enqueue_ready (X19 = inst, X0 = vfd). Preserves X0, X1, X19..X26.
    // ---------------------------------------------------------------------
    a.align16();
    let enqueue_ready = a.pos();
    a.addr_fde(X9, X19, X0);
    a.ldr_w(X10, X9, FDE_FLAGS_OFF as u32);
    a.movz(X11, FDF_IN_READY_Q as u16, 0);
    a.tst_x(X10, X11);
    let er_already = a.b_cond_fwd(CC_NE);
    a.orr_x(X10, X10, X11);
    a.str_w(X10, X9, FDE_FLAGS_OFF as u32);
    a.ldr_w(X10, X19, INST_READY_TAIL_OFF as u32);
    a.add_w_imm(X11, X10, 1);
    a.str_w(X11, X19, INST_READY_TAIL_OFF as u32);
    a.movz(X11, 1023, 0);
    a.and_x(X10, X10, X11);
    a.add_u32_off(X11, X19, INST_READY_Q_OFF as u32);
    a.add_x_lsl(X11, X11, X10, 1);
    a.strh(X0, X11, 0);
    let er_done = a.pos();
    a.patch_cond(er_already, er_done)?;
    a.ret();

    // ---------------------------------------------------------------------
    // Helper 6: enqueue_rearm (X19 = inst, X0 = vfd). Preserves X0, X1, X19..X26.
    // ---------------------------------------------------------------------
    a.align16();
    let enqueue_rearm = a.pos();
    a.addr_fde(X9, X19, X0);
    a.ldr_w(X10, X9, FDE_FLAGS_OFF as u32);
    a.movz(X11, FDF_IN_REARM_Q as u16, 0);
    a.tst_x(X10, X11);
    let ea_already = a.b_cond_fwd(CC_NE);
    a.orr_x(X10, X10, X11);
    a.str_w(X10, X9, FDE_FLAGS_OFF as u32);
    a.ldr_w(X10, X19, INST_REARM_TAIL_OFF as u32);
    a.add_w_imm(X11, X10, 1);
    a.str_w(X11, X19, INST_REARM_TAIL_OFF as u32);
    a.movz(X11, 1023, 0);
    a.and_x(X10, X10, X11);
    a.add_u32_off(X11, X19, INST_REARM_Q_OFF as u32);
    a.add_x_lsl(X11, X11, X10, 1);
    a.strh(X0, X11, 0);
    let ea_done = a.pos();
    a.patch_cond(ea_already, ea_done)?;
    a.ret();

    // ---------------------------------------------------------------------
    // Helper 7..10: alloc_rd_slot, free_rd_slot, alloc_wr_slot, free_wr_slot
    // ---------------------------------------------------------------------
    let emit_alloc_slot =
        |a: &mut A64Buf<'_>, bm0_off: u32, bm1_off: u32| -> Result<usize, AotError> {
            a.align16();
            let entry = a.pos();
            a.ldr_x(X9, X19, bm0_off);
            let try1 = a.cbz_fwd(X9);
            a.rbit_x(X10, X9);
            a.clz_x(X0, X10);
            a.movz(X11, 1, 0);
            a.lslv_x(X11, X11, X0);
            a.bic_x(X9, X9, X11);
            a.str_x(X9, X19, bm0_off);
            a.ret();
            let try1_pos = a.pos();
            a.patch_cond(try1, try1_pos)?;
            a.ldr_x(X9, X19, bm1_off);
            let full = a.cbz_fwd(X9);
            a.rbit_x(X10, X9);
            a.clz_x(X0, X10);
            a.movz(X11, 1, 0);
            a.lslv_x(X11, X11, X0);
            a.bic_x(X9, X9, X11);
            a.str_x(X9, X19, bm1_off);
            a.add_imm(X0, X0, 64);
            a.ret();
            let full_pos = a.pos();
            a.patch_cond(full, full_pos)?;
            a.movn(X0, 0, 0); // -1
            a.ret();
            Ok(entry)
        };
    let emit_free_slot =
        |a: &mut A64Buf<'_>, bm0_off: u32, bm1_off: u32| -> Result<usize, AotError> {
            a.align16();
            let entry = a.pos();
            a.cmp_imm(X0, 0);
            let skip1 = a.b_cond_fwd(CC_LT);
            a.cmp_imm(X0, 128);
            let skip2 = a.b_cond_fwd(CC_HS);
            a.cmp_imm(X0, 64);
            let hi = a.b_cond_fwd(CC_HS);
            a.movz(X11, 1, 0);
            a.lslv_x(X11, X11, X0);
            a.ldr_x(X9, X19, bm0_off);
            a.orr_x(X9, X9, X11);
            a.str_x(X9, X19, bm0_off);
            a.ret();
            let hi_pos = a.pos();
            a.patch_cond(hi, hi_pos)?;
            a.sub_imm(X10, X0, 64);
            a.movz(X11, 1, 0);
            a.lslv_x(X11, X11, X10);
            a.ldr_x(X9, X19, bm1_off);
            a.orr_x(X9, X9, X11);
            a.str_x(X9, X19, bm1_off);
            let done = a.pos();
            a.patch_cond(skip1, done)?;
            a.patch_cond(skip2, done)?;
            a.ret();
            Ok(entry)
        };

    let alloc_rd_slot =
        emit_alloc_slot(a, INST_RD_FREE_BM0_OFF as u32, INST_RD_FREE_BM1_OFF as u32)?;
    let free_rd_slot = emit_free_slot(a, INST_RD_FREE_BM0_OFF as u32, INST_RD_FREE_BM1_OFF as u32)?;
    let alloc_wr_slot =
        emit_alloc_slot(a, INST_WR_FREE_BM0_OFF as u32, INST_WR_FREE_BM1_OFF as u32)?;
    let free_wr_slot = emit_free_slot(a, INST_WR_FREE_BM0_OFF as u32, INST_WR_FREE_BM1_OFF as u32)?;

    Ok(A64CoreHelpers {
        lock_inst,
        unlock_inst,
        flush_sq,
        alloc_sqe,
        enqueue_ready,
        enqueue_rearm,
        alloc_rd_slot,
        free_rd_slot,
        alloc_wr_slot,
        free_wr_slot,
    })
}

fn emit_a64_op_helpers(
    a: &mut A64Buf<'_>,
    c: &A64CoreHelpers,
) -> Result<(usize, usize, usize, usize), AotError> {
    let alloc_sqe = c.alloc_sqe;
    let alloc_rd_slot = c.alloc_rd_slot;

    // ---------------------------------------------------------------------
    // Helper 11: queue_poll_in (X19 = inst, X0 = vfd, X1 = entry). Preserves X0, X1, X19..X26.
    // ---------------------------------------------------------------------
    a.align16();
    let queue_poll_in = a.pos();
    a.ldr_w(X9, X1, FDE_FLAGS_OFF as u32);
    a.movz(X10, (FDF_POLL_IN_INFLIGHT | FDF_CLOSING) as u16, 0);
    a.tst_x(X9, X10);
    let qpi_skip = a.b_cond_fwd(CC_NE);
    a.sub_imm(SP, SP, 32);
    a.stp_x(X0, X1, SP, 0);
    a.str_x(X30, SP, 16);
    a.bl_to(alloc_sqe)?; // X0 = sqe
    a.ldp_x(X12, X13, SP, 0); // X12 = vfd, X13 = entry
    a.movz(X9, u16::from(IORING_OP_POLL_ADD), 0);
    a.strb(X9, X0, 0);
    a.ldr_w(X9, X13, FDE_OS_FD_OFF as u32);
    a.str_w(X9, X0, 4);
    a.ldr_w(X9, X13, FDE_REG_EVENTS_OFF as u32);
    a.movz(X10, 1, 0);
    a.and_x(X9, X9, X10);
    a.movz(X10, 0x18, 0);
    a.orr_x(X9, X9, X10);
    a.str_w(X9, X0, 28);
    a.ldr_w(X9, X19, INST_GEN_COUNTER_OFF as u32);
    a.add_w_imm(X9, X9, 1);
    a.str_w(X9, X19, INST_GEN_COUNTER_OFF as u32);
    a.str_w(X9, X13, FDE_PIN_UD_GEN_OFF as u32);
    a.lsl_imm(X9, X9, 32);
    a.mov_imm64(X10, u64::from((0xFF << 24) | (UD_OP_POLL_IN << 16)));
    a.orr_x(X10, X10, X12);
    a.orr_x(X9, X9, X10);
    a.str_x(X9, X0, 32);
    a.ldr_w(X9, X13, FDE_FLAGS_OFF as u32);
    a.movz(X10, FDF_POLL_IN_INFLIGHT as u16, 0);
    a.orr_x(X9, X9, X10);
    a.str_w(X9, X13, FDE_FLAGS_OFF as u32);
    a.ldr_w(X9, X19, INST_TOTAL_INFLIGHT_OFF as u32);
    a.add_w_imm(X9, X9, 1);
    a.str_w(X9, X19, INST_TOTAL_INFLIGHT_OFF as u32);
    a.ldp_x(X0, X1, SP, 0);
    a.ldr_x(X30, SP, 16);
    a.add_imm(SP, SP, 32);
    let qpi_done = a.pos();
    a.patch_cond(qpi_skip, qpi_done)?;
    a.ret();

    // ---------------------------------------------------------------------
    // Helper 12: queue_poll_out (X19 = inst, X0 = vfd, X1 = entry).
    // Routes half-closed (FDF_PEER_RDHUP) sockets through lazy aux_epfd to avoid Linux 5.x/6.x
    // IORING_OP_POLL_ADD unconditional EPOLLRDHUP unmasking spin.
    // ---------------------------------------------------------------------
    a.align16();
    let queue_poll_out = a.pos();
    a.ldr_w(X9, X1, FDE_FLAGS_OFF as u32);
    a.movz(
        X10,
        (FDF_POLL_OUT_INFLIGHT | FDF_AUX_POLL_OUT | FDF_CLOSING) as u16,
        0,
    );
    a.tst_x(X9, X10);
    let qpo_skip = a.b_cond_fwd(CC_NE);
    a.sub_imm(SP, SP, 32);
    a.stp_x(X0, X1, SP, 0);
    a.str_x(X30, SP, 16);
    a.movz(X10, FDF_PEER_RDHUP as u16, 0);
    a.tst_x(X9, X10);
    let qpo_use_aux = a.b_cond_fwd(CC_NE);
    a.bl_to(alloc_sqe)?;
    a.ldp_x(X12, X13, SP, 0);
    a.movz(X9, u16::from(IORING_OP_POLL_ADD), 0);
    a.strb(X9, X0, 0);
    a.ldr_w(X9, X13, FDE_OS_FD_OFF as u32);
    a.str_w(X9, X0, 4);
    a.movz(X9, 0x1C, 0);
    a.str_w(X9, X0, 28);
    a.ldr_w(X9, X19, INST_GEN_COUNTER_OFF as u32);
    a.add_w_imm(X9, X9, 1);
    a.str_w(X9, X19, INST_GEN_COUNTER_OFF as u32);
    a.str_w(X9, X13, FDE_POUT_UD_GEN_OFF as u32);
    a.lsl_imm(X9, X9, 32);
    a.mov_imm64(X10, u64::from((0xFF << 24) | (UD_OP_POLL_OUT << 16)));
    a.orr_x(X10, X10, X12);
    a.orr_x(X9, X9, X10);
    a.str_x(X9, X0, 32);
    a.ldr_w(X9, X13, FDE_FLAGS_OFF as u32);
    a.movz(X10, FDF_POLL_OUT_INFLIGHT as u16, 0);
    a.orr_x(X9, X9, X10);
    a.str_w(X9, X13, FDE_FLAGS_OFF as u32);
    a.ldr_w(X9, X19, INST_TOTAL_INFLIGHT_OFF as u32);
    a.add_w_imm(X9, X9, 1);
    a.str_w(X9, X19, INST_TOTAL_INFLIGHT_OFF as u32);
    let qpo_ep_fast = a.b_fwd();

    // Aux epoll path for FDF_PEER_RDHUP sockets
    let qpo_use_aux_pos = a.pos();
    a.patch_cond(qpo_use_aux, qpo_use_aux_pos)?;
    a.ldrsw(X0, X19, INST_AUX_EPFD_OFF as u32);
    a.cmp_imm(X0, 0);
    let qpo_has_aux = a.b_cond_fwd(CC_GE);
    a.mov_imm64(X0, 0x80000); // EPOLL_CLOEXEC
    a.movz(X8, A64_SYS_EPOLL_CREATE1, 0);
    a.svc0();
    a.cmp_imm(X0, 0);
    let qpo_aux_fail1 = a.b_cond_fwd(CC_LT);
    a.str_w(X0, X19, INST_AUX_EPFD_OFF as u32);
    let qpo_has_aux_pos = a.pos();
    a.patch_cond(qpo_has_aux, qpo_has_aux_pos)?;
    // Build AArch64 epoll_event (16B: +0 u32 events, +4 u32 pad, +8 u64 data) at INST_AUX_EV_BUF_OFF
    a.ldp_x(X12, X13, SP, 0); // X12 = vfd, X13 = entry
    a.add_u32_off(X3, X19, INST_AUX_EV_BUF_OFF as u32);
    a.mov_imm64(X9, 0x4000_0004); // EPOLLONESHOT | EPOLLOUT
    a.str_w(X9, X3, 0);
    a.str_w(XZR, X3, 4);
    a.str_x(X12, X3, 8);
    a.movz(X1, 1, 0); // EPOLL_CTL_ADD
    a.ldr_w(X2, X13, FDE_OS_FD_OFF as u32);
    a.movz(X8, A64_SYS_EPOLL_CTL, 0);
    a.svc0();
    a.cmn_imm(X0, 17); // -EEXIST -> retry EPOLL_CTL_MOD
    let qpo_aux_not_eexist = a.b_cond_fwd(CC_NE);
    a.ldrsw(X0, X19, INST_AUX_EPFD_OFF as u32);
    a.movz(X1, 3, 0); // EPOLL_CTL_MOD
    a.ldr_w(X2, X13, FDE_OS_FD_OFF as u32);
    a.add_u32_off(X3, X19, INST_AUX_EV_BUF_OFF as u32);
    a.movz(X8, A64_SYS_EPOLL_CTL, 0);
    a.svc0();
    let qpo_aux_not_eexist_pos = a.pos();
    a.patch_cond(qpo_aux_not_eexist, qpo_aux_not_eexist_pos)?;
    a.cmp_imm(X0, 0);
    let qpo_aux_fail2 = a.b_cond_fwd(CC_LT);
    a.ldr_x(X13, SP, 8);
    a.ldr_w(X9, X13, FDE_FLAGS_OFF as u32);
    a.movz(X10, FDF_AUX_POLL_OUT as u16, 0);
    a.orr_x(X9, X9, X10);
    a.str_w(X9, X13, FDE_FLAGS_OFF as u32);
    a.ldr_w(X9, X19, INST_AUX_COUNT_OFF as u32);
    a.add_w_imm(X9, X9, 1);
    a.str_w(X9, X19, INST_AUX_COUNT_OFF as u32);
    a.ldr_w(X9, X19, INST_AUX_POLL_INFLIGHT_OFF as u32);
    let qpo_aux_armed = a.cbnz_fwd(X9);
    a.bl_to(alloc_sqe)?;
    a.movz(X9, u16::from(IORING_OP_POLL_ADD), 0);
    a.strb(X9, X0, 0);
    a.ldr_w(X9, X19, INST_AUX_EPFD_OFF as u32);
    a.str_w(X9, X0, 4);
    a.movz(X9, 0x19, 0);
    a.str_w(X9, X0, 28);
    a.mov_imm64(X9, u64::from(UD_OP_AUX_EPOLL << 16));
    a.str_x(X9, X0, 32);
    a.movz(X9, 1, 0);
    a.str_w(X9, X19, INST_AUX_POLL_INFLIGHT_OFF as u32);
    a.ldr_w(X9, X19, INST_TOTAL_INFLIGHT_OFF as u32);
    a.add_w_imm(X9, X9, 1);
    a.str_w(X9, X19, INST_TOTAL_INFLIGHT_OFF as u32);

    let qpo_ep = a.pos();
    a.patch_b(qpo_ep_fast, qpo_ep)?;
    a.patch_all_cond(&[qpo_aux_fail1, qpo_aux_fail2, qpo_aux_armed], qpo_ep)?;
    a.ldp_x(X0, X1, SP, 0);
    a.ldr_x(X30, SP, 16);
    a.add_imm(SP, SP, 32);
    let qpo_done = a.pos();
    a.patch_cond(qpo_skip, qpo_done)?;
    a.ret();

    // ---------------------------------------------------------------------
    // Helper 13: queue_read (X19 = inst, X0 = vfd, X1 = entry).
    // ---------------------------------------------------------------------
    a.align16();
    let queue_read = a.pos();
    a.ldr_w(X9, X1, FDE_FLAGS_OFF as u32);
    a.movz(X10, (FDF_RD_INFLIGHT | FDF_CLOSING | FDF_RD_EOF) as u16, 0);
    a.tst_x(X9, X10);
    let qr_skip = a.b_cond_fwd(CC_NE);
    a.sub_imm(SP, SP, 32);
    a.stp_x(X0, X1, SP, 0);
    a.str_x(X30, SP, 16);
    a.ldrsh_x(X14, X1, FDE_RD_SLOT_OFF as u32);
    a.cmp_imm(X14, 0);
    let qr_has = a.b_cond_fwd(CC_GE);
    a.bl_to(alloc_rd_slot)?;
    a.cmp_imm(X0, 0);
    let qr_no_slot = a.b_cond_fwd(CC_LT);
    a.ldr_x(X13, SP, 8);
    a.strh(X0, X13, FDE_RD_SLOT_OFF as u32);
    a.mov_x(X14, X0);
    let qr_has_pos = a.pos();
    a.patch_cond(qr_has, qr_has_pos)?;
    a.str_x(X14, SP, 24);
    a.bl_to(alloc_sqe)?; // X0 = sqe
    a.ldp_x(X12, X13, SP, 0);
    a.ldr_x(X14, SP, 24);
    a.ldr_w(X9, X19, INST_HAS_FIXED_BUFS_OFF as u32);
    let qr_recv = a.cbz_fwd(X9);
    a.movz(X9, u16::from(IORING_OP_READ_FIXED), 0);
    let qr_op_ok = a.b_fwd();
    let qr_recv_pos = a.pos();
    a.patch_cond(qr_recv, qr_recv_pos)?;
    a.movz(X9, u16::from(IORING_OP_RECV), 0);
    let qr_op_ok_pos = a.pos();
    a.patch_b(qr_op_ok, qr_op_ok_pos)?;
    a.strb(X9, X0, 0);
    a.ldr_w(X9, X13, FDE_OS_FD_OFF as u32);
    a.str_w(X9, X0, 4);
    a.add_u32_off(X9, X19, INST_RD_POOL_OFF as u32);
    a.add_x_lsl(X9, X9, X14, IORING_SLOT_SHIFT);
    a.str_x(X9, X0, 16);
    a.movz(X9, IORING_SLOT_BYTES as u16, 0);
    a.str_w(X9, X0, 24);
    a.ldr_w(X9, X19, INST_GEN_COUNTER_OFF as u32);
    a.add_w_imm(X9, X9, 1);
    a.str_w(X9, X19, INST_GEN_COUNTER_OFF as u32);
    a.str_w(X9, X13, FDE_RD_UD_GEN_OFF as u32);
    a.lsl_imm(X9, X9, 32);
    a.lsl_imm(X10, X14, 24);
    a.orr_x(X9, X9, X10);
    a.mov_imm64(X10, u64::from(UD_OP_READ << 16));
    a.orr_x(X10, X10, X12);
    a.orr_x(X9, X9, X10);
    a.str_x(X9, X0, 32);
    a.ldr_w(X9, X13, FDE_FLAGS_OFF as u32);
    a.movz(X10, FDF_RD_INFLIGHT as u16, 0);
    a.orr_x(X9, X9, X10);
    a.str_w(X9, X13, FDE_FLAGS_OFF as u32);
    a.ldr_w(X9, X19, INST_TOTAL_INFLIGHT_OFF as u32);
    a.add_w_imm(X9, X9, 1);
    a.str_w(X9, X19, INST_TOTAL_INFLIGHT_OFF as u32);
    let qr_ep = a.b_fwd();
    let qr_no_slot_pos = a.pos();
    a.patch_cond(qr_no_slot, qr_no_slot_pos)?;
    a.ldp_x(X0, X1, SP, 0);
    a.bl_to(queue_poll_in)?;
    let qr_ep_pos = a.pos();
    a.patch_b(qr_ep, qr_ep_pos)?;
    a.ldp_x(X0, X1, SP, 0);
    a.ldr_x(X30, SP, 16);
    a.add_imm(SP, SP, 32);
    let qr_done = a.pos();
    a.patch_cond(qr_skip, qr_done)?;
    a.ret();

    // ---------------------------------------------------------------------
    // Helper 14: queue_send (X19 = inst, X0 = vfd, X1 = entry).
    // ---------------------------------------------------------------------
    a.align16();
    let queue_send = a.pos();
    a.sub_imm(SP, SP, 32);
    a.stp_x(X0, X1, SP, 0);
    a.str_x(X30, SP, 16);
    a.bl_to(alloc_sqe)?;
    a.ldp_x(X12, X13, SP, 0);
    a.movz(X9, u16::from(IORING_OP_SEND), 0);
    a.strb(X9, X0, 0);
    a.ldr_w(X9, X13, FDE_OS_FD_OFF as u32);
    a.str_w(X9, X0, 4);
    a.ldrsh_x(X14, X13, FDE_WR_SLOT_OFF as u32);
    a.add_u32_off(X9, X19, INST_WR_POOL_OFF as u32);
    a.add_x_lsl(X9, X9, X14, IORING_SLOT_SHIFT);
    a.ldrh(X10, X13, FDE_WR_OFF_OFF as u32);
    a.add_x(X9, X9, X10);
    a.str_x(X9, X0, 16);
    a.ldrh(X9, X13, FDE_WR_LEN_OFF as u32);
    a.str_w(X9, X0, 24);
    a.movz(X9, MSG_NOSIGNAL_DONTWAIT as u16, 0);
    a.str_w(X9, X0, 28);
    a.ldr_w(X9, X19, INST_GEN_COUNTER_OFF as u32);
    a.add_w_imm(X9, X9, 1);
    a.str_w(X9, X19, INST_GEN_COUNTER_OFF as u32);
    a.str_w(X9, X13, FDE_WR_UD_GEN_OFF as u32);
    a.lsl_imm(X9, X9, 32);
    a.lsl_imm(X10, X14, 24);
    a.orr_x(X9, X9, X10);
    a.mov_imm64(X10, u64::from(UD_OP_WRITE << 16));
    a.orr_x(X10, X10, X12);
    a.orr_x(X9, X9, X10);
    a.str_x(X9, X0, 32);
    a.ldr_w(X9, X13, FDE_FLAGS_OFF as u32);
    a.movz(X10, FDF_WR_INFLIGHT as u16, 0);
    a.orr_x(X9, X9, X10);
    a.str_w(X9, X13, FDE_FLAGS_OFF as u32);
    a.ldr_w(X9, X19, INST_TOTAL_INFLIGHT_OFF as u32);
    a.add_w_imm(X9, X9, 1);
    a.str_w(X9, X19, INST_TOTAL_INFLIGHT_OFF as u32);
    a.ldr_w(X9, X19, INST_WR_PENDING_OFF as u32);
    a.add_w_imm(X9, X9, 1);
    a.str_w(X9, X19, INST_WR_PENDING_OFF as u32);
    a.ldr_x(X11, X28, SC_VFD_BASE_OFF as u32);
    a.add_imm(X11, X11, VFD_HDR_WR_PENDING_OFF as u16);
    a.movz(X10, 1, 0);
    a.atomic_add_w(X11, X10)?;
    a.ldp_x(X0, X1, SP, 0);
    a.ldr_x(X30, SP, 16);
    a.add_imm(SP, SP, 32);
    a.ret();

    Ok((queue_poll_in, queue_poll_out, queue_read, queue_send))
}

fn emit_a64_reap_cqes(
    a: &mut A64Buf<'_>,
    c: &A64CoreHelpers,
    queue_poll_in: usize,
    queue_poll_out: usize,
    queue_send: usize,
) -> Result<usize, AotError> {
    let enqueue_ready = c.enqueue_ready;
    let enqueue_rearm = c.enqueue_rearm;
    let free_wr_slot = c.free_wr_slot;

    // ---------------------------------------------------------------------
    // Helper 15: reap_cqes (X19 = inst, X28 = meta). Preserves X19..X26.
    // ---------------------------------------------------------------------
    a.align16();
    let reap_cqes = a.pos();
    a.sub_imm(SP, SP, 64);
    a.stp_x(X20, X21, SP, 0);
    a.stp_x(X22, X23, SP, 16);
    a.stp_x(X24, X25, SP, 32);
    a.str_x(X30, SP, 48);
    let reap_lp = a.pos();
    a.ldr_x(X9, X19, INST_CQ_HEAD_PTR_OFF as u32);
    a.ldr_w(X10, X9, 0); // head
    a.ldr_x(X11, X19, INST_CQ_TAIL_PTR_OFF as u32);
    a.ldar_w(X11, X11); // tail (load-acquire!)
    a.cmp_w(X10, X11);
    let reap_done = a.b_cond_fwd(CC_EQ);
    a.ldr_w(X12, X19, INST_CQ_MASK_OFF as u32);
    a.and_x(X12, X10, X12);
    a.ldr_x(X13, X19, INST_CQES_PTR_OFF as u32);
    a.add_x_lsl(X13, X13, X12, 4);
    a.ldr_x(X20, X13, 0); // X20 = user_data
    a.ldrsw(X21, X13, 8); // X21 = res
    a.add_w_imm(X10, X10, 1);
    a.stlr_w(X10, X9); // release-store cq_head

    a.lsr_imm(X9, X20, 16);
    a.movz(X10, 0xFF, 0);
    a.and_x(X9, X9, X10);
    a.cmp_imm(X9, UD_OP_CANCEL as u16);
    a.b_cond_to(CC_EQ, reap_lp)?;

    a.ldr_w(X10, X19, INST_TOTAL_INFLIGHT_OFF as u32);
    let ti_z = a.cbz_fwd(X10);
    a.sub_w_imm(X10, X10, 1);
    a.str_w(X10, X19, INST_TOTAL_INFLIGHT_OFF as u32);
    let ti_z_pos = a.pos();
    a.patch_cond(ti_z, ti_z_pos)?;

    a.movz(X10, 0xFFFF, 0);
    a.and_x(X22, X20, X10); // X22 = vfd
    a.cmp_imm(X22, 1024);
    a.b_cond_to(CC_HS, reap_lp)?;
    a.addr_fde(X23, X19, X22); // X23 = entry
    a.lsr_imm(X24, X20, 32); // X24 = ud_gen

    a.cmp_imm(X9, UD_OP_READ as u16);
    let is_rd = a.b_cond_fwd(CC_EQ);
    a.cmp_imm(X9, UD_OP_WRITE as u16);
    let is_wr = a.b_cond_fwd(CC_EQ);
    a.cmp_imm(X9, UD_OP_POLL_IN as u16);
    let is_pin = a.b_cond_fwd(CC_EQ);
    a.cmp_imm(X9, UD_OP_POLL_OUT as u16);
    let is_pout = a.b_cond_fwd(CC_EQ);
    a.cmp_imm(X9, UD_OP_AUX_EPOLL as u16);
    let is_aux = a.b_cond_fwd(CC_EQ);
    a.b_to(reap_lp)?;

    // READ CQE
    let is_rd_pos = a.pos();
    a.patch_cond(is_rd, is_rd_pos)?;
    a.ldr_w(X9, X23, FDE_FLAGS_OFF as u32);
    a.movz(X10, FDF_RD_INFLIGHT as u16, 0);
    a.tst_x(X9, X10);
    a.b_cond_to(CC_EQ, reap_lp)?;
    a.ldr_w(X11, X23, FDE_RD_UD_GEN_OFF as u32);
    a.cmp_w(X11, X24);
    a.b_cond_to(CC_NE, reap_lp)?;
    a.bic_x(X9, X9, X10);
    a.str_w(X9, X23, FDE_FLAGS_OFF as u32);
    a.movz(X10, FDF_CLOSING as u16, 0);
    a.tst_x(X9, X10);
    a.b_cond_to(CC_NE, reap_lp)?;
    a.cmn_imm(X21, 125); // -ECANCELED
    a.b_cond_to(CC_EQ, reap_lp)?;
    a.cmp_imm(X21, 0);
    let rd_le0 = a.b_cond_fwd(CC_LE);
    a.str_w(XZR, X23, FDE_RD_OFF_OFF as u32);
    a.strh(X21, X23, FDE_RD_LEN_OFF as u32);
    a.ldr_w(X9, X23, FDE_READY_EVENTS_OFF as u32);
    a.movz(X10, 1, 0);
    a.orr_x(X9, X9, X10);
    a.str_w(X9, X23, FDE_READY_EVENTS_OFF as u32);
    a.ldr_w(X9, X23, FDE_REG_EVENTS_OFF as u32);
    a.mov_imm64(X10, u64::from(FDE_REG_REGISTERED | 1));
    a.and_x(X9, X9, X10);
    a.cmp_x(X9, X10);
    a.b_cond_to(CC_NE, reap_lp)?;
    a.mov_x(X0, X22);
    a.bl_to(enqueue_ready)?;
    a.b_to(reap_lp)?;
    let rd_le0_pos = a.pos();
    a.patch_cond(rd_le0, rd_le0_pos)?;
    let rd_neg = a.b_cond_fwd(CC_LT);
    a.ldr_w(X9, X23, FDE_FLAGS_OFF as u32);
    a.movz(X10, FDF_RD_EOF as u16, 0);
    a.orr_x(X9, X9, X10);
    a.str_w(X9, X23, FDE_FLAGS_OFF as u32);
    a.ldr_w(X9, X23, FDE_READY_EVENTS_OFF as u32);
    a.movz(X10, 1, 0);
    a.orr_x(X9, X9, X10);
    a.str_w(X9, X23, FDE_READY_EVENTS_OFF as u32);
    a.ldr_w(X9, X23, FDE_REG_EVENTS_OFF as u32);
    a.mov_imm64(X10, u64::from(FDE_REG_REGISTERED | 1));
    a.and_x(X9, X9, X10);
    a.cmp_x(X9, X10);
    a.b_cond_to(CC_NE, reap_lp)?;
    a.mov_x(X0, X22);
    a.bl_to(enqueue_ready)?;
    a.b_to(reap_lp)?;
    let rd_neg_pos = a.pos();
    a.patch_cond(rd_neg, rd_neg_pos)?;
    a.cmn_imm(X21, 11);
    let rd_real_err = a.b_cond_fwd(CC_NE);
    a.ldr_w(X9, X23, FDE_REG_EVENTS_OFF as u32);
    a.mov_imm64(X10, u64::from(FDE_REG_REGISTERED | 1));
    a.and_x(X9, X9, X10);
    a.cmp_x(X9, X10);
    a.b_cond_to(CC_NE, reap_lp)?;
    a.mov_x(X0, X22);
    a.mov_x(X1, X23);
    a.bl_to(queue_poll_in)?;
    a.b_to(reap_lp)?;
    let rd_real_err_pos = a.pos();
    a.patch_cond(rd_real_err, rd_real_err_pos)?;
    a.str_w(X21, X23, FDE_RD_ERR_OFF as u32);
    a.ldr_w(X9, X23, FDE_READY_EVENTS_OFF as u32);
    a.movz(X10, 0x19, 0);
    a.orr_x(X9, X9, X10);
    a.str_w(X9, X23, FDE_READY_EVENTS_OFF as u32);
    a.ldr_w(X9, X23, FDE_REG_EVENTS_OFF as u32);
    a.mov_imm64(X10, u64::from(FDE_REG_REGISTERED));
    a.tst_x(X9, X10);
    a.b_cond_to(CC_EQ, reap_lp)?;
    a.mov_x(X0, X22);
    a.bl_to(enqueue_ready)?;
    a.b_to(reap_lp)?;

    // WRITE CQE
    let is_wr_pos = a.pos();
    a.patch_cond(is_wr, is_wr_pos)?;
    a.ldr_w(X9, X23, FDE_FLAGS_OFF as u32);
    a.movz(X10, FDF_WR_INFLIGHT as u16, 0);
    a.tst_x(X9, X10);
    a.b_cond_to(CC_EQ, reap_lp)?;
    a.ldr_w(X11, X23, FDE_WR_UD_GEN_OFF as u32);
    a.cmp_w(X11, X24);
    a.b_cond_to(CC_NE, reap_lp)?;
    a.bic_x(X9, X9, X10);
    a.str_w(X9, X23, FDE_FLAGS_OFF as u32);
    a.movz(X10, FDF_CLOSING as u16, 0);
    a.tst_x(X9, X10);
    let wr_not_cl = a.b_cond_fwd(CC_EQ);
    a.str_w(XZR, X23, FDE_WR_OFF_OFF as u32);
    a.b_to(reap_lp)?;
    let wr_not_cl_pos = a.pos();
    a.patch_cond(wr_not_cl, wr_not_cl_pos)?;
    a.cmp_imm(X21, 0);
    let wr_le0 = a.b_cond_fwd(CC_LE);
    a.ldrh(X10, X23, FDE_WR_LEN_OFF as u32);
    a.cmp_x(X21, X10);
    let wr_short = a.b_cond_fwd(CC_LO);
    a.str_w(XZR, X23, FDE_WR_OFF_OFF as u32);
    a.ldrsh_x(X0, X23, FDE_WR_SLOT_OFF as u32);
    a.movz(X9, 0xFFFF, 0);
    a.strh(X9, X23, FDE_WR_SLOT_OFF as u32);
    a.bl_to(free_wr_slot)?;
    a.ldr_w(X9, X23, FDE_REG_EVENTS_OFF as u32);
    a.mov_imm64(X10, u64::from(FDE_REG_REGISTERED | 4));
    a.and_x(X9, X9, X10);
    a.cmp_x(X9, X10);
    a.b_cond_to(CC_NE, reap_lp)?;
    a.ldr_w(X9, X23, FDE_FLAGS_OFF as u32);
    a.movz(X10, FDF_NEED_REARM_POLL_OUT as u16, 0);
    a.orr_x(X9, X9, X10);
    a.str_w(X9, X23, FDE_FLAGS_OFF as u32);
    a.mov_x(X0, X22);
    a.bl_to(enqueue_rearm)?;
    a.b_to(reap_lp)?;
    let wr_short_pos = a.pos();
    a.patch_cond(wr_short, wr_short_pos)?;
    a.ldrh(X9, X23, FDE_WR_OFF_OFF as u32);
    a.add_x(X9, X9, X21);
    a.strh(X9, X23, FDE_WR_OFF_OFF as u32);
    a.sub_x(X10, X10, X21);
    a.strh(X10, X23, FDE_WR_LEN_OFF as u32);
    let wr_wait_po = a.pos();
    a.ldr_w(X9, X23, FDE_FLAGS_OFF as u32);
    a.movz(X10, FDF_WR_WAITING_POLLOUT as u16, 0);
    a.orr_x(X9, X9, X10);
    a.str_w(X9, X23, FDE_FLAGS_OFF as u32);
    a.mov_x(X0, X22);
    a.mov_x(X1, X23);
    a.bl_to(queue_poll_out)?;
    a.b_to(reap_lp)?;
    let wr_le0_pos = a.pos();
    a.patch_cond(wr_le0, wr_le0_pos)?;
    a.cmn_imm(X21, 11);
    a.b_cond_to(CC_EQ, wr_wait_po)?;
    a.cmn_imm(X21, 4);
    a.b_cond_to(CC_EQ, wr_wait_po)?;
    a.str_w(XZR, X23, FDE_WR_OFF_OFF as u32);
    a.ldrsh_x(X0, X23, FDE_WR_SLOT_OFF as u32);
    a.movz(X9, 0xFFFF, 0);
    a.strh(X9, X23, FDE_WR_SLOT_OFF as u32);
    a.bl_to(free_wr_slot)?;
    a.str_w(X21, X23, FDE_WR_ERR_OFF as u32);
    a.ldr_w(X9, X23, FDE_READY_EVENTS_OFF as u32);
    a.movz(X10, 0x18, 0);
    a.orr_x(X9, X9, X10);
    a.str_w(X9, X23, FDE_READY_EVENTS_OFF as u32);
    a.ldr_w(X9, X23, FDE_REG_EVENTS_OFF as u32);
    a.mov_imm64(X10, u64::from(FDE_REG_REGISTERED));
    a.tst_x(X9, X10);
    a.b_cond_to(CC_EQ, reap_lp)?;
    a.mov_x(X0, X22);
    a.bl_to(enqueue_ready)?;
    a.b_to(reap_lp)?;

    // POLL_IN CQE
    let is_pin_pos = a.pos();
    a.patch_cond(is_pin, is_pin_pos)?;
    a.ldr_w(X9, X23, FDE_FLAGS_OFF as u32);
    a.movz(X10, FDF_POLL_IN_INFLIGHT as u16, 0);
    a.tst_x(X9, X10);
    a.b_cond_to(CC_EQ, reap_lp)?;
    a.ldr_w(X11, X23, FDE_PIN_UD_GEN_OFF as u32);
    a.cmp_w(X11, X24);
    a.b_cond_to(CC_NE, reap_lp)?;
    a.bic_x(X9, X9, X10);
    a.str_w(X9, X23, FDE_FLAGS_OFF as u32);
    a.movz(X10, FDF_CLOSING as u16, 0);
    a.tst_x(X9, X10);
    a.b_cond_to(CC_NE, reap_lp)?;
    a.cmn_imm(X21, 125); // -ECANCELED
    a.b_cond_to(CC_EQ, reap_lp)?;
    a.cmn_imm(X21, 4); // -EINTR
    let pin_ra_eintr = a.b_cond_fwd(CC_EQ);
    a.cmn_imm(X21, 11); // -EAGAIN
    let pin_ra_eagain = a.b_cond_fwd(CC_EQ);
    a.cmp_imm(X21, 0);
    a.b_cond_to(CC_LE, reap_lp)?; // fatal errno: never spin
    a.movz(X10, 0x1D, 0);
    a.and_x(X21, X21, X10);
    let pin_ra2 = a.cbz_fwd(X21);
    a.ldr_w(X9, X23, FDE_READY_EVENTS_OFF as u32);
    a.orr_x(X9, X9, X21);
    a.str_w(X9, X23, FDE_READY_EVENTS_OFF as u32);
    a.ldr_w(X11, X23, FDE_REG_EVENTS_OFF as u32);
    a.mov_imm64(X12, u64::from(FDE_REG_REGISTERED));
    a.tst_x(X11, X12);
    a.b_cond_to(CC_EQ, reap_lp)?;
    a.and_x(X11, X11, X10);
    a.movz(X12, 0x18, 0);
    a.orr_x(X11, X11, X12);
    a.tst_x(X9, X11);
    a.b_cond_to(CC_EQ, reap_lp)?;
    a.mov_x(X0, X22);
    a.bl_to(enqueue_ready)?;
    a.b_to(reap_lp)?;
    // Spurious/non-0x1D POLL_IN completion: re-arm if still watching EPOLLIN or events==0.
    let pin_ra_pos = a.pos();
    a.patch_all_cond(&[pin_ra_eintr, pin_ra_eagain, pin_ra2], pin_ra_pos)?;
    a.ldr_w(X11, X23, FDE_REG_EVENTS_OFF as u32);
    a.mov_imm64(X12, u64::from(FDE_REG_REGISTERED));
    a.tst_x(X11, X12);
    a.b_cond_to(CC_EQ, reap_lp)?;
    a.movz(X12, 1, 0);
    a.tst_x(X11, X12);
    let pin_do_ra = a.b_cond_fwd(CC_NE);
    a.movz(X12, 5, 0);
    a.tst_x(X11, X12);
    a.b_cond_to(CC_NE, reap_lp)?;
    let pin_do_ra_pos = a.pos();
    a.patch_cond(pin_do_ra, pin_do_ra_pos)?;
    a.ldr_w(X9, X23, FDE_FLAGS_OFF as u32);
    a.movz(X10, FDF_NEED_REARM_POLL_IN as u16, 0);
    a.orr_x(X9, X9, X10);
    a.str_w(X9, X23, FDE_FLAGS_OFF as u32);
    a.mov_x(X0, X22);
    a.bl_to(enqueue_rearm)?;
    a.b_to(reap_lp)?;

    // POLL_OUT CQE
    let is_pout_pos = a.pos();
    a.patch_cond(is_pout, is_pout_pos)?;
    a.ldr_w(X9, X23, FDE_FLAGS_OFF as u32);
    a.movz(X10, FDF_POLL_OUT_INFLIGHT as u16, 0);
    a.tst_x(X9, X10);
    a.b_cond_to(CC_EQ, reap_lp)?;
    a.ldr_w(X11, X23, FDE_POUT_UD_GEN_OFF as u32);
    a.cmp_w(X11, X24);
    a.b_cond_to(CC_NE, reap_lp)?;
    a.bic_x(X9, X9, X10);
    a.str_w(X9, X23, FDE_FLAGS_OFF as u32);
    a.movz(X10, FDF_CLOSING as u16, 0);
    a.tst_x(X9, X10);
    a.b_cond_to(CC_NE, reap_lp)?;
    a.cmn_imm(X21, 125); // -ECANCELED
    a.b_cond_to(CC_EQ, reap_lp)?;
    a.cmn_imm(X21, 4); // -EINTR
    let po_ra_eintr = a.b_cond_fwd(CC_EQ);
    a.cmn_imm(X21, 11); // -EAGAIN
    let po_ra_eagain = a.b_cond_fwd(CC_EQ);
    a.cmp_imm(X21, 0);
    a.b_cond_to(CC_LE, reap_lp)?; // fatal errno: never spin
                                  // Linux 5.x/6.x io_uring POLL_ADD unconditionally unmasks EPOLLRDHUP (0x2000).
                                  // Route half-closed sockets returning EPOLLRDHUP without POLLOUT|POLLERR|POLLHUP to aux_epfd.
    a.movz(X10, 0x1C, 0);
    a.tst_x(X21, X10);
    let po_has_out_err = a.b_cond_fwd(CC_NE);
    a.movz(X10, 0x2000, 0);
    a.tst_x(X21, X10);
    a.b_cond_to(CC_EQ, reap_lp)?;
    a.movz(X10, FDF_PEER_RDHUP as u16, 0);
    a.orr_x(X9, X9, X10);
    a.str_w(X9, X23, FDE_FLAGS_OFF as u32);
    let po_ra_rdhup = a.b_fwd();
    let po_has_out_err_pos = a.pos();
    a.patch_cond(po_has_out_err, po_has_out_err_pos)?;
    a.movz(X10, FDF_WR_WAITING_POLLOUT as u16, 0);
    a.tst_x(X9, X10);
    let po_user = a.b_cond_fwd(CC_EQ);
    a.ldrh(X11, X23, FDE_WR_LEN_OFF as u32);
    let po_user2 = a.cbz_fwd(X11);
    a.movz(X12, 4, 0);
    a.tst_x(X21, X12);
    let po_resub = a.b_cond_fwd(CC_NE);
    a.bic_x(X9, X9, X10);
    a.str_w(X9, X23, FDE_FLAGS_OFF as u32);
    a.str_w(XZR, X23, FDE_WR_OFF_OFF as u32);
    a.ldrsh_x(X0, X23, FDE_WR_SLOT_OFF as u32);
    a.movz(X9, 0xFFFF, 0);
    a.strh(X9, X23, FDE_WR_SLOT_OFF as u32);
    a.bl_to(free_wr_slot)?;
    a.mov_imm64(X9, (-32_i64).cast_unsigned());
    a.str_w(X9, X23, FDE_WR_ERR_OFF as u32);
    a.movz(X10, 0x18, 0);
    a.and_x(X21, X21, X10);
    a.ldr_w(X9, X23, FDE_READY_EVENTS_OFF as u32);
    a.orr_x(X9, X9, X21);
    a.str_w(X9, X23, FDE_READY_EVENTS_OFF as u32);
    a.ldr_w(X9, X23, FDE_REG_EVENTS_OFF as u32);
    a.mov_imm64(X10, u64::from(FDE_REG_REGISTERED));
    a.tst_x(X9, X10);
    a.b_cond_to(CC_EQ, reap_lp)?;
    a.mov_x(X0, X22);
    a.bl_to(enqueue_ready)?;
    a.b_to(reap_lp)?;
    let po_resub_pos = a.pos();
    a.patch_cond(po_resub, po_resub_pos)?;
    a.bic_x(X9, X9, X10);
    a.str_w(X9, X23, FDE_FLAGS_OFF as u32);
    a.mov_x(X0, X22);
    a.mov_x(X1, X23);
    a.bl_to(queue_send)?;
    a.b_to(reap_lp)?;
    let po_user_pos = a.pos();
    a.patch_cond(po_user, po_user_pos)?;
    a.patch_cond(po_user2, po_user_pos)?;
    a.movz(X10, 0x1C, 0);
    a.and_x(X21, X21, X10);
    a.ldr_w(X11, X23, FDE_REG_EVENTS_OFF as u32);
    a.movz(X12, 4, 0);
    a.tst_x(X11, X12);
    let po_keep_out = a.b_cond_fwd(CC_NE);
    a.movz(X12, 0x18, 0);
    a.and_x(X21, X21, X12);
    let po_keep_out_pos = a.pos();
    a.patch_cond(po_keep_out, po_keep_out_pos)?;
    a.cbz_to(X21, reap_lp)?;
    a.ldr_w(X9, X23, FDE_READY_EVENTS_OFF as u32);
    a.orr_x(X9, X9, X21);
    a.str_w(X9, X23, FDE_READY_EVENTS_OFF as u32);
    a.mov_imm64(X12, u64::from(FDE_REG_REGISTERED));
    a.tst_x(X11, X12);
    a.b_cond_to(CC_EQ, reap_lp)?;
    a.movz(X10, 0x1D, 0);
    a.and_x(X11, X11, X10);
    a.movz(X12, 0x18, 0);
    a.orr_x(X11, X11, X12);
    a.tst_x(X9, X11);
    a.b_cond_to(CC_EQ, reap_lp)?;
    a.mov_x(X0, X22);
    a.bl_to(enqueue_ready)?;
    a.b_to(reap_lp)?;
    // Transient -EINTR/-EAGAIN or EPOLLRDHUP (now FDF_PEER_RDHUP): re-arm via queue_poll_out / rearm_q.
    let po_ra_pos = a.pos();
    a.patch_all_cond(&[po_ra_eintr, po_ra_eagain], po_ra_pos)?;
    a.patch_b(po_ra_rdhup, po_ra_pos)?;
    a.ldr_w(X9, X23, FDE_FLAGS_OFF as u32);
    a.movz(X10, FDF_WR_WAITING_POLLOUT as u16, 0);
    a.tst_x(X9, X10);
    let po_ra_u1 = a.b_cond_fwd(CC_EQ);
    a.ldrh(X11, X23, FDE_WR_LEN_OFF as u32);
    let po_ra_u2 = a.cbz_fwd(X11);
    a.mov_x(X0, X22);
    a.mov_x(X1, X23);
    a.bl_to(queue_poll_out)?;
    a.b_to(reap_lp)?;
    let po_ra_u_pos = a.pos();
    a.patch_all_cond(&[po_ra_u1, po_ra_u2], po_ra_u_pos)?;
    a.ldr_w(X11, X23, FDE_REG_EVENTS_OFF as u32);
    a.mov_imm64(X12, u64::from(FDE_REG_REGISTERED | 4));
    a.and_x(X11, X11, X12);
    a.cmp_x(X11, X12);
    a.b_cond_to(CC_NE, reap_lp)?;
    a.ldrh(X10, X23, FDE_WR_LEN_OFF as u32);
    a.cbnz_to(X10, reap_lp)?;
    a.movz(X10, FDF_WR_INFLIGHT as u16, 0);
    a.tst_x(X9, X10);
    a.b_cond_to(CC_NE, reap_lp)?;
    a.movz(X10, FDF_NEED_REARM_POLL_OUT as u16, 0);
    a.orr_x(X9, X9, X10);
    a.str_w(X9, X23, FDE_FLAGS_OFF as u32);
    a.mov_x(X0, X22);
    a.bl_to(enqueue_rearm)?;
    a.b_to(reap_lp)?;

    // AUX EPOLL CQE
    let is_aux_pos = a.pos();
    a.patch_cond(is_aux, is_aux_pos)?;
    emit_a64_reap_aux_epoll(a, c, queue_send, reap_lp)?;

    let reap_done_pos = a.pos();
    a.patch_cond(reap_done, reap_done_pos)?;
    a.ldp_x(X20, X21, SP, 0);
    a.ldp_x(X22, X23, SP, 16);
    a.ldp_x(X24, X25, SP, 32);
    a.ldr_x(X30, SP, 48);
    a.add_imm(SP, SP, 64);
    a.ret();

    Ok(reap_cqes)
}

fn emit_a64_reap_aux_epoll(
    a: &mut A64Buf<'_>,
    c: &A64CoreHelpers,
    queue_send: usize,
    reap_lp: usize,
) -> Result<(), AotError> {
    let alloc_sqe = c.alloc_sqe;
    let enqueue_ready = c.enqueue_ready;
    let free_wr_slot = c.free_wr_slot;

    a.str_w(XZR, X19, INST_AUX_POLL_INFLIGHT_OFF as u32);
    a.cmn_imm(X21, 125); // -ECANCELED
    a.b_cond_to(CC_EQ, reap_lp)?;
    a.ldrsw(X0, X19, INST_AUX_EPFD_OFF as u32);
    a.cmp_imm(X0, 0);
    a.b_cond_to(CC_LT, reap_lp)?;

    let aux_drain_lp = a.pos();
    a.ldrsw(X0, X19, INST_AUX_EPFD_OFF as u32);
    a.add_u32_off(X1, X19, INST_AUX_EV_BUF_OFF as u32);
    a.movz(X2, 16, 0);
    a.movz(X3, 0, 0); // timeout = 0
    a.movz(X4, 0, 0); // sigmask = NULL
    a.movz(X5, 8, 0); // sigsetsize = 8
    a.movz(X8, A64_SYS_EPOLL_PWAIT, 0);
    a.svc0();
    a.cmp_imm(X0, 0);
    let aux_drain_done = a.b_cond_fwd(CC_LE);
    a.mov_x(X20, X0); // X20 = n (1..=16)
    a.movz(X21, 0, 0); // X21 = idx
    a.add_u32_off(X24, X19, INST_AUX_EV_BUF_OFF as u32); // X24 = ev_ptr

    let aux_ev_lp = a.pos();
    a.cmp_x(X21, X20);
    let aux_batch_done = a.b_cond_fwd(CC_HS);
    a.ldr_w(X25, X24, 0); // X25 = ev.events
    a.ldr_x(X22, X24, 8); // X22 = vfd (AArch64 epoll_event data at +8)
    a.add_imm(X24, X24, 16); // sizeof(epoll_event) == 16
    a.add_imm(X21, X21, 1);
    a.cmp_imm(X22, 1024);
    a.b_cond_to(CC_HS, aux_ev_lp)?;
    a.addr_fde(X23, X19, X22);
    a.ldr_w(X9, X23, FDE_FLAGS_OFF as u32);
    a.movz(X10, FDF_AUX_POLL_OUT as u16, 0);
    a.tst_x(X9, X10);
    a.b_cond_to(CC_EQ, aux_ev_lp)?;
    a.bic_x(X9, X9, X10);
    a.str_w(X9, X23, FDE_FLAGS_OFF as u32);
    a.ldr_w(X10, X19, INST_AUX_COUNT_OFF as u32);
    let aux_cz = a.cbz_fwd(X10);
    a.sub_w_imm(X10, X10, 1);
    a.str_w(X10, X19, INST_AUX_COUNT_OFF as u32);
    let aux_cz_pos = a.pos();
    a.patch_cond(aux_cz, aux_cz_pos)?;
    // Remove fired oneshot fd from aux_epfd
    a.ldrsw(X0, X19, INST_AUX_EPFD_OFF as u32);
    a.movz(X1, 2, 0); // EPOLL_CTL_DEL
    a.ldr_w(X2, X23, FDE_OS_FD_OFF as u32);
    a.movz(X3, 0, 0);
    a.movz(X8, A64_SYS_EPOLL_CTL, 0);
    a.svc0();
    a.ldr_w(X9, X23, FDE_FLAGS_OFF as u32);
    a.movz(X10, FDF_CLOSING as u16, 0);
    a.tst_x(X9, X10);
    a.b_cond_to(CC_NE, aux_ev_lp)?;
    a.movz(X10, 0x1C, 0);
    a.and_x(X25, X25, X10);
    a.cbz_to(X25, aux_ev_lp)?;
    // Internal staged write waiting for POLLOUT?
    a.movz(X10, FDF_WR_WAITING_POLLOUT as u16, 0);
    a.tst_x(X9, X10);
    let aux_user = a.b_cond_fwd(CC_EQ);
    a.ldrh(X11, X23, FDE_WR_LEN_OFF as u32);
    let aux_user2 = a.cbz_fwd(X11);
    a.bic_x(X9, X9, X10);
    a.str_w(X9, X23, FDE_FLAGS_OFF as u32);
    a.movz(X12, 4, 0);
    a.tst_x(X25, X12);
    let aux_resub = a.b_cond_fwd(CC_NE);
    a.str_w(XZR, X23, FDE_WR_OFF_OFF as u32);
    a.ldrsh_x(X0, X23, FDE_WR_SLOT_OFF as u32);
    a.movz(X9, 0xFFFF, 0);
    a.strh(X9, X23, FDE_WR_SLOT_OFF as u32);
    a.bl_to(free_wr_slot)?;
    a.mov_imm64(X9, (-32_i64).cast_unsigned());
    a.str_w(X9, X23, FDE_WR_ERR_OFF as u32);
    a.movz(X10, 0x18, 0);
    a.and_x(X25, X25, X10);
    a.ldr_w(X9, X23, FDE_READY_EVENTS_OFF as u32);
    a.orr_x(X9, X9, X25);
    a.str_w(X9, X23, FDE_READY_EVENTS_OFF as u32);
    a.ldr_w(X9, X23, FDE_REG_EVENTS_OFF as u32);
    a.mov_imm64(X10, u64::from(FDE_REG_REGISTERED));
    a.tst_x(X9, X10);
    a.b_cond_to(CC_EQ, aux_ev_lp)?;
    a.mov_x(X0, X22);
    a.bl_to(enqueue_ready)?;
    a.b_to(aux_ev_lp)?;
    let aux_resub_pos = a.pos();
    a.patch_cond(aux_resub, aux_resub_pos)?;
    a.mov_x(X0, X22);
    a.mov_x(X1, X23);
    a.bl_to(queue_send)?;
    a.b_to(aux_ev_lp)?;

    // User EPOLLOUT completion
    let aux_user_pos = a.pos();
    a.patch_all_cond(&[aux_user, aux_user2], aux_user_pos)?;
    a.ldr_w(X11, X23, FDE_REG_EVENTS_OFF as u32);
    a.movz(X12, 4, 0);
    a.tst_x(X11, X12);
    let aux_ko = a.b_cond_fwd(CC_NE);
    a.movz(X12, 0x18, 0);
    a.and_x(X25, X25, X12);
    let aux_ko_pos = a.pos();
    a.patch_cond(aux_ko, aux_ko_pos)?;
    a.cbz_to(X25, aux_ev_lp)?;
    a.ldr_w(X9, X23, FDE_READY_EVENTS_OFF as u32);
    a.orr_x(X9, X9, X25);
    a.str_w(X9, X23, FDE_READY_EVENTS_OFF as u32);
    a.mov_imm64(X12, u64::from(FDE_REG_REGISTERED));
    a.tst_x(X11, X12);
    a.b_cond_to(CC_EQ, aux_ev_lp)?;
    a.movz(X10, 0x1D, 0);
    a.and_x(X11, X11, X10);
    a.movz(X12, 0x18, 0);
    a.orr_x(X11, X11, X12);
    a.tst_x(X9, X11);
    a.b_cond_to(CC_EQ, aux_ev_lp)?;
    a.mov_x(X0, X22);
    a.bl_to(enqueue_ready)?;
    a.b_to(aux_ev_lp)?;

    let aux_batch_done_pos = a.pos();
    a.patch_cond(aux_batch_done, aux_batch_done_pos)?;
    a.cmp_imm(X20, 16);
    a.b_cond_to(CC_EQ, aux_drain_lp)?;

    let aux_drain_done_pos = a.pos();
    a.patch_cond(aux_drain_done, aux_drain_done_pos)?;
    a.ldr_w(X9, X19, INST_AUX_COUNT_OFF as u32);
    a.cbz_to(X9, reap_lp)?;
    a.ldr_w(X9, X19, INST_AUX_POLL_INFLIGHT_OFF as u32);
    a.cbnz_to(X9, reap_lp)?;
    a.bl_to(alloc_sqe)?;
    a.movz(X9, u16::from(IORING_OP_POLL_ADD), 0);
    a.strb(X9, X0, 0);
    a.ldr_w(X9, X19, INST_AUX_EPFD_OFF as u32);
    a.str_w(X9, X0, 4);
    a.movz(X9, 0x19, 0);
    a.str_w(X9, X0, 28);
    a.mov_imm64(X9, u64::from(UD_OP_AUX_EPOLL << 16));
    a.str_x(X9, X0, 32);
    a.movz(X9, 1, 0);
    a.str_w(X9, X19, INST_AUX_POLL_INFLIGHT_OFF as u32);
    a.ldr_w(X9, X19, INST_TOTAL_INFLIGHT_OFF as u32);
    a.add_w_imm(X9, X9, 1);
    a.str_w(X9, X19, INST_TOTAL_INFLIGHT_OFF as u32);
    a.b_to(reap_lp)?;
    Ok(())
}

fn emit_a64_cancel_env_flush(
    a: &mut A64Buf<'_>,
    c: &A64CoreHelpers,
    reap_cqes: usize,
) -> Result<(usize, usize, usize), AotError> {
    let lock_inst = c.lock_inst;
    let unlock_inst = c.unlock_inst;
    let flush_sq = c.flush_sq;
    let alloc_sqe = c.alloc_sqe;

    // ---------------------------------------------------------------------
    // Helper 16: cancel_and_drain (X19 = inst, X0 = vfd, X1 = entry, X2 = flush_wr_first).
    // ---------------------------------------------------------------------
    a.align16();
    let cancel_and_drain = a.pos();
    a.sub_imm(SP, SP, 32);
    a.stp_x(X20, X21, SP, 0);
    a.str_x(X30, SP, 16);
    a.mov_x(X20, X0); // vfd
    a.mov_x(X21, X1); // entry
    let cd_no_fl = a.cbz_fwd(X2);
    a.ldr_w(X9, X21, FDE_FLAGS_OFF as u32);
    a.movz(X10, FDF_WR_INFLIGHT as u16, 0);
    a.tst_x(X9, X10);
    let cd_no_fl2 = a.b_cond_fwd(CC_EQ);
    a.bl_to(flush_sq)?;
    a.bl_to(reap_cqes)?;
    let cd_no_fl_pos = a.pos();
    a.patch_cond(cd_no_fl, cd_no_fl_pos)?;
    a.patch_cond(cd_no_fl2, cd_no_fl_pos)?;
    a.ldr_w(X9, X21, FDE_FLAGS_OFF as u32);
    a.movz(X10, FDF_CLOSING as u16, 0);
    a.orr_x(X9, X9, X10);
    a.movz(X10, FDF_AUX_POLL_OUT as u16, 0);
    a.tst_x(X9, X10);
    let cd_no_aux = a.b_cond_fwd(CC_EQ);
    a.bic_x(X9, X9, X10);
    a.str_w(X9, X21, FDE_FLAGS_OFF as u32);
    a.ldr_w(X10, X19, INST_AUX_COUNT_OFF as u32);
    let cd_aux_cz = a.cbz_fwd(X10);
    a.sub_w_imm(X10, X10, 1);
    a.str_w(X10, X19, INST_AUX_COUNT_OFF as u32);
    let cd_aux_cz_pos = a.pos();
    a.patch_cond(cd_aux_cz, cd_aux_cz_pos)?;
    a.ldrsw(X0, X19, INST_AUX_EPFD_OFF as u32);
    a.cmp_imm(X0, 0);
    let cd_aux_closed = a.b_cond_fwd(CC_LT);
    a.movz(X1, 2, 0); // EPOLL_CTL_DEL
    a.ldr_w(X2, X21, FDE_OS_FD_OFF as u32);
    a.movz(X3, 0, 0);
    a.movz(X8, A64_SYS_EPOLL_CTL, 0);
    a.svc0();
    let cd_aux_done = a.b_fwd();
    let cd_no_aux_pos = a.pos();
    a.patch_cond(cd_no_aux, cd_no_aux_pos)?;
    a.str_w(X9, X21, FDE_FLAGS_OFF as u32);
    let cd_aux_done_pos = a.pos();
    a.patch_cond(cd_aux_closed, cd_aux_done_pos)?;
    a.patch_b(cd_aux_done, cd_aux_done_pos)?;
    a.bl_to(flush_sq)?;
    a.bl_to(reap_cqes)?;

    let emit_a64_cancel = |a: &mut A64Buf<'_>,
                           flag_bit: u32,
                           op_kind: u32,
                           gen_off: u32,
                           slot_off: Option<u32>|
     -> Result<(), AotError> {
        a.ldr_w(X9, X21, FDE_FLAGS_OFF as u32);
        a.movz(X10, flag_bit as u16, 0);
        a.tst_x(X9, X10);
        let skip = a.b_cond_fwd(CC_EQ);
        a.bl_to(alloc_sqe)?;
        a.movz(X9, u16::from(IORING_OP_ASYNC_CANCEL), 0);
        a.strb(X9, X0, 0);
        a.ldr_w(X9, X21, gen_off);
        a.lsl_imm(X9, X9, 32);
        if let Some(soff) = slot_off {
            a.ldrh(X10, X21, soff);
            a.movz(X11, 0xFF, 0);
            a.and_x(X10, X10, X11);
            a.lsl_imm(X10, X10, 24);
        } else {
            a.mov_imm64(X10, 0xFF << 24);
        }
        a.orr_x(X9, X9, X10);
        a.mov_imm64(X10, u64::from(op_kind << 16));
        a.orr_x(X10, X10, X20);
        a.orr_x(X9, X9, X10);
        a.str_x(X9, X0, 16);
        a.mov_imm64(X9, u64::from(UD_OP_CANCEL << 16));
        a.str_x(X9, X0, 32);
        let done = a.pos();
        a.patch_cond(skip, done)?;
        Ok(())
    };
    emit_a64_cancel(
        a,
        FDF_RD_INFLIGHT,
        UD_OP_READ,
        FDE_RD_UD_GEN_OFF as u32,
        Some(FDE_RD_SLOT_OFF as u32),
    )?;
    emit_a64_cancel(
        a,
        FDF_WR_INFLIGHT,
        UD_OP_WRITE,
        FDE_WR_UD_GEN_OFF as u32,
        Some(FDE_WR_SLOT_OFF as u32),
    )?;
    emit_a64_cancel(
        a,
        FDF_POLL_IN_INFLIGHT,
        UD_OP_POLL_IN,
        FDE_PIN_UD_GEN_OFF as u32,
        None,
    )?;
    emit_a64_cancel(
        a,
        FDF_POLL_OUT_INFLIGHT,
        UD_OP_POLL_OUT,
        FDE_POUT_UD_GEN_OFF as u32,
        None,
    )?;
    a.bl_to(flush_sq)?;
    a.bl_to(reap_cqes)?;
    let cd_wait_lp = a.pos();
    a.ldr_w(X9, X21, FDE_FLAGS_OFF as u32);
    a.movz(X10, FDF_ANY_INFLIGHT as u16, 0);
    a.tst_x(X9, X10);
    let cd_done = a.b_cond_fwd(CC_EQ);
    a.ldrsw(X0, X19, INST_RING_FD_OFF as u32);
    a.movz(X1, 0, 0);
    a.movz(X2, 1, 0);
    a.movz(X3, IORING_ENTER_GETEVENTS as u16, 0);
    a.movz(X4, 0, 0);
    a.movz(X5, 0, 0);
    a.movz(X8, SYS_IO_URING_ENTER as u16, 0);
    a.svc0();
    a.bl_to(reap_cqes)?;
    a.b_to(cd_wait_lp)?;
    let cd_done_pos = a.pos();
    a.patch_cond(cd_done, cd_done_pos)?;
    a.ldr_w(X9, X21, FDE_FLAGS_OFF as u32);
    a.movz(X10, FDF_CLOSING as u16, 0);
    a.bic_x(X9, X9, X10);
    a.str_w(X9, X21, FDE_FLAGS_OFF as u32);
    a.ldp_x(X20, X21, SP, 0);
    a.ldr_x(X30, SP, 16);
    a.add_imm(SP, SP, 32);
    a.ret();

    // ---------------------------------------------------------------------
    // Helper 17: probe_env (X28 = meta) -> X0 = 1 (enabled) or 2 (disabled).
    // ---------------------------------------------------------------------
    a.align16();
    let probe_env = a.pos();
    a.ldr_x(X12, X28, SC_VFD_BASE_OFF as u32);
    a.ldr_w(X0, X12, VFD_HDR_ENV_STATE_OFF as u32);
    let env_cached = a.cbnz_fwd(X0);
    let mut en_p = Vec::new();
    let mut dis_p = Vec::new();
    a.ldr_x(X9, X28, SC_INIT_RSP_OFF as u32);
    en_p.push(a.cbz_fwd(X9));
    a.add_u32_off(X10, X28, SC_SHARED_ZERO_ARGC_OFF as u32);
    a.cmp_x(X9, X10);
    en_p.push(a.b_cond_fwd(CC_EQ));
    a.ldr_x(X10, X9, 0);
    a.mov_imm64(X11, 0x10_0000);
    a.cmp_x(X10, X11);
    en_p.push(a.b_cond_fwd(CC_HI));
    a.add_x_lsl(X11, X9, X10, 3);
    a.add_imm(X11, X11, 8);
    a.ldr_x(X10, X11, 0);
    en_p.push(a.cbnz_fwd(X10));
    a.add_imm(X11, X11, 8); // &envp[0]
    a.mov_imm64(X13, 65536);
    let env_lp = a.pos();
    en_p.push(a.cbz_fwd(X13));
    a.sub_imm(X13, X13, 1);
    a.ldr_x(X14, X11, 0);
    a.add_imm(X11, X11, 8);
    en_p.push(a.cbz_fwd(X14));
    for (idx, &ch) in b"RUL_IO_URING=".iter().enumerate() {
        a.ldrb(X9, X14, idx as u32);
        a.cmp_imm(X9, u16::from(ch));
        a.b_cond_to(CC_NE, env_lp)?;
    }
    a.ldrb(X9, X14, 13);
    a.cmp_imm(X9, u16::from(b'0'));
    let not_zero = a.b_cond_fwd(CC_NE);
    a.ldrb(X9, X14, 14);
    dis_p.push(a.cbz_fwd(X9));
    let en_jmp1 = a.b_fwd();
    let not_zero_pos = a.pos();
    a.patch_cond(not_zero, not_zero_pos)?;
    a.movz(X10, 0x20, 0);
    a.orr_x(X9, X9, X10);
    a.cmp_imm(X9, u16::from(b'o'));
    let not_off = a.b_cond_fwd(CC_NE);
    a.ldrb(X9, X14, 14);
    a.orr_x(X9, X9, X10);
    a.cmp_imm(X9, u16::from(b'f'));
    en_p.push(a.b_cond_fwd(CC_NE));
    a.ldrb(X9, X14, 15);
    a.orr_x(X9, X9, X10);
    a.cmp_imm(X9, u16::from(b'f'));
    en_p.push(a.b_cond_fwd(CC_NE));
    a.ldrb(X9, X14, 16);
    dis_p.push(a.cbz_fwd(X9));
    let en_jmp2 = a.b_fwd();
    let not_off_pos = a.pos();
    a.patch_cond(not_off, not_off_pos)?;
    a.cmp_imm(X9, u16::from(b'f'));
    en_p.push(a.b_cond_fwd(CC_NE));
    for (idx, &ch) in b"alse".iter().enumerate() {
        a.ldrb(X9, X14, 14 + idx as u32);
        a.orr_x(X9, X9, X10);
        a.cmp_imm(X9, u16::from(ch));
        en_p.push(a.b_cond_fwd(CC_NE));
    }
    a.ldrb(X9, X14, 18);
    dis_p.push(a.cbz_fwd(X9));
    let en_jmp3 = a.b_fwd();

    let en_pos = a.pos();
    a.patch_all_cond(&en_p, en_pos)?;
    a.patch_b(en_jmp1, en_pos)?;
    a.patch_b(en_jmp2, en_pos)?;
    a.patch_b(en_jmp3, en_pos)?;
    a.movz(X0, 1, 0);
    let st_env = a.b_fwd();
    let dis_pos = a.pos();
    a.patch_all_cond(&dis_p, dis_pos)?;
    a.movz(X0, 2, 0);
    let st_env_pos = a.pos();
    a.patch_b(st_env, st_env_pos)?;
    a.str_w(X0, X12, VFD_HDR_ENV_STATE_OFF as u32);
    let env_cached_pos = a.pos();
    a.patch_cond(env_cached, env_cached_pos)?;
    a.ret();

    // =====================================================================
    // Public Stub 7: IoUringFlushAll (X28 = meta). Preserves X0..X7, X19..X26, X28..X30.
    // =====================================================================
    a.align16();
    let flush_all = a.pos();
    a.ldr_x(X9, X28, SC_VFD_BASE_OFF as u32);
    let fa_ret0 = a.cbz_fwd(X9);
    a.ldr_w(X10, X9, VFD_HDR_WR_PENDING_OFF as u32);
    let fa_ret1 = a.cbz_fwd(X10);
    a.save_callee();
    a.sub_imm(SP, SP, 32);
    a.stp_x(X0, X1, SP, 0);
    a.stp_x(X2, X3, SP, 16);
    a.ldr_x(X20, X9, VFD_HDR_GLOBAL_PTR_OFF as u32);
    let fa_done = a.cbz_fwd(X20);
    a.movz(X21, 3, 0);
    let fa_lp = a.pos();
    a.add_x_lsl(X9, X20, X21, 3);
    a.ldr_x(X19, X9, 0);
    let fa_next = a.cbz_fwd(X19);
    a.bl_to(lock_inst)?;
    a.bl_to(flush_sq)?;
    a.bl_to(unlock_inst)?;
    let fa_next_pos = a.pos();
    a.patch_cond(fa_next, fa_next_pos)?;
    a.add_imm(X21, X21, 1);
    a.cmp_imm(X21, 1024);
    a.b_cond_to(CC_LO, fa_lp)?;
    let fa_done_pos = a.pos();
    a.patch_cond(fa_done, fa_done_pos)?;
    a.ldp_x(X0, X1, SP, 0);
    a.ldp_x(X2, X3, SP, 16);
    a.add_imm(SP, SP, 32);
    a.restore_callee();
    let fa_ret_pos = a.pos();
    a.patch_cond(fa_ret0, fa_ret_pos)?;
    a.patch_cond(fa_ret1, fa_ret_pos)?;
    a.ret();

    Ok((cancel_and_drain, probe_env, flush_all))
}

fn emit_a64_stub_create(a: &mut A64Buf<'_>, h: &A64Helpers) -> Result<usize, AotError> {
    let probe_env = h.probe_env;

    // =====================================================================
    // Public Stub 1: IoUringCreate (X0 = epfd vfd, X28 = meta) -> X0 = ring_fd >= 3 or -1
    // =====================================================================
    a.align16();
    let create = a.pos();
    a.save_callee();
    a.mov_x(X20, X0); // epfd vfd
    a.bl_to(probe_env)?;
    a.cmp_imm(X0, 1);
    let cr_fail_early1 = a.b_cond_fwd(CC_NE);
    a.mov_imm64(X1, u64::from(INST_MMAP_BYTES));
    a.emit_mmap_anon_nohuge()?;
    a.mov_imm64(X9, (-4095_i64).cast_unsigned());
    a.cmp_x(X0, X9);
    let cr_fail_early2 = a.b_cond_fwd(CC_HS);
    a.mov_x(X19, X0); // inst

    // io_uring_setup(256, &inst.params) with IORING_SETUP_CQSIZE
    a.add_imm(X22, X19, INST_PARAMS_OFF as u16);
    a.movz(X9, IORING_CQ_ENTRIES as u16, 0);
    a.str_w(X9, X22, 4);
    a.movz(X9, IORING_SETUP_CQSIZE as u16, 0);
    a.str_w(X9, X22, 8);
    a.movz(X0, IORING_SQ_ENTRIES as u16, 0);
    a.mov_x(X1, X22);
    a.movz(X8, SYS_IO_URING_SETUP as u16, 0);
    a.svc0();
    a.cmp_imm(X0, 0);
    let cr_fail_inst1 = a.b_cond_fwd(CC_LT);
    a.mov_x(X21, X0); // ring_fd

    // Relocate ring_fd >= 3
    a.cmp_imm(X21, 3);
    let cr_ge3 = a.b_cond_fwd(CC_GE);
    a.mov_x(X0, X21);
    a.movz(X1, LINUX_F_DUPFD_CLOEXEC as u16, 0);
    a.movz(X2, 3, 0);
    a.movz(X8, A64_SYS_FCNTL, 0);
    a.svc0();
    a.mov_x(X23, X0);
    a.mov_x(X0, X21);
    a.movz(X8, A64_SYS_CLOSE, 0);
    a.svc0();
    a.cmp_imm(X23, 0);
    let cr_fail_inst3 = a.b_cond_fwd(CC_LT);
    a.mov_x(X21, X23);
    let cr_ge3_pos = a.pos();
    a.patch_cond(cr_ge3, cr_ge3_pos)?;
    a.str_w(X21, X19, INST_RING_FD_OFF as u32);

    // Verify SINGLE_MMAP | EXT_ARG
    a.ldr_w(X9, X22, 20);
    a.str_w(X9, X19, INST_FEATURES_OFF as u32);
    a.movz(X10, IORING_FEAT_REQUIRED as u16, 0);
    a.and_x(X9, X9, X10);
    a.cmp_x(X9, X10);
    let cr_fail_fd1 = a.b_cond_fwd(CC_NE);

    // Compute single-mmap ring size
    a.ldr_w(X9, X22, 0); // sq_entries
    a.str_w(X9, X19, INST_SQ_ENTRIES_OFF as u32);
    a.lsl_imm(X9, X9, 2);
    a.ldr_w(X10, X22, 64); // sq_off.array
    a.add_x(X9, X9, X10);
    a.ldr_w(X10, X22, 4); // cq_entries
    a.str_w(X10, X19, INST_CQ_ENTRIES_OFF as u32);
    a.lsl_imm(X10, X10, 4);
    a.ldr_w(X11, X22, 100); // cq_off.cqes
    a.add_x(X10, X10, X11);
    a.cmp_x(X10, X9);
    let cr_keep_sz = a.b_cond_fwd(CC_LS);
    a.mov_x(X9, X10);
    let cr_keep_sz_pos = a.pos();
    a.patch_cond(cr_keep_sz, cr_keep_sz_pos)?;
    a.str_x(X9, X19, INST_SQ_RING_SZ_OFF as u32);

    // mmap sq_ring
    a.movz(X0, 0, 0);
    a.mov_x(X1, X9);
    a.movz(X2, 3, 0);
    a.movz(X3, 0x8001, 0);
    a.mov_x(X4, X21);
    a.movz(X5, 0, 0);
    a.movz(X8, A64_SYS_MMAP, 0);
    a.svc0();
    a.mov_imm64(X9, (-4095_i64).cast_unsigned());
    a.cmp_x(X0, X9);
    let cr_fail_fd2 = a.b_cond_fwd(CC_HS);
    a.str_x(X0, X19, INST_SQ_RING_PTR_OFF as u32);
    a.mov_x(X23, X0);

    // mmap sqes
    a.ldr_w(X1, X19, INST_SQ_ENTRIES_OFF as u32);
    a.lsl_imm(X1, X1, 6);
    a.str_x(X1, X19, INST_SQES_SZ_OFF as u32);
    a.movz(X0, 0, 0);
    a.movz(X2, 3, 0);
    a.movz(X3, 0x8001, 0);
    a.mov_x(X4, X21);
    a.mov_imm64(X5, IORING_OFF_SQES);
    a.movz(X8, A64_SYS_MMAP, 0);
    a.svc0();
    a.mov_imm64(X9, (-4095_i64).cast_unsigned());
    a.cmp_x(X0, X9);
    let cr_fail_ring1 = a.b_cond_fwd(CC_HS);
    a.str_x(X0, X19, INST_SQES_PTR_OFF as u32);

    // Populate ring pointers & sq_array[i] = i
    a.ldr_w(X9, X22, 40);
    a.add_x(X9, X23, X9);
    a.str_x(X9, X19, INST_SQ_HEAD_PTR_OFF as u32);
    a.ldr_w(X9, X22, 44);
    a.add_x(X9, X23, X9);
    a.str_x(X9, X19, INST_SQ_TAIL_PTR_OFF as u32);
    a.ldr_w(X10, X9, 0);
    a.str_w(X10, X19, INST_SQ_TAIL_SHADOW_OFF as u32);
    a.ldr_w(X9, X22, 48);
    a.add_x(X9, X23, X9);
    a.ldr_w(X9, X9, 0);
    a.str_w(X9, X19, INST_SQ_MASK_OFF as u32);
    a.ldr_w(X9, X22, 64);
    a.add_x(X9, X23, X9);
    a.str_x(X9, X19, INST_SQ_ARRAY_PTR_OFF as u32);
    a.ldr_w(X10, X19, INST_SQ_ENTRIES_OFF as u32);
    a.movz(X11, 0, 0);
    let sq_arr_lp = a.pos();
    a.add_x_lsl(X12, X9, X11, 2);
    a.str_w(X11, X12, 0);
    a.add_w_imm(X11, X11, 1);
    a.cmp_w(X11, X10);
    a.b_cond_to(CC_LO, sq_arr_lp)?;
    a.ldr_w(X9, X22, 80);
    a.add_x(X9, X23, X9);
    a.str_x(X9, X19, INST_CQ_HEAD_PTR_OFF as u32);
    a.ldr_w(X9, X22, 84);
    a.add_x(X9, X23, X9);
    a.str_x(X9, X19, INST_CQ_TAIL_PTR_OFF as u32);
    a.ldr_w(X9, X22, 88);
    a.add_x(X9, X23, X9);
    a.ldr_w(X9, X9, 0);
    a.str_w(X9, X19, INST_CQ_MASK_OFF as u32);
    a.ldr_w(X9, X22, 100);
    a.add_x(X9, X23, X9);
    a.str_x(X9, X19, INST_CQES_PTR_OFF as u32);

    // Init free bitmaps, aux_epfd = -1, & FdEntry slot = -1
    a.movn(X9, 0, 0);
    a.str_w(X9, X19, INST_AUX_EPFD_OFF as u32);
    a.str_x(X9, X19, INST_RD_FREE_BM0_OFF as u32);
    a.str_x(X9, X19, INST_RD_FREE_BM1_OFF as u32);
    a.str_x(X9, X19, INST_WR_FREE_BM0_OFF as u32);
    a.str_x(X9, X19, INST_WR_FREE_BM1_OFF as u32);
    a.add_u32_off(X10, X19, INST_ENTRIES_OFF as u32);
    a.movz(X11, 1024, 0);
    let fde_lp = a.pos();
    a.str_w(X9, X10, FDE_RD_SLOT_OFF as u32);
    a.add_imm(X10, X10, 64);
    a.sub_imm(X11, X11, 1);
    a.cbnz_to(X11, fde_lp)?;

    // Register 512 KiB read pool
    a.add_u32_off(X9, X19, INST_RD_POOL_OFF as u32);
    a.str_x(X9, X19, INST_IOVEC_OFF as u32);
    a.mov_imm64(X9, u64::from(IORING_RD_POOL_BYTES));
    a.str_x(X9, X19, (INST_IOVEC_OFF + 8) as u32);
    a.mov_x(X0, X21);
    a.movz(X1, IORING_REGISTER_BUFFERS as u16, 0);
    a.add_imm(X2, X19, INST_IOVEC_OFF as u16);
    a.movz(X3, 1, 0);
    a.movz(X8, SYS_IO_URING_REGISTER as u16, 0);
    a.svc0();
    let reg_fail = a.cbnz_fwd(X0);
    a.movz(X9, 1, 0);
    a.str_w(X9, X19, INST_HAS_FIXED_BUFS_OFF as u32);
    let reg_done = a.pos();
    a.patch_cond(reg_fail, reg_done)?;

    // Lazily init IoUringGlobal at [vfd_base + 0]
    a.ldr_x(X24, X28, SC_VFD_BASE_OFF as u32);
    a.ldr_x(X25, X24, VFD_HDR_GLOBAL_PTR_OFF as u32);
    let has_g = a.cbnz_fwd(X25);
    a.add_imm(X9, X24, VFD_HDR_GLOBAL_LOCK_OFF as u16);
    a.movz(X10, 1, 0);
    let gl_lp = a.pos();
    a.ldaxr_w(X11, X9);
    let gl_busy = a.cbnz_fwd(X11);
    a.stlxr_w(X11, X10, X9);
    let gl_ok = a.cbz_fwd(X11);
    let gl_busy_pos = a.pos();
    a.patch_cond(gl_busy, gl_busy_pos)?;
    a.yield_ins();
    a.b_to(gl_lp)?;
    let gl_ok_pos = a.pos();
    a.patch_cond(gl_ok, gl_ok_pos)?;
    a.ldr_x(X25, X24, VFD_HDR_GLOBAL_PTR_OFF as u32);
    let gl_alr = a.cbnz_fwd(X25);
    a.mov_imm64(X1, u64::from(GLOBAL_MMAP_BYTES));
    a.emit_mmap_anon_nohuge()?;
    a.mov_imm64(X9, (-4095_i64).cast_unsigned());
    a.cmp_x(X0, X9);
    let cr_g_oom = a.b_cond_fwd(CC_HS);
    a.str_x(X0, X24, VFD_HDR_GLOBAL_PTR_OFF as u32);
    a.mov_x(X25, X0);
    let gl_alr_pos = a.pos();
    a.patch_cond(gl_alr, gl_alr_pos)?;
    a.add_imm(X9, X24, VFD_HDR_GLOBAL_LOCK_OFF as u16);
    a.stlr_w(XZR, X9);
    let has_g_pos = a.pos();
    a.patch_cond(has_g, has_g_pos)?;

    a.add_x_lsl(X9, X25, X20, 3);
    a.str_x(X19, X9, 0);
    a.mov_x(X0, X21);
    let cr_ret_ok = a.b_fwd();

    // Cleanup cascade
    let cr_g_oom_pos = a.pos();
    a.patch_cond(cr_g_oom, cr_g_oom_pos)?;
    a.add_imm(X9, X24, VFD_HDR_GLOBAL_LOCK_OFF as u16);
    a.stlr_w(XZR, X9);
    a.ldr_x(X0, X19, INST_SQES_PTR_OFF as u32);
    a.ldr_x(X1, X19, INST_SQES_SZ_OFF as u32);
    a.movz(X8, A64_SYS_MUNMAP, 0);
    a.svc0();
    let cr_fail_ring_pos = a.pos();
    a.patch_cond(cr_fail_ring1, cr_fail_ring_pos)?;
    a.ldr_x(X0, X19, INST_SQ_RING_PTR_OFF as u32);
    a.ldr_x(X1, X19, INST_SQ_RING_SZ_OFF as u32);
    a.movz(X8, A64_SYS_MUNMAP, 0);
    a.svc0();
    let cr_fail_fd_pos = a.pos();
    a.patch_cond(cr_fail_fd1, cr_fail_fd_pos)?;
    a.patch_cond(cr_fail_fd2, cr_fail_fd_pos)?;
    a.mov_x(X0, X21);
    a.movz(X8, A64_SYS_CLOSE, 0);
    a.svc0();
    let cr_fail_inst_pos = a.pos();
    a.patch_cond(cr_fail_inst1, cr_fail_inst_pos)?;
    a.patch_cond(cr_fail_inst3, cr_fail_inst_pos)?;
    a.mov_x(X0, X19);
    a.mov_imm64(X1, u64::from(INST_MMAP_BYTES));
    a.movz(X8, A64_SYS_MUNMAP, 0);
    a.svc0();
    let cr_fail_early_pos = a.pos();
    a.patch_cond(cr_fail_early1, cr_fail_early_pos)?;
    a.patch_cond(cr_fail_early2, cr_fail_early_pos)?;
    a.movn(X0, 0, 0);
    let cr_ret_pos = a.pos();
    a.patch_b(cr_ret_ok, cr_ret_pos)?;
    a.restore_callee();
    a.ret();
    Ok(create)
}

fn emit_a64_stub_ctl(a: &mut A64Buf<'_>, h: &A64Helpers) -> Result<usize, AotError> {
    let lock_inst = h.lock_inst;
    let unlock_inst = h.unlock_inst;
    let alloc_sqe = h.alloc_sqe;
    let enqueue_ready = h.enqueue_ready;
    let free_rd_slot = h.free_rd_slot;
    let free_wr_slot = h.free_wr_slot;
    let queue_poll_in = h.queue_poll_in;
    let queue_poll_out = h.queue_poll_out;
    let queue_read = h.queue_read;
    let reap_cqes = h.reap_cqes;
    let cancel_and_drain = h.cancel_and_drain;

    // =====================================================================
    // Public Stub 2: IoUringCtl
    // In: X0=epfd, X1=op, X2=target_vfd, X3=os_target_fd, X4=events, X5=token, X6=tag_flags, X28=meta.
    // =====================================================================
    a.align16();
    let ctl = a.pos();
    a.save_callee();
    a.ldr_x(X9, X28, SC_VFD_BASE_OFF as u32);
    a.ldr_x(X20, X9, VFD_HDR_GLOBAL_PTR_OFF as u32);
    let ctl_ft1 = a.cbz_fwd(X20);
    a.add_x_lsl(X9, X20, X0, 3);
    a.ldr_x(X19, X9, 0);
    let ctl_ft2 = a.cbz_fwd(X19);

    a.sub_imm(SP, SP, 32);
    a.stp_x(X3, X4, SP, 0); // [0]=os_fd, [8]=events
    a.stp_x(X5, X6, SP, 16); // [16]=token, [24]=tag_flags
    a.mov_x(X21, X1); // op
    a.mov_x(X22, X2); // target_vfd
    a.addr_fde(X23, X19, X22);

    a.bl_to(lock_inst)?;
    a.bl_to(reap_cqes)?;

    a.cmp_imm(X21, 1);
    let ctl_is_add = a.b_cond_fwd(CC_EQ);
    a.cmp_imm(X21, 2);
    let ctl_is_del = a.b_cond_fwd(CC_EQ);

    // MOD
    a.ldr_w(X13, X23, FDE_REG_EVENTS_OFF as u32); // X13 = old_events
    a.mov_imm64(X10, u64::from(FDE_REG_REGISTERED));
    a.tst_x(X13, X10);
    let ctl_enoent1 = a.b_cond_fwd(CC_EQ);
    a.ldr_x(X9, SP, 16);
    a.str_x(X9, X23, FDE_TOKEN_OFF as u32);
    a.ldr_x(X11, SP, 8); // new_events
    a.orr_x(X9, X11, X10);
    a.str_w(X9, X23, FDE_REG_EVENTS_OFF as u32);
    // Cancel stale POLL_ADD(POLLERR|POLLHUP) when transitioning !EPOLLIN -> EPOLLIN
    a.movz(X12, 1, 0);
    a.tst_x(X13, X12);
    let mod_ncp1 = a.b_cond_fwd(CC_NE);
    a.tst_x(X11, X12);
    let mod_ncp2 = a.b_cond_fwd(CC_EQ);
    a.ldr_w(X9, X23, FDE_FLAGS_OFF as u32);
    a.movz(X10, FDF_POLL_IN_INFLIGHT as u16, 0);
    a.tst_x(X9, X10);
    let mod_ncp3 = a.b_cond_fwd(CC_EQ);
    a.bic_x(X9, X9, X10);
    a.str_w(X9, X23, FDE_FLAGS_OFF as u32);
    a.bl_to(alloc_sqe)?; // X0 = sqe
    a.movz(X9, u16::from(IORING_OP_ASYNC_CANCEL), 0);
    a.strb(X9, X0, 0);
    a.ldr_w(X9, X23, FDE_PIN_UD_GEN_OFF as u32);
    a.lsl_imm(X9, X9, 32);
    a.mov_imm64(X10, u64::from((0xFF << 24) | (UD_OP_POLL_IN << 16)));
    a.orr_x(X10, X10, X22);
    a.orr_x(X9, X9, X10);
    a.str_x(X9, X0, 16);
    a.mov_imm64(X10, u64::from(UD_OP_CANCEL << 16));
    a.str_x(X10, X0, 32);
    a.ldr_x(X11, SP, 8); // reload new_events after alloc_sqe
    let mod_ncp_pos = a.pos();
    a.patch_all_cond(&[mod_ncp1, mod_ncp2, mod_ncp3], mod_ncp_pos)?;
    a.movz(X12, 4, 0);
    a.tst_x(X11, X12);
    let mod_ko = a.b_cond_fwd(CC_NE);
    a.ldr_w(X9, X23, FDE_READY_EVENTS_OFF as u32);
    a.bic_x(X9, X9, X12);
    a.str_w(X9, X23, FDE_READY_EVENTS_OFF as u32);
    a.ldr_w(X9, X23, FDE_FLAGS_OFF as u32);
    a.movz(X10, FDF_AUX_POLL_OUT as u16, 0);
    a.tst_x(X9, X10);
    let mod_nad1 = a.b_cond_fwd(CC_EQ);
    a.movz(X12, FDF_WR_WAITING_POLLOUT as u16, 0);
    a.tst_x(X9, X12);
    let mod_nad2 = a.b_cond_fwd(CC_NE);
    a.bic_x(X9, X9, X10);
    a.str_w(X9, X23, FDE_FLAGS_OFF as u32);
    a.ldr_w(X10, X19, INST_AUX_COUNT_OFF as u32);
    let mod_acz = a.cbz_fwd(X10);
    a.sub_w_imm(X10, X10, 1);
    a.str_w(X10, X19, INST_AUX_COUNT_OFF as u32);
    let mod_acz_pos = a.pos();
    a.patch_cond(mod_acz, mod_acz_pos)?;
    a.ldrsw(X0, X19, INST_AUX_EPFD_OFF as u32);
    a.cmp_imm(X0, 0);
    let mod_nad3 = a.b_cond_fwd(CC_LT);
    a.movz(X1, 2, 0); // EPOLL_CTL_DEL
    a.ldr_w(X2, X23, FDE_OS_FD_OFF as u32);
    a.movz(X3, 0, 0);
    a.movz(X8, A64_SYS_EPOLL_CTL, 0);
    a.svc0();
    a.ldr_x(X11, SP, 8); // reload new_events after svc0
    let mod_ko_pos = a.pos();
    a.patch_all_cond(&[mod_ko, mod_nad1, mod_nad2, mod_nad3], mod_ko_pos)?;
    a.movz(X12, 1, 0);
    a.tst_x(X11, X12);
    let mod_ki1 = a.b_cond_fwd(CC_NE);
    a.ldr_w(X9, X23, FDE_FLAGS_OFF as u32);
    a.tst_x(X9, X12); // FDF_CAN_BUF_IO == 1
    let mod_ki2 = a.b_cond_fwd(CC_NE);
    a.ldr_w(X9, X23, FDE_READY_EVENTS_OFF as u32);
    a.bic_x(X9, X9, X12);
    a.str_w(X9, X23, FDE_READY_EVENTS_OFF as u32);
    let mod_ki_pos = a.pos();
    a.patch_cond(mod_ki1, mod_ki_pos)?;
    a.patch_cond(mod_ki2, mod_ki_pos)?;

    let ctl_arm_common = a.pos();
    // Re-latch EPOLLIN if buffered unread data, EOF, or read error already exists.
    a.ldrh(X9, X23, FDE_RD_LEN_OFF as u32);
    let a_rl1 = a.cbnz_fwd(X9);
    a.ldr_w(X9, X23, FDE_FLAGS_OFF as u32);
    a.movz(X10, FDF_RD_EOF as u16, 0);
    a.tst_x(X9, X10);
    let a_rl2 = a.b_cond_fwd(CC_NE);
    a.ldr_w(X9, X23, FDE_RD_ERR_OFF as u32);
    let a_nrl = a.cbz_fwd(X9);
    let a_rl_pos = a.pos();
    a.patch_all_cond(&[a_rl1, a_rl2], a_rl_pos)?;
    a.ldr_w(X9, X23, FDE_READY_EVENTS_OFF as u32);
    a.movz(X10, 1, 0);
    a.orr_x(X9, X9, X10);
    a.str_w(X9, X23, FDE_READY_EVENTS_OFF as u32);
    let a_nrl_pos = a.pos();
    a.patch_cond(a_nrl, a_nrl_pos)?;
    a.ldr_w(X11, X23, FDE_REG_EVENTS_OFF as u32);
    a.movz(X12, 1, 0);
    a.tst_x(X11, X12);
    let ai1 = a.b_cond_fwd(CC_EQ);
    a.ldrh(X9, X23, FDE_RD_LEN_OFF as u32);
    let ai2 = a.cbnz_fwd(X9);
    a.ldr_w(X9, X23, FDE_RD_ERR_OFF as u32);
    let ai3 = a.cbnz_fwd(X9);
    a.ldr_w(X9, X23, FDE_FLAGS_OFF as u32);
    a.movz(
        X10,
        (FDF_RD_INFLIGHT | FDF_POLL_IN_INFLIGHT | FDF_RD_EOF) as u16,
        0,
    );
    a.tst_x(X9, X10);
    let ai4 = a.b_cond_fwd(CC_NE);
    a.mov_x(X0, X22);
    a.mov_x(X1, X23);
    a.tst_x(X9, X12);
    let ai_poll = a.b_cond_fwd(CC_EQ);
    a.bl_to(queue_read)?;
    let ai_end = a.b_fwd();
    let ai_poll_pos = a.pos();
    a.patch_cond(ai_poll, ai_poll_pos)?;
    a.bl_to(queue_poll_in)?;
    let ai_done = a.pos();
    a.patch_b(ai_end, ai_done)?;
    a.patch_all_cond(&[ai1, ai2, ai3, ai4], ai_done)?;

    a.ldr_w(X11, X23, FDE_REG_EVENTS_OFF as u32);
    a.movz(X12, 4, 0);
    a.tst_x(X11, X12);
    let ao1 = a.b_cond_fwd(CC_EQ);
    a.ldrh(X9, X23, FDE_WR_LEN_OFF as u32);
    let ao2 = a.cbnz_fwd(X9);
    a.ldr_w(X9, X23, FDE_FLAGS_OFF as u32);
    a.movz(
        X10,
        (FDF_WR_INFLIGHT | FDF_POLL_OUT_INFLIGHT | FDF_AUX_POLL_OUT) as u16,
        0,
    );
    a.tst_x(X9, X10);
    let ao3 = a.b_cond_fwd(CC_NE);
    a.ldr_w(X9, X23, FDE_READY_EVENTS_OFF as u32);
    a.tst_x(X9, X12);
    let ao4 = a.b_cond_fwd(CC_NE);
    a.mov_x(X0, X22);
    a.mov_x(X1, X23);
    a.bl_to(queue_poll_out)?;
    let ao_done = a.pos();
    a.patch_all_cond(&[ao1, ao2, ao3, ao4], ao_done)?;

    a.ldr_w(X11, X23, FDE_REG_EVENTS_OFF as u32);
    a.movz(X12, 5, 0);
    a.tst_x(X11, X12);
    let az1 = a.b_cond_fwd(CC_NE);
    a.ldr_w(X9, X23, FDE_FLAGS_OFF as u32);
    a.movz(X10, (FDF_RD_INFLIGHT | FDF_POLL_IN_INFLIGHT) as u16, 0);
    a.tst_x(X9, X10);
    let az2 = a.b_cond_fwd(CC_NE);
    a.mov_x(X0, X22);
    a.mov_x(X1, X23);
    a.bl_to(queue_poll_in)?;
    let az_done = a.pos();
    a.patch_all_cond(&[az1, az2], az_done)?;

    a.ldr_w(X9, X23, FDE_READY_EVENTS_OFF as u32);
    a.ldr_w(X10, X23, FDE_REG_EVENTS_OFF as u32);
    a.movz(X11, 0x1D, 0);
    a.and_x(X10, X10, X11);
    a.movz(X11, 0x18, 0);
    a.orr_x(X10, X10, X11);
    a.tst_x(X9, X10);
    let ctl_no_imm = a.b_cond_fwd(CC_EQ);
    a.mov_x(X0, X22);
    a.bl_to(enqueue_ready)?;
    let ctl_no_imm_pos = a.pos();
    a.patch_cond(ctl_no_imm, ctl_no_imm_pos)?;
    a.movz(X0, 0, 0);
    let ctl_ok1 = a.b_fwd();

    // ADD
    let ctl_is_add_pos = a.pos();
    a.patch_cond(ctl_is_add, ctl_is_add_pos)?;
    a.ldr_w(X9, X23, FDE_REG_EVENTS_OFF as u32);
    a.mov_imm64(X10, u64::from(FDE_REG_REGISTERED));
    a.tst_x(X9, X10);
    let ctl_eexist = a.b_cond_fwd(CC_NE);
    a.ldr_x(X9, SP, 0);
    a.str_w(X9, X23, FDE_OS_FD_OFF as u32);
    a.ldr_x(X9, SP, 16);
    a.str_x(X9, X23, FDE_TOKEN_OFF as u32);
    a.ldr_x(X9, SP, 8);
    a.orr_x(X9, X9, X10);
    a.str_w(X9, X23, FDE_REG_EVENTS_OFF as u32);
    a.ldr_x(X9, SP, 24); // tag_flags
    a.movz(X10, VFD_KIND_MASK as u16, 0);
    a.and_x(X11, X9, X10);
    a.cmp_imm(X11, VFD_KIND_SOCKET as u16);
    let ab1 = a.b_cond_fwd(CC_NE);
    a.movz(X10, VFD_SOCK_DGRAM as u16, 0);
    a.tst_x(X9, X10);
    let ab2 = a.b_cond_fwd(CC_NE);
    a.movz(X10, VFD_ACCEPTED_NONBLOCK_MASK as u16, 0);
    a.and_x(X11, X9, X10);
    a.cmp_x(X11, X10);
    let ab3 = a.b_cond_fwd(CC_NE);
    a.add_u32_off(X12, X20, GLOBAL_FD_OWNER_OFF as u32);
    a.add_x_lsl(X12, X12, X22, 3);
    a.movz(X13, 0, 0);
    a.atomic_cmpxchg64(X12, X13, X19)?;
    let ab_ok1 = a.cbnz_fwd(X1);
    a.cmp_x(X0, X19);
    let ab4 = a.b_cond_fwd(CC_NE);
    let ab_ok_pos = a.pos();
    a.patch_cond(ab_ok1, ab_ok_pos)?;
    a.ldr_w(X9, X23, FDE_FLAGS_OFF as u32);
    a.movz(X10, FDF_CAN_BUF_IO as u16, 0);
    a.orr_x(X9, X9, X10);
    a.str_w(X9, X23, FDE_FLAGS_OFF as u32);
    a.b_to(ctl_arm_common)?;
    let ab_no_pos = a.pos();
    a.patch_all_cond(&[ab1, ab2, ab3, ab4], ab_no_pos)?;
    a.add_u32_off(X12, X20, GLOBAL_FD_OWNER_OFF as u32);
    a.add_x_lsl(X12, X12, X22, 3);
    a.movz(X13, 0, 0);
    a.atomic_cmpxchg64(X12, X13, X19)?;
    a.ldr_w(X9, X23, FDE_FLAGS_OFF as u32);
    a.movz(X10, FDF_CAN_BUF_IO as u16, 0);
    a.bic_x(X9, X9, X10);
    a.str_w(X9, X23, FDE_FLAGS_OFF as u32);
    a.b_to(ctl_arm_common)?;

    // DEL
    let ctl_is_del_pos = a.pos();
    a.patch_cond(ctl_is_del, ctl_is_del_pos)?;
    a.ldr_w(X9, X23, FDE_REG_EVENTS_OFF as u32);
    a.mov_imm64(X10, u64::from(FDE_REG_REGISTERED));
    a.tst_x(X9, X10);
    let ctl_enoent2 = a.b_cond_fwd(CC_EQ);
    a.str_w(XZR, X23, FDE_REG_EVENTS_OFF as u32);
    a.str_w(XZR, X23, FDE_READY_EVENTS_OFF as u32);
    a.mov_x(X0, X22);
    a.mov_x(X1, X23);
    a.movz(X2, 1, 0);
    a.bl_to(cancel_and_drain)?;
    a.ldrh(X9, X23, FDE_RD_LEN_OFF as u32);
    let del_kr = a.cbnz_fwd(X9);
    a.ldrsh_x(X0, X23, FDE_RD_SLOT_OFF as u32);
    a.movz(X9, 0xFFFF, 0);
    a.strh(X9, X23, FDE_RD_SLOT_OFF as u32);
    a.bl_to(free_rd_slot)?;
    a.ldrh(X9, X23, FDE_WR_LEN_OFF as u32);
    let del_kw = a.cbnz_fwd(X9);
    a.ldrsh_x(X0, X23, FDE_WR_SLOT_OFF as u32);
    a.movz(X9, 0xFFFF, 0);
    a.strh(X9, X23, FDE_WR_SLOT_OFF as u32);
    a.bl_to(free_wr_slot)?;
    a.str_w(XZR, X23, FDE_RD_ERR_OFF as u32);
    a.str_w(XZR, X23, FDE_WR_ERR_OFF as u32);
    a.ldr_w(X9, X23, FDE_FLAGS_OFF as u32);
    a.movz(X10, (FDF_IN_READY_Q | FDF_IN_REARM_Q) as u16, 0);
    a.and_x(X9, X9, X10);
    a.str_w(X9, X23, FDE_FLAGS_OFF as u32);
    a.add_u32_off(X12, X20, GLOBAL_FD_OWNER_OFF as u32);
    a.add_x_lsl(X12, X12, X22, 3);
    a.movz(X13, 0, 0);
    a.atomic_cmpxchg64(X12, X19, X13)?;
    let del_done = a.pos();
    a.patch_all_cond(&[del_kr, del_kw], del_done)?;
    a.movz(X0, 0, 0);
    let ctl_ok2 = a.b_fwd();

    let ctl_eexist_pos = a.pos();
    a.patch_cond(ctl_eexist, ctl_eexist_pos)?;
    a.mov_imm64(X0, (-17_i64).cast_unsigned());
    let ctl_err1 = a.b_fwd();
    let ctl_enoent_pos = a.pos();
    a.patch_all_cond(&[ctl_enoent1, ctl_enoent2], ctl_enoent_pos)?;
    a.mov_imm64(X0, (-2_i64).cast_unsigned());

    let ctl_unlk = a.pos();
    a.patch_b(ctl_ok1, ctl_unlk)?;
    a.patch_b(ctl_ok2, ctl_unlk)?;
    a.patch_b(ctl_err1, ctl_unlk)?;
    a.mov_x(X21, X0);
    a.bl_to(unlock_inst)?;
    a.mov_x(X0, X21);
    a.add_imm(SP, SP, 32);
    let ctl_ret = a.b_fwd();

    let ctl_ft_pos = a.pos();
    a.patch_all_cond(&[ctl_ft1, ctl_ft2], ctl_ft_pos)?;
    a.mov_imm64(X0, IOURING_FALLTHROUGH);
    let ctl_ret_pos = a.pos();
    a.patch_b(ctl_ret, ctl_ret_pos)?;
    a.restore_callee();
    a.ret();
    Ok(ctl)
}

fn emit_a64_stub_wait(a: &mut A64Buf<'_>, h: &A64Helpers) -> Result<usize, AotError> {
    let lock_inst = h.lock_inst;
    let unlock_inst = h.unlock_inst;
    let flush_sq = h.flush_sq;
    let enqueue_ready = h.enqueue_ready;
    let enqueue_rearm = h.enqueue_rearm;
    let queue_poll_in = h.queue_poll_in;
    let queue_poll_out = h.queue_poll_out;
    let queue_read = h.queue_read;
    let reap_cqes = h.reap_cqes;

    // =====================================================================
    // Public Stub 3: IoUringWait
    // In: X0=epfd, X1=out_ptr, X2=max_events, X3=timeout_ms, X28=meta.
    // =====================================================================
    a.align16();
    let wait = a.pos();
    a.save_callee();
    a.ldr_x(X9, X28, SC_VFD_BASE_OFF as u32);
    a.ldr_x(X20, X9, VFD_HDR_GLOBAL_PTR_OFF as u32);
    let wt_ft1 = a.cbz_fwd(X20);
    a.add_x_lsl(X9, X20, X0, 3);
    a.ldr_x(X19, X9, 0);
    let wt_ft2 = a.cbz_fwd(X19);

    a.sub_imm(SP, SP, 48); // [0..24]=ext_arg, [24..40]=ts, [40..44]=did_enter
    a.str_w(XZR, SP, 40);
    a.mov_x(X21, X1); // out_ptr
    a.mov_x(X22, X2); // max_events
    a.mov_x(X23, X3); // timeout_ms

    a.bl_to(lock_inst)?;

    let wt_outer = a.pos();
    // 1. Reap completed CQEs first so rearm items pushed by reap_cqes are queued before enter
    a.bl_to(reap_cqes)?;
    // 2. Drain rearm_q
    let ra_lp = a.pos();
    a.ldr_w(X9, X19, INST_REARM_HEAD_OFF as u32);
    a.ldr_w(X10, X19, INST_REARM_TAIL_OFF as u32);
    a.cmp_w(X9, X10);
    let ra_done = a.b_cond_fwd(CC_EQ);
    a.add_w_imm(X11, X9, 1);
    a.str_w(X11, X19, INST_REARM_HEAD_OFF as u32);
    a.movz(X11, 1023, 0);
    a.and_x(X9, X9, X11);
    a.add_u32_off(X11, X19, INST_REARM_Q_OFF as u32);
    a.add_x_lsl(X11, X11, X9, 1);
    a.ldrh(X24, X11, 0); // vfd
    a.addr_fde(X25, X19, X24);
    a.ldr_w(X9, X25, FDE_FLAGS_OFF as u32);
    a.movz(X10, FDF_IN_REARM_Q as u16, 0);
    a.bic_x(X9, X9, X10);
    a.str_w(X9, X25, FDE_FLAGS_OFF as u32);
    a.movz(X10, FDF_CLOSING as u16, 0);
    a.tst_x(X9, X10);
    a.b_cond_to(CC_NE, ra_lp)?;
    a.ldr_w(X11, X25, FDE_REG_EVENTS_OFF as u32);
    a.mov_imm64(X12, u64::from(FDE_REG_REGISTERED));
    a.tst_x(X11, X12);
    a.b_cond_to(CC_EQ, ra_lp)?;
    // Rearm IN
    a.movz(X10, FDF_NEED_REARM_POLL_IN as u16, 0);
    a.tst_x(X9, X10);
    let rai1 = a.b_cond_fwd(CC_EQ);
    a.bic_x(X9, X9, X10);
    a.str_w(X9, X25, FDE_FLAGS_OFF as u32);
    a.movz(X10, (FDF_RD_INFLIGHT | FDF_POLL_IN_INFLIGHT) as u16, 0);
    a.tst_x(X9, X10);
    let rai2 = a.b_cond_fwd(CC_NE);
    a.movz(X12, 1, 0);
    a.tst_x(X11, X12);
    let rai_not_in = a.b_cond_fwd(CC_EQ);
    a.ldrh(X10, X25, FDE_RD_LEN_OFF as u32);
    let rai3 = a.cbnz_fwd(X10);
    a.movz(X10, FDF_RD_EOF as u16, 0);
    a.tst_x(X9, X10);
    let rai4 = a.b_cond_fwd(CC_NE);
    a.ldr_w(X10, X25, FDE_RD_ERR_OFF as u32);
    let rai5 = a.cbnz_fwd(X10);
    a.mov_x(X0, X24);
    a.mov_x(X1, X25);
    a.tst_x(X9, X12);
    let rai_poll = a.b_cond_fwd(CC_EQ);
    a.bl_to(queue_read)?;
    let rai_end = a.b_fwd();
    let rai_not_in_pos = a.pos();
    a.patch_cond(rai_not_in, rai_not_in_pos)?;
    a.movz(X12, 5, 0);
    a.tst_x(X11, X12);
    let rai6 = a.b_cond_fwd(CC_NE);
    let rai_poll_pos = a.pos();
    a.patch_cond(rai_poll, rai_poll_pos)?;
    a.mov_x(X0, X24);
    a.mov_x(X1, X25);
    a.bl_to(queue_poll_in)?;
    let rai_done = a.pos();
    a.patch_b(rai_end, rai_done)?;
    a.patch_all_cond(&[rai1, rai2, rai3, rai4, rai5, rai6], rai_done)?;
    // Rearm OUT
    a.ldr_w(X9, X25, FDE_FLAGS_OFF as u32);
    a.movz(X10, FDF_NEED_REARM_POLL_OUT as u16, 0);
    a.tst_x(X9, X10);
    a.b_cond_to(CC_EQ, ra_lp)?;
    a.bic_x(X9, X9, X10);
    a.str_w(X9, X25, FDE_FLAGS_OFF as u32);
    a.ldr_w(X11, X25, FDE_REG_EVENTS_OFF as u32);
    a.movz(X12, 4, 0);
    a.tst_x(X11, X12);
    a.b_cond_to(CC_EQ, ra_lp)?;
    a.ldrh(X10, X25, FDE_WR_LEN_OFF as u32);
    a.cbnz_to(X10, ra_lp)?;
    a.movz(
        X10,
        (FDF_WR_INFLIGHT | FDF_POLL_OUT_INFLIGHT | FDF_AUX_POLL_OUT) as u16,
        0,
    );
    a.tst_x(X9, X10);
    a.b_cond_to(CC_NE, ra_lp)?;
    a.mov_x(X0, X24);
    a.mov_x(X1, X25);
    a.bl_to(queue_poll_out)?;
    a.b_to(ra_lp)?;

    let ra_done_pos = a.pos();
    a.patch_cond(ra_done, ra_done_pos)?;

    // Pre-flush SQ non-blocking if ready_q non-empty and sq_pending > 0
    a.ldr_w(X9, X19, INST_READY_HEAD_OFF as u32);
    a.ldr_w(X10, X19, INST_READY_TAIL_OFF as u32);
    a.cmp_w(X9, X10);
    let npf1 = a.b_cond_fwd(CC_EQ);
    a.ldr_w(X9, X19, INST_SQ_PENDING_OFF as u32);
    let npf2 = a.cbz_fwd(X9);
    a.bl_to(flush_sq)?;
    a.bl_to(reap_cqes)?;
    let npf_pos = a.pos();
    a.patch_all_cond(&[npf1, npf2], npf_pos)?;

    // Deliver from ready_q: X26 = n_ready, X24 = remaining initial_count
    let wt_deliv = a.pos();
    a.movz(X26, 0, 0);
    a.ldr_w(X24, X19, INST_READY_TAIL_OFF as u32);
    a.ldr_w(X9, X19, INST_READY_HEAD_OFF as u32);
    a.sub_w(X24, X24, X9);
    a.movz(X9, 1023, 0);
    a.and_x(X24, X24, X9);
    let dlv_lp = a.pos();
    let dlv_done1 = a.cbz_fwd(X24);
    a.cmp_x(X26, X22);
    let dlv_done2 = a.b_cond_fwd(CC_HS);
    a.sub_imm(X24, X24, 1);
    a.ldr_w(X9, X19, INST_READY_HEAD_OFF as u32);
    a.add_w_imm(X10, X9, 1);
    a.str_w(X10, X19, INST_READY_HEAD_OFF as u32);
    a.movz(X10, 1023, 0);
    a.and_x(X9, X9, X10);
    a.add_u32_off(X10, X19, INST_READY_Q_OFF as u32);
    a.add_x_lsl(X10, X10, X9, 1);
    a.ldrh(X20, X10, 0); // vfd
    a.addr_fde(X25, X19, X20);
    a.ldr_w(X9, X25, FDE_FLAGS_OFF as u32);
    a.movz(X10, FDF_IN_READY_Q as u16, 0);
    a.bic_x(X9, X9, X10);
    a.str_w(X9, X25, FDE_FLAGS_OFF as u32);
    a.movz(X10, FDF_CLOSING as u16, 0);
    a.tst_x(X9, X10);
    a.b_cond_to(CC_NE, dlv_lp)?;
    a.ldr_w(X11, X25, FDE_REG_EVENTS_OFF as u32);
    a.mov_imm64(X12, u64::from(FDE_REG_REGISTERED));
    a.tst_x(X11, X12);
    a.b_cond_to(CC_EQ, dlv_lp)?;
    a.movz(X12, 0x1D, 0);
    a.and_x(X12, X11, X12);
    a.movz(X13, 0x18, 0);
    a.orr_x(X12, X12, X13);
    a.ldr_w(X14, X25, FDE_READY_EVENTS_OFF as u32);
    a.and_x(X14, X14, X12); // X14 = deliver
    a.cbz_to(X14, dlv_lp)?;
    a.add_x_lsl(X9, X21, X26, 4);
    a.str_x(X14, X9, 0);
    a.ldr_x(X10, X25, FDE_TOKEN_OFF as u32);
    a.str_x(X10, X9, 8);
    a.add_imm(X26, X26, 1);

    // Check persist_in in X15
    a.movz(X15, 0, 0);
    a.movz(X12, 1, 0);
    a.tst_x(X14, X12);
    let di_skip = a.b_cond_fwd(CC_EQ);
    a.ldrh(X9, X25, FDE_RD_LEN_OFF as u32);
    let di_pers1 = a.cbnz_fwd(X9);
    a.ldr_w(X9, X25, FDE_FLAGS_OFF as u32);
    a.movz(X10, FDF_RD_EOF as u16, 0);
    a.tst_x(X9, X10);
    let di_pers2 = a.b_cond_fwd(CC_NE);
    a.ldr_w(X9, X25, FDE_RD_ERR_OFF as u32);
    let di_pers3 = a.cbnz_fwd(X9);
    a.ldr_w(X9, X25, FDE_READY_EVENTS_OFF as u32);
    a.bic_x(X9, X9, X12);
    a.str_w(X9, X25, FDE_READY_EVENTS_OFF as u32);
    a.tst_x(X11, X12);
    let di_nora1 = a.b_cond_fwd(CC_EQ);
    a.ldr_w(X9, X25, FDE_FLAGS_OFF as u32);
    a.movz(X10, (FDF_RD_INFLIGHT | FDF_POLL_IN_INFLIGHT) as u16, 0);
    a.tst_x(X9, X10);
    let di_nora2 = a.b_cond_fwd(CC_NE);
    a.movz(X10, FDF_NEED_REARM_POLL_IN as u16, 0);
    a.orr_x(X9, X9, X10);
    a.str_w(X9, X25, FDE_FLAGS_OFF as u32);
    a.mov_x(X0, X20);
    a.bl_to(enqueue_rearm)?;
    let di_end = a.b_fwd();
    let di_pers_pos = a.pos();
    a.patch_all_cond(&[di_pers1, di_pers2, di_pers3], di_pers_pos)?;
    a.movz(X15, 1, 0);
    let di_done = a.pos();
    a.patch_b(di_end, di_done)?;
    a.patch_all_cond(&[di_skip, di_nora1, di_nora2], di_done)?;

    // Clear EPOLLOUT | EPOLLERR | EPOLLHUP
    a.ldr_w(X11, X25, FDE_REG_EVENTS_OFF as u32); // reload after enqueue_rearm
    a.ldr_w(X9, X25, FDE_READY_EVENTS_OFF as u32);
    a.movz(X10, 0x1C, 0);
    a.bic_x(X9, X9, X10);
    a.str_w(X9, X25, FDE_READY_EVENTS_OFF as u32);
    a.movz(X12, 4, 0);
    a.tst_x(X14, X12);
    let do1 = a.b_cond_fwd(CC_EQ);
    a.tst_x(X11, X12);
    let do2 = a.b_cond_fwd(CC_EQ);
    a.ldrh(X9, X25, FDE_WR_LEN_OFF as u32);
    let do3 = a.cbnz_fwd(X9);
    a.ldr_w(X9, X25, FDE_FLAGS_OFF as u32);
    a.movz(
        X10,
        (FDF_WR_INFLIGHT | FDF_POLL_OUT_INFLIGHT | FDF_AUX_POLL_OUT) as u16,
        0,
    );
    a.tst_x(X9, X10);
    let do4 = a.b_cond_fwd(CC_NE);
    a.movz(X10, FDF_NEED_REARM_POLL_OUT as u16, 0);
    a.orr_x(X9, X9, X10);
    a.str_w(X9, X25, FDE_FLAGS_OFF as u32);
    a.mov_x(X0, X20);
    a.bl_to(enqueue_rearm)?;
    let do_done = a.pos();
    a.patch_all_cond(&[do1, do2, do3, do4], do_done)?;

    a.ldr_w(X11, X25, FDE_REG_EVENTS_OFF as u32); // reload after enqueue_rearm

    a.movz(X12, 0x18, 0);
    a.tst_x(X14, X12);
    let de1 = a.b_cond_fwd(CC_EQ);
    a.movz(X12, 5, 0);
    a.tst_x(X11, X12);
    let de2 = a.b_cond_fwd(CC_NE);
    a.ldr_w(X9, X25, FDE_FLAGS_OFF as u32);
    a.movz(X10, (FDF_RD_INFLIGHT | FDF_POLL_IN_INFLIGHT) as u16, 0);
    a.tst_x(X9, X10);
    let de3 = a.b_cond_fwd(CC_NE);
    a.movz(X10, FDF_NEED_REARM_POLL_IN as u16, 0);
    a.orr_x(X9, X9, X10);
    a.str_w(X9, X25, FDE_FLAGS_OFF as u32);
    a.mov_x(X0, X20);
    a.bl_to(enqueue_rearm)?;
    let de_done = a.pos();
    a.patch_all_cond(&[de1, de2, de3], de_done)?;

    a.cbz_to(X15, dlv_lp)?;
    a.mov_x(X0, X20);
    a.bl_to(enqueue_ready)?;
    a.b_to(dlv_lp)?;

    let dlv_done_pos = a.pos();
    a.patch_all_cond(&[dlv_done1, dlv_done2], dlv_done_pos)?;
    let wt_have = a.cbnz_fwd(X26);
    a.ldr_w(X9, SP, 40);
    a.cmp_imm(X9, 2);
    let wt_ret0 = a.b_cond_fwd(CC_EQ);

    // Publish SQ & unlock before io_uring_enter
    a.ldr_w(X1, X19, INST_SQ_PENDING_OFF as u32);
    let wt_npub = a.cbz_fwd(X1);
    a.str_w(XZR, X19, INST_SQ_PENDING_OFF as u32);
    a.ldr_w(X10, X19, INST_WR_PENDING_OFF as u32);
    let wt_nwrp = a.cbz_fwd(X10);
    a.str_w(XZR, X19, INST_WR_PENDING_OFF as u32);
    a.ldr_x(X11, X28, SC_VFD_BASE_OFF as u32);
    a.add_imm(X11, X11, VFD_HDR_WR_PENDING_OFF as u16);
    a.sub_w(X10, XZR, X10);
    a.atomic_add_w(X11, X10)?;
    let wt_nwrp_pos = a.pos();
    a.patch_cond(wt_nwrp, wt_nwrp_pos)?;
    a.ldr_w(X10, X19, INST_SQ_TAIL_SHADOW_OFF as u32);
    a.ldr_x(X11, X19, INST_SQ_TAIL_PTR_OFF as u32);
    a.stlr_w(X10, X11);
    let wt_npub_pos = a.pos();
    a.patch_cond(wt_npub, wt_npub_pos)?;
    a.ldrsw(X0, X19, INST_RING_FD_OFF as u32);
    a.bl_to(unlock_inst)?;

    a.cmp_imm(X23, 0);
    let wt_neg = a.b_cond_fwd(CC_LT);
    let wt_pos = a.b_cond_fwd(CC_GT);
    // timeout == 0
    a.movz(X2, 0, 0);
    a.movz(X3, IORING_ENTER_GETEVENTS as u16, 0);
    a.movz(X4, 0, 0);
    a.movz(X5, 0, 0);
    a.movz(X8, SYS_IO_URING_ENTER as u16, 0);
    a.svc0();
    a.movz(X9, 2, 0);
    a.str_w(X9, SP, 40);
    a.bl_to(lock_inst)?;
    a.bl_to(reap_cqes)?;
    a.b_to(wt_deliv)?;

    // timeout < 0
    let wt_neg_pos = a.pos();
    a.patch_cond(wt_neg, wt_neg_pos)?;
    a.movz(X2, 1, 0);
    a.movz(X3, IORING_ENTER_GETEVENTS as u16, 0);
    a.movz(X4, 0, 0);
    a.movz(X5, 0, 0);
    a.movz(X8, SYS_IO_URING_ENTER as u16, 0);
    a.svc0();
    a.mov_x(X24, X0);
    a.bl_to(lock_inst)?;
    a.cmn_imm(X24, 4);
    a.b_cond_to(CC_EQ, wt_outer)?;
    a.cmp_imm(X24, 0);
    let wt_err1 = a.b_cond_fwd(CC_LT);
    a.b_to(wt_outer)?;

    // timeout > 0
    let wt_pos_pos = a.pos();
    a.patch_cond(wt_pos, wt_pos_pos)?;
    a.movz(X9, 1000, 0);
    a.udiv_x(X10, X23, X9); // sec
    a.msub_x(X11, X10, X9, X23); // rem_ms
    a.mov_imm64(X12, 1_000_000);
    a.mul_x(X11, X11, X12); // nsec
    a.str_x(X10, SP, 24);
    a.str_x(X11, SP, 32);
    a.str_x(XZR, SP, 0);
    a.str_x(XZR, SP, 8);
    a.add_imm(X9, SP, 24);
    a.str_x(X9, SP, 16);
    a.movz(X2, 1, 0);
    a.movz(
        X3,
        (IORING_ENTER_GETEVENTS | IORING_ENTER_EXT_ARG) as u16,
        0,
    );
    a.add_imm(X4, SP, 0);
    a.movz(X5, 24, 0);
    a.movz(X8, SYS_IO_URING_ENTER as u16, 0);
    a.svc0();
    a.mov_x(X24, X0);
    a.bl_to(lock_inst)?;
    a.cmn_imm(X24, 4);
    a.b_cond_to(CC_EQ, wt_outer)?;
    a.cmn_imm(X24, 62); // -ETIME
    let wt_netime = a.b_cond_fwd(CC_NE);
    a.movz(X9, 2, 0);
    a.str_w(X9, SP, 40);
    a.bl_to(reap_cqes)?;
    a.b_to(wt_deliv)?;
    let wt_netime_pos = a.pos();
    a.patch_cond(wt_netime, wt_netime_pos)?;
    a.cmp_imm(X24, 0);
    let wt_err2 = a.b_cond_fwd(CC_LT);
    a.b_to(wt_outer)?;

    let wt_have_pos = a.pos();
    a.patch_cond(wt_have, wt_have_pos)?;
    a.mov_x(X24, X26);
    let wt_u1 = a.b_fwd();
    let wt_ret0_pos = a.pos();
    a.patch_cond(wt_ret0, wt_ret0_pos)?;
    a.movz(X24, 0, 0);
    let wt_unlk = a.pos();
    a.patch_b(wt_u1, wt_unlk)?;
    a.patch_all_cond(&[wt_err1, wt_err2], wt_unlk)?;
    a.bl_to(unlock_inst)?;
    a.mov_x(X0, X24);
    a.add_imm(SP, SP, 48);
    let wt_ret = a.b_fwd();

    let wt_ft_pos = a.pos();
    a.patch_all_cond(&[wt_ft1, wt_ft2], wt_ft_pos)?;
    a.mov_imm64(X0, IOURING_FALLTHROUGH);
    let wt_ret_pos = a.pos();
    a.patch_b(wt_ret, wt_ret_pos)?;
    a.restore_callee();
    a.ret();
    Ok(wait)
}

fn emit_a64_stub_read(a: &mut A64Buf<'_>, h: &A64Helpers) -> Result<usize, AotError> {
    let lock_inst = h.lock_inst;
    let unlock_inst = h.unlock_inst;
    let flush_sq = h.flush_sq;
    let enqueue_ready = h.enqueue_ready;
    let free_rd_slot = h.free_rd_slot;
    let queue_read = h.queue_read;
    let reap_cqes = h.reap_cqes;
    let flush_all = h.flush_all;

    // =====================================================================
    // Public Stub 4: IoUringRead (X0=vfd, X1=dst, X2=len, X3=tag_flags, X28=meta)
    // =====================================================================
    a.align16();
    let read = a.pos();
    a.ldr_x(X9, X28, SC_VFD_BASE_OFF as u32);
    a.ldr_x(X10, X9, VFD_HDR_GLOBAL_PTR_OFF as u32);
    let rd_fft = a.cbz_fwd(X10);
    a.add_u32_off(X11, X10, GLOBAL_FD_OWNER_OFF as u32);
    a.add_x_lsl(X11, X11, X0, 3);
    a.ldr_x(X11, X11, 0);
    let rd_no_own = a.cbz_fwd(X11);

    a.save_callee();
    a.mov_x(X19, X11);
    a.mov_x(X20, X0); // vfd
    a.mov_x(X21, X1); // dst
    a.mov_x(X22, X2); // len
    a.addr_fde(X23, X19, X20);
    a.bl_to(lock_inst)?;

    let rd_chk = a.pos();
    a.ldrh(X9, X23, FDE_RD_LEN_OFF as u32);
    let rd_nb = a.cbz_fwd(X9);
    a.mov_x(X24, X22);
    a.cmp_x(X24, X9);
    let rd_tok = a.b_cond_fwd(CC_LS);
    a.mov_x(X24, X9);
    let rd_tok_pos = a.pos();
    a.patch_cond(rd_tok, rd_tok_pos)?;
    a.mov_x(X0, X21);
    a.ldrsh_x(X1, X23, FDE_RD_SLOT_OFF as u32);
    a.add_u32_off(X10, X19, INST_RD_POOL_OFF as u32);
    a.add_x_lsl(X1, X10, X1, IORING_SLOT_SHIFT);
    a.ldrh(X10, X23, FDE_RD_OFF_OFF as u32);
    a.add_x(X1, X1, X10);
    a.mov_x(X2, X24);
    a.emit_memcpy_loop()?;
    a.ldrh(X9, X23, FDE_RD_OFF_OFF as u32);
    a.add_x(X9, X9, X24);
    a.strh(X9, X23, FDE_RD_OFF_OFF as u32);
    a.ldrh(X9, X23, FDE_RD_LEN_OFF as u32);
    a.sub_x(X9, X9, X24);
    a.strh(X9, X23, FDE_RD_LEN_OFF as u32);
    let rd_dr = a.cbz_fwd(X9);
    a.ldr_w(X9, X23, FDE_REG_EVENTS_OFF as u32);
    a.mov_imm64(X10, u64::from(FDE_REG_REGISTERED | 1));
    a.and_x(X9, X9, X10);
    a.cmp_x(X9, X10);
    let rd_pr = a.b_cond_fwd(CC_NE);
    a.mov_x(X0, X20);
    a.bl_to(enqueue_ready)?;
    let rd_pr_pos = a.pos();
    a.patch_cond(rd_pr, rd_pr_pos)?;
    let rd_u1 = a.b_fwd();

    let rd_dr_pos = a.pos();
    a.patch_cond(rd_dr, rd_dr_pos)?;
    a.str_w(XZR, X23, FDE_RD_OFF_OFF as u32);
    a.ldr_w(X9, X23, FDE_FLAGS_OFF as u32);
    a.movz(X10, FDF_RD_EOF as u16, 0);
    a.tst_x(X9, X10);
    let rk1 = a.b_cond_fwd(CC_NE);
    a.ldr_w(X10, X23, FDE_RD_ERR_OFF as u32);
    let rk2 = a.cbnz_fwd(X10);
    a.ldr_w(X10, X23, FDE_READY_EVENTS_OFF as u32);
    a.movz(X11, 1, 0);
    a.bic_x(X10, X10, X11);
    a.str_w(X10, X23, FDE_READY_EVENTS_OFF as u32);
    let rk_pos = a.pos();
    a.patch_all_cond(&[rk1, rk2], rk_pos)?;
    a.ldr_w(X10, X23, FDE_REG_EVENTS_OFF as u32);
    a.mov_imm64(X11, u64::from(FDE_REG_REGISTERED));
    a.tst_x(X10, X11);
    let rd_adel = a.b_cond_fwd(CC_EQ);
    a.movz(X11, 1, 0);
    a.tst_x(X10, X11);
    let rdr1 = a.b_cond_fwd(CC_EQ);
    a.tst_x(X9, X11);
    let rdr2 = a.b_cond_fwd(CC_EQ);
    a.mov_x(X0, X20);
    a.mov_x(X1, X23);
    a.bl_to(queue_read)?;
    let rd_u2 = a.b_fwd();
    let rd_adel_pos = a.pos();
    a.patch_cond(rd_adel, rd_adel_pos)?;
    a.ldrsh_x(X0, X23, FDE_RD_SLOT_OFF as u32);
    a.movz(X9, 0xFFFF, 0);
    a.strh(X9, X23, FDE_RD_SLOT_OFF as u32);
    a.bl_to(free_rd_slot)?;
    a.ldrh(X9, X23, FDE_WR_LEN_OFF as u32);
    let rdr3 = a.cbnz_fwd(X9);
    a.ldr_x(X9, X28, SC_VFD_BASE_OFF as u32);
    a.ldr_x(X12, X9, VFD_HDR_GLOBAL_PTR_OFF as u32);
    a.add_u32_off(X12, X12, GLOBAL_FD_OWNER_OFF as u32);
    a.add_x_lsl(X12, X12, X20, 3);
    a.movz(X13, 0, 0);
    a.atomic_cmpxchg64(X12, X19, X13)?;
    let rdr_pos = a.pos();
    a.patch_all_cond(&[rdr1, rdr2, rdr3], rdr_pos)?;
    let rd_u3 = a.b_fwd();

    let rd_nb_pos = a.pos();
    a.patch_cond(rd_nb, rd_nb_pos)?;
    a.ldrsw(X24, X23, FDE_RD_ERR_OFF as u32);
    let rd_ne = a.cbz_fwd(X24);
    a.str_w(XZR, X23, FDE_RD_ERR_OFF as u32);
    a.ldr_w(X9, X23, FDE_FLAGS_OFF as u32);
    a.movz(X10, FDF_RD_EOF as u16, 0);
    a.orr_x(X9, X9, X10);
    a.str_w(X9, X23, FDE_FLAGS_OFF as u32);
    let rd_u4 = a.b_fwd();
    let rd_ne_pos = a.pos();
    a.patch_cond(rd_ne, rd_ne_pos)?;
    a.ldr_w(X9, X23, FDE_FLAGS_OFF as u32);
    a.movz(X10, FDF_RD_EOF as u16, 0);
    a.tst_x(X9, X10);
    let rd_neof = a.b_cond_fwd(CC_EQ);
    a.movz(X24, 0, 0);
    let rd_u5 = a.b_fwd();
    let rd_neof_pos = a.pos();
    a.patch_cond(rd_neof, rd_neof_pos)?;
    a.movz(X10, FDF_RD_INFLIGHT as u16, 0);
    a.tst_x(X9, X10);
    let rd_ninf = a.b_cond_fwd(CC_EQ);
    a.bl_to(reap_cqes)?;
    a.ldrh(X9, X23, FDE_RD_LEN_OFF as u32);
    a.cbnz_to(X9, rd_chk)?;
    a.ldr_w(X9, X23, FDE_RD_ERR_OFF as u32);
    a.cbnz_to(X9, rd_chk)?;
    a.ldr_w(X9, X23, FDE_FLAGS_OFF as u32);
    a.movz(X10, FDF_RD_EOF as u16, 0);
    a.tst_x(X9, X10);
    a.b_cond_to(CC_NE, rd_chk)?;
    a.ldr_w(X9, X19, INST_SQ_PENDING_OFF as u32);
    let rd_eag = a.cbz_fwd(X9);
    a.bl_to(flush_sq)?;
    a.bl_to(reap_cqes)?;
    a.ldrh(X9, X23, FDE_RD_LEN_OFF as u32);
    a.cbnz_to(X9, rd_chk)?;
    a.ldr_w(X9, X23, FDE_RD_ERR_OFF as u32);
    a.cbnz_to(X9, rd_chk)?;
    a.ldr_w(X9, X23, FDE_FLAGS_OFF as u32);
    a.movz(X10, FDF_RD_EOF as u16, 0);
    a.tst_x(X9, X10);
    a.b_cond_to(CC_NE, rd_chk)?;
    let rd_eag_pos = a.pos();
    a.patch_cond(rd_eag, rd_eag_pos)?;
    a.mov_imm64(X24, (-11_i64).cast_unsigned());
    let rd_u6 = a.b_fwd();

    let rd_ninf_pos = a.pos();
    a.patch_cond(rd_ninf, rd_ninf_pos)?;
    a.bl_to(flush_sq)?;
    a.mov_imm64(X24, IOURING_FALLTHROUGH);

    let rd_unlk = a.pos();
    for p in [rd_u1, rd_u2, rd_u3, rd_u4, rd_u5, rd_u6] {
        a.patch_b(p, rd_unlk)?;
    }
    a.bl_to(unlock_inst)?;
    a.mov_x(X0, X24);
    a.restore_callee();
    a.ret();

    let rd_no_own_pos = a.pos();
    a.patch_cond(rd_no_own, rd_no_own_pos)?;
    a.movz(X9, VFD_KIND_MASK as u16, 0);
    a.and_x(X9, X3, X9);
    a.cmp_imm(X9, VFD_KIND_SOCKET as u16);
    let rd_fft2 = a.b_cond_fwd(CC_NE);
    a.sub_imm(SP, SP, 16);
    a.str_x(X30, SP, 0);
    a.bl_to(flush_all)?;
    a.ldr_x(X30, SP, 0);
    a.add_imm(SP, SP, 16);
    let rd_fft_pos = a.pos();
    a.patch_all_cond(&[rd_fft, rd_fft2], rd_fft_pos)?;
    a.mov_imm64(X0, IOURING_FALLTHROUGH);
    a.ret();
    Ok(read)
}

fn emit_a64_stub_write(a: &mut A64Buf<'_>, h: &A64Helpers) -> Result<usize, AotError> {
    let lock_inst = h.lock_inst;
    let unlock_inst = h.unlock_inst;
    let flush_sq = h.flush_sq;
    let alloc_wr_slot = h.alloc_wr_slot;
    let queue_send = h.queue_send;
    let reap_cqes = h.reap_cqes;

    // =====================================================================
    // Public Stub 5: IoUringWrite (X0=vfd, X1=src, X2=len, X3=tag_flags, X28=meta)
    // =====================================================================
    a.align16();
    let write = a.pos();
    a.ldr_x(X9, X28, SC_VFD_BASE_OFF as u32);
    a.ldr_x(X10, X9, VFD_HDR_GLOBAL_PTR_OFF as u32);
    let wr_fft1 = a.cbz_fwd(X10);
    a.add_u32_off(X11, X10, GLOBAL_FD_OWNER_OFF as u32);
    a.add_x_lsl(X11, X11, X0, 3);
    a.ldr_x(X11, X11, 0);
    let wr_fft2 = a.cbz_fwd(X11);

    a.save_callee();
    a.mov_x(X19, X11);
    a.mov_x(X20, X0);
    a.mov_x(X21, X1);
    a.mov_x(X22, X2);
    a.addr_fde(X23, X19, X20);
    a.bl_to(lock_inst)?;

    a.ldr_w(X9, X23, FDE_FLAGS_OFF as u32);
    a.movz(X10, FDF_CAN_BUF_IO as u16, 0);
    a.tst_x(X9, X10);
    let wft1 = a.b_cond_fwd(CC_EQ);
    a.ldrsw(X24, X23, FDE_WR_ERR_OFF as u32);
    let wne1 = a.cbz_fwd(X24);
    a.str_w(XZR, X23, FDE_WR_ERR_OFF as u32);
    let wu1 = a.b_fwd();
    let wne1_pos = a.pos();
    a.patch_cond(wne1, wne1_pos)?;
    a.movz(X10, FDF_WR_INFLIGHT as u16, 0);
    a.tst_x(X9, X10);
    let wni1 = a.b_cond_fwd(CC_EQ);
    a.bl_to(reap_cqes)?;
    a.ldr_w(X9, X23, FDE_FLAGS_OFF as u32);
    a.movz(X10, FDF_WR_INFLIGHT as u16, 0);
    a.tst_x(X9, X10);
    let wni2 = a.b_cond_fwd(CC_EQ);
    a.ldr_w(X10, X19, INST_SQ_PENDING_OFF as u32);
    let wni3 = a.cbz_fwd(X10);
    a.bl_to(flush_sq)?;
    a.bl_to(reap_cqes)?;
    let wni_pos = a.pos();
    a.patch_all_cond(&[wni1, wni2, wni3], wni_pos)?;
    a.ldrsw(X24, X23, FDE_WR_ERR_OFF as u32);
    let wne2 = a.cbz_fwd(X24);
    a.str_w(XZR, X23, FDE_WR_ERR_OFF as u32);
    let wu2 = a.b_fwd();
    let wne2_pos = a.pos();
    a.patch_cond(wne2, wne2_pos)?;
    a.ldr_w(X9, X23, FDE_FLAGS_OFF as u32);
    a.movz(X10, FDF_WR_INFLIGHT as u16, 0);
    a.tst_x(X9, X10);
    let weag1 = a.b_cond_fwd(CC_NE);
    a.ldrh(X10, X23, FDE_WR_LEN_OFF as u32);
    let weag2 = a.cbnz_fwd(X10);
    let wnz = a.cbnz_fwd(X22);
    a.movz(X24, 0, 0);
    let wu3 = a.b_fwd();
    let wnz_pos = a.pos();
    a.patch_cond(wnz, wnz_pos)?;
    a.movz(X10, FDF_RD_EOF as u16, 0);
    a.tst_x(X9, X10);
    let wft2 = a.b_cond_fwd(CC_NE);
    a.ldr_w(X10, X23, FDE_READY_EVENTS_OFF as u32);
    a.movz(X11, 0x18, 0);
    a.tst_x(X10, X11);
    let wft3 = a.b_cond_fwd(CC_NE);
    a.mov_imm64(X10, u64::from(IORING_SLOT_BYTES));
    a.cmp_x(X22, X10);
    let wft4 = a.b_cond_fwd(CC_HI);
    a.bl_to(alloc_wr_slot)?;
    a.cmp_imm(X0, 0);
    let wft5 = a.b_cond_fwd(CC_LT);
    a.strh(X0, X23, FDE_WR_SLOT_OFF as u32);
    a.str_w(XZR, X23, FDE_WR_OFF_OFF as u32);
    a.strh(X22, X23, FDE_WR_LEN_OFF as u32);
    a.add_u32_off(X10, X19, INST_WR_POOL_OFF as u32);
    a.add_x_lsl(X0, X10, X0, IORING_SLOT_SHIFT);
    a.mov_x(X1, X21);
    a.mov_x(X2, X22);
    a.emit_memcpy_loop()?;
    a.mov_x(X0, X20);
    a.mov_x(X1, X23);
    a.bl_to(queue_send)?;
    a.mov_x(X24, X22);
    let wu4 = a.b_fwd();

    let weag_pos = a.pos();
    a.patch_all_cond(&[weag1, weag2], weag_pos)?;
    a.mov_imm64(X24, (-11_i64).cast_unsigned());
    let wu5 = a.b_fwd();

    let wft_pos = a.pos();
    a.patch_all_cond(&[wft1, wft2, wft3, wft4, wft5], wft_pos)?;
    a.mov_imm64(X24, IOURING_FALLTHROUGH);

    let wu_pos = a.pos();
    for p in [wu1, wu2, wu3, wu4, wu5] {
        a.patch_b(p, wu_pos)?;
    }
    a.bl_to(unlock_inst)?;
    a.mov_x(X0, X24);
    a.restore_callee();
    a.ret();

    let wr_fft_pos = a.pos();
    a.patch_all_cond(&[wr_fft1, wr_fft2], wr_fft_pos)?;
    a.mov_imm64(X0, IOURING_FALLTHROUGH);
    a.ret();
    Ok(write)
}

fn emit_a64_stub_close(a: &mut A64Buf<'_>, h: &A64Helpers) -> Result<usize, AotError> {
    let lock_inst = h.lock_inst;
    let unlock_inst = h.unlock_inst;
    let flush_sq = h.flush_sq;
    let alloc_sqe = h.alloc_sqe;
    let free_rd_slot = h.free_rd_slot;
    let free_wr_slot = h.free_wr_slot;
    let reap_cqes = h.reap_cqes;
    let cancel_and_drain = h.cancel_and_drain;

    // =====================================================================
    // Public Stub 6: IoUringClose (X0=vfd, X1=old_tag_flags, X28=meta) -> X0=1 if already closed, 0 else
    // =====================================================================
    a.align16();
    let close = a.pos();
    a.ldr_x(X9, X28, SC_VFD_BASE_OFF as u32);
    a.ldr_x(X10, X9, VFD_HDR_GLOBAL_PTR_OFF as u32);
    let cl_f0 = a.cbz_fwd(X10);
    a.save_callee();
    a.mov_x(X20, X0); // vfd
    a.mov_x(X21, X10); // global
    a.movz(X9, VFD_KIND_MASK as u16, 0);
    a.and_x(X9, X1, X9);
    a.cmp_imm(X9, VFD_KIND_EPOLL as u16);
    let cl_ep = a.b_cond_fwd(CC_EQ);
    a.cmp_imm(X9, VFD_KIND_SOCKET as u16);
    let cl_sk = a.b_cond_fwd(CC_EQ);
    a.cmp_imm(X9, VFD_KIND_EVENTFD as u16);
    let cl_z1 = a.b_cond_fwd(CC_NE);
    let cl_sk_pos = a.pos();
    a.patch_cond(cl_sk, cl_sk_pos)?;
    a.add_u32_off(X12, X21, GLOBAL_FD_OWNER_OFF as u32);
    a.add_x_lsl(X12, X12, X20, 3);
    a.ldr_x(X19, X12, 0);
    let cl_z2 = a.cbz_fwd(X19);
    a.bl_to(lock_inst)?;
    a.add_u32_off(X12, X21, GLOBAL_FD_OWNER_OFF as u32);
    a.add_x_lsl(X12, X12, X20, 3);
    a.ldr_x(X9, X12, 0);
    a.cmp_x(X9, X19);
    let cl_race = a.b_cond_fwd(CC_NE);
    a.addr_fde(X22, X19, X20);
    a.str_w(XZR, X22, FDE_REG_EVENTS_OFF as u32);
    a.str_w(XZR, X22, FDE_READY_EVENTS_OFF as u32);
    a.mov_x(X0, X20);
    a.mov_x(X1, X22);
    a.movz(X2, 1, 0);
    a.bl_to(cancel_and_drain)?;
    a.ldrsh_x(X0, X22, FDE_RD_SLOT_OFF as u32);
    a.bl_to(free_rd_slot)?;
    a.ldrsh_x(X0, X22, FDE_WR_SLOT_OFF as u32);
    a.bl_to(free_wr_slot)?;
    a.movn(X9, 0, 0);
    a.str_w(X9, X22, FDE_RD_SLOT_OFF as u32);
    a.str_w(XZR, X22, FDE_RD_OFF_OFF as u32);
    a.str_w(XZR, X22, FDE_WR_OFF_OFF as u32);
    a.str_w(XZR, X22, FDE_RD_ERR_OFF as u32);
    a.str_w(XZR, X22, FDE_WR_ERR_OFF as u32);
    a.ldr_w(X9, X22, FDE_FLAGS_OFF as u32);
    a.movz(X10, (FDF_IN_READY_Q | FDF_IN_REARM_Q) as u16, 0);
    a.and_x(X9, X9, X10);
    a.str_w(X9, X22, FDE_FLAGS_OFF as u32);
    a.add_u32_off(X12, X21, GLOBAL_FD_OWNER_OFF as u32);
    a.add_x_lsl(X12, X12, X20, 3);
    a.movz(X13, 0, 0);
    a.atomic_cmpxchg64(X12, X19, X13)?;
    let cl_race_pos = a.pos();
    a.patch_cond(cl_race, cl_race_pos)?;
    a.bl_to(unlock_inst)?;
    a.movz(X0, 0, 0);
    let cl_r1 = a.b_fwd();

    // Closing EPOLL VFD
    let cl_ep_pos = a.pos();
    a.patch_cond(cl_ep, cl_ep_pos)?;
    a.add_x_lsl(X9, X21, X20, 3);
    a.ldr_x(X19, X9, 0);
    let cl_z3 = a.cbz_fwd(X19);
    a.bl_to(lock_inst)?;
    a.add_x_lsl(X9, X21, X20, 3);
    a.str_x(XZR, X9, 0);
    a.movz(X22, 3, 0);
    let ep_lp = a.pos();
    a.addr_fde(X23, X19, X22);
    a.ldr_w(X9, X23, FDE_FLAGS_OFF as u32);
    a.movz(X10, (FDF_ANY_INFLIGHT | FDF_AUX_POLL_OUT) as u16, 0);
    a.tst_x(X9, X10);
    let ep_do = a.b_cond_fwd(CC_NE);
    a.add_u32_off(X12, X21, GLOBAL_FD_OWNER_OFF as u32);
    a.add_x_lsl(X12, X12, X22, 3);
    a.ldr_x(X9, X12, 0);
    a.cmp_x(X9, X19);
    let ep_skip = a.b_cond_fwd(CC_NE);
    let ep_do_pos = a.pos();
    a.patch_cond(ep_do, ep_do_pos)?;
    a.mov_x(X0, X22);
    a.mov_x(X1, X23);
    a.movz(X2, 1, 0);
    a.bl_to(cancel_and_drain)?;
    a.add_u32_off(X12, X21, GLOBAL_FD_OWNER_OFF as u32);
    a.add_x_lsl(X12, X12, X22, 3);
    a.movz(X13, 0, 0);
    a.atomic_cmpxchg64(X12, X19, X13)?;
    let ep_skip_pos = a.pos();
    a.patch_cond(ep_skip, ep_skip_pos)?;
    a.add_imm(X22, X22, 1);
    a.cmp_imm(X22, 1024);
    a.b_cond_to(CC_LO, ep_lp)?;
    a.ldr_w(X9, X19, INST_AUX_POLL_INFLIGHT_OFF as u32);
    let ep_no_aux_cancel = a.cbz_fwd(X9);
    a.bl_to(alloc_sqe)?;
    a.movz(X9, u16::from(IORING_OP_ASYNC_CANCEL), 0);
    a.strb(X9, X0, 0);
    a.mov_imm64(X9, u64::from(UD_OP_AUX_EPOLL << 16));
    a.str_x(X9, X0, 16);
    a.mov_imm64(X9, u64::from(UD_OP_CANCEL << 16));
    a.str_x(X9, X0, 32);
    let ep_no_aux_cancel_pos = a.pos();
    a.patch_cond(ep_no_aux_cancel, ep_no_aux_cancel_pos)?;
    a.bl_to(flush_sq)?;
    a.bl_to(reap_cqes)?;
    let ep_dr = a.pos();
    a.ldr_w(X9, X19, INST_TOTAL_INFLIGHT_OFF as u32);
    let ep_dr_done = a.cbz_fwd(X9);
    a.ldrsw(X0, X19, INST_RING_FD_OFF as u32);
    a.movz(X1, 0, 0);
    a.movz(X2, 1, 0);
    a.movz(X3, IORING_ENTER_GETEVENTS as u16, 0);
    a.movz(X4, 0, 0);
    a.movz(X5, 0, 0);
    a.movz(X8, SYS_IO_URING_ENTER as u16, 0);
    a.svc0();
    a.bl_to(reap_cqes)?;
    a.b_to(ep_dr)?;
    let ep_dr_done_pos = a.pos();
    a.patch_cond(ep_dr_done, ep_dr_done_pos)?;
    a.ldrsw(X0, X19, INST_AUX_EPFD_OFF as u32);
    a.cmp_imm(X0, 0);
    let ep_no_aux_close = a.b_cond_fwd(CC_LT);
    a.movz(X8, A64_SYS_CLOSE, 0);
    a.svc0();
    let ep_no_aux_close_pos = a.pos();
    a.patch_cond(ep_no_aux_close, ep_no_aux_close_pos)?;
    a.ldr_x(X0, X19, INST_SQES_PTR_OFF as u32);
    a.ldr_x(X1, X19, INST_SQES_SZ_OFF as u32);
    a.movz(X8, A64_SYS_MUNMAP, 0);
    a.svc0();
    a.ldr_x(X0, X19, INST_SQ_RING_PTR_OFF as u32);
    a.ldr_x(X1, X19, INST_SQ_RING_SZ_OFF as u32);
    a.movz(X8, A64_SYS_MUNMAP, 0);
    a.svc0();
    a.ldrsw(X0, X19, INST_RING_FD_OFF as u32);
    a.movz(X8, A64_SYS_CLOSE, 0);
    a.svc0();
    a.mov_x(X0, X19);
    a.mov_imm64(X1, u64::from(INST_MMAP_BYTES));
    a.movz(X8, A64_SYS_MUNMAP, 0);
    a.svc0();
    a.movz(X0, 1, 0);
    let cl_r2 = a.b_fwd();

    let cl_z_pos = a.pos();
    a.patch_all_cond(&[cl_z1, cl_z2, cl_z3], cl_z_pos)?;
    a.movz(X0, 0, 0);
    let cl_ret = a.pos();
    a.patch_b(cl_r1, cl_ret)?;
    a.patch_b(cl_r2, cl_ret)?;
    a.restore_callee();
    a.ret();

    let cl_f0_pos = a.pos();
    a.patch_cond(cl_f0, cl_f0_pos)?;
    a.movz(X0, 0, 0);
    a.ret();

    Ok(close)
}
