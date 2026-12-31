//! Linux `io_uring` batched/fixed-buffer runtime backend for `x86_64` and `AArch64` AOT binaries.
//!
//! Hidden completely beneath Rul's existing networking syscalls (`SysEpollCreate`, `SysEpollCtl`,
//! `SysEpollWait`, `SysRead`, `SysWrite`, `SysClose`, `SysExit`) with zero new opcodes, zero `.rl`
//! format changes, zero verifier changes, and automatic fail-safe fallback to standard `epoll`
//! whenever `RUL_IO_URING=0|off|false` is set or kernel setup fails (`-EPERM`, `-ENOSYS`, missing
//! `IORING_FEAT_SINGLE_MMAP | IORING_FEAT_EXT_ARG`, or restricted sandbox/seccomp).

use crate::aot::{
    AotError, SC_INIT_RSP_OFF, SC_SHARED_ZERO_ARGC_OFF, SC_VDSO_CLOCK_GETTIME_OFF, SC_VFD_BASE_OFF,
};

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
const IORING_SETUP_COOP_TASKRUN: u32 = 1 << 8;
const IORING_SETUP_TASKRUN_FLAG: u32 = 1 << 9;
const IORING_SETUP_SINGLE_ISSUER: u32 = 1 << 12;
/// Single-threaded Tier-1 `io_uring_setup` flags (falls back to `IORING_SETUP_CQSIZE` on `-EINVAL`).
/// `COOP_TASKRUN` suppresses remote-CPU IPIs while still draining `READ_FIXED` task_work on
/// syscall exit, keeping `c=64` at `<= 0.016` syscalls/req (vs `0.025` under `DEFER_TASKRUN`).
const IORING_SETUP_FAST_FLAGS: u32 =
    IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_COOP_TASKRUN | IORING_SETUP_TASKRUN_FLAG;
const IORING_SQ_CQ_OVERFLOW: u32 = 1 << 1;
const IORING_SQ_TASKRUN: u32 = 1 << 2;
/// `sq_ring->flags` bits indicating kernel `io_uring_enter(..., GETEVENTS)` is needed to publish CQEs.
const IORING_SQ_NEEDS_ENTER_MASK: u32 = IORING_SQ_CQ_OVERFLOW | IORING_SQ_TASKRUN;
const IORING_FEAT_SINGLE_MMAP: u32 = 1 << 0;
const IORING_FEAT_EXT_ARG: u32 = 1 << 8;
const IORING_FEAT_REQUIRED: u32 = IORING_FEAT_SINGLE_MMAP | IORING_FEAT_EXT_ARG;
const IORING_ENTER_GETEVENTS: u32 = 1 << 0;
const IORING_ENTER_EXT_ARG: u32 = 1 << 3;
const IORING_REGISTER_BUFFERS: u32 = 0;
/// `io_uring_register` opcode that registers a provided buffer ring (Linux 5.19+).
const IORING_REGISTER_PBUF_RING: u32 = 22;
/// First 4 bytes of a multishot receive SQE: `opcode = IORING_OP_RECV`,
/// `flags = IOSQE_BUFFER_SELECT` (1 << 5), `ioprio = IORING_RECV_MULTISHOT` (1 << 1).
const IORING_SQE_RECV_MULTISHOT_HEAD: u32 = IORING_OP_RECV as u32 | (0x20 << 8) | (2 << 16);
/// `cqe.flags`: bits 16..32 carry the id of the provided buffer the kernel filled.
const IORING_CQE_F_BUFFER: u32 = 1 << 0;
/// `cqe.flags`: the multishot request stays armed and will post more CQEs.
const IORING_CQE_F_MORE: u32 = 1 << 1;

const IORING_OFF_SQ_RING: u64 = 0;
const IORING_OFF_SQES: u64 = 0x1000_0000;

const IORING_OP_NOP: u8 = 0;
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
/// Max active buffered client sockets eligible for zero-copy optimistic `SYS_sendto`
/// (above this threshold, writes batch into `IORING_OP_SEND` keeping `c=64` <= 0.02 enters/req).
const IORING_LOW_C_SENDTO_MAX_FDS: u32 = 2;

// Shared VFD header fields stored in the unused `vfd_table[0..3]` slots (24 bytes at `[vfd_base + 0..24)`):
pub(crate) const VFD_HDR_GLOBAL_PTR_OFF: i32 = 0; // u64 *IoUringGlobal (0 until first io_uring epfd)
const VFD_HDR_GLOBAL_LOCK_OFF: i32 = 8; // u32 spinlock for lazy IoUringGlobal creation
const VFD_HDR_ENV_STATE_OFF: i32 = 12; // u32: 0=unprobed, else ENV_STATE_* parsed from RUL_IO_URING
const VFD_HDR_WR_PENDING_OFF: i32 = 16; // u32 atomic count of unsubmitted SEND SQEs across all rings

// `IoUringGlobal` layout (16 KiB, MADV_NOHUGEPAGE):
// Unused slots `ep_inst[0..3]` (`0..24`, since guest epfd VFD >= 3) store table lock & active-epfd metadata.
pub(crate) const GLOBAL_MMAP_BYTES: u32 = 16384;
const GLOBAL_TABLE_LOCK_OFF: i32 = 0; // u32 spinlock protecting ep_inst[], fd_owner[], active_* & refcnt inc
const GLOBAL_ACTIVE_EP_CNT_OFF: i32 = 4; // u32 count of live io_uring epfd instances
const GLOBAL_ACTIVE_BM_LO_OFF: i32 = 8; // u64 bitmap of live epfds in 0..64 (O(1) single/few-epfd scan)
const GLOBAL_ACTIVE_HI_CNT_OFF: i32 = 16; // u32 count of live epfds >= 64
const GLOBAL_EP_INST_OFF: i32 = 0; // [u64; 1024] epfd (3..1023) -> *IoUringInst
const GLOBAL_FD_OWNER_OFF: i32 = 8192; // [u64; 1024] target vfd (3..1023) -> *IoUringInst

// `IoUringInst` layout (1,122,304 bytes = 0x112000, MADV_NOHUGEPAGE):
pub(crate) const INST_RING_FD_OFF: i32 = 0; // i32
const INST_LOCK_OFF: i32 = 4; // u32 spinlock
const INST_SQ_RING_PTR_OFF: i32 = 8; // u64
const INST_SQ_RING_SZ_OFF: i32 = 16; // u64
const INST_SQES_PTR_OFF: i32 = 24; // u64
const INST_SQES_SZ_OFF: i32 = 32; // u64
const INST_SQ_HEAD_PTR_OFF: i32 = 40; // u64
const INST_SQ_TAIL_PTR_OFF: i32 = 48; // u64
pub(crate) const INST_SQ_MASK_OFF: i32 = 56; // u32
const INST_SQ_ENTRIES_OFF: i32 = 60; // u32
const INST_SQ_ARRAY_PTR_OFF: i32 = 64; // u64
const INST_CQ_HEAD_PTR_OFF: i32 = 72; // u64
const INST_CQ_TAIL_PTR_OFF: i32 = 80; // u64
pub(crate) const INST_CQ_MASK_OFF: i32 = 88; // u32
const INST_CQ_ENTRIES_OFF: i32 = 92; // u32
const INST_CQES_PTR_OFF: i32 = 96; // u64
const INST_SQ_PENDING_OFF: i32 = 104; // u32
const INST_FEATURES_OFF: i32 = 108; // u32
const INST_RD_FREE_BM0_OFF: i32 = 112; // u64
const INST_RD_FREE_BM1_OFF: i32 = 120; // u64
const INST_WR_FREE_BM0_OFF: i32 = 128; // u64
const INST_WR_FREE_BM1_OFF: i32 = 136; // u64
const INST_RD_MODE_OFF: i32 = 144; // u32: RD_MODE_* receive tier chosen by IoUringCreate
const INST_TOTAL_INFLIGHT_OFF: i32 = 148; // u32
const INST_READY_HEAD_OFF: i32 = 152; // u32
const INST_READY_TAIL_OFF: i32 = 156; // u32
const INST_REARM_HEAD_OFF: i32 = 160; // u32
const INST_REARM_TAIL_OFF: i32 = 164; // u32
const INST_GEN_COUNTER_OFF: i32 = 168; // u32
const INST_WR_PENDING_OFF: i32 = 172; // u32
const INST_PBUF_TAIL_OFF: i32 = 176; // u32: private tail of the provided buffer ring (low 16 bits published)
const INST_SQ_TAIL_SHADOW_OFF: i32 = 180; // u32
const INST_AUX_EPFD_OFF: i32 = 184; // i32 (-1 = uncreated, >= 3 = lazy aux epoll fd)
const INST_AUX_POLL_INFLIGHT_OFF: i32 = 188; // u32 (0/1: POLL_ADD(aux_epfd, POLLIN) inflight)
const INST_AUX_COUNT_OFF: i32 = 192; // u32 (active FDF_AUX_REGISTERED members in aux_epfd)
const INST_REFCNT_OFF: i32 = 196; // u32 atomic reference count (initialized to 1; 1->0 frees inst)
const INST_CLOSING_OFF: i32 = 200; // u32 (0 = live, 1 = closing)
const INST_PBUF_COUNT_OFF: i32 = 204; // u32: receive buffers handed to the ring so far (0..=128)
const INST_SQ_FLAGS_PTR_OFF: i32 = 208; // u64: sq_ring_ptr + sq_off.flags (56)
const INST_LAST_WAIT_EVENTS_OFF: i32 = 216; // u32: events delivered in previous IoUringWait
const INST_ACTIVE_BUF_FDS_OFF: i32 = 220; // u32: active registered FDF_CAN_BUF_IO sockets
const INST_SETUP_FLAGS_OFF: i32 = 224; // u32: io_uring_setup flags accepted by kernel
const INST_IOVEC_OFF: i32 = 232; // 16B iovec scratch during setup
const INST_PARAMS_OFF: i32 = 256; // 128B io_uring_params scratch during setup
const INST_PBUF_REG_OFF: i32 = 384; // 40B io_uring_buf_reg scratch during setup (384..424)
pub(crate) const INST_SPIN_NEED_OFF: i32 = 432; // u32: short waits in a row required before polling, 0 = never poll
pub(crate) const INST_SPIN_STREAK_OFF: i32 = 436; // u32: short blocking waits seen in a row
const INST_SPIN_T0_OFF: i32 = 440; // u32: low TSC half | 1 when a timed wait started, 0 = not timed
const INST_AUX_CTL_EV_OFF: i32 = 496; // 16B single epoll_event scratch for aux_sync_fd (496..512)
const INST_AUX_EV_BUF_OFF: i32 = 512; // 256B scratch for 16 epoll_event structs (512..768)

const INST_BID_NEXT_OFF: i32 = 768; // [u16; 128]: next buffer id of the same socket (0xFFFF = none)
const INST_BID_LEN_OFF: i32 = 1024; // [u16; 128]: byte count of a chained (non-head) buffer
const INST_READY_Q_OFF: i32 = 2048; // [u16; 1024] = 2048B (2048..4096)
const INST_REARM_Q_OFF: i32 = 4096; // [u16; 1024] = 2048B (4096..6144)
const INST_ENTRIES_OFF: i32 = 8192; // [FdEntry; 1024] = 65536B (8192..73728)
const INST_RD_POOL_OFF: i32 = 73728; // 512 KiB (0x12000..0x92000)
const INST_WR_POOL_OFF: i32 = 598016; // 512 KiB (0x92000..0x112000)
const INST_PBUF_RING_OFF: i32 = 1_122_304; // 0x112000: 128 x 16B io_uring_buf entries (own page)
pub(crate) const INST_MMAP_BYTES: u32 = 1_126_400; // 0x113000 (~1.07 MiB)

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
const FDE_RD_TAIL_OFF: i32 = 44; // u16: last buffer id of the multishot chain (valid while rd_len > 0)
/// u16: send-buffer space, in `1 << SEND_CREDIT_SHIFT` byte units, that the kernel is still
/// guaranteed to accept for this socket. A write is only acknowledged before its `SEND` completes
/// after its cost is debited here, so that the bytes cannot be lost by a short or refused send.
const FDE_CREDIT_OFF: i32 = 46;
const SEND_CREDIT_SHIFT: u8 = 6;
/// Send-buffer space charged for one staged write of `len` bytes: `2 * len` plus the kernel's
/// per-segment overhead.
const SEND_CREDIT_OVERHEAD: u32 = 2304;
/// Rounds the cost of a staged write up to whole credit units.
const SEND_CREDIT_BIAS: u32 = SEND_CREDIT_OVERHEAD + (1 << SEND_CREDIT_SHIFT) - 1;
const SOL_SOCKET: u32 = 1;
const SO_SNDBUF: u32 = 7;
const SO_MEMINFO: u32 = 55;
/// `SO_MEMINFO` fills nine `u32` counters.
const SK_MEMINFO_BYTES: u32 = 36;
const SK_MEMINFO_WMEM_ALLOC: i32 = 2 * 4;
const SK_MEMINFO_SNDBUF: i32 = 3 * 4;
const SK_MEMINFO_WMEM_QUEUED: i32 = 5 * 4;
const IPPROTO_TCP: u32 = 6;
const TCP_NOTSENT_LOWAT: u32 = 25;
const SO_BUF_LOCK: u32 = 72;
/// Ceiling on the send buffer that credit is computed from. Just below twice the kernel's
/// long-standing default `net.core.wmem_max`, so `send_staged` can always set `SO_SNDBUF`
/// above the queue of a socket that still has staged bytes.
const SEND_CREDIT_SNDBUF_CAP: u32 = 409_600;
/// Consecutive refusals after which `send_staged` gives up and reports the bytes as lost.
const SEND_REFUSAL_LIMIT: u32 = 16;
/// `IoUringClose` result bit: the ring descriptor is owned by the instance release, the caller
/// must not close it.
pub(crate) const IOURING_CLOSE_SKIP_OS: u8 = 1;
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
const FDF_AUX_POLL_IN: u32 = 1 << 14;
const FDF_AUX_REGISTERED: u32 = 1 << 15;
const FDF_ANY_INFLIGHT: u32 =
    FDF_RD_INFLIGHT | FDF_WR_INFLIGHT | FDF_POLL_IN_INFLIGHT | FDF_POLL_OUT_INFLIGHT;

// `user_data` operation kind tags (bits 16..23):
const UD_OP_READ: u32 = 1;
const UD_OP_WRITE: u32 = 2;
const UD_OP_POLL_IN: u32 = 3;
const UD_OP_POLL_OUT: u32 = 4;
const UD_OP_CANCEL: u32 = 5;
const UD_OP_AUX_EPOLL: u32 = 6;
const UD_OP_RECV_MS: u32 = 7;

/// Receive tiers stored at `INST_RD_MODE_OFF`. Tier 1 is only reachable from single-threaded
/// `x86_64` programs whose ring accepted `IORING_SETUP_FAST_FLAGS`; every other ring (and any
/// kernel that rejects the registration) uses the one-shot tiers below it.
const RD_MODE_READ_FIXED: u32 = 1;
const RD_MODE_MULTISHOT: u32 = 2;

/// Values cached at `VFD_HDR_ENV_STATE_OFF` after parsing `RUL_IO_URING`.
const ENV_STATE_ENABLED: u32 = 1;
const ENV_STATE_DISABLED: u32 = 2;
/// `RUL_IO_URING=oneshot`: skip multishot, start at `READ_FIXED`.
const ENV_STATE_ONESHOT: u32 = 3;
/// `RUL_IO_URING=recv`: skip multishot and `READ_FIXED`, use one-shot `RECV`.
const ENV_STATE_RECV: u32 = 4;
/// `RUL_IO_URING=nospin`: the default tiers, but a wait never polls before it sleeps.
const ENV_STATE_NOSPIN: u32 = 5;

/// Longest poll before a blocking wait, and the longest wait that counts as short, in TSC ticks
/// (10 to 20 us on 2 to 4 GHz parts). See `emit_x64_spin_wait`.
const SPIN_TICKS: u32 = 40_000;
/// Bound on poll rounds that holds even if the TSC stands still.
const SPIN_MAX_ROUNDS: u32 = 2048;
/// Consecutive short waits required before polling: at first, and at most after misses.
pub(crate) const SPIN_NEED_MIN: u32 = 8;
pub(crate) const SPIN_NEED_MAX: u32 = 128;

/// Provided buffer ring entries (power of two); one buffer per 4 KiB read pool slot.
const IORING_PBUF_ENTRIES: u32 = 128;
/// Buffers provided when the ring is created; each buffered socket adds one more. Keeping the
/// circulating set close to the number of sockets keeps the read pool cache- and RSS-compact.
const IORING_PBUF_INITIAL: u32 = 4;
/// End-of-chain marker in `INST_BID_NEXT_OFF`.
const BID_NONE: u32 = 0xFFFF;

const VFD_KIND_MASK: u32 = 0x0F;
const VFD_KIND_SOCKET: u32 = 2;
const VFD_KIND_EPOLL: u32 = 3;
const VFD_KIND_EVENTFD: u32 = 4;
const VFD_SOCK_DGRAM: u32 = 0x80;

// Compile-time layout sanity proofs
const _IO_URING_LAYOUT_PROOF: [(); 1] = [(); (INST_SETUP_FLAGS_OFF + 4 <= INST_IOVEC_OFF
    && INST_PARAMS_OFF + 128 <= INST_AUX_CTL_EV_OFF
    && INST_AUX_CTL_EV_OFF + 16 == INST_AUX_EV_BUF_OFF
    && INST_PBUF_TAIL_OFF + 4 == INST_SQ_TAIL_SHADOW_OFF
    && INST_CLOSING_OFF + 4 == INST_PBUF_COUNT_OFF
    && INST_PBUF_COUNT_OFF + 4 == INST_SQ_FLAGS_PTR_OFF
    && INST_PARAMS_OFF + 128 <= INST_PBUF_REG_OFF
    && INST_PBUF_REG_OFF + 40 <= INST_SPIN_NEED_OFF
    && INST_SPIN_T0_OFF + 4 <= INST_AUX_CTL_EV_OFF
    && SPIN_NEED_MIN > 0
    && INST_AUX_EV_BUF_OFF + 256 <= INST_BID_NEXT_OFF
    && INST_BID_NEXT_OFF + 2 * IORING_PBUF_ENTRIES as i32 <= INST_BID_LEN_OFF
    && INST_BID_LEN_OFF + 2 * IORING_PBUF_ENTRIES as i32 <= INST_READY_Q_OFF
    && FDE_WR_ERR_OFF + 4 <= FDE_RD_TAIL_OFF
    && FDE_RD_TAIL_OFF + 2 <= FDE_CREDIT_OFF
    && FDE_CREDIT_OFF + 2 <= FDE_RD_UD_GEN_OFF
    && INST_READY_Q_OFF + 2048 == INST_REARM_Q_OFF
    && INST_REARM_Q_OFF + 2048 <= INST_ENTRIES_OFF
    && INST_ENTRIES_OFF + 1024 * 64 == INST_RD_POOL_OFF
    && INST_RD_POOL_OFF + IORING_RD_POOL_BYTES as i32 == INST_WR_POOL_OFF
    && INST_WR_POOL_OFF + (128 * IORING_SLOT_BYTES) as i32 == INST_PBUF_RING_OFF
    && IORING_PBUF_ENTRIES * IORING_SLOT_BYTES == IORING_RD_POOL_BYTES
    && IORING_PBUF_ENTRIES * 16 <= 4096
    && INST_PBUF_RING_OFF + 4096 == INST_MMAP_BYTES as i32
    && (INST_PBUF_RING_OFF & 4095) == 0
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

    /// `edx:eax = TSC`.
    #[inline]
    fn rdtsc(&mut self) {
        self.code.extend_from_slice(&[0x0F, 0x31]);
    }

    #[inline]
    fn mov_mr8(&mut self, base: u8, disp: i32, src: u8) {
        if src >= 4 || base >= 8 {
            self.code.push(0x40 | ((src >> 3) << 2) | (base >> 3));
        }
        self.code.push(0x88);
        self.modrm_mem(src, base, disp);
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

    fn call_r(&mut self, reg: u8) {
        if reg >= 8 {
            self.code.push(0x41);
        }
        self.code.extend_from_slice(&[0xFF, 0xD0 | (reg & 7)]);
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
        self.alu64_ri(7, RAX, -4095); // cmp rax, -4095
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

/// Provided-buffer-ring helper offsets, emitted for single-threaded programs only.
#[derive(Clone, Copy)]
struct X64PbufHelpers {
    /// Returns buffer `rdi` to the kernel (no syscall).
    recycle: usize,
    /// Hands one more never-used buffer to the kernel while fewer than 128 circulate.
    provide: usize,
    /// Bounded poll before a blocking wait, see `emit_x64_spin_wait`.
    spin_wait: usize,
}

/// Core ring & bitmap helper offsets inside the x86_64 `io_uring` bundle.
struct X64CoreHelpers {
    lock_inst: usize,
    unlock_inst: usize,
    flush_sq: usize,
    flush_sq_or_taskrun: usize,
    fast_memcpy: usize,
    alloc_sqe: usize,
    enqueue_ready: usize,
    enqueue_rearm: usize,
    alloc_rd_slot: usize,
    free_rd_slot: usize,
    alloc_wr_slot: usize,
    free_wr_slot: usize,
    lock_global_tbl: usize,
    unlock_global_tbl: usize,
    acquire_inst_ep: usize,
    acquire_inst_fd: usize,
    release_inst: usize,
    aux_sync_fd: usize,
    mono_now_ns: usize,
    pbuf: Option<X64PbufHelpers>,
}

/// Internal helper offsets inside the x86_64 `io_uring` bundle.
struct X64Helpers {
    lock_inst: usize,
    unlock_inst: usize,
    flush_sq: usize,
    flush_sq_or_taskrun: usize,
    fast_memcpy: usize,
    alloc_sqe: usize,
    enqueue_ready: usize,
    enqueue_rearm: usize,
    free_rd_slot: usize,
    alloc_wr_slot: usize,
    free_wr_slot: usize,
    lock_global_tbl: usize,
    unlock_global_tbl: usize,
    acquire_inst_ep: usize,
    acquire_inst_fd: usize,
    release_inst: usize,
    aux_sync_fd: usize,
    mono_now_ns: usize,
    pbuf: Option<X64PbufHelpers>,
    queue_poll_in: usize,
    queue_poll_out: usize,
    queue_read: usize,
    queue_send: usize,
    reap_cqes: usize,
    cancel_and_drain: usize,
    probe_env: usize,
    flush_all: usize,
    send_staged: usize,
}

/// Emits the complete Linux `x86_64` `io_uring` runtime helper bundle into `code`
/// and returns the entry offsets of the 7 public hooks.
///
/// When `single_threaded` is `true` (`!has_task_spawn_or_join && !shared_lib`),
/// atomic `lock` spinlocks and per-call refcount churn are elided, and Tier-1
/// `IORING_SETUP_SINGLE_ISSUER` + `TASKRUN` flags are attempted with 3-tier fallback.
pub(crate) fn emit_x86_64_io_uring_bundle(
    code: &mut Vec<u8>,
    single_threaded: bool,
) -> Result<IoUringStubOffsets, AotError> {
    let mut a = X64Buf::new(code);
    let c = emit_x64_core_helpers(&mut a, single_threaded)?;
    let (queue_poll_in, queue_poll_out, queue_read, queue_send) =
        emit_x64_op_helpers(&mut a, &c, single_threaded)?;
    let ops = X64QueueOps {
        poll_in: queue_poll_in,
        poll_out: queue_poll_out,
        read: queue_read,
        send: queue_send,
    };
    let reap_cqes = emit_x64_reap_cqes(&mut a, &c, &ops)?;
    let (cancel_and_drain, probe_env, flush_all) =
        emit_x64_cancel_env_flush(&mut a, &c, reap_cqes, single_threaded)?;
    let (send_staged, exit_drain) =
        emit_x64_staged_drain(&mut a, &c, flush_all, cancel_and_drain, single_threaded)?;
    let h = X64Helpers {
        lock_inst: c.lock_inst,
        unlock_inst: c.unlock_inst,
        flush_sq: c.flush_sq,
        flush_sq_or_taskrun: c.flush_sq_or_taskrun,
        fast_memcpy: c.fast_memcpy,
        alloc_sqe: c.alloc_sqe,
        enqueue_ready: c.enqueue_ready,
        enqueue_rearm: c.enqueue_rearm,
        free_rd_slot: c.free_rd_slot,
        alloc_wr_slot: c.alloc_wr_slot,
        free_wr_slot: c.free_wr_slot,
        lock_global_tbl: c.lock_global_tbl,
        unlock_global_tbl: c.unlock_global_tbl,
        acquire_inst_ep: c.acquire_inst_ep,
        acquire_inst_fd: c.acquire_inst_fd,
        release_inst: c.release_inst,
        aux_sync_fd: c.aux_sync_fd,
        mono_now_ns: c.mono_now_ns,
        pbuf: c.pbuf,
        queue_poll_in,
        queue_poll_out,
        queue_read,
        queue_send,
        reap_cqes,
        cancel_and_drain,
        probe_env,
        flush_all,
        send_staged,
    };
    let create = emit_x64_stub_create(&mut a, &h, single_threaded)?;
    let ctl = emit_x64_stub_ctl(&mut a, &h, single_threaded)?;
    let wait = emit_x64_stub_wait(&mut a, &h, single_threaded)?;
    let read = emit_x64_stub_read(&mut a, &h, single_threaded)?;
    let write = emit_x64_stub_write(&mut a, &h, single_threaded)?;
    let close = emit_x64_stub_close(&mut a, &h, single_threaded)?;
    Ok(IoUringStubOffsets {
        create,
        ctl,
        wait,
        read,
        write,
        close,
        flush_all: exit_drain,
    })
}

fn emit_x64_core_helpers(
    a: &mut X64Buf<'_>,
    single_threaded: bool,
) -> Result<X64CoreHelpers, AotError> {
    // Helper 1 & 2: lock_inst / unlock_inst (elided in single_threaded mode)
    let (lock_inst, unlock_inst) = if single_threaded {
        let p = a.pos();
        a.ret();
        (p, p)
    } else {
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

        a.align16();
        let unlock_inst = a.pos();
        a.mov_mi32(RBX, INST_LOCK_OFF, 0);
        a.ret();
        (lock_inst, unlock_inst)
    };

    // ---------------------------------------------------------------------
    // Helper 3: flush_sq / flush_sq_or_taskrun (rbx = inst, r15 = meta; caller holds inst.lock).
    // `flush_sq` submits all `sq_pending` SQEs with `min_complete = 0`, `IORING_ENTER_GETEVENTS`.
    // `flush_sq_or_taskrun` also enters the kernel with `to_submit = 0` when `sq_ring->flags`
    // has `IORING_SQ_TASKRUN | IORING_SQ_CQ_OVERFLOW` set (required by COOP/DEFER_TASKRUN).
    // Preserves rbx, rbp, r12..r15, rdi, rsi, rdx, r8, r9, r10.
    // ---------------------------------------------------------------------
    a.align16();
    let flush_sq_or_taskrun = a.pos();
    a.mov_rm32(RAX, RBX, INST_SQ_PENDING_OFF);
    a.alu32_rr(0x85, RAX, RAX);
    let fl_tr_do = a.jcc_fwd(Jcc::Jne);
    a.mov_rm64(RCX, RBX, INST_SQ_FLAGS_PTR_OFF);
    a.mov_rm32(RCX, RCX, 0);
    a.test32_ri(RCX, IORING_SQ_NEEDS_ENTER_MASK);
    let fl_tr_none = a.jcc_fwd(Jcc::Je);
    let fl_tr_enter = a.jmp_fwd();

    a.align16();
    let flush_sq = a.pos();
    a.mov_rm32(RAX, RBX, INST_SQ_PENDING_OFF);
    a.alu32_rr(0x85, RAX, RAX);
    let fl_none = a.jcc_fwd(Jcc::Je);
    let fl_do_pos = a.pos();
    a.patch(fl_tr_do, fl_do_pos)?;
    a.patch(fl_tr_enter, fl_do_pos)?;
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
    if single_threaded {
        a.mov_rm32(R8, RDX, VFD_HDR_WR_PENDING_OFF);
        a.alu32_rr(0x29, R8, RCX);
        a.mov_mr32(RDX, VFD_HDR_WR_PENDING_OFF, R8);
    } else {
        a.xor_rr32(R8, R8);
        a.alu32_rr(0x29, R8, RCX); // r8d = -wr_pending
        a.lock_xadd32(RDX, VFD_HDR_WR_PENDING_OFF, R8);
    }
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
    a.patch(fl_tr_none, fl_done)?;
    a.ret();

    // ---------------------------------------------------------------------
    // Helper 3b: fast_memcpy (rdi = dst, rsi = src, rcx = len <= 4096).
    // 16B/8B/4B/2B/1B non-overlapping GPR copy avoiding microcode `rep movsb` startup
    // latency on small HTTP buffers. Clobbers ONLY rdi, rsi, rcx, rax, r11; preserves
    // rbx, rbp, rdx, r8..r15 so ST fast-paths need minimal callee-saved spills.
    // ---------------------------------------------------------------------
    a.align16();
    let fast_memcpy = a.pos();
    a.alu64_ri(7, RCX, 16);
    let mc_lt16 = a.jcc_fwd(Jcc::Jb);
    let mc_lp16 = a.pos();
    a.mov_rm64(RAX, RSI, 0);
    a.mov_rm64(R11, RSI, 8);
    a.mov_mr64(RDI, 0, RAX);
    a.mov_mr64(RDI, 8, R11);
    a.alu64_ri(0, RSI, 16);
    a.alu64_ri(0, RDI, 16);
    a.alu64_ri(5, RCX, 16);
    a.alu64_ri(7, RCX, 16);
    a.jcc_to(Jcc::Jae, mc_lp16)?;
    let mc_lt16_pos = a.pos();
    a.patch(mc_lt16, mc_lt16_pos)?;
    a.alu64_ri(7, RCX, 8);
    let mc_lt8 = a.jcc_fwd(Jcc::Jb);
    a.mov_rm64(RAX, RSI, 0);
    a.mov_mr64(RDI, 0, RAX);
    a.alu64_ri(0, RSI, 8);
    a.alu64_ri(0, RDI, 8);
    a.alu64_ri(5, RCX, 8);
    let mc_lt8_pos = a.pos();
    a.patch(mc_lt8, mc_lt8_pos)?;
    a.alu64_ri(7, RCX, 4);
    let mc_lt4 = a.jcc_fwd(Jcc::Jb);
    a.mov_rm32(RAX, RSI, 0);
    a.mov_mr32(RDI, 0, RAX);
    a.alu64_ri(0, RSI, 4);
    a.alu64_ri(0, RDI, 4);
    a.alu64_ri(5, RCX, 4);
    let mc_lt4_pos = a.pos();
    a.patch(mc_lt4, mc_lt4_pos)?;
    a.alu64_ri(7, RCX, 2);
    let mc_lt2 = a.jcc_fwd(Jcc::Jb);
    a.movzx_rm16(RAX, RSI, 0);
    a.mov_mr16(RDI, 0, RAX);
    a.alu64_ri(0, RSI, 2);
    a.alu64_ri(0, RDI, 2);
    a.alu64_ri(5, RCX, 2);
    let mc_lt2_pos = a.pos();
    a.patch(mc_lt2, mc_lt2_pos)?;
    a.alu64_rr(0x85, RCX, RCX);
    let mc_done = a.jcc_fwd(Jcc::Je);
    a.movzx_rm8(RAX, RSI, 0);
    a.mov_mr8(RDI, 0, RAX);
    let mc_done_pos = a.pos();
    a.patch(mc_done, mc_done_pos)?;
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
    // Helper 7 & 9: alloc_rd_slot / alloc_wr_slot (rbx = inst) -> rax = 0..127 or -1. Clobbers rcx.
    // ---------------------------------------------------------------------
    let alloc_rd_slot = a.pos();
    a.lea_disp(RAX, RBX, INST_RD_FREE_BM0_OFF);
    let alloc_slot_jmp = a.jmp_fwd();
    let alloc_wr_slot = a.pos();
    a.lea_disp(RAX, RBX, INST_WR_FREE_BM0_OFF);
    let alloc_slot_common = a.pos();
    a.patch(alloc_slot_jmp, alloc_slot_common)?;
    a.mov_rm64(RCX, RAX, 0);
    a.alu64_rr(0x85, RCX, RCX);
    let sl_try1 = a.jcc_fwd(Jcc::Je);
    a.bsf64(RCX, RCX);
    a.btr64_mr(RAX, 0, RCX);
    a.mov_rr(RAX, RCX);
    a.ret();
    let sl_try1_pos = a.pos();
    a.patch(sl_try1, sl_try1_pos)?;
    a.mov_rm64(RCX, RAX, 8);
    a.alu64_rr(0x85, RCX, RCX);
    let sl_full = a.jcc_fwd(Jcc::Je);
    a.bsf64(RCX, RCX);
    a.btr64_mr(RAX, 8, RCX);
    a.mov_rr(RAX, RCX);
    a.alu64_ri(0, RAX, 64);
    a.ret();
    let sl_full_pos = a.pos();
    a.patch(sl_full, sl_full_pos)?;
    a.mov_ri64(RAX, u64::MAX);
    a.ret();

    // ---------------------------------------------------------------------
    // Helper 8 & 10: free_rd_slot / free_wr_slot (rbx = inst, rdi = slot i64; no-op if <0 or >=128).
    // Uses x86_64 64-bit memory `bts [base], rdi` which indexes across the 128-bit bitmap directly.
    // Clobbers rax.
    // ---------------------------------------------------------------------
    let pbuf = if single_threaded {
        Some(emit_x64_pbuf_helpers(a)?)
    } else {
        None
    };
    let free_rd_slot = a.pos();
    if let Some(pb) = pbuf {
        emit_x64_free_bid_chain(a, pb)?;
    }
    a.lea_disp(RAX, RBX, INST_RD_FREE_BM0_OFF);
    let free_slot_jmp = a.jmp_fwd();
    let free_wr_slot = a.pos();
    a.lea_disp(RAX, RBX, INST_WR_FREE_BM0_OFF);
    let free_slot_common = a.pos();
    a.patch(free_slot_jmp, free_slot_common)?;
    a.alu64_rr(0x85, RDI, RDI);
    let fs_skip1 = a.jcc_fwd(Jcc::Js);
    a.alu64_ri(7, RDI, 128);
    let fs_skip2 = a.jcc_fwd(Jcc::Jae);
    a.bts64_mr(RAX, 0, RDI);
    let fs_done = a.pos();
    a.patch(fs_skip1, fs_done)?;
    a.patch(fs_skip2, fs_done)?;
    a.ret();

    let ra = emit_x64_ref_aux_helpers(a, alloc_sqe, single_threaded)?;

    Ok(X64CoreHelpers {
        lock_inst,
        unlock_inst,
        flush_sq,
        flush_sq_or_taskrun,
        fast_memcpy,
        alloc_sqe,
        enqueue_ready,
        enqueue_rearm,
        alloc_rd_slot,
        free_rd_slot,
        alloc_wr_slot,
        free_wr_slot,
        lock_global_tbl: ra.lock_global_tbl,
        unlock_global_tbl: ra.unlock_global_tbl,
        acquire_inst_ep: ra.acquire_inst_ep,
        acquire_inst_fd: ra.acquire_inst_fd,
        release_inst: ra.release_inst,
        aux_sync_fd: ra.aux_sync_fd,
        mono_now_ns: ra.mono_now_ns,
        pbuf,
    })
}

/// Emits the provided-buffer-ring helpers (`rbx = inst`).
///
/// * `recycle` (`rdi = bid`, 0..=127): writes one 16-byte `io_uring_buf` entry and publishes the
///   ring tail. Clobbers rax, rcx, rdx.
/// * `provide`: gives the kernel the next never-used read pool slot; no-op outside the multishot
///   tier or once all 128 circulate. Clobbers rax, rcx, rdx, rdi.
fn emit_x64_pbuf_helpers(a: &mut X64Buf<'_>) -> Result<X64PbufHelpers, AotError> {
    a.align16();
    let recycle = a.pos();
    a.mov_rm32(RAX, RBX, INST_PBUF_TAIL_OFF);
    a.mov_rr32(RCX, RAX);
    a.alu32_ri(4, RCX, (IORING_PBUF_ENTRIES - 1) as i32);
    a.shl64_ri(RCX, 4);
    a.lea_sib(RCX, RBX, RCX, 0, INST_PBUF_RING_OFF); // rcx = &ring[tail & 127]
    a.mov_rr(RDX, RDI);
    a.shl64_ri(RDX, IORING_SLOT_SHIFT);
    a.lea_sib(RDX, RBX, RDX, 0, INST_RD_POOL_OFF);
    a.mov_mr64(RCX, 0, RDX); // buf.addr
    a.mov_mi32(RCX, 8, IORING_SLOT_BYTES); // buf.len
                                           // buf.bid only: bytes 14..16 of entry 0 are the shared ring tail itself.
    a.mov_mr16(RCX, 12, RDI);
    a.alu32_ri(0, RAX, 1);
    a.mov_mr32(RBX, INST_PBUF_TAIL_OFF, RAX);
    a.mov_mr16(RBX, INST_PBUF_RING_OFF + 14, RAX); // store-release under x86 TSO
    a.ret();

    let provide = a.pos();
    a.mov_rm32(RAX, RBX, INST_RD_MODE_OFF);
    a.alu32_ri(7, RAX, RD_MODE_MULTISHOT as i32);
    let pv_skip1 = a.jcc_fwd(Jcc::Jne);
    a.mov_rm32(RDI, RBX, INST_PBUF_COUNT_OFF);
    a.alu32_ri(7, RDI, IORING_PBUF_ENTRIES as i32);
    let pv_skip2 = a.jcc_fwd(Jcc::Jae);
    a.mov_rr32(RAX, RDI);
    a.alu32_ri(0, RAX, 1);
    a.mov_mr32(RBX, INST_PBUF_COUNT_OFF, RAX);
    a.jmp_to(recycle)?;
    let pv_done = a.pos();
    a.patch(pv_skip1, pv_done)?;
    a.patch(pv_skip2, pv_done)?;
    a.ret();
    let spin_wait = emit_x64_spin_wait(a)?;
    Ok(X64PbufHelpers {
        recycle,
        provide,
        spin_wait,
    })
}

/// Emits the bounded poll that may precede a blocking `io_uring_enter` in the multishot tier.
///
/// Sleeping and waking up takes several microseconds, often longer than a fast peer needs to send
/// its next request. After `INST_SPIN_NEED` blocking waits in a row that each ended within
/// `SPIN_TICKS`, the next wait first polls the ring for up to `SPIN_TICKS`. A poll that finds
/// nothing doubles the number of short waits required before the next one, up to `SPIN_NEED_MAX`;
/// each successful poll lowers it by one. An idle or slow server therefore never polls, and a peer
/// that needs this very CPU to run loses next to nothing.
///
/// In: `rbx = inst`, `rdi = ring fd`, `rsi = 0` (nothing to submit). Out: `eax = 1` when the CQ
/// holds an entry, 0 when the caller has to block. Preserves rdi and rsi; clobbers rax, rcx, rdx,
/// rbp and r8..r11.
fn emit_x64_spin_wait(a: &mut X64Buf<'_>) -> Result<usize, AotError> {
    a.align16();
    let spin_wait = a.pos();
    a.mov_rm32(RDX, RBX, INST_SPIN_NEED_OFF);
    a.alu32_rr(0x85, RDX, RDX);
    let sw_off = a.jcc_fwd(Jcc::Je);
    a.mov_rm32(RCX, RBX, INST_SPIN_STREAK_OFF);
    a.alu32_rr(0x39, RCX, RDX);
    let sw_poll = a.jcc_fwd(Jcc::Jae);
    // Not yet: have `emit_x64_note_wait` time the blocking wait that follows
    a.rdtsc();
    a.alu32_ri(1, RAX, 1);
    a.mov_mr32(RBX, INST_SPIN_T0_OFF, RAX);
    let sw_off_pos = a.pos();
    a.patch(sw_off, sw_off_pos)?;
    a.xor_rr32(RAX, RAX);
    a.ret();

    let sw_poll_pos = a.pos();
    a.patch(sw_poll, sw_poll_pos)?;
    a.rdtsc();
    a.mov_rr32(RBP, RAX); // t0
    a.mov_ri32(RSI, SPIN_MAX_ROUNDS);
    let sw_lp = a.pos();
    a.alu32_ri(5, RSI, 1);
    let sw_miss_rounds = a.jcc_fwd(Jcc::Je);
    a.mov_rm64(RCX, RBX, INST_CQ_HEAD_PTR_OFF);
    a.mov_rm32(RCX, RCX, 0);
    a.mov_rm64(RAX, RBX, INST_CQ_TAIL_PTR_OFF);
    a.mov_rm32(RAX, RAX, 0);
    a.alu32_rr(0x39, RAX, RCX);
    let sw_hit = a.jcc_fwd(Jcc::Jne);
    a.mov_rm64(RAX, RBX, INST_SQ_FLAGS_PTR_OFF);
    a.mov_rm32(RAX, RAX, 0);
    a.test32_ri(RAX, IORING_SQ_NEEDS_ENTER_MASK);
    let sw_quiet = a.jcc_fwd(Jcc::Je);
    // COOP_TASKRUN: the completion is posted once this thread enters the kernel
    a.push(RSI);
    a.xor_rr32(RSI, RSI);
    a.xor_rr32(RDX, RDX);
    a.mov_ri32(R10, IORING_ENTER_GETEVENTS);
    a.xor_rr32(R8, R8);
    a.xor_rr32(R9, R9);
    a.mov_ri32(RAX, SYS_IO_URING_ENTER);
    a.syscall();
    a.pop(RSI);
    a.jmp_to(sw_lp)?;
    let sw_quiet_pos = a.pos();
    a.patch(sw_quiet, sw_quiet_pos)?;
    a.rdtsc();
    a.alu32_rr(0x29, RAX, RBP);
    a.alu32_ri(7, RAX, SPIN_TICKS as i32);
    let sw_miss_time = a.jcc_fwd(Jcc::Jae);
    a.pause();
    a.jmp_to(sw_lp)?;

    let sw_miss_pos = a.pos();
    a.patch_all(&[sw_miss_rounds, sw_miss_time], sw_miss_pos)?;
    a.xor_rr32(RSI, RSI);
    a.mov_mr32(RBX, INST_SPIN_STREAK_OFF, RSI);
    a.mov_rm32(RAX, RBX, INST_SPIN_NEED_OFF);
    a.alu32_rr(0x01, RAX, RAX);
    a.alu32_ri(7, RAX, SPIN_NEED_MAX as i32);
    let sw_need_ok = a.jcc_fwd(Jcc::Jbe);
    a.mov_ri32(RAX, SPIN_NEED_MAX);
    let sw_need_ok_pos = a.pos();
    a.patch(sw_need_ok, sw_need_ok_pos)?;
    a.mov_mr32(RBX, INST_SPIN_NEED_OFF, RAX);
    a.xor_rr32(RAX, RAX);
    a.ret();

    let sw_hit_pos = a.pos();
    a.patch(sw_hit, sw_hit_pos)?;
    a.xor_rr32(RSI, RSI);
    a.mov_rm32(RAX, RBX, INST_SPIN_NEED_OFF);
    a.alu32_ri(7, RAX, SPIN_NEED_MIN as i32);
    let sw_at_min = a.jcc_fwd(Jcc::Jbe);
    a.alu32_ri(5, RAX, 1);
    a.mov_mr32(RBX, INST_SPIN_NEED_OFF, RAX);
    let sw_at_min_pos = a.pos();
    a.patch(sw_at_min, sw_at_min_pos)?;
    a.mov_ri32(RAX, 1);
    a.ret();
    Ok(spin_wait)
}

/// After a blocking wait that `spin_wait` asked to time: counts it as short or restarts the count.
/// Clobbers rax, rcx, rdx and r9.
fn emit_x64_note_wait(a: &mut X64Buf<'_>) -> Result<(), AotError> {
    a.mov_rm32(R9, RBX, INST_SPIN_T0_OFF);
    a.alu32_rr(0x85, R9, R9);
    let nw_untimed = a.jcc_fwd(Jcc::Je);
    a.rdtsc();
    a.alu32_rr(0x29, RAX, R9);
    a.xor_rr32(RCX, RCX);
    a.mov_mr32(RBX, INST_SPIN_T0_OFF, RCX);
    a.alu32_ri(7, RAX, SPIN_TICKS as i32);
    let nw_long = a.jcc_fwd(Jcc::Jae);
    a.mov_rm32(RCX, RBX, INST_SPIN_STREAK_OFF);
    a.alu32_ri(0, RCX, 1);
    let nw_long_pos = a.pos();
    a.patch(nw_long, nw_long_pos)?;
    a.mov_mr32(RBX, INST_SPIN_STREAK_OFF, RCX);
    let nw_untimed_pos = a.pos();
    a.patch(nw_untimed, nw_untimed_pos)?;
    Ok(())
}

/// Emits the multishot prologue of `free_rd_slot` (`rbx = inst`, `rdi = head bid` or negative):
/// unlinks and recycles every buffer of the chain, then returns. In the one-shot tiers control
/// falls through to the bitmap path that follows. Clobbers rax, rdi.
fn emit_x64_free_bid_chain(a: &mut X64Buf<'_>, pb: X64PbufHelpers) -> Result<(), AotError> {
    a.mov_rm32(RAX, RBX, INST_RD_MODE_OFF);
    a.alu32_ri(7, RAX, RD_MODE_MULTISHOT as i32);
    let fc_oneshot = a.jcc_fwd(Jcc::Jne);
    for r in [RCX, RDX, RSI] {
        a.push(r);
    }
    let fc_lp = a.pos();
    // Unsigned compare also stops on -1 (no head) and on BID_NONE (end of chain).
    a.alu64_ri(7, RDI, IORING_PBUF_ENTRIES as i32);
    let fc_done = a.jcc_fwd(Jcc::Jae);
    a.movzx_rm16_sib(RSI, RBX, RDI, 1, INST_BID_NEXT_OFF);
    a.mov_ri32(RAX, BID_NONE);
    a.mov_mr16_sib(RBX, RDI, 1, INST_BID_NEXT_OFF, RAX);
    a.call_to(pb.recycle)?;
    a.mov_rr(RDI, RSI);
    a.jmp_to(fc_lp)?;
    let fc_done_pos = a.pos();
    a.patch(fc_done, fc_done_pos)?;
    for r in [RSI, RDX, RCX] {
        a.pop(r);
    }
    a.ret();
    let fc_oneshot_pos = a.pos();
    a.patch(fc_oneshot, fc_oneshot_pos)?;
    Ok(())
}

/// Shared refcount, aux-epoll, and monotonic clock helper offsets.
struct RefAuxHelpers {
    lock_global_tbl: usize,
    unlock_global_tbl: usize,
    acquire_inst_ep: usize,
    acquire_inst_fd: usize,
    release_inst: usize,
    aux_sync_fd: usize,
    mono_now_ns: usize,
}

fn emit_x64_ref_aux_helpers(
    a: &mut X64Buf<'_>,
    alloc_sqe: usize,
    single_threaded: bool,
) -> Result<RefAuxHelpers, AotError> {
    // Helpers 10a..10d: global table locks & refcnt acquires (elided in single_threaded mode)
    let (lock_global_tbl, unlock_global_tbl, acquire_inst_ep, acquire_inst_fd) = if single_threaded
    {
        let p = a.pos();
        a.ret();
        (p, p, p, p)
    } else {
        a.align16();
        let lock_global_tbl = a.pos();
        a.push(RDX);
        a.mov_ri32(RDX, 1);
        let gl_lp = a.pos();
        a.xor_rr32(RAX, RAX);
        a.lock_cmpxchg32(RDI, GLOBAL_TABLE_LOCK_OFF, RDX);
        let gl_ok = a.jcc_fwd(Jcc::Je);
        a.pause();
        a.jmp_to(gl_lp)?;
        let gl_ok_pos = a.pos();
        a.patch(gl_ok, gl_ok_pos)?;
        a.pop(RDX);
        a.ret();

        a.align16();
        let unlock_global_tbl = a.pos();
        a.mov_mi32(RDI, GLOBAL_TABLE_LOCK_OFF, 0);
        a.ret();

        a.align16();
        let acquire_inst_ep = a.pos();
        a.push(RDX);
        a.call_to(lock_global_tbl)?;
        a.mov_rm64_sib(RAX, RDI, RSI, 3, GLOBAL_EP_INST_OFF);
        a.alu64_rr(0x85, RAX, RAX);
        let aep_null = a.jcc_fwd(Jcc::Je);
        a.mov_ri32(RDX, 1);
        a.lock_xadd32(RAX, INST_REFCNT_OFF, RDX);
        let aep_null_pos = a.pos();
        a.patch(aep_null, aep_null_pos)?;
        a.call_to(unlock_global_tbl)?;
        a.pop(RDX);
        a.ret();

        a.align16();
        let acquire_inst_fd = a.pos();
        a.push(RDX);
        a.call_to(lock_global_tbl)?;
        a.mov_rm64_sib(RAX, RDI, RSI, 3, GLOBAL_FD_OWNER_OFF);
        a.alu64_rr(0x85, RAX, RAX);
        let afd_null = a.jcc_fwd(Jcc::Je);
        a.mov_ri32(RDX, 1);
        a.lock_xadd32(RAX, INST_REFCNT_OFF, RDX);
        let afd_null_pos = a.pos();
        a.patch(afd_null, afd_null_pos)?;
        a.call_to(unlock_global_tbl)?;
        a.pop(RDX);
        a.ret();

        (
            lock_global_tbl,
            unlock_global_tbl,
            acquire_inst_ep,
            acquire_inst_fd,
        )
    };

    // Helper 10e: release_inst (rbx = inst). Decrements inst.refcnt; on 1->0 frees all
    // ring resources & unmaps inst. Preserves rax (caller return value), rbp, r12..r15.
    let release_inst = a.pos();
    let rel_alive = if single_threaded {
        a.mov_rm32(RDX, RBX, INST_REFCNT_OFF);
        a.alu32_ri(5, RDX, 1);
        a.mov_mr32(RBX, INST_REFCNT_OFF, RDX);
        a.alu32_rr(0x85, RDX, RDX);
        a.jcc_fwd(Jcc::Jne)
    } else {
        a.mov_ri32(RDX, (-1_i32).cast_unsigned());
        a.lock_xadd32(RBX, INST_REFCNT_OFF, RDX);
        a.alu32_ri(7, RDX, 1);
        a.jcc_fwd(Jcc::Jne)
    };
    a.push(RAX);
    a.push(RCX);
    a.push(RDI);
    a.push(RSI);
    a.push(R11);
    a.movsx_rm32(RDI, RBX, INST_AUX_EPFD_OFF);
    a.alu64_rr(0x85, RDI, RDI);
    let rel_no_aux = a.jcc_fwd(Jcc::Js);
    a.mov_ri32(RAX, 3); // SYS_close(aux_epfd)
    a.syscall();
    let rel_no_aux_pos = a.pos();
    a.patch(rel_no_aux, rel_no_aux_pos)?;
    a.mov_rm64(RDI, RBX, INST_SQES_PTR_OFF);
    a.mov_rm64(RSI, RBX, INST_SQES_SZ_OFF);
    a.mov_ri32(RAX, 11); // SYS_munmap(sqes)
    a.syscall();
    a.mov_rm64(RDI, RBX, INST_SQ_RING_PTR_OFF);
    a.mov_rm64(RSI, RBX, INST_SQ_RING_SZ_OFF);
    a.mov_ri32(RAX, 11); // SYS_munmap(sq_ring)
    a.syscall();
    a.movsx_rm32(RDI, RBX, INST_RING_FD_OFF);
    a.mov_ri32(RAX, 3); // SYS_close(ring_fd)
    a.syscall();
    a.mov_rr(RDI, RBX);
    a.mov_ri32(RSI, INST_MMAP_BYTES);
    a.mov_ri32(RAX, 11); // SYS_munmap(inst)
    a.syscall();
    a.pop(R11);
    a.pop(RSI);
    a.pop(RDI);
    a.pop(RCX);
    a.pop(RAX);
    let rel_alive_pos = a.pos();
    a.patch(rel_alive, rel_alive_pos)?;
    a.ret();

    // Helper 10f: aux_sync_fd (rbx = inst, rdi = vfd, rsi = entry, r15 = meta; caller holds inst.lock).
    // Synchronizes `os_fd` membership in lazy `aux_epfd` from `FDF_AUX_POLL_IN | FDF_AUX_POLL_OUT`.
    // Relocates `aux_epfd >= 3` via `F_DUPFD_CLOEXEC` (N3) and uses `INST_AUX_CTL_EV_OFF` (no alias
    // with `INST_AUX_EV_BUF_OFF`). Preserves rbx, rbp, r12..r15, rdi, rsi.
    let aux_sync_fd = a.pos();
    a.push(RDI); // [rsp+8] = vfd
    a.push(RSI); // [rsp+0] = entry
    a.mov_rm32(RCX, RSI, FDE_FLAGS_OFF);
    a.test32_ri(RCX, FDF_AUX_POLL_IN | FDF_AUX_POLL_OUT);
    let as_want_some = a.jcc_fwd(Jcc::Jne);
    // Neither IN nor OUT wanted in aux_epfd -> delete if registered
    a.test32_ri(RCX, FDF_AUX_REGISTERED);
    let as_done1 = a.jcc_fwd(Jcc::Je);
    a.alu32_ri(4, RCX, !(FDF_AUX_REGISTERED as i32));
    a.mov_mr32(RSI, FDE_FLAGS_OFF, RCX);
    a.mov_rm32(RAX, RBX, INST_AUX_COUNT_OFF);
    a.alu32_rr(0x85, RAX, RAX);
    let as_cz = a.jcc_fwd(Jcc::Je);
    a.alu32_ri(5, RAX, 1);
    a.mov_mr32(RBX, INST_AUX_COUNT_OFF, RAX);
    let as_cz_pos = a.pos();
    a.patch(as_cz, as_cz_pos)?;
    a.movsx_rm32(RDI, RBX, INST_AUX_EPFD_OFF);
    a.alu64_rr(0x85, RDI, RDI);
    let as_done2 = a.jcc_fwd(Jcc::Js);
    a.mov_rm32(RDX, RSI, FDE_OS_FD_OFF);
    a.mov_ri32(RSI, 2); // EPOLL_CTL_DEL
    a.xor_rr32(R10, R10);
    a.mov_ri32(RAX, 233);
    a.syscall();
    let as_del_done = a.jmp_fwd();

    // Want IN and/or OUT in aux_epfd: lazily open & relocate aux_epfd >= 3
    let as_want_some_pos = a.pos();
    a.patch(as_want_some, as_want_some_pos)?;
    a.movsx_rm32(RDI, RBX, INST_AUX_EPFD_OFF);
    a.alu64_rr(0x85, RDI, RDI);
    let as_has_ep = a.jcc_fwd(Jcc::Jns);
    a.mov_ri32(RDI, 0x80000); // EPOLL_CLOEXEC
    a.mov_ri32(RAX, 291); // SYS_epoll_create1
    a.syscall();
    a.alu64_rr(0x85, RAX, RAX);
    let as_fail1 = a.jcc_fwd(Jcc::Js);
    a.alu64_ri(7, RAX, 3);
    let as_ge3 = a.jcc_fwd(Jcc::Jge);
    a.push(RAX);
    a.mov_rr(RDI, RAX);
    a.mov_ri32(RSI, LINUX_F_DUPFD_CLOEXEC);
    a.mov_ri32(RDX, 3);
    a.mov_ri32(RAX, 72); // SYS_fcntl
    a.syscall();
    a.pop(RDI); // old fd 0..=2
    a.push(RAX); // new fd (or -errno)
    a.mov_ri32(RAX, 3); // SYS_close(old)
    a.syscall();
    a.pop(RAX);
    a.alu64_rr(0x85, RAX, RAX);
    let as_fail2 = a.jcc_fwd(Jcc::Js);
    let as_ge3_pos = a.pos();
    a.patch(as_ge3, as_ge3_pos)?;
    a.mov_mr32(RBX, INST_AUX_EPFD_OFF, RAX);
    a.mov_rr(RDI, RAX);

    let as_has_ep_pos = a.pos();
    a.patch(as_has_ep, as_has_ep_pos)?;
    // Build packed x86_64 epoll_event at [rbx + INST_AUX_CTL_EV_OFF]
    a.mov_rm64(RSI, RSP, 0); // entry
    a.mov_rm32(RCX, RSI, FDE_FLAGS_OFF);
    a.mov_ri32(R8, 0x4000_0000); // EPOLLONESHOT (kernel implicitly watches EPOLLERR|EPOLLHUP, never EPOLLRDHUP)
    a.test32_ri(RCX, FDF_AUX_POLL_IN);
    let as_no_in = a.jcc_fwd(Jcc::Je);
    a.mov_rm32(RAX, RSI, FDE_REG_EVENTS_OFF);
    a.test32_ri(RAX, 1);
    let as_no_in2 = a.jcc_fwd(Jcc::Je);
    a.alu32_ri(1, R8, 1); // EPOLLIN
    let as_no_in_pos = a.pos();
    a.patch(as_no_in, as_no_in_pos)?;
    a.patch(as_no_in2, as_no_in_pos)?;
    a.test32_ri(RCX, FDF_AUX_POLL_OUT);
    let as_no_out = a.jcc_fwd(Jcc::Je);
    a.alu32_ri(1, R8, 4); // EPOLLOUT
    let as_no_out_pos = a.pos();
    a.patch(as_no_out, as_no_out_pos)?;
    a.lea_disp(R10, RBX, INST_AUX_CTL_EV_OFF);
    a.mov_mr32(R10, 0, R8);
    a.mov_rm64(RAX, RSP, 8); // vfd
    a.mov_mr64(R10, 4, RAX);
    a.mov_rm32(RDX, RSI, FDE_OS_FD_OFF);
    // If already FDF_AUX_REGISTERED -> MOD (retry ADD on -ENOENT); else ADD (retry MOD on -EEXIST)
    a.test32_ri(RCX, FDF_AUX_REGISTERED);
    let as_is_mod = a.jcc_fwd(Jcc::Jne);
    a.mov_ri32(RSI, 1); // EPOLL_CTL_ADD
    a.mov_ri32(RAX, 233);
    a.syscall();
    a.alu64_ri(7, RAX, -17); // -EEXIST
    let as_add_done = a.jcc_fwd(Jcc::Jne);
    a.movsx_rm32(RDI, RBX, INST_AUX_EPFD_OFF);
    a.mov_ri32(RSI, 3); // EPOLL_CTL_MOD
    a.mov_rm64(RCX, RSP, 0);
    a.mov_rm32(RDX, RCX, FDE_OS_FD_OFF);
    a.lea_disp(R10, RBX, INST_AUX_CTL_EV_OFF);
    a.mov_ri32(RAX, 233);
    a.syscall();
    let as_add_done_pos = a.pos();
    a.patch(as_add_done, as_add_done_pos)?;
    a.alu64_rr(0x85, RAX, RAX);
    let as_fail3 = a.jcc_fwd(Jcc::Js);
    a.mov_rm64(RSI, RSP, 0);
    a.mov_rm32(RCX, RSI, FDE_FLAGS_OFF);
    a.alu32_ri(1, RCX, FDF_AUX_REGISTERED as i32);
    a.mov_mr32(RSI, FDE_FLAGS_OFF, RCX);
    a.mov_rm32(RCX, RBX, INST_AUX_COUNT_OFF);
    a.alu32_ri(0, RCX, 1);
    a.mov_mr32(RBX, INST_AUX_COUNT_OFF, RCX);
    let as_ctl_ok = a.jmp_fwd();

    let as_is_mod_pos = a.pos();
    a.patch(as_is_mod, as_is_mod_pos)?;
    a.mov_ri32(RSI, 3); // EPOLL_CTL_MOD
    a.mov_ri32(RAX, 233);
    a.syscall();
    a.alu64_ri(7, RAX, -2); // -ENOENT
    let as_mod_done = a.jcc_fwd(Jcc::Jne);
    a.movsx_rm32(RDI, RBX, INST_AUX_EPFD_OFF);
    a.mov_ri32(RSI, 1); // EPOLL_CTL_ADD
    a.mov_rm64(RCX, RSP, 0);
    a.mov_rm32(RDX, RCX, FDE_OS_FD_OFF);
    a.lea_disp(R10, RBX, INST_AUX_CTL_EV_OFF);
    a.mov_ri32(RAX, 233);
    a.syscall();
    let as_mod_done_pos = a.pos();
    a.patch(as_mod_done, as_mod_done_pos)?;
    a.alu64_rr(0x85, RAX, RAX);
    let as_fail4 = a.jcc_fwd(Jcc::Js);

    let as_ctl_ok_pos = a.pos();
    a.patch(as_ctl_ok, as_ctl_ok_pos)?;
    // Arm POLL_ADD(aux_epfd, POLLIN|POLLERR|POLLHUP) if not already inflight
    a.mov_rm32(RCX, RBX, INST_AUX_POLL_INFLIGHT_OFF);
    a.alu32_rr(0x85, RCX, RCX);
    let as_armed = a.jcc_fwd(Jcc::Jne);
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
    let as_ok_done = a.jmp_fwd();

    // C2: On aux_epfd/epoll_ctl failure, roll back desired aux flags so we never leak inflight state.
    let as_fail_rb_pos = a.pos();
    a.patch_all(&[as_fail1, as_fail2, as_fail3, as_fail4], as_fail_rb_pos)?;
    a.mov_rm64(RSI, RSP, 0);
    a.mov_rm32(RCX, RSI, FDE_FLAGS_OFF);
    a.alu32_ri(4, RCX, !((FDF_AUX_POLL_IN | FDF_AUX_POLL_OUT) as i32));
    a.mov_mr32(RSI, FDE_FLAGS_OFF, RCX);

    let as_done_pos = a.pos();
    a.patch_all(
        &[as_done1, as_done2, as_del_done, as_armed, as_ok_done],
        as_done_pos,
    )?;
    a.pop(RSI);
    a.pop(RDI);
    a.ret();

    // Helper 10g: mono_now_ns (rdi = &tmp_ts, r15 = meta) -> rax = CLOCK_MONOTONIC nanoseconds.
    // Uses cached vDSO `__vdso_clock_gettime` (0 syscalls!) when resolved, else SYS_clock_gettime(228).
    // Preserves rbx, rbp, r12..r15.
    let mono_now_ns = a.pos();
    a.push(RDI); // [rsp] = &tmp_ts
    a.mov_rr(RSI, RDI);
    a.mov_ri32(RDI, 1); // CLOCK_MONOTONIC
    a.mov_rm64(RAX, R15, SC_VDSO_CLOCK_GETTIME_OFF);
    a.alu64_rr(0x85, RAX, RAX);
    let mn_sys = a.jcc_fwd(Jcc::Je);
    // Align rsp to 16 bytes before SysV AMD64 vDSO call
    a.mov_rr(R11, RSP);
    a.alu64_ri(4, RSP, -16);
    a.alu64_ri(5, RSP, 8);
    a.push(R11);
    a.call_r(RAX);
    a.pop(RSP);
    let mn_got = a.jmp_fwd();
    let mn_sys_pos = a.pos();
    a.patch(mn_sys, mn_sys_pos)?;
    a.mov_ri32(RAX, 228); // SYS_clock_gettime
    a.syscall();
    let mn_got_pos = a.pos();
    a.patch(mn_got, mn_got_pos)?;
    a.pop(RDI);
    a.mov_rm64(RAX, RDI, 0); // tv_sec
    a.imul64_ri(RAX, RAX, 1_000_000_000);
    a.mov_rm64(RDX, RDI, 8); // tv_nsec
    a.alu64_rr(0x01, RAX, RDX);
    a.ret();

    Ok(RefAuxHelpers {
        lock_global_tbl,
        unlock_global_tbl,
        acquire_inst_ep,
        acquire_inst_fd,
        release_inst,
        aux_sync_fd,
        mono_now_ns,
    })
}

fn emit_x64_op_helpers(
    a: &mut X64Buf<'_>,
    c: &X64CoreHelpers,
    single_threaded: bool,
) -> Result<(usize, usize, usize, usize), AotError> {
    let alloc_sqe = c.alloc_sqe;
    let alloc_rd_slot = c.alloc_rd_slot;
    let aux_sync_fd = c.aux_sync_fd;

    // ---------------------------------------------------------------------
    // Helper 11: queue_poll_in (rbx = inst, rdi = vfd, rsi = entry_ptr, r15 = meta).
    // Routes non-buffered sockets (passive listeners / eventfds — B6 zero direct io_uring file ref
    // on SIGKILL) and half-closed FDF_PEER_RDHUP sockets (B5 Linux 5.x/6.x EPOLLRDHUP quirk)
    // through `aux_epfd`; accepted client sockets in pool-full fallback use direct POLL_ADD.
    // Preserves rbx, rbp, r12..r15, rdi, rsi.
    // ---------------------------------------------------------------------
    let queue_poll_in = a.pos();
    a.mov_rm32(RAX, RSI, FDE_FLAGS_OFF);
    a.test32_ri(RAX, FDF_POLL_IN_INFLIGHT | FDF_AUX_POLL_IN | FDF_CLOSING);
    let qpi_skip = a.jcc_fwd(Jcc::Jne);
    a.test32_ri(RAX, FDF_CAN_BUF_IO);
    let qpi_use_aux1 = a.jcc_fwd(Jcc::Je);
    a.test32_ri(RAX, FDF_PEER_RDHUP);
    let qpi_use_aux2 = a.jcc_fwd(Jcc::Jne);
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
    let qpi_done_fast = a.jmp_fwd();
    let qpi_use_aux_pos = a.pos();
    a.patch(qpi_use_aux1, qpi_use_aux_pos)?;
    a.patch(qpi_use_aux2, qpi_use_aux_pos)?;
    a.alu32_ri(1, RAX, FDF_AUX_POLL_IN as i32);
    a.mov_mr32(RSI, FDE_FLAGS_OFF, RAX);
    a.call_to(aux_sync_fd)?;
    let qpi_done = a.pos();
    a.patch(qpi_skip, qpi_done)?;
    a.patch(qpi_done_fast, qpi_done)?;
    a.ret();

    // ---------------------------------------------------------------------
    // Helper 12: queue_poll_out (rbx = inst, rdi = vfd, rsi = entry_ptr, r15 = meta).
    // Preserves rbx, rbp, r12..r15, rdi, rsi.
    // Routes non-buffered sockets (B6) and half-closed FDF_PEER_RDHUP sockets (Linux 5.x/6.x
    // POLL_ADD EPOLLRDHUP quirk) through `aux_epfd`.
    // ---------------------------------------------------------------------
    let queue_poll_out = a.pos();
    a.mov_rm32(RAX, RSI, FDE_FLAGS_OFF);
    a.test32_ri(RAX, FDF_POLL_OUT_INFLIGHT | FDF_AUX_POLL_OUT | FDF_CLOSING);
    let qpo_skip = a.jcc_fwd(Jcc::Jne);
    a.test32_ri(RAX, FDF_CAN_BUF_IO);
    let qpo_use_aux1 = a.jcc_fwd(Jcc::Je);
    a.test32_ri(RAX, FDF_PEER_RDHUP);
    let qpo_use_aux2 = a.jcc_fwd(Jcc::Jne);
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
    let qpo_use_aux_pos = a.pos();
    a.patch(qpo_use_aux1, qpo_use_aux_pos)?;
    a.patch(qpo_use_aux2, qpo_use_aux_pos)?;
    a.alu32_ri(1, RAX, FDF_AUX_POLL_OUT as i32);
    a.mov_mr32(RSI, FDE_FLAGS_OFF, RAX);
    a.call_to(aux_sync_fd)?;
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
    if c.pbuf.is_some() {
        emit_x64_queue_recv_ms(a, alloc_sqe)?;
    }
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
    // rdx = rd_slot (0..127); alloc_sqe preserves rdx
    a.call_to(alloc_sqe)?; // rax = sqe
                           // opcode = has_fixed_bufs ? IORING_OP_READ_FIXED : IORING_OP_RECV
    a.mov_rm32(RCX, RBX, INST_RD_MODE_OFF);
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
    if single_threaded {
        a.mov_rm32(RCX, RDX, VFD_HDR_WR_PENDING_OFF);
        a.alu32_ri(0, RCX, 1);
        a.mov_mr32(RDX, VFD_HDR_WR_PENDING_OFF, RCX);
    } else {
        a.mov_ri32(RCX, 1);
        a.lock_xadd32(RDX, VFD_HDR_WR_PENDING_OFF, RCX);
    }
    a.ret();

    Ok((queue_poll_in, queue_poll_out, queue_read, queue_send))
}

/// Emits the multishot tier of `queue_read` (`rbx = inst`, `rdi = vfd`, `rsi = entry`): one
/// `IORING_OP_RECV` that posts a CQE per filled buffer until it is cancelled, the peer closes or
/// the buffer ring runs dry. Falls through to the one-shot tiers in every other mode.
fn emit_x64_queue_recv_ms(a: &mut X64Buf<'_>, alloc_sqe: usize) -> Result<(), AotError> {
    a.mov_rm32(RAX, RBX, INST_RD_MODE_OFF);
    a.alu32_ri(7, RAX, RD_MODE_MULTISHOT as i32);
    let qm_oneshot = a.jcc_fwd(Jcc::Jne);
    a.call_to(alloc_sqe)?; // rax = zeroed sqe (addr = len = 0: the kernel picks a ring buffer)
    a.mov_mi32(RAX, 0, IORING_SQE_RECV_MULTISHOT_HEAD);
    a.mov_rm32(RCX, RSI, FDE_OS_FD_OFF);
    a.mov_mr32(RAX, 4, RCX); // sqe.fd
                             // ud = (gen << 32) | (0xFF << 24) | (UD_OP_RECV_MS << 16) | vfd
    a.mov_rm32(RCX, RBX, INST_GEN_COUNTER_OFF);
    a.alu32_ri(0, RCX, 1);
    a.mov_mr32(RBX, INST_GEN_COUNTER_OFF, RCX);
    a.mov_mr32(RSI, FDE_RD_UD_GEN_OFF, RCX);
    a.shl64_ri(RCX, 32);
    a.mov_ri32(RDX, (0xFF << 24) | (UD_OP_RECV_MS << 16));
    a.alu64_rr(0x09, RDX, RDI);
    a.alu64_rr(0x09, RCX, RDX);
    a.mov_mr64(RAX, 32, RCX); // sqe.user_data
    a.mov_rm32(RCX, RSI, FDE_FLAGS_OFF);
    a.alu32_ri(1, RCX, FDF_RD_INFLIGHT as i32);
    a.mov_mr32(RSI, FDE_FLAGS_OFF, RCX);
    a.mov_rm32(RCX, RBX, INST_TOTAL_INFLIGHT_OFF);
    a.alu32_ri(0, RCX, 1);
    a.mov_mr32(RBX, INST_TOTAL_INFLIGHT_OFF, RCX);
    a.ret();
    let qm_oneshot_pos = a.pos();
    a.patch(qm_oneshot, qm_oneshot_pos)?;
    Ok(())
}

/// Queue helper offsets used by `reap_cqes`.
struct X64QueueOps {
    poll_in: usize,
    poll_out: usize,
    read: usize,
    send: usize,
}

/// Branch targets of `reap_cqes` shared with its multishot receive branch.
struct X64ReapLabels {
    /// Next CQE.
    next: usize,
    /// Record EPOLLIN and enqueue the entry when the user watches it.
    mark_in: usize,
    /// Record EOF, then `mark_in`.
    eof: usize,
    /// Record the socket error in `r13`.
    error: usize,
}

/// Emits the `UD_OP_RECV_MS` branch of `reap_cqes`.
///
/// In: `r9 = cqe.flags`, `r12 = user_data`, `r13 = res`. Every CQE with `IORING_CQE_F_BUFFER`
/// carries a buffer id that is either linked to the socket's chain (bytes for `SysRead`) or
/// returned to the ring here; no path drops one.
fn emit_x64_reap_recv_ms(
    a: &mut X64Buf<'_>,
    ops: &X64QueueOps,
    pb: X64PbufHelpers,
    l: &X64ReapLabels,
) -> Result<(), AotError> {
    // The request stays in flight until its first CQE without IORING_CQE_F_MORE.
    a.test32_ri(R9, IORING_CQE_F_MORE);
    let ms_more1 = a.jcc_fwd(Jcc::Jne);
    a.mov_rm32(RCX, RBX, INST_TOTAL_INFLIGHT_OFF);
    a.alu32_rr(0x85, RCX, RCX);
    let ms_ti_zero = a.jcc_fwd(Jcc::Je);
    a.alu32_ri(5, RCX, 1);
    a.mov_mr32(RBX, INST_TOTAL_INFLIGHT_OFF, RCX);
    let ms_ti_done = a.pos();
    a.patch(ms_more1, ms_ti_done)?;
    a.patch(ms_ti_zero, ms_ti_done)?;
    // rdi = vfd, rsi = &entries[vfd], ecx = flags; stale CQEs only give their buffer back
    a.mov_rr(RDI, R12);
    a.alu32_ri(4, RDI, 0xFFFF);
    a.alu32_ri(7, RDI, 1024);
    let ms_stale1 = a.jcc_fwd(Jcc::Jae);
    a.lea_fde(RSI, RBX, RDI, RCX);
    a.mov_rm32(RCX, RSI, FDE_FLAGS_OFF);
    a.test32_ri(RCX, FDF_RD_INFLIGHT);
    let ms_stale2 = a.jcc_fwd(Jcc::Je);
    a.mov_rr(R14, R12);
    a.shr64_ri(R14, 32);
    a.mov_rm32(RDX, RSI, FDE_RD_UD_GEN_OFF);
    a.alu32_rr(0x39, RDX, R14);
    let ms_stale3 = a.jcc_fwd(Jcc::Jne);
    a.test32_ri(R9, IORING_CQE_F_MORE);
    let ms_more2 = a.jcc_fwd(Jcc::Jne);
    a.alu32_ri(4, RCX, !(FDF_RD_INFLIGHT as i32));
    a.mov_mr32(RSI, FDE_FLAGS_OFF, RCX);
    let ms_more2_pos = a.pos();
    a.patch(ms_more2, ms_more2_pos)?;
    a.alu64_rr(0x85, R13, R13);
    let ms_le0 = a.jcc_fwd(Jcc::Jle);

    // res > 0: eax = bid becomes the head of the chain, or is appended behind the current tail
    a.mov_rr32(RAX, R9);
    a.shr64_ri(RAX, 16);
    a.movzx_rm16(RDX, RSI, FDE_RD_LEN_OFF);
    a.alu32_rr(0x85, RDX, RDX);
    let ms_append = a.jcc_fwd(Jcc::Jne);
    a.mov_mr16(RSI, FDE_RD_SLOT_OFF, RAX);
    a.mov_mi32(RSI, FDE_RD_OFF_OFF, 0); // clears rd_off & rd_len
    a.mov_mr16(RSI, FDE_RD_LEN_OFF, R13);
    let ms_linked = a.jmp_fwd();
    let ms_append_pos = a.pos();
    a.patch(ms_append, ms_append_pos)?;
    a.mov_mr16_sib(RBX, RAX, 1, INST_BID_LEN_OFF, R13);
    a.movzx_rm16(RDX, RSI, FDE_RD_TAIL_OFF);
    a.mov_mr16_sib(RBX, RDX, 1, INST_BID_NEXT_OFF, RAX);
    let ms_linked_pos = a.pos();
    a.patch(ms_linked, ms_linked_pos)?;
    a.mov_mr16(RSI, FDE_RD_TAIL_OFF, RAX);
    a.test32_ri(RCX, FDF_CLOSING); // bytes stay readable after SysEpollCtl(DEL)
    a.jcc_to(Jcc::Jne, l.next)?;
    a.jmp_to(l.mark_in)?;

    // res <= 0: the request ended
    let ms_le0_pos = a.pos();
    a.patch(ms_le0, ms_le0_pos)?;
    a.test32_ri(R9, IORING_CQE_F_BUFFER);
    let ms_no_buf = a.jcc_fwd(Jcc::Je);
    a.push(RDI);
    a.mov_rr32(RDI, R9);
    a.shr64_ri(RDI, 16);
    a.call_to(pb.recycle)?;
    a.pop(RDI);
    a.mov_rm32(RCX, RSI, FDE_FLAGS_OFF);
    let ms_no_buf_pos = a.pos();
    a.patch(ms_no_buf, ms_no_buf_pos)?;
    a.test32_ri(RCX, FDF_CLOSING);
    a.jcc_to(Jcc::Jne, l.next)?;
    a.alu64_rr(0x85, R13, R13);
    a.jcc_to(Jcc::Je, l.eof)?;
    let mut ms_wait_in = Vec::with_capacity(3);
    for errno in [-105, -11, -22] {
        // -ENOBUFS (ring dry), -EAGAIN, -EINVAL
        a.alu64_ri(7, R13, errno);
        ms_wait_in.push(a.jcc_fwd(Jcc::Je));
    }
    a.alu64_ri(7, R13, -125); // -ECANCELED: SysEpollCtl(MOD) paused the receive
    a.jcc_to(Jcc::Jne, l.error)?;
    a.mov_rm32(RCX, RSI, FDE_REG_EVENTS_OFF);
    a.test32_ri(RCX, FDE_REG_REGISTERED);
    a.jcc_to(Jcc::Je, l.next)?;
    a.test32_ri(RCX, 5);
    let ms_watch_err = a.jcc_fwd(Jcc::Je); // neither IN nor OUT: keep watching ERR/HUP
    a.test32_ri(RCX, 1);
    a.jcc_to(Jcc::Je, l.next)?;
    a.movzx_rm16(RCX, RSI, FDE_RD_LEN_OFF);
    a.alu32_rr(0x85, RCX, RCX);
    a.jcc_to(Jcc::Jne, l.next)?; // the SysRead that drains the chain re-arms
    a.call_to(ops.read)?; // EPOLLIN was re-enabled while the cancel was in flight
    a.jmp_to(l.next)?;

    // Out of buffers: fall back to readiness + direct SYS_read for this one round. Buffered bytes
    // already announce EPOLLIN, and the SysRead that drains them re-arms the multishot receive.
    let ms_wait_in_pos = a.pos();
    a.patch_all(&ms_wait_in, ms_wait_in_pos)?;
    a.movzx_rm16(RCX, RSI, FDE_RD_LEN_OFF);
    a.alu32_rr(0x85, RCX, RCX);
    a.jcc_to(Jcc::Jne, l.next)?;
    a.mov_rm32(RCX, RSI, FDE_REG_EVENTS_OFF);
    a.alu32_ri(4, RCX, (FDE_REG_REGISTERED | 1) as i32);
    a.alu32_ri(7, RCX, (FDE_REG_REGISTERED | 1) as i32);
    a.jcc_to(Jcc::Jne, l.next)?;
    let ms_watch_err_pos = a.pos();
    a.patch(ms_watch_err, ms_watch_err_pos)?;
    a.call_to(ops.poll_in)?;
    a.jmp_to(l.next)?;

    let ms_stale_pos = a.pos();
    a.patch_all(&[ms_stale1, ms_stale2, ms_stale3], ms_stale_pos)?;
    a.test32_ri(R9, IORING_CQE_F_BUFFER);
    a.jcc_to(Jcc::Je, l.next)?;
    a.mov_rr32(RDI, R9);
    a.shr64_ri(RDI, 16);
    a.call_to(pb.recycle)?;
    a.jmp_to(l.next)?;
    Ok(())
}

fn emit_x64_reap_cqes(
    a: &mut X64Buf<'_>,
    c: &X64CoreHelpers,
    ops: &X64QueueOps,
) -> Result<usize, AotError> {
    let queue_poll_in = ops.poll_in;
    let queue_poll_out = ops.poll_out;
    let queue_send = ops.send;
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
    if c.pbuf.is_some() {
        a.mov_rm32(R9, R8, 12); // r9 = cqe.flags; the slot is reusable once cq_head advances
    }
    // Advance *cq_head_ptr = head + 1
    a.alu32_ri(0, RCX, 1);
    a.mov_mr32(RAX, 0, RCX);

    // Decode op_kind = (r12 >> 16) & 0xFF
    a.mov_rr(RAX, R12);
    a.shr64_ri(RAX, 16);
    a.alu32_ri(4, RAX, 0xFF);
    a.alu32_ri(7, RAX, UD_OP_CANCEL as i32);
    a.jcc_to(Jcc::Je, reap_lp)?;
    let is_ms = if c.pbuf.is_some() {
        a.alu32_ri(7, RAX, UD_OP_RECV_MS as i32);
        Some(a.jcc_fwd(Jcc::Je))
    } else {
        None
    };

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
    // res > 0 -> buffered bytes ready. They already left the socket, so record them even when the
    // completion races SysEpollCtl(DEL): the next SysRead must return them (SysClose resets rd_len).
    a.alu64_rr(0x85, R13, R13);
    let rd_le0 = a.jcc_fwd(Jcc::Jle);
    a.mov_mi32(RSI, FDE_RD_OFF_OFF, 0); // clears rd_off & rd_len
    a.mov_mr16(RSI, FDE_RD_LEN_OFF, R13);
    a.test32_ri(RCX, FDF_CLOSING);
    a.jcc_to(Jcc::Jne, reap_lp)?;
    let rd_mark_in = a.jmp_fwd();
    // If closing or -ECANCELED (-125), done
    let rd_le0_pos = a.pos();
    a.patch(rd_le0, rd_le0_pos)?;
    a.test32_ri(RCX, FDF_CLOSING);
    a.jcc_to(Jcc::Jne, reap_lp)?;
    a.alu64_ri(7, R13, -125);
    a.jcc_to(Jcc::Je, reap_lp)?;
    a.alu64_rr(0x85, R13, R13);
    let rd_neg = a.jcc_fwd(Jcc::Jl);
    // res == 0 -> EOF
    let rd_eof_pos = a.pos();
    a.mov_rm32(RCX, RSI, FDE_FLAGS_OFF);
    a.alu32_ri(1, RCX, FDF_RD_EOF as i32);
    a.mov_mr32(RSI, FDE_FLAGS_OFF, RCX);
    let rd_mark_in_pos = a.pos();
    a.patch(rd_mark_in, rd_mark_in_pos)?;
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

    // --- CQE: OP_KIND_RECV_MS ---
    if let (Some(is_ms), Some(pb)) = (is_ms, c.pbuf) {
        let is_ms_pos = a.pos();
        a.patch(is_ms, is_ms_pos)?;
        let labels = X64ReapLabels {
            next: reap_lp,
            mark_in: rd_mark_in_pos,
            eof: rd_eof_pos,
            error: rd_real_err_pos,
        };
        emit_x64_reap_recv_ms(a, ops, pb, &labels)?;
    }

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
    // A completion that arrives while closing is handled like any other: the unsent remainder is
    // kept for the close path to transmit (`queue_poll_out` is a no-op while `FDF_CLOSING`).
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
    // The kernel refused part of the send: whatever credit is left cannot be trusted.
    a.xor_rr32(RCX, RCX);
    a.mov_mr16(RSI, FDE_CREDIT_OFF, RCX);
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
    a.alu64_ri(7, R13, -125); // -ECANCELED: nothing was sent, keep the staged bytes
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
                                  // B5: Linux 5.x/6.x io_uring POLL_ADD unconditionally unmasks EPOLLRDHUP (0x2000).
                                  // If an events=0 half-closed socket wakes with EPOLLRDHUP only (no 0x1D bits),
                                  // latch FDF_PEER_RDHUP and route via aux_epfd instead of spinning raw POLL_ADD.
    a.test32_ri(R13, 0x1D);
    let pin_has_ev = a.jcc_fwd(Jcc::Jne);
    a.test32_ri(R13, 0x2000);
    a.jcc_to(Jcc::Je, reap_lp)?; // unknown non-0x1D bit: never spin
    a.alu32_ri(1, RCX, FDF_PEER_RDHUP as i32);
    a.mov_mr32(RSI, FDE_FLAGS_OFF, RCX);
    let pin_rearm_rdhup = a.jmp_fwd();
    let pin_has_ev_pos = a.pos();
    a.patch(pin_has_ev, pin_has_ev_pos)?;
    a.alu32_ri(4, R13, 0x1D);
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
    // Transient -EINTR/-EAGAIN or EPOLLRDHUP (now FDF_PEER_RDHUP): re-arm via rearm_q.
    let pin_rearm_pos = a.pos();
    a.patch(pin_rearm_eintr, pin_rearm_pos)?;
    a.patch(pin_rearm_eagain, pin_rearm_pos)?;
    a.patch(pin_rearm_rdhup, pin_rearm_pos)?;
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
    emit_x64_reap_aux_epoll(a, c, queue_poll_out, queue_send, reap_lp)?;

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
    queue_poll_out: usize,
    queue_send: usize,
    reap_lp: usize,
) -> Result<(), AotError> {
    let alloc_sqe = c.alloc_sqe;
    let enqueue_ready = c.enqueue_ready;
    let enqueue_rearm = c.enqueue_rearm;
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
    a.mov_rm32(R9, RSI, FDE_FLAGS_OFF); // r9d = saved_flags
    a.test32_ri(R9, FDF_AUX_REGISTERED);
    a.jcc_to(Jcc::Je, aux_ev_lp)?;
    // Disarm EPOLLONESHOT flags & remove fd from aux_epfd
    a.mov_rr32(RCX, R9);
    a.alu32_ri(
        4,
        RCX,
        !((FDF_AUX_POLL_IN | FDF_AUX_POLL_OUT | FDF_AUX_REGISTERED) as i32),
    );
    a.mov_mr32(RSI, FDE_FLAGS_OFF, RCX);
    a.mov_rm32(RAX, RBX, INST_AUX_COUNT_OFF);
    a.alu32_rr(0x85, RAX, RAX);
    let aux_cnt_z = a.jcc_fwd(Jcc::Je);
    a.alu32_ri(5, RAX, 1);
    a.mov_mr32(RBX, INST_AUX_COUNT_OFF, RAX);
    let aux_cnt_z_pos = a.pos();
    a.patch(aux_cnt_z, aux_cnt_z_pos)?;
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
    a.test32_ri(R9, FDF_CLOSING);
    a.jcc_to(Jcc::Jne, aux_ev_lp)?;

    // Save [rsp+8] = ev_mask, [rsp+0] = saved_flags across Part A (OUT) & Part B (IN)
    a.push(R8);
    a.push(R9);

    // --- Part A: was FDF_AUX_POLL_OUT active? ---
    a.test32_ri(R9, FDF_AUX_POLL_OUT);
    let aux_skip_out = a.jcc_fwd(Jcc::Je);
    a.mov_rr32(RAX, R8);
    a.alu32_ri(4, RAX, 0x1C);
    a.alu32_rr(0x85, RAX, RAX);
    let aux_out_none = a.jcc_fwd(Jcc::Je);
    // Internal staged write waiting for POLLOUT?
    a.mov_rm32(RCX, RSI, FDE_FLAGS_OFF);
    a.test32_ri(RCX, FDF_WR_WAITING_POLLOUT);
    let aux_user_out = a.jcc_fwd(Jcc::Je);
    a.movzx_rm16(RDX, RSI, FDE_WR_LEN_OFF);
    a.alu32_rr(0x85, RDX, RDX);
    let aux_user_out2 = a.jcc_fwd(Jcc::Je);
    a.alu32_ri(4, RCX, !(FDF_WR_WAITING_POLLOUT as i32));
    a.mov_mr32(RSI, FDE_FLAGS_OFF, RCX);
    a.test32_ri(RAX, 0x04);
    let aux_resub = a.jcc_fwd(Jcc::Jne);
    // ERR/HUP on staged write -> fail -EPIPE
    a.mov_mi32(RSI, FDE_WR_OFF_OFF, 0);
    a.push(RDI);
    a.movsx_rm16(RDI, RSI, FDE_WR_SLOT_OFF);
    a.mov_ri32(RCX, 0xFFFF);
    a.mov_mr16(RSI, FDE_WR_SLOT_OFF, RCX);
    a.call_to(free_wr_slot)?;
    a.pop(RDI);
    a.mov_mi32(RSI, FDE_WR_ERR_OFF, (-32_i32).cast_unsigned());
    a.mov_rm32(RAX, RSP, 8); // reload ev_mask
    a.alu32_ri(4, RAX, 0x18);
    a.mov_rm32(RCX, RSI, FDE_READY_EVENTS_OFF);
    a.alu32_rr(0x09, RCX, RAX);
    a.mov_mr32(RSI, FDE_READY_EVENTS_OFF, RCX);
    a.mov_rm32(RDX, RSI, FDE_REG_EVENTS_OFF);
    a.test32_ri(RDX, FDE_REG_REGISTERED);
    let aux_out_done1 = a.jcc_fwd(Jcc::Je);
    a.call_to(enqueue_ready)?;
    let aux_out_done2 = a.jmp_fwd();
    let aux_resub_pos = a.pos();
    a.patch(aux_resub, aux_resub_pos)?;
    a.call_to(queue_send)?;
    let aux_out_done3 = a.jmp_fwd();

    // User EPOLLOUT completion
    let aux_user_out_pos = a.pos();
    a.patch(aux_user_out, aux_user_out_pos)?;
    a.patch(aux_user_out2, aux_user_out_pos)?;
    a.mov_rm32(RDX, RSI, FDE_REG_EVENTS_OFF);
    a.test32_ri(RDX, 4);
    let aux_keep_out = a.jcc_fwd(Jcc::Jne);
    a.alu32_ri(4, RAX, 0x18);
    let aux_keep_out_pos = a.pos();
    a.patch(aux_keep_out, aux_keep_out_pos)?;
    a.alu32_rr(0x85, RAX, RAX);
    let aux_out_done4 = a.jcc_fwd(Jcc::Je);
    a.mov_rm32(RCX, RSI, FDE_READY_EVENTS_OFF);
    a.alu32_rr(0x09, RCX, RAX);
    a.mov_mr32(RSI, FDE_READY_EVENTS_OFF, RCX);
    a.test32_ri(RDX, FDE_REG_REGISTERED);
    let aux_out_done5 = a.jcc_fwd(Jcc::Je);
    a.alu32_ri(4, RDX, 0x1D);
    a.alu32_ri(1, RDX, 0x18);
    a.alu32_rr(0x85, RCX, RDX);
    let aux_out_done6 = a.jcc_fwd(Jcc::Je);
    a.call_to(enqueue_ready)?;
    let aux_out_done7 = a.jmp_fwd();

    // OUT did not fire (only IN fired on shared aux fd): re-arm OUT!
    let aux_out_none_pos = a.pos();
    a.patch(aux_out_none, aux_out_none_pos)?;
    a.mov_rm32(RCX, RSI, FDE_FLAGS_OFF);
    a.test32_ri(RCX, FDF_WR_WAITING_POLLOUT);
    let aux_on_usr = a.jcc_fwd(Jcc::Je);
    a.movzx_rm16(RAX, RSI, FDE_WR_LEN_OFF);
    a.alu32_rr(0x85, RAX, RAX);
    let aux_on_usr2 = a.jcc_fwd(Jcc::Je);
    a.call_to(queue_poll_out)?; // safe: uses INST_AUX_CTL_EV_OFF, not EV_BUF
    let aux_out_done8 = a.jmp_fwd();
    let aux_on_usr_pos = a.pos();
    a.patch(aux_on_usr, aux_on_usr_pos)?;
    a.patch(aux_on_usr2, aux_on_usr_pos)?;
    a.mov_rm32(RDX, RSI, FDE_REG_EVENTS_OFF);
    a.alu32_ri(4, RDX, (FDE_REG_REGISTERED | 4) as i32);
    a.alu32_ri(7, RDX, (FDE_REG_REGISTERED | 4) as i32);
    let aux_out_done9 = a.jcc_fwd(Jcc::Jne);
    a.alu32_ri(1, RCX, FDF_NEED_REARM_POLL_OUT as i32);
    a.mov_mr32(RSI, FDE_FLAGS_OFF, RCX);
    a.call_to(enqueue_rearm)?;

    let aux_part_b_pos = a.pos();
    a.patch_all(
        &[
            aux_skip_out,
            aux_out_done1,
            aux_out_done2,
            aux_out_done3,
            aux_out_done4,
            aux_out_done5,
            aux_out_done6,
            aux_out_done7,
            aux_out_done8,
            aux_out_done9,
        ],
        aux_part_b_pos,
    )?;

    // --- Part B: was FDF_AUX_POLL_IN active? ---
    a.mov_rm32(R9, RSP, 0); // saved_flags
    a.test32_ri(R9, FDF_AUX_POLL_IN);
    let aux_skip_in = a.jcc_fwd(Jcc::Je);
    a.mov_rm32(RAX, RSP, 8); // ev_mask
    a.alu32_ri(4, RAX, 0x19); // EPOLLIN | EPOLLERR | EPOLLHUP
    a.mov_rm32(RDX, RSI, FDE_REG_EVENTS_OFF);
    a.test32_ri(RDX, 1);
    let aux_keep_in = a.jcc_fwd(Jcc::Jne);
    a.alu32_ri(4, RAX, 0x18); // events == 0: only ERR|HUP
    let aux_keep_in_pos = a.pos();
    a.patch(aux_keep_in, aux_keep_in_pos)?;
    a.alu32_rr(0x85, RAX, RAX);
    let aux_in_none = a.jcc_fwd(Jcc::Je);
    a.mov_rm32(RCX, RSI, FDE_READY_EVENTS_OFF);
    a.alu32_rr(0x09, RCX, RAX);
    a.mov_mr32(RSI, FDE_READY_EVENTS_OFF, RCX);
    a.test32_ri(RDX, FDE_REG_REGISTERED);
    let aux_in_done1 = a.jcc_fwd(Jcc::Je);
    a.alu32_ri(4, RDX, 0x1D);
    a.alu32_ri(1, RDX, 0x18);
    a.alu32_rr(0x85, RCX, RDX);
    let aux_in_done2 = a.jcc_fwd(Jcc::Je);
    a.call_to(enqueue_ready)?;
    let aux_in_done3 = a.jmp_fwd();
    // IN did not fire (only OUT fired on shared aux fd): re-arm IN if still watching IN or events==0
    let aux_in_none_pos = a.pos();
    a.patch(aux_in_none, aux_in_none_pos)?;
    a.test32_ri(RDX, FDE_REG_REGISTERED);
    let aux_in_done4 = a.jcc_fwd(Jcc::Je);
    a.test32_ri(RDX, 1);
    let aux_in_rearm = a.jcc_fwd(Jcc::Jne);
    a.test32_ri(RDX, 5);
    let aux_in_done5 = a.jcc_fwd(Jcc::Jne);
    let aux_in_rearm_pos = a.pos();
    a.patch(aux_in_rearm, aux_in_rearm_pos)?;
    a.mov_rm32(RCX, RSI, FDE_FLAGS_OFF);
    a.alu32_ri(1, RCX, FDF_NEED_REARM_POLL_IN as i32);
    a.mov_mr32(RSI, FDE_FLAGS_OFF, RCX);
    a.call_to(enqueue_rearm)?;

    let aux_ev_next_pos = a.pos();
    a.patch_all(
        &[
            aux_skip_in,
            aux_in_done1,
            aux_in_done2,
            aux_in_done3,
            aux_in_done4,
            aux_in_done5,
        ],
        aux_ev_next_pos,
    )?;
    a.pop(R9);
    a.pop(R8);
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
    single_threaded: bool,
) -> Result<(usize, usize, usize), AotError> {
    let lock_inst = c.lock_inst;
    let unlock_inst = c.unlock_inst;
    let flush_sq = c.flush_sq;
    let alloc_sqe = c.alloc_sqe;
    let acquire_inst_ep = c.acquire_inst_ep;
    let release_inst = c.release_inst;
    let aux_sync_fd = c.aux_sync_fd;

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

    // Set FDF_CLOSING and detach from aux_epfd if registered
    a.mov_rm32(RAX, R13, FDE_FLAGS_OFF);
    a.alu32_ri(1, RAX, FDF_CLOSING as i32);
    a.alu32_ri(4, RAX, !((FDF_AUX_POLL_IN | FDF_AUX_POLL_OUT) as i32));
    a.mov_mr32(R13, FDE_FLAGS_OFF, RAX);
    a.test32_ri(RAX, FDF_AUX_REGISTERED);
    let cd_no_aux = a.jcc_fwd(Jcc::Je);
    a.mov_rr(RDI, R12);
    a.mov_rr(RSI, R13);
    a.call_to(aux_sync_fd)?;
    let cd_no_aux_pos = a.pos();
    a.patch(cd_no_aux, cd_no_aux_pos)?;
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
    // The pending receive is either one multishot RECV or one one-shot READ
    let cd_ms = if c.pbuf.is_some() {
        a.mov_rm32(RAX, RBX, INST_RD_MODE_OFF);
        a.alu32_ri(7, RAX, RD_MODE_MULTISHOT as i32);
        let cd_oneshot = a.jcc_fwd(Jcc::Jne);
        cd_emit_cancel(a, FDF_RD_INFLIGHT, UD_OP_RECV_MS, FDE_RD_UD_GEN_OFF, None)?;
        let cd_rd_done = a.jmp_fwd();
        let cd_oneshot_pos = a.pos();
        a.patch(cd_oneshot, cd_oneshot_pos)?;
        Some(cd_rd_done)
    } else {
        None
    };
    cd_emit_cancel(
        a,
        FDF_RD_INFLIGHT,
        UD_OP_READ,
        FDE_RD_UD_GEN_OFF,
        Some(FDE_RD_SLOT_OFF),
    )?;
    if let Some(cd_rd_done) = cd_ms {
        let cd_rd_done_pos = a.pos();
        a.patch(cd_rd_done, cd_rd_done_pos)?;
    }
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
    // Helper 17: probe_env (r15 = meta) -> eax = ENV_STATE_*.
    // Scans `init_rsp` envp once for `RUL_IO_URING=0|off|OFF|false|FALSE` (epoll), `oneshot` or `recv`
    // (lower io_uring receive tiers) or `nospin` (no poll before a blocking wait), the last three
    // matched by prefix; caches in `[vfd_base + 12]`.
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
    a.alu32_ri(7, RAX, b'n' as i32);
    let env_on = a.jcc_fwd(Jcc::Je);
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
    let not_false = a.jcc_fwd(Jcc::Jne);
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

    // "on" keeps the default, "one..." selects the one-shot tier
    let env_on_pos = a.pos();
    a.patch(env_on, env_on_pos)?;
    a.movzx_rm8(RAX, RDI, 15);
    a.alu32_ri(1, RAX, 0x20);
    a.alu32_ri(7, RAX, b'e' as i32);
    env_enable_patches.push(a.jcc_fwd(Jcc::Jne));
    a.mov_ri32(RAX, ENV_STATE_ONESHOT);
    let mut env_store = vec![a.jmp_fwd()];
    // "nospin"
    let not_false_pos = a.pos();
    a.patch(not_false, not_false_pos)?;
    a.alu32_ri(7, RAX, b'n' as i32);
    let not_nospin = a.jcc_fwd(Jcc::Jne);
    for (idx, &ch) in b"osp".iter().enumerate() {
        a.movzx_rm8(RAX, RDI, 14 + idx as i32);
        a.alu32_ri(1, RAX, 0x20);
        a.alu32_ri(7, RAX, i32::from(ch));
        env_enable_patches.push(a.jcc_fwd(Jcc::Jne));
    }
    a.mov_ri32(RAX, ENV_STATE_NOSPIN);
    env_store.push(a.jmp_fwd());
    // "recv"
    let not_nospin_pos = a.pos();
    a.patch(not_nospin, not_nospin_pos)?;
    for (idx, &ch) in b"recv".iter().enumerate() {
        a.movzx_rm8(RAX, RDI, 13 + idx as i32);
        a.alu32_ri(1, RAX, 0x20);
        a.alu32_ri(7, RAX, i32::from(ch));
        env_enable_patches.push(a.jcc_fwd(Jcc::Jne));
    }
    a.mov_ri32(RAX, ENV_STATE_RECV);
    env_store.push(a.jmp_fwd());

    let env_en_pos = a.pos();
    a.patch_all(&env_enable_patches, env_en_pos)?;
    a.mov_ri32(RAX, ENV_STATE_ENABLED);
    env_store.push(a.jmp_fwd());
    let env_dis_pos = a.pos();
    a.patch_all(&env_disable_patches, env_dis_pos)?;
    a.mov_ri32(RAX, ENV_STATE_DISABLED);
    let env_store_pos = a.pos();
    a.patch_all(&env_store, env_store_pos)?;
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
    if single_threaded {
        a.mov_rm64_sib(RAX, R12, R13, 3, GLOBAL_EP_INST_OFF);
    } else {
        a.mov_rr(RDI, R12);
        a.mov_rr(RSI, R13);
        a.call_to(acquire_inst_ep)?;
    }
    a.alu64_rr(0x85, RAX, RAX);
    let fa_next = a.jcc_fwd(Jcc::Je);
    a.mov_rr(RBX, RAX);
    if !single_threaded {
        a.call_to(lock_inst)?;
    }
    a.mov_rm32(RAX, RBX, INST_CLOSING_OFF);
    a.alu32_rr(0x85, RAX, RAX);
    let fa_closing = a.jcc_fwd(Jcc::Jne);
    a.call_to(flush_sq)?;
    let fa_closing_pos = a.pos();
    a.patch(fa_closing, fa_closing_pos)?;
    if !single_threaded {
        a.call_to(unlock_inst)?;
        a.call_to(release_inst)?;
    }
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

/// Emits the two helpers that hand staged bytes to the kernel before a socket goes away.
///
/// `send_staged` (`rbx = inst`, `rsi = entry`) returns `eax = 0` once nothing is left to send (or
/// the peer is gone) and `eax = 1` when the kernel keeps refusing the bytes. It never waits and
/// preserves rbx, rbp, r12..r15.
///
/// `exit_drain` (`r15 = meta`) is the public `IoUringFlushAll` hook: it submits every pending SQE
/// and then sends the staged bytes of every entry. It preserves all registers except rax and r11.
fn emit_x64_staged_drain(
    a: &mut X64Buf<'_>,
    c: &X64CoreHelpers,
    flush_all: usize,
    cancel_and_drain: usize,
    single_threaded: bool,
) -> Result<(usize, usize), AotError> {
    a.align16();
    let send_staged = a.pos();
    a.push(R12);
    a.push(R13);
    a.push(R14);
    // [0..36] option value / `SO_MEMINFO`, [40] its length, [44] saved `SO_BUF_LOCK`
    a.alu64_ri(5, RSP, 64);
    a.mov_rr(R12, RSI); // entry
    a.xor_rr32(R13, R13); // consecutive refusals
    a.xor_rr32(R14, R14); // send buffer size to restore (0 = untouched)
    let lp = a.pos();
    a.movzx_rm16(RDX, R12, FDE_WR_LEN_OFF);
    a.alu32_rr(0x85, RDX, RDX);
    let empty = a.jcc_fwd(Jcc::Je);
    a.movsx_rm16(RSI, R12, FDE_WR_SLOT_OFF);
    a.alu64_rr(0x85, RSI, RSI);
    let no_slot = a.jcc_fwd(Jcc::Js);
    // SYS_sendto(os_fd, wr_pool[wr_slot] + wr_off, wr_len, MSG_NOSIGNAL_DONTWAIT, 0, 0)
    a.shl64_ri(RSI, IORING_SLOT_SHIFT);
    a.lea_sib(RSI, RBX, RSI, 0, INST_WR_POOL_OFF);
    a.movzx_rm16(RAX, R12, FDE_WR_OFF_OFF);
    a.alu64_rr(0x01, RSI, RAX);
    a.mov_rm32(RDI, R12, FDE_OS_FD_OFF);
    a.mov_ri32(R10, MSG_NOSIGNAL_DONTWAIT);
    a.xor_rr32(R8, R8);
    a.xor_rr32(R9, R9);
    a.mov_ri32(RAX, 44);
    a.syscall();
    a.alu64_rr(0x85, RAX, RAX);
    let refused = a.jcc_fwd(Jcc::Jle);
    a.movzx_rm16(RCX, R12, FDE_WR_LEN_OFF);
    a.alu64_rr(0x39, RAX, RCX);
    let complete = a.jcc_fwd(Jcc::Jae);
    a.movzx_rm16(RDX, R12, FDE_WR_OFF_OFF);
    a.alu32_rr(0x01, RDX, RAX);
    a.mov_mr16(R12, FDE_WR_OFF_OFF, RDX);
    a.alu32_rr(0x29, RCX, RAX);
    a.mov_mr16(R12, FDE_WR_LEN_OFF, RCX);
    a.xor_rr32(R13, R13);
    a.jmp_to(lp)?;

    let refused_pos = a.pos();
    a.patch(refused, refused_pos)?;
    a.alu64_ri(7, RAX, -4); // -EINTR
    a.jcc_to(Jcc::Je, lp)?;
    a.alu64_ri(7, RAX, -32); // -EPIPE: the peer is gone, as for any buffered TCP write
    let gone1 = a.jcc_fwd(Jcc::Je);
    a.alu64_ri(7, RAX, -104); // -ECONNRESET
    let gone2 = a.jcc_fwd(Jcc::Je);
    a.alu32_rr(0x85, R13, R13);
    let again = a.jcc_fwd(Jcc::Jne);
    // First refusal: lift a low TCP_NOTSENT_LOWAT, which caps the unsent queue below SO_SNDBUF.
    a.mov_ri32(R13, 1);
    a.mov_mi32(RSP, 0, u32::MAX);
    emit_x64_entry_sockopt(a, 54, IPPROTO_TCP, TCP_NOTSENT_LOWAT, false);
    a.jmp_to(lp)?;

    // Further refusals: the send buffer is full, or TCP memory pressure refuses a socket that
    // still has room. The kernel force-charges an allocation that reaches `sk_sndbuf`, so set
    // the buffer just above what is queued and send again.
    let again_pos = a.pos();
    a.patch(again, again_pos)?;
    a.alu32_ri(7, R13, SEND_REFUSAL_LIMIT as i32);
    let give_up = a.jcc_fwd(Jcc::Jae);
    a.alu32_ri(0, R13, 1);
    a.alu32_rr(0x85, R14, R14);
    let saved = a.jcc_fwd(Jcc::Jne);
    a.mov_mi32(RSP, 0, u32::MAX); // stays -1 where SO_BUF_LOCK is not supported
    a.mov_mi32(RSP, 8, 4);
    emit_x64_entry_sockopt(a, 55, SOL_SOCKET, SO_BUF_LOCK, true);
    a.mov_rm32(RAX, RSP, 0);
    a.mov_mr32(RSP, 44, RAX);
    a.mov_mi32(RSP, 0, 0);
    a.mov_mi32(RSP, 8, 4);
    emit_x64_entry_sockopt(a, 55, SOL_SOCKET, SO_SNDBUF, true);
    a.mov_rm32(R14, RSP, 0);
    let saved_pos = a.pos();
    a.patch(saved, saved_pos)?;
    a.mov_mi32(RSP, 40, SK_MEMINFO_BYTES);
    a.mov_rm32(RDI, R12, FDE_OS_FD_OFF);
    a.mov_ri32(RSI, SOL_SOCKET);
    a.mov_ri32(RDX, SO_MEMINFO);
    a.mov_rr(R10, RSP);
    a.lea_disp(R8, RSP, 40);
    a.mov_ri32(RAX, 55); // SYS_getsockopt
    a.syscall();
    a.alu64_rr(0x85, RAX, RAX);
    a.jcc_to(Jcc::Jne, lp)?;
    // SO_SNDBUF doubles its argument: wmem_queued / 2 + 1 gives wmem_queued + 1 or + 2.
    a.mov_rm32(RAX, RSP, SK_MEMINFO_WMEM_QUEUED);
    a.shr64_ri(RAX, 1);
    a.alu32_ri(0, RAX, 1);
    a.mov_mr32(RSP, 0, RAX);
    emit_x64_entry_sockopt(a, 54, SOL_SOCKET, SO_SNDBUF, false);
    a.jmp_to(lp)?;

    let give_up_pos = a.pos();
    a.patch(give_up, give_up_pos)?;
    a.mov_ri32(RAX, 1);
    let out1 = a.jmp_fwd();

    let done_pos = a.pos();
    a.patch_all(&[complete, gone1, gone2], done_pos)?;
    a.mov_mi32(R12, FDE_WR_OFF_OFF, 0); // wr_off = wr_len = 0
    a.mov_rm32(RCX, R12, FDE_FLAGS_OFF);
    a.alu32_ri(4, RCX, !(FDF_WR_WAITING_POLLOUT as i32));
    a.mov_mr32(R12, FDE_FLAGS_OFF, RCX);
    let empty_pos = a.pos();
    a.patch(empty, empty_pos)?;
    a.patch(no_slot, empty_pos)?;
    a.xor_rr32(RAX, RAX);
    let out_pos = a.pos();
    a.patch(out1, out_pos)?;
    // Put back the send buffer size and its lock: the socket may stay open.
    a.alu32_rr(0x85, R14, R14);
    let untouched = a.jcc_fwd(Jcc::Je);
    a.mov_rr(R13, RAX); // result
    a.shr64_ri(R14, 1);
    a.mov_mr32(RSP, 0, R14);
    emit_x64_entry_sockopt(a, 54, SOL_SOCKET, SO_SNDBUF, false);
    a.mov_rm32(RAX, RSP, 44);
    a.alu32_ri(7, RAX, -1);
    let no_lock = a.jcc_fwd(Jcc::Je);
    a.mov_mr32(RSP, 0, RAX);
    emit_x64_entry_sockopt(a, 54, SOL_SOCKET, SO_BUF_LOCK, false);
    let no_lock_pos = a.pos();
    a.patch(no_lock, no_lock_pos)?;
    a.mov_rr(RAX, R13);
    let untouched_pos = a.pos();
    a.patch(untouched, untouched_pos)?;
    a.alu64_ri(0, RSP, 64);
    a.pop(R14);
    a.pop(R13);
    a.pop(R12);
    a.ret();

    // exit_drain
    a.align16();
    let exit_drain = a.pos();
    a.call_to(flush_all)?;
    a.mov_rm64(RAX, R15, SC_VFD_BASE_OFF);
    a.alu64_rr(0x85, RAX, RAX);
    let ret0 = a.jcc_fwd(Jcc::Je);
    const SAVED: [u8; 12] = [RBX, RBP, RCX, RDX, RSI, RDI, R8, R9, R10, R12, R13, R14];
    for &r in &SAVED {
        a.push(r);
    }
    a.mov_rm64(R12, RAX, VFD_HDR_GLOBAL_PTR_OFF);
    a.alu64_rr(0x85, R12, R12);
    let done = a.jcc_fwd(Jcc::Je);
    a.mov_ri32(R13, 3); // epfd
    let ep_lp = a.pos();
    if single_threaded {
        a.mov_rm64_sib(RAX, R12, R13, 3, GLOBAL_EP_INST_OFF);
    } else {
        a.mov_rr(RDI, R12);
        a.mov_rr(RSI, R13);
        a.call_to(c.acquire_inst_ep)?;
    }
    a.alu64_rr(0x85, RAX, RAX);
    let ep_next = a.jcc_fwd(Jcc::Je);
    a.mov_rr(RBX, RAX);
    if !single_threaded {
        a.call_to(c.lock_inst)?;
    }
    a.mov_rm32(RAX, RBX, INST_CLOSING_OFF);
    a.alu32_rr(0x85, RAX, RAX);
    let closing = a.jcc_fwd(Jcc::Jne);
    a.mov_ri32(R14, 3); // vfd
    let vfd_lp = a.pos();
    a.lea_fde(RBP, RBX, R14, RAX);
    a.movzx_rm16(RAX, RBP, FDE_WR_LEN_OFF);
    a.alu32_rr(0x85, RAX, RAX);
    let vfd_next = a.jcc_fwd(Jcc::Je);
    a.mov_rr(RDI, R14);
    a.mov_rr(RSI, RBP);
    a.mov_ri32(RDX, 1);
    a.call_to(cancel_and_drain)?;
    a.mov_rr(RSI, RBP);
    a.call_to(send_staged)?;
    let vfd_next_pos = a.pos();
    a.patch(vfd_next, vfd_next_pos)?;
    a.alu32_ri(0, R14, 1);
    a.alu32_ri(7, R14, 1024);
    a.jcc_to(Jcc::Jb, vfd_lp)?;
    let closing_pos = a.pos();
    a.patch(closing, closing_pos)?;
    if !single_threaded {
        a.call_to(c.unlock_inst)?;
        a.call_to(c.release_inst)?;
    }
    let ep_next_pos = a.pos();
    a.patch(ep_next, ep_next_pos)?;
    a.alu32_ri(0, R13, 1);
    a.alu32_ri(7, R13, 1024);
    a.jcc_to(Jcc::Jb, ep_lp)?;
    let done_pos = a.pos();
    a.patch(done, done_pos)?;
    for &r in SAVED.iter().rev() {
        a.pop(r);
    }
    let ret0_pos = a.pos();
    a.patch(ret0, ret0_pos)?;
    a.ret();

    Ok((send_staged, exit_drain))
}

/// `setsockopt` (54) / `getsockopt` (55) on the socket of the entry in `r12`, with the 4-byte
/// value at `[rsp]` and, for `getsockopt`, the value length at `[rsp + 8]`.
fn emit_x64_entry_sockopt(a: &mut X64Buf<'_>, nr: u32, level: u32, name: u32, get: bool) {
    a.mov_rm32(RDI, R12, FDE_OS_FD_OFF);
    a.mov_ri32(RSI, level);
    a.mov_ri32(RDX, name);
    a.mov_rr(R10, RSP);
    if get {
        a.lea_disp(R8, RSP, 8);
    } else {
        a.mov_ri32(R8, 4);
    }
    a.mov_ri32(RAX, nr);
    a.syscall();
}

/// Step 9 of `IoUringCreate` (`rbx = inst`, `r13 = ring_fd`, `r15 = meta`): selects the best receive
/// tier that `RUL_IO_URING` and the kernel allow and records it at `INST_RD_MODE_OFF`.
///
/// 1. `RD_MODE_MULTISHOT`: multishot RECV over a 128-entry provided buffer ring.
/// 2. `RD_MODE_READ_FIXED`: one-shot `READ_FIXED` on the registered 512 KiB read pool.
/// 3. 0: one-shot `RECV` (registration refused, e.g. by `RLIMIT_MEMLOCK`).
///
/// Tier 4 (epoll) applies when the ring itself cannot be created. Clobbers rax, rcx, rdx, rsi,
/// rdi, r10, r11.
fn emit_x64_create_recv_tier(a: &mut X64Buf<'_>, h: &X64Helpers) -> Result<(), AotError> {
    let mut tier_done = Vec::with_capacity(4);
    a.mov_rm64(RAX, R15, SC_VFD_BASE_OFF);
    a.mov_rm32(RCX, RAX, VFD_HDR_ENV_STATE_OFF);
    a.alu32_ri(7, RCX, ENV_STATE_RECV as i32);
    tier_done.push(a.jcc_fwd(Jcc::Je));
    if let Some(pb) = h.pbuf {
        let mut to_oneshot = Vec::with_capacity(3);
        a.alu32_ri(7, RCX, ENV_STATE_ONESHOT as i32);
        to_oneshot.push(a.jcc_fwd(Jcc::Je));
        // SINGLE_ISSUER and multishot RECV both arrived in Linux 6.0
        a.mov_rm32(RCX, RBX, INST_SETUP_FLAGS_OFF);
        a.test32_ri(RCX, IORING_SETUP_SINGLE_ISSUER);
        to_oneshot.push(a.jcc_fwd(Jcc::Je));
        // io_uring_buf_reg { ring_addr, ring_entries, bgid = 0, flags = 0, resv = 0 }
        a.lea_disp(RDX, RBX, INST_PBUF_REG_OFF);
        a.lea_disp(RAX, RBX, INST_PBUF_RING_OFF);
        a.mov_mr64(RDX, 0, RAX);
        a.mov_mi32(RDX, 8, IORING_PBUF_ENTRIES);
        a.mov_rr(RDI, R13);
        a.mov_ri32(RSI, IORING_REGISTER_PBUF_RING);
        a.mov_ri32(R10, 1);
        a.mov_ri32(RAX, SYS_IO_URING_REGISTER);
        a.syscall();
        a.alu64_rr(0x85, RAX, RAX);
        to_oneshot.push(a.jcc_fwd(Jcc::Jne));
        a.mov_mi32(RBX, INST_RD_MODE_OFF, RD_MODE_MULTISHOT);
        // bid_next[*] = BID_NONE
        a.mov_ri64(RAX, u64::MAX);
        a.mov_ri32(RCX, IORING_PBUF_ENTRIES / 4);
        let bn_lp = a.pos();
        a.mov_mr64_sib(RBX, RCX, 3, INST_BID_NEXT_OFF - 8, RAX);
        a.alu32_ri(5, RCX, 1);
        a.jcc_to(Jcc::Jne, bn_lp)?;
        for _ in 0..IORING_PBUF_INITIAL {
            a.call_to(pb.provide)?;
        }
        a.mov_rm64(RAX, R15, SC_VFD_BASE_OFF);
        a.mov_rm32(RCX, RAX, VFD_HDR_ENV_STATE_OFF);
        a.alu32_ri(7, RCX, ENV_STATE_NOSPIN as i32);
        tier_done.push(a.jcc_fwd(Jcc::Je));
        a.mov_mi32(RBX, INST_SPIN_NEED_OFF, SPIN_NEED_MIN);
        tier_done.push(a.jmp_fwd());
        let to_oneshot_pos = a.pos();
        a.patch_all(&to_oneshot, to_oneshot_pos)?;
    }
    // Best-effort IORING_REGISTER_BUFFERS for the contiguous 512 KiB read pool (buf_index = 0)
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
    tier_done.push(a.jcc_fwd(Jcc::Jne));
    a.mov_mi32(RBX, INST_RD_MODE_OFF, RD_MODE_READ_FIXED);
    let tier_done_pos = a.pos();
    a.patch_all(&tier_done, tier_done_pos)?;
    Ok(())
}

fn emit_x64_stub_create(
    a: &mut X64Buf<'_>,
    h: &X64Helpers,
    single_threaded: bool,
) -> Result<usize, AotError> {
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
    a.alu32_ri(7, RAX, ENV_STATE_DISABLED as i32);
    let cr_fail_early = a.jcc_fwd(Jcc::Je);

    // 2. Allocate IoUringInst (1,126,400 B, MADV_NOHUGEPAGE)
    a.mov_ri32(RSI, INST_MMAP_BYTES);
    let cr_call_mmap1 = a.call_fwd();
    a.alu64_ri(7, RAX, -4095);
    let cr_fail_early2 = a.jcc_fwd(Jcc::Jae);
    a.mov_rr(RBX, RAX); // rbx = inst

    // 3. 3-tier SYS_io_uring_setup(256, &inst.params):
    //    Tier 1 (ST only): IORING_SETUP_CQSIZE | IORING_SETUP_FAST_FLAGS
    //    Tier 2 (on -EINVAL or MT): zero 128B params, retry IORING_SETUP_CQSIZE
    //    Tier 3 (on error): clean up & return -1 -> full epoll fallback.
    a.lea_disp(RSI, RBX, INST_PARAMS_OFF);
    let mut cr_fail_unmap_inst_t1 = None;
    let cr_fail_unmap_inst1;
    if single_threaded {
        let tier1_flags = IORING_SETUP_CQSIZE | IORING_SETUP_FAST_FLAGS;
        a.mov_mi32(RSI, 4, IORING_CQ_ENTRIES); // cq_entries
        a.mov_mi32(RSI, 8, tier1_flags); // flags
        a.mov_ri32(RDI, IORING_SQ_ENTRIES);
        a.mov_ri32(RAX, SYS_IO_URING_SETUP);
        a.syscall();
        a.alu64_rr(0x85, RAX, RAX);
        let cr_t1_neg = a.jcc_fwd(Jcc::Js);
        a.mov_mi32(RBX, INST_SETUP_FLAGS_OFF, tier1_flags);
        let cr_t1_ok = a.jmp_fwd();

        let cr_t1_neg_pos = a.pos();
        a.patch(cr_t1_neg, cr_t1_neg_pos)?;
        // Only fall back to Tier 2 on -EINVAL (-22); other errors (-EPERM/-ENOSYS/-ENOMEM) go to Tier 3!
        a.alu64_ri(7, RAX, -22);
        cr_fail_unmap_inst_t1 = Some(a.jcc_fwd(Jcc::Jne));
        // Zero 128B params cleanly before Tier-2 retry (4-insn loop: compact & cold path)
        a.xor_rr32(RCX, RCX);
        a.mov_ri32(RDX, 16);
        let z_lp = a.pos();
        a.alu32_ri(5, RDX, 1);
        a.mov_mr64_sib(RSI, RDX, 3, 0, RCX);
        a.alu32_rr(0x85, RDX, RDX);
        a.jcc_to(Jcc::Jne, z_lp)?;
        a.mov_mi32(RSI, 4, IORING_CQ_ENTRIES);
        a.mov_mi32(RSI, 8, IORING_SETUP_CQSIZE);
        a.mov_ri32(RDI, IORING_SQ_ENTRIES);
        a.mov_ri32(RAX, SYS_IO_URING_SETUP);
        a.syscall();
        a.alu64_rr(0x85, RAX, RAX);
        cr_fail_unmap_inst1 = a.jcc_fwd(Jcc::Js);
        a.mov_mi32(RBX, INST_SETUP_FLAGS_OFF, IORING_SETUP_CQSIZE);
        let cr_t1_ok_pos = a.pos();
        a.patch(cr_t1_ok, cr_t1_ok_pos)?;
    } else {
        a.mov_mi32(RSI, 4, IORING_CQ_ENTRIES); // cq_entries
        a.mov_mi32(RSI, 8, IORING_SETUP_CQSIZE); // flags
        a.mov_ri32(RDI, IORING_SQ_ENTRIES);
        a.mov_ri32(RAX, SYS_IO_URING_SETUP);
        a.syscall();
        a.alu64_rr(0x85, RAX, RAX);
        cr_fail_unmap_inst1 = a.jcc_fwd(Jcc::Js);
        a.mov_mi32(RBX, INST_SETUP_FLAGS_OFF, IORING_SETUP_CQSIZE);
    }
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
    a.alu64_ri(7, RAX, -4095);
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
    a.alu64_ri(7, RAX, -4095);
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
    // sq_flags_ptr = r8 + sq_off.flags(56) (for IORING_SQ_TASKRUN | IORING_SQ_CQ_OVERFLOW checks)
    a.mov_rm32(RAX, R14, 56);
    a.alu64_rr(0x01, RAX, R8);
    a.mov_mr64(RBX, INST_SQ_FLAGS_PTR_OFF, RAX);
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

    // 8. Initialize free bitmaps = all 1s (128 read slots + 128 write slots), aux_epfd = -1, refcnt = 1, & all FdEntry slots = -1
    a.mov_mi32(RBX, INST_AUX_EPFD_OFF, (-1_i32).cast_unsigned());
    a.mov_mi32(RBX, INST_REFCNT_OFF, 1);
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

    // 9. Pick the receive tier (never fails: plain one-shot RECV needs no registration)
    emit_x64_create_recv_tier(a, h)?;

    // 10. Lazily allocate shared IoUringGlobal (16 KiB) at `[vfd_base + 0]`.
    a.mov_rm64(R14, R15, SC_VFD_BASE_OFF);
    a.mov_rm64(R8, R14, VFD_HDR_GLOBAL_PTR_OFF);
    a.alu64_rr(0x85, R8, R8);
    let cr_has_global = a.jcc_fwd(Jcc::Jne);
    if !single_threaded {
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
    }
    let g_already = if single_threaded {
        None
    } else {
        Some(a.jcc_fwd(Jcc::Jne))
    };
    a.mov_ri32(RSI, GLOBAL_MMAP_BYTES);
    let cr_call_mmap2 = a.call_fwd();
    a.alu64_ri(7, RAX, -4095);
    let cr_g_oom = a.jcc_fwd(Jcc::Jae);
    a.mov_mr64(R14, VFD_HDR_GLOBAL_PTR_OFF, RAX);
    a.mov_rr(R8, RAX);
    if let Some(p) = g_already {
        let g_already_pos = a.pos();
        a.patch(p, g_already_pos)?;
    }
    if !single_threaded {
        a.mov_mi32(R14, VFD_HDR_GLOBAL_LOCK_OFF, 0);
    }

    let cr_has_global_pos = a.pos();
    a.patch(cr_has_global, cr_has_global_pos)?;
    // Publish global.ep_inst[epfd] = inst and update active-epfd metadata
    if !single_threaded {
        a.mov_rr(RDI, R8);
        a.call_to(h.lock_global_tbl)?;
    }
    a.mov_mr64_sib(R8, R12, 3, GLOBAL_EP_INST_OFF, RBX);
    a.mov_rm32(RAX, R8, GLOBAL_ACTIVE_EP_CNT_OFF);
    a.alu32_ri(0, RAX, 1);
    a.mov_mr32(R8, GLOBAL_ACTIVE_EP_CNT_OFF, RAX);
    a.alu32_ri(7, R12, 64);
    let cr_ep_hi = a.jcc_fwd(Jcc::Jae);
    a.bts64_mr(R8, GLOBAL_ACTIVE_BM_LO_OFF, R12);
    let cr_ep_bm_done = a.jmp_fwd();
    let cr_ep_hi_pos = a.pos();
    a.patch(cr_ep_hi, cr_ep_hi_pos)?;
    a.mov_rm32(RAX, R8, GLOBAL_ACTIVE_HI_CNT_OFF);
    a.alu32_ri(0, RAX, 1);
    a.mov_mr32(R8, GLOBAL_ACTIVE_HI_CNT_OFF, RAX);
    let cr_ep_bm_done_pos = a.pos();
    a.patch(cr_ep_bm_done, cr_ep_bm_done_pos)?;
    if !single_threaded {
        a.call_to(h.unlock_global_tbl)?;
    }
    a.mov_rr(RAX, R13); // return ring_fd >= 3
    let cr_ret_ok = a.jmp_fwd();

    // Error cleanup cascade (frees every partial allocation cleanly, zero leaks!)
    let cr_g_oom_pos = a.pos();
    a.patch(cr_g_oom, cr_g_oom_pos)?;
    if !single_threaded {
        a.mov_mi32(R14, VFD_HDR_GLOBAL_LOCK_OFF, 0);
    }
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
    if let Some(p) = cr_fail_unmap_inst_t1 {
        a.patch(p, cr_fail_unmap_inst_pos)?;
    }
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
    let cr_mmap_helper_pos = a.pos();
    a.patch(cr_call_mmap1, cr_mmap_helper_pos)?;
    a.patch(cr_call_mmap2, cr_mmap_helper_pos)?;
    a.emit_mmap_anon_nohuge()?;
    a.ret();
    Ok(create)
}

/// `SysEpollCtl(MOD)` without EPOLLIN (`rbx = inst`, `r12 = vfd`, `r13 = entry`): cancels the
/// multishot receive so that a paused reader pushes back through the TCP window instead of filling
/// the shared buffer ring. `reap_cqes` re-arms on `-ECANCELED` if EPOLLIN returned meanwhile.
/// Clobbers rax, rcx, rdx.
fn emit_x64_pause_recv_ms(a: &mut X64Buf<'_>, h: &X64Helpers) -> Result<(), AotError> {
    a.mov_rm32(RAX, RBX, INST_RD_MODE_OFF);
    a.alu32_ri(7, RAX, RD_MODE_MULTISHOT as i32);
    let pr_skip1 = a.jcc_fwd(Jcc::Jne);
    a.mov_rm32(RAX, R13, FDE_FLAGS_OFF);
    a.test32_ri(RAX, FDF_RD_INFLIGHT);
    let pr_skip2 = a.jcc_fwd(Jcc::Je);
    a.call_to(h.alloc_sqe)?;
    a.mov_mi8(RAX, 0, IORING_OP_ASYNC_CANCEL);
    a.mov_rm32(RCX, R13, FDE_RD_UD_GEN_OFF);
    a.shl64_ri(RCX, 32);
    a.mov_ri32(RDX, (0xFF << 24) | (UD_OP_RECV_MS << 16));
    a.alu64_rr(0x09, RDX, R12);
    a.alu64_rr(0x09, RCX, RDX);
    a.mov_mr64(RAX, 16, RCX); // sqe.addr = user_data of the multishot receive
    a.mov_ri32(RDX, UD_OP_CANCEL << 16);
    a.mov_mr64(RAX, 32, RDX);
    let pr_done = a.pos();
    a.patch(pr_skip1, pr_done)?;
    a.patch(pr_skip2, pr_done)?;
    Ok(())
}

fn emit_x64_stub_ctl(
    a: &mut X64Buf<'_>,
    h: &X64Helpers,
    single_threaded: bool,
) -> Result<usize, AotError> {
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
    // B1: acquire owning reference to inst under global_table_lock before using inst (elided in ST)
    if single_threaded {
        a.mov_rm64_sib(RAX, R11, RDI, 3, GLOBAL_EP_INST_OFF);
    } else {
        a.push(RDI);
        a.push(RSI);
        a.mov_rr(RSI, RDI); // epfd
        a.mov_rr(RDI, R11); // global
        a.call_to(h.acquire_inst_ep)?;
        a.pop(RSI);
        a.pop(RDI);
    }
    a.alu64_rr(0x85, RAX, RAX);
    let ctl_ft2 = a.jcc_fwd(Jcc::Je);
    a.mov_rr(RBX, RAX);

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

    if !single_threaded {
        a.call_to(h.lock_inst)?;
    }
    a.mov_rm32(RAX, RBX, INST_CLOSING_OFF);
    a.alu32_rr(0x85, RAX, RAX);
    let ctl_ebadf = a.jcc_fwd(Jcc::Jne);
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
    // If transitioning !EPOLLIN -> EPOLLIN while FDF_AUX_POLL_IN is set, update aux_epfd mask!
    a.test32_ri(R8, 1);
    let mod_no_aux_in_up1 = a.jcc_fwd(Jcc::Jne);
    a.test32_ri(RDX, 1);
    let mod_no_aux_in_up2 = a.jcc_fwd(Jcc::Je);
    a.mov_rm32(RCX, R13, FDE_FLAGS_OFF);
    a.test32_ri(RCX, FDF_AUX_POLL_IN);
    let mod_no_aux_in_up3 = a.jcc_fwd(Jcc::Je);
    a.mov_rr(RDI, R12);
    a.mov_rr(RSI, R13);
    a.call_to(h.aux_sync_fd)?;
    a.mov_rm32(RDX, RSP, 16);
    let mod_no_aux_in_up_pos = a.pos();
    a.patch(mod_no_aux_in_up1, mod_no_aux_in_up_pos)?;
    a.patch(mod_no_aux_in_up2, mod_no_aux_in_up_pos)?;
    a.patch(mod_no_aux_in_up3, mod_no_aux_in_up_pos)?;
    // Clear stale EPOLLOUT if not requested; detach FDF_AUX_POLL_OUT if not waiting on staged write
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
    a.mov_rr(RDI, R12);
    a.mov_rr(RSI, R13);
    a.call_to(h.aux_sync_fd)?;
    a.mov_rm32(RDX, RSP, 16);
    let mod_keep_out_pos = a.pos();
    a.patch(mod_keep_out, mod_keep_out_pos)?;
    a.patch(mod_no_aux_del, mod_keep_out_pos)?;
    a.patch(mod_no_aux_del2, mod_keep_out_pos)?;
    a.test32_ri(RDX, 1);
    let mod_keep_in = a.jcc_fwd(Jcc::Jne);
    if h.pbuf.is_some() {
        emit_x64_pause_recv_ms(a, h)?;
        a.mov_rm32(RDX, RSP, 16); // reload new_events
    }
    // If switching to EPOLLOUT-only (events & 5 != 0) while FDF_AUX_POLL_IN is set, detach IN from aux_epfd
    a.test32_ri(RDX, 5);
    let mod_keep_aux_in1 = a.jcc_fwd(Jcc::Je);
    a.mov_rm32(RCX, R13, FDE_FLAGS_OFF);
    a.test32_ri(RCX, FDF_AUX_POLL_IN);
    let mod_keep_aux_in2 = a.jcc_fwd(Jcc::Je);
    a.alu32_ri(4, RCX, !(FDF_AUX_POLL_IN as i32));
    a.mov_mr32(R13, FDE_FLAGS_OFF, RCX);
    a.mov_rr(RDI, R12);
    a.mov_rr(RSI, R13);
    a.call_to(h.aux_sync_fd)?;
    a.mov_rm32(RDX, RSP, 16);
    let mod_keep_aux_in_pos = a.pos();
    a.patch(mod_keep_aux_in1, mod_keep_aux_in_pos)?;
    a.patch(mod_keep_aux_in2, mod_keep_aux_in_pos)?;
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
    // If EPOLLIN requested and no buffered data/eof/err and no inflight RD/POLL_IN/AUX_POLL_IN:
    a.test32_ri(RDX, 1);
    let arm_no_in = a.jcc_fwd(Jcc::Je);
    a.movzx_rm16(RAX, R13, FDE_RD_LEN_OFF);
    a.alu32_rr(0x85, RAX, RAX);
    let arm_no_in2 = a.jcc_fwd(Jcc::Jne);
    a.mov_rm32(RAX, R13, FDE_RD_ERR_OFF);
    a.alu32_rr(0x85, RAX, RAX);
    let arm_no_in3 = a.jcc_fwd(Jcc::Jne);
    a.mov_rm32(RAX, R13, FDE_FLAGS_OFF);
    a.test32_ri(
        RAX,
        FDF_RD_INFLIGHT | FDF_POLL_IN_INFLIGHT | FDF_AUX_POLL_IN | FDF_RD_EOF,
    );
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

    // B2: If a partial staged write (wr_len > 0 && FDF_WR_WAITING_POLLOUT) was paused by DEL,
    // immediately re-arm queue_poll_out so staged remainder drains and releases wr_slot!
    a.movzx_rm16(RAX, R13, FDE_WR_LEN_OFF);
    a.alu32_rr(0x85, RAX, RAX);
    let arm_no_staged_po1 = a.jcc_fwd(Jcc::Je);
    a.mov_rm32(RAX, R13, FDE_FLAGS_OFF);
    a.test32_ri(RAX, FDF_WR_WAITING_POLLOUT);
    let arm_no_staged_po2 = a.jcc_fwd(Jcc::Je);
    a.test32_ri(
        RAX,
        FDF_WR_INFLIGHT | FDF_POLL_OUT_INFLIGHT | FDF_AUX_POLL_OUT,
    );
    let arm_no_staged_po3 = a.jcc_fwd(Jcc::Jne);
    a.call_to(h.queue_poll_out)?;
    let arm_no_staged_po_pos = a.pos();
    a.patch(arm_no_staged_po1, arm_no_staged_po_pos)?;
    a.patch(arm_no_staged_po2, arm_no_staged_po_pos)?;
    a.patch(arm_no_staged_po3, arm_no_staged_po_pos)?;

    // If EPOLLOUT requested and wr_len==0 and no inflight WR/POLL_OUT/AUX_POLL_OUT and EPOLLOUT not already latched:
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

    // If events == 0 (neither IN nor OUT) and no RD/POLL_IN/AUX_POLL_IN inflight: arm POLL_ADD(POLLERR|POLLHUP)
    a.mov_rm32(RDX, R13, FDE_REG_EVENTS_OFF);
    a.test32_ri(RDX, 5);
    let arm_not_zero = a.jcc_fwd(Jcc::Jne);
    a.mov_rm32(RAX, R13, FDE_FLAGS_OFF);
    a.test32_ri(
        RAX,
        FDF_RD_INFLIGHT | FDF_POLL_IN_INFLIGHT | FDF_AUX_POLL_IN,
    );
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
    // Registration changes may follow unbuffered direct writes: drop any stale send credit.
    a.xor_rr32(RAX, RAX);
    a.mov_mr16(R13, FDE_CREDIT_OFF, RAX);
    // B3: Reset stale FdEntry fields unconditionally unless this exact (inst, os_fd) kept buffered data across DEL!
    a.mov_rm64(R8, RSP, 0); // global
    if !single_threaded {
        a.mov_rr(RDI, R8);
        a.call_to(h.lock_global_tbl)?;
    }
    a.mov_rm64_sib(RAX, R8, R12, 3, GLOBAL_FD_OWNER_OFF);
    if !single_threaded {
        a.call_to(h.unlock_global_tbl)?;
    }
    a.alu64_rr(0x39, RAX, RBX);
    let add_must_reset1 = a.jcc_fwd(Jcc::Jne);
    a.mov_rm32(RCX, RSP, 8); // new os_fd
    a.mov_rm32(RDX, R13, FDE_OS_FD_OFF);
    a.alu32_rr(0x39, RCX, RDX);
    let add_keep_state = a.jcc_fwd(Jcc::Je);
    let add_must_reset_pos = a.pos();
    a.patch(add_must_reset1, add_must_reset_pos)?;
    a.movsx_rm16(RDI, R13, FDE_RD_SLOT_OFF);
    a.call_to(h.free_rd_slot)?;
    a.movsx_rm16(RDI, R13, FDE_WR_SLOT_OFF);
    a.call_to(h.free_wr_slot)?;
    a.mov_mi32(R13, FDE_RD_SLOT_OFF, u32::MAX);
    a.mov_mi32(R13, FDE_RD_OFF_OFF, 0);
    a.mov_mi32(R13, FDE_WR_OFF_OFF, 0);
    a.mov_mi32(R13, FDE_RD_ERR_OFF, 0);
    a.mov_mi32(R13, FDE_WR_ERR_OFF, 0);
    a.mov_mi32(R13, FDE_READY_EVENTS_OFF, 0);
    a.mov_rm32(RAX, R13, FDE_FLAGS_OFF);
    a.alu32_ri(4, RAX, (FDF_IN_READY_Q | FDF_IN_REARM_Q) as i32);
    a.mov_mr32(R13, FDE_FLAGS_OFF, RAX);
    let add_keep_state_pos = a.pos();
    a.patch(add_keep_state, add_keep_state_pos)?;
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
    // Claim global.fd_owner[vfd] under global_table_lock (inst.lock -> global_table_lock order)
    a.mov_rm64(R8, RSP, 0); // global
    if !single_threaded {
        a.mov_rr(RDI, R8);
        a.call_to(h.lock_global_tbl)?;
    }
    a.mov_rm64_sib(RAX, R8, R12, 3, GLOBAL_FD_OWNER_OFF);
    a.alu64_rr(0x85, RAX, RAX);
    let add_chk_same = a.jcc_fwd(Jcc::Jne);
    a.mov_mr64_sib(R8, R12, 3, GLOBAL_FD_OWNER_OFF, RBX);
    if !single_threaded {
        a.call_to(h.unlock_global_tbl)?;
    }
    let add_owner_ok1 = a.jmp_fwd();
    let add_chk_same_pos = a.pos();
    a.patch(add_chk_same, add_chk_same_pos)?;
    if !single_threaded {
        a.call_to(h.unlock_global_tbl)?;
    }
    a.alu64_rr(0x39, RAX, RBX);
    let add_no_buf4 = a.jcc_fwd(Jcc::Jne);
    let add_owner_ok_pos = a.pos();
    a.patch(add_owner_ok1, add_owner_ok_pos)?;
    a.mov_rm32(RAX, R13, FDE_FLAGS_OFF);
    a.alu32_ri(1, RAX, FDF_CAN_BUF_IO as i32);
    a.mov_mr32(R13, FDE_FLAGS_OFF, RAX);
    a.mov_rm32(RAX, RBX, INST_ACTIVE_BUF_FDS_OFF);
    a.alu32_ri(0, RAX, 1);
    a.mov_mr32(RBX, INST_ACTIVE_BUF_FDS_OFF, RAX);
    if let Some(pb) = h.pbuf {
        // Circulate about one receive buffer per buffered socket (bounded, so churn never grows it)
        a.alu32_ri(0, RAX, IORING_PBUF_INITIAL as i32 - 1);
        a.mov_rm32(RCX, RBX, INST_PBUF_COUNT_OFF);
        a.alu32_rr(0x39, RCX, RAX);
        let add_pb_enough = a.jcc_fwd(Jcc::Jae);
        a.call_to(pb.provide)?;
        let add_pb_enough_pos = a.pos();
        a.patch(add_pb_enough, add_pb_enough_pos)?;
    }
    a.jmp_to(ctl_arm_common)?;
    // Non-buffered socket/eventfd (B6: routed via aux_epfd; B4 cleans all epfds on SysClose)
    let add_no_buf_pos = a.pos();
    a.patch(add_no_buf1, add_no_buf_pos)?;
    a.patch(add_no_buf2, add_no_buf_pos)?;
    a.patch(add_no_buf3, add_no_buf_pos)?;
    a.patch(add_no_buf4, add_no_buf_pos)?;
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
    // Leaving epoll moves subsequent writes onto the direct path: drop send credit.
    a.xor_rr32(RAX, RAX);
    a.mov_mr16(R13, FDE_CREDIT_OFF, RAX);
    a.mov_rm32(RAX, R13, FDE_FLAGS_OFF);
    a.test32_ri(RAX, FDF_CAN_BUF_IO);
    let del_not_buf_cnt = a.jcc_fwd(Jcc::Je);
    a.mov_rm32(RAX, RBX, INST_ACTIVE_BUF_FDS_OFF);
    a.alu32_rr(0x85, RAX, RAX);
    let del_buf_cnt_z = a.jcc_fwd(Jcc::Je);
    a.alu32_ri(5, RAX, 1);
    a.mov_mr32(RBX, INST_ACTIVE_BUF_FDS_OFF, RAX);
    let del_not_buf_cnt_pos = a.pos();
    a.patch(del_not_buf_cnt, del_not_buf_cnt_pos)?;
    a.patch(del_buf_cnt_z, del_not_buf_cnt_pos)?;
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
    if !single_threaded {
        a.mov_rr(RDI, R8);
        a.call_to(h.lock_global_tbl)?;
    }
    a.mov_rm64_sib(RAX, R8, R12, 3, GLOBAL_FD_OWNER_OFF);
    a.alu64_rr(0x39, RAX, RBX);
    let del_not_owner = a.jcc_fwd(Jcc::Jne);
    a.xor_rr32(RCX, RCX);
    a.mov_mr64_sib(R8, R12, 3, GLOBAL_FD_OWNER_OFF, RCX);
    let del_not_owner_pos = a.pos();
    a.patch(del_not_owner, del_not_owner_pos)?;
    if !single_threaded {
        a.call_to(h.unlock_global_tbl)?;
    }
    let del_done = a.pos();
    a.patch(del_keep_rd, del_done)?;
    a.patch(del_keep_wr, del_done)?;
    a.xor_rr32(RAX, RAX);
    let ctl_ok2 = a.jmp_fwd();

    // Error returns
    let ctl_ebadf_pos = a.pos();
    a.patch(ctl_ebadf, ctl_ebadf_pos)?;
    a.mov_ri64(RAX, (-9_i64).cast_unsigned()); // -EBADF
    let ctl_err0 = a.jmp_fwd();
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
    a.patch(ctl_err0, ctl_unlock_pos)?;
    a.patch(ctl_err1, ctl_unlock_pos)?;
    if !single_threaded {
        a.call_to(h.unlock_inst)?;
        a.call_to(h.release_inst)?;
    }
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

fn emit_x64_stub_wait(
    a: &mut X64Buf<'_>,
    h: &X64Helpers,
    single_threaded: bool,
) -> Result<usize, AotError> {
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
    // B1: acquire owning reference to inst under global_table_lock (elided in ST)
    if single_threaded {
        a.mov_rm64_sib(RAX, R11, RDI, 3, GLOBAL_EP_INST_OFF);
    } else {
        a.push(RDI);
        a.push(RSI);
        a.mov_rr(RSI, RDI); // epfd
        a.mov_rr(RDI, R11); // global
        a.call_to(h.acquire_inst_ep)?;
        a.pop(RSI);
        a.pop(RDI);
    }
    a.alu64_rr(0x85, RAX, RAX);
    let wt_ft2 = a.jcc_fwd(Jcc::Je);
    a.mov_rr(RBX, RAX);

    // Reserve 72B on stack:
    // [rsp+0..24]  = io_uring_getevents_arg (24B)
    // [rsp+24..40] = __kernel_timespec (16B)
    // [rsp+40..44] = did_enter (u32, for timeout_ms == 0 / -ETIME final reap)
    // [rsp+48..56] = deadline_ns (u64, 0 until first timeout_ms > 0 enter; N2)
    // [rsp+56..72] = tmp_ts (16B for mono_now_ns)
    a.alu64_ri(5, RSP, 72);
    a.mov_mi32(RSP, 40, 0);
    a.xor_rr32(RAX, RAX);
    a.mov_mr64(RSP, 48, RAX);
    a.mov_rr(R12, RSI); // out_ptr
    a.mov_rr(R13, RDX); // max_events
    a.mov_rr(R14, RCX); // timeout_ms

    if !single_threaded {
        a.call_to(h.lock_inst)?;
    }
    a.mov_rm32(RAX, RBX, INST_CLOSING_OFF);
    a.alu32_rr(0x85, RAX, RAX);
    let wt_ebadf0 = a.jcc_fwd(Jcc::Jne);

    let wt_outer_lp = a.pos();
    // 1. Reap any already-completed CQEs first (inline empty-CQ guard avoids call/push/pop
    //    when CQ is empty before io_uring_enter!).
    a.mov_rm64(RAX, RBX, INST_CQ_HEAD_PTR_OFF);
    a.mov_rm32(RAX, RAX, 0);
    a.mov_rm64(RCX, RBX, INST_CQ_TAIL_PTR_OFF);
    a.mov_rm32(RCX, RCX, 0);
    a.alu32_rr(0x39, RAX, RCX);
    let wt_skip_reap = a.jcc_fwd(Jcc::Je);
    a.call_to(h.reap_cqes)?;
    let wt_skip_reap_pos = a.pos();
    a.patch(wt_skip_reap, wt_skip_reap_pos)?;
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
    a.test32_ri(
        RAX,
        FDF_RD_INFLIGHT | FDF_POLL_IN_INFLIGHT | FDF_AUX_POLL_IN,
    );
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

    // 3. Deliver up to max_events (r13) from ready_q into out_ptr (r12).
    //    Ghost entries (whose EPOLLIN was drained by SysRead) are skipped with 0 syscalls!
    //    Queued SQEs are flushed at `wt_have_events` (only when n_ready > 0) or combined
    //    into Step 5's single io_uring_enter (when n_ready == 0).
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
    a.test32_ri(
        RAX,
        FDF_RD_INFLIGHT | FDF_POLL_IN_INFLIGHT | FDF_AUX_POLL_IN,
    );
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
    a.test32_ri(
        RAX,
        FDF_RD_INFLIGHT | FDF_POLL_IN_INFLIGHT | FDF_AUX_POLL_IN,
    );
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
    if single_threaded {
        a.mov_rm32(RAX, RDX, VFD_HDR_WR_PENDING_OFF);
        a.alu32_rr(0x29, RAX, RCX);
        a.mov_mr32(RDX, VFD_HDR_WR_PENDING_OFF, RAX);
    } else {
        a.xor_rr32(RAX, RAX);
        a.alu32_rr(0x29, RAX, RCX);
        a.lock_xadd32(RDX, VFD_HDR_WR_PENDING_OFF, RAX);
    }
    let wt_no_wrp_pos = a.pos();
    a.patch(wt_no_wrp, wt_no_wrp_pos)?;
    a.mov_rm32(RCX, RBX, INST_SQ_TAIL_SHADOW_OFF);
    a.mov_rm64(RDX, RBX, INST_SQ_TAIL_PTR_OFF);
    a.mov_mr32(RDX, 0, RCX);
    let wt_no_pub_pos = a.pos();
    a.patch(wt_no_pub, wt_no_pub_pos)?;
    a.movsx_rm32(RDI, RBX, INST_RING_FD_OFF);
    if !single_threaded {
        a.call_to(h.unlock_inst)?;
    }

    // Nothing to submit and allowed to block: poll briefly if the recent waits were short
    let mut wt_polled = None;
    if let Some(pb) = h.pbuf {
        a.alu32_rr(0x85, RSI, RSI);
        let wt_submits = a.jcc_fwd(Jcc::Jne);
        a.alu64_rr(0x85, R14, R14);
        let wt_no_wait = a.jcc_fwd(Jcc::Je);
        a.call_to(pb.spin_wait)?;
        a.alu32_rr(0x85, RAX, RAX);
        let wt_must_block = a.jcc_fwd(Jcc::Je);
        a.mov_mi32(RSP, 40, 1); // N2: a blocking enter after this one anchors the deadline
        wt_polled = Some(a.jmp_fwd());
        let wt_block_pos = a.pos();
        a.patch_all(&[wt_submits, wt_no_wait, wt_must_block], wt_block_pos)?;
    }

    // Branch on timeout_ms (r14): == 0, < 0, > 0
    a.alu64_rr(0x85, R14, R14);
    let wt_to_neg = a.jcc_fwd(Jcc::Js);
    let wt_to_pos = a.jcc_fwd(Jcc::Jg);

    // timeout_ms == 0: io_uring_enter(ring_fd, to_submit, 0, GETEVENTS, NULL, 0), then final reap
    let wt_to_zero = a.pos();
    a.xor_rr32(RDX, RDX);
    a.mov_ri32(R10, IORING_ENTER_GETEVENTS);
    a.xor_rr32(R8, R8);
    a.xor_rr32(R9, R9);
    a.mov_ri32(RAX, SYS_IO_URING_ENTER);
    a.syscall();
    a.mov_mi32(RSP, 40, 2); // final check after reap
    if !single_threaded {
        a.call_to(h.lock_inst)?;
    }
    a.mov_rm32(RAX, RBX, INST_CLOSING_OFF);
    a.alu32_rr(0x85, RAX, RAX);
    let wt_ebadf1 = a.jcc_fwd(Jcc::Jne);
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
    if !single_threaded {
        a.push(RAX);
        a.call_to(h.lock_inst)?;
        a.pop(RAX);
    }
    a.mov_rm32(RCX, RBX, INST_CLOSING_OFF);
    a.alu32_rr(0x85, RCX, RCX);
    let wt_ebadf2 = a.jcc_fwd(Jcc::Jne);
    a.alu64_ri(7, RAX, -4); // -EINTR
    a.jcc_to(Jcc::Je, wt_outer_lp)?;
    a.alu64_rr(0x85, RAX, RAX);
    let wt_err1 = a.jcc_fwd(Jcc::Js);
    let wt_neg_after_ok = a.jmp_fwd();

    // timeout_ms > 0: EXT_ARG with lazy CLOCK_MONOTONIC deadline (0 vDSO + 0 DIV on 1st enter!)
    let wt_to_pos_pos = a.pos();
    a.patch(wt_to_pos, wt_to_pos_pos)?;
    a.mov_rm32(RAX, RSP, 40); // did_enter
    a.alu32_rr(0x85, RAX, RAX);
    let wt_pos_reenter = a.jcc_fwd(Jcc::Jne);
    // First enter: compute ts directly from timeout_ms (r14) without vDSO clock_gettime or DIV!
    a.mov_mi32(RSP, 40, 1);
    a.alu64_ri(7, R14, 1000);
    let wt_ms_ge1000 = a.jcc_fwd(Jcc::Jae);
    a.xor_rr32(RAX, RAX);
    a.mov_mr64(RSP, 24, RAX); // ts.tv_sec = 0
    a.imul64_ri(RDX, R14, 1_000_000);
    a.mov_mr64(RSP, 32, RDX); // ts.tv_nsec = timeout_ms * 1_000_000
    let wt_ts_ready1 = a.jmp_fwd();
    let wt_ms_ge1000_pos = a.pos();
    a.patch(wt_ms_ge1000, wt_ms_ge1000_pos)?;
    let wt_ms_gt1000 = a.jcc_fwd(Jcc::Ja);
    a.mov_ri32(RAX, 1);
    a.mov_mr64(RSP, 24, RAX); // ts.tv_sec = 1
    a.xor_rr32(RDX, RDX);
    a.mov_mr64(RSP, 32, RDX); // ts.tv_nsec = 0
    let wt_ts_ready2 = a.jmp_fwd();
    let wt_ms_gt1000_pos = a.pos();
    a.patch(wt_ms_gt1000, wt_ms_gt1000_pos)?;
    a.mov_rr(RAX, R14);
    a.xor_rr32(RDX, RDX);
    a.mov_ri32(RCX, 1000);
    a.div64_r(RCX); // rax = sec, rdx = rem_ms
    a.mov_mr64(RSP, 24, RAX);
    a.imul64_ri(RDX, RDX, 1_000_000);
    a.mov_mr64(RSP, 32, RDX);
    let wt_ts_ready3 = a.jmp_fwd();

    // Re-enter after -EINTR or internal CQE: anchor/check CLOCK_MONOTONIC deadline (N2/B7)
    let wt_pos_reenter_pos = a.pos();
    a.patch(wt_pos_reenter, wt_pos_reenter_pos)?;
    a.push(RDI); // [rsp+8] = ring_fd
    a.push(RSI); // [rsp+0] = to_submit
    a.lea_disp(RDI, RSP, 56 + 16); // &tmp_ts
    a.call_to(h.mono_now_ns)?; // rax = now_ns
    a.mov_rm64(RCX, RSP, 48 + 16); // deadline_ns
    a.alu64_rr(0x85, RCX, RCX);
    let wt_has_dl = a.jcc_fwd(Jcc::Jne);
    // Anchor deadline_ns = now_ns + timeout_ms * 1_000_000
    a.imul64_ri(RDX, R14, 1_000_000);
    a.alu64_rr(0x01, RAX, RDX);
    a.mov_mr64(RSP, 48 + 16, RAX);
    a.mov_rr(RAX, RDX); // rax = rem_ns
    let wt_have_rem = a.jmp_fwd();
    let wt_has_dl_pos = a.pos();
    a.patch(wt_has_dl, wt_has_dl_pos)?;
    a.alu64_rr(0x39, RAX, RCX);
    let wt_dl_expired = a.jcc_fwd(Jcc::Jae);
    a.alu64_rr(0x29, RCX, RAX); // rcx = deadline_ns - now_ns
    a.mov_rr(RAX, RCX); // rax = rem_ns
    let wt_have_rem_pos = a.pos();
    a.patch(wt_have_rem, wt_have_rem_pos)?;
    // tv_sec = rem_ns / 1_000_000_000, tv_nsec = rem_ns % 1_000_000_000
    a.xor_rr32(RDX, RDX);
    a.mov_ri32(RCX, 1_000_000_000);
    a.div64_r(RCX);
    a.mov_mr64(RSP, 24 + 16, RAX); // ts.tv_sec
    a.mov_mr64(RSP, 32 + 16, RDX); // ts.tv_nsec
    a.pop(RSI);
    a.pop(RDI);

    let wt_ts_ready_pos = a.pos();
    a.patch(wt_ts_ready1, wt_ts_ready_pos)?;
    a.patch(wt_ts_ready2, wt_ts_ready_pos)?;
    a.patch(wt_ts_ready3, wt_ts_ready_pos)?;
    // getevents_arg = { 0, 0, 0, &ts }
    a.xor_rr32(RAX, RAX);
    a.mov_mr64(RSP, 0, RAX);
    a.mov_mr64(RSP, 8, RAX);
    a.lea_disp(RAX, RSP, 24);
    a.mov_mr64(RSP, 16, RAX);
    a.mov_ri32(RDX, 1);
    a.mov_ri32(R10, IORING_ENTER_GETEVENTS | IORING_ENTER_EXT_ARG);
    a.mov_rr(R8, RSP); // &getevents_arg
    a.mov_ri32(R9, 24);
    a.mov_ri32(RAX, SYS_IO_URING_ENTER);
    a.syscall();
    if !single_threaded {
        a.push(RAX);
        a.call_to(h.lock_inst)?;
        a.pop(RAX);
    }
    a.mov_rm32(RCX, RBX, INST_CLOSING_OFF);
    a.alu32_rr(0x85, RCX, RCX);
    let wt_ebadf3 = a.jcc_fwd(Jcc::Jne);
    a.alu64_ri(7, RAX, -4); // -EINTR
    a.jcc_to(Jcc::Je, wt_outer_lp)?;
    a.alu64_ri(7, RAX, -62); // -ETIME
    let wt_not_etime = a.jcc_fwd(Jcc::Jne);
    a.mov_mi32(RSP, 40, 2); // final check after reap -> return 0 if none
    a.call_to(h.reap_cqes)?;
    a.jmp_to(wt_deliver_entry)?;
    // B7: Deadline already expired on re-enter: pop to_submit/ring_fd and jump to wt_to_zero so any
    // newly queued SQEs (to_submit > 0) are submitted with min_complete=0 before final reap!
    let wt_dl_expired_pos = a.pos();
    a.patch(wt_dl_expired, wt_dl_expired_pos)?;
    a.pop(RSI);
    a.pop(RDI);
    a.jmp_to(wt_to_zero)?;
    let wt_not_etime_pos = a.pos();
    a.patch(wt_not_etime, wt_not_etime_pos)?;
    a.alu64_rr(0x85, RAX, RAX);
    let wt_err2 = a.jcc_fwd(Jcc::Js);

    let wt_after_ok_pos = a.pos();
    a.patch(wt_neg_after_ok, wt_after_ok_pos)?;
    if let Some(polled) = wt_polled {
        emit_x64_note_wait(a)?;
        let wt_polled_pos = a.pos();
        a.patch(polled, wt_polled_pos)?;
    }
    // ST Single-Event Direct Delivery (c=1 fast-path): Step 5 is only reached after
    // ready_q, rearm_q, and sq_pending are all drained to 0! When exactly 1 UD_OP_READ
    // (res > 0) CQE arrives, write [EPOLLIN, token] directly to out_ptr without reap_cqes/deliv_lp.
    let mut wt_direct_ret = None;
    if single_threaded {
        a.alu64_ri(7, R13, 1); // max_events >= 1
        a.jcc_to(Jcc::Jb, wt_outer_lp)?;
        a.mov_rm64(R8, RBX, INST_CQ_HEAD_PTR_OFF);
        a.mov_rm32(RAX, R8, 0); // cq_head
        a.mov_rm64(RCX, RBX, INST_CQ_TAIL_PTR_OFF);
        a.mov_rm32(RCX, RCX, 0); // cq_tail
        a.alu32_rr(0x29, RCX, RAX); // count = cq_tail - cq_head
        a.alu32_ri(7, RCX, 1);
        a.jcc_to(Jcc::Jne, wt_outer_lp)?;
        // Read CQE at cqes + ((cq_head & cq_mask) << 4)
        a.mov_rr32(RDX, RAX);
        a.mov_rm32(RCX, RBX, INST_CQ_MASK_OFF);
        a.alu32_rr(0x21, RDX, RCX);
        a.shl64_ri(RDX, 4);
        a.mov_rm64(RCX, RBX, INST_CQES_PTR_OFF);
        a.alu64_rr(0x01, RDX, RCX);
        a.mov_rm64(R9, RDX, 0); // r9 = user_data
        a.movsx_rm32(R10, RDX, 8); // r10 = res
        a.alu64_rr(0x85, R10, R10);
        a.jcc_to(Jcc::Jle, wt_outer_lp)?;
        // A one-shot READ, or a multishot RECV CQE that carries a buffer and stays armed
        a.mov_rr(RCX, R9);
        a.shr64_ri(RCX, 16);
        a.alu32_ri(4, RCX, 0xFF);
        a.alu32_ri(7, RCX, UD_OP_READ as i32);
        let wd_is_oneshot = a.jcc_fwd(Jcc::Je);
        a.alu32_ri(7, RCX, UD_OP_RECV_MS as i32);
        a.jcc_to(Jcc::Jne, wt_outer_lp)?;
        a.mov_rm32(RCX, RDX, 12); // cqe.flags
        a.mov_rr32(R11, RCX);
        a.alu32_ri(4, R11, (IORING_CQE_F_BUFFER | IORING_CQE_F_MORE) as i32);
        a.alu32_ri(7, R11, (IORING_CQE_F_BUFFER | IORING_CQE_F_MORE) as i32);
        a.jcc_to(Jcc::Jne, wt_outer_lp)?;
        a.shr64_ri(RCX, 16);
        a.shl64_ri(RCX, 32);
        a.alu64_rr(0x09, R10, RCX); // r10 = (bid << 32) | res
        let wd_is_oneshot_pos = a.pos();
        a.patch(wd_is_oneshot, wd_is_oneshot_pos)?;
        // vfd = r9 & 0xFFFF (< 1024)
        a.mov_rr(RDI, R9);
        a.alu32_ri(4, RDI, 0xFFFF);
        a.alu32_ri(7, RDI, 1024);
        a.jcc_to(Jcc::Jae, wt_outer_lp)?;
        a.lea_fde(RSI, RBX, RDI, RCX);
        a.mov_rm32(R11, RSI, FDE_FLAGS_OFF);
        a.mov_rr32(RCX, R11);
        a.alu32_ri(
            4,
            RCX,
            (FDF_RD_INFLIGHT | FDF_CLOSING | FDF_IN_READY_Q) as i32,
        );
        a.alu32_ri(7, RCX, FDF_RD_INFLIGHT as i32);
        a.jcc_to(Jcc::Jne, wt_outer_lp)?;
        a.mov_rr(RCX, R9);
        a.shr64_ri(RCX, 32); // ud_gen
        a.mov_rm32(RDX, RSI, FDE_RD_UD_GEN_OFF);
        a.alu32_rr(0x39, RDX, RCX);
        a.jcc_to(Jcc::Jne, wt_outer_lp)?;
        a.mov_rm32(RCX, RSI, FDE_REG_EVENTS_OFF);
        a.alu32_ri(4, RCX, (FDE_REG_REGISTERED | 1) as i32);
        a.alu32_ri(7, RCX, (FDE_REG_REGISTERED | 1) as i32);
        a.jcc_to(Jcc::Jne, wt_outer_lp)?;
        a.mov_rm32(RCX, RSI, FDE_READY_EVENTS_OFF);
        a.alu32_rr(0x85, RCX, RCX);
        a.jcc_to(Jcc::Jne, wt_outer_lp)?;
        // Buffered bytes that are still unread go first (multishot only)
        a.movzx_rm16(RCX, RSI, FDE_RD_LEN_OFF);
        a.alu32_rr(0x85, RCX, RCX);
        a.jcc_to(Jcc::Jne, wt_outer_lp)?;
        // Commit CQE consumption & deliver 1 EPOLLIN event directly to out_ptr (r12)!
        a.alu32_ri(0, RAX, 1);
        a.mov_mr32(R8, 0, RAX); // *cq_head_ptr = cq_head + 1
        a.test32_ri(R9, (UD_OP_RECV_MS & !UD_OP_READ) << 16);
        let wd_commit_one = a.jcc_fwd(Jcc::Je);
        // Multishot: still in flight; the buffer becomes a one-element chain
        a.mov_rr(RCX, R10);
        a.shr64_ri(RCX, 32);
        a.mov_mr16(RSI, FDE_RD_SLOT_OFF, RCX);
        a.mov_mr16(RSI, FDE_RD_TAIL_OFF, RCX);
        let wd_commit_len = a.jmp_fwd();
        let wd_commit_one_pos = a.pos();
        a.patch(wd_commit_one, wd_commit_one_pos)?;
        a.mov_rm32(RCX, RBX, INST_TOTAL_INFLIGHT_OFF);
        a.alu32_ri(5, RCX, 1);
        a.mov_mr32(RBX, INST_TOTAL_INFLIGHT_OFF, RCX);
        a.alu32_ri(4, R11, !(FDF_RD_INFLIGHT as i32));
        a.mov_mr32(RSI, FDE_FLAGS_OFF, R11);
        let wd_commit_len_pos = a.pos();
        a.patch(wd_commit_len, wd_commit_len_pos)?;
        a.mov_mi32(RSI, FDE_RD_OFF_OFF, 0);
        a.mov_mr16(RSI, FDE_RD_LEN_OFF, R10);
        a.mov_mi32(RSI, FDE_READY_EVENTS_OFF, 1);
        // Push vfd to ready_q for LT persistence (popped O(1) by IoUringRead on full drain)
        a.call_to(h.enqueue_ready)?;
        // Write [1, token] to out_ptr (r12)
        a.mov_ri32(RAX, 1);
        a.mov_mr64(R12, 0, RAX);
        a.mov_rm64(RDX, RSI, FDE_TOKEN_OFF);
        a.mov_mr64(R12, 8, RDX);
        a.mov_mr32(RBX, INST_LAST_WAIT_EVENTS_OFF, RAX);
        wt_direct_ret = Some(a.jmp_fwd());
    } else {
        a.jmp_to(wt_outer_lp)?;
    }

    // B1: epfd was closed concurrently -> domino-wake any other sleeper if refcnt > 1, return -EBADF!
    let wt_ebadf_pos = a.pos();
    a.patch_all(&[wt_ebadf0, wt_ebadf1, wt_ebadf2, wt_ebadf3], wt_ebadf_pos)?;
    a.mov_rm32(RAX, RBX, INST_REFCNT_OFF);
    a.alu32_ri(7, RAX, 1);
    let wt_no_domino = a.jcc_fwd(Jcc::Jbe);
    a.call_to(h.alloc_sqe)?;
    a.mov_mi8(RAX, 0, IORING_OP_NOP);
    a.mov_ri32(RCX, UD_OP_CANCEL << 16);
    a.mov_mr64(RAX, 32, RCX);
    a.call_to(h.flush_sq)?;
    let wt_no_domino_pos = a.pos();
    a.patch(wt_no_domino, wt_no_domino_pos)?;
    a.mov_ri64(RAX, (-9_i64).cast_unsigned()); // -EBADF
    let wt_unlock_jmp0 = a.jmp_fwd();

    let wt_have_events_pos = a.pos();
    a.patch(wt_have_events, wt_have_events_pos)?;
    // Flush any queued SEND/READ SQEs non-blocking when returning ready events so writes transmit promptly.
    a.mov_rm32(RAX, RBX, INST_SQ_PENDING_OFF);
    a.alu32_rr(0x85, RAX, RAX);
    let wt_no_post_flush = a.jcc_fwd(Jcc::Je);
    a.call_to(h.flush_sq)?;
    let wt_no_post_flush_pos = a.pos();
    a.patch(wt_no_post_flush, wt_no_post_flush_pos)?;
    a.mov_mr32(RBX, INST_LAST_WAIT_EVENTS_OFF, R8);
    a.mov_rr(RAX, R8);
    let wt_unlock_jmp1 = a.jmp_fwd();
    let wt_ret_zero_pos = a.pos();
    a.patch(wt_ret_zero, wt_ret_zero_pos)?;
    a.mov_mi32(RBX, INST_LAST_WAIT_EVENTS_OFF, 0);
    a.xor_rr32(RAX, RAX);
    let wt_unlock_pos = a.pos();
    a.patch(wt_unlock_jmp0, wt_unlock_pos)?;
    a.patch(wt_unlock_jmp1, wt_unlock_pos)?;
    if let Some(p) = wt_direct_ret {
        a.patch(p, wt_unlock_pos)?;
    }
    a.patch(wt_err1, wt_unlock_pos)?;
    a.patch(wt_err2, wt_unlock_pos)?;
    if !single_threaded {
        a.call_to(h.unlock_inst)?;
        a.call_to(h.release_inst)?;
    }
    a.alu64_ri(0, RSP, 72);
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

/// Multishot half of the buffered `SysRead` (`rbx = inst`, `rbp = entry`, `r13 = dst`, `r14 = len > 0`,
/// `rd_len > 0`): copies across chained buffers and returns each drained one to the ring.
/// Out: `r8 = bytes copied`, `ecx = rd_len` of the new head (0 = empty). Clobbers rax, rdx, rsi, rdi, r9, r11.
fn emit_x64_read_bid_chain(
    a: &mut X64Buf<'_>,
    fast_memcpy: usize,
    pb: X64PbufHelpers,
) -> Result<(), AotError> {
    a.xor_rr32(R8, R8);
    let rc_lp = a.pos();
    a.mov_rr(R9, R14);
    a.alu64_rr(0x29, R9, R8);
    a.movzx_rm16(RCX, RBP, FDE_RD_LEN_OFF);
    a.alu64_rr(0x39, R9, RCX);
    let rc_take_ok = a.jcc_fwd(Jcc::Jbe);
    a.mov_rr(R9, RCX);
    let rc_take_ok_pos = a.pos();
    a.patch(rc_take_ok, rc_take_ok_pos)?; // r9 = chunk
    a.lea_sib(RDI, R13, R8, 0, 0);
    a.movzx_rm16(RSI, RBP, FDE_RD_SLOT_OFF);
    a.shl64_ri(RSI, IORING_SLOT_SHIFT);
    a.lea_sib(RSI, RBX, RSI, 0, INST_RD_POOL_OFF);
    a.movzx_rm16(RAX, RBP, FDE_RD_OFF_OFF);
    a.alu64_rr(0x01, RSI, RAX);
    a.mov_rr(RCX, R9);
    a.call_to(fast_memcpy)?;
    a.alu64_rr(0x01, R8, R9);
    a.movzx_rm16(RAX, RBP, FDE_RD_OFF_OFF);
    a.alu32_rr(0x01, RAX, R9);
    a.mov_mr16(RBP, FDE_RD_OFF_OFF, RAX);
    a.movzx_rm16(RCX, RBP, FDE_RD_LEN_OFF);
    a.alu32_rr(0x29, RCX, R9);
    a.mov_mr16(RBP, FDE_RD_LEN_OFF, RCX);
    a.alu32_rr(0x85, RCX, RCX);
    let rc_partial = a.jcc_fwd(Jcc::Jne);
    a.movzx_rm16(RDI, RBP, FDE_RD_SLOT_OFF);
    a.movzx_rm16_sib(R9, RBX, RDI, 1, INST_BID_NEXT_OFF); // next
    a.mov_ri32(RAX, BID_NONE);
    a.mov_mr16_sib(RBX, RDI, 1, INST_BID_NEXT_OFF, RAX);
    a.call_to(pb.recycle)?;
    a.mov_mi32(RBP, FDE_RD_OFF_OFF, 0); // rd_off = rd_len = 0
    a.mov_mr16(RBP, FDE_RD_SLOT_OFF, R9); // BID_NONE reads back as -1
    a.xor_rr32(RCX, RCX);
    a.alu32_ri(7, R9, IORING_PBUF_ENTRIES as i32);
    let rc_empty = a.jcc_fwd(Jcc::Jae);
    a.movzx_rm16_sib(RCX, RBX, R9, 1, INST_BID_LEN_OFF);
    a.mov_mr16(RBP, FDE_RD_LEN_OFF, RCX);
    a.alu64_rr(0x39, R8, R14);
    a.jcc_to(Jcc::Jb, rc_lp)?;
    let rc_done = a.pos();
    a.patch(rc_partial, rc_done)?;
    a.patch(rc_empty, rc_done)?;
    Ok(())
}

fn emit_x64_stub_read(
    a: &mut X64Buf<'_>,
    h: &X64Helpers,
    single_threaded: bool,
) -> Result<usize, AotError> {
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
    a.mov_rm64_sib(RAX, R11, RDI, 3, GLOBAL_FD_OWNER_OFF);
    a.alu64_rr(0x85, RAX, RAX);
    let rd_not_owned = a.jcc_fwd(Jcc::Je);

    // ST 3-push fast-path (99.9% of buffered HTTP reads: full drain of rd_slot, re-arm READ_FIXED,
    // O(1) ghost ready_q head-pop, avoiding 5 callee-saved spills + branches!).
    let rd_race_null = if single_threaded {
        for &r in &[RBX, RBP, R12] {
            a.push(r);
        }
        a.mov_rr(RBX, RAX); // inst
        a.mov_rr(R12, RDI); // vfd
        a.lea_fde(RBP, RBX, R12, RAX);
        a.mov_rm32(RAX, RBX, INST_CLOSING_OFF);
        a.alu32_rr(0x85, RAX, RAX);
        let rd_st_s1 = a.jcc_fwd(Jcc::Jne);
        a.movzx_rm16(RCX, RBP, FDE_RD_LEN_OFF);
        a.alu32_rr(0x85, RCX, RCX);
        let rd_st_s2 = a.jcc_fwd(Jcc::Je);
        a.alu64_rr(0x39, RDX, RCX); // len >= rd_len?
        let rd_st_s3 = a.jcc_fwd(Jcc::Jb);
        a.mov_rm32(RAX, RBP, FDE_FLAGS_OFF);
        a.alu32_ri(4, RAX, (FDF_CAN_BUF_IO | FDF_RD_EOF | FDF_CLOSING) as i32);
        a.alu32_ri(7, RAX, FDF_CAN_BUF_IO as i32);
        let rd_st_s4 = a.jcc_fwd(Jcc::Jne);
        a.mov_rm32(RAX, RBP, FDE_RD_ERR_OFF);
        a.alu32_rr(0x85, RAX, RAX);
        let rd_st_s5 = a.jcc_fwd(Jcc::Jne);
        a.mov_rm32(RAX, RBP, FDE_READY_EVENTS_OFF);
        a.alu32_ri(7, RAX, 1);
        let rd_st_s6 = a.jcc_fwd(Jcc::Jne);
        a.mov_rm32(RAX, RBP, FDE_REG_EVENTS_OFF);
        a.alu32_ri(4, RAX, (FDE_REG_REGISTERED | 1) as i32);
        a.alu32_ri(7, RAX, (FDE_REG_REGISTERED | 1) as i32);
        let rd_st_s7 = a.jcc_fwd(Jcc::Jne);
        a.movsx_rm16(RAX, RBP, FDE_RD_SLOT_OFF);
        a.alu64_rr(0x85, RAX, RAX);
        let rd_st_s8 = a.jcc_fwd(Jcc::Js);
        // Multishot: only a single-buffer chain takes the fast path
        a.mov_rm32(R11, RBX, INST_RD_MODE_OFF);
        a.alu32_ri(7, R11, RD_MODE_MULTISHOT as i32);
        let rd_st_one = a.jcc_fwd(Jcc::Jne);
        a.movzx_rm16(R11, RBP, FDE_RD_TAIL_OFF);
        a.alu32_rr(0x39, R11, RAX);
        let rd_st_s9 = a.jcc_fwd(Jcc::Jne);
        let rd_st_one_pos = a.pos();
        a.patch(rd_st_one, rd_st_one_pos)?;
        // Pack take (rcx) into upper 32 bits of r12: r12 = (take << 32) | vfd
        a.mov_rr(R11, RCX);
        a.shl64_ri(R11, 32);
        a.alu64_rr(0x09, R12, R11);
        // fast_memcpy(dst=rsi, src=inst + RD_POOL + (rd_slot << 12) + rd_off, len=rcx)
        a.mov_rr(RDI, RSI);
        a.shl64_ri(RAX, IORING_SLOT_SHIFT);
        a.lea_sib(RSI, RBX, RAX, 0, INST_RD_POOL_OFF);
        a.movzx_rm16(RAX, RBP, FDE_RD_OFF_OFF);
        a.alu64_rr(0x01, RSI, RAX);
        a.call_to(h.fast_memcpy)?;
        // Clear rd_off/rd_len and EPOLLIN
        a.mov_mi32(RBP, FDE_RD_OFF_OFF, 0);
        a.mov_mi32(RBP, FDE_READY_EVENTS_OFF, 0);
        // O(1) ghost ready_q head-pop: if ready_q[ready_head] == vfd, pop it now!
        a.mov_rr32(RDI, R12); // zero-extended vfd
        a.mov_rm32(RAX, RBP, FDE_FLAGS_OFF);
        a.test32_ri(RAX, FDF_IN_READY_Q);
        let rd_st_no_pop1 = a.jcc_fwd(Jcc::Je);
        a.mov_rm32(RCX, RBX, INST_READY_HEAD_OFF);
        a.mov_rm32(RDX, RBX, INST_READY_TAIL_OFF);
        a.alu32_rr(0x39, RCX, RDX);
        let rd_st_no_pop2 = a.jcc_fwd(Jcc::Je);
        a.mov_rr32(RDX, RCX);
        a.alu32_ri(4, RDX, 1023);
        a.movzx_rm16_sib(R11, RBX, RDX, 1, INST_READY_Q_OFF);
        a.alu32_rr(0x39, R11, RDI);
        let rd_st_no_pop3 = a.jcc_fwd(Jcc::Jne);
        a.alu32_ri(0, RCX, 1);
        a.mov_mr32(RBX, INST_READY_HEAD_OFF, RCX);
        a.alu32_ri(4, RAX, !(FDF_IN_READY_Q as i32));
        a.mov_mr32(RBP, FDE_FLAGS_OFF, RAX);
        let rd_st_no_pop_pos = a.pos();
        a.patch(rd_st_no_pop1, rd_st_no_pop_pos)?;
        a.patch(rd_st_no_pop2, rd_st_no_pop_pos)?;
        a.patch(rd_st_no_pop3, rd_st_no_pop_pos)?;
        if let Some(pb) = h.pbuf {
            // Multishot: the drained buffer goes back to the kernel through shared memory
            a.mov_rm32(RAX, RBX, INST_RD_MODE_OFF);
            a.alu32_ri(7, RAX, RD_MODE_MULTISHOT as i32);
            let rd_st_no_bid = a.jcc_fwd(Jcc::Jne);
            a.movzx_rm16(RDI, RBP, FDE_RD_SLOT_OFF);
            a.mov_ri32(RAX, BID_NONE);
            a.mov_mr16(RBP, FDE_RD_SLOT_OFF, RAX);
            a.call_to(pb.recycle)?;
            a.mov_rr32(RDI, R12); // vfd
            let rd_st_no_bid_pos = a.pos();
            a.patch(rd_st_no_bid, rd_st_no_bid_pos)?;
        }
        // Re-arm READ_FIXED (0 syscalls; queue_read preserves rbx, rbp, r12, r8..r10)
        a.mov_rr(RSI, RBP);
        a.call_to(h.queue_read)?;
        a.mov_rr(RAX, R12);
        a.shr64_ri(RAX, 32); // return take
        for &r in [RBX, RBP, R12].iter().rev() {
            a.pop(r);
        }
        a.ret();

        // Cold bailout from ST fast-path: push remaining 5 regs to match slow-path stack layout
        let rd_st_slow_pos = a.pos();
        a.patch_all(
            &[
                rd_st_s1, rd_st_s2, rd_st_s3, rd_st_s4, rd_st_s5, rd_st_s6, rd_st_s7, rd_st_s8,
                rd_st_s9,
            ],
            rd_st_slow_pos,
        )?;
        for &r in &[R8, R9, R10, R13, R14] {
            a.push(r);
        }
        a.mov_rr(R13, RSI); // dst_ptr
        a.mov_rr(R14, RDX); // len
        None
    } else {
        for &r in &[RBX, RBP, R12, R8, R9, R10, R13, R14] {
            a.push(r);
        }
        a.mov_rr(R12, RDI); // vfd
        a.mov_rr(R13, RSI); // dst_ptr
        a.mov_rr(R14, RDX); // len
                            // B1: acquire owning ref under global_table_lock
        a.mov_rr(RDI, R11); // global
        a.mov_rr(RSI, R12); // vfd
        a.call_to(h.acquire_inst_fd)?;
        a.alu64_rr(0x85, RAX, RAX);
        let p = a.jcc_fwd(Jcc::Je);
        a.mov_rr(RBX, RAX); // inst
        a.lea_fde(RBP, RBX, R12, RAX); // rbp = entry
        Some(p)
    };

    if !single_threaded {
        a.call_to(h.lock_inst)?;
    }
    a.mov_rm32(RAX, RBX, INST_CLOSING_OFF);
    a.alu32_rr(0x85, RAX, RAX);
    let rd_closing = a.jcc_fwd(Jcc::Jne);

    // N1: len == 0 returns 0 immediately (matches Tier 0 & RUL_IO_URING=0)
    a.alu64_rr(0x85, R14, R14);
    let rd_len_nz = a.jcc_fwd(Jcc::Jne);
    a.xor_rr32(RAX, RAX);
    let rd_unlock0 = a.jmp_fwd();
    let rd_len_nz_pos = a.pos();
    a.patch(rd_len_nz, rd_len_nz_pos)?;

    let rd_check_buf = a.pos();
    // 1. Buffered bytes available (`rd_len > 0`) -> 0-syscall memcpy!
    a.movzx_rm16(RCX, RBP, FDE_RD_LEN_OFF);
    a.alu32_rr(0x85, RCX, RCX);
    let rd_no_buf = a.jcc_fwd(Jcc::Je);
    let rd_ms_join = if let Some(pb) = h.pbuf {
        a.mov_rm32(RAX, RBX, INST_RD_MODE_OFF);
        a.alu32_ri(7, RAX, RD_MODE_MULTISHOT as i32);
        let rd_oneshot = a.jcc_fwd(Jcc::Jne);
        emit_x64_read_bid_chain(a, h.fast_memcpy, pb)?;
        let join = a.jmp_fwd();
        let rd_oneshot_pos = a.pos();
        a.patch(rd_oneshot, rd_oneshot_pos)?;
        Some(join)
    } else {
        None
    };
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
    a.call_to(h.fast_memcpy)?;
    // Update rd_off += take, rd_len -= take
    a.movzx_rm16(RAX, RBP, FDE_RD_OFF_OFF);
    a.alu32_rr(0x01, RAX, R8);
    a.mov_mr16(RBP, FDE_RD_OFF_OFF, RAX);
    a.movzx_rm16(RCX, RBP, FDE_RD_LEN_OFF);
    a.alu32_rr(0x29, RCX, R8);
    a.mov_mr16(RBP, FDE_RD_LEN_OFF, RCX);
    if let Some(join) = rd_ms_join {
        let rd_ms_join_pos = a.pos();
        a.patch(join, rd_ms_join_pos)?;
    }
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
    // Drained after DEL: free rd_slot; if wr_len == 0, B3 reset ALL stale errors/flags & clear fd_owner!
    let rd_after_del_pos = a.pos();
    a.patch(rd_after_del, rd_after_del_pos)?;
    a.movsx_rm16(RDI, RBP, FDE_RD_SLOT_OFF);
    a.mov_ri32(RAX, 0xFFFF);
    a.mov_mr16(RBP, FDE_RD_SLOT_OFF, RAX);
    a.call_to(h.free_rd_slot)?;
    a.movzx_rm16(RAX, RBP, FDE_WR_LEN_OFF);
    a.alu32_rr(0x85, RAX, RAX);
    let rd_done_ret3 = a.jcc_fwd(Jcc::Jne);
    a.mov_mi32(RBP, FDE_RD_ERR_OFF, 0);
    a.mov_mi32(RBP, FDE_WR_ERR_OFF, 0);
    a.mov_mi32(RBP, FDE_READY_EVENTS_OFF, 0);
    a.mov_rm32(RAX, RBP, FDE_FLAGS_OFF);
    a.alu32_ri(4, RAX, (FDF_IN_READY_Q | FDF_IN_REARM_Q) as i32);
    a.mov_mr32(RBP, FDE_FLAGS_OFF, RAX);
    a.mov_rm64(RAX, R15, SC_VFD_BASE_OFF);
    a.mov_rm64(R9, RAX, VFD_HDR_GLOBAL_PTR_OFF);
    if !single_threaded {
        a.mov_rr(RDI, R9);
        a.call_to(h.lock_global_tbl)?;
    }
    a.mov_rm64_sib(RAX, R9, R12, 3, GLOBAL_FD_OWNER_OFF);
    a.alu64_rr(0x39, RAX, RBX);
    let rd_not_own_clr = a.jcc_fwd(Jcc::Jne);
    a.xor_rr32(RCX, RCX);
    a.mov_mr64_sib(R9, R12, 3, GLOBAL_FD_OWNER_OFF, RCX);
    let rd_not_own_clr_pos = a.pos();
    a.patch(rd_not_own_clr, rd_not_own_clr_pos)?;
    if !single_threaded {
        a.call_to(h.unlock_global_tbl)?;
    }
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
    // If sq_pending > 0 or deferred task_work/CQ overflow is flagged, enter kernel once and re-check!
    a.mov_rm32(RAX, RBX, INST_SQ_PENDING_OFF);
    a.alu32_rr(0x85, RAX, RAX);
    let rd_do_flush = a.jcc_fwd(Jcc::Jne);
    a.mov_rm64(RAX, RBX, INST_SQ_FLAGS_PTR_OFF);
    a.mov_rm32(RAX, RAX, 0);
    a.test32_ri(RAX, IORING_SQ_NEEDS_ENTER_MASK);
    let rd_eagain = a.jcc_fwd(Jcc::Je);
    let rd_do_flush_pos = a.pos();
    a.patch(rd_do_flush, rd_do_flush_pos)?;
    a.call_to(h.flush_sq_or_taskrun)?;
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
    a.mov_ri64(RAX, (-11_i64).cast_unsigned()); // -EAGAIN (0 syscalls when sq_pending == 0 & no TASKRUN!)
    let rd_unlock6 = a.jmp_fwd();

    // Not inflight (poll-only socket/eventfd): flush pending SQ so loopback writes are visible, then fallthrough!
    let rd_not_inflight_pos = a.pos();
    a.patch(rd_not_inflight, rd_not_inflight_pos)?;
    a.call_to(h.flush_sq)?;
    let rd_closing_pos = a.pos();
    a.patch(rd_closing, rd_closing_pos)?;
    a.mov_ri64(RAX, IOURING_FALLTHROUGH);

    let rd_unlock_pos = a.pos();
    a.patch(rd_unlock0, rd_unlock_pos)?;
    a.patch(rd_unlock1, rd_unlock_pos)?;
    a.patch(rd_unlock2, rd_unlock_pos)?;
    a.patch(rd_unlock3, rd_unlock_pos)?;
    a.patch(rd_unlock4, rd_unlock_pos)?;
    a.patch(rd_unlock5, rd_unlock_pos)?;
    a.patch(rd_unlock6, rd_unlock_pos)?;
    if !single_threaded {
        a.call_to(h.unlock_inst)?;
        a.call_to(h.release_inst)?;
    }
    if let Some(p) = rd_race_null {
        let rd_pop_ret = a.jmp_fwd();
        let rd_race_null_pos = a.pos();
        a.patch(p, rd_race_null_pos)?;
        a.mov_ri64(RAX, IOURING_FALLTHROUGH);
        let rd_pop_ret_pos = a.pos();
        a.patch(rd_pop_ret, rd_pop_ret_pos)?;
    }
    for &r in [RBX, RBP, R12, R8, R9, R10, R13, R14].iter().rev() {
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

fn emit_x64_stub_write(
    a: &mut X64Buf<'_>,
    h: &X64Helpers,
    single_threaded: bool,
) -> Result<usize, AotError> {
    let refresh_credit = emit_x64_refresh_send_credit(a)?;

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
    a.mov_rm64_sib(RAX, R11, RDI, 3, GLOBAL_FD_OWNER_OFF);
    a.alu64_rr(0x85, RAX, RAX);
    let wr_fast_ft2 = a.jcc_fwd(Jcc::Je);

    // Adaptive Optimistic SYS_sendto fast-path at low concurrency (active_buf_fds <= 2):
    // When no prior async write is in-flight/staged/errored, fall straight through to
    // SysWrite's zero-copy SYS_sendto(MSG_NOSIGNAL) with 0 register spills, 0 wr_slot copy,
    // and 0 SEND SQE/CQE — client receives reply before server enters io_uring_enter!
    let mut wr_fast_ft3 = None;
    if single_threaded {
        a.mov_rm32(R11, RAX, INST_ACTIVE_BUF_FDS_OFF);
        a.alu32_ri(7, R11, IORING_LOW_C_SENDTO_MAX_FDS as i32);
        let wr_not_low_c = a.jcc_fwd(Jcc::Ja);
        // rcx = &inst.entries[vfd] (rcx is caller-saved tag_flags, unused in IoUringWrite!)
        a.lea_fde(RCX, RAX, RDI, R11);
        a.mov_rm32(R11, RCX, FDE_WR_ERR_OFF);
        a.alu32_rr(0x85, R11, R11);
        let wr_low_c_slow1 = a.jcc_fwd(Jcc::Jne);
        a.mov_rm32(R11, RCX, FDE_FLAGS_OFF);
        a.test32_ri(R11, FDF_WR_INFLIGHT);
        let wr_low_c_slow2 = a.jcc_fwd(Jcc::Jne);
        a.movzx_rm16(R11, RCX, FDE_WR_LEN_OFF);
        a.alu32_rr(0x85, R11, R11);
        let wr_low_c_slow3 = a.jcc_fwd(Jcc::Jne);
        a.xor_rr32(R11, R11);
        a.mov_mr16(RCX, FDE_CREDIT_OFF, R11); // the direct send does not debit the credit
        wr_fast_ft3 = Some(a.jmp_fwd());
        let wr_low_c_slow_pos = a.pos();
        a.patch(wr_not_low_c, wr_low_c_slow_pos)?;
        a.patch(wr_low_c_slow1, wr_low_c_slow_pos)?;
        a.patch(wr_low_c_slow2, wr_low_c_slow_pos)?;
        a.patch(wr_low_c_slow3, wr_low_c_slow_pos)?;
    }

    for &r in &[RBX, RBP, R8, R9, R10, R12, R13, R14] {
        a.push(r);
    }
    a.mov_rr(R12, RDI); // vfd
    a.mov_rr(R13, RSI); // src_ptr
    a.mov_rr(R14, RDX); // len
    let wr_race_null = if single_threaded {
        // RAX already holds `inst` from `GLOBAL_FD_OWNER_OFF[vfd]`
        a.mov_rr(RBX, RAX);
        None
    } else {
        a.mov_rr(RDI, R11); // global
        a.mov_rr(RSI, R12); // vfd
        a.call_to(h.acquire_inst_fd)?;
        a.alu64_rr(0x85, RAX, RAX);
        let p = a.jcc_fwd(Jcc::Je);
        a.mov_rr(RBX, RAX); // inst
        Some(p)
    };
    a.lea_fde(RBP, RBX, R12, RAX);

    if !single_threaded {
        a.call_to(h.lock_inst)?;
    }
    a.mov_rm32(RAX, RBX, INST_CLOSING_OFF);
    a.alu32_rr(0x85, RAX, RAX);
    let wr_ft_unlock0 = a.jcc_fwd(Jcc::Jne);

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
    let wr_do_flush = a.jcc_fwd(Jcc::Jne);
    a.mov_rm64(RAX, RBX, INST_SQ_FLAGS_PTR_OFF);
    a.mov_rm32(RAX, RAX, 0);
    a.test32_ri(RAX, IORING_SQ_NEEDS_ENTER_MASK);
    let wr_not_inflight3 = a.jcc_fwd(Jcc::Je);
    let wr_do_flush_pos = a.pos();
    a.patch(wr_do_flush, wr_do_flush_pos)?;
    a.call_to(h.flush_sq_or_taskrun)?;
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
    // If still FDF_WR_INFLIGHT -> backpressure: return -EAGAIN (-11)!
    a.mov_rm32(RCX, RBP, FDE_FLAGS_OFF);
    a.test32_ri(RCX, FDF_WR_INFLIGHT);
    let wr_eagain1 = a.jcc_fwd(Jcc::Jne);
    // B2: If wr_len > 0 (staged remainder paused by DEL) with no POLL_OUT/AUX_POLL_OUT inflight,
    // attempt synchronous non-blocking SYS_sendto to drain staged remainder before returning -EAGAIN!
    a.movzx_rm16(RDX, RBP, FDE_WR_LEN_OFF);
    a.alu32_rr(0x85, RDX, RDX);
    let wr_no_staged = a.jcc_fwd(Jcc::Je);
    a.test32_ri(RCX, FDF_POLL_OUT_INFLIGHT | FDF_AUX_POLL_OUT);
    let wr_eagain2 = a.jcc_fwd(Jcc::Jne);
    a.xor_rr32(RAX, RAX);
    a.mov_mr16(RBP, FDE_CREDIT_OFF, RAX);
    // SYS_sendto(os_fd, wr_pool[wr_slot] + wr_off, wr_len, MSG_NOSIGNAL_DONTWAIT, 0, 0)
    a.movsx_rm16(RSI, RBP, FDE_WR_SLOT_OFF);
    a.shl64_ri(RSI, IORING_SLOT_SHIFT);
    a.lea_sib(RSI, RBX, RSI, 0, INST_WR_POOL_OFF);
    a.movzx_rm16(RAX, RBP, FDE_WR_OFF_OFF);
    a.alu64_rr(0x01, RSI, RAX);
    a.mov_rm32(RDI, RBP, FDE_OS_FD_OFF);
    a.mov_ri32(R10, MSG_NOSIGNAL_DONTWAIT);
    a.xor_rr32(R8, R8);
    a.xor_rr32(R9, R9);
    a.mov_ri32(RAX, 44); // SYS_sendto
    a.syscall();
    a.alu64_rr(0x85, RAX, RAX);
    let wr_sync_le0 = a.jcc_fwd(Jcc::Jle);
    a.movzx_rm16(RCX, RBP, FDE_WR_LEN_OFF);
    a.alu64_rr(0x39, RAX, RCX);
    let wr_sync_short = a.jcc_fwd(Jcc::Jb);
    // Fully drained staged remainder! Release wr_slot and continue with caller's write!
    a.mov_mi32(RBP, FDE_WR_OFF_OFF, 0);
    a.mov_rm32(RCX, RBP, FDE_FLAGS_OFF);
    a.alu32_ri(4, RCX, !(FDF_WR_WAITING_POLLOUT as i32));
    a.mov_mr32(RBP, FDE_FLAGS_OFF, RCX);
    a.movsx_rm16(RDI, RBP, FDE_WR_SLOT_OFF);
    a.mov_ri32(RAX, 0xFFFF);
    a.mov_mr16(RBP, FDE_WR_SLOT_OFF, RAX);
    a.call_to(h.free_wr_slot)?;
    // C1: If unregistered (after DEL) and rd_len == 0, reset entry state & release global.fd_owner[vfd].
    a.mov_rm32(RAX, RBP, FDE_REG_EVENTS_OFF);
    a.test32_ri(RAX, FDE_REG_REGISTERED);
    let wr_dr_still_reg = a.jcc_fwd(Jcc::Jne);
    a.movzx_rm16(RAX, RBP, FDE_RD_LEN_OFF);
    a.alu32_rr(0x85, RAX, RAX);
    let wr_dr_still_rd = a.jcc_fwd(Jcc::Jne);
    a.mov_mi32(RBP, FDE_RD_ERR_OFF, 0);
    a.mov_mi32(RBP, FDE_WR_ERR_OFF, 0);
    a.mov_mi32(RBP, FDE_READY_EVENTS_OFF, 0);
    a.mov_rm32(RCX, RBP, FDE_FLAGS_OFF);
    a.alu32_ri(4, RCX, (FDF_IN_READY_Q | FDF_IN_REARM_Q) as i32);
    a.mov_mr32(RBP, FDE_FLAGS_OFF, RCX);
    a.mov_rm64(RAX, R15, SC_VFD_BASE_OFF);
    a.mov_rm64(RDI, RAX, VFD_HDR_GLOBAL_PTR_OFF);
    if !single_threaded {
        a.call_to(h.lock_global_tbl)?;
    }
    a.mov_rm64_sib(RAX, RDI, R12, 3, GLOBAL_FD_OWNER_OFF);
    a.alu64_rr(0x39, RAX, RBX);
    let wr_dr_not_own = a.jcc_fwd(Jcc::Jne);
    a.xor_rr32(RAX, RAX);
    a.mov_mr64_sib(RDI, R12, 3, GLOBAL_FD_OWNER_OFF, RAX);
    let wr_dr_not_own_pos = a.pos();
    a.patch(wr_dr_not_own, wr_dr_not_own_pos)?;
    if !single_threaded {
        a.call_to(h.unlock_global_tbl)?;
    }
    let wr_dr_still_rd_pos = a.pos();
    a.patch(wr_dr_still_rd, wr_dr_still_rd_pos)?;
    let wr_ft_drained_del = a.jmp_fwd();
    let wr_dr_still_reg_pos = a.pos();
    a.patch(wr_dr_still_reg, wr_dr_still_reg_pos)?;
    a.mov_rm32(RCX, RBP, FDE_FLAGS_OFF);
    let wr_sync_drained = a.jmp_fwd();
    let wr_sync_short_pos = a.pos();
    a.patch(wr_sync_short, wr_sync_short_pos)?;
    a.movzx_rm16(RDX, RBP, FDE_WR_OFF_OFF);
    a.alu32_rr(0x01, RDX, RAX);
    a.mov_mr16(RBP, FDE_WR_OFF_OFF, RDX);
    a.alu32_rr(0x29, RCX, RAX);
    a.mov_mr16(RBP, FDE_WR_LEN_OFF, RCX);
    let wr_eagain3 = a.jmp_fwd();
    let wr_sync_le0_pos = a.pos();
    a.patch(wr_sync_le0, wr_sync_le0_pos)?;
    a.alu64_ri(7, RAX, -11); // -EAGAIN
    let wr_eagain4 = a.jcc_fwd(Jcc::Je);
    a.alu64_ri(7, RAX, -4); // -EINTR
    let wr_eagain5 = a.jcc_fwd(Jcc::Je);
    // Fatal send error on staged remainder: free slot & return error
    a.push(RAX);
    a.mov_mi32(RBP, FDE_WR_OFF_OFF, 0);
    a.mov_rm32(RCX, RBP, FDE_FLAGS_OFF);
    a.alu32_ri(4, RCX, !(FDF_WR_WAITING_POLLOUT as i32));
    a.mov_mr32(RBP, FDE_FLAGS_OFF, RCX);
    a.movsx_rm16(RDI, RBP, FDE_WR_SLOT_OFF);
    a.mov_ri32(RCX, 0xFFFF);
    a.mov_mr16(RBP, FDE_WR_SLOT_OFF, RCX);
    a.call_to(h.free_wr_slot)?;
    a.pop(RAX);
    let wr_unlock_sync_err = a.jmp_fwd();

    let wr_no_staged_pos = a.pos();
    a.patch(wr_no_staged, wr_no_staged_pos)?;
    a.patch(wr_sync_drained, wr_no_staged_pos)?;

    // If socket is no longer registered (after DEL), fall through to direct SYS_sendto!
    a.mov_rm32(RAX, RBP, FDE_REG_EVENTS_OFF);
    a.test32_ri(RAX, FDE_REG_REGISTERED);
    let wr_ft_after_del = a.jcc_fwd(Jcc::Je);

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

    // 5. At low concurrency (active_buf_fds <= IORING_LOW_C_SENDTO_MAX_FDS) fall through to direct zero-copy SYS_sendto!
    a.mov_rm32(RAX, RBX, INST_ACTIVE_BUF_FDS_OFF);
    a.alu32_ri(7, RAX, IORING_LOW_C_SENDTO_MAX_FDS as i32);
    let wr_ft_low_c = a.jcc_fwd(Jcc::Jbe);
    // 6. If len > 4096 (e.g., 1 MB Gate 3 response) or no free wr_slot -> fall through to direct SYS_sendto!
    a.alu64_ri(7, R14, IORING_SLOT_BYTES as i32);
    let wr_ft_unlock4 = a.jcc_fwd(Jcc::Ja);
    // 7. Acknowledge before the SEND completes only if the kernel is certain to take every byte:
    // debit the cost from the send credit, refreshing it from `SO_MEMINFO` when it runs low.
    a.lea_sib(R9, R14, R14, 0, SEND_CREDIT_BIAS as i32);
    a.shr64_ri(R9, SEND_CREDIT_SHIFT);
    a.movzx_rm16(RCX, RBP, FDE_CREDIT_OFF);
    a.alu64_rr(0x39, RCX, R9);
    let wr_has_credit = a.jcc_fwd(Jcc::Jae);
    a.call_to(refresh_credit)?;
    a.alu64_rr(0x39, RCX, R9);
    let wr_ft_no_credit = a.jcc_fwd(Jcc::Jb);
    let wr_has_credit_pos = a.pos();
    a.patch(wr_has_credit, wr_has_credit_pos)?;
    a.alu64_rr(0x29, RCX, R9);
    a.mov_mr16(RBP, FDE_CREDIT_OFF, RCX);
    a.call_to(h.alloc_wr_slot)?;
    a.alu64_rr(0x85, RAX, RAX);
    let wr_ft_unlock5 = a.jcc_fwd(Jcc::Js);

    // Copy len bytes from guest src_ptr (r13) -> wr_pool[slot << 12] via GPR fast_memcpy
    a.mov_mr16(RBP, FDE_WR_SLOT_OFF, RAX);
    a.mov_mi32(RBP, FDE_WR_OFF_OFF, 0);
    a.mov_mr16(RBP, FDE_WR_LEN_OFF, R14);
    a.shl64_ri(RAX, IORING_SLOT_SHIFT);
    a.lea_sib(RDI, RBX, RAX, 0, INST_WR_POOL_OFF);
    a.mov_rr(RSI, R13);
    a.mov_rr(RCX, R14);
    a.call_to(h.fast_memcpy)?;
    // Queue IORING_OP_SEND into SQ (0 syscalls!)
    a.mov_rr(RDI, R12);
    a.mov_rr(RSI, RBP);
    a.call_to(h.queue_send)?;
    a.mov_rr(RAX, R14); // return len
    let wr_unlock4 = a.jmp_fwd();

    let wr_eagain_pos = a.pos();
    a.patch_all(
        &[wr_eagain1, wr_eagain2, wr_eagain3, wr_eagain4, wr_eagain5],
        wr_eagain_pos,
    )?;
    a.mov_ri64(RAX, (-11_i64).cast_unsigned()); // -EAGAIN
    let wr_unlock5 = a.jmp_fwd();

    let wr_ft_unlock_pos = a.pos();
    a.patch_all(
        &[
            wr_ft_unlock0,
            wr_ft_unlock1,
            wr_ft_drained_del,
            wr_ft_after_del,
            wr_ft_unlock2,
            wr_ft_unlock3,
            wr_ft_low_c,
            wr_ft_unlock4,
            wr_ft_unlock5,
            wr_ft_no_credit,
        ],
        wr_ft_unlock_pos,
    )?;
    // Every fall-through sends bytes the credit does not account for.
    a.xor_rr32(RAX, RAX);
    a.mov_mr16(RBP, FDE_CREDIT_OFF, RAX);
    a.mov_ri64(RAX, IOURING_FALLTHROUGH);

    let wr_unlock_pos = a.pos();
    a.patch_all(
        &[
            wr_unlock1,
            wr_unlock2,
            wr_unlock_sync_err,
            wr_unlock3,
            wr_unlock4,
            wr_unlock5,
        ],
        wr_unlock_pos,
    )?;
    if !single_threaded {
        a.call_to(h.unlock_inst)?;
        a.call_to(h.release_inst)?;
    }
    if let Some(p) = wr_race_null {
        let wr_pop_ret = a.jmp_fwd();
        let wr_race_null_pos = a.pos();
        a.patch(p, wr_race_null_pos)?;
        a.mov_ri64(RAX, IOURING_FALLTHROUGH);
        let wr_pop_ret_pos = a.pos();
        a.patch(wr_pop_ret, wr_pop_ret_pos)?;
    }
    for &r in [RBX, RBP, R8, R9, R10, R12, R13, R14].iter().rev() {
        a.pop(r);
    }
    a.ret();

    let wr_fast_ft_pos = a.pos();
    a.patch(wr_fast_ft1, wr_fast_ft_pos)?;
    a.patch(wr_fast_ft2, wr_fast_ft_pos)?;
    if let Some(p) = wr_fast_ft3 {
        a.patch(p, wr_fast_ft_pos)?;
    }
    a.mov_ri64(RAX, IOURING_FALLTHROUGH);
    a.ret();
    Ok(write)
}

/// `rbp = entry` -> `rcx` = send credit of its socket, computed from `SO_MEMINFO` as
/// `sndbuf - max(wmem_queued, wmem_alloc)` (0 on error). Clobbers rax, rdx, rsi, rdi, r8, r10, r11.
fn emit_x64_refresh_send_credit(a: &mut X64Buf<'_>) -> Result<usize, AotError> {
    a.align16();
    let start = a.pos();
    a.alu64_ri(5, RSP, 48);
    a.mov_mi32(RSP, 40, SK_MEMINFO_BYTES);
    a.mov_rm32(RDI, RBP, FDE_OS_FD_OFF);
    a.mov_ri32(RSI, SOL_SOCKET);
    a.mov_ri32(RDX, SO_MEMINFO);
    a.mov_rr(R10, RSP);
    a.lea_disp(R8, RSP, 40);
    a.mov_ri32(RAX, 55); // SYS_getsockopt
    a.syscall();
    a.xor_rr32(RCX, RCX);
    a.alu64_rr(0x85, RAX, RAX);
    let failed = a.jcc_fwd(Jcc::Jne);
    a.mov_rm32(RAX, RSP, SK_MEMINFO_WMEM_QUEUED);
    a.mov_rm32(RDX, RSP, SK_MEMINFO_WMEM_ALLOC);
    a.alu64_rr(0x39, RAX, RDX);
    let queued_is_max = a.jcc_fwd(Jcc::Jae);
    a.mov_rr32(RAX, RDX);
    let queued_is_max_pos = a.pos();
    a.patch(queued_is_max, queued_is_max_pos)?;
    a.mov_rm32(RCX, RSP, SK_MEMINFO_SNDBUF);
    a.alu32_ri(7, RCX, SEND_CREDIT_SNDBUF_CAP as i32);
    let capped = a.jcc_fwd(Jcc::Jbe);
    a.mov_ri32(RCX, SEND_CREDIT_SNDBUF_CAP);
    let capped_pos = a.pos();
    a.patch(capped, capped_pos)?;
    a.alu64_rr(0x29, RCX, RAX);
    let not_negative = a.jcc_fwd(Jcc::Jns);
    a.xor_rr32(RCX, RCX);
    let not_negative_pos = a.pos();
    a.patch(not_negative, not_negative_pos)?;
    a.shr64_ri(RCX, SEND_CREDIT_SHIFT);
    a.alu64_ri(7, RCX, 0xFFFF);
    let fits = a.jcc_fwd(Jcc::Jbe);
    a.mov_ri32(RCX, 0xFFFF);
    let done_pos = a.pos();
    a.patch(fits, done_pos)?;
    a.patch(failed, done_pos)?;
    a.alu64_ri(0, RSP, 48);
    a.ret();
    Ok(start)
}

fn emit_x64_stub_close(
    a: &mut X64Buf<'_>,
    h: &X64Helpers,
    single_threaded: bool,
) -> Result<usize, AotError> {
    // Internal helper: clean_vfd_in_inst (rbx = inst [refcnt owned in MT], r12 = vfd, r13 = global, r15 = meta).
    // Locks inst, cancels/drains/resets entries[vfd] if registered/inflight/owned, unlocks & releases inst.
    // Preserves rbp, r12, r13, r15.
    a.align16();
    let clean_vfd_in_inst = a.pos();
    a.push(R14);
    if !single_threaded {
        a.call_to(h.lock_inst)?;
    }
    a.mov_rm32(RAX, RBX, INST_CLOSING_OFF);
    a.alu32_rr(0x85, RAX, RAX);
    let cvi_skip = a.jcc_fwd(Jcc::Jne);
    a.lea_fde(R14, RBX, R12, RAX);
    // Check if vfd has any state in this inst (registered, inflight, aux_registered, slots, or fd_owner == inst)
    a.mov_rm32(RAX, R14, FDE_REG_EVENTS_OFF);
    a.test32_ri(RAX, FDE_REG_REGISTERED);
    let cvi_do1 = a.jcc_fwd(Jcc::Jne);
    a.mov_rm32(RAX, R14, FDE_FLAGS_OFF);
    a.test32_ri(RAX, FDF_ANY_INFLIGHT | FDF_AUX_REGISTERED);
    let cvi_do2 = a.jcc_fwd(Jcc::Jne);
    a.movsx_rm16(RAX, R14, FDE_RD_SLOT_OFF);
    a.alu64_rr(0x85, RAX, RAX);
    let cvi_do3 = a.jcc_fwd(Jcc::Jns);
    a.movsx_rm16(RAX, R14, FDE_WR_SLOT_OFF);
    a.alu64_rr(0x85, RAX, RAX);
    let cvi_do4 = a.jcc_fwd(Jcc::Jns);
    a.mov_rm64_sib(RAX, R13, R12, 3, GLOBAL_FD_OWNER_OFF);
    a.alu64_rr(0x39, RAX, RBX);
    let cvi_skip2 = a.jcc_fwd(Jcc::Jne);

    let cvi_do_pos = a.pos();
    a.patch_all(&[cvi_do1, cvi_do2, cvi_do3, cvi_do4], cvi_do_pos)?;
    // Decrement INST_ACTIVE_BUF_FDS_OFF if entry was registered with FDF_CAN_BUF_IO
    a.mov_rm32(RAX, R14, FDE_REG_EVENTS_OFF);
    a.test32_ri(RAX, FDE_REG_REGISTERED);
    let cvi_not_buf1 = a.jcc_fwd(Jcc::Je);
    a.mov_rm32(RAX, R14, FDE_FLAGS_OFF);
    a.test32_ri(RAX, FDF_CAN_BUF_IO);
    let cvi_not_buf2 = a.jcc_fwd(Jcc::Je);
    a.mov_rm32(RAX, RBX, INST_ACTIVE_BUF_FDS_OFF);
    a.alu32_rr(0x85, RAX, RAX);
    let cvi_not_buf3 = a.jcc_fwd(Jcc::Je);
    a.alu32_ri(5, RAX, 1);
    a.mov_mr32(RBX, INST_ACTIVE_BUF_FDS_OFF, RAX);
    let cvi_not_buf_pos = a.pos();
    a.patch(cvi_not_buf1, cvi_not_buf_pos)?;
    a.patch(cvi_not_buf2, cvi_not_buf_pos)?;
    a.patch(cvi_not_buf3, cvi_not_buf_pos)?;
    a.mov_mi32(R14, FDE_REG_EVENTS_OFF, 0);
    a.mov_mi32(R14, FDE_READY_EVENTS_OFF, 0);
    a.mov_rr(RDI, R12);
    a.mov_rr(RSI, R14);
    a.mov_ri32(RDX, 1); // flush pending writes BEFORE cancelling read/poll!
    a.call_to(h.cancel_and_drain)?;
    // Hand any staged remainder to the kernel before its slot is released.
    a.mov_rr(RSI, R14);
    a.call_to(h.send_staged)?;
    a.alu32_rr(0x85, RAX, RAX);
    let cvi_sent = a.jcc_fwd(Jcc::Je);
    a.mov_mr64(RSP, 16, RAX); // caller's "bytes lost" flag, above r14 and the return address
    let cvi_sent_pos = a.pos();
    a.patch(cvi_sent, cvi_sent_pos)?;
    a.xor_rr32(RAX, RAX);
    a.mov_mr16(R14, FDE_CREDIT_OFF, RAX);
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
    // Clear fd_owner[vfd] under global_table_lock if == inst
    if !single_threaded {
        a.mov_rr(RDI, R13);
        a.call_to(h.lock_global_tbl)?;
    }
    a.mov_rm64_sib(RAX, R13, R12, 3, GLOBAL_FD_OWNER_OFF);
    a.alu64_rr(0x39, RAX, RBX);
    let cvi_not_owner = a.jcc_fwd(Jcc::Jne);
    a.xor_rr32(RCX, RCX);
    a.mov_mr64_sib(R13, R12, 3, GLOBAL_FD_OWNER_OFF, RCX);
    let cvi_not_owner_pos = a.pos();
    a.patch(cvi_not_owner, cvi_not_owner_pos)?;
    if !single_threaded {
        a.call_to(h.unlock_global_tbl)?;
    }

    let cvi_skip_pos = a.pos();
    a.patch(cvi_skip, cvi_skip_pos)?;
    a.patch(cvi_skip2, cvi_skip_pos)?;
    if !single_threaded {
        a.call_to(h.unlock_inst)?;
        a.call_to(h.release_inst)?;
    }
    a.pop(R14);
    a.ret();

    // =====================================================================
    // Public Stub 6: IoUringClose
    // In: rdi = guest vfd (already claimed with VFD_TAG_CLAIMING), rsi = old tag_flags, r15 = meta.
    // Out: rax bit 0 = ring_fd ownership transferred to release_inst (skip SYS_close),
    //      rax bit 1 = bytes already acknowledged to the guest could not be sent.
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
    a.xor_rr32(RAX, RAX);
    a.push(RAX); // [rsp]: "bytes lost" flag
    a.mov_rr32(RAX, RSI);
    a.alu32_ri(4, RAX, VFD_KIND_MASK as i32);
    a.alu32_ri(7, RAX, VFD_KIND_EPOLL as i32);
    let cl_is_epoll = a.jcc_fwd(Jcc::Je);

    // --- Closing SOCKET or EVENTFD (B4: clean ALL live epfd instances!) ---
    a.alu32_ri(7, RAX, VFD_KIND_SOCKET as i32);
    let cl_is_sock = a.jcc_fwd(Jcc::Je);
    a.alu32_ri(7, RAX, VFD_KIND_EVENTFD as i32);
    let cl_done_zero1 = a.jcc_fwd(Jcc::Jne);
    let cl_is_sock_pos = a.pos();
    a.patch(cl_is_sock, cl_is_sock_pos)?;
    // Snapshot active epfd metadata under global_table_lock
    if !single_threaded {
        a.mov_rr(RDI, R13);
        a.call_to(h.lock_global_tbl)?;
    }
    a.mov_rm32(RAX, R13, GLOBAL_ACTIVE_EP_CNT_OFF);
    a.mov_rm64(RBP, R13, GLOBAL_ACTIVE_BM_LO_OFF);
    a.mov_rm32(R14, R13, GLOBAL_ACTIVE_HI_CNT_OFF);
    if !single_threaded {
        a.call_to(h.unlock_global_tbl)?;
    }
    a.alu32_rr(0x85, RAX, RAX);
    let cl_done_zero2 = a.jcc_fwd(Jcc::Je);
    a.alu32_rr(0x85, R14, R14);
    let cl_scan_all = a.jcc_fwd(Jcc::Jne);
    // O(active epfds) fast loop over GLOBAL_ACTIVE_BM_LO (epfds 0..63)
    let cl_bm_lp = a.pos();
    a.alu64_rr(0x85, RBP, RBP);
    let cl_bm_done = a.jcc_fwd(Jcc::Je);
    a.bsf64(RSI, RBP); // epfd = ctz(bm)
    a.mov_rr(RDX, RBP);
    a.alu64_ri(5, RDX, 1);
    a.alu64_rr(0x21, RBP, RDX); // bm &= bm - 1
    if single_threaded {
        a.mov_rm64_sib(RAX, R13, RSI, 3, GLOBAL_EP_INST_OFF);
    } else {
        a.mov_rr(RDI, R13);
        a.call_to(h.acquire_inst_ep)?;
    }
    a.alu64_rr(0x85, RAX, RAX);
    a.jcc_to(Jcc::Je, cl_bm_lp)?;
    a.mov_rr(RBX, RAX);
    a.call_to(clean_vfd_in_inst)?;
    a.jmp_to(cl_bm_lp)?;
    // Fallback full scan 3..1024 when any active epfd >= 64
    let cl_scan_all_pos = a.pos();
    a.patch(cl_scan_all, cl_scan_all_pos)?;
    a.mov_ri32(RBP, 3);
    let cl_all_lp = a.pos();
    if single_threaded {
        a.mov_rm64_sib(RAX, R13, RBP, 3, GLOBAL_EP_INST_OFF);
    } else {
        a.mov_rr(RDI, R13);
        a.mov_rr(RSI, RBP);
        a.call_to(h.acquire_inst_ep)?;
    }
    a.alu64_rr(0x85, RAX, RAX);
    let cl_all_next = a.jcc_fwd(Jcc::Je);
    a.mov_rr(RBX, RAX);
    a.call_to(clean_vfd_in_inst)?;
    let cl_all_next_pos = a.pos();
    a.patch(cl_all_next, cl_all_next_pos)?;
    a.alu32_ri(0, RBP, 1);
    a.alu32_ri(7, RBP, 1024);
    a.jcc_to(Jcc::Jb, cl_all_lp)?;
    let cl_bm_done_pos = a.pos();
    a.patch(cl_bm_done, cl_bm_done_pos)?;
    a.xor_rr32(RAX, RAX);
    let cl_ret_jmp1 = a.jmp_fwd();

    // --- Closing EPOLL VFD (B1: atomic refcnt + INST_CLOSING + NOP wakeup!) ---
    let cl_is_epoll_pos = a.pos();
    a.patch(cl_is_epoll, cl_is_epoll_pos)?;
    // Detach global.ep_inst[epfd] = 0 under global_table_lock, transferring table's +1 ref to us!
    if !single_threaded {
        a.mov_rr(RDI, R13);
        a.call_to(h.lock_global_tbl)?;
    }
    a.mov_rm64_sib(RBX, R13, R12, 3, GLOBAL_EP_INST_OFF);
    a.alu64_rr(0x85, RBX, RBX);
    let cl_ep_not_uring = a.jcc_fwd(Jcc::Je);
    a.xor_rr32(RAX, RAX);
    a.mov_mr64_sib(R13, R12, 3, GLOBAL_EP_INST_OFF, RAX);
    a.mov_rm32(RAX, R13, GLOBAL_ACTIVE_EP_CNT_OFF);
    a.alu32_rr(0x85, RAX, RAX);
    let cl_cnt_z = a.jcc_fwd(Jcc::Je);
    a.alu32_ri(5, RAX, 1);
    a.mov_mr32(R13, GLOBAL_ACTIVE_EP_CNT_OFF, RAX);
    let cl_cnt_z_pos = a.pos();
    a.patch(cl_cnt_z, cl_cnt_z_pos)?;
    a.alu32_ri(7, R12, 64);
    let cl_ep_hi = a.jcc_fwd(Jcc::Jae);
    a.btr64_mr(R13, GLOBAL_ACTIVE_BM_LO_OFF, R12);
    let cl_ep_bm_done = a.jmp_fwd();
    let cl_ep_hi_pos = a.pos();
    a.patch(cl_ep_hi, cl_ep_hi_pos)?;
    a.mov_rm32(RAX, R13, GLOBAL_ACTIVE_HI_CNT_OFF);
    a.alu32_rr(0x85, RAX, RAX);
    let cl_hi_z = a.jcc_fwd(Jcc::Je);
    a.alu32_ri(5, RAX, 1);
    a.mov_mr32(R13, GLOBAL_ACTIVE_HI_CNT_OFF, RAX);
    let cl_hi_z_pos = a.pos();
    a.patch(cl_hi_z, cl_hi_z_pos)?;
    let cl_ep_bm_done_pos = a.pos();
    a.patch(cl_ep_bm_done, cl_ep_bm_done_pos)?;
    if !single_threaded {
        a.call_to(h.unlock_global_tbl)?;
        // Acquire inst.lock, mark INST_CLOSING = 1, and clear all global.fd_owner[*] == inst
        a.call_to(h.lock_inst)?;
    }
    a.mov_mi32(RBX, INST_CLOSING_OFF, 1);
    if !single_threaded {
        a.mov_rr(RDI, R13);
        a.call_to(h.lock_global_tbl)?;
    }
    a.mov_ri32(R14, 3);
    let ep_clr_own_lp = a.pos();
    a.mov_rm64_sib(RAX, R13, R14, 3, GLOBAL_FD_OWNER_OFF);
    a.alu64_rr(0x39, RAX, RBX);
    let ep_clr_skip = a.jcc_fwd(Jcc::Jne);
    a.xor_rr32(RCX, RCX);
    a.mov_mr64_sib(R13, R14, 3, GLOBAL_FD_OWNER_OFF, RCX);
    let ep_clr_skip_pos = a.pos();
    a.patch(ep_clr_skip, ep_clr_skip_pos)?;
    a.alu32_ri(0, R14, 1);
    a.alu32_ri(7, R14, 1024);
    a.jcc_to(Jcc::Jb, ep_clr_own_lp)?;
    if !single_threaded {
        a.call_to(h.unlock_global_tbl)?;
    }

    // Cancel & drain every VFD 3..1024 inflight or registered in aux_epfd in this inst!
    a.mov_ri32(R14, 3);
    let ep_cl_lp = a.pos();
    a.lea_fde(RBP, RBX, R14, RAX);
    a.mov_rm32(RAX, RBP, FDE_FLAGS_OFF);
    a.test32_ri(RAX, FDF_ANY_INFLIGHT | FDF_AUX_REGISTERED);
    let ep_cl_skip = a.jcc_fwd(Jcc::Je);
    a.mov_rr(RDI, R14);
    a.mov_rr(RSI, RBP);
    a.mov_ri32(RDX, 1); // flush_wr_first = 1
    a.call_to(h.cancel_and_drain)?;
    let ep_cl_skip_pos = a.pos();
    a.patch(ep_cl_skip, ep_cl_skip_pos)?;
    // The sockets stay open, but the instance that owns their staged bytes is going away.
    a.mov_rr(RSI, RBP);
    a.call_to(h.send_staged)?;
    a.alu32_rr(0x85, RAX, RAX);
    let ep_cl_sent = a.jcc_fwd(Jcc::Je);
    a.mov_mr64(RSP, 0, RAX);
    let ep_cl_sent_pos = a.pos();
    a.patch(ep_cl_sent, ep_cl_sent_pos)?;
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
    // B1: If another thread (e.g. TaskSpawn worker in IoUringWait) still holds inst (refcnt > 1),
    // submit a wake-up IORING_OP_NOP so it exits io_uring_enter immediately without waiting for timeout!
    a.mov_rm32(RAX, RBX, INST_REFCNT_OFF);
    a.alu32_ri(7, RAX, 1);
    let ep_no_wake = a.jcc_fwd(Jcc::Jbe);
    a.call_to(h.alloc_sqe)?;
    a.mov_mi8(RAX, 0, IORING_OP_NOP);
    a.mov_ri32(RCX, UD_OP_CANCEL << 16);
    a.mov_mr64(RAX, 32, RCX);
    a.call_to(h.flush_sq)?;
    let ep_no_wake_pos = a.pos();
    a.patch(ep_no_wake, ep_no_wake_pos)?;

    if !single_threaded {
        a.call_to(h.unlock_inst)?;
    }
    a.mov_ri32(RAX, 1); // ring_fd teardown owned by release_inst (1->0) -> skip SYS_close in caller!
    a.call_to(h.release_inst)?;
    let cl_ret_jmp2 = a.jmp_fwd();

    let cl_ep_not_uring_pos = a.pos();
    a.patch(cl_ep_not_uring, cl_ep_not_uring_pos)?;
    if !single_threaded {
        a.call_to(h.unlock_global_tbl)?;
    }
    let cl_done_zero_pos = a.pos();
    a.patch(cl_done_zero1, cl_done_zero_pos)?;
    a.patch(cl_done_zero2, cl_done_zero_pos)?;
    a.xor_rr32(RAX, RAX);

    let cl_ret_pos = a.pos();
    a.patch(cl_ret_jmp1, cl_ret_pos)?;
    a.patch(cl_ret_jmp2, cl_ret_pos)?;
    a.pop(R11);
    a.shl64_ri(R11, 1);
    a.alu64_rr(0x09, RAX, R11);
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
const X7: u8 = 7;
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
const A64_SYS_CLOCK_GETTIME: u16 = 113;
const A64_SYS_SENDTO: u16 = 206;
const A64_SYS_SETSOCKOPT: u16 = 208;
const A64_SYS_GETSOCKOPT: u16 = 209;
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
    fn blr(&mut self, rn: u8) {
        self.emit(0xD63F_0000 | (u32::from(rn & 31) << 5));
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
    lock_global_tbl: usize,
    unlock_global_tbl: usize,
    acquire_inst_ep: usize,
    acquire_inst_fd: usize,
    release_inst: usize,
    aux_sync_fd: usize,
    mono_now_ns: usize,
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
    lock_global_tbl: usize,
    unlock_global_tbl: usize,
    acquire_inst_ep: usize,
    acquire_inst_fd: usize,
    release_inst: usize,
    aux_sync_fd: usize,
    mono_now_ns: usize,
    queue_poll_in: usize,
    queue_poll_out: usize,
    queue_read: usize,
    queue_send: usize,
    reap_cqes: usize,
    cancel_and_drain: usize,
    probe_env: usize,
    flush_all: usize,
    send_staged: usize,
}

/// Emits the complete Linux `AArch64` `io_uring` runtime helper bundle into `code`
/// and returns the entry offsets of the 7 public hooks.
///
/// Mirrors the exact state machine, DMA/CQE lifetime invariants, and fallback rules
/// of [`emit_x86_64_io_uring_bundle`].
pub(crate) fn emit_aarch64_io_uring_bundle(
    code: &mut Vec<u8>,
    _single_threaded: bool,
) -> Result<IoUringStubOffsets, AotError> {
    let mut a = A64Buf::new(code);
    let c = emit_a64_core_helpers(&mut a)?;
    let (queue_poll_in, queue_poll_out, queue_read, queue_send) = emit_a64_op_helpers(&mut a, &c)?;
    let reap_cqes = emit_a64_reap_cqes(&mut a, &c, queue_poll_in, queue_poll_out, queue_send)?;
    let (cancel_and_drain, probe_env, flush_all) =
        emit_a64_cancel_env_flush(&mut a, &c, reap_cqes)?;
    let (send_staged, exit_drain) = emit_a64_staged_drain(&mut a, &c, flush_all, cancel_and_drain)?;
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
        lock_global_tbl: c.lock_global_tbl,
        unlock_global_tbl: c.unlock_global_tbl,
        acquire_inst_ep: c.acquire_inst_ep,
        acquire_inst_fd: c.acquire_inst_fd,
        release_inst: c.release_inst,
        aux_sync_fd: c.aux_sync_fd,
        mono_now_ns: c.mono_now_ns,
        queue_poll_in,
        queue_poll_out,
        queue_read,
        queue_send,
        reap_cqes,
        cancel_and_drain,
        probe_env,
        flush_all,
        send_staged,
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
        flush_all: exit_drain,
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

    let ra = emit_a64_ref_aux_helpers(a, alloc_sqe)?;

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
        lock_global_tbl: ra.lock_global_tbl,
        unlock_global_tbl: ra.unlock_global_tbl,
        acquire_inst_ep: ra.acquire_inst_ep,
        acquire_inst_fd: ra.acquire_inst_fd,
        release_inst: ra.release_inst,
        aux_sync_fd: ra.aux_sync_fd,
        mono_now_ns: ra.mono_now_ns,
    })
}

fn emit_a64_ref_aux_helpers(
    a: &mut A64Buf<'_>,
    alloc_sqe: usize,
) -> Result<RefAuxHelpers, AotError> {
    // Helper 10a: lock_global_tbl (X14 = global). Clobbers X9, X10, X11.
    a.align16();
    let lock_global_tbl = a.pos();
    a.add_imm(X9, X14, GLOBAL_TABLE_LOCK_OFF as u16);
    a.movz(X10, 1, 0);
    let lg_lp = a.pos();
    a.ldaxr_w(X11, X9);
    let lg_busy = a.cbnz_fwd(X11);
    a.stlxr_w(X11, X10, X9);
    let lg_ok = a.cbz_fwd(X11);
    let lg_busy_pos = a.pos();
    a.patch_cond(lg_busy, lg_busy_pos)?;
    a.yield_ins();
    a.b_to(lg_lp)?;
    let lg_ok_pos = a.pos();
    a.patch_cond(lg_ok, lg_ok_pos)?;
    a.ret();

    // Helper 10b: unlock_global_tbl (X14 = global). Clobbers X9.
    a.align16();
    let unlock_global_tbl = a.pos();
    a.add_imm(X9, X14, GLOBAL_TABLE_LOCK_OFF as u16);
    a.stlr_w(XZR, X9);
    a.ret();

    // Helper 10c: acquire_inst_ep (X0 = epfd_vfd, X28 = meta) -> X19 = inst (refcnt++ or 0), X20 = global.
    // Preserves X0..X7, X21..X26, X28, X29.
    a.align16();
    let acquire_inst_ep = a.pos();
    a.movz(X19, 0, 0);
    a.ldr_x(X9, X28, SC_VFD_BASE_OFF as u32);
    a.ldr_x(X20, X9, VFD_HDR_GLOBAL_PTR_OFF as u32);
    let aie_null = a.cbz_fwd(X20);
    a.sub_imm(SP, SP, 16);
    a.str_x(X30, SP, 0);
    a.mov_x(X14, X20);
    a.bl_to(lock_global_tbl)?;
    a.add_x_lsl(X9, X20, X0, 3);
    a.ldr_x(X19, X9, 0);
    let aie_none = a.cbz_fwd(X19);
    a.add_imm(X9, X19, INST_REFCNT_OFF as u16);
    let aie_inc = a.pos();
    a.ldaxr_w(X10, X9);
    a.add_w_imm(X10, X10, 1);
    a.stlxr_w(X11, X10, X9);
    a.cbnz_to(X11, aie_inc)?;
    let aie_none_pos = a.pos();
    a.patch_cond(aie_none, aie_none_pos)?;
    a.mov_x(X14, X20);
    a.bl_to(unlock_global_tbl)?;
    a.ldr_x(X30, SP, 0);
    a.add_imm(SP, SP, 16);
    let aie_null_pos = a.pos();
    a.patch_cond(aie_null, aie_null_pos)?;
    a.ret();

    // Helper 10d: acquire_inst_fd (X0 = vfd, X28 = meta) -> X19 = inst (refcnt++ or 0), X20 = global.
    // Preserves X0..X7, X21..X26, X28, X29.
    a.align16();
    let acquire_inst_fd = a.pos();
    a.movz(X19, 0, 0);
    a.ldr_x(X9, X28, SC_VFD_BASE_OFF as u32);
    a.ldr_x(X20, X9, VFD_HDR_GLOBAL_PTR_OFF as u32);
    let aif_null = a.cbz_fwd(X20);
    a.sub_imm(SP, SP, 16);
    a.str_x(X30, SP, 0);
    a.mov_x(X14, X20);
    a.bl_to(lock_global_tbl)?;
    a.add_u32_off(X9, X20, GLOBAL_FD_OWNER_OFF as u32);
    a.add_x_lsl(X9, X9, X0, 3);
    a.ldr_x(X19, X9, 0);
    let aif_none = a.cbz_fwd(X19);
    a.add_imm(X9, X19, INST_REFCNT_OFF as u16);
    let aif_inc = a.pos();
    a.ldaxr_w(X10, X9);
    a.add_w_imm(X10, X10, 1);
    a.stlxr_w(X11, X10, X9);
    a.cbnz_to(X11, aif_inc)?;
    let aif_none_pos = a.pos();
    a.patch_cond(aif_none, aif_none_pos)?;
    a.mov_x(X14, X20);
    a.bl_to(unlock_global_tbl)?;
    a.ldr_x(X30, SP, 0);
    a.add_imm(SP, SP, 16);
    let aif_null_pos = a.pos();
    a.patch_cond(aif_null, aif_null_pos)?;
    a.ret();

    // Helper 10e: release_inst (X19 = inst). Preserves X0, X20..X26, X28, X29.
    // Atomic refcnt-- (1 -> 0 destroys aux_epfd, sqes, sq_ring, ring_fd, inst).
    a.align16();
    let release_inst = a.pos();
    a.add_imm(X9, X19, INST_REFCNT_OFF as u16);
    let ri_dec = a.pos();
    a.ldaxr_w(X10, X9);
    a.sub_w_imm(X11, X10, 1);
    a.stlxr_w(X12, X11, X9);
    a.cbnz_to(X12, ri_dec)?;
    a.cmp_imm(X10, 1);
    let ri_keep = a.b_cond_fwd(CC_NE);
    a.sub_imm(SP, SP, 16);
    a.stp_x(X0, X30, SP, 0);
    a.ldrsw(X0, X19, INST_AUX_EPFD_OFF as u32);
    a.cmp_imm(X0, 0);
    let ri_no_aux = a.b_cond_fwd(CC_LT);
    a.movz(X8, A64_SYS_CLOSE, 0);
    a.svc0();
    let ri_no_aux_pos = a.pos();
    a.patch_cond(ri_no_aux, ri_no_aux_pos)?;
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
    a.ldp_x(X0, X30, SP, 0);
    a.add_imm(SP, SP, 16);
    let ri_keep_pos = a.pos();
    a.patch_cond(ri_keep, ri_keep_pos)?;
    a.ret();

    // Helper 10f: aux_sync_fd (X19 = inst, X0 = vfd, X1 = entry, X28 = meta).
    // Synchronises `entry`'s aux_epfd registration with FDF_AUX_POLL_IN | FDF_AUX_POLL_OUT.
    // Relocates aux_epfd >= 3 (N3) and writes epoll_event to INST_AUX_CTL_EV_OFF (separate from EV_BUF).
    // Preserves X0, X1, X19..X26, X28, X29.
    a.align16();
    let aux_sync_fd = a.pos();
    a.sub_imm(SP, SP, 32);
    a.stp_x(X0, X1, SP, 0);
    a.str_x(X30, SP, 16);
    a.mov_x(X12, X0); // vfd
    a.mov_x(X13, X1); // entry
    a.ldr_w(X9, X13, FDE_FLAGS_OFF as u32);
    a.movz(X10, (FDF_AUX_POLL_IN | FDF_AUX_POLL_OUT) as u16, 0);
    a.tst_x(X9, X10);
    let as_want = a.b_cond_fwd(CC_NE);
    // Neither IN nor OUT desired in aux_epfd: DEL if FDF_AUX_REGISTERED
    a.movz(X10, FDF_AUX_REGISTERED as u16, 0);
    a.tst_x(X9, X10);
    let as_done1 = a.b_cond_fwd(CC_EQ);
    a.bic_x(X9, X9, X10);
    a.str_w(X9, X13, FDE_FLAGS_OFF as u32);
    a.ldr_w(X10, X19, INST_AUX_COUNT_OFF as u32);
    let as_cz = a.cbz_fwd(X10);
    a.sub_w_imm(X10, X10, 1);
    a.str_w(X10, X19, INST_AUX_COUNT_OFF as u32);
    let as_cz_pos = a.pos();
    a.patch_cond(as_cz, as_cz_pos)?;
    a.ldrsw(X0, X19, INST_AUX_EPFD_OFF as u32);
    a.cmp_imm(X0, 0);
    let as_done2 = a.b_cond_fwd(CC_LT);
    a.movz(X1, 2, 0); // EPOLL_CTL_DEL
    a.ldr_w(X2, X13, FDE_OS_FD_OFF as u32);
    a.movz(X3, 0, 0);
    a.movz(X8, A64_SYS_EPOLL_CTL, 0);
    a.svc0();
    let as_del_done = a.b_fwd();

    // Want EPOLLONESHOT registration/mod in aux_epfd
    let as_want_pos = a.pos();
    a.patch_cond(as_want, as_want_pos)?;
    a.ldrsw(X0, X19, INST_AUX_EPFD_OFF as u32);
    a.cmp_imm(X0, 0);
    let as_has_ep = a.b_cond_fwd(CC_GE);
    a.mov_imm64(X0, 0x80000); // EPOLL_CLOEXEC
    a.movz(X8, A64_SYS_EPOLL_CREATE1, 0);
    a.svc0();
    a.cmp_imm(X0, 0);
    let as_fail1 = a.b_cond_fwd(CC_LT);
    // N3: Relocate aux_epfd >= 3 via F_DUPFD_CLOEXEC
    a.cmp_imm(X0, 3);
    let as_ge3 = a.b_cond_fwd(CC_GE);
    a.mov_x(X14, X0); // old_fd
    a.movz(X1, LINUX_F_DUPFD_CLOEXEC as u16, 0);
    a.movz(X2, 3, 0);
    a.movz(X8, A64_SYS_FCNTL, 0);
    a.svc0();
    a.mov_x(X15, X0); // new_fd
    a.mov_x(X0, X14);
    a.movz(X8, A64_SYS_CLOSE, 0);
    a.svc0();
    a.cmp_imm(X15, 0);
    let as_fail2 = a.b_cond_fwd(CC_LT);
    a.mov_x(X0, X15);
    let as_ge3_pos = a.pos();
    a.patch_cond(as_ge3, as_ge3_pos)?;
    a.str_w(X0, X19, INST_AUX_EPFD_OFF as u32);
    let as_has_ep_pos = a.pos();
    a.patch_cond(as_has_ep, as_has_ep_pos)?;
    // Reload vfd/entry after possible syscalls
    a.ldp_x(X12, X13, SP, 0);
    // Compute mask in X14 = 0x4000_0000 (EPOLLONESHOT) | (OUT?4:0) | (IN?(reg&1):0)
    a.ldr_w(X9, X13, FDE_FLAGS_OFF as u32);
    a.mov_imm64(X14, 0x4000_0000);
    a.movz(X10, FDF_AUX_POLL_OUT as u16, 0);
    a.tst_x(X9, X10);
    let as_no_o = a.b_cond_fwd(CC_EQ);
    a.movz(X10, 4, 0);
    a.orr_x(X14, X14, X10);
    let as_no_o_pos = a.pos();
    a.patch_cond(as_no_o, as_no_o_pos)?;
    a.movz(X10, FDF_AUX_POLL_IN as u16, 0);
    a.tst_x(X9, X10);
    let as_no_i = a.b_cond_fwd(CC_EQ);
    a.ldr_w(X10, X13, FDE_REG_EVENTS_OFF as u32);
    a.movz(X11, 1, 0);
    a.and_x(X10, X10, X11);
    a.orr_x(X14, X14, X10);
    let as_no_i_pos = a.pos();
    a.patch_cond(as_no_i, as_no_i_pos)?;
    // Build AArch64 16B epoll_event at X19 + INST_AUX_CTL_EV_OFF (496)
    a.add_u32_off(X3, X19, INST_AUX_CTL_EV_OFF as u32);
    a.str_w(X14, X3, 0);
    a.str_w(XZR, X3, 4);
    a.str_x(X12, X3, 8);
    // Choose MOD if FDF_AUX_REGISTERED, else ADD
    a.movz(X10, FDF_AUX_REGISTERED as u16, 0);
    a.tst_x(X9, X10);
    let as_do_mod = a.b_cond_fwd(CC_NE);
    a.ldrsw(X0, X19, INST_AUX_EPFD_OFF as u32);
    a.movz(X1, 1, 0); // EPOLL_CTL_ADD
    a.ldr_w(X2, X13, FDE_OS_FD_OFF as u32);
    a.movz(X8, A64_SYS_EPOLL_CTL, 0);
    a.svc0();
    a.cmn_imm(X0, 17); // -EEXIST -> MOD
    let as_ctl_chk = a.b_cond_fwd(CC_NE);
    a.ldrsw(X0, X19, INST_AUX_EPFD_OFF as u32);
    a.movz(X1, 3, 0); // EPOLL_CTL_MOD
    a.ldr_w(X2, X13, FDE_OS_FD_OFF as u32);
    a.add_u32_off(X3, X19, INST_AUX_CTL_EV_OFF as u32);
    a.movz(X8, A64_SYS_EPOLL_CTL, 0);
    a.svc0();
    let as_ctl_chk2 = a.b_fwd();

    let as_do_mod_pos = a.pos();
    a.patch_cond(as_do_mod, as_do_mod_pos)?;
    a.ldrsw(X0, X19, INST_AUX_EPFD_OFF as u32);
    a.movz(X1, 3, 0); // EPOLL_CTL_MOD
    a.ldr_w(X2, X13, FDE_OS_FD_OFF as u32);
    a.movz(X8, A64_SYS_EPOLL_CTL, 0);
    a.svc0();
    a.cmn_imm(X0, 2); // -ENOENT -> ADD
    let as_ctl_chk3 = a.b_cond_fwd(CC_NE);
    a.ldrsw(X0, X19, INST_AUX_EPFD_OFF as u32);
    a.movz(X1, 1, 0); // EPOLL_CTL_ADD
    a.ldr_w(X2, X13, FDE_OS_FD_OFF as u32);
    a.add_u32_off(X3, X19, INST_AUX_CTL_EV_OFF as u32);
    a.movz(X8, A64_SYS_EPOLL_CTL, 0);
    a.svc0();

    let as_chk_pos = a.pos();
    a.patch_cond(as_ctl_chk, as_chk_pos)?;
    a.patch_b(as_ctl_chk2, as_chk_pos)?;
    a.patch_cond(as_ctl_chk3, as_chk_pos)?;
    a.cmp_imm(X0, 0);
    let as_ctl_ok = a.b_cond_fwd(CC_GE);
    // epoll_ctl failed: clear desired aux flags so we don't leak inflight state
    a.ldr_x(X13, SP, 8);
    a.ldr_w(X9, X13, FDE_FLAGS_OFF as u32);
    a.movz(X10, (FDF_AUX_POLL_IN | FDF_AUX_POLL_OUT) as u16, 0);
    a.bic_x(X9, X9, X10);
    a.str_w(X9, X13, FDE_FLAGS_OFF as u32);
    let as_fail3 = a.b_fwd();

    let as_ctl_ok_pos = a.pos();
    a.patch_cond(as_ctl_ok, as_ctl_ok_pos)?;
    a.ldr_x(X13, SP, 8);
    a.ldr_w(X9, X13, FDE_FLAGS_OFF as u32);
    a.movz(X10, FDF_AUX_REGISTERED as u16, 0);
    a.tst_x(X9, X10);
    let as_alr_reg = a.b_cond_fwd(CC_NE);
    a.orr_x(X9, X9, X10);
    a.str_w(X9, X13, FDE_FLAGS_OFF as u32);
    a.ldr_w(X9, X19, INST_AUX_COUNT_OFF as u32);
    a.add_w_imm(X9, X9, 1);
    a.str_w(X9, X19, INST_AUX_COUNT_OFF as u32);
    let as_alr_reg_pos = a.pos();
    a.patch_cond(as_alr_reg, as_alr_reg_pos)?;
    a.ldr_w(X9, X19, INST_AUX_POLL_INFLIGHT_OFF as u32);
    let as_armed = a.cbnz_fwd(X9);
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

    let as_done_pos = a.pos();
    a.patch_all_cond(
        &[as_done1, as_done2, as_fail1, as_fail2, as_armed],
        as_done_pos,
    )?;
    a.patch_b(as_del_done, as_done_pos)?;
    a.patch_b(as_fail3, as_done_pos)?;
    a.ldp_x(X0, X1, SP, 0);
    a.ldr_x(X30, SP, 16);
    a.add_imm(SP, SP, 32);
    a.ret();

    // Helper 10g: mono_now_ns (X0 = &tmp_ts, X28 = meta) -> X0 = CLOCK_MONOTONIC nanoseconds.
    // Uses cached vDSO `__kernel_clock_gettime` (0 syscalls) when resolved, else A64_SYS_CLOCK_GETTIME.
    // Preserves X19..X26, X28, X29.
    a.align16();
    let mono_now_ns = a.pos();
    a.sub_imm(SP, SP, 16);
    a.stp_x(X0, X30, SP, 0);
    a.mov_x(X1, X0);
    a.movz(X0, 1, 0); // CLOCK_MONOTONIC
    a.ldr_x(X16, X28, SC_VDSO_CLOCK_GETTIME_OFF as u32);
    let mn_sys = a.cbz_fwd(X16);
    a.blr(X16);
    let mn_got = a.b_fwd();
    let mn_sys_pos = a.pos();
    a.patch_cond(mn_sys, mn_sys_pos)?;
    a.movz(X8, A64_SYS_CLOCK_GETTIME, 0);
    a.svc0();
    let mn_got_pos = a.pos();
    a.patch_b(mn_got, mn_got_pos)?;
    a.ldp_x(X9, X30, SP, 0);
    a.add_imm(SP, SP, 16);
    a.ldr_x(X0, X9, 0); // tv_sec
    a.mov_imm64(X10, 1_000_000_000);
    a.mul_x(X0, X0, X10);
    a.ldr_x(X11, X9, 8); // tv_nsec
    a.add_x(X0, X0, X11);
    a.ret();

    Ok(RefAuxHelpers {
        lock_global_tbl,
        unlock_global_tbl,
        acquire_inst_ep,
        acquire_inst_fd,
        release_inst,
        aux_sync_fd,
        mono_now_ns,
    })
}

fn emit_a64_op_helpers(
    a: &mut A64Buf<'_>,
    c: &A64CoreHelpers,
) -> Result<(usize, usize, usize, usize), AotError> {
    let alloc_sqe = c.alloc_sqe;
    let alloc_rd_slot = c.alloc_rd_slot;
    let aux_sync_fd = c.aux_sync_fd;

    // ---------------------------------------------------------------------
    // Helper 11: queue_poll_in (X19 = inst, X0 = vfd, X1 = entry). Preserves X0, X1, X19..X26.
    // Routes non-buffered sockets (passive listeners / eventfds — B6) and half-closed
    // FDF_PEER_RDHUP sockets (B5) through `aux_epfd`.
    // ---------------------------------------------------------------------
    a.align16();
    let queue_poll_in = a.pos();
    a.ldr_w(X9, X1, FDE_FLAGS_OFF as u32);
    a.movz(
        X10,
        (FDF_POLL_IN_INFLIGHT | FDF_AUX_POLL_IN | FDF_CLOSING) as u16,
        0,
    );
    a.tst_x(X9, X10);
    let qpi_skip = a.b_cond_fwd(CC_NE);
    a.sub_imm(SP, SP, 32);
    a.stp_x(X0, X1, SP, 0);
    a.str_x(X30, SP, 16);
    a.movz(X10, FDF_CAN_BUF_IO as u16, 0);
    a.tst_x(X9, X10);
    let qpi_use_aux1 = a.b_cond_fwd(CC_EQ);
    a.movz(X10, FDF_PEER_RDHUP as u16, 0);
    a.tst_x(X9, X10);
    let qpi_use_aux2 = a.b_cond_fwd(CC_NE);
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
    let qpi_ep_fast = a.b_fwd();

    let qpi_use_aux_pos = a.pos();
    a.patch_all_cond(&[qpi_use_aux1, qpi_use_aux2], qpi_use_aux_pos)?;
    a.movz(X10, FDF_AUX_POLL_IN as u16, 0);
    a.orr_x(X9, X9, X10);
    a.str_w(X9, X1, FDE_FLAGS_OFF as u32);
    a.bl_to(aux_sync_fd)?;

    let qpi_ep = a.pos();
    a.patch_b(qpi_ep_fast, qpi_ep)?;
    a.ldp_x(X0, X1, SP, 0);
    a.ldr_x(X30, SP, 16);
    a.add_imm(SP, SP, 32);
    let qpi_done = a.pos();
    a.patch_cond(qpi_skip, qpi_done)?;
    a.ret();

    // ---------------------------------------------------------------------
    // Helper 12: queue_poll_out (X19 = inst, X0 = vfd, X1 = entry).
    // Routes non-buffered sockets (B6) and half-closed (FDF_PEER_RDHUP, B5) through aux_epfd.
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
    a.movz(X10, FDF_CAN_BUF_IO as u16, 0);
    a.tst_x(X9, X10);
    let qpo_use_aux1 = a.b_cond_fwd(CC_EQ);
    a.movz(X10, FDF_PEER_RDHUP as u16, 0);
    a.tst_x(X9, X10);
    let qpo_use_aux2 = a.b_cond_fwd(CC_NE);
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

    let qpo_use_aux_pos = a.pos();
    a.patch_all_cond(&[qpo_use_aux1, qpo_use_aux2], qpo_use_aux_pos)?;
    a.movz(X10, FDF_AUX_POLL_OUT as u16, 0);
    a.orr_x(X9, X9, X10);
    a.str_w(X9, X1, FDE_FLAGS_OFF as u32);
    a.bl_to(aux_sync_fd)?;

    let qpo_ep = a.pos();
    a.patch_b(qpo_ep_fast, qpo_ep)?;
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
    a.ldr_w(X9, X19, INST_RD_MODE_OFF as u32);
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
    // Received bytes are kept even while CLOSING: `SysEpollCtl(DEL)` must leave them for `SysRead`
    a.cmp_imm(X21, 0);
    let rd_no_bytes = a.b_cond_fwd(CC_LE);
    a.str_w(XZR, X23, FDE_RD_OFF_OFF as u32);
    a.strh(X21, X23, FDE_RD_LEN_OFF as u32);
    let rd_no_bytes_pos = a.pos();
    a.patch_cond(rd_no_bytes, rd_no_bytes_pos)?;
    a.movz(X10, FDF_CLOSING as u16, 0);
    a.tst_x(X9, X10);
    a.b_cond_to(CC_NE, reap_lp)?;
    a.cmn_imm(X21, 125); // -ECANCELED
    a.b_cond_to(CC_EQ, reap_lp)?;
    a.cmp_imm(X21, 0);
    let rd_le0 = a.b_cond_fwd(CC_LE);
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
    // A completion that arrives while closing is handled like any other: the unsent remainder is
    // kept for the close path to transmit (`queue_poll_out` is a no-op while `FDF_CLOSING`).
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
    // The kernel refused part of the send: whatever credit is left cannot be trusted.
    a.strh(XZR, X23, FDE_CREDIT_OFF as u32);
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
    a.cmn_imm(X21, 125); // -ECANCELED: nothing was sent, keep the staged bytes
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
                                  // B5: Linux 5.x/6.x io_uring POLL_ADD unconditionally unmasks EPOLLRDHUP (0x2000).
                                  // Latch FDF_PEER_RDHUP when res carries EPOLLRDHUP without 0x1D bits so re-arm routes to aux_epfd!
    a.mov_x(X11, X21);
    a.movz(X10, 0x1D, 0);
    a.and_x(X21, X21, X10);
    let pin_check_rdhup = a.cbz_fwd(X21);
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
    let pin_check_rdhup_pos = a.pos();
    a.patch_cond(pin_check_rdhup, pin_check_rdhup_pos)?;
    a.movz(X10, 0x2000, 0);
    a.tst_x(X11, X10);
    a.b_cond_to(CC_EQ, reap_lp)?;
    a.ldr_w(X9, X23, FDE_FLAGS_OFF as u32);
    a.movz(X10, FDF_PEER_RDHUP as u16, 0);
    a.orr_x(X9, X9, X10);
    a.str_w(X9, X23, FDE_FLAGS_OFF as u32);
    // Spurious/non-0x1D POLL_IN completion: re-arm if still watching EPOLLIN or events==0.
    let pin_ra_pos = a.pos();
    a.patch_all_cond(&[pin_ra_eintr, pin_ra_eagain], pin_ra_pos)?;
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
    emit_a64_reap_aux_epoll(a, c, queue_poll_out, queue_send, reap_lp)?;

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
    queue_poll_out: usize,
    queue_send: usize,
    reap_lp: usize,
) -> Result<(), AotError> {
    let alloc_sqe = c.alloc_sqe;
    let enqueue_ready = c.enqueue_ready;
    let enqueue_rearm = c.enqueue_rearm;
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
    a.movz(X10, FDF_AUX_REGISTERED as u16, 0);
    a.tst_x(X9, X10);
    a.b_cond_to(CC_EQ, aux_ev_lp)?;
    // Disarm EPOLLONESHOT flags & remove fd from aux_epfd
    a.mov_x(X15, X9); // save original flags
    a.movz(
        X10,
        (FDF_AUX_POLL_IN | FDF_AUX_POLL_OUT | FDF_AUX_REGISTERED) as u16,
        0,
    );
    a.bic_x(X9, X9, X10);
    a.str_w(X9, X23, FDE_FLAGS_OFF as u32);
    a.ldr_w(X10, X19, INST_AUX_COUNT_OFF as u32);
    let aux_cz = a.cbz_fwd(X10);
    a.sub_w_imm(X10, X10, 1);
    a.str_w(X10, X19, INST_AUX_COUNT_OFF as u32);
    let aux_cz_pos = a.pos();
    a.patch_cond(aux_cz, aux_cz_pos)?;
    a.sub_imm(SP, SP, 16);
    a.stp_x(X25, X15, SP, 0); // [SP+0]=ev_mask, [SP+8]=saved_flags
    a.ldrsw(X0, X19, INST_AUX_EPFD_OFF as u32);
    a.movz(X1, 2, 0); // EPOLL_CTL_DEL
    a.ldr_w(X2, X23, FDE_OS_FD_OFF as u32);
    a.movz(X3, 0, 0);
    a.movz(X8, A64_SYS_EPOLL_CTL, 0);
    a.svc0();
    a.ldp_x(X25, X15, SP, 0);
    a.movz(X10, FDF_CLOSING as u16, 0);
    a.tst_x(X15, X10);
    let aux_closing = a.b_cond_fwd(CC_NE);

    // --- Part A: was FDF_AUX_POLL_OUT active? ---
    a.movz(X10, FDF_AUX_POLL_OUT as u16, 0);
    a.tst_x(X15, X10);
    let aux_skip_out = a.b_cond_fwd(CC_EQ);
    a.movz(X10, 0x1C, 0);
    a.and_x(X14, X25, X10); // X14 = ev_mask & 0x1C
    let aux_out_none = a.cbz_fwd(X14);
    a.ldr_w(X9, X23, FDE_FLAGS_OFF as u32);
    a.movz(X10, FDF_WR_WAITING_POLLOUT as u16, 0);
    a.tst_x(X9, X10);
    let aux_user_out = a.b_cond_fwd(CC_EQ);
    a.ldrh(X11, X23, FDE_WR_LEN_OFF as u32);
    let aux_user_out2 = a.cbz_fwd(X11);
    a.bic_x(X9, X9, X10);
    a.str_w(X9, X23, FDE_FLAGS_OFF as u32);
    a.movz(X12, 4, 0);
    a.tst_x(X14, X12);
    let aux_resub = a.b_cond_fwd(CC_NE);
    a.str_w(XZR, X23, FDE_WR_OFF_OFF as u32);
    a.ldrsh_x(X0, X23, FDE_WR_SLOT_OFF as u32);
    a.movz(X9, 0xFFFF, 0);
    a.strh(X9, X23, FDE_WR_SLOT_OFF as u32);
    a.bl_to(free_wr_slot)?;
    a.mov_imm64(X9, (-32_i64).cast_unsigned());
    a.str_w(X9, X23, FDE_WR_ERR_OFF as u32);
    a.ldr_x(X14, SP, 0); // reload ev_mask
    a.movz(X10, 0x18, 0);
    a.and_x(X14, X14, X10);
    a.ldr_w(X9, X23, FDE_READY_EVENTS_OFF as u32);
    a.orr_x(X9, X9, X14);
    a.str_w(X9, X23, FDE_READY_EVENTS_OFF as u32);
    a.ldr_w(X9, X23, FDE_REG_EVENTS_OFF as u32);
    a.mov_imm64(X10, u64::from(FDE_REG_REGISTERED));
    a.tst_x(X9, X10);
    let aux_out_done1 = a.b_cond_fwd(CC_EQ);
    a.mov_x(X0, X22);
    a.bl_to(enqueue_ready)?;
    let aux_out_done2 = a.b_fwd();
    let aux_resub_pos = a.pos();
    a.patch_cond(aux_resub, aux_resub_pos)?;
    a.mov_x(X0, X22);
    a.mov_x(X1, X23);
    a.bl_to(queue_send)?;
    let aux_out_done3 = a.b_fwd();

    // User EPOLLOUT completion
    let aux_user_out_pos = a.pos();
    a.patch_all_cond(&[aux_user_out, aux_user_out2], aux_user_out_pos)?;
    a.ldr_w(X11, X23, FDE_REG_EVENTS_OFF as u32);
    a.movz(X12, 4, 0);
    a.tst_x(X11, X12);
    let aux_ko = a.b_cond_fwd(CC_NE);
    a.movz(X12, 0x18, 0);
    a.and_x(X14, X14, X12);
    let aux_ko_pos = a.pos();
    a.patch_cond(aux_ko, aux_ko_pos)?;
    let aux_out_done4 = a.cbz_fwd(X14);
    a.ldr_w(X9, X23, FDE_READY_EVENTS_OFF as u32);
    a.orr_x(X9, X9, X14);
    a.str_w(X9, X23, FDE_READY_EVENTS_OFF as u32);
    a.mov_imm64(X12, u64::from(FDE_REG_REGISTERED));
    a.tst_x(X11, X12);
    let aux_out_done5 = a.b_cond_fwd(CC_EQ);
    a.movz(X10, 0x1D, 0);
    a.and_x(X11, X11, X10);
    a.movz(X12, 0x18, 0);
    a.orr_x(X11, X11, X12);
    a.tst_x(X9, X11);
    let aux_out_done6 = a.b_cond_fwd(CC_EQ);
    a.mov_x(X0, X22);
    a.bl_to(enqueue_ready)?;
    let aux_out_done7 = a.b_fwd();

    // OUT did not fire on shared aux fd: re-arm OUT
    let aux_out_none_pos = a.pos();
    a.patch_cond(aux_out_none, aux_out_none_pos)?;
    a.ldr_w(X9, X23, FDE_FLAGS_OFF as u32);
    a.movz(X10, FDF_WR_WAITING_POLLOUT as u16, 0);
    a.tst_x(X9, X10);
    let aux_on_u1 = a.b_cond_fwd(CC_EQ);
    a.ldrh(X11, X23, FDE_WR_LEN_OFF as u32);
    let aux_on_u2 = a.cbz_fwd(X11);
    a.mov_x(X0, X22);
    a.mov_x(X1, X23);
    a.bl_to(queue_poll_out)?;
    let aux_out_done8 = a.b_fwd();
    let aux_on_u_pos = a.pos();
    a.patch_all_cond(&[aux_on_u1, aux_on_u2], aux_on_u_pos)?;
    a.ldr_w(X11, X23, FDE_REG_EVENTS_OFF as u32);
    a.mov_imm64(X12, u64::from(FDE_REG_REGISTERED | 4));
    a.and_x(X11, X11, X12);
    a.cmp_x(X11, X12);
    let aux_out_done9 = a.b_cond_fwd(CC_NE);
    a.movz(X10, FDF_NEED_REARM_POLL_OUT as u16, 0);
    a.orr_x(X9, X9, X10);
    a.str_w(X9, X23, FDE_FLAGS_OFF as u32);
    a.mov_x(X0, X22);
    a.bl_to(enqueue_rearm)?;

    let aux_part_b_pos = a.pos();
    a.patch_all_cond(
        &[
            aux_skip_out,
            aux_out_done1,
            aux_out_done4,
            aux_out_done5,
            aux_out_done6,
            aux_out_done9,
        ],
        aux_part_b_pos,
    )?;
    for p in [aux_out_done2, aux_out_done3, aux_out_done7, aux_out_done8] {
        a.patch_b(p, aux_part_b_pos)?;
    }

    // --- Part B: was FDF_AUX_POLL_IN active? ---
    a.ldp_x(X25, X15, SP, 0);
    a.movz(X10, FDF_AUX_POLL_IN as u16, 0);
    a.tst_x(X15, X10);
    let aux_skip_in = a.b_cond_fwd(CC_EQ);
    a.movz(X10, 0x19, 0);
    a.and_x(X14, X25, X10);
    a.ldr_w(X11, X23, FDE_REG_EVENTS_OFF as u32);
    a.movz(X12, 1, 0);
    a.tst_x(X11, X12);
    let aux_ki = a.b_cond_fwd(CC_NE);
    a.movz(X12, 0x18, 0);
    a.and_x(X14, X14, X12);
    let aux_ki_pos = a.pos();
    a.patch_cond(aux_ki, aux_ki_pos)?;
    let aux_in_none = a.cbz_fwd(X14);
    a.ldr_w(X9, X23, FDE_READY_EVENTS_OFF as u32);
    a.orr_x(X9, X9, X14);
    a.str_w(X9, X23, FDE_READY_EVENTS_OFF as u32);
    a.mov_imm64(X12, u64::from(FDE_REG_REGISTERED));
    a.tst_x(X11, X12);
    let aux_in_done1 = a.b_cond_fwd(CC_EQ);
    a.movz(X10, 0x1D, 0);
    a.and_x(X11, X11, X10);
    a.movz(X12, 0x18, 0);
    a.orr_x(X11, X11, X12);
    a.tst_x(X9, X11);
    let aux_in_done2 = a.b_cond_fwd(CC_EQ);
    a.mov_x(X0, X22);
    a.bl_to(enqueue_ready)?;
    let aux_in_done3 = a.b_fwd();
    // IN did not fire (only OUT fired): re-arm IN if still watching IN or events==0
    let aux_in_none_pos = a.pos();
    a.patch_cond(aux_in_none, aux_in_none_pos)?;
    a.mov_imm64(X12, u64::from(FDE_REG_REGISTERED));
    a.tst_x(X11, X12);
    let aux_in_done4 = a.b_cond_fwd(CC_EQ);
    a.movz(X12, 1, 0);
    a.tst_x(X11, X12);
    let aux_in_ra = a.b_cond_fwd(CC_NE);
    a.movz(X12, 5, 0);
    a.tst_x(X11, X12);
    let aux_in_done5 = a.b_cond_fwd(CC_NE);
    let aux_in_ra_pos = a.pos();
    a.patch_cond(aux_in_ra, aux_in_ra_pos)?;
    a.ldr_w(X9, X23, FDE_FLAGS_OFF as u32);
    a.movz(X10, FDF_NEED_REARM_POLL_IN as u16, 0);
    a.orr_x(X9, X9, X10);
    a.str_w(X9, X23, FDE_FLAGS_OFF as u32);
    a.mov_x(X0, X22);
    a.bl_to(enqueue_rearm)?;

    let aux_ev_next_pos = a.pos();
    a.patch_all_cond(
        &[
            aux_closing,
            aux_skip_in,
            aux_in_done1,
            aux_in_done2,
            aux_in_done4,
            aux_in_done5,
        ],
        aux_ev_next_pos,
    )?;
    a.patch_b(aux_in_done3, aux_ev_next_pos)?;
    a.add_imm(SP, SP, 16);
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
    let acquire_inst_ep = c.acquire_inst_ep;
    let release_inst = c.release_inst;
    let aux_sync_fd = c.aux_sync_fd;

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
    a.movz(X10, (FDF_AUX_POLL_IN | FDF_AUX_POLL_OUT) as u16, 0);
    a.bic_x(X9, X9, X10);
    a.str_w(X9, X21, FDE_FLAGS_OFF as u32);
    a.movz(X10, FDF_AUX_REGISTERED as u16, 0);
    a.tst_x(X9, X10);
    let cd_no_aux = a.b_cond_fwd(CC_EQ);
    a.mov_x(X0, X20);
    a.mov_x(X1, X21);
    a.bl_to(aux_sync_fd)?;
    let cd_no_aux_pos = a.pos();
    a.patch_cond(cd_no_aux, cd_no_aux_pos)?;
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
    a.mov_x(X0, X21);
    a.bl_to(acquire_inst_ep)?;
    let fa_next = a.cbz_fwd(X19);
    a.bl_to(lock_inst)?;
    a.ldr_w(X9, X19, INST_CLOSING_OFF as u32);
    let fa_skip_fl = a.cbnz_fwd(X9);
    a.bl_to(flush_sq)?;
    let fa_skip_fl_pos = a.pos();
    a.patch_cond(fa_skip_fl, fa_skip_fl_pos)?;
    a.bl_to(unlock_inst)?;
    a.bl_to(release_inst)?;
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

/// `AArch64` mirror of the `x86_64` `send_staged` / `exit_drain` helpers.
///
/// `send_staged` (`X19 = inst`, `X1 = entry`) returns `X0 = 0` once nothing is left to send (or
/// the peer is gone) and `X0 = 1` when the kernel keeps refusing the bytes. It never waits and
/// preserves X19..X28.
///
/// `exit_drain` (`X28 = meta`) is the public `IoUringFlushAll` hook: it submits every pending SQE
/// and then sends the staged bytes of every entry. It preserves X0..X8, X19..X26, X28 and X29.
fn emit_a64_staged_drain(
    a: &mut A64Buf<'_>,
    c: &A64CoreHelpers,
    flush_all: usize,
    cancel_and_drain: usize,
) -> Result<(usize, usize), AotError> {
    a.align16();
    let send_staged = a.pos();
    // [0..36] option value / `SO_MEMINFO`, [40] its length, [44] saved `SO_BUF_LOCK`
    a.sub_imm(SP, SP, 80);
    a.stp_x(X20, X21, SP, 48);
    a.stp_x(X22, X23, SP, 64);
    a.mov_x(X20, X1); // entry
    a.movz(X21, 0, 0); // consecutive refusals
    a.movz(X22, 0, 0); // send buffer size to restore (0 = untouched)
    let lp = a.pos();
    a.ldrh(X9, X20, FDE_WR_LEN_OFF as u32);
    let empty = a.cbz_fwd(X9);
    a.ldrsh_x(X9, X20, FDE_WR_SLOT_OFF as u32);
    a.cmp_imm(X9, 0);
    let no_slot = a.b_cond_fwd(CC_LT);
    // SYS_sendto(os_fd, wr_pool[wr_slot] + wr_off, wr_len, MSG_NOSIGNAL_DONTWAIT, 0, 0)
    a.ldrsw(X0, X20, FDE_OS_FD_OFF as u32);
    a.add_u32_off(X1, X19, INST_WR_POOL_OFF as u32);
    a.add_x_lsl(X1, X1, X9, IORING_SLOT_SHIFT);
    a.ldrh(X10, X20, FDE_WR_OFF_OFF as u32);
    a.add_x(X1, X1, X10);
    a.ldrh(X2, X20, FDE_WR_LEN_OFF as u32);
    a.movz(X3, MSG_NOSIGNAL_DONTWAIT as u16, 0);
    a.movz(X4, 0, 0);
    a.movz(X5, 0, 0);
    a.movz(X8, A64_SYS_SENDTO, 0);
    a.svc0();
    a.cmp_imm(X0, 0);
    let refused = a.b_cond_fwd(CC_LE);
    a.ldrh(X10, X20, FDE_WR_LEN_OFF as u32);
    a.cmp_x(X0, X10);
    let complete = a.b_cond_fwd(CC_HS);
    a.ldrh(X9, X20, FDE_WR_OFF_OFF as u32);
    a.add_x(X9, X9, X0);
    a.strh(X9, X20, FDE_WR_OFF_OFF as u32);
    a.sub_x(X10, X10, X0);
    a.strh(X10, X20, FDE_WR_LEN_OFF as u32);
    a.movz(X21, 0, 0);
    a.b_to(lp)?;

    let refused_pos = a.pos();
    a.patch_cond(refused, refused_pos)?;
    a.cmn_imm(X0, 4); // -EINTR
    a.b_cond_to(CC_EQ, lp)?;
    a.cmn_imm(X0, 32); // -EPIPE: the peer is gone, as for any buffered TCP write
    let gone1 = a.b_cond_fwd(CC_EQ);
    a.cmn_imm(X0, 104); // -ECONNRESET
    let gone2 = a.b_cond_fwd(CC_EQ);
    let again = a.cbnz_fwd(X21);
    // First refusal: lift a low TCP_NOTSENT_LOWAT, which caps the unsent queue below SO_SNDBUF.
    a.movz(X21, 1, 0);
    a.movn(X9, 0, 0);
    a.str_w(X9, SP, 0);
    emit_a64_entry_sockopt(a, A64_SYS_SETSOCKOPT, IPPROTO_TCP, TCP_NOTSENT_LOWAT);
    a.b_to(lp)?;

    // Further refusals: set the send buffer just above what is queued (see the x86_64 helper).
    let again_pos = a.pos();
    a.patch_cond(again, again_pos)?;
    a.cmp_imm(X21, SEND_REFUSAL_LIMIT as u16);
    let give_up = a.b_cond_fwd(CC_HS);
    a.add_imm(X21, X21, 1);
    let saved = a.cbnz_fwd(X22);
    a.movn(X9, 0, 0); // stays -1 where SO_BUF_LOCK is not supported
    a.str_w(X9, SP, 0);
    a.movz(X9, 4, 0);
    a.str_w(X9, SP, 8);
    emit_a64_entry_sockopt(a, A64_SYS_GETSOCKOPT, SOL_SOCKET, SO_BUF_LOCK);
    a.ldr_w(X9, SP, 0);
    a.str_w(X9, SP, 44);
    a.str_w(XZR, SP, 0);
    a.movz(X9, 4, 0);
    a.str_w(X9, SP, 8);
    emit_a64_entry_sockopt(a, A64_SYS_GETSOCKOPT, SOL_SOCKET, SO_SNDBUF);
    a.ldr_w(X22, SP, 0);
    let saved_pos = a.pos();
    a.patch_cond(saved, saved_pos)?;
    a.movz(X9, SK_MEMINFO_BYTES as u16, 0);
    a.str_w(X9, SP, 40);
    a.ldrsw(X0, X20, FDE_OS_FD_OFF as u32);
    a.movz(X1, SOL_SOCKET as u16, 0);
    a.movz(X2, SO_MEMINFO as u16, 0);
    a.add_imm(X3, SP, 0);
    a.add_imm(X4, SP, 40);
    a.movz(X8, A64_SYS_GETSOCKOPT, 0);
    a.svc0();
    let unreadable = a.cbnz_fwd(X0);
    // SO_SNDBUF doubles its argument: wmem_queued / 2 + 1 gives wmem_queued + 1 or + 2.
    a.ldr_w(X9, SP, SK_MEMINFO_WMEM_QUEUED as u32);
    a.lsr_imm(X9, X9, 1);
    a.add_imm(X9, X9, 1);
    a.str_w(X9, SP, 0);
    emit_a64_entry_sockopt(a, A64_SYS_SETSOCKOPT, SOL_SOCKET, SO_SNDBUF);
    let unreadable_pos = a.pos();
    a.patch_cond(unreadable, unreadable_pos)?;
    a.b_to(lp)?;

    let give_up_pos = a.pos();
    a.patch_cond(give_up, give_up_pos)?;
    a.movz(X0, 1, 0);
    let out1 = a.b_fwd();

    let done_pos = a.pos();
    a.patch_all_cond(&[complete, gone1, gone2], done_pos)?;
    a.str_w(XZR, X20, FDE_WR_OFF_OFF as u32); // wr_off = wr_len = 0
    a.ldr_w(X9, X20, FDE_FLAGS_OFF as u32);
    a.movz(X10, FDF_WR_WAITING_POLLOUT as u16, 0);
    a.bic_x(X9, X9, X10);
    a.str_w(X9, X20, FDE_FLAGS_OFF as u32);
    let empty_pos = a.pos();
    a.patch_cond(empty, empty_pos)?;
    a.patch_cond(no_slot, empty_pos)?;
    a.movz(X0, 0, 0);
    let out_pos = a.pos();
    a.patch_b(out1, out_pos)?;
    // Put back the send buffer size and its lock: the socket may stay open.
    let untouched = a.cbz_fwd(X22);
    a.mov_x(X23, X0); // result
    a.lsr_imm(X22, X22, 1);
    a.str_w(X22, SP, 0);
    emit_a64_entry_sockopt(a, A64_SYS_SETSOCKOPT, SOL_SOCKET, SO_SNDBUF);
    a.ldr_w(X9, SP, 44);
    a.str_w(X9, SP, 0);
    a.add_imm(X9, X9, 1); // the saved value is at most 3, or u32::MAX for "not supported"
    a.lsr_imm(X9, X9, 32);
    let no_lock = a.cbnz_fwd(X9);
    emit_a64_entry_sockopt(a, A64_SYS_SETSOCKOPT, SOL_SOCKET, SO_BUF_LOCK);
    let no_lock_pos = a.pos();
    a.patch_cond(no_lock, no_lock_pos)?;
    a.mov_x(X0, X23);
    let untouched_pos = a.pos();
    a.patch_cond(untouched, untouched_pos)?;
    a.ldp_x(X20, X21, SP, 48);
    a.ldp_x(X22, X23, SP, 64);
    a.add_imm(SP, SP, 80);
    a.ret();

    // exit_drain
    a.align16();
    let exit_drain = a.pos();
    a.sub_imm(SP, SP, 96);
    a.stp_x(X0, X1, SP, 0);
    a.stp_x(X2, X3, SP, 16);
    a.stp_x(X4, X5, SP, 32);
    a.stp_x(X6, X7, SP, 48);
    a.stp_x(X8, X30, SP, 64);
    a.bl_to(flush_all)?;
    a.ldr_x(X9, X28, SC_VFD_BASE_OFF as u32);
    let ret0 = a.cbz_fwd(X9);
    a.save_callee();
    a.ldr_x(X20, X9, VFD_HDR_GLOBAL_PTR_OFF as u32);
    let done = a.cbz_fwd(X20);
    a.movz(X21, 3, 0); // epfd
    let ep_lp = a.pos();
    a.mov_x(X0, X21);
    a.bl_to(c.acquire_inst_ep)?; // X19 = inst
    let ep_next = a.cbz_fwd(X19);
    a.bl_to(c.lock_inst)?;
    a.ldr_w(X9, X19, INST_CLOSING_OFF as u32);
    let closing = a.cbnz_fwd(X9);
    a.movz(X22, 3, 0); // vfd
    let vfd_lp = a.pos();
    a.addr_fde(X23, X19, X22);
    a.ldrh(X9, X23, FDE_WR_LEN_OFF as u32);
    let vfd_next = a.cbz_fwd(X9);
    a.mov_x(X0, X22);
    a.mov_x(X1, X23);
    a.movz(X2, 1, 0);
    a.bl_to(cancel_and_drain)?;
    a.mov_x(X1, X23);
    a.bl_to(send_staged)?;
    let vfd_next_pos = a.pos();
    a.patch_cond(vfd_next, vfd_next_pos)?;
    a.add_imm(X22, X22, 1);
    a.cmp_imm(X22, 1024);
    a.b_cond_to(CC_LO, vfd_lp)?;
    let closing_pos = a.pos();
    a.patch_cond(closing, closing_pos)?;
    a.bl_to(c.unlock_inst)?;
    a.bl_to(c.release_inst)?;
    let ep_next_pos = a.pos();
    a.patch_cond(ep_next, ep_next_pos)?;
    a.add_imm(X21, X21, 1);
    a.cmp_imm(X21, 1024);
    a.b_cond_to(CC_LO, ep_lp)?;
    let done_pos = a.pos();
    a.patch_cond(done, done_pos)?;
    a.restore_callee();
    let ret0_pos = a.pos();
    a.patch_cond(ret0, ret0_pos)?;
    a.ldp_x(X0, X1, SP, 0);
    a.ldp_x(X2, X3, SP, 16);
    a.ldp_x(X4, X5, SP, 32);
    a.ldp_x(X6, X7, SP, 48);
    a.ldp_x(X8, X30, SP, 64);
    a.add_imm(SP, SP, 96);
    a.ret();

    Ok((send_staged, exit_drain))
}

/// `setsockopt` / `getsockopt` on the socket of the entry in `X20`, with the 4-byte value at
/// `[sp]` and, for `getsockopt`, the value length at `[sp + 8]`.
fn emit_a64_entry_sockopt(a: &mut A64Buf<'_>, nr: u16, level: u32, name: u32) {
    a.ldrsw(X0, X20, FDE_OS_FD_OFF as u32);
    a.movz(X1, level as u16, 0);
    a.movz(X2, name as u16, 0);
    a.add_imm(X3, SP, 0);
    if nr == A64_SYS_GETSOCKOPT {
        a.add_imm(X4, SP, 8);
    } else {
        a.movz(X4, 4, 0);
    }
    a.movz(X8, nr, 0);
    a.svc0();
}

/// `X25 = entry` -> `X9` = send credit of its socket (see `emit_x64_refresh_send_credit`).
/// Clobbers X0..X4, X8, X10, X11.
fn emit_a64_refresh_send_credit(a: &mut A64Buf<'_>) -> Result<usize, AotError> {
    a.align16();
    let start = a.pos();
    a.sub_imm(SP, SP, 48);
    a.movz(X9, SK_MEMINFO_BYTES as u16, 0);
    a.str_w(X9, SP, 40);
    a.ldrsw(X0, X25, FDE_OS_FD_OFF as u32);
    a.movz(X1, SOL_SOCKET as u16, 0);
    a.movz(X2, SO_MEMINFO as u16, 0);
    a.add_imm(X3, SP, 0);
    a.add_imm(X4, SP, 40);
    a.movz(X8, A64_SYS_GETSOCKOPT, 0);
    a.svc0();
    a.movz(X9, 0, 0);
    let failed = a.cbnz_fwd(X0);
    a.ldr_w(X10, SP, SK_MEMINFO_WMEM_QUEUED as u32);
    a.ldr_w(X11, SP, SK_MEMINFO_WMEM_ALLOC as u32);
    a.cmp_x(X10, X11);
    let queued_is_max = a.b_cond_fwd(CC_HS);
    a.mov_x(X10, X11);
    let queued_is_max_pos = a.pos();
    a.patch_cond(queued_is_max, queued_is_max_pos)?;
    a.ldr_w(X11, SP, SK_MEMINFO_SNDBUF as u32);
    a.mov_imm64(X8, u64::from(SEND_CREDIT_SNDBUF_CAP));
    a.cmp_x(X11, X8);
    let capped = a.b_cond_fwd(CC_LS);
    a.mov_x(X11, X8);
    let capped_pos = a.pos();
    a.patch_cond(capped, capped_pos)?;
    a.cmp_x(X11, X10);
    let exhausted = a.b_cond_fwd(CC_LS);
    a.sub_x(X9, X11, X10);
    a.lsr_imm(X9, X9, SEND_CREDIT_SHIFT);
    a.movz(X10, 0xFFFF, 0);
    a.cmp_x(X9, X10);
    let fits = a.b_cond_fwd(CC_LS);
    a.mov_x(X9, X10);
    let done_pos = a.pos();
    a.patch_cond(fits, done_pos)?;
    a.patch_cond(exhausted, done_pos)?;
    a.patch_cond(failed, done_pos)?;
    a.add_imm(SP, SP, 48);
    a.ret();
    Ok(start)
}

fn emit_a64_stub_create(a: &mut A64Buf<'_>, h: &A64Helpers) -> Result<usize, AotError> {
    let probe_env = h.probe_env;
    let lock_global_tbl = h.lock_global_tbl;
    let unlock_global_tbl = h.unlock_global_tbl;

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
    a.str_w(X9, X19, INST_RD_MODE_OFF as u32);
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

    // B1 & B4: Initialize refcnt = 1 and publish ep_inst[epfd] + active bitmap under table_lock
    a.movz(X9, 1, 0);
    a.str_w(X9, X19, INST_REFCNT_OFF as u32);
    a.mov_x(X14, X25);
    a.bl_to(lock_global_tbl)?;
    a.add_x_lsl(X9, X25, X20, 3);
    a.str_x(X19, X9, 0);
    a.ldr_w(X9, X25, GLOBAL_ACTIVE_EP_CNT_OFF as u32);
    a.add_w_imm(X9, X9, 1);
    a.str_w(X9, X25, GLOBAL_ACTIVE_EP_CNT_OFF as u32);
    a.cmp_imm(X20, 64);
    let cr_hi_ep = a.b_cond_fwd(CC_HS);
    a.movz(X10, 1, 0);
    a.lslv_x(X10, X10, X20);
    a.ldr_x(X9, X25, GLOBAL_ACTIVE_BM_LO_OFF as u32);
    a.orr_x(X9, X9, X10);
    a.str_x(X9, X25, GLOBAL_ACTIVE_BM_LO_OFF as u32);
    let cr_bm_done = a.b_fwd();
    let cr_hi_ep_pos = a.pos();
    a.patch_cond(cr_hi_ep, cr_hi_ep_pos)?;
    a.ldr_w(X9, X25, GLOBAL_ACTIVE_HI_CNT_OFF as u32);
    a.add_w_imm(X9, X9, 1);
    a.str_w(X9, X25, GLOBAL_ACTIVE_HI_CNT_OFF as u32);
    let cr_bm_done_pos = a.pos();
    a.patch_b(cr_bm_done, cr_bm_done_pos)?;
    a.mov_x(X14, X25);
    a.bl_to(unlock_global_tbl)?;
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
    let lock_global_tbl = h.lock_global_tbl;
    let unlock_global_tbl = h.unlock_global_tbl;
    let acquire_inst_ep = h.acquire_inst_ep;
    let release_inst = h.release_inst;
    let aux_sync_fd = h.aux_sync_fd;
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
    a.bl_to(acquire_inst_ep)?; // X19 = inst (refcnt++), X20 = global; preserves X0..X6
    let ctl_ft1 = a.cbz_fwd(X19);

    a.sub_imm(SP, SP, 32);
    a.stp_x(X3, X4, SP, 0); // [0]=os_fd, [8]=events
    a.stp_x(X5, X6, SP, 16); // [16]=token, [24]=tag_flags
    a.mov_x(X21, X1); // op
    a.mov_x(X22, X2); // target_vfd
    a.addr_fde(X23, X19, X22);

    a.bl_to(lock_inst)?;
    a.ldr_w(X9, X19, INST_CLOSING_OFF as u32);
    let ctl_ebadf = a.cbnz_fwd(X9);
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
    // Sync aux_epfd if FDF_AUX_POLL_IN is armed and IN watch bit changed
    a.ldr_w(X9, X23, FDE_FLAGS_OFF as u32);
    a.movz(X10, FDF_AUX_POLL_IN as u16, 0);
    a.tst_x(X9, X10);
    let mod_nai = a.b_cond_fwd(CC_EQ);
    a.movz(X12, 1, 0);
    a.tst_x(X11, X12);
    let mod_ai_sync = a.b_cond_fwd(CC_NE);
    a.movz(X12, 5, 0);
    a.tst_x(X11, X12);
    let mod_ai_sync2 = a.b_cond_fwd(CC_EQ);
    // Watching EPOLLOUT only (not IN, not 0): clear FDF_AUX_POLL_IN before sync
    a.bic_x(X9, X9, X10);
    a.str_w(X9, X23, FDE_FLAGS_OFF as u32);
    let mod_ai_sync_pos = a.pos();
    a.patch_all_cond(&[mod_ai_sync, mod_ai_sync2], mod_ai_sync_pos)?;
    a.mov_x(X0, X22);
    a.mov_x(X1, X23);
    a.bl_to(aux_sync_fd)?;
    a.ldr_x(X11, SP, 8);
    let mod_nai_pos = a.pos();
    a.patch_cond(mod_nai, mod_nai_pos)?;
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
    a.mov_x(X0, X22);
    a.mov_x(X1, X23);
    a.bl_to(aux_sync_fd)?;
    a.ldr_x(X11, SP, 8); // reload new_events
    let mod_ko_pos = a.pos();
    a.patch_all_cond(&[mod_ko, mod_nad1, mod_nad2], mod_ko_pos)?;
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
        (FDF_RD_INFLIGHT | FDF_POLL_IN_INFLIGHT | FDF_AUX_POLL_IN | FDF_RD_EOF) as u16,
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

    // B2: If staged partial write is waiting for POLLOUT (e.g. re-ADD after DEL), re-arm queue_poll_out!
    a.ldrh(X9, X23, FDE_WR_LEN_OFF as u32);
    let b2_no_wr = a.cbz_fwd(X9);
    a.ldr_w(X9, X23, FDE_FLAGS_OFF as u32);
    a.movz(X10, FDF_WR_WAITING_POLLOUT as u16, 0);
    a.tst_x(X9, X10);
    let b2_no_wait = a.b_cond_fwd(CC_EQ);
    a.movz(
        X10,
        (FDF_WR_INFLIGHT | FDF_POLL_OUT_INFLIGHT | FDF_AUX_POLL_OUT) as u16,
        0,
    );
    a.tst_x(X9, X10);
    let b2_alr_inf = a.b_cond_fwd(CC_NE);
    a.mov_x(X0, X22);
    a.mov_x(X1, X23);
    a.bl_to(queue_poll_out)?;
    let b2_done = a.pos();
    a.patch_all_cond(&[b2_no_wr, b2_no_wait, b2_alr_inf], b2_done)?;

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
    a.movz(
        X10,
        (FDF_RD_INFLIGHT | FDF_POLL_IN_INFLIGHT | FDF_AUX_POLL_IN) as u16,
        0,
    );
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
    // Registration changes may follow unbuffered direct writes: drop any stale send credit.
    a.strh(XZR, X23, FDE_CREDIT_OFF as u32);
    // B3/S1: Reset stale FdEntry state whenever fd_owner[vfd] != inst OR os_fd changed
    a.mov_x(X14, X20);
    a.bl_to(lock_global_tbl)?;
    a.add_u32_off(X12, X20, GLOBAL_FD_OWNER_OFF as u32);
    a.add_x_lsl(X12, X12, X22, 3);
    a.ldr_x(X15, X12, 0);
    a.mov_x(X14, X20);
    a.bl_to(unlock_global_tbl)?;
    a.cmp_x(X15, X19);
    let add_do_reset = a.b_cond_fwd(CC_NE);
    a.ldr_w(X9, X23, FDE_OS_FD_OFF as u32);
    a.ldr_w(X11, SP, 0);
    a.cmp_w(X9, X11);
    let add_keep_state = a.b_cond_fwd(CC_EQ);
    let add_do_reset_pos = a.pos();
    a.patch_cond(add_do_reset, add_do_reset_pos)?;
    a.ldrsh_x(X0, X23, FDE_RD_SLOT_OFF as u32);
    a.bl_to(free_rd_slot)?;
    a.ldrsh_x(X0, X23, FDE_WR_SLOT_OFF as u32);
    a.bl_to(free_wr_slot)?;
    a.movn(X9, 0, 0);
    a.str_w(X9, X23, FDE_RD_SLOT_OFF as u32);
    a.str_w(XZR, X23, FDE_RD_OFF_OFF as u32);
    a.str_w(XZR, X23, FDE_WR_OFF_OFF as u32);
    a.str_w(XZR, X23, FDE_RD_ERR_OFF as u32);
    a.str_w(XZR, X23, FDE_WR_ERR_OFF as u32);
    a.str_w(XZR, X23, FDE_READY_EVENTS_OFF as u32);
    a.ldr_w(X9, X23, FDE_FLAGS_OFF as u32);
    a.movz(X10, (FDF_IN_READY_Q | FDF_IN_REARM_Q) as u16, 0);
    a.and_x(X9, X9, X10);
    a.str_w(X9, X23, FDE_FLAGS_OFF as u32);
    let add_keep_state_pos = a.pos();
    a.patch_cond(add_keep_state, add_keep_state_pos)?;
    a.ldr_x(X9, SP, 0);
    a.str_w(X9, X23, FDE_OS_FD_OFF as u32);
    a.ldr_x(X9, SP, 16);
    a.str_x(X9, X23, FDE_TOKEN_OFF as u32);
    a.ldr_x(X9, SP, 8);
    a.mov_imm64(X10, u64::from(FDE_REG_REGISTERED));
    a.orr_x(X9, X9, X10);
    a.str_w(X9, X23, FDE_REG_EVENTS_OFF as u32);
    // S2: Check buffered I/O eligibility (accepted nonblock TCP stream socket) BEFORE claiming fd_owner[vfd]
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
    // Claim fd_owner[vfd] under global.table_lock (hierarchy: inst.lock -> table_lock)
    a.mov_x(X14, X20);
    a.bl_to(lock_global_tbl)?;
    a.add_u32_off(X12, X20, GLOBAL_FD_OWNER_OFF as u32);
    a.add_x_lsl(X12, X12, X22, 3);
    a.ldr_x(X15, X12, 0);
    let add_alr_own = a.cbnz_fwd(X15);
    a.str_x(X19, X12, 0);
    a.mov_x(X15, X19);
    let add_alr_own_pos = a.pos();
    a.patch_cond(add_alr_own, add_alr_own_pos)?;
    a.mov_x(X14, X20);
    a.bl_to(unlock_global_tbl)?;
    a.cmp_x(X15, X19);
    let ab4 = a.b_cond_fwd(CC_NE);
    a.ldr_w(X9, X23, FDE_FLAGS_OFF as u32);
    a.movz(X10, FDF_CAN_BUF_IO as u16, 0);
    a.orr_x(X9, X9, X10);
    a.str_w(X9, X23, FDE_FLAGS_OFF as u32);
    a.b_to(ctl_arm_common)?;
    let ab_no_pos = a.pos();
    a.patch_all_cond(&[ab1, ab2, ab3, ab4], ab_no_pos)?;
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
    // Leaving epoll moves subsequent writes onto the direct path: drop send credit.
    a.strh(XZR, X23, FDE_CREDIT_OFF as u32);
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
    let del_kr_pos = a.pos();
    a.patch_cond(del_kr, del_kr_pos)?;
    a.ldrh(X9, X23, FDE_WR_LEN_OFF as u32);
    let del_kw = a.cbnz_fwd(X9);
    a.ldrsh_x(X0, X23, FDE_WR_SLOT_OFF as u32);
    a.movz(X9, 0xFFFF, 0);
    a.strh(X9, X23, FDE_WR_SLOT_OFF as u32);
    a.bl_to(free_wr_slot)?;
    // Release fd_owner only if BOTH rd_len == 0 AND wr_len == 0
    a.ldrh(X9, X23, FDE_RD_LEN_OFF as u32);
    let del_still_rd = a.cbnz_fwd(X9);
    a.str_w(XZR, X23, FDE_RD_ERR_OFF as u32);
    a.str_w(XZR, X23, FDE_WR_ERR_OFF as u32);
    a.ldr_w(X9, X23, FDE_FLAGS_OFF as u32);
    a.movz(X10, (FDF_IN_READY_Q | FDF_IN_REARM_Q) as u16, 0);
    a.and_x(X9, X9, X10);
    a.str_w(X9, X23, FDE_FLAGS_OFF as u32);
    a.mov_x(X14, X20);
    a.bl_to(lock_global_tbl)?;
    a.add_u32_off(X12, X20, GLOBAL_FD_OWNER_OFF as u32);
    a.add_x_lsl(X12, X12, X22, 3);
    a.ldr_x(X9, X12, 0);
    a.cmp_x(X9, X19);
    let del_not_own = a.b_cond_fwd(CC_NE);
    a.str_x(XZR, X12, 0);
    let del_not_own_pos = a.pos();
    a.patch_cond(del_not_own, del_not_own_pos)?;
    a.mov_x(X14, X20);
    a.bl_to(unlock_global_tbl)?;
    let del_done = a.pos();
    a.patch_all_cond(&[del_kw, del_still_rd], del_done)?;
    a.movz(X0, 0, 0);
    let ctl_ok2 = a.b_fwd();

    let ctl_ebadf_pos = a.pos();
    a.patch_cond(ctl_ebadf, ctl_ebadf_pos)?;
    a.mov_imm64(X0, (-9_i64).cast_unsigned());
    let ctl_err0 = a.b_fwd();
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
    a.patch_b(ctl_err0, ctl_unlk)?;
    a.patch_b(ctl_err1, ctl_unlk)?;
    a.mov_x(X21, X0);
    a.bl_to(unlock_inst)?;
    a.mov_x(X0, X21);
    a.bl_to(release_inst)?;
    a.add_imm(SP, SP, 32);
    let ctl_ret = a.b_fwd();

    let ctl_ft_pos = a.pos();
    a.patch_cond(ctl_ft1, ctl_ft_pos)?;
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
    let alloc_sqe = h.alloc_sqe;
    let enqueue_ready = h.enqueue_ready;
    let enqueue_rearm = h.enqueue_rearm;
    let acquire_inst_ep = h.acquire_inst_ep;
    let release_inst = h.release_inst;
    let mono_now_ns = h.mono_now_ns;
    let queue_poll_in = h.queue_poll_in;
    let queue_poll_out = h.queue_poll_out;
    let queue_read = h.queue_read;
    let reap_cqes = h.reap_cqes;

    // =====================================================================
    // Public Stub 3: IoUringWait
    // In: X0=epfd, X1=out_ptr, X2=max_events, X3=timeout_ms, X28=meta.
    // Stack frame (80B):
    //   [SP+0..24]  = io_uring_getevents_arg
    //   [SP+24..40] = __kernel_timespec
    //   [SP+40..44] = did_enter (0/2)
    //   [SP+44..48] = saved_to_submit
    //   [SP+48..56] = deadline_ns (0 = unset)
    //   [SP+56..72] = tmp_ts for mono_now_ns
    // =====================================================================
    a.align16();
    let wait = a.pos();
    a.save_callee();
    a.bl_to(acquire_inst_ep)?; // X19 = inst (refcnt++), X20 = global; preserves X0..X3
    let wt_ft1 = a.cbz_fwd(X19);

    a.sub_imm(SP, SP, 80);
    a.str_w(XZR, SP, 40);
    a.str_x(XZR, SP, 48);
    a.mov_x(X21, X1); // out_ptr
    a.mov_x(X22, X2); // max_events
    a.mov_x(X23, X3); // timeout_ms

    a.bl_to(lock_inst)?;

    let wt_outer = a.pos();
    // B1: Check INST_CLOSING after every lock_inst
    a.ldr_w(X9, X19, INST_CLOSING_OFF as u32);
    let wt_cl1 = a.cbnz_fwd(X9);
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
    a.movz(
        X10,
        (FDF_RD_INFLIGHT | FDF_POLL_IN_INFLIGHT | FDF_AUX_POLL_IN) as u16,
        0,
    );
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
    a.movz(
        X10,
        (FDF_RD_INFLIGHT | FDF_POLL_IN_INFLIGHT | FDF_AUX_POLL_IN) as u16,
        0,
    );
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
    a.movz(
        X10,
        (FDF_RD_INFLIGHT | FDF_POLL_IN_INFLIGHT | FDF_AUX_POLL_IN) as u16,
        0,
    );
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

    // Publish SQ & unlock before io_uring_enter (inst remains alive via refcnt >= 1!)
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
    a.str_w(X1, SP, 44); // save to_submit
    a.ldrsw(X0, X19, INST_RING_FD_OFF as u32);
    a.bl_to(unlock_inst)?;

    a.cmp_imm(X23, 0);
    let wt_neg = a.b_cond_fwd(CC_LT);
    let wt_pos = a.b_cond_fwd(CC_GT);
    // timeout == 0 (also reached when N2 deadline expired!)
    let wt_zero = a.pos();
    a.ldrsw(X0, X19, INST_RING_FD_OFF as u32);
    a.ldr_w(X1, SP, 44);
    a.movz(X2, 0, 0);
    a.movz(X3, IORING_ENTER_GETEVENTS as u16, 0);
    a.movz(X4, 0, 0);
    a.movz(X5, 0, 0);
    a.movz(X8, SYS_IO_URING_ENTER as u16, 0);
    a.svc0();
    a.movz(X9, 2, 0);
    a.str_w(X9, SP, 40);
    a.bl_to(lock_inst)?;
    a.ldr_w(X9, X19, INST_CLOSING_OFF as u32);
    let wt_cl2 = a.cbnz_fwd(X9);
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
    a.ldr_w(X9, X19, INST_CLOSING_OFF as u32);
    let wt_cl3 = a.cbnz_fwd(X9);
    a.cmn_imm(X24, 4);
    a.b_cond_to(CC_EQ, wt_outer)?;
    a.cmp_imm(X24, 0);
    let wt_err1 = a.b_cond_fwd(CC_LT);
    a.b_to(wt_outer)?;

    // timeout > 0 (N2: compute remaining CLOCK_MONOTONIC deadline via vDSO mono_now_ns)
    let wt_pos_pos = a.pos();
    a.patch_cond(wt_pos, wt_pos_pos)?;
    a.add_imm(X0, SP, 56);
    a.bl_to(mono_now_ns)?; // X0 = now_ns
    a.ldr_x(X9, SP, 48); // deadline_ns
    let wt_has_dl = a.cbnz_fwd(X9);
    a.mov_imm64(X10, 1_000_000);
    a.mul_x(X11, X23, X10); // X11 = rem_ns = timeout_ms * 1e6
    a.add_x(X9, X0, X11);
    a.str_x(X9, SP, 48);
    let wt_have_rem = a.b_fwd();
    let wt_has_dl_pos = a.pos();
    a.patch_cond(wt_has_dl, wt_has_dl_pos)?;
    a.cmp_x(X9, X0);
    a.b_cond_to(CC_LE, wt_zero)?; // deadline expired -> non-blocking final drain
    a.sub_x(X11, X9, X0); // X11 = rem_ns > 0
    let wt_have_rem_pos = a.pos();
    a.patch_b(wt_have_rem, wt_have_rem_pos)?;
    a.mov_imm64(X12, 1_000_000_000);
    a.udiv_x(X10, X11, X12); // tv_sec
    a.msub_x(X11, X10, X12, X11); // tv_nsec
    a.str_x(X10, SP, 24);
    a.str_x(X11, SP, 32);
    a.str_x(XZR, SP, 0);
    a.str_x(XZR, SP, 8);
    a.add_imm(X9, SP, 24);
    a.str_x(X9, SP, 16);
    a.ldrsw(X0, X19, INST_RING_FD_OFF as u32);
    a.ldr_w(X1, SP, 44);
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
    a.ldr_w(X9, X19, INST_CLOSING_OFF as u32);
    let wt_cl4 = a.cbnz_fwd(X9);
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

    // B1: Closing wakeup path -> domino NOP if refcnt > 1, then return -EBADF (-9)
    let wt_cl_pos = a.pos();
    a.patch_all_cond(&[wt_cl1, wt_cl2, wt_cl3, wt_cl4], wt_cl_pos)?;
    a.ldr_w(X9, X19, INST_REFCNT_OFF as u32);
    a.cmp_imm(X9, 1);
    let wt_cl_nowake = a.b_cond_fwd(CC_LS);
    a.bl_to(alloc_sqe)?;
    a.movz(X9, u16::from(IORING_OP_NOP), 0);
    a.strb(X9, X0, 0);
    a.mov_imm64(X9, u64::from(UD_OP_CANCEL << 16));
    a.str_x(X9, X0, 32);
    a.bl_to(flush_sq)?;
    let wt_cl_nowake_pos = a.pos();
    a.patch_cond(wt_cl_nowake, wt_cl_nowake_pos)?;
    a.mov_imm64(X24, (-9_i64).cast_unsigned());
    let wt_u0 = a.b_fwd();

    let wt_have_pos = a.pos();
    a.patch_cond(wt_have, wt_have_pos)?;
    a.mov_x(X24, X26);
    let wt_u1 = a.b_fwd();
    let wt_ret0_pos = a.pos();
    a.patch_cond(wt_ret0, wt_ret0_pos)?;
    a.movz(X24, 0, 0);
    let wt_unlk = a.pos();
    a.patch_b(wt_u0, wt_unlk)?;
    a.patch_b(wt_u1, wt_unlk)?;
    a.patch_all_cond(&[wt_err1, wt_err2], wt_unlk)?;
    a.bl_to(unlock_inst)?;
    a.mov_x(X0, X24);
    a.bl_to(release_inst)?;
    a.add_imm(SP, SP, 80);
    let wt_ret = a.b_fwd();

    let wt_ft_pos = a.pos();
    a.patch_cond(wt_ft1, wt_ft_pos)?;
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
    let lock_global_tbl = h.lock_global_tbl;
    let unlock_global_tbl = h.unlock_global_tbl;
    let acquire_inst_fd = h.acquire_inst_fd;
    let release_inst = h.release_inst;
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
    a.save_callee();
    a.bl_to(acquire_inst_fd)?; // X19 = inst (refcnt++), X20 = global; preserves X0..X3
    let rd_no_own = a.cbz_fwd(X19);

    a.mov_x(X21, X0); // vfd
    a.mov_x(X22, X1); // dst
    a.mov_x(X23, X2); // len
    a.addr_fde(X25, X19, X21);
    a.bl_to(lock_inst)?;
    a.ldr_w(X9, X19, INST_CLOSING_OFF as u32);
    let rd_closing = a.cbnz_fwd(X9);

    // N1: len == 0 returns 0 immediately for owned io_uring fd (matches RUL_IO_URING=0)
    let rd_not_zero = a.cbnz_fwd(X23);
    a.movz(X24, 0, 0);
    let rd_u0 = a.b_fwd();
    let rd_not_zero_pos = a.pos();
    a.patch_cond(rd_not_zero, rd_not_zero_pos)?;

    let rd_chk = a.pos();
    a.ldrh(X9, X25, FDE_RD_LEN_OFF as u32);
    let rd_nb = a.cbz_fwd(X9);
    a.mov_x(X24, X23);
    a.cmp_x(X24, X9);
    let rd_tok = a.b_cond_fwd(CC_LS);
    a.mov_x(X24, X9);
    let rd_tok_pos = a.pos();
    a.patch_cond(rd_tok, rd_tok_pos)?;
    a.mov_x(X0, X22);
    a.ldrsh_x(X1, X25, FDE_RD_SLOT_OFF as u32);
    a.add_u32_off(X10, X19, INST_RD_POOL_OFF as u32);
    a.add_x_lsl(X1, X10, X1, IORING_SLOT_SHIFT);
    a.ldrh(X10, X25, FDE_RD_OFF_OFF as u32);
    a.add_x(X1, X1, X10);
    a.mov_x(X2, X24);
    a.emit_memcpy_loop()?;
    a.ldrh(X9, X25, FDE_RD_OFF_OFF as u32);
    a.add_x(X9, X9, X24);
    a.strh(X9, X25, FDE_RD_OFF_OFF as u32);
    a.ldrh(X9, X25, FDE_RD_LEN_OFF as u32);
    a.sub_x(X9, X9, X24);
    a.strh(X9, X25, FDE_RD_LEN_OFF as u32);
    let rd_dr = a.cbz_fwd(X9);
    a.ldr_w(X9, X25, FDE_REG_EVENTS_OFF as u32);
    a.mov_imm64(X10, u64::from(FDE_REG_REGISTERED | 1));
    a.and_x(X9, X9, X10);
    a.cmp_x(X9, X10);
    let rd_pr = a.b_cond_fwd(CC_NE);
    a.mov_x(X0, X21);
    a.bl_to(enqueue_ready)?;
    let rd_pr_pos = a.pos();
    a.patch_cond(rd_pr, rd_pr_pos)?;
    let rd_u1 = a.b_fwd();

    let rd_dr_pos = a.pos();
    a.patch_cond(rd_dr, rd_dr_pos)?;
    a.str_w(XZR, X25, FDE_RD_OFF_OFF as u32);
    a.ldr_w(X9, X25, FDE_FLAGS_OFF as u32);
    a.movz(X10, FDF_RD_EOF as u16, 0);
    a.tst_x(X9, X10);
    let rk1 = a.b_cond_fwd(CC_NE);
    a.ldr_w(X10, X25, FDE_RD_ERR_OFF as u32);
    let rk2 = a.cbnz_fwd(X10);
    a.ldr_w(X10, X25, FDE_READY_EVENTS_OFF as u32);
    a.movz(X11, 1, 0);
    a.bic_x(X10, X10, X11);
    a.str_w(X10, X25, FDE_READY_EVENTS_OFF as u32);
    let rk_pos = a.pos();
    a.patch_all_cond(&[rk1, rk2], rk_pos)?;
    a.ldr_w(X10, X25, FDE_REG_EVENTS_OFF as u32);
    a.mov_imm64(X11, u64::from(FDE_REG_REGISTERED));
    a.tst_x(X10, X11);
    let rd_adel = a.b_cond_fwd(CC_EQ);
    a.movz(X11, 1, 0);
    a.tst_x(X10, X11);
    let rdr1 = a.b_cond_fwd(CC_EQ);
    a.tst_x(X9, X11);
    let rdr2 = a.b_cond_fwd(CC_EQ);
    a.mov_x(X0, X21);
    a.mov_x(X1, X25);
    a.bl_to(queue_read)?;
    let rd_u2 = a.b_fwd();
    // B3: rd_after_del — reset error/ready/flags cleanly before releasing fd_owner under table_lock!
    let rd_adel_pos = a.pos();
    a.patch_cond(rd_adel, rd_adel_pos)?;
    a.ldrsh_x(X0, X25, FDE_RD_SLOT_OFF as u32);
    a.movz(X9, 0xFFFF, 0);
    a.strh(X9, X25, FDE_RD_SLOT_OFF as u32);
    a.bl_to(free_rd_slot)?;
    a.ldrh(X9, X25, FDE_WR_LEN_OFF as u32);
    let rdr3 = a.cbnz_fwd(X9);
    a.str_w(XZR, X25, FDE_RD_ERR_OFF as u32);
    a.str_w(XZR, X25, FDE_WR_ERR_OFF as u32);
    a.str_w(XZR, X25, FDE_READY_EVENTS_OFF as u32);
    a.ldr_w(X9, X25, FDE_FLAGS_OFF as u32);
    a.movz(X10, (FDF_IN_READY_Q | FDF_IN_REARM_Q) as u16, 0);
    a.and_x(X9, X9, X10);
    a.str_w(X9, X25, FDE_FLAGS_OFF as u32);
    a.mov_x(X14, X20);
    a.bl_to(lock_global_tbl)?;
    a.add_u32_off(X12, X20, GLOBAL_FD_OWNER_OFF as u32);
    a.add_x_lsl(X12, X12, X21, 3);
    a.ldr_x(X9, X12, 0);
    a.cmp_x(X9, X19);
    let rd_not_own = a.b_cond_fwd(CC_NE);
    a.str_x(XZR, X12, 0);
    let rd_not_own_pos = a.pos();
    a.patch_cond(rd_not_own, rd_not_own_pos)?;
    a.mov_x(X14, X20);
    a.bl_to(unlock_global_tbl)?;
    let rdr_pos = a.pos();
    a.patch_all_cond(&[rdr1, rdr2, rdr3], rdr_pos)?;
    let rd_u3 = a.b_fwd();

    let rd_nb_pos = a.pos();
    a.patch_cond(rd_nb, rd_nb_pos)?;
    a.ldrsw(X24, X25, FDE_RD_ERR_OFF as u32);
    let rd_ne = a.cbz_fwd(X24);
    a.str_w(XZR, X25, FDE_RD_ERR_OFF as u32);
    a.ldr_w(X9, X25, FDE_FLAGS_OFF as u32);
    a.movz(X10, FDF_RD_EOF as u16, 0);
    a.orr_x(X9, X9, X10);
    a.str_w(X9, X25, FDE_FLAGS_OFF as u32);
    let rd_u4 = a.b_fwd();
    let rd_ne_pos = a.pos();
    a.patch_cond(rd_ne, rd_ne_pos)?;
    a.ldr_w(X9, X25, FDE_FLAGS_OFF as u32);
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
    a.ldrh(X9, X25, FDE_RD_LEN_OFF as u32);
    a.cbnz_to(X9, rd_chk)?;
    a.ldr_w(X9, X25, FDE_RD_ERR_OFF as u32);
    a.cbnz_to(X9, rd_chk)?;
    a.ldr_w(X9, X25, FDE_FLAGS_OFF as u32);
    a.movz(X10, FDF_RD_EOF as u16, 0);
    a.tst_x(X9, X10);
    a.b_cond_to(CC_NE, rd_chk)?;
    a.ldr_w(X9, X19, INST_SQ_PENDING_OFF as u32);
    let rd_eag = a.cbz_fwd(X9);
    a.bl_to(flush_sq)?;
    a.bl_to(reap_cqes)?;
    a.ldrh(X9, X25, FDE_RD_LEN_OFF as u32);
    a.cbnz_to(X9, rd_chk)?;
    a.ldr_w(X9, X25, FDE_RD_ERR_OFF as u32);
    a.cbnz_to(X9, rd_chk)?;
    a.ldr_w(X9, X25, FDE_FLAGS_OFF as u32);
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
    let rd_cl_pos = a.pos();
    a.patch_cond(rd_closing, rd_cl_pos)?;
    a.mov_imm64(X24, IOURING_FALLTHROUGH);

    let rd_unlk = a.pos();
    for p in [rd_u0, rd_u1, rd_u2, rd_u3, rd_u4, rd_u5, rd_u6] {
        a.patch_b(p, rd_unlk)?;
    }
    a.bl_to(unlock_inst)?;
    a.mov_x(X0, X24);
    a.bl_to(release_inst)?;
    a.restore_callee();
    a.ret();

    let rd_no_own_pos = a.pos();
    a.patch_cond(rd_no_own, rd_no_own_pos)?;
    a.movz(X9, VFD_KIND_MASK as u16, 0);
    a.and_x(X9, X3, X9);
    a.cmp_imm(X9, VFD_KIND_SOCKET as u16);
    let rd_no_fl = a.b_cond_fwd(CC_NE);
    a.bl_to(flush_all)?;
    let rd_no_fl_pos = a.pos();
    a.patch_cond(rd_no_fl, rd_no_fl_pos)?;
    a.mov_imm64(X0, IOURING_FALLTHROUGH);
    a.restore_callee();
    a.ret();

    let rd_fft_pos = a.pos();
    a.patch_cond(rd_fft, rd_fft_pos)?;
    a.mov_imm64(X0, IOURING_FALLTHROUGH);
    a.ret();
    Ok(read)
}

fn emit_a64_stub_write(a: &mut A64Buf<'_>, h: &A64Helpers) -> Result<usize, AotError> {
    let lock_inst = h.lock_inst;
    let unlock_inst = h.unlock_inst;
    let flush_sq = h.flush_sq;
    let alloc_wr_slot = h.alloc_wr_slot;
    let free_wr_slot = h.free_wr_slot;
    let lock_global_tbl = h.lock_global_tbl;
    let unlock_global_tbl = h.unlock_global_tbl;
    let acquire_inst_fd = h.acquire_inst_fd;
    let release_inst = h.release_inst;
    let queue_poll_out = h.queue_poll_out;
    let queue_send = h.queue_send;
    let reap_cqes = h.reap_cqes;

    let refresh_credit = emit_a64_refresh_send_credit(a)?;

    // =====================================================================
    // Public Stub 5: IoUringWrite (X0=vfd, X1=src, X2=len, X3=tag_flags, X28=meta)
    // =====================================================================
    a.align16();
    let write = a.pos();
    a.ldr_x(X9, X28, SC_VFD_BASE_OFF as u32);
    a.ldr_x(X10, X9, VFD_HDR_GLOBAL_PTR_OFF as u32);
    let wr_fft1 = a.cbz_fwd(X10);
    a.save_callee();
    a.bl_to(acquire_inst_fd)?; // X19 = inst (refcnt++), X20 = global; preserves X0..X3
    let wr_fft2 = a.cbz_fwd(X19);

    a.mov_x(X21, X0); // vfd
    a.mov_x(X22, X1); // src
    a.mov_x(X23, X2); // len
    a.addr_fde(X25, X19, X21);
    a.bl_to(lock_inst)?;
    a.ldr_w(X9, X19, INST_CLOSING_OFF as u32);
    let wft_cl = a.cbnz_fwd(X9);

    a.ldr_w(X9, X25, FDE_FLAGS_OFF as u32);
    a.movz(X10, FDF_CAN_BUF_IO as u16, 0);
    a.tst_x(X9, X10);
    let wft1 = a.b_cond_fwd(CC_EQ);
    a.ldrsw(X24, X25, FDE_WR_ERR_OFF as u32);
    let wne1 = a.cbz_fwd(X24);
    a.str_w(XZR, X25, FDE_WR_ERR_OFF as u32);
    let wu1 = a.b_fwd();
    let wne1_pos = a.pos();
    a.patch_cond(wne1, wne1_pos)?;
    a.movz(X10, FDF_WR_INFLIGHT as u16, 0);
    a.tst_x(X9, X10);
    let wni1 = a.b_cond_fwd(CC_EQ);
    a.bl_to(reap_cqes)?;
    a.ldr_w(X9, X25, FDE_FLAGS_OFF as u32);
    a.movz(X10, FDF_WR_INFLIGHT as u16, 0);
    a.tst_x(X9, X10);
    let wni2 = a.b_cond_fwd(CC_EQ);
    a.ldr_w(X10, X19, INST_SQ_PENDING_OFF as u32);
    let wni3 = a.cbz_fwd(X10);
    a.bl_to(flush_sq)?;
    a.bl_to(reap_cqes)?;
    let wni_pos = a.pos();
    a.patch_all_cond(&[wni1, wni2, wni3], wni_pos)?;
    a.ldrsw(X24, X25, FDE_WR_ERR_OFF as u32);
    let wne2 = a.cbz_fwd(X24);
    a.str_w(XZR, X25, FDE_WR_ERR_OFF as u32);
    let wu2 = a.b_fwd();
    let wne2_pos = a.pos();
    a.patch_cond(wne2, wne2_pos)?;
    a.ldr_w(X9, X25, FDE_FLAGS_OFF as u32);
    a.movz(X10, FDF_WR_INFLIGHT as u16, 0);
    a.tst_x(X9, X10);
    let weag1 = a.b_cond_fwd(CC_NE);

    // B2: If staged partial write remains (wr_len > 0) with no op inflight (e.g. after DEL),
    // try synchronous non-blocking SYS_sendto to flush the backlog before returning -EAGAIN!
    a.ldrh(X10, X25, FDE_WR_LEN_OFF as u32);
    let w_no_backlog = a.cbz_fwd(X10);
    a.movz(X11, (FDF_POLL_OUT_INFLIGHT | FDF_AUX_POLL_OUT) as u16, 0);
    a.tst_x(X9, X11);
    let weag2 = a.b_cond_fwd(CC_NE);
    a.strh(XZR, X25, FDE_CREDIT_OFF as u32);
    let w_drain_lp = a.pos();
    a.ldrsw(X0, X25, FDE_OS_FD_OFF as u32);
    a.ldrsh_x(X11, X25, FDE_WR_SLOT_OFF as u32);
    a.add_u32_off(X1, X19, INST_WR_POOL_OFF as u32);
    a.add_x_lsl(X1, X1, X11, IORING_SLOT_SHIFT);
    a.ldrh(X12, X25, FDE_WR_OFF_OFF as u32);
    a.add_x(X1, X1, X12);
    a.ldrh(X2, X25, FDE_WR_LEN_OFF as u32);
    a.movz(X3, MSG_NOSIGNAL_DONTWAIT as u16, 0);
    a.movz(X4, 0, 0);
    a.movz(X5, 0, 0);
    a.movz(X8, A64_SYS_SENDTO, 0);
    a.svc0();
    a.cmn_imm(X0, 4); // -EINTR -> retry
    a.b_cond_to(CC_EQ, w_drain_lp)?;
    a.cmn_imm(X0, 11); // -EAGAIN -> re-arm poll_out if registered, return -EAGAIN
    let w_dr_not_eag = a.b_cond_fwd(CC_NE);
    a.ldr_w(X9, X25, FDE_REG_EVENTS_OFF as u32);
    a.mov_imm64(X10, u64::from(FDE_REG_REGISTERED));
    a.tst_x(X9, X10);
    let weag3 = a.b_cond_fwd(CC_EQ);
    a.mov_x(X0, X21);
    a.mov_x(X1, X25);
    a.bl_to(queue_poll_out)?;
    let weag4 = a.b_fwd();
    let w_dr_not_eag_pos = a.pos();
    a.patch_cond(w_dr_not_eag, w_dr_not_eag_pos)?;
    a.cmp_imm(X0, 0);
    let w_dr_ok = a.b_cond_fwd(CC_GT);
    // Fatal error during backlog drain (or 0): free slot, clear backlog, return errno
    a.mov_x(X24, X0);
    a.str_w(XZR, X25, FDE_WR_OFF_OFF as u32);
    a.ldr_w(X9, X25, FDE_FLAGS_OFF as u32);
    a.movz(X10, FDF_WR_WAITING_POLLOUT as u16, 0);
    a.bic_x(X9, X9, X10);
    a.str_w(X9, X25, FDE_FLAGS_OFF as u32);
    a.ldrsh_x(X0, X25, FDE_WR_SLOT_OFF as u32);
    a.movz(X9, 0xFFFF, 0);
    a.strh(X9, X25, FDE_WR_SLOT_OFF as u32);
    a.bl_to(free_wr_slot)?;
    let wu_dr_err = a.b_fwd();
    let w_dr_ok_pos = a.pos();
    a.patch_cond(w_dr_ok, w_dr_ok_pos)?;
    a.ldrh(X10, X25, FDE_WR_LEN_OFF as u32);
    a.cmp_x(X0, X10);
    let w_dr_all = a.b_cond_fwd(CC_HS);
    a.ldrh(X9, X25, FDE_WR_OFF_OFF as u32);
    a.add_x(X9, X9, X0);
    a.strh(X9, X25, FDE_WR_OFF_OFF as u32);
    a.sub_x(X10, X10, X0);
    a.strh(X10, X25, FDE_WR_LEN_OFF as u32);
    a.b_to(w_drain_lp)?;
    let w_dr_all_pos = a.pos();
    a.patch_cond(w_dr_all, w_dr_all_pos)?;
    a.str_w(XZR, X25, FDE_WR_OFF_OFF as u32);
    a.ldr_w(X9, X25, FDE_FLAGS_OFF as u32);
    a.movz(X10, FDF_WR_WAITING_POLLOUT as u16, 0);
    a.bic_x(X9, X9, X10);
    a.str_w(X9, X25, FDE_FLAGS_OFF as u32);
    a.ldrsh_x(X0, X25, FDE_WR_SLOT_OFF as u32);
    a.movz(X9, 0xFFFF, 0);
    a.strh(X9, X25, FDE_WR_SLOT_OFF as u32);
    a.bl_to(free_wr_slot)?;
    // If unregistered (after DEL) and rd_len == 0, release fd_owner cleanly now
    a.ldr_w(X9, X25, FDE_REG_EVENTS_OFF as u32);
    a.mov_imm64(X10, u64::from(FDE_REG_REGISTERED));
    a.tst_x(X9, X10);
    let w_dr_still_reg = a.b_cond_fwd(CC_NE);
    a.ldrh(X9, X25, FDE_RD_LEN_OFF as u32);
    let w_dr_still_rd = a.cbnz_fwd(X9);
    a.str_w(XZR, X25, FDE_RD_ERR_OFF as u32);
    a.str_w(XZR, X25, FDE_WR_ERR_OFF as u32);
    a.str_w(XZR, X25, FDE_READY_EVENTS_OFF as u32);
    a.ldr_w(X9, X25, FDE_FLAGS_OFF as u32);
    a.movz(X10, (FDF_IN_READY_Q | FDF_IN_REARM_Q) as u16, 0);
    a.and_x(X9, X9, X10);
    a.str_w(X9, X25, FDE_FLAGS_OFF as u32);
    a.mov_x(X14, X20);
    a.bl_to(lock_global_tbl)?;
    a.add_u32_off(X12, X20, GLOBAL_FD_OWNER_OFF as u32);
    a.add_x_lsl(X12, X12, X21, 3);
    a.ldr_x(X9, X12, 0);
    a.cmp_x(X9, X19);
    let w_dr_not_own = a.b_cond_fwd(CC_NE);
    a.str_x(XZR, X12, 0);
    let w_dr_not_own_pos = a.pos();
    a.patch_cond(w_dr_not_own, w_dr_not_own_pos)?;
    a.mov_x(X14, X20);
    a.bl_to(unlock_global_tbl)?;
    let w_dr_still_rd_pos = a.pos();
    a.patch_cond(w_dr_still_rd, w_dr_still_rd_pos)?;
    let wft_after_del = a.b_fwd();

    let w_no_backlog_pos = a.pos();
    a.patch_cond(w_no_backlog, w_no_backlog_pos)?;
    a.patch_cond(w_dr_still_reg, w_no_backlog_pos)?;
    // Do not stage new writes on a DEL'd socket: fall through to direct SYS_sendto!
    a.ldr_w(X9, X25, FDE_REG_EVENTS_OFF as u32);
    a.mov_imm64(X10, u64::from(FDE_REG_REGISTERED));
    a.tst_x(X9, X10);
    let wft_unreg = a.b_cond_fwd(CC_EQ);
    let wnz = a.cbnz_fwd(X23);
    a.movz(X24, 0, 0);
    let wu3 = a.b_fwd();
    let wnz_pos = a.pos();
    a.patch_cond(wnz, wnz_pos)?;
    a.ldr_w(X9, X25, FDE_FLAGS_OFF as u32);
    a.movz(X10, FDF_RD_EOF as u16, 0);
    a.tst_x(X9, X10);
    let wft2 = a.b_cond_fwd(CC_NE);
    a.ldr_w(X10, X25, FDE_READY_EVENTS_OFF as u32);
    a.movz(X11, 0x18, 0);
    a.tst_x(X10, X11);
    let wft3 = a.b_cond_fwd(CC_NE);
    a.mov_imm64(X10, u64::from(IORING_SLOT_BYTES));
    a.cmp_x(X23, X10);
    let wft4 = a.b_cond_fwd(CC_HI);
    // Acknowledge before the SEND completes only if the kernel is certain to take every byte:
    // debit the cost from the send credit, refreshing it from `SO_MEMINFO` when it runs low.
    a.add_x(X24, X23, X23);
    a.mov_imm64(X10, u64::from(SEND_CREDIT_BIAS));
    a.add_x(X24, X24, X10);
    a.lsr_imm(X24, X24, SEND_CREDIT_SHIFT);
    a.ldrh(X9, X25, FDE_CREDIT_OFF as u32);
    a.cmp_x(X9, X24);
    let w_has_credit = a.b_cond_fwd(CC_HS);
    a.bl_to(refresh_credit)?;
    a.cmp_x(X9, X24);
    let wft_no_credit = a.b_cond_fwd(CC_LO);
    let w_has_credit_pos = a.pos();
    a.patch_cond(w_has_credit, w_has_credit_pos)?;
    a.sub_x(X9, X9, X24);
    a.strh(X9, X25, FDE_CREDIT_OFF as u32);
    a.bl_to(alloc_wr_slot)?;
    a.cmp_imm(X0, 0);
    let wft5 = a.b_cond_fwd(CC_LT);
    a.strh(X0, X25, FDE_WR_SLOT_OFF as u32);
    a.str_w(XZR, X25, FDE_WR_OFF_OFF as u32);
    a.strh(X23, X25, FDE_WR_LEN_OFF as u32);
    a.add_u32_off(X10, X19, INST_WR_POOL_OFF as u32);
    a.add_x_lsl(X0, X10, X0, IORING_SLOT_SHIFT);
    a.mov_x(X1, X22);
    a.mov_x(X2, X23);
    a.emit_memcpy_loop()?;
    a.mov_x(X0, X21);
    a.mov_x(X1, X25);
    a.bl_to(queue_send)?;
    a.mov_x(X24, X23);
    let wu4 = a.b_fwd();

    let weag_pos = a.pos();
    a.patch_all_cond(&[weag1, weag2, weag3], weag_pos)?;
    a.patch_b(weag4, weag_pos)?;
    a.mov_imm64(X24, (-11_i64).cast_unsigned());
    let wu5 = a.b_fwd();

    let wft_pos = a.pos();
    a.patch_all_cond(
        &[
            wft_cl,
            wft1,
            wft_unreg,
            wft2,
            wft3,
            wft4,
            wft5,
            wft_no_credit,
        ],
        wft_pos,
    )?;
    a.patch_b(wft_after_del, wft_pos)?;
    // Every fall-through sends bytes the credit does not account for.
    a.strh(XZR, X25, FDE_CREDIT_OFF as u32);
    a.mov_imm64(X24, IOURING_FALLTHROUGH);

    let wu_pos = a.pos();
    for p in [wu1, wu2, wu_dr_err, wu3, wu4, wu5] {
        a.patch_b(p, wu_pos)?;
    }
    a.bl_to(unlock_inst)?;
    a.mov_x(X0, X24);
    a.bl_to(release_inst)?;
    a.restore_callee();
    a.ret();

    let wr_fft2_pos = a.pos();
    a.patch_cond(wr_fft2, wr_fft2_pos)?;
    a.mov_imm64(X0, IOURING_FALLTHROUGH);
    a.restore_callee();
    a.ret();

    let wr_fft1_pos = a.pos();
    a.patch_cond(wr_fft1, wr_fft1_pos)?;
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
    let lock_global_tbl = h.lock_global_tbl;
    let unlock_global_tbl = h.unlock_global_tbl;
    let acquire_inst_ep = h.acquire_inst_ep;
    let release_inst = h.release_inst;
    let reap_cqes = h.reap_cqes;
    let cancel_and_drain = h.cancel_and_drain;
    let send_staged = h.send_staged;

    // Helper: clean_vfd_in_inst (X19 = inst with refcnt>=1, X20 = global, X21 = vfd, X28 = meta).
    // Acquires inst.lock, checks if entry is registered/inflight/owned, cancels & resets, unlocks,
    // and releases inst refcnt! Preserves X20, X21, X22..X26, X28, X29.
    a.align16();
    let clean_vfd_in_inst = a.pos();
    a.sub_imm(SP, SP, 32);
    a.stp_x(X22, X30, SP, 0);
    a.bl_to(lock_inst)?;
    a.ldr_w(X9, X19, INST_CLOSING_OFF as u32);
    let cv_skip1 = a.cbnz_fwd(X9);
    a.addr_fde(X22, X19, X21);
    a.ldr_w(X9, X22, FDE_REG_EVENTS_OFF as u32);
    let cv_do1 = a.cbnz_fwd(X9);
    a.ldr_w(X9, X22, FDE_FLAGS_OFF as u32);
    a.movz(
        X10,
        (FDF_ANY_INFLIGHT | FDF_AUX_POLL_OUT | FDF_AUX_POLL_IN | FDF_AUX_REGISTERED) as u16,
        0,
    );
    a.tst_x(X9, X10);
    let cv_do2 = a.b_cond_fwd(CC_NE);
    a.ldrsh_x(X9, X22, FDE_RD_SLOT_OFF as u32);
    a.cmp_imm(X9, 0);
    let cv_do3 = a.b_cond_fwd(CC_GE);
    a.ldrsh_x(X9, X22, FDE_WR_SLOT_OFF as u32);
    a.cmp_imm(X9, 0);
    let cv_do4 = a.b_cond_fwd(CC_GE);
    a.add_u32_off(X12, X20, GLOBAL_FD_OWNER_OFF as u32);
    a.add_x_lsl(X12, X12, X21, 3);
    a.ldr_x(X9, X12, 0);
    a.cmp_x(X9, X19);
    let cv_skip2 = a.b_cond_fwd(CC_NE);
    let cv_do_pos = a.pos();
    a.patch_all_cond(&[cv_do1, cv_do2, cv_do3, cv_do4], cv_do_pos)?;
    a.str_w(XZR, X22, FDE_REG_EVENTS_OFF as u32);
    a.str_w(XZR, X22, FDE_READY_EVENTS_OFF as u32);
    a.mov_x(X0, X21);
    a.mov_x(X1, X22);
    a.movz(X2, 1, 0);
    a.bl_to(cancel_and_drain)?;
    // Hand any staged remainder to the kernel before its slot is released.
    a.mov_x(X1, X22);
    a.bl_to(send_staged)?;
    let cv_sent = a.cbz_fwd(X0);
    a.str_x(X0, SP, 32); // caller's "bytes lost" flag, above this helper's frame
    let cv_sent_pos = a.pos();
    a.patch_cond(cv_sent, cv_sent_pos)?;
    a.strh(XZR, X22, FDE_CREDIT_OFF as u32);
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
    a.mov_x(X14, X20);
    a.bl_to(lock_global_tbl)?;
    a.add_u32_off(X12, X20, GLOBAL_FD_OWNER_OFF as u32);
    a.add_x_lsl(X12, X12, X21, 3);
    a.ldr_x(X9, X12, 0);
    a.cmp_x(X9, X19);
    let cv_not_own = a.b_cond_fwd(CC_NE);
    a.str_x(XZR, X12, 0);
    let cv_not_own_pos = a.pos();
    a.patch_cond(cv_not_own, cv_not_own_pos)?;
    a.mov_x(X14, X20);
    a.bl_to(unlock_global_tbl)?;
    let cv_skip_pos = a.pos();
    a.patch_all_cond(&[cv_skip1, cv_skip2], cv_skip_pos)?;
    a.bl_to(unlock_inst)?;
    a.bl_to(release_inst)?;
    a.ldp_x(X22, X30, SP, 0);
    a.add_imm(SP, SP, 32);
    a.ret();

    // =====================================================================
    // Public Stub 6: IoUringClose (X0=vfd, X1=old_tag_flags, X28=meta).
    // Out: X0 bit 0 = ring_fd ownership transferred to release_inst (skip SYS_close),
    //      X0 bit 1 = bytes already acknowledged to the guest could not be sent.
    // =====================================================================
    a.align16();
    let close = a.pos();
    a.ldr_x(X9, X28, SC_VFD_BASE_OFF as u32);
    a.ldr_x(X10, X9, VFD_HDR_GLOBAL_PTR_OFF as u32);
    let cl_f0 = a.cbz_fwd(X10);
    a.save_callee();
    a.sub_imm(SP, SP, 16);
    a.str_x(XZR, SP, 0); // "bytes lost" flag
    a.mov_x(X21, X0); // vfd (preserved across acquire_inst_ep which writes X20 = global!)
    a.mov_x(X20, X10); // global
    a.movz(X9, VFD_KIND_MASK as u16, 0);
    a.and_x(X9, X1, X9);
    a.cmp_imm(X9, VFD_KIND_EPOLL as u16);
    let cl_ep = a.b_cond_fwd(CC_EQ);
    a.cmp_imm(X9, VFD_KIND_SOCKET as u16);
    let cl_sk = a.b_cond_fwd(CC_EQ);
    a.cmp_imm(X9, VFD_KIND_EVENTFD as u16);
    let cl_z1 = a.b_cond_fwd(CC_NE);

    // B4/S1: Closing SOCKET or EVENTFD — snapshot active epfd set under global.table_lock and clean vfd across all live instances!
    let cl_sk_pos = a.pos();
    a.patch_cond(cl_sk, cl_sk_pos)?;
    a.mov_x(X14, X20);
    a.bl_to(lock_global_tbl)?;
    a.ldr_w(X12, X20, GLOBAL_ACTIVE_EP_CNT_OFF as u32);
    a.ldr_w(X13, X20, GLOBAL_ACTIVE_HI_CNT_OFF as u32);
    a.ldr_x(X22, X20, GLOBAL_ACTIVE_BM_LO_OFF as u32);
    a.mov_x(X14, X20);
    a.bl_to(unlock_global_tbl)?;
    let cl_z2 = a.cbz_fwd(X12);
    let cl_scan_all = a.cbnz_fwd(X13);
    // O(active) fast path: iterate set bits in X22 (GLOBAL_ACTIVE_BM_LO, epfds < 64)
    let cl_bm_lp = a.pos();
    let cl_bm_done = a.cbz_fwd(X22);
    a.rbit_x(X10, X22);
    a.clz_x(X0, X10); // lowest set bit index (epfd)
    a.movz(X11, 1, 0);
    a.lslv_x(X11, X11, X0);
    a.bic_x(X22, X22, X11);
    a.bl_to(acquire_inst_ep)?; // X19 = inst (refcnt++), X20 = global (X21 = vfd preserved!)
    let cl_bm_skip = a.cbz_fwd(X19);
    a.bl_to(clean_vfd_in_inst)?;
    let cl_bm_skip_pos = a.pos();
    a.patch_cond(cl_bm_skip, cl_bm_skip_pos)?;
    a.b_to(cl_bm_lp)?;

    // Slow path: epfd >= 64 active -> scan 3..1024
    let cl_scan_all_pos = a.pos();
    a.patch_cond(cl_scan_all, cl_scan_all_pos)?;
    a.movz(X22, 3, 0);
    let cl_all_lp = a.pos();
    a.mov_x(X0, X22);
    a.bl_to(acquire_inst_ep)?;
    let cl_all_skip = a.cbz_fwd(X19);
    a.bl_to(clean_vfd_in_inst)?;
    let cl_all_skip_pos = a.pos();
    a.patch_cond(cl_all_skip, cl_all_skip_pos)?;
    a.add_imm(X22, X22, 1);
    a.cmp_imm(X22, 1024);
    a.b_cond_to(CC_LO, cl_all_lp)?;

    let cl_bm_done_pos = a.pos();
    a.patch_cond(cl_bm_done, cl_bm_done_pos)?;
    a.movz(X0, 0, 0);
    let cl_r1 = a.b_fwd();

    // B1: Closing EPOLL VFD — detach under global.table_lock, then lock inst, set INST_CLOSING=1,
    // drain inflight ops, post wake-up NOP if refcnt > 1, unlock, release_inst (1->0 unmaps!).
    let cl_ep_pos = a.pos();
    a.patch_cond(cl_ep, cl_ep_pos)?;
    a.mov_x(X14, X20);
    a.bl_to(lock_global_tbl)?;
    a.add_x_lsl(X9, X20, X21, 3);
    a.ldr_x(X19, X9, 0);
    let cl_ep_none = a.cbz_fwd(X19);
    a.str_x(XZR, X9, 0);
    a.ldr_w(X9, X20, GLOBAL_ACTIVE_EP_CNT_OFF as u32);
    let ep_cz = a.cbz_fwd(X9);
    a.sub_w_imm(X9, X9, 1);
    a.str_w(X9, X20, GLOBAL_ACTIVE_EP_CNT_OFF as u32);
    let ep_cz_pos = a.pos();
    a.patch_cond(ep_cz, ep_cz_pos)?;
    a.cmp_imm(X21, 64);
    let ep_hi_dec = a.b_cond_fwd(CC_HS);
    a.movz(X10, 1, 0);
    a.lslv_x(X10, X10, X21);
    a.ldr_x(X9, X20, GLOBAL_ACTIVE_BM_LO_OFF as u32);
    a.bic_x(X9, X9, X10);
    a.str_x(X9, X20, GLOBAL_ACTIVE_BM_LO_OFF as u32);
    let ep_bm_dec_done = a.b_fwd();
    let ep_hi_dec_pos = a.pos();
    a.patch_cond(ep_hi_dec, ep_hi_dec_pos)?;
    a.ldr_w(X9, X20, GLOBAL_ACTIVE_HI_CNT_OFF as u32);
    let ep_hcz = a.cbz_fwd(X9);
    a.sub_w_imm(X9, X9, 1);
    a.str_w(X9, X20, GLOBAL_ACTIVE_HI_CNT_OFF as u32);
    let ep_hcz_pos = a.pos();
    a.patch_cond(ep_hcz, ep_hcz_pos)?;
    let ep_bm_dec_done_pos = a.pos();
    a.patch_b(ep_bm_dec_done, ep_bm_dec_done_pos)?;
    a.mov_x(X14, X20);
    a.bl_to(unlock_global_tbl)?;

    // Acquire inst.lock (strict lock hierarchy: table_lock already released!)
    a.bl_to(lock_inst)?;
    a.movz(X9, 1, 0);
    a.str_w(X9, X19, INST_CLOSING_OFF as u32);
    // Clear all fd_owner[3..1024] == inst under table_lock
    a.mov_x(X14, X20);
    a.bl_to(lock_global_tbl)?;
    a.movz(X22, 3, 0);
    a.add_u32_off(X12, X20, GLOBAL_FD_OWNER_OFF as u32);
    let ep_clr_own_lp = a.pos();
    a.add_x_lsl(X13, X12, X22, 3);
    a.ldr_x(X9, X13, 0);
    a.cmp_x(X9, X19);
    let ep_clr_skip = a.b_cond_fwd(CC_NE);
    a.str_x(XZR, X13, 0);
    let ep_clr_skip_pos = a.pos();
    a.patch_cond(ep_clr_skip, ep_clr_skip_pos)?;
    a.add_imm(X22, X22, 1);
    a.cmp_imm(X22, 1024);
    a.b_cond_to(CC_LO, ep_clr_own_lp)?;
    a.mov_x(X14, X20);
    a.bl_to(unlock_global_tbl)?;

    // Cancel & drain every entry with active ops or aux registration
    a.movz(X22, 3, 0);
    let ep_lp = a.pos();
    a.addr_fde(X23, X19, X22);
    a.ldr_w(X9, X23, FDE_FLAGS_OFF as u32);
    a.movz(
        X10,
        (FDF_ANY_INFLIGHT | FDF_AUX_POLL_OUT | FDF_AUX_POLL_IN | FDF_AUX_REGISTERED) as u16,
        0,
    );
    a.tst_x(X9, X10);
    let ep_skip = a.b_cond_fwd(CC_EQ);
    a.mov_x(X0, X22);
    a.mov_x(X1, X23);
    a.movz(X2, 1, 0);
    a.bl_to(cancel_and_drain)?;
    let ep_skip_pos = a.pos();
    a.patch_cond(ep_skip, ep_skip_pos)?;
    // The sockets stay open, but the instance that owns their staged bytes is going away.
    a.mov_x(X1, X23);
    a.bl_to(send_staged)?;
    let ep_sent = a.cbz_fwd(X0);
    a.str_x(X0, SP, 0);
    let ep_sent_pos = a.pos();
    a.patch_cond(ep_sent, ep_sent_pos)?;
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
    // B1: Wake any concurrent worker blocked in IoUringWait with IORING_OP_NOP
    a.ldr_w(X9, X19, INST_REFCNT_OFF as u32);
    a.cmp_imm(X9, 1);
    let ep_no_wake = a.b_cond_fwd(CC_LS);
    a.bl_to(alloc_sqe)?;
    a.movz(X9, u16::from(IORING_OP_NOP), 0);
    a.strb(X9, X0, 0);
    a.mov_imm64(X9, u64::from(UD_OP_CANCEL << 16));
    a.str_x(X9, X0, 32);
    a.bl_to(flush_sq)?;
    let ep_no_wake_pos = a.pos();
    a.patch_cond(ep_no_wake, ep_no_wake_pos)?;
    a.bl_to(unlock_inst)?;
    a.movz(X0, 1, 0); // release_inst (1->0) owns close(ring_fd) & munmap(inst)
    a.bl_to(release_inst)?;
    let cl_r2 = a.b_fwd();

    let cl_ep_none_pos = a.pos();
    a.patch_cond(cl_ep_none, cl_ep_none_pos)?;
    a.mov_x(X14, X20);
    a.bl_to(unlock_global_tbl)?;
    let cl_z_pos = a.pos();
    a.patch_all_cond(&[cl_z1, cl_z2], cl_z_pos)?;
    a.movz(X0, 0, 0);
    let cl_ret = a.pos();
    a.patch_b(cl_r1, cl_ret)?;
    a.patch_b(cl_r2, cl_ret)?;
    a.ldr_x(X9, SP, 0);
    a.add_x(X9, X9, X9);
    a.orr_x(X0, X0, X9);
    a.add_imm(SP, SP, 16);
    a.restore_callee();
    a.ret();

    let cl_f0_pos = a.pos();
    a.patch_cond(cl_f0, cl_f0_pos)?;
    a.movz(X0, 0, 0);
    a.ret();

    Ok(close)
}
