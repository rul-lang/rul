//! Multishot receive (`IORING_OP_RECV_MULTISHOT` + provided buffer ring) runtime tests: chained and
//! partially read buffers, buffer exhaustion (`-ENOBUFS`), buffer accounting across connection
//! churn, `SysEpollCtl` DEL/MOD while data is in flight, the poll that may precede a blocking wait,
//! and every receive tier behind it.

use std::cell::Cell;
use std::fs;
use std::io::{Read, Write};
use std::net::{Shutdown, TcpStream};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use crate::aot::compile_rl_to_executable;
use crate::aot_io_uring::{
    INST_CQ_MASK_OFF, INST_MMAP_BYTES, INST_RING_FD_OFF, INST_SPIN_NEED_OFF, INST_SPIN_STREAK_OFF,
    INST_SQ_MASK_OFF, SPIN_NEED_MAX, SPIN_NEED_MIN,
};
use crate::transpiler::assemble_rul;
use crate::verifier::verify_program;

/// `(label, RUL_IO_URING)` for every receive tier, `nospin` being multishot without the poll before
/// a blocking wait. Hosts that refuse a tier fall through to the next one, so the byte-level
/// assertions below hold everywhere.
const TIERS: [(&str, Option<&str>); 5] = [
    ("multishot", None),
    ("nospin", Some("nospin")),
    ("oneshot", Some("oneshot")),
    ("recv", Some("recv")),
    ("epoll", Some("0")),
];

/// First byte of a connection selects what the server does with it.
const CMD_PLAIN: u8 = 1;
/// `SysClose` right after the first read, whatever is still unread.
const CMD_ABANDON: u8 = 0xEE;
/// Barrier, `SysEpollCtl(DEL)`, read until `-EAGAIN`, barrier, `ADD` + `DEL` back to back (the receive
/// is still queued, so it completes while the DEL drains it), read until `-EAGAIN`, `ADD`.
/// Both barriers run for the first read of the connection only.
const CMD_DEL: u8 = 0xED;
/// `SysEpollCtl(MOD, 0)` then `SysEpollCtl(MOD, EPOLLIN)` after every read.
const CMD_MOD: u8 = 0xEC;

/// Level-triggered server doing one `SysRead(read_len)` per readiness event and hashing every byte in
/// order. On EOF it answers `count:u64le hash:u64le` and closes. Arguments: `read_len barrier echo
/// wait_ms`. Prints its port (`u16be`) once it listens. When `barrier` connections were accepted it
/// submits pending work, prints one byte and blocks on stdin, so the kernel keeps receiving while
/// nothing is consumed. With `wait_ms > 0` every wait that times out prints the number of events
/// served so far (`u16le`).
const SERVER_RUL: &str = r#"
cap NET|STDIO|DIVERGE
proof 1 rule=region_decl target=0 lo=64 hi=64 witness=u8:plain
proof 2 rule=region_decl target=1 lo=65536 hi=65536 witness=u8:plain
proof 3 rule=region_decl target=2 lo=256 hi=256 witness=i64:plain
proof 4 rule=region_decl target=3 lo=1024 hi=1024 witness=i64:plain
proof 5 rule=region_decl target=4 lo=1024 hi=1024 witness=i64:plain
proof 6 rule=region_decl target=5 lo=8 hi=8 witness=i64:plain
proof 7 rule=region_decl target=6 lo=1024 hi=1024 witness=i64:plain
proof 8 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 9 rule=func_sig target=1 lo=0 hi=0 witness=i64
proof 10 rule=func_sig target=2 lo=1 hi=i64 witness=i64
proof 11 rule=func_sig target=3 lo=1 hi=i64 witness=i64
proof 12 rule=func_sig target=4 lo=0 hi=0 witness=i64
proof 13 rule=func_sig target=5 lo=0 hi=0 witness=i64

# Func 0: decimal argument
Func 0
local %idx = 0
local %len = 1
local %i = 2
local %v = 3
$c32 = ConstI64 i64x1 const_i64=32
$c16 = ConstI64 i64x1 const_i64=16
%len = SysArgv i64x1 a=%idx b=0 c=$c32 d=$c16
%v = 0
%i = 0
Block
  Loop
    $lt = CmpLt %i %len
    $nlt = MaskNot $lt
    BrIf $nlt 1
    $pos = Add 32 %i
    $ch = RegionLoad u8x1 0 $pos
    $chi = Cast $ch
    $dig = Sub $chi 48
    $p10 = Mul %v 10
    %v = Add $p10 $dig
    %i = Add %i 1
    Br 0
  End
End
Return %v
End 0

# Func 1: submit pending work, print one byte, wait for one byte on stdin
Func 1
$z = ConstI64 i64x1 const_i64=0
$one = ConstI64 i64x1 const_i64=1
$c128 = ConstI64 i64x1 const_i64=128
$c56 = ConstI64 i64x1 const_i64=56
$ep = RegionLoad i64x1 5 0
$ca = CallArg i64x1 a=$c128 b=$z
$nw = SysEpollWait i64x1 a=$ep b=2 c=$z
$w = SysWrite i64x1 a=$one b=0 c=$c56 d=$one
$r = SysRead i64x1 a=$z b=0 c=$c56 d=$one
Return $r
End 0

# Func 2: answer `count hash` and close
Func 2
local %fd = 0
local %j = 1
local %cnt = 2
local %h = 3
$c16 = ConstI64 i64x1 const_i64=16
$c32 = ConstI64 i64x1 const_i64=32
%cnt = RegionLoad i64x1 3 %fd
%h = RegionLoad i64x1 4 %fd
%j = 0
Block
  Loop
    $lt = CmpLt %j 8
    $nlt = MaskNot $lt
    BrIf $nlt 1
    $sh = Mul %j 8
    $cs = ShrU %cnt $sh
    $cb = BitAnd $cs 255
    $cu = Cast u8x1 $cb
    $cp = Add 32 %j
    RegionStore u8x1 0 $cp $cu
    $hs = ShrU %h $sh
    $hb = BitAnd $hs 255
    $hu = Cast u8x1 $hb
    $hp = Add 40 %j
    RegionStore u8x1 0 $hp $hu
    %j = Add %j 1
    Br 0
  End
End
$w = SysWrite i64x1 a=%fd b=0 c=$c32 d=$c16
$cl = SysClose i64x1 a=%fd b=0
Return $w
End 0

# Func 3: one readiness event
Func 3
local %fd = 0
local %n = 1
local %j = 2
local %h = 3
local %cnt = 4
local %cmd = 5
local %deleted = 6
local %opening = 7
$z = ConstI64 i64x1 const_i64=0
$one = ConstI64 i64x1 const_i64=1
$two = ConstI64 i64x1 const_i64=2
$three = ConstI64 i64x1 const_i64=3
$ep = RegionLoad i64x1 5 0
$rlen = RegionLoad i64x1 5 1
$echo = RegionLoad i64x1 5 2
$tok = Add %fd 1000
$vfd = Add %fd 0
%deleted = 0
%opening = 0
Block
  Loop
    %n = SysRead i64x1 a=%fd b=1 c=$z d=$rlen
    $dry = CmpEq %n -11
    $once = CmpEq %deleted 1
    If $dry
      If $once
        $op = CmpEq %opening 1
        If $op
          $bar2 = Call 1()
        End
        $a4 = CallArg i64x1 a=$one b=$tok
        $d2 = SysEpollCtl i64x1 a=$ep b=$one c=$vfd
        $a5 = CallArg i64x1 a=$z b=$tok
        $d3 = SysEpollCtl i64x1 a=$ep b=$two c=$vfd
        %deleted = 2
        %n = SysRead i64x1 a=%fd b=1 c=$z d=$rlen
      End
    End
    $gt = CmpLt 0 %n
    $ngt = MaskNot $gt
    BrIf $ngt 1
    %cnt = RegionLoad i64x1 3 %fd
    %h = RegionLoad i64x1 4 %fd
    %j = 0
    Block
      Loop
        $lt = CmpLt %j %n
        $nlt = MaskNot $lt
        BrIf $nlt 1
        $b = RegionLoad u8x1 1 %j
        $bi = Cast $b
        $m = Mul %h 131
        $s = Add $m $bi
        %h = BitAnd $s 4294967295
        %j = Add %j 1
        Br 0
      End
    End
    RegionStore i64x1 4 %fd %h
    $cn = Add %cnt %n
    RegionStore i64x1 3 %fd $cn
    $first = CmpEq %cnt 0
    If $first
      $b0 = RegionLoad u8x1 1 0
      $b0i = Cast $b0
      RegionStore i64x1 6 %fd $b0i
    End
    %cmd = RegionLoad i64x1 6 %fd
    $is_echo = CmpEq $echo 1
    If $is_echo
      $we = SysWrite i64x1 a=%fd b=1 c=$z d=%n
      Return 1
    End
    $is_ab = CmpEq %cmd 238
    If $is_ab
      $ca = SysClose i64x1 a=%fd b=0
      Return 2
    End
    $is_mod = CmpEq %cmd 236
    If $is_mod
      $a0 = CallArg i64x1 a=$z b=$tok
      $m0 = SysEpollCtl i64x1 a=$ep b=$three c=$vfd
      $a1 = CallArg i64x1 a=$one b=$tok
      $m1 = SysEpollCtl i64x1 a=$ep b=$three c=$vfd
      Return 3
    End
    $is_del = CmpEq %cmd 237
    $not_del = MaskNot $is_del
    If $not_del
      Return 4
    End
    $live = CmpEq %deleted 0
    If $live
      If $first
        %opening = 1
        $bar = Call 1()
      End
      $a2 = CallArg i64x1 a=$z b=$tok
      $d0 = SysEpollCtl i64x1 a=$ep b=$two c=$vfd
      %deleted = 1
    End
    Br 0
  End
End
$eag = CmpEq %n -11
If $eag
  $dd = CmpLt 0 %deleted
  If $dd
    $a3 = CallArg i64x1 a=$one b=$tok
    $d1 = SysEpollCtl i64x1 a=$ep b=$one c=$vfd
  End
  Return 0
End
$eof = CmpEq %n 0
If $eof
  $rep = Call 2(%fd)
  Return $rep
End
$cl = SysClose i64x1 a=%fd b=0
Return %n
End 0

# Func 4: accept loop
Func 4
local %srv = 0
local %ep = 1
local %nw = 2
local %i = 3
local %fd = 4
local %accepted = 5
local %barrier = 6
local %tick = 7
local %wait = 8
local %served = 9
$z = ConstI64 i64x1 const_i64=0
$one = ConstI64 i64x1 const_i64=1
$two = ConstI64 i64x1 const_i64=2
$three = ConstI64 i64x1 const_i64=3
$c16 = ConstI64 i64x1 const_i64=16
$c60 = ConstI64 i64x1 const_i64=60
$c128 = ConstI64 i64x1 const_i64=128
$backlog = ConstI64 i64x1 const_i64=1024
$nb = ConstI64 i64x1 const_i64=2048
$rlen = Call 0($z)
%barrier = Call 0($one)
$echo = Call 0($two)
%tick = Call 0($three)
%wait = 20000
$ticks = CmpLt 0 %tick
If $ticks
  %wait = Add %tick 0
End
%served = 0
RegionStore i64x1 5 1 $rlen
RegionStore i64x1 5 2 $echo
$u_af = Cast u8x1 2
$u_127 = Cast u8x1 127
$u_1 = Cast u8x1 1
RegionStore u8x1 0 0 $u_af
RegionStore u8x1 0 4 $u_127
RegionStore u8x1 0 7 $u_1
%srv = SysSocket i64x1 a=$two b=$one c=$nb
$br = SysBind i64x1 a=%srv b=0 c=$z d=$c16
$gs = SysGetsockname i64x1 a=%srv b=0 c=$z d=$c16
$lr = SysListen i64x1 a=%srv b=$backlog
$pw = SysWrite i64x1 a=$one b=0 c=$two d=$two
%ep = SysEpollCreate i64x1 a=$z b=0
RegionStore i64x1 5 0 %ep
$epv = Add %ep 0
$srvv = Add %srv 0
$ca_s = CallArg i64x1 a=$one b=$one
$cs = SysEpollCtl i64x1 a=$epv b=$one c=$srvv
%accepted = 0
Block
  Loop
    $hit = CmpEq %accepted %barrier
    If $hit
      $pos = CmpLt 0 %barrier
      If $pos
        %barrier = 0
        $bar = Call 1()
      End
    End
    $wv = Add %wait 0
    $ca_w = CallArg i64x1 a=$c128 b=$wv
    %nw = SysEpollWait i64x1 a=$epv b=2 c=$z
    $to = CmpLt %nw 1
    If $to
      $tk0 = CmpLt 0 %tick
      If $tk0
        $lo = BitAnd %served 255
        $sh = ShrU %served 8
        $hi = BitAnd $sh 255
        $lob = Cast u8x1 $lo
        $hib = Cast u8x1 $hi
        RegionStore u8x1 0 60 $lob
        RegionStore u8x1 0 61 $hib
        $tw = SysWrite i64x1 a=$one b=0 c=$c60 d=$two
        Br 2
      End
      Return -10
    End
    %i = 0
    Block
      Loop
        $ilt = CmpLt %i %nw
        $inlt = MaskNot $ilt
        BrIf $inlt 1
        $i2 = Mul %i 2
        $tp = Add $i2 1
        $tok = RegionLoad i64x1 2 $tp
        %i = Add %i 1
        $is_l = CmpEq $tok 1
        If $is_l
          Block
            Loop
              %fd = SysAccept i64x1 a=%srv b=none c=none d=$nb
              $an = CmpLt %fd 0
              BrIf $an 1
              RegionStore i64x1 3 %fd $z
              RegionStore i64x1 4 %fd $z
              RegionStore i64x1 6 %fd $z
              $tk = Add %fd 1000
              $nfd = Add %fd 0
              $ca_a = CallArg i64x1 a=$one b=$tk
              $ca = SysEpollCtl i64x1 a=$epv b=$one c=$nfd
              %accepted = Add %accepted 1
              $full = CmpEq %accepted %barrier
              BrIf $full 1
              Br 0
            End
          End
          Br 1
        End
        $cfd = Sub $tok 1000
        $hr = Call 3($cfd)
        %served = Add %served 1
        Br 0
      End
    End
    Br 0
  End
End
Return 0
End 0

$entry = Func 5
$ans = Call 4()
End $ans
output $entry
"#;

static SEQ: AtomicU64 = AtomicU64::new(0);

struct ServerExe(PathBuf);

impl ServerExe {
    fn build() -> Result<Self, String> {
        let prog = assemble_rul(SERVER_RUL).map_err(|e| e.to_string())?;
        verify_program(&prog).map_err(|e| e.to_string())?;
        let path = std::env::temp_dir().join(format!(
            "rul_v13_multishot_{}_{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        compile_rl_to_executable(&prog, &path).map_err(|e| format!("compile: {e}"))?;
        Ok(Self(path))
    }
}

impl Drop for ServerExe {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

struct Server {
    child: Child,
    port: u16,
}

impl Server {
    fn spawn(
        exe: &Path,
        tier: Option<&str>,
        read_len: usize,
        barrier: usize,
        echo: bool,
    ) -> Result<Self, String> {
        Self::spawn_ticking(exe, tier, read_len, barrier, echo, 0)
    }

    fn spawn_ticking(
        exe: &Path,
        tier: Option<&str>,
        read_len: usize,
        barrier: usize,
        echo: bool,
        wait_ms: u32,
    ) -> Result<Self, String> {
        let mut cmd = Command::new(exe);
        cmd.args([
            read_len.to_string(),
            barrier.to_string(),
            u8::from(echo).to_string(),
            wait_ms.to_string(),
        ]);
        match tier {
            Some(v) => cmd.env("RUL_IO_URING", v),
            None => cmd.env_remove("RUL_IO_URING"),
        };
        Self::start(cmd)
    }

    fn start(mut cmd: Command) -> Result<Self, String> {
        cmd.stdin(Stdio::piped()).stdout(Stdio::piped());
        // ETXTBSY: another test thread forked while the executable was still open for writing
        let mut attempt = 0;
        let child = loop {
            match cmd.spawn() {
                Ok(child) => break child,
                Err(e) if e.raw_os_error() == Some(26) && attempt < 200 => {
                    attempt += 1;
                    std::thread::sleep(Duration::from_millis(5));
                }
                Err(e) => return Err(format!("spawn: {e}")),
            }
        };
        let mut srv = Self { child, port: 0 };
        let mut port = [0u8; 2];
        srv.child
            .stdout
            .as_mut()
            .ok_or("no stdout")?
            .read_exact(&mut port)
            .map_err(|e| format!("server did not start: {e}"))?;
        srv.port = u16::from_be_bytes(port);
        Ok(srv)
    }

    fn connect(&self) -> Result<TcpStream, String> {
        let s =
            TcpStream::connect(("127.0.0.1", self.port)).map_err(|e| format!("connect: {e}"))?;
        s.set_nodelay(true).map_err(|e| e.to_string())?;
        s.set_read_timeout(Some(Duration::from_secs(8)))
            .map_err(|e| e.to_string())?;
        Ok(s)
    }

    /// Blocks until the server sits at its barrier.
    fn await_barrier(&mut self) -> Result<(), String> {
        let out = self.child.stdout.as_mut().ok_or("no stdout")?;
        out.read_exact(&mut [0u8; 1])
            .map_err(|e| format!("barrier: {e}"))
    }

    fn release(&mut self) -> Result<(), String> {
        let stdin = self.child.stdin.as_mut().ok_or("no stdin")?;
        stdin
            .write_all(b"g")
            .and_then(|()| stdin.flush())
            .map_err(|e| format!("release: {e}"))
    }

    /// Blocks until a wait of a `spawn_ticking` server times out after `served` events.
    fn await_tick(&mut self, served: u16) -> Result<(), String> {
        let out = self.child.stdout.as_mut().ok_or("no stdout")?;
        let mut tick = [0u8; 2];
        while u16::from_le_bytes(tick) < served {
            out.read_exact(&mut tick)
                .map_err(|e| format!("tick: {e}"))?;
        }
        Ok(())
    }

    /// Descriptor number of the server's ring (`None` without `io_uring`).
    fn ring_fd(&self) -> Option<u32> {
        fs::read_dir(format!("/proc/{}/fd", self.child.id()))
            .ok()?
            .flatten()
            .find(|fd| {
                fs::read_link(fd.path()).is_ok_and(|l| l.to_string_lossy().contains("io_uring"))
            })?
            .file_name()
            .to_str()?
            .parse()
            .ok()
    }

    /// One counter of the server's ring from `/proc/<pid>/fdinfo` (`None` without `io_uring`).
    fn ring_counter(&self, key: &str) -> Option<u64> {
        let info = format!("/proc/{}/fdinfo/{}", self.child.id(), self.ring_fd()?);
        fs::read_to_string(info).ok()?.lines().find_map(|l| {
            let (k, v) = l.split_once(':')?;
            (k == key).then(|| v.trim().parse().ok())?
        })
    }

    /// `(short waits required before polling, short waits seen in a row)`, read from the ring
    /// instance in the server's memory. `None` without a ring, or where a parent may not do that.
    fn poll_state(&self) -> Option<(u32, u32)> {
        let pid = self.child.id();
        let ring_fd = self.ring_fd()?;
        let mem = fs::File::open(format!("/proc/{pid}/mem")).ok()?;
        for line in fs::read_to_string(format!("/proc/{pid}/maps"))
            .ok()?
            .lines()
        {
            let mut cols = line.split_whitespace();
            let (lo, hi) = cols.next()?.split_once('-')?;
            let hi = u64::from_str_radix(hi, 16).ok()?;
            let mut at = u64::from_str_radix(lo, 16).ok()?;
            // Anonymous memory only; the kernel may have merged the instance with its neighbours
            if cols.next()? != "rw-p" || cols.nth(3).is_some() {
                continue;
            }
            while at + INST_MMAP_BYTES as u64 <= hi {
                let word = |off: i32| -> Option<u32> {
                    let mut b = [0u8; 4];
                    mem.read_exact_at(&mut b, at + off as u64).ok()?;
                    Some(u32::from_le_bytes(b))
                };
                if word(INST_RING_FD_OFF)? == ring_fd
                    && word(INST_SQ_MASK_OFF)? == 255
                    && word(INST_CQ_MASK_OFF)? == 511
                {
                    return Some((word(INST_SPIN_NEED_OFF)?, word(INST_SPIN_STREAK_OFF)?));
                }
                at += 4096;
            }
        }
        None
    }

    /// How often the server gave up the CPU to wait.
    fn sleeps(&self) -> Result<u64, String> {
        fs::read_to_string(format!("/proc/{}/status", self.child.id()))
            .map_err(|e| e.to_string())?
            .lines()
            .find_map(|l| {
                l.strip_prefix("voluntary_ctxt_switches:")?
                    .trim()
                    .parse()
                    .ok()
            })
            .ok_or_else(|| "no context switch counter".to_string())
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Byte count and rolling hash the server must report for everything sent so far.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Digest {
    count: u64,
    hash: u64,
}

impl Digest {
    fn push(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.hash = (self.hash * 131 + u64::from(b)) & 0xFFFF_FFFF;
        }
        self.count += bytes.len() as u64;
    }
}

struct Client {
    stream: TcpStream,
    sent: Digest,
    rng: u64,
}

impl Client {
    fn open(srv: &Server, seed: u64) -> Result<Self, String> {
        Ok(Self {
            stream: srv.connect()?,
            sent: Digest::default(),
            rng: seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1,
        })
    }

    fn next(&mut self) -> u64 {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 7;
        self.rng ^= self.rng << 17;
        self.rng
    }

    fn send(&mut self, bytes: &[u8]) -> Result<(), String> {
        self.stream
            .write_all(bytes)
            .map_err(|e| format!("send: {e}"))?;
        self.sent.push(bytes);
        Ok(())
    }

    /// Sends `len` pseudo-random bytes in one segment; `cmd` replaces the first one.
    fn send_random(&mut self, len: usize, cmd: Option<u8>) -> Result<(), String> {
        let mut buf: Vec<u8> = (0..len).map(|_| (self.next() >> 24) as u8).collect();
        if let (Some(c), Some(b)) = (cmd, buf.first_mut()) {
            *b = c;
        }
        self.send(&buf)
    }

    /// Half-closes and checks the digest computed by the server.
    fn finish(mut self) -> Result<(), String> {
        self.stream
            .shutdown(Shutdown::Write)
            .map_err(|e| format!("shutdown: {e}"))?;
        let (mut count, mut hash) = ([0u8; 8], [0u8; 8]);
        self.stream
            .read_exact(&mut count)
            .and_then(|()| self.stream.read_exact(&mut hash))
            .map_err(|e| format!("reply after {} bytes: {e}", self.sent.count))?;
        let got = Digest {
            count: u64::from_le_bytes(count),
            hash: u64::from_le_bytes(hash),
        };
        if got == self.sent {
            Ok(())
        } else {
            Err(format!("server saw {got:?}, client sent {:?}", self.sent))
        }
    }
}

/// Runs `case` once per tier and prefixes failures with the tier name.
fn for_each_tier(
    case: impl Fn(&ServerExe, &str, Option<&str>) -> Result<(), String>,
) -> Result<(), String> {
    let exe = ServerExe::build()?;
    for (label, tier) in TIERS {
        case(&exe, label, tier).map_err(|e| format!("[{label}] {e}"))?;
    }
    Ok(())
}

/// `n` requests in lock step with their echoes, pausing `gap` after each.
fn lock_step(s: &mut TcpStream, n: u64, gap: Duration) -> Result<(), String> {
    for i in 0..n {
        let msg = i.to_le_bytes();
        let mut back = [0u8; 8];
        s.write_all(&msg)
            .and_then(|()| s.read_exact(&mut back))
            .map_err(|e| format!("round {i}: {e}"))?;
        if back != msg {
            return Err(format!("round {i}: echoed {back:?}"));
        }
        if !gap.is_zero() {
            std::thread::sleep(gap);
        }
    }
    Ok(())
}

/// Whether this host runs the multishot tier: x86_64, Linux >= 6.1 and a ring that was not refused.
fn multishot_expected(srv: &Server, label: &str) -> bool {
    let recent = fs::read_to_string("/proc/sys/kernel/osrelease").is_ok_and(|r| {
        let mut it = r.split('.').map(|p| p.parse::<u32>().unwrap_or(0));
        (it.next().unwrap_or(0), it.next().unwrap_or(0)) >= (6, 1)
    });
    cfg!(target_arch = "x86_64")
        && matches!(label, "multishot" | "nospin")
        && recent
        && srv.ring_counter("SqTail").is_some()
}

/// Long streams cut into random segments and drained with every kind of read size: one byte at a
/// time, smaller than a segment, exactly one buffer, and larger than several chained buffers.
#[test]
fn test_v13_multishot_chained_buffers_and_partial_reads_keep_every_byte() -> Result<(), String> {
    for_each_tier(|exe, _, tier| {
        for (read_len, total) in [
            (1usize, 12_000u64),
            (3, 30_000),
            (1000, 400_000),
            (4096, 600_000),
            (5000, 600_000),
            (65_536, 1_500_000),
        ] {
            let srv = Server::spawn(&exe.0, tier, read_len, 0, false)?;
            let mut clients = Vec::new();
            for c in 0..3u64 {
                clients.push(Client::open(&srv, 7 + c)?);
            }
            for c in &mut clients {
                c.send_random(16, Some(CMD_PLAIN))?;
            }
            while clients.iter().any(|c| c.sent.count < total) {
                for c in &mut clients {
                    let len = 1 + (c.next() % 9000) as usize;
                    c.send_random(len, None)?;
                }
            }
            for c in clients {
                c.finish()
                    .map_err(|e| format!("read_len={read_len}: {e}"))?;
            }
        }
        Ok(())
    })
}

/// 9,000 pipelined 40-byte requests written at once, before the server reads anything.
#[test]
fn test_v13_multishot_pipelined_burst_of_9000_requests() -> Result<(), String> {
    for_each_tier(|exe, _, tier| {
        let mut srv = Server::spawn(&exe.0, tier, 4096, 1, false)?;
        let mut c = Client::open(&srv, 99)?;
        srv.await_barrier()?;
        let mut burst = Vec::with_capacity(9000 * 40);
        for i in 0..9000u32 {
            burst.extend_from_slice(format!("{:<39}\n", format!("GET /r/{i}")).as_bytes());
        }
        // The socket buffer may be smaller than the burst: release while writing the rest
        let (head, tail) = burst.split_at(120_000);
        c.send(head)?;
        srv.release()?;
        c.send(tail)?;
        c.finish()
    })
}

/// More unread data than receive buffers: many connections, then few connections with many segments.
/// Receives must resume by themselves once buffers come back.
#[test]
fn test_v13_multishot_enobufs_recovers_without_losing_connections() -> Result<(), String> {
    for_each_tier(|exe, label, tier| {
        for (conns, segments) in [(200usize, 3usize), (3, 220), (128, 5)] {
            let mut srv = Server::spawn(&exe.0, tier, 512, conns, false)?;
            let mut clients = Vec::new();
            for i in 0..conns {
                clients.push(Client::open(&srv, 1000 + i as u64)?);
            }
            srv.await_barrier()?;
            for seg in 0..segments {
                for c in &mut clients {
                    c.send_random(40, (seg == 0).then_some(CMD_PLAIN))?;
                }
                std::thread::sleep(Duration::from_micros(300));
            }
            std::thread::sleep(Duration::from_millis(40));
            let before = srv.ring_counter("SqTail");
            let ms = multishot_expected(&srv, label);
            srv.release()?;
            for (i, c) in clients.iter_mut().enumerate() {
                c.send_random(700, None)
                    .map_err(|e| format!("conn {i}: {e}"))?;
            }
            for (i, c) in clients.into_iter().enumerate() {
                c.finish()
                    .map_err(|e| format!("{conns}x{segments} conn {i}: {e}"))?;
            }
            if ms && conns > 128 {
                // Each starved connection needs at least a poll and a new multishot receive
                let resumed = srv.ring_counter("SqTail").unwrap_or(0) - before.unwrap_or(0);
                assert!(
                    resumed >= 2 * (conns as u64 - 128),
                    "[{label}] {conns} connections never ran out of buffers ({resumed} SQEs)"
                );
            }
        }
        Ok(())
    })
}

/// Opens and closes connections in every state that holds a receive buffer, then checks that all 128
/// buffers are still usable: 128 connections with one unread message each must fit without a single
/// `-ENOBUFS`, which would show up as extra submissions.
#[test]
fn test_v13_multishot_connection_churn_returns_every_buffer() -> Result<(), String> {
    const CHURN: usize = 3000;
    const POOL: usize = 128;
    for_each_tier(|exe, label, tier| {
        let mut srv = Server::spawn(&exe.0, tier, 64, CHURN + POOL, false)?;
        let mut open: Vec<Client> = Vec::new();
        for i in 0..CHURN {
            let mut c = Client::open(&srv, i as u64)?;
            match i % 6 {
                // Never sends anything
                0 => {}
                // Closed by the server with most of the data unread, some of it still arriving
                1 | 2 => {
                    c.send_random(200, Some(CMD_ABANDON))?;
                    let _ = c.send_random(9000, None);
                }
                // Reset by the client with unread data
                3 => {
                    c.send_random(5000, Some(CMD_PLAIN))?;
                    // Unread bytes in our receive queue turn close() into RST; an abrupt drop is enough
                }
                // Paused and resumed after every read
                4 => {
                    c.send_random(3000, Some(CMD_MOD))?;
                    c.finish().map_err(|e| format!("churn {i}: {e}"))?;
                    continue;
                }
                // Clean exchange, kept open for a while
                _ => c.send_random(1500, Some(CMD_PLAIN))?,
            }
            open.push(c);
            if open.len() == 48 {
                for (k, c) in open.drain(..).enumerate() {
                    if k % 2 == 0 && c.sent.count == 1500 {
                        c.finish().map_err(|e| format!("churn {i}: {e}"))?;
                    }
                }
            }
        }
        drop(open);

        let mut clients = Vec::new();
        for i in 0..POOL {
            clients.push(Client::open(&srv, 50_000 + i as u64)?);
        }
        srv.await_barrier()?;
        let ms = multishot_expected(&srv, label);
        for c in &mut clients {
            c.send_random(48, Some(CMD_PLAIN))?;
        }
        std::thread::sleep(Duration::from_millis(60));
        let before = srv.ring_counter("SqTail").unwrap_or(0);
        srv.release()?;
        std::thread::sleep(Duration::from_millis(60));
        let extra = srv.ring_counter("SqTail").unwrap_or(0) - before;
        for (i, c) in clients.into_iter().enumerate() {
            c.finish()
                .map_err(|e| format!("after churn, conn {i}: {e}"))?;
        }
        if ms {
            // One re-armed poll on the listener's epoll fd is allowed
            assert!(
                extra <= 1,
                "[{label}] receive buffers leaked: {extra} extra submissions"
            );
        }
        Ok(())
    })
}

/// Bytes the kernel already delivered survive `SysEpollCtl(DEL)`, and pausing with `MOD(0)` neither
/// drops nor reorders anything.
#[test]
fn test_v13_multishot_del_and_mod_keep_bytes_in_flight() -> Result<(), String> {
    for_each_tier(|exe, _, tier| {
        for read_len in [5usize, 4096] {
            let mut srv = Server::spawn(&exe.0, tier, read_len, 0, false)?;
            let mut c = Client::open(&srv, 3)?;
            c.send_random(5, Some(CMD_DEL))?;
            // First barrier: delivered before SysEpollCtl(DEL). Second barrier: waiting in the socket
            // when ADD queues a receive that the DEL right behind it has to submit and drain.
            for _ in 0..2 {
                srv.await_barrier()?;
                for len in [5usize, 900, 1, 4096] {
                    c.send_random(len, None)?;
                    std::thread::sleep(Duration::from_millis(3));
                }
                std::thread::sleep(Duration::from_millis(30));
                srv.release()?;
            }
            for _ in 0..200 {
                let len = 1 + (c.next() % 3000) as usize;
                c.send_random(len, None)?;
            }
            c.finish()
                .map_err(|e| format!("DEL read_len={read_len}: {e}"))?;

            let mut c = Client::open(&srv, 4)?;
            c.send_random(5, Some(CMD_MOD))?;
            for _ in 0..200 {
                let len = 1 + (c.next() % 3000) as usize;
                c.send_random(len, None)?;
            }
            c.finish()
                .map_err(|e| format!("MOD read_len={read_len}: {e}"))?;
        }
        Ok(())
    })
}

/// `RUL_IO_URING` picks each tier, and only the multishot tier serves keep-alive requests without
/// submitting a receive per request.
#[test]
fn test_v13_multishot_tier_selection_and_one_receive_per_connection() -> Result<(), String> {
    const ROUNDS: u64 = 400;
    for_each_tier(|exe, label, tier| {
        let srv = Server::spawn(&exe.0, tier, 4096, 0, true)?;
        let mut s = srv.connect()?;
        lock_step(&mut s, 20, Duration::ZERO)?;
        let before = srv.ring_counter("SqTail");
        lock_step(&mut s, ROUNDS, Duration::ZERO)?;
        let after = srv.ring_counter("SqTail");
        if label == "epoll" {
            assert_eq!(after, None, "epoll tier must not own a ring");
        } else if multishot_expected(&srv, label) {
            assert_eq!(after, before, "multishot must not submit per request");
        } else if let (Some(b), Some(a)) = (before, after) {
            if cfg!(target_arch = "x86_64") {
                // The receive for the next request may not be submitted yet
                assert!(
                    a - b + 1 >= ROUNDS,
                    "[{label}] expected one receive per request, saw {}",
                    a - b
                );
            }
        }
        if cfg!(target_arch = "x86_64") && label == "recv" {
            assert_ne!(
                srv.ring_counter("UserBufs"),
                Some(1),
                "recv tier uses no fixed buffers"
            );
        }
        Ok(())
    })
}

/// A peer that answers within microseconds is served without sleeping in between. Sparse traffic is
/// never polled for, polls that find nothing become rarer, and every other tier never polls.
#[test]
fn test_v13_multishot_polls_before_sleeping_only_for_fast_peers() -> Result<(), String> {
    const ECHOES: u64 = 400;
    // Lock-step echoes need two CPUs that are mostly free, so a busy host gets some attempts
    let sleeps_in = |srv: &Server, s: &mut TcpStream, wanted: fn(u64, (u32, u32)) -> bool| {
        for _ in 0..50 {
            let before = srv.sleeps()?;
            lock_step(s, ECHOES, Duration::ZERO)?;
            let state = srv.poll_state().ok_or("no poll state")?;
            if wanted(srv.sleeps()? - before, state) {
                return Ok::<bool, String>(true);
            }
        }
        Ok(false)
    };
    let poll_seen = Cell::new(false);
    for_each_tier(|exe, label, tier| {
        let srv = Server::spawn(&exe.0, tier, 4096, 0, true)?;
        let mut s = srv.connect()?;
        lock_step(&mut s, 1, Duration::ZERO)?;
        let Some((need, _)) = srv.poll_state() else {
            return Ok(());
        };
        if label != "multishot" || !multishot_expected(&srv, label) {
            let sleeps = sleeps_in(&srv, &mut s, |n, _| n * 2 > ECHOES)?;
            assert!(sleeps || !poll_seen.get(), "[{label}] must not poll");
            assert_eq!(srv.poll_state(), Some((0, 0)), "[{label}] must not poll");
            return Ok(());
        }
        assert_eq!(need, SPIN_NEED_MIN);
        // On a busy host, low voluntary context switches alone can happen when client packets
        // already sit in the CQ before the server enters io_uring_enter. Require poll_state to
        // confirm the server actually reached polling (streak >= need or already backed off).
        poll_seen.set(sleeps_in(&srv, &mut s, |n, (cur_need, streak)| {
            n * 2 < ECHOES && (streak >= cur_need || cur_need > SPIN_NEED_MIN)
        })?);
        if !poll_seen.get() {
            eprintln!("host too busy or too small for lock-step echoes, poll not checked");
            return Ok(());
        }

        // A burst that ends while actively polling (streak >= need) must miss on the wait after
        // its last echo, resetting the streak to 0 and raising `need`. Only bursts observed in
        // polling state count towards the miss budget, avoiding false failures when a busy host
        // delivers packets before the server blocks.
        let mut polled_bursts = 0u32;
        let mut need = need;
        for _ in 0..200 {
            let before = srv.sleeps()?;
            lock_step(&mut s, ECHOES, Duration::ZERO)?;
            let ended_polling = srv
                .poll_state()
                .is_some_and(|(cur_need, streak)| streak >= cur_need && cur_need >= SPIN_NEED_MIN);
            let low_sleeps = (srv.sleeps()? - before) * 2 < ECHOES;
            polled_bursts += u32::from(ended_polling && low_sleeps);
            let deadline = Instant::now() + Duration::from_millis(10);
            let mut missed = false;
            loop {
                std::thread::sleep(Duration::from_millis(1));
                let (now, streak) = srv.poll_state().ok_or("no poll state")?;
                need = now;
                if need > SPIN_NEED_MIN && streak == 0 {
                    missed = true;
                    break;
                }
                if !ended_polling || Instant::now() >= deadline {
                    break;
                }
            }
            if missed {
                break;
            }
            let (now, streak) = srv.poll_state().ok_or("no poll state")?;
            assert!(
                polled_bursts < 20,
                "no trace of a miss after {polled_bursts} polled bursts: {now}, {streak}"
            );
        }

        // Waits longer than a poll do not count towards the next one
        let mut quiet = false;
        for _ in 0..5 {
            let before = srv.poll_state().ok_or("no poll state")?.0;
            lock_step(&mut s, 60, Duration::from_millis(1))?;
            quiet = srv.poll_state() == Some((before, 0));
            if quiet {
                break;
            }
        }
        assert!(quiet, "sparse traffic");

        // Bursts just long enough to trigger a poll that then finds nothing
        for _ in 0..60 {
            lock_step(&mut s, u64::from(need) + 4, Duration::ZERO)?;
            std::thread::sleep(Duration::from_millis(1));
            need = srv.poll_state().ok_or("no poll state")?.0;
            assert!((SPIN_NEED_MIN..=SPIN_NEED_MAX).contains(&need));
            if need == SPIN_NEED_MAX {
                break;
            }
        }
        // Polls that pay off shorten the way to the next one again
        let high = need;
        for _ in 0..50 {
            lock_step(&mut s, u64::from(need) + 300, Duration::ZERO)?;
            need = srv.poll_state().ok_or("no poll state")?.0;
            if need < high {
                return Ok(());
            }
        }
        eprintln!("host too busy to recover from a back-off of {high}, stopped at {need}");
        Ok(())
    })
}

/// A poll in front of a blocking wait does not cut its timeout short, nor does it lose it.
#[test]
fn test_v13_multishot_wait_timeouts_hold_after_fast_requests() -> Result<(), String> {
    const WAIT_MS: u32 = 25;
    for_each_tier(|exe, _, tier| {
        let mut srv = Server::spawn_ticking(&exe.0, tier, 4096, 0, true, WAIT_MS)?;
        let mut s = srv.connect()?;
        let mut served = 0;
        for burst in [1u16, 7, 8, 9, 40, 200] {
            lock_step(&mut s, u64::from(burst) - 1, Duration::ZERO)?;
            let last = Instant::now();
            lock_step(&mut s, 1, Duration::ZERO)?;
            served += burst;
            srv.await_tick(served)?;
            let waited = last.elapsed();
            assert!(
                waited >= Duration::from_millis(u64::from(WAIT_MS)),
                "timed out after {waited:?}"
            );
            assert!(waited < Duration::from_secs(3), "took {waited:?}");
        }
        Ok(())
    })
}

/// Kernels that refuse one registration step land on the next tier: no provided buffer ring gives
/// fixed buffers, no registration at all gives plain receives, no ring gives `epoll`.
#[test]
fn test_v13_multishot_kernel_refusals_fall_back_one_tier_at_a_time() -> Result<(), String> {
    // argv: errno, syscall number, register opcode (-1 = any), executable, arguments...
    const SECCOMP_PY: &str = r#"
import ctypes, os, struct, sys
libc = ctypes.CDLL("libc.so.6", use_errno=True)
err, nr, op, exe = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
i = lambda code, jt, jf, k: struct.pack("<HBBI", code, jt, jf, k)
LD, JEQ, RET, ALLOW, ERRNO = 0x20, 0x15, 0x06, 0x7fff0000, 0x00050000
prog = [i(LD, 0, 0, 0)]                                  # syscall number
if op >= 0:
    prog += [i(JEQ, 0, 3, nr), i(LD, 0, 0, 24), i(JEQ, 0, 1, op)]   # low half of args[1]
else:
    prog += [i(JEQ, 0, 1, nr)]
prog += [i(RET, 0, 0, ERRNO | err), i(RET, 0, 0, ALLOW)]
buf = ctypes.create_string_buffer(b"".join(prog))
class Fprog(ctypes.Structure):
    _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.c_void_p)]
f = Fprog(len(prog), ctypes.addressof(buf))
assert libc.prctl(38, 1, 0, 0, 0) == 0
assert libc.prctl(22, 2, ctypes.byref(f), 0, 0) == 0
os.execv(exe, [exe] + sys.argv[5:])
"#;
    let exe = ServerExe::build()?;
    // (what is refused, syscall, register op, expected registered buffers, expect a ring)
    for (label, nr, op, bufs, ring) in [
        ("pbuf ring", "427", "22", Some(1u64), true),
        ("every registration", "427", "-1", Some(0), true),
        ("io_uring_setup", "425", "-1", None, false),
    ] {
        let mut cmd = Command::new("python3");
        cmd.args(["-c", SECCOMP_PY, "22", nr, op])
            .arg(&exe.0)
            .args(["4096", "0", "0"])
            .env_remove("RUL_IO_URING");
        let srv = Server::start(cmd).map_err(|e| format!("{label}: {e}"))?;
        for seed in 0..4 {
            let mut c = Client::open(&srv, seed)?;
            c.send_random(20, Some(CMD_PLAIN))?;
            for _ in 0..40 {
                let len = 1 + (c.next() % 6000) as usize;
                c.send_random(len, None)?;
            }
            c.finish().map_err(|e| format!("{label}: {e}"))?;
        }
        let host_has_ring = srv.ring_counter("SqTail").is_some();
        if !ring {
            assert!(!host_has_ring, "{label}: must run on epoll");
        } else if host_has_ring {
            assert_eq!(srv.ring_counter("UserBufs"), bufs, "{label}: wrong tier");
        }
    }
    Ok(())
}
