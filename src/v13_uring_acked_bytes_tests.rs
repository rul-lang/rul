//! Issue #150: bytes that `SysWrite` reported as written must reach the peer, even
//! when the peer only starts reading after the server process has exited.
//!
//! Each scenario compiles a small TCP server, saturates its connections, closes (or
//! abandons) them, waits for the process to exit and only then drains the sockets,
//! comparing the number of bytes received with the number acknowledged to the guest.

#![cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]

use std::fmt::Write as _;
use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use crate::aot::compile_rl_to_executable;
use crate::transpiler::assemble_rul;
use crate::verifier::verify_program;

/// `RUL_IO_URING` values under test; `None` leaves the variable unset.
const MODES: [Option<&str>; 5] = [
    None,
    Some("nospin"),
    Some("oneshot"),
    Some("recv"),
    Some("0"),
];
const DEADLINE: Duration = Duration::from_secs(20);
/// Upper bound on closing 32 saturated sockets whose peers are not reading.
const STUCK_CLOSE_LIMIT: Duration = Duration::from_secs(2);
/// Upper bound from `go` to receiving the report on `%ctl` for the slow-reader test.
const STUCK_REPORT_LIMIT: Duration = Duration::from_secs(5);
/// Upper bound on `SysWrite` calls of one fill loop; saturation happens far earlier.
const WRITE_CAP: u32 = 400_000;

static SEQ: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy)]
enum Fill {
    /// Stop a connection at the first `-EAGAIN`.
    FirstEagain,
    /// Keep writing after `EPOLLOUT`, until the wait times out or `n` writes were made.
    EpollOut(u32),
}

#[derive(Clone, Copy)]
enum Finish {
    CloseConns,
    CloseEpollFirst,
    Exit,
}

struct Guest {
    src: String,
}

impl Guest {
    /// Listener, epoll instance, a control connection `%ctl` and the payload buffer.
    fn new() -> Self {
        let mut src = String::from(
            r#"cap NET|STDIO|DIVERGE|CLOCK
proof 1 rule=region_decl target=0 lo=64 hi=64 witness=u8:plain
proof 2 rule=region_decl target=1 lo=8192 hi=8192 witness=u8:plain
proof 3 rule=region_decl target=2 lo=32 hi=32 witness=i64:plain
proof 4 rule=region_decl target=3 lo=16 hi=16 witness=u8:plain
proof 5 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 6 rule=func_sig target=1 lo=0 hi=0 witness=i64

Func 0
local %port = 0
local %srv = 1
local %ep = 2
local %ctl = 3
local %i = 4
local %arglen = 5
local %n = 6
local %acked = 7
local %w = 8
local %cnt = 9
local %v = 10
local %close_ns = 43
local %t0 = 44
local %t1 = 45
"#,
        );
        for k in 0..32 {
            let _ = writeln!(src, "local %c{k} = {}", 11 + k);
        }
        src.push_str(
            r#"
$z = ConstI64 i64x1 const_i64=0
$m1 = ConstI64 i64x1 const_i64=-1
$one = ConstI64 i64x1 const_i64=1
$two = ConstI64 i64x1 const_i64=2
$three = ConstI64 i64x1 const_i64=3
$four = ConstI64 i64x1 const_i64=4
$c16 = ConstI64 i64x1 const_i64=16
$c32 = ConstI64 i64x1 const_i64=32
$c200 = ConstI64 i64x1 const_i64=200
$c5000 = ConstI64 i64x1 const_i64=5000
$nb = ConstI64 i64x1 const_i64=2048

%arglen = SysArgv i64x1 a=$z b=0 c=$c32 d=$c16
%port = 0
%i = 0
Block
  Loop
    $lt = CmpLt %i %arglen
    $nlt = MaskNot $lt
    BrIf $nlt 1
    $pos = Add 32 %i
    $ch = RegionLoad u8x1 0 $pos
    $chi = Cast $ch
    $dig = Sub $chi 48
    $p10 = Mul %port 10
    %port = Add $p10 $dig
    %i = Add %i 1
    Br 0
  End
End

$u_af = Cast u8x1 2
$u_127 = Cast u8x1 127
$u_1 = Cast u8x1 1
RegionStore u8x1 0 0 $u_af
$phi = ShrU %port 8
$plo = BitAnd %port 255
$uhi = Cast u8x1 $phi
$ulo = Cast u8x1 $plo
RegionStore u8x1 0 2 $uhi
RegionStore u8x1 0 3 $ulo
RegionStore u8x1 0 4 $u_127
RegionStore u8x1 0 7 $u_1

$u_5a = Cast u8x1 90
%i = 0
Block
  Loop
    $ilt = CmpLt %i 4096
    $inlt = MaskNot $ilt
    BrIf $inlt 1
    RegionStore u8x1 1 %i $u_5a
    %i = Add %i 1
    Br 0
  End
End

%srv = SysSocket i64x1 a=$two b=$one c=$nb
$so = SysSetsockopt i64x1 a=%srv b=$one c=$one
$br = SysBind i64x1 a=%srv b=0 c=$z d=$c16
$c64 = ConstI64 i64x1 const_i64=64
%ep = SysEpollCreate i64x1 a=$z b=0
$lr = SysListen i64x1 a=%srv b=$c64
$ep_v = Add %ep 0
$srv_v = Add %srv 0
$ca_s = CallArg i64x1 a=$one b=$one
$cs = SysEpollCtl i64x1 a=$ep_v b=$one c=$srv_v
%acked = 0
%close_ns = 0
"#,
        );
        let mut guest = Self { src };
        guest.accept("%ctl", "ctl");
        guest.register("%ctl", "ctl");
        guest
    }

    fn accept(&mut self, local: &str, tag: &str) {
        let _ = writeln!(
            self.src,
            "Block\n  Loop\n    $aw_{tag} = CallArg i64x1 a=$four b=$c5000\n    \
             $an_{tag} = SysEpollWait i64x1 a=$ep_v b=2 c=$z\n    \
             {local} = SysAccept i64x1 a=%srv b=none c=none d=$nb\n    \
             $ok_{tag} = CmpLt $m1 {local}\n    BrIf $ok_{tag} 1\n    Br 0\n  End\nEnd"
        );
    }

    fn register(&mut self, local: &str, tag: &str) {
        let _ = writeln!(
            self.src,
            "$rv_{tag} = Add {local} 0\n$ra_{tag} = CallArg i64x1 a=$one b=$two\n\
             $rc_{tag} = SysEpollCtl i64x1 a=$ep_v b=$one c=$rv_{tag}"
        );
    }

    fn accept_conns(&mut self, range: std::ops::Range<u32>) {
        for k in range {
            let (local, tag) = (format!("%c{k}"), format!("c{k}"));
            self.accept(&local, &tag);
            self.register(&local, &tag);
        }
    }

    /// Waits for the one-byte go signal; unless `keep`, deregisters `%ctl` so that it
    /// does not count towards the number of buffered sockets.
    fn wait_go(&mut self, keep: bool) {
        self.src.push_str(
            "Block\n  Loop\n    $gw = CallArg i64x1 a=$four b=$c5000\n    \
             $gn = SysEpollWait i64x1 a=$ep_v b=2 c=$z\n    \
             %n = SysRead i64x1 a=%ctl b=3 c=$z d=$one\n    \
             $got = CmpLt $z %n\n    BrIf $got 1\n    Br 0\n  End\nEnd\n",
        );
        if !keep {
            self.src.push_str(
                "$dv = Add %ctl 0\n$da = CallArg i64x1 a=$z b=$z\n\
                 $dc = SysEpollCtl i64x1 a=$ep_v b=$two c=$dv\n",
            );
        }
    }

    fn fill(&mut self, k: u32, tag: &str, len: u32, fill: Fill) {
        let (limit, on_eagain) = match fill {
            Fill::FirstEagain => (WRITE_CAP, "      Br 2\n".to_string()),
            Fill::EpollOut(n) => (
                n,
                format!(
                    "      $ov_{tag} = Add %c{k} 0\n      \
                     $oa_{tag} = CallArg i64x1 a=$four b=$two\n      \
                     $oc_{tag} = SysEpollCtl i64x1 a=$ep_v b=$three c=$ov_{tag}\n      \
                     $ow_{tag} = CallArg i64x1 a=$four b=$c200\n      \
                     $on_{tag} = SysEpollWait i64x1 a=$ep_v b=2 c=$z\n      \
                     $ia_{tag} = CallArg i64x1 a=$one b=$two\n      \
                     $ic_{tag} = SysEpollCtl i64x1 a=$ep_v b=$three c=$ov_{tag}\n      \
                     $stuck_{tag} = CmpLt $on_{tag} 1\n      \
                     BrIf $stuck_{tag} 2\n      Br 1\n"
                ),
            ),
        };
        let _ = writeln!(
            self.src,
            "$len_{tag} = ConstI64 i64x1 const_i64={len}\n\
             $lim_{tag} = ConstI64 i64x1 const_i64={limit}\n%cnt = 0\n\
             Block\n  Loop\n    \
             $more_{tag} = CmpLt %cnt $lim_{tag}\n    \
             $stop_{tag} = MaskNot $more_{tag}\n    BrIf $stop_{tag} 1\n    \
             %cnt = Add %cnt 1\n    \
             %w = SysWrite i64x1 a=%c{k} b=1 c=$z d=$len_{tag}\n    \
             $eag_{tag} = CmpEq %w -11\n    If $eag_{tag}\n{on_eagain}    End\n    \
             $neg_{tag} = CmpLt %w 0\n    If $neg_{tag}\n      Return -12\n    End\n    \
             %acked = Add %acked %w\n    Br 0\n  End\nEnd"
        );
    }

    fn close(&mut self, local: &str, tag: &str) {
        let _ = writeln!(
            self.src,
            "$cl_{tag} = SysClose i64x1 a={local} b=0\n\
             $cle_{tag} = CmpLt $cl_{tag} 0\nIf $cle_{tag}\n  Return -20\nEnd"
        );
    }

    /// Sends the acknowledged byte count and the `SysClose` loop duration (two little-endian
    /// `u64`s, 16 bytes total) on `%ctl`.
    fn report(&mut self) {
        for b in 0..8 {
            let _ = writeln!(
                self.src,
                "$sh{b} = ShrU %acked {}\n$mk{b} = BitAnd $sh{b} 255\n\
                 $u{b} = Cast u8x1 $mk{b}\nRegionStore u8x1 3 {b} $u{b}",
                b * 8
            );
        }
        for b in 0..8 {
            let _ = writeln!(
                self.src,
                "$tsh{b} = ShrU %close_ns {}\n$tmk{b} = BitAnd $tsh{b} 255\n\
                 $tu{b} = Cast u8x1 $tmk{b}\nRegionStore u8x1 3 {} $tu{b}",
                b * 8,
                8 + b
            );
        }
        self.src
            .push_str("$rw = SysWrite i64x1 a=%ctl b=3 c=$z d=$c16\n");
    }

    fn finish(mut self, conns: u32, how: Finish) -> String {
        match how {
            Finish::CloseConns => {
                self.src
                    .push_str("%t0 = SysClockGettime i64x1 a=$one b=0\n");
                for k in 0..conns {
                    self.close(&format!("%c{k}"), &format!("f{k}"));
                }
                self.src
                    .push_str("%t1 = SysClockGettime i64x1 a=$one b=0\n%close_ns = Sub %t1 %t0\n");
                self.report();
            }
            Finish::CloseEpollFirst => {
                self.src
                    .push_str("%t0 = SysClockGettime i64x1 a=$one b=0\n");
                self.close("%ep", "ep");
                for k in 0..conns {
                    self.close(&format!("%c{k}"), &format!("f{k}"));
                }
                self.src
                    .push_str("%t1 = SysClockGettime i64x1 a=$one b=0\n%close_ns = Sub %t1 %t0\n");
                self.report();
            }
            Finish::Exit => {
                self.report();
                self.src.push_str("$ex = SysExit i64x1 a=$z b=0\n");
            }
        }
        self.src.push_str(
            "Return %acked\nEnd 0\n\n$entry = Func 1\n$ans = Call 0()\nEnd $ans\noutput $entry\n",
        );
        self.src
    }
}

fn simple_guest(conns: u32, len: u32, fill: Fill, how: Finish) -> String {
    let mut g = Guest::new();
    g.accept_conns(0..conns);
    g.wait_go(false);
    for k in 0..conns {
        g.fill(k, &format!("p{k}"), len, fill);
    }
    g.finish(conns, how)
}

struct Server {
    child: Child,
    ctl: TcpStream,
    conns: Vec<TcpStream>,
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn compile(tag: &str, src: &str) -> Result<PathBuf, String> {
    let prog = assemble_rul(src).map_err(|e| format!("{tag} assemble: {e}"))?;
    verify_program(&prog).map_err(|e| format!("{tag} verify: {e}"))?;
    let exe = std::env::temp_dir().join(format!(
        "rul_v13_acked_{tag}_{}_{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    compile_rl_to_executable(&prog, &exe).map_err(|e| format!("{tag} compile: {e}"))?;
    Ok(exe)
}

fn has_io_uring_fd(pid: u32) -> Result<bool, String> {
    let dir = fs::read_dir(format!("/proc/{pid}/fd")).map_err(|e| format!("proc fd: {e}"))?;
    Ok(dir.filter_map(Result::ok).any(|entry| {
        fs::read_link(entry.path())
            .is_ok_and(|target| target.to_string_lossy().contains("io_uring"))
    }))
}

fn start(exe: &Path, mode: Option<&str>, conns: usize) -> Result<Server, String> {
    let port = TcpListener::bind("127.0.0.1:0")
        .and_then(|l| l.local_addr())
        .map_err(|e| format!("port: {e}"))?
        .port();
    let mut cmd = Command::new(exe);
    cmd.arg(port.to_string()).stdout(Stdio::null());
    cmd.env_remove("RUL_IO_URING");
    if let Some(value) = mode {
        cmd.env("RUL_IO_URING", value);
    }
    let child =
        crate::test_exec_retry::spawn_retry_etxtbsy(&mut cmd).map_err(|e| format!("spawn: {e}"))?;

    let connect = || -> Result<TcpStream, String> {
        let started = Instant::now();
        loop {
            match TcpStream::connect(("127.0.0.1", port)) {
                Ok(stream) => {
                    stream
                        .set_read_timeout(Some(DEADLINE))
                        .map_err(|e| format!("timeout: {e}"))?;
                    return Ok(stream);
                }
                Err(e) if started.elapsed() > DEADLINE => return Err(format!("connect: {e}")),
                Err(_) => std::thread::sleep(Duration::from_millis(2)),
            }
        }
    };
    let ctl = connect()?;
    let streams = (0..conns).map(|_| connect()).collect::<Result<_, _>>()?;
    Ok(Server {
        child,
        ctl,
        conns: streams,
    })
}

/// Drives one server run and checks that every acknowledged byte is delivered.
/// When `close_bound` is set, also asserts that closing the connections and delivering the
/// report on `%ctl` complete within `close_bound` (and `STUCK_REPORT_LIMIT` end-to-end).
fn check_run(
    exe: &Path,
    mode: Option<&str>,
    conns: usize,
    close_bound: Option<Duration>,
) -> Result<(), String> {
    let mut server = start(exe, mode, conns)?;
    let uring = has_io_uring_fd(server.child.id())?;
    if uring == (mode == Some("0")) {
        return Err(format!("io_uring instance present = {uring}"));
    }
    let go_started = Instant::now();
    server.ctl.write_all(b"g").map_err(|e| format!("go: {e}"))?;
    let mut report = [0u8; 16];
    server
        .ctl
        .read_exact(&mut report)
        .map_err(|e| format!("report: {e}"))?;
    let report_elapsed = go_started.elapsed();
    let acked = u64::from_le_bytes(
        report[..8]
            .try_into()
            .map_err(|e| format!("short acked report: {e}"))?,
    );
    let close_ns = u64::from_le_bytes(
        report[8..16]
            .try_into()
            .map_err(|e| format!("short close_ns report: {e}"))?,
    );
    if let Some(limit) = close_bound {
        let close_elapsed = Duration::from_nanos(close_ns);
        if close_elapsed > limit {
            return Err(format!(
                "SysClose loop took {:?} (limit {:?})",
                close_elapsed, limit
            ));
        }
        if report_elapsed > STUCK_REPORT_LIMIT {
            return Err(format!(
                "go->report took {:?} (limit {:?})",
                report_elapsed, STUCK_REPORT_LIMIT
            ));
        }
    }

    let started = Instant::now();
    loop {
        match server.child.try_wait().map_err(|e| format!("wait: {e}"))? {
            Some(status) if status.success() => break,
            Some(status) => return Err(format!("server exited with {status}")),
            None if started.elapsed() > DEADLINE => return Err("server did not exit".into()),
            None => std::thread::sleep(Duration::from_millis(2)),
        }
    }

    let mut received = 0u64;
    let mut buf = vec![0u8; 65536];
    for stream in &mut server.conns {
        loop {
            let n = stream.read(&mut buf).map_err(|e| format!("drain: {e}"))?;
            if n == 0 {
                break;
            }
            if buf.iter().take(n).any(|&b| b != 0x5A) {
                return Err("corrupted payload".into());
            }
            received += n as u64;
        }
    }
    if acked == 0 || received != acked {
        return Err(format!(
            "acked {acked}, received {received}, lost {}",
            i128::from(acked) - i128::from(received)
        ));
    }
    Ok(())
}

/// Runs every `(label, source, connections)` case in every mode and reports all failures.
fn run_cases(
    cases: &[(String, String, usize)],
    close_bound: Option<Duration>,
) -> Result<(), String> {
    let mut failures = Vec::new();
    for (label, src, conns) in cases {
        let exe = compile(label, src)?;
        for mode in MODES {
            if let Err(e) = check_run(&exe, mode, *conns, close_bound) {
                failures.push(format!("{label} mode={}: {e}", mode.unwrap_or("default")));
            }
        }
        let _ = fs::remove_file(&exe);
    }
    if failures.is_empty() {
        Ok(())
    } else {
        Err(failures.join("\n"))
    }
}

/// (a) Stop at the first `-EAGAIN`, then `SysClose`.
#[test]
fn test_v13_uring_close_after_first_eagain_keeps_acked_bytes() -> Result<(), String> {
    let mut cases = Vec::new();
    for conns in [3u32, 4] {
        for len in [700u32, 2048, 4096] {
            let src = simple_guest(conns, len, Fill::FirstEagain, Finish::CloseConns);
            cases.push((format!("a_c{conns}_f{len}"), src, conns as usize));
        }
    }
    run_cases(&cases, None)
}

/// (b) `EPOLLOUT` loop until the send buffer stays full, then `SysClose`.
#[test]
fn test_v13_uring_close_after_epollout_loop_keeps_acked_bytes() -> Result<(), String> {
    let mut cases = Vec::new();
    for (len, n) in [(700u32, WRITE_CAP), (2048, 1921), (4096, WRITE_CAP)] {
        let src = simple_guest(4, len, Fill::EpollOut(n), Finish::CloseConns);
        cases.push((format!("b_f{len}_n{n}"), src, 4));
    }
    run_cases(&cases, None)
}

/// (c) The peer reads nothing: `SysClose` must not wait, and closing many stuck
/// connections in a row must not delay the report sent on another connection.
#[test]
fn test_v13_uring_close_of_stuck_connections_does_not_block() -> Result<(), String> {
    let mut cases = Vec::new();
    for conns in [3u32, 32] {
        let mut g = Guest::new();
        g.accept_conns(0..conns);
        g.wait_go(true);
        for k in 0..conns {
            g.fill(k, &format!("p{k}"), 4096, Fill::FirstEagain);
        }
        let src = g.finish(conns, Finish::CloseConns);
        cases.push((format!("c_c{conns}"), src, conns as usize));
    }
    run_cases(&cases, Some(STUCK_CLOSE_LIMIT))
}

/// (d) Send credit obtained with three connections must not survive the unbuffered
/// writes made while only two are open.
#[test]
fn test_v13_uring_direct_writes_invalidate_send_credit() -> Result<(), String> {
    let mut cases = Vec::new();
    for len in [700u32, 2048, 4096] {
        let mut g = Guest::new();
        g.accept_conns(0..3);
        g.wait_go(false);
        for k in 0..3 {
            g.fill(k, &format!("w{k}"), len, Fill::EpollOut(3));
        }
        g.close("%c2", "early");
        for k in 0..2 {
            g.fill(k, &format!("s{k}"), len, Fill::EpollOut(WRITE_CAP));
        }
        g.accept_conns(3..4);
        for k in 0..2 {
            g.fill(k, &format!("t{k}"), len, Fill::FirstEagain);
        }
        g.close("%c0", "f0");
        g.close("%c1", "f1");
        g.close("%c3", "f3");
        g.report();
        g.src.push_str(
            "Return %acked\nEnd 0\n\n$entry = Func 1\n$ans = Call 0()\nEnd $ans\noutput $entry\n",
        );
        cases.push((format!("d_f{len}"), g.src, 4));
    }
    run_cases(&cases, None)
}

/// Staged bytes also survive `SysClose(epfd)` with live sockets, and `SysExit`
/// without any `SysClose`.
#[test]
fn test_v13_uring_epoll_close_and_exit_keep_acked_bytes() -> Result<(), String> {
    let mut cases = Vec::new();
    for len in [700u32, 4096] {
        for (name, how) in [("epfd", Finish::CloseEpollFirst), ("exit", Finish::Exit)] {
            let src = simple_guest(3, len, Fill::FirstEagain, how);
            cases.push((format!("e_{name}_f{len}"), src, 3));
        }
    }
    run_cases(&cases, None)
}

/// Cap on the filler connections used to reach TCP memory pressure.
const FILLER_CAP: usize = 420;

/// Pages of memory held by all TCP sockets (`/proc/net/sockstat`, `TCP: ... mem`).
fn tcp_pages() -> Result<u64, String> {
    let stat = fs::read_to_string("/proc/net/sockstat").map_err(|e| format!("sockstat: {e}"))?;
    stat.lines()
        .find_map(|line| line.strip_prefix("TCP:"))
        .and_then(|rest| rest.split_whitespace().skip_while(|w| *w != "mem").nth(1))
        .and_then(|v| v.parse().ok())
        .ok_or_else(|| "sockstat: no TCP mem".to_string())
}

/// The kernel's TCP memory pressure threshold in pages (`tcp_mem[1]`).
fn tcp_pressure_threshold() -> Result<u64, String> {
    let mem = fs::read_to_string("/proc/sys/net/ipv4/tcp_mem").map_err(|e| format!("{e}"))?;
    mem.split_whitespace()
        .nth(1)
        .and_then(|v| v.parse().ok())
        .ok_or_else(|| "tcp_mem: unreadable".to_string())
}

/// Connections whose buffers are full and never read; dropping them ends the pressure.
fn build_tcp_pressure() -> Result<Vec<(TcpStream, TcpStream)>, String> {
    let listener = TcpListener::bind("127.0.0.1:0").map_err(|e| format!("bind: {e}"))?;
    let addr = listener.local_addr().map_err(|e| format!("addr: {e}"))?;
    let threshold = tcp_pressure_threshold()?;
    let target = threshold + threshold / 16;
    let chunk = vec![0u8; 65536];
    let mut pairs = Vec::new();
    while tcp_pages()? < target {
        if pairs.len() == FILLER_CAP {
            let used = tcp_pages()?;
            if used >= threshold {
                break;
            }
            return Err(format!(
                "no TCP memory pressure: {used} of {threshold} threshold pages (target {target})"
            ));
        }
        let mut tx = TcpStream::connect(addr).map_err(|e| format!("filler connect: {e}"))?;
        let (rx, _) = listener
            .accept()
            .map_err(|e| format!("filler accept: {e}"))?;
        tx.set_nonblocking(true).map_err(|e| format!("{e}"))?;
        while tx.write(&chunk).is_ok_and(|n| n > 0) {}
        pairs.push((tx, rx));
    }
    Ok(pairs)
}

/// Issue #150 under global TCP memory pressure, where the kernel refuses sends that the
/// socket's own send buffer has room for. Puts the whole machine under pressure, so it
/// is ignored by default; run it alone with `--ignored --test-threads=1`.
#[test]
#[ignore = "drives the whole machine into TCP memory pressure"]
fn test_v13_uring_tcp_memory_pressure_keeps_acked_bytes() -> Result<(), String> {
    let mut cases = Vec::new();
    for len in [700u32, 4096] {
        for (name, how) in [
            ("close", Finish::CloseConns),
            ("epfd", Finish::CloseEpollFirst),
            ("exit", Finish::Exit),
        ] {
            let src = simple_guest(32, len, Fill::FirstEagain, how);
            cases.push((format!("p_{name}_f{len}"), src, 32));
        }
    }
    let pressure = build_tcp_pressure()?;
    let result = run_cases(&cases, None);
    drop(pressure);
    result
}
