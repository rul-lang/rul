//! Milestone 3b (`v0.7`): Capability-gated (`CAP_NET = 0x40`) IPv4/IPv6 TCP & UDP socket
//! opcodes (`SysSocket = 0x79`..`SysRecvFrom = 0x81`) and portable `epoll` multiplexing
//! (`SysEpollCreate = 0x82`..`SysEpollWait = 0x84`) across verifier, `.rul` roundtrip,
//! module linker Stage 8 relocation, `Tier 0`, and standalone `ELF64` AOT.

#[cfg(unix)]
use std::ffi::OsStr;
use std::net::TcpListener;
#[cfg(unix)]
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::aot::{
    compile_rl_to_executable, compile_to_elf64_bytes, run_compiled_executable_with_io_timeout,
};
use crate::bytecode::{
    ElemType, NodeFrame, Opcode, ProofEntry, RegionRole, RulProgram, ScheduleHint, TokenOp,
    TypeLane, CAP_CLOCK, CAP_DIVERGE, CAP_FS_READ, CAP_FS_WRITE, CAP_NET, CAP_NET_RING, CAP_NONE,
    CAP_STDIO, RL_FRAME_SIZE, RL_HEADER_SIZE,
};
use crate::engine::{execute_tier0_with_io, ExecError, RuntimeValue, Tier0IoEnv};
use crate::linker::{link_modules, LinkOptions};
use crate::transpiler::{assemble_rul, disassemble_rl, program_to_rul};
use crate::verifier::{verify_module, verify_program, VerifyErrorKind};

static NET_TEST_SEQ: AtomicU64 = AtomicU64::new(0);

fn test_exe_path(tag: &str) -> PathBuf {
    let seq = NET_TEST_SEQ.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "rul_v07_net_exe_{tag}_{}_{seq}",
        std::process::id()
    ))
}

fn unique_test_dir(tag: &str) -> PathBuf {
    let seq = NET_TEST_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "rul_v07_net_dir_{tag}_{}_{seq}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::create_dir_all(&dir);
    dir
}

pub(crate) fn ipv6_loopback_available() -> bool {
    TcpListener::bind("[::1]:0").is_ok()
}

fn scalar_i64_of(rv: &RuntimeValue) -> Result<i64, String> {
    let Some(ts) = rv.as_typed_scalar() else {
        return Err(format!("expected typed scalar, got {rv:?}"));
    };
    Ok(i64::from_ne_bytes(ts.bits.to_ne_bytes()))
}

type IoDiffOutcome = (i32, Vec<u8>, Vec<u8>, Option<i64>);

/// Upper bound for one compiled test program (they finish in well under a second).
const AOT_RUN_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(90);

pub(crate) fn assert_tier0_eq_aot_io(
    program: &RulProgram,
    tag: &str,
    args: &[Vec<u8>],
    stdin: &[u8],
    cwd_t0: Option<&Path>,
    cwd_aot: Option<&Path>,
) -> Result<IoDiffOutcome, String> {
    let t0 = execute_tier0_with_io(
        program,
        &[],
        &Tier0IoEnv {
            args,
            stdin,
            cwd: cwd_t0,
        },
    )
    .map_err(|e| format!("{tag}: Tier 0 failed: {e}"))?;

    let exe_path = test_exe_path(tag);
    compile_rl_to_executable(program, &exe_path)
        .map_err(|e| format!("{tag}: AOT compile failed: {e}"))?;
    // A blocked syscall (a socket event that never arrives) must fail the test, not hang the run.
    let aot_res = run_compiled_executable_with_io_timeout(
        &exe_path,
        args,
        stdin,
        cwd_aot,
        Some(AOT_RUN_TIMEOUT),
    );
    let _ = std::fs::remove_file(&exe_path);
    let aot = aot_res.map_err(|e| format!("{tag}: AOT exec failed: {e}"))?;

    if t0.exit_code != aot.exit_code {
        return Err(format!(
            "{tag}: exit_code mismatch: Tier0={} vs AOT={}",
            t0.exit_code, aot.exit_code
        ));
    }
    if t0.stderr != aot.stderr {
        return Err(format!(
            "{tag}: stderr mismatch: Tier0={:?} vs AOT={:?}",
            t0.stderr, aot.stderr
        ));
    }

    if let Some(rep) = t0.report {
        let t0_val = scalar_i64_of(&rep.output)?;
        if aot.stdout.len() < 8 {
            return Err(format!(
                "{tag}: expected >= 8 stdout bytes for normal scalar return, got {}",
                aot.stdout.len()
            ));
        }
        let split_at = aot.stdout.len() - 8;
        let (aot_stream, aot_trailer) = aot.stdout.split_at(split_at);
        if t0.stdout.as_slice() != aot_stream {
            return Err(format!(
                "{tag}: stream stdout mismatch: Tier0={:?} vs AOT={:?}",
                t0.stdout, aot_stream
            ));
        }
        let trailer_bytes: [u8; 8] = aot_trailer
            .try_into()
            .map_err(|_e| format!("{tag}: failed to read 8-byte trailer"))?;
        let aot_val = i64::from_le_bytes(trailer_bytes);
        if t0_val != aot_val {
            return Err(format!(
                "{tag}: scalar return mismatch: Tier0={t0_val} vs AOT={aot_val}"
            ));
        }
        Ok((aot.exit_code, t0.stdout, t0.stderr, Some(t0_val)))
    } else {
        if t0.stdout != aot.stdout {
            return Err(format!(
                "{tag}: SysExit stdout mismatch: Tier0={:?} vs AOT={:?}",
                t0.stdout, aot.stdout
            ));
        }
        Ok((aot.exit_code, aot.stdout, aot.stderr, None))
    }
}

fn assert_tier0_and_aot_trap_oob(program: &RulProgram, tag: &str) -> Result<(), String> {
    let t0 = execute_tier0_with_io(
        program,
        &[],
        &Tier0IoEnv {
            args: &[],
            stdin: &[],
            cwd: None,
        },
    );
    if !matches!(t0, Err(ExecError::RegionBoundsOutOfRange { .. })) {
        return Err(format!(
            "{tag}: expected Tier 0 RegionBoundsOutOfRange, got {t0:?}"
        ));
    }

    let exe_path = test_exe_path(tag);
    compile_rl_to_executable(program, &exe_path)
        .map_err(|e| format!("{tag}: AOT compile failed: {e}"))?;
    let mut attempt = 0u32;
    let out_res = loop {
        match std::process::Command::new(&exe_path).output() {
            Ok(out) => break Ok(out),
            Err(e) if e.raw_os_error() == Some(26) && attempt < 64 => {
                attempt += 1;
                std::thread::sleep(std::time::Duration::from_micros(250));
            }
            Err(e) => break Err(format!("{tag}: spawn failed: {e}")),
        }
    };
    let _ = std::fs::remove_file(&exe_path);
    let out = out_res?;
    if out.status.code() != Some(71) {
        return Err(format!(
            "{tag}: expected AOT exit 71 on region OOB, got {:?}",
            out.status.code()
        ));
    }
    if !out.stdout.is_empty() {
        return Err(format!(
            "{tag}: expected zero stdout on fail-closed exit 71, got {:?}",
            out.stdout
        ));
    }
    Ok(())
}

/// Helper snippet that writes a 16-byte `sockaddr_in` for `127.0.0.1:0` at `region_slot[off..off+16]`.
/// Assumes `$b0..$b16` / `$off` or uses named prefix.
fn rul_write_ipv4_loopback_zero(prefix: &str, slot: u16, base_off: i64) -> String {
    format!(
        "\
node ${prefix}_f0 = ConstI64 i64x1 const_i64=2
node ${prefix}_u2 = Cast u8x1 a=${prefix}_f0
node ${prefix}_i0 = ConstI64 i64x1 const_i64={base_off}
node ${prefix}_s0 = RegionStore u8x1 a={slot} b=${prefix}_i0 c=${prefix}_u2
node ${prefix}_127 = ConstI64 i64x1 const_i64=127
node ${prefix}_u127 = Cast u8x1 a=${prefix}_127
node ${prefix}_i4 = ConstI64 i64x1 const_i64={o4}
node ${prefix}_s4 = RegionStore u8x1 a={slot} b=${prefix}_i4 c=${prefix}_u127
node ${prefix}_1 = ConstI64 i64x1 const_i64=1
node ${prefix}_u1 = Cast u8x1 a=${prefix}_1
node ${prefix}_i7 = ConstI64 i64x1 const_i64={o7}
node ${prefix}_s7 = RegionStore u8x1 a={slot} b=${prefix}_i7 c=${prefix}_u1
",
        o4 = base_off + 4,
        o7 = base_off + 7,
    )
}

/// Helper snippet that writes a 28-byte `sockaddr_in6` for `[::1]:0` at `region_slot[off..off+28]`.
fn rul_write_ipv6_loopback_zero(prefix: &str, slot: u16, base_off: i64) -> String {
    format!(
        "\
node ${prefix}_f0 = ConstI64 i64x1 const_i64=10
node ${prefix}_u10 = Cast u8x1 a=${prefix}_f0
node ${prefix}_i0 = ConstI64 i64x1 const_i64={base_off}
node ${prefix}_s0 = RegionStore u8x1 a={slot} b=${prefix}_i0 c=${prefix}_u10
node ${prefix}_1 = ConstI64 i64x1 const_i64=1
node ${prefix}_u1 = Cast u8x1 a=${prefix}_1
node ${prefix}_i23 = ConstI64 i64x1 const_i64={o23}
node ${prefix}_s23 = RegionStore u8x1 a={slot} b=${prefix}_i23 c=${prefix}_u1
",
        o23 = base_off + 23,
    )
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "comprehensive AC-1 verification of all 12 net/epoll opcodes, capabilities, typestate, CallArg, .rul roundtrip, and linker Stage 8 relocation"
)]
fn test_v07_net_epoll_verifier_linker_and_rul_roundtrip() -> Result<(), String> {
    assert_eq!(RL_HEADER_SIZE, 64);
    assert_eq!(RL_FRAME_SIZE, 16);
    assert_eq!(CAP_NET, 0x40);
    assert_ne!(CAP_NET, CAP_NET_RING);

    // 1. Lossless `.rul` <-> `.rl` <-> `.rul` roundtrip covering all 12 opcodes (0x79..=0x84)
    // including both addr_slot and `none` forms of SysAccept, SysSendTo, and SysRecvFrom.
    let roundtrip_rul = "\
cap NET
proof 1 rule=region_decl target=0 lo=128 hi=128 witness=u8:plain
proof 2 rule=region_decl target=1 lo=64 hi=64 witness=u8:plain
proof 3 rule=region_decl target=2 lo=32 hi=32 witness=i64:plain
node $af = ConstI64 i64x1 const_i64=2
node $ty = ConstI64 i64x1 const_i64=1
node $z = ConstI64 i64x1 const_i64=0
node $one = ConstI64 i64x1 const_i64=1
node $sixteen = ConstI64 i64x1 const_i64=16
node $twentyeight = ConstI64 i64x1 const_i64=28
node $backlog = ConstI64 i64x1 const_i64=8
node $tok = ConstI64 i64x1 const_i64=777
node $fd = SysSocket i64x1 a=$af b=$ty c=$z
node $so = SysSetsockopt i64x1 a=$fd b=$one c=$one
node $bn = SysBind i64x1 a=$fd b=0 c=$z d=$sixteen
node $ls = SysListen i64x1 a=$fd b=$backlog
node $gs = SysGetsockname i64x1 a=$fd b=0 c=$z d=$twentyeight
node $cn = SysConnect i64x1 a=$fd b=0 c=$z d=$sixteen
node $ac1 = SysAccept i64x1 a=$fd b=0 c=$z d=$z
node $ac2 = SysAccept i64x1 a=$fd b=none c=none d=$z
node $ca_s1 = CallArg i64x1 a=0 b=$z c=$sixteen
node $st1 = SysSendTo i64x1 a=$fd b=1 c=$z d=$sixteen
node $ca_s2 = CallArg i64x1 a=none b=none c=none
node $st2 = SysSendTo i64x1 a=$fd b=1 c=$z d=$sixteen
node $ca_r1 = CallArg i64x1 a=0 b=$z c=$twentyeight
node $rf1 = SysRecvFrom i64x1 a=$fd b=1 c=$z d=$sixteen
node $ca_r2 = CallArg i64x1 a=none b=none c=none
node $rf2 = SysRecvFrom i64x1 a=$fd b=1 c=$z d=$sixteen
node $ep = SysEpollCreate i64x1 a=$z b=0
node $ca_ctl = CallArg i64x1 a=$one b=$tok
node $ctl = SysEpollCtl i64x1 a=$ep b=$one c=$fd
node $ca_wait = CallArg i64x1 a=$backlog b=$z
node $wt = SysEpollWait i64x1 a=$ep b=2 c=$z
node $sum1 = Add i64x1 a=$so b=$bn
node $sum2 = Add i64x1 a=$ls b=$gs
node $sum3 = Add i64x1 a=$cn b=$ac1
node $sum4 = Add i64x1 a=$ac2 b=$st1
node $sum5 = Add i64x1 a=$st2 b=$rf1
node $sum6 = Add i64x1 a=$rf2 b=$ctl
node $sum7 = Add i64x1 a=$wt b=$sum1
node $t1 = Add i64x1 a=$sum2 b=$sum3
node $t2 = Add i64x1 a=$sum4 b=$sum5
node $t3 = Add i64x1 a=$sum6 b=$sum7
node $t4 = Add i64x1 a=$t1 b=$t2
node $out = Add i64x1 a=$t3 b=$t4
output $out
";
    let p1 = assemble_rul(roundtrip_rul).map_err(|e| format!("assemble roundtrip: {e}"))?;
    assert_eq!(p1.capability_mask, CAP_NET);
    assert!(p1.needs_vfd_table());
    let summary1 = verify_program(&p1).map_err(|e| format!("verify roundtrip: {e}"))?;
    assert!(!summary1.zero_runtime_bounds_checks);
    let bytes = p1.to_rl_bytes();
    let p2 = RulProgram::from_rl_bytes(&bytes).map_err(|e| format!("decode roundtrip: {e}"))?;
    assert_eq!(p1, p2);
    let rul_out = program_to_rul(&p2);
    let p3 = assemble_rul(&rul_out).map_err(|e| format!("re-assemble roundtrip: {e}"))?;
    assert_eq!(p1, p3);
    let disasm = disassemble_rl(&p1);
    for expected in [
        "SysSocket",
        "SysSetsockopt",
        "SysBind",
        "SysListen",
        "SysAccept",
        "SysConnect",
        "SysGetsockname",
        "SysSendTo",
        "SysRecvFrom",
        "SysEpollCreate",
        "SysEpollCtl",
        "SysEpollWait",
    ] {
        assert!(
            disasm.contains(expected),
            "disassembly missing {expected}:\n{disasm}"
        );
    }

    // 2. Static capability enforcement: every opcode 0x79..=0x84 requires CAP_NET (0x40),
    // and rejects CAP_NONE as well as CAP_STDIO|FS_READ|FS_WRITE|CLOCK|NET_RING.
    let wrong_caps = CAP_STDIO | CAP_FS_READ | CAP_FS_WRITE | CAP_CLOCK | CAP_NET_RING;
    let cap_snippets: [(&str, &str); 12] = [
        (
            "SysSocket",
            "node $z = ConstI64 i64x1 const_i64=0\nnode $r = SysSocket i64x1 a=$z b=$z c=$z\noutput $r\n",
        ),
        (
            "SysSetsockopt",
            "node $z = ConstI64 i64x1 const_i64=0\nnode $r = SysSetsockopt i64x1 a=$z b=$z c=$z\noutput $r\n",
        ),
        (
            "SysBind",
            "proof 1 rule=region_decl target=0 lo=32 hi=32 witness=u8:plain\nnode $z = ConstI64 i64x1 const_i64=0\nnode $r = SysBind i64x1 a=$z b=0 c=$z d=$z\noutput $r\n",
        ),
        (
            "SysListen",
            "node $z = ConstI64 i64x1 const_i64=0\nnode $r = SysListen i64x1 a=$z b=$z\noutput $r\n",
        ),
        (
            "SysAccept",
            "node $z = ConstI64 i64x1 const_i64=0\nnode $r = SysAccept i64x1 a=$z b=none c=none d=$z\noutput $r\n",
        ),
        (
            "SysConnect",
            "proof 1 rule=region_decl target=0 lo=32 hi=32 witness=u8:plain\nnode $z = ConstI64 i64x1 const_i64=0\nnode $r = SysConnect i64x1 a=$z b=0 c=$z d=$z\noutput $r\n",
        ),
        (
            "SysGetsockname",
            "proof 1 rule=region_decl target=0 lo=32 hi=32 witness=u8:plain\nnode $z = ConstI64 i64x1 const_i64=0\nnode $r = SysGetsockname i64x1 a=$z b=0 c=$z d=$z\noutput $r\n",
        ),
        (
            "SysSendTo",
            "proof 1 rule=region_decl target=0 lo=32 hi=32 witness=u8:plain\nnode $z = ConstI64 i64x1 const_i64=0\nnode $ca = CallArg i64x1 a=none b=none c=none\nnode $r = SysSendTo i64x1 a=$z b=0 c=$z d=$z\noutput $r\n",
        ),
        (
            "SysRecvFrom",
            "proof 1 rule=region_decl target=0 lo=32 hi=32 witness=u8:plain\nnode $z = ConstI64 i64x1 const_i64=0\nnode $ca = CallArg i64x1 a=none b=none c=none\nnode $r = SysRecvFrom i64x1 a=$z b=0 c=$z d=$z\noutput $r\n",
        ),
        (
            "SysEpollCreate",
            "node $z = ConstI64 i64x1 const_i64=0\nnode $r = SysEpollCreate i64x1 a=$z b=0\noutput $r\n",
        ),
        (
            "SysEpollCtl",
            "node $z = ConstI64 i64x1 const_i64=0\nnode $ca = CallArg i64x1 a=$z b=$z\nnode $r = SysEpollCtl i64x1 a=$z b=$z c=$z\noutput $r\n",
        ),
        (
            "SysEpollWait",
            "proof 1 rule=region_decl target=0 lo=16 hi=16 witness=i64:plain\nnode $z = ConstI64 i64x1 const_i64=0\nnode $ca = CallArg i64x1 a=$z b=$z\nnode $r = SysEpollWait i64x1 a=$z b=0 c=$z\noutput $r\n",
        ),
    ];
    for (name, body) in cap_snippets {
        for bad_cap in [CAP_NONE, wrong_caps] {
            let src = format!("cap 0x{bad_cap:x}\n{body}");
            let prog = assemble_rul(&src).map_err(|e| format!("assemble {name}: {e}"))?;
            let err = verify_program(&prog)
                .err()
                .ok_or_else(|| format!("{name} unexpectedly verified under cap=0x{bad_cap:x}"))?;
            assert_eq!(
                err.kind,
                VerifyErrorKind::MissingCapability {
                    required: CAP_NET,
                    actual: bad_cap,
                },
                "{name} wrong cap error under 0x{bad_cap:x}"
            );
        }
        let ok_src = format!("cap NET\n{body}");
        let ok_prog = assemble_rul(&ok_src).map_err(|e| format!("assemble ok {name}: {e}"))?;
        verify_program(&ok_prog).map_err(|e| format!("{name} failed with CAP_NET: {e}"))?;
    }

    // 3. Typestate, element type, and footprint checks:
    // 3a. Read-only ops (SysBind, SysConnect, SysSendTo buf & addr) accept Leased U8 (`pre=leased`),
    // and reject Moved (`UseOfMovedRegion`) and non-U8 (`ElementTypeMismatch`).
    let leased_read_ok = "\
cap NET
proof 1 rule=region_decl target=0 lo=32 hi=32 witness=u8:plain
proof 2 rule=region_decl target=1 lo=32 hi=32 witness=u8:plain
node $z = ConstI64 i64x1 const_i64=0
node $l0 = RegionLease u8x1 a=0 b=0
node $l1 = RegionLease u8x1 a=1 b=0
node $b = SysBind i64x1 a=$z b=0 c=$z d=$z
node $c = SysConnect i64x1 a=$z b=0 c=$z d=$z
node $ca = CallArg i64x1 a=0 b=$z c=$z
node $s = SysSendTo i64x1 a=$z b=1 c=$z d=$z
node $e0 = RegionEndLease u8x1 a=0 b=0
node $e1 = RegionEndLease u8x1 a=1 b=0
node $t = Add i64x1 a=$b b=$c
node $out = Add i64x1 a=$t b=$s
output $out
";
    verify_program(&assemble_rul(leased_read_ok).map_err(|e| e.to_string())?)
        .map_err(|e| format!("leased read-only net ops should verify: {e}"))?;

    // 3b. Mutating ops (SysGetsockname, SysAccept with addr, SysRecvFrom buf & addr, SysEpollWait)
    // MUST reject Leased with MutationUnderLiveLease and Moved with UseOfMovedRegion.
    let mutate_leased_cases: [(&str, &str); 5] = [
        (
            "SysGetsockname_leased",
            "cap NET\nproof 1 rule=region_decl target=0 lo=32 hi=32 witness=u8:plain\nnode $z = ConstI64 i64x1 const_i64=0\nnode $l = RegionLease u8x1 a=0 b=0\nnode $r = SysGetsockname i64x1 a=$z b=0 c=$z d=$z\noutput $r\n",
        ),
        (
            "SysAccept_leased",
            "cap NET\nproof 1 rule=region_decl target=0 lo=32 hi=32 witness=u8:plain\nnode $z = ConstI64 i64x1 const_i64=0\nnode $l = RegionLease u8x1 a=0 b=0\nnode $r = SysAccept i64x1 a=$z b=0 c=$z d=$z\noutput $r\n",
        ),
        (
            "SysRecvFrom_buf_leased",
            "cap NET\nproof 1 rule=region_decl target=0 lo=32 hi=32 witness=u8:plain\nnode $z = ConstI64 i64x1 const_i64=0\nnode $l = RegionLease u8x1 a=0 b=0\nnode $ca = CallArg i64x1 a=none b=none c=none\nnode $r = SysRecvFrom i64x1 a=$z b=0 c=$z d=$z\noutput $r\n",
        ),
        (
            "SysRecvFrom_addr_leased",
            "cap NET\nproof 1 rule=region_decl target=0 lo=32 hi=32 witness=u8:plain\nproof 2 rule=region_decl target=1 lo=32 hi=32 witness=u8:plain\nnode $z = ConstI64 i64x1 const_i64=0\nnode $l = RegionLease u8x1 a=1 b=0\nnode $ca = CallArg i64x1 a=1 b=$z c=$z\nnode $r = SysRecvFrom i64x1 a=$z b=0 c=$z d=$z\noutput $r\n",
        ),
        (
            "SysEpollWait_leased",
            "cap NET\nproof 1 rule=region_decl target=0 lo=16 hi=16 witness=i64:plain\nnode $z = ConstI64 i64x1 const_i64=0\nnode $l = RegionLease i64x1 a=0 b=0\nnode $ca = CallArg i64x1 a=$z b=$z\nnode $r = SysEpollWait i64x1 a=$z b=0 c=$z\noutput $r\n",
        ),
    ];
    for (tag, src) in mutate_leased_cases {
        let prog = assemble_rul(src).map_err(|e| format!("{tag}: {e}"))?;
        let err = verify_program(&prog)
            .err()
            .ok_or_else(|| format!("{tag} should reject leased region"))?;
        assert!(
            matches!(err.kind, VerifyErrorKind::MutationUnderLiveLease { .. }),
            "{tag}: expected MutationUnderLiveLease, got {:?}",
            err.kind
        );
    }

    let moved_cases: [(&str, &str); 4] = [
        (
            "SysBind_moved",
            "cap NET\nproof 1 rule=region_decl target=0 lo=0 hi=32 witness=u8:plain\nnode $z = ConstI64 i64x1 const_i64=0\nnode $d = RegionDrop u8x1 a=0 b=0\nnode $r = SysBind i64x1 a=$z b=0 c=$z d=$z\noutput $r\n",
        ),
        (
            "SysGetsockname_moved",
            "cap NET\nproof 1 rule=region_decl target=0 lo=0 hi=32 witness=u8:plain\nnode $z = ConstI64 i64x1 const_i64=0\nnode $d = RegionDrop u8x1 a=0 b=0\nnode $r = SysGetsockname i64x1 a=$z b=0 c=$z d=$z\noutput $r\n",
        ),
        (
            "SysRecvFrom_moved",
            "cap NET\nproof 1 rule=region_decl target=0 lo=0 hi=32 witness=u8:plain\nnode $z = ConstI64 i64x1 const_i64=0\nnode $d = RegionDrop u8x1 a=0 b=0\nnode $ca = CallArg i64x1 a=none b=none c=none\nnode $r = SysRecvFrom i64x1 a=$z b=0 c=$z d=$z\noutput $r\n",
        ),
        (
            "SysEpollWait_moved",
            "cap NET\nproof 1 rule=region_decl target=0 lo=0 hi=16 witness=i64:plain\nnode $z = ConstI64 i64x1 const_i64=0\nnode $d = RegionDrop i64x1 a=0 b=0\nnode $ca = CallArg i64x1 a=$z b=$z\nnode $r = SysEpollWait i64x1 a=$z b=0 c=$z\noutput $r\n",
        ),
    ];
    for (tag, src) in moved_cases {
        let prog = assemble_rul(src).map_err(|e| format!("{tag}: {e}"))?;
        let err = verify_program(&prog)
            .err()
            .ok_or_else(|| format!("{tag} should reject moved region"))?;
        assert!(
            matches!(err.kind, VerifyErrorKind::UseOfMovedRegion { .. }),
            "{tag}: expected UseOfMovedRegion, got {:?}",
            err.kind
        );
    }

    // 3c. Element type mismatch: SysEpollWait on U8 region, SysBind on I64 region.
    let epoll_wrong_elem = "\
cap NET
proof 1 rule=region_decl target=0 lo=16 hi=16 witness=u8:plain
node $z = ConstI64 i64x1 const_i64=0
node $ca = CallArg i64x1 a=$z b=$z
node $r = SysEpollWait i64x1 a=$z b=0 c=$z
output $r
";
    let err = verify_program(&assemble_rul(epoll_wrong_elem).map_err(|e| e.to_string())?)
        .err()
        .ok_or_else(|| "SysEpollWait on U8 should fail".to_owned())?;
    assert_eq!(
        err.kind,
        VerifyErrorKind::ElementTypeMismatch {
            expected: ElemType::I64,
            actual: ElemType::U8,
        }
    );

    let bind_wrong_elem = "\
cap NET
proof 1 rule=region_decl target=0 lo=16 hi=16 witness=i64:plain
node $z = ConstI64 i64x1 const_i64=0
node $r = SysBind i64x1 a=$z b=0 c=$z d=$z
output $r
";
    let err = verify_program(&assemble_rul(bind_wrong_elem).map_err(|e| e.to_string())?)
        .err()
        .ok_or_else(|| "SysBind on I64 should fail".to_owned())?;
    assert_eq!(
        err.kind,
        VerifyErrorKind::ElementTypeMismatch {
            expected: ElemType::U8,
            actual: ElemType::I64,
        }
    );

    // 3d. Footprint violation inside a Func with empty `dom(f)`.
    let oob_footprint = "\
cap NET
proof 1 rule=region_decl target=0 lo=32 hi=32 witness=u8:plain
proof 2 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 3 rule=func_region_effect func=0 slot=none
node $f0 = Func i64x1 a=0 b=0
node $z = ConstI64 i64x1 const_i64=0
node $r = SysBind i64x1 a=$z b=0 c=$z d=$z
node $e0 = End i64x1 a=$r b=1
output $f0
";
    let err = verify_program(&assemble_rul(oob_footprint).map_err(|e| e.to_string())?)
        .err()
        .ok_or_else(|| "SysBind outside dom(f) should fail".to_owned())?;
    assert!(
        matches!(err.kind, VerifyErrorKind::RegionOutsideFootprint { .. }),
        "expected RegionOutsideFootprint, got {:?}",
        err.kind
    );

    // 3e. CallArg pairing rejection (missing CallArg on SysSendTo/SysRecvFrom/SysEpollCtl/SysEpollWait).
    let missing_ca_cases: [(&str, &str); 4] = [
        (
            "SysSendTo_no_ca",
            "cap NET\nproof 1 rule=region_decl target=0 lo=32 hi=32 witness=u8:plain\nnode $z = ConstI64 i64x1 const_i64=0\nnode $r = SysSendTo i64x1 a=$z b=0 c=$z d=$z\noutput $r\n",
        ),
        (
            "SysRecvFrom_no_ca",
            "cap NET\nproof 1 rule=region_decl target=0 lo=32 hi=32 witness=u8:plain\nnode $z = ConstI64 i64x1 const_i64=0\nnode $r = SysRecvFrom i64x1 a=$z b=0 c=$z d=$z\noutput $r\n",
        ),
        (
            "SysEpollCtl_no_ca",
            "cap NET\nnode $z = ConstI64 i64x1 const_i64=0\nnode $r = SysEpollCtl i64x1 a=$z b=$z c=$z\noutput $r\n",
        ),
        (
            "SysEpollWait_no_ca",
            "cap NET\nproof 1 rule=region_decl target=0 lo=16 hi=16 witness=i64:plain\nnode $z = ConstI64 i64x1 const_i64=0\nnode $r = SysEpollWait i64x1 a=$z b=0 c=$z\noutput $r\n",
        ),
    ];
    for (tag, src) in missing_ca_cases {
        let prog = assemble_rul(src).map_err(|e| format!("{tag}: {e}"))?;
        let err = verify_program(&prog)
            .err()
            .ok_or_else(|| format!("{tag} should reject missing CallArg"))?;
        assert!(
            matches!(err.kind, VerifyErrorKind::InvalidControlFlow(_)),
            "{tag}: expected InvalidControlFlow, got {:?}",
            err.kind
        );
    }

    // 3f. Static cost r15 mapping check: SysSocket/SysAccept/SysEpollCreate -> 16384B; SysListen alone -> 4096B.
    let listen_only = assemble_rul(
        "cap NET\nnode $z = ConstI64 i64x1 const_i64=0\nnode $r = SysListen i64x1 a=$z b=$z\noutput $r\n",
    )
    .map_err(|e| e.to_string())?;
    assert!(!listen_only.needs_vfd_table());
    assert_eq!(
        verify_program(&listen_only)
            .map_err(|e| e.to_string())?
            .static_cost
            .map(|c| c.max_region_bytes),
        Some(4096)
    );
    let sock_only = assemble_rul(
        "cap NET\nnode $z = ConstI64 i64x1 const_i64=0\nnode $r = SysSocket i64x1 a=$z b=$z c=$z\noutput $r\n",
    )
    .map_err(|e| e.to_string())?;
    assert!(sock_only.needs_vfd_table());
    assert_eq!(
        verify_program(&sock_only)
            .map_err(|e| e.to_string())?
            .static_cost
            .map(|c| c.max_region_bytes),
        Some(16384)
    );

    // 4. Linker Stage 8 relocation test: link a CAP_NET module AFTER `stdlib/vec.rul`
    // (which declares 3 region slots 0, 1, 2 -> shifting net_mod slots 0, 1, 2 to 3, 4, 5!)
    // exercising SysBind, SysGetsockname, SysConnect, SysAccept (with slot and with none),
    // SysSendTo (with slot and with none), SysRecvFrom (with slot and with none), and SysEpollWait.
    let vec_src = std::fs::read_to_string("stdlib/vec.rul")
        .map_err(|e| format!("read stdlib/vec.rul: {e}"))?;
    let vec_mod = assemble_rul(&vec_src).map_err(|e| format!("assemble vec.rul: {e}"))?;
    verify_module(&vec_mod).map_err(|e| format!("verify vec.rul: {e}"))?;

    let net_mod_rul = format!(
        "\
cap NET|DIVERGE
export region net.addr 0
export region net.buf 1
export region net.ev 2
export func net::main 0
proof 1 rule=region_decl target=0 lo=128 hi=128 witness=u8:plain
proof 2 rule=region_decl target=1 lo=128 hi=128 witness=u8:plain
proof 3 rule=region_decl target=2 lo=32 hi=32 witness=i64:plain
proof 4 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 5 rule=func_region_effect func=0 slot=0 pre=owned post=owned
proof 6 rule=func_region_effect func=0 slot=1 pre=owned post=owned
proof 7 rule=func_region_effect func=0 slot=2 pre=owned post=owned

node $f0 = Func i64x1 a=0 b=0
node $af4 = ConstI64 i64x1 const_i64=2
node $tcp = ConstI64 i64x1 const_i64=1
node $udp = ConstI64 i64x1 const_i64=2
node $nb = ConstI64 i64x1 const_i64=2048
node $z = ConstI64 i64x1 const_i64=0
node $one = ConstI64 i64x1 const_i64=1
node $four = ConstI64 i64x1 const_i64=4
node $eight = ConstI64 i64x1 const_i64=8
node $sixteen = ConstI64 i64x1 const_i64=16
node $off32 = ConstI64 i64x1 const_i64=32
node $off64 = ConstI64 i64x1 const_i64=64
node $off96 = ConstI64 i64x1 const_i64=96
node $t100 = ConstI64 i64x1 const_i64=100
node $tok1 = ConstI64 i64x1 const_i64=111
node $tok2 = ConstI64 i64x1 const_i64=222
{write_addr_tcp}
{write_addr_udp}

# Payload bytes 'ABCD' in buf[0..4]
node $c65 = ConstI64 i64x1 const_i64=65
node $u65 = Cast u8x1 a=$c65
node $pb0 = RegionStore u8x1 a=1 b=$z c=$u65
node $c66 = ConstI64 i64x1 const_i64=66
node $u66 = Cast u8x1 a=$c66
node $pb1 = RegionStore u8x1 a=1 b=$one c=$u66
node $c67 = ConstI64 i64x1 const_i64=67
node $u67 = Cast u8x1 a=$c67
node $i2 = ConstI64 i64x1 const_i64=2
node $pb2 = RegionStore u8x1 a=1 b=$i2 c=$u67
node $c68 = ConstI64 i64x1 const_i64=68
node $u68 = Cast u8x1 a=$c68
node $i3 = ConstI64 i64x1 const_i64=3
node $pb3 = RegionStore u8x1 a=1 b=$i3 c=$u68

# TCP listener + client connect + accept (with addr slot) + sendto(none) + recvfrom(none)
node $lsock = SysSocket i64x1 a=$af4 b=$tcp c=$nb
node $ro = SysSetsockopt i64x1 a=$lsock b=$one c=$one
node $lb = SysBind i64x1 a=$lsock b=0 c=$z d=$sixteen
node $lg = SysGetsockname i64x1 a=$lsock b=0 c=$z d=$sixteen
node $ll = SysListen i64x1 a=$lsock b=$eight
node $csock = SysSocket i64x1 a=$af4 b=$tcp c=$z
node $cc = SysConnect i64x1 a=$csock b=0 c=$z d=$sixteen
node $asock = SysAccept i64x1 a=$lsock b=0 c=$off64 d=$nb
node $ca_ts = CallArg i64x1 a=none b=none c=none
node $tsent = SysSendTo i64x1 a=$csock b=1 c=$z d=$four
node $ep = SysEpollCreate i64x1 a=$z b=0
node $ca_ec1 = CallArg i64x1 a=$one b=$tok1
node $ec1 = SysEpollCtl i64x1 a=$ep b=$one c=$asock
node $ca_ew1 = CallArg i64x1 a=$four b=$t100
node $ew1 = SysEpollWait i64x1 a=$ep b=2 c=$z
node $ev_tok1 = RegionLoad i64x1 a=2 b=$one
node $ca_tr = CallArg i64x1 a=none b=none c=none
node $trecv = SysRecvFrom i64x1 a=$asock b=1 c=$off32 d=$four
node $b_t0 = RegionLoad u8x1 a=1 b=$off32
node $b_t0_i = Cast i64x1 a=$b_t0

# UDP server + client using relocated CallArg addr_slot (0 -> 3) in both SysSendTo and SysRecvFrom
node $usock = SysSocket i64x1 a=$af4 b=$udp c=$nb
node $ub = SysBind i64x1 a=$usock b=0 c=$off32 d=$sixteen
node $ug = SysGetsockname i64x1 a=$usock b=0 c=$off32 d=$sixteen
node $ucli = SysSocket i64x1 a=$af4 b=$udp c=$z
node $ca_us = CallArg i64x1 a=0 b=$off32 c=$sixteen
node $usent = SysSendTo i64x1 a=$ucli b=1 c=$z d=$four
node $ca_ec2 = CallArg i64x1 a=$one b=$tok2
node $ec2 = SysEpollCtl i64x1 a=$ep b=$one c=$usock
node $ca_ew2 = CallArg i64x1 a=$four b=$t100
node $ew2 = SysEpollWait i64x1 a=$ep b=2 c=$z
node $ev_tok2 = RegionLoad i64x1 a=2 b=$one
node $ca_ur = CallArg i64x1 a=0 b=$off96 c=$sixteen
node $urecv = SysRecvFrom i64x1 a=$usock b=1 c=$off64 d=$four
node $b_u0 = RegionLoad u8x1 a=1 b=$off64
node $b_u0_i = Cast i64x1 a=$b_u0

# Verify SysAccept with addr=none returns -EAGAIN (-11) on idle listener
node $ac_none = SysAccept i64x1 a=$lsock b=none c=none d=$nb

node $cl1 = SysClose i64x1 a=$asock b=0
node $cl2 = SysClose i64x1 a=$csock b=0
node $cl3 = SysClose i64x1 a=$lsock b=0
node $cl4 = SysClose i64x1 a=$ucli b=0
node $cl5 = SysClose i64x1 a=$usock b=0
node $cl6 = SysClose i64x1 a=$ep b=0

# Combine all deterministic checks into a checksum
node $s1 = Add i64x1 a=$ro b=$lb
node $s2 = Add i64x1 a=$lg b=$ll
node $s3 = Add i64x1 a=$cc b=$tsent
node $s4 = Add i64x1 a=$trecv b=$b_t0_i
node $s5 = Add i64x1 a=$ev_tok1 b=$ug
node $s6 = Add i64x1 a=$usent b=$urecv
node $s7 = Add i64x1 a=$b_u0_i b=$ev_tok2
node $s8 = Add i64x1 a=$ac_none b=$ew1
node $s9 = Add i64x1 a=$ew2 b=$cl1
node $q1 = Add i64x1 a=$s1 b=$s2
node $q2 = Add i64x1 a=$s3 b=$s4
node $q3 = Add i64x1 a=$s5 b=$s6
node $q4 = Add i64x1 a=$s7 b=$s8
node $q5 = Add i64x1 a=$q1 b=$q2
node $q6 = Add i64x1 a=$q3 b=$q4
node $q7 = Add i64x1 a=$q5 b=$q6
node $out = Add i64x1 a=$q7 b=$s9
node $e0 = End i64x1 a=$out b=1
output $f0
",
        write_addr_tcp = rul_write_ipv4_loopback_zero("tcp", 0, 0),
        write_addr_udp = rul_write_ipv4_loopback_zero("udp", 0, 32),
    );
    let net_mod = assemble_rul(&net_mod_rul).map_err(|e| format!("assemble net_mod: {e}"))?;
    verify_module(&net_mod).map_err(|e| format!("verify net_mod: {e}"))?;

    let link_report = link_modules(
        &[vec_mod, net_mod],
        &LinkOptions {
            entry_export: Some("net::main".to_owned()),
            capability_mask: Some(CAP_NET | CAP_DIVERGE),
        },
    )
    .map_err(|e| format!("link vec + net_mod failed: {e}"))?;
    let linked = link_report.program;
    verify_program(&linked).map_err(|e| format!("verify linked net_mod failed: {e}"))?;

    // Confirm Stage 8 actually shifted region slots by +3 (original 0,1,2 -> 3,4,5).
    let has_shifted_bind = linked
        .nodes
        .iter()
        .any(|f| f.opcode == Opcode::SysBind && f.decode_in_a_u16_pair().1 == 3);
    let has_shifted_epoll_wait = linked
        .nodes
        .iter()
        .any(|f| f.opcode == Opcode::SysEpollWait && f.decode_in_a_u16_pair().1 == 5);
    let has_shifted_sendto_callarg = linked.nodes.windows(2).any(|w| {
        let (Some(ca), Some(st)) = (w.first(), w.get(1)) else {
            return false;
        };
        ca.opcode == Opcode::CallArg
            && st.opcode == Opcode::SysSendTo
            && ca.decode_in_a_u16_pair().0 == 3
    });
    assert!(
        has_shifted_bind,
        "expected SysBind addr_slot relocated to 3"
    );
    assert!(
        has_shifted_epoll_wait,
        "expected SysEpollWait out_slot relocated to 5"
    );
    assert!(
        has_shifted_sendto_callarg,
        "expected SysSendTo CallArg addr_slot relocated to 3"
    );

    let (code, stdout, stderr, ret) =
        assert_tier0_eq_aot_io(&linked, "linked_vec_plus_net", &[], &[], None, None)?;
    assert_eq!(code, 0);
    assert!(stdout.is_empty());
    assert!(stderr.is_empty());
    // Expected checksum: ro(0)+lb(0)+lg(16)+ll(0)+cc(0)+tsent(4)+trecv(4)+b_t0_i(65)+ev_tok1(111)
    // +ug(16)+usent(4)+urecv(4)+b_u0_i(65)+ev_tok2(222)+ac_none(-11)+ew1(1)+ew2(1)+cl1(0) = 502.
    assert_eq!(ret, Some(502));
    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "comprehensive AC-2 Tier 0 == ELF64 AOT tests for IPv4/IPv6 TCP, UDP, pre-validation, descriptor kind errors, and fail-closed OOB traps"
)]
fn test_v07_tcp_udp_ipv4_ipv6_tier0_vs_aot() -> Result<(), String> {
    // 1. Pre-validation of SysSocket domain/type/flags + SysSetsockopt + non-listening TCP errors
    // + descriptor kind mismatches (0..=2, File, Epoll, unallocated >= 3).
    let dir_t0 = unique_test_dir("net_err_t0");
    let dir_aot = unique_test_dir("net_err_aot");
    std::fs::write(dir_t0.join("f.txt"), b"x").map_err(|e| e.to_string())?;
    std::fs::write(dir_aot.join("f.txt"), b"x").map_err(|e| e.to_string())?;

    let validation_rul = format!(
        "\
cap NET|FS_READ|STDIO
proof 1 rule=region_decl target=0 lo=128 hi=128 witness=u8:plain
node $z = ConstI64 i64x1 const_i64=0
node $one = ConstI64 i64x1 const_i64=1
node $two = ConstI64 i64x1 const_i64=2
node $three = ConstI64 i64x1 const_i64=3
node $ten = ConstI64 i64x1 const_i64=10
node $sixteen = ConstI64 i64x1 const_i64=16
node $twentyeight = ConstI64 i64x1 const_i64=28
node $neg1 = ConstI64 i64x1 const_i64=-1
node $fd99 = ConstI64 i64x1 const_i64=99
node $bad_flag = ConstI64 i64x1 const_i64=4
node $nb = ConstI64 i64x1 const_i64=2048
node $atcwd = ConstI64 i64x1 const_i64=-100
node $five = ConstI64 i64x1 const_i64=5
{write_v4}
{write_v6}

# Filename 'f.txt' at region0[64..69]
node $p0 = ConstI64 i64x1 const_i64=64
node $p1 = ConstI64 i64x1 const_i64=65
node $p2 = ConstI64 i64x1 const_i64=66
node $p3 = ConstI64 i64x1 const_i64=67
node $p4 = ConstI64 i64x1 const_i64=68
node $cf = ConstI64 i64x1 const_i64=102
node $uf = Cast u8x1 a=$cf
node $sf = RegionStore u8x1 a=0 b=$p0 c=$uf
node $cd = ConstI64 i64x1 const_i64=46
node $ud = Cast u8x1 a=$cd
node $sd = RegionStore u8x1 a=0 b=$p1 c=$ud
node $ct = ConstI64 i64x1 const_i64=116
node $ut = Cast u8x1 a=$ct
node $st1 = RegionStore u8x1 a=0 b=$p2 c=$ut
node $cx = ConstI64 i64x1 const_i64=120
node $ux = Cast u8x1 a=$cx
node $sx = RegionStore u8x1 a=0 b=$p3 c=$ux
node $st2 = RegionStore u8x1 a=0 b=$p4 c=$ut

# SysSocket pre-validation: AF_UNIX(1)->-97, unknown(99)->-97, SOCK_RAW(3)->-22, bad flag->-22
node $e_unix = SysSocket i64x1 a=$one b=$one c=$z
node $e_dom99 = SysSocket i64x1 a=$fd99 b=$one c=$z
node $e_raw = SysSocket i64x1 a=$two b=$three c=$z
node $e_flag = SysSocket i64x1 a=$two b=$one c=$bad_flag

# Open a regular file FD and an epoll FD to test descriptor kind isolation
node $ca_open = CallArg i64x1 a=$p0 b=$five c=$z d=$z
node $file_fd = SysOpenAt i64x1 a=$atcwd b=0
node $ep_fd = SysEpollCreate i64x1 a=$z b=0

# Passing 0..=2, file_fd, or ep_fd to socket ops -> -88 (-ENOTSOCK); <0 or unalloc -> -9 (-EBADF)
node $ns_stdout = SysListen i64x1 a=$one b=$one
node $ns_file = SysBind i64x1 a=$file_fd b=0 c=$z d=$sixteen
node $ns_ep = SysSetsockopt i64x1 a=$ep_fd b=$one c=$one
node $eb_neg = SysListen i64x1 a=$neg1 b=$one
node $eb_99 = SysGetsockname i64x1 a=$fd99 b=0 c=$z d=$sixteen

# SysRead / SysWrite on epoll FD -> -22 (-EINVAL)
node $ep_rd = SysRead i64x1 a=$ep_fd b=0 c=$p0 d=$one
node $ep_wr = SysWrite i64x1 a=$ep_fd b=0 c=$p0 d=$one

# Create IPv4 TCP + UDP sockets; test unknown opt (-92), TCP_NODELAY on UDP (-95), mismatched addr_len (-22)
node $s4 = SysSocket i64x1 a=$two b=$one c=$nb
node $u4 = SysSocket i64x1 a=$two b=$two c=$nb
node $opt_bad = SysSetsockopt i64x1 a=$s4 b=$fd99 c=$one
node $opt_udp_nd = SysSetsockopt i64x1 a=$u4 b=$two c=$one
node $len_bad_v4 = SysBind i64x1 a=$s4 b=0 c=$z d=$twentyeight
node $gs_short_v4 = SysGetsockname i64x1 a=$s4 b=0 c=$z d=$five

# Bind s4 WITHOUT calling SysListen: SysAccept -> -22 (-EINVAL), in-process SysConnect -> -111 (-ECONNREFUSED)
node $b_ok = SysBind i64x1 a=$s4 b=0 c=$z d=$sixteen
node $g_ok = SysGetsockname i64x1 a=$s4 b=0 c=$z d=$sixteen
node $ac_nolisten = SysAccept i64x1 a=$s4 b=none c=none d=$nb
node $cli = SysSocket i64x1 a=$two b=$one c=$z
node $cn_refused = SysConnect i64x1 a=$cli b=0 c=$z d=$sixteen

# Unconditional IPv6 sockaddr_in6 addr_len mismatch check (AF_INET6 socket with 16B addr_len -> -22)
node $s6 = SysSocket i64x1 a=$ten b=$one c=$nb
node $len_bad_v6 = SysBind i64x1 a=$s6 b=0 c=$z d=$sixteen
node $gs_short_v6 = SysGetsockname i64x1 a=$s6 b=0 c=$z d=$sixteen

node $c1 = SysClose i64x1 a=$s6 b=0
node $c2 = SysClose i64x1 a=$cli b=0
node $c3 = SysClose i64x1 a=$u4 b=0
node $c4 = SysClose i64x1 a=$s4 b=0
node $c5 = SysClose i64x1 a=$ep_fd b=0
node $c6 = SysClose i64x1 a=$file_fd b=0

# Pack exact individual check values via weighted hash so any single mismatch fails Tier0 == AOT!
node $k1 = ConstI64 i64x1 const_i64=1000
node $acc0 = Add i64x1 a=$e_unix b=$e_dom99
node $acc1 = Add i64x1 a=$e_raw b=$e_flag
node $acc2 = Add i64x1 a=$ns_stdout b=$ns_file
node $acc3 = Add i64x1 a=$ns_ep b=$eb_neg
node $acc4 = Add i64x1 a=$eb_99 b=$ep_rd
node $acc5 = Add i64x1 a=$ep_wr b=$opt_bad
node $acc6 = Add i64x1 a=$opt_udp_nd b=$len_bad_v4
node $acc7 = Add i64x1 a=$gs_short_v4 b=$ac_nolisten
node $acc8 = Add i64x1 a=$cn_refused b=$len_bad_v6
node $acc9 = Add i64x1 a=$gs_short_v6 b=$g_ok
node $m0 = Add i64x1 a=$acc0 b=$acc1
node $m1 = Add i64x1 a=$acc2 b=$acc3
node $m2 = Add i64x1 a=$acc4 b=$acc5
node $m3 = Add i64x1 a=$acc6 b=$acc7
node $m4 = Add i64x1 a=$acc8 b=$acc9
node $t0 = Add i64x1 a=$m0 b=$m1
node $t1 = Add i64x1 a=$m2 b=$m3
node $t2 = Add i64x1 a=$t0 b=$t1
node $t3 = Add i64x1 a=$t2 b=$m4
node $w = Mul i64x1 a=$b_ok b=$k1
node $out = Add i64x1 a=$t3 b=$w
output $out
",
        write_v4 = rul_write_ipv4_loopback_zero("v4", 0, 0),
        write_v6 = rul_write_ipv6_loopback_zero("v6", 0, 32),
    );
    let val_prog = assemble_rul(&validation_rul).map_err(|e| format!("assemble val: {e}"))?;
    let (_, _, _, val_ret) = assert_tier0_eq_aot_io(
        &val_prog,
        "net_validation",
        &[],
        &[],
        Some(&dir_t0),
        Some(&dir_aot),
    )?;
    // Exact sum: -97 + -97 + -22 + -22 + -88 + -88 + -88 + -9 + -9 + -22 + -22 + -92 + -95
    // + -22 + -22 + -22 + -111 + -22 + -22 + 16 = -956.
    assert_eq!(val_ret, Some(-956));
    let _ = std::fs::remove_dir_all(&dir_t0);
    let _ = std::fs::remove_dir_all(&dir_aot);

    // 1b. No-VFD-table fast-reject path (`!needs_vfd_table` -> fd >= 3 returns -9 without reading [r15+8192)).
    let no_vfd_rul = "\
cap NET
proof 1 rule=region_decl target=0 lo=32 hi=32 witness=u8:plain
node $fd3 = ConstI64 i64x1 const_i64=3
node $z = ConstI64 i64x1 const_i64=0
node $sixteen = ConstI64 i64x1 const_i64=16
node $r1 = SysBind i64x1 a=$fd3 b=0 c=$z d=$sixteen
node $r2 = SysListen i64x1 a=$fd3 b=$sixteen
node $r3 = SysConnect i64x1 a=$fd3 b=0 c=$z d=$sixteen
node $r4 = SysGetsockname i64x1 a=$fd3 b=0 c=$z d=$sixteen
node $s1 = Add i64x1 a=$r1 b=$r2
node $s2 = Add i64x1 a=$r3 b=$r4
node $out = Add i64x1 a=$s1 b=$s2
output $out
";
    let no_vfd_prog = assemble_rul(no_vfd_rul).map_err(|e| e.to_string())?;
    assert!(!no_vfd_prog.needs_vfd_table());
    let (_, _, _, no_vfd_ret) =
        assert_tier0_eq_aot_io(&no_vfd_prog, "net_no_vfd_table", &[], &[], None, None)?;
    assert_eq!(no_vfd_ret, Some(-36)); // 4 * (-9)

    // 2. Full IPv4 TCP multi-chunk exchange + non-blocking EAGAIN + peer sockaddr trailing-zero verification.
    let ipv4_tcp_rul = format!(
        "\
cap NET|STDIO
proof 1 rule=region_decl target=0 lo=128 hi=128 witness=u8:plain
proof 2 rule=region_decl target=1 lo=128 hi=128 witness=u8:plain
proof 3 rule=region_decl target=2 lo=8 hi=8 witness=i64:plain
node $af4 = ConstI64 i64x1 const_i64=2
node $tcp = ConstI64 i64x1 const_i64=1
node $nb = ConstI64 i64x1 const_i64=2048
node $z = ConstI64 i64x1 const_i64=0
node $one = ConstI64 i64x1 const_i64=1
node $two = ConstI64 i64x1 const_i64=2
node $five = ConstI64 i64x1 const_i64=5
node $six = ConstI64 i64x1 const_i64=6
node $sixteen = ConstI64 i64x1 const_i64=16
node $off32 = ConstI64 i64x1 const_i64=32
node $off64 = ConstI64 i64x1 const_i64=64
node $t2000 = ConstI64 i64x1 const_i64=2000
{write_v4}

# Pre-fill region0[48..60] with 0xFF so we prove SysAccept zeroes trailing bytes [16..28) for AF_INET!
node $ff = ConstI64 i64x1 const_i64=255
node $uff = Cast u8x1 a=$ff
node $i48 = ConstI64 i64x1 const_i64=48
node $i59 = ConstI64 i64x1 const_i64=59
node $dirty1 = RegionStore u8x1 a=0 b=$i48 c=$uff
node $dirty2 = RegionStore u8x1 a=0 b=$i59 c=$uff

# Write chunk 1 'hello' at buf[0..5] and chunk 2 '_world' at buf[5..11]
node $ch0 = ConstI64 i64x1 const_i64=104
node $uh0 = Cast u8x1 a=$ch0
node $sb0 = RegionStore u8x1 a=1 b=$z c=$uh0
node $ch1 = ConstI64 i64x1 const_i64=101
node $uh1 = Cast u8x1 a=$ch1
node $sb1 = RegionStore u8x1 a=1 b=$one c=$uh1
node $ch2 = ConstI64 i64x1 const_i64=108
node $uh2 = Cast u8x1 a=$ch2
node $sb2 = RegionStore u8x1 a=1 b=$two c=$uh2
node $i3 = ConstI64 i64x1 const_i64=3
node $sb3 = RegionStore u8x1 a=1 b=$i3 c=$uh2
node $i4 = ConstI64 i64x1 const_i64=4
node $ch4 = ConstI64 i64x1 const_i64=111
node $uh4 = Cast u8x1 a=$ch4
node $sb4 = RegionStore u8x1 a=1 b=$i4 c=$uh4
node $ch5 = ConstI64 i64x1 const_i64=95
node $uh5 = Cast u8x1 a=$ch5
node $sb5 = RegionStore u8x1 a=1 b=$five c=$uh5
node $ch6 = ConstI64 i64x1 const_i64=119
node $uh6 = Cast u8x1 a=$ch6
node $sb6 = RegionStore u8x1 a=1 b=$six c=$uh6
node $i7 = ConstI64 i64x1 const_i64=7
node $sb7 = RegionStore u8x1 a=1 b=$i7 c=$uh4
node $i8 = ConstI64 i64x1 const_i64=8
node $ch8 = ConstI64 i64x1 const_i64=114
node $uh8 = Cast u8x1 a=$ch8
node $sb8 = RegionStore u8x1 a=1 b=$i8 c=$uh8
node $i9 = ConstI64 i64x1 const_i64=9
node $sb9 = RegionStore u8x1 a=1 b=$i9 c=$uh2
node $i10 = ConstI64 i64x1 const_i64=10
node $ch10 = ConstI64 i64x1 const_i64=100
node $uh10 = Cast u8x1 a=$ch10
node $sb10 = RegionStore u8x1 a=1 b=$i10 c=$uh10

node $srv = SysSocket i64x1 a=$af4 b=$tcp c=$nb
node $o1 = SysSetsockopt i64x1 a=$srv b=$one c=$one
node $o2 = SysSetsockopt i64x1 a=$srv b=$two c=$one
node $bn = SysBind i64x1 a=$srv b=0 c=$z d=$sixteen
node $gs = SysGetsockname i64x1 a=$srv b=0 c=$z d=$sixteen
node $ls = SysListen i64x1 a=$srv b=$sixteen

# Idle non-blocking accept -> -11 (-EAGAIN)
node $ac_eagain = SysAccept i64x1 a=$srv b=0 c=$off32 d=$nb

# Client connects; await EPOLLIN on non-blocking listener before accept (Darwin XNU lo0 is async)
node $ep = SysEpollCreate i64x1 a=$z b=0
node $ca_ep_s = CallArg i64x1 a=$one b=$z
node $ep_add_s = SysEpollCtl i64x1 a=$ep b=$one c=$srv
node $cli = SysSocket i64x1 a=$af4 b=$tcp c=$z
node $o3 = SysSetsockopt i64x1 a=$cli b=$two c=$one
node $cn = SysConnect i64x1 a=$cli b=0 c=$z d=$sixteen
node $cw_ac = CallArg i64x1 a=$one b=$t2000
node $ew_ac = SysEpollWait i64x1 a=$ep b=2 c=$z
node $acc = SysAccept i64x1 a=$srv b=0 c=$off32 d=$nb
node $ca_ep_ds = CallArg i64x1 a=$z b=$z
node $ep_del_s = SysEpollCtl i64x1 a=$ep b=$two c=$srv

# Verify peer sockaddr family == 2 and trailing bytes [48] & [59] were zeroed
node $pfam_u = RegionLoad u8x1 a=0 b=$off32
node $pfam = Cast i64x1 a=$pfam_u
node $tz1_u = RegionLoad u8x1 a=0 b=$i48
node $tz1 = Cast i64x1 a=$tz1_u
node $tz2_u = RegionLoad u8x1 a=0 b=$i59
node $tz2 = Cast i64x1 a=$tz2_u

# Idle non-blocking read -> -11 (-EAGAIN)
node $rd_eagain = SysRead i64x1 a=$acc b=1 c=$off64 d=$sixteen

# Register accepted socket on epoll and await EPOLLIN after each write before non-blocking read
node $ca_ep_a = CallArg i64x1 a=$one b=$z
node $ep_add_a = SysEpollCtl i64x1 a=$ep b=$one c=$acc

# Multi-chunk write ('hello' + '_world') -> await EPOLLIN -> read -> echo to stdout!
node $w1 = SysWrite i64x1 a=$cli b=1 c=$z d=$five
node $cw1 = CallArg i64x1 a=$one b=$t2000
node $ew1 = SysEpollWait i64x1 a=$ep b=2 c=$z
node $r1 = SysRead i64x1 a=$acc b=1 c=$off64 d=$five
node $echo1 = SysWrite i64x1 a=$one b=1 c=$off64 d=$r1
node $w2 = SysWrite i64x1 a=$cli b=1 c=$five d=$six
node $cw2 = CallArg i64x1 a=$one b=$t2000
node $ew2 = SysEpollWait i64x1 a=$ep b=2 c=$z
node $r2 = SysRead i64x1 a=$acc b=1 c=$off64 d=$six
node $echo2 = SysWrite i64x1 a=$one b=1 c=$off64 d=$r2

node $cl1 = SysClose i64x1 a=$acc b=0
node $cl2 = SysClose i64x1 a=$cli b=0
node $cl3 = SysClose i64x1 a=$srv b=0
node $cl4 = SysClose i64x1 a=$ep b=0

node $a1 = Add i64x1 a=$o1 b=$o2
node $a2 = Add i64x1 a=$o3 b=$bn
node $a3 = Add i64x1 a=$gs b=$ls
node $a4 = Add i64x1 a=$ac_eagain b=$cn
node $a5 = Add i64x1 a=$pfam b=$tz1
node $a6 = Add i64x1 a=$tz2 b=$rd_eagain
node $a7 = Add i64x1 a=$w1 b=$w2
node $a8 = Add i64x1 a=$echo1 b=$echo2
node $b1 = Add i64x1 a=$a1 b=$a2
node $b2 = Add i64x1 a=$a3 b=$a4
node $b3 = Add i64x1 a=$a5 b=$a6
node $b4 = Add i64x1 a=$a7 b=$a8
node $c1 = Add i64x1 a=$b1 b=$b2
node $c2 = Add i64x1 a=$b3 b=$b4
node $out = Add i64x1 a=$c1 b=$c2
output $out
",
        write_v4 = rul_write_ipv4_loopback_zero("v4", 0, 0),
    );
    let ipv4_tcp_prog = assemble_rul(&ipv4_tcp_rul).map_err(|e| format!("assemble v4 tcp: {e}"))?;
    let (code, stdout, stderr, ret) =
        assert_tier0_eq_aot_io(&ipv4_tcp_prog, "ipv4_tcp_roundtrip", &[], &[], None, None)?;
    assert_eq!(code, 0);
    assert_eq!(stdout, b"hello_world");
    assert!(stderr.is_empty());
    // 0+0+0+0+16+0+(-11)+0+2+0+0+(-11)+5+6+5+6 = 18.
    assert_eq!(ret, Some(18));

    // 3. IPv4 UDP unconnected datagrams (SysSendTo / SysRecvFrom capturing peer sockaddr & replying).
    let ipv4_udp_rul = format!(
        "\
cap NET|STDIO
proof 1 rule=region_decl target=0 lo=128 hi=128 witness=u8:plain
proof 2 rule=region_decl target=1 lo=128 hi=128 witness=u8:plain
proof 3 rule=region_decl target=2 lo=8 hi=8 witness=i64:plain
node $af4 = ConstI64 i64x1 const_i64=2
node $udp = ConstI64 i64x1 const_i64=2
node $nb = ConstI64 i64x1 const_i64=2048
node $z = ConstI64 i64x1 const_i64=0
node $one = ConstI64 i64x1 const_i64=1
node $two = ConstI64 i64x1 const_i64=2
node $three = ConstI64 i64x1 const_i64=3
node $four = ConstI64 i64x1 const_i64=4
node $sixteen = ConstI64 i64x1 const_i64=16
node $off32 = ConstI64 i64x1 const_i64=32
node $off64 = ConstI64 i64x1 const_i64=64
node $t2000 = ConstI64 i64x1 const_i64=2000
{write_srv}
{write_cli}

# Payload 'PING' at buf[0..4]
node $p0 = ConstI64 i64x1 const_i64=80
node $u0 = Cast u8x1 a=$p0
node $s0 = RegionStore u8x1 a=1 b=$z c=$u0
node $p1 = ConstI64 i64x1 const_i64=73
node $u1 = Cast u8x1 a=$p1
node $s1 = RegionStore u8x1 a=1 b=$one c=$u1
node $p2 = ConstI64 i64x1 const_i64=78
node $u2 = Cast u8x1 a=$p2
node $s2 = RegionStore u8x1 a=1 b=$two c=$u2
node $p3 = ConstI64 i64x1 const_i64=71
node $u3 = Cast u8x1 a=$p3
node $s3 = RegionStore u8x1 a=1 b=$three c=$u3

node $srv = SysSocket i64x1 a=$af4 b=$udp c=$nb
node $sb = SysBind i64x1 a=$srv b=0 c=$z d=$sixteen
node $sg = SysGetsockname i64x1 a=$srv b=0 c=$z d=$sixteen

# Idle non-blocking recvfrom -> -11 (-EAGAIN)
node $ca_eag = CallArg i64x1 a=0 b=$off64 c=$sixteen
node $rf_eag = SysRecvFrom i64x1 a=$srv b=1 c=$off32 d=$sixteen

node $cli = SysSocket i64x1 a=$af4 b=$udp c=$nb
node $cb = SysBind i64x1 a=$cli b=0 c=$off32 d=$sixteen
node $cg = SysGetsockname i64x1 a=$cli b=0 c=$off32 d=$sixteen

node $ep = SysEpollCreate i64x1 a=$z b=0
node $ca_ep_s = CallArg i64x1 a=$one b=$z
node $ep_add_s = SysEpollCtl i64x1 a=$ep b=$one c=$srv

# Client sends 'PING' to server; await EPOLLIN on server before non-blocking recvfrom
node $ca_s1 = CallArg i64x1 a=0 b=$z c=$sixteen
node $n_s1 = SysSendTo i64x1 a=$cli b=1 c=$z d=$four
node $cw1 = CallArg i64x1 a=$one b=$t2000
node $ew1 = SysEpollWait i64x1 a=$ep b=2 c=$z

# Server receives 'PING' + sender sockaddr at region0[64..80]
node $ca_r1 = CallArg i64x1 a=0 b=$off64 c=$sixteen
node $n_r1 = SysRecvFrom i64x1 a=$srv b=1 c=$off32 d=$sixteen

# Verify captured peer port (region0[66..68]) == client's bound port (region0[34..36])
node $i34 = ConstI64 i64x1 const_i64=34
node $i35 = ConstI64 i64x1 const_i64=35
node $i66 = ConstI64 i64x1 const_i64=66
node $i67 = ConstI64 i64x1 const_i64=67
node $cp_hi = RegionLoad u8x1 a=0 b=$i34
node $cp_lo = RegionLoad u8x1 a=0 b=$i35
node $pp_hi = RegionLoad u8x1 a=0 b=$i66
node $pp_lo = RegionLoad u8x1 a=0 b=$i67
node $cp_hi_i = Cast i64x1 a=$cp_hi
node $cp_lo_i = Cast i64x1 a=$cp_lo
node $pp_hi_i = Cast i64x1 a=$pp_hi
node $pp_lo_i = Cast i64x1 a=$pp_lo
node $d_hi = Sub i64x1 a=$cp_hi_i b=$pp_hi_i
node $d_lo = Sub i64x1 a=$cp_lo_i b=$pp_lo_i

# Switch epoll watch from server to client, reply, await EPOLLIN on client, receive, and echo!
node $ca_ep_ds = CallArg i64x1 a=$z b=$z
node $ep_del_s = SysEpollCtl i64x1 a=$ep b=$two c=$srv
node $ca_ep_c = CallArg i64x1 a=$one b=$z
node $ep_add_c = SysEpollCtl i64x1 a=$ep b=$one c=$cli
node $ca_s2 = CallArg i64x1 a=0 b=$off64 c=$sixteen
node $n_s2 = SysSendTo i64x1 a=$srv b=1 c=$off32 d=$n_r1
node $cw2 = CallArg i64x1 a=$one b=$t2000
node $ew2 = SysEpollWait i64x1 a=$ep b=2 c=$z
node $ca_r2 = CallArg i64x1 a=none b=none c=none
node $n_r2 = SysRecvFrom i64x1 a=$cli b=1 c=$off64 d=$sixteen
node $echo = SysWrite i64x1 a=$one b=1 c=$off64 d=$n_r2

node $cl1 = SysClose i64x1 a=$cli b=0
node $cl2 = SysClose i64x1 a=$srv b=0
node $cl3 = SysClose i64x1 a=$ep b=0

node $x1 = Add i64x1 a=$sg b=$cg
node $x2 = Add i64x1 a=$rf_eag b=$n_s1
node $x3 = Add i64x1 a=$n_r1 b=$n_s2
node $x4 = Add i64x1 a=$n_r2 b=$echo
node $x5 = Add i64x1 a=$d_hi b=$d_lo
node $y1 = Add i64x1 a=$x1 b=$x2
node $y2 = Add i64x1 a=$x3 b=$x4
node $y3 = Add i64x1 a=$y1 b=$y2
node $out = Add i64x1 a=$y3 b=$x5
output $out
",
        write_srv = rul_write_ipv4_loopback_zero("s4", 0, 0),
        write_cli = rul_write_ipv4_loopback_zero("c4", 0, 32),
    );
    let ipv4_udp_prog = assemble_rul(&ipv4_udp_rul).map_err(|e| format!("assemble v4 udp: {e}"))?;
    let (code, stdout, stderr, ret) =
        assert_tier0_eq_aot_io(&ipv4_udp_prog, "ipv4_udp_roundtrip", &[], &[], None, None)?;
    assert_eq!(code, 0);
    assert_eq!(stdout, b"PING");
    assert!(stderr.is_empty());
    // 16+16+(-11)+4+4+4+4+4+0+0 = 41.
    assert_eq!(ret, Some(41));

    // 4. IPv6 TCP & IPv6 UDP `[::1]:0` full round-trips when IPv6 loopback is enabled on the host.
    if ipv6_loopback_available() {
        let ipv6_tcp_rul = format!(
            "\
cap NET|STDIO
proof 1 rule=region_decl target=0 lo=128 hi=128 witness=u8:plain
proof 2 rule=region_decl target=1 lo=128 hi=128 witness=u8:plain
proof 3 rule=region_decl target=2 lo=8 hi=8 witness=i64:plain
node $af6 = ConstI64 i64x1 const_i64=10
node $tcp = ConstI64 i64x1 const_i64=1
node $nb = ConstI64 i64x1 const_i64=2048
node $z = ConstI64 i64x1 const_i64=0
node $one = ConstI64 i64x1 const_i64=1
node $two = ConstI64 i64x1 const_i64=2
node $three = ConstI64 i64x1 const_i64=3
node $twentyeight = ConstI64 i64x1 const_i64=28
node $off32 = ConstI64 i64x1 const_i64=32
node $off64 = ConstI64 i64x1 const_i64=64
node $t2000 = ConstI64 i64x1 const_i64=2000
{write_v6}

# Payload 'V6!' at buf[0..3]
node $c0 = ConstI64 i64x1 const_i64=86
node $u0 = Cast u8x1 a=$c0
node $s0 = RegionStore u8x1 a=1 b=$z c=$u0
node $c1 = ConstI64 i64x1 const_i64=54
node $u1 = Cast u8x1 a=$c1
node $s1 = RegionStore u8x1 a=1 b=$one c=$u1
node $c2 = ConstI64 i64x1 const_i64=33
node $u2 = Cast u8x1 a=$c2
node $s2 = RegionStore u8x1 a=1 b=$two c=$u2

node $srv = SysSocket i64x1 a=$af6 b=$tcp c=$nb
node $o1 = SysSetsockopt i64x1 a=$srv b=$one c=$one
node $bn = SysBind i64x1 a=$srv b=0 c=$z d=$twentyeight
node $gs = SysGetsockname i64x1 a=$srv b=0 c=$z d=$twentyeight
node $ls = SysListen i64x1 a=$srv b=$twentyeight
node $ep = SysEpollCreate i64x1 a=$z b=0
node $ca_ep_s = CallArg i64x1 a=$one b=$z
node $ep_add_s = SysEpollCtl i64x1 a=$ep b=$one c=$srv
node $cli = SysSocket i64x1 a=$af6 b=$tcp c=$z
node $cn = SysConnect i64x1 a=$cli b=0 c=$z d=$twentyeight
node $cw_ac = CallArg i64x1 a=$one b=$t2000
node $ew_ac = SysEpollWait i64x1 a=$ep b=2 c=$z
node $acc = SysAccept i64x1 a=$srv b=0 c=$off32 d=$nb
node $ca_ep_ds = CallArg i64x1 a=$z b=$z
node $ep_del_s = SysEpollCtl i64x1 a=$ep b=$two c=$srv
node $ca_ep_a = CallArg i64x1 a=$one b=$z
node $ep_add_a = SysEpollCtl i64x1 a=$ep b=$one c=$acc
node $pfam_u = RegionLoad u8x1 a=0 b=$off32
node $pfam = Cast i64x1 a=$pfam_u
node $nw = SysWrite i64x1 a=$cli b=1 c=$z d=$three
node $cw_rd = CallArg i64x1 a=$one b=$t2000
node $ew_rd = SysEpollWait i64x1 a=$ep b=2 c=$z
node $nr = SysRead i64x1 a=$acc b=1 c=$off64 d=$three
node $echo = SysWrite i64x1 a=$one b=1 c=$off64 d=$nr
node $cl1 = SysClose i64x1 a=$acc b=0
node $cl2 = SysClose i64x1 a=$cli b=0
node $cl3 = SysClose i64x1 a=$srv b=0
node $cl4 = SysClose i64x1 a=$ep b=0
node $a1 = Add i64x1 a=$gs b=$pfam
node $a2 = Add i64x1 a=$nw b=$nr
node $a3 = Add i64x1 a=$echo b=$cn
node $b1 = Add i64x1 a=$a1 b=$a2
node $out = Add i64x1 a=$b1 b=$a3
output $out
",
            write_v6 = rul_write_ipv6_loopback_zero("v6t", 0, 0),
        );
        let ipv6_tcp_prog =
            assemble_rul(&ipv6_tcp_rul).map_err(|e| format!("assemble v6 tcp: {e}"))?;
        let (code, stdout, stderr, ret) =
            assert_tier0_eq_aot_io(&ipv6_tcp_prog, "ipv6_tcp_roundtrip", &[], &[], None, None)?;
        assert_eq!(code, 0);
        assert_eq!(stdout, b"V6!");
        assert!(stderr.is_empty());
        // 28 + 10 + 3 + 3 + 3 + 0 = 47.
        assert_eq!(ret, Some(47));

        let ipv6_udp_rul = format!(
            "\
cap NET|STDIO
proof 1 rule=region_decl target=0 lo=128 hi=128 witness=u8:plain
proof 2 rule=region_decl target=1 lo=128 hi=128 witness=u8:plain
proof 3 rule=region_decl target=2 lo=8 hi=8 witness=i64:plain
node $af6 = ConstI64 i64x1 const_i64=10
node $udp = ConstI64 i64x1 const_i64=2
node $nb = ConstI64 i64x1 const_i64=2048
node $z = ConstI64 i64x1 const_i64=0
node $one = ConstI64 i64x1 const_i64=1
node $two = ConstI64 i64x1 const_i64=2
node $three = ConstI64 i64x1 const_i64=3
node $twentyeight = ConstI64 i64x1 const_i64=28
node $off32 = ConstI64 i64x1 const_i64=32
node $off64 = ConstI64 i64x1 const_i64=64
node $t2000 = ConstI64 i64x1 const_i64=2000
{write_s6}
{write_c6}

# Payload 'U6!' at buf[0..3]
node $c0 = ConstI64 i64x1 const_i64=85
node $u0 = Cast u8x1 a=$c0
node $s0 = RegionStore u8x1 a=1 b=$z c=$u0
node $c1 = ConstI64 i64x1 const_i64=54
node $u1 = Cast u8x1 a=$c1
node $s1 = RegionStore u8x1 a=1 b=$one c=$u1
node $c2 = ConstI64 i64x1 const_i64=33
node $u2 = Cast u8x1 a=$c2
node $s2 = RegionStore u8x1 a=1 b=$two c=$u2

node $srv = SysSocket i64x1 a=$af6 b=$udp c=$nb
node $sb = SysBind i64x1 a=$srv b=0 c=$z d=$twentyeight
node $sg = SysGetsockname i64x1 a=$srv b=0 c=$z d=$twentyeight
node $cli = SysSocket i64x1 a=$af6 b=$udp c=$nb
node $cb = SysBind i64x1 a=$cli b=0 c=$off32 d=$twentyeight
node $cg = SysGetsockname i64x1 a=$cli b=0 c=$off32 d=$twentyeight
node $ep = SysEpollCreate i64x1 a=$z b=0
node $ca_ep = CallArg i64x1 a=$one b=$z
node $ep_add = SysEpollCtl i64x1 a=$ep b=$one c=$srv
node $ca_s = CallArg i64x1 a=0 b=$z c=$twentyeight
node $ns = SysSendTo i64x1 a=$cli b=1 c=$z d=$three
node $cw_r = CallArg i64x1 a=$one b=$t2000
node $ew_r = SysEpollWait i64x1 a=$ep b=2 c=$z
node $ca_r = CallArg i64x1 a=0 b=$off64 c=$twentyeight
node $nr = SysRecvFrom i64x1 a=$srv b=1 c=$off32 d=$twentyeight
node $echo = SysWrite i64x1 a=$one b=1 c=$off32 d=$nr

# Verify captured IPv6 sender family == 10 and port matches client bound port
node $pfam_u = RegionLoad u8x1 a=0 b=$off64
node $pfam = Cast i64x1 a=$pfam_u
node $i34 = ConstI64 i64x1 const_i64=34
node $i35 = ConstI64 i64x1 const_i64=35
node $i66 = ConstI64 i64x1 const_i64=66
node $i67 = ConstI64 i64x1 const_i64=67
node $c_hi = RegionLoad u8x1 a=0 b=$i34
node $c_lo = RegionLoad u8x1 a=0 b=$i35
node $p_hi = RegionLoad u8x1 a=0 b=$i66
node $p_lo = RegionLoad u8x1 a=0 b=$i67
node $c_hi_i = Cast i64x1 a=$c_hi
node $c_lo_i = Cast i64x1 a=$c_lo
node $p_hi_i = Cast i64x1 a=$p_hi
node $p_lo_i = Cast i64x1 a=$p_lo
node $d1 = Sub i64x1 a=$c_hi_i b=$p_hi_i
node $d2 = Sub i64x1 a=$c_lo_i b=$p_lo_i

node $cl1 = SysClose i64x1 a=$cli b=0
node $cl2 = SysClose i64x1 a=$srv b=0
node $cl3 = SysClose i64x1 a=$ep b=0

node $x1 = Add i64x1 a=$sg b=$cg
node $x2 = Add i64x1 a=$ns b=$nr
node $x3 = Add i64x1 a=$pfam b=$echo
node $x4 = Add i64x1 a=$d1 b=$d2
node $y1 = Add i64x1 a=$x1 b=$x2
node $y2 = Add i64x1 a=$x3 b=$x4
node $out = Add i64x1 a=$y1 b=$y2
output $out
",
            write_s6 = rul_write_ipv6_loopback_zero("s6u", 0, 0),
            write_c6 = rul_write_ipv6_loopback_zero("c6u", 0, 32),
        );
        let ipv6_udp_prog =
            assemble_rul(&ipv6_udp_rul).map_err(|e| format!("assemble v6 udp: {e}"))?;
        let (code, stdout, stderr, ret) =
            assert_tier0_eq_aot_io(&ipv6_udp_prog, "ipv6_udp_roundtrip", &[], &[], None, None)?;
        assert_eq!(code, 0);
        assert_eq!(stdout, b"U6!");
        assert!(stderr.is_empty());
        // 28 + 28 + 3 + 3 + 10 + 3 + 0 + 0 = 75.
        assert_eq!(ret, Some(75));
    }

    // 5. Fail-closed OOB region bounds traps (RegionBoundsOutOfRange / exit 71, zero stdout).
    let oob_cases: [(&str, &str); 8] = [
        (
            "oob_bind",
            "cap NET\nproof 1 rule=region_decl target=0 lo=16 hi=16 witness=u8:plain\nnode $z = ConstI64 i64x1 const_i64=0\nnode $l = ConstI64 i64x1 const_i64=17\nnode $r = SysBind i64x1 a=$z b=0 c=$z d=$l\noutput $r\n",
        ),
        (
            "oob_connect",
            "cap NET\nproof 1 rule=region_decl target=0 lo=16 hi=16 witness=u8:plain\nnode $z = ConstI64 i64x1 const_i64=0\nnode $neg = ConstI64 i64x1 const_i64=-1\nnode $r = SysConnect i64x1 a=$z b=0 c=$neg d=$z\noutput $r\n",
        ),
        (
            "oob_getsockname",
            "cap NET\nproof 1 rule=region_decl target=0 lo=16 hi=16 witness=u8:plain\nnode $z = ConstI64 i64x1 const_i64=0\nnode $l = ConstI64 i64x1 const_i64=28\nnode $r = SysGetsockname i64x1 a=$z b=0 c=$z d=$l\noutput $r\n",
        ),
        (
            "oob_accept_28",
            "cap NET\nproof 1 rule=region_decl target=0 lo=27 hi=27 witness=u8:plain\nnode $z = ConstI64 i64x1 const_i64=0\nnode $r = SysAccept i64x1 a=$z b=0 c=$z d=$z\noutput $r\n",
        ),
        (
            "oob_sendto_buf",
            "cap NET\nproof 1 rule=region_decl target=0 lo=16 hi=16 witness=u8:plain\nnode $z = ConstI64 i64x1 const_i64=0\nnode $l = ConstI64 i64x1 const_i64=17\nnode $ca = CallArg i64x1 a=none b=none c=none\nnode $r = SysSendTo i64x1 a=$z b=0 c=$z d=$l\noutput $r\n",
        ),
        (
            "oob_sendto_addr",
            "cap NET\nproof 1 rule=region_decl target=0 lo=16 hi=16 witness=u8:plain\nnode $z = ConstI64 i64x1 const_i64=0\nnode $l = ConstI64 i64x1 const_i64=17\nnode $ca = CallArg i64x1 a=0 b=$z c=$l\nnode $r = SysSendTo i64x1 a=$z b=0 c=$z d=$z\noutput $r\n",
        ),
        (
            "oob_recvfrom_buf",
            "cap NET\nproof 1 rule=region_decl target=0 lo=16 hi=16 witness=u8:plain\nnode $z = ConstI64 i64x1 const_i64=0\nnode $l = ConstI64 i64x1 const_i64=17\nnode $ca = CallArg i64x1 a=none b=none c=none\nnode $r = SysRecvFrom i64x1 a=$z b=0 c=$z d=$l\noutput $r\n",
        ),
        (
            "oob_recvfrom_addr",
            "cap NET\nproof 1 rule=region_decl target=0 lo=16 hi=16 witness=u8:plain\nnode $z = ConstI64 i64x1 const_i64=0\nnode $l = ConstI64 i64x1 const_i64=28\nnode $ca = CallArg i64x1 a=0 b=$z c=$l\nnode $r = SysRecvFrom i64x1 a=$z b=0 c=$z d=$z\noutput $r\n",
        ),
    ];
    for (tag, src) in oob_cases {
        let prog = assemble_rul(src).map_err(|e| format!("{tag}: {e}"))?;
        assert_tier0_and_aot_trap_oob(&prog, tag)?;
    }

    // 7. Regression (Fix 1): AOT SysWrite on sockets uses MSG_NOSIGNAL (never dies from SIGPIPE).
    // Verify SysWrite returns -32 (-EPIPE) on unconnected TCP, listening TCP, and peer-closed TCP,
    // and -89 (-EDESTADDRREQ) on unbound UDP, with exit code 0 and Tier 0 == ELF64 AOT.
    let sigpipe_rul = format!(
        "\
cap NET
proof 1 rule=region_decl target=0 lo=64 hi=64 witness=u8:plain
proof 2 rule=region_decl target=1 lo=32 hi=32 witness=u8:plain
proof 3 rule=region_decl target=2 lo=16 hi=16 witness=i64:plain
node $af4 = ConstI64 i64x1 const_i64=2
node $tcp = ConstI64 i64x1 const_i64=1
node $udp = ConstI64 i64x1 const_i64=2
node $z = ConstI64 i64x1 const_i64=0
node $one = ConstI64 i64x1 const_i64=1
node $four = ConstI64 i64x1 const_i64=4
node $eight = ConstI64 i64x1 const_i64=8
node $sixteen = ConstI64 i64x1 const_i64=16
node $t50 = ConstI64 i64x1 const_i64=50
{write_v4}

# Unconnected TCP SysWrite -> -32 (-EPIPE); unbound UDP SysWrite -> -89 (-EDESTADDRREQ)
node $u_tcp = SysSocket i64x1 a=$af4 b=$tcp c=$z
node $w_unconn = SysWrite i64x1 a=$u_tcp b=1 c=$z d=$four
node $cl_ut = SysClose i64x1 a=$u_tcp b=0

node $u_udp = SysSocket i64x1 a=$af4 b=$udp c=$z
node $w_udp = SysWrite i64x1 a=$u_udp b=1 c=$z d=$four
node $cl_uu = SysClose i64x1 a=$u_udp b=0

# Listening TCP SysWrite -> -32 (-EPIPE)
node $srv = SysSocket i64x1 a=$af4 b=$tcp c=$z
node $sb = SysBind i64x1 a=$srv b=0 c=$z d=$sixteen
node $sg = SysGetsockname i64x1 a=$srv b=0 c=$z d=$sixteen
node $sl = SysListen i64x1 a=$srv b=$eight
node $w_listen = SysWrite i64x1 a=$srv b=1 c=$z d=$four

# Peer-closed TCP stream: connect -> accept -> client close -> idle sleep -> w1(4) -> sleep -> w2(-32) -> sleep -> w3(-32)
node $cli = SysSocket i64x1 a=$af4 b=$tcp c=$z
node $cn = SysConnect i64x1 a=$cli b=0 c=$z d=$sixteen
node $acc = SysAccept i64x1 a=$srv b=none c=none d=$z
node $cl_cli = SysClose i64x1 a=$cli b=0

node $ep = SysEpollCreate i64x1 a=$z b=0
node $cw1 = CallArg i64x1 a=$one b=$t50
node $slp1 = SysEpollWait i64x1 a=$ep b=2 c=$z
node $w1 = SysWrite i64x1 a=$acc b=1 c=$z d=$four
node $cw2 = CallArg i64x1 a=$one b=$t50
node $slp2 = SysEpollWait i64x1 a=$ep b=2 c=$z
node $w2 = SysWrite i64x1 a=$acc b=1 c=$z d=$four
node $cw3 = CallArg i64x1 a=$one b=$t50
node $slp3 = SysEpollWait i64x1 a=$ep b=2 c=$z
node $w3 = SysWrite i64x1 a=$acc b=1 c=$z d=$four

node $cl1 = SysClose i64x1 a=$acc b=0
node $cl2 = SysClose i64x1 a=$srv b=0
node $cl3 = SysClose i64x1 a=$ep b=0

# Checksum:
# w_unconn(-32) + w_udp(-89) + w_listen(-32) + sb(0) + sg(16) + sl(0) + cn(0)
# + slp1(0) + w1(4) + slp2(0) + w2(-32) + slp3(0) + w3(-32) = -197
node $a1 = Add i64x1 a=$w_unconn b=$w_udp
node $a2 = Add i64x1 a=$w_listen b=$sg
node $a3 = Add i64x1 a=$sb b=$sl
node $a4 = Add i64x1 a=$cn b=$w1
node $a5 = Add i64x1 a=$w2 b=$w3
node $a6 = Add i64x1 a=$slp1 b=$slp2
node $a7 = Add i64x1 a=$slp3 b=$cl1
node $b1 = Add i64x1 a=$a1 b=$a2
node $b2 = Add i64x1 a=$a3 b=$a4
node $b3 = Add i64x1 a=$a5 b=$a6
node $b4 = Add i64x1 a=$b1 b=$b2
node $b5 = Add i64x1 a=$b3 b=$a7
node $out = Add i64x1 a=$b4 b=$b5
output $out
",
        write_v4 = rul_write_ipv4_loopback_zero("sp", 0, 0),
    );
    let sigpipe_prog =
        assemble_rul(&sigpipe_rul).map_err(|e| format!("assemble sigpipe regression: {e}"))?;
    let (code, stdout, stderr, ret) = assert_tier0_eq_aot_io(
        &sigpipe_prog,
        "tcp_write_epipe_no_sigpipe",
        &[],
        &[],
        None,
        None,
    )?;
    assert_eq!(code, 0);
    assert!(stdout.is_empty());
    assert!(stderr.is_empty());
    #[cfg(not(windows))]
    assert_eq!(ret, Some(-197));
    #[cfg(windows)]
    {
        // Winsock2 send() on a peer-closed TCP socket returns WSAECONNRESET (-104) or WSAECONNABORTED (-103)
        // (matching Tier 0 == PE32+ AOT already verified above), so w2 + w3 are each in {-32, -103, -104}.
        let allowed = [-197i64, -268, -269, -339, -340, -341];
        assert!(
            ret.is_some_and(|v| allowed.contains(&v)),
            "unexpected Windows peer-closed TCP SysWrite checksum: {ret:?}"
        );
    }

    // 8. Regression (Fix 2 + #119): SOCK_NONBLOCK TCP SysConnect matches Tier 0 == ELF64 AOT
    // (returns 0 or -EINPROGRESS (-115) on listening loopback depending on how fast the kernel
    // completes the handshake; after `SysEpollWait(EPOLLOUT)` the connection is established,
    // O_NONBLOCK is preserved for subsequent SysRead -> -11, and a bound-but-not-listening TCP
    // target returns -111).
    let nb_connect_rul = format!(
        "\
cap NET|STDIO
proof 1 rule=region_decl target=0 lo=64 hi=64 witness=u8:plain
proof 2 rule=region_decl target=1 lo=64 hi=64 witness=u8:plain
proof 3 rule=region_decl target=2 lo=16 hi=16 witness=i64:plain
node $af4 = ConstI64 i64x1 const_i64=2
node $tcp = ConstI64 i64x1 const_i64=1
node $nb = ConstI64 i64x1 const_i64=2048
node $z = ConstI64 i64x1 const_i64=0
node $one = ConstI64 i64x1 const_i64=1
node $two = ConstI64 i64x1 const_i64=2
node $three = ConstI64 i64x1 const_i64=3
node $four = ConstI64 i64x1 const_i64=4
node $eight = ConstI64 i64x1 const_i64=8
node $sixteen = ConstI64 i64x1 const_i64=16
node $off32 = ConstI64 i64x1 const_i64=32
node $m115 = ConstI64 i64x1 const_i64=-115
node $tok_cli = ConstI64 i64x1 const_i64=77
node $t5000 = ConstI64 i64x1 const_i64=5000
{write_srv}
{write_nolisten}

# Payload 'NBOK' at region1[0..4]
node $c78 = ConstI64 i64x1 const_i64=78
node $u78 = Cast u8x1 a=$c78
node $p0 = RegionStore u8x1 a=1 b=$z c=$u78
node $c66 = ConstI64 i64x1 const_i64=66
node $u66 = Cast u8x1 a=$c66
node $p1 = RegionStore u8x1 a=1 b=$one c=$u66
node $c79 = ConstI64 i64x1 const_i64=79
node $u79 = Cast u8x1 a=$c79
node $p2 = RegionStore u8x1 a=1 b=$two c=$u79
node $c75 = ConstI64 i64x1 const_i64=75
node $u75 = Cast u8x1 a=$c75
node $p3 = RegionStore u8x1 a=1 b=$three c=$u75

# Server 1: listening TCP socket
node $srv = SysSocket i64x1 a=$af4 b=$tcp c=$z
node $sb = SysBind i64x1 a=$srv b=0 c=$z d=$sixteen
node $sg = SysGetsockname i64x1 a=$srv b=0 c=$z d=$sixteen
node $sl = SysListen i64x1 a=$srv b=$eight

# Server 2: bound-only (not listening) TCP socket
node $nl = SysSocket i64x1 a=$af4 b=$tcp c=$z
node $nlb = SysBind i64x1 a=$nl b=0 c=$off32 d=$sixteen
node $nlg = SysGetsockname i64x1 a=$nl b=0 c=$off32 d=$sixteen

# Non-blocking client 1 connects to listening server -> MUST return 0 in both tiers!
node $cli = SysSocket i64x1 a=$af4 b=$tcp c=$nb
node $cn_raw = SysConnect i64x1 a=$cli b=0 c=$z d=$sixteen
# #119: a SOCK_NONBLOCK connect never blocks: it returns 0 (handshake already done) or -115.
# Normalize the set (0 or -115) to 0 (anything else stays non-zero) so Tier 0 == AOT is deterministic.
node $bad_init = LocalSet i64x1 a=0 b=$one
node $is_c0 = CmpEq maskx1 a=$cn_raw b=$z
node $if_c0 = If i64x1 a=$is_c0 b=0
node $ok_c0 = LocalSet i64x1 a=0 b=$z
node $end_c0 = End i64x1 a=0 b=0
node $is_c115 = CmpEq maskx1 a=$cn_raw b=$m115
node $if_c115 = If i64x1 a=$is_c115 b=0
node $ok_c115 = LocalSet i64x1 a=0 b=$z
node $end_c115 = End i64x1 a=0 b=0
node $cn_ok = LocalGet i64x1 a=0 b=0
# Wait (bounded) for EPOLLOUT: the handshake is complete afterwards in both tiers.
node $ep = SysEpollCreate i64x1 a=$z b=0
node $ca_ep = CallArg i64x1 a=$four b=$tok_cli
node $ep_add = SysEpollCtl i64x1 a=$ep b=$one c=$cli
node $ca_ew = CallArg i64x1 a=$one b=$t5000
node $ep_n = SysEpollWait i64x1 a=$ep b=2 c=$z
node $ep_ev = RegionLoad i64x1 a=2 b=$z
node $acc = SysAccept i64x1 a=$srv b=none c=none d=$z
# Client socket MUST remain non-blocking -> SysRead when idle returns -11 (-EAGAIN)!
node $rd_eagain = SysRead i64x1 a=$cli b=1 c=$off32 d=$four
# Exchange 'NBOK' over the connected non-blocking client and echo to stdout
node $wr = SysWrite i64x1 a=$cli b=1 c=$z d=$four
node $rd = SysRead i64x1 a=$acc b=1 c=$off32 d=$four
node $echo = SysWrite i64x1 a=$one b=1 c=$off32 d=$rd

# Non-blocking client 2 connects to bound-not-listening socket -> MUST return -111 (-ECONNREFUSED)!
node $cli2 = SysSocket i64x1 a=$af4 b=$tcp c=$nb
node $cn_ref_raw = SysConnect i64x1 a=$cli2 b=0 c=$off32 d=$sixteen
# #119: Linux may report the loopback RST immediately (-111) or after the handshake attempt
# (-115 with the error pending); both are valid non-blocking results. Normalize to -111.
node $m111 = ConstI64 i64x1 const_i64=-111
node $rf_init = LocalSet i64x1 a=1 b=$cn_ref_raw
node $is_rf115 = CmpEq maskx1 a=$cn_ref_raw b=$m115
node $if_rf115 = If i64x1 a=$is_rf115 b=0
node $rf_set = LocalSet i64x1 a=1 b=$m111
node $end_rf115 = End i64x1 a=0 b=0
node $cn_ref = LocalGet i64x1 a=1 b=0

node $cl1 = SysClose i64x1 a=$cli b=0
node $cl2 = SysClose i64x1 a=$acc b=0
node $cl3 = SysClose i64x1 a=$srv b=0
node $cl4 = SysClose i64x1 a=$cli2 b=0
node $cl5 = SysClose i64x1 a=$nl b=0
node $cl6 = SysClose i64x1 a=$ep b=0

# Checksum: cn_ok(0) + rd_eagain(-11) + wr(4) + rd(4) + echo(4) + cn_ref(-111)
#   + (ep_n(1) - 1)(0) + (ep_ev(4) - 4)(0) = -110
node $ep_n_m1 = Sub i64x1 a=$ep_n b=$one
node $ep_ev_m4 = Sub i64x1 a=$ep_ev b=$four
node $s1 = Add i64x1 a=$cn_ok b=$rd_eagain
node $s2 = Add i64x1 a=$wr b=$rd
node $s3 = Add i64x1 a=$echo b=$cn_ref
node $s4 = Add i64x1 a=$s1 b=$s2
node $s5 = Add i64x1 a=$ep_n_m1 b=$ep_ev_m4
node $s6 = Add i64x1 a=$s4 b=$s3
node $out = Add i64x1 a=$s6 b=$s5
output $out
",
        write_srv = rul_write_ipv4_loopback_zero("nbs", 0, 0),
        write_nolisten = rul_write_ipv4_loopback_zero("nbn", 0, 32),
    );
    let nb_connect_prog =
        assemble_rul(&nb_connect_rul).map_err(|e| format!("assemble nb connect: {e}"))?;
    let (code, stdout, stderr, ret) = assert_tier0_eq_aot_io(
        &nb_connect_prog,
        "tcp_nonblocking_connect",
        &[],
        &[],
        None,
        None,
    )?;
    assert_eq!(code, 0);
    assert_eq!(stdout, b"NBOK");
    assert!(stderr.is_empty());
    assert_eq!(ret, Some(-110));

    Ok(())
}

/// #119 regression: `SysConnect` on a `SOCK_NONBLOCK` socket must return `-EINPROGRESS` (-115)
/// immediately instead of blocking, in Tier 0 and in the ELF64 AOT backend.
///
/// The listener uses `backlog = 0` and never accepts, so once its accept queue is full the kernel
/// drops further SYNs and a non-blocking `connect` can only report `-115`. This is deterministic
/// and independent of any external route (no TEST-NET addresses). Before the fix the AOT binary
/// sat in `poll(-1)` for the whole SYN retransmission window (minutes).
#[test]
fn test_v07_nonblocking_connect_in_progress_does_not_block_issue_119() -> Result<(), String> {
    let rul = format!(
        "\
cap NET
proof 1 rule=region_decl target=0 lo=32 hi=32 witness=u8:plain
node $af4 = ConstI64 i64x1 const_i64=2
node $tcp = ConstI64 i64x1 const_i64=1
node $nb = ConstI64 i64x1 const_i64=2048
node $z = ConstI64 i64x1 const_i64=0
node $sixteen = ConstI64 i64x1 const_i64=16
{write_srv}
node $srv = SysSocket i64x1 a=$af4 b=$tcp c=$z
node $sb = SysBind i64x1 a=$srv b=0 c=$z d=$sixteen
node $sg = SysGetsockname i64x1 a=$srv b=0 c=$z d=$sixteen
node $sl = SysListen i64x1 a=$srv b=$z
node $c1 = SysSocket i64x1 a=$af4 b=$tcp c=$nb
node $k1 = SysConnect i64x1 a=$c1 b=0 c=$z d=$sixteen
node $c2 = SysSocket i64x1 a=$af4 b=$tcp c=$nb
node $k2 = SysConnect i64x1 a=$c2 b=0 c=$z d=$sixteen
node $c3 = SysSocket i64x1 a=$af4 b=$tcp c=$nb
node $k3 = SysConnect i64x1 a=$c3 b=0 c=$z d=$sixteen
node $c4 = SysSocket i64x1 a=$af4 b=$tcp c=$nb
node $k4 = SysConnect i64x1 a=$c4 b=0 c=$z d=$sixteen
node $x1 = SysClose i64x1 a=$c1 b=0
node $x2 = SysClose i64x1 a=$c2 b=0
node $x3 = SysClose i64x1 a=$c3 b=0
node $x4 = SysClose i64x1 a=$c4 b=0
node $x5 = SysClose i64x1 a=$srv b=0
output $k4
",
        write_srv = rul_write_ipv4_loopback_zero("nbs", 0, 0),
    );
    let prog = assemble_rul(&rul).map_err(|e| format!("assemble issue_119: {e}"))?;
    let started = std::time::Instant::now();
    let (code, _stdout, stderr, ret) =
        assert_tier0_eq_aot_io(&prog, "issue_119_nonblock_connect", &[], &[], None, None)?;
    let elapsed = started.elapsed();
    assert_eq!(code, 0);
    assert!(stderr.is_empty());
    assert_eq!(ret, Some(-115), "full accept queue must yield -EINPROGRESS");
    // Tier 0 + AOT compile + AOT run together; a blocking connect needs minutes, so this bound
    // catches a regression without being sensitive to a loaded CI machine.
    assert!(
        elapsed < std::time::Duration::from_secs(10),
        "non-blocking connect must not block (took {elapsed:?})"
    );
    Ok(())
}

/// Builds a Tier 0 program around one non-blocking client connect (#119).
///
/// `target` is either a live listener (`"live"`) or loopback TCP port 1 where nothing listens
/// (`"dead"`, connection refused). `tail` runs after the client was registered for
/// `EPOLLOUT` with a bounded `SysEpollWait`; it may use `$cn` (first connect result), `$ep_n`
/// (number of ready events), `$ep_ev` (first event mask) and `$cli`, and must define `$res`.
fn nb_connect_tier0_program(target: &str, tail: &str, wait: bool) -> String {
    let setup = if target == "live" {
        "\
node $srv = SysSocket i64x1 a=$af4 b=$tcp c=$z
node $sb = SysBind i64x1 a=$srv b=0 c=$z d=$sixteen
node $sg = SysGetsockname i64x1 a=$srv b=0 c=$z d=$sixteen
node $sl = SysListen i64x1 a=$srv b=$eight
"
    } else {
        // TCP port 1 (tcpmux): nothing listens there, and it is below every ephemeral range, so a
        // parallel test cannot bind it between "close" and "connect" (a closed ephemeral port can
        // be reused by another test's listener, which turned the refusal into a success).
        "\
node $dp2 = ConstI64 i64x1 const_i64=2
node $dp3 = ConstI64 i64x1 const_i64=3
node $dz8 = Cast u8x1 a=$z
node $do8 = Cast u8x1 a=$one
node $dport_hi = RegionStore u8x1 a=0 b=$dp2 c=$dz8
node $dport_lo = RegionStore u8x1 a=0 b=$dp3 c=$do8
"
    };
    let wait_nodes = if wait {
        "\
node $ca_ew = CallArg i64x1 a=$one b=$t5000
node $ep_n = SysEpollWait i64x1 a=$ep b=1 c=$z
node $ep_ev = RegionLoad i64x1 a=1 b=$z
"
    } else {
        ""
    };
    format!(
        "\
cap NET
proof 1 rule=region_decl target=0 lo=32 hi=32 witness=u8:plain
proof 2 rule=region_decl target=1 lo=16 hi=16 witness=i64:plain
node $af4 = ConstI64 i64x1 const_i64=2
node $tcp = ConstI64 i64x1 const_i64=1
node $nb = ConstI64 i64x1 const_i64=2048
node $z = ConstI64 i64x1 const_i64=0
node $one = ConstI64 i64x1 const_i64=1
node $four = ConstI64 i64x1 const_i64=4
node $eight = ConstI64 i64x1 const_i64=8
node $sixteen = ConstI64 i64x1 const_i64=16
node $tok = ConstI64 i64x1 const_i64=77
node $t5000 = ConstI64 i64x1 const_i64=5000
{write_addr}
{setup}
node $cli = SysSocket i64x1 a=$af4 b=$tcp c=$nb
node $cn = SysConnect i64x1 a=$cli b=0 c=$z d=$sixteen
node $ep = SysEpollCreate i64x1 a=$z b=0
node $ca_ep = CallArg i64x1 a=$four b=$tok
node $ep_add = SysEpollCtl i64x1 a=$ep b=$one c=$cli
{wait_nodes}{tail}
node $x_ep = SysClose i64x1 a=$ep b=0
node $x_cli = SysClose i64x1 a=$cli b=0
output $res
",
        write_addr = rul_write_ipv4_loopback_zero("nba", 0, 0),
    )
}

fn run_nb_connect_tier0(target: &str, tail: &str, tag: &str) -> Result<i64, String> {
    run_nb_connect_tier0_opt(target, tail, tag, true)
}

fn run_nb_connect_tier0_opt(
    target: &str,
    tail: &str,
    tag: &str,
    wait: bool,
) -> Result<i64, String> {
    let prog = assemble_rul(&nb_connect_tier0_program(target, tail, wait))
        .map_err(|e| format!("{tag}: assemble: {e}"))?;
    let started = std::time::Instant::now();
    let out = execute_tier0_with_io(
        &prog,
        &[],
        &Tier0IoEnv {
            args: &[],
            stdin: &[],
            cwd: None,
        },
    )
    .map_err(|e| format!("{tag}: Tier 0 failed: {e}"))?;
    let elapsed = started.elapsed();
    if elapsed >= std::time::Duration::from_secs(10) {
        return Err(format!("{tag}: took {elapsed:?}, connect must not block"));
    }
    let rep = out.report.ok_or_else(|| format!("{tag}: no report"))?;
    scalar_i64_of(&rep.output)
}

/// #119 Tier 0 state machine: `SOCK_NONBLOCK` connect returns -115, completion is reported via
/// `EPOLLOUT`, failure via `EPOLLERR|EPOLLHUP`, and the follow-up syscalls behave like Linux.
#[test]
fn test_v07_tier0_nonblocking_connect_state_machine_issue_119() -> Result<(), String> {
    // The first connect never blocks and reports -EINPROGRESS (-115).
    assert_eq!(
        run_nb_connect_tier0("live", "node $res = Add i64x1 a=$cn b=$z\n", "first")?,
        -115
    );
    // Completion: exactly one ready event, EPOLLOUT (4).
    assert_eq!(
        run_nb_connect_tier0(
            "live",
            "node $n1 = Sub i64x1 a=$ep_n b=$one\nnode $res = Add i64x1 a=$n1 b=$ep_ev\n",
            "epollout",
        )?,
        4
    );
    // The first connect after completion returns 0, the next one -EISCONN (-106).
    assert_eq!(
        run_nb_connect_tier0(
            "live",
            "node $c2 = SysConnect i64x1 a=$cli b=0 c=$z d=$sixteen\nnode $res = Add i64x1 a=$c2 b=$z\n",
            "post_complete_connect",
        )?,
        0
    );
    assert_eq!(
        run_nb_connect_tier0(
            "live",
            "node $c2 = SysConnect i64x1 a=$cli b=0 c=$z d=$sixteen\nnode $c3 = SysConnect i64x1 a=$cli b=0 c=$z d=$sixteen\nnode $res = Add i64x1 a=$c3 b=$z\n",
            "eisconn",
        )?,
        -106
    );
    // The connected socket is writable, and getsockname does not block or fail.
    assert_eq!(
        run_nb_connect_tier0(
            "live",
            "node $pl = ConstI64 i64x1 const_i64=0\nnode $w = SysWrite i64x1 a=$cli b=0 c=$z d=$four\nnode $res = Add i64x1 a=$w b=$z\n",
            "write_after_connect",
        )?,
        4
    );
    assert_eq!(
        run_nb_connect_tier0(
            "live",
            "node $gs = SysGetsockname i64x1 a=$cli b=0 c=$z d=$sixteen\nnode $res = Add i64x1 a=$gs b=$z\n",
            "getsockname_after_connect",
        )?,
        16 // sockaddr_in length
    );
    // Refused connection: -115 first, then EPOLLERR|EPOLLHUP (+EPOLLOUT when requested) = 28.
    assert_eq!(
        run_nb_connect_tier0(
            "dead",
            "node $res = Add i64x1 a=$ep_ev b=$z\n",
            "refused_events"
        )?,
        28
    );
    // ... and the next connect reports the saved error once (-ECONNREFUSED = -111).
    assert_eq!(
        run_nb_connect_tier0(
            "dead",
            "node $c2 = SysConnect i64x1 a=$cli b=0 c=$z d=$sixteen\nnode $res = Add i64x1 a=$c2 b=$z\n",
            "refused_errno",
        )?,
        -111
    );
    // A second connect while the first is still pending is -EALREADY (-114); on a fast loopback
    // the handshake may already be done, in which case it is the post-completion 0.
    let again = run_nb_connect_tier0_opt(
        "live",
        "node $c2 = SysConnect i64x1 a=$cli b=0 c=$z d=$sixteen\nnode $res = Add i64x1 a=$c2 b=$z\n",
        "ealready",
        false,
    )?;
    assert!(
        again == -114 || again == 0,
        "unexpected second connect result {again}"
    );
    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "comprehensive AC-3 Tier 0 == ELF64 AOT tests for epoll multiplexing, event validation, DEL/MOD, peer close, register preservation, and OOB trap"
)]
fn test_v07_epoll_multiplexing_tier0_vs_aot() -> Result<(), String> {
    // 1. Epoll argument/mask/FD validation errors across Tier 0 == ELF64 AOT.
    let dir_t0 = unique_test_dir("ep_err_t0");
    let dir_aot = unique_test_dir("ep_err_aot");
    std::fs::write(dir_t0.join("e.txt"), b"x").map_err(|e| e.to_string())?;
    std::fs::write(dir_aot.join("e.txt"), b"x").map_err(|e| e.to_string())?;

    let epoll_err_rul = "\
cap NET|FS_READ
proof 1 rule=region_decl target=0 lo=32 hi=32 witness=u8:plain
proof 2 rule=region_decl target=1 lo=64 hi=64 witness=i64:plain
node $z = ConstI64 i64x1 const_i64=0
node $one = ConstI64 i64x1 const_i64=1
node $two = ConstI64 i64x1 const_i64=2
node $three = ConstI64 i64x1 const_i64=3
node $four = ConstI64 i64x1 const_i64=4
node $five = ConstI64 i64x1 const_i64=5
node $neg1 = ConstI64 i64x1 const_i64=-1
node $fd99 = ConstI64 i64x1 const_i64=99
node $max_bad = ConstI64 i64x1 const_i64=1025
node $epollet = ConstI64 i64x1 const_i64=2147483648
node $atcwd = ConstI64 i64x1 const_i64=-100
node $tok = ConstI64 i64x1 const_i64=42

# Path 'e.txt' in region0[0..5]
node $ce = ConstI64 i64x1 const_i64=101
node $ue = Cast u8x1 a=$ce
node $s0 = RegionStore u8x1 a=0 b=$z c=$ue
node $cd = ConstI64 i64x1 const_i64=46
node $ud = Cast u8x1 a=$cd
node $s1 = RegionStore u8x1 a=0 b=$one c=$ud
node $ct = ConstI64 i64x1 const_i64=116
node $ut = Cast u8x1 a=$ct
node $s2 = RegionStore u8x1 a=0 b=$two c=$ut
node $cx = ConstI64 i64x1 const_i64=120
node $ux = Cast u8x1 a=$cx
node $s3 = RegionStore u8x1 a=0 b=$three c=$ux
node $s4 = RegionStore u8x1 a=0 b=$four c=$ut

node $ca_open = CallArg i64x1 a=$z b=$five c=$z d=$z
node $file_fd = SysOpenAt i64x1 a=$atcwd b=0
node $sock = SysSocket i64x1 a=$two b=$one c=$z
node $ep = SysEpollCreate i64x1 a=$z b=0
node $ep_badflag = SysEpollCreate i64x1 a=$one b=0

# Invalid epfd: -1 (-9), 99 (-9), stdout 1 (-22), file_fd (-22), sock (-22)
node $ca1 = CallArg i64x1 a=$one b=$tok
node $e_ep_neg = SysEpollCtl i64x1 a=$neg1 b=$one c=$sock
node $ca2 = CallArg i64x1 a=$one b=$tok
node $e_ep_99 = SysEpollCtl i64x1 a=$fd99 b=$one c=$sock
node $ca3 = CallArg i64x1 a=$one b=$tok
node $e_ep_1 = SysEpollCtl i64x1 a=$one b=$one c=$sock
node $ca4 = CallArg i64x1 a=$one b=$tok
node $e_ep_file = SysEpollCtl i64x1 a=$file_fd b=$one c=$sock
node $ca5 = CallArg i64x1 a=$one b=$tok
node $e_ep_sock = SysEpollCtl i64x1 a=$sock b=$one c=$sock

# Invalid target fd: self ep (-22), stdout 1 (-22), file_fd (-22), -1 (-9), 99 (-9)
node $ca6 = CallArg i64x1 a=$one b=$tok
node $e_fd_self = SysEpollCtl i64x1 a=$ep b=$one c=$ep
node $ca7 = CallArg i64x1 a=$one b=$tok
node $e_fd_1 = SysEpollCtl i64x1 a=$ep b=$one c=$one
node $ca8 = CallArg i64x1 a=$one b=$tok
node $e_fd_file = SysEpollCtl i64x1 a=$ep b=$one c=$file_fd
node $ca9 = CallArg i64x1 a=$one b=$tok
node $e_fd_neg = SysEpollCtl i64x1 a=$ep b=$one c=$neg1
node $ca10 = CallArg i64x1 a=$one b=$tok
node $e_fd_99 = SysEpollCtl i64x1 a=$ep b=$one c=$fd99

# Unsupported event bits: EPOLLPRI(2) -> -22, EPOLLET(0x80000000) -> -22, invalid op=99 -> -22
node $ca11 = CallArg i64x1 a=$two b=$tok
node $e_ev_out = SysEpollCtl i64x1 a=$ep b=$one c=$sock
node $ca12 = CallArg i64x1 a=$epollet b=$tok
node $e_ev_et = SysEpollCtl i64x1 a=$ep b=$one c=$sock
node $ca13 = CallArg i64x1 a=$one b=$tok
node $e_op_bad = SysEpollCtl i64x1 a=$ep b=$fd99 c=$sock

# DEL / MOD before ADD -> -2 (-ENOENT); duplicate ADD -> -17 (-EEXIST)
node $ca14 = CallArg i64x1 a=$z b=$z
node $e_del_miss = SysEpollCtl i64x1 a=$ep b=$two c=$sock
node $ca15 = CallArg i64x1 a=$one b=$tok
node $e_mod_miss = SysEpollCtl i64x1 a=$ep b=$three c=$sock
node $ca16 = CallArg i64x1 a=$one b=$tok
node $add_ok = SysEpollCtl i64x1 a=$ep b=$one c=$sock
node $ca17 = CallArg i64x1 a=$one b=$tok
node $e_add_dup = SysEpollCtl i64x1 a=$ep b=$one c=$sock

# SysEpollWait max_events validation: 0 -> -22, -1 -> -22, 1025 -> -22; non-epoll epfd -> -22; unalloc -> -9
node $cw1 = CallArg i64x1 a=$z b=$z
node $w_m0 = SysEpollWait i64x1 a=$ep b=1 c=$z
node $cw2 = CallArg i64x1 a=$neg1 b=$z
node $w_mn = SysEpollWait i64x1 a=$ep b=1 c=$z
node $cw3 = CallArg i64x1 a=$max_bad b=$z
node $w_mhi = SysEpollWait i64x1 a=$ep b=1 c=$z
node $cw4 = CallArg i64x1 a=$one b=$z
node $w_sock = SysEpollWait i64x1 a=$sock b=1 c=$z
node $cw5 = CallArg i64x1 a=$one b=$z
node $w_99 = SysEpollWait i64x1 a=$fd99 b=1 c=$z

node $cl1 = SysClose i64x1 a=$ep b=0
node $cl2 = SysClose i64x1 a=$sock b=0
node $cl3 = SysClose i64x1 a=$file_fd b=0

node $p0 = Add i64x1 a=$ep_badflag b=$e_ep_neg
node $p1 = Add i64x1 a=$e_ep_99 b=$e_ep_1
node $p2 = Add i64x1 a=$e_ep_file b=$e_ep_sock
node $p3 = Add i64x1 a=$e_fd_self b=$e_fd_1
node $p4 = Add i64x1 a=$e_fd_file b=$e_fd_neg
node $p5 = Add i64x1 a=$e_fd_99 b=$e_ev_out
node $p6 = Add i64x1 a=$e_ev_et b=$e_op_bad
node $p7 = Add i64x1 a=$e_del_miss b=$e_mod_miss
node $p8 = Add i64x1 a=$add_ok b=$e_add_dup
node $p9 = Add i64x1 a=$w_m0 b=$w_mn
node $p10 = Add i64x1 a=$w_mhi b=$w_sock
node $p11 = Add i64x1 a=$w_99 b=$p0
node $q0 = Add i64x1 a=$p1 b=$p2
node $q1 = Add i64x1 a=$p3 b=$p4
node $q2 = Add i64x1 a=$p5 b=$p6
node $q3 = Add i64x1 a=$p7 b=$p8
node $q4 = Add i64x1 a=$p9 b=$p10
node $q5 = Add i64x1 a=$q0 b=$q1
node $q6 = Add i64x1 a=$q2 b=$q3
node $q7 = Add i64x1 a=$q4 b=$p11
node $q8 = Add i64x1 a=$q5 b=$q6
node $out = Add i64x1 a=$q7 b=$q8
output $out
";
    let epoll_err_prog =
        assemble_rul(epoll_err_rul).map_err(|e| format!("assemble ep err: {e}"))?;
    let (_, _, _, err_sum) = assert_tier0_eq_aot_io(
        &epoll_err_prog,
        "epoll_validation",
        &[],
        &[],
        Some(&dir_t0),
        Some(&dir_aot),
    )?;
    // 14 * (-22) + 5 * (-9) + 2 * (-2) + 0 + (-17) = -374.
    assert_eq!(err_sum, Some(-374));
    let _ = std::fs::remove_dir_all(&dir_t0);
    let _ = std::fs::remove_dir_all(&dir_aot);

    // 2. Full multi-socket epoll multiplexing (idle timeout=0 -> 0; simultaneous TCP connect + UDP packet
    // -> sorted (token, events) set equality across Tier 0 == ELF64 AOT; EPOLL_CTL_MOD token update;
    // TCP write readiness; peer close readiness -> EOF 0; EPOLL_CTL_DEL stops further wakeups).
    // Plus 12 live I64 + 4 live F64 values inside Func mode proving GPR/XMM preservation across epoll!
    // Executed both with `max_events=8` (combined delivery) and `max_events=1` (forced 1+1 split
    // delivery, matching Darwin XNU `lo0` asynchronous loopback) to prove `EPOLL_CTL_MOD(events=0)`
    // prevents duplicate level-triggered wakeups of the first socket.
    let build_epoll_mux_rul = |both_max_events: &str| {
        format!(
            "\
cap NET|STDIO|DIVERGE
proof 1 rule=region_decl target=0 lo=128 hi=128 witness=u8:plain
proof 2 rule=region_decl target=1 lo=128 hi=128 witness=u8:plain
proof 3 rule=region_decl target=2 lo=64 hi=64 witness=i64:plain
proof 4 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 5 rule=func_region_effect func=0 slot=0 pre=owned post=owned
proof 6 rule=func_region_effect func=0 slot=1 pre=owned post=owned
proof 7 rule=func_region_effect func=0 slot=2 pre=owned post=owned

node $f0 = Func i64x1 a=0 b=0
node $af4 = ConstI64 i64x1 const_i64=2
node $tcp = ConstI64 i64x1 const_i64=1
node $udp = ConstI64 i64x1 const_i64=2
node $nb = ConstI64 i64x1 const_i64=2048
node $z = ConstI64 i64x1 const_i64=0
node $one = ConstI64 i64x1 const_i64=1
node $two = ConstI64 i64x1 const_i64=2
node $three = ConstI64 i64x1 const_i64=3
node $eight = ConstI64 i64x1 const_i64=8
node $sixteen = ConstI64 i64x1 const_i64=16
node $off32 = ConstI64 i64x1 const_i64=32
node $t2000 = ConstI64 i64x1 const_i64=2000
node $tok_tcp = ConstI64 i64x1 const_i64=1001
node $tok_udp = ConstI64 i64x1 const_i64=2002
node $tok_conn1 = ConstI64 i64x1 const_i64=3003
node $tok_conn2 = ConstI64 i64x1 const_i64=3030

# 10 live I64 + 4 live F64 values kept alive across EVERY socket & epoll syscall!
node $k7 = ConstI64 i64x1 const_i64=7
node $k13 = ConstI64 i64x1 const_i64=13
node $lv1 = Add i64x1 a=$k7 b=$one
node $lv2 = Add i64x1 a=$lv1 b=$k13
node $lv3 = Add i64x1 a=$lv2 b=$k7
node $lv4 = Add i64x1 a=$lv3 b=$k13
node $lv5 = Add i64x1 a=$lv4 b=$k7
node $lv6 = Add i64x1 a=$lv5 b=$k13
node $lv7 = Add i64x1 a=$lv6 b=$k7
node $lv8 = Add i64x1 a=$lv7 b=$k13
node $lv9 = Add i64x1 a=$lv8 b=$k7
node $lv10 = Add i64x1 a=$lv9 b=$k13
node $fa = ConstF64 f64x1 const=1.5
node $fb = ConstF64 f64x1 const=2.5
node $fc = Add f64x1 a=$fa b=$fb
node $fd_f = Mul f64x1 a=$fc b=$fb

{write_tcp}
{write_udp}

# Payload 'OK' at buf[0..2]
node $c79 = ConstI64 i64x1 const_i64=79
node $u79 = Cast u8x1 a=$c79
node $sb0 = RegionStore u8x1 a=1 b=$z c=$u79
node $c75 = ConstI64 i64x1 const_i64=75
node $u75 = Cast u8x1 a=$c75
node $sb1 = RegionStore u8x1 a=1 b=$one c=$u75

# Set up non-blocking TCP listener + non-blocking UDP server + epoll
node $lsock = SysSocket i64x1 a=$af4 b=$tcp c=$nb
node $lb = SysBind i64x1 a=$lsock b=0 c=$z d=$sixteen
node $lg = SysGetsockname i64x1 a=$lsock b=0 c=$z d=$sixteen
node $ll = SysListen i64x1 a=$lsock b=$eight

node $usock = SysSocket i64x1 a=$af4 b=$udp c=$nb
node $ub = SysBind i64x1 a=$usock b=0 c=$off32 d=$sixteen
node $ug = SysGetsockname i64x1 a=$usock b=0 c=$off32 d=$sixteen

node $ep = SysEpollCreate i64x1 a=$z b=0
node $ca_a1 = CallArg i64x1 a=$one b=$tok_tcp
node $r_a1 = SysEpollCtl i64x1 a=$ep b=$one c=$lsock
node $ca_a2 = CallArg i64x1 a=$one b=$tok_udp
node $r_a2 = SysEpollCtl i64x1 a=$ep b=$one c=$usock

# Step A: Idle poll with timeout_ms=0 must return 0
node $cw_idle = CallArg i64x1 a=$eight b=$z
node $n_idle = SysEpollWait i64x1 a=$ep b=2 c=$z

# Step B: Trigger BOTH sockets (TCP client connect + UDP client sendto)
node $tcli = SysSocket i64x1 a=$af4 b=$tcp c=$z
node $tcn = SysConnect i64x1 a=$tcli b=0 c=$z d=$sixteen
node $ucli = SysSocket i64x1 a=$af4 b=$udp c=$z
node $ca_us1 = CallArg i64x1 a=0 b=$off32 c=$sixteen
node $us1 = SysSendTo i64x1 a=$ucli b=1 c=$z d=$two

# Poll epoll until both events arrive (handles split 1+1 or combined 2 delivery deterministically).
# Silence each collected level-triggered socket via EPOLL_CTL_MOD(events=0) so iteration 2 waits
# for the remaining socket instead of re-firing the first socket before XNU lo0 delivers the other.
# Store received (ev, tok) pairs into region2[16..20] and sort by token so Tier 0 == AOT checks
# the exact sorted set `[(1001, 1), (2002, 1)]`!
node $got_cnt_init = LocalSet i64x1 a=0 b=$z
node $lp = Loop i64x1 a=0 b=0
node $cw_both = CallArg i64x1 a={both_max_events} b=$t2000
node $n_both = SysEpollWait i64x1 a=$ep b=2 c=$z
node $cur_cnt = LocalGet i64x1 a=0 b=0
node $has1 = CmpGt maskx1 a=$n_both b=$z
node $if1 = If i64x1 a=$has1 b=0
node $ev0_e = RegionLoad i64x1 a=2 b=$z
node $ev0_t = RegionLoad i64x1 a=2 b=$one
node $c0_2 = Add i64x1 a=$cur_cnt b=$cur_cnt
node $dst0_e = Add i64x1 a=$sixteen b=$c0_2
node $dst0_t = Add i64x1 a=$dst0_e b=$one
node $st0_e = RegionStore i64x1 a=2 b=$dst0_e c=$ev0_e
node $st0_t = RegionStore i64x1 a=2 b=$dst0_t c=$ev0_t
node $is_t0 = CmpEq maskx1 a=$ev0_t b=$tok_tcp
node $if_s0 = If i64x1 a=$is_t0 b=0
node $ca_s0t = CallArg i64x1 a=$z b=$tok_tcp
node $r_s0t = SysEpollCtl i64x1 a=$ep b=$three c=$lsock
node $el_s0 = Else i64x1 a=0 b=0
node $ca_s0u = CallArg i64x1 a=$z b=$tok_udp
node $r_s0u = SysEpollCtl i64x1 a=$ep b=$three c=$usock
node $end_s0 = End i64x1 a=0 b=0
node $cnt1 = Add i64x1 a=$cur_cnt b=$one
node $set_c1 = LocalSet i64x1 a=0 b=$cnt1
node $is_two = CmpEq maskx1 a=$n_both b=$two
node $if2 = If i64x1 a=$is_two b=0
node $ev1_e = RegionLoad i64x1 a=2 b=$two
node $ev1_t = RegionLoad i64x1 a=2 b=$three
node $c1_2 = Add i64x1 a=$cnt1 b=$cnt1
node $dst1_e = Add i64x1 a=$sixteen b=$c1_2
node $dst1_t = Add i64x1 a=$dst1_e b=$one
node $st1_e = RegionStore i64x1 a=2 b=$dst1_e c=$ev1_e
node $st1_t = RegionStore i64x1 a=2 b=$dst1_t c=$ev1_t
node $is_t1 = CmpEq maskx1 a=$ev1_t b=$tok_tcp
node $if_s1 = If i64x1 a=$is_t1 b=0
node $ca_s1t = CallArg i64x1 a=$z b=$tok_tcp
node $r_s1t = SysEpollCtl i64x1 a=$ep b=$three c=$lsock
node $el_s1 = Else i64x1 a=0 b=0
node $ca_s1u = CallArg i64x1 a=$z b=$tok_udp
node $r_s1u = SysEpollCtl i64x1 a=$ep b=$three c=$usock
node $end_s1 = End i64x1 a=0 b=0
node $cnt2 = Add i64x1 a=$cnt1 b=$one
node $set_c2 = LocalSet i64x1 a=0 b=$cnt2
node $end_if2 = End i64x1 a=0 b=0
node $end_if1 = End i64x1 a=0 b=0
node $after_cnt = LocalGet i64x1 a=0 b=0
node $need_more = CmpLt maskx1 a=$after_cnt b=$two
node $br_more = BrIf i64x1 a=$need_more b=0
node $end_lp = End i64x1 a=0 b=0
node $final_cnt = LocalGet i64x1 a=0 b=0

# Sort the 2 collected (ev, tok) pairs at region2[16..20] by token ascending
node $i17 = ConstI64 i64x1 const_i64=17
node $i18 = ConstI64 i64x1 const_i64=18
node $i19 = ConstI64 i64x1 const_i64=19
node $re0 = RegionLoad i64x1 a=2 b=$sixteen
node $rt0 = RegionLoad i64x1 a=2 b=$i17
node $re1 = RegionLoad i64x1 a=2 b=$i18
node $rt1 = RegionLoad i64x1 a=2 b=$i19
node $need_swap = CmpGt maskx1 a=$rt0 b=$rt1
node $if_sw = If i64x1 a=$need_swap b=0
node $sw0 = RegionStore i64x1 a=2 b=$sixteen c=$re1
node $sw1 = RegionStore i64x1 a=2 b=$i17 c=$rt1
node $sw2 = RegionStore i64x1 a=2 b=$i18 c=$re0
node $sw3 = RegionStore i64x1 a=2 b=$i19 c=$rt0
node $end_sw = End i64x1 a=0 b=0
node $se0 = RegionLoad i64x1 a=2 b=$sixteen
node $st0 = RegionLoad i64x1 a=2 b=$i17
node $se1 = RegionLoad i64x1 a=2 b=$i18
node $st1 = RegionLoad i64x1 a=2 b=$i19
# Weighted order-sensitive checksum of sorted pairs: st0*1 + se0*10 + st1*100 + se1*1000
node $k10 = ConstI64 i64x1 const_i64=10
node $k100 = ConstI64 i64x1 const_i64=100
node $k1000 = ConstI64 i64x1 const_i64=1000
node $w_se0 = Mul i64x1 a=$se0 b=$k10
node $w_st1 = Mul i64x1 a=$st1 b=$k100
node $w_se1 = Mul i64x1 a=$se1 b=$k1000
node $sp1 = Add i64x1 a=$st0 b=$w_se0
node $sp2 = Add i64x1 a=$w_st1 b=$w_se1
node $sorted_pairs_sig = Add i64x1 a=$sp1 b=$sp2

# Drain UDP packet and accept TCP connection
node $ca_ur1 = CallArg i64x1 a=none b=none c=none
node $ur1 = SysRecvFrom i64x1 a=$usock b=1 c=$off32 d=$sixteen
node $conn = SysAccept i64x1 a=$lsock b=none c=none d=$nb

# Step C: Register conn with tok_conn1 (3003), then EPOLL_CTL_MOD to tok_conn2 (3030)
node $ca_ac = CallArg i64x1 a=$one b=$tok_conn1
node $r_ac = SysEpollCtl i64x1 a=$ep b=$one c=$conn
node $ca_mc = CallArg i64x1 a=$one b=$tok_conn2
node $r_mc = SysEpollCtl i64x1 a=$ep b=$three c=$conn

# Client writes 'OK' -> epoll wakes with (1, 3030) -> server reads and echoes to stdout
node $tw = SysWrite i64x1 a=$tcli b=1 c=$z d=$two
node $cw_rd = CallArg i64x1 a=$eight b=$t2000
node $n_rd = SysEpollWait i64x1 a=$ep b=2 c=$z
node $rd_ev = RegionLoad i64x1 a=2 b=$z
node $rd_tok = RegionLoad i64x1 a=2 b=$one
node $tr = SysRead i64x1 a=$conn b=1 c=$off32 d=$sixteen
node $echo = SysWrite i64x1 a=$one b=1 c=$off32 d=$tr

# Step D: Client closes -> epoll wakes on EOF with (1, 3030) -> SysRead returns 0
node $cl_tcli = SysClose i64x1 a=$tcli b=0
node $cw_eof = CallArg i64x1 a=$eight b=$t2000
node $n_eof = SysEpollWait i64x1 a=$ep b=2 c=$z
node $eof_ev = RegionLoad i64x1 a=2 b=$z
node $eof_tok = RegionLoad i64x1 a=2 b=$one
node $tr_eof = SysRead i64x1 a=$conn b=1 c=$off32 d=$sixteen

# Step E: EPOLL_CTL_DEL on conn & usock -> send another UDP packet -> epoll_wait(timeout=0) returns 0!
node $ca_dc = CallArg i64x1 a=$z b=$z
node $r_dc = SysEpollCtl i64x1 a=$ep b=$two c=$conn
node $ca_du = CallArg i64x1 a=$z b=$z
node $r_du = SysEpollCtl i64x1 a=$ep b=$two c=$usock
node $ca_us2 = CallArg i64x1 a=0 b=$off32 c=$sixteen
node $us2 = SysSendTo i64x1 a=$ucli b=1 c=$z d=$two
node $cw_after_del = CallArg i64x1 a=$eight b=$z
node $n_after_del = SysEpollWait i64x1 a=$ep b=2 c=$z

node $cl1 = SysClose i64x1 a=$conn b=0
node $cl2 = SysClose i64x1 a=$lsock b=0
node $cl3 = SysClose i64x1 a=$ucli b=0
node $cl4 = SysClose i64x1 a=$usock b=0
node $cl5 = SysClose i64x1 a=$ep b=0

# Combine all 10 live I64 + 4 live F64 + all epoll outputs
node $l1 = Add i64x1 a=$lv1 b=$lv2
node $l2 = Add i64x1 a=$lv3 b=$lv4
node $l3 = Add i64x1 a=$lv5 b=$lv6
node $l4 = Add i64x1 a=$lv7 b=$lv8
node $l5 = Add i64x1 a=$lv9 b=$lv10
node $la = Add i64x1 a=$l1 b=$l2
node $lb2 = Add i64x1 a=$l3 b=$l4
node $lc = Add i64x1 a=$la b=$lb2
node $ltot = Add i64x1 a=$lc b=$l5
node $fs1 = Add f64x1 a=$fa b=$fb
node $fs2 = Add f64x1 a=$fc b=$fd_f
node $ftot = Add f64x1 a=$fs1 b=$fs2
node $ftot_i = Cast i64x1 a=$ftot

node $e1 = Add i64x1 a=$n_idle b=$sorted_pairs_sig
node $e2 = Add i64x1 a=$final_cnt b=$n_rd
node $e3 = Add i64x1 a=$rd_ev b=$rd_tok
node $e4 = Add i64x1 a=$n_eof b=$eof_ev
node $e5 = Add i64x1 a=$eof_tok b=$tr_eof
node $e6 = Add i64x1 a=$n_after_del b=$ur1
node $e7 = Add i64x1 a=$echo b=$ftot_i
node $m1 = Add i64x1 a=$e1 b=$e2
node $m2 = Add i64x1 a=$e3 b=$e4
node $m3 = Add i64x1 a=$e5 b=$e6
node $m4 = Add i64x1 a=$m1 b=$m2
node $m5 = Add i64x1 a=$m3 b=$e7
node $m6 = Add i64x1 a=$m4 b=$m5
node $out = Add i64x1 a=$m6 b=$ltot
node $e0 = End i64x1 a=$out b=1
output $f0
",
            write_tcp = rul_write_ipv4_loopback_zero("et", 0, 0),
            write_udp = rul_write_ipv4_loopback_zero("eu", 0, 32),
        )
    };
    for (tag, max_events_node) in [
        ("epoll_mux_func", "$eight"),
        ("epoll_mux_func_split_1plus1", "$one"),
    ] {
        let epoll_mux_rul = build_epoll_mux_rul(max_events_node);
        let epoll_mux_prog =
            assemble_rul(&epoll_mux_rul).map_err(|e| format!("assemble {tag}: {e}"))?;
        let (code, stdout, stderr, ret) =
            assert_tier0_eq_aot_io(&epoll_mux_prog, tag, &[], &[], None, None)?;
        assert_eq!(code, 0);
        assert_eq!(stdout, b"OK");
        assert!(stderr.is_empty());
        // Exact deterministic verification:
        // sorted_pairs_sig = 1001 + 1*10 + 2002*100 + 1*1000 = 202_211
        // n_idle(0) + sorted_pairs_sig(202_211) + after_cnt(2) + n_rd(1) + rd_ev(1) + rd_tok(3030)
        // + n_eof(1) + eof_ev(1) + eof_tok(3030) + tr_eof(0) + n_after_del(0) + ur1(2) + echo(2)
        // + ftot_i(18) + ltot(545) = 208_844.
        assert_eq!(ret, Some(208_844));
    }

    // 3. Fail-closed OOB region bounds traps on SysEpollWait (`out_off < 0` and `out_off + 2*max_events > len`).
    let epoll_oob_neg = "\
cap NET
proof 1 rule=region_decl target=0 lo=16 hi=16 witness=i64:plain
node $z = ConstI64 i64x1 const_i64=0
node $one = ConstI64 i64x1 const_i64=1
node $neg1 = ConstI64 i64x1 const_i64=-1
node $ep = SysEpollCreate i64x1 a=$z b=0
node $ca = CallArg i64x1 a=$one b=$z
node $w = SysEpollWait i64x1 a=$ep b=0 c=$neg1
output $w
";
    assert_tier0_and_aot_trap_oob(
        &assemble_rul(epoll_oob_neg).map_err(|e| e.to_string())?,
        "epoll_wait_oob_neg",
    )?;

    let epoll_oob_hi = "\
cap NET
proof 1 rule=region_decl target=0 lo=16 hi=16 witness=i64:plain
node $z = ConstI64 i64x1 const_i64=0
node $nine = ConstI64 i64x1 const_i64=9
node $ep = SysEpollCreate i64x1 a=$z b=0
node $ca = CallArg i64x1 a=$nine b=$z
node $w = SysEpollWait i64x1 a=$ep b=0 c=$z
output $w
";
    assert_tier0_and_aot_trap_oob(
        &assemble_rul(epoll_oob_hi).map_err(|e| e.to_string())?,
        "epoll_wait_oob_hi",
    )?;

    // 4. Regression (Fix 3): EPOLLHUP (16) on closed / non-listening TCP sockets vs 0 on unbound UDP.
    // Linux `tcp_poll` asserts EPOLLHUP for TCP_CLOSE sockets (fresh unbound or bound-not-listening),
    // even when registered with events=0, whereas `datagram_poll` returns 0 for unbound UDP.
    let epoll_hup_rul = format!(
        "\
cap NET
proof 1 rule=region_decl target=0 lo=32 hi=32 witness=u8:plain
proof 2 rule=region_decl target=1 lo=32 hi=32 witness=i64:plain
node $af4 = ConstI64 i64x1 const_i64=2
node $tcp = ConstI64 i64x1 const_i64=1
node $udp = ConstI64 i64x1 const_i64=2
node $z = ConstI64 i64x1 const_i64=0
node $one = ConstI64 i64x1 const_i64=1
node $two = ConstI64 i64x1 const_i64=2
node $four = ConstI64 i64x1 const_i64=4
node $sixteen = ConstI64 i64x1 const_i64=16
node $tok1 = ConstI64 i64x1 const_i64=501
node $tok2 = ConstI64 i64x1 const_i64=502
node $tok3 = ConstI64 i64x1 const_i64=503
node $tok4 = ConstI64 i64x1 const_i64=504
{write_v4}

node $ep = SysEpollCreate i64x1 a=$z b=0

# Case A: Fresh unbound TCP with EPOLLIN -> n=1, ev=16 (EPOLLHUP), tok=501
node $t_unb = SysSocket i64x1 a=$af4 b=$tcp c=$z
node $ca1 = CallArg i64x1 a=$one b=$tok1
node $r1 = SysEpollCtl i64x1 a=$ep b=$one c=$t_unb
node $cw1 = CallArg i64x1 a=$four b=$z
node $n1 = SysEpollWait i64x1 a=$ep b=1 c=$z
node $ev1 = RegionLoad i64x1 a=1 b=$z
node $tk1 = RegionLoad i64x1 a=1 b=$one
node $cd1 = CallArg i64x1 a=$z b=$z
node $d1 = SysEpollCtl i64x1 a=$ep b=$two c=$t_unb

# Case B: Fresh unbound TCP with events=0 -> still n=1, ev=16 (EPOLLHUP), tok=502
node $ca2 = CallArg i64x1 a=$z b=$tok2
node $r2 = SysEpollCtl i64x1 a=$ep b=$one c=$t_unb
node $cw2 = CallArg i64x1 a=$four b=$z
node $n2 = SysEpollWait i64x1 a=$ep b=1 c=$z
node $ev2 = RegionLoad i64x1 a=1 b=$z
node $tk2 = RegionLoad i64x1 a=1 b=$one
node $cd2 = CallArg i64x1 a=$z b=$z
node $d2 = SysEpollCtl i64x1 a=$ep b=$two c=$t_unb

# Case C: Bound-but-not-listening TCP with EPOLLIN -> n=1, ev=16 (EPOLLHUP), tok=503
node $bn = SysBind i64x1 a=$t_unb b=0 c=$z d=$sixteen
node $ca3 = CallArg i64x1 a=$one b=$tok3
node $r3 = SysEpollCtl i64x1 a=$ep b=$one c=$t_unb
node $cw3 = CallArg i64x1 a=$four b=$z
node $n3 = SysEpollWait i64x1 a=$ep b=1 c=$z
node $ev3 = RegionLoad i64x1 a=1 b=$z
node $tk3 = RegionLoad i64x1 a=1 b=$one
node $cd3 = CallArg i64x1 a=$z b=$z
node $d3 = SysEpollCtl i64x1 a=$ep b=$two c=$t_unb

# Case D: Unbound UDP with EPOLLIN -> n=0 (datagram_poll does not assert EPOLLHUP)
node $u_unb = SysSocket i64x1 a=$af4 b=$udp c=$z
node $ca4 = CallArg i64x1 a=$one b=$tok4
node $r4 = SysEpollCtl i64x1 a=$ep b=$one c=$u_unb
node $cw4 = CallArg i64x1 a=$four b=$z
node $n4 = SysEpollWait i64x1 a=$ep b=1 c=$z

node $cl1 = SysClose i64x1 a=$t_unb b=0
node $cl2 = SysClose i64x1 a=$u_unb b=0
node $cl3 = SysClose i64x1 a=$ep b=0

# Checksum:
# (n1=1 + ev1=16 + tk1=501) + (n2=1 + ev2=16 + tk2=502) + (n3=1 + ev3=16 + tk3=503) + n4(0) + bn(0)
# = 518 + 519 + 520 = 1557
node $x1 = Add i64x1 a=$n1 b=$ev1
node $x2 = Add i64x1 a=$x1 b=$tk1
node $x3 = Add i64x1 a=$n2 b=$ev2
node $x4 = Add i64x1 a=$x3 b=$tk2
node $x5 = Add i64x1 a=$n3 b=$ev3
node $x6 = Add i64x1 a=$x5 b=$tk3
node $y1 = Add i64x1 a=$x2 b=$x4
node $y2 = Add i64x1 a=$x6 b=$n4
node $y3 = Add i64x1 a=$y1 b=$y2
node $out = Add i64x1 a=$y3 b=$bn
output $out
",
        write_v4 = rul_write_ipv4_loopback_zero("eh", 0, 0),
    );
    let epoll_hup_prog =
        assemble_rul(&epoll_hup_rul).map_err(|e| format!("assemble epoll hup: {e}"))?;
    let (code, stdout, stderr, ret) =
        assert_tier0_eq_aot_io(&epoll_hup_prog, "epoll_tcp_close_hup", &[], &[], None, None)?;
    assert_eq!(code, 0);
    assert!(stdout.is_empty());
    assert!(stderr.is_empty());
    assert_eq!(ret, Some(1557));

    Ok(())
}

#[test]
fn test_v07_net_epoll_inherited_host_fd_isolation_and_linear_codegen() -> Result<(), String> {
    // 1. Inherited-host-FD isolation under `/bin/sh -c 'exec 3<>"$1" && exec "$2"'`:
    // With raw host os_fd=3 open in the child process, SysBind(3, ...), SysClose(3), and
    // SysEpollCtl(epfd, ADD, 3, ...) MUST all return -9 (-EBADF) while SysSocket allocates
    // virtual vfd = 3 matching Tier 0!
    let dir = unique_test_dir("inherited_net_fd3");
    let host_file = dir.join("host_secret.txt");
    std::fs::write(&host_file, b"HOST_SECRET_DATA").map_err(|e| e.to_string())?;

    let iso_rul = format!(
        "\
cap NET
proof 1 rule=region_decl target=0 lo=32 hi=32 witness=u8:plain
node $z = ConstI64 i64x1 const_i64=0
node $one = ConstI64 i64x1 const_i64=1
node $two = ConstI64 i64x1 const_i64=2
node $fd3 = ConstI64 i64x1 const_i64=3
node $sixteen = ConstI64 i64x1 const_i64=16
{write_v4}

# Before any socket is created, virtual fd 3 is unallocated -> SysBind(3) == -9, SysClose(3) == -9
node $b3 = SysBind i64x1 a=$fd3 b=0 c=$z d=$sixteen
node $c3 = SysClose i64x1 a=$fd3 b=0

# Allocate a temporary socket at vfd = 3, then epoll at vfd = 4, then close vfd = 3 so vfd = 3 is
# unallocated again while inherited host os_fd = 3 is STILL open!
# SysEpollCtl(ep=4, ADD, 3, ...) MUST reject inherited host fd 3 with -9 (-EBADF)!
node $tmp_s = SysSocket i64x1 a=$two b=$one c=$z
node $ep = SysEpollCreate i64x1 a=$z b=0
node $cl_tmp = SysClose i64x1 a=$tmp_s b=0
node $ca_ctl = CallArg i64x1 a=$one b=$one
node $ctl3 = SysEpollCtl i64x1 a=$ep b=$one c=$fd3

# Allocate a new socket with SOCK_STREAM | SOCK_NONBLOCK in type_node: MUST get lowest free vfd = 3!
node $ty_nb = ConstI64 i64x1 const_i64=2049
node $sock = SysSocket i64x1 a=$two b=$ty_nb c=$z
node $cl_s = SysClose i64x1 a=$sock b=0
node $cl_ep = SysClose i64x1 a=$ep b=0

# Checksum: b3(-9) + c3(-9) + tmp_s(3) + ep(4) + cl_tmp(0) + ctl3(-9) + sock(3) + cl_s(0) + cl_ep(0) = -17
node $s1 = Add i64x1 a=$b3 b=$c3
node $s2 = Add i64x1 a=$tmp_s b=$ep
node $s3 = Add i64x1 a=$cl_tmp b=$ctl3
node $s4 = Add i64x1 a=$sock b=$cl_s
node $s5 = Add i64x1 a=$s1 b=$s2
node $s6 = Add i64x1 a=$s3 b=$s4
node $s7 = Add i64x1 a=$s5 b=$s6
node $out = Add i64x1 a=$s7 b=$cl_ep
output $out
",
        write_v4 = rul_write_ipv4_loopback_zero("iso", 0, 0),
    );
    let iso_prog = assemble_rul(&iso_rul).map_err(|e| format!("assemble iso: {e}"))?;

    // Verify Tier 0 returns -17.
    let t0 = execute_tier0_with_io(&iso_prog, &[], &Tier0IoEnv::default())
        .map_err(|e| format!("Tier 0 iso failed: {e}"))?;
    let t0_val = scalar_i64_of(
        &t0.report
            .ok_or_else(|| "expected normal report".to_owned())?
            .output,
    )?;
    assert_eq!(t0_val, -17);

    // Spawn native AOT binary (with inherited raw host os_fd=3 open on Unix).
    let exe_path = test_exe_path("inherited_net_fd3");
    compile_rl_to_executable(&iso_prog, &exe_path).map_err(|e| format!("compile iso: {e}"))?;
    #[cfg(unix)]
    let aot_stdout = {
        let mut sh_attempt = 0u32;
        let out = loop {
            let res = std::process::Command::new("/bin/sh")
                .arg("-c")
                .arg("exec 3<>\"$1\" && exec \"$2\"")
                .arg("_")
                .arg(OsStr::from_bytes(host_file.as_os_str().as_bytes()))
                .arg(OsStr::from_bytes(exe_path.as_os_str().as_bytes()))
                .output()
                .map_err(|e| format!("spawn sh failed: {e}"))?;
            if res.status.code() == Some(126)
                && String::from_utf8_lossy(&res.stderr).contains("Text file busy")
                && sh_attempt < 200
            {
                sh_attempt += 1;
                std::thread::sleep(std::time::Duration::from_micros(250));
                continue;
            }
            break res;
        };
        assert_eq!(out.status.code(), Some(0), "stderr: {:?}", out.stderr);
        out.stdout
    };
    #[cfg(not(unix))]
    let aot_stdout = {
        let io_out = run_compiled_executable_with_io_timeout(
            &exe_path,
            &[],
            &[],
            None,
            Some(AOT_RUN_TIMEOUT),
        )
        .map_err(|e| format!("run iso aot: {e}"))?;
        assert_eq!(io_out.exit_code, 0, "stderr: {:?}", io_out.stderr);
        io_out.stdout
    };
    let _ = std::fs::remove_file(&exe_path);
    assert_eq!(aot_stdout.len(), 8);
    let aot_bytes: [u8; 8] = aot_stdout
        .as_slice()
        .try_into()
        .map_err(|_e| "expected 8-byte trailer".to_owned())?;
    let aot_val = i64::from_le_bytes(aot_bytes);
    assert_eq!(aot_val, t0_val);
    // Confirm the inherited host file was untouched!
    assert_eq!(
        std::fs::read(&host_file).map_err(|e| e.to_string())?,
        b"HOST_SECRET_DATA"
    );
    let _ = std::fs::remove_dir_all(&dir);

    // 2. Single-pass O(N) AOT codegen scaling check for network opcodes (4,000 -> 16,000 nodes).
    let build_net_scaling_prog = |total_nodes: usize| -> RulProgram {
        let mut nodes = Vec::with_capacity(total_nodes);
        nodes.push(NodeFrame::const_i64(3, ScheduleHint::UNFUSED)); // node 0: fd = 3
        nodes.push(NodeFrame::const_i64(1, ScheduleHint::UNFUSED)); // node 1: backlog = 1
        let listen_frame = NodeFrame {
            opcode: Opcode::SysListen,
            type_lane: TypeLane::I64X1,
            schedule: ScheduleHint::UNFUSED,
            proof_idx: 0,
            token_op: TokenOp::PURE,
            in_a: 0,
            in_b: 1,
        };
        while nodes.len() < total_nodes {
            nodes.push(listen_frame);
        }
        RulProgram {
            capability_mask: CAP_NET,
            arenas: Vec::new(),
            proofs: vec![ProofEntry::region_decl(
                0,
                16,
                16,
                ElemType::U8,
                RegionRole::Plain,
            )],
            output_node: u32::try_from(total_nodes.saturating_sub(1)).unwrap_or(0),
            nodes,
            const_data: Vec::new(),
            link_meta: Vec::new(),
            ffi_meta: Vec::new(),
            export_meta: Vec::new(),
        }
    };
    let prog_4k = build_net_scaling_prog(4_000);
    let prog_16k = build_net_scaling_prog(16_000);
    let (elf_4k, rep_4k) =
        compile_to_elf64_bytes(&prog_4k).map_err(|e| format!("compile 4k net: {e}"))?;
    let (elf_16k, rep_16k) =
        compile_to_elf64_bytes(&prog_16k).map_err(|e| format!("compile 16k net: {e}"))?;
    let expected_magic: &[u8] = if crate::aot::AotTarget::host().is_macho() {
        &0xFEED_FACF_u32.to_le_bytes()
    } else if crate::aot::AotTarget::host().is_pe() {
        b"MZ"
    } else {
        b"\x7fELF"
    };
    assert!(elf_4k.starts_with(expected_magic));
    assert!(elf_16k.starts_with(expected_magic));
    assert!(
        rep_16k.machine_code_bytes.saturating_mul(10)
            <= rep_4k.machine_code_bytes.saturating_mul(42),
        "expected linear scaling <= 4.2x: 4k={}, 16k={}",
        rep_4k.machine_code_bytes,
        rep_16k.machine_code_bytes
    );
    Ok(())
}
