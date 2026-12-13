//! Milestone 3a (`v0.7`): Fine-grained OS capability bits (`CAP_STDIO`/`FS`/`NET`/`CLOCK`),
//! process arguments (`SysArgc`/`SysArgv`), `SysExit` clamping (`0..=63`), and region-safe
//! file/clock syscalls (`SysOpenAt`, `SysRead`, `SysWrite`, `SysClose`, `SysStat`, `SysClockGettime`)
//! across verifier, `.rls` roundtrip, module linker Stage 8, `Tier 0`, and standalone `ELF64` AOT.

#[cfg(unix)]
use std::os::unix::ffi::OsStrExt;
#[cfg(unix)]
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::aot::{
    compile_rl_to_executable, compile_to_elf64_bytes, run_compiled_executable_with_io, AotError,
};
use crate::bytecode::{
    ElemType, NodeFrame, Opcode, ProofEntry, RegionRole, RulProgram, ScheduleHint, TokenOp,
    TypeLane, CALL_ARG_SENTINEL, CAP_CLOCK, CAP_DIVERGE, CAP_FS_READ, CAP_FS_WRITE, CAP_NET,
    CAP_NONE, CAP_STDIO, RL_FRAME_SIZE, RL_HEADER_SIZE,
};
use crate::engine::{
    execute_tier0_with_io, execute_tier1_stencil, execute_tier2_fused, ExecError, RuntimeValue,
    Tier0IoEnv,
};
use crate::linker::{link_modules, LinkOptions};
use crate::transpiler::{assemble_rls, disassemble_rl, program_to_rls};
use crate::verifier::{verify_program, VerifyErrorKind};

static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

fn unique_test_dir(tag: &str) -> PathBuf {
    let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("rul_v07_test_{tag}_{}_{seq}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn test_exe_path(tag: &str) -> PathBuf {
    let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
    let ext = if cfg!(windows) { ".exe" } else { "" };
    std::env::temp_dir().join(format!(
        "rul_v07_exe_{tag}_{}_{seq}{ext}",
        std::process::id()
    ))
}

fn path_to_arg_bytes(p: &Path) -> Vec<u8> {
    #[cfg(unix)]
    {
        p.as_os_str().as_bytes().to_vec()
    }
    #[cfg(not(unix))]
    {
        p.to_string_lossy().into_owned().into_bytes()
    }
}

fn scalar_i64_of(rv: &RuntimeValue) -> Result<i64, String> {
    let Some(ts) = rv.as_typed_scalar() else {
        return Err(format!("expected typed scalar, got {rv:?}"));
    };
    Ok(i64::from_ne_bytes(ts.bits.to_ne_bytes()))
}

type IoDiffOutcome = (i32, Vec<u8>, Vec<u8>, Option<i64>);

fn assert_tier0_eq_aot_io(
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
    let aot_res = run_compiled_executable_with_io(&exe_path, args, stdin, cwd_aot);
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

fn assert_tier0_and_aot_trap_oob(
    program: &RulProgram,
    tag: &str,
    args: &[Vec<u8>],
    stdin: &[u8],
) -> Result<(), String> {
    let t0 = execute_tier0_with_io(
        program,
        &[],
        &Tier0IoEnv {
            args,
            stdin,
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
        let mut cmd = std::process::Command::new(&exe_path);
        for a in args {
            #[cfg(unix)]
            cmd.arg(std::ffi::OsStr::from_bytes(a));
            #[cfg(not(unix))]
            cmd.arg(String::from_utf8_lossy(a).as_ref());
        }
        match cmd.output() {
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

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "comprehensive AC-1 verification of capabilities, typestate, CallArg, static cost, .rls roundtrip, and linker Stage 8 relocation"
)]
fn test_v07_fs_clock_args_verifier_linker_and_rls_roundtrip() -> Result<(), String> {
    // 1. Container binary layout invariance (64-byte header, 16-byte NodeFrame wire format).
    assert_eq!(RL_HEADER_SIZE, 64);
    assert_eq!(RL_FRAME_SIZE, 16);
    assert_eq!(CAP_FS_READ, 0x10);
    assert_eq!(CAP_FS_WRITE, 0x20);
    assert_eq!(CAP_NET, 0x40);
    assert_eq!(CAP_CLOCK, 0x80);
    assert_eq!(CAP_STDIO, 0x100);

    // 2. Lossless `.rls` <-> `.rl` <-> `.rls` roundtrip covering all 9 Sys* opcodes and symbolic caps.
    let roundtrip_rls = "\
cap STDIO|FS_READ|FS_WRITE|NET|CLOCK|DIVERGE
proof 1 rule=region_decl target=0 lo=64 hi=64 witness=u8:plain
proof 2 rule=region_decl target=1 lo=16 hi=16 witness=i64:plain
node $argc = SysArgc i64x1 a=0 b=0
node $zero = ConstI64 i64x1 const_i64=0
node $eight = ConstI64 i64x1 const_i64=8
node $atcwd = ConstI64 i64x1 const_i64=-100
node $mode = ConstI64 i64x1 const_i64=420
node $one = ConstI64 i64x1 const_i64=1
node $argv = SysArgv i64x1 a=$zero b=0 c=$zero d=$eight
node $ca_open = CallArg i64x1 a=$zero b=$eight c=$zero d=$mode
node $fd = SysOpenAt i64x1 a=$atcwd b=0
node $nread = SysRead i64x1 a=$fd b=0 c=$zero d=$eight
node $nwrite = SysWrite i64x1 a=$one b=0 c=$zero d=$eight
node $ca_stat_p = CallArg i64x1 a=$zero b=$eight c=$zero
node $st_p = SysStat i64x1 a=$atcwd b=0 c=1 d=$zero
node $ca_stat_f = CallArg i64x1 a=none b=none c=$zero
node $st_f = SysStat i64x1 a=$fd b=none c=1 d=$zero
node $clk = SysClockGettime i64x1 a=$one b=0
node $cls = SysClose i64x1 a=$fd b=0
node $sum1 = Add i64x1 a=$argc b=$argv
node $sum2 = Add i64x1 a=$nread b=$nwrite
node $sum3 = Add i64x1 a=$st_p b=$st_f
node $sum4 = Add i64x1 a=$clk b=$cls
node $tot1 = Add i64x1 a=$sum1 b=$sum2
node $tot2 = Add i64x1 a=$sum3 b=$sum4
node $tot = Add i64x1 a=$tot1 b=$tot2
node $ex = SysExit i64x1 a=$zero b=0
output $tot
";
    let p1 = assemble_rls(roundtrip_rls).map_err(|e| format!("assemble roundtrip failed: {e}"))?;
    assert_eq!(
        p1.capability_mask,
        CAP_STDIO | CAP_FS_READ | CAP_FS_WRITE | CAP_NET | CAP_CLOCK | CAP_DIVERGE
    );
    let summary1 = verify_program(&p1).map_err(|e| format!("verify roundtrip failed: {e}"))?;
    assert!(!summary1.zero_runtime_bounds_checks);
    let bytes1 = p1.to_rl_bytes();
    let p2 =
        RulProgram::from_rl_bytes(&bytes1).map_err(|e| format!("from_rl_bytes failed: {e}"))?;
    assert_eq!(p1, p2);
    let rls_out = program_to_rls(&p2);
    let p3 = assemble_rls(&rls_out).map_err(|e| format!("re-assemble failed: {e}"))?;
    assert_eq!(p1, p3);
    let disasm = disassemble_rl(&p1);
    assert!(disasm.contains("SysArgc") && disasm.contains("SysExit") && disasm.contains("SysStat"));

    // 3. Static rejection of EVERY Sys* opcode under CAP_NONE and wrong capability masks.
    let cap_cases: [(&str, u64, u64); 9] = [
        (
            "node $r = SysArgc i64x1 a=0 b=0\noutput $r\n",
            CAP_FS_READ | CAP_FS_WRITE | CAP_NET | CAP_CLOCK,
            CAP_STDIO,
        ),
        (
            "proof 1 rule=region_decl target=0 lo=16 hi=16 witness=u8:plain\n\
             node $z = ConstI64 i64x1 const_i64=0\n\
             node $r = SysArgv i64x1 a=$z b=0 c=$z d=$z\noutput $r\n",
            CAP_FS_READ | CAP_FS_WRITE | CAP_NET | CAP_CLOCK,
            CAP_STDIO,
        ),
        (
            "proof 1 rule=region_decl target=0 lo=16 hi=16 witness=u8:plain\n\
             node $z = ConstI64 i64x1 const_i64=0\n\
             node $ca = CallArg i64x1 a=$z b=$z c=$z d=$z\n\
             node $r = SysOpenAt i64x1 a=$z b=0\noutput $r\n",
            CAP_STDIO | CAP_NET | CAP_CLOCK,
            CAP_FS_READ | CAP_FS_WRITE,
        ),
        (
            "proof 1 rule=region_decl target=0 lo=16 hi=16 witness=u8:plain\n\
             node $z = ConstI64 i64x1 const_i64=0\n\
             node $r = SysRead i64x1 a=$z b=0 c=$z d=$z\noutput $r\n",
            CAP_FS_WRITE | CAP_CLOCK,
            CAP_STDIO | CAP_FS_READ | CAP_NET,
        ),
        (
            "proof 1 rule=region_decl target=0 lo=16 hi=16 witness=u8:plain\n\
             node $z = ConstI64 i64x1 const_i64=0\n\
             node $r = SysWrite i64x1 a=$z b=0 c=$z d=$z\noutput $r\n",
            CAP_FS_READ | CAP_CLOCK,
            CAP_STDIO | CAP_FS_WRITE | CAP_NET,
        ),
        (
            "node $z = ConstI64 i64x1 const_i64=3\n\
             node $r = SysClose i64x1 a=$z b=0\noutput $r\n",
            CAP_STDIO | CAP_CLOCK,
            CAP_FS_READ | CAP_FS_WRITE | CAP_NET,
        ),
        (
            "proof 1 rule=region_decl target=0 lo=16 hi=16 witness=i64:plain\n\
             node $z = ConstI64 i64x1 const_i64=0\n\
             node $r = SysStat i64x1 a=$z b=none c=0 d=$z\noutput $r\n",
            CAP_FS_WRITE | CAP_STDIO | CAP_NET | CAP_CLOCK,
            CAP_FS_READ,
        ),
        (
            "node $z = ConstI64 i64x1 const_i64=1\n\
             node $r = SysClockGettime i64x1 a=$z b=0\noutput $r\n",
            CAP_STDIO | CAP_FS_READ | CAP_FS_WRITE | CAP_NET,
            CAP_CLOCK,
        ),
        (
            "node $z = ConstI64 i64x1 const_i64=0\n\
             node $e = SysExit i64x1 a=$z b=0\noutput $z\n",
            CAP_FS_READ | CAP_FS_WRITE | CAP_NET | CAP_CLOCK,
            CAP_STDIO,
        ),
    ];
    for (i, (body, wrong_cap, req_cap)) in cap_cases.iter().enumerate() {
        let none_src = format!("cap 0x0\n{body}");
        let p_none = assemble_rls(&none_src).map_err(|e| format!("case {i} none asm: {e}"))?;
        let err_none = verify_program(&p_none);
        assert!(
            matches!(
                err_none,
                Err(ref d) if matches!(d.kind, VerifyErrorKind::MissingCapability { required, actual: CAP_NONE } if required == *req_cap)
            ),
            "case {i} under CAP_NONE expected MissingCapability(req={req_cap:#x}), got {err_none:?}"
        );

        let wrong_src = format!("cap {wrong_cap:#x}\n{body}");
        let p_wrong = assemble_rls(&wrong_src).map_err(|e| format!("case {i} wrong asm: {e}"))?;
        let err_wrong = verify_program(&p_wrong);
        assert!(
            matches!(
                err_wrong,
                Err(ref d) if matches!(d.kind, VerifyErrorKind::MissingCapability { .. })
            ),
            "case {i} under wrong cap {wrong_cap:#x} expected MissingCapability, got {err_wrong:?}"
        );
    }

    // 4. Region typestate (Owned vs Leased vs Moved) & dom(f) footprint enforcement.
    // 4a. SysArgv / SysRead / SysStat(out) reject Leased (MutationUnderLiveLease) and Moved (UseOfMovedRegion).
    let leased_read_rls = "\
cap STDIO
proof 1 rule=region_decl target=0 lo=16 hi=16 witness=u8:plain
node $l = RegionLease u8x1 a=0 b=0
node $z = ConstI64 i64x1 const_i64=0
node $r = SysRead i64x1 a=$z b=0 c=$z d=$z
node $u = RegionEndLease u8x1 a=0 b=0
output $r
";
    let p_leased_read = assemble_rls(leased_read_rls).map_err(|e| e.to_string())?;
    assert!(matches!(
        verify_program(&p_leased_read),
        Err(ref d) if matches!(d.kind, VerifyErrorKind::MutationUnderLiveLease { slot: 0 })
    ));

    let leased_argv_rls = "\
cap STDIO
proof 1 rule=region_decl target=0 lo=16 hi=16 witness=u8:plain
node $l = RegionLease u8x1 a=0 b=0
node $z = ConstI64 i64x1 const_i64=0
node $r = SysArgv i64x1 a=$z b=0 c=$z d=$z
node $u = RegionEndLease u8x1 a=0 b=0
output $r
";
    assert!(matches!(
        verify_program(&assemble_rls(leased_argv_rls).map_err(|e| e.to_string())?),
        Err(ref d) if matches!(d.kind, VerifyErrorKind::MutationUnderLiveLease { slot: 0 })
    ));

    let leased_stat_out_rls = "\
cap FS_READ
proof 1 rule=region_decl target=0 lo=16 hi=16 witness=i64:plain
node $l = RegionLease i64x1 a=0 b=0
node $z = ConstI64 i64x1 const_i64=3
node $r = SysStat i64x1 a=$z b=none c=0 d=$z
node $u = RegionEndLease i64x1 a=0 b=0
output $r
";
    assert!(matches!(
        verify_program(&assemble_rls(leased_stat_out_rls).map_err(|e| e.to_string())?),
        Err(ref d) if matches!(d.kind, VerifyErrorKind::MutationUnderLiveLease { slot: 0 })
    ));

    // 4b. SysOpenAt, SysWrite, and path-mode SysStat(path) ACCEPT Leased regions (`pre=leased` compatible).
    let leased_readers_rls = "\
cap STDIO|FS_READ
proof 1 rule=region_decl target=0 lo=16 hi=16 witness=u8:plain
proof 2 rule=region_decl target=1 lo=16 hi=16 witness=i64:plain
node $l = RegionLease u8x1 a=0 b=0
node $z = ConstI64 i64x1 const_i64=0
node $one = ConstI64 i64x1 const_i64=1
node $atcwd = ConstI64 i64x1 const_i64=-100
node $w = SysWrite i64x1 a=$one b=0 c=$z d=$z
node $ca1 = CallArg i64x1 a=$z b=$z c=$z d=$z
node $o = SysOpenAt i64x1 a=$atcwd b=0
node $ca2 = CallArg i64x1 a=$z b=$z c=$z
node $s = SysStat i64x1 a=$atcwd b=0 c=1 d=$z
node $u = RegionEndLease u8x1 a=0 b=0
node $sum = Add i64x1 a=$w b=$o
node $res = Add i64x1 a=$sum b=$s
output $res
";
    verify_program(&assemble_rls(leased_readers_rls).map_err(|e| e.to_string())?)
        .map_err(|e| format!("leased readers must verify: {e}"))?;

    // 4c. Moved region rejected with UseOfMovedRegion.
    let moved_write_rls = "\
cap STDIO
proof 1 rule=region_decl target=0 lo=0 hi=16 witness=u8:plain
node $d = RegionDrop u8x1 a=0 b=0
node $z = ConstI64 i64x1 const_i64=1
node $w = SysWrite i64x1 a=$z b=0 c=$z d=$z
output $w
";
    assert!(matches!(
        verify_program(&assemble_rls(moved_write_rls).map_err(|e| e.to_string())?),
        Err(ref d) if matches!(d.kind, VerifyErrorKind::UseOfMovedRegion { slot: 0 })
    ));

    // 4d. Region outside function footprint rejected with RegionOutsideFootprint.
    let oob_footprint_rls = "\
cap STDIO
proof 1 rule=region_decl target=0 lo=16 hi=16 witness=u8:plain
proof 2 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof func_region_effect func=0 slot=none
node $f0 = Func i64x1 a=0 b=0
node $z = ConstI64 i64x1 const_i64=1
node $w = SysWrite i64x1 a=$z b=0 c=$z d=$z
node $e0 = End i64x1 a=$w b=1
output $f0
";
    assert!(matches!(
        verify_program(&assemble_rls(oob_footprint_rls).map_err(|e| e.to_string())?),
        Err(ref d) if matches!(d.kind, VerifyErrorKind::RegionOutsideFootprint { slot: 0 })
    ));

    // 5. SysExit bottom typestate (⊥) inside Func without trailing Return, and CallArg rejection cases.
    let exit_bottom_rls = "\
cap STDIO
proof 1 rule=region_decl target=0 lo=16 hi=16 witness=u8:plain
proof 2 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 3 rule=func_region_effect func=0 slot=0 pre=owned post=owned
node $f0 = Func i64x1 a=0 b=0
node $l = RegionLease u8x1 a=0 b=0
node $c = ConstI64 i64x1 const_i64=5
node $ex = SysExit i64x1 a=$c b=0
node $e0 = End i64x1 a=0 b=0
output $f0
";
    verify_program(&assemble_rls(exit_bottom_rls).map_err(|e| e.to_string())?)
        .map_err(|e| format!("SysExit bottom typestate must verify: {e}"))?;

    // Orphan CallArg rejected.
    let orphan_ca_rls = "\
cap STDIO
node $z = ConstI64 i64x1 const_i64=0
node $ca = CallArg i64x1 a=$z b=$z c=$z d=$z
node $r = Add i64x1 a=$z b=$z
output $r
";
    assert!(matches!(
        verify_program(&assemble_rls(orphan_ca_rls).map_err(|e| e.to_string())?),
        Err(ref d) if matches!(d.kind, VerifyErrorKind::InvalidControlFlow(_))
    ));

    // Duplicate CallArg before SysOpenAt rejected.
    let dup_ca_rls = "\
cap FS_READ
proof 1 rule=region_decl target=0 lo=16 hi=16 witness=u8:plain
node $z = ConstI64 i64x1 const_i64=0
node $ca1 = CallArg i64x1 a=$z b=$z c=$z d=$z
node $ca2 = CallArg i64x1 a=$z b=$z c=$z d=$z
node $o = SysOpenAt i64x1 a=$z b=0
output $o
";
    assert!(matches!(
        verify_program(&assemble_rls(dup_ca_rls).map_err(|e| e.to_string())?),
        Err(ref d) if matches!(d.kind, VerifyErrorKind::InvalidControlFlow(_))
    ));

    // 6. StaticCostSummary.max_region_bytes exact match (0, 4096, 8192) & Tier 1/2 fail closed.
    let pure_scalar = assemble_rls("cap NONE\nnode $c = ConstI64 i64x1 const_i64=1\noutput $c\n")
        .map_err(|e| e.to_string())?;
    let s_pure = verify_program(&pure_scalar).map_err(|e| e.to_string())?;
    assert_eq!(s_pure.static_cost.map(|c| c.max_region_bytes), Some(0));

    let sys_4k = assemble_rls("cap CLOCK\nnode $c = ConstI64 i64x1 const_i64=1\nnode $t = SysClockGettime i64x1 a=$c b=0\noutput $t\n")
        .map_err(|e| e.to_string())?;
    let s_4k = verify_program(&sys_4k).map_err(|e| e.to_string())?;
    assert_eq!(s_4k.static_cost.map(|c| c.max_region_bytes), Some(4096));
    assert!(matches!(
        execute_tier1_stencil(&sys_4k, &[]),
        Err(ExecError::UnsupportedInColumnarTier)
    ));
    assert!(matches!(
        execute_tier2_fused(&sys_4k, &[]),
        Err(ExecError::UnsupportedInColumnarTier)
    ));

    let sys_8k = assemble_rls(
        "\
cap FS_READ
proof 1 rule=region_decl target=0 lo=16 hi=16 witness=i64:plain
node $fd = ConstI64 i64x1 const_i64=3
node $z = ConstI64 i64x1 const_i64=0
node $st = SysStat i64x1 a=$fd b=none c=0 d=$z
output $st
",
    )
    .map_err(|e| e.to_string())?;
    let s_8k = verify_program(&sys_8k).map_err(|e| e.to_string())?;
    // 1 page (4096B) for region 0 + 8192B for r15 (needs_path_scratch == true for SysStat).
    assert_eq!(
        s_8k.static_cost.map(|c| c.max_region_bytes),
        Some(4096 + 8192)
    );
    assert!(!s_8k.zero_runtime_bounds_checks);

    // 7. Linker Stage 8 region-slot relocation: link a Sys* module AFTER `stdlib/vec.rls`
    //    (which owns slots 0, 1, 2 -> shifts our module's slots 0, 1 by +3 to slots 3, 4)
    //    while preserving `0xFFFF` sentinel in fd-mode SysStat, then run Tier 0 == ELF64 AOT.
    let vec_rls = std::fs::read_to_string("stdlib/vec.rls")
        .map_err(|e| format!("failed to read stdlib/vec.rls: {e}"))?;
    let vec_mod = assemble_rls(&vec_rls).map_err(|e| format!("assemble vec.rls: {e}"))?;
    let sys_mod_rls = "\
cap STDIO|FS_READ|FS_WRITE
export func main 0
proof 1 rule=region_decl target=0 lo=128 hi=128 witness=u8:plain
proof 2 rule=region_decl target=1 lo=16 hi=16 witness=i64:plain
proof 3 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 4 rule=func_region_effect func=0 slot=0 pre=owned post=owned
proof 5 rule=func_region_effect func=0 slot=1 pre=owned post=owned
node $f0 = Func i64x1 a=0 b=0
node $zero = ConstI64 i64x1 const_i64=0
node $one = ConstI64 i64x1 const_i64=1
node $max = ConstI64 i64x1 const_i64=64
node $atcwd = ConstI64 i64x1 const_i64=-100
node $flags_w = ConstI64 i64x1 const_i64=577
node $mode = ConstI64 i64x1 const_i64=420
node $plen = SysArgv i64x1 a=$zero b=0 c=$zero d=$max
node $ca_open = CallArg i64x1 a=$zero b=$plen c=$flags_w d=$mode
node $fd = SysOpenAt i64x1 a=$atcwd b=0
node $wr = SysWrite i64x1 a=$fd b=0 c=$zero d=$plen
node $st_fd = SysStat i64x1 a=$fd b=none c=1 d=$zero
node $sz_fd = RegionLoad i64x1 a=1 b=$zero
node $cl = SysClose i64x1 a=$fd b=0
node $ca_stp = CallArg i64x1 a=$zero b=$plen c=$zero
node $st_p = SysStat i64x1 a=$atcwd b=0 c=1 d=$zero
node $sz_p = RegionLoad i64x1 a=1 b=$zero
node $ca_ro = CallArg i64x1 a=$zero b=$plen c=$zero d=$zero
node $fd2 = SysOpenAt i64x1 a=$atcwd b=0
node $off64 = ConstI64 i64x1 const_i64=64
node $rd = SysRead i64x1 a=$fd2 b=0 c=$off64 d=$plen
node $cl2 = SysClose i64x1 a=$fd2 b=0
node $out_w = SysWrite i64x1 a=$one b=0 c=$off64 d=$rd
node $acc1 = Add i64x1 a=$wr b=$sz_fd
node $acc2 = Add i64x1 a=$sz_p b=$rd
node $acc3 = Add i64x1 a=$acc1 b=$acc2
node $acc4 = Add i64x1 a=$acc3 b=$out_w
node $e0 = End i64x1 a=$acc4 b=1
output $f0
";
    let sys_mod = assemble_rls(sys_mod_rls).map_err(|e| format!("assemble sys_mod: {e}"))?;
    let linked = link_modules(
        &[vec_mod, sys_mod],
        &LinkOptions {
            entry_export: Some("main".to_owned()),
            capability_mask: Some(CAP_STDIO | CAP_FS_READ | CAP_FS_WRITE),
        },
    )
    .map_err(|e| format!("link_modules failed: {e}"))?;
    assert_eq!(linked.region_count, 5);
    // Verify relocated SysStat preserved 0xFFFF sentinel in fd-mode and shifted slots 0/1 -> 3/4.
    let mut saw_fd_stat = false;
    let mut saw_path_stat = false;
    for node in &linked.program.nodes {
        if node.opcode == Opcode::SysStat {
            let (_fd, pslot) = node.decode_in_a_u16_pair();
            let (oslot, _off) = node.decode_u16_pair();
            assert_eq!(oslot, 4, "out_slot 1 must relocate to 4");
            if pslot == u32::from(CALL_ARG_SENTINEL) {
                saw_fd_stat = true;
            } else {
                assert_eq!(pslot, 3, "path_slot 0 must relocate to 3");
                saw_path_stat = true;
            }
        }
    }
    assert!(saw_fd_stat && saw_path_stat);

    let dir_t0 = unique_test_dir("link_t0");
    let dir_aot = unique_test_dir("link_aot");
    let rel_name = b"linked_test.txt".to_vec();
    let expected_len = i64::try_from(rel_name.len()).unwrap_or(0);
    let (code, stdout, stderr, ret) = assert_tier0_eq_aot_io(
        &linked.program,
        "linked_sys_vec",
        std::slice::from_ref(&rel_name),
        &[],
        Some(&dir_t0),
        Some(&dir_aot),
    )?;
    assert_eq!(code, 0);
    assert_eq!(stdout, rel_name);
    assert!(stderr.is_empty());
    assert_eq!(ret, Some(expected_len * 5));
    let _ = std::fs::remove_dir_all(&dir_t0);
    let _ = std::fs::remove_dir_all(&dir_aot);
    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "comprehensive AC-2 Tier 0 == ELF64 AOT tests for SysArgc, SysArgv, and SysExit clamping"
)]
fn test_v07_argc_argv_and_sys_exit_tier0_vs_aot() -> Result<(), String> {
    // 1. SysArgc & SysArgv: valid args, empty arg, negative/OOB idx (-22), too-small max_len (-34, zero bytes written).
    let argv_rls = "\
cap STDIO
proof 1 rule=region_decl target=0 lo=64 hi=64 witness=u8:plain
node $argc = SysArgc i64x1 a=0 b=0
node $zero = ConstI64 i64x1 const_i64=0
node $one = ConstI64 i64x1 const_i64=1
node $two = ConstI64 i64x1 const_i64=2
node $neg1 = ConstI64 i64x1 const_i64=-1
node $off0 = ConstI64 i64x1 const_i64=0
node $off16 = ConstI64 i64x1 const_i64=16
node $off32 = ConstI64 i64x1 const_i64=32
node $max16 = ConstI64 i64x1 const_i64=16
node $max3 = ConstI64 i64x1 const_i64=3
node $sent = ConstI64 i64x1 const_i64=90
node $sent_u8 = Cast u8x1 a=$sent
node $init_s = RegionStore u8x1 a=0 b=$off32 c=$sent_u8
node $l0 = SysArgv i64x1 a=$zero b=0 c=$off0 d=$max16
node $l1 = SysArgv i64x1 a=$one b=0 c=$off16 d=$max16
node $l2_small = SysArgv i64x1 a=$two b=0 c=$off32 d=$max3
node $sent_after_u8 = RegionLoad u8x1 a=0 b=$off32
node $sent_after = Cast i64x1 a=$sent_after_u8
node $l_neg = SysArgv i64x1 a=$neg1 b=0 c=$off0 d=$max16
node $l_oob = SysArgv i64x1 a=$argc b=0 c=$off0 d=$max16
node $l2_ok = SysArgv i64x1 a=$two b=0 c=$off32 d=$max16
node $w0 = SysWrite i64x1 a=$one b=0 c=$off0 d=$l0
node $w2 = SysWrite i64x1 a=$one b=0 c=$off32 d=$l2_ok
node $k1 = ConstI64 i64x1 const_i64=1000
node $k2 = ConstI64 i64x1 const_i64=100
node $a1 = Mul i64x1 a=$argc b=$k1
node $a2 = Add i64x1 a=$a1 b=$l0
node $a3 = Add i64x1 a=$a2 b=$l1
node $a4 = Add i64x1 a=$a3 b=$l2_small
node $a5 = Add i64x1 a=$a4 b=$l_neg
node $a6 = Add i64x1 a=$a5 b=$l_oob
node $a7 = Mul i64x1 a=$sent_after b=$k2
node $a8 = Add i64x1 a=$a6 b=$a7
node $a9 = Add i64x1 a=$a8 b=$w0
node $res = Add i64x1 a=$a9 b=$w2
output $res
";
    let argv_prog = assemble_rls(argv_rls).map_err(|e| e.to_string())?;
    let args = vec![b"alpha".to_vec(), b"".to_vec(), b"gamma-123".to_vec()];
    let (code, stdout, stderr, ret) =
        assert_tier0_eq_aot_io(&argv_prog, "argv_main", &args, &[], None, None)?;
    assert_eq!(code, 0);
    assert_eq!(stdout, b"alphagamma-123");
    assert!(stderr.is_empty());
    // argc(3)*1000 + l0(5) + l1(0) + l2_small(-34) + l_neg(-22) + l_oob(-22) + sent_after(90)*100 + w0(5) + w2(9)
    assert_eq!(ret, Some(3000 + 5 - 34 - 22 - 22 + 9000 + 5 + 9));

    // Also test with zero user args (argc == 0).
    let argc_zero_rls = "cap STDIO\nnode $c = SysArgc i64x1 a=0 b=0\noutput $c\n";
    let argc_zero = assemble_rls(argc_zero_rls).map_err(|e| e.to_string())?;
    let (c0, so0, se0, r0) = assert_tier0_eq_aot_io(&argc_zero, "argc_zero", &[], &[], None, None)?;
    assert_eq!(
        (c0, so0.as_slice(), se0.as_slice(), r0),
        (0, &[][..], &[][..], Some(0))
    );

    // 2. SysArgv out-of-bounds region slices MUST trap fail-closed (Tier 0 RegionBoundsOutOfRange / AOT exit 71, zero stdout).
    for (tag, off, mlen) in [
        ("argv_oob_neg_off", -1i64, 4i64),
        ("argv_oob_neg_len", 0i64, -1i64),
        ("argv_oob_past_end", 12i64, 8i64),
    ] {
        let oob_rls = format!(
            "\
cap STDIO
proof 1 rule=region_decl target=0 lo=16 hi=16 witness=u8:plain
node $idx = ConstI64 i64x1 const_i64=0
node $off = ConstI64 i64x1 const_i64={off}
node $mlen = ConstI64 i64x1 const_i64={mlen}
node $r = SysArgv i64x1 a=$idx b=0 c=$off d=$mlen
output $r
"
        );
        let p = assemble_rls(&oob_rls).map_err(|e| e.to_string())?;
        assert_tier0_and_aot_trap_oob(&p, tag, &[b"hi".to_vec()], &[])?;
    }

    // 3. SysExit clamping (<=0 -> 0, 1..=63 -> code, >63 -> 63) in BOTH region-less !func_mode
    //    (verifying r15 mapped without SIGSEGV!) and func_mode (verifying zero 8-byte stdout trailer).
    for (raw_code, expected_exit) in [
        (-5i64, 0i32),
        (0, 0),
        (1, 1),
        (42, 42),
        (63, 63),
        (71, 63),
        (999, 63),
    ] {
        let top_rls = format!(
            "\
cap STDIO
node $ac = SysArgc i64x1 a=0 b=0
node $code = ConstI64 i64x1 const_i64={raw_code}
node $ex = SysExit i64x1 a=$code b=0
output $ac
"
        );
        let p_top = assemble_rls(&top_rls).map_err(|e| e.to_string())?;
        let (ec, so, se, ret_opt) = assert_tier0_eq_aot_io(
            &p_top,
            &format!("sysexit_top_{expected_exit}_{raw_code}"),
            &[b"x".to_vec()],
            &[],
            None,
            None,
        )?;
        assert_eq!(ec, expected_exit);
        assert!(so.is_empty(), "SysExit must not emit 8-byte scalar trailer");
        assert!(se.is_empty());
        assert_eq!(ret_opt, None);

        let fn_rls = format!(
            "\
cap STDIO
proof 1 rule=region_decl target=0 lo=16 hi=16 witness=u8:plain
proof 2 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 3 rule=func_region_effect func=0 slot=0 pre=owned post=owned
node $f0 = Func i64x1 a=0 b=0
node $z = ConstI64 i64x1 const_i64=0
node $one = ConstI64 i64x1 const_i64=1
node $max = ConstI64 i64x1 const_i64=16
node $n = SysArgv i64x1 a=$z b=0 c=$z d=$max
node $w = SysWrite i64x1 a=$one b=0 c=$z d=$n
node $code = ConstI64 i64x1 const_i64={raw_code}
node $ex = SysExit i64x1 a=$code b=0
node $e0 = End i64x1 a=0 b=0
output $f0
"
        );
        let p_fn = assemble_rls(&fn_rls).map_err(|e| e.to_string())?;
        let (ec2, so2, se2, ret2) = assert_tier0_eq_aot_io(
            &p_fn,
            &format!("sysexit_fn_{expected_exit}_{raw_code}"),
            &[b"ok!".to_vec()],
            &[],
            None,
            None,
        )?;
        assert_eq!(ec2, expected_exit);
        assert_eq!(
            so2, b"ok!",
            "SysExit stdout must contain only SysWrite bytes"
        );
        assert!(se2.is_empty());
        assert_eq!(ret2, None);
    }

    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "comprehensive AC-3 Tier 0 == ELF64 AOT tests for file/dir/stat/clock syscalls, runtime cap boundaries, OOB traps, and register preservation"
)]
fn test_v07_fs_and_clock_syscalls_tier0_vs_aot() -> Result<(), String> {
    // 1. File create, write, close, FD reuse (fd==3 again), read, EOF, fstat, newfstatat (AT_FDCWD + dirfd + AT_SYMLINK_NOFOLLOW),
    //    missing file (-2), bad fd (-9), close stdio (-1), and live GPR (r8/r9/r10/rbx/r12/r13) + XMM preservation across SysOpenAt/SysStat!
    let dir_t0 = unique_test_dir("fs_full_t0");
    let dir_aot = unique_test_dir("fs_full_aot");
    for d in [&dir_t0, &dir_aot] {
        std::fs::create_dir_all(d.join("sub")).map_err(|e| e.to_string())?;
        std::fs::write(d.join("sub/target.txt"), b"hello-dirfd!").map_err(|e| e.to_string())?;
        #[cfg(unix)]
        std::os::unix::fs::symlink("target.txt", d.join("sub/link.txt"))
            .map_err(|e| e.to_string())?;
        #[cfg(windows)]
        std::fs::copy(d.join("sub/target.txt"), d.join("sub/link.txt"))
            .map_err(|e| e.to_string())?;
    }

    // Program exercises:
    // - arg0 = "created.txt", arg1 = "sub", arg2 = "target.txt", arg3 = "link.txt", arg4 = "missing.txt"
    // - Keeps 8 live I64 values + 4 live F64 values across SysOpenAt, SysWrite, SysStat, SysRead, SysClose!
    let full_fs_rls = "\
cap STDIO|FS_READ|FS_WRITE
proof 1 rule=region_decl target=0 lo=256 hi=256 witness=u8:plain
proof 2 rule=region_decl target=1 lo=32 hi=32 witness=i64:plain
node $z = ConstI64 i64x1 const_i64=0
node $one = ConstI64 i64x1 const_i64=1
node $two = ConstI64 i64x1 const_i64=2
node $three = ConstI64 i64x1 const_i64=3
node $four = ConstI64 i64x1 const_i64=4
node $atcwd = ConstI64 i64x1 const_i64=-100
node $flags_w = ConstI64 i64x1 const_i64=577
node $flags_dir = ConstI64 i64x1 const_i64=65536
node $flags_nofollow = ConstI64 i64x1 const_i64=256
node $mode644 = ConstI64 i64x1 const_i64=420
node $max32 = ConstI64 i64x1 const_i64=32
node $off32 = ConstI64 i64x1 const_i64=32
node $off64 = ConstI64 i64x1 const_i64=64
node $off96 = ConstI64 i64x1 const_i64=96
node $off128 = ConstI64 i64x1 const_i64=128
node $off160 = ConstI64 i64x1 const_i64=160
node $off8 = ConstI64 i64x1 const_i64=8
node $off16 = ConstI64 i64x1 const_i64=16
node $badfd = ConstI64 i64x1 const_i64=99

# Live GPR + XMM values that MUST survive SysOpenAt/SysStat/SysRead/SysWrite/SysClose intact:
node $g1 = Add i64x1 a=$one b=$two
node $g2 = Add i64x1 a=$g1 b=$three
node $g3 = Add i64x1 a=$g2 b=$four
node $g4 = Add i64x1 a=$g3 b=$off8
node $g5 = Add i64x1 a=$g4 b=$off16
node $g6 = Add i64x1 a=$g5 b=$max32
node $g7 = Add i64x1 a=$g6 b=$off64
node $g8 = Add i64x1 a=$g7 b=$off96
node $f1 = ConstF64 f64x1 const=1.25
node $f2 = ConstF64 f64x1 const=2.5
node $f3 = Add f64x1 a=$f1 b=$f2
node $f4 = Mul f64x1 a=$f3 b=$f2
node $f5 = Add f64x1 a=$f4 b=$f1
node $f6 = Add f64x1 a=$f5 b=$f3

# Copy all 5 path args into region 0 at offsets 0, 32, 64, 96, 128
node $l0 = SysArgv i64x1 a=$z b=0 c=$z d=$max32
node $l1 = SysArgv i64x1 a=$one b=0 c=$off32 d=$max32
node $l2 = SysArgv i64x1 a=$two b=0 c=$off64 d=$max32
node $l3 = SysArgv i64x1 a=$three b=0 c=$off96 d=$max32
node $l4 = SysArgv i64x1 a=$four b=0 c=$off128 d=$max32

# Create created.txt, write its name bytes (11B), close, reopen -> FD reuse (must be 3 again!)
node $ca_w = CallArg i64x1 a=$z b=$l0 c=$flags_w d=$mode644
node $fd_w = SysOpenAt i64x1 a=$atcwd b=0
node $nw = SysWrite i64x1 a=$fd_w b=0 c=$z d=$l0
node $cl_w = SysClose i64x1 a=$fd_w b=0

node $ca_r = CallArg i64x1 a=$z b=$l0 c=$z d=$z
node $fd_r = SysOpenAt i64x1 a=$atcwd b=0
node $nr1 = SysRead i64x1 a=$fd_r b=0 c=$off160 d=$max32
node $nr2 = SysRead i64x1 a=$fd_r b=0 c=$off160 d=$max32
node $w_echo = SysWrite i64x1 a=$one b=0 c=$off160 d=$nr1
node $st_fd = SysStat i64x1 a=$fd_r b=none c=1 d=$z
node $sz_created = RegionLoad i64x1 a=1 b=$z
node $cl_r = SysClose i64x1 a=$fd_r b=0

# Open directory 'sub' with O_RDONLY | O_DIRECTORY, open & read 'target.txt' relative to dirfd,
# stat 'link.txt' with AT_SYMLINK_NOFOLLOW vs follow-symlink!
node $ca_dir = CallArg i64x1 a=$off32 b=$l1 c=$flags_dir d=$z
node $dirfd = SysOpenAt i64x1 a=$atcwd b=0
node $ca_sub = CallArg i64x1 a=$off64 b=$l2 c=$z d=$z
node $fd_sub = SysOpenAt i64x1 a=$dirfd b=0
node $nr_sub = SysRead i64x1 a=$fd_sub b=0 c=$off160 d=$max32
node $w_sub = SysWrite i64x1 a=$one b=0 c=$off160 d=$nr_sub
node $cl_sub = SysClose i64x1 a=$fd_sub b=0

node $ca_lstat = CallArg i64x1 a=$off96 b=$l3 c=$flags_nofollow
node $st_link = SysStat i64x1 a=$dirfd b=0 c=1 d=$off8
node $sz_link = RegionLoad i64x1 a=1 b=$off8

node $ca_fstat = CallArg i64x1 a=$off96 b=$l3 c=$z
node $st_follow = SysStat i64x1 a=$dirfd b=0 c=1 d=$off16
node $sz_follow = RegionLoad i64x1 a=1 b=$off16

node $cl_dir = SysClose i64x1 a=$dirfd b=0

# Error checks: missing file (-2), bad fd close (-9), close fd 0/1/2 (-1), read bad fd (-9)
node $ca_miss = CallArg i64x1 a=$off128 b=$l4 c=$z d=$z
node $e_miss = SysOpenAt i64x1 a=$atcwd b=0
node $e_cl_bad = SysClose i64x1 a=$badfd b=0
node $e_cl_0 = SysClose i64x1 a=$z b=0
node $e_cl_1 = SysClose i64x1 a=$one b=0
node $e_cl_2 = SysClose i64x1 a=$two b=0
node $e_rd_bad = SysRead i64x1 a=$badfd b=0 c=$off160 d=$one

# Combine live GPRs & XMMs after all syscalls to prove zero register clobber!
node $fsum1 = Add f64x1 a=$f3 b=$f4
node $fsum2 = Add f64x1 a=$f5 b=$f6
node $fsum = Add f64x1 a=$fsum1 b=$fsum2
node $fsum_i = Cast i64x1 a=$fsum
node $gsum1 = Add i64x1 a=$g1 b=$g2
node $gsum2 = Add i64x1 a=$g3 b=$g4
node $gsum3 = Add i64x1 a=$g5 b=$g6
node $gsum4 = Add i64x1 a=$g7 b=$g8
node $gsum_a = Add i64x1 a=$gsum1 b=$gsum2
node $gsum_b = Add i64x1 a=$gsum3 b=$gsum4
node $gsum = Add i64x1 a=$gsum_a b=$gsum_b

node $r1 = Add i64x1 a=$fd_w b=$fd_r
node $r2 = Add i64x1 a=$nw b=$nr1
node $r3 = Add i64x1 a=$nr2 b=$sz_created
node $r4 = Add i64x1 a=$sz_link b=$sz_follow
node $r5 = Add i64x1 a=$e_miss b=$e_cl_bad
node $r6 = Add i64x1 a=$e_cl_0 b=$e_cl_1
node $r7 = Add i64x1 a=$e_cl_2 b=$e_rd_bad
node $r8 = Add i64x1 a=$st_fd b=$st_link
node $r9 = Add i64x1 a=$st_follow b=$cl_w
node $r10 = Add i64x1 a=$cl_r b=$cl_sub
node $r11 = Add i64x1 a=$cl_dir b=$w_echo
node $r12 = Add i64x1 a=$w_sub b=$fsum_i
node $t1 = Add i64x1 a=$r1 b=$r2
node $t2 = Add i64x1 a=$r3 b=$r4
node $t3 = Add i64x1 a=$r5 b=$r6
node $t4 = Add i64x1 a=$r7 b=$r8
node $t5 = Add i64x1 a=$r9 b=$r10
node $t6 = Add i64x1 a=$r11 b=$r12
node $u1 = Add i64x1 a=$t1 b=$t2
node $u2 = Add i64x1 a=$t3 b=$t4
node $u3 = Add i64x1 a=$t5 b=$t6
node $v1 = Add i64x1 a=$u1 b=$u2
node $v2 = Add i64x1 a=$u3 b=$gsum
node $final = Add i64x1 a=$v1 b=$v2
output $final
";
    let full_prog = assemble_rls(full_fs_rls).map_err(|e| format!("asm full_fs: {e}"))?;
    let fs_args = vec![
        b"created.txt".to_vec(),
        b"sub".to_vec(),
        b"target.txt".to_vec(),
        b"link.txt".to_vec(),
        b"missing.txt".to_vec(),
    ];
    let (code, stdout, stderr, ret) = assert_tier0_eq_aot_io(
        &full_prog,
        "full_fs",
        &fs_args,
        &[],
        Some(&dir_t0),
        Some(&dir_aot),
    )?;
    assert_eq!(code, 0);
    assert_eq!(stdout, b"created.txthello-dirfd!");
    assert!(stderr.is_empty());
    // Exact check: fd_w(3) + fd_r(3) + nw(11) + nr1(11) + nr2(0) + sz_created(11) + sz_link(10 on Unix symlink "target.txt", 12 on Windows copy) + sz_follow(12, "hello-dirfd!")
    // + e_miss(-2) + e_cl_bad(-9) + e_cl_0(-1) + e_cl_1(-1) + e_cl_2(-1) + e_rd_bad(-9) + w_echo(11) + w_sub(12)
    // + fsum_i(floor(3.75 + 9.375 + 10.625 + 14.375) = 38) + gsum(3+6+10+18+34+66+130+226 = 493)
    let expected_sz_link = if cfg!(windows) { 12 } else { 10 };
    assert_eq!(
        ret,
        Some(
            3 + 3 + 11 + 11 + 11 + expected_sz_link + 12 - 2 - 9 - 1 - 1 - 1 - 9
                + 11
                + 12
                + 38
                + 493
        )
    );
    assert_eq!(
        std::fs::read(dir_t0.join("created.txt")).map_err(|e| e.to_string())?,
        b"created.txt"
    );
    assert_eq!(
        std::fs::read(dir_aot.join("created.txt")).map_err(|e| e.to_string())?,
        b"created.txt"
    );

    // 2. Verify all 8 canonical SysStat fields against std::fs::metadata bit-for-bit across Tier 0 == ELF64 AOT.
    let stat8_rls = "\
cap STDIO|FS_READ
proof 1 rule=region_decl target=0 lo=128 hi=128 witness=u8:plain
proof 2 rule=region_decl target=1 lo=16 hi=16 witness=i64:plain
node $z = ConstI64 i64x1 const_i64=0
node $one = ConstI64 i64x1 const_i64=1
node $atcwd = ConstI64 i64x1 const_i64=-100
node $max = ConstI64 i64x1 const_i64=128
node $plen = SysArgv i64x1 a=$z b=0 c=$z d=$max
node $ca = CallArg i64x1 a=$z b=$plen c=$z
node $rc = SysStat i64x1 a=$atcwd b=0 c=1 d=$z
node $c0 = ConstI64 i64x1 const_i64=0
node $c1 = ConstI64 i64x1 const_i64=1
node $c2 = ConstI64 i64x1 const_i64=2
node $c3 = ConstI64 i64x1 const_i64=3
node $c4 = ConstI64 i64x1 const_i64=4
node $c5 = ConstI64 i64x1 const_i64=5
node $c6 = ConstI64 i64x1 const_i64=6
node $c7 = ConstI64 i64x1 const_i64=7
node $f0 = RegionLoad i64x1 a=1 b=$c0
node $f1 = RegionLoad i64x1 a=1 b=$c1
node $f2 = RegionLoad i64x1 a=1 b=$c2
node $f3 = RegionLoad i64x1 a=1 b=$c3
node $f4 = RegionLoad i64x1 a=1 b=$c4
node $f5 = RegionLoad i64x1 a=1 b=$c5
node $f6 = RegionLoad i64x1 a=1 b=$c6
node $f7 = RegionLoad i64x1 a=1 b=$c7
node $x0 = BitXor i64x1 a=$f0 b=$f1
node $x1 = BitXor i64x1 a=$f2 b=$f3
node $x2 = BitXor i64x1 a=$f4 b=$f5
node $x3 = BitXor i64x1 a=$f6 b=$f7
node $y0 = BitXor i64x1 a=$x0 b=$x1
node $y1 = BitXor i64x1 a=$x2 b=$x3
node $y = BitXor i64x1 a=$y0 b=$y1
node $res = Add i64x1 a=$y b=$rc
output $res
";
    let stat8_prog = assemble_rls(stat8_rls).map_err(|e| e.to_string())?;
    let target_file = dir_t0.join("sub/target.txt");
    let meta = std::fs::metadata(&target_file).map_err(|e| e.to_string())?;
    #[cfg(unix)]
    let expected_xor = {
        #[expect(
            clippy::cast_possible_wrap,
            reason = "canonical bit-cast of Linux stat u64 fields"
        )]
        let v = (meta.size() as i64)
            ^ i64::from(meta.mode())
            ^ meta.mtime()
            ^ meta.mtime_nsec()
            ^ (meta.ino() as i64)
            ^ (meta.dev() as i64)
            ^ (meta.nlink() as i64)
            ^ ((i64::from(meta.uid()) << 32) | i64::from(meta.gid()));
        v
    };
    #[cfg(windows)]
    let expected_xor = {
        let ft = meta.file_type();
        let mode: i64 = if ft.is_symlink() {
            0o120_777
        } else if ft.is_dir() {
            0o040_755
        } else {
            0o100_644
        };
        let (mtime_sec, mtime_nsec) = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map_or((0i64, 0i64), |d| {
                (
                    i64::try_from(d.as_secs()).unwrap_or(0),
                    i64::from(d.subsec_nanos()),
                )
            });
        let size = i64::try_from(meta.len()).unwrap_or(i64::MAX);
        size ^ mode ^ mtime_sec ^ mtime_nsec ^ 1
    };
    #[cfg(not(any(unix, windows)))]
    let expected_xor = {
        // Mirrors the portable stat-field subset the engine reports on
        // targets with no platform stat metadata: [size, mode, 0, 0, 0, 0, 1, 0].
        let mode: i64 = if meta.is_dir() { 0o040_755 } else { 0o100_644 };
        let size = i64::try_from(meta.len()).unwrap_or(i64::MAX);
        size ^ mode ^ 1
    };
    let target_arg = path_to_arg_bytes(&target_file);
    let (_ec, _so, _se, stat_xor) =
        assert_tier0_eq_aot_io(&stat8_prog, "stat8_fields", &[target_arg], &[], None, None)?;
    assert_eq!(stat_xor, Some(expected_xor));

    // 3. Runtime capability sub-boundaries (identical in Tier 0 == ELF64 AOT):
    // 3a. CAP_FS_READ only: SysOpenAt(O_WRONLY/O_RDWR/O_CREAT/O_TRUNC/O_APPEND) -> -1; disallowed flag -> -22;
    //     SysRead(fd=0) -> -1; SysRead(fd=1/2/-1) -> -9; path validation (empty -> -2, interior NUL -> -22, >=4096 -> -36) on LEASED region!
    let ro_bounds_rls = "\
cap FS_READ
proof 1 rule=region_decl target=0 lo=4100 hi=4100 witness=u8:plain
node $z = ConstI64 i64x1 const_i64=0
node $one = ConstI64 i64x1 const_i64=1
node $two = ConstI64 i64x1 const_i64=2
node $neg1 = ConstI64 i64x1 const_i64=-1
node $atcwd = ConstI64 i64x1 const_i64=-100
node $bad_flag = ConstI64 i64x1 const_i64=4194304
node $f_creat = ConstI64 i64x1 const_i64=64
node $f_trunc = ConstI64 i64x1 const_i64=512
node $f_append = ConstI64 i64x1 const_i64=1024
node $c_a = ConstI64 i64x1 const_i64=97
node $u8_a = Cast u8x1 a=$c_a
node $st0 = RegionStore u8x1 a=0 b=$z c=$u8_a
node $st2 = RegionStore u8x1 a=0 b=$two c=$u8_a
node $len3 = ConstI64 i64x1 const_i64=3
node $len4096 = ConstI64 i64x1 const_i64=4096

# Lease region 0 during SysOpenAt calls (proves path validation does NOT mutate region)
node $l = RegionLease u8x1 a=0 b=0
node $ca_bad = CallArg i64x1 a=$z b=$one c=$bad_flag d=$z
node $e_bad_flag = SysOpenAt i64x1 a=$atcwd b=0
node $ca_wo = CallArg i64x1 a=$z b=$one c=$one d=$z
node $e_wo = SysOpenAt i64x1 a=$atcwd b=0
node $ca_rw = CallArg i64x1 a=$z b=$one c=$two d=$z
node $e_rw = SysOpenAt i64x1 a=$atcwd b=0
node $ca_cr = CallArg i64x1 a=$z b=$one c=$f_creat d=$z
node $e_cr = SysOpenAt i64x1 a=$atcwd b=0
node $ca_tr = CallArg i64x1 a=$z b=$one c=$f_trunc d=$z
node $e_tr = SysOpenAt i64x1 a=$atcwd b=0
node $ca_ap = CallArg i64x1 a=$z b=$one c=$f_append d=$z
node $e_ap = SysOpenAt i64x1 a=$atcwd b=0
node $ca_empty = CallArg i64x1 a=$z b=$z c=$z d=$z
node $e_empty = SysOpenAt i64x1 a=$atcwd b=0
node $ca_nul = CallArg i64x1 a=$z b=$len3 c=$z d=$z
node $e_nul = SysOpenAt i64x1 a=$atcwd b=0
node $ca_long = CallArg i64x1 a=$z b=$len4096 c=$z d=$z
node $e_long = SysOpenAt i64x1 a=$atcwd b=0
node $u = RegionEndLease u8x1 a=0 b=0

node $e_r0 = SysRead i64x1 a=$z b=0 c=$z d=$one
node $e_r1 = SysRead i64x1 a=$one b=0 c=$z d=$one
node $e_r2 = SysRead i64x1 a=$two b=0 c=$z d=$one
node $e_rn = SysRead i64x1 a=$neg1 b=0 c=$z d=$one

node $s1 = Add i64x1 a=$e_bad_flag b=$e_wo
node $s2 = Add i64x1 a=$e_rw b=$e_cr
node $s3 = Add i64x1 a=$e_tr b=$e_ap
node $s4 = Add i64x1 a=$e_empty b=$e_nul
node $s5 = Add i64x1 a=$e_long b=$e_r0
node $s6 = Add i64x1 a=$e_r1 b=$e_r2
node $t1 = Add i64x1 a=$s1 b=$s2
node $t2 = Add i64x1 a=$s3 b=$s4
node $t3 = Add i64x1 a=$s5 b=$s6
node $u1 = Add i64x1 a=$t1 b=$t2
node $u2 = Add i64x1 a=$t3 b=$e_rn
node $res = Add i64x1 a=$u1 b=$u2
output $res
";
    let ro_prog = assemble_rls(ro_bounds_rls).map_err(|e| e.to_string())?;
    let (_c, _so, _se, ro_val) =
        assert_tier0_eq_aot_io(&ro_prog, "ro_sub_bounds", &[], &[], None, None)?;
    // -22 + (-1)*5 + (-2) + (-22) + (-36) + (-1) + (-9)*3 = -115
    assert_eq!(ro_val, Some(-22 - 5 - 2 - 22 - 36 - 1 - 27));

    // 3b. CAP_FS_WRITE only: SysOpenAt(O_RDONLY / O_RDWR) -> -1; SysWrite(fd=1/2) -> -1; SysWrite(fd=0/-1) -> -9.
    let wo_bounds_rls = "\
cap FS_WRITE
proof 1 rule=region_decl target=0 lo=16 hi=16 witness=u8:plain
node $z = ConstI64 i64x1 const_i64=0
node $one = ConstI64 i64x1 const_i64=1
node $two = ConstI64 i64x1 const_i64=2
node $neg1 = ConstI64 i64x1 const_i64=-1
node $atcwd = ConstI64 i64x1 const_i64=-100
node $ca_ro = CallArg i64x1 a=$z b=$one c=$z d=$z
node $e_ro = SysOpenAt i64x1 a=$atcwd b=0
node $ca_rw = CallArg i64x1 a=$z b=$one c=$two d=$z
node $e_rw = SysOpenAt i64x1 a=$atcwd b=0
node $e_w0 = SysWrite i64x1 a=$z b=0 c=$z d=$one
node $e_wn = SysWrite i64x1 a=$neg1 b=0 c=$z d=$one
node $e_w1 = SysWrite i64x1 a=$one b=0 c=$z d=$one
node $e_w2 = SysWrite i64x1 a=$two b=0 c=$z d=$one
node $s1 = Add i64x1 a=$e_ro b=$e_rw
node $s2 = Add i64x1 a=$e_w0 b=$e_wn
node $s3 = Add i64x1 a=$e_w1 b=$e_w2
node $t1 = Add i64x1 a=$s1 b=$s2
node $res = Add i64x1 a=$t1 b=$s3
output $res
";
    let wo_prog = assemble_rls(wo_bounds_rls).map_err(|e| e.to_string())?;
    let (_c, _so, _se, wo_val) =
        assert_tier0_eq_aot_io(&wo_prog, "wo_sub_bounds", &[], &[], None, None)?;
    // -1 - 1 - 9 - 9 - 1 - 1 = -22
    assert_eq!(wo_val, Some(-22));

    // 3c. CAP_STDIO only: SysRead(fd=3) -> -1; SysWrite(fd=3) -> -1; SysRead(fd=0) reads stdin, SysWrite(fd=2) writes stderr!
    let stdio_only_rls = "\
cap STDIO
proof 1 rule=region_decl target=0 lo=32 hi=32 witness=u8:plain
node $z = ConstI64 i64x1 const_i64=0
node $two = ConstI64 i64x1 const_i64=2
node $three = ConstI64 i64x1 const_i64=3
node $len = ConstI64 i64x1 const_i64=16
node $nr = SysRead i64x1 a=$z b=0 c=$z d=$len
node $w_err = SysWrite i64x1 a=$two b=0 c=$z d=$nr
node $e_r3 = SysRead i64x1 a=$three b=0 c=$z d=$len
node $e_w3 = SysWrite i64x1 a=$three b=0 c=$z d=$len
node $s1 = Add i64x1 a=$nr b=$w_err
node $s2 = Add i64x1 a=$e_r3 b=$e_w3
node $res = Add i64x1 a=$s1 b=$s2
output $res
";
    let stdio_prog = assemble_rls(stdio_only_rls).map_err(|e| e.to_string())?;
    let (_c, so_s, se_s, sv) = assert_tier0_eq_aot_io(
        &stdio_prog,
        "stdio_only_bounds",
        &[],
        b"from-stdin",
        None,
        None,
    )?;
    assert!(so_s.is_empty());
    assert_eq!(se_s, b"from-stdin");
    assert_eq!(sv, Some(10 + 10 - 1 - 1));

    // 4. Region slice OOB traps on SysOpenAt, SysRead, SysWrite, SysStat (out_off + 8 > len).
    let oob_stat_rls = "\
cap FS_READ
proof 1 rule=region_decl target=0 lo=8 hi=8 witness=i64:plain
node $fd = ConstI64 i64x1 const_i64=3
node $off = ConstI64 i64x1 const_i64=1
node $r = SysStat i64x1 a=$fd b=none c=0 d=$off
output $r
";
    assert_tier0_and_aot_trap_oob(
        &assemble_rls(oob_stat_rls).map_err(|e| e.to_string())?,
        "stat_out_oob",
        &[],
        &[],
    )?;

    let oob_read_rls = "\
cap STDIO
proof 1 rule=region_decl target=0 lo=8 hi=8 witness=u8:plain
node $z = ConstI64 i64x1 const_i64=0
node $len = ConstI64 i64x1 const_i64=9
node $r = SysRead i64x1 a=$z b=0 c=$z d=$len
output $r
";
    assert_tier0_and_aot_trap_oob(
        &assemble_rls(oob_read_rls).map_err(|e| e.to_string())?,
        "read_oob",
        &[],
        &[],
    )?;

    let oob_write_rls = "\
cap STDIO
proof 1 rule=region_decl target=0 lo=8 hi=8 witness=u8:plain
node $one = ConstI64 i64x1 const_i64=1
node $off = ConstI64 i64x1 const_i64=5
node $len = ConstI64 i64x1 const_i64=4
node $r = SysWrite i64x1 a=$one b=0 c=$off d=$len
output $r
";
    assert_tier0_and_aot_trap_oob(
        &assemble_rls(oob_write_rls).map_err(|e| e.to_string())?,
        "write_oob",
        &[],
        &[],
    )?;

    let oob_open_rls = "\
cap FS_READ
proof 1 rule=region_decl target=0 lo=8 hi=8 witness=u8:plain
node $atcwd = ConstI64 i64x1 const_i64=-100
node $off = ConstI64 i64x1 const_i64=4
node $len = ConstI64 i64x1 const_i64=5
node $z = ConstI64 i64x1 const_i64=0
node $ca = CallArg i64x1 a=$off b=$len c=$z d=$z
node $r = SysOpenAt i64x1 a=$atcwd b=0
output $r
";
    assert_tier0_and_aot_trap_oob(
        &assemble_rls(oob_open_rls).map_err(|e| e.to_string())?,
        "open_oob",
        &[],
        &[],
    )?;

    // 5. SysClockGettime within-tier verification (no cross-run raw timestamp equality):
    //    CLOCK_MONOTONIC (1): t1 >= 0 && t2 >= t1;
    //    CLOCK_REALTIME (0): > 1_577_836_800_000_000_000;
    //    Unknown clock IDs (-1, 2, 7) -> -22 (-EINVAL).
    let clock_rls = "\
cap CLOCK
node $c_real = ConstI64 i64x1 const_i64=0
node $c_mono = ConstI64 i64x1 const_i64=1
node $c_bad1 = ConstI64 i64x1 const_i64=-1
node $c_bad2 = ConstI64 i64x1 const_i64=2
node $c_bad7 = ConstI64 i64x1 const_i64=7
node $t_real = SysClockGettime i64x1 a=$c_real b=0
node $t1 = SysClockGettime i64x1 a=$c_mono b=0
node $t2 = SysClockGettime i64x1 a=$c_mono b=0
node $e1 = SysClockGettime i64x1 a=$c_bad1 b=0
node $e2 = SysClockGettime i64x1 a=$c_bad2 b=0
node $e7 = SysClockGettime i64x1 a=$c_bad7 b=0
node $min_unix = ConstI64 i64x1 const_i64=1577836800000000000
node $ok_real = CmpGt maskx1 a=$t_real b=$min_unix
node $zero = ConstI64 i64x1 const_i64=0
node $neg_t1 = CmpLt maskx1 a=$t1 b=$zero
node $ok_t1 = MaskNot maskx1 a=$neg_t1
node $lt_mono = CmpLt maskx1 a=$t2 b=$t1
node $ok_mono = MaskNot maskx1 a=$lt_mono
node $m1 = MaskAnd maskx1 a=$ok_real b=$ok_t1
node $m2 = MaskAnd maskx1 a=$m1 b=$ok_mono
node $ok_i = Cast i64x1 a=$m2
node $es1 = Add i64x1 a=$e1 b=$e2
node $es2 = Add i64x1 a=$es1 b=$e7
node $k100 = ConstI64 i64x1 const_i64=100
node $ok_scaled = Mul i64x1 a=$ok_i b=$k100
node $res = Add i64x1 a=$ok_scaled b=$es2
output $res
";
    let clock_prog = assemble_rls(clock_rls).map_err(|e| e.to_string())?;
    let (_ec, _so, _se, clk_val) =
        assert_tier0_eq_aot_io(&clock_prog, "clock_within_tier", &[], &[], None, None)?;
    // ok_i(1)*100 + (-22)*3 = 34
    assert_eq!(clk_val, Some(34));

    let _ = std::fs::remove_dir_all(&dir_t0);
    let _ = std::fs::remove_dir_all(&dir_aot);
    // Keep `AotError` used cleanly for trap assertion via `run_compiled_executable_with_io` as well.
    let oob_exe = test_exe_path("read_oob_api");
    compile_rl_to_executable(
        &assemble_rls(oob_read_rls).map_err(|e| e.to_string())?,
        &oob_exe,
    )
    .map_err(|e| e.to_string())?;
    let api_res = run_compiled_executable_with_io(&oob_exe, &[], &[], None);
    let _ = std::fs::remove_file(&oob_exe);
    assert!(matches!(api_res, Err(AotError::GatherOutOfBounds)));

    Ok(())
}

#[cfg(unix)]
fn spawn_with_sh_output(
    sh_script: &str,
    sh_args: &[&std::ffi::OsStr],
    cwd: Option<&Path>,
    tag: &str,
) -> Result<std::process::Output, String> {
    let mut attempt = 0u32;
    loop {
        let mut cmd = std::process::Command::new("/bin/sh");
        cmd.arg("-c").arg(sh_script).arg("sh");
        for a in sh_args {
            cmd.arg(a);
        }
        if let Some(dir) = cwd {
            cmd.current_dir(dir);
        }
        match cmd.output() {
            Ok(out)
                if out.status.code() == Some(126)
                    && String::from_utf8_lossy(&out.stderr).contains("Text file busy")
                    && attempt < 200 =>
            {
                attempt += 1;
                std::thread::sleep(std::time::Duration::from_micros(250));
            }
            Ok(out) => return Ok(out),
            Err(e) if e.raw_os_error() == Some(26) && attempt < 200 => {
                attempt += 1;
                std::thread::sleep(std::time::Duration::from_micros(250));
            }
            Err(e) => return Err(format!("{tag}: /bin/sh spawn failed: {e}")),
        }
    }
}

#[cfg(unix)]
fn split_aot_stdout_and_scalar<'a>(stdout: &'a [u8], tag: &str) -> Result<(&'a [u8], i64), String> {
    if stdout.len() < 8 {
        return Err(format!(
            "{tag}: expected >= 8 stdout bytes for scalar return, got {}",
            stdout.len()
        ));
    }
    let split_at = stdout.len() - 8;
    let (stream, trailer) = stdout.split_at(split_at);
    let trailer_bytes: [u8; 8] = trailer
        .try_into()
        .map_err(|_e| format!("{tag}: failed to slice 8-byte scalar trailer"))?;
    Ok((stream, i64::from_le_bytes(trailer_bytes)))
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "comprehensive security test covering inherited host FD isolation, VFD numbering, per-kind CAP_FS vs CAP_NET checks, and all 4 r15 cost tiers"
)]
fn test_v07_inherited_host_fd_isolation_and_vfd_table() -> Result<(), String> {
    #[cfg(unix)]
    {
        let secret_bytes = b"TOP_SECRET_HOST_FD3_CONTENT";

        // 1. `!needs_vfd_table` binary spawned with inherited host `os_fd = 3` (without FD_CLOEXEC).
        //    Must return `-9` (-EBADF) on SysRead(3), SysWrite(3), SysClose(3), SysStat(fd=3),
        //    and relative SysStat(dirfd=3, "x") without reading, modifying, or closing host fd 3.
        let no_vfd_dir = unique_test_dir("inherited_no_vfd");
        let no_vfd_secret = no_vfd_dir.join("secret_host.txt");
        std::fs::write(&no_vfd_secret, secret_bytes).map_err(|e| e.to_string())?;

        let no_vfd_rls = "\
cap STDIO|FS_READ|FS_WRITE
proof 1 rule=region_decl target=0 lo=64 hi=64 witness=u8:plain
proof 2 rule=region_decl target=1 lo=16 hi=16 witness=i64:plain
node $z = ConstI64 i64x1 const_i64=0
node $one = ConstI64 i64x1 const_i64=1
node $three = ConstI64 i64x1 const_i64=3
node $four = ConstI64 i64x1 const_i64=4
node $off16 = ConstI64 i64x1 const_i64=16
node $off32 = ConstI64 i64x1 const_i64=32
node $ch_x = ConstI64 i64x1 const_i64=120
node $u8_x = Cast u8x1 a=$ch_x
node $st_w = RegionStore u8x1 a=0 b=$z c=$u8_x
node $st_p = RegionStore u8x1 a=0 b=$off16 c=$u8_x
node $r3 = SysRead i64x1 a=$three b=0 c=$off32 d=$four
node $w3 = SysWrite i64x1 a=$three b=0 c=$z d=$four
node $c3 = SysClose i64x1 a=$three b=0
node $sf3 = SysStat i64x1 a=$three b=none c=1 d=$z
node $ca_sp = CallArg i64x1 a=$off16 b=$one c=$z
node $sp3 = SysStat i64x1 a=$three b=0 c=1 d=$z
node $rd_byte_u8 = RegionLoad u8x1 a=0 b=$off32
node $rd_byte = Cast i64x1 a=$rd_byte_u8
node $s1 = Add i64x1 a=$r3 b=$w3
node $s2 = Add i64x1 a=$c3 b=$sf3
node $s3 = Add i64x1 a=$s1 b=$s2
node $s4 = Add i64x1 a=$s3 b=$sp3
node $res = Add i64x1 a=$s4 b=$rd_byte
output $res
";
        let no_vfd_prog = assemble_rls(no_vfd_rls).map_err(|e| e.to_string())?;
        assert!(!no_vfd_prog.needs_vfd_table());
        assert!(no_vfd_prog.needs_path_scratch());

        let t0_no_vfd = execute_tier0_with_io(
            &no_vfd_prog,
            &[],
            &Tier0IoEnv {
                args: &[],
                stdin: &[],
                cwd: Some(&no_vfd_dir),
            },
        )
        .map_err(|e| format!("no_vfd Tier 0 failed: {e}"))?;
        let t0_no_vfd_val = scalar_i64_of(&t0_no_vfd.report.ok_or("missing report")?.output)?;
        assert_eq!(t0_no_vfd_val, -45); // 5 * (-9) + 0 unread byte

        let no_vfd_exe = test_exe_path("inherited_no_vfd");
        compile_rl_to_executable(&no_vfd_prog, &no_vfd_exe).map_err(|e| e.to_string())?;
        let no_vfd_out = spawn_with_sh_output(
            r#"exec 3<>"$1" && exec "$2""#,
            &[no_vfd_secret.as_os_str(), no_vfd_exe.as_os_str()],
            Some(&no_vfd_dir),
            "inherited_no_vfd",
        );
        let _ = std::fs::remove_file(&no_vfd_exe);
        let no_vfd_out = no_vfd_out?;
        assert_eq!(no_vfd_out.status.code(), Some(0));
        assert!(no_vfd_out.stderr.is_empty());
        let (no_vfd_stream, aot_no_vfd_val) =
            split_aot_stdout_and_scalar(&no_vfd_out.stdout, "inherited_no_vfd")?;
        assert!(no_vfd_stream.is_empty());
        assert_eq!(aot_no_vfd_val, t0_no_vfd_val);
        assert_eq!(
            std::fs::read(&no_vfd_secret).map_err(|e| e.to_string())?,
            secret_bytes,
            "inherited host fd 3 file must remain unread and unmodified by !needs_vfd_table AOT"
        );
        let _ = std::fs::remove_dir_all(&no_vfd_dir);

        // 2. `needs_vfd_table` binary spawned with inherited host `os_fd = 3` (without FD_CLOEXEC):
        //    - Before opening any file: SysRead(3), SysWrite(3), SysClose(3), SysStat(fd=3),
        //      SysStat(dirfd=3, "own.txt"), and SysOpenAt(dirfd=3, "own.txt", ...) all return `-9`.
        //    - Opening "own.txt" via AT_FDCWD returns virtual FD `3` (matching Tier 0 bit-for-bit
        //      even though host `os_fd 3` is occupied by `<secret_host_file>`), writes/reads "own.txt",
        //      closes vfd 3, rejects subsequent SysRead(3) with `-9`, reuses vfd 3 on reopen, and
        //      leaves `<secret_host_file>` completely intact.
        let vfd_dir_t0 = unique_test_dir("inherited_vfd_t0");
        let vfd_dir_aot = unique_test_dir("inherited_vfd_aot");
        let vfd_secret = vfd_dir_aot.join("secret_host.txt");
        std::fs::write(&vfd_secret, secret_bytes).map_err(|e| e.to_string())?;

        let vfd_rls = "\
cap STDIO|FS_READ|FS_WRITE
proof 1 rule=region_decl target=0 lo=128 hi=128 witness=u8:plain
proof 2 rule=region_decl target=1 lo=16 hi=16 witness=i64:plain
node $z = ConstI64 i64x1 const_i64=0
node $one = ConstI64 i64x1 const_i64=1
node $three = ConstI64 i64x1 const_i64=3
node $four = ConstI64 i64x1 const_i64=4
node $fd1024 = ConstI64 i64x1 const_i64=1024
node $atcwd = ConstI64 i64x1 const_i64=-100
node $flags_w = ConstI64 i64x1 const_i64=577
node $mode644 = ConstI64 i64x1 const_i64=420
node $max32 = ConstI64 i64x1 const_i64=32
node $off32 = ConstI64 i64x1 const_i64=32
node $off64 = ConstI64 i64x1 const_i64=64
node $off96 = ConstI64 i64x1 const_i64=96
node $plen = SysArgv i64x1 a=$z b=0 c=$z d=$max32
node $ch_h = ConstI64 i64x1 const_i64=72
node $u8_h = Cast u8x1 a=$ch_h
node $st_h = RegionStore u8x1 a=0 b=$off32 c=$u8_h

# Attempt to access inherited host fd 3 (and out-of-range vfd 1024) before opening any file:
node $e_r3 = SysRead i64x1 a=$three b=0 c=$off64 d=$four
node $e_w3 = SysWrite i64x1 a=$three b=0 c=$off32 d=$four
node $e_c3 = SysClose i64x1 a=$three b=0
node $e_sf3 = SysStat i64x1 a=$three b=none c=1 d=$z
node $ca_sp3 = CallArg i64x1 a=$z b=$plen c=$z
node $e_sp3 = SysStat i64x1 a=$three b=0 c=1 d=$z
node $ca_op3 = CallArg i64x1 a=$z b=$plen c=$z d=$z
node $e_op3 = SysOpenAt i64x1 a=$three b=0
node $e_c1024 = SysClose i64x1 a=$fd1024 b=0
node $rd_before_u8 = RegionLoad u8x1 a=0 b=$off64
node $rd_before = Cast i64x1 a=$rd_before_u8

# Open own.txt -> must allocate vfd == 3 even when host os_fd 3 is occupied!
node $ca_w = CallArg i64x1 a=$z b=$plen c=$flags_w d=$mode644
node $vfd_w = SysOpenAt i64x1 a=$atcwd b=0
node $nw = SysWrite i64x1 a=$vfd_w b=0 c=$z d=$plen
node $cl_w = SysClose i64x1 a=$vfd_w b=0
node $e_after_cl = SysRead i64x1 a=$three b=0 c=$off64 d=$four

# Reopen own.txt -> must reuse vfd == 3, read its contents, echo to stdout, fstat, and close!
node $ca_r = CallArg i64x1 a=$z b=$plen c=$z d=$z
node $vfd_r = SysOpenAt i64x1 a=$atcwd b=0
node $nr = SysRead i64x1 a=$vfd_r b=0 c=$off96 d=$max32
node $echo = SysWrite i64x1 a=$one b=0 c=$off96 d=$nr
node $st_own = SysStat i64x1 a=$vfd_r b=none c=1 d=$z
node $sz_own = RegionLoad i64x1 a=1 b=$z
node $cl_r = SysClose i64x1 a=$vfd_r b=0

# Pack results with distinct multipliers so every individual value is verified:
node $k1000 = ConstI64 i64x1 const_i64=1000
node $k100 = ConstI64 i64x1 const_i64=100
node $err_sum1 = Add i64x1 a=$e_r3 b=$e_w3
node $err_sum2 = Add i64x1 a=$e_c3 b=$e_sf3
node $err_sum3 = Add i64x1 a=$e_sp3 b=$e_op3
node $err_sum4 = Add i64x1 a=$e_c1024 b=$e_after_cl
node $err_a = Add i64x1 a=$err_sum1 b=$err_sum2
node $err_b = Add i64x1 a=$err_sum3 b=$err_sum4
node $err_tot = Add i64x1 a=$err_a b=$err_b
node $vfd_sum = Add i64x1 a=$vfd_w b=$vfd_r
node $vfd_scaled = Mul i64x1 a=$vfd_sum b=$k1000
node $io_sum1 = Add i64x1 a=$nw b=$nr
node $io_sum2 = Add i64x1 a=$echo b=$sz_own
node $io_sum3 = Add i64x1 a=$cl_w b=$cl_r
node $io_sum4 = Add i64x1 a=$st_own b=$rd_before
node $io_a = Add i64x1 a=$io_sum1 b=$io_sum2
node $io_b = Add i64x1 a=$io_sum3 b=$io_sum4
node $io_tot = Add i64x1 a=$io_a b=$io_b
node $io_scaled = Mul i64x1 a=$io_tot b=$k100
node $t1 = Add i64x1 a=$vfd_scaled b=$io_scaled
node $res = Add i64x1 a=$t1 b=$err_tot
output $res
";
        let vfd_prog = assemble_rls(vfd_rls).map_err(|e| e.to_string())?;
        assert!(vfd_prog.needs_vfd_table());

        let own_arg = b"own.txt".to_vec();
        let t0_vfd = execute_tier0_with_io(
            &vfd_prog,
            &[],
            &Tier0IoEnv {
                args: std::slice::from_ref(&own_arg),
                stdin: &[],
                cwd: Some(&vfd_dir_t0),
            },
        )
        .map_err(|e| format!("vfd Tier 0 failed: {e}"))?;
        let t0_vfd_val = scalar_i64_of(&t0_vfd.report.ok_or("missing report")?.output)?;
        // vfd_w(3) + vfd_r(3) = 6 -> 6000; nw(7)+nr(7)+echo(7)+sz_own(7)+0 = 28 -> 2800; 8 * (-9) = -72
        assert_eq!(t0_vfd_val, 6000 + 2800 - 72);
        assert_eq!(t0_vfd.stdout, b"own.txt");

        let vfd_exe = test_exe_path("inherited_vfd");
        compile_rl_to_executable(&vfd_prog, &vfd_exe).map_err(|e| e.to_string())?;
        let vfd_out = spawn_with_sh_output(
            r#"exec 3<>"$1" && exec "$2" "$3""#,
            &[
                vfd_secret.as_os_str(),
                vfd_exe.as_os_str(),
                std::ffi::OsStr::new("own.txt"),
            ],
            Some(&vfd_dir_aot),
            "inherited_vfd",
        );
        let _ = std::fs::remove_file(&vfd_exe);
        let vfd_out = vfd_out?;
        assert_eq!(vfd_out.status.code(), Some(0));
        assert!(vfd_out.stderr.is_empty());
        let (vfd_stream, aot_vfd_val) =
            split_aot_stdout_and_scalar(&vfd_out.stdout, "inherited_vfd")?;
        assert_eq!(vfd_stream, b"own.txt");
        assert_eq!(aot_vfd_val, t0_vfd_val);
        assert_eq!(
            std::fs::read(vfd_dir_aot.join("own.txt")).map_err(|e| e.to_string())?,
            b"own.txt"
        );
        assert_eq!(
            std::fs::read(&vfd_secret).map_err(|e| e.to_string())?,
            secret_bytes,
            "inherited host fd 3 file must remain completely untouched after VFD table operations"
        );

        // 2b. Verify `F_DUPFD_CLOEXEC` relocation when parent closes stdin (fd 0) before exec:
        //     kernel `SYS_openat` returns os_fd 0 (< 3), which AOT relocates to >= 3 while returning vfd 3.
        let closed0_dir = unique_test_dir("closed_stdin_fd0");
        let closed0_exe = test_exe_path("closed_stdin_fd0");
        compile_rl_to_executable(&vfd_prog, &closed0_exe).map_err(|e| e.to_string())?;
        let closed0_out = spawn_with_sh_output(
            r#"exec 0<&- && exec "$1" "$2""#,
            &[closed0_exe.as_os_str(), std::ffi::OsStr::new("own.txt")],
            Some(&closed0_dir),
            "closed_stdin_fd0",
        );
        let _ = std::fs::remove_file(&closed0_exe);
        let closed0_out = closed0_out?;
        assert_eq!(closed0_out.status.code(), Some(0));
        let (closed0_stream, closed0_val) =
            split_aot_stdout_and_scalar(&closed0_out.stdout, "closed_stdin_fd0")?;
        assert_eq!(closed0_stream, b"own.txt");
        assert_eq!(closed0_val, t0_vfd_val);
        let _ = std::fs::remove_dir_all(&closed0_dir);
        let _ = std::fs::remove_dir_all(&vfd_dir_t0);
        let _ = std::fs::remove_dir_all(&vfd_dir_aot);
    }

    // 3. Per-descriptor-kind capability enforcement (`CAP_FS_*` vs `CAP_NET`) across Tier 0 == AOT:
    // 3a. `CAP_STDIO | CAP_FS_READ | CAP_NET` (no `CAP_FS_WRITE`): open O_RDONLY file fd 3 -> SysWrite(3) MUST return -1 (-EPERM).
    let cap_dir_t0 = unique_test_dir("cap_kind_t0");
    let cap_dir_aot = unique_test_dir("cap_kind_aot");
    for d in [&cap_dir_t0, &cap_dir_aot] {
        std::fs::write(d.join("ro.txt"), b"readonly").map_err(|e| e.to_string())?;
    }
    let cap_net_no_fsw_rls = "\
cap STDIO|FS_READ|NET
proof 1 rule=region_decl target=0 lo=64 hi=64 witness=u8:plain
node $z = ConstI64 i64x1 const_i64=0
node $max = ConstI64 i64x1 const_i64=32
node $atcwd = ConstI64 i64x1 const_i64=-100
node $plen = SysArgv i64x1 a=$z b=0 c=$z d=$max
node $ca = CallArg i64x1 a=$z b=$plen c=$z d=$z
node $fd = SysOpenAt i64x1 a=$atcwd b=0
node $wr = SysWrite i64x1 a=$fd b=0 c=$z d=$plen
node $cl = SysClose i64x1 a=$fd b=0
node $k100 = ConstI64 i64x1 const_i64=100
node $fds = Mul i64x1 a=$fd b=$k100
node $s1 = Add i64x1 a=$fds b=$wr
node $res = Add i64x1 a=$s1 b=$cl
output $res
";
    let cap_net_no_fsw = assemble_rls(cap_net_no_fsw_rls).map_err(|e| e.to_string())?;
    let ro_arg = vec![b"ro.txt".to_vec()];
    let (_ec, _so, _se, ret_c1) = assert_tier0_eq_aot_io(
        &cap_net_no_fsw,
        "cap_kind_net_no_fsw",
        &ro_arg,
        &[],
        Some(&cap_dir_t0),
        Some(&cap_dir_aot),
    )?;
    // fd(3)*100 + wr(-1, -EPERM) + cl(0) = 299
    assert_eq!(ret_c1, Some(300 - 1));

    // 3b. `CAP_STDIO | CAP_FS_WRITE | CAP_NET` (no `CAP_FS_READ`): open O_WRONLY file fd 3 -> SysRead(3) MUST return -1 (-EPERM).
    let cap_net_no_fsr_rls = "\
cap STDIO|FS_WRITE|NET
proof 1 rule=region_decl target=0 lo=64 hi=64 witness=u8:plain
node $z = ConstI64 i64x1 const_i64=0
node $max = ConstI64 i64x1 const_i64=32
node $atcwd = ConstI64 i64x1 const_i64=-100
node $flags_w = ConstI64 i64x1 const_i64=577
node $mode644 = ConstI64 i64x1 const_i64=420
node $plen = SysArgv i64x1 a=$z b=0 c=$z d=$max
node $ca = CallArg i64x1 a=$z b=$plen c=$flags_w d=$mode644
node $fd = SysOpenAt i64x1 a=$atcwd b=0
node $rd = SysRead i64x1 a=$fd b=0 c=$z d=$plen
node $cl = SysClose i64x1 a=$fd b=0
node $k100 = ConstI64 i64x1 const_i64=100
node $fds = Mul i64x1 a=$fd b=$k100
node $s1 = Add i64x1 a=$fds b=$rd
node $res = Add i64x1 a=$s1 b=$cl
output $res
";
    let cap_net_no_fsr = assemble_rls(cap_net_no_fsr_rls).map_err(|e| e.to_string())?;
    let wo_arg = vec![b"wo.txt".to_vec()];
    let (_ec, _so, _se, ret_c2) = assert_tier0_eq_aot_io(
        &cap_net_no_fsr,
        "cap_kind_net_no_fsr",
        &wo_arg,
        &[],
        Some(&cap_dir_t0),
        Some(&cap_dir_aot),
    )?;
    // fd(3)*100 + rd(-1, -EPERM) + cl(0) = 299
    assert_eq!(ret_c2, Some(300 - 1));

    // 3c. With `CAP_FS_WRITE` held, writing to an O_RDONLY file fd 3 fails on FD_CAN_WRITE -> -9 (-EBADF).
    let cap_rw_ro_fd_rls = "\
cap STDIO|FS_READ|FS_WRITE
proof 1 rule=region_decl target=0 lo=64 hi=64 witness=u8:plain
node $z = ConstI64 i64x1 const_i64=0
node $max = ConstI64 i64x1 const_i64=32
node $atcwd = ConstI64 i64x1 const_i64=-100
node $plen = SysArgv i64x1 a=$z b=0 c=$z d=$max
node $ca = CallArg i64x1 a=$z b=$plen c=$z d=$z
node $fd = SysOpenAt i64x1 a=$atcwd b=0
node $wr = SysWrite i64x1 a=$fd b=0 c=$z d=$plen
node $cl = SysClose i64x1 a=$fd b=0
node $k100 = ConstI64 i64x1 const_i64=100
node $fds = Mul i64x1 a=$fd b=$k100
node $s1 = Add i64x1 a=$fds b=$wr
node $res = Add i64x1 a=$s1 b=$cl
output $res
";
    let cap_rw_ro_fd = assemble_rls(cap_rw_ro_fd_rls).map_err(|e| e.to_string())?;
    let (_ec, _so, _se, ret_c3) = assert_tier0_eq_aot_io(
        &cap_rw_ro_fd,
        "cap_kind_rw_on_ro_fd",
        &ro_arg,
        &[],
        Some(&cap_dir_t0),
        Some(&cap_dir_aot),
    )?;
    // fd(3)*100 + wr(-9, -EBADF) + cl(0) = 291
    assert_eq!(ret_c3, Some(300 - 9));
    let _ = std::fs::remove_dir_all(&cap_dir_t0);
    let _ = std::fs::remove_dir_all(&cap_dir_aot);

    // 4. Verify `StaticCostSummary.max_region_bytes` across all 4 `r15` tiers: 0, 4096, 8192, 16384.
    let tier0_prog = assemble_rls("cap NONE\nnode $c = ConstI64 i64x1 const_i64=1\noutput $c\n")
        .map_err(|e| e.to_string())?;
    assert_eq!(
        verify_program(&tier0_prog)
            .map_err(|e| e.to_string())?
            .static_cost
            .map(|c| c.max_region_bytes),
        Some(0)
    );

    let tier4k_prog = assemble_rls(
        "cap CLOCK\nnode $c = ConstI64 i64x1 const_i64=1\nnode $t = SysClockGettime i64x1 a=$c b=0\noutput $t\n",
    )
    .map_err(|e| e.to_string())?;
    assert_eq!(
        verify_program(&tier4k_prog)
            .map_err(|e| e.to_string())?
            .static_cost
            .map(|c| c.max_region_bytes),
        Some(4096)
    );

    let tier8k_prog = assemble_rls(
        "\
cap FS_READ
proof 1 rule=region_decl target=0 lo=16 hi=16 witness=i64:plain
node $fd = ConstI64 i64x1 const_i64=3
node $z = ConstI64 i64x1 const_i64=0
node $st = SysStat i64x1 a=$fd b=none c=0 d=$z
output $st
",
    )
    .map_err(|e| e.to_string())?;
    assert!(!tier8k_prog.needs_vfd_table());
    assert!(tier8k_prog.needs_path_scratch());
    assert_eq!(
        verify_program(&tier8k_prog)
            .map_err(|e| e.to_string())?
            .static_cost
            .map(|c| c.max_region_bytes),
        Some(4096 + 8192)
    );

    let tier16k_prog = assemble_rls(
        "\
cap FS_READ
proof 1 rule=region_decl target=0 lo=16 hi=16 witness=u8:plain
node $atcwd = ConstI64 i64x1 const_i64=-100
node $z = ConstI64 i64x1 const_i64=0
node $one = ConstI64 i64x1 const_i64=1
node $ca = CallArg i64x1 a=$z b=$one c=$z d=$z
node $fd = SysOpenAt i64x1 a=$atcwd b=0
output $fd
",
    )
    .map_err(|e| e.to_string())?;
    assert!(tier16k_prog.needs_vfd_table());
    assert_eq!(
        verify_program(&tier16k_prog)
            .map_err(|e| e.to_string())?
            .static_cost
            .map(|c| c.max_region_bytes),
        Some(4096 + 16384)
    );

    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "Func-mode register-pressure test keeping 12 live I64 + 4 live F64 values across Call and SysOpenAt/SysRead/SysWrite/SysClose"
)]
fn test_v07_func_mode_syscall_register_pressure() -> Result<(), String> {
    let dir_t0 = unique_test_dir("func_regpress_t0");
    let dir_aot = unique_test_dir("func_regpress_aot");

    // 12 live I64 values + 4 live F64 values span across `Call` + `SysOpenAt` + `SysWrite`
    // + `SysClose` + `SysOpenAt` + `SysRead` + `SysClose` + `Call` inside `Func` mode,
    // forcing both callee-saved GPR allocation (6 regs) and stack spilling (6+ spilled slots).
    let func_pressure_rls = "\
cap STDIO|FS_READ|FS_WRITE|DIVERGE
proof 1 rule=region_decl target=0 lo=128 hi=128 witness=u8:plain
proof 2 rule=func_sig target=0 lo=4 hi=i64,i64,i64,i64 witness=i64
proof 3 rule=func_sig target=1 lo=0 hi=0 witness=i64
proof 4 rule=func_region_effect func=1 slot=0 pre=owned post=owned

# func 0: mix(p0, p1, p2, p3) -> (p0 * 3 + p1) ^ (p2 + p3 * 5)
node $f0 = Func i64x1 a=0 b=0
node $p0 = LocalGet i64x1 a=0 b=0
node $p1_arg = LocalGet i64x1 a=1 b=0
node $p2_arg = LocalGet i64x1 a=2 b=0
node $p3_arg = LocalGet i64x1 a=3 b=0
node $k3 = ConstI64 i64x1 const_i64=3
node $k5 = ConstI64 i64x1 const_i64=5
node $a3 = Mul i64x1 a=$p0 b=$k3
node $lhs = Add i64x1 a=$a3 b=$p1_arg
node $d5 = Mul i64x1 a=$p3_arg b=$k5
node $rhs = Add i64x1 a=$p2_arg b=$d5
node $mixed = BitXor i64x1 a=$lhs b=$rhs
node $e0 = End i64x1 a=$mixed b=1

# func 1 (entry): main() -> i64
node $f1 = Func i64x1 a=1 b=0
node $z = ConstI64 i64x1 const_i64=0
node $one = ConstI64 i64x1 const_i64=1
node $max = ConstI64 i64x1 const_i64=32
node $off64 = ConstI64 i64x1 const_i64=64
node $atcwd = ConstI64 i64x1 const_i64=-100
node $flags_w = ConstI64 i64x1 const_i64=577
node $mode644 = ConstI64 i64x1 const_i64=420

node $c1 = ConstI64 i64x1 const_i64=11
node $c2 = ConstI64 i64x1 const_i64=23
node $c3 = ConstI64 i64x1 const_i64=37
node $c4 = ConstI64 i64x1 const_i64=53

# 12 distinct live I64 values (exceeding the 6 callee-saved GPRs in Func mode)
node $v1 = Add i64x1 a=$c1 b=$one
node $v2 = Add i64x1 a=$v1 b=$c2
node $v3 = Add i64x1 a=$v2 b=$c3
node $v4 = Add i64x1 a=$v3 b=$c4
node $v5 = Add i64x1 a=$v4 b=$c1
node $v6 = Add i64x1 a=$v5 b=$c2
node $v7 = Add i64x1 a=$v6 b=$c3
node $v8 = Add i64x1 a=$v7 b=$c4
node $v9 = Add i64x1 a=$v8 b=$c1
node $v10 = Add i64x1 a=$v9 b=$c2
node $v11 = Add i64x1 a=$v10 b=$c3
node $v12 = Add i64x1 a=$v11 b=$c4

# 4 live F64 values spanning Call + all file syscalls
node $fa = ConstF64 f64x1 const=1.5
node $fb = ConstF64 f64x1 const=2.25
node $fc = Add f64x1 a=$fa b=$fb
node $fd_f = Mul f64x1 a=$fc b=$fb

# First Call before syscalls
node $ca_call1 = CallArg i64x1 a=$v3 b=$v4
node $mix1 = Call i64x1 a=0 b=$v1 c=$v2

# File roundtrip via SysArgv + SysOpenAt + SysWrite + SysClose + SysOpenAt + SysRead + SysClose
node $plen = SysArgv i64x1 a=$z b=0 c=$z d=$max
node $ca_ow = CallArg i64x1 a=$z b=$plen c=$flags_w d=$mode644
node $fd_w = SysOpenAt i64x1 a=$atcwd b=0
node $nw = SysWrite i64x1 a=$fd_w b=0 c=$z d=$plen
node $cl_w = SysClose i64x1 a=$fd_w b=0

node $ca_or = CallArg i64x1 a=$z b=$plen c=$z d=$z
node $fd_r = SysOpenAt i64x1 a=$atcwd b=0
node $nr = SysRead i64x1 a=$fd_r b=0 c=$off64 d=$max
node $echo = SysWrite i64x1 a=$one b=0 c=$off64 d=$nr
node $cl_r = SysClose i64x1 a=$fd_r b=0

# Second Call after all syscalls, consuming middle live values
node $ca_call2 = CallArg i64x1 a=$v7 b=$v8
node $mix2 = Call i64x1 a=0 b=$v5 c=$v6

# Combine ALL 12 live I64 values, 4 live F64 values, both Call results, and syscall returns
node $s1 = Add i64x1 a=$v1 b=$v2
node $s2 = Add i64x1 a=$v3 b=$v4
node $s3 = Add i64x1 a=$v5 b=$v6
node $s4 = Add i64x1 a=$v7 b=$v8
node $s5 = Add i64x1 a=$v9 b=$v10
node $s6 = Add i64x1 a=$v11 b=$v12
node $p1 = Add i64x1 a=$s1 b=$s2
node $p2 = Add i64x1 a=$s3 b=$s4
node $p3 = Add i64x1 a=$s5 b=$s6
node $pall = Add i64x1 a=$p1 b=$p2
node $vtot = Add i64x1 a=$pall b=$p3

node $fsum1 = Add f64x1 a=$fa b=$fb
node $fsum2 = Add f64x1 a=$fc b=$fd_f
node $ftot = Add f64x1 a=$fsum1 b=$fsum2
node $ftot_i = Cast i64x1 a=$ftot

node $m1 = Add i64x1 a=$mix1 b=$mix2
node $m2 = Add i64x1 a=$fd_w b=$fd_r
node $m3 = Add i64x1 a=$nw b=$nr
node $m4 = Add i64x1 a=$echo b=$cl_w
node $m5 = Add i64x1 a=$cl_r b=$ftot_i
node $q1 = Add i64x1 a=$m1 b=$m2
node $q2 = Add i64x1 a=$m3 b=$m4
node $q3 = Add i64x1 a=$q1 b=$q2
node $q4 = Add i64x1 a=$q3 b=$m5
node $out = Add i64x1 a=$vtot b=$q4
node $e1 = End i64x1 a=$out b=1
output $f1
";
    let prog =
        assemble_rls(func_pressure_rls).map_err(|e| format!("assemble func pressure: {e}"))?;
    let arg = vec![b"pressure.txt".to_vec()];
    let (code, stdout, stderr, ret) = assert_tier0_eq_aot_io(
        &prog,
        "func_mode_reg_pressure",
        &arg,
        &[],
        Some(&dir_t0),
        Some(&dir_aot),
    )?;
    assert_eq!(code, 0);
    assert_eq!(stdout, b"pressure.txt");
    assert!(stderr.is_empty());
    assert!(ret.is_some());
    assert_eq!(
        std::fs::read(dir_t0.join("pressure.txt")).map_err(|e| e.to_string())?,
        b"pressure.txt"
    );
    assert_eq!(
        std::fs::read(dir_aot.join("pressure.txt")).map_err(|e| e.to_string())?,
        b"pressure.txt"
    );
    let _ = std::fs::remove_dir_all(&dir_t0);
    let _ = std::fs::remove_dir_all(&dir_aot);
    Ok(())
}

#[test]
fn test_v07_sys_write_linear_aot_codegen_scaling() -> Result<(), String> {
    let build_sys_write_program = |total_nodes: usize| -> RulProgram {
        let mut nodes = Vec::with_capacity(total_nodes);
        nodes.push(NodeFrame::const_i64(1, ScheduleHint::UNFUSED)); // node 0: fd = 1 (stdout)
        nodes.push(NodeFrame::const_i64(0, ScheduleHint::UNFUSED)); // node 1: src_off = 0
        nodes.push(NodeFrame::const_i64(0, ScheduleHint::UNFUSED)); // node 2: len = 0
        let sys_write_frame = NodeFrame {
            opcode: Opcode::SysWrite,
            type_lane: TypeLane::I64X1,
            schedule: ScheduleHint::UNFUSED,
            proof_idx: 0,
            token_op: TokenOp::PURE,
            in_a: NodeFrame::encode_u16_pair(0, 0), // fd_node = 0, src_slot = 0
            in_b: NodeFrame::encode_u16_pair(1, 2), // src_off_node = 1, len_node = 2
        };
        while nodes.len() < total_nodes {
            nodes.push(sys_write_frame);
        }
        RulProgram {
            capability_mask: CAP_STDIO,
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

    let prog_4k = build_sys_write_program(4_000);
    let prog_16k = build_sys_write_program(16_000);
    assert_eq!(prog_4k.nodes.len(), 4_000);
    assert_eq!(prog_16k.nodes.len(), 16_000);
    assert!(!prog_4k.needs_vfd_table());
    assert!(!prog_16k.needs_vfd_table());

    let (elf_4k, report_4k) =
        compile_to_elf64_bytes(&prog_4k).map_err(|e| format!("compile 4k SysWrite failed: {e}"))?;
    let (elf_16k, report_16k) = compile_to_elf64_bytes(&prog_16k)
        .map_err(|e| format!("compile 16k SysWrite failed: {e}"))?;

    let expected_magic: &[u8] = if crate::aot::AotTarget::host().is_macho() {
        &0xFEED_FACF_u32.to_le_bytes()
    } else if crate::aot::AotTarget::host().is_pe() {
        b"MZ"
    } else {
        b"\x7fELF"
    };
    assert!(elf_4k.starts_with(expected_magic));
    assert!(elf_16k.starts_with(expected_magic));
    assert!(report_4k.machine_code_bytes > 0);
    assert!(report_16k.machine_code_bytes > 0);

    // 4x node growth (4,000 -> 16,000) must scale linearly in emitted machine-code bytes (<= 4.2x).
    assert!(
        report_16k.machine_code_bytes.saturating_mul(10)
            <= report_4k.machine_code_bytes.saturating_mul(42),
        "expected linear machine-code byte scaling (<= 4.2x): 4k={} bytes, 16k={} bytes",
        report_4k.machine_code_bytes,
        report_16k.machine_code_bytes
    );
    assert!(
        report_16k.machine_code_bytes >= report_4k.machine_code_bytes.saturating_mul(3),
        "expected 16k SysWrite program to emit >= 3x machine code of 4k: 4k={} bytes, 16k={} bytes",
        report_4k.machine_code_bytes,
        report_16k.machine_code_bytes
    );

    Ok(())
}
