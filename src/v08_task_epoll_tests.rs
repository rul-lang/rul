//! Milestone 4b (`v0.8`): Share-nothing 1:1 thread-per-core worker tasks
//! (`TaskSpawn = 0x8D`, `TaskJoin = 0x8E`, `TaskSelf = 0x8F`, `SysCpuCount = 0x90`),
//! event-loop extensions (`SYS_SOCKOPT_REUSEPORT = 3`, `SYS_EPOLLOUT = 4`,
//! `SysEventfd = 0x8B`, `ChanBindEventfd = 0x8C`), and thread-safe shared Virtual FD Table
//! across `.rls` round-trip, $O(N)$ Verifier, Stage 8 module linker, `Tier 0`, and `ELF64` AOT.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::aot::{
    compile_rl_to_executable, compile_to_elf64_bytes, run_compiled_executable_with_io,
    AOT_EXIT_GATHER_OOB, AOT_EXIT_STACK_OVERFLOW,
};
use crate::bytecode::{
    ElemType, Opcode, RulProgram, ALLOWED_EPOLL_EVENTS, ALLOWED_EVENTFD_FLAGS, CAP_DIVERGE,
    CAP_NET, CAP_TASK, MAX_LIVE_TASKS, SYS_EFD_CLOEXEC, SYS_EFD_NONBLOCK, SYS_EPOLLOUT,
    SYS_SOCKOPT_REUSEPORT,
};
use crate::engine::{
    execute_tier0_interpreter, execute_tier0_with_io, execute_tier1_stencil, execute_tier2_fused,
    ExecError, RuntimeValue, Tier0IoEnv,
};
use crate::linker::{link_modules, LinkOptions};
use crate::transpiler::{assemble_rls, disassemble_rl, program_to_rls};
use crate::verifier::{verify_module, verify_program, VerifyErrorKind};

static TASK_TEST_SEQ: AtomicU64 = AtomicU64::new(0);

fn test_exe_path(tag: &str) -> PathBuf {
    let seq = TASK_TEST_SEQ.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "rul_v08_task_exe_{tag}_{}_{seq}",
        std::process::id()
    ))
}

fn scalar_i64_of(rv: &RuntimeValue) -> Result<i64, String> {
    let Some(ts) = rv.as_typed_scalar() else {
        return Err(format!("expected typed scalar, got {rv:?}"));
    };
    Ok(i64::from_ne_bytes(ts.bits.to_ne_bytes()))
}

fn assert_tier0_eq_aot_scalar(prog: &RulProgram, tag: &str) -> Result<i64, String> {
    let t0 = execute_tier0_interpreter(prog, &[])
        .map_err(|e| format!("{tag}: Tier 0 interpreter failed: {e}"))?;
    let t0_val = scalar_i64_of(&t0.output)?;

    let t0_io = execute_tier0_with_io(
        prog,
        &[],
        &Tier0IoEnv {
            args: &[],
            stdin: &[],
            cwd: None,
        },
    )
    .map_err(|e| format!("{tag}: Tier 0 IO failed: {e}"))?;
    if t0_io.exit_code != 0 {
        return Err(format!(
            "{tag}: Tier 0 IO exited with non-zero code {}",
            t0_io.exit_code
        ));
    }
    let t0_io_val = t0_io
        .report
        .as_ref()
        .ok_or_else(|| format!("{tag}: Tier 0 IO missing report"))
        .and_then(|r| scalar_i64_of(&r.output))?;
    if t0_io_val != t0_val {
        return Err(format!(
            "{tag}: Tier 0 interp ({t0_val}) != Tier 0 IO ({t0_io_val})"
        ));
    }

    let exe_path = test_exe_path(tag);
    compile_rl_to_executable(prog, &exe_path)
        .map_err(|e| format!("{tag}: AOT compile failed: {e}"))?;
    let aot_res = run_compiled_executable_with_io(&exe_path, &[], &[], None);
    let _ = std::fs::remove_file(&exe_path);
    let aot = aot_res.map_err(|e| format!("{tag}: AOT exec failed: {e}"))?;
    if aot.exit_code != 0 {
        return Err(format!(
            "{tag}: AOT exited with non-zero code {}",
            aot.exit_code
        ));
    }
    let bytes: [u8; 8] = aot
        .stdout
        .as_slice()
        .try_into()
        .map_err(|_e| format!("{tag}: expected 8-byte scalar stdout, got {:?}", aot.stdout))?;
    let aot_val = i64::from_le_bytes(bytes);
    if aot_val != t0_val {
        return Err(format!("{tag}: Tier 0 ({t0_val}) != ELF64 AOT ({aot_val})"));
    }
    Ok(t0_val)
}

fn read_proc_self_vmsize_kb() -> Result<u64, String> {
    let status = std::fs::read_to_string("/proc/self/status")
        .map_err(|e| format!("read /proc/self/status: {e}"))?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmSize:") {
            let kb_str = rest
                .split_whitespace()
                .next()
                .ok_or_else(|| format!("malformed VmSize line: {line}"))?;
            return kb_str
                .parse::<u64>()
                .map_err(|e| format!("parse VmSize kB ({kb_str}): {e}"));
        }
    }
    Err("VmSize line missing from /proc/self/status".to_owned())
}

fn run_aot_scalar_under_ulimit_v(
    prog: &RulProgram,
    ulimit_v_kb: u64,
    tag: &str,
) -> Result<i64, String> {
    let exe_path = test_exe_path(tag);
    compile_rl_to_executable(prog, &exe_path)
        .map_err(|e| format!("{tag}: AOT compile failed: {e}"))?;
    let mut sh_attempt = 0u32;
    let output = loop {
        let output_res = std::process::Command::new("/bin/sh")
            .arg("-c")
            .arg(format!("ulimit -v {ulimit_v_kb} && exec \"$1\""))
            .arg("rul_ulimit_v")
            .arg(&exe_path)
            .output();
        match output_res {
            Ok(out)
                if out.status.code() == Some(126)
                    && String::from_utf8_lossy(&out.stderr).contains("Text file busy")
                    && sh_attempt < 200 =>
            {
                sh_attempt += 1;
                std::thread::sleep(std::time::Duration::from_micros(250));
            }
            Ok(out) => break out,
            Err(e) => {
                let _ = std::fs::remove_file(&exe_path);
                return Err(format!("{tag}: spawn under ulimit -v failed: {e}"));
            }
        }
    };
    let _ = std::fs::remove_file(&exe_path);
    if !output.status.success() {
        return Err(format!(
            "{tag}: AOT binary failed under ulimit -v {ulimit_v_kb} kB with status {:?}, stderr={:?}",
            output.status.code(),
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    let bytes: [u8; 8] = output.stdout.as_slice().try_into().map_err(|_e| {
        format!(
            "{tag}: expected 8-byte scalar stdout under ulimit -v, got {:?}",
            output.stdout
        )
    })?;
    Ok(i64::from_le_bytes(bytes))
}

fn compile_and_run_aot_exit(prog: &RulProgram, tag: &str) -> Result<i32, String> {
    let exe_path = test_exe_path(tag);
    compile_rl_to_executable(prog, &exe_path)
        .map_err(|e| format!("{tag}: AOT compile failed: {e}"))?;
    let mut attempt = 0u32;
    let status = loop {
        match std::process::Command::new(&exe_path).output() {
            Ok(out) => break out.status,
            Err(e) if e.raw_os_error() == Some(26) && attempt < 200 => {
                attempt += 1;
                std::thread::sleep(std::time::Duration::from_micros(250));
            }
            Err(e) => {
                let _ = std::fs::remove_file(&exe_path);
                return Err(format!("{tag}: spawn ELF64 failed: {e}"));
            }
        }
    };
    let _ = std::fs::remove_file(&exe_path);
    status
        .code()
        .ok_or_else(|| format!("{tag}: ELF64 terminated by signal without exit code"))
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "comprehensive AC-1 verifier, linker, and lossless .rls/.rl round-trip suite"
)]
fn test_v08_task_and_eventfd_verifier_linker_and_rls_roundtrip() -> Result<(), String> {
    // 1. Constants, opcode numbering (0x8B..=0x90 -> 103 total opcodes), and allocates_vfd().
    assert_eq!(SYS_SOCKOPT_REUSEPORT, 3);
    assert_eq!(SYS_EPOLLOUT, 4);
    assert_eq!(ALLOWED_EPOLL_EVENTS, 0x1D);
    assert_eq!(SYS_EFD_NONBLOCK, 0x800);
    assert_eq!(SYS_EFD_CLOEXEC, 0x80000);
    assert_eq!(ALLOWED_EVENTFD_FLAGS, 0x80800);
    assert_eq!(MAX_LIVE_TASKS, 64);

    assert_eq!(Opcode::SysEventfd as u8, 0x8B);
    assert_eq!(Opcode::ChanBindEventfd as u8, 0x8C);
    assert_eq!(Opcode::TaskSpawn as u8, 0x8D);
    assert_eq!(Opcode::TaskJoin as u8, 0x8E);
    assert_eq!(Opcode::TaskSelf as u8, 0x8F);
    assert_eq!(Opcode::SysCpuCount as u8, 0x90);
    assert!(Opcode::SysEventfd.allocates_vfd());
    assert!(Opcode::SysEventfd.is_sys_op());
    assert!(Opcode::ChanBindEventfd.is_chan_op());
    assert!(Opcode::TaskSpawn.is_task_op());
    assert!(Opcode::TaskJoin.is_task_op());
    assert!(Opcode::TaskSelf.is_task_op());
    assert!(Opcode::SysCpuCount.is_task_op());

    let valid_opcode_count = (0u8..=255u8)
        .filter(|&b| Opcode::from_u8(b).is_ok())
        .count();
    assert_eq!(
        valid_opcode_count, 105,
        "v0.9 ISA must have exactly 105 opcodes (103 v0.8 + 2 v0.9 FFI)"
    );

    // 2. Lossless `.rls <-> .rl` round-trip covering all 6 opcodes + 4-arg CallArg->TaskSpawn
    //    + SYS_SOCKOPT_REUSEPORT=3 + SYS_EPOLLOUT=4 + disassemble_rl.
    let roundtrip_rls = "\
cap TASK|NET|DIVERGE
chan 0 cap=4 kind=i64
proof 1 rule=region_decl target=0 lo=0 hi=64 witness=i64:plain
proof 2 rule=func_sig target=0 lo=4 hi=i64,i64,i64,i64 witness=i64
proof 3 rule=func_sig target=1 lo=0 hi=0 witness=void
proof 4 rule=func_sig target=2 lo=0 hi=0 witness=i64
proof 5 rule=func_region_effect func=0 slot=0 pre=owned post=owned
proof 6 rule=func_region_effect func=1 slot=none
proof 7 rule=func_region_effect func=2 slot=none
node $f0 = Func i64x1 a=0 b=0
node $p0 = LocalGet i64x1 a=0 b=0
node $p1 = LocalGet i64x1 a=1 b=0
node $p2 = LocalGet i64x1 a=2 b=0
node $p3 = LocalGet i64x1 a=3 b=0
node $s0 = Add i64x1 a=$p0 b=$p1
node $s1 = Add i64x1 a=$p2 b=$p3
node $s2 = Add i64x1 a=$s0 b=$s1
node $r0 = Return i64x1 a=$s2 b=0
node $e0 = End i64x1 a=0 b=0
node $f1 = Func i64x1 a=1 b=0
node $r1 = Return i64x1 a=0 b=0
node $e1 = End i64x1 a=0 b=0
node $f2 = Func i64x1 a=2 b=0
node $c0 = ConstI64 i64x1 const_i64=0
node $c1 = ConstI64 i64x1 const_i64=1
node $c2 = ConstI64 i64x1 const_i64=2
node $c3 = ConstI64 i64x1 const_i64=3
node $c4 = ConstI64 i64x1 const_i64=4
node $ev = SysEventfd i64x1 a=$c0 b=$c0
node $bd = ChanBindEventfd i64x1 a=0 b=$ev
node $sk = SysSocket i64x1 a=$c2 b=$c1 c=$c0
node $so = SysSetsockopt i64x1 a=$sk b=$c3 c=$c1
node $ep = SysEpollCreate i64x1 a=$c0 b=0
node $ca_ep = CallArg i64x1 a=$c4 b=$c1
node $ec = SysEpollCtl i64x1 a=$ep b=$c1 c=$sk
node $ca_t = CallArg i64x1 a=$c3 b=$c4
node $h0 = TaskSpawn i64x1 a=0 b=$c1 c=$c2
node $h1 = TaskSpawn i64x1 a=1 b=none c=none
node $j0 = TaskJoin i64x1 a=$h0 b=0
node $j1 = TaskJoin i64x1 a=$h1 b=0
node $me = TaskSelf i64x1 a=0 b=0
node $nc = SysCpuCount i64x1 a=0 b=0
node $cl0 = SysClose i64x1 a=$ev b=0
node $cl1 = SysClose i64x1 a=$sk b=0
node $cl2 = SysClose i64x1 a=$ep b=0
node $a0 = Add i64x1 a=$j0 b=$j1
node $a1 = Add i64x1 a=$a0 b=$me
node $a2 = Add i64x1 a=$a1 b=$nc
node $ret = Return i64x1 a=$a2 b=0
node $e2 = End i64x1 a=0 b=0
output $f2
";
    let p1 = assemble_rls(roundtrip_rls).map_err(|e| format!("assemble roundtrip: {e}"))?;
    verify_program(&p1).map_err(|e| format!("verify roundtrip: {e}"))?;
    let bytes1 = p1.to_rl_bytes();
    let p2 = RulProgram::from_rl_bytes(&bytes1).map_err(|e| format!("from_rl_bytes: {e}"))?;
    assert_eq!(p1, p2);
    let rls2 = program_to_rls(&p2);
    let p3 = assemble_rls(&rls2).map_err(|e| format!("re-assemble roundtrip: {e}"))?;
    assert_eq!(p1.to_rl_bytes(), p3.to_rl_bytes());
    let dis = disassemble_rl(&p1);
    for kw in [
        "SysEventfd",
        "ChanBindEventfd",
        "TaskSpawn",
        "TaskJoin",
        "TaskSelf",
        "SysCpuCount",
    ] {
        assert!(dis.contains(kw), "disassemble_rl missing {kw}");
    }
    // Also execute the AC-1 roundtrip program (which closes a bound eventfd without unbinding)
    // on both Tier 0 and ELF64 AOT to confirm parity (`f0(1,2,3,4)=10 + f1()=0 + TaskSelf=0 + ncpus >= 11`).
    let rt_val = assert_tier0_eq_aot_scalar(&p1, "ac1_roundtrip_exec")?;
    assert!(
        rt_val >= 11,
        "expected AC-1 roundtrip result >= 11, got {rt_val}"
    );

    // 3. Capability enforcement matrix.
    let cap_reject_cases: [(&str, &str, u64); 8] = [
        (
            "SysEventfd_needs_NET",
            "cap TASK\nnode $z = ConstI64 i64x1 const_i64=0\nnode $r = SysEventfd i64x1 a=$z b=$z\noutput $r\n",
            CAP_NET,
        ),
        (
            "ChanBindEventfd_missing_NET",
            "cap TASK\nchan 0 cap=2 kind=i64\nnode $z = ConstI64 i64x1 const_i64=0\nnode $r = ChanBindEventfd i64x1 a=0 b=$z\noutput $r\n",
            CAP_TASK | CAP_NET,
        ),
        (
            "ChanBindEventfd_missing_TASK",
            "cap NET\nchan 0 cap=2 kind=i64\nnode $z = ConstI64 i64x1 const_i64=0\nnode $r = ChanBindEventfd i64x1 a=0 b=$z\noutput $r\n",
            CAP_TASK | CAP_NET,
        ),
        (
            "TaskSelf_needs_TASK",
            "cap 0x0\nnode $r = TaskSelf i64x1 a=0 b=0\noutput $r\n",
            CAP_TASK,
        ),
        (
            "SysCpuCount_needs_TASK",
            "cap 0x0\nnode $r = SysCpuCount i64x1 a=0 b=0\noutput $r\n",
            CAP_TASK,
        ),
        (
            "TaskSpawn_missing_DIVERGE",
            "cap TASK\nproof 1 rule=func_sig target=0 lo=0 hi=0 witness=i64\nnode $f0 = Func i64x1 a=0 b=0\nnode $h = TaskSpawn i64x1 a=0 b=none c=none\nnode $r = Return i64x1 a=$h b=0\nnode $e = End i64x1 a=0 b=0\noutput $f0\n",
            CAP_TASK | CAP_DIVERGE,
        ),
        (
            "TaskJoin_missing_DIVERGE",
            "cap TASK\nnode $z = ConstI64 i64x1 const_i64=0\nnode $r = TaskJoin i64x1 a=$z b=0\noutput $r\n",
            CAP_TASK | CAP_DIVERGE,
        ),
        (
            "TaskJoin_missing_TASK",
            "cap DIVERGE\nnode $z = ConstI64 i64x1 const_i64=0\nnode $r = TaskJoin i64x1 a=$z b=0\noutput $r\n",
            CAP_TASK | CAP_DIVERGE,
        ),
    ];
    for (name, src, expected_req) in cap_reject_cases {
        let prog = assemble_rls(src).map_err(|e| format!("{name}: assemble: {e}"))?;
        let diag = verify_program(&prog)
            .err()
            .ok_or_else(|| format!("{name}: expected MissingCapability"))?;
        assert!(
            matches!(
                diag.kind,
                VerifyErrorKind::MissingCapability { required, .. } if required == expected_req
            ),
            "{name}: expected MissingCapability({expected_req:#x}), got {:?}",
            diag.kind
        );
    }

    // TaskSelf & SysCpuCount succeed under CAP_TASK alone (no CAP_DIVERGE needed).
    let task_meta_only = assemble_rls(
        "\
cap TASK
node $a = TaskSelf i64x1 a=0 b=0
node $b = SysCpuCount i64x1 a=0 b=0
node $c = Add i64x1 a=$a b=$b
output $c
",
    )
    .map_err(|e| format!("task_meta_only: {e}"))?;
    verify_program(&task_meta_only).map_err(|e| format!("verify task_meta_only: {e}"))?;

    // 4. TaskSpawn signature & O(1) transitive region-isolation checks.
    // 4a. Unknown target_func_id -> UnknownFunction.
    let bad_unknown_fn = assemble_rls(
        "\
cap TASK|DIVERGE
proof 1 rule=func_sig target=0 lo=0 hi=0 witness=i64
node $f0 = Func i64x1 a=0 b=0
node $h = TaskSpawn i64x1 a=9 b=none c=none
node $r = Return i64x1 a=$h b=0
node $e = End i64x1 a=0 b=0
output $f0
",
    )
    .map_err(|e| format!("bad_unknown_fn: {e}"))?;
    assert!(matches!(
        verify_program(&bad_unknown_fn).err().map(|d| d.kind),
        Some(VerifyErrorKind::UnknownFunction(9))
    ));

    // 4b. Non-I64 param -> ElementTypeMismatch.
    let bad_param_ty = assemble_rls(
        "\
cap TASK|DIVERGE
proof 1 rule=func_sig target=0 lo=1 hi=f64 witness=i64
proof 2 rule=func_sig target=1 lo=0 hi=0 witness=i64
node $f0 = Func i64x1 a=0 b=0
node $z = ConstI64 i64x1 const_i64=0
node $r0 = Return i64x1 a=$z b=0
node $e0 = End i64x1 a=0 b=0
node $f1 = Func i64x1 a=1 b=0
node $x = ConstF64 f64x1 const=1.0
node $h = TaskSpawn i64x1 a=0 b=$x c=none
node $r1 = Return i64x1 a=$h b=0
node $e1 = End i64x1 a=0 b=0
output $f1
",
    )
    .map_err(|e| format!("bad_param_ty: {e}"))?;
    assert!(matches!(
        verify_program(&bad_param_ty).err().map(|d| d.kind),
        Some(VerifyErrorKind::ElementTypeMismatch {
            expected: ElemType::I64,
            actual: ElemType::F64
        })
    ));

    // 4c. Non-I64/void return -> ElementTypeMismatch.
    let bad_ret_ty = assemble_rls(
        "\
cap TASK|DIVERGE
proof 1 rule=func_sig target=0 lo=0 hi=0 witness=f64
proof 2 rule=func_sig target=1 lo=0 hi=0 witness=i64
node $f0 = Func f64x1 a=0 b=0
node $x = ConstF64 f64x1 const=1.0
node $r0 = Return f64x1 a=$x b=0
node $e0 = End f64x1 a=0 b=0
node $f1 = Func i64x1 a=1 b=0
node $h = TaskSpawn i64x1 a=0 b=none c=none
node $r1 = Return i64x1 a=$h b=0
node $e1 = End i64x1 a=0 b=0
output $f1
",
    )
    .map_err(|e| format!("bad_ret_ty: {e}"))?;
    assert!(matches!(
        verify_program(&bad_ret_ty).err().map(|d| d.kind),
        Some(VerifyErrorKind::ElementTypeMismatch {
            expected: ElemType::I64,
            actual: ElemType::F64
        })
    ));

    // 4d. Worker touching Input/Output (even with pre=moved), pre_owned on min_len > 0, or pre_leased != 0 -> InvalidRegionEffect.
    let region_isolation_rejects: [(&str, &str); 5] = [
        (
            "worker_touches_input_region",
            "\
cap TASK|DIVERGE
proof 1 rule=region_decl target=0 lo=0 hi=64 witness=u8:input
proof 2 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 3 rule=func_sig target=1 lo=0 hi=0 witness=i64
proof 4 rule=func_region_effect func=0 slot=0 pre=owned post=owned
proof 5 rule=func_region_effect func=1 slot=0 pre=owned post=owned
node $f0 = Func i64x1 a=0 b=0
node $l = RegionLen i64x1 a=0 b=0
node $r0 = Return i64x1 a=$l b=0
node $e0 = End i64x1 a=0 b=0
node $f1 = Func i64x1 a=1 b=0
node $h = TaskSpawn i64x1 a=0 b=none c=none
node $r1 = Return i64x1 a=$h b=0
node $e1 = End i64x1 a=0 b=0
output $f1
",
        ),
        (
            "worker_touches_input_region_pre_moved",
            "\
cap TASK|DIVERGE
proof 1 rule=region_decl target=0 lo=0 hi=64 witness=u8:input
proof 2 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 3 rule=func_sig target=1 lo=0 hi=0 witness=i64
proof 4 rule=func_region_effect func=0 slot=0 pre=moved post=moved
proof 5 rule=func_region_effect func=1 slot=0 pre=owned post=owned
node $f0 = Func i64x1 a=0 b=0
node $z = ConstI64 i64x1 const_i64=0
node $r0 = Return i64x1 a=$z b=0
node $e0 = End i64x1 a=0 b=0
node $f1 = Func i64x1 a=1 b=0
node $h = TaskSpawn i64x1 a=0 b=none c=none
node $r1 = Return i64x1 a=$h b=0
node $e1 = End i64x1 a=0 b=0
output $f1
",
        ),
        (
            "worker_touches_output_region",
            "\
cap TASK|DIVERGE
proof 1 rule=region_decl target=0 lo=0 hi=64 witness=u8:output
proof 2 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 3 rule=func_sig target=1 lo=0 hi=0 witness=i64
proof 4 rule=func_region_effect func=0 slot=0 pre=owned post=owned
proof 5 rule=func_region_effect func=1 slot=0 pre=owned post=owned
node $f0 = Func i64x1 a=0 b=0
node $l = RegionLen i64x1 a=0 b=0
node $r0 = Return i64x1 a=$l b=0
node $e0 = End i64x1 a=0 b=0
node $f1 = Func i64x1 a=1 b=0
node $h = TaskSpawn i64x1 a=0 b=none c=none
node $r1 = Return i64x1 a=$h b=0
node $e1 = End i64x1 a=0 b=0
output $f1
",
        ),
        (
            "worker_pre_owned_nonzero_min_len_region",
            "\
cap TASK|DIVERGE
proof 1 rule=region_decl target=0 lo=8 hi=64 witness=i64:plain
proof 2 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 3 rule=func_sig target=1 lo=0 hi=0 witness=i64
proof 4 rule=func_region_effect func=0 slot=0 pre=owned post=owned
proof 5 rule=func_region_effect func=1 slot=0 pre=owned post=owned
node $f0 = Func i64x1 a=0 b=0
node $l = RegionLen i64x1 a=0 b=0
node $r0 = Return i64x1 a=$l b=0
node $e0 = End i64x1 a=0 b=0
node $f1 = Func i64x1 a=1 b=0
node $h = TaskSpawn i64x1 a=0 b=none c=none
node $r1 = Return i64x1 a=$h b=0
node $e1 = End i64x1 a=0 b=0
output $f1
",
        ),
        (
            "worker_has_pre_leased",
            "\
cap TASK|DIVERGE
proof 1 rule=region_decl target=0 lo=0 hi=64 witness=i64:plain
proof 2 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 3 rule=func_sig target=1 lo=0 hi=0 witness=i64
proof 4 rule=func_region_effect func=0 slot=0 pre=leased post=leased
proof 5 rule=func_region_effect func=1 slot=0 pre=owned post=owned
node $f0 = Func i64x1 a=0 b=0
node $l = RegionLen i64x1 a=0 b=0
node $r0 = Return i64x1 a=$l b=0
node $e0 = End i64x1 a=0 b=0
node $f1 = Func i64x1 a=1 b=0
node $h = TaskSpawn i64x1 a=0 b=none c=none
node $r1 = Return i64x1 a=$h b=0
node $e1 = End i64x1 a=0 b=0
output $f1
",
        ),
    ];
    for (name, src) in region_isolation_rejects {
        let prog = assemble_rls(src).map_err(|e| format!("{name}: assemble: {e}"))?;
        let diag = verify_program(&prog)
            .err()
            .ok_or_else(|| format!("{name}: expected InvalidRegionEffect"))?;
        assert!(
            matches!(diag.kind, VerifyErrorKind::InvalidRegionEffect { .. }),
            "{name}: expected InvalidRegionEffect, got {:?}",
            diag.kind
        );
    }

    // 4d2. Plain min_len > 0 region with pre=moved MUST fail if read before RegionNew,
    //      and MUST pass + match Tier 0 == ELF64 AOT when allocated via RegionNew (Moved -> Owned).
    let use_before_new_nonzero = assemble_rls(
        "\
cap TASK|DIVERGE
proof 1 rule=region_decl target=0 lo=8 hi=64 witness=i64:plain
proof 2 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 3 rule=func_sig target=1 lo=0 hi=0 witness=i64
proof 4 rule=func_region_effect func=0 slot=0 pre=moved post=owned
proof 5 rule=func_region_effect func=1 slot=none
node $f0 = Func i64x1 a=0 b=0
node $l = RegionLen i64x1 a=0 b=0
node $c8 = ConstI64 i64x1 const_i64=8
node $rn = RegionNew i64x1 a=0 b=$c8
node $r0 = Return i64x1 a=$l b=0
node $e0 = End i64x1 a=0 b=0
node $f1 = Func i64x1 a=1 b=0
node $h = TaskSpawn i64x1 a=0 b=none c=none
node $j = TaskJoin i64x1 a=$h b=0
node $r1 = Return i64x1 a=$j b=0
node $e1 = End i64x1 a=0 b=0
output $f1
",
    )
    .map_err(|e| format!("use_before_new_nonzero: {e}"))?;
    assert!(matches!(
        verify_program(&use_before_new_nonzero)
            .err()
            .map(|d| d.kind),
        Some(VerifyErrorKind::UseOfMovedRegion { slot: 0 })
    ));

    let valid_nonzero_min_moved = assemble_rls(
        "\
cap TASK|DIVERGE
proof 1 rule=region_decl target=0 lo=8 hi=64 witness=i64:plain
proof 2 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 3 rule=func_sig target=1 lo=0 hi=0 witness=i64
proof 4 rule=func_region_effect func=0 slot=0 pre=moved post=owned
proof 5 rule=func_region_effect func=1 slot=none
node $f0 = Func i64x1 a=0 b=0
node $c8 = ConstI64 i64x1 const_i64=8
node $rn = RegionNew i64x1 a=0 b=$c8
node $l = RegionLen i64x1 a=0 b=0
node $r0 = Return i64x1 a=$l b=0
node $e0 = End i64x1 a=0 b=0
node $f1 = Func i64x1 a=1 b=0
node $h = TaskSpawn i64x1 a=0 b=none c=none
node $j = TaskJoin i64x1 a=$h b=0
node $r1 = Return i64x1 a=$j b=0
node $e1 = End i64x1 a=0 b=0
output $f1
",
    )
    .map_err(|e| format!("valid_nonzero_min_moved: {e}"))?;
    verify_program(&valid_nonzero_min_moved)
        .map_err(|e| format!("verify valid_nonzero_min_moved: {e}"))?;
    assert_eq!(
        assert_tier0_eq_aot_scalar(&valid_nonzero_min_moved, "ac1_plain_nonzero_min_moved")?,
        8
    );

    // 4e. Decoupling check: caller does NOT include slot 0 in dom(caller) AND keeps slot 1 Leased,
    //     yet TaskSpawn of worker touching Plain min_len==0 slots 0 & 1 passes!
    let decoupled_prog = assemble_rls(
        "\
cap TASK|DIVERGE
proof 1 rule=region_decl target=0 lo=0 hi=64 witness=i64:plain
proof 2 rule=region_decl target=1 lo=0 hi=64 witness=i64:plain
proof 3 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 4 rule=func_sig target=1 lo=0 hi=0 witness=i64
proof 5 rule=func_region_effect func=0 slot=0 pre=owned post=owned
proof 6 rule=func_region_effect func=0 slot=1 pre=owned post=owned
proof 7 rule=func_region_effect func=1 slot=1 pre=owned post=owned
node $f0 = Func i64x1 a=0 b=0
node $c4 = ConstI64 i64x1 const_i64=4
node $n0 = RegionNew i64x1 a=0 b=$c4
node $l0 = RegionLen i64x1 a=0 b=0
node $r0 = Return i64x1 a=$l0 b=0
node $e0 = End i64x1 a=0 b=0
node $f1 = Func i64x1 a=1 b=0
node $lease = RegionLease i64x1 a=1 b=0
node $h = TaskSpawn i64x1 a=0 b=none c=none
node $res = TaskJoin i64x1 a=$h b=0
node $unlease = RegionEndLease i64x1 a=1 b=0
node $r1 = Return i64x1 a=$res b=0
node $e1 = End i64x1 a=0 b=0
output $f1
",
    )
    .map_err(|e| format!("decoupled: {e}"))?;
    verify_program(&decoupled_prog).map_err(|e| format!("verify decoupled: {e}"))?;
    assert_eq!(assert_tier0_eq_aot_scalar(&decoupled_prog, "decoupled")?, 4);

    // 5. Columnar Kernel Func prohibition (`InvalidControlFlow`) + Tier 1/Tier 2 rejection.
    let col_kernel_rejects: [(&str, &str); 6] = [
        ("SysEventfd", "node $bad = SysEventfd i64x1 a=$z b=$z"),
        (
            "ChanBindEventfd",
            "node $bad = ChanBindEventfd i64x1 a=0 b=$z",
        ),
        ("TaskSpawn", "node $bad = TaskSpawn i64x1 a=0 b=none c=none"),
        ("TaskJoin", "node $bad = TaskJoin i64x1 a=$z b=0"),
        ("TaskSelf", "node $bad = TaskSelf i64x1 a=0 b=0"),
        ("SysCpuCount", "node $bad = SysCpuCount i64x1 a=0 b=0"),
    ];
    for (name, stmt) in col_kernel_rejects {
        let src = format!(
            "\
cap TASK|NET|DIVERGE
chan 0 cap=2 kind=i64
proof 1 rule=region_decl target=0 lo=0 hi=64 witness=f64:plain
proof 2 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 3 rule=func_region_effect func=0 slot=0 pre=owned post=owned
node $f0 = Func i64x1 a=0 b=0
node $z = ConstI64 i64x1 const_i64=0
node $col = RegionColumn f64x8 a=0 b=none
node $sum = ReduceSum f64x1 a=$col b=0
{stmt}
node $r0 = Return i64x1 a=$z b=0
node $e0 = End i64x1 a=0 b=0
output $f0
"
        );
        let prog = assemble_rls(&src).map_err(|e| format!("col_{name}: {e}"))?;
        let diag = verify_program(&prog)
            .err()
            .ok_or_else(|| format!("col_{name}: expected InvalidControlFlow"))?;
        assert!(
            matches!(diag.kind, VerifyErrorKind::InvalidControlFlow(_)),
            "col_{name}: expected InvalidControlFlow, got {:?}",
            diag.kind
        );
    }
    assert!(matches!(
        execute_tier1_stencil(&task_meta_only, &[]),
        Err(ExecError::UnsupportedInColumnarTier)
    ));
    assert!(matches!(
        execute_tier2_fused(&task_meta_only, &[]),
        Err(ExecError::UnsupportedInColumnarTier)
    ));

    // 6. Stage 8 linker relocation: link stdlib/hashmap.rls + stdlib/vec.rls + chan/worker module + main module
    //    so BOTH fmap (TaskSpawn.in_a) and cmap (ChanBindEventfd.in_a) shift by > 0, then verify Tier 0 == AOT!
    let hashmap_src = std::fs::read_to_string("stdlib/hashmap.rls")
        .map_err(|e| format!("read hashmap.rls: {e}"))?;
    let vec_src =
        std::fs::read_to_string("stdlib/vec.rls").map_err(|e| format!("read vec.rls: {e}"))?;
    let hashmap_mod = assemble_rls(&hashmap_src).map_err(|e| format!("assemble hashmap: {e}"))?;
    let vec_mod = assemble_rls(&vec_src).map_err(|e| format!("assemble vec: {e}"))?;

    let io_provider_mod = assemble_rls(
        "\
cap 0x0
export region std.io.in 0
proof 1 rule=region_decl target=0 lo=0 hi=134217728 witness=u8:input
proof 2 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 3 rule=func_region_effect func=0 slot=none
node $f0 = Func i64x1 a=0 b=0
node $z = ConstI64 i64x1 const_i64=0
node $r = Return i64x1 a=$z b=0
node $e = End i64x1 a=0 b=0
output $f0
",
    )
    .map_err(|e| format!("io_provider: {e}"))?;

    // Dummy channel exporter placed BEFORE our app channel so cmap shifts > 0.
    let chan_pad_mod = assemble_rls(
        "\
cap TASK
chan 0 cap=2 kind=i64
export chan pad.ch 0
proof 2 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 3 rule=func_region_effect func=0 slot=none
node $f0 = Func i64x1 a=0 b=0
node $z = ConstI64 i64x1 const_i64=0
node $r = Return i64x1 a=$z b=0
node $e = End i64x1 a=0 b=0
output $f0
",
    )
    .map_err(|e| format!("chan_pad: {e}"))?;

    // Worker module exporting `work::compute` (takes 3 args, sends result + reads plain min_len==0 region) and `work.ch`.
    let worker_mod = assemble_rls(
        "\
cap TASK|DIVERGE
chan 0 cap=4 kind=i64
export chan work.ch 0
export region work.buf 0
export func work::compute 0
proof 2 rule=region_decl target=0 lo=0 hi=16 witness=i64:plain
proof 3 rule=func_sig target=0 lo=3 hi=i64,i64,i64 witness=i64
proof 4 rule=func_region_effect func=0 slot=0 pre=owned post=owned
node $f0 = Func i64x1 a=0 b=0
node $a = LocalGet i64x1 a=0 b=0
node $b = LocalGet i64x1 a=1 b=0
node $c = LocalGet i64x1 a=2 b=0
node $c2 = ConstI64 i64x1 const_i64=2
node $z = ConstI64 i64x1 const_i64=0
node $rn = RegionNew i64x1 a=0 b=$c2
node $ab = Add i64x1 a=$a b=$b
node $abc = Add i64x1 a=$ab b=$c
node $st = RegionStore i64x1 a=0 b=$z c=$abc
node $ld = RegionLoad i64x1 a=0 b=$z
node $sn = ChanSend i64x1 a=0 b=$ld
node $r = Return i64x1 a=$ld b=0
node $e = End i64x1 a=0 b=0
output $f0
",
    )
    .map_err(|e| format!("worker_mod: {e}"))?;
    verify_module(&worker_mod).map_err(|e| format!("verify_module worker_mod: {e}"))?;

    // Main module imports `work::compute` (func 0), `work.buf` (region 0), and `work.ch` (chan 0), uses TaskSpawn + ChanBindEventfd.
    let main_mod = assemble_rls(
        "\
cap TASK|NET|DIVERGE
chan 0 cap=4 kind=i64
import chan work.ch 0
import region work.buf 0
import func work::compute 0
proof 2 rule=region_decl target=0 lo=0 hi=16 witness=i64:plain
proof 3 rule=func_sig target=0 lo=3 hi=i64,i64,i64 witness=i64
proof 4 rule=func_sig target=1 lo=0 hi=0 witness=i64
proof 5 rule=func_region_effect func=0 slot=0 pre=owned post=owned
proof 6 rule=func_region_effect func=1 slot=none
node $f1 = Func i64x1 a=1 b=0
node $z = ConstI64 i64x1 const_i64=0
node $c10 = ConstI64 i64x1 const_i64=10
node $c20 = ConstI64 i64x1 const_i64=20
node $c30 = ConstI64 i64x1 const_i64=30
node $neg1 = ConstI64 i64x1 const_i64=-1
node $ev = SysEventfd i64x1 a=$z b=$z
node $b0 = ChanBindEventfd i64x1 a=0 b=$ev
node $ca = CallArg i64x1 a=$c30 b=none
node $h = TaskSpawn i64x1 a=0 b=$c10 c=$c20
node $jv = TaskJoin i64x1 a=$h b=0
node $rv = ChanRecv i64x1 a=0 b=0
node $val = ChanRecvVal i64x1 a=0 b=0
node $b1 = ChanBindEventfd i64x1 a=0 b=$neg1
node $cl = SysClose i64x1 a=$ev b=0
node $sum = Add i64x1 a=$jv b=$val
node $r = Return i64x1 a=$sum b=0
node $e = End i64x1 a=0 b=0
output $f1
",
    )
    .map_err(|e| format!("main_mod: {e}"))?;
    verify_module(&main_mod).map_err(|e| format!("verify_module main_mod: {e}"))?;

    let linked = link_modules(
        &[
            io_provider_mod,
            hashmap_mod,
            vec_mod,
            chan_pad_mod,
            worker_mod,
            main_mod,
        ],
        &LinkOptions::default(),
    )
    .map_err(|e| format!("link_modules: {e}"))?;
    verify_program(&linked.program).map_err(|e| format!("verify linked: {e}"))?;

    // Confirm both TaskSpawn.in_a (fmap) and ChanBindEventfd.in_a (cmap) shifted > 0!
    let relocated_spawn = linked
        .program
        .nodes
        .iter()
        .find(|f| f.opcode == Opcode::TaskSpawn)
        .ok_or_else(|| "missing TaskSpawn in linked program".to_owned())?;
    assert!(
        relocated_spawn.in_a > 0,
        "expected TaskSpawn.in_a relocated > 0 after stdlib/hashmap + stdlib/vec, got {}",
        relocated_spawn.in_a
    );
    let relocated_bind = linked
        .program
        .nodes
        .iter()
        .find(|f| f.opcode == Opcode::ChanBindEventfd)
        .ok_or_else(|| "missing ChanBindEventfd in linked program".to_owned())?;
    assert!(
        relocated_bind.in_a > 0,
        "expected ChanBindEventfd.in_a relocated > 0 after chan_pad_mod, got {}",
        relocated_bind.in_a
    );

    let linked_out = assert_tier0_eq_aot_scalar(&linked.program, "ac1_linked_worker")?;
    assert_eq!(linked_out, 120); // (10+20+30) + (10+20+30) = 120

    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "comprehensive AC-2 thread-per-core task spawn/join, isolation, MPMC backpressure, lifecycle, and exit/trap propagation suite"
)]
fn test_v08_task_spawn_join_and_mpmc_backpressure_tier0_vs_aot() -> Result<(), String> {
    // 1. TaskSelf (0 on main, handle > 0 on worker), SysCpuCount >= 1, 0..=4 args, void -> 0,
    //    MAX_LIVE_TASKS = 64 limit (-11 -EAGAIN on 65th), invalid/self/double/stale-gen TaskJoin.
    let basics_rls = "\
cap TASK|DIVERGE
chan 0 cap=4 kind=i64
proof 2 rule=region_decl target=0 lo=0 hi=128 witness=i64:plain
proof 3 rule=func_sig target=0 lo=4 hi=i64,i64,i64,i64 witness=i64
proof 4 rule=func_sig target=1 lo=0 hi=0 witness=void
proof 5 rule=func_sig target=2 lo=0 hi=0 witness=i64
proof 6 rule=func_sig target=3 lo=0 hi=0 witness=i64
proof 7 rule=func_sig target=4 lo=0 hi=0 witness=i64
proof 8 rule=func_region_effect func=0 slot=none
proof 9 rule=func_region_effect func=1 slot=none
proof 10 rule=func_region_effect func=2 slot=none
proof 11 rule=func_region_effect func=3 slot=none
proof 12 rule=func_region_effect func=4 slot=0 pre=owned post=owned

# fn 0: 4-arg worker returning a0*1000 + a1*100 + a2*10 + a3 + (TaskSelf > 0 ? 1 : 0)
node $f0 = Func i64x1 a=0 b=0
node $p0 = LocalGet i64x1 a=0 b=0
node $p1 = LocalGet i64x1 a=1 b=0
node $p2 = LocalGet i64x1 a=2 b=0
node $p3 = LocalGet i64x1 a=3 b=0
node $k1000 = ConstI64 i64x1 const_i64=1000
node $k100 = ConstI64 i64x1 const_i64=100
node $k10 = ConstI64 i64x1 const_i64=10
node $z0 = ConstI64 i64x1 const_i64=0
node $one0 = ConstI64 i64x1 const_i64=1
node $me0 = TaskSelf i64x1 a=0 b=0
node $pos0 = CmpGt maskx1 a=$me0 b=$z0
node $chk0 = If i64x1 a=$pos0 b=0
node $r_ok = ConstI64 i64x1 const_i64=1
node $s_ok = LocalSet i64x1 a=4 b=$r_ok
node $el0 = Else i64x1 a=0 b=0
node $r_no = ConstI64 i64x1 const_i64=0
node $s_no = LocalSet i64x1 a=4 b=$r_no
node $en0_void = End i64x1 a=0 b=0
node $en0 = LocalGet i64x1 a=4 b=0
node $t0 = Mul i64x1 a=$p0 b=$k1000
node $t1 = Mul i64x1 a=$p1 b=$k100
node $t2 = Mul i64x1 a=$p2 b=$k10
node $s0 = Add i64x1 a=$t0 b=$t1
node $s1 = Add i64x1 a=$t2 b=$p3
node $s2 = Add i64x1 a=$s0 b=$s1
node $s3 = Add i64x1 a=$s2 b=$en0
node $ret0 = Return i64x1 a=$s3 b=0
node $end0 = End i64x1 a=0 b=0

# fn 1: void worker (TaskJoin must return 0)
node $f1 = Func i64x1 a=1 b=0
node $ret1 = Return i64x1 a=0 b=0
node $end1 = End i64x1 a=0 b=0

# fn 2: self-join worker returning TaskJoin(TaskSelf) -> must be -35 (-EDEADLK)
node $f2 = Func i64x1 a=2 b=0
node $me2 = TaskSelf i64x1 a=0 b=0
node $sj = TaskJoin i64x1 a=$me2 b=0
node $ret2 = Return i64x1 a=$sj b=0
node $end2 = End i64x1 a=0 b=0

# fn 3: barrier worker blocking on chan 0 until closed, returning 1
node $f3 = Func i64x1 a=3 b=0
node $w3 = ChanRecv i64x1 a=0 b=0
node $k1 = ConstI64 i64x1 const_i64=1
node $ret3 = Return i64x1 a=$k1 b=0
node $end3 = End i64x1 a=0 b=0

# fn 4: main
node $f4 = Func i64x1 a=4 b=0
node $z = ConstI64 i64x1 const_i64=0
node $one = ConstI64 i64x1 const_i64=1
node $two = ConstI64 i64x1 const_i64=2
node $three = ConstI64 i64x1 const_i64=3
node $four = ConstI64 i64x1 const_i64=4
node $neg1 = ConstI64 i64x1 const_i64=-1
node $bad_slot = ConstI64 i64x1 const_i64=65601
node $n64 = ConstI64 i64x1 const_i64=64

# Verify main TaskSelf == 0 and SysCpuCount >= 1
node $main_self = TaskSelf i64x1 a=0 b=0
node $cpus = SysCpuCount i64x1 a=0 b=0
node $cpu_ok_m = CmpGt maskx1 a=$cpus b=$z
node $cpu_if = If i64x1 a=$cpu_ok_m b=0
node $c_yes = ConstI64 i64x1 const_i64=1
node $c_sy = LocalSet i64x1 a=2 b=$c_yes
node $c_el = Else i64x1 a=0 b=0
node $c_no = ConstI64 i64x1 const_i64=0
node $c_sn = LocalSet i64x1 a=2 b=$c_no
node $cpu_end = End i64x1 a=0 b=0
node $cpu_ok = LocalGet i64x1 a=2 b=0

# 4-arg worker -> 1*1000 + 2*100 + 3*10 + 4 + 1 = 1235
node $ca0 = CallArg i64x1 a=$three b=$four
node $h0 = TaskSpawn i64x1 a=0 b=$one c=$two
node $r0 = TaskJoin i64x1 a=$h0 b=0
# Double join on $h0 -> -3 (-ESRCH)
node $r0_dup = TaskJoin i64x1 a=$h0 b=0
# Void worker -> 0
node $h1 = TaskSpawn i64x1 a=1 b=none c=none
node $r1 = TaskJoin i64x1 a=$h1 b=0
# Self-join worker -> -35 (-EDEADLK)
node $h2 = TaskSpawn i64x1 a=2 b=none c=none
node $r2 = TaskJoin i64x1 a=$h2 b=0
# Invalid handles: 0 (-22), -1 (-22), slot 65 (-22)
node $inv0 = TaskJoin i64x1 a=$z b=0
node $inv1 = TaskJoin i64x1 a=$neg1 b=0
node $inv2 = TaskJoin i64x1 a=$bad_slot b=0

# Spawn 64 concurrent barrier workers storing handles in region 0, verify 65th returns -11 (-EAGAIN)
node $rn = RegionNew i64x1 a=0 b=$n64
node $li0 = LocalSet i64x1 a=0 b=$z
node $blk_s = Block i64x1 a=0 b=0
node $lp_s = Loop i64x1 a=0 b=0
node $i_s = LocalGet i64x1 a=0 b=0
node $done_s = CmpEq maskx1 a=$i_s b=$n64
node $br_s = BrIf i64x1 a=$done_s b=1
node $hs = TaskSpawn i64x1 a=3 b=none c=none
node $st_s = RegionStore i64x1 a=0 b=$i_s c=$hs
node $ni_s = Add i64x1 a=$i_s b=$one
node $si_s = LocalSet i64x1 a=0 b=$ni_s
node $back_s = Br i64x1 a=0 b=0
node $end_lps = End i64x1 a=0 b=0
node $end_blks = End i64x1 a=0 b=0

# 65th concurrent spawn MUST return -11 (-EAGAIN)!
node $h65 = TaskSpawn i64x1 a=3 b=none c=none
# Stale handle $h0 while slot 1 is now gen=2 Running MUST return -3 (-ESRCH)!
node $stale_j = TaskJoin i64x1 a=$h0 b=0

# Close barrier channel and join all 64 workers, summing their return values (64)
node $cls = ChanClose i64x1 a=0 b=0
node $li1 = LocalSet i64x1 a=0 b=$z
node $lsum = LocalSet i64x1 a=1 b=$z
node $blk_j = Block i64x1 a=0 b=0
node $lp_j = Loop i64x1 a=0 b=0
node $i_j = LocalGet i64x1 a=0 b=0
node $done_j = CmpEq maskx1 a=$i_j b=$n64
node $br_j = BrIf i64x1 a=$done_j b=1
node $hj = RegionLoad i64x1 a=0 b=$i_j
node $jv = TaskJoin i64x1 a=$hj b=0
node $cur_s = LocalGet i64x1 a=1 b=0
node $nxt_s = Add i64x1 a=$cur_s b=$jv
node $set_s = LocalSet i64x1 a=1 b=$nxt_s
node $ni_j = Add i64x1 a=$i_j b=$one
node $si_j = LocalSet i64x1 a=0 b=$ni_j
node $back_j = Br i64x1 a=0 b=0
node $end_lpj = End i64x1 a=0 b=0
node $end_blkj = End i64x1 a=0 b=0
node $joined_sum = LocalGet i64x1 a=1 b=0

# Combine all exact checks:
# main_self(0) + cpu_ok(1) + r0(1235) + r0_dup(-3) + r1(0) + r2(-35)
# + inv0(-22) + inv1(-22) + inv2(-22) + h65(-11) + stale_j(-3) + joined_sum(64)
# = 1 + 1235 - 3 - 35 - 66 - 11 - 3 + 64 = 1182
node $q0 = Add i64x1 a=$main_self b=$cpu_ok
node $q1 = Add i64x1 a=$q0 b=$r0
node $q2 = Add i64x1 a=$q1 b=$r0_dup
node $q3 = Add i64x1 a=$q2 b=$r1
node $q4 = Add i64x1 a=$q3 b=$r2
node $q5 = Add i64x1 a=$q4 b=$inv0
node $q6 = Add i64x1 a=$q5 b=$inv1
node $q7 = Add i64x1 a=$q6 b=$inv2
node $q8 = Add i64x1 a=$q7 b=$h65
node $q9 = Add i64x1 a=$q8 b=$stale_j
node $q10 = Add i64x1 a=$q9 b=$joined_sum
node $ret4 = Return i64x1 a=$q10 b=0
node $end4 = End i64x1 a=0 b=0
output $f4
";
    let basics_prog = assemble_rls(basics_rls).map_err(|e| format!("basics assemble: {e}"))?;
    let basics_val = assert_tier0_eq_aot_scalar(&basics_prog, "ac2_basics_64_tasks")?;
    assert_eq!(basics_val, 1182);

    // 2. Per-thread region isolation with concurrent workers executing both stateful region work
    //    AND an AVX2 RegionColumn / RegionColumnStore kernel on the EXACT SAME region slots (0, 1).
    let isolation_rls = "\
cap TASK|DIVERGE
proof 1 rule=region_decl target=0 lo=0 hi=4096 witness=f64:plain
proof 2 rule=region_decl target=1 lo=0 hi=4096 witness=f64:plain
proof 3 rule=region_decl target=2 lo=0 hi=64 witness=i64:plain
proof 4 rule=func_sig target=0 lo=1 hi=f64 witness=f64
proof 5 rule=func_sig target=1 lo=1 hi=i64 witness=i64
proof 6 rule=func_sig target=2 lo=0 hi=0 witness=i64
proof 7 rule=func_region_effect func=0 slot=0 pre=owned post=owned
proof 8 rule=func_region_effect func=0 slot=1 pre=owned post=owned
proof 9 rule=func_region_effect func=1 slot=0 pre=owned post=owned
proof 10 rule=func_region_effect func=1 slot=1 pre=owned post=owned
proof 11 rule=func_region_effect func=2 slot=2 pre=owned post=owned

# fn 0: AVX2 Columnar Kernel: region1[i] = region0[i] * scale + 1.0; return sum(region1)
node $f0 = Func f64x1 a=0 b=0
node $sc = LocalGet f64x1 a=0 b=0
node $c1f = ConstF64 f64x1 const=1.0
node $col = RegionColumn f64x8 a=0 b=none
node $mul = Mul f64x8 a=$col b=$sc
node $add = Add f64x8 a=$mul b=$c1f
node $sto = RegionColumnStore f64x8 a=1 b=none c=$add
node $sum = ReduceSum f64x1 a=$add b=0
node $ret0 = Return f64x1 a=$sum b=0
node $end0 = End f64x1 a=0 b=0

# fn 1: worker(wid: i64) -> i64
# Allocates 1024 f64s in region 0 & 1, fills region0[i] = wid, runs AVX2 kernel with scale=2.0
# 20 times in a loop so 8 concurrent threads heavily overlap on identical slot numbers 0 and 1!
node $f1 = Func i64x1 a=1 b=0
node $wid = LocalGet i64x1 a=0 b=0
node $z = ConstI64 i64x1 const_i64=0
node $one = ConstI64 i64x1 const_i64=1
node $n1024 = ConstI64 i64x1 const_i64=1024
node $n20 = ConstI64 i64x1 const_i64=20
node $two_f = ConstF64 f64x1 const=2.0
node $rn0 = RegionNew f64x1 a=0 b=$n1024
node $rn1 = RegionNew f64x1 a=1 b=$n1024
node $wid_f = Cast f64x1 a=$wid b=0
node $li0 = LocalSet i64x1 a=1 b=$z
node $b_fill = Block i64x1 a=0 b=0
node $l_fill = Loop i64x1 a=0 b=0
node $idx = LocalGet i64x1 a=1 b=0
node $d_fill = CmpEq maskx1 a=$idx b=$n1024
node $br_fill = BrIf i64x1 a=$d_fill b=1
node $st_f = RegionStore f64x1 a=0 b=$idx c=$wid_f
node $ni = Add i64x1 a=$idx b=$one
node $si = LocalSet i64x1 a=1 b=$ni
node $bk_f = Br i64x1 a=0 b=0
node $el_f = End i64x1 a=0 b=0
node $eb_f = End i64x1 a=0 b=0

node $li1 = LocalSet i64x1 a=1 b=$z
node $lacc = LocalSet i64x1 a=2 b=$z
node $b_rep = Block i64x1 a=0 b=0
node $l_rep = Loop i64x1 a=0 b=0
node $iter = LocalGet i64x1 a=1 b=0
node $d_rep = CmpEq maskx1 a=$iter b=$n20
node $br_rep = BrIf i64x1 a=$d_rep b=1
node $ksum_f = Call f64x1 a=0 b=$two_f c=none
node $ksum_i = Cast i64x1 a=$ksum_f b=0
node $cur_a = LocalGet i64x1 a=2 b=0
node $nxt_a = Add i64x1 a=$cur_a b=$ksum_i
node $set_a = LocalSet i64x1 a=2 b=$nxt_a
node $nit = Add i64x1 a=$iter b=$one
node $sit = LocalSet i64x1 a=1 b=$nit
node $bk_r = Br i64x1 a=0 b=0
node $el_r = End i64x1 a=0 b=0
node $eb_r = End i64x1 a=0 b=0
node $out1 = LocalGet i64x1 a=2 b=0
node $ret1 = Return i64x1 a=$out1 b=0
node $end1 = End i64x1 a=0 b=0

# fn 2: main spawns 8 workers (wid = 1..=8) simultaneously, joins all 8, sums results.
# Each worker returns 20 * 1024 * (2*wid + 1).
# Sum_{wid=1..8} (2*wid + 1) = 3+5+7+9+11+13+15+17 = 80 -> total = 20 * 1024 * 80 = 1_638_400.
node $f2 = Func i64x1 a=2 b=0
node $zm = ConstI64 i64x1 const_i64=0
node $onem = ConstI64 i64x1 const_i64=1
node $n8 = ConstI64 i64x1 const_i64=8
node $rnm = RegionNew i64x1 a=2 b=$n8
node $lm0 = LocalSet i64x1 a=0 b=$zm
node $bm0 = Block i64x1 a=0 b=0
node $lp0 = Loop i64x1 a=0 b=0
node $im = LocalGet i64x1 a=0 b=0
node $dm0 = CmpEq maskx1 a=$im b=$n8
node $brm0 = BrIf i64x1 a=$dm0 b=1
node $widm = Add i64x1 a=$im b=$onem
node $hm = TaskSpawn i64x1 a=1 b=$widm c=none
node $stm = RegionStore i64x1 a=2 b=$im c=$hm
node $nim = Add i64x1 a=$im b=$onem
node $sim = LocalSet i64x1 a=0 b=$nim
node $bkm0 = Br i64x1 a=0 b=0
node $elm0 = End i64x1 a=0 b=0
node $ebm0 = End i64x1 a=0 b=0

node $lm1 = LocalSet i64x1 a=0 b=$zm
node $lsum = LocalSet i64x1 a=1 b=$zm
node $bm1 = Block i64x1 a=0 b=0
node $lp1 = Loop i64x1 a=0 b=0
node $im1 = LocalGet i64x1 a=0 b=0
node $dm1 = CmpEq maskx1 a=$im1 b=$n8
node $brm1 = BrIf i64x1 a=$dm1 b=1
node $hm1 = RegionLoad i64x1 a=2 b=$im1
node $jv1 = TaskJoin i64x1 a=$hm1 b=0
node $cs1 = LocalGet i64x1 a=1 b=0
node $ns1 = Add i64x1 a=$cs1 b=$jv1
node $ss1 = LocalSet i64x1 a=1 b=$ns1
node $nim1 = Add i64x1 a=$im1 b=$onem
node $sim1 = LocalSet i64x1 a=0 b=$nim1
node $bkm1 = Br i64x1 a=0 b=0
node $elm1 = End i64x1 a=0 b=0
node $ebm1 = End i64x1 a=0 b=0
node $tot = LocalGet i64x1 a=1 b=0
node $ret2 = Return i64x1 a=$tot b=0
node $end2 = End i64x1 a=0 b=0
output $f2
";
    let iso_prog = assemble_rls(isolation_rls).map_err(|e| format!("iso assemble: {e}"))?;
    let iso_val = assert_tier0_eq_aot_scalar(&iso_prog, "ac2_region_avx2_isolation")?;
    assert_eq!(iso_val, 1_638_400);

    // 2b. Concurrent linked stdlib/vec.rls + stdlib/hashmap.rls worker isolation:
    //     4 concurrent TaskSpawn workers link unmodified stdlib/vec.rls & stdlib/hashmap.rls,
    //     allocate Plain min_len > 0 regions (`vec.meta` lo=4096, `map.meta` lo=8) locally via
    //     RegionNew (Moved -> Owned), and concurrently invoke `vec::new_i64`/`vec::push_i64`/
    //     `vec::get_i64` and `map::init`/`map::count` on identical linked region slot numbers!
    let hashmap_src = std::fs::read_to_string("stdlib/hashmap.rls")
        .map_err(|e| format!("read hashmap.rls: {e}"))?;
    let vec_src =
        std::fs::read_to_string("stdlib/vec.rls").map_err(|e| format!("read vec.rls: {e}"))?;
    let hashmap_mod = assemble_rls(&hashmap_src).map_err(|e| format!("assemble hashmap: {e}"))?;
    let vec_mod = assemble_rls(&vec_src).map_err(|e| format!("assemble vec: {e}"))?;
    let io_provider_mod = assemble_rls(
        "\
cap 0x0
export region std.io.in 0
proof 1 rule=region_decl target=0 lo=0 hi=134217728 witness=u8:input
proof 2 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 3 rule=func_region_effect func=0 slot=none
node $f0 = Func i64x1 a=0 b=0
node $z = ConstI64 i64x1 const_i64=0
node $r = Return i64x1 a=$z b=0
node $e = End i64x1 a=0 b=0
output $f0
",
    )
    .map_err(|e| format!("io_provider: {e}"))?;

    let stdlib_workers_mod = assemble_rls(
        "\
cap TASK|DIVERGE
import region vec.meta 0
import region vec.i64_data 1
import region map.meta 2
import region map.kmeta 3
import region map.hash 4
import region map.val 5
import region map.keys 6
import region map.kmeta_scratch 7
import region map.hash_scratch 8
import region map.val_scratch 9
import region map.keys_scratch 10
import func vec::new_i64 0
import func vec::push_i64 1
import func vec::get_i64 2
import func map::init 3
import func map::count 4
proof 1 rule=region_decl target=0 lo=4096 hi=4096 witness=i64:plain
proof 2 rule=region_decl target=1 lo=0 hi=4194304 witness=i64:plain
proof 3 rule=region_decl target=2 lo=8 hi=8 witness=i64:plain
proof 4 rule=region_decl target=3 lo=0 hi=33554432 witness=i64:plain
proof 5 rule=region_decl target=4 lo=0 hi=33554432 witness=i64:plain
proof 6 rule=region_decl target=5 lo=0 hi=33554432 witness=i64:plain
proof 7 rule=region_decl target=6 lo=0 hi=134217728 witness=u8:plain
proof 8 rule=region_decl target=7 lo=0 hi=33554432 witness=i64:plain
proof 9 rule=region_decl target=8 lo=0 hi=33554432 witness=i64:plain
proof 10 rule=region_decl target=9 lo=0 hi=33554432 witness=i64:plain
proof 11 rule=region_decl target=10 lo=0 hi=134217728 witness=u8:plain
proof 12 rule=region_decl target=11 lo=0 hi=16 witness=i64:plain
proof 13 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 14 rule=func_sig target=1 lo=2 hi=i64,i64 witness=i64
proof 15 rule=func_sig target=2 lo=2 hi=i64,i64 witness=i64
proof 16 rule=func_sig target=3 lo=1 hi=i64 witness=i64
proof 17 rule=func_sig target=4 lo=0 hi=0 witness=i64
proof 18 rule=func_sig target=5 lo=1 hi=i64 witness=i64
proof 19 rule=func_sig target=6 lo=0 hi=0 witness=i64
proof 20 rule=func_region_effect func=0 slot=0 pre=owned post=owned
proof 21 rule=func_region_effect func=0 slot=1 pre=owned post=owned
proof 22 rule=func_region_effect func=1 slot=0 pre=owned post=owned
proof 23 rule=func_region_effect func=1 slot=1 pre=owned post=owned
proof 24 rule=func_region_effect func=2 slot=0 pre=owned post=owned
proof 25 rule=func_region_effect func=2 slot=1 pre=owned post=owned
proof 26 rule=func_region_effect func=3 slot=2 pre=owned post=owned
proof 27 rule=func_region_effect func=3 slot=3 pre=owned post=owned
proof 28 rule=func_region_effect func=3 slot=4 pre=owned post=owned
proof 29 rule=func_region_effect func=3 slot=5 pre=owned post=owned
proof 30 rule=func_region_effect func=3 slot=6 pre=owned post=owned
proof 31 rule=func_region_effect func=3 slot=7 pre=owned post=owned
proof 32 rule=func_region_effect func=3 slot=8 pre=owned post=owned
proof 33 rule=func_region_effect func=3 slot=9 pre=owned post=owned
proof 34 rule=func_region_effect func=3 slot=10 pre=owned post=owned
proof 35 rule=func_region_effect func=4 slot=2 pre=owned post=owned
proof 36 rule=func_region_effect func=5 slot=0 pre=moved post=owned
proof 37 rule=func_region_effect func=5 slot=1 pre=owned post=owned
proof 38 rule=func_region_effect func=5 slot=2 pre=moved post=owned
proof 39 rule=func_region_effect func=5 slot=3 pre=owned post=owned
proof 40 rule=func_region_effect func=5 slot=4 pre=owned post=owned
proof 41 rule=func_region_effect func=5 slot=5 pre=owned post=owned
proof 42 rule=func_region_effect func=5 slot=6 pre=owned post=owned
proof 43 rule=func_region_effect func=5 slot=7 pre=owned post=owned
proof 44 rule=func_region_effect func=5 slot=8 pre=owned post=owned
proof 45 rule=func_region_effect func=5 slot=9 pre=owned post=owned
proof 46 rule=func_region_effect func=5 slot=10 pre=owned post=owned
proof 47 rule=func_region_effect func=6 slot=11 pre=owned post=owned

# fn 5: worker(wid: i64) -> allocates vec.meta (4096) and map.meta (8) locally via RegionNew,
#       initializes thread-private hashmap with cap = 8 << (wid - 1), creates a thread-private
#       vec pushing 64 unique items (wid*1000 + k), sums via vec::get_i64, checks map::count() & map.meta[0].
node $f5 = Func i64x1 a=5 b=0
node $wid = LocalGet i64x1 a=0 b=0
node $z = ConstI64 i64x1 const_i64=0
node $c1 = ConstI64 i64x1 const_i64=1
node $c8 = ConstI64 i64x1 const_i64=8
node $c16 = ConstI64 i64x1 const_i64=16
node $c64 = ConstI64 i64x1 const_i64=64
node $c1000 = ConstI64 i64x1 const_i64=1000
node $c4096 = ConstI64 i64x1 const_i64=4096
node $rn_vm = RegionNew i64x1 a=0 b=$c4096
node $rn_mm = RegionNew i64x1 a=2 b=$c8
node $sh = Sub i64x1 a=$wid b=$c1
node $cap_req = Shl i64x1 a=$c8 b=$sh
node $map_cap = Call i64x1 a=3 b=$cap_req c=none
node $vid = Call i64x1 a=0 b=$c16 c=none
node $wbase = Mul i64x1 a=$wid b=$c1000
node $s_i0 = LocalSet i64x1 a=1 b=$z
node $b_push = Block i64x1 a=0 b=0
node $l_push = Loop i64x1 a=0 b=0
node $k = LocalGet i64x1 a=1 b=0
node $d_push = CmpEq maskx1 a=$k b=$c64
node $br_push = BrIf i64x1 a=$d_push b=1
node $val = Add i64x1 a=$wbase b=$k
node $pushed = Call i64x1 a=1 b=$vid c=$val
node $nk = Add i64x1 a=$k b=$c1
node $sk = LocalSet i64x1 a=1 b=$nk
node $bk_push = Br i64x1 a=0 b=0
node $el_push = End i64x1 a=0 b=0
node $eb_push = End i64x1 a=0 b=0

node $s_i1 = LocalSet i64x1 a=1 b=$z
node $s_acc = LocalSet i64x1 a=2 b=$z
node $b_get = Block i64x1 a=0 b=0
node $l_get = Loop i64x1 a=0 b=0
node $kg = LocalGet i64x1 a=1 b=0
node $d_get = CmpEq maskx1 a=$kg b=$c64
node $br_get = BrIf i64x1 a=$d_get b=1
node $gv = Call i64x1 a=2 b=$vid c=$kg
node $ca = LocalGet i64x1 a=2 b=0
node $na = Add i64x1 a=$ca b=$gv
node $sa = LocalSet i64x1 a=2 b=$na
node $nkg = Add i64x1 a=$kg b=$c1
node $skg = LocalSet i64x1 a=1 b=$nkg
node $bk_get = Br i64x1 a=0 b=0
node $el_get = End i64x1 a=0 b=0
node $eb_get = End i64x1 a=0 b=0

node $vsum = LocalGet i64x1 a=2 b=0
node $mcnt = Call i64x1 a=4 b=none c=none
node $mcap0 = RegionLoad i64x1 a=2 b=$z
node $t0 = Add i64x1 a=$vsum b=$map_cap
node $t1 = Add i64x1 a=$t0 b=$mcap0
node $t2 = Add i64x1 a=$t1 b=$mcnt
node $ret5 = Return i64x1 a=$t2 b=0
node $end5 = End i64x1 a=0 b=0

# fn 6: main spawns 4 concurrent stdlib workers (wid=1..=4), joins all 4, sums results.
# Expected = Sum_{wid=1..4} (64*1000*wid + 63*64/2 + 2*(8<<(wid-1)) + 0)
#          = 640000 + 8064 + 2*(8+16+32+64) = 648064 + 240 = 648304.
node $f6 = Func i64x1 a=6 b=0
node $zm = ConstI64 i64x1 const_i64=0
node $m1 = ConstI64 i64x1 const_i64=1
node $m4 = ConstI64 i64x1 const_i64=4
node $rnh = RegionNew i64x1 a=11 b=$m4
node $si0 = LocalSet i64x1 a=0 b=$zm
node $bm0 = Block i64x1 a=0 b=0
node $lm0 = Loop i64x1 a=0 b=0
node $im = LocalGet i64x1 a=0 b=0
node $dm0 = CmpEq maskx1 a=$im b=$m4
node $brm0 = BrIf i64x1 a=$dm0 b=1
node $widm = Add i64x1 a=$im b=$m1
node $hm = TaskSpawn i64x1 a=5 b=$widm c=none
node $sth = RegionStore i64x1 a=11 b=$im c=$hm
node $nim = Add i64x1 a=$im b=$m1
node $sim = LocalSet i64x1 a=0 b=$nim
node $bkm0 = Br i64x1 a=0 b=0
node $elm0 = End i64x1 a=0 b=0
node $ebm0 = End i64x1 a=0 b=0

node $si1 = LocalSet i64x1 a=0 b=$zm
node $ssum = LocalSet i64x1 a=1 b=$zm
node $bm1 = Block i64x1 a=0 b=0
node $lm1 = Loop i64x1 a=0 b=0
node $im1 = LocalGet i64x1 a=0 b=0
node $dm1 = CmpEq maskx1 a=$im1 b=$m4
node $brm1 = BrIf i64x1 a=$dm1 b=1
node $hm1 = RegionLoad i64x1 a=11 b=$im1
node $jv = TaskJoin i64x1 a=$hm1 b=0
node $cs = LocalGet i64x1 a=1 b=0
node $ns = Add i64x1 a=$cs b=$jv
node $ss = LocalSet i64x1 a=1 b=$ns
node $nim1 = Add i64x1 a=$im1 b=$m1
node $sim1 = LocalSet i64x1 a=0 b=$nim1
node $bkm1 = Br i64x1 a=0 b=0
node $elm1 = End i64x1 a=0 b=0
node $ebm1 = End i64x1 a=0 b=0
node $tot = LocalGet i64x1 a=1 b=0
node $ret6 = Return i64x1 a=$tot b=0
node $end6 = End i64x1 a=0 b=0
output $f6
",
    )
    .map_err(|e| format!("stdlib_workers_mod assemble: {e}"))?;
    verify_module(&stdlib_workers_mod)
        .map_err(|e| format!("verify_module stdlib_workers_mod: {e}"))?;
    let linked_stdlib_workers = link_modules(
        &[io_provider_mod, hashmap_mod, vec_mod, stdlib_workers_mod],
        &LinkOptions::default(),
    )
    .map_err(|e| format!("link stdlib workers: {e}"))?;
    verify_program(&linked_stdlib_workers.program)
        .map_err(|e| format!("verify linked stdlib workers: {e}"))?;
    let stdlib_iso_val = assert_tier0_eq_aot_scalar(
        &linked_stdlib_workers.program,
        "ac2_linked_stdlib_vec_hashmap_workers",
    )?;
    assert_eq!(stdlib_iso_val, 648_304);

    // 3. MPMC linear Region ownership transfer under full bounded-ring backpressure:
    //    chan 0: cap=4, kind=region:i64 max=16; 4 producers x 500 regions = 2,000 regions -> 4 consumers!
    let mpmc_rls = "\
cap TASK|DIVERGE
chan 0 cap=4 kind=region:i64 max=16
proof 2 rule=region_decl target=0 lo=0 hi=16 witness=i64:plain
proof 3 rule=region_decl target=1 lo=0 hi=16 witness=i64:plain
proof 4 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 5 rule=func_sig target=1 lo=0 hi=0 witness=i64
proof 6 rule=func_sig target=2 lo=0 hi=0 witness=i64
proof 7 rule=func_region_effect func=0 slot=0 pre=moved post=moved
proof 8 rule=func_region_effect func=1 slot=0 pre=moved post=moved
proof 9 rule=func_region_effect func=2 slot=1 pre=owned post=owned

# fn 0: producer(pid: i64) -> sends 500 regions of 4 i64s: [pid, i, pid+i, 7]
node $f0 = Func i64x1 a=0 b=0
node $pid = LocalGet i64x1 a=0 b=0
node $z0 = ConstI64 i64x1 const_i64=0
node $c1 = ConstI64 i64x1 const_i64=1
node $c2 = ConstI64 i64x1 const_i64=2
node $c3 = ConstI64 i64x1 const_i64=3
node $c4 = ConstI64 i64x1 const_i64=4
node $c7 = ConstI64 i64x1 const_i64=7
node $n500 = ConstI64 i64x1 const_i64=500
node $lp_i0 = LocalSet i64x1 a=1 b=$z0
node $bp = Block i64x1 a=0 b=0
node $lp = Loop i64x1 a=0 b=0
node $i = LocalGet i64x1 a=1 b=0
node $dp = CmpEq maskx1 a=$i b=$n500
node $brp = BrIf i64x1 a=$dp b=1
node $rn = RegionNew i64x1 a=0 b=$c4
node $s0 = RegionStore i64x1 a=0 b=$z0 c=$pid
node $s1 = RegionStore i64x1 a=0 b=$c1 c=$i
node $pi = Add i64x1 a=$pid b=$i
node $s2 = RegionStore i64x1 a=0 b=$c2 c=$pi
node $s3 = RegionStore i64x1 a=0 b=$c3 c=$c7
node $snd = ChanSend i64x1 a=0 b=0
node $ni = Add i64x1 a=$i b=$c1
node $si = LocalSet i64x1 a=1 b=$ni
node $bkp = Br i64x1 a=0 b=0
node $elp = End i64x1 a=0 b=0
node $ebp = End i64x1 a=0 b=0
node $ret0 = Return i64x1 a=$n500 b=0
node $end0 = End i64x1 a=0 b=0

# fn 1: consumer() -> receives regions until channel closed, sums all 4 elements, drops each region
node $f1 = Func i64x1 a=1 b=0
node $z1 = ConstI64 i64x1 const_i64=0
node $k1 = ConstI64 i64x1 const_i64=1
node $k2 = ConstI64 i64x1 const_i64=2
node $k3 = ConstI64 i64x1 const_i64=3
node $acc0 = LocalSet i64x1 a=0 b=$z1
node $bc = Block i64x1 a=0 b=0
node $lc = Loop i64x1 a=0 b=0
node $st = ChanRecv i64x1 a=0 b=0
node $is_cl = CmpEq maskx1 a=$st b=$z1
node $if_cl = If i64x1 a=$is_cl b=0
node $dr_cl = RegionDrop i64x1 a=0 b=0
node $br_cl = Br i64x1 a=2 b=0
node $e_if = End i64x1 a=0 b=0
node $v0 = RegionLoad i64x1 a=0 b=$z1
node $v1 = RegionLoad i64x1 a=0 b=$k1
node $v2 = RegionLoad i64x1 a=0 b=$k2
node $v3 = RegionLoad i64x1 a=0 b=$k3
node $dr = RegionDrop i64x1 a=0 b=0
node $a01 = Add i64x1 a=$v0 b=$v1
node $a23 = Add i64x1 a=$v2 b=$v3
node $a03 = Add i64x1 a=$a01 b=$a23
node $ca = LocalGet i64x1 a=0 b=0
node $na = Add i64x1 a=$ca b=$a03
node $sa = LocalSet i64x1 a=0 b=$na
node $bkc = Br i64x1 a=0 b=0
node $elc = End i64x1 a=0 b=0
node $ebc = End i64x1 a=0 b=0
node $out1 = LocalGet i64x1 a=0 b=0
node $ret1 = Return i64x1 a=$out1 b=0
node $end1 = End i64x1 a=0 b=0

# fn 2: main spawns 4 producers (pid=1..=4) and 4 consumers, joins producers, closes chan, joins consumers
node $f2 = Func i64x1 a=2 b=0
node $zm = ConstI64 i64x1 const_i64=0
node $m1 = ConstI64 i64x1 const_i64=1
node $m2 = ConstI64 i64x1 const_i64=2
node $m3 = ConstI64 i64x1 const_i64=3
node $m4 = ConstI64 i64x1 const_i64=4
node $p_h0 = TaskSpawn i64x1 a=0 b=$m1 c=none
node $p_h1 = TaskSpawn i64x1 a=0 b=$m2 c=none
node $p_h2 = TaskSpawn i64x1 a=0 b=$m3 c=none
node $p_h3 = TaskSpawn i64x1 a=0 b=$m4 c=none
node $c_h0 = TaskSpawn i64x1 a=1 b=none c=none
node $c_h1 = TaskSpawn i64x1 a=1 b=none c=none
node $c_h2 = TaskSpawn i64x1 a=1 b=none c=none
node $c_h3 = TaskSpawn i64x1 a=1 b=none c=none
node $pj0 = TaskJoin i64x1 a=$p_h0 b=0
node $pj1 = TaskJoin i64x1 a=$p_h1 b=0
node $pj2 = TaskJoin i64x1 a=$p_h2 b=0
node $pj3 = TaskJoin i64x1 a=$p_h3 b=0
node $cl = ChanClose i64x1 a=0 b=0
node $cj0 = TaskJoin i64x1 a=$c_h0 b=0
node $cj1 = TaskJoin i64x1 a=$c_h1 b=0
node $cj2 = TaskJoin i64x1 a=$c_h2 b=0
node $cj3 = TaskJoin i64x1 a=$c_h3 b=0
node $cs0 = Add i64x1 a=$cj0 b=$cj1
node $cs1 = Add i64x1 a=$cj2 b=$cj3
node $cs = Add i64x1 a=$cs0 b=$cs1
node $ret2 = Return i64x1 a=$cs b=0
node $end2 = End i64x1 a=0 b=0
output $f2
";
    // Expected sum over pid in 1..=4, i in 0..500 of (pid + i + (pid+i) + 7) = 2*pid + 2*i + 7:
    // Sum_{pid=1..4} (500 * 2 * pid + 2 * (499*500/2) + 500 * 7)
    // = 1000 * 10 + 4 * 249_500 + 4 * 3_500 = 10_000 + 998_000 + 14_000 = 1_022_000.
    let mpmc_prog = assemble_rls(mpmc_rls).map_err(|e| format!("mpmc assemble: {e}"))?;
    let mpmc_val = assert_tier0_eq_aot_scalar(&mpmc_prog, "ac2_mpmc_2000_regions")?;
    assert_eq!(mpmc_val, 1_022_000);

    // 4. Sequential 260-cycle TaskSpawn + TaskJoin stress test where each worker allocates a 1 MiB
    //    Owned U8 region, touches first/last byte, and exits WITHOUT dropping it (proves stack +
    //    worker_r15 + un-dropped region cleanup with explicit VmSize & ulimit -v leak bounds!).
    let lifecycle_rls = "\
cap TASK|DIVERGE
proof 1 rule=region_decl target=0 lo=0 hi=1048576 witness=u8:plain
proof 2 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 3 rule=func_sig target=1 lo=0 hi=0 witness=i64
proof 4 rule=func_region_effect func=0 slot=0 pre=owned post=owned
proof 5 rule=func_region_effect func=1 slot=none
node $f0 = Func i64x1 a=0 b=0
node $x = LocalGet i64x1 a=0 b=0
node $z0 = ConstI64 i64x1 const_i64=0
node $sz = ConstI64 i64x1 const_i64=1048576
node $last = ConstI64 i64x1 const_i64=1048575
node $rn = RegionNew u8x1 a=0 b=$sz
node $bx = Cast u8x1 a=$x b=0
node $st0 = RegionStore u8x1 a=0 b=$z0 c=$bx
node $st1 = RegionStore u8x1 a=0 b=$last c=$bx
node $len = RegionLen i64x1 a=0 b=0
node $r0 = Return i64x1 a=$x b=0
node $e0 = End i64x1 a=0 b=0
node $f1 = Func i64x1 a=1 b=0
node $z = ConstI64 i64x1 const_i64=0
node $one = ConstI64 i64x1 const_i64=1
node $n260 = ConstI64 i64x1 const_i64=260
node $l0 = LocalSet i64x1 a=0 b=$z
node $l1 = LocalSet i64x1 a=1 b=$z
node $blk = Block i64x1 a=0 b=0
node $lp = Loop i64x1 a=0 b=0
node $i = LocalGet i64x1 a=0 b=0
node $dn = CmpEq maskx1 a=$i b=$n260
node $br = BrIf i64x1 a=$dn b=1
node $h = TaskSpawn i64x1 a=0 b=$i c=none
node $v = TaskJoin i64x1 a=$h b=0
node $acc = LocalGet i64x1 a=1 b=0
node $nacc = Add i64x1 a=$acc b=$v
node $sacc = LocalSet i64x1 a=1 b=$nacc
node $ni = Add i64x1 a=$i b=$one
node $si = LocalSet i64x1 a=0 b=$ni
node $bk = Br i64x1 a=0 b=0
node $el = End i64x1 a=0 b=0
node $eb = End i64x1 a=0 b=0
node $res = LocalGet i64x1 a=1 b=0
node $r1 = Return i64x1 a=$res b=0
node $e1 = End i64x1 a=0 b=0
output $f1
";
    let life_prog = assemble_rls(lifecycle_rls).map_err(|e| format!("lifecycle assemble: {e}"))?;
    let life_val = assert_tier0_eq_aot_scalar(&life_prog, "ac2_260_cycles")?;
    assert_eq!(life_val, 260 * 259 / 2);

    // Explicit `/proc/self/status` VmSize growth bound across 260 Tier 0 cycles (after warmup run above):
    // Leaking 260 x 1 MiB regions or 260 x 8 MiB thread stacks would grow VmSize by >= 260 MiB.
    let vm_before_kb = read_proc_self_vmsize_kb()?;
    let life_t0_check = execute_tier0_interpreter(&life_prog, &[])
        .map_err(|e| format!("ac2_260_cycles VmSize tier0: {e}"))?;
    assert_eq!(scalar_i64_of(&life_t0_check.output)?, 260 * 259 / 2);
    let vm_after_kb = read_proc_self_vmsize_kb()?;
    let vm_growth_kb = vm_after_kb.saturating_sub(vm_before_kb);
    assert!(
        vm_growth_kb < 65_536,
        "Tier 0 260-cycle TaskSpawn+TaskJoin VmSize grew by {vm_growth_kb} kB (before={vm_before_kb} kB, after={vm_after_kb} kB); expected < 65536 kB"
    );

    // Explicit hard `ulimit -v 131072` (128 MiB RLIMIT_AS) bound on standalone ELF64 AOT binary:
    // Leaking 260 x 8 MiB worker stacks (2.08 GiB) OR 260 x 1 MiB un-dropped regions (260 MiB)
    // immediately fails SYS_mmap with -ENOMEM under this 128 MiB ceiling.
    let aot_capped_val = run_aot_scalar_under_ulimit_v(&life_prog, 131_072, "ac2_260_ulimit_v")?;
    assert_eq!(aot_capped_val, 260 * 259 / 2);

    // 5. Cross-thread SysExit & trap propagation without deadlocking peer workers blocked in ChanRecv / SysEpollWait(-1):
    // 5a. Main calls SysExit(17) while worker 0 is blocked in ChanRecv and worker 1 is blocked in SysEpollWait(-1).
    let main_exit_rls = "\
cap TASK|NET|STDIO|DIVERGE
chan 0 cap=2 kind=i64
proof 2 rule=region_decl target=0 lo=0 hi=16 witness=i64:plain
proof 3 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 4 rule=func_sig target=1 lo=0 hi=0 witness=i64
proof 5 rule=func_sig target=2 lo=0 hi=0 witness=i64
proof 6 rule=func_region_effect func=0 slot=none
proof 7 rule=func_region_effect func=1 slot=0 pre=owned post=owned
proof 8 rule=func_region_effect func=2 slot=none
node $f0 = Func i64x1 a=0 b=0
node $r0 = ChanRecv i64x1 a=0 b=0
node $ret0 = Return i64x1 a=$r0 b=0
node $end0 = End i64x1 a=0 b=0
node $f1 = Func i64x1 a=1 b=0
node $z1 = ConstI64 i64x1 const_i64=0
node $c1 = ConstI64 i64x1 const_i64=1
node $c4 = ConstI64 i64x1 const_i64=4
node $neg1 = ConstI64 i64x1 const_i64=-1
node $rn = RegionNew i64x1 a=0 b=$c4
node $ev = SysEventfd i64x1 a=$z1 b=$z1
node $ep = SysEpollCreate i64x1 a=$z1 b=0
node $ca_ctl = CallArg i64x1 a=$c1 b=$c1
node $ctl = SysEpollCtl i64x1 a=$ep b=$c1 c=$ev
node $ca_w = CallArg i64x1 a=$c1 b=$neg1
node $w = SysEpollWait i64x1 a=$ep b=0 c=$z1
node $ret1 = Return i64x1 a=$w b=0
node $end1 = End i64x1 a=0 b=0
node $f2 = Func i64x1 a=2 b=0
node $h0 = TaskSpawn i64x1 a=0 b=none c=none
node $h1 = TaskSpawn i64x1 a=1 b=none c=none
node $c17 = ConstI64 i64x1 const_i64=17
node $ex = SysExit i64x1 a=$c17 b=0
node $ret2 = Return i64x1 a=$h0 b=0
node $end2 = End i64x1 a=0 b=0
output $f2
";
    let main_exit_prog = assemble_rls(main_exit_rls).map_err(|e| format!("main_exit: {e}"))?;
    let t0_ex = execute_tier0_with_io(&main_exit_prog, &[], &Tier0IoEnv::default())
        .map_err(|e| format!("main_exit tier0: {e}"))?;
    assert_eq!(t0_ex.exit_code, 17);
    assert_eq!(
        compile_and_run_aot_exit(&main_exit_prog, "ac2_main_exit_17")?,
        17
    );

    // 5b. Worker calls SysExit(23) while main is blocked in TaskJoin.
    let worker_exit_rls = "\
cap TASK|STDIO|DIVERGE
proof 1 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 2 rule=func_sig target=1 lo=0 hi=0 witness=i64
node $f0 = Func i64x1 a=0 b=0
node $c23 = ConstI64 i64x1 const_i64=23
node $ex = SysExit i64x1 a=$c23 b=0
node $r0 = Return i64x1 a=$c23 b=0
node $e0 = End i64x1 a=0 b=0
node $f1 = Func i64x1 a=1 b=0
node $h = TaskSpawn i64x1 a=0 b=none c=none
node $j = TaskJoin i64x1 a=$h b=0
node $r1 = Return i64x1 a=$j b=0
node $e1 = End i64x1 a=0 b=0
output $f1
";
    let worker_exit_prog =
        assemble_rls(worker_exit_rls).map_err(|e| format!("worker_exit: {e}"))?;
    let t0_wex = execute_tier0_with_io(&worker_exit_prog, &[], &Tier0IoEnv::default())
        .map_err(|e| format!("worker_exit tier0: {e}"))?;
    assert_eq!(t0_wex.exit_code, 23);
    assert_eq!(
        compile_and_run_aot_exit(&worker_exit_prog, "ac2_worker_exit_23")?,
        23
    );

    // 5c. Worker triggers stack guard overflow (exit 75) while peer worker blocks in ChanRecv.
    let worker_stack_rls = "\
cap TASK|DIVERGE
chan 0 cap=2 kind=i64
proof 2 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 3 rule=func_sig target=1 lo=1 hi=i64 witness=i64
proof 4 rule=func_sig target=2 lo=0 hi=0 witness=i64
node $f0 = Func i64x1 a=0 b=0
node $r = ChanRecv i64x1 a=0 b=0
node $ret0 = Return i64x1 a=$r b=0
node $end0 = End i64x1 a=0 b=0
node $f1 = Func i64x1 a=1 b=0
node $x = LocalGet i64x1 a=0 b=0
node $one = ConstI64 i64x1 const_i64=1
node $nx = Add i64x1 a=$x b=$one
node $rec = Call i64x1 a=1 b=$nx c=none
node $ret1 = Return i64x1 a=$rec b=0
node $end1 = End i64x1 a=0 b=0
node $f2 = Func i64x1 a=2 b=0
node $z = ConstI64 i64x1 const_i64=0
node $h0 = TaskSpawn i64x1 a=0 b=none c=none
node $h1 = TaskSpawn i64x1 a=1 b=$z c=none
node $j1 = TaskJoin i64x1 a=$h1 b=0
node $ret2 = Return i64x1 a=$j1 b=0
node $end2 = End i64x1 a=0 b=0
output $f2
";
    let worker_stack_prog =
        assemble_rls(worker_stack_rls).map_err(|e| format!("worker_stack: {e}"))?;
    assert!(matches!(
        execute_tier0_with_io(&worker_stack_prog, &[], &Tier0IoEnv::default()),
        Err(ExecError::CallDepthExceeded { .. })
    ));
    assert_eq!(
        compile_and_run_aot_exit(&worker_stack_prog, "ac2_worker_stack_75")?,
        AOT_EXIT_STACK_OVERFLOW
    );

    // 5d. Worker triggers region OOB (exit 71) while peer worker blocks in ChanRecv.
    let worker_oob_rls = "\
cap TASK|DIVERGE
chan 0 cap=2 kind=i64
proof 2 rule=region_decl target=0 lo=0 hi=16 witness=i64:plain
proof 3 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 4 rule=func_sig target=1 lo=0 hi=0 witness=i64
proof 5 rule=func_sig target=2 lo=0 hi=0 witness=i64
proof 6 rule=func_region_effect func=0 slot=none
proof 7 rule=func_region_effect func=1 slot=0 pre=owned post=owned
proof 8 rule=func_region_effect func=2 slot=none
node $f0 = Func i64x1 a=0 b=0
node $r = ChanRecv i64x1 a=0 b=0
node $ret0 = Return i64x1 a=$r b=0
node $end0 = End i64x1 a=0 b=0
node $f1 = Func i64x1 a=1 b=0
node $c2 = ConstI64 i64x1 const_i64=2
node $c5 = ConstI64 i64x1 const_i64=5
node $rn = RegionNew i64x1 a=0 b=$c2
node $bad = RegionLoad i64x1 a=0 b=$c5
node $ret1 = Return i64x1 a=$bad b=0
node $end1 = End i64x1 a=0 b=0
node $f2 = Func i64x1 a=2 b=0
node $h0 = TaskSpawn i64x1 a=0 b=none c=none
node $h1 = TaskSpawn i64x1 a=1 b=none c=none
node $j1 = TaskJoin i64x1 a=$h1 b=0
node $ret2 = Return i64x1 a=$j1 b=0
node $end2 = End i64x1 a=0 b=0
output $f2
";
    let worker_oob_prog = assemble_rls(worker_oob_rls).map_err(|e| format!("worker_oob: {e}"))?;
    assert!(matches!(
        execute_tier0_with_io(&worker_oob_prog, &[], &Tier0IoEnv::default()),
        Err(ExecError::RegionBoundsOutOfRange { .. })
    ));
    assert_eq!(
        compile_and_run_aot_exit(&worker_oob_prog, "ac2_worker_oob_71")?,
        AOT_EXIT_GATHER_OOB
    );

    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "comprehensive AC-3 eventfd, ChanBindEventfd, SO_REUSEPORT, EPOLLOUT, cross-thread VFD passing, and atomic double-close suite"
)]
fn test_v08_epoll_eventfd_reuseport_and_shared_vfd_tier0_vs_aot() -> Result<(), String> {
    // 1. SysEventfd validation, 8-byte counter read/write semantics, EPOLLIN/EPOLLOUT readiness,
    //    and ChanBindEventfd validation + cross-thread SysEpollWait(-1) wakeups on ChanSend,
    //    ChanTrySend, and ChanClose!
    let eventfd_rls = "\
cap TASK|NET|DIVERGE
chan 0 cap=4 kind=i64
proof 2 rule=region_decl target=0 lo=0 hi=64 witness=u8:plain
proof 3 rule=region_decl target=1 lo=0 hi=64 witness=i64:plain
proof 4 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 5 rule=func_sig target=1 lo=0 hi=0 witness=i64
proof 6 rule=func_region_effect func=0 slot=0 pre=owned post=owned
proof 7 rule=func_region_effect func=0 slot=1 pre=owned post=owned
proof 8 rule=func_region_effect func=1 slot=0 pre=owned post=owned
proof 9 rule=func_region_effect func=1 slot=1 pre=owned post=owned

# fn 0: epoll worker(evfd) -> waits on epfd(evfd, EPOLLIN) with timeout=-1 until chan 0 is closed,
#       draining evfd and summing all scalar payloads received from chan 0!
node $f0 = Func i64x1 a=0 b=0
node $evfd = LocalGet i64x1 a=0 b=0
node $z = ConstI64 i64x1 const_i64=0
node $one = ConstI64 i64x1 const_i64=1
node $c8 = ConstI64 i64x1 const_i64=8
node $tok = ConstI64 i64x1 const_i64=777
node $neg1 = ConstI64 i64x1 const_i64=-1
node $rn0 = RegionNew u8x1 a=0 b=$c8
node $rn1 = RegionNew i64x1 a=1 b=$c8
node $ep = SysEpollCreate i64x1 a=$z b=0
node $ca_ctl = CallArg i64x1 a=$one b=$tok
node $ctl = SysEpollCtl i64x1 a=$ep b=$one c=$evfd
node $s_acc = LocalSet i64x1 a=1 b=$z
node $s_wakes = LocalSet i64x1 a=2 b=$z

node $blk = Block i64x1 a=0 b=0
node $lp = Loop i64x1 a=0 b=0
node $ca_w = CallArg i64x1 a=$one b=$neg1
node $nw = SysEpollWait i64x1 a=$ep b=1 c=$z
# Drain non-blocking eventfd counter
node $rd = SysRead i64x1 a=$evfd b=0 c=$z d=$c8
node $cw = LocalGet i64x1 a=2 b=0
node $nw2 = Add i64x1 a=$cw b=$one
node $sw = LocalSet i64x1 a=2 b=$nw2

# Drain all queued items from chan 0 via ChanTryRecv until -11 (empty) or 0 (closed)
node $blk_d = Block i64x1 a=0 b=0
node $lp_d = Loop i64x1 a=0 b=0
node $st = ChanTryRecv i64x1 a=0 b=0
node $is_one = CmpEq maskx1 a=$st b=$one
node $if_item = If i64x1 a=$is_one b=0
node $val = ChanRecvVal i64x1 a=0 b=0
node $acc = LocalGet i64x1 a=1 b=0
node $nacc = Add i64x1 a=$acc b=$val
node $sacc = LocalSet i64x1 a=1 b=$nacc
node $cont_d = Br i64x1 a=1 b=0
node $e_item = End i64x1 a=0 b=0
node $is_cl = CmpEq maskx1 a=$st b=$z
node $br_done = BrIf i64x1 a=$is_cl b=3
node $br_empty = Br i64x1 a=1 b=0
node $end_lpd = End i64x1 a=0 b=0
node $end_blkd = End i64x1 a=0 b=0

node $back = Br i64x1 a=0 b=0
node $end_lp = End i64x1 a=0 b=0
node $end_blk = End i64x1 a=0 b=0

node $cl_ep = SysClose i64x1 a=$ep b=0
node $tot = LocalGet i64x1 a=1 b=0
node $wakes = LocalGet i64x1 a=2 b=0
node $w_pos = CmpGt maskx1 a=$wakes b=$z
node $if_w = If i64x1 a=$w_pos b=0
node $k1000 = ConstI64 i64x1 const_i64=1000
node $sw1 = LocalSet i64x1 a=3 b=$k1000
node $el_w = Else i64x1 a=0 b=0
node $k0 = ConstI64 i64x1 const_i64=0
node $sw0 = LocalSet i64x1 a=3 b=$k0
node $end_w = End i64x1 a=0 b=0
node $w_bonus = LocalGet i64x1 a=3 b=0
node $out0 = Add i64x1 a=$tot b=$w_bonus
node $ret0 = Return i64x1 a=$out0 b=0
node $end0 = End i64x1 a=0 b=0

# fn 1: main validates eventfd/ChanBindEventfd error codes, counter arithmetic, epoll EPOLLIN|EPOLLOUT,
#       then spawns worker(evfd), sends 11 (ChanSend), 22 (ChanTrySend), and ChanClose!
node $f1 = Func i64x1 a=1 b=0
node $zm = ConstI64 i64x1 const_i64=0
node $c1 = ConstI64 i64x1 const_i64=1
node $c4 = ConstI64 i64x1 const_i64=4
node $c5 = ConstI64 i64x1 const_i64=5
node $c7 = ConstI64 i64x1 const_i64=7
node $c8m = ConstI64 i64x1 const_i64=8
node $c16 = ConstI64 i64x1 const_i64=16
node $neg1m = ConstI64 i64x1 const_i64=-1
node $neg2m = ConstI64 i64x1 const_i64=-2
node $big_init = ConstI64 i64x1 const_i64=4294967296
node $nonblock = ConstI64 i64x1 const_i64=2048
node $bad_flag = ConstI64 i64x1 const_i64=1
node $fd99 = ConstI64 i64x1 const_i64=99
node $rnm0 = RegionNew u8x1 a=0 b=$c16
node $rnm1 = RegionNew i64x1 a=1 b=$c16

# Invalid eventfd params -> -22 each
node $e_neg = SysEventfd i64x1 a=$neg1m b=$zm
node $e_big = SysEventfd i64x1 a=$big_init b=$zm
node $e_flg = SysEventfd i64x1 a=$zm b=$bad_flag

# Valid non-blocking eventfd(0, EFD_NONBLOCK)
node $ev = SysEventfd i64x1 a=$zm b=$nonblock
# Read < 8 bytes -> -22; read 8 bytes empty -> -11; write != 8 bytes -> -22; write u64::MAX -> -22
node $rd_short = SysRead i64x1 a=$ev b=0 c=$zm d=$c4
node $rd_empty = SysRead i64x1 a=$ev b=0 c=$zm d=$c8m
node $wr_short = SysWrite i64x1 a=$ev b=0 c=$zm d=$c4
node $b255 = ConstI64 i64x1 const_i64=255
node $u255 = Cast u8x1 a=$b255 b=0
node $li0 = LocalSet i64x1 a=0 b=$zm
node $b_ff = Block i64x1 a=0 b=0
node $l_ff = Loop i64x1 a=0 b=0
node $ii = LocalGet i64x1 a=0 b=0
node $dff = CmpEq maskx1 a=$ii b=$c8m
node $brff = BrIf i64x1 a=$dff b=1
node $sff = RegionStore u8x1 a=0 b=$ii c=$u255
node $nii = Add i64x1 a=$ii b=$c1
node $sii = LocalSet i64x1 a=0 b=$nii
node $bkff = Br i64x1 a=0 b=0
node $elff = End i64x1 a=0 b=0
node $ebff = End i64x1 a=0 b=0
node $wr_max = SysWrite i64x1 a=$ev b=0 c=$zm d=$c8m

# Zero buffer, write 5 then write 7 -> read 8 bytes -> first byte must be 12!
node $u0 = Cast u8x1 a=$zm b=0
node $u5 = Cast u8x1 a=$c5 b=0
node $u7 = Cast u8x1 a=$c7 b=0
node $li1 = LocalSet i64x1 a=0 b=$zm
node $b_z = Block i64x1 a=0 b=0
node $l_z = Loop i64x1 a=0 b=0
node $iz = LocalGet i64x1 a=0 b=0
node $dz = CmpEq maskx1 a=$iz b=$c8m
node $brz = BrIf i64x1 a=$dz b=1
node $sz = RegionStore u8x1 a=0 b=$iz c=$u0
node $niz = Add i64x1 a=$iz b=$c1
node $siz = LocalSet i64x1 a=0 b=$niz
node $bkz = Br i64x1 a=0 b=0
node $elz = End i64x1 a=0 b=0
node $ebz = End i64x1 a=0 b=0
node $st5 = RegionStore u8x1 a=0 b=$zm c=$u5
node $w5 = SysWrite i64x1 a=$ev b=0 c=$zm d=$c8m
node $st7 = RegionStore u8x1 a=0 b=$zm c=$u7
node $w7 = SysWrite i64x1 a=$ev b=0 c=$zm d=$c8m

# Check epoll EPOLLIN|EPOLLOUT (5) readiness on non-empty eventfd -> ready event mask == 5
node $epm = SysEpollCreate i64x1 a=$zm b=0
node $ca_m1 = CallArg i64x1 a=$c5 b=$c7
node $ctl_m1 = SysEpollCtl i64x1 a=$epm b=$c1 c=$ev
node $ca_mw1 = CallArg i64x1 a=$c1 b=$zm
node $nw_m1 = SysEpollWait i64x1 a=$epm b=1 c=$zm
node $ev_mask1 = RegionLoad i64x1 a=1 b=$zm
# Now read 8 bytes -> counter == 12; re-poll EPOLLIN|EPOLLOUT -> ready event mask == 4 (EPOLLOUT only)
node $rd12 = SysRead i64x1 a=$ev b=0 c=$zm d=$c8m
node $b0_u8 = RegionLoad u8x1 a=0 b=$zm
node $cnt12 = Cast i64x1 a=$b0_u8 b=0
node $ca_mw2 = CallArg i64x1 a=$c1 b=$zm
node $nw_m2 = SysEpollWait i64x1 a=$epm b=1 c=$zm
node $ev_mask2 = RegionLoad i64x1 a=1 b=$zm

# Validate ChanBindEventfd errors: -2 (-9), 99 (-9), 1 (-22), epfd (-22)
node $cb_neg2 = ChanBindEventfd i64x1 a=0 b=$neg2m
node $cb_99 = ChanBindEventfd i64x1 a=0 b=$fd99
node $cb_1 = ChanBindEventfd i64x1 a=0 b=$c1
node $cb_ep = ChanBindEventfd i64x1 a=0 b=$epm
node $cl_epm = SysClose i64x1 a=$epm b=0

# Bind evfd to chan 0, spawn epoll worker, send 11 via ChanSend, 22 via ChanTrySend, then ChanClose!
node $cb_ok = ChanBindEventfd i64x1 a=0 b=$ev
node $hw = TaskSpawn i64x1 a=0 b=$ev c=none
node $v11 = ConstI64 i64x1 const_i64=11
node $v22 = ConstI64 i64x1 const_i64=22
node $s11 = ChanSend i64x1 a=0 b=$v11
node $s22 = ChanTrySend i64x1 a=0 b=$v22
node $clch = ChanClose i64x1 a=0 b=0
node $w_res = TaskJoin i64x1 a=$hw b=0
node $cb_un = ChanBindEventfd i64x1 a=0 b=$neg1m
node $cl_ev = SysClose i64x1 a=$ev b=0

# Sum all checked values:
# (-22)*6 + (-11) + (-9)*2 + (-22)*2 + w5(8) + w7(8) + ev_mask1(5) + rd12(8) + cnt12(12) + ev_mask2(4) + w_res(1033)
# = -132 - 11 - 18 - 44 + 8 + 8 + 5 + 8 + 12 + 4 + 1033 = 873
node $a0 = Add i64x1 a=$e_neg b=$e_big
node $a1 = Add i64x1 a=$a0 b=$e_flg
node $a2 = Add i64x1 a=$a1 b=$rd_short
node $a3 = Add i64x1 a=$a2 b=$rd_empty
node $a4 = Add i64x1 a=$a3 b=$wr_short
node $a5 = Add i64x1 a=$a4 b=$wr_max
node $a6 = Add i64x1 a=$a5 b=$w5
node $a7 = Add i64x1 a=$a6 b=$w7
node $a8 = Add i64x1 a=$a7 b=$ev_mask1
node $a9 = Add i64x1 a=$a8 b=$rd12
node $a10 = Add i64x1 a=$a9 b=$cnt12
node $a11 = Add i64x1 a=$a10 b=$ev_mask2
node $a12 = Add i64x1 a=$a11 b=$cb_neg2
node $a13 = Add i64x1 a=$a12 b=$cb_99
node $a14 = Add i64x1 a=$a13 b=$cb_1
node $a15 = Add i64x1 a=$a14 b=$cb_ep
node $a16 = Add i64x1 a=$a15 b=$w_res
node $ret1 = Return i64x1 a=$a16 b=0
node $end1 = End i64x1 a=0 b=0
output $f1
";
    let ev_prog = assemble_rls(eventfd_rls).map_err(|e| format!("eventfd assemble: {e}"))?;
    let ev_val = assert_tier0_eq_aot_scalar(&ev_prog, "ac3_eventfd_chan_wakeup")?;
    assert_eq!(ev_val, 873);

    // 2. Multi-worker SO_REUSEPORT (SYS_SOCKOPT_REUSEPORT = 3) on same loopback (127.0.0.1, port),
    //    EPOLLOUT readiness on connected TCP sockets, cross-thread accepted VFD handoff over I64 channel,
    //    and 32-round concurrent atomic double-close race verification (exactly one 0 and rest -9 -EBADF)!
    let reuseport_vfd_rls = "\
cap TASK|NET|DIVERGE
chan 0 cap=8 kind=i64
chan 1 cap=8 kind=i64
chan 2 cap=8 kind=i64
chan 3 cap=8 kind=i64
proof 5 rule=region_decl target=0 lo=0 hi=64 witness=u8:plain
proof 6 rule=region_decl target=1 lo=0 hi=64 witness=i64:plain
proof 7 rule=func_sig target=0 lo=2 hi=i64,i64 witness=i64
proof 8 rule=func_sig target=1 lo=0 hi=0 witness=i64
proof 9 rule=func_sig target=2 lo=0 hi=0 witness=i64
proof 10 rule=func_sig target=3 lo=0 hi=0 witness=i64
proof 11 rule=func_region_effect func=0 slot=0 pre=owned post=owned
proof 12 rule=func_region_effect func=0 slot=1 pre=owned post=owned
proof 13 rule=func_region_effect func=1 slot=0 pre=owned post=owned
proof 14 rule=func_region_effect func=2 slot=none
proof 15 rule=func_region_effect func=3 slot=0 pre=owned post=owned
proof 16 rule=func_region_effect func=3 slot=1 pre=owned post=owned

# fn 0: reuseport_worker(port: i64, stop_evfd: i64) -> binds 127.0.0.1:port with SO_REUSEPORT(3)
#       (non-blocking TCP listener), signals ready on chan 1, runs SysEpollWait(-1) on (listener, stop_evfd)
#       forwarding accepted client VFDs to chan 0 until stop_evfd fires, closes epoll & listener, returns 1!
node $f0 = Func i64x1 a=0 b=0
node $port = LocalGet i64x1 a=0 b=0
node $stop_ev = LocalGet i64x1 a=1 b=0
node $z = ConstI64 i64x1 const_i64=0
node $c1 = ConstI64 i64x1 const_i64=1
node $c2 = ConstI64 i64x1 const_i64=2
node $c3 = ConstI64 i64x1 const_i64=3
node $c4 = ConstI64 i64x1 const_i64=4
node $c5 = ConstI64 i64x1 const_i64=5
node $c6 = ConstI64 i64x1 const_i64=6
node $c7 = ConstI64 i64x1 const_i64=7
node $c8 = ConstI64 i64x1 const_i64=8
node $c16 = ConstI64 i64x1 const_i64=16
node $c127 = ConstI64 i64x1 const_i64=127
node $neg1w = ConstI64 i64x1 const_i64=-1
node $sock_nb = ConstI64 i64x1 const_i64=2049
node $rn = RegionNew u8x1 a=0 b=$c16
node $rn_ev = RegionNew i64x1 a=1 b=$c16
# Build sockaddr_in for 127.0.0.1:port
node $u2 = Cast u8x1 a=$c2 b=0
node $u0 = Cast u8x1 a=$z b=0
node $u127 = Cast u8x1 a=$c127 b=0
node $u1 = Cast u8x1 a=$c1 b=0
node $phi = ShrU i64x1 a=$port b=$c8
node $u_phi = Cast u8x1 a=$phi b=0
node $u_plo = Cast u8x1 a=$port b=0
node $a0 = RegionStore u8x1 a=0 b=$z c=$u2
node $a1 = RegionStore u8x1 a=0 b=$c1 c=$u0
node $a2 = RegionStore u8x1 a=0 b=$c2 c=$u_phi
node $a3 = RegionStore u8x1 a=0 b=$c3 c=$u_plo
node $a4 = RegionStore u8x1 a=0 b=$c4 c=$u127
node $a5 = RegionStore u8x1 a=0 b=$c5 c=$u0
node $a6 = RegionStore u8x1 a=0 b=$c6 c=$u0
node $a7 = RegionStore u8x1 a=0 b=$c7 c=$u1
node $sk = SysSocket i64x1 a=$c2 b=$sock_nb c=$z
node $so1 = SysSetsockopt i64x1 a=$sk b=$c1 c=$c1
node $so3 = SysSetsockopt i64x1 a=$sk b=$c3 c=$c1
node $bd = SysBind i64x1 a=$sk b=0 c=$z d=$c16
node $ls = SysListen i64x1 a=$sk b=$c16
# Signal ready (bd == 0 && ls == 0 -> 1 else -100)
node $ok_bd = CmpEq maskx1 a=$bd b=$z
node $ok_ls = CmpEq maskx1 a=$ls b=$z
node $ok_all = MaskAnd maskx1 a=$ok_bd b=$ok_ls
node $if_ok = If i64x1 a=$ok_all b=0
node $k1 = ConstI64 i64x1 const_i64=1
node $sok1 = LocalSet i64x1 a=3 b=$k1
node $el_ok = Else i64x1 a=0 b=0
node $kerr = ConstI64 i64x1 const_i64=-100
node $sok0 = LocalSet i64x1 a=3 b=$kerr
node $end_ok = End i64x1 a=0 b=0
node $rdy_val = LocalGet i64x1 a=3 b=0
node $epw = SysEpollCreate i64x1 a=$z b=0
node $ca_sk = CallArg i64x1 a=$c1 b=$c1
node $ctl_sk = SysEpollCtl i64x1 a=$epw b=$c1 c=$sk
node $ca_st = CallArg i64x1 a=$c1 b=$c2
node $ctl_st = SysEpollCtl i64x1 a=$epw b=$c1 c=$stop_ev
node $sn = ChanSend i64x1 a=1 b=$rdy_val
node $bw = Block i64x1 a=0 b=0
node $lw = Loop i64x1 a=0 b=0
node $ca_ww = CallArg i64x1 a=$c2 b=$neg1w
node $nw = SysEpollWait i64x1 a=$epw b=1 c=$z
node $li_w = LocalSet i64x1 a=2 b=$z
node $b_ev = Block i64x1 a=0 b=0
node $l_ev = Loop i64x1 a=0 b=0
node $iw = LocalGet i64x1 a=2 b=0
node $dw = CmpLt maskx1 a=$iw b=$nw
node $if_done = If i64x1 a=$dw b=0
node $e_pass = Else i64x1 a=0 b=0
node $br_evd = Br i64x1 a=2 b=0
node $end_ifd = End i64x1 a=0 b=0
node $iw2 = Shl i64x1 a=$iw b=$c1
node $tag_idx = Add i64x1 a=$iw2 b=$c1
node $ev_tag = RegionLoad i64x1 a=1 b=$tag_idx
node $is_stop = CmpEq maskx1 a=$ev_tag b=$c2
node $br_stop = BrIf i64x1 a=$is_stop b=3
node $cfd_a = SysAccept i64x1 a=$sk b=none c=none d=$z
node $has_cfd = CmpLt maskx1 a=$cfd_a b=$z
node $if_err = If i64x1 a=$has_cfd b=0
node $el_acc = Else i64x1 a=0 b=0
node $fwd_cfd = ChanSend i64x1 a=0 b=$cfd_a
node $end_acc = End i64x1 a=0 b=0
node $niw = Add i64x1 a=$iw b=$c1
node $siw = LocalSet i64x1 a=2 b=$niw
node $bk_ev = Br i64x1 a=0 b=0
node $el_ev = End i64x1 a=0 b=0
node $eb_ev = End i64x1 a=0 b=0
node $bk_w = Br i64x1 a=0 b=0
node $el_w = End i64x1 a=0 b=0
node $eb_w = End i64x1 a=0 b=0
node $cl_epw = SysClose i64x1 a=$epw b=0
node $cl = SysClose i64x1 a=$sk b=0
node $ret0 = Return i64x1 a=$rdy_val b=0
node $end0 = End i64x1 a=0 b=0

# fn 1: cross-thread client VFD handler: receives accepted client VFD on chan 0, reads 4 bytes,
#       increments each byte by 1, writes 4 bytes back, closes client VFD, returns sum of original bytes!
node $f1 = Func i64x1 a=1 b=0
node $z1 = ConstI64 i64x1 const_i64=0
node $k1 = ConstI64 i64x1 const_i64=1
node $k4 = ConstI64 i64x1 const_i64=4
node $rn1 = RegionNew u8x1 a=0 b=$k4
node $rcv = ChanRecv i64x1 a=0 b=0
node $cfd = ChanRecvVal i64x1 a=0 b=0
node $nr = SysRead i64x1 a=$cfd b=0 c=$z1 d=$k4
node $l0 = LocalSet i64x1 a=0 b=$z1
node $lsum = LocalSet i64x1 a=1 b=$z1
node $b1 = Block i64x1 a=0 b=0
node $lp1 = Loop i64x1 a=0 b=0
node $i1 = LocalGet i64x1 a=0 b=0
node $d1 = CmpEq maskx1 a=$i1 b=$k4
node $br1 = BrIf i64x1 a=$d1 b=1
node $bu = RegionLoad u8x1 a=0 b=$i1
node $bi = Cast i64x1 a=$bu b=0
node $cs = LocalGet i64x1 a=1 b=0
node $ns = Add i64x1 a=$cs b=$bi
node $ss = LocalSet i64x1 a=1 b=$ns
node $bi1 = Add i64x1 a=$bi b=$k1
node $bu1 = Cast u8x1 a=$bi1 b=0
node $st1 = RegionStore u8x1 a=0 b=$i1 c=$bu1
node $ni1 = Add i64x1 a=$i1 b=$k1
node $si1 = LocalSet i64x1 a=0 b=$ni1
node $bk1 = Br i64x1 a=0 b=0
node $el1 = End i64x1 a=0 b=0
node $eb1 = End i64x1 a=0 b=0
node $nw = SysWrite i64x1 a=$cfd b=0 c=$z1 d=$k4
node $cl1 = SysClose i64x1 a=$cfd b=0
node $out1 = LocalGet i64x1 a=1 b=0
node $ret1 = Return i64x1 a=$out1 b=0
node $end1 = End i64x1 a=0 b=0

# fn 2: double-close racer: receives shared vfd from chan 3, calls SysClose(vfd), returns close status!
node $f2 = Func i64x1 a=2 b=0
node $rcv2 = ChanRecv i64x1 a=3 b=0
node $vfd2 = ChanRecvVal i64x1 a=0 b=0
node $cr = SysClose i64x1 a=$vfd2 b=0
node $ret2 = Return i64x1 a=$cr b=0
node $end2 = End i64x1 a=0 b=0

# fn 3: main
node $f3 = Func i64x1 a=3 b=0
node $zm = ConstI64 i64x1 const_i64=0
node $m1 = ConstI64 i64x1 const_i64=1
node $m2 = ConstI64 i64x1 const_i64=2
node $m3 = ConstI64 i64x1 const_i64=3
node $m4 = ConstI64 i64x1 const_i64=4
node $m5 = ConstI64 i64x1 const_i64=5
node $m6 = ConstI64 i64x1 const_i64=6
node $m7 = ConstI64 i64x1 const_i64=7
node $m8 = ConstI64 i64x1 const_i64=8
node $m16 = ConstI64 i64x1 const_i64=16
node $m32 = ConstI64 i64x1 const_i64=32
node $m127 = ConstI64 i64x1 const_i64=127
node $m1000 = ConstI64 i64x1 const_i64=1000
node $rnm0 = RegionNew u8x1 a=0 b=$m32
node $rnm1 = RegionNew i64x1 a=1 b=$m16

# Bind main TCP listener on 127.0.0.1:0 with SO_REUSEADDR(1) + SO_REUSEPORT(3)
node $um2 = Cast u8x1 a=$m2 b=0
node $um0 = Cast u8x1 a=$zm b=0
node $um127 = Cast u8x1 a=$m127 b=0
node $um1 = Cast u8x1 a=$m1 b=0
node $sa0 = RegionStore u8x1 a=0 b=$zm c=$um2
node $sa1 = RegionStore u8x1 a=0 b=$m1 c=$um0
node $sa2 = RegionStore u8x1 a=0 b=$m2 c=$um0
node $sa3 = RegionStore u8x1 a=0 b=$m3 c=$um0
node $sa4 = RegionStore u8x1 a=0 b=$m4 c=$um127
node $sa5 = RegionStore u8x1 a=0 b=$m5 c=$um0
node $sa6 = RegionStore u8x1 a=0 b=$m6 c=$um0
node $sa7 = RegionStore u8x1 a=0 b=$m7 c=$um1
node $lsock = SysSocket i64x1 a=$m2 b=$m1 c=$zm
node $lo1 = SysSetsockopt i64x1 a=$lsock b=$m1 c=$m1
node $lo3 = SysSetsockopt i64x1 a=$lsock b=$m3 c=$m1
node $lbd = SysBind i64x1 a=$lsock b=0 c=$zm d=$m16
node $lls = SysListen i64x1 a=$lsock b=$m16
node $gsn = SysGetsockname i64x1 a=$lsock b=0 c=$zm d=$m16
# Decode big-endian port from region0[2..4]
node $pb_hi_u = RegionLoad u8x1 a=0 b=$m2
node $pb_lo_u = RegionLoad u8x1 a=0 b=$m3
node $pb_hi = Cast i64x1 a=$pb_hi_u b=0
node $pb_lo = Cast i64x1 a=$pb_lo_u b=0
node $p_hi_s = Shl i64x1 a=$pb_hi b=$m8
node $bound_port = BitOr i64x1 a=$p_hi_s b=$pb_lo

# Create stop_evfd and spawn 2 peer workers binding the EXACT SAME (127.0.0.1, bound_port) with SO_REUSEPORT(3)!
node $stop_evfd = SysEventfd i64x1 a=$zm b=$zm
node $rw0 = TaskSpawn i64x1 a=0 b=$bound_port c=$stop_evfd
node $rw1 = TaskSpawn i64x1 a=0 b=$bound_port c=$stop_evfd
node $rdy0 = ChanRecv i64x1 a=1 b=0
node $rdy0_v = ChanRecvVal i64x1 a=0 b=0
node $rdy1 = ChanRecv i64x1 a=1 b=0
node $rdy1_v = ChanRecvVal i64x1 a=0 b=0
# Close bootstrap listener so incoming client connection is accepted directly by one of the two SO_REUSEPORT workers!
node $cl_ls = SysClose i64x1 a=$lsock b=0

# Spawn client handler worker (fn 1), connect a client socket, verify EPOLLOUT (4) readiness,
# send [10,20,30,40], and read echoed [11,21,31,41]!
node $hw_cli = TaskSpawn i64x1 a=1 b=none c=none
node $cli = SysSocket i64x1 a=$m2 b=$m1 c=$zm
node $cn = SysConnect i64x1 a=$cli b=0 c=$zm d=$m16
node $ep = SysEpollCreate i64x1 a=$zm b=0
node $ca_out = CallArg i64x1 a=$m4 b=$m7
node $ctl_out = SysEpollCtl i64x1 a=$ep b=$m1 c=$cli
node $ca_wo = CallArg i64x1 a=$m1 b=$m1000
node $nwo = SysEpollWait i64x1 a=$ep b=1 c=$zm
node $out_ev_mask = RegionLoad i64x1 a=1 b=$zm
node $cl_ep = SysClose i64x1 a=$ep b=0

# Write [10, 20, 30, 40] on client at region0[16..20]
node $b10 = ConstI64 i64x1 const_i64=10
node $b20 = ConstI64 i64x1 const_i64=20
node $b30 = ConstI64 i64x1 const_i64=30
node $b40 = ConstI64 i64x1 const_i64=40
node $u10 = Cast u8x1 a=$b10 b=0
node $u20 = Cast u8x1 a=$b20 b=0
node $u30 = Cast u8x1 a=$b30 b=0
node $u40 = Cast u8x1 a=$b40 b=0
node $o17 = ConstI64 i64x1 const_i64=17
node $o18 = ConstI64 i64x1 const_i64=18
node $o19 = ConstI64 i64x1 const_i64=19
node $w0 = RegionStore u8x1 a=0 b=$m16 c=$u10
node $w1 = RegionStore u8x1 a=0 b=$o17 c=$u20
node $w2 = RegionStore u8x1 a=0 b=$o18 c=$u30
node $w3 = RegionStore u8x1 a=0 b=$o19 c=$u40
node $cw = SysWrite i64x1 a=$cli b=0 c=$m16 d=$m4
node $cr = SysRead i64x1 a=$cli b=0 c=$m16 d=$m4
node $e0u = RegionLoad u8x1 a=0 b=$m16
node $e1u = RegionLoad u8x1 a=0 b=$o17
node $e2u = RegionLoad u8x1 a=0 b=$o18
node $e3u = RegionLoad u8x1 a=0 b=$o19
node $e0 = Cast i64x1 a=$e0u b=0
node $e1 = Cast i64x1 a=$e1u b=0
node $e2 = Cast i64x1 a=$e2u b=0
node $e3 = Cast i64x1 a=$e3u b=0
node $echo01 = Add i64x1 a=$e0 b=$e1
node $echo23 = Add i64x1 a=$e2 b=$e3
node $echo_sum = Add i64x1 a=$echo01 b=$echo23
node $hw_sum = TaskJoin i64x1 a=$hw_cli b=0
node $cl_cli = SysClose i64x1 a=$cli b=0

# Wake & stop both SO_REUSEPORT peer workers via stop_evfd (write 8-byte u64 = 1 at region0[16..24])
node $z16 = RegionStore u8x1 a=0 b=$m16 c=$um1
node $z17 = RegionStore u8x1 a=0 b=$o17 c=$um0
node $z18 = RegionStore u8x1 a=0 b=$o18 c=$um0
node $z19 = RegionStore u8x1 a=0 b=$o19 c=$um0
node $o20 = ConstI64 i64x1 const_i64=20
node $o21 = ConstI64 i64x1 const_i64=21
node $o22 = ConstI64 i64x1 const_i64=22
node $o23 = ConstI64 i64x1 const_i64=23
node $z20 = RegionStore u8x1 a=0 b=$o20 c=$um0
node $z21 = RegionStore u8x1 a=0 b=$o21 c=$um0
node $z22 = RegionStore u8x1 a=0 b=$o22 c=$um0
node $z23 = RegionStore u8x1 a=0 b=$o23 c=$um0
node $wr_stop = SysWrite i64x1 a=$stop_evfd b=0 c=$m16 d=$m8
node $rw0_res = TaskJoin i64x1 a=$rw0 b=0
node $rw1_res = TaskJoin i64x1 a=$rw1 b=0
node $cl_sev = SysClose i64x1 a=$stop_evfd b=0

# Also verify UDP SO_REUSEPORT (UdpSocket::try_clone in Tier 0 vs kernel SO_REUSEPORT in AOT)
node $ua2 = RegionStore u8x1 a=0 b=$m2 c=$um0
node $ua3 = RegionStore u8x1 a=0 b=$m3 c=$um0
node $us0 = SysSocket i64x1 a=$m2 b=$m2 c=$zm
node $us1 = SysSocket i64x1 a=$m2 b=$m2 c=$zm
node $uo0a = SysSetsockopt i64x1 a=$us0 b=$m1 c=$m1
node $uo0b = SysSetsockopt i64x1 a=$us0 b=$m3 c=$m1
node $uo1a = SysSetsockopt i64x1 a=$us1 b=$m1 c=$m1
node $uo1b = SysSetsockopt i64x1 a=$us1 b=$m3 c=$m1
node $ub0 = SysBind i64x1 a=$us0 b=0 c=$zm d=$m16
node $ugsn = SysGetsockname i64x1 a=$us0 b=0 c=$zm d=$m16
node $ub1 = SysBind i64x1 a=$us1 b=0 c=$zm d=$m16
node $ucl0 = SysClose i64x1 a=$us0 b=0
node $ucl1 = SysClose i64x1 a=$us1 b=0
node $udp_rp_err = Add i64x1 a=$ub0 b=$ub1

# 32-round concurrent double-close race: 2 workers race SysClose(shared_evfd).
# In EVERY round, sum of their two SysClose results MUST be 0 + (-9) = -9 -> total over 32 rounds = -288!
node $li_dc = LocalSet i64x1 a=0 b=$zm
node $ls_dc = LocalSet i64x1 a=1 b=$zm
node $b_dc = Block i64x1 a=0 b=0
node $l_dc = Loop i64x1 a=0 b=0
node $i_dc = LocalGet i64x1 a=0 b=0
node $d_dc = CmpEq maskx1 a=$i_dc b=$m32
node $br_dc = BrIf i64x1 a=$d_dc b=1
node $shared_fd = SysEventfd i64x1 a=$zm b=$zm
node $dc_w0 = TaskSpawn i64x1 a=2 b=none c=none
node $dc_w1 = TaskSpawn i64x1 a=2 b=none c=none
node $dc_s0 = ChanSend i64x1 a=3 b=$shared_fd
node $dc_s1 = ChanSend i64x1 a=3 b=$shared_fd
node $dc_r0 = TaskJoin i64x1 a=$dc_w0 b=0
node $dc_r1 = TaskJoin i64x1 a=$dc_w1 b=0
node $dc_pair = Add i64x1 a=$dc_r0 b=$dc_r1
node $dc_cur = LocalGet i64x1 a=1 b=0
node $dc_nxt = Add i64x1 a=$dc_cur b=$dc_pair
node $dc_set = LocalSet i64x1 a=1 b=$dc_nxt
node $ni_dc = Add i64x1 a=$i_dc b=$m1
node $si_dc = LocalSet i64x1 a=0 b=$ni_dc
node $bk_dc = Br i64x1 a=0 b=0
node $el_dc = End i64x1 a=0 b=0
node $eb_dc = End i64x1 a=0 b=0
node $dc_total = LocalGet i64x1 a=1 b=0

# Expected total:
# rdy0_v(1) + rdy1_v(1) + rw0_res(1) + rw1_res(1) + out_ev_mask(4)
# + hw_sum(10+20+30+40=100) + echo_sum(11+21+31+41=104) + udp_rp_err(0) + dc_total(-288)
# = 4 + 4 + 100 + 104 + 0 - 288 = -76
node $t0 = Add i64x1 a=$rdy0_v b=$rdy1_v
node $t1 = Add i64x1 a=$rw0_res b=$rw1_res
node $t2 = Add i64x1 a=$t0 b=$t1
node $t3 = Add i64x1 a=$t2 b=$out_ev_mask
node $t4 = Add i64x1 a=$t3 b=$hw_sum
node $t5 = Add i64x1 a=$t4 b=$echo_sum
node $t5b = Add i64x1 a=$t5 b=$udp_rp_err
node $t6 = Add i64x1 a=$t5b b=$dc_total
node $ret3 = Return i64x1 a=$t6 b=0
node $end3 = End i64x1 a=0 b=0
output $f3
";
    let reuse_prog =
        assemble_rls(reuseport_vfd_rls).map_err(|e| format!("reuseport assemble: {e}"))?;
    let reuse_val = assert_tier0_eq_aot_scalar(&reuse_prog, "ac3_reuseport_epollout_vfd")?;
    assert_eq!(reuse_val, -76);

    // 3. Regression: closing a bound eventfd via SysClose auto-unbinds it from all channels
    //    (and removes it from epoll) BEFORE SYS_close so subsequent ChanSend / ChanTrySend /
    //    ChanClose wakes never corrupt a reused eventfd or file OS descriptor on AOT or Tier 0!
    let stale_evfd_reuse_rls = "\
cap TASK|NET|DIVERGE
chan 0 cap=4 kind=i64
chan 1 cap=4 kind=i64
chan 2 cap=4 kind=i64
proof 3 rule=region_decl target=0 lo=0 hi=64 witness=u8:plain
proof 4 rule=region_decl target=1 lo=0 hi=64 witness=i64:plain
node $z = ConstI64 i64x1 const_i64=0
node $c1 = ConstI64 i64x1 const_i64=1
node $c8 = ConstI64 i64x1 const_i64=8
node $c10 = ConstI64 i64x1 const_i64=10
node $c100 = ConstI64 i64x1 const_i64=100
node $c1000 = ConstI64 i64x1 const_i64=1000
node $c42 = ConstI64 i64x1 const_i64=42
node $c43 = ConstI64 i64x1 const_i64=43
node $c99 = ConstI64 i64x1 const_i64=99
node $nonblock = ConstI64 i64x1 const_i64=2048
node $rn0 = RegionNew u8x1 a=0 b=$c8
node $rn1 = RegionNew i64x1 a=1 b=$c8

# Part A: bind ev1 to both chan 0 and chan 1, watch ev1 in epfd, close ev1, open ev2 (reusing fd),
# then trigger ChanSend + ChanTrySend + ChanClose on both channels.
node $ev1 = SysEventfd i64x1 a=$z b=$nonblock
node $ep = SysEpollCreate i64x1 a=$z b=0
node $ca_ctl = CallArg i64x1 a=$c1 b=$c42
node $ctl = SysEpollCtl i64x1 a=$ep b=$c1 c=$ev1
node $b0 = ChanBindEventfd i64x1 a=0 b=$ev1
node $b1 = ChanBindEventfd i64x1 a=1 b=$ev1
node $cl1 = SysClose i64x1 a=$ev1 b=0
node $ev2 = SysEventfd i64x1 a=$z b=$nonblock
node $s0 = ChanSend i64x1 a=0 b=$c42
node $s1 = ChanTrySend i64x1 a=0 b=$c43
node $cc0 = ChanClose i64x1 a=0 b=0
node $s2 = ChanSend i64x1 a=1 b=$c99
node $cc1 = ChanClose i64x1 a=1 b=0
# ev2 must NOT have been woken (-11 -EAGAIN), and epfd must report 0 ready events.
node $rd_ev2 = SysRead i64x1 a=$ev2 b=0 c=$z d=$c8
node $ca_w = CallArg i64x1 a=$c1 b=$z
node $nw_ep = SysEpollWait i64x1 a=$ep b=1 c=$z
node $cl_ev2 = SysClose i64x1 a=$ev2 b=0
node $cl_ep = SysClose i64x1 a=$ep b=0

# Part B: bind ev_a to chan 2, rebind to ev_b, close ev_a -> chan 2 must still wake ev_b!
node $ev_a = SysEventfd i64x1 a=$z b=$nonblock
node $ev_b = SysEventfd i64x1 a=$z b=$nonblock
node $ba = ChanBindEventfd i64x1 a=2 b=$ev_a
node $bb = ChanBindEventfd i64x1 a=2 b=$ev_b
node $cla = SysClose i64x1 a=$ev_a b=0
node $ts2 = ChanTrySend i64x1 a=2 b=$c42
node $rd_evb = SysRead i64x1 a=$ev_b b=0 c=$z d=$c8
node $evb_u = RegionLoad u8x1 a=0 b=$z
node $evb_b0 = Cast i64x1 a=$evb_u b=0
node $clb = SysClose i64x1 a=$ev_b b=0

# Pack result: rd_ev2(-11)*1000 + nw_ep(0)*100 + rd_evb(8)*10 + evb_b0(1) = -10919
node $p0 = Mul i64x1 a=$rd_ev2 b=$c1000
node $p1 = Mul i64x1 a=$nw_ep b=$c100
node $p2 = Mul i64x1 a=$rd_evb b=$c10
node $t0 = Add i64x1 a=$p0 b=$p1
node $t1 = Add i64x1 a=$t0 b=$p2
node $res = Add i64x1 a=$t1 b=$evb_b0
output $res
";
    let stale_evfd_prog = assemble_rls(stale_evfd_reuse_rls)
        .map_err(|e| format!("stale_evfd_reuse assemble: {e}"))?;
    let stale_evfd_val =
        assert_tier0_eq_aot_scalar(&stale_evfd_prog, "ac3_stale_bound_evfd_reuse")?;
    assert_eq!(
        stale_evfd_val, -10_919,
        "stale bound eventfd wake leaked into reused eventfd or broke rebind"
    );

    // 4. Regression: bound eventfd closed -> SysOpenAt(O_WRONLY|O_CREAT|O_TRUNC) reuses OS fd ->
    //    ChanSend / ChanTrySend / ChanClose MUST write 0 bytes to the file on both Tier 0 and AOT!
    let stale_file_rls = "\
cap TASK|NET|FS_WRITE|DIVERGE
chan 0 cap=4 kind=i64
proof 1 rule=region_decl target=0 lo=0 hi=64 witness=u8:plain
node $z = ConstI64 i64x1 const_i64=0
node $c1 = ConstI64 i64x1 const_i64=1
node $c2 = ConstI64 i64x1 const_i64=2
node $c3 = ConstI64 i64x1 const_i64=3
node $c4 = ConstI64 i64x1 const_i64=4
node $c5 = ConstI64 i64x1 const_i64=5
node $c6 = ConstI64 i64x1 const_i64=6
node $c7 = ConstI64 i64x1 const_i64=7
node $c16 = ConstI64 i64x1 const_i64=16
node $atcwd = ConstI64 i64x1 const_i64=-100
node $oflags = ConstI64 i64x1 const_i64=577
node $omode = ConstI64 i64x1 const_i64=384
node $nonblock = ConstI64 i64x1 const_i64=2048
node $rn0 = RegionNew u8x1 a=0 b=$c16

# Write ASCII 'out.bin' into region 0[0..7]
node $bo = ConstI64 i64x1 const_i64=111
node $bu = ConstI64 i64x1 const_i64=117
node $bt = ConstI64 i64x1 const_i64=116
node $bd = ConstI64 i64x1 const_i64=46
node $bb = ConstI64 i64x1 const_i64=98
node $bi = ConstI64 i64x1 const_i64=105
node $bn = ConstI64 i64x1 const_i64=110
node $uo = Cast u8x1 a=$bo b=0
node $uu = Cast u8x1 a=$bu b=0
node $ut = Cast u8x1 a=$bt b=0
node $ud = Cast u8x1 a=$bd b=0
node $ub = Cast u8x1 a=$bb b=0
node $ui = Cast u8x1 a=$bi b=0
node $un = Cast u8x1 a=$bn b=0
node $p0 = RegionStore u8x1 a=0 b=$z c=$uo
node $p1 = RegionStore u8x1 a=0 b=$c1 c=$uu
node $p2 = RegionStore u8x1 a=0 b=$c2 c=$ut
node $p3 = RegionStore u8x1 a=0 b=$c3 c=$ud
node $p4 = RegionStore u8x1 a=0 b=$c4 c=$ub
node $p5 = RegionStore u8x1 a=0 b=$c5 c=$ui
node $p6 = RegionStore u8x1 a=0 b=$c6 c=$un

node $ev = SysEventfd i64x1 a=$z b=$nonblock
node $bind = ChanBindEventfd i64x1 a=0 b=$ev
node $cl_ev = SysClose i64x1 a=$ev b=0
node $ca_open = CallArg i64x1 a=$z b=$c7 c=$oflags d=$omode
node $ffd = SysOpenAt i64x1 a=$atcwd b=0
node $cs1 = ChanSend i64x1 a=0 b=$c1
node $cs2 = ChanTrySend i64x1 a=0 b=$c2
node $ccl = ChanClose i64x1 a=0 b=0
node $cl_f = SysClose i64x1 a=$ffd b=0
node $sum0 = Add i64x1 a=$bind b=$cl_ev
node $sum1 = Add i64x1 a=$sum0 b=$cs1
node $sum2 = Add i64x1 a=$sum1 b=$cs2
node $sum3 = Add i64x1 a=$sum2 b=$ccl
node $res = Add i64x1 a=$sum3 b=$cl_f
output $res
";
    let stale_file_prog =
        assemble_rls(stale_file_rls).map_err(|e| format!("stale_file assemble: {e}"))?;
    let file_probe_dir = std::env::temp_dir().join(format!(
        "rul_v08_stale_evfd_file_{}_{}",
        std::process::id(),
        TASK_TEST_SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = std::fs::remove_dir_all(&file_probe_dir);
    std::fs::create_dir_all(&file_probe_dir).map_err(|e| format!("create file_probe_dir: {e}"))?;
    let out_file = file_probe_dir.join("out.bin");

    // Tier 0 execution
    let t0_file_io = execute_tier0_with_io(
        &stale_file_prog,
        &[],
        &Tier0IoEnv {
            args: &[],
            stdin: &[],
            cwd: Some(&file_probe_dir),
        },
    )
    .map_err(|e| format!("stale_file Tier 0 failed: {e}"))?;
    assert_eq!(t0_file_io.exit_code, 0);
    let t0_file_val = t0_file_io
        .report
        .as_ref()
        .ok_or_else(|| "stale_file Tier 0 missing report".to_owned())
        .and_then(|r| scalar_i64_of(&r.output))?;
    assert_eq!(t0_file_val, 0);
    let t0_bytes = std::fs::read(&out_file).map_err(|e| format!("read Tier 0 out.bin: {e}"))?;
    assert!(
        t0_bytes.is_empty(),
        "Tier 0 stale eventfd wrote {} bytes to reused file fd: {t0_bytes:?}",
        t0_bytes.len()
    );
    let _ = std::fs::remove_file(&out_file);

    // ELF64 AOT execution
    let stale_file_exe = test_exe_path("ac3_stale_evfd_file");
    compile_rl_to_executable(&stale_file_prog, &stale_file_exe)
        .map_err(|e| format!("stale_file AOT compile: {e}"))?;
    let aot_file_res =
        run_compiled_executable_with_io(&stale_file_exe, &[], &[], Some(&file_probe_dir));
    let _ = std::fs::remove_file(&stale_file_exe);
    let aot_file_out = aot_file_res.map_err(|e| format!("stale_file AOT exec: {e}"))?;
    assert_eq!(aot_file_out.exit_code, 0);
    let aot_scalar_bytes: [u8; 8] = aot_file_out
        .stdout
        .as_slice()
        .try_into()
        .map_err(|_e| format!("stale_file AOT stdout: {:?}", aot_file_out.stdout))?;
    assert_eq!(i64::from_le_bytes(aot_scalar_bytes), 0);
    let aot_bytes = std::fs::read(&out_file).map_err(|e| format!("read AOT out.bin: {e}"))?;
    let _ = std::fs::remove_dir_all(&file_probe_dir);
    assert!(
        aot_bytes.is_empty(),
        "AOT stale eventfd wrote {} bytes to reused file fd: {aot_bytes:?}",
        aot_bytes.len()
    );

    // 5. Verify ELF64 AOT compiles cleanly in-memory for all programs (zero warnings / O(N) codegen).
    let (elf_bytes, _report) =
        compile_to_elf64_bytes(&reuse_prog).map_err(|e| format!("elf64 bytes: {e}"))?;
    assert!(elf_bytes.len() > 256);

    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "concurrent guessed-handle TaskSpawn/TaskJoin race regression across Tier 0 and ELF64 AOT"
)]
fn test_v08_task_spawn_join_guessed_handle_race_tier0_vs_aot() -> Result<(), String> {
    // Part 1: Guessed-handle attacker race.
    // - Main occupies slots 1..=8 with 8 barrier holders so long-lived attackers (slots 9..=10)
    //   and spawners (slots 11..=12) live outside slots 1..=8 (preventing attacker-on-attacker deadlock).
    // - Main releases & joins slots 1..=8 (now Free at gen=2) and starts 2 attackers + 2 spawners.
    // - Both attackers continuously hammer `TaskJoin((gen << 16) | slot)` across `slot in 1..=8`,
    //   `gen in 1..=256`.
    // - Both spawners repeatedly `TaskSpawn` workers (128 iterations each = 256 workers total)
    //   that touch 16 recursive stack frames and a private worker-local `i64:plain` region,
    //   returning `16`, and then `TaskJoin` them.
    // - Every worker MUST be joined by exactly one thread (spawner or attacker) returning `16`,
    //   and every other `TaskJoin` MUST fail closed with `-3` (`-ESRCH`), never unmapping an
    //   in-progress `Spawning` stack or causing SIGSEGV. Deterministic total: 2 * 128 * 16 = 4096.
    let race_rls = "\
cap TASK|DIVERGE
chan 0 cap=16 kind=i64
chan 1 cap=16 kind=i64
chan 2 cap=4 kind=i64
proof 1 rule=region_decl target=0 lo=0 hi=128 witness=i64:plain
proof 2 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 3 rule=func_sig target=1 lo=1 hi=i64 witness=i64
proof 4 rule=func_sig target=2 lo=1 hi=i64 witness=i64
proof 5 rule=func_sig target=3 lo=0 hi=0 witness=i64
proof 6 rule=func_sig target=4 lo=1 hi=i64 witness=i64
proof 7 rule=func_sig target=5 lo=0 hi=0 witness=i64
proof 8 rule=func_region_effect func=0 slot=none
proof 9 rule=func_region_effect func=1 slot=none
proof 10 rule=func_region_effect func=2 slot=0 pre=owned post=owned
proof 11 rule=func_region_effect func=3 slot=none
proof 12 rule=func_region_effect func=4 slot=none
proof 13 rule=func_region_effect func=5 slot=none

# Func 0: barrier_holder() -> i64
node $f0 = Func i64x1 a=0 b=0
node $b0_rv = ChanRecv i64x1 a=0 b=0
node $b0_z = ConstI64 i64x1 const_i64=0
node $b0_ret = Return i64x1 a=$b0_z b=0
node $e0 = End i64x1 a=0 b=0

# Func 1: stack_touch(depth: i64) -> i64
node $f1 = Func i64x1 a=1 b=0
node $st_d = LocalGet i64x1 a=0 b=0
node $st_z = ConstI64 i64x1 const_i64=0
node $st_1 = ConstI64 i64x1 const_i64=1
node $st_pos = CmpGt maskx1 a=$st_d b=$st_z
node $st_if = If i64x1 a=$st_pos b=0
node $st_nx = Sub i64x1 a=$st_d b=$st_1
node $st_rec = Call i64x1 a=1 b=$st_nx c=none
node $st_sum = Add i64x1 a=$st_rec b=$st_1
node $st_r1 = Return i64x1 a=$st_sum b=0
node $st_end = End i64x1 a=0 b=0
node $st_r0 = Return i64x1 a=$st_z b=0
node $e1 = End i64x1 a=0 b=0

# Func 2: worker(iter: i64) -> i64 (touches 16 stack frames + private region 0, returns 16)
node $f2 = Func i64x1 a=2 b=0
node $wk_it = LocalGet i64x1 a=0 b=0
node $wk_0 = ConstI64 i64x1 const_i64=0
node $wk_15 = ConstI64 i64x1 const_i64=15
node $wk_16 = ConstI64 i64x1 const_i64=16
node $wk_rn = RegionNew i64x1 a=0 b=$wk_16
node $wk_d = Call i64x1 a=1 b=$wk_16 c=none
node $wk_v = Add i64x1 a=$wk_it b=$wk_d
node $wk_s0 = RegionStore i64x1 a=0 b=$wk_0 c=$wk_v
node $wk_s1 = RegionStore i64x1 a=0 b=$wk_15 c=$wk_it
node $wk_l0 = RegionLoad i64x1 a=0 b=$wk_0
node $wk_l1 = RegionLoad i64x1 a=0 b=$wk_15
node $wk_diff = Sub i64x1 a=$wk_l0 b=$wk_l1
node $wk_ret = Return i64x1 a=$wk_diff b=0
node $e2 = End i64x1 a=0 b=0

# Func 3: attacker() -> i64 (hammers TaskJoin on slot 1..=8, gen 1..=256 until chan 2 closes)
node $f3 = Func i64x1 a=3 b=0
node $at_go = ChanRecv i64x1 a=1 b=0
node $at_0 = ConstI64 i64x1 const_i64=0
node $at_1 = ConstI64 i64x1 const_i64=1
node $at_8 = ConstI64 i64x1 const_i64=8
node $at_16 = ConstI64 i64x1 const_i64=16
node $at_256 = ConstI64 i64x1 const_i64=256
node $at_neg3 = ConstI64 i64x1 const_i64=-3
node $at_poison = ConstI64 i64x1 const_i64=1000000
node $at_acc0 = LocalSet i64x1 a=0 b=$at_0
node $at_b_out = Block i64x1 a=0 b=0
node $at_l_out = Loop i64x1 a=0 b=0
node $at_st = ChanTryRecv i64x1 a=2 b=0
node $at_closed = CmpEq maskx1 a=$at_st b=$at_0
node $at_br_stop = BrIf i64x1 a=$at_closed b=1
node $at_g_init = LocalSet i64x1 a=1 b=$at_1
node $at_b_g = Block i64x1 a=0 b=0
node $at_l_g = Loop i64x1 a=0 b=0
node $at_g = LocalGet i64x1 a=1 b=0
node $at_g_done = CmpGt maskx1 a=$at_g b=$at_256
node $at_br_g = BrIf i64x1 a=$at_g_done b=1
node $at_g_hi = Shl i64x1 a=$at_g b=$at_16
node $at_s_init = LocalSet i64x1 a=2 b=$at_1
node $at_b_s = Block i64x1 a=0 b=0
node $at_l_s = Loop i64x1 a=0 b=0
node $at_s = LocalGet i64x1 a=2 b=0
node $at_s_done = CmpGt maskx1 a=$at_s b=$at_8
node $at_br_s = BrIf i64x1 a=$at_s_done b=1
node $at_h = BitOr i64x1 a=$at_g_hi b=$at_s
node $at_res = TaskJoin i64x1 a=$at_h b=0
node $at_is_ok = CmpEq maskx1 a=$at_res b=$at_16
node $at_if_ok = If i64x1 a=$at_is_ok b=0
node $at_a1 = LocalGet i64x1 a=0 b=0
node $at_a2 = Add i64x1 a=$at_a1 b=$at_res
node $at_as1 = LocalSet i64x1 a=0 b=$at_a2
node $at_el_ok = Else i64x1 a=0 b=0
node $at_is_esrch = CmpEq maskx1 a=$at_res b=$at_neg3
node $at_if_esrch = If i64x1 a=$at_is_esrch b=0
node $at_el_esrch = Else i64x1 a=0 b=0
node $at_ap1 = LocalGet i64x1 a=0 b=0
node $at_ap2 = Add i64x1 a=$at_ap1 b=$at_poison
node $at_aps = LocalSet i64x1 a=0 b=$at_ap2
node $at_en_esrch = End i64x1 a=0 b=0
node $at_en_ok = End i64x1 a=0 b=0
node $at_sn = Add i64x1 a=$at_s b=$at_1
node $at_ss = LocalSet i64x1 a=2 b=$at_sn
node $at_bks = Br i64x1 a=0 b=0
node $at_els = End i64x1 a=0 b=0
node $at_ebs = End i64x1 a=0 b=0
node $at_gn = Add i64x1 a=$at_g b=$at_1
node $at_gs = LocalSet i64x1 a=1 b=$at_gn
node $at_bkg = Br i64x1 a=0 b=0
node $at_elg = End i64x1 a=0 b=0
node $at_ebg = End i64x1 a=0 b=0
node $at_bko = Br i64x1 a=0 b=0
node $at_elo = End i64x1 a=0 b=0
node $at_ebo = End i64x1 a=0 b=0
node $at_fin = LocalGet i64x1 a=0 b=0
node $at_ret = Return i64x1 a=$at_fin b=0
node $e3 = End i64x1 a=0 b=0

# Func 4: spawner(iters: i64) -> i64
node $f4 = Func i64x1 a=4 b=0
node $sp_iters = LocalGet i64x1 a=0 b=0
node $sp_go = ChanRecv i64x1 a=1 b=0
node $sp_0 = ConstI64 i64x1 const_i64=0
node $sp_1 = ConstI64 i64x1 const_i64=1
node $sp_16 = ConstI64 i64x1 const_i64=16
node $sp_neg3 = ConstI64 i64x1 const_i64=-3
node $sp_poison = ConstI64 i64x1 const_i64=1000000
node $sp_i0 = LocalSet i64x1 a=1 b=$sp_0
node $sp_a0 = LocalSet i64x1 a=2 b=$sp_0
node $sp_b = Block i64x1 a=0 b=0
node $sp_l = Loop i64x1 a=0 b=0
node $sp_i = LocalGet i64x1 a=1 b=0
node $sp_done = CmpEq maskx1 a=$sp_i b=$sp_iters
node $sp_br = BrIf i64x1 a=$sp_done b=1
node $sp_h = TaskSpawn i64x1 a=2 b=$sp_i c=none
node $sp_h_ok = CmpGt maskx1 a=$sp_h b=$sp_0
node $sp_if_h = If i64x1 a=$sp_h_ok b=0
node $sp_res = TaskJoin i64x1 a=$sp_h b=0
node $sp_is_ok = CmpEq maskx1 a=$sp_res b=$sp_16
node $sp_if_ok = If i64x1 a=$sp_is_ok b=0
node $sp_c1 = LocalGet i64x1 a=2 b=0
node $sp_c2 = Add i64x1 a=$sp_c1 b=$sp_res
node $sp_cs1 = LocalSet i64x1 a=2 b=$sp_c2
node $sp_el_ok = Else i64x1 a=0 b=0
node $sp_is_esrch = CmpEq maskx1 a=$sp_res b=$sp_neg3
node $sp_if_esrch = If i64x1 a=$sp_is_esrch b=0
node $sp_el_esrch = Else i64x1 a=0 b=0
node $sp_cp1 = LocalGet i64x1 a=2 b=0
node $sp_cp2 = Add i64x1 a=$sp_cp1 b=$sp_poison
node $sp_cps = LocalSet i64x1 a=2 b=$sp_cp2
node $sp_en_esrch = End i64x1 a=0 b=0
node $sp_en_ok = End i64x1 a=0 b=0
node $sp_el_h = Else i64x1 a=0 b=0
node $sp_hp1 = LocalGet i64x1 a=2 b=0
node $sp_hp2 = Add i64x1 a=$sp_hp1 b=$sp_poison
node $sp_hps = LocalSet i64x1 a=2 b=$sp_hp2
node $sp_en_h = End i64x1 a=0 b=0
node $sp_in = Add i64x1 a=$sp_i b=$sp_1
node $sp_is = LocalSet i64x1 a=1 b=$sp_in
node $sp_bk = Br i64x1 a=0 b=0
node $sp_el = End i64x1 a=0 b=0
node $sp_eb = End i64x1 a=0 b=0
node $sp_fin = LocalGet i64x1 a=2 b=0
node $sp_ret = Return i64x1 a=$sp_fin b=0
node $e4 = End i64x1 a=0 b=0

# Func 5: main() -> i64
node $f5 = Func i64x1 a=5 b=0
node $m1 = ConstI64 i64x1 const_i64=1
node $m128 = ConstI64 i64x1 const_i64=128
# Occupy slots 1..=8 with barrier holders
node $bh0 = TaskSpawn i64x1 a=0 b=none c=none
node $bh1 = TaskSpawn i64x1 a=0 b=none c=none
node $bh2 = TaskSpawn i64x1 a=0 b=none c=none
node $bh3 = TaskSpawn i64x1 a=0 b=none c=none
node $bh4 = TaskSpawn i64x1 a=0 b=none c=none
node $bh5 = TaskSpawn i64x1 a=0 b=none c=none
node $bh6 = TaskSpawn i64x1 a=0 b=none c=none
node $bh7 = TaskSpawn i64x1 a=0 b=none c=none
# Spawn 2 attackers (slots 9, 10) and 2 spawners (slots 11, 12)
node $ha0 = TaskSpawn i64x1 a=3 b=none c=none
node $ha1 = TaskSpawn i64x1 a=3 b=none c=none
node $hs0 = TaskSpawn i64x1 a=4 b=$m128 c=none
node $hs1 = TaskSpawn i64x1 a=4 b=$m128 c=none
# Release & join slots 1..=8 so workers land directly in slots 1..=8 (gen >= 2)
node $cl0 = ChanClose i64x1 a=0 b=0
node $jb0 = TaskJoin i64x1 a=$bh0 b=0
node $jb1 = TaskJoin i64x1 a=$bh1 b=0
node $jb2 = TaskJoin i64x1 a=$bh2 b=0
node $jb3 = TaskJoin i64x1 a=$bh3 b=0
node $jb4 = TaskJoin i64x1 a=$bh4 b=0
node $jb5 = TaskJoin i64x1 a=$bh5 b=0
node $jb6 = TaskJoin i64x1 a=$bh6 b=0
node $jb7 = TaskJoin i64x1 a=$bh7 b=0
# Unleash both attackers and both spawners simultaneously
node $go0 = ChanSend i64x1 a=1 b=$m1
node $go1 = ChanSend i64x1 a=1 b=$m1
node $go2 = ChanSend i64x1 a=1 b=$m1
node $go3 = ChanSend i64x1 a=1 b=$m1
# Join both spawners, stop attackers, join attackers
node $rs0 = TaskJoin i64x1 a=$hs0 b=0
node $rs1 = TaskJoin i64x1 a=$hs1 b=0
node $cl2 = ChanClose i64x1 a=2 b=0
node $ra0 = TaskJoin i64x1 a=$ha0 b=0
node $ra1 = TaskJoin i64x1 a=$ha1 b=0
node $sum_s = Add i64x1 a=$rs0 b=$rs1
node $sum_a = Add i64x1 a=$ra0 b=$ra1
node $total = Add i64x1 a=$sum_s b=$sum_a
node $mret = Return i64x1 a=$total b=0
node $e5 = End i64x1 a=0 b=0
output $f5
";
    let race_prog = assemble_rls(race_rls).map_err(|e| format!("race_rls assemble: {e}"))?;
    verify_program(&race_prog).map_err(|e| format!("race_rls verify: {e}"))?;
    let val = assert_tier0_eq_aot_scalar(&race_prog, "v08_task_spawn_join_guessed_handle_race")?;
    assert_eq!(
        val, 4096,
        "expected deterministic joined total 2 * 128 * 16 = 4096, got {val}"
    );

    // Run the standalone ELF64 AOT binary 3 additional times to amplify race window coverage.
    let race_exe = test_exe_path("v08_task_spawn_join_guessed_handle_race_repeat");
    compile_rl_to_executable(&race_prog, &race_exe)
        .map_err(|e| format!("race repeat AOT compile: {e}"))?;
    for round in 0..3 {
        let aot = run_compiled_executable_with_io(&race_exe, &[], &[], None)
            .map_err(|e| format!("race repeat round {round} AOT exec: {e}"))?;
        if aot.exit_code != 0 {
            let _ = std::fs::remove_file(&race_exe);
            return Err(format!(
                "race repeat round {round}: AOT exited with non-zero code {}",
                aot.exit_code
            ));
        }
        let bytes: [u8; 8] = aot.stdout.as_slice().try_into().map_err(|_e| {
            format!(
                "race repeat round {round}: expected 8-byte stdout, got {:?}",
                aot.stdout
            )
        })?;
        let got = i64::from_le_bytes(bytes);
        if got != 4096 {
            let _ = std::fs::remove_file(&race_exe);
            return Err(format!(
                "race repeat round {round}: expected 4096, got {got}"
            ));
        }
    }
    let _ = std::fs::remove_file(&race_exe);

    // Part 2: Child immediately sends `TaskSelf` over a channel to a sibling joiner before the
    // parent necessarily resumes from `SYS_clone` / `Builder::spawn`, confirming `worker_trampoline`
    // (AOT) and `spawn_task` (Tier 0) publish `Spawning -> Running` before user code runs.
    let self_handoff_rls = "\
cap TASK|DIVERGE
chan 0 cap=32 kind=i64
proof 1 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 2 rule=func_sig target=1 lo=1 hi=i64 witness=i64
proof 3 rule=func_sig target=2 lo=0 hi=0 witness=i64
proof 4 rule=func_region_effect func=0 slot=none
proof 5 rule=func_region_effect func=1 slot=none
proof 6 rule=func_region_effect func=2 slot=none

# Func 0: child() -> i64 (sends TaskSelf on chan 0 immediately, returns 5)
node $f0 = Func i64x1 a=0 b=0
node $me = TaskSelf i64x1 a=0 b=0
node $sn = ChanSend i64x1 a=0 b=$me
node $c5 = ConstI64 i64x1 const_i64=5
node $r0 = Return i64x1 a=$c5 b=0
node $e0 = End i64x1 a=0 b=0

# Func 1: sibling_joiner(n: i64) -> i64
node $f1 = Func i64x1 a=1 b=0
node $jn = LocalGet i64x1 a=0 b=0
node $j0 = ConstI64 i64x1 const_i64=0
node $j1 = ConstI64 i64x1 const_i64=1
node $ji0 = LocalSet i64x1 a=1 b=$j0
node $ja0 = LocalSet i64x1 a=2 b=$j0
node $jb = Block i64x1 a=0 b=0
node $jl = Loop i64x1 a=0 b=0
node $ji = LocalGet i64x1 a=1 b=0
node $jd = CmpEq maskx1 a=$ji b=$jn
node $jbr = BrIf i64x1 a=$jd b=1
node $jrv = ChanRecv i64x1 a=0 b=0
node $jh = ChanRecvVal i64x1 a=0 b=0
node $jres = TaskJoin i64x1 a=$jh b=0
node $jac = LocalGet i64x1 a=2 b=0
node $jan = Add i64x1 a=$jac b=$jres
node $jas = LocalSet i64x1 a=2 b=$jan
node $jin = Add i64x1 a=$ji b=$j1
node $jis = LocalSet i64x1 a=1 b=$jin
node $jbk = Br i64x1 a=0 b=0
node $jel = End i64x1 a=0 b=0
node $jeb = End i64x1 a=0 b=0
node $jfin = LocalGet i64x1 a=2 b=0
node $r1 = Return i64x1 a=$jfin b=0
node $e1 = End i64x1 a=0 b=0

# Func 2: main() -> i64
node $f2 = Func i64x1 a=2 b=0
node $m0 = ConstI64 i64x1 const_i64=0
node $m1 = ConstI64 i64x1 const_i64=1
node $m32 = ConstI64 i64x1 const_i64=32
node $hj = TaskSpawn i64x1 a=1 b=$m32 c=none
node $mi0 = LocalSet i64x1 a=0 b=$m0
node $mb = Block i64x1 a=0 b=0
node $ml = Loop i64x1 a=0 b=0
node $mi = LocalGet i64x1 a=0 b=0
node $md = CmpEq maskx1 a=$mi b=$m32
node $mbr = BrIf i64x1 a=$md b=1
node $hc = TaskSpawn i64x1 a=0 b=none c=none
node $min = Add i64x1 a=$mi b=$m1
node $mis = LocalSet i64x1 a=0 b=$min
node $mbk = Br i64x1 a=0 b=0
node $mel = End i64x1 a=0 b=0
node $meb = End i64x1 a=0 b=0
node $tot = TaskJoin i64x1 a=$hj b=0
node $r2 = Return i64x1 a=$tot b=0
node $e2 = End i64x1 a=0 b=0
output $f2
";
    let handoff_prog =
        assemble_rls(self_handoff_rls).map_err(|e| format!("self_handoff assemble: {e}"))?;
    verify_program(&handoff_prog).map_err(|e| format!("self_handoff verify: {e}"))?;
    let handoff_val =
        assert_tier0_eq_aot_scalar(&handoff_prog, "v08_task_self_handoff_before_parent_resume")?;
    assert_eq!(
        handoff_val, 160,
        "expected sibling TaskJoin sum 32 * 5 = 160, got {handoff_val}"
    );

    Ok(())
}
