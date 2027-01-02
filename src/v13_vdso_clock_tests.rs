//! Issue #136 (PR 1): Linux `vDSO` `clock_gettime` fast path for `SysClockGettime` on
//! `x86_64` (`__vdso_clock_gettime`) and `AArch64` (`__kernel_clock_gettime`) with
//! fail-safe kernel syscall fallback (`SYS_clock_gettime`).

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

use crate::aot::{
    compile_rl_to_executable, compile_shared_lib_elf64_for_target,
    compile_to_elf64_bytes_for_target, run_compiled_executable_with_io, AotTarget,
};
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
use crate::aot::{test_build_x86_64_vdso_resolver_probe, SC_SHARED_ZERO_ARGC_OFF};
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
use crate::aot_aarch64::test_build_aarch64_vdso_resolver_probe;
use crate::bytecode::RulProgram;
use crate::engine::{execute_tier0_with_io, RuntimeValue, Tier0IoEnv};
use crate::transpiler::assemble_rul;
use crate::verifier::{verify_program, verify_shared_library};

static VDSO_TMP_SEQ: AtomicU64 = AtomicU64::new(0);
static HAS_LLVM_OBJDUMP: OnceLock<bool> = OnceLock::new();
static HAS_CC: OnceLock<bool> = OnceLock::new();
static HAS_STRACE: OnceLock<bool> = OnceLock::new();

fn tmp_path(tag: &str, ext: &str) -> PathBuf {
    let seq = VDSO_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "rul_v13_vdso_{tag}_{}_{seq}{ext}",
        std::process::id()
    ))
}

fn has_llvm_objdump() -> bool {
    *HAS_LLVM_OBJDUMP.get_or_init(|| {
        Command::new("llvm-objdump")
            .arg("--version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
    })
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn has_cc() -> bool {
    *HAS_CC.get_or_init(|| {
        Command::new("cc")
            .arg("--version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
    })
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn has_strace() -> bool {
    *HAS_STRACE.get_or_init(|| {
        Command::new("strace")
            .arg("-V")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
    })
}

fn scalar_i64(rv: &RuntimeValue) -> Result<i64, String> {
    let Some(ts) = rv.as_typed_scalar() else {
        return Err(format!("expected typed scalar, got {rv:?}"));
    };
    Ok(i64::from_ne_bytes(ts.bits.to_ne_bytes()))
}

fn run_tier0_and_aot_i64(prog: &RulProgram, tag: &str) -> Result<(i64, i64), String> {
    let env = Tier0IoEnv {
        args: &[],
        stdin: &[],
        cwd: None,
    };
    let t0 = execute_tier0_with_io(prog, &[], &env).map_err(|e| format!("{tag}: Tier 0: {e}"))?;
    let t0_val = match t0.report {
        Some(rep) => scalar_i64(&rep.output)?,
        None => return Err(format!("{tag}: Tier 0 produced no report")),
    };

    let exe = tmp_path(tag, if cfg!(windows) { ".exe" } else { "" });
    compile_rl_to_executable(prog, &exe).map_err(|e| format!("{tag}: AOT compile: {e}"))?;
    let aot_res = run_compiled_executable_with_io(&exe, &[], &[], None);
    let _ = fs::remove_file(&exe);
    let aot = aot_res.map_err(|e| format!("{tag}: AOT exec: {e}"))?;
    if aot.exit_code != 0 || t0.exit_code != 0 {
        return Err(format!(
            "{tag}: non-zero exit Tier0={} AOT={}",
            t0.exit_code, aot.exit_code
        ));
    }
    if aot.stdout.len() < 8 {
        return Err(format!(
            "{tag}: expected >= 8 stdout bytes, got {}",
            aot.stdout.len()
        ));
    }
    let tail: [u8; 8] = aot
        .stdout
        .get(aot.stdout.len() - 8..)
        .and_then(|s| s.try_into().ok())
        .ok_or_else(|| format!("{tag}: missing trailer"))?;
    Ok((t0_val, i64::from_le_bytes(tail)))
}

#[cfg(target_os = "linux")]
fn count_kernel_clock_gettime_syscalls(
    exe: &std::path::Path,
    args: &[&std::path::Path],
    follow_forks: bool,
) -> Result<(usize, usize), String> {
    if has_strace() {
        let mut cmd = Command::new("strace");
        if follow_forks {
            cmd.arg("-f");
        }
        cmd.args(["-e", "trace=clock_gettime,exit_group", "--"])
            .arg(exe);
        for a in args {
            cmd.arg(a);
        }
        let out = cmd.output().map_err(|e| format!("strace spawn: {e}"))?;
        if !out.status.success() {
            return Err(format!(
                "strace exited {:?}: stderr={}",
                out.status.code(),
                String::from_utf8_lossy(&out.stderr)
            ));
        }
        let stderr = String::from_utf8_lossy(&out.stderr);
        let clk = stderr
            .lines()
            .filter(|line| line.contains("clock_gettime("))
            .count();
        let total = stderr
            .lines()
            .filter(|line| line.contains("clock_gettime(") || line.contains("exit_group("))
            .count();
        return Ok((clk, total));
    }

    // Fallback when `strace` is not installed: trace syscalls directly via Linux `ptrace`.
    if !has_cc() {
        return Ok((0, 0));
    }
    let c_path = tmp_path("ptrace_clk", ".c");
    let bin_path = tmp_path("ptrace_clk", "");
    let c_src = r#"
#define _GNU_SOURCE
#include <errno.h>
#include <linux/elf.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/ptrace.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <sys/user.h>
#include <sys/wait.h>
#include <unistd.h>

static long read_syscall_nr(pid_t p) {
#if defined(__x86_64__)
    struct user_regs_struct regs;
    if (ptrace(PTRACE_GETREGS, p, NULL, &regs) != 0) return -1;
    return (long)regs.orig_rax;
#elif defined(__aarch64__)
    struct user_pt_regs regs;
    struct iovec iov = { .iov_base = &regs, .iov_len = sizeof(regs) };
    if (ptrace(PTRACE_GETREGSET, p, (void *)NT_PRSTATUS, &iov) != 0) return -1;
    return (long)regs.regs[8];
#else
    (void)p;
    return -1;
#endif
}

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    pid_t child = fork();
    if (child == 0) {
        if (ptrace(PTRACE_TRACEME, 0, NULL, NULL) != 0) _exit(126);
        raise(SIGSTOP);
        execvp(argv[1], argv + 1);
        _exit(127);
    }
    int status = 0;
    if (waitpid(child, &status, 0) < 0) return 3;
    unsigned long opts = PTRACE_O_TRACESYSGOOD | PTRACE_O_TRACECLONE
                       | PTRACE_O_TRACEFORK | PTRACE_O_TRACEVFORK | PTRACE_O_TRACEEXEC;
    if (ptrace(PTRACE_SETOPTIONS, child, 0, opts) != 0) return 4;
    ptrace(PTRACE_SYSCALL, child, 0, 0);

    long clk_entries = 0, total_syscalls = 0;
    pid_t pids[256] = {0};
    int in_sys[256] = {0};
    int seen_exec = 0;
    int child_exit = 0;

    while (1) {
        pid_t p = waitpid(-1, &status, __WALL);
        if (p < 0) {
            if (errno == ECHILD) break;
            if (errno == EINTR) continue;
            break;
        }
        if (WIFEXITED(status)) {
            if (p == child) child_exit = WEXITSTATUS(status);
            continue;
        }
        if (WIFSIGNALED(status)) {
            if (p == child) child_exit = 128 + WTERMSIG(status);
            continue;
        }
        if (WIFSTOPPED(status)) {
            int sig = WSTOPSIG(status);
            if (sig == (SIGTRAP | 0x80)) {
                int slot = -1;
                for (int i = 0; i < 256; i++) {
                    if (pids[i] == p || pids[i] == 0) { pids[i] = p; slot = i; break; }
                }
                if (slot >= 0) {
                    in_sys[slot] ^= 1;
                    if (in_sys[slot] && seen_exec) {
                        long nr = read_syscall_nr(p);
                        if (nr >= 0) {
                            total_syscalls++;
                            if (nr == SYS_clock_gettime) clk_entries++;
                        }
                    }
                }
                ptrace(PTRACE_SYSCALL, p, 0, 0);
            } else if (sig == SIGTRAP) {
                if ((status >> 16) == PTRACE_EVENT_EXEC) {
                    seen_exec = 1;
                    for (int i = 0; i < 256; i++) if (pids[i] == p) in_sys[i] = 1;
                }
                ptrace(PTRACE_SYSCALL, p, 0, 0);
            } else if (sig == SIGSTOP) {
                ptrace(PTRACE_SYSCALL, p, 0, 0);
            } else {
                ptrace(PTRACE_SYSCALL, p, 0, sig);
            }
        }
    }
    fprintf(stderr, "clock_gettime=%ld total=%ld\n", clk_entries, total_syscalls);
    return child_exit;
}
"#;
    fs::write(&c_path, c_src).map_err(|e| format!("write ptrace_clk: {e}"))?;
    let cc_out = Command::new("cc")
        .args(["-O2", "-o"])
        .arg(&bin_path)
        .arg(&c_path)
        .output()
        .map_err(|e| format!("cc ptrace_clk: {e}"))?;
    let _ = fs::remove_file(&c_path);
    if !cc_out.status.success() {
        return Err(format!(
            "cc ptrace_clk failed: {}",
            String::from_utf8_lossy(&cc_out.stderr)
        ));
    }
    let mut cmd = Command::new(&bin_path);
    cmd.arg(exe);
    for a in args {
        cmd.arg(a);
    }
    let out = crate::test_exec_retry::output_retry_etxtbsy(&mut cmd)
        .map_err(|e| format!("run ptrace_clk: {e}"))?;
    let _ = fs::remove_file(&bin_path);
    if !out.status.success() {
        return Err(format!(
            "ptrace_clk exited {:?}: stderr={}",
            out.status.code(),
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    let stderr = String::from_utf8_lossy(&out.stderr);
    let mut clk = 0usize;
    let mut total = 0usize;
    for tok in stderr.split_whitespace() {
        if let Some(v) = tok.strip_prefix("clock_gettime=") {
            clk = v.parse().unwrap_or(0);
        } else if let Some(v) = tok.strip_prefix("total=") {
            total = v.parse().unwrap_or(0);
        }
    }
    Ok((clk, total))
}

/// 1. Differential `Tier 0 == Native AOT` for valid (`0`, `1`) and invalid (`-1`, `2`, `99`)
///    `clock_id` values across both multi-func (`Func`) and top-level non-func programs.
#[test]
fn vdso_clock_differential_tier0_eq_aot_valid_and_einval() -> Result<(), String> {
    // 1a. Multi-func program checking invalid clock_ids (-1, 2, 99 -> -22 each),
    //     realtime > 1_577_836_800_000_000_000 (2020-01-01), monotonic >= 0 and non-decreasing.
    let multi_src = r#"
cap CLOCK
proof 1 rule=func_sig target=0 lo=0 hi=0 witness=i64
node $fn = Func i64x1 a=0 b=0
node $c0 = ConstI64 i64x1 const_i64=0
node $c1 = ConstI64 i64x1 const_i64=1
node $cm1 = ConstI64 i64x1 const_i64=-1
node $c2 = ConstI64 i64x1 const_i64=2
node $c99 = ConstI64 i64x1 const_i64=99
node $min_rt = ConstI64 i64x1 const_i64=1577836800000000000
node $rt = SysClockGettime i64x1 a=$c0 b=0
node $m1 = SysClockGettime i64x1 a=$c1 b=0
node $m2 = SysClockGettime i64x1 a=$c1 b=0
node $e1 = SysClockGettime i64x1 a=$cm1 b=0
node $e2 = SysClockGettime i64x1 a=$c2 b=0
node $e3 = SysClockGettime i64x1 a=$c99 b=0
node $ok_rt = CmpGt maskx1 a=$rt b=$min_rt
node $m1_lt0 = CmpLt maskx1 a=$m1 b=$c0
node $ok_m1 = MaskNot maskx1 a=$m1_lt0 b=0
node $m2_lt_m1 = CmpLt maskx1 a=$m2 b=$m1
node $ok_mono = MaskNot maskx1 a=$m2_lt_m1 b=0
node $rt_i = Cast i64x1 a=$ok_rt
node $m1_i = Cast i64x1 a=$ok_m1
node $mono_i = Cast i64x1 a=$ok_mono
node $flags1 = Add i64x1 a=$rt_i b=$m1_i
node $flags2 = Add i64x1 a=$flags1 b=$mono_i
node $errs1 = Add i64x1 a=$e1 b=$e2
node $errs2 = Add i64x1 a=$errs1 b=$e3
node $ans = Add i64x1 a=$flags2 b=$errs2
node $ret = Return i64x1 a=$ans b=0
node $end = End i64x1 a=0 b=0
output $fn
"#;
    let prog = assemble_rul(multi_src).map_err(|e| format!("assemble multi: {e}"))?;
    verify_program(&prog).map_err(|e| format!("verify multi: {e}"))?;
    let (t0, aot) = run_tier0_and_aot_i64(&prog, "diff_multi")?;
    // 3 truthy checks (+3) + 3 * (-22) = -63.
    if t0 != -63 || aot != -63 {
        return Err(format!(
            "multi diff mismatch: Tier0={t0}, AOT={aot}, expected -63"
        ));
    }

    // 1b. Non-func top-level structured program (exercises `!func_mode` startup resolver).
    let top_src = r#"
cap CLOCK
node $c0 = ConstI64 i64x1 const_i64=0
node $c1 = ConstI64 i64x1 const_i64=1
node $c2 = ConstI64 i64x1 const_i64=2
node $min_rt = ConstI64 i64x1 const_i64=1577836800000000000
node $rt = SysClockGettime i64x1 a=$c0 b=0
node $m1 = SysClockGettime i64x1 a=$c1 b=0
node $m2 = SysClockGettime i64x1 a=$c1 b=0
node $e = SysClockGettime i64x1 a=$c2 b=0
node $ok_rt = CmpGt maskx1 a=$rt b=$min_rt
node $m2_lt_m1 = CmpLt maskx1 a=$m2 b=$m1
node $ok_mono = MaskNot maskx1 a=$m2_lt_m1 b=0
node $rt_i = Cast i64x1 a=$ok_rt
node $mono_i = Cast i64x1 a=$ok_mono
node $s1 = Add i64x1 a=$rt_i b=$mono_i
node $ans = Add i64x1 a=$s1 b=$e
output $ans
"#;
    let top_prog = assemble_rul(top_src).map_err(|e| format!("assemble top: {e}"))?;
    verify_program(&top_prog).map_err(|e| format!("verify top: {e}"))?;
    let (t0_top, aot_top) = run_tier0_and_aot_i64(&top_prog, "diff_top")?;
    // 2 truthy checks (+2) + (-22) = -20.
    if t0_top != -20 || aot_top != -20 {
        return Err(format!(
            "top diff mismatch: Tier0={t0_top}, AOT={aot_top}, expected -20"
        ));
    }
    Ok(())
}

/// 2. Preserves all callee-saved GPRs (`rbx, r12, r13, r8, r9, r10` on x86_64; `x19..x26` on
///    AArch64) with 8 live values spanning repeated `SysClockGettime` calls inside a loop.
#[test]
fn vdso_clock_preserves_all_callee_saved_gprs_across_loop() -> Result<(), String> {
    let src = r#"
cap CLOCK|DIVERGE
proof 1 rule=loop_bound target=0 lo=0 hi=200 witness=0
proof 2 rule=func_sig target=0 lo=0 hi=0 witness=i64
node $fn = Func i64x1 a=0 b=0
node $c0 = ConstI64 i64x1 const_i64=0
node $c1 = ConstI64 i64x1 const_i64=1
node $limit = ConstI64 i64x1 const_i64=128
node $v1 = ConstI64 i64x1 const_i64=1000003
node $v2 = ConstI64 i64x1 const_i64=2000003
node $v3 = ConstI64 i64x1 const_i64=3000017
node $v4 = ConstI64 i64x1 const_i64=4000037
node $v5 = ConstI64 i64x1 const_i64=5000011
node $v6 = ConstI64 i64x1 const_i64=6000011
node $v7 = ConstI64 i64x1 const_i64=7000003
node $v8 = ConstI64 i64x1 const_i64=8000009
node $i_init = LocalSet i64x1 a=0 b=$c0
node $acc_init = LocalSet i64x1 a=1 b=$c0
node $blk = Block i64x1 a=0 b=0
node $lp = Loop i64x1 a=0 b=0
node $i = LocalGet i64x1 a=0 b=0
node $done = CmpEq maskx1 a=$i b=$limit
node $br = BrIf i64x1 a=$done b=1
node $t0 = SysClockGettime i64x1 a=$c1 b=0
node $t1 = SysClockGettime i64x1 a=$c0 b=0
node $t2 = SysClockGettime i64x1 a=$c1 b=0
node $t2_lt = CmpLt maskx1 a=$t2 b=$t0
node $ok1 = MaskNot maskx1 a=$t2_lt b=0
node $ok2 = CmpGt maskx1 a=$t1 b=$c0
node $ok1_i = Cast i64x1 a=$ok1
node $ok2_i = Cast i64x1 a=$ok2
node $s12 = Add i64x1 a=$v1 b=$v2
node $s34 = Add i64x1 a=$v3 b=$v4
node $s56 = Add i64x1 a=$v5 b=$v6
node $s78 = Add i64x1 a=$v7 b=$v8
node $s14 = Add i64x1 a=$s12 b=$s34
node $s58 = Add i64x1 a=$s56 b=$s78
node $sall = Add i64x1 a=$s14 b=$s58
node $step0 = Add i64x1 a=$sall b=$ok1_i
node $step1 = Add i64x1 a=$step0 b=$ok2_i
node $acc = LocalGet i64x1 a=1 b=0
node $acc_next = Add i64x1 a=$acc b=$step1
node $acc_set = LocalSet i64x1 a=1 b=$acc_next
node $i_next = Add i64x1 a=$i b=$c1
node $i_set = LocalSet i64x1 a=0 b=$i_next
node $back = Br i64x1 a=0 b=0
node $lp_end = End i64x1 a=0 b=0
node $blk_end = End i64x1 a=0 b=0
node $res = LocalGet i64x1 a=1 b=0
node $ret = Return i64x1 a=$res b=0
node $end = End i64x1 a=0 b=0
output $fn
"#;
    let prog = assemble_rul(src).map_err(|e| format!("assemble gpr: {e}"))?;
    verify_program(&prog).map_err(|e| format!("verify gpr: {e}"))?;
    let (t0, aot) = run_tier0_and_aot_i64(&prog, "gpr_preserve")?;
    let expected = 128_i64
        * (1_000_003
            + 2_000_003
            + 3_000_017
            + 4_000_037
            + 5_000_011
            + 6_000_011
            + 7_000_003
            + 8_000_009
            + 2);
    if t0 != expected || aot != expected {
        return Err(format!(
            "callee-saved GPR clobber detected: Tier0={t0}, AOT={aot}, expected={expected}"
        ));
    }
    Ok(())
}

/// 3. On Linux, runs a 10,000-iteration `SysClockGettime` loop and verifies under `strace`
///    that **0 kernel `clock_gettime` syscalls** are executed and timestamps remain monotonic.
#[cfg(target_os = "linux")]
#[test]
fn vdso_clock_zero_kernel_syscalls_under_strace_10k_loop() -> Result<(), String> {
    let src = r#"
cap CLOCK|DIVERGE
proof 1 rule=loop_bound target=0 lo=0 hi=10005 witness=0
proof 2 rule=func_sig target=0 lo=0 hi=0 witness=i64
node $fn = Func i64x1 a=0 b=0
node $c0 = ConstI64 i64x1 const_i64=0
node $c1 = ConstI64 i64x1 const_i64=1
node $iters = ConstI64 i64x1 const_i64=10000
node $t_start = SysClockGettime i64x1 a=$c1 b=0
node $prev_set = LocalSet i64x1 a=0 b=$t_start
node $i_set = LocalSet i64x1 a=1 b=$c0
node $bad_set = LocalSet i64x1 a=2 b=$c0
node $blk = Block i64x1 a=0 b=0
node $lp = Loop i64x1 a=0 b=0
node $i = LocalGet i64x1 a=1 b=0
node $done = CmpEq maskx1 a=$i b=$iters
node $br = BrIf i64x1 a=$done b=1
node $now = SysClockGettime i64x1 a=$c1 b=0
node $prev = LocalGet i64x1 a=0 b=0
node $regressed = CmpLt maskx1 a=$now b=$prev
node $reg_i = Cast i64x1 a=$regressed
node $bad = LocalGet i64x1 a=2 b=0
node $bad_n = Add i64x1 a=$bad b=$reg_i
node $bad_w = LocalSet i64x1 a=2 b=$bad_n
node $prev_w = LocalSet i64x1 a=0 b=$now
node $i_n = Add i64x1 a=$i b=$c1
node $i_w = LocalSet i64x1 a=1 b=$i_n
node $back = Br i64x1 a=0 b=0
node $lp_end = End i64x1 a=0 b=0
node $blk_end = End i64x1 a=0 b=0
node $t_end = SysClockGettime i64x1 a=$c1 b=0
node $elapsed = Sub i64x1 a=$t_end b=$t_start
node $bad_f = LocalGet i64x1 a=2 b=0
node $bad_scaled = Mul i64x1 a=$bad_f b=$iters
node $out = Add i64x1 a=$elapsed b=$bad_scaled
node $ret = Return i64x1 a=$out b=0
node $end = End i64x1 a=0 b=0
output $fn
"#;
    let prog = assemble_rul(src).map_err(|e| format!("assemble 10k: {e}"))?;
    verify_program(&prog).map_err(|e| format!("verify 10k: {e}"))?;
    let exe = tmp_path("strace_10k", "");
    compile_rl_to_executable(&prog, &exe).map_err(|e| format!("compile 10k: {e}"))?;

    let aot_res = run_compiled_executable_with_io(&exe, &[], &[], None)
        .map_err(|e| format!("run 10k: {e}"))?;
    if aot_res.exit_code != 0 || aot_res.stdout.len() < 8 {
        let _ = fs::remove_file(&exe);
        return Err(format!("10k binary failed: exit={}", aot_res.exit_code));
    }
    let tail: [u8; 8] = aot_res
        .stdout
        .get(aot_res.stdout.len() - 8..)
        .and_then(|s| s.try_into().ok())
        .ok_or_else(|| "missing 10k output".to_owned())?;
    let elapsed_ns = i64::from_le_bytes(tail);
    if elapsed_ns < 0 {
        let _ = fs::remove_file(&exe);
        return Err(format!("negative elapsed_ns={elapsed_ns}"));
    }
    eprintln!(
        "[vdso-bench] 10,000 SysClockGettime(CLOCK_MONOTONIC) calls: {} ns ({:.2} ns/call)",
        elapsed_ns,
        (elapsed_ns as f64) / 10_000.0
    );

    if has_strace() || has_cc() {
        let (syscalls, total) = count_kernel_clock_gettime_syscalls(&exe, &[], false)?;
        let _ = fs::remove_file(&exe);
        if total == 0 {
            return Err("syscall tracer observed 0 total syscalls (expected >= 1)".to_owned());
        }
        if syscalls != 0 {
            return Err(format!(
                "expected 0 kernel clock_gettime syscalls via vDSO, observed {syscalls} (total={total})"
            ));
        }
    } else {
        let _ = fs::remove_file(&exe);
    }
    Ok(())
}

/// 4a. `SysClockGettime` inside a spawned worker thread (`TaskSpawn` + `TaskJoin`), verifying
///     correct timestamps and propagation of `SC_VDSO_CLOCK_GETTIME_OFF` (`0` syscalls under `strace -f`).
#[test]
fn vdso_clock_propagates_to_spawned_worker_task() -> Result<(), String> {
    let src = r#"
cap CLOCK|TASK|DIVERGE
proof 1 rule=loop_bound target=0 lo=0 hi=2005 witness=0
proof 2 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 3 rule=func_sig target=1 lo=0 hi=0 witness=i64
node $w_fn = Func i64x1 a=0 b=0
node $iters = LocalGet i64x1 a=0 b=0
node $c0 = ConstI64 i64x1 const_i64=0
node $c1 = ConstI64 i64x1 const_i64=1
node $t0 = SysClockGettime i64x1 a=$c1 b=0
node $p_set = LocalSet i64x1 a=1 b=$t0
node $i_set = LocalSet i64x1 a=2 b=$c0
node $bad_set = LocalSet i64x1 a=3 b=$c0
node $blk = Block i64x1 a=0 b=0
node $lp = Loop i64x1 a=0 b=0
node $i = LocalGet i64x1 a=2 b=0
node $done = CmpEq maskx1 a=$i b=$iters
node $br = BrIf i64x1 a=$done b=1
node $now = SysClockGettime i64x1 a=$c1 b=0
node $prev = LocalGet i64x1 a=1 b=0
node $reg = CmpLt maskx1 a=$now b=$prev
node $reg_i = Cast i64x1 a=$reg
node $bad = LocalGet i64x1 a=3 b=0
node $bad_n = Add i64x1 a=$bad b=$reg_i
node $bad_w = LocalSet i64x1 a=3 b=$bad_n
node $p_w = LocalSet i64x1 a=1 b=$now
node $i_n = Add i64x1 a=$i b=$c1
node $i_w = LocalSet i64x1 a=2 b=$i_n
node $back = Br i64x1 a=0 b=0
node $lp_end = End i64x1 a=0 b=0
node $blk_end = End i64x1 a=0 b=0
node $t_end = LocalGet i64x1 a=1 b=0
node $bad_f = LocalGet i64x1 a=3 b=0
node $no_reg = CmpEq maskx1 a=$bad_f b=$c0
node $end_lt = CmpLt maskx1 a=$t_end b=$t0
node $mono_ok = MaskNot maskx1 a=$end_lt b=0
node $both = MaskAnd maskx1 a=$no_reg b=$mono_ok
node $res = Cast i64x1 a=$both
node $w_ret = Return i64x1 a=$res b=0
node $w_end = End i64x1 a=0 b=0
node $m_fn = Func i64x1 a=1 b=0
node $n = ConstI64 i64x1 const_i64=2000
node $tid = TaskSpawn i64x1 a=0 b=$n c=none
node $j = TaskJoin i64x1 a=$tid b=0
node $m_ret = Return i64x1 a=$j b=0
node $m_end = End i64x1 a=0 b=0
output $m_fn
"#;
    let prog = assemble_rul(src).map_err(|e| format!("assemble worker: {e}"))?;
    verify_program(&prog).map_err(|e| format!("verify worker: {e}"))?;
    let (t0, aot) = run_tier0_and_aot_i64(&prog, "worker_clock")?;
    if t0 != 1 || aot != 1 {
        return Err(format!("worker clock mismatch: Tier0={t0}, AOT={aot}"));
    }

    #[cfg(target_os = "linux")]
    if has_strace() || has_cc() {
        let exe = tmp_path("worker_strace", "");
        compile_rl_to_executable(&prog, &exe).map_err(|e| format!("compile worker: {e}"))?;
        let (syscalls, total) = count_kernel_clock_gettime_syscalls(&exe, &[], true)?;
        let _ = fs::remove_file(&exe);
        if total == 0 {
            return Err("worker syscall tracer observed 0 total syscalls".to_owned());
        }
        if syscalls != 0 {
            return Err(format!(
                "expected 0 clock_gettime syscalls in parent+worker, got {syscalls}"
            ));
        }
    }

    // Also exercise the dynamic `pthread_create` worker path (triggered when `CAP_FFI` is present).
    #[cfg(target_os = "linux")]
    {
        let ffi_worker_src = r#"
cap CLOCK|TASK|FFI|DIVERGE
ffi 0 lib="libm.so.6" sym="sin" params=f64 ret=f64
proof 1 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 2 rule=func_sig target=1 lo=0 hi=0 witness=i64
node $w_fn = Func i64x1 a=0 b=0
node $c1 = ConstI64 i64x1 const_i64=1
node $t1 = SysClockGettime i64x1 a=$c1 b=0
node $t2 = SysClockGettime i64x1 a=$c1 b=0
node $t2_lt = CmpLt maskx1 a=$t2 b=$t1
node $ok = MaskNot maskx1 a=$t2_lt b=0
node $res = Cast i64x1 a=$ok
node $w_ret = Return i64x1 a=$res b=0
node $w_end = End i64x1 a=0 b=0
node $m_fn = Func i64x1 a=1 b=0
node $z = ConstF64 f64x1 const=0.0
node $sv = FfiCall f64x1 a=0 b=$z c=none d=none
node $tid = TaskSpawn i64x1 a=0 b=none c=none
node $j = TaskJoin i64x1 a=$tid b=0
node $m_ret = Return i64x1 a=$j b=0
node $m_end = End i64x1 a=0 b=0
output $m_fn
"#;
        let ffi_prog =
            assemble_rul(ffi_worker_src).map_err(|e| format!("assemble ffi worker: {e}"))?;
        verify_program(&ffi_prog).map_err(|e| format!("verify ffi worker: {e}"))?;
        let exe = tmp_path("worker_pthread", "");
        compile_rl_to_executable(&ffi_prog, &exe)
            .map_err(|e| format!("compile ffi worker: {e}"))?;
        let aot_res = run_compiled_executable_with_io(&exe, &[], &[], None)
            .map_err(|e| format!("run ffi worker: {e}"))?;
        let syscalls = if has_strace() || has_cc() {
            count_kernel_clock_gettime_syscalls(&exe, &[], true)?.0
        } else {
            0
        };
        let _ = fs::remove_file(&exe);
        if aot_res.exit_code != 0 || aot_res.stdout.len() < 8 {
            return Err(format!("ffi worker failed: exit={}", aot_res.exit_code));
        }
        let tail: [u8; 8] = aot_res
            .stdout
            .get(aot_res.stdout.len() - 8..)
            .and_then(|s| s.try_into().ok())
            .ok_or_else(|| "missing ffi worker output".to_owned())?;
        if i64::from_le_bytes(tail) != 1 {
            return Err(format!(
                "ffi worker clock check failed: got {}",
                i64::from_le_bytes(tail)
            ));
        }
        if syscalls != 0 {
            return Err(format!(
                "expected 0 clock_gettime syscalls in pthread worker, got {syscalls}"
            ));
        }
    }
    Ok(())
}

/// 4b. `SysClockGettime` inside an `rlfx` `ET_DYN` shared library (where `SC_VDSO_CLOCK_GETTIME_OFF == 0`
///     and `SC_INIT_RSP_OFF` points to `SC_SHARED_ZERO_ARGC_OFF`) falls back cleanly to the kernel syscall
///     without crashing on both `x86_64` and `AArch64`.
#[test]
fn vdso_clock_rlfx_shared_lib_fallback_clean() -> Result<(), String> {
    let src = r#"
cap CLOCK
c_export 0 func=0 sym="rul_clock_probe" params=i64 ret=i64
proof 1 rule=func_sig target=0 lo=1 hi=i64 witness=i64
node $fn = Func i64x1 a=0 b=0
node $cid = LocalGet i64x1 a=0 b=0
node $t = SysClockGettime i64x1 a=$cid b=0
node $ret = Return i64x1 a=$t b=0
node $end = End i64x1 a=0 b=0
output $fn
"#;
    let prog = assemble_rul(src).map_err(|e| format!("assemble rlfx: {e}"))?;
    verify_shared_library(&prog).map_err(|e| format!("verify rlfx: {e}"))?;

    // Cross-compile ET_DYN shared library for both Linux x86_64 and Linux AArch64.
    for target in [AotTarget::X86_64Linux, AotTarget::AArch64Linux] {
        let so_path = tmp_path("rlfx", ".so");
        let res = compile_shared_lib_elf64_for_target(&prog, &so_path, target);
        let _ = fs::remove_file(&so_path);
        res.map_err(|e| format!("compile rlfx {target:?}: {e}"))?;
    }

    #[cfg(target_os = "linux")]
    if has_cc() {
        let so_path = tmp_path("rlfx_run", ".so");
        let c_path = tmp_path("rlfx_host", ".c");
        let bin_path = tmp_path("rlfx_host", "");
        compile_shared_lib_elf64_for_target(&prog, &so_path, AotTarget::host())
            .map_err(|e| format!("compile host rlfx: {e}"))?;
        let c_src = r#"
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
typedef struct { uint32_t status; uint32_t reserved; uint64_t bits; } rul_abi_result_t;
typedef rul_abi_result_t (*probe_fn)(int64_t);
int main(int argc, char **argv) {
    if (argc < 2) return 2;
    void *h = dlopen(argv[1], RTLD_NOW);
    if (!h) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 3; }
    probe_fn f = (probe_fn)dlsym(h, "rul_clock_probe");
    if (!f) { fprintf(stderr, "dlsym: %s\n", dlerror()); return 4; }
    rul_abi_result_t rt = f(0);
    if (rt.status != 0 || rt.reserved != 0 || (int64_t)rt.bits <= 1577836800000000000LL) return 5;
    rul_abi_result_t m1 = f(1);
    if (m1.status != 0 || m1.reserved != 0 || (int64_t)m1.bits < 0) return 6;
    rul_abi_result_t m2 = f(1);
    if (m2.status != 0 || m2.reserved != 0 || (int64_t)m2.bits < (int64_t)m1.bits) return 7;
    rul_abi_result_t err = f(2);
    if (err.status != 0 || err.reserved != 0 || (int64_t)err.bits != -22) return 8;
    dlclose(h);
    return 0;
}
"#;
        fs::write(&c_path, c_src).map_err(|e| format!("write c: {e}"))?;
        let cc_out = Command::new("cc")
            .args(["-O2", "-o"])
            .arg(&bin_path)
            .arg(&c_path)
            .arg("-ldl")
            .output()
            .map_err(|e| format!("cc spawn: {e}"))?;
        let _ = fs::remove_file(&c_path);
        if !cc_out.status.success() {
            let _ = fs::remove_file(&so_path);
            return Err(format!(
                "cc failed: {}",
                String::from_utf8_lossy(&cc_out.stderr)
            ));
        }
        // Positive control: rlfx shared library keeps `SC_VDSO_CLOCK_GETTIME_OFF == 0` and
        // MUST fall back to kernel `SYS_clock_gettime` (>= 3 syscalls for f(0), f(1), f(1)).
        let (fallback_syscalls, _) =
            count_kernel_clock_gettime_syscalls(&bin_path, &[so_path.as_path()], false)?;
        let _ = fs::remove_file(&bin_path);
        let _ = fs::remove_file(&so_path);
        if fallback_syscalls < 3 {
            return Err(format!(
                "expected >= 3 kernel clock_gettime fallback syscalls in rlfx shared lib, got {fallback_syscalls}"
            ));
        }
    }
    Ok(())
}

/// 5a. Disassembly & cross-target codegen validation on Linux `x86_64`, Linux `AArch64`,
///     macOS `AArch64`, and Windows `x86_64` (`0` `<unknown>`/`udf` instructions, presence of
///     both vDSO fast path and kernel syscall fallback).
#[test]
fn vdso_clock_codegen_disasm_x86_64_and_aarch64_and_cross_targets() -> Result<(), String> {
    let src = r#"
cap CLOCK
proof 1 rule=func_sig target=0 lo=0 hi=0 witness=i64
node $fn = Func i64x1 a=0 b=0
node $c1 = ConstI64 i64x1 const_i64=1
node $t = SysClockGettime i64x1 a=$c1 b=0
node $ret = Return i64x1 a=$t b=0
node $end = End i64x1 a=0 b=0
output $fn
"#;
    let prog = assemble_rul(src).map_err(|e| format!("assemble disasm: {e}"))?;
    verify_program(&prog).map_err(|e| format!("verify disasm: {e}"))?;

    let (x86_elf, _) = compile_to_elf64_bytes_for_target(&prog, AotTarget::X86_64Linux)
        .map_err(|e| format!("x86_64 compile: {e}"))?;
    let (a64_elf, _) = compile_to_elf64_bytes_for_target(&prog, AotTarget::AArch64Linux)
        .map_err(|e| format!("aarch64 compile: {e}"))?;
    // Ensure non-Linux targets remain unaffected and compile cleanly.
    let _ = compile_to_elf64_bytes_for_target(&prog, AotTarget::AArch64Macos)
        .map_err(|e| format!("macos compile: {e}"))?;
    let _ = compile_to_elf64_bytes_for_target(&prog, AotTarget::X86_64Windows)
        .map_err(|e| format!("windows compile: {e}"))?;

    if !has_llvm_objdump() {
        return Ok(());
    }

    // Check x86_64 disassembly.
    let x86_entry_bytes: [u8; 8] = x86_elf
        .get(24..32)
        .and_then(|s| s.try_into().ok())
        .ok_or_else(|| "x86_64 ELF too short".to_owned())?;
    let x86_entry = u64::from_le_bytes(x86_entry_bytes);
    let x86_path = tmp_path("dis_x86", ".elf");
    fs::write(&x86_path, &x86_elf).map_err(|e| format!("write x86: {e}"))?;
    let x86_out = Command::new("llvm-objdump")
        .args(["--arch=x86_64", "-d"])
        .arg(format!("--start-address={x86_entry:#x}"))
        .arg(&x86_path)
        .output();
    let _ = fs::remove_file(&x86_path);
    let x86_out = x86_out.map_err(|e| format!("objdump x86: {e}"))?;
    if !x86_out.status.success() {
        return Err(format!(
            "objdump x86 failed: {}",
            String::from_utf8_lossy(&x86_out.stderr)
        ));
    }
    let x86_dis = String::from_utf8_lossy(&x86_out.stdout);
    if x86_dis.contains("<unknown>") || x86_dis.contains("ud2") {
        return Err("x86_64 vDSO disassembly contains invalid instruction".to_owned());
    }
    if !x86_dis.contains("callq\t*%rax") && !x86_dis.contains("callq *%rax") {
        return Err("x86_64 disassembly missing indirect vDSO `callq *%rax`".to_owned());
    }
    if !x86_dis.contains("$0xe4, %eax") || !x86_dis.contains("syscall") {
        return Err("x86_64 disassembly missing SYS_clock_gettime (228) fallback".to_owned());
    }
    if !x86_dis.contains("$0x464c457f") {
        return Err("x86_64 disassembly missing ELF magic check in vDSO resolver".to_owned());
    }

    // Check AArch64 disassembly.
    let a64_path = tmp_path("dis_a64", ".elf");
    fs::write(&a64_path, &a64_elf).map_err(|e| format!("write a64: {e}"))?;
    let a64_out = Command::new("llvm-objdump")
        .args(["--arch=aarch64", "-d"])
        .arg(&a64_path)
        .output();
    let _ = fs::remove_file(&a64_path);
    let a64_out = a64_out.map_err(|e| format!("objdump a64: {e}"))?;
    if !a64_out.status.success() {
        return Err(format!(
            "objdump a64 failed: {}",
            String::from_utf8_lossy(&a64_out.stderr)
        ));
    }
    let a64_dis = String::from_utf8_lossy(&a64_out.stdout);
    if a64_dis.contains("<unknown>") || a64_dis.contains("udf") {
        return Err("AArch64 vDSO disassembly contains <unknown> or udf".to_owned());
    }
    if !a64_dis.contains("blr\tx16") && !a64_dis.contains("blr x16") {
        return Err("AArch64 disassembly missing indirect vDSO `blr x16`".to_owned());
    }
    if !a64_dis.contains("#0x71") || !a64_dis.contains("svc\t#0") && !a64_dis.contains("svc #0") {
        return Err("AArch64 disassembly missing SYS_clock_gettime (113) fallback".to_owned());
    }
    Ok(())
}

/// 5b. Direct execution of the emitted vDSO resolver machine code (native `x86_64` on x86_64 Linux,
///     native `AArch64` on ARM64 Linux) against 15+ fail-safe edge cases:
///     `init_rsp == NULL`, `SC_SHARED_ZERO_ARGC_OFF`, missing `AT_SYSINFO_EHDR`, null `ehdr`,
///     corrupt magic, ELF32 class, invalid `e_phentsize`/`e_phnum`, missing `PT_DYNAMIC`,
///     relative `DT_STRTAB`/`DT_SYMTAB` + `DT_HASH`, already-relocated absolute `DT_STRTAB`/`DT_SYMTAB`
///     with non-zero `PT_LOAD.p_vaddr`, `DT_GNU_HASH`-only vDSO, prefix-colliding non-matching symbol,
///     corrupt oversized `DT_HASH.nchain`, AND the live host kernel `[vdso]` via `getauxval(AT_SYSINFO_EHDR)`.
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[test]
fn vdso_resolver_machine_code_failsafe_and_synthetic_elf_cases() -> Result<(), String> {
    if !has_cc() {
        return Ok(());
    }
    let probe_bytes = if cfg!(target_arch = "x86_64") {
        test_build_x86_64_vdso_resolver_probe().map_err(|e| format!("build x86 probe: {e}"))?
    } else {
        test_build_aarch64_vdso_resolver_probe().map_err(|e| format!("build a64 probe: {e}"))?
    };

    let code_path = tmp_path("resolver_probe", ".bin");
    let c_path = tmp_path("resolver_probe", ".c");
    let bin_path = tmp_path("resolver_probe", "");
    fs::write(&code_path, &probe_bytes).map_err(|e| format!("write probe bin: {e}"))?;

    let target_sym = if cfg!(target_arch = "x86_64") {
        "__vdso_clock_gettime"
    } else {
        "__kernel_clock_gettime"
    };
    let zero_argc_off = SC_SHARED_ZERO_ARGC_OFF;

    let c_src = format!(
        r#"
#include <elf.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/auxv.h>
#include <sys/mman.h>
#include <time.h>

typedef uint64_t (*probe_fn)(void *meta, void *init_rsp);
typedef int (*vdso_clock_fn)(clockid_t, struct timespec *);

static void fill_base_ehdr(uint8_t *buf, uint16_t phnum) {{
    memset(buf, 0, 4096);
    Elf64_Ehdr *e = (Elf64_Ehdr *)buf;
    e->e_ident[0] = 0x7f;
    e->e_ident[1] = 'E';
    e->e_ident[2] = 'L';
    e->e_ident[3] = 'F';
    e->e_ident[4] = ELFCLASS64;
    e->e_ident[5] = ELFDATA2LSB;
    e->e_ident[6] = EV_CURRENT;
    e->e_type = ET_DYN;
    e->e_ehsize = sizeof(Elf64_Ehdr);
    e->e_phoff = sizeof(Elf64_Ehdr);
    e->e_phentsize = sizeof(Elf64_Phdr);
    e->e_phnum = phnum;
}}

// Builds a synthetic ELF64 vDSO in a 4 KiB buffer.
// mode 0: relative DT_*, DT_HASH, pt_load_vaddr = 0
// mode 1: absolute DT_*, DT_HASH, pt_load_vaddr = 0xffffffffff700000ULL
// mode 2: relative DT_*, DT_GNU_HASH ONLY (no DT_HASH)
// mode 3: prefix-colliding symbol name (must NOT match -> returns 0)
// mode 4: corrupt DT_HASH with nchain = 0x7fffffff (bounded -> returns 0)
static uint64_t build_synthetic_vdso(uint8_t *buf, int mode) {{
    fill_base_ehdr(buf, 2);
    uint64_t base = (uint64_t)(uintptr_t)buf;
    uint64_t load_vaddr = (mode == 1) ? 0xffffffffff700000ULL : 0ULL;
    uint64_t sym_off = 0x900;

    Elf64_Phdr *ph = (Elf64_Phdr *)(buf + sizeof(Elf64_Ehdr));
    ph[0].p_type = PT_LOAD;
    ph[0].p_offset = 0;
    ph[0].p_vaddr = load_vaddr;
    ph[0].p_filesz = 0x1000;
    ph[0].p_memsz = 0x1000;

    uint64_t dyn_off = 0x200;
    uint64_t str_off = 0x400;
    uint64_t sym_tab_off = 0x500;
    uint64_t hash_off = 0x600;
    uint64_t gnuhash_off = 0x700;

    ph[1].p_type = PT_DYNAMIC;
    ph[1].p_offset = dyn_off;
    ph[1].p_vaddr = load_vaddr + dyn_off;
    ph[1].p_filesz = 0x100;
    ph[1].p_memsz = 0x100;

    // Populate .dynstr
    char *str = (char *)(buf + str_off);
    str[0] = '\0';
    const char *other = "__vdso_time";
    strcpy(str + 1, other);
    uint32_t target_str_idx = (uint32_t)(1 + strlen(other) + 1);
    if (mode == 3) {{
        strcpy(str + target_str_idx, "{target_sym}_extra");
    }} else {{
        strcpy(str + target_str_idx, "{target_sym}");
    }}

    // Populate .dynsym (3 entries: UNDEF, other, target)
    Elf64_Sym *syms = (Elf64_Sym *)(buf + sym_tab_off);
    syms[1].st_name = 1;
    syms[1].st_info = ELF64_ST_INFO(STB_GLOBAL, STT_FUNC);
    syms[1].st_shndx = 1;
    syms[1].st_value = load_vaddr + 0x800;

    syms[2].st_name = target_str_idx;
    syms[2].st_info = ELF64_ST_INFO(STB_GLOBAL, STT_FUNC);
    syms[2].st_shndx = 1;
    syms[2].st_value = load_vaddr + sym_off;

    // Populate DT_HASH
    uint32_t *h = (uint32_t *)(buf + hash_off);
    h[0] = 1; // nbucket
    h[1] = (mode == 4) ? 0x7fffffffU : 3U; // nchain

    // Populate DT_GNU_HASH: nbuckets=2, symoffset=1, bloom_size=1, bloom_shift=0
    uint32_t *gh = (uint32_t *)(buf + gnuhash_off);
    gh[0] = 2; // nbuckets
    gh[1] = 1; // symoffset
    gh[2] = 1; // bloom_size
    gh[3] = 0; // bloom_shift
    // bloom[0] (8 bytes) at +16
    uint64_t *bloom = (uint64_t *)(buf + gnuhash_off + 16);
    bloom[0] = 0xffffffffffffffffULL;
    // buckets[2] at +24
    uint32_t *buckets = (uint32_t *)(buf + gnuhash_off + 24);
    buckets[0] = 1;
    buckets[1] = 2;
    // chains[2] at +32 (for sym 1 and sym 2, LSB=1 terminates chain)
    uint32_t *chains = (uint32_t *)(buf + gnuhash_off + 32);
    chains[0] = 0x12345671U;
    chains[1] = 0xabcdef01U;

    uint64_t d_base = (mode == 1) ? base : load_vaddr;
    Elf64_Dyn *dyn = (Elf64_Dyn *)(buf + dyn_off);
    int di = 0;
    dyn[di].d_tag = DT_STRTAB; dyn[di++].d_un.d_ptr = d_base + str_off;
    dyn[di].d_tag = DT_SYMTAB; dyn[di++].d_un.d_ptr = d_base + sym_tab_off;
    dyn[di].d_tag = DT_SYMENT; dyn[di++].d_un.d_val = sizeof(Elf64_Sym);
    if (mode == 2) {{
        dyn[di].d_tag = DT_GNU_HASH; dyn[di++].d_un.d_ptr = d_base + gnuhash_off;
    }} else {{
        dyn[di].d_tag = DT_HASH; dyn[di++].d_un.d_ptr = d_base + hash_off;
    }}
    dyn[di].d_tag = DT_NULL; dyn[di++].d_un.d_val = 0;

    return base + sym_off;
}}

int main(int argc, char **argv) {{
    if (argc < 2) return 2;
    FILE *fp = fopen(argv[1], "rb");
    if (!fp) return 3;
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (sz <= 0 || sz > 65536) return 4;
    void *exec_mem = mmap(NULL, 65536, PROT_READ | PROT_WRITE | PROT_EXEC,
                          MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (exec_mem == MAP_FAILED) return 5;
    if (fread(exec_mem, 1, (size_t)sz, fp) != (size_t)sz) return 6;
    fclose(fp);
    __builtin___clear_cache((char *)exec_mem, (char *)exec_mem + sz);
    probe_fn probe = (probe_fn)exec_mem;

    uint8_t meta[4096];
    memset(meta, 0, sizeof(meta));

    // Case 1: init_rsp == NULL
    if (probe(meta, NULL) != 0) {{ fprintf(stderr, "fail case 1\n"); return 11; }}
    // Case 2: init_rsp == &meta[SC_SHARED_ZERO_ARGC_OFF]
    if (probe(meta, meta + {zero_argc_off}) != 0) {{ fprintf(stderr, "fail case 2\n"); return 12; }}
    // Case 3: huge argc
    uint64_t bad_argc[4] = {{ 0x200000ULL, 0, 0, 0 }};
    if (probe(meta, bad_argc) != 0) {{ fprintf(stderr, "fail case 3\n"); return 13; }}
    // Case 4: argv[argc] != NULL
    uint64_t bad_argv[4] = {{ 0, 0x1234, 0, 0 }};
    if (probe(meta, bad_argv) != 0) {{ fprintf(stderr, "fail case 4\n"); return 14; }}
    // Case 5: no AT_SYSINFO_EHDR
    uint64_t no_aux[8] = {{ 0, 0, 0, AT_PAGESZ, 4096, AT_NULL, 0, 0 }};
    if (probe(meta, no_aux) != 0) {{ fprintf(stderr, "fail case 5\n"); return 15; }}
    // Case 6: AT_SYSINFO_EHDR == 0
    uint64_t zero_ehdr[8] = {{ 0, 0, 0, AT_SYSINFO_EHDR, 0, AT_NULL, 0, 0 }};
    if (probe(meta, zero_ehdr) != 0) {{ fprintf(stderr, "fail case 6\n"); return 16; }}

    uint8_t *fake = mmap(NULL, 4096, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (fake == MAP_FAILED) return 7;
    uint64_t stack_with_fake[10] = {{
        1, (uint64_t)(uintptr_t)"prog", 0,
        (uint64_t)(uintptr_t)"A=B", 0,
        AT_PAGESZ, 4096,
        AT_SYSINFO_EHDR, (uint64_t)(uintptr_t)fake,
        AT_NULL
    }};

    // Case 7: corrupt magic
    memset(fake, 0, 4096);
    memcpy(fake, "NOPE", 4);
    if (probe(meta, stack_with_fake) != 0) {{ fprintf(stderr, "fail case 7\n"); return 17; }}

    // Case 8: ELFCLASS32 instead of ELFCLASS64
    fill_base_ehdr(fake, 2);
    fake[4] = ELFCLASS32;
    if (probe(meta, stack_with_fake) != 0) {{ fprintf(stderr, "fail case 8\n"); return 18; }}

    // Case 9: bad e_phentsize / e_phnum == 0 / e_phnum > 64
    fill_base_ehdr(fake, 2);
    ((Elf64_Ehdr *)fake)->e_phentsize = 32;
    if (probe(meta, stack_with_fake) != 0) {{ fprintf(stderr, "fail case 9a\n"); return 19; }}
    fill_base_ehdr(fake, 0);
    if (probe(meta, stack_with_fake) != 0) {{ fprintf(stderr, "fail case 9b\n"); return 20; }}
    fill_base_ehdr(fake, 99);
    if (probe(meta, stack_with_fake) != 0) {{ fprintf(stderr, "fail case 9c\n"); return 21; }}

    // Case 10: missing PT_DYNAMIC
    fill_base_ehdr(fake, 1);
    Elf64_Phdr *ph_only = (Elf64_Phdr *)(fake + sizeof(Elf64_Ehdr));
    ph_only[0].p_type = PT_LOAD;
    ph_only[0].p_memsz = 4096;
    if (probe(meta, stack_with_fake) != 0) {{ fprintf(stderr, "fail case 10\n"); return 22; }}

    // Case 11: valid synthetic ELF64 vDSO (relative DT_*, DT_HASH)
    uint64_t expect11 = build_synthetic_vdso(fake, 0);
    uint64_t got11 = probe(meta, stack_with_fake);
    if (got11 != expect11) {{ fprintf(stderr, "fail case 11: got=%#lx expect=%#lx\n", got11, expect11); return 23; }}

    // Case 12: valid synthetic ELF64 vDSO (absolute DT_*, non-zero PT_LOAD.p_vaddr)
    uint64_t expect12 = build_synthetic_vdso(fake, 1);
    uint64_t got12 = probe(meta, stack_with_fake);
    if (got12 != expect12) {{ fprintf(stderr, "fail case 12: got=%#lx expect=%#lx\n", got12, expect12); return 24; }}

    // Case 13: valid synthetic ELF64 vDSO (DT_GNU_HASH only, no DT_HASH)
    uint64_t expect13 = build_synthetic_vdso(fake, 2);
    uint64_t got13 = probe(meta, stack_with_fake);
    if (got13 != expect13) {{ fprintf(stderr, "fail case 13: got=%#lx expect=%#lx\n", got13, expect13); return 25; }}

    // Case 14: prefix-colliding symbol must NOT match
    (void)build_synthetic_vdso(fake, 3);
    if (probe(meta, stack_with_fake) != 0) {{ fprintf(stderr, "fail case 14\n"); return 26; }}

    // Case 15: corrupt oversized DT_HASH.nchain (bounded, no crash, still resolves or returns safely)
    (void)build_synthetic_vdso(fake, 4);
    // Symbol 2 is still at index 2 (valid), so test with prefix-colliding name + huge nchain -> must hit ehdr_end bound and return 0!
    char *str4 = (char *)(fake + 0x400 + 1 + strlen("__vdso_time") + 1);
    str4[0] = 'X';
    if (probe(meta, stack_with_fake) != 0) {{ fprintf(stderr, "fail case 15\n"); return 27; }}

    // Case 16: live host kernel vDSO via getauxval(AT_SYSINFO_EHDR)
    unsigned long real_ehdr = getauxval(AT_SYSINFO_EHDR);
    if (real_ehdr != 0) {{
        uint64_t live_stack[8] = {{ 0, 0, 0, AT_SYSINFO_EHDR, (uint64_t)real_ehdr, AT_NULL, 0, 0 }};
        uint64_t fn_ptr = probe(meta, live_stack);
        if (fn_ptr == 0) {{ fprintf(stderr, "fail case 16: live kernel vDSO returned 0\n"); return 28; }}
        vdso_clock_fn clk = (vdso_clock_fn)(uintptr_t)fn_ptr;
        struct timespec ts = {{0, 0}};
        int rc = clk(CLOCK_MONOTONIC, &ts);
        if (rc != 0 || ts.tv_sec < 0 || ts.tv_nsec < 0 || ts.tv_nsec >= 1000000000L) {{
            fprintf(stderr, "fail case 16: live vDSO call rc=%d sec=%ld nsec=%ld\n", rc, (long)ts.tv_sec, (long)ts.tv_nsec);
            return 29;
        }}
    }}

    munmap(fake, 4096);
    munmap(exec_mem, 65536);
    return 0;
}}
"#
    );

    fs::write(&c_path, c_src).map_err(|e| format!("write probe c: {e}"))?;
    let cc_out = Command::new("cc")
        .args(["-O2", "-o"])
        .arg(&bin_path)
        .arg(&c_path)
        .output()
        .map_err(|e| format!("cc spawn: {e}"))?;
    let _ = fs::remove_file(&c_path);
    if !cc_out.status.success() {
        let _ = fs::remove_file(&code_path);
        return Err(format!(
            "cc probe failed: {}",
            String::from_utf8_lossy(&cc_out.stderr)
        ));
    }
    let mut run_cmd = Command::new(&bin_path);
    run_cmd.arg(&code_path);
    let run_out = crate::test_exec_retry::output_retry_etxtbsy(&mut run_cmd)
        .map_err(|e| format!("run probe: {e}"))?;
    let _ = fs::remove_file(&bin_path);
    let _ = fs::remove_file(&code_path);
    if !run_out.status.success() {
        return Err(format!(
            "vdso resolver probe failed (exit {:?}): {}",
            run_out.status.code(),
            String::from_utf8_lossy(&run_out.stderr)
        ));
    }
    Ok(())
}
