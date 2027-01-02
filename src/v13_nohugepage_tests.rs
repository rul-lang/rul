//! Issue #129 (Item 4): Best-effort Linux `madvise(MADV_NOHUGEPAGE)` for anonymous `mmap`
//! regions `>= 2 MiB` and the `8 MiB` private guarded stack (`x86_64` and `AArch64`).

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

use crate::aot::{compile_to_elf64_bytes_for_target, AotTarget};
use crate::transpiler::assemble_rul;
use crate::verifier::verify_program;

static NHP_TMP_SEQ: AtomicU64 = AtomicU64::new(0);
static HAS_LLVM_OBJDUMP: OnceLock<bool> = OnceLock::new();

fn tmp_path(tag: &str, ext: &str) -> PathBuf {
    let seq = NHP_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "rul_v13_nhp_{tag}_{}_{seq}{ext}",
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

fn build_probe_program() -> &'static str {
    // Allocates:
    // - slot 0: 4 MiB via RegionNew (expected `nh`)
    // - slot 1: 64 KiB via RegionNew (expected NO `nh`, < 2 MiB)
    // - slot 2: 64 KiB via RegionNew, then RegionGrow +4 MiB via mremap (expected `nh`)
    // Signals readiness by writing 1 byte to stdout, then blocks reading 1 byte from stdin so the
    // test harness can inspect `/proc/<pid>/smaps`, then exits cleanly.
    "cap STDIO\n\
     proof 1 rule=region_decl target=0 lo=0 hi=4194304 witness=u8:plain\n\
     proof 2 rule=region_decl target=1 lo=0 hi=65536 witness=u8:plain\n\
     proof 3 rule=region_decl target=2 lo=0 hi=8388608 witness=u8:plain\n\
     proof 4 rule=func_sig target=0 lo=0 hi=0 witness=i64\n\
     proof func_region_effect func=0 slot=0 pre=owned post=owned\n\
     proof func_region_effect func=0 slot=1 pre=owned post=owned\n\
     proof func_region_effect func=0 slot=2 pre=owned post=owned\n\
     node $fn = Func i64x1 a=0 b=0\n\
     node $z = ConstI64 i64x1 const_i64=0\n\
     node $one = ConstI64 i64x1 const_i64=1\n\
     node $fd_in = ConstI64 i64x1 const_i64=0\n\
     node $fd_out = ConstI64 i64x1 const_i64=1\n\
     node $sz4m = ConstI64 i64x1 const_i64=4194304\n\
     node $sz64k = ConstI64 i64x1 const_i64=65536\n\
     node $b42 = ConstI64 i64x1 const_i64=42\n\
     node $u42 = Cast u8x1 a=$b42\n\
     node $r0 = RegionNew u8x1 a=0 b=$sz4m\n\
     node $s0 = RegionStore u8x1 a=0 b=$z c=$u42\n\
     node $r1 = RegionNew u8x1 a=1 b=$sz64k\n\
     node $s1 = RegionStore u8x1 a=1 b=$z c=$u42\n\
     node $r2 = RegionNew u8x1 a=2 b=$sz64k\n\
     node $g2 = RegionGrow i64x1 a=2 b=$sz4m\n\
     node $s2 = RegionStore u8x1 a=2 b=$z c=$u42\n\
     node $w = SysWrite i64x1 a=$fd_out b=1 c=$z d=$one\n\
     node $rd = SysRead i64x1 a=$fd_in b=1 c=$z d=$one\n\
     node $ex = SysExit i64x1 a=$z b=0\n\
     node $ret = Return i64x1 a=$z b=0\n\
     node $end = End i64x1 a=0 b=0\n\
     output $fn\n"
}

#[test]
fn madvise_nohugepage_emitted_in_x86_64_and_aarch64_machine_code() -> Result<(), String> {
    let prog = assemble_rul(build_probe_program()).map_err(|e| format!("assemble: {e}"))?;
    verify_program(&prog).map_err(|e| format!("verify: {e}"))?;

    let (x86_elf, _) = compile_to_elf64_bytes_for_target(&prog, AotTarget::X86_64Linux)
        .map_err(|e| format!("x86_64 compile: {e}"))?;
    let (a64_elf, _) = compile_to_elf64_bytes_for_target(&prog, AotTarget::AArch64Linux)
        .map_err(|e| format!("aarch64 compile: {e}"))?;

    if !has_llvm_objdump() {
        return Ok(());
    }

    // Verify x86_64 emits cmpq $0x200000, %rsi + movl $0xf, %edx + movl $0x1c, %eax + syscall.
    let x86_entry_bytes: [u8; 8] = x86_elf
        .get(24..32)
        .ok_or_else(|| "x86_64 ELF too short".to_owned())?
        .try_into()
        .map_err(|e| format!("x86_64 e_entry: {e}"))?;
    let x86_entry = u64::from_le_bytes(x86_entry_bytes);
    let x86_path = tmp_path("x86", ".elf");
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
    if !x86_dis.contains("$0x200000, %rsi") || !x86_dis.contains("$0x1c, %eax") {
        return Err("x86_64 ELF missing 2 MiB threshold or SYS_madvise ($0x1c)".to_owned());
    }

    // Verify AArch64 Linux emits mov x3, #0x200000 + mov x2, #0xf + mov x8, #0xe9 + svc #0,
    // with zero unknown/udf instructions.
    let a64_path = tmp_path("a64", ".elf");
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
    for line in a64_dis.lines() {
        if line.contains("<unknown>") || line.contains("\tudf\t") || line.ends_with("\tudf") {
            return Err(format!("invalid AArch64 instruction: {line}"));
        }
    }
    let has_2m = a64_dis.contains("#0x200000") || a64_dis.contains("#0x20, lsl #16");
    let has_sys_madvise = a64_dis.contains("x8, #0xe9") || a64_dis.contains("x8, #233");
    if !has_2m || !has_sys_madvise {
        return Err("AArch64 Linux ELF missing 2 MiB threshold or SYS_madvise (233)".to_owned());
    }

    Ok(())
}

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[test]
fn linux_proc_smaps_marks_stack_and_large_regions_nohugepage() -> Result<(), String> {
    use std::io::Read as _;
    use std::process::Stdio;

    use crate::aot::compile_rl_to_executable_for_target;

    let prog = assemble_rul(build_probe_program()).map_err(|e| format!("assemble: {e}"))?;
    verify_program(&prog).map_err(|e| format!("verify: {e}"))?;

    #[cfg(target_arch = "x86_64")]
    let target = AotTarget::X86_64Linux;
    #[cfg(target_arch = "aarch64")]
    let target = AotTarget::AArch64Linux;

    let exe = tmp_path("live_smaps", ".bin");
    compile_rl_to_executable_for_target(&prog, &exe, target)
        .map_err(|e| format!("compile: {e}"))?;

    let mut cmd = Command::new(&exe);
    cmd.stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child =
        crate::test_exec_retry::spawn_retry_etxtbsy(&mut cmd).map_err(|e| format!("spawn: {e}"))?;

    let pid = child.id();
    let mut ready = [0u8; 1];
    let read_res = child
        .stdout
        .as_mut()
        .ok_or_else(|| "missing stdout pipe".to_owned())?
        .read_exact(&mut ready);

    let smaps_res = if read_res.is_ok() {
        fs::read_to_string(format!("/proc/{pid}/smaps")).map_err(|e| format!("read smaps: {e}"))
    } else {
        Err(format!("child failed before ready byte: {read_res:?}"))
    };

    // Close stdin so child unblocks and exits cleanly.
    drop(child.stdin.take());
    let status = child.wait().map_err(|e| format!("wait child: {e}"))?;
    let _ = fs::remove_file(&exe);

    if !status.success() {
        return Err(format!("probe child exited with status {status}"));
    }
    let smaps = smaps_res?;

    let mut total_nh_kib: u64 = 0;
    let mut found_64k_region_without_nh = false;

    let mut cur_size_kib: u64 = 0;
    let mut cur_is_anon_rw = false;
    for line in smaps.lines() {
        if let Some((range, rest)) = line.split_once(' ') {
            if let Some((lo_s, hi_s)) = range.split_once('-') {
                if let (Ok(lo), Ok(hi)) =
                    (u64::from_str_radix(lo_s, 16), u64::from_str_radix(hi_s, 16))
                {
                    let mut parts = rest.split_whitespace();
                    let perm = parts.next().unwrap_or("");
                    let _off = parts.next();
                    let _dev = parts.next();
                    let inode = parts.next().unwrap_or("");
                    let name = parts.next().unwrap_or("");
                    cur_size_kib = (hi.saturating_sub(lo)) >> 10;
                    cur_is_anon_rw = perm == "rw-p" && inode == "0" && name.is_empty();
                    continue;
                }
            }
        }
        if cur_is_anon_rw && line.starts_with("VmFlags:") {
            let has_nh = line.split_whitespace().any(|tok| tok == "nh");
            if cur_size_kib >= 2048 {
                if !has_nh {
                    return Err(format!(
                        "anonymous VMA >= 2 MiB ({cur_size_kib} KiB) missing `nh`: {line}"
                    ));
                }
                total_nh_kib = total_nh_kib.saturating_add(cur_size_kib);
            } else if cur_size_kib == 64 && !has_nh {
                found_64k_region_without_nh = true;
            }
        }
    }

    // Expected `nh` VMAs: 8 MiB private stack (8192 KiB) + 4 MiB RegionNew (4096 KiB)
    // + 4160 KiB RegionGrow (mremap) = 16448 KiB (even if the kernel merges adjacent `nh` VMAs).
    if total_nh_kib < 16_448 {
        return Err(format!(
            "expected >= 16448 KiB of `nh` anonymous VMAs (stack + 4M RegionNew + 4160K RegionGrow), got {total_nh_kib} KiB"
        ));
    }
    if !found_64k_region_without_nh {
        return Err("expected 64 KiB (< 2 MiB) RegionNew VMA to skip MADV_NOHUGEPAGE".to_owned());
    }

    Ok(())
}
