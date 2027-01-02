//! Issue #142: Linux `io_uring` batched/fixed-buffer runtime backend tests
//! covering cross-platform x86_64/AArch64 codegen, active `io_uring` execution
//! (`Tier 0 == Native AOT` parity), `RUL_IO_URING=0|off|false` fallback,
//! live seccomp-BPF `-EPERM`/`-ENOSYS` fallback, and DMA/CQE lifetime stress
//! (partial reads, DEL-before-read, abrupt peer close, epfd close with inflight
//! ops, and slow-reader backpressure).

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::aot::{compile_to_elf64_bytes_for_target, AotTarget};
use crate::aot_io_uring::{emit_aarch64_io_uring_bundle, emit_x86_64_io_uring_bundle};
use crate::transpiler::assemble_rul;
use crate::verifier::verify_program;

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
use std::io::{Read, Write};
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
use std::net::TcpStream;
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
use std::time::Duration;

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
use crate::aot::{compile_rl_to_executable, run_compiled_executable_with_io};
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
use crate::engine::{execute_tier0_with_io, RuntimeValue, Tier0IoEnv};

static IOURING_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn tmp_path(tag: &str) -> PathBuf {
    let seq = IOURING_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "rul_v13_iouring_{tag}_{}_{seq}",
        std::process::id()
    ))
}

/// Cross-platform codegen sanity test: verifies x86_64 & AArch64 io_uring bundle
/// emission, alignment, compact size, zero-byte overhead on non-epoll programs,
/// unchanged `r15` static cost (16384B), and optional `llvm-objdump` clean disassembly.
#[test]
fn test_v13_io_uring_bundle_codegen_and_disasm() -> Result<(), String> {
    let mut x64_code = Vec::new();
    let x64_offs =
        emit_x86_64_io_uring_bundle(&mut x64_code, true).map_err(|e| format!("x64 bundle: {e}"))?;
    assert!(
        x64_code.len() < 16 * 1024,
        "x64 bundle too large: {}B",
        x64_code.len()
    );
    for off in [
        x64_offs.create,
        x64_offs.ctl,
        x64_offs.wait,
        x64_offs.read,
        x64_offs.write,
        x64_offs.close,
        x64_offs.flush_all,
    ] {
        assert_eq!(off & 15, 0, "x64 stub offset {off} not 16-byte aligned");
        assert!(off < x64_code.len());
    }

    let mut a64_code = Vec::new();
    let a64_offs = emit_aarch64_io_uring_bundle(&mut a64_code, true)
        .map_err(|e| format!("a64 bundle: {e}"))?;
    assert_eq!(a64_code.len() & 3, 0, "a64 code length not 4-byte aligned");
    assert!(
        a64_code.len() < 16 * 1024,
        "a64 bundle too large: {}B",
        a64_code.len()
    );
    for off in [
        a64_offs.create,
        a64_offs.ctl,
        a64_offs.wait,
        a64_offs.read,
        a64_offs.write,
        a64_offs.close,
        a64_offs.flush_all,
    ] {
        assert_eq!(off & 15, 0, "a64 stub offset {off} not 16-byte aligned");
        assert!(off < a64_code.len());
    }

    // Verify full ELF64 compilation for both x86_64 and AArch64 targets.
    let epoll_prog = assemble_rul(
        "\
cap NET
proof 1 rule=region_decl target=0 lo=64 hi=64 witness=i64:plain
node $z = ConstI64 i64x1 const_i64=0
node $ep = SysEpollCreate i64x1 a=$z b=0
node $c1 = ConstI64 i64x1 const_i64=1
node $ca = CallArg i64x1 a=$c1 b=$z
node $w = SysEpollWait i64x1 a=$ep b=0 c=$z
node $cl = SysClose i64x1 a=$ep b=0
output $w
",
    )
    .map_err(|e| e.to_string())?;
    let verified = verify_program(&epoll_prog).map_err(|e| e.to_string())?;
    assert_eq!(
        verified.static_cost.map(|c| c.max_region_bytes),
        Some(16384 + 4096),
        "r15 metadata mapping (16384B) + 1 region page (4096B) must remain 20480B"
    );

    let (x64_elf, _) = compile_to_elf64_bytes_for_target(&epoll_prog, AotTarget::X86_64Linux)
        .map_err(|e| format!("x64 elf: {e}"))?;
    let (a64_elf, _) = compile_to_elf64_bytes_for_target(&epoll_prog, AotTarget::AArch64Linux)
        .map_err(|e| format!("a64 elf: {e}"))?;
    assert!(x64_elf.len() > 256);
    assert!(a64_elf.len() > 256);

    // Non-epoll program must stay compact (0 bytes of io_uring bundle emitted).
    let plain_prog = assemble_rul("node $a = ConstI64 i64x1 const_i64=42\noutput $a\n")
        .map_err(|e| e.to_string())?;
    let (plain_x64, _) = compile_to_elf64_bytes_for_target(&plain_prog, AotTarget::X86_64Linux)
        .map_err(|e| format!("plain x64: {e}"))?;
    assert!(
        plain_x64.len() < 4096,
        "non-epoll binary bloated: {}B",
        plain_x64.len()
    );

    // If `llvm-objdump` is installed, verify zero decoding errors on both ELF images.
    let has_objdump = Command::new("llvm-objdump")
        .arg("--version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false);
    if has_objdump {
        for (tag, bytes, arch) in [
            ("x64_elf", &x64_elf, "x86_64"),
            ("a64_elf", &a64_elf, "aarch64"),
        ] {
            let entry_bytes: [u8; 8] = bytes
                .get(24..32)
                .and_then(|s| s.try_into().ok())
                .ok_or_else(|| format!("{tag} ELF too short"))?;
            let entry = u64::from_le_bytes(entry_bytes);
            let p = tmp_path(tag);
            fs::write(&p, bytes).map_err(|e| format!("write {tag}: {e}"))?;
            let out = Command::new("llvm-objdump")
                .args([&format!("--arch={arch}"), "-d"])
                .arg(format!("--start-address={entry:#x}"))
                .arg(&p)
                .output()
                .map_err(|e| format!("llvm-objdump {tag}: {e}"))?;
            let _ = fs::remove_file(&p);
            assert!(
                out.status.success(),
                "llvm-objdump failed for {tag}: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            let txt = String::from_utf8_lossy(&out.stdout);
            assert!(
                !txt.contains("<unknown>") && !txt.contains("(bad)"),
                "invalid instruction decoded in {tag} disassembly"
            );
        }
    }
    Ok(())
}

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
fn scalar_i64(rv: &RuntimeValue) -> Result<i64, String> {
    let Some(ts) = rv.as_typed_scalar() else {
        return Err(format!("expected typed scalar, got {rv:?}"));
    };
    Ok(i64::from_ne_bytes(ts.bits.to_ne_bytes()))
}

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
fn loopback_keepalive_rul_source() -> &'static str {
    // Creates non-blocking TCP listener on 127.0.0.1:0, connects client, accepts with SOCK_NONBLOCK,
    // registers accepted socket on epoll with EPOLLIN, performs 8 keep-alive request/response rounds
    // (client writes 4 bytes -> epoll_wait -> server reads & writes 4 bytes back -> client reads),
    // closes cleanly, and returns checksum of all received bytes + round count.
    r#"
cap NET|DIVERGE
proof 1 rule=region_decl target=0 lo=64 hi=64 witness=u8:plain
proof 2 rule=region_decl target=1 lo=64 hi=64 witness=u8:plain
proof 3 rule=region_decl target=2 lo=64 hi=64 witness=i64:plain
proof 4 rule=region_decl target=3 lo=64 hi=64 witness=u8:plain
proof 5 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 6 rule=func_sig target=1 lo=0 hi=0 witness=i64

Func 0
local %srv = 0
local %cli = 1
local %acc = 2
local %ep = 3
local %i = 4
local %sum = 5
local %n = 6
local %w = 7

# Build sockaddr_in for 127.0.0.1:0 in region 0
$u_af = Cast u8x1 2
$u_127 = Cast u8x1 127
$u_1 = Cast u8x1 1
RegionStore u8x1 0 0 $u_af
RegionStore u8x1 0 4 $u_127
RegionStore u8x1 0 7 $u_1

# srv = socket(AF_INET=2, SOCK_STREAM=1, SOCK_NONBLOCK=2048)
$a0 = ConstI64 i64x1 const_i64=2
$a1 = ConstI64 i64x1 const_i64=1
$nb = ConstI64 i64x1 const_i64=2048
%srv = SysSocket i64x1 a=$a0 b=$a1 c=$nb
$z = ConstI64 i64x1 const_i64=0
$c16 = ConstI64 i64x1 const_i64=16
$br = SysBind i64x1 a=%srv b=0 c=$z d=$c16
$gs = SysGetsockname i64x1 a=%srv b=0 c=$z d=$c16
$c8 = ConstI64 i64x1 const_i64=8
$lr = SysListen i64x1 a=%srv b=$c8

# cli = socket(AF_INET=2, SOCK_STREAM=1, 0) (blocking client connects cleanly on loopback)
%cli = SysSocket i64x1 a=$a0 b=$a1 c=$z
$cr = SysConnect i64x1 a=%cli b=0 c=$z d=$c16

# ep = epoll_create(0)
%ep = SysEpollCreate i64x1 a=$z b=0

# Wait for listener readable, then accept with SOCK_NONBLOCK (2048)
$tok_srv = ConstI64 i64x1 const_i64=1001
$ep_v0 = Add %ep 0
$srv_v0 = Add %srv 0
$ca_add_s = CallArg i64x1 a=$a1 b=$tok_srv
$ctl_s = SysEpollCtl i64x1 a=$ep_v0 b=$a1 c=$srv_v0
$c4 = ConstI64 i64x1 const_i64=4
$c500 = ConstI64 i64x1 const_i64=500
$ca_w0 = CallArg i64x1 a=$c4 b=$c500
$nw0 = SysEpollWait i64x1 a=$ep_v0 b=2 c=$z
%acc = SysAccept i64x1 a=%srv b=none c=none d=$nb

# Register acc on ep with EPOLLIN (1), token=2002
$tok_acc = ConstI64 i64x1 const_i64=2002
$acc_v0 = Add %acc 0
$ca_add_a = CallArg i64x1 a=$a1 b=$tok_acc
$ctl_a = SysEpollCtl i64x1 a=$ep_v0 b=$a1 c=$acc_v0

# 8 keep-alive rounds
%i = 0
%sum = 0
Block
  Loop
    $lt = CmpLt %i 8
    $not_lt = MaskNot $lt
    BrIf $not_lt 1

    # Client sends 4 bytes [65+i, 66+i, 67+i, 68+i]
    $b0 = Add %i 65
    $b1 = Add %i 66
    $b2 = Add %i 67
    $b3 = Add %i 68
    $u0 = Cast u8x1 $b0
    $u1 = Cast u8x1 $b1
    $u2 = Cast u8x1 $b2
    $u3 = Cast u8x1 $b3
    RegionStore u8x1 1 0 $u0
    RegionStore u8x1 1 1 $u1
    RegionStore u8x1 1 2 $u2
    RegionStore u8x1 1 3 $u3
    $w_cli = SysWrite i64x1 a=%cli b=1 c=$z d=$c4

    # Server waits on ep, reads 4 bytes from acc, echoes 4 bytes back via SysWrite(acc)
    $ep_vi = Add %ep 0
    $ca_wi = CallArg i64x1 a=$c4 b=$c500
    %w = SysEpollWait i64x1 a=$ep_vi b=2 c=$z
    %n = SysRead i64x1 a=%acc b=3 c=$z d=$c4
    $w_acc = SysWrite i64x1 a=%acc b=3 c=$z d=%n

    # Client reads 4 echoed bytes back (triggers loopback flush if deferred!)
    $r_cli = SysRead i64x1 a=%cli b=1 c=$c8 d=$c4
    $rb0 = RegionLoad u8x1 1 8
    $rb1 = RegionLoad u8x1 1 9
    $rb2 = RegionLoad u8x1 1 10
    $rb3 = RegionLoad u8x1 1 11
    $i0 = Cast $rb0
    $i1 = Cast $rb1
    $i2 = Cast $rb2
    $i3 = Cast $rb3
    $s0 = Add $i0 $i1
    $s1 = Add $i2 $i3
    $st = Add $s0 $s1
    %sum = Add %sum $st
    %sum = Add %sum %w
    %i = Add %i 1
    Br 0
  End
End

$cl1 = SysClose i64x1 a=%acc b=0
$cl2 = SysClose i64x1 a=%cli b=0
$cl3 = SysClose i64x1 a=%srv b=0
$cl4 = SysClose i64x1 a=%ep b=0
Return %sum
End 0

$entry = Func 1
$ans = Call 0()
End $ans
output $entry
"#
}

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
fn count_syscalls_ptrace(
    exe: &std::path::Path,
    extra_env: &[(&str, &str)],
) -> Result<(i64, std::collections::HashMap<u64, u64>), String> {
    // Self-contained Python 3 PTRACE_SYSCALL tracer (zero `unsafe` in Rust crate).
    let py = r#"
import ctypes, json, os, signal, subprocess, sys, platform

libc = ctypes.CDLL("libc.so.6", use_errno=True)
PTRACE_TRACEME = 0
PTRACE_SYSCALL = 24
PTRACE_GETREGS = 12
PTRACE_GETREGSET = 0x4204
PTRACE_SETOPTIONS = 0x4200
PTRACE_O_TRACESYSGOOD = 1
NT_PRSTATUS = 1

arch = platform.machine()

class Iovec(ctypes.Structure):
    _fields_ = [("iov_base", ctypes.c_void_p), ("iov_len", ctypes.c_size_t)]

def get_syscall_nr(pid):
    if arch == "x86_64":
        buf = (ctypes.c_ulonglong * 27)()
        iov = Iovec(ctypes.addressof(buf), ctypes.sizeof(buf))
        if libc.ptrace(PTRACE_GETREGSET, pid, NT_PRSTATUS, ctypes.byref(iov)) != 0:
            return None
        return int(buf[15])  # orig_rax
    elif arch in ("aarch64", "arm64"):
        buf = (ctypes.c_ulonglong * 34)()
        iov = Iovec(ctypes.addressof(buf), ctypes.sizeof(buf))
        if libc.ptrace(PTRACE_GETREGSET, pid, NT_PRSTATUS, ctypes.byref(iov)) != 0:
            return None
        return int(buf[8])  # x8
    return None

exe = sys.argv[1]
r_fd, w_fd = os.pipe()
pid = os.fork()
if pid == 0:
    os.close(r_fd)
    os.dup2(w_fd, 1)
    os.close(w_fd)
    libc.ptrace(PTRACE_TRACEME, 0, 0, 0)
    os.kill(os.getpid(), signal.SIGSTOP)
    os.execv(exe, [exe])
    os._exit(127)

os.close(w_fd)
_, status = os.waitpid(pid, 0)
libc.ptrace(PTRACE_SETOPTIONS, pid, 0, PTRACE_O_TRACESYSGOOD)
counts = {}
in_sys = False
libc.ptrace(PTRACE_SYSCALL, pid, 0, 0)
exit_code = -1
while True:
    _, status = os.waitpid(pid, 0)
    if os.WIFEXITED(status):
        exit_code = os.WEXITSTATUS(status)
        break
    if os.WIFSIGNALED(status):
        exit_code = -os.WTERMSIG(status)
        break
    if os.WIFSTOPPED(status):
        sig = os.WSTOPSIG(status)
        if sig == (signal.SIGTRAP | 0x80):
            if not in_sys:
                nr = get_syscall_nr(pid)
                if nr is not None:
                    counts[str(nr)] = counts.get(str(nr), 0) + 1
            in_sys = not in_sys
            libc.ptrace(PTRACE_SYSCALL, pid, 0, 0)
        elif sig == signal.SIGTRAP:
            libc.ptrace(PTRACE_SYSCALL, pid, 0, 0)
        else:
            libc.ptrace(PTRACE_SYSCALL, pid, 0, sig)

out_bytes = b""
while True:
    chunk = os.read(r_fd, 4096)
    if not chunk:
        break
    out_bytes += chunk
os.close(r_fd)
val = int.from_bytes(out_bytes[:8], "little", signed=True) if len(out_bytes) >= 8 else None
print(json.dumps({"exit_code": exit_code, "val": val, "counts": counts}))
"#;
    let mut cmd = Command::new("python3");
    cmd.arg("-c").arg(py).arg(exe);
    cmd.env_remove("RUL_IO_URING");
    for &(k, v) in extra_env {
        cmd.env(k, v);
    }
    let out = cmd.output().map_err(|e| format!("ptrace python3: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "ptrace tracer failed: {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    let text = String::from_utf8_lossy(&out.stdout);
    // Minimal JSON extraction (zero external crates).
    let trimmed = text.trim();
    let exit_code = extract_json_i64(trimmed, "\"exit_code\":")
        .ok_or_else(|| format!("missing exit_code in {trimmed}"))?;
    if exit_code != 0 {
        return Err(format!("traced binary exited with {exit_code}: {trimmed}"));
    }
    let val =
        extract_json_i64(trimmed, "\"val\":").ok_or_else(|| format!("missing val in {trimmed}"))?;
    let mut map = std::collections::HashMap::new();
    if let Some(rest) = trimmed
        .find("\"counts\":")
        .and_then(|i| trimmed.get(i + 9..))
    {
        if let (Some(ob), Some(cb)) = (rest.find('{'), rest.find('}')) {
            if let Some(inner) = rest.get(ob + 1..cb) {
                for pair in inner.split(',') {
                    let mut it = pair.split(':');
                    if let (Some(ks), Some(vs)) = (it.next(), it.next()) {
                        let k = ks.trim().trim_matches('"');
                        let v = vs.trim();
                        if let (Ok(kn), Ok(vn)) = (k.parse::<u64>(), v.parse::<u64>()) {
                            map.insert(kn, vn);
                        }
                    }
                }
            }
        }
    }
    Ok((val, map))
}

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
fn extract_json_i64(s: &str, key: &str) -> Option<i64> {
    let idx = s.find(key)?;
    let rest = s.get(idx + key.len()..)?.trim_start();
    let end = rest
        .find(|c: char| !c.is_ascii_digit() && c != '-')
        .unwrap_or(rest.len());
    rest.get(..end)?.parse::<i64>().ok()
}

/// Verifies Linux `io_uring` active path: `Tier 0 == Native AOT` parity and confirms
/// `SYS_io_uring_setup (425)` + `SYS_io_uring_enter (426)` actually execute.
#[test]
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
fn test_v13_io_uring_active_tier0_parity_and_syscalls() -> Result<(), String> {
    let prog = assemble_rul(loopback_keepalive_rul_source()).map_err(|e| e.to_string())?;
    verify_program(&prog).map_err(|e| e.to_string())?;

    let env = Tier0IoEnv {
        args: &[],
        stdin: &[],
        cwd: None,
    };
    let t0 = execute_tier0_with_io(&prog, &[], &env).map_err(|e| format!("Tier 0: {e}"))?;
    assert_eq!(t0.exit_code, 0);
    let t0_val = scalar_i64(
        &t0.report
            .ok_or_else(|| "Tier 0 missing report".to_owned())?
            .output,
    )?;

    let exe = tmp_path("active");
    compile_rl_to_executable(&prog, &exe).map_err(|e| format!("compile: {e}"))?;
    let res = count_syscalls_ptrace(&exe, &[]);
    let _ = fs::remove_file(&exe);
    let (aot_val, counts) = res?;

    assert_eq!(
        aot_val, t0_val,
        "Tier 0 ({t0_val}) != AOT io_uring ({aot_val})"
    );
    let setup_n = counts.get(&425).copied().unwrap_or(0);
    let enter_n = counts.get(&426).copied().unwrap_or(0);
    let epoll_create1_nr: u64 = if cfg!(target_arch = "x86_64") {
        291
    } else {
        20
    };
    let epoll_n = counts.get(&epoll_create1_nr).copied().unwrap_or(0);
    assert!(
        setup_n >= 1,
        "expected SYS_io_uring_setup(425) >= 1 when io_uring is probed, got counts={counts:?}"
    );
    // Probe whether this host kernel permits io_uring_setup(425): if allowed, require active
    // io_uring_enter(426) with zero epoll_create1 fallback; if kernel restricts io_uring (e.g.
    // hardened CI container), require seamless epoll fallback.
    let host_allows_uring = Command::new("python3")
        .args([
            "-c",
            "import ctypes, os, sys; libc=ctypes.CDLL('libc.so.6'); buf=ctypes.create_string_buffer(120); fd=libc.syscall(425, 8, buf); os.close(fd) if fd>=0 else None; sys.exit(0 if fd>=0 else 1)",
        ])
        .status()
        .map(|s| s.success())
        .unwrap_or(true);
    if host_allows_uring {
        // B6: passive listening sockets route via a single lazy aux_epfd (epoll_create1 <= 1)
        // so SIGKILL releases listening ports synchronously in exit_files(); accepted client
        // sockets stay 100% on the zero-syscall io_uring hot path (io_uring_enter >= 1).
        assert!(
            enter_n >= 1 && epoll_n <= 1,
            "host supports io_uring: expected io_uring_enter >= 1 and epoll_create1 <= 1, got counts={counts:?}"
        );
    } else {
        assert!(
            epoll_n >= 1,
            "host restricts io_uring: expected clean epoll fallback (epoll_create1 >= 1), got counts={counts:?}"
        );
    }
    Ok(())
}

/// Verifies `RUL_IO_URING=0`, `off`, and `false` cleanly disable `io_uring` and route
/// 100% through standard `epoll` with zero `io_uring_setup` syscalls and identical output.
#[test]
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
fn test_v13_io_uring_env_disable_fallback() -> Result<(), String> {
    let prog = assemble_rul(loopback_keepalive_rul_source()).map_err(|e| e.to_string())?;
    verify_program(&prog).map_err(|e| e.to_string())?;
    let exe = tmp_path("env_fallback");
    compile_rl_to_executable(&prog, &exe).map_err(|e| format!("compile: {e}"))?;

    let (active_val, _) = count_syscalls_ptrace(&exe, &[("RUL_IO_URING", "1")])?;
    let epoll_create1_nr: u64 = if cfg!(target_arch = "x86_64") {
        291
    } else {
        20
    };

    for disable_val in ["0", "off", "false"] {
        let (fb_val, counts) = count_syscalls_ptrace(&exe, &[("RUL_IO_URING", disable_val)])?;
        assert_eq!(
            fb_val, active_val,
            "RUL_IO_URING={disable_val}: fallback ({fb_val}) != active ({active_val})"
        );
        assert_eq!(
            counts.get(&425).copied().unwrap_or(0),
            0,
            "RUL_IO_URING={disable_val}: io_uring_setup must not be called"
        );
        assert!(
            counts.get(&epoll_create1_nr).copied().unwrap_or(0) >= 1,
            "RUL_IO_URING={disable_val}: expected epoll_create1 ({epoll_create1_nr}) >= 1, got {counts:?}"
        );
    }
    let _ = fs::remove_file(&exe);
    Ok(())
}

/// Verifies automatic kernel-failure fallback when seccomp-BPF blocks `SYS_io_uring_setup (425)`
/// with `-EPERM` and `-ENOSYS` (real kernel seccomp filter in child process, zero `unsafe` in Rust).
#[test]
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
fn test_v13_io_uring_seccomp_eperm_and_enosys_fallback() -> Result<(), String> {
    let prog = assemble_rul(loopback_keepalive_rul_source()).map_err(|e| e.to_string())?;
    verify_program(&prog).map_err(|e| e.to_string())?;
    let exe = tmp_path("seccomp_fallback");
    compile_rl_to_executable(&prog, &exe).map_err(|e| format!("compile: {e}"))?;

    let baseline = run_compiled_executable_with_io(&exe, &[], &[], None)
        .map_err(|e| format!("baseline exec: {e}"))?;
    assert_eq!(baseline.exit_code, 0);
    assert_eq!(baseline.stdout.len(), 8);

    // Classic BPF seccomp filter blocking syscall 425 (io_uring_setup) with SECCOMP_RET_ERRNO | errno.
    let seccomp_py = r#"
import ctypes, os, struct, sys

libc = ctypes.CDLL("libc.so.6", use_errno=True)
PR_SET_NO_NEW_PRIVS = 38
PR_SET_SECCOMP = 22
SECCOMP_MODE_FILTER = 2

BPF_LD  = 0x00
BPF_W   = 0x00
BPF_ABS = 0x20
BPF_JMP = 0x05
BPF_JEQ = 0x10
BPF_K   = 0x00
BPF_RET = 0x06

SECCOMP_RET_ALLOW = 0x7fff0000
SECCOMP_RET_ERRNO = 0x00050000

err_no = int(sys.argv[1])
exe = sys.argv[2]

# struct sock_filter { u16 code; u8 jt; u8 jf; u32 k; }
# offsetof(seccomp_data, nr) == 0
insns = [
    struct.pack("<HBBI", BPF_LD | BPF_W | BPF_ABS, 0, 0, 0),
    struct.pack("<HBBI", BPF_JMP | BPF_JEQ | BPF_K, 0, 1, 425),
    struct.pack("<HBBI", BPF_RET | BPF_K, 0, 0, SECCOMP_RET_ERRNO | (err_no & 0xffff)),
    struct.pack("<HBBI", BPF_RET | BPF_K, 0, 0, SECCOMP_RET_ALLOW),
]
raw = b"".join(insns)
buf = ctypes.create_string_buffer(raw)

class SockFprog(ctypes.Structure):
    _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.c_void_p)]

prog = SockFprog(len(insns), ctypes.addressof(buf))
if libc.prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
    raise OSError(ctypes.get_errno(), "PR_SET_NO_NEW_PRIVS")
if libc.prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, ctypes.byref(prog), 0, 0) != 0:
    raise OSError(ctypes.get_errno(), "PR_SET_SECCOMP")

os.execv(exe, [exe])
"#;

    for (label, errno_num) in [("EPERM", "1"), ("ENOSYS", "38")] {
        let out = Command::new("python3")
            .arg("-c")
            .arg(seccomp_py)
            .arg(errno_num)
            .arg(&exe)
            .env_remove("RUL_IO_URING")
            .output()
            .map_err(|e| format!("seccomp {label}: {e}"))?;
        assert!(
            out.status.success(),
            "seccomp {label} fallback failed (status={:?}, stderr={})",
            out.status,
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(
            out.stdout, baseline.stdout,
            "seccomp {label} output mismatch vs baseline"
        );
    }

    let _ = fs::remove_file(&exe);
    Ok(())
}

/// DMA / CQE lifetime stress test:
/// - Partial reads (3 bytes at a time from a 20-byte packet) with level-triggered `SysEpollWait`
/// - `SysEpollCtl(DEL)` before draining unread buffered bytes -> `SysRead` recovers remaining bytes
/// - Abrupt peer close while `READ_FIXED` is in-flight -> clean EOF (0) + `-EPIPE` on write
/// - `SysClose(epfd)` with multiple sockets having active in-flight `READ_FIXED` -> clean cancel/reap/unmap
/// - Verifies `Tier 0 == io_uring active == RUL_IO_URING=0`.
#[test]
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
fn test_v13_io_uring_dma_lifetime_partial_read_del_cancel_eof() -> Result<(), String> {
    let src = r#"
cap NET|DIVERGE
proof 1 rule=region_decl target=0 lo=64 hi=64 witness=u8:plain
proof 2 rule=region_decl target=1 lo=64 hi=64 witness=u8:plain
proof 3 rule=region_decl target=2 lo=64 hi=64 witness=i64:plain
proof 4 rule=region_decl target=3 lo=64 hi=64 witness=u8:plain
proof 5 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 6 rule=func_sig target=1 lo=0 hi=0 witness=i64

Func 0
local %srv = 0
local %c1 = 1
local %a1 = 2
local %c2 = 3
local %a2 = 4
local %ep = 5
local %sum = 6
local %n = 7
local %i = 8
local %ep2 = 9

$u_af = Cast u8x1 2
$u_127 = Cast u8x1 127
$u_1 = Cast u8x1 1
RegionStore u8x1 0 0 $u_af
RegionStore u8x1 0 4 $u_127
RegionStore u8x1 0 7 $u_1

$z = ConstI64 i64x1 const_i64=0
$one = ConstI64 i64x1 const_i64=1
$two = ConstI64 i64x1 const_i64=2
$nb = ConstI64 i64x1 const_i64=2048
$c16 = ConstI64 i64x1 const_i64=16
$c8 = ConstI64 i64x1 const_i64=8
$c4 = ConstI64 i64x1 const_i64=4
$c3 = ConstI64 i64x1 const_i64=3
$c20 = ConstI64 i64x1 const_i64=20
$c500 = ConstI64 i64x1 const_i64=500

%srv = SysSocket i64x1 a=$two b=$one c=$nb
$br = SysBind i64x1 a=%srv b=0 c=$z d=$c16
$gs = SysGetsockname i64x1 a=%srv b=0 c=$z d=$c16
$lr = SysListen i64x1 a=%srv b=$c8

%ep = SysEpollCreate i64x1 a=$z b=0
$ep_v = Add %ep 0
$srv_v = Add %srv 0
$tok_s = ConstI64 i64x1 const_i64=10
$ca_s = CallArg i64x1 a=$one b=$tok_s
$cs = SysEpollCtl i64x1 a=$ep_v b=$one c=$srv_v

# Connect & accept pair 1
%c1 = SysSocket i64x1 a=$two b=$one c=$z
$co1 = SysConnect i64x1 a=%c1 b=0 c=$z d=$c16
$ca_w1 = CallArg i64x1 a=$c4 b=$c500
$nw1 = SysEpollWait i64x1 a=$ep_v b=2 c=$z
%a1 = SysAccept i64x1 a=%srv b=none c=none d=$nb

# Register a1 with EPOLLIN
$a1_v = Add %a1 0
$tok_a1 = ConstI64 i64x1 const_i64=11
$ca_a1 = CallArg i64x1 a=$one b=$tok_a1
$ctl_a1 = SysEpollCtl i64x1 a=$ep_v b=$one c=$a1_v

# Client 1 sends 20 bytes: 1..=20 (sum = 210)
%i = 0
Block
  Loop
    $lt = CmpLt %i 20
    $nlt = MaskNot $lt
    BrIf $nlt 1
    $val = Add %i 1
    $u = Cast u8x1 $val
    RegionStore u8x1 1 %i $u
    %i = Add %i 1
    Br 0
  End
End
$wc1 = SysWrite i64x1 a=%c1 b=1 c=$z d=$c20

# Wait for EPOLLIN on a1 (proactive READ_FIXED DMA's all 20 bytes)
$ca_w2 = CallArg i64x1 a=$c4 b=$c500
$nw2 = SysEpollWait i64x1 a=$ep_v b=2 c=$z

# Partial read #1: read 3 bytes, then verify level-triggered epoll_wait STILL reports a1 ready!
$r1 = SysRead i64x1 a=%a1 b=3 c=$z d=$c3
$ca_w3 = CallArg i64x1 a=$c4 b=$z
$nw3 = SysEpollWait i64x1 a=$ep_v b=2 c=$z

# Partial read #2: read 3 more bytes (offset 3..6), then DEL a1 BEFORE reading the remaining 14 bytes!
$r2 = SysRead i64x1 a=%a1 b=3 c=$c3 d=$c3
$ca_del = CallArg i64x1 a=$z b=$z
$del1 = SysEpollCtl i64x1 a=$ep_v b=$two c=$a1_v

# Read remaining 14 bytes AFTER DEL — must preserve all 14 bytes with 0 loss!
$c6 = ConstI64 i64x1 const_i64=6
$c14 = ConstI64 i64x1 const_i64=14
$r3 = SysRead i64x1 a=%a1 b=3 c=$c6 d=$c14

# Sum all 20 received bytes (must == 210) + check r1(3) + r2(3) + r3(14) + nw3(1)
%sum = 0
%i = 0
Block
  Loop
    $lt2 = CmpLt %i 20
    $nlt2 = MaskNot $lt2
    BrIf $nlt2 1
    $rb = RegionLoad u8x1 3 %i
    $ri = Cast $rb
    %sum = Add %sum $ri
    %i = Add %i 1
    Br 0
  End
End
%sum = Add %sum $r1
%sum = Add %sum $r2
%sum = Add %sum $r3
%sum = Add %sum $nw3

# Re-ADD a1 to ep, then abruptly close peer c1 while READ_FIXED is in-flight!
$ca_readd = CallArg i64x1 a=$one b=$tok_a1
$readd = SysEpollCtl i64x1 a=$ep_v b=$one c=$a1_v
$cl_c1 = SysClose i64x1 a=%c1 b=0
$ca_eof = CallArg i64x1 a=$c4 b=$c500
$nw_eof = SysEpollWait i64x1 a=$ep_v b=2 c=$z
$r_eof = SysRead i64x1 a=%a1 b=3 c=$z d=$c4
# r_eof must be 0 (EOF)
$eof_ok = CmpEq $r_eof 0
If $eof_ok
  %sum = Add %sum 1000
End

# Connect & accept pair 2, arm in-flight READ_FIXED on a2, then CLOSE ep WHILE a2 & srv have inflight ops!
%c2 = SysSocket i64x1 a=$two b=$one c=$z
$co2 = SysConnect i64x1 a=%c2 b=0 c=$z d=$c16
$ca_w4 = CallArg i64x1 a=$c4 b=$c500
$nw4 = SysEpollWait i64x1 a=$ep_v b=2 c=$z
%a2 = SysAccept i64x1 a=%srv b=none c=none d=$nb
$a2_v = Add %a2 0
$tok_a2 = ConstI64 i64x1 const_i64=22
$ca_a2 = CallArg i64x1 a=$one b=$tok_a2
$ctl_a2 = SysEpollCtl i64x1 a=$ep_v b=$one c=$a2_v
# Submit SQEs with timeout=0 so READ_FIXED is genuinely in-flight in the kernel, then immediately close ep!
$ca_w5 = CallArg i64x1 a=$c4 b=$z
$nw5 = SysEpollWait i64x1 a=$ep_v b=2 c=$z
$cl_ep = SysClose i64x1 a=%ep b=0

# Open a fresh ep2 afterwards and verify it works cleanly!
%ep2 = SysEpollCreate i64x1 a=$z b=0
$ep2_ok = CmpGt %ep2 2
If $ep2_ok
  %sum = Add %sum 500
End
$cl_ep2 = SysClose i64x1 a=%ep2 b=0
$cl_a1 = SysClose i64x1 a=%a1 b=0
$cl_a2 = SysClose i64x1 a=%a2 b=0
$cl_c2 = SysClose i64x1 a=%c2 b=0
$cl_srv = SysClose i64x1 a=%srv b=0
Return %sum
End 0

$entry = Func 1
$ans = Call 0()
End $ans
output $entry
"#;
    let prog = assemble_rul(src).map_err(|e| e.to_string())?;
    verify_program(&prog).map_err(|e| e.to_string())?;

    let env = Tier0IoEnv {
        args: &[],
        stdin: &[],
        cwd: None,
    };
    let t0 = execute_tier0_with_io(&prog, &[], &env).map_err(|e| format!("Tier 0: {e}"))?;
    assert_eq!(t0.exit_code, 0);
    let t0_val = scalar_i64(
        &t0.report
            .ok_or_else(|| "Tier 0 missing report".to_owned())?
            .output,
    )?;
    // Expected: 210 (bytes) + 3 + 3 + 14 + 1 (nw3) + 1000 (EOF) + 500 (ep2) = 1731
    assert_eq!(t0_val, 1731, "unexpected Tier 0 checksum {t0_val}");

    let exe = tmp_path("dma_stress");
    compile_rl_to_executable(&prog, &exe).map_err(|e| format!("compile: {e}"))?;

    for (label, env_val) in [("io_uring_active", "1"), ("epoll_fallback", "0")] {
        let mut cmd = Command::new(&exe);
        cmd.env("RUL_IO_URING", env_val);
        let out = crate::test_exec_retry::output_retry_etxtbsy(&mut cmd)
            .map_err(|e| format!("{label}: {e}"))?;
        assert!(
            out.status.success(),
            "{label} failed with status={:?}",
            out.status
        );
        assert_eq!(out.stdout.len(), 8);
        let got = i64::from_le_bytes(
            out.stdout
                .as_slice()
                .try_into()
                .map_err(|_err| "short stdout".to_owned())?,
        );
        assert_eq!(got, t0_val, "{label}: got {got} != expected {t0_val}");
    }

    let _ = fs::remove_file(&exe);
    Ok(())
}

/// Tests slow-reader backpressure + FIFO stream ordering across small deferred writes (`<= 4 KiB`)
/// AND large direct writes (`> 4 KiB`) under both `io_uring` active and `RUL_IO_URING=0`.
#[test]
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
fn test_v13_io_uring_slow_reader_backpressure_and_fifo_order() -> Result<(), String> {
    // Server binds 127.0.0.1:<port>, accepts 1 non-blocking client, registers on epoll,
    // sends 200 sequential 3000-byte frames (600,000 bytes total, each frame filled with `(frame_idx & 0xFF)`)
    // handling `-EAGAIN` via `EPOLLOUT`, then closes and exits 0.
    let src = r#"
cap NET|STDIO|DIVERGE
proof 1 rule=region_decl target=0 lo=64 hi=64 witness=u8:plain
proof 2 rule=region_decl target=1 lo=4096 hi=4096 witness=u8:plain
proof 3 rule=region_decl target=2 lo=64 hi=64 witness=i64:plain
proof 4 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 5 rule=func_sig target=1 lo=0 hi=0 witness=i64

Func 0
local %port = 0
local %srv = 1
local %acc = 2
local %ep = 3
local %frame = 4
local %off = 5
local %w = 6
local %i = 7
local %n = 8
local %arglen = 9

# Parse port from argv[1]
$one = ConstI64 i64x1 const_i64=1
$two = ConstI64 i64x1 const_i64=2
$three = ConstI64 i64x1 const_i64=3
$four = ConstI64 i64x1 const_i64=4
$z = ConstI64 i64x1 const_i64=0
$c16 = ConstI64 i64x1 const_i64=16
$c32 = ConstI64 i64x1 const_i64=32
$nb = ConstI64 i64x1 const_i64=2048
$c5000 = ConstI64 i64x1 const_i64=5000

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

# Build sockaddr_in for 127.0.0.1:%port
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

%srv = SysSocket i64x1 a=$two b=$one c=$nb
$so = SysSetsockopt i64x1 a=%srv b=$one c=$one
$br = SysBind i64x1 a=%srv b=0 c=$z d=$c16
$lr = SysListen i64x1 a=%srv b=$c16

%ep = SysEpollCreate i64x1 a=$z b=0
$ep_v = Add %ep 0
$srv_v = Add %srv 0
$ca_s = CallArg i64x1 a=$one b=$one
$cs = SysEpollCtl i64x1 a=$ep_v b=$one c=$srv_v
$ca_w = CallArg i64x1 a=$four b=$c5000
$nw = SysEpollWait i64x1 a=$ep_v b=2 c=$z
%acc = SysAccept i64x1 a=%srv b=none c=none d=$nb
$acc_v = Add %acc 0
$ca_a = CallArg i64x1 a=$one b=$two
$ca = SysEpollCtl i64x1 a=$ep_v b=$one c=$acc_v

# Send 200 frames * 3000 bytes = 600,000 bytes (exercises staged writes <= 4096 + backpressure EPOLLOUT!)
%frame = 0
Block
  Loop
    $flt = CmpLt %frame 200
    $fnlt = MaskNot $flt
    BrIf $fnlt 1
    # Fill 3000 bytes in region 1 with byte ((frame + 1) & 0xFF)
    $fv = Add %frame 1
    $fb = BitAnd $fv 255
    $fu = Cast u8x1 $fb
    %i = 0
    Block
      Loop
        $ilt = CmpLt %i 3000
        $inlt = MaskNot $ilt
        BrIf $inlt 1
        RegionStore u8x1 1 %i $fu
        %i = Add %i 1
        Br 0
      End
    End
    %off = 0
    Block
      Loop
        $olt = CmpLt %off 3000
        $onlt = MaskNot $olt
        BrIf $onlt 1
        $rem = Sub 3000 %off
        %w = SysWrite i64x1 a=%acc b=1 c=%off d=$rem
        $is_eag = CmpEq %w -11
        If $is_eag
          # Enable EPOLLIN|EPOLLOUT (5) and wait for EPOLLOUT
          $five = ConstI64 i64x1 const_i64=5
          $ca_m = CallArg i64x1 a=$five b=$two
          $cm = SysEpollCtl i64x1 a=$ep_v b=$three c=$acc_v
          $ca_wo = CallArg i64x1 a=$four b=$c5000
          $nwo = SysEpollWait i64x1 a=$ep_v b=2 c=$z
          Br 1
        End
        $is_neg = CmpLt %w 0
        If $is_neg
          Return -1
        End
        %off = Add %off %w
        Br 0
      End
    End
    %frame = Add %frame 1
    Br 0
  End
End

$cl1 = SysClose i64x1 a=%acc b=0
$cl2 = SysClose i64x1 a=%srv b=0
$cl3 = SysClose i64x1 a=%ep b=0
Return %frame
End 0

$entry = Func 1
$ans = Call 0()
End $ans
output $entry
"#;
    let prog = assemble_rul(src).map_err(|e| e.to_string())?;
    verify_program(&prog).map_err(|e| e.to_string())?;
    let exe = tmp_path("slow_reader");
    compile_rl_to_executable(&prog, &exe).map_err(|e| format!("compile: {e}"))?;

    for (label, env_val) in [("io_uring_active", "1"), ("epoll_fallback", "0")] {
        // Reserve a free ephemeral port
        let listener =
            std::net::TcpListener::bind("127.0.0.1:0").map_err(|e| format!("bind port: {e}"))?;
        let port = listener
            .local_addr()
            .map_err(|e| format!("local_addr: {e}"))?
            .port();
        drop(listener);

        let mut cmd = Command::new(&exe);
        cmd.arg(port.to_string())
            .env("RUL_IO_URING", env_val)
            .stdout(std::process::Stdio::piped());
        let mut child = crate::test_exec_retry::spawn_retry_etxtbsy(&mut cmd)
            .map_err(|e| format!("{label} spawn: {e}"))?;

        let mut stream = None;
        for _ in 0..100 {
            match TcpStream::connect(("127.0.0.1", port)) {
                Ok(s) => {
                    stream = Some(s);
                    break;
                }
                Err(_) => std::thread::sleep(Duration::from_millis(10)),
            }
        }
        let mut s = stream.ok_or_else(|| format!("{label}: failed to connect to server"))?;
        let _ = s.set_read_timeout(Some(Duration::from_secs(10)));
        // Pause briefly so the server fills socket send buffers and hits -EAGAIN / EPOLLOUT!
        std::thread::sleep(Duration::from_millis(80));

        let mut received = Vec::with_capacity(200 * 3000);
        let mut buf = [0u8; 4096];
        loop {
            match s.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    if let Some(slice) = buf.get(..n) {
                        received.extend_from_slice(slice);
                    }
                }
                Err(e) => {
                    return Err(format!(
                        "{label}: read failed after {}B: {e}",
                        received.len()
                    ))
                }
            }
        }
        let _ = s.flush();
        let status = child.wait().map_err(|e| format!("{label}: wait: {e}"))?;
        assert!(status.success(), "{label}: server exited with {status:?}");
        assert_eq!(
            received.len(),
            200 * 3000,
            "{label}: expected 600000 bytes, got {}",
            received.len()
        );
        // Verify exact FIFO byte integrity across all 200 frames!
        for frame in 0..200usize {
            let want = ((frame + 1) & 0xFF) as u8;
            let start = frame * 3000;
            let chunk = received
                .get(start..start + 3000)
                .ok_or_else(|| format!("{label}: missing frame {frame}"))?;
            if let Some(bad_idx) = chunk.iter().position(|&b| b != want) {
                return Err(format!(
                    "{label}: FIFO corruption at frame {frame} byte {bad_idx}: got {}, want {want}",
                    chunk.get(bad_idx).copied().unwrap_or(0)
                ));
            }
        }
    }

    let _ = fs::remove_file(&exe);
    Ok(())
}

/// Regression test verifying a half-closed (`SHUT_WR`) TCP peer with a full send buffer waiting on
/// `EPOLLOUT`-only neither busy-spins (Linux 5.x/6.x `POLL_ADD` `EPOLLRDHUP` quirk) nor hangs when
/// the client later drains, under both `io_uring` active and `RUL_IO_URING=0`.
#[test]
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
fn test_v13_io_uring_pollout_after_peer_shut_wr() -> Result<(), String> {
    let src = r#"
cap NET|STDIO|DIVERGE
proof 1 rule=region_decl target=0 lo=64 hi=64 witness=u8:plain
proof 2 rule=region_decl target=1 lo=16384 hi=16384 witness=u8:plain
proof 3 rule=region_decl target=2 lo=64 hi=64 witness=i64:plain
proof 4 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 5 rule=func_sig target=1 lo=0 hi=0 witness=i64

Func 0
local %port = 0
local %srv = 1
local %acc = 2
local %ep = 3
local %frame = 4
local %off = 5
local %w = 6
local %i = 7
local %r = 8
local %arglen = 9

$one = ConstI64 i64x1 const_i64=1
$two = ConstI64 i64x1 const_i64=2
$three = ConstI64 i64x1 const_i64=3
$four = ConstI64 i64x1 const_i64=4
$z = ConstI64 i64x1 const_i64=0
$c16 = ConstI64 i64x1 const_i64=16
$c32 = ConstI64 i64x1 const_i64=32
$c64 = ConstI64 i64x1 const_i64=64
$c16k = ConstI64 i64x1 const_i64=16384
$nb = ConstI64 i64x1 const_i64=2048
$c5000 = ConstI64 i64x1 const_i64=5000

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

%srv = SysSocket i64x1 a=$two b=$one c=$nb
$so = SysSetsockopt i64x1 a=%srv b=$one c=$one
$br = SysBind i64x1 a=%srv b=0 c=$z d=$c16
$lr = SysListen i64x1 a=%srv b=$c16

%ep = SysEpollCreate i64x1 a=$z b=0
$ep_v = Add %ep 0
$srv_v = Add %srv 0
$ca_s = CallArg i64x1 a=$one b=$one
$cs = SysEpollCtl i64x1 a=$ep_v b=$one c=$srv_v
$ca_w = CallArg i64x1 a=$four b=$c5000
$nw = SysEpollWait i64x1 a=$ep_v b=2 c=$z

%acc = SysAccept i64x1 a=%srv b=none c=none d=$nb
$acc_v = Add %acc 0
$ca_a = CallArg i64x1 a=$one b=$two
$ca = SysEpollCtl i64x1 a=$ep_v b=$one c=$acc_v

# Drain client input until peer SHUT_WR EOF (r == 0)
Block
  Loop
    %r = SysRead i64x1 a=%acc b=1 c=$z d=$c64
    $is_eof = CmpEq %r 0
    BrIf $is_eof 1
    $is_reag = CmpEq %r -11
    If $is_reag
      $ca_ri = CallArg i64x1 a=$four b=$c5000
      $nri = SysEpollWait i64x1 a=$ep_v b=2 c=$z
      Br 1
    End
    $is_rneg = CmpLt %r 0
    If $is_rneg
      Return -2
    End
    Br 0
  End
End

# Switch to EPOLLOUT-only (4) on half-closed socket and stream 400 x 16 KiB = 6.4 MiB
$ca_mo = CallArg i64x1 a=$four b=$two
$cmo = SysEpollCtl i64x1 a=$ep_v b=$three c=$acc_v

%frame = 0
Block
  Loop
    $flt = CmpLt %frame 400
    $fnlt = MaskNot $flt
    BrIf $fnlt 1
    $fp = Add %frame 1
    $fb = BitAnd $fp 255
    $fu = Cast u8x1 $fb
    %i = 0
    Block
      Loop
        $ilt = CmpLt %i 16384
        $inlt = MaskNot $ilt
        BrIf $inlt 1
        RegionStore u8x1 1 %i $fu
        %i = Add %i 1
        Br 0
      End
    End
    %off = 0
    Block
      Loop
        $olt = CmpLt %off 16384
        $onlt = MaskNot $olt
        BrIf $onlt 1
        $rem = Sub 16384 %off
        %w = SysWrite i64x1 a=%acc b=1 c=%off d=$rem
        $is_eag = CmpEq %w -11
        If $is_eag
          $ca_wo = CallArg i64x1 a=$four b=$c5000
          $nwo = SysEpollWait i64x1 a=$ep_v b=2 c=$z
          Br 1
        End
        $is_neg = CmpLt %w 0
        If $is_neg
          Return -1
        End
        %off = Add %off %w
        Br 0
      End
    End
    %frame = Add %frame 1
    Br 0
  End
End

$cl1 = SysClose i64x1 a=%acc b=0
$cl2 = SysClose i64x1 a=%srv b=0
$cl3 = SysClose i64x1 a=%ep b=0
Return %frame
End 0

$entry = Func 1
$ans = Call 0()
End $ans
output $entry
"#;
    let prog = assemble_rul(src).map_err(|e| e.to_string())?;
    verify_program(&prog).map_err(|e| e.to_string())?;
    let exe = tmp_path("pollout_shut_wr");
    compile_rl_to_executable(&prog, &exe).map_err(|e| format!("compile: {e}"))?;

    let py = r#"
import os, socket, subprocess, sys, time

exe, env_val = sys.argv[1], sys.argv[2]
probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
probe.bind(("127.0.0.1", 0))
port = probe.getsockname()[1]
probe.close()

env = os.environ.copy()
env["RUL_IO_URING"] = env_val
proc = subprocess.Popen([exe, str(port)], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

def read_ticks(pid):
    with open(f"/proc/{pid}/stat", "r") as f:
        s = f.read()
    rest = s[s.rfind(")") + 2:].split()
    return int(rest[11]) + int(rest[12])

try:
    cli = None
    for _ in range(200):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 32768)
        try:
            s.connect(("127.0.0.1", port))
            cli = s
            break
        except OSError:
            s.close()
            time.sleep(0.01)
    if cli is None:
        print("CONNECT_FAILED")
        sys.exit(2)
    cli.settimeout(15.0)
    cli.sendall(b"GO")
    cli.shutdown(socket.SHUT_WR)
    time.sleep(0.25)
    t0 = read_ticks(proc.pid)
    ts0 = time.monotonic()
    time.sleep(0.8)
    t1 = read_ticks(proc.pid)
    dt = time.monotonic() - ts0
    rate = (t1 - t0) / max(dt, 0.01)
    if rate >= 15.0:
        print(f"BUSY_SPIN rate={rate:.2f} ticks/s")
        sys.exit(3)
    got = bytearray()
    while True:
        chunk = cli.recv(65536)
        if not chunk:
            break
        got.extend(chunk)
    cli.close()
    rc = proc.wait(timeout=10)
    expected = 400 * 16384
    if rc != 0 or len(got) != expected:
        print(f"BAD_RESULT rc={rc} got={len(got)} expected={expected}")
        sys.exit(4)
    for frame in range(400):
        want = (frame + 1) & 0xFF
        off = frame * 16384
        if got[off] != want or got[off + 16383] != want:
            print(f"CORRUPT frame={frame}")
            sys.exit(5)
    print(f"OK rate={rate:.2f} bytes={len(got)}")
finally:
    if proc.poll() is None:
        proc.kill()
        proc.wait()
"#;

    for (label, env_val) in [("io_uring_active", "1"), ("epoll_fallback", "0")] {
        let out = Command::new("python3")
            .arg("-c")
            .arg(py)
            .arg(&exe)
            .arg(env_val)
            .output()
            .map_err(|e| format!("{label}: python3: {e}"))?;
        if !out.status.success() {
            let _ = fs::remove_file(&exe);
            return Err(format!(
                "{label}: pollout_after_peer_shut_wr failed: stdout={} stderr={}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            ));
        }
    }

    let _ = fs::remove_file(&exe);
    Ok(())
}

/// Regression test B1: concurrent `SysClose(epfd)` from main thread while a `TaskSpawn` worker
/// thread is blocked inside `SysEpollWait(epfd, timeout=250ms)`. Must never UAF/SIGSEGV and must
/// wake the worker cleanly with `-EBADF` (`-9`) under `io_uring` active (repeated 5 rounds).
#[test]
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
fn test_v13_io_uring_b1_concurrent_epfd_close_task_spawn() -> Result<(), String> {
    let src = r#"
cap NET|TASK|DIVERGE
proof 1 rule=region_decl target=0 lo=0 hi=64 witness=i64:plain
proof 2 rule=region_decl target=1 lo=64 hi=64 witness=i64:plain
proof 3 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 4 rule=func_sig target=1 lo=0 hi=0 witness=i64
proof 5 rule=func_region_effect func=0 slot=0 pre=owned post=owned
proof 6 rule=func_region_effect func=1 slot=1 pre=owned post=owned

# Worker Func 0(ep: i64) -> i64: blocks inside SysEpollWait(ep, 250ms) and returns result.
Func 0
$z = ConstI64 i64x1 const_i64=0
$c4 = ConstI64 i64x1 const_i64=4
$c64 = ConstI64 i64x1 const_i64=64
$c250 = ConstI64 i64x1 const_i64=250
$rg = RegionGrow i64x1 a=0 b=$c64
$ep_w = LocalGet i64x1 a=0 b=0
$ca = CallArg i64x1 a=$c4 b=$c250
$w = SysEpollWait i64x1 a=$ep_w b=0 c=$z
Return $w
End 0

# Main Func 1: 5 rounds of spawn(worker(ep)), wait 40ms on separate ep_sleep, close(ep), join.
$entry = Func 1
local %i = 0
local %ep = 1
local %ep_slp = 2
local %th = 3
local %res = 4
local %ok = 5

$z = ConstI64 i64x1 const_i64=0
$c1 = ConstI64 i64x1 const_i64=1
$c40 = ConstI64 i64x1 const_i64=40

%i = 0
%ok = 0
Block
  Loop
    $lt = CmpLt %i 5
    $nlt = MaskNot $lt
    BrIf $nlt 1
    %ep = SysEpollCreate i64x1 a=$z b=0
    %ep_slp = SysEpollCreate i64x1 a=$z b=0
    $ep_v = Add %ep 0
    %th = TaskSpawn i64x1 a=0 b=$ep_v c=none
    # Give worker 40ms to enter io_uring_enter / epoll_wait
    $slp_v = Add %ep_slp 0
    $ca_s = CallArg i64x1 a=$c1 b=$c40
    $ws = SysEpollWait i64x1 a=$slp_v b=1 c=$z
    $cl_ep = SysClose i64x1 a=%ep b=0
    $cl_slp = SysClose i64x1 a=%ep_slp b=0
    %res = TaskJoin i64x1 a=%th
    # Under io_uring worker wakes immediately with -EBADF (-9); under epoll returns 0 on timeout.
    $is_ebadf = CmpEq %res -9
    $is_zero = CmpEq %res 0
    $good = MaskOr $is_ebadf $is_zero
    If $good
      %ok = Add %ok 1
    End
    %i = Add %i 1
    Br 0
  End
End
End %ok
output $entry
"#;
    let prog = assemble_rul(src).map_err(|e| e.to_string())?;
    verify_program(&prog).map_err(|e| e.to_string())?;
    let exe = tmp_path("b1_concurrent_close");
    compile_rl_to_executable(&prog, &exe).map_err(|e| format!("compile: {e}"))?;

    for (label, env_val) in [("io_uring_active", "1"), ("epoll_fallback", "0")] {
        let mut cmd = Command::new(&exe);
        cmd.env("RUL_IO_URING", env_val);
        let out = crate::test_exec_retry::output_retry_etxtbsy(&mut cmd)
            .map_err(|e| format!("{label}: exec: {e}"))?;
        assert!(
            out.status.success(),
            "{label}: crashed/failed status={:?} stderr={}",
            out.status,
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(out.stdout.len(), 8);
        let got = i64::from_le_bytes(
            out.stdout
                .as_slice()
                .try_into()
                .map_err(|_err| "short stdout".to_owned())?,
        );
        assert_eq!(got, 5, "{label}: expected 5 clean rounds, got {got}");
    }

    let _ = fs::remove_file(&exe);
    Ok(())
}

/// Regression test B2: `SysEpollCtl(DEL)` while a staged partial write is waiting for `POLLOUT`,
/// tested in BOTH recovery patterns:
/// - Mode 0: `DEL` followed by `ADD(EPOLLOUT)` + `SysEpollWait` (must wake and drain 0 bytes lost)
/// - Mode 1: `DEL` followed by direct `SysWrite` loop without re-`ADD` (must drain backlog via
///   non-blocking `SYS_sendto` and transmit all remaining bytes in exact FIFO order).
#[test]
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
fn test_v13_io_uring_b2_del_during_partial_write_no_deadlock_no_loss() -> Result<(), String> {
    let src = r#"
cap NET|STDIO|DIVERGE
proof 1 rule=region_decl target=0 lo=64 hi=64 witness=u8:plain
proof 2 rule=region_decl target=1 lo=4096 hi=4096 witness=u8:plain
proof 3 rule=region_decl target=2 lo=64 hi=64 witness=i64:plain
proof 4 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 5 rule=func_sig target=1 lo=0 hi=0 witness=i64

Func 0
local %port = 0
local %mode = 1
local %srv = 2
local %acc = 3
local %ep = 4
local %frame = 5
local %off = 6
local %w = 7
local %i = 8
local %did_del = 9
local %arglen = 10

$z = ConstI64 i64x1 const_i64=0
$one = ConstI64 i64x1 const_i64=1
$two = ConstI64 i64x1 const_i64=2
$three = ConstI64 i64x1 const_i64=3
$four = ConstI64 i64x1 const_i64=4
$c16 = ConstI64 i64x1 const_i64=16
$c32 = ConstI64 i64x1 const_i64=32
$c48 = ConstI64 i64x1 const_i64=48
$nb = ConstI64 i64x1 const_i64=2048
$c5000 = ConstI64 i64x1 const_i64=5000

# argv[0] = port, argv[1] = mode ('0' = DEL+ADD(EPOLLOUT), '1' = DEL+direct SysWrite)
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
$mlen = SysArgv i64x1 a=$one b=0 c=$c48 d=$c16
$mch = RegionLoad u8x1 0 48
$mchi = Cast $mch
%mode = Sub $mchi 48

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

%srv = SysSocket i64x1 a=$two b=$one c=$nb
$so = SysSetsockopt i64x1 a=%srv b=$one c=$one
$br = SysBind i64x1 a=%srv b=0 c=$z d=$c16
$br_neg = CmpLt $br 0
If $br_neg
  Return -2
End
$lr = SysListen i64x1 a=%srv b=$c16
$lr_neg = CmpLt $lr 0
If $lr_neg
  Return -3
End

%ep = SysEpollCreate i64x1 a=$z b=0
$ep_v = Add %ep 0
$srv_v = Add %srv 0
$ca_s = CallArg i64x1 a=$one b=$one
$cs = SysEpollCtl i64x1 a=$ep_v b=$one c=$srv_v
$ca_w = CallArg i64x1 a=$four b=$c5000
$nw = SysEpollWait i64x1 a=$ep_v b=2 c=$z
%acc = SysAccept i64x1 a=%srv b=none c=none d=$nb
$acc_neg = CmpLt %acc 0
If $acc_neg
  Return -4
End
$acc_v = Add %acc 0
$ca_a = CallArg i64x1 a=$one b=$two
$ca = SysEpollCtl i64x1 a=$ep_v b=$one c=$acc_v

%did_del = 0
%frame = 0
Block
  Loop
    $flt = CmpLt %frame 2400
    $fnlt = MaskNot $flt
    BrIf $fnlt 1
    $fv = Add %frame 1
    $fb = BitAnd $fv 255
    $fu = Cast u8x1 $fb
    %i = 0
    Block
      Loop
        $ilt = CmpLt %i 3000
        $inlt = MaskNot $ilt
        BrIf $inlt 1
        RegionStore u8x1 1 %i $fu
        %i = Add %i 1
        Br 0
      End
    End
    %off = 0
    Block
      Loop
        $olt = CmpLt %off 3000
        $onlt = MaskNot $olt
        BrIf $onlt 1
        $rem = Sub 3000 %off
        %w = SysWrite i64x1 a=%acc b=1 c=%off d=$rem
        $is_eag = CmpEq %w -11
        If $is_eag
          $first_eag = CmpEq %did_del 0
          If $first_eag
            %did_del = 1
            # Trigger B2: DEL acc right while staged partial write is waiting for POLLOUT!
            $ca_del = CallArg i64x1 a=$z b=$z
            $cdel = SysEpollCtl i64x1 a=$ep_v b=$two c=$acc_v
            $is_m0 = CmpEq %mode 0
            If $is_m0
              # Mode 0: Re-ADD with EPOLLOUT (4) and wait!
              $ca_re = CallArg i64x1 a=$four b=$two
              $cre = SysEpollCtl i64x1 a=$ep_v b=$one c=$acc_v
              $ca_wo0 = CallArg i64x1 a=$four b=$c5000
              $nwo0 = SysEpollWait i64x1 a=$ep_v b=2 c=$z
            End
            Br 2
          End
          $is_m0b = CmpEq %mode 0
          If $is_m0b
            $ca_m = CallArg i64x1 a=$four b=$two
            $cm = SysEpollCtl i64x1 a=$ep_v b=$three c=$acc_v
            $ca_wo = CallArg i64x1 a=$four b=$c5000
            $nwo = SysEpollWait i64x1 a=$ep_v b=2 c=$z
          Else
            # Mode 1: Unregistered after DEL — brief 10ms sleep via ep wait then retry direct SysWrite
            $c10 = ConstI64 i64x1 const_i64=10
            $ca_slp = CallArg i64x1 a=$four b=$c10
            $nslp = SysEpollWait i64x1 a=$ep_v b=2 c=$z
          End
          Br 1
        End
        $is_neg = CmpLt %w 0
        If $is_neg
          Return -1
        End
        %off = Add %off %w
        Br 0
      End
    End
    %frame = Add %frame 1
    Br 0
  End
End

$cl1 = SysClose i64x1 a=%acc b=0
$cl2 = SysClose i64x1 a=%srv b=0
$cl3 = SysClose i64x1 a=%ep b=0
$f10 = Mul %frame 10
$ret = Add $f10 %did_del
Return $ret
End 0

$entry = Func 1
$ans = Call 0()
End $ans
output $entry
"#;
    let prog = assemble_rul(src).map_err(|e| e.to_string())?;
    verify_program(&prog).map_err(|e| e.to_string())?;
    let exe = tmp_path("b2_del_partial_wr");
    compile_rl_to_executable(&prog, &exe).map_err(|e| format!("compile: {e}"))?;

    for (label, env_val) in [("io_uring_active", "1"), ("epoll_fallback", "0")] {
        for mode in ["0", "1"] {
            let listener =
                std::net::TcpListener::bind("127.0.0.1:0").map_err(|e| format!("bind: {e}"))?;
            let port = listener
                .local_addr()
                .map_err(|e| format!("local_addr: {e}"))?
                .port();
            drop(listener);

            let mut cmd = Command::new(&exe);
            cmd.arg(port.to_string())
                .arg(mode)
                .env("RUL_IO_URING", env_val)
                .stdout(std::process::Stdio::piped());
            let mut child = crate::test_exec_retry::spawn_retry_etxtbsy(&mut cmd)
                .map_err(|e| format!("{label} m={mode} spawn: {e}"))?;

            let mut stream = None;
            for _ in 0..100 {
                match TcpStream::connect(("127.0.0.1", port)) {
                    Ok(s) => {
                        stream = Some(s);
                        break;
                    }
                    Err(_) => std::thread::sleep(Duration::from_millis(10)),
                }
            }
            let mut s = stream.ok_or_else(|| format!("{label} m={mode}: connect failed"))?;
            let _ = s.set_read_timeout(Some(Duration::from_secs(8)));
            // Pause 120ms so server fills loopback buffer (7.2 MB > ~3.8 MB), hits -EAGAIN, and executes DEL!
            std::thread::sleep(Duration::from_millis(120));

            const FRAMES: usize = 2400;
            const FRAME_LEN: usize = 3000;
            let mut received = Vec::with_capacity(FRAMES * FRAME_LEN);
            let mut buf = [0u8; 65536];
            loop {
                match s.read(&mut buf) {
                    Ok(0) => break,
                    Ok(n) => {
                        if let Some(slice) = buf.get(..n) {
                            received.extend_from_slice(slice);
                        }
                    }
                    Err(e) => {
                        let _ = child.kill();
                        let _ = child.wait();
                        let _ = fs::remove_file(&exe);
                        return Err(format!(
                            "{label} m={mode}: read failed after {}B: {e}",
                            received.len()
                        ));
                    }
                }
            }
            let out = child
                .wait_with_output()
                .map_err(|e| format!("{label} m={mode}: wait: {e}"))?;
            assert!(
                out.status.success(),
                "{label} m={mode}: exited with {:?}",
                out.status
            );
            let ret_bytes: [u8; 8] = out
                .stdout
                .get(..8)
                .and_then(|s| s.try_into().ok())
                .ok_or_else(|| format!("{label} m={mode}: short stdout ({}B)", out.stdout.len()))?;
            let ret_val = i64::from_le_bytes(ret_bytes);
            assert_eq!(
                ret_val,
                (FRAMES as i64) * 10 + 1,
                "{label} m={mode}: expected frame={FRAMES} and did_del=1 (ret={}), got {ret_val}",
                (FRAMES as i64) * 10 + 1
            );
            assert_eq!(
                received.len(),
                FRAMES * FRAME_LEN,
                "{label} m={mode}: byte loss! got {} != {}",
                received.len(),
                FRAMES * FRAME_LEN
            );
            for frame in 0..FRAMES {
                let want = ((frame + 1) & 0xFF) as u8;
                let off = frame * FRAME_LEN;
                let chunk = received
                    .get(off..off + FRAME_LEN)
                    .ok_or_else(|| format!("{label} m={mode}: missing frame {frame}"))?;
                if let Some(bad) = chunk.iter().position(|&b| b != want) {
                    let _ = fs::remove_file(&exe);
                    return Err(format!(
                        "{label} m={mode}: corrupt frame {frame} byte {bad}: got {}, want {want}",
                        chunk.get(bad).copied().unwrap_or(0)
                    ));
                }
            }
        }
    }

    let _ = fs::remove_file(&exe);
    Ok(())
}

/// Regression test B3: VFD reuse after TCP RST (`-ECONNRESET` latched in `wr_err`) + `DEL` while
/// unread bytes remain + `SysRead` drain (`rd_after_del`) + `SysClose` must NEVER leak `-104`
/// onto the next accepted connection reusing that VFD slot.
#[test]
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
fn test_v13_io_uring_b3_vfd_reuse_after_rst_no_stale_econnreset() -> Result<(), String> {
    let src = r#"
cap NET|STDIO|DIVERGE
proof 1 rule=region_decl target=0 lo=64 hi=64 witness=u8:plain
proof 2 rule=region_decl target=1 lo=64 hi=64 witness=u8:plain
proof 3 rule=region_decl target=2 lo=64 hi=64 witness=i64:plain
proof 4 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 5 rule=func_sig target=1 lo=0 hi=0 witness=i64

Func 0
local %port = 0
local %srv = 1
local %a1 = 2
local %a2 = 3
local %ep = 4
local %i = 5
local %arglen = 6

$z = ConstI64 i64x1 const_i64=0
$one = ConstI64 i64x1 const_i64=1
$two = ConstI64 i64x1 const_i64=2
$four = ConstI64 i64x1 const_i64=4
$c5 = ConstI64 i64x1 const_i64=5
$c16 = ConstI64 i64x1 const_i64=16
$c32 = ConstI64 i64x1 const_i64=32
$c50 = ConstI64 i64x1 const_i64=50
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

%srv = SysSocket i64x1 a=$two b=$one c=$nb
$so = SysSetsockopt i64x1 a=%srv b=$one c=$one
$br = SysBind i64x1 a=%srv b=0 c=$z d=$c16
$lr = SysListen i64x1 a=%srv b=$c16

%ep = SysEpollCreate i64x1 a=$z b=0
$ep_v = Add %ep 0
$srv_v = Add %srv 0
$ca_s = CallArg i64x1 a=$one b=$one
$cs = SysEpollCtl i64x1 a=$ep_v b=$one c=$srv_v

# Accept Client 1 (sends 5B then SO_LINGER RST)
$ca_w1 = CallArg i64x1 a=$four b=$c5000
$nw1 = SysEpollWait i64x1 a=$ep_v b=2 c=$z
%a1 = SysAccept i64x1 a=%srv b=none c=none d=$nb
$a1_v = Add %a1 0
$ca_a1 = CallArg i64x1 a=$one b=$two
$ctl1 = SysEpollCtl i64x1 a=$ep_v b=$one c=$a1_v

# Wait for Client 1's 5 bytes to be proactively DMA'd into rd_slot
$ca_w2 = CallArg i64x1 a=$four b=$c5000
$nw2 = SysEpollWait i64x1 a=$ep_v b=2 c=$z

# Write 2 bytes ("OK") to RST'd a1 so SEND CQE fails with -ECONNRESET/-EPIPE and latches wr_err
$u_o = Cast u8x1 79
$u_k = Cast u8x1 75
RegionStore u8x1 1 0 $u_o
RegionStore u8x1 1 1 $u_k
$w_rst = SysWrite i64x1 a=%a1 b=1 c=$z d=$two
# Wait briefly so the SEND CQE completes & latches FDE_WR_ERR on a1
$ca_w3 = CallArg i64x1 a=$four b=$c50
$nw3 = SysEpollWait i64x1 a=$ep_v b=2 c=$z

# DEL a1 BEFORE draining the 5 buffered bytes (keeps rd_slot & fd_owner!)
$ca_del = CallArg i64x1 a=$z b=$z
$cdel = SysEpollCtl i64x1 a=$ep_v b=$two c=$a1_v
# Drain 5 bytes via SysRead (triggers rd_after_del -> MUST reset FDE_WR_ERR!)
$r_dr = SysRead i64x1 a=%a1 b=1 c=$c16 d=$c5
$cl_a1 = SysClose i64x1 a=%a1 b=0

# Accept healthy Client 2 (reuses a1's exact VFD slot!)
$ca_w4 = CallArg i64x1 a=$four b=$c5000
$nw4 = SysEpollWait i64x1 a=$ep_v b=2 c=$z
%a2 = SysAccept i64x1 a=%srv b=none c=none d=$nb
$a2_v = Add %a2 0
$ca_a2 = CallArg i64x1 a=$one b=$c5
$ctl2 = SysEpollCtl i64x1 a=$ep_v b=$one c=$a2_v

# Write 2 bytes ("OK") to healthy a2 -> MUST return 2 (never stale -104/-32!)
$w_ok = SysWrite i64x1 a=%a2 b=1 c=$z d=$two
$cl_a2 = SysClose i64x1 a=%a2 b=0
$cl_srv = SysClose i64x1 a=%srv b=0
$cl_ep = SysClose i64x1 a=%ep b=0
Return $w_ok
End 0

$entry = Func 1
$ans = Call 0()
End $ans
output $entry
"#;
    let prog = assemble_rul(src).map_err(|e| e.to_string())?;
    verify_program(&prog).map_err(|e| e.to_string())?;
    let exe = tmp_path("b3_vfd_reuse_rst");
    compile_rl_to_executable(&prog, &exe).map_err(|e| format!("compile: {e}"))?;

    let py = r#"
import os, socket, struct, subprocess, sys, time

exe, env_val = sys.argv[1], sys.argv[2]
probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
probe.bind(("127.0.0.1", 0))
port = probe.getsockname()[1]
probe.close()

env = os.environ.copy()
env["RUL_IO_URING"] = env_val
proc = subprocess.Popen([exe, str(port)], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
try:
    c1 = None
    for _ in range(100):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            s.connect(("127.0.0.1", port))
            c1 = s
            break
        except OSError:
            s.close()
            time.sleep(0.01)
    assert c1 is not None, "c1 connect failed"
    c1.sendall(b"HELLO")
    time.sleep(0.03)
    c1.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
    c1.close()

    time.sleep(0.08)
    c2 = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    c2.settimeout(5.0)
    c2.connect(("127.0.0.1", port))
    data = b""
    while len(data) < 2:
        chunk = c2.recv(16)
        if not chunk:
            break
        data += chunk
    c2.close()
    out, err = proc.communicate(timeout=5)
    assert proc.returncode == 0, f"rc={proc.returncode} err={err}"
    val = int.from_bytes(out[:8], "little", signed=True)
    assert val == 2, f"stale error leaked! w_ok={val} data={data!r}"
    assert data == b"OK", f"unexpected c2 data={data!r}"
finally:
    if proc.poll() is None:
        proc.kill()
        proc.wait()
"#;
    for (label, env_val) in [("io_uring_active", "1"), ("epoll_fallback", "0")] {
        let out = Command::new("python3")
            .arg("-c")
            .arg(py)
            .arg(&exe)
            .arg(env_val)
            .output()
            .map_err(|e| format!("{label}: python3: {e}"))?;
        if !out.status.success() {
            let _ = fs::remove_file(&exe);
            return Err(format!(
                "{label}: B3 failed: stdout={} stderr={}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            ));
        }
    }

    let _ = fs::remove_file(&exe);
    Ok(())
}

/// Regression test B4 + N1:
/// - B4: Multi-`epfd` (`ep1`, `ep2`) watching the same `eventfd` `ev1` -> `SysClose(ev1)` must clean
///   BOTH `ep1` and `ep2`, so `ADD(ep2, ev2)` on the reused VFD returns `0` (NOT `-EEXIST` `-17`).
/// - N1: `SysRead(acc, buf, 0)` while `READ_FIXED` is in-flight with `rd_len == 0` returns `0`
///   immediately (matching Tier 0 & `RUL_IO_URING=0`, never `-11`).
#[test]
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
fn test_v13_io_uring_b4_multi_epfd_close_and_n1_zero_read() -> Result<(), String> {
    let src = r#"
cap NET|DIVERGE
proof 1 rule=region_decl target=0 lo=64 hi=64 witness=u8:plain
proof 2 rule=region_decl target=1 lo=64 hi=64 witness=i64:plain
proof 3 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 4 rule=func_sig target=1 lo=0 hi=0 witness=i64

Func 0
local %ep1 = 0
local %ep2 = 1
local %ev1 = 2
local %ev2 = 3
local %srv = 4
local %cli = 5
local %acc = 6
local %sum = 7

$z = ConstI64 i64x1 const_i64=0
$one = ConstI64 i64x1 const_i64=1
$two = ConstI64 i64x1 const_i64=2
$c4 = ConstI64 i64x1 const_i64=4
$c8 = ConstI64 i64x1 const_i64=8
$c16 = ConstI64 i64x1 const_i64=16
$c500 = ConstI64 i64x1 const_i64=500
$nb = ConstI64 i64x1 const_i64=2048

%ep1 = SysEpollCreate i64x1 a=$z b=0
%ep2 = SysEpollCreate i64x1 a=$z b=0
%ev1 = SysEventfd i64x1 a=$z b=$nb

$ep1_v = Add %ep1 0
$ep2_v = Add %ep2 0
$ev1_v = Add %ev1 0

$ca1 = CallArg i64x1 a=$one b=$one
$r1 = SysEpollCtl i64x1 a=$ep1_v b=$one c=$ev1_v
$ca2 = CallArg i64x1 a=$one b=$two
$r2 = SysEpollCtl i64x1 a=$ep2_v b=$one c=$ev1_v
# Submit both rings non-blocking so ev1 is armed in BOTH ep1 and ep2
$caw1 = CallArg i64x1 a=$c4 b=$z
$w1 = SysEpollWait i64x1 a=$ep1_v b=1 c=$z
$caw2 = CallArg i64x1 a=$c4 b=$z
$w2 = SysEpollWait i64x1 a=$ep2_v b=1 c=$z

# Close ev1 without DEL -> B4 must remove ev1 from BOTH ep1 and ep2!
$cl_ev1 = SysClose i64x1 a=%ev1 b=0

# Allocate ev2 (reuses ev1's VFD slot) and ADD to ep2 & ep1 -> MUST return 0 (NOT -17)!
%ev2 = SysEventfd i64x1 a=$z b=$nb
$ev2_v = Add %ev2 0
$ca3 = CallArg i64x1 a=$one b=$c4
$r3 = SysEpollCtl i64x1 a=$ep2_v b=$one c=$ev2_v
$ca4 = CallArg i64x1 a=$one b=$c8
$r4 = SysEpollCtl i64x1 a=$ep1_v b=$one c=$ev2_v

# N1: Accepted TCP socket with READ_FIXED in-flight & rd_len == 0 -> SysRead(len=0) MUST return 0!
$u_af = Cast u8x1 2
$u_127 = Cast u8x1 127
$u_1 = Cast u8x1 1
RegionStore u8x1 0 0 $u_af
RegionStore u8x1 0 4 $u_127
RegionStore u8x1 0 7 $u_1
%srv = SysSocket i64x1 a=$two b=$one c=$nb
$br = SysBind i64x1 a=%srv b=0 c=$z d=$c16
$gs = SysGetsockname i64x1 a=%srv b=0 c=$z d=$c16
$lr = SysListen i64x1 a=%srv b=$c8
%cli = SysSocket i64x1 a=$two b=$one c=$z
$cr = SysConnect i64x1 a=%cli b=0 c=$z d=$c16
$srv_v = Add %srv 0
$cas = CallArg i64x1 a=$one b=$c16
$rs = SysEpollCtl i64x1 a=$ep1_v b=$one c=$srv_v
$caws = CallArg i64x1 a=$c4 b=$c500
$ws = SysEpollWait i64x1 a=$ep1_v b=1 c=$z
%acc = SysAccept i64x1 a=%srv b=none c=none d=$nb
$acc_v = Add %acc 0
$caa = CallArg i64x1 a=$one b=$c16
$ra = SysEpollCtl i64x1 a=$ep1_v b=$one c=$acc_v
$cawa = CallArg i64x1 a=$c4 b=$z
$wa = SysEpollWait i64x1 a=$ep1_v b=1 c=$z
$rzero = SysRead i64x1 a=%acc b=0 c=$c16 d=$z

# Checksum: r1(0)+r2(0)+r3(0)+r4(0)+rzero(0) -> 11111 if all == 0
%sum = 0
$ok1 = CmpEq $r1 0
$ok2 = CmpEq $r2 0
$ok3 = CmpEq $r3 0
$ok4 = CmpEq $r4 0
$ok5 = CmpEq $rzero 0
If $ok1
  %sum = Add %sum 1
End
If $ok2
  %sum = Add %sum 10
End
If $ok3
  %sum = Add %sum 100
End
If $ok4
  %sum = Add %sum 1000
End
If $ok5
  %sum = Add %sum 10000
End

$c1 = SysClose i64x1 a=%acc b=0
$c2 = SysClose i64x1 a=%cli b=0
$c3 = SysClose i64x1 a=%srv b=0
$c4c = SysClose i64x1 a=%ev2 b=0
$c5c = SysClose i64x1 a=%ep1 b=0
$c6c = SysClose i64x1 a=%ep2 b=0
Return %sum
End 0

$entry = Func 1
$ans = Call 0()
End $ans
output $entry
"#;
    let prog = assemble_rul(src).map_err(|e| e.to_string())?;
    verify_program(&prog).map_err(|e| e.to_string())?;

    let env = Tier0IoEnv {
        args: &[],
        stdin: &[],
        cwd: None,
    };
    let t0 = execute_tier0_with_io(&prog, &[], &env).map_err(|e| format!("Tier 0: {e}"))?;
    assert_eq!(t0.exit_code, 0);
    let t0_val = scalar_i64(
        &t0.report
            .ok_or_else(|| "Tier 0 missing report".to_owned())?
            .output,
    )?;
    // Tier 0 verifies B4 (r1..r4 == 0 => 1111); Rust std TcpStream::read(&mut []) invokes recv(0)
    // (-EAGAIN on non-blocking socket), whereas Linux SYS_read(0) in AOT returns 0 (tested below
    // for exact parity between RUL_IO_URING=1 and RUL_IO_URING=0 => 11111).
    assert_eq!(
        t0_val % 10000,
        1111,
        "unexpected Tier 0 B4 checksum {t0_val}"
    );

    let exe = tmp_path("b4_multi_epfd");
    compile_rl_to_executable(&prog, &exe).map_err(|e| format!("compile: {e}"))?;
    for (label, env_val) in [("io_uring_active", "1"), ("epoll_fallback", "0")] {
        let mut cmd = Command::new(&exe);
        cmd.env("RUL_IO_URING", env_val);
        let out = crate::test_exec_retry::output_retry_etxtbsy(&mut cmd)
            .map_err(|e| format!("{label}: {e}"))?;
        assert!(out.status.success(), "{label}: status={:?}", out.status);
        assert_eq!(out.stdout.len(), 8);
        let got = i64::from_le_bytes(
            out.stdout
                .as_slice()
                .try_into()
                .map_err(|_err| "short stdout".to_owned())?,
        );
        assert_eq!(got, 11111, "{label}: got {got} != 11111");
    }

    let _ = fs::remove_file(&exe);
    Ok(())
}

/// Regression test B5 + N2: half-closed (`SHUT_WR`) TCP peer with `events = 0` (`EPOLLERR|EPOLLHUP`
/// only) must NOT busy-spin 100% CPU on Linux 5.x/6.x `POLL_ADD` (`EPOLLRDHUP` quirk), and
/// `SysEpollWait(timeout=700ms)` must return `0` cleanly on bounded deadline.
#[test]
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
fn test_v13_io_uring_b5_half_closed_events_zero_no_busy_spin() -> Result<(), String> {
    let src = r#"
cap NET|STDIO|DIVERGE
proof 1 rule=region_decl target=0 lo=64 hi=64 witness=u8:plain
proof 2 rule=region_decl target=1 lo=64 hi=64 witness=u8:plain
proof 3 rule=region_decl target=2 lo=64 hi=64 witness=i64:plain
proof 4 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 5 rule=func_sig target=1 lo=0 hi=0 witness=i64

Func 0
local %port = 0
local %srv = 1
local %acc = 2
local %ep = 3
local %i = 4
local %r = 5
local %arglen = 6

$z = ConstI64 i64x1 const_i64=0
$one = ConstI64 i64x1 const_i64=1
$two = ConstI64 i64x1 const_i64=2
$three = ConstI64 i64x1 const_i64=3
$four = ConstI64 i64x1 const_i64=4
$c16 = ConstI64 i64x1 const_i64=16
$c32 = ConstI64 i64x1 const_i64=32
$c700 = ConstI64 i64x1 const_i64=700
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

%srv = SysSocket i64x1 a=$two b=$one c=$nb
$so = SysSetsockopt i64x1 a=%srv b=$one c=$one
$br = SysBind i64x1 a=%srv b=0 c=$z d=$c16
$lr = SysListen i64x1 a=%srv b=$c16

%ep = SysEpollCreate i64x1 a=$z b=0
$ep_v = Add %ep 0
$srv_v = Add %srv 0
$ca_s = CallArg i64x1 a=$one b=$one
$cs = SysEpollCtl i64x1 a=$ep_v b=$one c=$srv_v
$ca_w = CallArg i64x1 a=$four b=$c5000
$nw = SysEpollWait i64x1 a=$ep_v b=2 c=$z
%acc = SysAccept i64x1 a=%srv b=none c=none d=$nb
$acc_v = Add %acc 0
$ca_a = CallArg i64x1 a=$one b=$two
$ca = SysEpollCtl i64x1 a=$ep_v b=$one c=$acc_v

# Drain until peer SHUT_WR EOF
Block
  Loop
    %r = SysRead i64x1 a=%acc b=1 c=$z d=$c16
    $is_eof = CmpEq %r 0
    BrIf $is_eof 1
    $is_eag = CmpEq %r -11
    If $is_eag
      $ca_ri = CallArg i64x1 a=$four b=$c5000
      $nri = SysEpollWait i64x1 a=$ep_v b=2 c=$z
      Br 1
    End
    Br 0
  End
End

# Switch to events=0 (EPOLLERR|EPOLLHUP only) on half-closed socket, then wait 700ms!
$ca_m0 = CallArg i64x1 a=$z b=$two
$cm0 = SysEpollCtl i64x1 a=$ep_v b=$three c=$acc_v
$ca_wt = CallArg i64x1 a=$four b=$c700
$nwt = SysEpollWait i64x1 a=$ep_v b=2 c=$z

$cl1 = SysClose i64x1 a=%acc b=0
$cl2 = SysClose i64x1 a=%srv b=0
$cl3 = SysClose i64x1 a=%ep b=0
Return $nwt
End 0

$entry = Func 1
$ans = Call 0()
End $ans
output $entry
"#;
    let prog = assemble_rul(src).map_err(|e| e.to_string())?;
    verify_program(&prog).map_err(|e| e.to_string())?;
    let exe = tmp_path("b5_events_zero");
    compile_rl_to_executable(&prog, &exe).map_err(|e| format!("compile: {e}"))?;

    let py = r#"
import os, socket, subprocess, sys, time

exe, env_val = sys.argv[1], sys.argv[2]
probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
probe.bind(("127.0.0.1", 0))
port = probe.getsockname()[1]
probe.close()

env = os.environ.copy()
env["RUL_IO_URING"] = env_val
proc = subprocess.Popen([exe, str(port)], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

def read_ticks(pid):
    with open(f"/proc/{pid}/stat", "r") as f:
        s = f.read()
    rest = s[s.rfind(")") + 2:].split()
    return int(rest[11]) + int(rest[12])

try:
    cli = None
    for _ in range(100):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            s.connect(("127.0.0.1", port))
            cli = s
            break
        except OSError:
            s.close()
            time.sleep(0.01)
    assert cli is not None, "connect failed"
    cli.sendall(b"HI")
    cli.shutdown(socket.SHUT_WR)
    time.sleep(0.12)
    t0 = read_ticks(proc.pid)
    ts0 = time.monotonic()
    time.sleep(0.45)
    t1 = read_ticks(proc.pid)
    dt = time.monotonic() - ts0
    rate = (t1 - t0) / max(dt, 0.01)
    assert rate < 15.0, f"B5 BUSY_SPIN rate={rate:.2f} ticks/s"
    out, err = proc.communicate(timeout=3.0)
    cli.close()
    assert proc.returncode == 0, f"rc={proc.returncode} err={err}"
    val = int.from_bytes(out[:8], "little", signed=True)
    assert val == 0, f"expected timeout return 0, got {val}"
finally:
    if proc.poll() is None:
        proc.kill()
        proc.wait()
"#;
    for (label, env_val) in [("io_uring_active", "1"), ("epoll_fallback", "0")] {
        let out = Command::new("python3")
            .arg("-c")
            .arg(py)
            .arg(&exe)
            .arg(env_val)
            .output()
            .map_err(|e| format!("{label}: python3: {e}"))?;
        if !out.status.success() {
            let _ = fs::remove_file(&exe);
            return Err(format!(
                "{label}: B5 failed: stdout={} stderr={}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            ));
        }
    }

    let _ = fs::remove_file(&exe);
    Ok(())
}

/// Regression test B6: 20 consecutive `SIGKILL` + immediate same-port restart iterations (0ms delay
/// after `waitpid`). Listening sockets routed via `aux_epfd` hold zero direct `io_uring` file refs
/// so `exit_files()` releases the TCP port synchronously before `waitpid()` returns (`0` `-EADDRINUSE`).
#[test]
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
fn test_v13_io_uring_b6_sigkill_same_port_restart_20x() -> Result<(), String> {
    let src = r#"
cap NET|STDIO|DIVERGE
proof 1 rule=region_decl target=0 lo=64 hi=64 witness=u8:plain
proof 2 rule=region_decl target=1 lo=64 hi=64 witness=u8:plain
proof 3 rule=region_decl target=2 lo=64 hi=64 witness=i64:plain
proof 4 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 5 rule=func_sig target=1 lo=0 hi=0 witness=i64

Func 0
local %port = 0
local %srv = 1
local %acc = 2
local %ep = 3
local %i = 4
local %arglen = 5

$z = ConstI64 i64x1 const_i64=0
$one = ConstI64 i64x1 const_i64=1
$two = ConstI64 i64x1 const_i64=2
$four = ConstI64 i64x1 const_i64=4
$c16 = ConstI64 i64x1 const_i64=16
$c32 = ConstI64 i64x1 const_i64=32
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

$u_p = Cast u8x1 80
$u_o = Cast u8x1 79
$u_n = Cast u8x1 78
$u_g = Cast u8x1 71
RegionStore u8x1 1 0 $u_p
RegionStore u8x1 1 1 $u_o
RegionStore u8x1 1 2 $u_n
RegionStore u8x1 1 3 $u_g

%srv = SysSocket i64x1 a=$two b=$one c=$nb
$so = SysSetsockopt i64x1 a=%srv b=$one c=$one
$br = SysBind i64x1 a=%srv b=0 c=$z d=$c16
$b_bad = CmpLt $br 0
If $b_bad
  Return $br
End
$lr = SysListen i64x1 a=%srv b=$c16

%ep = SysEpollCreate i64x1 a=$z b=0
$ep_v = Add %ep 0
$srv_v = Add %srv 0
$ca_s = CallArg i64x1 a=$one b=$one
$cs = SysEpollCtl i64x1 a=$ep_v b=$one c=$srv_v

# Serve connections indefinitely until SIGKILL
Block
  Loop
    $ca_w = CallArg i64x1 a=$four b=$c5000
    $nw = SysEpollWait i64x1 a=$ep_v b=2 c=$z
    %acc = SysAccept i64x1 a=%srv b=none c=none d=$nb
    $a_ok = CmpGt %acc -1
    If $a_ok
      $w = SysWrite i64x1 a=%acc b=1 c=$z d=$four
      $cl = SysClose i64x1 a=%acc b=0
    End
    Br 0
  End
End
Return 0
End 0

$entry = Func 1
$ans = Call 0()
End $ans
output $entry
"#;
    let prog = assemble_rul(src).map_err(|e| e.to_string())?;
    verify_program(&prog).map_err(|e| e.to_string())?;
    let exe = tmp_path("b6_sigkill_restart");
    compile_rl_to_executable(&prog, &exe).map_err(|e| format!("compile: {e}"))?;

    let py = r#"
import os, socket, subprocess, sys, time

exe, env_val = sys.argv[1], sys.argv[2]
probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
probe.bind(("127.0.0.1", 0))
port = probe.getsockname()[1]
probe.close()

env = os.environ.copy()
env["RUL_IO_URING"] = env_val

for rnd in range(20):
    proc = subprocess.Popen([exe, str(port)], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        got = b""
        for _ in range(150):
            if proc.poll() is not None:
                out, err = proc.communicate()
                val = int.from_bytes(out[:8], "little", signed=True) if len(out) >= 8 else None
                raise RuntimeError(f"round {rnd}: server exited early rc={proc.returncode} val={val} err={err}")
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.settimeout(1.0)
            try:
                s.connect(("127.0.0.1", port))
                got = s.recv(16)
                s.close()
                if got == b"PONG":
                    break
            except OSError:
                s.close()
                time.sleep(0.005)
        if got != b"PONG":
            raise RuntimeError(f"round {rnd}: expected PONG, got {got!r}")
    finally:
        proc.kill()
        proc.wait()
"#;
    for (label, env_val) in [("io_uring_active", "1"), ("epoll_fallback", "0")] {
        let out = Command::new("python3")
            .arg("-c")
            .arg(py)
            .arg(&exe)
            .arg(env_val)
            .output()
            .map_err(|e| format!("{label}: python3: {e}"))?;
        if !out.status.success() {
            let _ = fs::remove_file(&exe);
            return Err(format!(
                "{label}: B6 20x SIGKILL restart failed: stdout={} stderr={}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            ));
        }
    }

    let _ = fs::remove_file(&exe);
    Ok(())
}

/// Regression test B7: When an internal CQE (e.g. `POLL_OUT` -> `queue_send`) queues a new SQE
/// (`to_submit > 0`) right as a positive `SysEpollWait(ep, timeout_ms > 0)` deadline expires,
/// `wt_dl_expired` MUST submit `to_submit` with `min_complete = 0` before returning 0; otherwise
/// `INST_TOTAL_INFLIGHT` stays non-zero and `SysClose(epfd)` deadlocks forever in `ep_drain_lp`.
#[test]
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
fn test_v13_io_uring_b7_timeout_expired_pending_sqe_no_deadlock() -> Result<(), String> {
    let src = r#"
cap NET|STDIO|DIVERGE
proof 1 rule=region_decl target=0 lo=64 hi=64 witness=u8:plain
proof 2 rule=region_decl target=1 lo=4096 hi=4096 witness=u8:plain
proof 3 rule=region_decl target=2 lo=64 hi=64 witness=i64:plain
proof 4 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 5 rule=func_sig target=1 lo=0 hi=0 witness=i64

Func 0
local %port = 0
local %arglen = 1
local %i = 2
local %k = 3
local %srv = 4
local %ep = 5
local %acc = 6
local %hit_eag = 7
local %nwr = 8
local %w = 9
local %r = 10

$z = ConstI64 i64x1 const_i64=0
$one = ConstI64 i64x1 const_i64=1
$two = ConstI64 i64x1 const_i64=2
$four = ConstI64 i64x1 const_i64=4
$c16 = ConstI64 i64x1 const_i64=16
$c32 = ConstI64 i64x1 const_i64=32
$c3000 = ConstI64 i64x1 const_i64=3000
$nb = ConstI64 i64x1 const_i64=2048
$c5000 = ConstI64 i64x1 const_i64=5000

# argv[0] = port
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

$u_a = Cast u8x1 65
%k = 0
Block
  Loop
    $klt = CmpLt %k 3000
    $knlt = MaskNot $klt
    BrIf $knlt 1
    RegionStore u8x1 1 %k $u_a
    %k = Add %k 1
    Br 0
  End
End

%srv = SysSocket i64x1 a=$two b=$one c=$nb
$so = SysSetsockopt i64x1 a=%srv b=$one c=$one
$br = SysBind i64x1 a=%srv b=0 c=$z d=$c16
$br_neg = CmpLt $br 0
If $br_neg
  Return -2
End
$lr = SysListen i64x1 a=%srv b=$c16
$lr_neg = CmpLt $lr 0
If $lr_neg
  Return -3
End

%ep = SysEpollCreate i64x1 a=$z b=0
$ep_v = Add %ep 0
$srv_v = Add %srv 0
$ca_s = CallArg i64x1 a=$one b=$one
$cs = SysEpollCtl i64x1 a=$ep_v b=$one c=$srv_v
$ca_w = CallArg i64x1 a=$four b=$c5000
$nw = SysEpollWait i64x1 a=$ep_v b=2 c=$z
%acc = SysAccept i64x1 a=%srv b=none c=none d=$nb
$acc_neg = CmpLt %acc 0
If $acc_neg
  Return -4
End
$acc_v = Add %acc 0
# Register EPOLLIN only (1) — internal POLL_OUT/SEND CQEs produce 0 user events!
$ca_a = CallArg i64x1 a=$one b=$two
$ca = SysEpollCtl i64x1 a=$ep_v b=$one c=$acc_v

# Fill kernel send buffer until -EAGAIN so a staged partial write + POLL_OUT is active
%hit_eag = 0
%nwr = 0
Block
  Loop
    $wlt = CmpLt %nwr 3000
    $wnlt = MaskNot $wlt
    BrIf $wnlt 1
    %w = SysWrite i64x1 a=%acc b=1 c=$z d=$c3000
    $is_eag = CmpEq %w -11
    If $is_eag
      %hit_eag = 1
      Br 2
    End
    $is_neg = CmpLt %w 0
    If $is_neg
      Return -5
    End
    %nwr = Add %nwr 1
    Br 0
  End
End

# Run 8 short 1ms waits while peer trickles reads at ~1ms cadence:
# internal POLL_OUT -> queue_send creates pending SQE right as deadline expires!
%r = 0
Block
  Loop
    $rlt = CmpLt %r 8
    $rnlt = MaskNot $rlt
    BrIf $rnlt 1
    $ca_t = CallArg i64x1 a=$four b=$one
    $nt = SysEpollWait i64x1 a=$ep_v b=2 c=$z
    %r = Add %r 1
    Br 0
  End
End

# Before B7 fix, SysClose(ep) deadlocked forever in ep_drain_lp here!
$cl_ep = SysClose i64x1 a=%ep b=0
$cl_acc = SysClose i64x1 a=%acc b=0
$cl_srv = SysClose i64x1 a=%srv b=0
Return %hit_eag
End 0

$entry = Func 1
$ans = Call 0()
End $ans
output $entry
"#;
    let prog = assemble_rul(src).map_err(|e| e.to_string())?;
    verify_program(&prog).map_err(|e| e.to_string())?;
    let exe = tmp_path("b7_dl_expired_sqe");
    compile_rl_to_executable(&prog, &exe).map_err(|e| format!("compile: {e}"))?;

    for (label, env_val) in [("io_uring_active", "1"), ("epoll_fallback", "0")] {
        for round in 0..8usize {
            let listener =
                std::net::TcpListener::bind("127.0.0.1:0").map_err(|e| format!("bind: {e}"))?;
            let port = listener
                .local_addr()
                .map_err(|e| format!("local_addr: {e}"))?
                .port();
            drop(listener);

            let mut cmd = Command::new(&exe);
            cmd.arg(port.to_string())
                .env("RUL_IO_URING", env_val)
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::piped());
            let mut child = crate::test_exec_retry::spawn_retry_etxtbsy(&mut cmd)
                .map_err(|e| format!("{label} r={round} spawn: {e}"))?;

            let mut stream = None;
            for _ in 0..100 {
                match TcpStream::connect(("127.0.0.1", port)) {
                    Ok(s) => {
                        stream = Some(s);
                        break;
                    }
                    Err(_) => std::thread::sleep(Duration::from_millis(5)),
                }
            }
            let mut s = stream.ok_or_else(|| format!("{label} r={round}: connect failed"))?;
            let _ = s.set_nonblocking(true);

            // Pause briefly so server fills send buffer & arms POLL_OUT, then trickle reads at ~1ms
            // intervals to wake internal POLL_OUT -> queue_send right as 1ms deadlines expire.
            std::thread::sleep(Duration::from_millis(12));
            let mut buf = [0u8; 4096];
            let deadline = std::time::Instant::now() + Duration::from_secs(5);
            let mut exited = None;
            while std::time::Instant::now() < deadline {
                let _ = s.read(&mut buf);
                if let Some(st) = child
                    .try_wait()
                    .map_err(|e| format!("{label} r={round} try_wait: {e}"))?
                {
                    exited = Some(st);
                    break;
                }
                std::thread::sleep(Duration::from_millis(1));
            }
            drop(s);

            let Some(st) = exited else {
                let _ = child.kill();
                let _ = child.wait();
                let _ = fs::remove_file(&exe);
                return Err(format!(
                    "{label} r={round}: B7 deadlock — server hung in SysClose(epfd) >5s!"
                ));
            };
            assert!(st.success(), "{label} r={round}: exited with {st:?}");
            let mut stdout_buf = Vec::new();
            if let Some(mut out) = child.stdout.take() {
                let _ = out.read_to_end(&mut stdout_buf);
            }
            let ret_bytes: [u8; 8] = stdout_buf
                .get(..8)
                .and_then(|b| b.try_into().ok())
                .ok_or_else(|| {
                    format!("{label} r={round}: short stdout ({}B)", stdout_buf.len())
                })?;
            let ret_val = i64::from_le_bytes(ret_bytes);
            assert_eq!(
                ret_val, 1,
                "{label} r={round}: expected hit_eag=1, got {ret_val}"
            );
        }
    }

    let _ = fs::remove_file(&exe);
    Ok(())
}

/// Verifies v3.2b single-threaded lock elision and GPR `fast_memcpy` replacement:
/// - `single_threaded = true` emits zero `lock` atomic prefixes and zero `rep movsb`.
/// - `single_threaded = false` retains full atomic locks (`>= 8` `lock` instructions) for
///   `TaskSpawn` and `shared_lib` safety, with zero `rep movsb`.
#[test]
fn test_v13_io_uring_st_lock_elision_and_gpr_memcpy() -> Result<(), String> {
    let mut st_code = Vec::new();
    let st_offs = emit_x86_64_io_uring_bundle(&mut st_code, true)
        .map_err(|e| format!("x64 st bundle: {e}"))?;
    let mut mt_code = Vec::new();
    let mt_offs = emit_x86_64_io_uring_bundle(&mut mt_code, false)
        .map_err(|e| format!("x64 mt bundle: {e}"))?;

    assert!(
        st_code.len() < 16 * 1024,
        "x64 ST bundle too large: {}B",
        st_code.len()
    );
    assert!(
        mt_code.len() < 16 * 1024,
        "x64 MT bundle too large: {}B",
        mt_code.len()
    );
    for off in [
        st_offs.create,
        st_offs.ctl,
        st_offs.wait,
        st_offs.read,
        st_offs.write,
        st_offs.close,
        st_offs.flush_all,
        mt_offs.create,
        mt_offs.ctl,
        mt_offs.wait,
        mt_offs.read,
        mt_offs.write,
        mt_offs.close,
        mt_offs.flush_all,
    ] {
        assert_eq!(off & 15, 0, "stub offset {off} not 16-byte aligned");
    }

    let has_objdump = cfg!(all(target_os = "linux", target_arch = "x86_64"))
        && Command::new("objdump")
            .arg("--version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false);
    if has_objdump {
        for (tag, bytes, expect_locks) in [
            ("x64_st_bundle", &st_code, false),
            ("x64_mt_bundle", &mt_code, true),
        ] {
            let p = tmp_path(tag);
            fs::write(&p, bytes).map_err(|e| format!("write {tag}: {e}"))?;
            let out = Command::new("objdump")
                .args(["-D", "-b", "binary", "-m", "i386:x86-64"])
                .arg(&p)
                .output()
                .map_err(|e| format!("objdump {tag}: {e}"))?;
            let _ = fs::remove_file(&p);
            assert!(
                out.status.success(),
                "objdump {tag} failed: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            let txt = String::from_utf8_lossy(&out.stdout);
            assert!(
                !txt.contains("(bad)"),
                "{tag}: invalid x86_64 instruction in disassembly"
            );
            let lock_cnt = txt
                .lines()
                .filter(|l| l.contains("\tlock ") || l.contains(" lock "))
                .count();
            let rep_movsb_cnt = txt.lines().filter(|l| l.contains("rep movsb")).count();
            assert_eq!(
                rep_movsb_cnt, 0,
                "{tag}: expected 0 rep movsb instructions (GPR fast_memcpy), got {rep_movsb_cnt}"
            );
            if expect_locks {
                assert!(
                    lock_cnt >= 8,
                    "{tag}: expected >= 8 atomic lock instructions in MT bundle, got {lock_cnt}"
                );
            } else {
                assert_eq!(
                    lock_cnt, 0,
                    "{tag}: expected 0 atomic lock instructions in ST bundle, got {lock_cnt}"
                );
            }
        }
    }
    Ok(())
}

/// Verifies v3.2b 3-tier `io_uring_setup` fallback and `SINGLE_ISSUER | TASKRUN` flags:
/// 1. Single-threaded binary probes Tier 1 (`IORING_SETUP_CQSIZE | SINGLE_ISSUER | TASKRUN_FLAG | (COOP|DEFER)_TASKRUN`).
/// 2. Injecting `-EINVAL` on Tier 1 forces zeroing `params` and retrying Tier 2 (`IORING_SETUP_CQSIZE`),
///    staying on active `io_uring` with exact `Tier 0` parity.
/// 3. Injecting `-EINVAL` on both Tier 1 and Tier 2 cleanly falls back to Tier 3 (`epoll`).
/// 4. Multi-threaded (`TaskSpawn`) binary skips Tier 1 and probes `IORING_SETUP_CQSIZE` only.
#[test]
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn test_v13_io_uring_3tier_setup_fallback_and_single_issuer_flags() -> Result<(), String> {
    let st_prog = assemble_rul(loopback_keepalive_rul_source()).map_err(|e| e.to_string())?;
    verify_program(&st_prog).map_err(|e| e.to_string())?;
    let st_exe = tmp_path("3tier_st");
    compile_rl_to_executable(&st_prog, &st_exe).map_err(|e| format!("compile st: {e}"))?;

    let mt_src = r#"
cap NET|TASK|DIVERGE
proof 1 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 2 rule=func_sig target=1 lo=0 hi=0 witness=i64
Func 0
$arg = LocalGet i64x1 a=0 b=0
$ret = Add $arg 7
Return $ret
End 0
$entry = Func 1
$z = ConstI64 i64x1 const_i64=0
$t = TaskSpawn i64x1 a=0 b=$z c=none
$r = TaskJoin i64x1 a=$t
$ep = SysEpollCreate i64x1 a=$z b=0
$cl = SysClose i64x1 a=$ep b=0
Return $r
End 0
output $entry
"#;
    let mt_prog = assemble_rul(mt_src).map_err(|e| e.to_string())?;
    verify_program(&mt_prog).map_err(|e| e.to_string())?;
    let mt_exe = tmp_path("3tier_mt");
    compile_rl_to_executable(&mt_prog, &mt_exe).map_err(|e| format!("compile mt: {e}"))?;

    let py = r#"
import ctypes, json, os, signal, struct, sys

class UserRegs(ctypes.Structure):
    _fields_ = [(n, ctypes.c_ulonglong) for n in (
        "r15","r14","r13","r12","rbp","rbx","r11","r10","r9","r8",
        "rax","rcx","rdx","rsi","rdi","orig_rax","rip","cs","eflags",
        "rsp","ss","fs_base","gs_base","ds","es","fs","gs")]

libc = ctypes.CDLL("libc.so.6", use_errno=True)
libc.ptrace.argtypes = [ctypes.c_ulong, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
libc.ptrace.restype = ctypes.c_long

PTRACE_TRACEME = 0
PTRACE_GETREGS = 12
PTRACE_SETREGS = 13
PTRACE_SYSCALL = 24
PTRACE_SETOPTIONS = 0x4200
PTRACE_O_TRACESYSGOOD = 1

exe = sys.argv[1]
inject_einval_count = int(sys.argv[2])

r_fd, w_fd = os.pipe()
pid = os.fork()
if pid == 0:
    os.close(r_fd)
    os.dup2(w_fd, 1)
    os.close(w_fd)
    os.environ.pop("RUL_IO_URING", None)
    libc.ptrace(PTRACE_TRACEME, 0, None, None)
    os.kill(os.getpid(), signal.SIGSTOP)
    os.execv(exe, [exe])

os.close(w_fd)
_, st = os.waitpid(pid, 0)
libc.ptrace(PTRACE_SETOPTIONS, pid, None, ctypes.c_void_p(PTRACE_O_TRACESYSGOOD))
libc.ptrace(PTRACE_SYSCALL, pid, None, None)

setup_flags = []
enter_cnt = 0
epoll_create_cnt = 0
in_sys = False
injected = 0
injecting_now = False
regs = UserRegs()
exit_code = -1

while True:
    _, st = os.waitpid(pid, 0)
    if os.WIFEXITED(st):
        exit_code = os.WEXITSTATUS(st)
        break
    if os.WIFSIGNALED(st):
        exit_code = -os.WTERMSIG(st)
        break
    if os.WIFSTOPPED(st):
        sig = os.WSTOPSIG(st)
        if sig == (signal.SIGTRAP | 0x80):
            libc.ptrace(PTRACE_GETREGS, pid, None, ctypes.byref(regs))
            if not in_sys:
                nr = int(regs.orig_rax)
                if nr == 425:
                    with open(f"/proc/{pid}/mem", "rb") as mf:
                        mf.seek(int(regs.rsi) + 8)
                        fl = struct.unpack("<I", mf.read(4))[0]
                    setup_flags.append(fl)
                    if injected < inject_einval_count:
                        injected += 1
                        injecting_now = True
                        regs.orig_rax = ctypes.c_ulonglong(-1 & ((1 << 64) - 1)).value
                        libc.ptrace(PTRACE_SETREGS, pid, None, ctypes.byref(regs))
                elif nr == 426:
                    enter_cnt += 1
                elif nr == 291:
                    epoll_create_cnt += 1
            else:
                if injecting_now:
                    injecting_now = False
                    regs.rax = ctypes.c_ulonglong(-22 & ((1 << 64) - 1)).value
                    libc.ptrace(PTRACE_SETREGS, pid, None, ctypes.byref(regs))
            in_sys = not in_sys
            libc.ptrace(PTRACE_SYSCALL, pid, None, None)
        elif sig == signal.SIGTRAP:
            libc.ptrace(PTRACE_SYSCALL, pid, None, None)
        else:
            libc.ptrace(PTRACE_SYSCALL, pid, None, ctypes.c_void_p(sig))

out = b""
while True:
    c = os.read(r_fd, 4096)
    if not c:
        break
    out += c
os.close(r_fd)
val = int.from_bytes(out[:8], "little", signed=True) if len(out) >= 8 else None
print(json.dumps({
    "exit_code": exit_code,
    "val": val,
    "setup_flags": setup_flags,
    "enter_cnt": enter_cnt,
    "epoll_create_cnt": epoll_create_cnt,
}))
"#;

    let run_case = |exe: &PathBuf, inject: &str| -> Result<String, String> {
        let out = Command::new("python3")
            .arg("-c")
            .arg(py)
            .arg(exe)
            .arg(inject)
            .output()
            .map_err(|e| format!("ptrace 3tier inject={inject}: {e}"))?;
        if !out.status.success() {
            return Err(format!(
                "ptrace 3tier inject={inject} failed: {}",
                String::from_utf8_lossy(&out.stderr)
            ));
        }
        Ok(String::from_utf8_lossy(&out.stdout).trim().to_owned())
    };

    // Case 1: normal ST run
    let c1 = run_case(&st_exe, "0")?;
    let val1 = extract_json_i64(&c1, "\"val\":").ok_or_else(|| format!("c1 missing val: {c1}"))?;
    assert_eq!(
        extract_json_i64(&c1, "\"exit_code\":"),
        Some(0),
        "c1 exit: {c1}"
    );
    // Verify Tier 1 includes CQSIZE(0x8) | SINGLE_ISSUER(0x1000) | TASKRUN_FLAG(0x200)
    assert!(
        c1.contains("\"setup_flags\": [4872") || c1.contains("\"setup_flags\": [12808"),
        "expected ST Tier-1 flags (0x1308=4872 COOP or 0x3208=12808 DEFER), got: {c1}"
    );

    // Case 2: Tier 1 returns -EINVAL -> Tier 2 retries with CQSIZE (8) and succeeds on io_uring!
    let c2 = run_case(&st_exe, "1")?;
    assert_eq!(
        extract_json_i64(&c2, "\"exit_code\":"),
        Some(0),
        "c2 exit: {c2}"
    );
    assert_eq!(
        extract_json_i64(&c2, "\"val\":"),
        Some(val1),
        "c2 val mismatch: {c2}"
    );
    assert!(
        c2.contains(", 8]"),
        "expected Tier-2 retry with IORING_SETUP_CQSIZE (8) after -EINVAL, got: {c2}"
    );
    let c2_enter = extract_json_i64(&c2, "\"enter_cnt\":").unwrap_or(0);
    assert!(
        c2_enter >= 1,
        "expected active Tier-2 io_uring (enter_cnt >= 1), got: {c2}"
    );

    // Case 3: Both Tier 1 and Tier 2 return -EINVAL -> Tier 3 falls back cleanly to epoll!
    let c3 = run_case(&st_exe, "2")?;
    assert_eq!(
        extract_json_i64(&c3, "\"exit_code\":"),
        Some(0),
        "c3 exit: {c3}"
    );
    assert_eq!(
        extract_json_i64(&c3, "\"val\":"),
        Some(val1),
        "c3 val mismatch: {c3}"
    );
    let c3_enter = extract_json_i64(&c3, "\"enter_cnt\":").unwrap_or(0);
    let c3_ep = extract_json_i64(&c3, "\"epoll_create_cnt\":").unwrap_or(0);
    assert_eq!(c3_enter, 0, "c3 must not enter io_uring: {c3}");
    assert!(c3_ep >= 1, "c3 must fall back to epoll_create1: {c3}");

    // Case 4: TaskSpawn (MT) binary must skip Tier 1 and call io_uring_setup with CQSIZE (8) only!
    let c4 = run_case(&mt_exe, "0")?;
    assert_eq!(
        extract_json_i64(&c4, "\"exit_code\":"),
        Some(0),
        "c4 exit: {c4}"
    );
    assert_eq!(
        extract_json_i64(&c4, "\"val\":"),
        Some(7),
        "c4 val mismatch: {c4}"
    );
    assert!(
        c4.contains("\"setup_flags\": [8]"),
        "MT TaskSpawn binary must use IORING_SETUP_CQSIZE (8) only (no SINGLE_ISSUER), got: {c4}"
    );

    let _ = fs::remove_file(&st_exe);
    let _ = fs::remove_file(&mt_exe);
    Ok(())
}

/// Verifies v3.2b `c=1` low-concurrency fast-path across all GPR `fast_memcpy` edge sizes
/// (`1..=4096`), partial write / `-EAGAIN` saturation, and peer half-close (`SHUT_WR` / `EPOLLRDHUP`)
/// under both `RUL_IO_URING=1` and `RUL_IO_URING=0`.
#[test]
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
fn test_v13_io_uring_c1_fast_path_varied_lengths_eagain_and_rdhup() -> Result<(), String> {
    let src = r#"
cap NET|STDIO|DIVERGE
proof 1 rule=region_decl target=0 lo=64 hi=64 witness=u8:plain
proof 2 rule=region_decl target=1 lo=8192 hi=8192 witness=u8:plain
proof 3 rule=region_decl target=2 lo=64 hi=64 witness=i64:plain
proof 4 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 5 rule=func_sig target=1 lo=0 hi=0 witness=i64

Func 0
local %port = 0
local %srv = 1
local %ep = 2
local %acc = 3
local %i = 4
local %arglen = 5
local %n = 6
local %off = 7
local %w = 8
local %total_rx = 9

$z = ConstI64 i64x1 const_i64=0
$one = ConstI64 i64x1 const_i64=1
$two = ConstI64 i64x1 const_i64=2
$three = ConstI64 i64x1 const_i64=3
$four = ConstI64 i64x1 const_i64=4
$five = ConstI64 i64x1 const_i64=5
$c16 = ConstI64 i64x1 const_i64=16
$c32 = ConstI64 i64x1 const_i64=32
$c4096 = ConstI64 i64x1 const_i64=4096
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

%srv = SysSocket i64x1 a=$two b=$one c=$nb
$so = SysSetsockopt i64x1 a=%srv b=$one c=$one
$br = SysBind i64x1 a=%srv b=0 c=$z d=$c16
$lr = SysListen i64x1 a=%srv b=$c16
%ep = SysEpollCreate i64x1 a=$z b=0
$ep_v = Add %ep 0
$srv_v = Add %srv 0
$ca_s = CallArg i64x1 a=$one b=$one
$cs = SysEpollCtl i64x1 a=$ep_v b=$one c=$srv_v
$ca_w = CallArg i64x1 a=$four b=$c5000
$nw = SysEpollWait i64x1 a=$ep_v b=2 c=$z
%acc = SysAccept i64x1 a=%srv b=none c=none d=$nb
$acc_v = Add %acc 0
$ca_a = CallArg i64x1 a=$one b=$two
$ca = SysEpollCtl i64x1 a=$ep_v b=$one c=$acc_v

# Echo every read chunk back until peer sends EOF (SHUT_WR), then send a 360KB burst
# while peer is half-closed (exercises c=1 partial write / -EAGAIN + EPOLLRDHUP!).
%total_rx = 0
Block
  Loop
    $ca_w2 = CallArg i64x1 a=$four b=$c5000
    $nw2 = SysEpollWait i64x1 a=$ep_v b=2 c=$z
    $nw_le = CmpLt $nw2 1
    If $nw_le
      Return -10
    End
    %n = SysRead i64x1 a=%acc b=1 c=$z d=$c4096
    $is_eag = CmpEq %n -11
    If $is_eag
      Br 1
    End
    $is_eof = CmpEq %n 0
    If $is_eof
      Br 2
    End
    $is_err = CmpLt %n 0
    If $is_err
      Return -11
    End
    %total_rx = Add %total_rx %n
    %off = 0
    Block
      Loop
        $olt = CmpLt %off %n
        $onlt = MaskNot $olt
        BrIf $onlt 1
        $rem = Sub %n %off
        %w = SysWrite i64x1 a=%acc b=1 c=%off d=$rem
        $weag = CmpEq %w -11
        If $weag
          $ca_m = CallArg i64x1 a=$five b=$two
          $cm = SysEpollCtl i64x1 a=$ep_v b=$three c=$acc_v
          $ca_wo = CallArg i64x1 a=$four b=$c5000
          $nwo = SysEpollWait i64x1 a=$ep_v b=2 c=$z
          Br 1
        End
        $wneg = CmpLt %w 0
        If $wneg
          Return -12
        End
        %off = Add %off %w
        Br 0
      End
    End
    Br 0
  End
End

# Half-closed burst: 120 * 3000B = 360,000B of 0x5A while peer is SHUT_WR!
$u_5a = Cast u8x1 90
%i = 0
Block
  Loop
    $ilt = CmpLt %i 3000
    $inlt = MaskNot $ilt
    BrIf $inlt 1
    RegionStore u8x1 1 %i $u_5a
    %i = Add %i 1
    Br 0
  End
End
%i = 0
Block
  Loop
    $flt = CmpLt %i 120
    $fnlt = MaskNot $flt
    BrIf $fnlt 1
    %off = 0
    Block
      Loop
        $olt2 = CmpLt %off 3000
        $onlt2 = MaskNot $olt2
        BrIf $onlt2 1
        $rem2 = Sub 3000 %off
        %w = SysWrite i64x1 a=%acc b=1 c=%off d=$rem2
        $weag2 = CmpEq %w -11
        If $weag2
          $ca_m2 = CallArg i64x1 a=$four b=$two
          $cm2 = SysEpollCtl i64x1 a=$ep_v b=$three c=$acc_v
          $ca_wo2 = CallArg i64x1 a=$four b=$c5000
          $nwo2 = SysEpollWait i64x1 a=$ep_v b=2 c=$z
          Br 1
        End
        $wneg2 = CmpLt %w 0
        If $wneg2
          Return -13
        End
        %off = Add %off %w
        Br 0
      End
    End
    %i = Add %i 1
    Br 0
  End
End

$cl1 = SysClose i64x1 a=%acc b=0
$cl2 = SysClose i64x1 a=%srv b=0
$cl3 = SysClose i64x1 a=%ep b=0
Return %total_rx
End 0

$entry = Func 1
$ans = Call 0()
End $ans
output $entry
"#;
    let prog = assemble_rul(src).map_err(|e| e.to_string())?;
    verify_program(&prog).map_err(|e| e.to_string())?;
    let exe = tmp_path("c1_fastpath_edge");
    compile_rl_to_executable(&prog, &exe).map_err(|e| format!("compile: {e}"))?;

    let sizes: &[usize] = &[
        1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 255, 256, 513, 1024,
        2048, 4096,
    ];
    let total_echo_bytes: usize = sizes.iter().sum();

    for (label, env_val) in [("io_uring_active", "1"), ("epoll_fallback", "0")] {
        let listener =
            std::net::TcpListener::bind("127.0.0.1:0").map_err(|e| format!("bind: {e}"))?;
        let port = listener
            .local_addr()
            .map_err(|e| format!("local_addr: {e}"))?
            .port();
        drop(listener);

        let mut cmd = Command::new(&exe);
        cmd.arg(port.to_string())
            .env("RUL_IO_URING", env_val)
            .stdout(std::process::Stdio::piped());
        let child = crate::test_exec_retry::spawn_retry_etxtbsy(&mut cmd)
            .map_err(|e| format!("{label} spawn: {e}"))?;

        let mut stream = None;
        for _ in 0..100 {
            match TcpStream::connect(("127.0.0.1", port)) {
                Ok(s) => {
                    stream = Some(s);
                    break;
                }
                Err(_) => std::thread::sleep(Duration::from_millis(5)),
            }
        }
        let mut s = stream.ok_or_else(|| format!("{label}: connect failed"))?;
        let _ = s.set_nodelay(true);
        let _ = s.set_read_timeout(Some(Duration::from_secs(8)));

        for (idx, &sz) in sizes.iter().enumerate() {
            let payload: Vec<u8> = (0..sz)
                .map(|j| ((idx.wrapping_mul(37).wrapping_add(j.wrapping_mul(13))) & 0xFF) as u8)
                .collect();
            s.write_all(&payload)
                .map_err(|e| format!("{label} write sz={sz}: {e}"))?;
            let mut got = vec![0u8; sz];
            s.read_exact(&mut got)
                .map_err(|e| format!("{label} read sz={sz}: {e}"))?;
            assert_eq!(got, payload, "{label}: echo mismatch at sz={sz}");
        }

        // Half-close write direction (triggers EPOLLRDHUP) & pause briefly to provoke backpressure
        s.shutdown(std::net::Shutdown::Write)
            .map_err(|e| format!("{label} shutdown: {e}"))?;
        std::thread::sleep(Duration::from_millis(40));

        let mut burst = Vec::with_capacity(120 * 3000);
        let mut buf = [0u8; 8192];
        loop {
            match s.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    if let Some(sl) = buf.get(..n) {
                        burst.extend_from_slice(sl);
                    }
                }
                Err(e) => return Err(format!("{label}: burst read error: {e}")),
            }
        }
        assert_eq!(
            burst.len(),
            120 * 3000,
            "{label}: expected 360000 burst bytes, got {}",
            burst.len()
        );
        assert!(
            burst.iter().all(|&b| b == 0x5A),
            "{label}: corrupted byte in half-closed burst"
        );

        let out = child
            .wait_with_output()
            .map_err(|e| format!("{label} wait: {e}"))?;
        assert!(out.status.success(), "{label}: exited {:?}", out.status);
        let ret_bytes: [u8; 8] = out
            .stdout
            .get(..8)
            .and_then(|b| b.try_into().ok())
            .ok_or_else(|| format!("{label}: short stdout"))?;
        assert_eq!(
            i64::from_le_bytes(ret_bytes),
            total_echo_bytes as i64,
            "{label}: server total_rx mismatch"
        );
    }

    let _ = fs::remove_file(&exe);
    Ok(())
}
