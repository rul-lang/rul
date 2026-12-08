//! Milestone 8b (`v1-2-windows-pe64-wsapoll-2`) Test Suite.
//!
//! Verifies:
//! 1. Zero-dependency `PE32+` (`IMAGE_FILE_MACHINE_AMD64 = 0x8664`, `0x020B`) `.exe` and `.dll`
//!    container invariants (`W^X` sections, `HIGH_ENTROPY_VA | DYNAMIC_BASE | NX_COMPAT` ASLR
//!    `.reloc`, deterministic Section 5c SONAME->DLL mapping & POSIX symbol aliasing
//!    (`getpid`->`_getpid`, `hypot`->`_hypot` on `ucrtbase.dll`), ILT==IAT chains, sorted
//!    `IMAGE_EXPORT_DIRECTORY` on `.dll`) across all 64 conformance programs (`Rul-50` + 14 exit
//!    programs), `RLFX` shared libraries, and `Tier0FfiBridge` loopback-TCP workers.
//! 2. Zero raw Linux `syscall` (`0F 05`) instructions in `X86_64Windows` `.text` (verified via
//!    `llvm-objdump -d`), Microsoft Win64 ABI (`RCX` hidden `sret` + `XMM6..XMM15` save/restore in
//!    `.dll` exports, 32-byte shadow space in `FfiCall`), `WaitOnAddress`/`WakeByAddressAll` MPMC
//!    channels, and Winsock2/`WSAPoll` + loopback-UDP `eventfd` readiness runtime.
//! 3. `AotTarget::X86_64Windows` plumbing across CLI, `rul-mcp` (`tools/list` schema &
//!    `rul_compile_standalone`), 4-target differential fuzzer, and `.github/workflows/ci.yml`
//!    (`verify-windows-x64`).
//! 4. Native Windows x64 (`#[cfg(all(target_os = "windows", target_arch = "x86_64"))]`)
//!    `Tier 0 == Native PE32+` execution across AVX2/SSE2 columnar kernels, traps `70..=76`,
//!    FS/stat/clock/args/cpu_count, Winsock2/`WSAPoll`/`eventfd`/`WaitOnAddress`/`CreateThread`,
//!    `ucrtbase.dll`/`sqlite3.dll`/`libcrypto-3-x64.dll`, and C `LoadLibraryA`/`GetProcAddress`
//!    `.dll` trap survival with `XMM6..XMM15` non-volatile preservation checks.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::aot::{
    compile_ffi_bridge_worker_elf64_for_target, compile_shared_lib_elf64_bytes_for_target,
    compile_to_elf64_bytes_for_target, AotError, AotTarget,
};
use crate::aot_windows::{
    list_pe64_exports, list_pe64_imports, map_soname_to_windows_dll, map_symbol_to_windows,
    validate_pe64_image, win32_err_to_portable_errno, windows_io_err_to_neg_errno,
};
use crate::bytecode::{FfiImport, FfiMetadata, FfiParamKind, FfiRetKind, RulProgram};
use crate::fuzz_harness::{run_differential_fuzz, DifferentialFuzzConfig};
use crate::mcp::handle_mcp_request;
use crate::transpiler::assemble_rls;
use crate::v09_rul50_tests::build_rul50_tasks;
use crate::v10_conformance_tests::{
    link_exit_json_parser, link_exit_kv_store, link_exit_wc_grep, link_http_kv_server,
    link_sqlite_service, link_v07_exit, load_and_verify_program,
};

static V12_WIN_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(prefix: &str) -> Result<Self, String> {
        let seq = V12_WIN_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("rul_v12w_{prefix}_{}_{seq}", std::process::id()));
        fs::create_dir_all(&dir).map_err(|e| format!("create temp dir {}: {e}", dir.display()))?;
        Ok(Self(dir))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn build_sample_rlfx_dll_program() -> Result<RulProgram, String> {
    let rls = r#"
cap FFI|DIVERGE
ffi 0 lib="libm.so.6" sym="hypot" params=f64,f64 ret=f64
ffi 1 lib="libc.so.6" sym="getpid" params=none ret=i64
ffi 2 lib="libc.so.6" sym="strlen" params=ptr_nul ret=i64
c_export 0 func=0 sym="z_add_six" params=buf_ro(0),buf_mut(1),i64,i64,i64,i64 ret=i64
c_export 1 func=1 sym="a_hypot_call" params=f64,f64 ret=f64
c_export 2 func=2 sym="m_getpid" params=none ret=i64
c_export 3 func=3 sym="b_trap_div72" params=i64,i64 ret=i64
c_export 4 func=4 sym="c_scale_buf" params=buf_ro(0),buf_mut(1),i64 ret=i64

proof 1 rule=region_decl target=0 lo=0 hi=4096 witness=u8:plain
proof 2 rule=region_decl target=1 lo=0 hi=4096 witness=u8:plain
proof 3 rule=func_sig target=0 lo=4 hi=i64,i64,i64,i64 witness=i64
proof 4 rule=func_sig target=1 lo=2 hi=f64,f64 witness=f64
proof 5 rule=func_sig target=2 lo=0 hi=0 witness=i64
proof 6 rule=func_sig target=3 lo=2 hi=i64,i64 witness=i64
proof 7 rule=func_sig target=4 lo=1 hi=i64 witness=i64
proof 8 rule=func_region_effect func=0 slot=0 pre=leased post=leased
proof 9 rule=func_region_effect func=0 slot=1 pre=owned post=owned
proof 10 rule=func_region_effect func=1 slot=none pre=owned post=owned
proof 11 rule=func_region_effect func=2 slot=none pre=owned post=owned
proof 12 rule=func_region_effect func=3 slot=none pre=owned post=owned
proof 13 rule=func_region_effect func=4 slot=0 pre=leased post=leased
proof 14 rule=func_region_effect func=4 slot=1 pre=owned post=owned

# func 0: 6-param C export (2 CallerBuf + 4 I64 -> Win64 RCX=sret, RDX, R8, R9, [RSP+40], [RSP+48], [RSP+56]!)
node $f0 = Func i64x1 a=0 b=0
node $p0 = LocalGet i64x1 a=0 b=0
node $p1 = LocalGet i64x1 a=1 b=0
node $p2 = LocalGet i64x1 a=2 b=0
node $p3 = LocalGet i64x1 a=3 b=0
node $l0 = RegionLen i64x1 a=0 b=0
node $s01 = Add i64x1 a=$p0 b=$p1
node $s23 = Add i64x1 a=$p2 b=$p3
node $s03 = Add i64x1 a=$s01 b=$s23
node $s04 = Add i64x1 a=$s03 b=$l0
node $e0 = End i64x1 a=$s04 b=1

# func 1: F64 FFI call to hypot(a, b) -> aliased to ucrtbase.dll!_hypot
node $f1 = Func f64x1 a=1 b=0
node $x1 = LocalGet f64x1 a=0 b=0
node $y1 = LocalGet f64x1 a=1 b=0
node $h1 = FfiCall f64x1 a=0 b=$x1 c=$y1 d=none
node $e1 = End f64x1 a=$h1 b=1

# func 2: 0-arg FFI call to getpid() -> aliased to ucrtbase.dll!_getpid
node $f2 = Func i64x1 a=2 b=0
node $pid = FfiCall i64x1 a=1 b=none c=none d=none
node $e2 = End i64x1 a=$pid b=1

# func 3: trap 72 on division by zero
node $f3 = Func i64x1 a=3 b=0
node $d0 = LocalGet i64x1 a=0 b=0
node $d1 = LocalGet i64x1 a=1 b=0
node $q3 = Div i64x1 a=$d0 b=$d1
node $e3 = End i64x1 a=$q3 b=1

# func 4: CallerBuf copy+xor
node $f4 = Func i64x1 a=4 b=0
node $k = LocalGet i64x1 a=0 b=0
node $len = RegionLen i64x1 a=0 b=0
node $z = ConstI64 i64x1 const_i64=0
node $one = ConstI64 i64x1 const_i64=1
node $iv = LocalSet i64x1 a=1 b=$z
node $acc = LocalSet i64x1 a=2 b=$z
node $lp = Loop i64x1 a=0 b=0
node $i = LocalGet i64x1 a=1 b=0
node $lt = CmpLt maskx1 a=$i b=$len
node $if = If i64x1 a=$lt b=0
node $b0 = RegionLoad u8x1 a=0 b=$i
node $bi = Cast i64x1 a=$b0 b=0
node $bx = BitXor i64x1 a=$bi b=$k
node $bu = Cast u8x1 a=$bx b=0
node $st = RegionStore u8x1 a=1 b=$i c=$bu
node $cur = LocalGet i64x1 a=2 b=0
node $nxt_acc = Add i64x1 a=$cur b=$bx
node $sa = LocalSet i64x1 a=2 b=$nxt_acc
node $ni = Add i64x1 a=$i b=$one
node $si = LocalSet i64x1 a=1 b=$ni
node $br = Br i64x1 a=1 b=0
node $endif = End i64x1 a=0 b=0
node $endloop = End i64x1 a=0 b=0
node $res4 = LocalGet i64x1 a=2 b=0
node $e4 = End i64x1 a=$res4 b=1

output $f0
"#;
    assemble_rls(rls).map_err(|e| format!("assemble sample dll: {e}"))
}

fn build_v12_standalone_trap_programs() -> Result<Vec<(i32, RulProgram)>, String> {
    let cases: [(&str, i32, &str); 7] = [
        (
            "trap70_contract",
            70,
            "cap 0x0\nproof 1 rule=func_sig target=0 lo=0 hi=0 witness=f64\nnode $f0 = Func f64x1 a=0 b=0\nnode $x = ConstF64 f64x1 const=nan\nnode $c = AssertContract f64x1 a=$x b=0\nnode $e0 = End f64x1 a=$c b=1\noutput $f0\n",
        ),
        (
            "trap71_oob",
            71,
            "cap 0x0\nproof 1 rule=region_decl target=0 lo=4 hi=4 witness=i64:plain\nnode $idx = ConstI64 i64x1 const_i64=9\nnode $v = RegionLoad i64x1 a=0 b=$idx\noutput $v\n",
        ),
        (
            "trap72_div0",
            72,
            "cap 0x0\nnode $a = ConstI64 i64x1 const_i64=42\nnode $b = ConstI64 i64x1 const_i64=0\nnode $q = Div i64x1 a=$a b=$b\noutput $q\n",
        ),
        (
            "trap73_cast",
            73,
            "cap 0x0\nnode $x = ConstF64 f64x1 const=nan\nnode $i = Cast i64x1 a=$x b=0\noutput $i\n",
        ),
        (
            "trap74_oom",
            74,
            "cap 0x0\nproof 1 rule=region_decl target=0 lo=0 hi=4 witness=u8:plain\nnode $big = ConstI64 i64x1 const_i64=16\nnode $r = RegionNew u8x1 a=0 b=$big\nnode $l = RegionLen i64x1 a=0 b=0\noutput $l\n",
        ),
        (
            "trap75_stack",
            75,
            "cap DIVERGE\nproof 1 rule=func_sig target=0 lo=1 hi=i64 witness=i64\nproof 2 rule=func_sig target=1 lo=0 hi=0 witness=i64\nnode $f0 = Func i64x1 a=0 b=0\nnode $n = LocalGet i64x1 a=0 b=0\nnode $one = ConstI64 i64x1 const_i64=1\nnode $next = Add i64x1 a=$n b=$one\nnode $rec = Call i64x1 a=0 b=$next c=none d=none\nnode $e0 = End i64x1 a=$rec b=1\nnode $f1 = Func i64x1 a=1 b=0\nnode $z = ConstI64 i64x1 const_i64=0\nnode $go = Call i64x1 a=0 b=$z c=none d=none\nnode $e1 = End i64x1 a=$go b=1\noutput $f1\n",
        ),
        (
            "trap76_indirect",
            76,
            "cap 0x0\ncall_table 0 funcs=0\nproof 1 rule=func_sig target=0 lo=1 hi=i64 witness=i64\nproof 2 rule=func_sig target=1 lo=0 hi=0 witness=i64\nnode $f0 = Func i64x1 a=0 b=0\nnode $x = LocalGet i64x1 a=0 b=0\nnode $e0 = End i64x1 a=$x b=1\nnode $f1 = Func i64x1 a=1 b=0\nnode $bad = ConstI64 i64x1 const_i64=99\nnode $arg = ConstI64 i64x1 const_i64=7\nnode $ci = CallIndirect i64x1 table=0 idx=$bad b=$arg c=none d=none\nnode $e1 = End i64x1 a=$ci b=1\noutput $f1\n",
        ),
    ];
    let mut out = Vec::with_capacity(cases.len());
    for (name, code, src) in cases {
        let p = assemble_rls(src).map_err(|e| format!("assemble {name}: {e}"))?;
        out.push((code, p));
    }
    Ok(out)
}

fn build_v12_wsapoll_eventfd_chan_program() -> Result<RulProgram, String> {
    let rls = r#"
cap NET|TASK|DIVERGE|CLOCK
chan 0 cap=8 kind=i64
proof 1 rule=region_decl target=0 lo=0 hi=64 witness=u8:plain
proof 2 rule=region_decl target=1 lo=0 hi=64 witness=i64:plain
proof 3 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 4 rule=func_sig target=1 lo=0 hi=0 witness=i64
proof 5 rule=func_region_effect func=0 slot=none pre=owned post=owned

# Worker sends 42 on channel 0 (bound to eventfd, uses WaitOnAddress/WakeByAddressAll + UDP wakeup!)
node $f0 = Func i64x1 a=0 b=0
node $v = LocalGet i64x1 a=0 b=0
node $sent = ChanSend i64x1 a=0 b=$v
node $e0 = End i64x1 a=$sent b=1

# Main: eventfd + epoll + ChanBindEventfd + TaskSpawn + SysEpollWait + ChanRecv + TaskJoin + SysCpuCount
node $f1 = Func i64x1 a=1 b=0
node $z = ConstI64 i64x1 const_i64=0
node $one = ConstI64 i64x1 const_i64=1
node $eight = ConstI64 i64x1 const_i64=8
node $sz64 = ConstI64 i64x1 const_i64=64
node $mk0 = RegionNew u8x1 a=0 b=$sz64
node $mk1 = RegionNew i64x1 a=1 b=$sz64
node $v42 = ConstI64 i64x1 const_i64=42
node $tok99 = ConstI64 i64x1 const_i64=99
node $timeout = ConstI64 i64x1 const_i64=5000
node $efd = SysEventfd i64x1 a=$z b=$z
node $ep = SysEpollCreate i64x1 a=$z b=0
node $ca_add = CallArg i64x1 a=$one b=$tok99
node $rc_add = SysEpollCtl i64x1 a=$ep b=$one c=$efd
node $bind = ChanBindEventfd i64x1 a=0 b=$efd
node $tid = TaskSpawn i64x1 a=0 b=$v42
node $ca_w = CallArg i64x1 a=$eight b=$timeout
node $nready = SysEpollWait i64x1 a=$ep b=1 c=$z
node $got_tok = RegionLoad i64x1 a=1 b=$one
node $nrd = SysRead i64x1 a=$efd b=0 c=$z d=$eight
node $rc_recv = ChanRecv i64x1 a=0 b=0
node $val = ChanRecvVal i64x1 a=0 b=0
node $j = TaskJoin i64x1 a=$tid b=0
node $cl_efd = SysClose i64x1 a=$efd b=0
node $cl_ep = SysClose i64x1 a=$ep b=0
node $cpus = SysCpuCount i64x1 a=0 b=0
node $c_ok = CmpGt maskx1 a=$cpus b=$z
node $c_i = Cast i64x1 a=$c_ok b=0
node $s1 = Add i64x1 a=$nready b=$got_tok
node $v_tot = Add i64x1 a=$val b=$rc_recv
node $s2 = Add i64x1 a=$v_tot b=$nrd
node $s3 = Add i64x1 a=$s1 b=$s2
node $s4 = Add i64x1 a=$s3 b=$c_i
node $s5 = Add i64x1 a=$s4 b=$rc_add
node $s6 = Add i64x1 a=$s5 b=$bind
node $s7 = Add i64x1 a=$s6 b=$cl_efd
node $res = Add i64x1 a=$s7 b=$cl_ep
node $e1 = End i64x1 a=$res b=1
output $f1
"#;
    assemble_rls(rls).map_err(|e| format!("assemble wsapoll+chan prog: {e}"))
}

fn build_v12_columnar_avx2_program() -> Result<RulProgram, String> {
    let rls = r#"
cap 0x0
arena 0 len=64 lane=f64x8 mut=false align=64 ver=1
node $x = ArenaInput f64x8 fg=1 pol=simd tok=read(0,1) a=0 b=0
node $c = ConstF64 f64x1 fg=1 pol=simd tok=pure const=10.0
node $m = CmpGt maskx8 fg=1 pol=simd tok=pure a=$x b=$c
node $sq = Mul f64x8 fg=1 pol=simd tok=pure a=$x b=$x
node $sel = SelectZero f64x8 fg=1 pol=simd tok=pure a=$m b=$sq
node $sum = ReduceSum f64x1 fg=1 pol=simd tok=pure a=$sel b=0
node $out = AssertContract f64x1 fg=1 pol=simd tok=pure a=$sum b=0
output $out
"#;
    assemble_rls(rls).map_err(|e| format!("assemble columnar avx2 prog: {e}"))
}

fn disassemble_pe64_with_llvm_objdump(pe: &[u8], tag: &str) -> Result<Option<String>, String> {
    let has_objdump = Command::new("llvm-objdump")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success());
    if !has_objdump {
        return Ok(None);
    }
    let dir = TempDirGuard::new("objdump")?;
    let pe_path = dir.path().join(format!("{tag}.bin"));
    fs::write(&pe_path, pe).map_err(|e| format!("write {tag}: {e}"))?;
    let out = Command::new("llvm-objdump")
        .args(["-d", "--no-show-raw-insn"])
        .arg(&pe_path)
        .output()
        .map_err(|e| format!("invoke llvm-objdump for {tag}: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "llvm-objdump failed on {tag}: {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    Ok(Some(String::from_utf8_lossy(&out.stdout).into_owned()))
}

// =========================================================================
// AC-1: PE32+ Structural Validator, SONAME->DLL Mapping, Sorted Exports,
//       ASLR .reloc, and All 64 Conformance Programs Cross-Compiled
// =========================================================================

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "AC-1 verifies SONAME/symbol mapping, Win32 errno table, DLL exports, bridge worker, and all 64 conformance programs"
)]
fn v12_windows_pe64_structural_imports_exports_and_64_prog_cross_compile() -> Result<(), String> {
    // 1. Deterministic Section 5c bare-SONAME -> Windows DLL & POSIX symbol alias mapping.
    for (soname, expected_dll) in [
        ("libc.so.6", "ucrtbase.dll"),
        ("libm.so.6", "ucrtbase.dll"),
        ("libdl.so.2", "ucrtbase.dll"),
        ("librt.so.1", "ucrtbase.dll"),
        ("ucrtbase.dll", "ucrtbase.dll"),
        ("msvcrt.dll", "ucrtbase.dll"),
        ("libsqlite3.so.0", "sqlite3.dll"),
        ("libsqlite3.so", "sqlite3.dll"),
        ("libsqlite3.dylib", "sqlite3.dll"),
        ("sqlite3.dll", "sqlite3.dll"),
        ("libcrypto.so.3", "libcrypto-3-x64.dll"),
        ("libcrypto.3.dylib", "libcrypto-3-x64.dll"),
        ("libcrypto-3-x64.dll", "libcrypto-3-x64.dll"),
        ("libssl.so.3", "libssl-3-x64.dll"),
        ("libssl.3.dylib", "libssl-3-x64.dll"),
        ("libssl-3-x64.dll", "libssl-3-x64.dll"),
        ("libz.so.1", "zlib1.dll"),
        ("libz.1.dylib", "zlib1.dll"),
        ("zlib1.dll", "zlib1.dll"),
        ("libcustom.so.2", "custom.dll"),
        ("MyLib.DLL", "MyLib.DLL"),
    ] {
        assert_eq!(
            map_soname_to_windows_dll(soname),
            expected_dll,
            "unexpected DLL mapping for {soname}"
        );
    }
    assert_eq!(map_symbol_to_windows("ucrtbase.dll", "getpid"), "_getpid");
    assert_eq!(map_symbol_to_windows("ucrtbase.dll", "hypot"), "_hypot");
    assert_eq!(map_symbol_to_windows("ucrtbase.dll", "strlen"), "strlen");
    assert_eq!(map_symbol_to_windows("sqlite3.dll", "getpid"), "getpid");

    // 2. Win32 & Winsock2 error code -> portable Linux errno table spot checks.
    assert_eq!(win32_err_to_portable_errno(2), 2); // ERROR_FILE_NOT_FOUND -> ENOENT
    assert_eq!(win32_err_to_portable_errno(3), 2); // ERROR_PATH_NOT_FOUND -> ENOENT
    assert_eq!(win32_err_to_portable_errno(5), 13); // ERROR_ACCESS_DENIED -> EACCES
    assert_eq!(win32_err_to_portable_errno(6), 9); // ERROR_INVALID_HANDLE -> EBADF
    assert_eq!(win32_err_to_portable_errno(80), 17); // ERROR_FILE_EXISTS -> EEXIST
    assert_eq!(win32_err_to_portable_errno(183), 17); // ERROR_ALREADY_EXISTS -> EEXIST
    assert_eq!(win32_err_to_portable_errno(267), 20); // ERROR_DIRECTORY -> ENOTDIR
    assert_eq!(win32_err_to_portable_errno(10035), 11); // WSAEWOULDBLOCK -> EAGAIN
    assert_eq!(win32_err_to_portable_errno(10048), 98); // WSAEADDRINUSE -> EADDRINUSE
    assert_eq!(win32_err_to_portable_errno(10057), 107); // WSAENOTCONN -> ENOTCONN
    assert_eq!(win32_err_to_portable_errno(10061), 111); // WSAECONNREFUSED -> ECONNREFUSED

    // 2b. `windows_io_err_to_neg_errno`: synthetic `std::io::Error` (`raw_os_error() == None`)
    // must map by `ErrorKind` (never mis-mapping fallback `5` to Win32 `ERROR_ACCESS_DENIED`).
    assert_eq!(
        windows_io_err_to_neg_errno(&std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "synthetic"
        )),
        -22
    );
    assert_eq!(
        windows_io_err_to_neg_errno(&std::io::Error::new(
            std::io::ErrorKind::NotFound,
            "synthetic"
        )),
        -2
    );
    assert_eq!(
        windows_io_err_to_neg_errno(&std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            "synthetic"
        )),
        -13
    );
    assert_eq!(
        windows_io_err_to_neg_errno(&std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            "synthetic"
        )),
        -17
    );
    assert_eq!(
        windows_io_err_to_neg_errno(&std::io::Error::new(
            std::io::ErrorKind::WouldBlock,
            "synthetic"
        )),
        -11
    );
    assert_eq!(
        windows_io_err_to_neg_errno(&std::io::Error::new(
            std::io::ErrorKind::BrokenPipe,
            "synthetic"
        )),
        -32
    );
    assert_eq!(
        windows_io_err_to_neg_errno(&std::io::Error::other("synthetic")),
        -5
    );
    assert_eq!(
        windows_io_err_to_neg_errno(&std::io::Error::from_raw_os_error(2)),
        -2
    );
    assert_eq!(
        windows_io_err_to_neg_errno(&std::io::Error::from_raw_os_error(5)),
        -13
    );

    // 3. RLFX `.dll` compilation: determinism, W^X, sorted IMAGE_EXPORT_DIRECTORY, POSIX alias imports.
    let dll_prog = build_sample_rlfx_dll_program()?;
    let (dll_a, rep_a) =
        compile_shared_lib_elf64_bytes_for_target(&dll_prog, AotTarget::X86_64Windows)
            .map_err(|e| format!("compile sample DLL pass 1: {e}"))?;
    let (dll_b, _) = compile_shared_lib_elf64_bytes_for_target(&dll_prog, AotTarget::X86_64Windows)
        .map_err(|e| format!("compile sample DLL pass 2: {e}"))?;
    assert_eq!(dll_a, dll_b, "PE32+ DLL emission must be deterministic");
    assert_eq!(rep_a.target, AotTarget::X86_64Windows);
    validate_pe64_image(&dll_a, true, "sample_rlfx_dll")?;

    let exports = list_pe64_exports(&dll_a)?;
    assert_eq!(
        exports,
        vec![
            "a_hypot_call",
            "b_trap_div72",
            "c_scale_buf",
            "m_getpid",
            "z_add_six",
        ],
        "DLL exports must be lexicographically sorted"
    );
    let dll_imports = list_pe64_imports(&dll_a)?;
    assert!(
        dll_imports
            .iter()
            .any(|(d, s)| d.eq_ignore_ascii_case("ucrtbase.dll") && s == "_hypot"),
        "expected ucrtbase.dll!_hypot import, got {dll_imports:?}"
    );
    assert!(
        dll_imports
            .iter()
            .any(|(d, s)| d.eq_ignore_ascii_case("ucrtbase.dll") && s == "_getpid"),
        "expected ucrtbase.dll!_getpid import, got {dll_imports:?}"
    );

    // SysExit must be rejected for X86_64Windows shared libraries just like Linux/macOS.
    let sys_exit_prog = assemble_rls(
        r#"
cap STDIO
c_export 0 func=0 sym="bad_exit" params=void ret=i64
proof 1 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 2 rule=func_region_effect func=0 slot=none pre=owned post=owned
node $f0 = Func i64x1 a=0 b=0
node $z = ConstI64 i64x1 const_i64=0
node $ex = SysExit i64x1 a=$z b=0
node $e0 = End i64x1 a=$z b=1
output $f0
"#,
    )
    .map_err(|e| format!("assemble sys_exit dll: {e}"))?;
    assert!(matches!(
        compile_shared_lib_elf64_bytes_for_target(&sys_exit_prog, AotTarget::X86_64Windows),
        Err(AotError::UnsupportedGraph(_))
    ));

    // 4. Standalone traps (70..=76), columnar AVX2, and Tier 0 FFI bridge worker PE32+.
    for (trap_code, trap_prog) in build_v12_standalone_trap_programs()? {
        let (pe, rep) = compile_to_elf64_bytes_for_target(&trap_prog, AotTarget::X86_64Windows)
            .map_err(|e| format!("compile trap {trap_code} PE32+: {e}"))?;
        assert_eq!(rep.target, AotTarget::X86_64Windows);
        validate_pe64_image(&pe, false, &format!("trap_{trap_code}"))?;
    }
    let col_prog = build_v12_columnar_avx2_program()?;
    let (col_pe, col_rep) = compile_to_elf64_bytes_for_target(&col_prog, AotTarget::X86_64Windows)
        .map_err(|e| format!("compile columnar PE32+: {e}"))?;
    assert_eq!(col_rep.target, AotTarget::X86_64Windows);
    assert!(col_rep.simd_vectorized);
    validate_pe64_image(&col_pe, false, "columnar_avx2")?;

    let bridge_ffi = FfiMetadata {
        libs: vec!["libc.so.6".to_owned(), "libsqlite3.so.0".to_owned()],
        imports: vec![
            FfiImport {
                lib_idx: 0,
                arity: 1,
                ret: FfiRetKind::I64,
                params: [
                    FfiParamKind::PtrNul,
                    FfiParamKind::I64,
                    FfiParamKind::I64,
                    FfiParamKind::I64,
                    FfiParamKind::I64,
                    FfiParamKind::I64,
                ],
                import_flags: 0,
                sym: "strlen".to_owned(),
            },
            FfiImport {
                lib_idx: 1,
                arity: 0,
                ret: FfiRetKind::I64,
                params: [FfiParamKind::I64; 6],
                import_flags: 0,
                sym: "sqlite3_libversion_number".to_owned(),
            },
        ],
    };
    let bridge_pe =
        compile_ffi_bridge_worker_elf64_for_target(&bridge_ffi, AotTarget::X86_64Windows)
            .map_err(|e| format!("compile Windows FFI bridge worker: {e}"))?;
    validate_pe64_image(&bridge_pe, false, "win64_ffi_bridge_worker")?;
    let bridge_imps = list_pe64_imports(&bridge_pe)?;
    assert!(bridge_imps
        .iter()
        .any(|(d, s)| d.eq_ignore_ascii_case("ws2_32.dll") && s == "WSAStartup"));
    assert!(bridge_imps
        .iter()
        .any(|(d, s)| d.eq_ignore_ascii_case("sqlite3.dll") && s == "sqlite3_libversion_number"));

    // 5. All 64 conformance programs (`Rul-50` + 14 Milestone 1-5 exit programs) cross-compiled
    //    and structurally validated as deterministic `PE32+` `.exe` images.
    let mut verified_count = 0usize;
    let tasks = build_rul50_tasks();
    assert_eq!(tasks.len(), 50);
    for task in &tasks {
        let ref_path = repo_root().join(format!("bench/rul50/ref/{}.rls", task.id));
        let rls_src = fs::read_to_string(&ref_path)
            .map_err(|e| format!("read {}: {e}", ref_path.display()))?;
        let prog = assemble_rls(&rls_src).map_err(|e| format!("assemble {}: {e}", task.id))?;
        let (pe, rep) = compile_to_elf64_bytes_for_target(&prog, AotTarget::X86_64Windows)
            .map_err(|e| format!("compile {} for X86_64Windows: {e}", task.id))?;
        assert_eq!(rep.target, AotTarget::X86_64Windows);
        validate_pe64_image(&pe, false, task.id)?;
        verified_count += 1;
    }

    let exit_programs: Vec<(&str, RulProgram)> = vec![
        (
            "v05_brainfuck",
            load_and_verify_program("perf/v0_5_exit/brainfuck.rls")?,
        ),
        (
            "v05_fib",
            load_and_verify_program("perf/v0_5_exit/fib.rls")?,
        ),
        (
            "v05_quicksort",
            load_and_verify_program("perf/v0_5_exit/quicksort.rls")?,
        ),
        (
            "v05_sieve",
            load_and_verify_program("perf/v0_5_exit/sieve.rls")?,
        ),
        (
            "v05_sha256",
            load_and_verify_program("perf/v0_5_exit/sha256.rls")?,
        ),
        ("v06_json_parser", link_exit_json_parser()?),
        ("v06_kv_store", link_exit_kv_store()?),
        ("v06_wc_grep", link_exit_wc_grep()?),
        (
            "v07_cat",
            link_v07_exit(&["stdlib/io.rls", "perf/v0_7_exit/cat.rls"], "cat::main")?,
        ),
        (
            "v07_wc",
            link_v07_exit(&["stdlib/io.rls", "perf/v0_7_exit/wc.rls"], "wc::main")?,
        ),
        (
            "v07_grep",
            link_v07_exit(&["stdlib/io.rls", "perf/v0_7_exit/grep.rls"], "grep::main")?,
        ),
        (
            "v07_csv_agg",
            link_v07_exit(
                &[
                    "stdlib/io.rls",
                    "perf/v0_7_exit/csv_kernel.rls",
                    "perf/v0_7_exit/csv_agg.rls",
                ],
                "csv_agg::main",
            )?,
        ),
        ("v08_http_kv_server", link_http_kv_server()?),
        ("v09_sqlite_service", link_sqlite_service()?),
    ];
    assert_eq!(exit_programs.len(), 14);
    for (name, prog) in &exit_programs {
        let (pe_1, rep) = compile_to_elf64_bytes_for_target(prog, AotTarget::X86_64Windows)
            .map_err(|e| format!("compile {name} for X86_64Windows: {e}"))?;
        let (pe_2, _) = compile_to_elf64_bytes_for_target(prog, AotTarget::X86_64Windows)
            .map_err(|e| format!("compile {name} (2nd pass): {e}"))?;
        assert_eq!(pe_1, pe_2, "{name} PE32+ emission must be deterministic");
        assert_eq!(rep.target, AotTarget::X86_64Windows);
        validate_pe64_image(&pe_1, false, name)?;
        verified_count += 1;
    }
    assert_eq!(
        verified_count, 64,
        "expected all 64 conformance programs verified for X86_64Windows"
    );

    Ok(())
}

// =========================================================================
// AC-2: Zero Linux `syscall` Opcodes, Win64 ABI (`sret` + `XMM6..XMM15`),
//       `WaitOnAddress`, `WSAPoll`, and Untouched `X86_64Linux` ELF64
// =========================================================================

/// Exercises Windows `SysOpenAt` edge cases & `dirfd` verbatim-`\\?\` path canonicalization
/// between `Tier 0` and `PE32+ AOT` inside `argv[1]` (with `<argv[1]>/sub` pre-created):
/// - bit 0  (1):    `O_WRONLY|O_TRUNC|O_APPEND` (!O_CREAT) on `"missing.txt"` -> `-2` (`-ENOENT`)
/// - bit 1  (2):    `O_WRONLY|O_CREAT|O_TRUNC|O_APPEND` on `"target.txt"` -> `vfd >= 3`, write `"hello"`
/// - bit 2  (4):    `O_RDWR|O_CREAT|O_TRUNC|O_APPEND` on `"target.txt"` -> `vfd >= 3`, write `"xy"`
/// - bit 3  (8):    `O_WRONLY|O_TRUNC|O_APPEND` (!O_CREAT) on `"target.txt"` -> `vfd >= 3`, write `"z"`
/// - bit 4  (16):   `O_RDONLY` readback of `"target.txt"` returns exactly `1` byte
/// - bit 5  (32):   first byte read back == `'z'` (`122`)
/// - bit 6  (64):   `O_RDONLY|O_CREAT` on `"."` -> `-21` (`-EISDIR`)
/// - bit 7  (128):  `O_RDONLY|O_TRUNC` on `"."` -> `-21` (`-EISDIR`)
/// - bit 8  (256):  `O_RDONLY|O_APPEND` on `"."` -> `-21` (`-EISDIR`)
/// - bit 9  (512):  `O_WRONLY|O_CREAT|O_TRUNC|O_APPEND` on `"."` -> `-21` (`-EISDIR`)
/// - bit 10 (1024): `O_RDONLY|O_DIRECTORY` on `"."` against `dirfd` -> `vfd >= 3`
/// - bit 11 (2048): `O_RDONLY` on `"./target.txt"` against `dirfd` -> reads `1` byte `'z'`
/// - bit 12 (4096): `O_RDONLY` on `"sub/../target.txt"` against `dirfd` -> reads `1` byte `'z'`
/// - bit 13 (8192): `O_RDONLY|O_DIRECTORY|O_TRUNC` on `"target.txt"` -> `-20` (`-ENOTDIR`) without truncating
///
/// All 14 checks pass => output == `16383` (`0x3FFF`).
fn build_v12_sys_openat_edge_parity_program() -> Result<RulProgram, String> {
    use std::fmt::Write as _;

    let mut src = String::from(
        "\
cap FS_READ|FS_WRITE|STDIO
proof 1 rule=region_decl target=0 lo=512 hi=512 witness=u8:plain
proof 2 rule=region_decl target=1 lo=128 hi=128 witness=u8:plain
proof 3 rule=region_decl target=2 lo=64 hi=64 witness=u8:plain
node $zero = ConstI64 i64x1 const_i64=0
node $one = ConstI64 i64x1 const_i64=1
node $two = ConstI64 i64x1 const_i64=2
node $five = ConstI64 i64x1 const_i64=5
node $eight = ConstI64 i64x1 const_i64=8
node $i12 = ConstI64 i64x1 const_i64=12
node $i16 = ConstI64 i64x1 const_i64=16
node $i24 = ConstI64 i64x1 const_i64=24
node $i32 = ConstI64 i64x1 const_i64=32
node $i40 = ConstI64 i64x1 const_i64=40
node $i48 = ConstI64 i64x1 const_i64=48
node $i64 = ConstI64 i64x1 const_i64=64
node $len11 = ConstI64 i64x1 const_i64=11
node $len10 = ConstI64 i64x1 const_i64=10
node $len12 = ConstI64 i64x1 const_i64=12
node $len17 = ConstI64 i64x1 const_i64=17
node $cap512 = ConstI64 i64x1 const_i64=512
node $atcwd = ConstI64 i64x1 const_i64=-100
node $mode = ConstI64 i64x1 const_i64=420
node $f_dir = ConstI64 i64x1 const_i64=65536
node $f_dir_trunc = ConstI64 i64x1 const_i64=66048
node $f_ro_creat = ConstI64 i64x1 const_i64=64
node $f_ro_trunc = ConstI64 i64x1 const_i64=512
node $f_ro_append = ConstI64 i64x1 const_i64=1024
node $f_wo_ta = ConstI64 i64x1 const_i64=1537
node $f_wo_cta = ConstI64 i64x1 const_i64=1601
node $f_rw_cta = ConstI64 i64x1 const_i64=1602
node $enoent = ConstI64 i64x1 const_i64=-2
node $enotdir = ConstI64 i64x1 const_i64=-20
node $eisdir = ConstI64 i64x1 const_i64=-21
node $ch_z = ConstI64 i64x1 const_i64=122
node $dirlen = SysArgv i64x1 a=$zero b=0 c=$zero d=$cap512
node $ca_dir = CallArg i64x1 a=$zero b=$dirlen c=$f_dir d=$mode
node $dirfd = SysOpenAt i64x1 a=$atcwd b=0
",
    );

    let emit_bytes = |dst: &mut String, region: u8, base: usize, bytes: &[u8], tag: &str| {
        for (i, &b) in bytes.iter().enumerate() {
            let off = base + i;
            let _ = writeln!(
                dst,
                "node ${tag}_off_{i} = ConstI64 i64x1 const_i64={off}\n\
                 node ${tag}_ci_{i} = ConstI64 i64x1 const_i64={b}\n\
                 node ${tag}_cu_{i} = Cast u8x1 a=${tag}_ci_{i} b=0\n\
                 node ${tag}_st_{i} = RegionStore u8x1 a={region} b=${tag}_off_{i} c=${tag}_cu_{i}"
            );
        }
    };
    emit_bytes(&mut src, 1, 0, b"missing.txt", "r1m");
    emit_bytes(&mut src, 1, 16, b"target.txt", "r1t");
    emit_bytes(&mut src, 1, 32, b".", "r1d");
    emit_bytes(&mut src, 1, 40, b"./target.txt", "r1dt");
    emit_bytes(&mut src, 1, 64, b"sub/../target.txt", "r1st");
    emit_bytes(&mut src, 2, 0, b"hello", "r2h");
    emit_bytes(&mut src, 2, 8, b"xy", "r2x");
    emit_bytes(&mut src, 2, 12, b"z", "r2z");

    src.push_str(
        "\
node $ca_a = CallArg i64x1 a=$zero b=$len11 c=$f_wo_ta d=$mode
node $fa = SysOpenAt i64x1 a=$dirfd b=1
node $ca_b1 = CallArg i64x1 a=$i16 b=$len10 c=$f_wo_cta d=$mode
node $fb1 = SysOpenAt i64x1 a=$dirfd b=1
node $wb1 = SysWrite i64x1 a=$fb1 b=2 c=$zero d=$five
node $cb1 = SysClose i64x1 a=$fb1
node $ca_b2 = CallArg i64x1 a=$i16 b=$len10 c=$f_rw_cta d=$mode
node $fb2 = SysOpenAt i64x1 a=$dirfd b=1
node $wb2 = SysWrite i64x1 a=$fb2 b=2 c=$eight d=$two
node $cb2 = SysClose i64x1 a=$fb2
node $ca_b3 = CallArg i64x1 a=$i16 b=$len10 c=$f_wo_ta d=$mode
node $fb3 = SysOpenAt i64x1 a=$dirfd b=1
node $wb3 = SysWrite i64x1 a=$fb3 b=2 c=$i12 d=$one
node $cb3 = SysClose i64x1 a=$fb3
node $ca_rd = CallArg i64x1 a=$i16 b=$len10 c=$zero d=$mode
node $frd = SysOpenAt i64x1 a=$dirfd b=1
node $nrd = SysRead i64x1 a=$frd b=2 c=$i16 d=$eight
node $crd = SysClose i64x1 a=$frd
node $b0u = RegionLoad u8x1 a=2 b=$i16
node $b0 = Cast i64x1 a=$b0u b=0
node $ca_c1 = CallArg i64x1 a=$i32 b=$one c=$f_ro_creat d=$mode
node $fc1 = SysOpenAt i64x1 a=$dirfd b=1
node $ca_c2 = CallArg i64x1 a=$i32 b=$one c=$f_ro_trunc d=$mode
node $fc2 = SysOpenAt i64x1 a=$dirfd b=1
node $ca_c3 = CallArg i64x1 a=$i32 b=$one c=$f_ro_append d=$mode
node $fc3 = SysOpenAt i64x1 a=$dirfd b=1
node $ca_c4 = CallArg i64x1 a=$i32 b=$one c=$f_wo_cta d=$mode
node $fc4 = SysOpenAt i64x1 a=$dirfd b=1
node $ca_dotdir = CallArg i64x1 a=$i32 b=$one c=$f_dir d=$mode
node $fdotdir = SysOpenAt i64x1 a=$dirfd b=1
node $cdotdir = SysClose i64x1 a=$fdotdir
node $ca_dt = CallArg i64x1 a=$i40 b=$len12 c=$zero d=$mode
node $fdt = SysOpenAt i64x1 a=$dirfd b=1
node $ndt = SysRead i64x1 a=$fdt b=2 c=$i24 d=$eight
node $cdt = SysClose i64x1 a=$fdt
node $bdtu = RegionLoad u8x1 a=2 b=$i24
node $bdt = Cast i64x1 a=$bdtu b=0
node $ca_st = CallArg i64x1 a=$i64 b=$len17 c=$zero d=$mode
node $fst = SysOpenAt i64x1 a=$dirfd b=1
node $nst = SysRead i64x1 a=$fst b=2 c=$i32 d=$eight
node $cst = SysClose i64x1 a=$fst
node $bstu = RegionLoad u8x1 a=2 b=$i32
node $bst = Cast i64x1 a=$bstu b=0
node $ca_odirt = CallArg i64x1 a=$i16 b=$len10 c=$f_dir_trunc d=$mode
node $fodirt = SysOpenAt i64x1 a=$dirfd b=1
node $ca_rd2 = CallArg i64x1 a=$i40 b=$len12 c=$zero d=$mode
node $frd2 = SysOpenAt i64x1 a=$dirfd b=1
node $nrd2 = SysRead i64x1 a=$frd2 b=2 c=$i48 d=$eight
node $crd2 = SysClose i64x1 a=$frd2
node $b2u = RegionLoad u8x1 a=2 b=$i48
node $b2 = Cast i64x1 a=$b2u b=0
node $cdir = SysClose i64x1 a=$dirfd
node $ok0b = CmpEq maskx1 a=$fa b=$enoent
node $ok1b = CmpGt maskx1 a=$fb1 b=$two
node $ok2b = CmpGt maskx1 a=$fb2 b=$two
node $ok3b = CmpGt maskx1 a=$fb3 b=$two
node $ok4b = CmpEq maskx1 a=$nrd b=$one
node $ok5b = CmpEq maskx1 a=$b0 b=$ch_z
node $ok6b = CmpEq maskx1 a=$fc1 b=$eisdir
node $ok7b = CmpEq maskx1 a=$fc2 b=$eisdir
node $ok8b = CmpEq maskx1 a=$fc3 b=$eisdir
node $ok9b = CmpEq maskx1 a=$fc4 b=$eisdir
node $ok10b = CmpGt maskx1 a=$fdotdir b=$two
node $ok11a = CmpGt maskx1 a=$fdt b=$two
node $ok11b = CmpEq maskx1 a=$ndt b=$one
node $ok11c = CmpEq maskx1 a=$bdt b=$ch_z
node $ok11ai = Cast i64x1 a=$ok11a b=0
node $ok11bi = Cast i64x1 a=$ok11b b=0
node $ok11ci = Cast i64x1 a=$ok11c b=0
node $ok11ab = BitAnd i64x1 a=$ok11ai b=$ok11bi
node $ok11 = BitAnd i64x1 a=$ok11ab b=$ok11ci
node $ok12a = CmpGt maskx1 a=$fst b=$two
node $ok12b = CmpEq maskx1 a=$nst b=$one
node $ok12c = CmpEq maskx1 a=$bst b=$ch_z
node $ok12ai = Cast i64x1 a=$ok12a b=0
node $ok12bi = Cast i64x1 a=$ok12b b=0
node $ok12ci = Cast i64x1 a=$ok12c b=0
node $ok12ab = BitAnd i64x1 a=$ok12ai b=$ok12bi
node $ok12 = BitAnd i64x1 a=$ok12ab b=$ok12ci
node $ok13a = CmpEq maskx1 a=$fodirt b=$enotdir
node $ok13b = CmpEq maskx1 a=$nrd2 b=$one
node $ok13c = CmpEq maskx1 a=$b2 b=$ch_z
node $ok13ai = Cast i64x1 a=$ok13a b=0
node $ok13bi = Cast i64x1 a=$ok13b b=0
node $ok13ci = Cast i64x1 a=$ok13c b=0
node $ok13ab = BitAnd i64x1 a=$ok13ai b=$ok13bi
node $ok13 = BitAnd i64x1 a=$ok13ab b=$ok13ci
node $ok0 = Cast i64x1 a=$ok0b b=0
node $ok1 = Cast i64x1 a=$ok1b b=0
node $ok2 = Cast i64x1 a=$ok2b b=0
node $ok3 = Cast i64x1 a=$ok3b b=0
node $ok4 = Cast i64x1 a=$ok4b b=0
node $ok5 = Cast i64x1 a=$ok5b b=0
node $ok6 = Cast i64x1 a=$ok6b b=0
node $ok7 = Cast i64x1 a=$ok7b b=0
node $ok8 = Cast i64x1 a=$ok8b b=0
node $ok9 = Cast i64x1 a=$ok9b b=0
node $ok10 = Cast i64x1 a=$ok10b b=0
node $m1 = ConstI64 i64x1 const_i64=2
node $m2 = ConstI64 i64x1 const_i64=4
node $m3 = ConstI64 i64x1 const_i64=8
node $m4 = ConstI64 i64x1 const_i64=16
node $m5 = ConstI64 i64x1 const_i64=32
node $m6 = ConstI64 i64x1 const_i64=64
node $m7 = ConstI64 i64x1 const_i64=128
node $m8 = ConstI64 i64x1 const_i64=256
node $m9 = ConstI64 i64x1 const_i64=512
node $m10 = ConstI64 i64x1 const_i64=1024
node $m11 = ConstI64 i64x1 const_i64=2048
node $m12 = ConstI64 i64x1 const_i64=4096
node $m13 = ConstI64 i64x1 const_i64=8192
node $s1 = Mul i64x1 a=$ok1 b=$m1
node $s2 = Mul i64x1 a=$ok2 b=$m2
node $s3 = Mul i64x1 a=$ok3 b=$m3
node $s4 = Mul i64x1 a=$ok4 b=$m4
node $s5 = Mul i64x1 a=$ok5 b=$m5
node $s6 = Mul i64x1 a=$ok6 b=$m6
node $s7 = Mul i64x1 a=$ok7 b=$m7
node $s8 = Mul i64x1 a=$ok8 b=$m8
node $s9 = Mul i64x1 a=$ok9 b=$m9
node $s10 = Mul i64x1 a=$ok10 b=$m10
node $s11 = Mul i64x1 a=$ok11 b=$m11
node $s12 = Mul i64x1 a=$ok12 b=$m12
node $s13 = Mul i64x1 a=$ok13 b=$m13
node $a1 = Add i64x1 a=$ok0 b=$s1
node $a2 = Add i64x1 a=$a1 b=$s2
node $a3 = Add i64x1 a=$a2 b=$s3
node $a4 = Add i64x1 a=$a3 b=$s4
node $a5 = Add i64x1 a=$a4 b=$s5
node $a6 = Add i64x1 a=$a5 b=$s6
node $a7 = Add i64x1 a=$a6 b=$s7
node $a8 = Add i64x1 a=$a7 b=$s8
node $a9 = Add i64x1 a=$a8 b=$s9
node $a10 = Add i64x1 a=$a9 b=$s10
node $a11 = Add i64x1 a=$a10 b=$s11
node $a12 = Add i64x1 a=$a11 b=$s12
node $a13 = Add i64x1 a=$a12 b=$s13
output $a13
",
    );
    assemble_rls(&src).map_err(|e| format!("assemble sys_openat edge parity: {e}"))
}

/// Builds a TCP `SO_REUSEADDR`/`SO_REUSEPORT` sibling-listener + non-listening bound socket test:
/// 1. Binds `s_nl` to `127.0.0.1:0` (without calling `listen`).
/// 2. Connects `c1` to `s_nl`'s address -> must return `-111` (`-ECONNREFUSED`).
/// 3. Binds sibling `s_listen` to the exact same `127.0.0.1:port` and calls `listen`.
/// 4. Connects `c2` to that address -> sibling listener overrides `s_nl`, returns `0`, and `accept` succeeds (`>= 3`).
///
/// Returns `100` (`(-111 == -111) * 10 + (c2_rc == 0) * 40 + (acc >= 3) * 50`).
fn build_v12_tcp_reuseaddr_sibling_listener_program() -> Result<RulProgram, String> {
    let rls = r#"
cap NET
proof 1 rule=region_decl target=0 lo=0 hi=32 witness=u8:plain
node $c0 = ConstI64 i64x1 const_i64=0
node $c1 = ConstI64 i64x1 const_i64=1
node $c2 = ConstI64 i64x1 const_i64=2
node $c3 = ConstI64 i64x1 const_i64=3
node $c4 = ConstI64 i64x1 const_i64=4
node $c5 = ConstI64 i64x1 const_i64=5
node $c6 = ConstI64 i64x1 const_i64=6
node $c7 = ConstI64 i64x1 const_i64=7
node $c10 = ConstI64 i64x1 const_i64=10
node $c16 = ConstI64 i64x1 const_i64=16
node $c32 = ConstI64 i64x1 const_i64=32
node $c40 = ConstI64 i64x1 const_i64=40
node $c50 = ConstI64 i64x1 const_i64=50
node $c127 = ConstI64 i64x1 const_i64=127
node $neg111 = ConstI64 i64x1 const_i64=-111

node $addr = RegionNew u8x1 a=0 b=$c32
node $u0 = Cast u8x1 a=$c0 b=0
node $u1 = Cast u8x1 a=$c1 b=0
node $u2 = Cast u8x1 a=$c2 b=0
node $u127 = Cast u8x1 a=$c127 b=0
# sockaddr_in 127.0.0.1:0 -> [2, 0, 0, 0, 127, 0, 0, 1, ...]
node $st0 = RegionStore u8x1 a=0 b=$c0 c=$u2
node $st1 = RegionStore u8x1 a=0 b=$c1 c=$u0
node $st2 = RegionStore u8x1 a=0 b=$c2 c=$u0
node $st3 = RegionStore u8x1 a=0 b=$c3 c=$u0
node $st4 = RegionStore u8x1 a=0 b=$c4 c=$u127
node $st5 = RegionStore u8x1 a=0 b=$c5 c=$u0
node $st6 = RegionStore u8x1 a=0 b=$c6 c=$u0
node $st7 = RegionStore u8x1 a=0 b=$c7 c=$u1

# 1. Non-listening bound TCP socket `s_nl` with SO_REUSEADDR + SO_REUSEPORT
node $s_nl = SysSocket i64x1 a=$c2 b=$c1 c=$c0
node $opt1 = SysSetsockopt i64x1 a=$s_nl b=$c1 c=$c1
node $opt2 = SysSetsockopt i64x1 a=$s_nl b=$c3 c=$c1
node $b1 = SysBind i64x1 a=$s_nl b=0 c=$c0 d=$c16
node $g1 = SysGetsockname i64x1 a=$s_nl b=0 c=$c0 d=$c16

# 2. Client `c1` connecting while only `s_nl` is bound must get -111 (-ECONNREFUSED)
node $cli1 = SysSocket i64x1 a=$c2 b=$c1 c=$c0
node $rc1 = SysConnect i64x1 a=$cli1 b=0 c=$c0 d=$c16
node $cl_cli1 = SysClose i64x1 a=$cli1 b=0

# 3. Sibling listening socket `s_listen` on the exact same 127.0.0.1:port
node $s_ls = SysSocket i64x1 a=$c2 b=$c1 c=$c0
node $opt3 = SysSetsockopt i64x1 a=$s_ls b=$c1 c=$c1
node $opt4 = SysSetsockopt i64x1 a=$s_ls b=$c3 c=$c1
node $b2 = SysBind i64x1 a=$s_ls b=0 c=$c0 d=$c16
node $ls = SysListen i64x1 a=$s_ls b=$c4

# 4. Client `c2` must bypass `s_nl` because sibling `s_listen` IS listening!
node $cli2 = SysSocket i64x1 a=$c2 b=$c1 c=$c0
node $rc2 = SysConnect i64x1 a=$cli2 b=0 c=$c0 d=$c16
node $acc = SysAccept i64x1 a=$s_ls b=none c=none d=$c0

node $cl_acc = SysClose i64x1 a=$acc b=0
node $cl_cli2 = SysClose i64x1 a=$cli2 b=0
node $cl_ls = SysClose i64x1 a=$s_ls b=0
node $cl_nl = SysClose i64x1 a=$s_nl b=0
node $free_a = RegionFree u8x1 a=0 b=0

node $m1 = CmpEq maskx1 a=$rc1 b=$neg111
node $i1 = Cast i64x1 a=$m1 b=0
node $p1 = Mul i64x1 a=$i1 b=$c10
node $m2 = CmpEq maskx1 a=$rc2 b=$c0
node $i2 = Cast i64x1 a=$m2 b=0
node $p2 = Mul i64x1 a=$i2 b=$c40
node $m3 = CmpGt maskx1 a=$acc b=$c2
node $i3 = Cast i64x1 a=$m3 b=0
node $p3 = Mul i64x1 a=$i3 b=$c50
node $s1 = Add i64x1 a=$p1 b=$p2
node $out = Add i64x1 a=$s1 b=$p3
output $out
"#;
    assemble_rls(rls).map_err(|e| format!("assemble v12 tcp reuseaddr sibling listener: {e}"))
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies Win64 ABI sret/XMM6..XMM15/shadow-space/TEB/WSAPoll/connect/spinlock invariants and cross-OS parity"
)]
fn v12_windows_win64_abi_no_linux_syscall_and_wsapoll() -> Result<(), String> {
    let col_prog = build_v12_columnar_avx2_program()?;
    let wsapoll_prog = build_v12_wsapoll_eventfd_chan_program()?;
    let http_prog = link_http_kv_server()?;
    let sql_prog = link_sqlite_service()?;
    let dll_prog = build_sample_rlfx_dll_program()?;

    let (col_pe, _) = compile_to_elf64_bytes_for_target(&col_prog, AotTarget::X86_64Windows)
        .map_err(|e| format!("compile col PE: {e}"))?;
    let (wsa_pe, _) = compile_to_elf64_bytes_for_target(&wsapoll_prog, AotTarget::X86_64Windows)
        .map_err(|e| format!("compile wsapoll PE: {e}"))?;
    let (http_pe, _) = compile_to_elf64_bytes_for_target(&http_prog, AotTarget::X86_64Windows)
        .map_err(|e| format!("compile http PE: {e}"))?;
    let (sql_pe, _) = compile_to_elf64_bytes_for_target(&sql_prog, AotTarget::X86_64Windows)
        .map_err(|e| format!("compile sql PE: {e}"))?;
    let (dll_pe, _) =
        compile_shared_lib_elf64_bytes_for_target(&dll_prog, AotTarget::X86_64Windows)
            .map_err(|e| format!("compile dll PE: {e}"))?;

    // 1. Verify expected Win32 / Winsock2 / WaitOnAddress imports on wsapoll & http_kv & sqlite.
    let wsa_imps = list_pe64_imports(&wsa_pe)?;
    for (dll, sym) in [
        ("ws2_32.dll", "WSAStartup"),
        ("ws2_32.dll", "WSAPoll"),
        ("api-ms-win-core-synch-l1-2-0.dll", "WaitOnAddress"),
        ("api-ms-win-core-synch-l1-2-0.dll", "WakeByAddressAll"),
        ("kernel32.dll", "CreateThread"),
        ("kernel32.dll", "WaitForSingleObject"),
        ("kernel32.dll", "GetActiveProcessorCount"),
        ("kernel32.dll", "ExitProcess"),
    ] {
        assert!(
            wsa_imps
                .iter()
                .any(|(d, s)| d.eq_ignore_ascii_case(dll) && s == sym),
            "expected ({dll}, {sym}) in wsapoll+chan PE imports, got {wsa_imps:?}"
        );
    }

    let sql_imps = list_pe64_imports(&sql_pe)?;
    assert!(
        sql_imps
            .iter()
            .any(|(d, s)| d.eq_ignore_ascii_case("sqlite3.dll") && s == "sqlite3_open_v2"),
        "expected sqlite3.dll!sqlite3_open_v2 in sqlite_service PE imports"
    );
    assert!(
        sql_imps
            .iter()
            .any(|(d, s)| d.eq_ignore_ascii_case("libcrypto-3-x64.dll") && s == "SHA256"),
        "expected libcrypto-3-x64.dll!SHA256 in sqlite_service PE imports"
    );

    // 2. Disassemble every PE32+ image via `llvm-objdump -d` and assert ZERO Linux `syscall`
    //    instructions anywhere in `.text`, plus `movdqu` XMM6..XMM15 preservation in `.dll`.
    for (tag, img) in [
        ("col_pe", col_pe.as_slice()),
        ("wsa_pe", wsa_pe.as_slice()),
        ("http_pe", http_pe.as_slice()),
        ("sql_pe", sql_pe.as_slice()),
        ("dll_pe", dll_pe.as_slice()),
    ] {
        if let Some(asm) = disassemble_pe64_with_llvm_objdump(img, tag)? {
            for line in asm.lines() {
                let trimmed = line.trim();
                assert!(
                    !trimmed.ends_with("\tsyscall")
                        && !trimmed.contains("\tsyscall\t")
                        && !trimmed.contains(" syscall"),
                    "{tag} emitted forbidden Linux `syscall` instruction: {line}"
                );
            }
            if tag == "dll_pe" {
                assert!(
                    asm.contains("xmm6") && asm.contains("xmm15"),
                    "dll_pe export stubs must save/restore Win64 non-volatile XMM6..XMM15"
                );
            }
        }
    }

    // 3. Regression checks for Win64 ABI/encoding invariants:
    //    - Dynamic 16-byte stack alignment (`mov r11, rsp; and rsp, -16`) in runtime stubs.
    //    - TEB `gs:[0x08]`/`gs:[0x10]` stack-bound update & restore on custom VirtualAlloc stacks.
    //    - Exact `lea r8, [rbp + r13 + 1]` (`4E 8D 44 2D 01`) in `Utf8ToUtf16Path`.
    //    - `Tier0FfiBridge` worker `hex_nibble` jump offsets (`77 04`) & non-clobbered `r8d`.
    //    - Non-Func inline `ChanBindEventfd` 32-byte Windows VFD stride.
    assert!(
        wsa_pe
            .windows(7)
            .any(|w| w == [0x49, 0x89, 0xE3, 0x48, 0x83, 0xE4, 0xF0]),
        "wsa_pe runtime stubs must dynamically align RSP to 16 bytes"
    );
    for (tag, img) in [("wsa_pe", wsa_pe.as_slice()), ("dll_pe", dll_pe.as_slice())] {
        assert!(
            img.windows(9)
                .any(|w| w == [0x65, 0x48, 0x89, 0x04, 0x25, 0x08, 0x00, 0x00, 0x00])
                && img
                    .windows(9)
                    .any(|w| w == [0x65, 0x48, 0x89, 0x04, 0x25, 0x10, 0x00, 0x00, 0x00]),
            "{tag} must update Windows TEB StackBase (gs:[0x08]) and StackLimit (gs:[0x10])"
        );
    }
    assert!(
        dll_pe
            .windows(9)
            .any(|w| w == [0x65, 0x48, 0x8B, 0x04, 0x25, 0x08, 0x00, 0x00, 0x00])
            && dll_pe
                .windows(9)
                .any(|w| w == [0x65, 0x48, 0x8B, 0x04, 0x25, 0x10, 0x00, 0x00, 0x00]),
        "dll_pe must save/restore host TEB StackBase and StackLimit"
    );
    let cat_prog = link_v07_exit(&["stdlib/io.rls", "perf/v0_7_exit/cat.rls"], "cat::main")?;
    let (cat_pe, _) = compile_to_elf64_bytes_for_target(&cat_prog, AotTarget::X86_64Windows)
        .map_err(|e| format!("compile cat PE: {e}"))?;
    validate_pe64_image(&cat_pe, false, "cat_pe")?;
    if let Some(asm) = disassemble_pe64_with_llvm_objdump(&cat_pe, "cat_pe")? {
        for line in asm.lines() {
            let trimmed = line.trim();
            assert!(
                !trimmed.ends_with("\tsyscall")
                    && !trimmed.contains("\tsyscall\t")
                    && !trimmed.contains(" syscall"),
                "cat_pe emitted forbidden Linux `syscall` instruction: {line}"
            );
            assert!(
                !trimmed.contains("<unknown>"),
                "cat_pe emitted undecodable x86_64 instruction: {line}"
            );
        }
    }
    assert!(
        cat_pe
            .windows(8)
            .any(|w| w == [0x5C, 0x00, 0x5C, 0x00, 0x3F, 0x00, 0x5C, 0x00])
            && cat_pe.windows(4).any(|w| w == [0x3A, 0x00, 0x5C, 0x00])
            && cat_pe.windows(4).any(|w| w == [0x66, 0x83, 0x3E, b'.'])
            && cat_pe
                .windows(6)
                .any(|w| w == [0x81, 0x3E, b'.', 0x00, b'.', 0x00]),
        "Utf8ToUtf16Path must lexically canonicalize `\\\\?\\` verbatim dirfd paths (drive/UNC root, `.`, and `..`)"
    );
    let sql_ffi_meta = crate::bytecode::FfiMetadata::from_bytes(&sql_prog.ffi_meta)
        .map_err(|e| format!("decode sql FfiMetadata: {e}"))?;
    let bridge_pe =
        crate::aot_windows::compile_windows_x86_64_ffi_bridge_worker_pe64(&sql_ffi_meta)
            .map_err(|e| format!("compile Windows Tier0FfiBridge worker PE: {e}"))?;
    validate_pe64_image(&bridge_pe, false, "tier0_ffi_bridge_worker")?;
    assert!(
        bridge_pe
            .windows(12)
            .any(|w| w == [0x8D, 0x50, 0x9F, 0x83, 0xFA, 0x05, 0x77, 0x04, 0x8D, 0x42, 0x0A, 0xC3])
            && bridge_pe
                .windows(12)
                .any(|w| w
                    == [0x8D, 0x50, 0xBF, 0x83, 0xFA, 0x05, 0x77, 0x04, 0x8D, 0x42, 0x0A, 0xC3]),
        "Tier0FfiBridge hex_nibble must jump +4 over 4-byte `lea eax, [rdx+10]; ret`"
    );
    assert!(
        bridge_pe.windows(3).any(|w| w == [0x41, 0x89, 0xC0])
            && bridge_pe.windows(3).any(|w| w == [0x44, 0x09, 0xC0]),
        "Tier0FfiBridge token parser must preserve high nibble in r8d across hex_nibble"
    );
    let inline_bind_prog = assemble_rls(
        "\
cap NET|TASK
chan 0 cap=4 kind=i64
node $z = ConstI64 i64x1 const_i64=0
node $ev = SysEventfd i64x1 a=$z b=$z
node $b = ChanBindEventfd i64x1 a=0 b=$ev
node $c = SysClose i64x1 a=$ev b=0
node $r = Add i64x1 a=$b b=$c
output $r
",
    )
    .map_err(|e| format!("assemble inline_bind_prog: {e}"))?;
    let (inline_bind_pe, _) =
        compile_to_elf64_bytes_for_target(&inline_bind_prog, AotTarget::X86_64Windows)
            .map_err(|e| format!("compile inline_bind_prog PE: {e}"))?;
    validate_pe64_image(&inline_bind_pe, false, "inline_chan_bind_eventfd")?;
    assert!(
        inline_bind_pe
            .windows(10)
            .any(|w| w == [0x48, 0xC1, 0xE0, 0x05, 0x48, 0x01, 0xC1, 0x8B, 0x51, 0x08]),
        "inline ChanBindEventfd on Windows must use 32-byte VFD stride (`shl rax, 5`)"
    );
    // Regression checks for:
    // - Windows `SysClose` atomic `lock cmpxchg [rbx+8], VFD_TAG_CLAIMING` claim loop (`F0 0F B1 53 08`)
    //   and 64-bit `cmp rdi, 1024` bounds check (`48 81 FF 00 04 00 00`) before channel unbind.
    // - Windows `WSAPoll` clean `WIN_POLLHUP` -> `EPOLLIN` mapping (`74 0A 83 C8 01 A8 08 74 03 83 C8 10`).
    assert!(
        inline_bind_pe
            .windows(5)
            .any(|w| w == [0xF0, 0x0F, 0xB1, 0x51, 0x08]),
        "Windows emit_sc_sys_close_body must atomically claim [rcx+8] -> VFD_TAG_CLAIMING before unbinding channels"
    );
    assert!(
        inline_bind_pe
            .windows(5)
            .any(|w| w == [0xF0, 0x0F, 0xB1, 0x53, 0x08]),
        "Windows SysClose stub must atomically claim slot via `lock cmpxchg dword ptr [rbx+8], edx`"
    );
    assert!(
        inline_bind_pe
            .windows(7)
            .any(|w| w == [0x48, 0x81, 0xFF, 0x00, 0x04, 0x00, 0x00]),
        "Windows emit_sc_sys_close_body must validate `rdi < 1024` before unbinding channels"
    );
    assert!(
        wsa_pe
            .windows(12)
            .any(|w| w == [0x74, 0x0A, 0x83, 0xC8, 0x01, 0xA8, 0x08, 0x74, 0x03, 0x83, 0xC8, 0x10]),
        "Windows WSAPoll must map clean WIN_POLLHUP to EPOLLIN (1) and only set EPOLLHUP when EPOLLERR is set"
    );
    assert!(
        wsa_pe.windows(14).any(|w| w == b"GetTickCount64"),
        "Windows SysEpollWait must import GetTickCount64 to track remaining timeout on masked-out clean WIN_POLLHUP"
    );
    assert!(
        wsa_pe
            .windows(8)
            .any(|w| w == [0x48, 0xC1, 0xE2, 0x05, 0x8B, 0x44, 0x10, 0x08]),
        "Windows SysEpollCtl must re-validate target_fd [vfd_base + r14*32 + 8] under [vfd_base + 0]"
    );
    assert!(
        wsa_pe
            .windows(5)
            .any(|w| w == [0x0F, 0xB7, 0x54, 0x24, 74]),
        "Windows SysRead(eventfd) must inspect WSAPoll revents after wakeup to exit -EBADF on concurrent close"
    );
    // Regression checks for iteration-4 convergence fixes:
    // - `emit_win_vfd_alloc` must NOT write `[r9 + 24] = 0` (`49 C7 41 18 00 00 00 00`) without holding the spinlock.
    // - `emit_stub_sys_close` must release `[rbx + 24] = 0` ONLY on `VFD_KIND_EVENTFD` (`41 83 FD 04 75 07 C7 43 18 00 00 00 00`).
    // - `emit_stub_sys_bind`/`sys_connect`/`sys_listen` must update `[rbx + 8]` via atomic `lock cmpxchg`
    //   and NEVER emit non-atomic `or dword ptr [rbx + 8], imm32` (`81 4B 08`).
    assert!(
        !wsa_pe
            .windows(8)
            .any(|w| w == [0x49, 0xC7, 0x41, 24, 0, 0, 0, 0]),
        "emit_win_vfd_alloc must not zero [r9 + 24] without holding the EVENTFD spinlock"
    );
    assert!(
        wsa_pe
            .windows(13)
            .any(|w| w == [0x41, 0x83, 0xFD, 4, 0x75, 0x07, 0xC7, 0x43, 24, 0, 0, 0, 0]),
        "emit_stub_sys_close must release [rbx + 24] only on VFD_KIND_EVENTFD"
    );
    let sibling_prog = build_v12_tcp_reuseaddr_sibling_listener_program()?;
    let (sibling_pe, _) =
        compile_to_elf64_bytes_for_target(&sibling_prog, AotTarget::X86_64Windows)
            .map_err(|e| format!("compile sibling listener PE: {e}"))?;
    validate_pe64_image(&sibling_pe, false, "tcp_reuseaddr_sibling_listener")?;
    if let Some(asm) = disassemble_pe64_with_llvm_objdump(&sibling_pe, "sibling_pe")? {
        for line in asm.lines() {
            let trimmed = line.trim();
            assert!(
                !trimmed.ends_with("\tsyscall")
                    && !trimmed.contains("\tsyscall\t")
                    && !trimmed.contains(" syscall"),
                "sibling_pe emitted forbidden Linux `syscall` instruction: {line}"
            );
            assert!(
                !trimmed.contains("<unknown>"),
                "sibling_pe emitted undecodable x86_64 instruction: {line}"
            );
        }
    }
    assert!(
        !sibling_pe.windows(3).any(|w| w == [0x81, 0x4B, 0x08]),
        "SysBind/SysConnect/SysListen must update [rbx + 8] via atomic lock cmpxchg, not non-atomic `or [rbx+8], imm32`"
    );
    assert!(
        sibling_pe.windows(3).any(|w| w == [0x49, 0x39, 0xDC]),
        "SysConnect pre-scan must skip self VFD slot (`cmp r12, rbx`)"
    );
    assert!(
        sibling_pe
            .windows(4)
            .any(|w| w == [0x45, 0x8B, 0x6C, 0x24]),
        "SysConnect Pass 2 must inspect candidate VFD slots via callee-saved `r13d` across getsockname"
    );
    // Cross-OS compile + PE32+ + llvm-objdump check of `SysOpenAt` edge-case parity program
    // (`O_TRUNC|O_APPEND` with/without `O_CREAT`, and `O_RDONLY` + write flags on directories).
    let openat_edge_prog = build_v12_sys_openat_edge_parity_program()?;
    let (openat_pe, _) =
        compile_to_elf64_bytes_for_target(&openat_edge_prog, AotTarget::X86_64Windows)
            .map_err(|e| format!("compile openat edge parity PE: {e}"))?;
    validate_pe64_image(&openat_pe, false, "sys_openat_edge_parity")?;
    if let Some(asm) = disassemble_pe64_with_llvm_objdump(&openat_pe, "openat_pe")? {
        for line in asm.lines() {
            let trimmed = line.trim();
            assert!(
                !trimmed.ends_with("\tsyscall")
                    && !trimmed.contains("\tsyscall\t")
                    && !trimmed.contains(" syscall"),
                "openat_pe emitted forbidden Linux `syscall` instruction: {line}"
            );
            assert!(
                !trimmed.contains("<unknown>"),
                "openat_pe emitted undecodable x86_64 instruction: {line}"
            );
        }
    }
    assert!(
        openat_pe.windows(3).any(|w| w == [0x83, 0xF8, 0x01]),
        "emit_stub_sys_openat step 3b must gate pre-truncation on `eax != CREATE_NEW (1)`"
    );
    assert!(
        openat_pe
            .windows(7)
            .filter(|w| *w == [0x41, 0xF7, 0xC6, 0x40, 0x06, 0x00, 0x00])
            .count()
            >= 2,
        "emit_stub_sys_openat must check `O_CREAT|O_TRUNC|O_APPEND` (0x640) on both directory-write EISDIR guards"
    );
    assert!(
        openat_pe.windows(3).any(|w| w == [0x83, 0xFB, 5])
            && openat_pe.windows(3).any(|w| w == [0x83, 0xFB, 87]),
        "emit_stub_sys_openat open_failed must check both ERROR_ACCESS_DENIED (5) and ERROR_INVALID_PARAMETER (87) for directory -EISDIR"
    );
    // Sanity-run `openat_edge_prog` on host Tier 0 to validate the test program itself:
    // on Windows all 14 bits (`0x3FFF = 16383`) must pass; on Unix, POSIX `O_RDONLY|O_APPEND` on a
    // directory (bit 8 = 256) may succeed while all other 13 checks (`0x3EFF`) must pass.
    let openat_host_dir = TempDirGuard::new("openat_edge_host")?;
    fs::create_dir_all(openat_host_dir.path().join("sub"))
        .map_err(|e| format!("create openat_host sub dir: {e}"))?;
    let openat_host_args = vec![openat_host_dir.path().to_string_lossy().as_bytes().to_vec()];
    let t0_openat_host = crate::engine::execute_tier0_with_io(
        &openat_edge_prog,
        &[],
        &crate::engine::Tier0IoEnv {
            args: &openat_host_args,
            ..crate::engine::Tier0IoEnv::default()
        },
    )
    .map_err(|e| format!("host Tier 0 openat edge parity: {e}"))?;
    let t0_openat_host_bits = t0_openat_host
        .report
        .as_ref()
        .and_then(|r| r.output.as_typed_scalar())
        .ok_or_else(|| "missing host Tier 0 openat edge scalar".to_owned())?
        .bits;
    if cfg!(windows) {
        assert_eq!(
            t0_openat_host_bits, 0x3FFF,
            "Windows Tier 0 openat edge parity must return 0x3FFF (16383), got {t0_openat_host_bits:#x}"
        );
    } else {
        assert_eq!(
            t0_openat_host_bits & 0x3EFF,
            0x3EFF,
            "Unix Tier 0 openat edge sanity checks (bits 0..7 & 9..13) must pass, got {t0_openat_host_bits:#x}"
        );
    }
    // Execute `build_v12_tcp_reuseaddr_sibling_listener_program()` on host Tier 0 AND host AOT!
    let t0_sib = crate::engine::execute_tier0_with_io(
        &sibling_prog,
        &[],
        &crate::engine::Tier0IoEnv::default(),
    )
    .map_err(|e| format!("Tier 0 sibling listener: {e}"))?;
    let t0_sib_bits = t0_sib
        .report
        .as_ref()
        .and_then(|r| r.output.as_typed_scalar())
        .ok_or_else(|| "missing Tier 0 sibling listener scalar".to_owned())?
        .bits;
    assert_eq!(
        t0_sib_bits, 100,
        "SO_REUSEADDR sibling listener Tier 0 must return 100 (non-listening=-111, sibling-listener=0, accept>=3)"
    );
    let sib_dir = TempDirGuard::new("sib_host")?;
    let sib_exe = sib_dir.path().join(format!(
        "sib_host{}",
        if AotTarget::host().is_pe() {
            ".exe"
        } else {
            ""
        }
    ));
    crate::aot::compile_rl_to_executable_for_target(&sibling_prog, &sib_exe, AotTarget::host())
        .map_err(|e| format!("compile sibling listener host exe: {e}"))?;
    let aot_sib = crate::aot::run_compiled_executable_with_io(&sib_exe, &[], &[], None)
        .map_err(|e| format!("run sibling listener host exe: {e}"))?;
    assert_eq!(aot_sib.exit_code, 0);
    let aot_sib_bytes: [u8; 8] = aot_sib
        .stdout
        .as_slice()
        .try_into()
        .map_err(|_e| "expected 8-byte sibling listener stdout".to_owned())?;
    assert_eq!(
        u64::from_le_bytes(aot_sib_bytes),
        100,
        "SO_REUSEADDR sibling listener host AOT must equal Tier 0 (100)"
    );

    // 3b. Cross-OS regression check: verify `build_v12_wsapoll_eventfd_chan_program()` produces the
    // exact expected Tier 0 scalar (`152 = nready(1) + tok(99) + val(42) + rc_recv(1) + nrd(8) + cpu_ok(1)`)
    // and verify every standalone trap program `70..=76` exits with its expected code on the host.
    let t0_wsa = crate::engine::execute_tier0_with_io(
        &wsapoll_prog,
        &[],
        &crate::engine::Tier0IoEnv::default(),
    )
    .map_err(|e| format!("Tier 0 wsapoll+chan: {e}"))?;
    let t0_wsa_bits = t0_wsa
        .report
        .as_ref()
        .and_then(|r| r.output.as_typed_scalar())
        .ok_or_else(|| "missing Tier 0 wsapoll scalar".to_owned())?
        .bits;
    assert_eq!(
        t0_wsa_bits, 152,
        "build_v12_wsapoll_eventfd_chan_program Tier 0 output must equal 152"
    );
    let host_trap_dir = TempDirGuard::new("host_traps")?;
    for (expected_code, trap_prog) in build_v12_standalone_trap_programs()? {
        let exe = host_trap_dir.path().join(format!(
            "trap_{expected_code}{}",
            if AotTarget::host().is_pe() {
                ".exe"
            } else {
                ""
            }
        ));
        crate::aot::compile_rl_to_executable_for_target(&trap_prog, &exe, AotTarget::host())
            .map_err(|e| format!("compile host trap_{expected_code}: {e}"))?;
        let raw_out = Command::new(&exe)
            .output()
            .map_err(|e| format!("spawn host trap_{expected_code}: {e}"))?;
        assert_eq!(
            raw_out.status.code(),
            Some(expected_code),
            "host trap_{expected_code} exit mismatch"
        );
        assert!(
            raw_out.stdout.is_empty(),
            "host trap_{expected_code} must emit zero stdout bytes"
        );
        assert!(
            crate::aot::run_compiled_executable_with_io(&exe, &[], &[], None).is_err(),
            "run_compiled_executable_with_io must return Err for trap exit {expected_code}"
        );
    }

    // 4. Verify `X86_64Linux` ELF64 emission remains completely unaffected.
    let (linux_elf, linux_rep) =
        compile_to_elf64_bytes_for_target(&col_prog, AotTarget::X86_64Linux)
            .map_err(|e| format!("compile col Linux ELF: {e}"))?;
    assert_eq!(linux_rep.target, AotTarget::X86_64Linux);
    assert_eq!(linux_elf.get(0..4), Some(&[0x7F, b'E', b'L', b'F'][..]));
    assert!(
        linux_elf.windows(2).any(|w| w == [0x0F, 0x05]),
        "X86_64Linux ELF64 must still emit native Linux syscall"
    );

    Ok(())
}

// =========================================================================
// AC-1 / AC-2 / AC-4: Target Aliases, MCP Schema & Compile, 4-Target Fuzzer
// =========================================================================

#[test]
fn v12_windows_cli_mcp_and_fuzz() -> Result<(), String> {
    // 1. Target parsing & metadata helpers.
    for alias in [
        "x86_64-windows",
        "win64",
        "WIN64",
        "windows-x86_64",
        "x86_64-pc-windows-msvc",
        "x86_64-pc-windows-gnu",
    ] {
        assert_eq!(
            AotTarget::parse(alias),
            Ok(AotTarget::X86_64Windows),
            "alias {alias} must parse to X86_64Windows"
        );
    }
    assert_eq!(AotTarget::X86_64Windows.as_str(), "x86_64-windows");
    assert!(AotTarget::X86_64Windows.is_pe());
    assert!(!AotTarget::X86_64Windows.is_macho());
    assert_eq!(AotTarget::X86_64Windows.executable_extension(), "exe");
    assert_eq!(AotTarget::X86_64Windows.shared_lib_prefix(), "");
    assert_eq!(AotTarget::X86_64Windows.shared_lib_extension(), "dll");
    assert_eq!(AotTarget::X86_64Linux.shared_lib_prefix(), "lib");
    assert_eq!(AotTarget::X86_64Linux.executable_extension(), "");
    assert!(!AotTarget::X86_64Linux.is_pe());

    // 2. MCP `tools/list` schema includes `"x86_64-windows"` in `rul_compile_standalone`.
    let tools_resp =
        handle_mcp_request(r#"{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{}}"#);
    assert!(
        tools_resp.contains("\"x86_64-windows\""),
        "tools/list schema must enumerate x86_64-windows: {tools_resp}"
    );

    // 3. MCP `rul_compile_standalone` for both `.exe` and `.dll` (`shared: true`).
    let dir = TempDirGuard::new("mcp")?;
    let exe_out = dir.path().join("mcp_win.exe");
    let dll_out = dir.path().join("mcp_win.dll");
    let hdr_out = dir.path().join("mcp_win.h");

    let exe_out_json = exe_out.to_string_lossy().replace('\\', "\\\\");
    let dll_out_json = dll_out.to_string_lossy().replace('\\', "\\\\");
    let hdr_out_json = hdr_out.to_string_lossy().replace('\\', "\\\\");

    let exe_req = format!(
        r#"{{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{{"name":"rul_compile_standalone","arguments":{{"rls_source":"cap 0x0\nnode $a = ConstI64 i64x1 const_i64=42\noutput $a\n","target":"x86_64-windows","output_path":"{exe_out_json}"}}}}}}"#
    );
    let exe_resp = handle_mcp_request(&exe_req);
    assert!(
        exe_resp.contains("STATUS: AOT_ELF64_COMPILED")
            && exe_resp.contains("TARGET: x86_64-windows"),
        "unexpected MCP exe compile response: {exe_resp}"
    );
    let exe_bytes = fs::read(&exe_out).map_err(|e| format!("read mcp exe: {e}"))?;
    validate_pe64_image(&exe_bytes, false, "mcp_win_exe")?;

    let dll_req = format!(
        r#"{{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{{"name":"rul_compile_standalone","arguments":{{"rls_source":"cap 0x0\nc_export 0 func=0 sym=\"mcp_inc\" params=i64 ret=i64\nproof 1 rule=func_sig target=0 lo=1 hi=i64 witness=i64\nproof 2 rule=func_region_effect func=0 slot=none pre=owned post=owned\nnode $f0 = Func i64x1 a=0 b=0\nnode $x = LocalGet i64x1 a=0 b=0\nnode $one = ConstI64 i64x1 const_i64=1\nnode $y = Add i64x1 a=$x b=$one\nnode $e0 = End i64x1 a=$y b=1\noutput $f0\n","shared":true,"target":"win64","output_path":"{dll_out_json}","header_path":"{hdr_out_json}"}}}}}}"#
    );
    let dll_resp = handle_mcp_request(&dll_req);
    assert!(
        dll_resp.contains("STATUS: AOT_ELF64_SHARED_COMPILED")
            && dll_resp.contains("TARGET: x86_64-windows"),
        "unexpected MCP dll compile response: {dll_resp}"
    );
    let dll_bytes = fs::read(&dll_out).map_err(|e| format!("read mcp dll: {e}"))?;
    validate_pe64_image(&dll_bytes, true, "mcp_win_dll")?;
    assert_eq!(list_pe64_exports(&dll_bytes)?, vec!["mcp_inc"]);
    let hdr_text = fs::read_to_string(&hdr_out).map_err(|e| format!("read mcp hdr: {e}"))?;
    assert!(hdr_text.contains("rul_abi_result_t mcp_inc(int64_t arg0);"));

    // 4. Verify 4-target differential fuzzer (`X86_64Linux`, `AArch64Linux`, `AArch64Macos`, `X86_64Windows`).
    let diff = run_differential_fuzz(DifferentialFuzzConfig {
        seed: 0x5749_4E36_3400_1208,
        columnar_cases: 16,
        structured_cases: 16,
        check_aarch64_objdump: false,
    })?;
    assert_eq!(diff.columnar_passed, 16);
    assert_eq!(diff.structured_passed, 16);

    // 5. Verify `.github/workflows/ci.yml` includes SHA-pinned `verify-windows-x64`.
    let ci_yml = fs::read_to_string(repo_root().join(".github/workflows/ci.yml"))
        .map_err(|e| format!("read ci.yml: {e}"))?;
    assert!(ci_yml.contains("verify-windows-x64:"));
    assert!(ci_yml.contains("runs-on: windows-latest"));

    Ok(())
}

// =========================================================================
// Native Windows x64 Execution Tests (`windows-latest` CI)
// =========================================================================

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end native Windows x64 PE32+ verification covering AVX2 columnar, traps 70..=76, WSAPoll+WaitOnAddress, and C LoadLibraryA DLL XMM6..XMM15 preservation"
)]
fn v12_windows_native_pe64_avx2_traps_wsapoll_and_dll_xmm_preservation() -> Result<(), String> {
    use crate::aot::{
        compile_rl_to_executable_for_target, compile_shared_lib_elf64_for_target,
        generate_c_header, run_compiled_executable, run_compiled_executable_with_io,
        write_arena_data_file,
    };
    use crate::engine::{
        execute_tier0_interpreter, execute_tier0_with_io, RuntimeValue, Tier0IoEnv,
    };

    let dir = TempDirGuard::new("native_win64")?;

    // 1. AVX2/SSE2 columnar PE32+ `.exe`: Tier 0 == Native PE32+
    let col_prog = build_v12_columnar_avx2_program()?;
    let col_data: Vec<f64> = (0..64).map(|i| (i as f64) * 0.5).collect();
    let t0_col = execute_tier0_interpreter(&col_prog, &[&col_data])
        .map_err(|e| format!("Tier 0 columnar: {e}"))?;
    let RuntimeValue::Scalar(t0_val) = t0_col.output else {
        return Err("expected scalar output".to_owned());
    };
    let col_exe = dir.path().join("col_avx2.exe");
    let col_bin = dir.path().join("col_avx2.bin");
    compile_rl_to_executable_for_target(&col_prog, &col_exe, AotTarget::X86_64Windows)
        .map_err(|e| format!("compile col_avx2.exe: {e}"))?;
    write_arena_data_file(&col_bin, &[&col_data])
        .map_err(|e| format!("write col_avx2.bin: {e}"))?;
    let aot_val = run_compiled_executable(&col_exe, &col_bin)
        .map_err(|e| format!("run col_avx2.exe: {e}"))?;
    assert!(
        (t0_val - aot_val).abs() < 1e-9,
        "columnar mismatch: Tier0={t0_val} vs PE32+={aot_val}"
    );

    // 2. All 7 fail-closed trap exit codes (`70..=76`) on native PE32+ `.exe`.
    for (expected_code, trap_prog) in build_v12_standalone_trap_programs()? {
        let exe = dir.path().join(format!("trap_{expected_code}.exe"));
        compile_rl_to_executable_for_target(&trap_prog, &exe, AotTarget::X86_64Windows)
            .map_err(|e| format!("compile trap_{expected_code}.exe: {e}"))?;
        let raw_out = Command::new(&exe)
            .output()
            .map_err(|e| format!("spawn trap_{expected_code}.exe: {e}"))?;
        assert_eq!(
            raw_out.status.code(),
            Some(expected_code),
            "trap_{expected_code}.exe exit mismatch"
        );
        assert!(
            raw_out.stdout.is_empty(),
            "trap must emit zero stdout bytes"
        );
        assert!(
            run_compiled_executable_with_io(&exe, &[], &[], None).is_err(),
            "run_compiled_executable_with_io must reject trap_{expected_code}.exe"
        );
    }

    // 3. Winsock2 + WSAPoll + loopback-UDP eventfd + WaitOnAddress MPMC channel + CreateThread.
    let wsa_prog = build_v12_wsapoll_eventfd_chan_program()?;
    let t0_wsa = execute_tier0_with_io(&wsa_prog, &[], &Tier0IoEnv::default())
        .map_err(|e| format!("Tier 0 wsapoll+chan: {e}"))?;
    let t0_wsa_bits = t0_wsa
        .report
        .as_ref()
        .and_then(|r| r.output.as_typed_scalar())
        .ok_or_else(|| "missing Tier 0 wsapoll scalar".to_owned())?
        .bits;
    let wsa_exe = dir.path().join("wsapoll_chan.exe");
    compile_rl_to_executable_for_target(&wsa_prog, &wsa_exe, AotTarget::X86_64Windows)
        .map_err(|e| format!("compile wsapoll_chan.exe: {e}"))?;
    let aot_wsa = run_compiled_executable_with_io(&wsa_exe, &[], &[], None)
        .map_err(|e| format!("run wsapoll_chan.exe: {e}"))?;
    assert_eq!(aot_wsa.exit_code, 0);
    let aot_wsa_bytes: [u8; 8] = aot_wsa
        .stdout
        .as_slice()
        .try_into()
        .map_err(|_e| "expected 8-byte wsapoll stdout".to_owned())?;
    let aot_wsa_bits = u64::from_le_bytes(aot_wsa_bytes);
    assert_eq!(
        aot_wsa_bits, t0_wsa_bits,
        "WSAPoll+WaitOnAddress mismatch: Tier0={t0_wsa_bits} vs PE32+={aot_wsa_bits}"
    );
    // Expected: nready(1) + got_tok(99) + val(42) + rc_recv(1) + nrd(8) + cpu_ok(1) = 152
    assert_eq!(aot_wsa_bits, 152);

    // 3b. Native Windows `SysOpenAt` edge-case & verbatim-`\\?\` dirfd canonicalization parity
    //     (`.`, `./target.txt`, `sub/../target.txt`, `O_TRUNC|O_APPEND`, `O_DIRECTORY|O_TRUNC`,
    //     and directory-write `-EISDIR`): Tier 0 == PE32+ == 0x3FFF (16383).
    let openat_prog = build_v12_sys_openat_edge_parity_program()?;
    let openat_t0_dir = dir.path().join("openat_t0");
    let openat_aot_dir = dir.path().join("openat_aot");
    fs::create_dir_all(openat_t0_dir.join("sub"))
        .map_err(|e| format!("create openat_t0/sub dir: {e}"))?;
    fs::create_dir_all(openat_aot_dir.join("sub"))
        .map_err(|e| format!("create openat_aot/sub dir: {e}"))?;
    let t0_openat_args = vec![openat_t0_dir.to_string_lossy().as_bytes().to_vec()];
    let t0_openat_env = Tier0IoEnv {
        args: &t0_openat_args,
        ..Tier0IoEnv::default()
    };
    let t0_openat = execute_tier0_with_io(&openat_prog, &[], &t0_openat_env)
        .map_err(|e| format!("Tier 0 openat edge parity: {e}"))?;
    let t0_openat_bits = t0_openat
        .report
        .as_ref()
        .and_then(|r| r.output.as_typed_scalar())
        .ok_or_else(|| "missing Tier 0 openat edge scalar".to_owned())?
        .bits;
    assert_eq!(
        t0_openat_bits, 0x3FFF,
        "Windows Tier 0 SysOpenAt edge parity must return 0x3FFF (16383), got {t0_openat_bits:#x}"
    );
    let openat_exe = dir.path().join("openat_edge.exe");
    compile_rl_to_executable_for_target(&openat_prog, &openat_exe, AotTarget::X86_64Windows)
        .map_err(|e| format!("compile openat_edge.exe: {e}"))?;
    let openat_aot_args = vec![openat_aot_dir.to_string_lossy().as_bytes().to_vec()];
    let aot_openat = run_compiled_executable_with_io(&openat_exe, &openat_aot_args, &[], None)
        .map_err(|e| format!("run openat_edge.exe: {e}"))?;
    assert_eq!(aot_openat.exit_code, 0);
    let aot_openat_bytes: [u8; 8] = aot_openat
        .stdout
        .as_slice()
        .try_into()
        .map_err(|_e| "expected 8-byte openat edge stdout".to_owned())?;
    let aot_openat_bits = u64::from_le_bytes(aot_openat_bytes);
    assert_eq!(
        aot_openat_bits, t0_openat_bits,
        "Windows PE32+ SysOpenAt edge parity mismatch: Tier0={t0_openat_bits} vs PE32+={aot_openat_bits}"
    );

    // 4. Native C host (`LoadLibraryA`/`GetProcAddress`) exercising Win64 ABI hidden `sret`,
    //    6-arg stack params, `ucrtbase.dll!_hypot` & `_getpid`, `CallerBuf`, trap 72 recovery,
    //    AND explicit non-volatile `XMM6..XMM15` preservation across normal & trapping calls!
    let dll_prog = build_sample_rlfx_dll_program()?;
    let dll_path = dir.path().join("rul_win64_test.dll");
    let hdr_path = dir.path().join("rul_win64_test.h");
    compile_shared_lib_elf64_for_target(&dll_prog, &dll_path, AotTarget::X86_64Windows)
        .map_err(|e| format!("compile rul_win64_test.dll: {e}"))?;
    let hdr_src = generate_c_header(&dll_prog).map_err(|e| format!("generate_c_header: {e}"))?;
    fs::write(&hdr_path, hdr_src.as_bytes()).map_err(|e| format!("write hdr: {e}"))?;

    let host_c = dir.path().join("win64_dll_host.c");
    let host_exe = dir.path().join("win64_dll_host.exe");
    fs::write(
        &host_c,
        r#"
#include <windows.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "rul_win64_test.h"

int main(int argc, char **argv) {
    if (argc != 2) return 1;
    HMODULE h = LoadLibraryA(argv[1]);
    if (!h) { fprintf(stderr, "LoadLibraryA failed: %lu\n", GetLastError()); return 2; }

    typedef rul_abi_result_t (*fn6_t)(const rul_slice_t *, rul_slice_mut_t *, int64_t, int64_t, int64_t, int64_t);
    typedef rul_abi_result_t (*fn_hyp_t)(double, double);
    typedef rul_abi_result_t (*fn_pid_t)(void);
    typedef rul_abi_result_t (*fn_div_t)(int64_t, int64_t);
    typedef rul_abi_result_t (*fn_buf_t)(const rul_slice_t *, rul_slice_mut_t *, int64_t);

    fn6_t f6 = (fn6_t)(void *)(uintptr_t)GetProcAddress(h, "z_add_six");
    fn_hyp_t f_hyp = (fn_hyp_t)(void *)(uintptr_t)GetProcAddress(h, "a_hypot_call");
    fn_pid_t f_pid = (fn_pid_t)(void *)(uintptr_t)GetProcAddress(h, "m_getpid");
    fn_div_t f_div = (fn_div_t)(void *)(uintptr_t)GetProcAddress(h, "b_trap_div72");
    fn_buf_t f_buf = (fn_buf_t)(void *)(uintptr_t)GetProcAddress(h, "c_scale_buf");
    if (!f6 || !f_hyp || !f_pid || !f_div || !f_buf) return 3;

    // Keep 10 live double values across DLL calls (compiler allocates XMM6..XMM15 on Win64!).
    volatile double seed = 1.25;
    double c0 = seed + 1.0, c1 = seed + 2.0, c2 = seed + 3.0, c3 = seed + 4.0, c4 = seed + 5.0;
    double c5 = seed + 6.0, c6 = seed + 7.0, c7 = seed + 8.0, c8 = seed + 9.0, c9 = seed + 10.0;

    uint8_t src[4] = {1, 2, 3, 4};
    uint8_t dst[4] = {0, 0, 0, 0};
    rul_slice_t s_in = { src, 4 };
    rul_slice_mut_t s_out = { dst, 4 };
    rul_abi_result_t r6 = f6(&s_in, &s_out, 10, 20, 30, 40);
    if (r6.status != 0 || r6.reserved != 0 || r6.bits != 104ULL) return 10;

    rul_abi_result_t rh = f_hyp(3.0, 4.0);
    double hval = 0.0;
    memcpy(&hval, &rh.bits, sizeof(hval));
    if (rh.status != 0 || rh.reserved != 0 || fabs(hval - 5.0) > 1e-12) return 11;

    rul_abi_result_t rp = f_pid();
    if (rp.status != 0 || rp.reserved != 0 || rp.bits != (uint64_t)GetCurrentProcessId()) return 12;

    // Trap 72 must return status=72 cleanly without crashing host or clobbering XMM6..XMM15.
    rul_abi_result_t rt = f_div(100, 0);
    if (rt.status != 72 || rt.reserved != 0 || rt.bits != 0ULL) return 13;

    // CallerBuf copy + XOR
    rul_abi_result_t rb = f_buf(&s_in, &s_out, 0xFF);
    if (rb.status != 0 || dst[0] != 0xFE || dst[3] != 0xFB) return 14;

    // Verify all 10 live doubles survived both normal and trapping DLL calls intact.
    double sum = c0 + c1 + c2 + c3 + c4 + c5 + c6 + c7 + c8 + c9;
    if (fabs(sum - (10.0 * 1.25 + 55.0)) > 1e-12) return 15;

    FreeLibrary(h);
    return 0;
}
"#,
    )
    .map_err(|e| format!("write win64_dll_host.c: {e}"))?;

    let mut cc_out_opt = None;
    for cc in ["clang", "gcc", "cc"] {
        if let Ok(out) = Command::new(cc)
            .args(["-O2", "-I"])
            .arg(dir.path())
            .arg(&host_c)
            .arg("-o")
            .arg(&host_exe)
            .output()
        {
            cc_out_opt = Some(out);
            break;
        }
    }
    let cc_out = cc_out_opt.ok_or_else(|| "no C compiler found on Windows".to_owned())?;
    assert!(
        cc_out.status.success(),
        "C host compile failed: {}",
        String::from_utf8_lossy(&cc_out.stderr)
    );
    let run_out = Command::new(&host_exe)
        .arg(&dll_path)
        .output()
        .map_err(|e| format!("run win64_dll_host.exe: {e}"))?;
    assert!(
        run_out.status.success(),
        "win64_dll_host.exe failed ({:?}): stderr={}",
        run_out.status.code(),
        String::from_utf8_lossy(&run_out.stderr)
    );

    Ok(())
}
