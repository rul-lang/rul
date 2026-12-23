//! Milestone 8a (`v1-2-macos-macho-kqueue-1`) Test Suite.
//!
//! Verifies:
//! 1. Pure-Rust FIPS 180-4 SHA-256 against NIST vectors and full `Mach-O 64` (`MH_EXECUTE` +
//!    `MH_DYLIB`) structural invariants, 16 KiB (`0x4000`) alignment, Section 5c SONAME mapping,
//!    export trie / bind opcodes, contiguous `__LINKEDIT`, and per-4096-byte page SHA-256
//!    `LC_CODE_SIGNATURE` digests across all 64 conformance programs (`Rul-50` + 14 Milestone 1–5
//!    exit programs), `RLFX` shared libraries, and `Tier0FfiBridge` workers.
//! 2. Zero raw XNU `svc #` instructions, zero Apple-reserved `x18`/`w18` writes (word scan +
//!    `llvm-objdump --arch=aarch64 -d`), Darwin errno translation, and `kqueue`/`kevent64` +
//!    self-pipe `EventfdSlot` ABI invariants.
//! 3. `AotTarget::AArch64Macos` plumbing across CLI (`rul build --target aarch64-macos [--shared]`),
//!    MCP (`rul_compile_standalone` + `tools/list` schema), 3-target fuzzer, `install.sh`, and
//!    `.github/workflows/ci.yml` (`verify-macos-arm64`).
//! 4. Native Apple Silicon macOS (`#[cfg(all(target_os = "macos", target_arch = "aarch64"))]`)
//!    `/usr/bin/codesign --verify --deep --strict`, `otool -L`, `Tier 0 == Native Mach-O` execution
//!    across columnar `NEON`, traps `70..=76`, FS/stat/clock/args/cpu_count, `kqueue` TCP + UDP +
//!    `eventfd` + `ChanBindEventfd` + `http_kv_server`, concurrent `pthread` worker FFI with
//!    `/usr/lib/libsqlite3.dylib`, and `clang` `dlopen`/`dlsym` `.dylib` trap survival.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::aot::{
    compile_ffi_bridge_worker_elf64_for_target, compile_shared_lib_elf64_bytes_for_target,
    compile_to_elf64_bytes_for_target, AotTarget,
};
use crate::aot_aarch64::{A64_MACOS_CHAN_SYNC_OFF, A64_SYS_ARG5_OFF};
use crate::aot_macos::{
    darwin_errno_to_portable, map_soname_to_darwin_dylib, sha256_digest, validate_macho64_image,
    DARWIN_ERRNO_TABLE, DARWIN_LIBSYSTEM_PATH, MACOS_VM_PAGE_SIZE, MH_DYLIB, MH_EXECUTE,
};
use crate::bytecode::{FfiImport, FfiMetadata, FfiParamKind, FfiRetKind, RulProgram};
use crate::fuzz_harness::{run_differential_fuzz, DifferentialFuzzConfig};
use crate::mcp::handle_mcp_request;
use crate::transpiler::assemble_rul;
use crate::v09_rul50_tests::build_rul50_tasks;
use crate::v10_conformance_tests::{
    link_exit_json_parser, link_exit_kv_store, link_exit_wc_grep, link_http_kv_server,
    link_sqlite_service, link_v07_exit, load_and_verify_program,
};

static V12_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(prefix: &str) -> Result<Self, String> {
        let seq = V12_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("rul_v12_{prefix}_{}_{seq}", std::process::id()));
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

fn build_sample_rlfx_dylib_program() -> Result<RulProgram, String> {
    let rul = r#"
cap FFI|NET|TASK|DIVERGE
ffi 0 lib="libc.so.6" sym="strlen" params=ptr_nul ret=i64 worker_safe=true
ffi 1 lib="libsqlite3.so.0" sym="sqlite3_libversion_number" params=none ret=i64 worker_safe=true
call_table 0 funcs=0

c_export 0 func=0 sym="rul_v12_add" params=i64,i64 ret=i64
c_export 1 func=1 sym="rul_v12_div" params=i64,i64 ret=i64
c_export 2 func=2 sym="rul_v12_sqlite_ver" params=none ret=i64
c_export 3 func=3 sym="rul_v12_trap70" params=f64 ret=f64
c_export 4 func=4 sym="rul_v12_trap71" params=buf_ro(0),i64 ret=i64
c_export 5 func=5 sym="rul_v12_trap73" params=f64 ret=i64
c_export 6 func=6 sym="rul_v12_trap74" params=buf_mut(1) ret=i64
c_export 7 func=7 sym="rul_v12_trap75" params=i64 ret=i64
c_export 8 func=8 sym="rul_v12_trap76" params=i64 ret=i64

proof 1 rule=region_decl target=0 lo=0 hi=64 witness=i64:plain
proof 2 rule=region_decl target=1 lo=0 hi=64 witness=i64:plain
proof 3 rule=func_sig target=0 lo=2 hi=i64,i64 witness=i64
proof 4 rule=func_sig target=1 lo=2 hi=i64,i64 witness=i64
proof 5 rule=func_sig target=2 lo=0 hi=0 witness=i64
proof 6 rule=func_sig target=3 lo=1 hi=f64 witness=f64
proof 7 rule=func_sig target=4 lo=1 hi=i64 witness=i64
proof 8 rule=func_sig target=5 lo=1 hi=f64 witness=i64
proof 9 rule=func_sig target=6 lo=0 hi=0 witness=i64
proof 10 rule=func_sig target=7 lo=1 hi=i64 witness=i64
proof 11 rule=func_sig target=8 lo=1 hi=i64 witness=i64
proof 12 rule=func_region_effect func=0 slot=none pre=owned post=owned
proof 13 rule=func_region_effect func=1 slot=none pre=owned post=owned
proof 14 rule=func_region_effect func=2 slot=none pre=owned post=owned
proof 15 rule=func_region_effect func=3 slot=none pre=owned post=owned
proof 16 rule=func_region_effect func=4 slot=0 pre=leased post=leased
proof 17 rule=func_region_effect func=5 slot=none pre=owned post=owned
proof 18 rule=func_region_effect func=6 slot=1 pre=owned post=owned
proof 19 rule=func_region_effect func=7 slot=none pre=owned post=owned
proof 20 rule=func_region_effect func=8 slot=none pre=owned post=owned

# func 0: rul_v12_add(a, b) -> a + b
node $f0 = Func i64x1 a=0 b=0
node $a0 = LocalGet i64x1 a=0 b=0
node $b0 = LocalGet i64x1 a=1 b=0
node $s0 = Add i64x1 a=$a0 b=$b0
node $e0 = End i64x1 a=$s0 b=1

# func 1: rul_v12_div(a, b) -> a / b (trap 72 when b == 0)
node $f1 = Func i64x1 a=1 b=0
node $a1 = LocalGet i64x1 a=0 b=0
node $b1 = LocalGet i64x1 a=1 b=0
node $q1 = Div i64x1 a=$a1 b=$b1
node $e1 = End i64x1 a=$q1 b=1

# func 2: rul_v12_sqlite_ver() -> sqlite3_libversion_number()
node $f2 = Func i64x1 a=2 b=0
node $v2 = FfiCall i64x1 a=1 b=none c=none d=none
node $e2 = End i64x1 a=$v2 b=1

# func 3: rul_v12_trap70(x) -> AssertContract (trap 70 on NaN/Inf)
node $f3 = Func f64x1 a=3 b=0
node $x3 = LocalGet f64x1 a=0 b=0
node $ok3 = AssertContract f64x1 a=$x3 b=0
node $e3 = End f64x1 a=$ok3 b=1

# func 4: rul_v12_trap71(buf_ro(0), idx) -> RegionLoad (trap 71 on OOB)
node $f4 = Func i64x1 a=4 b=0
node $i4 = LocalGet i64x1 a=0 b=0
node $v4 = RegionLoad i64x1 a=0 b=$i4
node $e4 = End i64x1 a=$v4 b=1

# func 5: rul_v12_trap73(x) -> Cast f64 -> i64 (trap 73 on NaN)
node $f5 = Func i64x1 a=5 b=0
node $x5 = LocalGet f64x1 a=0 b=0
node $c5 = Cast i64x1 a=$x5 b=0
node $e5 = End i64x1 a=$c5 b=1

# func 6: rul_v12_trap74(buf_mut(1)) -> RegionGrow on pinned caller buffer (trap 74)
node $f6 = Func i64x1 a=6 b=0
node $g6_n = ConstI64 i64x1 const_i64=32
node $g6 = RegionGrow i64x1 a=1 b=$g6_n
node $e6 = End i64x1 a=$g6 b=1

# func 7: rul_v12_trap75(n) -> recursion exceeding stack budget (trap 75)
node $f7 = Func i64x1 a=7 b=0
node $n7 = LocalGet i64x1 a=0 b=0
node $z7 = ConstI64 i64x1 const_i64=0
node $o7 = ConstI64 i64x1 const_i64=1
node $le7 = CmpLt maskx1 a=$n7 b=$o7
node $if7 = If i64x1 a=$le7 b=0
node $r7z = Return i64x1 a=$z7 b=0
node $ei7 = End i64x1 a=0 b=0
node $nm1 = Sub i64x1 a=$n7 b=$o7
node $rec7 = Call i64x1 a=7 b=$nm1 c=none
node $res7 = Add i64x1 a=$rec7 b=$o7
node $e7 = End i64x1 a=$res7 b=1

# func 8: rul_v12_trap76(idx) -> CallIndirect into 1-entry call_table 0 (trap 76 on idx != 0)
node $f8 = Func i64x1 a=8 b=0
node $idx8 = LocalGet i64x1 a=0 b=0
node $c10 = ConstI64 i64x1 const_i64=10
node $c32 = ConstI64 i64x1 const_i64=32
node $ci8 = CallIndirect i64x1 table=0 idx=$idx8 b=$c10 c=$c32
node $e8 = End i64x1 a=$ci8 b=1

output $f2
"#;
    assemble_rul(rul).map_err(|e| format!("assemble sample RLFX dylib: {e}"))
}

fn build_v12_standalone_trap_programs() -> Result<Vec<(i32, RulProgram)>, String> {
    let cases: [(i32, &str); 7] = [
        (
            70,
            r#"
cap 0x0
proof 1 rule=func_sig target=0 lo=0 hi=0 witness=f64
node $f0 = Func f64x1 a=0 b=0
node $z = ConstF64 f64x1 const=0.0
node $nan = Div f64x1 a=$z b=$z
node $ok = AssertContract f64x1 a=$nan b=0
node $ef0 = End f64x1 a=$ok b=1
output $f0
"#,
        ),
        (
            71,
            r#"
cap 0x0
proof 1 rule=region_decl target=0 lo=4 hi=4 witness=i64:plain
node $i = ConstI64 i64x1 const_i64=9
node $v = RegionLoad i64x1 a=0 b=$i
output $v
"#,
        ),
        (
            72,
            r#"
cap 0x0
node $a = ConstI64 i64x1 const_i64=10
node $z = ConstI64 i64x1 const_i64=0
node $q = Div i64x1 a=$a b=$z
output $q
"#,
        ),
        (
            73,
            r#"
cap 0x0
node $z = ConstF64 f64x1 const=0.0
node $nan = Div f64x1 a=$z b=$z
node $c = Cast i64x1 a=$nan b=0
output $c
"#,
        ),
        (
            74,
            r#"
cap 0x0
proof 1 rule=region_decl target=0 lo=0 hi=4 witness=i64:plain
node $big = ConstI64 i64x1 const_i64=8
node $rn = RegionNew i64x1 a=0 b=$big
output $big
"#,
        ),
        (
            75,
            r#"
cap DIVERGE
proof 1 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 2 rule=func_sig target=1 lo=0 hi=0 witness=i64
node $f0 = Func i64x1 a=0 b=0
node $n = LocalGet i64x1 a=0 b=0
node $z = ConstI64 i64x1 const_i64=0
node $o = ConstI64 i64x1 const_i64=1
node $le = CmpLt maskx1 a=$n b=$o
node $if0 = If i64x1 a=$le b=0
node $rz = Return i64x1 a=$z b=0
node $eif = End i64x1 a=0 b=0
node $nm = Sub i64x1 a=$n b=$o
node $rc = Call i64x1 a=0 b=$nm c=none
node $ad = Add i64x1 a=$rc b=$o
node $ef0 = End i64x1 a=$ad b=1
node $f1 = Func i64x1 a=1 b=0
node $c5k = ConstI64 i64x1 const_i64=5000
node $go = Call i64x1 a=0 b=$c5k c=none
node $ef1 = End i64x1 a=$go b=1
output $f1
"#,
        ),
        (
            76,
            r#"
cap 0x0
call_table 0 funcs=0
proof 1 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 2 rule=func_sig target=1 lo=0 hi=0 witness=i64
node $f0 = Func i64x1 a=0 b=0
node $c7 = ConstI64 i64x1 const_i64=7
node $ef0 = End i64x1 a=$c7 b=1
node $f1 = Func i64x1 a=1 b=0
node $bad = ConstI64 i64x1 const_i64=9
node $ci = CallIndirect i64x1 table=0 idx=$bad b=none c=none
node $ef1 = End i64x1 a=$ci b=1
output $f1
"#,
        ),
    ];
    let mut out = Vec::with_capacity(cases.len());
    for (code, src) in cases {
        let prog = assemble_rul(src).map_err(|e| format!("assemble trap {code}: {e}"))?;
        out.push((code, prog));
    }
    Ok(out)
}

/// Builds a portable program exercising `SysOpenAt`, `SysWrite`, `SysRead`, `SysStat`,
/// `SysClockGettime`, `SysArgc`, `SysArgv`, and `SysCpuCount` (expects `argv[1]` = writable temp path).
fn build_v12_fs_stat_clock_args_cpu_program() -> Result<RulProgram, String> {
    let rul = r#"
cap STDIO|FS_READ|FS_WRITE|CLOCK|TASK
proof 1 rule=region_decl target=0 lo=256 hi=256 witness=u8:plain
proof 2 rule=region_decl target=1 lo=16 hi=16 witness=u8:plain
proof 3 rule=region_decl target=2 lo=8 hi=8 witness=i64:plain
node $c0 = ConstI64 i64x1 const_i64=0
node $c1 = ConstI64 i64x1 const_i64=1
node $c2 = ConstI64 i64x1 const_i64=2
node $c3 = ConstI64 i64x1 const_i64=3
node $c4 = ConstI64 i64x1 const_i64=4
node $c5 = ConstI64 i64x1 const_i64=5
node $c250 = ConstI64 i64x1 const_i64=250
node $at_fdcwd = ConstI64 i64x1 const_i64=-100
node $o_wronly_creat_trunc = ConstI64 i64x1 const_i64=577
node $o_rdonly = ConstI64 i64x1 const_i64=0
node $mode600 = ConstI64 i64x1 const_i64=384

# 1. Read user arg 0 (argv[1]) path into region 0 and verify argc >= 1
node $argc = SysArgc i64x1 a=0 b=0
node $plen = SysArgv i64x1 a=$c0 b=0 c=$c0 d=$c250

# 2. Populate "hello" (5 bytes) in region 1[0..5) and write via SysOpenAt + SysWrite + SysClose
node $ch_h = ConstI64 i64x1 const_i64=104
node $ch_e = ConstI64 i64x1 const_i64=101
node $ch_l = ConstI64 i64x1 const_i64=108
node $ch_o = ConstI64 i64x1 const_i64=111
node $uh = Cast u8x1 a=$ch_h b=0
node $ue = Cast u8x1 a=$ch_e b=0
node $ul = Cast u8x1 a=$ch_l b=0
node $uo = Cast u8x1 a=$ch_o b=0
node $w0 = RegionStore u8x1 a=1 b=$c0 c=$uh
node $w1 = RegionStore u8x1 a=1 b=$c1 c=$ue
node $w2 = RegionStore u8x1 a=1 b=$c2 c=$ul
node $w3 = RegionStore u8x1 a=1 b=$c3 c=$ul
node $w4 = RegionStore u8x1 a=1 b=$c4 c=$uo
node $ca_open_w = CallArg i64x1 a=$c0 b=$plen c=$o_wronly_creat_trunc d=$mode600
node $fd_w = SysOpenAt i64x1 a=$at_fdcwd b=0
node $nw = SysWrite i64x1 a=$fd_w b=1 c=$c0 d=$c5
node $cl_w = SysClose i64x1 a=$fd_w b=0

# 3. Stat the written file -> st_size at slot 0 must equal 5
node $ca_st = CallArg i64x1 a=$c0 b=$plen c=$c0
node $st_rc = SysStat i64x1 a=$at_fdcwd b=0 c=2 d=$c0
node $st_sz = RegionLoad i64x1 a=2 b=$c0

# 4. Re-open O_RDONLY, read back 5 bytes, verify first byte == 'h' (104)
node $ca_open_r = CallArg i64x1 a=$c0 b=$plen c=$o_rdonly d=$c0
node $fd_r = SysOpenAt i64x1 a=$at_fdcwd b=0
node $nr = SysRead i64x1 a=$fd_r b=1 c=$c5 d=$c5
node $cl_r = SysClose i64x1 a=$fd_r b=0
node $b0_u8 = RegionLoad u8x1 a=1 b=$c5
node $b0 = Cast i64x1 a=$b0_u8 b=0

# 5. Monotonic clock (`t1 - t0 >= 0` using `$c0`) + `SysCpuCount >= 1` + `SysArgc >= 1`
node $t0 = SysClockGettime i64x1 a=$c1 b=0
node $cpus = SysCpuCount i64x1 a=0 b=0
node $t1 = SysClockGettime i64x1 a=$c1 b=0
node $dt = Sub i64x1 a=$t1 b=$t0
node $lt_t = CmpLt maskx1 a=$dt b=$c0
node $ok_t = MaskNot maskx1 a=$lt_t b=0
node $lt_c = CmpLt maskx1 a=$cpus b=$c1
node $ok_c = MaskNot maskx1 a=$lt_c b=0
node $lt_a = CmpLt maskx1 a=$argc b=$c1
node $ok_a = MaskNot maskx1 a=$lt_a b=0
node $m1 = MaskAnd maskx1 a=$ok_t b=$ok_c
node $m2 = MaskAnd maskx1 a=$m1 b=$ok_a
node $ok_i = Cast i64x1 a=$m2 b=0

# Deterministic checksum: nw(5) + st_rc(0) + st_sz(5) + nr(5) + b0(104) + ok_i(1) + cl_w(0) + cl_r(0) = 120
node $s1 = Add i64x1 a=$nw b=$st_rc
node $s2 = Add i64x1 a=$s1 b=$st_sz
node $s3 = Add i64x1 a=$s2 b=$nr
node $s4 = Add i64x1 a=$s3 b=$b0
node $s5 = Add i64x1 a=$s4 b=$ok_i
node $s6 = Add i64x1 a=$s5 b=$cl_w
node $out = Add i64x1 a=$s6 b=$cl_r
output $out
"#;
    assemble_rul(rul).map_err(|e| format!("assemble v12 fs_stat_clock_args_cpu: {e}"))
}

/// Builds a portable program exercising `kqueue`/`kevent64` TCP + UDP + `SysEventfd` (`EPOLLIN|EPOLLOUT`
/// with `max_events = 1`) + `ChanBindEventfd` + `TaskSpawn`/`TaskJoin` + `TCP_CLOSE` (`EPOLLHUP`) +
/// clean peer TCP `FIN` (`EPOLLIN` only) + blocking `SysRead` on a socket accepted with `flags = 0`
/// from a `SOCK_NONBLOCK` listener.
fn build_v12_kqueue_tcp_udp_eventfd_chan_program() -> Result<RulProgram, String> {
    let rul = r#"
cap NET|TASK|DIVERGE
chan 0 cap=4 kind=i64
chan 1 cap=4 kind=i64
proof 1 rule=region_decl target=0 lo=64 hi=64 witness=u8:plain
proof 2 rule=region_decl target=1 lo=32 hi=32 witness=u8:plain
proof 3 rule=region_decl target=2 lo=32 hi=32 witness=i64:plain
proof 4 rule=region_decl target=3 lo=0 hi=16 witness=u8:plain
proof 5 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 6 rule=func_sig target=1 lo=0 hi=0 witness=i64
proof 7 rule=func_sig target=2 lo=0 hi=0 witness=i64
proof 8 rule=func_region_effect func=0 slot=none pre=owned post=owned
proof 9 rule=func_region_effect func=1 slot=3 pre=owned post=owned
proof 10 rule=func_region_effect func=2 slot=0 pre=owned post=owned
proof 11 rule=func_region_effect func=2 slot=1 pre=owned post=owned
proof 12 rule=func_region_effect func=2 slot=2 pre=owned post=owned

# Worker func 0: sends 77 over channel 0 (waking bound eventfd!) and returns 1
node $fw = Func i64x1 a=0 b=0
node $w77 = ConstI64 i64x1 const_i64=77
node $ws = ChanSend i64x1 a=0 b=$w77
node $w1 = ConstI64 i64x1 const_i64=1
node $ew = End i64x1 a=$w1 b=1

# Worker func 1: receives accepted client VFD (flags=0 from SOCK_NONBLOCK listener) on chan 1,
# signals ready on chan 0, performs blocking SysRead(1 byte), closes VFD, returns nr*100 + byte (166).
node $fr = Func i64x1 a=1 b=0
node $rz = ConstI64 i64x1 const_i64=0
node $r1 = ConstI64 i64x1 const_i64=1
node $r16 = ConstI64 i64x1 const_i64=16
node $r100 = ConstI64 i64x1 const_i64=100
node $rrn = RegionNew u8x1 a=3 b=$r16
node $r_cr = ChanRecv i64x1 a=1 b=0
node $r_fd = ChanRecvVal i64x1 a=0 b=0
node $r_sig = ChanSend i64x1 a=0 b=$r1
node $r_nr = SysRead i64x1 a=$r_fd b=3 c=$rz d=$r1
node $r_bu = RegionLoad u8x1 a=3 b=$rz
node $r_bi = Cast i64x1 a=$r_bu b=0
node $r_cl = SysClose i64x1 a=$r_fd b=0
node $r_hi = Mul i64x1 a=$r_nr b=$r100
node $r_res = Add i64x1 a=$r_hi b=$r_bi
node $er = End i64x1 a=$r_res b=1

# Main func 2
node $fm = Func i64x1 a=2 b=0
node $z = ConstI64 i64x1 const_i64=0
node $c1 = ConstI64 i64x1 const_i64=1
node $c2 = ConstI64 i64x1 const_i64=2
node $c3 = ConstI64 i64x1 const_i64=3
node $c4 = ConstI64 i64x1 const_i64=4
node $c5 = ConstI64 i64x1 const_i64=5
node $c8 = ConstI64 i64x1 const_i64=8
node $c16 = ConstI64 i64x1 const_i64=16
node $c32 = ConstI64 i64x1 const_i64=32
node $t25 = ConstI64 i64x1 const_i64=25
node $t500 = ConstI64 i64x1 const_i64=500
node $nb = ConstI64 i64x1 const_i64=2048
node $sock_nb = ConstI64 i64x1 const_i64=2049

# Write 127.0.0.1:0 sockaddr_in at region 0[0..16) and region 0[32..48)
node $u0 = Cast u8x1 a=$z b=0
node $u2 = Cast u8x1 a=$c2 b=0
node $c127 = ConstI64 i64x1 const_i64=127
node $u127 = Cast u8x1 a=$c127 b=0
node $u1 = Cast u8x1 a=$c1 b=0
node $c7 = ConstI64 i64x1 const_i64=7
node $st_f0 = RegionStore u8x1 a=0 b=$z c=$u2
node $st_a0 = RegionStore u8x1 a=0 b=$c4 c=$u127
node $st_a3 = RegionStore u8x1 a=0 b=$c7 c=$u1
node $c36 = ConstI64 i64x1 const_i64=36
node $c39 = ConstI64 i64x1 const_i64=39
node $st_uf0 = RegionStore u8x1 a=0 b=$c32 c=$u2
node $st_ua0 = RegionStore u8x1 a=0 b=$c36 c=$u127
node $st_ua3 = RegionStore u8x1 a=0 b=$c39 c=$u1

node $ep = SysEpollCreate i64x1 a=$z b=0

# 1. TCP_CLOSE (events=0) -> EPOLLHUP (16)
node $t_unb = SysSocket i64x1 a=$c2 b=$c1 c=$z
node $tok1 = ConstI64 i64x1 const_i64=101
node $ca_hup = CallArg i64x1 a=$z b=$tok1
node $r_hup = SysEpollCtl i64x1 a=$ep b=$c1 c=$t_unb
node $cw_hup = CallArg i64x1 a=$c4 b=$z
node $n_hup = SysEpollWait i64x1 a=$ep b=2 c=$z
node $ev_hup = RegionLoad i64x1 a=2 b=$z
node $cd_hup = CallArg i64x1 a=$z b=$z
node $d_hup = SysEpollCtl i64x1 a=$ep b=$c2 c=$t_unb
node $cl_unb = SysClose i64x1 a=$t_unb b=0

# 2. TCP listen + connect + accept + send/recv + peer FIN (EPOLLIN == 1, NOT 17)
node $ls = SysSocket i64x1 a=$c2 b=$c1 c=$z
node $sb = SysBind i64x1 a=$ls b=0 c=$z d=$c16
node $sg = SysGetsockname i64x1 a=$ls b=0 c=$z d=$c16
node $sl = SysListen i64x1 a=$ls b=$c8
node $cli = SysSocket i64x1 a=$c2 b=$c1 c=$z
node $cn = SysConnect i64x1 a=$cli b=0 c=$z d=$c16
node $acc = SysAccept i64x1 a=$ls b=none c=none d=$z
node $tok2 = ConstI64 i64x1 const_i64=202
node $ca_acc = CallArg i64x1 a=$c1 b=$tok2
node $r_acc = SysEpollCtl i64x1 a=$ep b=$c1 c=$acc
node $c65 = ConstI64 i64x1 const_i64=65
node $u65 = Cast u8x1 a=$c65 b=0
node $st_p = RegionStore u8x1 a=1 b=$z c=$u65
node $tw = SysWrite i64x1 a=$cli b=1 c=$z d=$c1
node $cw_r = CallArg i64x1 a=$c4 b=$t500
node $n_r = SysEpollWait i64x1 a=$ep b=2 c=$z
node $tr = SysRead i64x1 a=$acc b=1 c=$c8 d=$c4
node $cl_cli = SysClose i64x1 a=$cli b=0
node $cw_fin = CallArg i64x1 a=$c4 b=$t500
node $n_fin = SysEpollWait i64x1 a=$ep b=2 c=$z
node $ev_fin = RegionLoad i64x1 a=2 b=$z
node $cd_acc = CallArg i64x1 a=$z b=$z
node $d_acc = SysEpollCtl i64x1 a=$ep b=$c2 c=$acc
node $cl_acc = SysClose i64x1 a=$acc b=0
node $cl_ls = SysClose i64x1 a=$ls b=0

# 3. UDP loopback sendto + epoll + recvfrom
node $us = SysSocket i64x1 a=$c2 b=$c2 c=$z
node $ub = SysBind i64x1 a=$us b=0 c=$c32 d=$c16
node $ug = SysGetsockname i64x1 a=$us b=0 c=$c32 d=$c16
node $uc = SysSocket i64x1 a=$c2 b=$c2 c=$z
node $tok3 = ConstI64 i64x1 const_i64=303
node $ca_u = CallArg i64x1 a=$c1 b=$tok3
node $r_u = SysEpollCtl i64x1 a=$ep b=$c1 c=$us
node $ca_us = CallArg i64x1 a=0 b=$c32 c=$c16
node $us_n = SysSendTo i64x1 a=$uc b=1 c=$z d=$c1
node $cw_u = CallArg i64x1 a=$c4 b=$t500
node $n_u = SysEpollWait i64x1 a=$ep b=2 c=$z
node $ca_ur = CallArg i64x1 a=0 b=$z c=$c16
node $ur_n = SysRecvFrom i64x1 a=$us b=1 c=$c16 d=$c4
node $cd_u = CallArg i64x1 a=$z b=$z
node $d_u = SysEpollCtl i64x1 a=$ep b=$c2 c=$us
node $cl_uc = SysClose i64x1 a=$uc b=0
node $cl_us = SysClose i64x1 a=$us b=0

# 4. Eventfd (EPOLLIN|EPOLLOUT == 5 after ChanSend from pthread worker, polled with max_events=1, then EPOLLOUT == 4 after drain!)
node $evfd = SysEventfd i64x1 a=$z b=$nb
node $cb = ChanBindEventfd i64x1 a=0 b=$evfd
node $th = TaskSpawn i64x1 a=0 b=none c=none
node $tj = TaskJoin i64x1 a=$th b=0
node $tok4 = ConstI64 i64x1 const_i64=404
node $ca_ev = CallArg i64x1 a=$c5 b=$tok4
node $r_ev = SysEpollCtl i64x1 a=$ep b=$c1 c=$evfd
node $cw_ev1 = CallArg i64x1 a=$c1 b=$t500
node $n_ev1 = SysEpollWait i64x1 a=$ep b=2 c=$z
node $ev_m1 = RegionLoad i64x1 a=2 b=$z
node $dr_ev = SysRead i64x1 a=$evfd b=1 c=$z d=$c8
node $cw_ev2 = CallArg i64x1 a=$c1 b=$t500
node $n_ev2 = SysEpollWait i64x1 a=$ep b=2 c=$z
node $ev_m2 = RegionLoad i64x1 a=2 b=$z
node $cd_ev = CallArg i64x1 a=$z b=$z
node $d_ev = SysEpollCtl i64x1 a=$ep b=$c2 c=$evfd
node $cr = ChanRecv i64x1 a=0 b=0
node $cv = ChanRecvVal i64x1 a=0 b=0
node $cl_ev = SysClose i64x1 a=$evfd b=0

# 5. SOCK_NONBLOCK listener + SysAccept(..., flags=0) must clear inherited O_NONBLOCK so worker SysRead blocks!
node $st_p2 = RegionStore u8x1 a=0 b=$c2 c=$u0
node $st_p3 = RegionStore u8x1 a=0 b=$c3 c=$u0
node $nb_ls = SysSocket i64x1 a=$c2 b=$sock_nb c=$z
node $nb_sb = SysBind i64x1 a=$nb_ls b=0 c=$z d=$c16
node $nb_sg = SysGetsockname i64x1 a=$nb_ls b=0 c=$z d=$c16
node $nb_sl = SysListen i64x1 a=$nb_ls b=$c8
node $nb_cli = SysSocket i64x1 a=$c2 b=$c1 c=$z
node $nb_cn = SysConnect i64x1 a=$nb_cli b=0 c=$z d=$c16
node $tok5 = ConstI64 i64x1 const_i64=505
node $ca_nbl = CallArg i64x1 a=$c1 b=$tok5
node $r_nbl = SysEpollCtl i64x1 a=$ep b=$c1 c=$nb_ls
node $cw_nbl = CallArg i64x1 a=$c1 b=$t500
node $n_nbl = SysEpollWait i64x1 a=$ep b=2 c=$z
node $cd_nbl = CallArg i64x1 a=$z b=$z
node $d_nbl = SysEpollCtl i64x1 a=$ep b=$c2 c=$nb_ls
node $nb_acc = SysAccept i64x1 a=$nb_ls b=none c=none d=$z
node $th2 = TaskSpawn i64x1 a=1 b=none c=none
node $s_acc = ChanSend i64x1 a=1 b=$nb_acc
node $w_rdy = ChanRecv i64x1 a=0 b=0
node $cw_wait = CallArg i64x1 a=$c1 b=$t25
node $n_wait = SysEpollWait i64x1 a=$ep b=2 c=$z
node $c66 = ConstI64 i64x1 const_i64=66
node $u66 = Cast u8x1 a=$c66 b=0
node $st_b66 = RegionStore u8x1 a=1 b=$z c=$u66
node $nb_w = SysWrite i64x1 a=$nb_cli b=1 c=$z d=$c1
node $tj2 = TaskJoin i64x1 a=$th2 b=0
node $cl_nbc = SysClose i64x1 a=$nb_cli b=0
node $cl_nbl = SysClose i64x1 a=$nb_ls b=0
node $cl_ep = SysClose i64x1 a=$ep b=0

# Deterministic checksum:
# ev_hup(16) + ev_fin(1) + tr(1) + ur_n(1) + ev_m1(5) + ev_m2(4) + cv(77) + tj(1) + tj2(166) = 272
node $k1 = Add i64x1 a=$ev_hup b=$ev_fin
node $k2 = Add i64x1 a=$k1 b=$tr
node $k3 = Add i64x1 a=$k2 b=$ur_n
node $k4 = Add i64x1 a=$k3 b=$ev_m1
node $k5 = Add i64x1 a=$k4 b=$ev_m2
node $k6 = Add i64x1 a=$k5 b=$cv
node $k7 = Add i64x1 a=$k6 b=$tj
node $out = Add i64x1 a=$k7 b=$tj2
node $efm = End i64x1 a=$out b=1
output $fm
"#;
    assemble_rul(rul).map_err(|e| format!("assemble v12 kqueue_tcp_udp_eventfd_chan: {e}"))
}

fn scan_arm64_text_no_svc_no_x18(
    macho: &[u8],
    text_off: usize,
    text_len: usize,
    tag: &str,
) -> Result<(), String> {
    let text = macho
        .get(text_off..text_off.saturating_add(text_len))
        .ok_or_else(|| format!("{tag}: __text range OOB"))?;
    if (text.len() & 3) != 0 {
        return Err(format!(
            "{tag}: __text size {} not 4-byte aligned",
            text.len()
        ));
    }
    for (i, chunk) in text.as_chunks::<4>().0.iter().enumerate() {
        let w = u32::from_le_bytes(*chunk);
        // Reject ANY `svc #imm16` instruction (`1101 0100 000x xxxx xxxx xxxx xxx0 0001`).
        if (w & 0xFFE0_001F) == 0xD400_0001 {
            return Err(format!(
                "{tag}: forbidden raw SVC instruction {w:#010x} at __text+{:#x}",
                i * 4
            ));
        }
        // Check integer ALU / MOV / ADRP / LDR destination register `Rd == 18` (`x18`/`w18`).
        let rd = w & 0x1F;
        let top6 = (w >> 26) & 0x3F;
        let is_branch_or_sys =
            matches!(top6, 0x05 | 0x25 | 0x15 | 0x35 | 0x0D | 0x2D | 0x16 | 0x36);
        let is_simd_fp = ((w >> 25) & 0x7) == 0x7 || ((w >> 26) & 0x1F) == 0x1E;
        let is_store = ((w >> 22) & 0x3FF) == 0x3E4
            || ((w >> 22) & 0x3FF) == 0x2E4
            || ((w >> 22) & 0x3FF) == 0x1E4
            || ((w >> 22) & 0x3FF) == 0x0E4
            || ((w >> 22) & 0x3FF) == 0x3E0
            || ((w >> 22) & 0x3FF) == 0x2E0
            || ((w >> 22) & 0x3FF) == 0x2A0
            || ((w >> 22) & 0x3FF) == 0x2A4
            || ((w >> 22) & 0x3FF) == 0x2A8;
        if !is_branch_or_sys && !is_simd_fp && !is_store && rd == 18 {
            return Err(format!(
                "{tag}: instruction {w:#010x} at __text+{:#x} targets Apple-reserved x18/w18",
                i * 4
            ));
        }
    }
    Ok(())
}

fn check_llvm_objdump_macho_if_available(macho: &[u8], tag: &str) -> Result<(), String> {
    let Ok(ver) = Command::new("llvm-objdump").arg("--version").output() else {
        return Ok(());
    };
    if !ver.status.success() {
        return Ok(());
    }
    let dir = TempDirGuard::new("objdump")?;
    let bin_path = dir.path().join(format!("{tag}.macho"));
    fs::write(&bin_path, macho).map_err(|e| format!("{tag}: write temp macho: {e}"))?;
    let out = Command::new("llvm-objdump")
        .args(["--arch=aarch64", "-d"])
        .arg(&bin_path)
        .output()
        .map_err(|e| format!("{tag}: run llvm-objdump: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "{tag}: llvm-objdump failed: {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    let disasm = String::from_utf8_lossy(&out.stdout);
    if disasm.trim().is_empty() {
        return Err(format!("{tag}: llvm-objdump produced empty disassembly"));
    }
    if disasm.contains("<unknown>") || disasm.contains("\tudf\t") || disasm.contains(" udf ") {
        return Err(format!(
            "{tag}: llvm-objdump found <unknown>/udf instruction"
        ));
    }
    if disasm.contains("\tsvc\t") || disasm.contains(" svc ") {
        return Err(format!(
            "{tag}: llvm-objdump found forbidden svc instruction"
        ));
    }
    for line in disasm.lines() {
        if line.contains("\tx18,")
            || line.contains(" x18,")
            || line.contains("\tw18,")
            || line.contains(" w18,")
        {
            return Err(format!(
                "{tag}: llvm-objdump found write to Apple-reserved x18/w18: {line}"
            ));
        }
    }
    Ok(())
}

// =========================================================================
// AC-1: Pure-Rust SHA-256, Mach-O 64 Structural/Codesig & 64-Program Cross-Compile
// =========================================================================

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "AC-1 validates FIPS 180-4 SHA-256, Mach-O 64 MH_EXECUTE & MH_DYLIB structures, SONAME mapping, and all 64 conformance programs"
)]
fn v12_macos_macho_structural_codesig_and_64_prog_cross_compile() -> Result<(), String> {
    // 1. Verify pure-Rust FIPS 180-4 SHA-256 against NIST test vectors.
    assert_eq!(
        sha256_digest(b""),
        [
            0xe3, 0xb0, 0xc4, 0x42, 0x98, 0xfc, 0x1c, 0x14, 0x9a, 0xfb, 0xf4, 0xc8, 0x99, 0x6f,
            0xb9, 0x24, 0x27, 0xae, 0x41, 0xe4, 0x64, 0x9b, 0x93, 0x4c, 0xa4, 0x95, 0x99, 0x1b,
            0x78, 0x52, 0xb8, 0x55,
        ]
    );
    assert_eq!(
        sha256_digest(b"abc"),
        [
            0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea, 0x41, 0x41, 0x40, 0xde, 0x5d, 0xae,
            0x22, 0x23, 0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c, 0xb4, 0x10, 0xff, 0x61,
            0xf2, 0x00, 0x15, 0xad,
        ]
    );
    let page_zeros = vec![0u8; 4096];
    assert_eq!(
        sha256_digest(&page_zeros),
        [
            0xad, 0x7f, 0xac, 0xb2, 0x58, 0x6f, 0xc6, 0xe9, 0x66, 0xc0, 0x04, 0xd7, 0xd1, 0xd1,
            0x6b, 0x02, 0x4f, 0x58, 0x05, 0xff, 0x7c, 0xb4, 0x7c, 0x7a, 0x85, 0xda, 0xbd, 0x8b,
            0x48, 0x89, 0x2c, 0xa7,
        ]
    );

    // 2. Verify Section 5c RLFX MH_DYLIB compilation, determinism, export trie, SONAME mapping & codesig.
    let dylib_prog = build_sample_rlfx_dylib_program()?;
    let (dylib_a, rep_a) =
        compile_shared_lib_elf64_bytes_for_target(&dylib_prog, AotTarget::AArch64Macos)
            .map_err(|e| format!("compile sample MH_DYLIB: {e}"))?;
    let (dylib_b, _) =
        compile_shared_lib_elf64_bytes_for_target(&dylib_prog, AotTarget::AArch64Macos)
            .map_err(|e| format!("compile sample MH_DYLIB (2nd pass): {e}"))?;
    assert_eq!(
        dylib_a, dylib_b,
        "Mach-O 64 MH_DYLIB emission must be deterministic"
    );
    assert_eq!(rep_a.target, AotTarget::AArch64Macos);
    assert_eq!(rep_a.elf_bytes, dylib_a.len());
    let dylib_info = validate_macho64_image(&dylib_a, true, "sample_dylib")?;
    assert_eq!(dylib_info.filetype, MH_DYLIB);
    assert_eq!(
        dylib_info.dylib_id.as_deref(),
        Some("@rpath/librul_out.dylib")
    );
    assert_eq!(dylib_info.text_seg_size % MACOS_VM_PAGE_SIZE, 0);
    assert_eq!(dylib_info.data_seg_size % MACOS_VM_PAGE_SIZE, 0);
    assert_eq!(
        dylib_info.loaded_dylibs,
        vec![DARWIN_LIBSYSTEM_PATH, "/usr/lib/libsqlite3.dylib"]
    );
    let exp_names: Vec<&str> = dylib_info
        .exported_symbols
        .iter()
        .map(|(s, _)| s.as_str())
        .collect();
    for expected_sym in [
        "_rul_v12_add",
        "_rul_v12_div",
        "_rul_v12_sqlite_ver",
        "_rul_v12_trap70",
        "_rul_v12_trap71",
        "_rul_v12_trap73",
        "_rul_v12_trap74",
        "_rul_v12_trap75",
        "_rul_v12_trap76",
    ] {
        assert!(
            exp_names.contains(&expected_sym),
            "missing expected MH_DYLIB export `{expected_sym}` (got {exp_names:?})"
        );
    }
    assert!(dylib_info.got_slot_count >= 1);
    assert!(dylib_info.code_slots_verified >= 8);

    // 2b. Verify all 7 standalone trap programs (70..=76), FS/stat/clock/args/cpu, and kqueue/eventfd/chan
    //     cross-compile to valid ad-hoc-signed Mach-O 64 images AND execute cleanly in Tier 0 on every OS.
    for (trap_code, trap_prog) in build_v12_standalone_trap_programs()? {
        let (macho, _) = compile_to_elf64_bytes_for_target(&trap_prog, AotTarget::AArch64Macos)
            .map_err(|e| format!("compile standalone trap {trap_code}: {e}"))?;
        let info = validate_macho64_image(&macho, false, &format!("trap_{trap_code}"))?;
        scan_arm64_text_no_svc_no_x18(
            &macho,
            info.text_fileoff,
            info.text_size,
            &format!("trap_{trap_code}"),
        )?;
    }
    let fs_prog = build_v12_fs_stat_clock_args_cpu_program()?;
    let (fs_macho, _) = compile_to_elf64_bytes_for_target(&fs_prog, AotTarget::AArch64Macos)
        .map_err(|e| format!("compile fs_stat_clock_args_cpu: {e}"))?;
    let fs_info = validate_macho64_image(&fs_macho, false, "fs_stat_clock_args_cpu")?;
    scan_arm64_text_no_svc_no_x18(
        &fs_macho,
        fs_info.text_fileoff,
        fs_info.text_size,
        "fs_stat_clock_args_cpu",
    )?;
    let fs_dir = TempDirGuard::new("fs_t0")?;
    let fs_file = fs_dir.path().join("probe.txt");
    let fs_args = vec![fs_file.to_string_lossy().as_bytes().to_vec()];
    let fs_env = crate::engine::Tier0IoEnv {
        args: &fs_args,
        stdin: &[],
        ..crate::engine::Tier0IoEnv::default()
    };
    let fs_t0 = crate::engine::execute_tier0_with_io(&fs_prog, &[], &fs_env)
        .map_err(|e| format!("Tier 0 fs_stat_clock_args_cpu: {e}"))?;
    let fs_val = fs_t0
        .report
        .as_ref()
        .and_then(|r| r.output.as_typed_scalar())
        .and_then(crate::engine::TypedScalar::as_i64);
    assert_eq!(
        fs_val,
        Some(120),
        "fs_stat_clock_args_cpu Tier 0 checksum mismatch"
    );

    let kq_prog = build_v12_kqueue_tcp_udp_eventfd_chan_program()?;
    let (kq_macho, _) = compile_to_elf64_bytes_for_target(&kq_prog, AotTarget::AArch64Macos)
        .map_err(|e| format!("compile kqueue_tcp_udp_eventfd_chan: {e}"))?;
    let kq_info = validate_macho64_image(&kq_macho, false, "kqueue_tcp_udp_eventfd_chan")?;
    scan_arm64_text_no_svc_no_x18(
        &kq_macho,
        kq_info.text_fileoff,
        kq_info.text_size,
        "kqueue_tcp_udp_eventfd_chan",
    )?;
    check_llvm_objdump_macho_if_available(&kq_macho, "kqueue_tcp_udp_eventfd_chan")?;
    let kq_t0 = crate::engine::execute_tier0_interpreter(&kq_prog, &[])
        .map_err(|e| format!("Tier 0 kqueue_tcp_udp_eventfd_chan: {e}"))?;
    let kq_val = kq_t0
        .output
        .as_typed_scalar()
        .and_then(crate::engine::TypedScalar::as_i64);
    assert_eq!(
        kq_val,
        Some(272),
        "kqueue_tcp_udp_eventfd_chan Tier 0 checksum mismatch"
    );

    // 3. Verify `@rpath/` SONAME triggers `LC_RPATH` emission (e.g., `libcrypto.so.3`).
    let crypto_prog = assemble_rul(
        r#"
cap FFI
ffi 0 lib="libcrypto.so.3" sym="SHA256" params=ptr_ro,i64,ptr_mut ret=void
proof 1 rule=region_decl target=0 lo=4 hi=64 witness=u8:plain
proof 2 rule=region_decl target=1 lo=32 hi=64 witness=u8:output
node $z = ConstI64 i64x1 const_i64=0
node $n4 = ConstI64 i64x1 const_i64=4
node $n32 = ConstI64 i64x1 const_i64=32
node $l0 = RegionLease u8x1 a=0 b=0
node $b0 = FfiBuf i64x1 a=0 b=ptr_ro c=$z d=$n4
node $b1 = FfiBuf i64x1 a=1 b=ptr_mut c=$z d=$n32
node $call = FfiCall i64x1 a=0 b=$b0 c=$n4 d=$b1
node $u0 = RegionEndLease u8x1 a=0 b=0
output $call
"#,
    )
    .map_err(|e| format!("assemble crypto_prog: {e}"))?;
    let (crypto_macho, _) =
        compile_to_elf64_bytes_for_target(&crypto_prog, AotTarget::AArch64Macos)
            .map_err(|e| format!("compile crypto_prog: {e}"))?;
    let crypto_info = validate_macho64_image(&crypto_macho, false, "crypto_rpath")?;
    assert!(crypto_info
        .loaded_dylibs
        .iter()
        .any(|d| d == "@rpath/libcrypto.3.dylib"));
    assert!(crypto_info.rpaths.iter().any(|r| r == "@loader_path"));
    assert!(crypto_info
        .rpaths
        .iter()
        .any(|r| r == "/opt/homebrew/opt/openssl@3/lib"));

    // 4. Verify `Tier0FfiBridge` worker emits valid signed Mach-O 64 `MH_EXECUTE`.
    let bridge_ffi = FfiMetadata {
        libs: vec!["libc.so.6".to_owned(), "libsqlite3.so.0".to_owned()],
        imports: vec![
            FfiImport {
                lib_idx: 0,
                arity: 1,
                params: [
                    FfiParamKind::PtrNul,
                    FfiParamKind::I64,
                    FfiParamKind::I64,
                    FfiParamKind::I64,
                    FfiParamKind::I64,
                    FfiParamKind::I64,
                ],
                ret: FfiRetKind::I64,
                import_flags: 1,
                sym: "strlen".to_owned(),
            },
            FfiImport {
                lib_idx: 1,
                arity: 0,
                params: [FfiParamKind::I64; 6],
                ret: FfiRetKind::I64,
                import_flags: 1,
                sym: "sqlite3_libversion_number".to_owned(),
            },
        ],
    };
    let worker_macho =
        compile_ffi_bridge_worker_elf64_for_target(&bridge_ffi, AotTarget::AArch64Macos)
            .map_err(|e| format!("compile macOS Tier0FfiBridge worker: {e}"))?;
    let worker_info = validate_macho64_image(&worker_macho, false, "tier0_ffi_worker")?;
    assert_eq!(worker_info.filetype, MH_EXECUTE);
    assert!(worker_info.entryoff.is_some());
    assert!(worker_info
        .loaded_dylibs
        .iter()
        .any(|d| d == "/usr/lib/libsqlite3.dylib"));

    // 5. Compile & structurally verify ALL 64 conformance programs (50 Rul-50 + 14 Milestone 1-5 exit programs)!
    let mut verified_count = 0usize;
    let tasks = build_rul50_tasks();
    assert_eq!(tasks.len(), 50);
    for task in &tasks {
        let ref_path = repo_root().join(format!("bench/rul50/ref/{}.rul", task.id));
        let rul_src = fs::read_to_string(&ref_path)
            .map_err(|e| format!("read {}: {e}", ref_path.display()))?;
        let prog = assemble_rul(&rul_src).map_err(|e| format!("assemble {}: {e}", task.id))?;
        let (macho, rep) = compile_to_elf64_bytes_for_target(&prog, AotTarget::AArch64Macos)
            .map_err(|e| format!("compile {} for AArch64Macos: {e}", task.id))?;
        assert_eq!(rep.target, AotTarget::AArch64Macos);
        let info = validate_macho64_image(&macho, false, task.id)?;
        assert_eq!(info.filetype, MH_EXECUTE);
        assert!(info.exported_symbols.iter().any(|(s, _)| s == "_main"));
        verified_count += 1;
    }

    let exit_programs: Vec<(&str, RulProgram)> = vec![
        (
            "v05_brainfuck",
            load_and_verify_program("perf/v0_5_exit/brainfuck.rul")?,
        ),
        (
            "v05_fib",
            load_and_verify_program("perf/v0_5_exit/fib.rul")?,
        ),
        (
            "v05_quicksort",
            load_and_verify_program("perf/v0_5_exit/quicksort.rul")?,
        ),
        (
            "v05_sieve",
            load_and_verify_program("perf/v0_5_exit/sieve.rul")?,
        ),
        (
            "v05_sha256",
            load_and_verify_program("perf/v0_5_exit/sha256.rul")?,
        ),
        ("v06_json_parser", link_exit_json_parser()?),
        ("v06_kv_store", link_exit_kv_store()?),
        ("v06_wc_grep", link_exit_wc_grep()?),
        (
            "v07_cat",
            link_v07_exit(&["stdlib/io.rul", "perf/v0_7_exit/cat.rul"], "cat::main")?,
        ),
        (
            "v07_wc",
            link_v07_exit(&["stdlib/io.rul", "perf/v0_7_exit/wc.rul"], "wc::main")?,
        ),
        (
            "v07_grep",
            link_v07_exit(&["stdlib/io.rul", "perf/v0_7_exit/grep.rul"], "grep::main")?,
        ),
        (
            "v07_csv_agg",
            link_v07_exit(
                &[
                    "stdlib/io.rul",
                    "perf/v0_7_exit/csv_kernel.rul",
                    "perf/v0_7_exit/csv_agg.rul",
                ],
                "csv_agg::main",
            )?,
        ),
        ("v08_http_kv_server", link_http_kv_server()?),
        ("v09_sqlite_service", link_sqlite_service()?),
    ];
    assert_eq!(exit_programs.len(), 14);
    for (name, prog) in &exit_programs {
        let (macho_1, rep) = compile_to_elf64_bytes_for_target(prog, AotTarget::AArch64Macos)
            .map_err(|e| format!("compile {name} for AArch64Macos: {e}"))?;
        let (macho_2, _) = compile_to_elf64_bytes_for_target(prog, AotTarget::AArch64Macos)
            .map_err(|e| format!("compile {name} (2nd pass): {e}"))?;
        assert_eq!(
            macho_1, macho_2,
            "{name} Mach-O 64 emission must be deterministic"
        );
        assert_eq!(rep.target, AotTarget::AArch64Macos);
        let info = validate_macho64_image(&macho_1, false, name)?;
        assert_eq!(info.filetype, MH_EXECUTE);
        assert!(info.code_slots_verified >= 8);
        verified_count += 1;
    }
    assert_eq!(
        verified_count, 64,
        "expected all 64 conformance programs verified"
    );
    Ok(())
}

// =========================================================================
// AC-2: Zero `svc`, Zero `x18` Writes, Darwin Errno & kqueue ABI Checks
// =========================================================================

#[test]
fn v12_macos_arm64_no_svc_no_x18_and_kqueue_abi() -> Result<(), String> {
    // 1. Verify Darwin-to-portable errno translation table invariants.
    let expected_errnos: [(i32, i32); 17] = [
        (4, 4),    // EINTR
        (11, 35),  // EDEADLK
        (22, 22),  // EINVAL
        (35, 11),  // EAGAIN
        (36, 115), // EINPROGRESS
        (38, 88),  // ENOTSOCK
        (45, 95),  // ENOTSUP -> EOPNOTSUPP
        (47, 97),  // EAFNOSUPPORT
        (48, 98),  // EADDRINUSE
        (49, 99),  // EADDRNOTAVAIL
        (54, 104), // ECONNRESET
        (56, 106), // EISCONN
        (57, 107), // ENOTCONN
        (60, 110), // ETIMEDOUT
        (61, 111), // ECONNREFUSED
        (63, 36),  // ENAMETOOLONG
        (66, 39),  // ENOTEMPTY
    ];
    for (darwin_e, portable_e) in expected_errnos {
        assert_eq!(darwin_errno_to_portable(darwin_e), portable_e);
        assert_eq!(
            DARWIN_ERRNO_TABLE.get(darwin_e as usize).copied(),
            Some(portable_e as u8)
        );
    }
    assert_eq!(darwin_errno_to_portable(102), 95); // EOPNOTSUPP

    // 2. Verify Section 5c bare-SONAME -> Darwin LC_LOAD_DYLIB mapping.
    assert_eq!(
        map_soname_to_darwin_dylib("libc.so.6"),
        DARWIN_LIBSYSTEM_PATH
    );
    assert_eq!(
        map_soname_to_darwin_dylib("libm.so.6"),
        DARWIN_LIBSYSTEM_PATH
    );
    assert_eq!(
        map_soname_to_darwin_dylib("libpthread.so.0"),
        DARWIN_LIBSYSTEM_PATH
    );
    assert_eq!(
        map_soname_to_darwin_dylib("libsqlite3.so.0"),
        "/usr/lib/libsqlite3.dylib"
    );
    assert_eq!(
        map_soname_to_darwin_dylib("libz.so.1"),
        "/usr/lib/libz.1.dylib"
    );
    assert_eq!(
        map_soname_to_darwin_dylib("libcrypto.so.3"),
        "@rpath/libcrypto.3.dylib"
    );
    assert_eq!(
        map_soname_to_darwin_dylib("libssl.so.3"),
        "@rpath/libssl.3.dylib"
    );
    assert_eq!(
        map_soname_to_darwin_dylib("libcustom.so.2"),
        "@rpath/libcustom.dylib"
    );
    assert_eq!(
        map_soname_to_darwin_dylib("libfoo.dylib"),
        "@rpath/libfoo.dylib"
    );

    // 3. Scan emitted Mach-O 64 images across ALL subsystems (columnar NEON + Ln/Exp,
    //    http_kv_server with kqueue/eventfd/channels/pthread, sqlite_service with FFI, and
    //    RLFX MH_DYLIB) for ZERO `svc #` instructions and ZERO `x18`/`w18` writes!
    let col_neon_prog = assemble_rul(
        r#"
cap 0x0
arena 0 len=16 lane=f64x8
node $x = ArenaInput f64x8 fg=1 pol=simd a=0 b=0
node $l = Ln f64x8 fg=1 pol=simd a=$x b=0
node $e = Exp f64x8 fg=1 pol=simd a=$l b=0
node $s = ReduceSum f64x1 fg=1 pol=simd a=$e b=0
output $s
"#,
    )
    .map_err(|e| format!("assemble col_neon: {e}"))?;
    let http_prog = link_http_kv_server()?;
    let sql_prog = link_sqlite_service()?;
    let dylib_prog = build_sample_rlfx_dylib_program()?;

    let (col_macho, _) = compile_to_elf64_bytes_for_target(&col_neon_prog, AotTarget::AArch64Macos)
        .map_err(|e| format!("compile col_neon: {e}"))?;
    let (http_macho, _) = compile_to_elf64_bytes_for_target(&http_prog, AotTarget::AArch64Macos)
        .map_err(|e| format!("compile http_kv_server: {e}"))?;
    let (sql_macho, _) = compile_to_elf64_bytes_for_target(&sql_prog, AotTarget::AArch64Macos)
        .map_err(|e| format!("compile sqlite_service: {e}"))?;
    let (dylib_macho, _) =
        compile_shared_lib_elf64_bytes_for_target(&dylib_prog, AotTarget::AArch64Macos)
            .map_err(|e| format!("compile sample dylib: {e}"))?;

    for (tag, bytes, is_dylib) in [
        ("col_neon", &col_macho, false),
        ("http_kv_server", &http_macho, false),
        ("sqlite_service", &sql_macho, false),
        ("sample_dylib", &dylib_macho, true),
    ] {
        let info = validate_macho64_image(bytes, is_dylib, tag)?;
        scan_arm64_text_no_svc_no_x18(bytes, info.text_fileoff, info.text_size, tag)?;
        check_llvm_objdump_macho_if_available(bytes, tag)?;
    }

    // Verify `http_kv_server` binds kqueue, kevent64, pipe, pthread_create, pthread_mutex_*, pthread_cond_*.
    let http_info = validate_macho64_image(&http_macho, false, "http_kqueue_syms")?;
    let syms: Vec<&str> = http_info
        .bound_symbols
        .iter()
        .map(|(_, s)| s.as_str())
        .collect();
    for required in [
        "__exit",
        "___error",
        "_mmap",
        "_kqueue",
        "_kevent64",
        "_pipe",
        "_fcntl",
        "_socket",
        "_setsockopt",
        "_bind",
        "_listen",
        "_accept",
        "_pthread_create",
        "_pthread_join",
        "_pthread_mutex_init",
        "_pthread_mutex_lock",
        "_pthread_mutex_unlock",
        "_pthread_cond_init",
        "_pthread_cond_wait",
        "_pthread_cond_broadcast",
    ] {
        assert!(
            syms.contains(&required),
            "http_kv_server Mach-O 64 missing expected Darwin libSystem import `{required}` (got {syms:?})"
        );
    }

    // 4. Regression check: macOS `SysWrite` must NEVER read uninitialized `X24`.
    //    - Without `CAP_NET`: omit the TCP `-ENOTCONN -> -EPIPE` branch (`cbz x24` absent).
    //    - With `CAP_NET`: zero-initialize `X24` (`movz x24, #0` == 0xD280_0018) strictly before
    //      `cbz x24` (`(w & 0xFF00_001F) == 0xB400_0018`) on entry to `emit_a64_sys_write_body`.
    let sys_write_stdio_prog = assemble_rul(
        r#"
cap STDIO
proof 1 rule=region_decl target=0 lo=8 hi=64 witness=u8:plain
node $fd = ConstI64 i64x1 const_i64=1
node $off = ConstI64 i64x1 const_i64=0
node $len = ConstI64 i64x1 const_i64=4
node $n = SysWrite i64x1 a=$fd b=0 c=$off d=$len
output $n
"#,
    )
    .map_err(|e| format!("assemble sys_write_stdio: {e}"))?;
    let (sw_stdio_macho, _) =
        compile_to_elf64_bytes_for_target(&sys_write_stdio_prog, AotTarget::AArch64Macos)
            .map_err(|e| format!("compile sys_write_stdio: {e}"))?;
    let sw_stdio_info = validate_macho64_image(&sw_stdio_macho, false, "sys_write_stdio")?;
    scan_arm64_text_no_svc_no_x18(
        &sw_stdio_macho,
        sw_stdio_info.text_fileoff,
        sw_stdio_info.text_size,
        "sys_write_stdio",
    )?;
    check_llvm_objdump_macho_if_available(&sw_stdio_macho, "sys_write_stdio")?;
    let sw_stdio_text = sw_stdio_macho
        .get(
            sw_stdio_info.text_fileoff
                ..sw_stdio_info
                    .text_fileoff
                    .saturating_add(sw_stdio_info.text_size),
        )
        .ok_or_else(|| "sys_write_stdio __text OOB".to_owned())?;
    let stdio_has_cbz_x24 = sw_stdio_text
        .as_chunks::<4>()
        .0
        .iter()
        .any(|c| (u32::from_le_bytes(*c) & 0xFF00_001F) == 0xB400_0018);
    assert!(
        !stdio_has_cbz_x24,
        "CAP_STDIO-only macOS SysWrite must omit dead `cbz x24` TCP error translation"
    );

    let sys_write_net_prog = assemble_rul(
        r#"
cap STDIO|NET
proof 1 rule=region_decl target=0 lo=8 hi=64 witness=u8:plain
node $fd = ConstI64 i64x1 const_i64=1
node $off = ConstI64 i64x1 const_i64=0
node $len = ConstI64 i64x1 const_i64=4
node $n = SysWrite i64x1 a=$fd b=0 c=$off d=$len
output $n
"#,
    )
    .map_err(|e| format!("assemble sys_write_net: {e}"))?;
    let (sw_net_macho, _) =
        compile_to_elf64_bytes_for_target(&sys_write_net_prog, AotTarget::AArch64Macos)
            .map_err(|e| format!("compile sys_write_net: {e}"))?;
    let sw_net_info = validate_macho64_image(&sw_net_macho, false, "sys_write_net")?;
    scan_arm64_text_no_svc_no_x18(
        &sw_net_macho,
        sw_net_info.text_fileoff,
        sw_net_info.text_size,
        "sys_write_net",
    )?;
    check_llvm_objdump_macho_if_available(&sw_net_macho, "sys_write_net")?;
    let sw_net_text = sw_net_macho
        .get(
            sw_net_info.text_fileoff
                ..sw_net_info
                    .text_fileoff
                    .saturating_add(sw_net_info.text_size),
        )
        .ok_or_else(|| "sys_write_net __text OOB".to_owned())?;
    let words: Vec<u32> = sw_net_text
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    let first_movz_x24_0 = words.iter().position(|&w| w == 0xD280_0018);
    let first_cbz_x24 = words.iter().position(|&w| (w & 0xFF00_001F) == 0xB400_0018);
    match (first_movz_x24_0, first_cbz_x24) {
        (Some(init_idx), Some(cbz_idx)) if init_idx < cbz_idx => {}
        other => {
            return Err(format!(
                "CAP_NET macOS SysWrite must zero-initialize X24 (`movz x24, #0`) strictly before `cbz x24` (got {other:?})"
            ));
        }
    }

    Ok(())
}

// =========================================================================
// AC-2 & AC-3: Target Parsing, CLI, MCP, CI, install.sh & 3-Target Fuzzer
// =========================================================================

#[test]
fn v12_macos_cli_mcp_and_fuzz() -> Result<(), String> {
    // 1. AotTarget parsing & helper methods
    for alias in [
        "aarch64-macos",
        "AARCH64-MACOS",
        "arm64-macos",
        "aarch64-apple-darwin",
        "macos-arm64",
    ] {
        assert_eq!(AotTarget::parse(alias), Ok(AotTarget::AArch64Macos));
    }
    assert_eq!(AotTarget::parse("x86_64-linux"), Ok(AotTarget::X86_64Linux));
    assert_eq!(
        AotTarget::parse("aarch64-linux"),
        Ok(AotTarget::AArch64Linux)
    );
    assert_eq!(AotTarget::parse("aarch64"), Ok(AotTarget::AArch64Linux));
    assert_eq!(AotTarget::AArch64Macos.as_str(), "aarch64-macos");
    assert_eq!(AotTarget::AArch64Macos.shared_lib_extension(), "dylib");
    assert_eq!(AotTarget::AArch64Linux.shared_lib_extension(), "so");
    assert_eq!(AotTarget::X86_64Linux.shared_lib_extension(), "so");
    assert!(AotTarget::AArch64Macos.is_macho());
    assert!(!AotTarget::AArch64Linux.is_macho());
    assert!(!AotTarget::X86_64Linux.is_macho());

    // 2. MCP `tools/list` schema & `rul_compile_standalone` with `target: "aarch64-macos"`
    let tools_resp =
        handle_mcp_request(r#"{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{}}"#);
    assert!(
        tools_resp
            .contains(r#""enum":["host","x86_64","aarch64","aarch64-macos","x86_64-windows"]"#),
        "tools/list schema missing aarch64-macos/x86_64-windows target enum"
    );

    let dir = TempDirGuard::new("mcp")?;
    let mcp_exe = dir.path().join("mcp_out.macho");
    let mcp_dylib = dir.path().join("libmcp_out.dylib");
    let mcp_hdr = dir.path().join("mcp_out.h");

    let mcp_exe_json = mcp_exe.to_string_lossy().replace('\\', "\\\\");
    let mcp_dylib_json = mcp_dylib.to_string_lossy().replace('\\', "\\\\");
    let mcp_hdr_json = mcp_hdr.to_string_lossy().replace('\\', "\\\\");

    let exe_req = format!(
        r#"{{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{{"name":"rul_compile_standalone","arguments":{{"rul_source":"cap 0x0\nnode $a = ConstI64 i64x1 const_i64=40\nnode $b = ConstI64 i64x1 const_i64=2\nnode $s = Add i64x1 a=$a b=$b\noutput $s\n","output_path":"{mcp_exe_json}","target":"aarch64-macos"}}}}}}"#,
    );
    let exe_resp = handle_mcp_request(&exe_req);
    assert!(exe_resp.contains("STATUS: AOT_ELF64_COMPILED"));
    assert!(exe_resp.contains("TARGET: aarch64-macos"));
    let exe_bytes = fs::read(&mcp_exe).map_err(|e| format!("read mcp_out.macho: {e}"))?;
    let _ = validate_macho64_image(&exe_bytes, false, "mcp_exe")?;

    let dylib_req = format!(
        r#"{{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{{"name":"rul_compile_standalone","arguments":{{"rul_source":"cap 0x0\nc_export 0 func=0 sym=\"rul_mcp_add\" params=i64,i64 ret=i64\nproof 1 rule=func_sig target=0 lo=2 hi=i64,i64 witness=i64\nproof 2 rule=func_region_effect func=0 slot=none pre=owned post=owned\nnode $f = Func i64x1 a=0 b=0\nnode $x = LocalGet i64x1 a=0 b=0\nnode $y = LocalGet i64x1 a=1 b=0\nnode $s = Add i64x1 a=$x b=$y\nnode $e = End i64x1 a=$s b=1\noutput $f\n","output_path":"{mcp_dylib_json}","shared":true,"header_path":"{mcp_hdr_json}","target":"aarch64-macos"}}}}}}"#,
    );
    let dylib_resp = handle_mcp_request(&dylib_req);
    assert!(dylib_resp.contains("STATUS: AOT_ELF64_SHARED_COMPILED"));
    assert!(dylib_resp.contains("TARGET: aarch64-macos"));
    let dylib_bytes = fs::read(&mcp_dylib).map_err(|e| format!("read libmcp_out.dylib: {e}"))?;
    let dylib_info = validate_macho64_image(&dylib_bytes, true, "mcp_dylib")?;
    assert_eq!(
        dylib_info.dylib_id.as_deref(),
        Some("@rpath/libmcp_out.dylib"),
        "file-based MH_DYLIB LC_ID_DYLIB must match output filename"
    );
    assert!(dylib_info
        .exported_symbols
        .iter()
        .any(|(s, _)| s == "_rul_mcp_add"));
    assert!(mcp_hdr.is_file());

    // 3. Verify `.github/workflows/ci.yml` (`verify-macos-arm64`) & `install.sh` (`Darwin`).
    let ci_yml = fs::read_to_string(repo_root().join(".github/workflows/ci.yml"))
        .map_err(|e| format!("read ci.yml: {e}"))?;
    assert!(ci_yml.contains("verify-macos-arm64:"));
    assert!(ci_yml.contains("runs-on: macos-latest"));
    assert!(!ci_yml.contains("runs-on: macos-14"));
    assert!(ci_yml.contains("actions/checkout@11d5960a326750d5838078e36cf38b85af677262"));
    assert!(ci_yml.contains("dtolnay/rust-toolchain@39008827e6b4319a349e9a42dfc90579dd25f1ca"));
    assert!(ci_yml.contains("--iterations 50000 --seed 1381321777"));

    let install_sh = fs::read_to_string(repo_root().join("install.sh"))
        .map_err(|e| format!("read install.sh: {e}"))?;
    assert!(install_sh.contains("Darwin"));
    assert!(install_sh.contains("rul-macos-aarch64.tar.gz"));
    assert!(install_sh.contains("macOS AArch64"));

    // 4. Verify 3-target differential fuzzer (`X86_64Linux`, `AArch64Linux`, `AArch64Macos`).
    let diff_report = run_differential_fuzz(DifferentialFuzzConfig {
        columnar_cases: 12,
        structured_cases: 12,
        seed: 0x1200_CAFE,
        check_aarch64_objdump: false,
    })?;
    assert_eq!(diff_report.columnar_passed, 12);
    assert_eq!(diff_report.structured_passed, 12);

    Ok(())
}

// =========================================================================
// Native Apple Silicon macOS Execution, `codesign --verify`, `otool -L`,
// `kqueue`, `libsqlite3.dylib` & `clang` `dlopen` `.dylib` Verification
// =========================================================================

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
#[expect(
    clippy::too_many_lines,
    reason = "native macos-latest ARM64 end-to-end verification of codesign, otool, NEON, traps 70..=76, FS/stat/clock/args/cpu, kqueue, http_kv_server, sqlite_service, and clang dlopen+link dylib"
)]
fn v12_macos_native_codesign_otool_neon_traps_fs_kqueue_sqlite_and_dylib() -> Result<(), String> {
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::TcpStream;
    use std::process::Stdio;
    use std::time::Duration;

    use crate::aot::{
        compile_rl_to_executable_for_target, compile_shared_lib_elf64_for_target,
        generate_c_header, run_compiled_executable, run_compiled_structured_executable,
        write_arena_data_file,
    };
    use crate::engine::{
        execute_tier0_interpreter, execute_tier0_with_io, RuntimeValue, Tier0IoEnv, TypedScalar,
    };

    let dir = TempDirGuard::new("native_macos")?;

    let verify_codesign = |path: &Path, label: &str| -> Result<(), String> {
        let cs = Command::new("/usr/bin/codesign")
            .args(["--verify", "--deep", "--strict"])
            .arg(path)
            .output()
            .map_err(|e| format!("run codesign --verify ({label}): {e}"))?;
        if !cs.status.success() {
            return Err(format!(
                "codesign --verify failed on {label}: {}",
                String::from_utf8_lossy(&cs.stderr)
            ));
        }
        Ok(())
    };

    let run_otool_l = |path: &Path, label: &str| -> Result<String, String> {
        let out = Command::new("otool")
            .arg("-L")
            .arg(path)
            .output()
            .map_err(|e| format!("run otool -L ({label}): {e}"))?;
        if !out.status.success() {
            return Err(format!(
                "otool -L failed on {label}: {}",
                String::from_utf8_lossy(&out.stderr)
            ));
        }
        Ok(String::from_utf8_lossy(&out.stdout).into_owned())
    };

    let send_http_once = |port: u16, req: &[u8], label: &str| -> Result<Vec<u8>, String> {
        let mut s = TcpStream::connect(("127.0.0.1", port))
            .map_err(|e| format!("{label}: connect 127.0.0.1:{port}: {e}"))?;
        let _ = s.set_nodelay(true);
        let _ = s.set_read_timeout(Some(Duration::from_secs(5)));
        let _ = s.set_write_timeout(Some(Duration::from_secs(5)));
        s.write_all(req)
            .map_err(|e| format!("{label}: write req: {e}"))?;
        let mut resp = Vec::new();
        let _ = s.read_to_end(&mut resp);
        Ok(resp)
    };

    // 1. Columnar NEON (`ReduceSum` + `Ln` + `Exp`) + `codesign --verify --deep --strict` + `otool -L`
    let col_prog = assemble_rul(
        r#"
cap 0x0
arena 0 len=16 lane=f64x8
node $x = ArenaInput f64x8 fg=1 pol=simd a=0 b=0
node $l = Ln f64x8 fg=1 pol=simd a=$x b=0
node $e = Exp f64x8 fg=1 pol=simd a=$l b=0
node $s = ReduceSum f64x1 fg=1 pol=simd a=$e b=0
output $s
"#,
    )
    .map_err(|e| format!("assemble col_prog: {e}"))?;
    let col_exe = dir.path().join("col_neon_macos");
    compile_rl_to_executable_for_target(&col_prog, &col_exe, AotTarget::AArch64Macos)
        .map_err(|e| format!("compile col_neon_macos: {e}"))?;
    verify_codesign(&col_exe, "col_neon_macos")?;
    let col_otool = run_otool_l(&col_exe, "col_neon_macos")?;
    assert!(col_otool.contains(DARWIN_LIBSYSTEM_PATH));

    let vals: Vec<f64> = (1..=16).map(f64::from).collect();
    let data_path = dir.path().join("col.bin");
    write_arena_data_file(&data_path, &[&vals]).map_err(|e| format!("write arena: {e}"))?;
    let t0 = execute_tier0_interpreter(&col_prog, &[&vals]).map_err(|e| format!("Tier 0: {e}"))?;
    let RuntimeValue::Scalar(v0) = t0.output else {
        return Err("expected scalar output".to_owned());
    };
    let vaot =
        run_compiled_executable(&col_exe, &data_path).map_err(|e| format!("run col_neon: {e}"))?;
    assert!((v0 - vaot).abs() < 1e-9, "Tier0={v0} != MachO={vaot}");

    // 2. Standalone traps `70..=76` on native Apple Silicon Mach-O 64.
    for (expected_code, trap_prog) in build_v12_standalone_trap_programs()? {
        let trap_exe = dir.path().join(format!("trap_{expected_code}"));
        compile_rl_to_executable_for_target(&trap_prog, &trap_exe, AotTarget::AArch64Macos)
            .map_err(|e| format!("compile trap_{expected_code}: {e}"))?;
        let out = Command::new(&trap_exe)
            .output()
            .map_err(|e| format!("run trap_{expected_code}: {e}"))?;
        assert_eq!(
            out.status.code(),
            Some(expected_code),
            "standalone trap_{expected_code} exited with {:?}",
            out.status
        );
    }

    // 3. Native `SysOpenAt`, `SysStat`, `SysClockGettime` (`dt >= $c0`), `SysArgs`, `SysCpuCount` (`Tier 0 == Mach-O`).
    let fs_prog = build_v12_fs_stat_clock_args_cpu_program()?;
    let fs_exe = dir.path().join("fs_stat_clock_args_cpu");
    compile_rl_to_executable_for_target(&fs_prog, &fs_exe, AotTarget::AArch64Macos)
        .map_err(|e| format!("compile fs_stat_clock_args_cpu: {e}"))?;
    verify_codesign(&fs_exe, "fs_stat_clock_args_cpu")?;
    let probe_t0 = dir.path().join("probe_t0.txt");
    let probe_aot = dir.path().join("probe_aot.txt");
    let fs_args = vec![probe_t0.to_string_lossy().as_bytes().to_vec()];
    let fs_env = Tier0IoEnv {
        args: &fs_args,
        stdin: &[],
        ..Tier0IoEnv::default()
    };
    let t0_fs = execute_tier0_with_io(&fs_prog, &[], &fs_env)
        .map_err(|e| format!("Tier 0 fs_stat_clock_args_cpu: {e}"))?;
    assert_eq!(
        t0_fs
            .report
            .as_ref()
            .and_then(|r| r.output.as_typed_scalar())
            .and_then(TypedScalar::as_i64),
        Some(120)
    );
    let fs_out = Command::new(&fs_exe)
        .arg(&probe_aot)
        .output()
        .map_err(|e| format!("run fs_stat_clock_args_cpu: {e}"))?;
    assert!(
        fs_out.status.success(),
        "fs_stat_clock_args_cpu exited {:?}",
        fs_out.status
    );
    assert_eq!(fs_out.stdout, 120_i64.to_le_bytes());

    // 4. Native `kqueue`/`kevent64` TCP + UDP + `SysEventfd` (`EPOLLIN|EPOLLOUT` with `max_events=1`)
    //    + `ChanBindEventfd` + `pthread` + `SOCK_NONBLOCK` listener `SysAccept(flags=0)` blocking `SysRead` (`Tier 0 == Mach-O`).
    let kq_prog = build_v12_kqueue_tcp_udp_eventfd_chan_program()?;
    let kq_exe = dir.path().join("kqueue_tcp_udp_eventfd_chan");
    compile_rl_to_executable_for_target(&kq_prog, &kq_exe, AotTarget::AArch64Macos)
        .map_err(|e| format!("compile kqueue_tcp_udp_eventfd_chan: {e}"))?;
    verify_codesign(&kq_exe, "kqueue_tcp_udp_eventfd_chan")?;
    let t0_kq = execute_tier0_interpreter(&kq_prog, &[])
        .map_err(|e| format!("Tier 0 kqueue_tcp_udp_eventfd_chan: {e}"))?;
    assert_eq!(
        t0_kq.output.as_typed_scalar().and_then(TypedScalar::as_i64),
        Some(272)
    );
    let kq_out = run_compiled_structured_executable(&kq_exe, b"")
        .map_err(|e| format!("run kqueue_tcp_udp_eventfd_chan: {e}"))?;
    assert_eq!(kq_out, 272_i64.to_le_bytes());

    // 5. Native `http_kv_server` (`stdlib/http.rul` + multi-worker `kqueue` + `eventfd` + channels).
    let http_prog = link_http_kv_server()?;
    let http_exe = dir.path().join("http_kv_server_macos");
    compile_rl_to_executable_for_target(&http_prog, &http_exe, AotTarget::AArch64Macos)
        .map_err(|e| format!("compile http_kv_server_macos: {e}"))?;
    verify_codesign(&http_exe, "http_kv_server_macos")?;
    let http_otool = run_otool_l(&http_exe, "http_kv_server_macos")?;
    assert!(http_otool.contains(DARWIN_LIBSYSTEM_PATH));
    {
        let mut child = Command::new(&http_exe)
            .args(["0", "2"])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("spawn http_kv_server_macos: {e}"))?;
        let mut reader = BufReader::new(
            child
                .stdout
                .take()
                .ok_or_else(|| "missing http_kv_server stdout".to_owned())?,
        );
        let mut ready = String::new();
        reader
            .read_line(&mut ready)
            .map_err(|e| format!("read http_kv_server READY: {e}"))?;
        let port: u16 = ready
            .trim()
            .strip_prefix("READY ")
            .ok_or_else(|| format!("unexpected http_kv_server ready line: {ready:?}"))?
            .parse()
            .map_err(|e| format!("parse http_kv_server port: {e}"))?;
        let put_r = send_http_once(
            port,
            b"PUT /kv/mac_k HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 5\r\nConnection: close\r\n\r\napple",
            "http_kv PUT",
        )?;
        assert!(put_r.starts_with(b"HTTP/1.1 200 OK\r\n"));
        let get_r = send_http_once(
            port,
            b"GET /kv/mac_k HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
            "http_kv GET",
        )?;
        assert!(get_r.ends_with(b"\r\n\r\napple"));
        let _ = send_http_once(
            port,
            b"POST /shutdown HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
            "http_kv shutdown",
        )?;
        let st = child
            .wait()
            .map_err(|e| format!("wait http_kv_server_macos: {e}"))?;
        assert!(st.success(), "http_kv_server_macos exited {st:?}");
    }

    // 6. Native `sqlite_service` (`pthread` worker FFI + `/usr/lib/libsqlite3.dylib` + `kqueue`).
    let sql_prog = link_sqlite_service()?;
    let sql_exe = dir.path().join("sqlite_service_macos");
    compile_rl_to_executable_for_target(&sql_prog, &sql_exe, AotTarget::AArch64Macos)
        .map_err(|e| format!("compile sqlite_service_macos: {e}"))?;
    verify_codesign(&sql_exe, "sqlite_service_macos")?;
    let sql_otool = run_otool_l(&sql_exe, "sqlite_service_macos")?;
    assert!(sql_otool.contains(DARWIN_LIBSYSTEM_PATH));
    assert!(sql_otool.contains("/usr/lib/libsqlite3.dylib"));
    {
        let db_path = dir.path().join("v12_native.db");
        let mut child = Command::new(&sql_exe)
            .arg(&db_path)
            .arg("0")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("spawn sqlite_service_macos: {e}"))?;
        let mut reader = BufReader::new(
            child
                .stdout
                .take()
                .ok_or_else(|| "missing sqlite_service stdout".to_owned())?,
        );
        let mut ready = String::new();
        reader
            .read_line(&mut ready)
            .map_err(|e| format!("read sqlite_service READY: {e}"))?;
        let port: u16 = ready
            .trim()
            .strip_prefix("READY ")
            .ok_or_else(|| format!("unexpected sqlite_service ready line: {ready:?}"))?
            .parse()
            .map_err(|e| format!("parse sqlite_service port: {e}"))?;
        let put_r = send_http_once(
            port,
            b"PUT /kv/sq_k HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 4\r\nConnection: close\r\n\r\nrust",
            "sqlite PUT",
        )?;
        assert!(put_r.starts_with(b"HTTP/1.1 200 OK\r\n"));
        let get_r = send_http_once(
            port,
            b"GET /kv/sq_k HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
            "sqlite GET",
        )?;
        assert!(get_r.ends_with(b"\r\n\r\nrust"));
        let stats_r = send_http_once(
            port,
            b"GET /stats HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
            "sqlite stats",
        )?;
        assert!(stats_r.ends_with(b"\r\n\r\n1 4\n"));
        let _ = send_http_once(
            port,
            b"POST /shutdown HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
            "sqlite shutdown",
        )?;
        let st = child
            .wait()
            .map_err(|e| format!("wait sqlite_service_macos: {e}"))?;
        assert!(st.success(), "sqlite_service_macos exited {st:?}");
    }

    // 7. Native `MH_DYLIB` `.dylib` codesign + `otool -L` + `clang` `dlopen`/`dlsym` + ALL traps `70..=76` + direct `-l` link!
    let dylib_prog = build_sample_rlfx_dylib_program()?;
    let dylib_path = dir.path().join("librul_v12_native.dylib");
    let hdr_path = dir.path().join("rul_v12_native.h");
    compile_shared_lib_elf64_for_target(&dylib_prog, &dylib_path, AotTarget::AArch64Macos)
        .map_err(|e| format!("compile native dylib: {e}"))?;
    let hdr_src = generate_c_header(&dylib_prog).map_err(|e| format!("gen header: {e}"))?;
    fs::write(&hdr_path, hdr_src.as_bytes()).map_err(|e| format!("write header: {e}"))?;

    verify_codesign(&dylib_path, "librul_v12_native.dylib")?;
    let dylib_otool = run_otool_l(&dylib_path, "librul_v12_native.dylib")?;
    assert!(dylib_otool.contains("@rpath/librul_v12_native.dylib"));
    assert!(dylib_otool.contains(DARWIN_LIBSYSTEM_PATH));
    assert!(dylib_otool.contains("/usr/lib/libsqlite3.dylib"));

    let host_c = dir.path().join("native_dylib_host.c");
    let host_bin = dir.path().join("native_dylib_host");
    fs::write(
        &host_c,
        r#"
#include <dlfcn.h>
#include <math.h>
#include <stdio.h>
#include "rul_v12_native.h"

int main(int argc, char **argv) {
    if (argc != 2) return 1;
    void *h = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!h) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 2; }
    typedef rul_abi_result_t (*fn_ii_t)(int64_t, int64_t);
    typedef rul_abi_result_t (*fn_v_t)(void);
    typedef rul_abi_result_t (*fn_d_t)(double);
    typedef rul_abi_result_t (*fn_ro_i_t)(const rul_slice_t *, int64_t);
    typedef rul_abi_result_t (*fn_mut_t)(rul_slice_mut_t *);
    typedef rul_abi_result_t (*fn_i_t)(int64_t);

    fn_ii_t   f_add = (fn_ii_t)dlsym(h, "rul_v12_add");
    fn_ii_t   f_div = (fn_ii_t)dlsym(h, "rul_v12_div");
    fn_v_t    f_ver = (fn_v_t)dlsym(h, "rul_v12_sqlite_ver");
    fn_d_t    f_t70 = (fn_d_t)dlsym(h, "rul_v12_trap70");
    fn_ro_i_t f_t71 = (fn_ro_i_t)dlsym(h, "rul_v12_trap71");
    fn_d_t    f_t73 = (fn_d_t)dlsym(h, "rul_v12_trap73");
    fn_mut_t  f_t74 = (fn_mut_t)dlsym(h, "rul_v12_trap74");
    fn_i_t    f_t75 = (fn_i_t)dlsym(h, "rul_v12_trap75");
    fn_i_t    f_t76 = (fn_i_t)dlsym(h, "rul_v12_trap76");
    if (!f_add || !f_div || !f_ver || !f_t70 || !f_t71 || !f_t73 || !f_t74 || !f_t75 || !f_t76) return 3;

    rul_abi_result_t r = f_add(19, 23);
    if (r.status != 0 || r.bits != 42ULL) return 4;
    r = f_ver();
    if (r.status != 0 || r.bits < 3000000ULL) return 5;

    /* Trap survival across ALL traps 70..=76 */
    if (f_t70(NAN).status != 70) return 10;
    int64_t arr[4] = {1, 2, 3, 4};
    rul_slice_t ro = { arr, sizeof(arr) };
    if (f_t71(&ro, 99).status != 71) return 11;
    if (f_div(10, 0).status != 72) return 12;
    if (f_t73(NAN).status != 73) return 13;
    rul_slice_mut_t mu = { arr, sizeof(arr) };
    if (f_t74(&mu).status != 74) return 14;
    if (f_t75(5000).status != 75) return 15;
    if (f_t76(9).status != 76) return 16;

    /* Valid post-trap calls still succeed */
    r = f_t76(0);
    if (r.status != 0 || r.bits != 42ULL) return 17;
    r = f_add(100, 23);
    if (r.status != 0 || r.bits != 123ULL) return 18;
    dlclose(h);
    return 0;
}
"#,
    )
    .map_err(|e| format!("write native_dylib_host.c: {e}"))?;
    let clang_out = Command::new("clang")
        .args(["-O2", "-Wall", "-Wextra", "-Werror", "-I"])
        .arg(dir.path())
        .arg(&host_c)
        .arg("-o")
        .arg(&host_bin)
        .output()
        .map_err(|e| format!("run clang: {e}"))?;
    assert!(
        clang_out.status.success(),
        "clang host failed: {}",
        String::from_utf8_lossy(&clang_out.stderr)
    );
    let run_out = Command::new(&host_bin)
        .arg(&dylib_path)
        .output()
        .map_err(|e| format!("run native_dylib_host: {e}"))?;
    assert!(
        run_out.status.success(),
        "native_dylib_host exited {:?}: {}",
        run_out.status.code(),
        String::from_utf8_lossy(&run_out.stderr)
    );

    // Direct compile-time linking `-L<dir> -lrul_v12_native -Wl,-rpath,<dir>` verifying LC_ID_DYLIB!
    let link_c = dir.path().join("native_dylib_link.c");
    let link_bin = dir.path().join("native_dylib_link");
    fs::write(
        &link_c,
        r#"
#include "rul_v12_native.h"
int main(void) {
    rul_abi_result_t r = rul_v12_add(30, 12);
    if (r.status != 0 || r.bits != 42ULL) return 1;
    if (rul_v12_div(5, 0).status != 72) return 2;
    return 0;
}
"#,
    )
    .map_err(|e| format!("write native_dylib_link.c: {e}"))?;
    let rpath_arg = format!("-Wl,-rpath,{}", dir.path().display());
    let clang_link = Command::new("clang")
        .args(["-O2", "-Wall", "-Wextra", "-Werror", "-I"])
        .arg(dir.path())
        .arg(&link_c)
        .arg("-L")
        .arg(dir.path())
        .arg("-lrul_v12_native")
        .arg(&rpath_arg)
        .arg("-o")
        .arg(&link_bin)
        .output()
        .map_err(|e| format!("run clang (-l): {e}"))?;
    assert!(
        clang_link.status.success(),
        "clang (-l) failed: {}",
        String::from_utf8_lossy(&clang_link.stderr)
    );
    let run_link = Command::new(&link_bin)
        .output()
        .map_err(|e| format!("run native_dylib_link: {e}"))?;
    assert!(
        run_link.status.success(),
        "native_dylib_link exited {:?}: {}",
        run_link.status.code(),
        String::from_utf8_lossy(&run_link.stderr)
    );

    Ok(())
}

fn build_v12_ffi6_chan_sync_program() -> Result<RulProgram, String> {
    let rul = r#"
cap FFI|TASK|DIVERGE
ffi 0 lib="libc.so.6" sym="sendto" params=i64,ptr_ro,i64,i64,ptr_ro,i64 ret=i64 worker_safe=true
chan 0 cap=4 kind=i64
c_export 0 func=0 sym="rul_v12_ffi6_chan" params=none ret=i64

proof 1 rule=region_decl target=0 lo=16 hi=16 witness=u8:plain
proof 2 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 3 rule=func_region_effect func=0 slot=0 pre=owned post=owned

node $f0 = Func i64x1 a=0 b=0
node $neg1 = ConstI64 i64x1 const_i64=-1
node $z = ConstI64 i64x1 const_i64=0
node $c1 = ConstI64 i64x1 const_i64=1
node $c4 = ConstI64 i64x1 const_i64=4
node $c16 = ConstI64 i64x1 const_i64=16
node $c42 = ConstI64 i64x1 const_i64=42
node $l0 = RegionLease u8x1 a=0 b=0
node $b0 = FfiBuf i64x1 a=0 b=ptr_ro c=$z d=$c16
node $ca = CallArg i64x1 proof=1 a=$z b=$b0 c=$c16
node $rc = FfiCall i64x1 a=0 b=$neg1 c=$b0 d=$c4
node $u0 = RegionEndLease u8x1 a=0 b=0
node $cs = ChanSend i64x1 a=0 b=$c42
node $cr = ChanRecv i64x1 a=0 b=0
node $cv = ChanRecvVal i64x1 a=0 b=0
node $cc = ChanClose i64x1 a=0 b=0
node $s1 = Add i64x1 a=$cv b=$rc
node $s2 = Add i64x1 a=$s1 b=$c1
node $e0 = End i64x1 a=$s2 b=1
output $f0
"#;
    assemble_rul(rul).map_err(|e| format!("assemble v12 ffi6_chan_sync: {e}"))
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies A64_SYS_ARG5_OFF vs A64_MACOS_CHAN_SYNC_OFF non-aliasing across MH_EXECUTE/MH_DYLIB, llvm-objdump disassembly, recvfrom/eventfd edge guards, and native macOS execution"
)]
fn v12_macos_ffi6_chan_sync_no_alias_and_edge_guards() -> Result<(), String> {
    // 1. Offset non-aliasing contract: FFI arg 5 (`2200` / `0x898`) vs macOS chan_sync (`3488` / `0xDA0`).
    assert_eq!(A64_SYS_ARG5_OFF, 2200);
    assert_eq!(A64_MACOS_CHAN_SYNC_OFF, 3488);
    assert_ne!(A64_SYS_ARG5_OFF, A64_MACOS_CHAN_SYNC_OFF);

    // 2. Compile `chan 0` + 6-arg `FfiCall` + `ChanSend` + `ChanRecv` + `ChanClose` for BOTH
    //    `MH_EXECUTE` and `MH_DYLIB` and verify exact ARM64 instruction encodings + llvm-objdump.
    let prog = build_v12_ffi6_chan_sync_program()?;
    #[cfg(unix)]
    {
        let t0_rep = crate::engine::execute_tier0_interpreter(&prog, &[])
            .map_err(|e| format!("Tier 0 ffi6_chan_sync: {e}"))?;
        assert_eq!(
            t0_rep
                .output
                .as_typed_scalar()
                .and_then(crate::engine::TypedScalar::as_i64),
            Some(42),
            "Tier 0 ffi6_chan_sync output mismatch"
        );
    }
    let (exe_macho, _) = compile_to_elf64_bytes_for_target(&prog, AotTarget::AArch64Macos)
        .map_err(|e| format!("compile ffi6_chan MH_EXECUTE: {e}"))?;
    let (dylib_macho, _) =
        compile_shared_lib_elf64_bytes_for_target(&prog, AotTarget::AArch64Macos)
            .map_err(|e| format!("compile ffi6_chan MH_DYLIB: {e}"))?;

    // Expected 64-bit unsigned-offset LDR/STR encodings against `X28_META` (`Rn = 28`):
    let str_x16_arg5: u32 = 0xF900_0000 | ((A64_SYS_ARG5_OFF / 8) << 10) | (28 << 5) | 16;
    let ldr_x5_arg5: u32 = 0xF940_0000 | ((A64_SYS_ARG5_OFF / 8) << 10) | (28 << 5) | 5;
    let str_x20_sync: u32 = 0xF900_0000 | ((A64_MACOS_CHAN_SYNC_OFF / 8) << 10) | (28 << 5) | 20;
    let ldr_x22_sync: u32 = 0xF940_0000 | ((A64_MACOS_CHAN_SYNC_OFF / 8) << 10) | (28 << 5) | 22;
    let bad_str_x20_arg5: u32 = 0xF900_0000 | ((A64_SYS_ARG5_OFF / 8) << 10) | (28 << 5) | 20;
    let bad_ldr_x22_arg5: u32 = 0xF940_0000 | ((A64_SYS_ARG5_OFF / 8) << 10) | (28 << 5) | 22;

    let has_objdump = Command::new("llvm-objdump")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success());

    for (tag, bytes, is_dylib) in [
        ("ffi6_chan_exe", &exe_macho, false),
        ("ffi6_chan_dylib", &dylib_macho, true),
    ] {
        let info = validate_macho64_image(bytes, is_dylib, tag)?;
        scan_arm64_text_no_svc_no_x18(bytes, info.text_fileoff, info.text_size, tag)?;
        check_llvm_objdump_macho_if_available(bytes, tag)?;

        let text = bytes
            .get(info.text_fileoff..info.text_fileoff.saturating_add(info.text_size))
            .ok_or_else(|| format!("{tag}: __text slice OOB"))?;
        let words: Vec<u32> = text
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();

        assert!(
            words.contains(&str_x16_arg5),
            "{tag}: missing `str x16, [x28, #2200]` for 6-arg FfiCall arg 5"
        );
        assert!(
            words.contains(&ldr_x5_arg5),
            "{tag}: missing `ldr x5, [x28, #2200]` for 6-arg FfiCall arg 5"
        );
        assert!(
            words.contains(&str_x20_sync),
            "{tag}: missing `str x20, [x28, #3488]` for A64_MACOS_CHAN_SYNC_OFF"
        );
        assert!(
            words.contains(&ldr_x22_sync),
            "{tag}: missing `ldr x22, [x28, #3488]` for A64_MACOS_CHAN_SYNC_OFF"
        );
        assert!(
            !words.contains(&bad_str_x20_arg5),
            "{tag}: forbidden aliasing `str x20, [x28, #2200]` found"
        );
        assert!(
            !words.contains(&bad_ldr_x22_arg5),
            "{tag}: forbidden aliasing `ldr x22, [x28, #2200]` found"
        );

        if has_objdump {
            let dir = TempDirGuard::new("ffi6_objdump")?;
            let bin_path = dir.path().join(format!("{tag}.macho"));
            fs::write(&bin_path, bytes).map_err(|e| format!("{tag}: write temp macho: {e}"))?;
            let out = Command::new("llvm-objdump")
                .args(["--arch=aarch64", "-d"])
                .arg(&bin_path)
                .output()
                .map_err(|e| format!("{tag}: run llvm-objdump: {e}"))?;
            if !out.status.success() {
                return Err(format!(
                    "{tag}: llvm-objdump failed: {}",
                    String::from_utf8_lossy(&out.stderr)
                ));
            }
            let disasm = String::from_utf8_lossy(&out.stdout);
            assert!(
                disasm.contains("[x28, #0x898]"),
                "{tag}: llvm-objdump missing `[x28, #0x898]` (2200) for FfiCall arg 5"
            );
            assert!(
                disasm.contains("[x28, #0xda0]"),
                "{tag}: llvm-objdump missing `[x28, #0xda0]` (3488) for A64_MACOS_CHAN_SYNC_OFF"
            );
            assert!(
                !disasm.contains("x20, [x28, #0x898]") && !disasm.contains("x22, [x28, #0x898]"),
                "{tag}: llvm-objdump shows chan_sync aliasing `[x28, #0x898]`"
            );
        }
    }

    // 3. Verify `SysRecvFrom` sockaddr rewrite guard (`ldr w9, [x28, #2368]; cmp w9, #2`) and
    //    blocking `SysRead(eventfd)` concurrent-close `POLLNVAL|POLLERR` guard (`ldrh w9, [x28, #2374]; mov x10, #0x28`).
    let edge_prog = assemble_rul(
        r#"
cap NET
proof 1 rule=region_decl target=0 lo=32 hi=32 witness=u8:plain
node $z = ConstI64 i64x1 const_i64=0
node $c2 = ConstI64 i64x1 const_i64=2
node $c8 = ConstI64 i64x1 const_i64=8
node $c16 = ConstI64 i64x1 const_i64=16
node $efd = SysEventfd i64x1 a=$c2 b=$z
node $nr = SysRead i64x1 a=$efd b=0 c=$z d=$c8
node $cl_e = SysClose i64x1 a=$efd b=0
node $sk = SysSocket i64x1 a=$c2 b=$c2 c=$z
node $ca = CallArg i64x1 a=0 b=$c16 c=$c16
node $rf = SysRecvFrom i64x1 a=$sk b=0 c=$z d=$c8
node $cl_s = SysClose i64x1 a=$sk b=0
output $nr
"#,
    )
    .map_err(|e| format!("assemble edge_prog: {e}"))?;
    let (edge_macho, _) = compile_to_elf64_bytes_for_target(&edge_prog, AotTarget::AArch64Macos)
        .map_err(|e| format!("compile edge_prog: {e}"))?;
    let edge_info = validate_macho64_image(&edge_macho, false, "edge_recvfrom_efd")?;
    scan_arm64_text_no_svc_no_x18(
        &edge_macho,
        edge_info.text_fileoff,
        edge_info.text_size,
        "edge_recvfrom_efd",
    )?;
    check_llvm_objdump_macho_if_available(&edge_macho, "edge_recvfrom_efd")?;
    let edge_text = edge_macho
        .get(edge_info.text_fileoff..edge_info.text_fileoff.saturating_add(edge_info.text_size))
        .ok_or_else(|| "edge_recvfrom_efd __text OOB".to_owned())?;
    let edge_words: Vec<u32> = edge_text
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    // `ldr w9, [x28, #2368]` followed by `cmp w9, #2` (`SUBS WZR, W9, #2`):
    let ldr_w9_socklen: u32 = 0xB940_0000 | ((2368_u32 / 4) << 10) | (28 << 5) | 9;
    let cmp_w9_2: u32 = 0x7100_001F | (2 << 10) | (9 << 5);
    assert!(
        edge_words
            .windows(2)
            .any(|w| w.first() == Some(&ldr_w9_socklen) && w.get(1) == Some(&cmp_w9_2)),
        "SysRecvFrom missing `ldr w9, [x28, #2368]; cmp w9, #2` sockaddr rewrite guard"
    );
    // `ldrh w9, [x28, #2374]` followed by `movz x10, #0x28` (`POLLNVAL | POLLERR`):
    let ldrh_w9_revents: u32 = 0x7940_0000 | ((2374_u32 / 2) << 10) | (28 << 5) | 9;
    let movz_x10_pollnval_err: u32 = 0xD280_0000 | (0x0028_u32 << 5) | 10;
    assert!(
        edge_words.windows(2).any(
            |w| w.first() == Some(&ldrh_w9_revents) && w.get(1) == Some(&movz_x10_pollnval_err)
        ),
        "SysRead(eventfd) missing `ldrh w9, [x28, #2374]; movz x10, #0x28` POLLNVAL|POLLERR guard"
    );

    // 4. Native Apple Silicon macOS execution for BOTH `MH_EXECUTE` and `MH_DYLIB`.
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        use crate::aot::{
            compile_rl_to_executable_for_target, compile_shared_lib_elf64_for_target,
            generate_c_header, run_compiled_structured_executable,
        };
        let dir = TempDirGuard::new("ffi6_chan_native")?;
        let exe_path = dir.path().join("ffi6_chan_macos");
        compile_rl_to_executable_for_target(&prog, &exe_path, AotTarget::AArch64Macos)
            .map_err(|e| format!("compile native ffi6_chan exe: {e}"))?;
        let cs_exe = Command::new("/usr/bin/codesign")
            .args(["--verify", "--deep", "--strict"])
            .arg(&exe_path)
            .output()
            .map_err(|e| format!("codesign ffi6_chan exe: {e}"))?;
        assert!(cs_exe.status.success(), "codesign failed on ffi6_chan exe");
        let exe_out = run_compiled_structured_executable(&exe_path, b"")
            .map_err(|e| format!("run native ffi6_chan exe: {e}"))?;
        assert_eq!(exe_out, 42_i64.to_le_bytes());

        let dylib_path = dir.path().join("librul_ffi6_chan.dylib");
        let hdr_path = dir.path().join("rul_ffi6_chan.h");
        compile_shared_lib_elf64_for_target(&prog, &dylib_path, AotTarget::AArch64Macos)
            .map_err(|e| format!("compile native ffi6_chan dylib: {e}"))?;
        let hdr_src = generate_c_header(&prog).map_err(|e| format!("gen ffi6_chan header: {e}"))?;
        fs::write(&hdr_path, hdr_src.as_bytes())
            .map_err(|e| format!("write ffi6_chan header: {e}"))?;
        let cs_dy = Command::new("/usr/bin/codesign")
            .args(["--verify", "--deep", "--strict"])
            .arg(&dylib_path)
            .output()
            .map_err(|e| format!("codesign ffi6_chan dylib: {e}"))?;
        assert!(cs_dy.status.success(), "codesign failed on ffi6_chan dylib");

        let host_c = dir.path().join("ffi6_chan_host.c");
        let host_bin = dir.path().join("ffi6_chan_host");
        fs::write(
            &host_c,
            r#"
#include <dlfcn.h>
#include <stdio.h>
#include "rul_ffi6_chan.h"

int main(int argc, char **argv) {
    if (argc != 2) return 1;
    void *h = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!h) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 2; }
    typedef rul_abi_result_t (*fn_v_t)(void);
    fn_v_t fn = (fn_v_t)dlsym(h, "rul_v12_ffi6_chan");
    if (!fn) return 3;
    rul_abi_result_t r = fn();
    if (r.status != 0 || r.bits != 42ULL) return 4;
    r = fn();
    if (r.status != 0 || r.bits != 42ULL) return 5;
    dlclose(h);
    return 0;
}
"#,
        )
        .map_err(|e| format!("write ffi6_chan_host.c: {e}"))?;
        let clang_out = Command::new("clang")
            .args(["-O2", "-Wall", "-Wextra", "-Werror", "-I"])
            .arg(dir.path())
            .arg(&host_c)
            .arg("-o")
            .arg(&host_bin)
            .output()
            .map_err(|e| format!("clang ffi6_chan_host: {e}"))?;
        assert!(
            clang_out.status.success(),
            "clang ffi6_chan_host failed: {}",
            String::from_utf8_lossy(&clang_out.stderr)
        );
        let run_out = Command::new(&host_bin)
            .arg(&dylib_path)
            .output()
            .map_err(|e| format!("run ffi6_chan_host: {e}"))?;
        assert!(
            run_out.status.success(),
            "ffi6_chan_host exited {:?}: {}",
            run_out.status.code(),
            String::from_utf8_lossy(&run_out.stderr)
        );
    }

    Ok(())
}

fn build_v12_connect_only_program() -> Result<RulProgram, String> {
    let rul = r#"
cap NET
proof 1 rule=region_decl target=0 lo=16 hi=16 witness=u8:plain
node $z = ConstI64 i64x1 const_i64=0
node $c1 = ConstI64 i64x1 const_i64=1
node $c2 = ConstI64 i64x1 const_i64=2
node $c3 = ConstI64 i64x1 const_i64=3
node $c4 = ConstI64 i64x1 const_i64=4
node $c7 = ConstI64 i64x1 const_i64=7
node $c16 = ConstI64 i64x1 const_i64=16
node $c127 = ConstI64 i64x1 const_i64=127
node $u1 = Cast u8x1 a=$c1 b=0
node $u2 = Cast u8x1 a=$c2 b=0
node $u127 = Cast u8x1 a=$c127 b=0
node $s0 = RegionStore u8x1 a=0 b=$z c=$u2
node $s3 = RegionStore u8x1 a=0 b=$c3 c=$u1
node $s4 = RegionStore u8x1 a=0 b=$c4 c=$u127
node $s7 = RegionStore u8x1 a=0 b=$c7 c=$u1
node $cli = SysSocket i64x1 a=$c2 b=$c1 c=$z
node $cn = SysConnect i64x1 a=$cli b=0 c=$z d=$c16
node $cl = SysClose i64x1 a=$cli b=0
output $cn
"#;
    assemble_rul(rul).map_err(|e| format!("assemble connect_only_prog: {e}"))
}

fn build_v12_non_listening_tcp_v4_program() -> Result<RulProgram, String> {
    let rul = r#"
cap NET
proof 1 rule=region_decl target=0 lo=16 hi=16 witness=u8:plain
node $z = ConstI64 i64x1 const_i64=0
node $c1 = ConstI64 i64x1 const_i64=1
node $c2 = ConstI64 i64x1 const_i64=2
node $c4 = ConstI64 i64x1 const_i64=4
node $c7 = ConstI64 i64x1 const_i64=7
node $c16 = ConstI64 i64x1 const_i64=16
node $c127 = ConstI64 i64x1 const_i64=127
node $u1 = Cast u8x1 a=$c1 b=0
node $u2 = Cast u8x1 a=$c2 b=0
node $u127 = Cast u8x1 a=$c127 b=0
node $s0 = RegionStore u8x1 a=0 b=$z c=$u2
node $s4 = RegionStore u8x1 a=0 b=$c4 c=$u127
node $s7 = RegionStore u8x1 a=0 b=$c7 c=$u1
node $srv = SysSocket i64x1 a=$c2 b=$c1 c=$z
node $bn = SysBind i64x1 a=$srv b=0 c=$z d=$c16
node $gs = SysGetsockname i64x1 a=$srv b=0 c=$z d=$c16
node $cli = SysSocket i64x1 a=$c2 b=$c1 c=$z
node $cn = SysConnect i64x1 a=$cli b=0 c=$z d=$c16
node $cl1 = SysClose i64x1 a=$cli b=0
node $cl2 = SysClose i64x1 a=$srv b=0
node $sum = Add i64x1 a=$bn b=$cn
output $sum
"#;
    assemble_rul(rul).map_err(|e| format!("assemble non_listening_tcp_v4: {e}"))
}

fn build_v12_non_listening_tcp_v6_program() -> Result<RulProgram, String> {
    let rul = r#"
cap NET
proof 1 rule=region_decl target=0 lo=32 hi=32 witness=u8:plain
node $z = ConstI64 i64x1 const_i64=0
node $c1 = ConstI64 i64x1 const_i64=1
node $c10 = ConstI64 i64x1 const_i64=10
node $c23 = ConstI64 i64x1 const_i64=23
node $c28 = ConstI64 i64x1 const_i64=28
node $u1 = Cast u8x1 a=$c1 b=0
node $u10 = Cast u8x1 a=$c10 b=0
node $s0 = RegionStore u8x1 a=0 b=$z c=$u10
node $s23 = RegionStore u8x1 a=0 b=$c23 c=$u1
node $srv = SysSocket i64x1 a=$c10 b=$c1 c=$z
node $bn = SysBind i64x1 a=$srv b=0 c=$z d=$c28
node $gs = SysGetsockname i64x1 a=$srv b=0 c=$z d=$c28
node $cli = SysSocket i64x1 a=$c10 b=$c1 c=$z
node $cn = SysConnect i64x1 a=$cli b=0 c=$z d=$c28
node $cl1 = SysClose i64x1 a=$cli b=0
node $cl2 = SysClose i64x1 a=$srv b=0
node $sum = Add i64x1 a=$bn b=$cn
output $sum
"#;
    assemble_rul(rul).map_err(|e| format!("assemble non_listening_tcp_v6: {e}"))
}

fn build_v12_reuseport_sibling_listener_program() -> Result<RulProgram, String> {
    let rul = r#"
cap NET
proof 1 rule=region_decl target=0 lo=16 hi=16 witness=u8:plain
node $z = ConstI64 i64x1 const_i64=0
node $c1 = ConstI64 i64x1 const_i64=1
node $c2 = ConstI64 i64x1 const_i64=2
node $c3 = ConstI64 i64x1 const_i64=3
node $c4 = ConstI64 i64x1 const_i64=4
node $c7 = ConstI64 i64x1 const_i64=7
node $c16 = ConstI64 i64x1 const_i64=16
node $c127 = ConstI64 i64x1 const_i64=127
node $u1 = Cast u8x1 a=$c1 b=0
node $u2 = Cast u8x1 a=$c2 b=0
node $u127 = Cast u8x1 a=$c127 b=0
node $s0 = RegionStore u8x1 a=0 b=$z c=$u2
node $s4 = RegionStore u8x1 a=0 b=$c4 c=$u127
node $s7 = RegionStore u8x1 a=0 b=$c7 c=$u1
node $s1 = SysSocket i64x1 a=$c2 b=$c1 c=$z
node $o1a = SysSetsockopt i64x1 a=$s1 b=$c1 c=$c1
node $o1p = SysSetsockopt i64x1 a=$s1 b=$c3 c=$c1
node $b1 = SysBind i64x1 a=$s1 b=0 c=$z d=$c16
node $g1 = SysGetsockname i64x1 a=$s1 b=0 c=$z d=$c16
node $s2 = SysSocket i64x1 a=$c2 b=$c1 c=$z
node $o2a = SysSetsockopt i64x1 a=$s2 b=$c1 c=$c1
node $o2p = SysSetsockopt i64x1 a=$s2 b=$c3 c=$c1
node $b2 = SysBind i64x1 a=$s2 b=0 c=$z d=$c16
node $l2 = SysListen i64x1 a=$s2 b=$c16
node $cli = SysSocket i64x1 a=$c2 b=$c1 c=$z
node $cn = SysConnect i64x1 a=$cli b=0 c=$z d=$c16
node $acc = SysAccept i64x1 a=$s2 b=none c=none d=$z
node $cl0 = SysClose i64x1 a=$acc b=0
node $cl1 = SysClose i64x1 a=$cli b=0
node $cl2 = SysClose i64x1 a=$s2 b=0
node $cl3 = SysClose i64x1 a=$s1 b=0
node $t0 = Add i64x1 a=$b1 b=$b2
node $t1 = Add i64x1 a=$l2 b=$cn
node $out = Add i64x1 a=$t0 b=$t1
output $out
"#;
    assemble_rul(rul).map_err(|e| format!("assemble reuseport_sibling_listener: {e}"))
}

#[test]
fn v12_macos_connect_non_listening_tcp_bound_and_reuseport() -> Result<(), String> {
    let connect_only = build_v12_connect_only_program()?;
    let nl_v4 = build_v12_non_listening_tcp_v4_program()?;
    let nl_v6 = build_v12_non_listening_tcp_v6_program()?;
    let reuseport = build_v12_reuseport_sibling_listener_program()?;

    // 1. Cross-compile all 4 programs for `AotTarget::AArch64Macos`, validate `Mach-O 64` images,
    //    verify zero `svc` / zero `x18`, and verify `_getsockname` is imported in
    //    `LC_DYLD_INFO_ONLY` (including in `connect_only` which has no `SysGetsockname` opcode!).
    for (tag, prog, check_listen_bit) in [
        ("connect_only_imports_gsn", &connect_only, false),
        ("non_listening_tcp_v4", &nl_v4, false),
        ("non_listening_tcp_v6", &nl_v6, false),
        ("reuseport_sibling_listener", &reuseport, true),
    ] {
        let (macho, _) = compile_to_elf64_bytes_for_target(prog, AotTarget::AArch64Macos)
            .map_err(|e| format!("{tag}: compile macOS Mach-O: {e}"))?;
        let info = validate_macho64_image(&macho, false, tag)?;
        scan_arm64_text_no_svc_no_x18(&macho, info.text_fileoff, info.text_size, tag)?;
        check_llvm_objdump_macho_if_available(&macho, tag)?;
        assert!(
            info.bound_symbols
                .iter()
                .any(|(_, sym)| sym == "_getsockname"),
            "{tag}: expected `_getsockname` import in LC_DYLD_INFO_ONLY for Darwin SysConnect guard"
        );
        // #119: SysConnect on SOCK_NONBLOCK sockets returns -EINPROGRESS directly; the old
        // blocking wait (poll + getsockopt(SO_ERROR)) is gone, so `_getsockopt` is not imported.
        assert!(
            !info
                .bound_symbols
                .iter()
                .any(|(_, sym)| sym == "_getsockopt"),
            "{tag}: SysConnect must not import `_getsockopt` (non-blocking connect returns -115)"
        );
        if check_listen_bit {
            let text = macho
                .get(info.text_fileoff..info.text_fileoff.saturating_add(info.text_size))
                .ok_or_else(|| format!("{tag}: __text OOB"))?;
            let words: Vec<u32> = text
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_le_bytes(*c))
                .collect();
            // `orr x9, x9, #0x400` (`A64_VFD_SOCK_LISTENING_BIT = 10`, `immr = 54`):
            let orr_x9_listening: u32 = 0xB240_0000 | (54_u32 << 16) | (9 << 5) | 9;
            assert!(
                words.contains(&orr_x9_listening),
                "{tag}: missing `orr x9, x9, #0x400` (A64_VFD_SOCK_LISTENING_BIT) in SysListen"
            );
        }
    }

    // 2. Verify Tier 0 parity baseline on all hosts.
    let t0_v4 = crate::engine::execute_tier0_interpreter(&nl_v4, &[])
        .map_err(|e| format!("Tier 0 non_listening_tcp_v4: {e}"))?;
    assert_eq!(
        t0_v4
            .output
            .as_typed_scalar()
            .and_then(crate::engine::TypedScalar::as_i64),
        Some(-111)
    );
    if crate::v07_net_epoll_tests::ipv6_loopback_available() {
        let t0_v6 = crate::engine::execute_tier0_interpreter(&nl_v6, &[])
            .map_err(|e| format!("Tier 0 non_listening_tcp_v6: {e}"))?;
        assert_eq!(
            t0_v6
                .output
                .as_typed_scalar()
                .and_then(crate::engine::TypedScalar::as_i64),
            Some(-111)
        );
    }
    let t0_rp = crate::engine::execute_tier0_interpreter(&reuseport, &[])
        .map_err(|e| format!("Tier 0 reuseport_sibling_listener: {e}"))?;
    assert_eq!(
        t0_rp
            .output
            .as_typed_scalar()
            .and_then(crate::engine::TypedScalar::as_i64),
        Some(0)
    );

    // 3. Native Apple Silicon macOS execution via `assert_tier0_eq_aot_io`:
    //    confirm instant (< 2s) `-111` (`-ECONNREFUSED`) for IPv4 & IPv6 non-listening bound TCP
    //    sockets, and `0` connect success when a sibling `SO_REUSEPORT` TCP socket IS listening.
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        use std::time::{Duration, Instant};

        let start_v4 = Instant::now();
        let (code_v4, _, stderr_v4, ret_v4) = crate::v07_net_epoll_tests::assert_tier0_eq_aot_io(
            &nl_v4,
            "v12_macos_non_listening_tcp_v4",
            &[],
            &[],
            None,
            None,
        )?;
        assert_eq!(code_v4, 0);
        assert!(stderr_v4.is_empty());
        assert_eq!(ret_v4, Some(-111));
        assert!(
            start_v4.elapsed() < Duration::from_secs(2),
            "IPv4 non-listening bound SysConnect stalled: {:?}",
            start_v4.elapsed()
        );

        if crate::v07_net_epoll_tests::ipv6_loopback_available() {
            let start_v6 = Instant::now();
            let (code_v6, _, stderr_v6, ret_v6) =
                crate::v07_net_epoll_tests::assert_tier0_eq_aot_io(
                    &nl_v6,
                    "v12_macos_non_listening_tcp_v6",
                    &[],
                    &[],
                    None,
                    None,
                )?;
            assert_eq!(code_v6, 0);
            assert!(stderr_v6.is_empty());
            assert_eq!(ret_v6, Some(-111));
            assert!(
                start_v6.elapsed() < Duration::from_secs(2),
                "IPv6 non-listening bound SysConnect stalled: {:?}",
                start_v6.elapsed()
            );
        }

        let start_rp = Instant::now();
        let (code_rp, _, stderr_rp, ret_rp) = crate::v07_net_epoll_tests::assert_tier0_eq_aot_io(
            &reuseport,
            "v12_macos_reuseport_sibling_listener",
            &[],
            &[],
            None,
            None,
        )?;
        assert_eq!(code_rp, 0);
        assert!(stderr_rp.is_empty());
        assert_eq!(ret_rp, Some(0));
        assert!(
            start_rp.elapsed() < Duration::from_secs(2),
            "SO_REUSEPORT sibling listener SysConnect stalled: {:?}",
            start_rp.elapsed()
        );
    }

    Ok(())
}
