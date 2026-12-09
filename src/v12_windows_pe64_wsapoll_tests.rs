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
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use crate::aot::{
    compile_ffi_bridge_worker_elf64_for_target, compile_shared_lib_elf64_bytes_for_target,
    compile_shared_lib_elf64_for_target, compile_to_elf64_bytes_for_target, AotError, AotTarget,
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

fn disassemble_pe64_with_mingw_objdump_intel(
    pe: &[u8],
    tag: &str,
    stop_text_bytes: Option<usize>,
) -> Result<Option<String>, String> {
    let has_mingw = Command::new("x86_64-w64-mingw32-objdump")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success());
    if !has_mingw {
        return Ok(None);
    }
    let dir = TempDirGuard::new("mingw_objdump")?;
    let pe_path = dir.path().join(format!("{tag}.bin"));
    fs::write(&pe_path, pe).map_err(|e| format!("write {tag}: {e}"))?;
    let mut cmd = Command::new("x86_64-w64-mingw32-objdump");
    cmd.args(["-d", "-M", "intel"]);
    if let Some(limit) = stop_text_bytes {
        let stop_va = crate::aot_windows::PE_EXE_IMAGE_BASE
            .saturating_add(u64::from(crate::aot_windows::PE_TEXT_RVA))
            .saturating_add(u64::try_from(limit).unwrap_or(0));
        cmd.arg(format!("--stop-address={stop_va:#x}"));
    }
    let out = cmd
        .arg(&pe_path)
        .output()
        .map_err(|e| format!("invoke x86_64-w64-mingw32-objdump for {tag}: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "x86_64-w64-mingw32-objdump failed on {tag}: {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    Ok(Some(String::from_utf8_lossy(&out.stdout).into_owned()))
}

fn pe64_text_vsize(bytes: &[u8]) -> Result<usize, String> {
    let rd_u32 = |off: usize| -> Option<u32> {
        let arr: [u8; 4] = bytes.get(off..off + 4)?.try_into().ok()?;
        Some(u32::from_le_bytes(arr))
    };
    let rd_u16 = |off: usize| -> Option<u16> {
        let arr: [u8; 2] = bytes.get(off..off + 2)?.try_into().ok()?;
        Some(u16::from_le_bytes(arr))
    };
    let lfanew = rd_u32(60).ok_or("missing e_lfanew")? as usize;
    let coff = lfanew + 4;
    let opt_size = usize::from(rd_u16(coff + 16).ok_or("missing opt_size")?);
    let first_sec = coff + 20 + opt_size;
    let vsize = rd_u32(first_sec + 8).ok_or("missing .text vsize")?;
    Ok(vsize as usize)
}

fn find_pe64_iat_call_offsets(
    bytes: &[u8],
    target_dll: &str,
    target_sym: &str,
) -> Result<Vec<usize>, String> {
    let rd_u16 = |off: usize| -> Option<u16> {
        let arr: [u8; 2] = bytes.get(off..off + 2)?.try_into().ok()?;
        Some(u16::from_le_bytes(arr))
    };
    let rd_u32 = |off: usize| -> Option<u32> {
        let arr: [u8; 4] = bytes.get(off..off + 4)?.try_into().ok()?;
        Some(u32::from_le_bytes(arr))
    };
    let rd_u64 = |off: usize| -> Option<u64> {
        let arr: [u8; 8] = bytes.get(off..off + 8)?.try_into().ok()?;
        Some(u64::from_le_bytes(arr))
    };

    let lfanew = rd_u32(60).ok_or("missing e_lfanew")? as usize;
    let coff = lfanew + 4;
    let num_sections = usize::from(rd_u16(coff + 2).ok_or("missing num_sections")?);
    let opt_size = usize::from(rd_u16(coff + 16).ok_or("missing opt_size")?);
    let opt = coff + 20;
    let imp_rva = rd_u32(opt + 112 + 8).ok_or("missing import dir rva")?;
    let sec_table = opt + opt_size;

    let mut sections: Vec<(u32, u32, u32, u32)> = Vec::with_capacity(num_sections);
    let mut text_sec: Option<(u32, usize, usize)> = None;
    for i in 0..num_sections {
        let off = sec_table + i * 40;
        let name = bytes.get(off..off + 8).ok_or("truncated section name")?;
        let vsize = rd_u32(off + 8).ok_or("missing vsize")?;
        let rva = rd_u32(off + 12).ok_or("missing rva")?;
        let raw_size = rd_u32(off + 16).ok_or("missing raw_size")?;
        let raw_off = rd_u32(off + 20).ok_or("missing raw_off")?;
        sections.push((rva, vsize.max(raw_size), raw_off, raw_size));
        if name.starts_with(b".text\0") {
            text_sec = Some((rva, raw_off as usize, vsize as usize));
        }
    }
    let rva_to_off = |rva: u32| -> Option<usize> {
        for &(srva, span, raw_off, raw_size) in &sections {
            if rva >= srva && rva < srva.saturating_add(span) {
                let delta = rva - srva;
                if delta < raw_size {
                    return Some((raw_off + delta) as usize);
                }
            }
        }
        None
    };
    let read_cstr = |off: usize| -> Option<String> {
        let tail = bytes.get(off..)?;
        let nul = tail.iter().position(|&b| b == 0)?;
        std::str::from_utf8(tail.get(..nul)?)
            .ok()
            .map(str::to_owned)
    };

    let imp_off = rva_to_off(imp_rva).ok_or("import dir unmapped")?;
    let mut target_iat_rva: Option<u32> = None;
    let mut d = 0usize;
    loop {
        let off = imp_off + d * 20;
        let ilt_rva = rd_u32(off).unwrap_or(0);
        let name_rva = rd_u32(off + 12).unwrap_or(0);
        let iat_rva = rd_u32(off + 16).unwrap_or(0);
        if ilt_rva == 0 && name_rva == 0 {
            break;
        }
        let dll = read_cstr(rva_to_off(name_rva).ok_or("dll name unmapped")?)
            .ok_or("invalid dll name")?;
        if dll.eq_ignore_ascii_case(target_dll) {
            let ilt_off = rva_to_off(ilt_rva).ok_or("ilt unmapped")?;
            let mut s = 0usize;
            loop {
                let v = rd_u64(ilt_off + s * 8).unwrap_or(0);
                if v == 0 {
                    break;
                }
                let hn_off = rva_to_off(u32::try_from(v).unwrap_or(0)).ok_or("hn unmapped")?;
                let sym = read_cstr(hn_off + 2).ok_or("invalid sym")?;
                if sym == target_sym {
                    target_iat_rva = Some(iat_rva + u32::try_from(s * 8).unwrap_or(0));
                    break;
                }
                s += 1;
            }
        }
        if target_iat_rva.is_some() {
            break;
        }
        d += 1;
    }

    let Some(iat_slot_rva) = target_iat_rva else {
        return Ok(Vec::new());
    };
    let (text_rva, text_off, text_vsize) = text_sec.ok_or("missing .text section")?;
    let text = bytes
        .get(text_off..text_off + text_vsize)
        .ok_or("truncated .text")?;
    let mut calls = Vec::new();
    for i in 0..text.len().saturating_sub(6) {
        if text.get(i..i + 2) == Some(&[0xFF, 0x15]) {
            if let Some(disp_bytes) = text.get(i + 2..i + 6) {
                if let Ok(arr) = <[u8; 4]>::try_from(disp_bytes) {
                    let disp = i64::from(i32::from_le_bytes(arr));
                    let next_rva = i64::from(text_rva) + i64::try_from(i + 6).unwrap_or(0);
                    if next_rva + disp == i64::from(iat_slot_rva) {
                        calls.push(i);
                    }
                }
            }
        }
    }
    Ok(calls)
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

/// Builds a multi-worker `SO_REUSEPORT` TCP + UDP + `EVENTFD` parity program exercising:
/// 1. Already-bound `SysBind` returning `-22` (`-EINVAL`) and mixed blocking/non-blocking
///    `SO_REUSEPORT` TCP sockets (verifying non-blocking duplicate returns `-11` `-EAGAIN`
///    and blocking sibling accepts + echoes cleanly after non-blocking duplicate closes).
/// 2. Multi-worker non-blocking `SO_REUSEPORT` TCP listener handoff after closing the bootstrap
///    listener, plus authoritative `EVENTFD` counter snapshot on `SysEpollWait(timeout = 0)`.
/// 3. UDP `SO_REUSEPORT` mixed blocking/non-blocking `SysBind` (non-blocking duplicate returns
///    `-11` `-EAGAIN`, blocking sibling receives datagram via `SysRecvFrom` after `SysSendTo`).
///
/// Deterministic output across Linux, macOS, Windows `Tier 0`, and `PE32+ AOT`: `117`.
fn build_v12_reuseport_tcp_udp_handoff_program() -> Result<RulProgram, String> {
    let rls = r#"
cap TASK|NET|DIVERGE
chan 0 cap=4 kind=i64
chan 1 cap=4 kind=i64
proof 1 rule=region_decl target=0 lo=0 hi=64 witness=u8:plain
proof 2 rule=region_decl target=1 lo=0 hi=64 witness=i64:plain
proof 3 rule=func_sig target=0 lo=2 hi=i64,i64 witness=i64
proof 4 rule=func_sig target=1 lo=0 hi=0 witness=i64
proof 5 rule=func_region_effect func=0 slot=0 pre=owned post=owned
proof 6 rule=func_region_effect func=0 slot=1 pre=owned post=owned
proof 7 rule=func_region_effect func=1 slot=0 pre=owned post=owned
proof 8 rule=func_region_effect func=1 slot=1 pre=owned post=owned

# fn 0: non-blocking SO_REUSEPORT TCP worker(port, stop_ev)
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
node $c17 = ConstI64 i64x1 const_i64=17
node $c32 = ConstI64 i64x1 const_i64=32
node $c127 = ConstI64 i64x1 const_i64=127
node $neg1 = ConstI64 i64x1 const_i64=-1
node $sock_nb = ConstI64 i64x1 const_i64=2049
node $rn0 = RegionNew u8x1 a=0 b=$c32
node $rn1 = RegionNew i64x1 a=1 b=$c16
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
node $ca_ww = CallArg i64x1 a=$c2 b=$neg1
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
node $cfd = SysAccept i64x1 a=$sk b=none c=none d=$z
node $bad_cfd = CmpLt maskx1 a=$cfd b=$z
node $if_cfd = If i64x1 a=$bad_cfd b=0
node $el_cfd = Else i64x1 a=0 b=0
node $nrd = SysRead i64x1 a=$cfd b=0 c=$c16 d=$c2
node $rb0u = RegionLoad u8x1 a=0 b=$c16
node $rb1u = RegionLoad u8x1 a=0 b=$c17
node $rb0 = Cast i64x1 a=$rb0u b=0
node $rb1 = Cast i64x1 a=$rb1u b=0
node $rsum = Add i64x1 a=$rb0 b=$rb1
node $wb0 = Add i64x1 a=$rb0 b=$c1
node $wb1 = Add i64x1 a=$rb1 b=$c1
node $wb0u = Cast u8x1 a=$wb0 b=0
node $wb1u = Cast u8x1 a=$wb1 b=0
node $st_w0 = RegionStore u8x1 a=0 b=$c16 c=$wb0u
node $st_w1 = RegionStore u8x1 a=0 b=$c17 c=$wb1u
node $nwr = SysWrite i64x1 a=$cfd b=0 c=$c16 d=$c2
node $cl_cfd = SysClose i64x1 a=$cfd b=0
node $fwd_sum = ChanSend i64x1 a=0 b=$rsum
node $end_cfd = End i64x1 a=0 b=0
node $niw = Add i64x1 a=$iw b=$c1
node $siw = LocalSet i64x1 a=2 b=$niw
node $bk_ev = Br i64x1 a=0 b=0
node $el_ev = End i64x1 a=0 b=0
node $eb_ev = End i64x1 a=0 b=0
node $bk_w = Br i64x1 a=0 b=0
node $el_w = End i64x1 a=0 b=0
node $eb_w = End i64x1 a=0 b=0
node $cl_epw = SysClose i64x1 a=$epw b=0
node $cl_sk = SysClose i64x1 a=$sk b=0
node $ret0 = Return i64x1 a=$rdy_val b=0
node $end0 = End i64x1 a=0 b=0

# fn 1: main
node $f1 = Func i64x1 a=1 b=0
node $zm = ConstI64 i64x1 const_i64=0
node $m1 = ConstI64 i64x1 const_i64=1
node $m2 = ConstI64 i64x1 const_i64=2
node $m3 = ConstI64 i64x1 const_i64=3
node $m4 = ConstI64 i64x1 const_i64=4
node $m5 = ConstI64 i64x1 const_i64=5
node $m6 = ConstI64 i64x1 const_i64=6
node $m7 = ConstI64 i64x1 const_i64=7
node $m8 = ConstI64 i64x1 const_i64=8
node $m10 = ConstI64 i64x1 const_i64=10
node $m16 = ConstI64 i64x1 const_i64=16
node $m17 = ConstI64 i64x1 const_i64=17
node $m18 = ConstI64 i64x1 const_i64=18
node $m19 = ConstI64 i64x1 const_i64=19
node $m20 = ConstI64 i64x1 const_i64=20
node $m21 = ConstI64 i64x1 const_i64=21
node $m22 = ConstI64 i64x1 const_i64=22
node $m23 = ConstI64 i64x1 const_i64=23
node $m32 = ConstI64 i64x1 const_i64=32
node $m33 = ConstI64 i64x1 const_i64=33
node $m44 = ConstI64 i64x1 const_i64=44
node $m127 = ConstI64 i64x1 const_i64=127
node $m1000 = ConstI64 i64x1 const_i64=1000
node $tcp_nb = ConstI64 i64x1 const_i64=2049
node $udp_nb = ConstI64 i64x1 const_i64=2050
node $rnm0 = RegionNew u8x1 a=0 b=$m32
node $rnm1 = RegionNew i64x1 a=1 b=$m16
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

# Part 1: Mixed blocking + non-blocking SO_REUSEPORT TCP + already-bound -EINVAL (-22)
node $blk_ls = SysSocket i64x1 a=$m2 b=$m1 c=$zm
node $bo1 = SysSetsockopt i64x1 a=$blk_ls b=$m3 c=$m1
node $bbd1 = SysBind i64x1 a=$blk_ls b=0 c=$zm d=$m16
node $bls1 = SysListen i64x1 a=$blk_ls b=$m16
node $gsn1 = SysGetsockname i64x1 a=$blk_ls b=0 c=$zm d=$m16
node $rebind_err = SysBind i64x1 a=$blk_ls b=0 c=$zm d=$m16
node $nb_ls = SysSocket i64x1 a=$m2 b=$tcp_nb c=$zm
node $nbo1 = SysSetsockopt i64x1 a=$nb_ls b=$m3 c=$m1
node $nb_bd = SysBind i64x1 a=$nb_ls b=0 c=$zm d=$m16
node $nb_ls_rc = SysListen i64x1 a=$nb_ls b=$m16
# Non-blocking duplicate with no pending connection must return -11 (-EAGAIN)
node $nb_acc_err = SysAccept i64x1 a=$nb_ls b=none c=none d=$zm
node $cl_nbls = SysClose i64x1 a=$nb_ls b=0
# Connect client synchronously so blocking sibling accepts and echoes [5, 7] -> [6, 8]
node $cli1 = SysSocket i64x1 a=$m2 b=$m1 c=$zm
node $cn1 = SysConnect i64x1 a=$cli1 b=0 c=$zm d=$m16
node $u5 = Cast u8x1 a=$m5 b=0
node $u7 = Cast u8x1 a=$m7 b=0
node $c1w0 = RegionStore u8x1 a=0 b=$m16 c=$u5
node $c1w1 = RegionStore u8x1 a=0 b=$m17 c=$u7
node $c1wr = SysWrite i64x1 a=$cli1 b=0 c=$m16 d=$m2
node $ep_b1 = SysEpollCreate i64x1 a=$zm b=0
node $ca_b1 = CallArg i64x1 a=$m1 b=$m1
node $ctl_b1 = SysEpollCtl i64x1 a=$ep_b1 b=$m1 c=$blk_ls
node $ca_wb1 = CallArg i64x1 a=$m1 b=$m1000
node $nw_b1 = SysEpollWait i64x1 a=$ep_b1 b=1 c=$zm
node $cl_epb1 = SysClose i64x1 a=$ep_b1 b=0
node $acc1 = SysAccept i64x1 a=$blk_ls b=none c=none d=$zm
node $m_rd1 = SysRead i64x1 a=$acc1 b=0 c=$m18 d=$m2
node $mb0u = RegionLoad u8x1 a=0 b=$m18
node $mb1u = RegionLoad u8x1 a=0 b=$m19
node $mb0 = Cast i64x1 a=$mb0u b=0
node $mb1 = Cast i64x1 a=$mb1u b=0
node $mw0 = Add i64x1 a=$mb0 b=$m1
node $mw1 = Add i64x1 a=$mb1 b=$m1
node $mw0u = Cast u8x1 a=$mw0 b=0
node $mw1u = Cast u8x1 a=$mw1 b=0
node $mst0 = RegionStore u8x1 a=0 b=$m18 c=$mw0u
node $mst1 = RegionStore u8x1 a=0 b=$m19 c=$mw1u
node $m_wr1 = SysWrite i64x1 a=$acc1 b=0 c=$m18 d=$m2
node $c1rd = SysRead i64x1 a=$cli1 b=0 c=$m16 d=$m2
node $ce0u = RegionLoad u8x1 a=0 b=$m16
node $ce1u = RegionLoad u8x1 a=0 b=$m17
node $ce0 = Cast i64x1 a=$ce0u b=0
node $ce1 = Cast i64x1 a=$ce1u b=0
node $mix_sum = Add i64x1 a=$ce0 b=$ce1
node $cl_acc1 = SysClose i64x1 a=$acc1 b=0
node $cl_cli1 = SysClose i64x1 a=$cli1 b=0
node $cl_blkls = SysClose i64x1 a=$blk_ls b=0

# Part 2: Multi-worker SO_REUSEPORT TCP handoff + bootstrap close + EVENTFD timeout=0 snapshot
node $rst2 = RegionStore u8x1 a=0 b=$m2 c=$um0
node $rst3 = RegionStore u8x1 a=0 b=$m3 c=$um0
node $lsock = SysSocket i64x1 a=$m2 b=$m1 c=$zm
node $lo1 = SysSetsockopt i64x1 a=$lsock b=$m1 c=$m1
node $lo3 = SysSetsockopt i64x1 a=$lsock b=$m3 c=$m1
node $lbd = SysBind i64x1 a=$lsock b=0 c=$zm d=$m16
node $lls = SysListen i64x1 a=$lsock b=$m16
node $gsn2 = SysGetsockname i64x1 a=$lsock b=0 c=$zm d=$m16
node $p2hi_u = RegionLoad u8x1 a=0 b=$m2
node $p2lo_u = RegionLoad u8x1 a=0 b=$m3
node $p2hi = Cast i64x1 a=$p2hi_u b=0
node $p2lo = Cast i64x1 a=$p2lo_u b=0
node $p2hi_s = Shl i64x1 a=$p2hi b=$m8
node $port2 = BitOr i64x1 a=$p2hi_s b=$p2lo
node $stop_ev = SysEventfd i64x1 a=$zm b=$zm
node $rw0 = TaskSpawn i64x1 a=0 b=$port2 c=$stop_ev
node $rw1 = TaskSpawn i64x1 a=0 b=$port2 c=$stop_ev
node $rdy0_rc = ChanRecv i64x1 a=1 b=0
node $rdy0 = ChanRecvVal i64x1 a=0 b=0
node $rdy1_rc = ChanRecv i64x1 a=1 b=0
node $rdy1 = ChanRecvVal i64x1 a=0 b=0
node $cl_lsock = SysClose i64x1 a=$lsock b=0
node $cli2 = SysSocket i64x1 a=$m2 b=$m1 c=$zm
node $cn2 = SysConnect i64x1 a=$cli2 b=0 c=$zm d=$m16
node $u10 = Cast u8x1 a=$m10 b=0
node $u20 = Cast u8x1 a=$m20 b=0
node $w20 = RegionStore u8x1 a=0 b=$m16 c=$u10
node $w21 = RegionStore u8x1 a=0 b=$m17 c=$u20
node $cw2 = SysWrite i64x1 a=$cli2 b=0 c=$m16 d=$m2
node $cr2 = SysRead i64x1 a=$cli2 b=0 c=$m16 d=$m2
node $e20u = RegionLoad u8x1 a=0 b=$m16
node $e21u = RegionLoad u8x1 a=0 b=$m17
node $e20 = Cast i64x1 a=$e20u b=0
node $e21 = Cast i64x1 a=$e21u b=0
node $echo_sum = Add i64x1 a=$e20 b=$e21
node $cl_cli2 = SysClose i64x1 a=$cli2 b=0
node $wsum_rc = ChanRecv i64x1 a=0 b=0
node $w_sum = ChanRecvVal i64x1 a=0 b=0
# Signal stop_ev (write 8-byte u64 = 1) and immediately probe with SysEpollWait(timeout = 0)
node $z16 = RegionStore u8x1 a=0 b=$m16 c=$um1
node $z17 = RegionStore u8x1 a=0 b=$m17 c=$um0
node $z18 = RegionStore u8x1 a=0 b=$m18 c=$um0
node $z19 = RegionStore u8x1 a=0 b=$m19 c=$um0
node $z20 = RegionStore u8x1 a=0 b=$m20 c=$um0
node $z21 = RegionStore u8x1 a=0 b=$m21 c=$um0
node $z22 = RegionStore u8x1 a=0 b=$m22 c=$um0
node $z23 = RegionStore u8x1 a=0 b=$m23 c=$um0
node $wr_stop = SysWrite i64x1 a=$stop_ev b=0 c=$m16 d=$m8
node $ep_p = SysEpollCreate i64x1 a=$zm b=0
node $ca_p = CallArg i64x1 a=$m1 b=$m7
node $ctl_p = SysEpollCtl i64x1 a=$ep_p b=$m1 c=$stop_ev
node $ca_pw = CallArg i64x1 a=$m1 b=$zm
node $efd_n = SysEpollWait i64x1 a=$ep_p b=1 c=$zm
node $efd_ev = RegionLoad i64x1 a=1 b=$zm
node $cl_epp = SysClose i64x1 a=$ep_p b=0
node $rw0_r = TaskJoin i64x1 a=$rw0 b=0
node $rw1_r = TaskJoin i64x1 a=$rw1 b=0
node $cl_sev = SysClose i64x1 a=$stop_ev b=0

# Part 3: UDP SO_REUSEPORT mixed blocking/non-blocking bind + SysSendTo/SysRecvFrom
node $urst2 = RegionStore u8x1 a=0 b=$m2 c=$um0
node $urst3 = RegionStore u8x1 a=0 b=$m3 c=$um0
node $u0 = SysSocket i64x1 a=$m2 b=$m2 c=$zm
node $u0o = SysSetsockopt i64x1 a=$u0 b=$m3 c=$m1
node $ub0 = SysBind i64x1 a=$u0 b=0 c=$zm d=$m16
node $ugsn = SysGetsockname i64x1 a=$u0 b=0 c=$zm d=$m16
node $u1 = SysSocket i64x1 a=$m2 b=$udp_nb c=$zm
node $u1o = SysSetsockopt i64x1 a=$u1 b=$m3 c=$m1
node $ub1 = SysBind i64x1 a=$u1 b=0 c=$zm d=$m16
# Non-blocking duplicate UDP socket with no datagram must return -11 (-EAGAIN)
node $ca_rf_nb = CallArg i64x1 a=none b=none c=none
node $u1_err = SysRecvFrom i64x1 a=$u1 b=0 c=$m16 d=$m2
node $cl_u1 = SysClose i64x1 a=$u1 b=0
node $u33 = Cast u8x1 a=$m33 b=0
node $u44 = Cast u8x1 a=$m44 b=0
node $uw0 = RegionStore u8x1 a=0 b=$m16 c=$u33
node $uw1 = RegionStore u8x1 a=0 b=$m17 c=$u44
node $usnd = SysSocket i64x1 a=$m2 b=$m2 c=$zm
node $ca_st = CallArg i64x1 a=0 b=$zm c=$m16
node $udp_sent = SysSendTo i64x1 a=$usnd b=0 c=$m16 d=$m2
node $ep_u0 = SysEpollCreate i64x1 a=$zm b=0
node $ca_u0 = CallArg i64x1 a=$m1 b=$m1
node $ctl_u0 = SysEpollCtl i64x1 a=$ep_u0 b=$m1 c=$u0
node $ca_wu0 = CallArg i64x1 a=$m1 b=$m1000
node $nw_u0 = SysEpollWait i64x1 a=$ep_u0 b=1 c=$zm
node $cl_epu0 = SysClose i64x1 a=$ep_u0 b=0
node $ca_rf = CallArg i64x1 a=none b=none c=none
node $urf = SysRecvFrom i64x1 a=$u0 b=0 c=$m18 d=$m2
node $ub0r = RegionLoad u8x1 a=0 b=$m18
node $ub1r = RegionLoad u8x1 a=0 b=$m19
node $uv0 = Cast i64x1 a=$ub0r b=0
node $uv1 = Cast i64x1 a=$ub1r b=0
node $udp_sum = Add i64x1 a=$uv0 b=$uv1
node $cl_usnd = SysClose i64x1 a=$usnd b=0
node $cl_u0 = SysClose i64x1 a=$u0 b=0

# Total = -22 + 0 + (-11) + 14 + 1 + 1 + 32 + 30 + 1 + 1 + 1 + 1 + 0 + 0 + (-11) + 77 + 2 = 117
node $s0 = Add i64x1 a=$rebind_err b=$nb_bd
node $s0b = Add i64x1 a=$s0 b=$nb_acc_err
node $s1 = Add i64x1 a=$s0b b=$mix_sum
node $s2 = Add i64x1 a=$s1 b=$rdy0
node $s3 = Add i64x1 a=$s2 b=$rdy1
node $s4 = Add i64x1 a=$s3 b=$echo_sum
node $s5 = Add i64x1 a=$s4 b=$w_sum
node $s6 = Add i64x1 a=$s5 b=$efd_n
node $s7 = Add i64x1 a=$s6 b=$efd_ev
node $s8 = Add i64x1 a=$s7 b=$rw0_r
node $s9 = Add i64x1 a=$s8 b=$rw1_r
node $s10 = Add i64x1 a=$s9 b=$ub0
node $s11 = Add i64x1 a=$s10 b=$ub1
node $s11b = Add i64x1 a=$s11 b=$u1_err
node $s12 = Add i64x1 a=$s11b b=$udp_sum
node $tot = Add i64x1 a=$s12 b=$udp_sent
node $ret1 = Return i64x1 a=$tot b=0
node $end1 = End i64x1 a=0 b=0
output $f1
"#;
    assemble_rls(rls).map_err(|e| format!("assemble reuseport tcp+udp handoff: {e}"))
}

/// Companion `SO_REUSEPORT` regression program testing the reverse bind ordering
/// (`non-blocking first -> blocking second`) for both TCP and UDP:
/// - TCP: binds non-blocking `$nb_ls` first, listens, binds blocking `$blk_ls` second, listens
///   (verifying duplicate `SysListen` succeeds on shared `ReusePortGroup`), probes `$blk_ls` with
///   `SysEpollWait(timeout = 0)`, verifies `$nb_ls` still returns `-11` (`-EAGAIN`), closes the
///   first-bound `$nb_ls` (verifying `ReusePortGroup` refcount handoff), connects synchronously,
///   accepts on `$blk_ls`, and echoes `[9, 11] -> [10, 12]` (`22`).
/// - UDP: binds non-blocking `$u_nb` first, binds blocking `$u_blk` second, probes `$u_blk` with
///   `SysEpollWait(timeout = 0)`, verifies `$u_nb` still returns `-11` (`-EAGAIN`), closes `$u_nb`,
///   sends `[21, 23]` (`2`), and receives on `$u_blk` (`44`).
///
/// Deterministic output across Linux, macOS, Windows `Tier 0`, and `PE32+ AOT`: `46`.
fn build_v12_reuseport_nonblocking_first_program() -> Result<RulProgram, String> {
    let rls = r#"
cap NET
proof 1 rule=region_decl target=0 lo=0 hi=64 witness=u8:plain
proof 2 rule=region_decl target=1 lo=0 hi=64 witness=i64:plain
proof 3 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 4 rule=func_region_effect func=0 slot=0 pre=owned post=owned
proof 5 rule=func_region_effect func=0 slot=1 pre=owned post=owned

node $f0 = Func i64x1 a=0 b=0
node $z = ConstI64 i64x1 const_i64=0
node $c1 = ConstI64 i64x1 const_i64=1
node $c2 = ConstI64 i64x1 const_i64=2
node $c3 = ConstI64 i64x1 const_i64=3
node $c4 = ConstI64 i64x1 const_i64=4
node $c5 = ConstI64 i64x1 const_i64=5
node $c6 = ConstI64 i64x1 const_i64=6
node $c7 = ConstI64 i64x1 const_i64=7
node $c9 = ConstI64 i64x1 const_i64=9
node $c11 = ConstI64 i64x1 const_i64=11
node $c16 = ConstI64 i64x1 const_i64=16
node $c17 = ConstI64 i64x1 const_i64=17
node $c18 = ConstI64 i64x1 const_i64=18
node $c19 = ConstI64 i64x1 const_i64=19
node $c21 = ConstI64 i64x1 const_i64=21
node $c23 = ConstI64 i64x1 const_i64=23
node $c32 = ConstI64 i64x1 const_i64=32
node $c127 = ConstI64 i64x1 const_i64=127
node $c1000 = ConstI64 i64x1 const_i64=1000
node $tcp_nb = ConstI64 i64x1 const_i64=2049
node $udp_nb = ConstI64 i64x1 const_i64=2050
node $rn0 = RegionNew u8x1 a=0 b=$c32
node $rn1 = RegionNew i64x1 a=1 b=$c16
node $u0 = Cast u8x1 a=$z b=0
node $u1 = Cast u8x1 a=$c1 b=0
node $u2 = Cast u8x1 a=$c2 b=0
node $u127 = Cast u8x1 a=$c127 b=0
node $sa0 = RegionStore u8x1 a=0 b=$z c=$u2
node $sa1 = RegionStore u8x1 a=0 b=$c1 c=$u0
node $sa2 = RegionStore u8x1 a=0 b=$c2 c=$u0
node $sa3 = RegionStore u8x1 a=0 b=$c3 c=$u0
node $sa4 = RegionStore u8x1 a=0 b=$c4 c=$u127
node $sa5 = RegionStore u8x1 a=0 b=$c5 c=$u0
node $sa6 = RegionStore u8x1 a=0 b=$c6 c=$u0
node $sa7 = RegionStore u8x1 a=0 b=$c7 c=$u1

# TCP: non-blocking first -> blocking second
node $nb_ls = SysSocket i64x1 a=$c2 b=$tcp_nb c=$z
node $nbo = SysSetsockopt i64x1 a=$nb_ls b=$c3 c=$c1
node $nb_bd = SysBind i64x1 a=$nb_ls b=0 c=$z d=$c16
node $nb_l = SysListen i64x1 a=$nb_ls b=$c16
node $gsn1 = SysGetsockname i64x1 a=$nb_ls b=0 c=$z d=$c16
node $blk_ls = SysSocket i64x1 a=$c2 b=$c1 c=$z
node $blko = SysSetsockopt i64x1 a=$blk_ls b=$c3 c=$c1
node $blk_bd = SysBind i64x1 a=$blk_ls b=0 c=$z d=$c16
node $blk_l = SysListen i64x1 a=$blk_ls b=$c16
node $ep_t = SysEpollCreate i64x1 a=$z b=0
node $ca_t = CallArg i64x1 a=$c1 b=$c1
node $ctl_t = SysEpollCtl i64x1 a=$ep_t b=$c1 c=$blk_ls
node $ca_wt = CallArg i64x1 a=$c1 b=$z
node $ep_t_n = SysEpollWait i64x1 a=$ep_t b=1 c=$z
node $cl_ept = SysClose i64x1 a=$ep_t b=0
node $nb_acc_err = SysAccept i64x1 a=$nb_ls b=none c=none d=$z
node $cl_nbls = SysClose i64x1 a=$nb_ls b=0
node $cli = SysSocket i64x1 a=$c2 b=$c1 c=$z
node $cn = SysConnect i64x1 a=$cli b=0 c=$z d=$c16
node $u9 = Cast u8x1 a=$c9 b=0
node $u11 = Cast u8x1 a=$c11 b=0
node $cw0 = RegionStore u8x1 a=0 b=$c16 c=$u9
node $cw1 = RegionStore u8x1 a=0 b=$c17 c=$u11
node $cwr = SysWrite i64x1 a=$cli b=0 c=$c16 d=$c2
node $acc = SysAccept i64x1 a=$blk_ls b=none c=none d=$z
node $ard = SysRead i64x1 a=$acc b=0 c=$c18 d=$c2
node $ab0u = RegionLoad u8x1 a=0 b=$c18
node $ab1u = RegionLoad u8x1 a=0 b=$c19
node $ab0 = Cast i64x1 a=$ab0u b=0
node $ab1 = Cast i64x1 a=$ab1u b=0
node $aw0 = Add i64x1 a=$ab0 b=$c1
node $aw1 = Add i64x1 a=$ab1 b=$c1
node $aw0u = Cast u8x1 a=$aw0 b=0
node $aw1u = Cast u8x1 a=$aw1 b=0
node $as0 = RegionStore u8x1 a=0 b=$c18 c=$aw0u
node $as1 = RegionStore u8x1 a=0 b=$c19 c=$aw1u
node $awr = SysWrite i64x1 a=$acc b=0 c=$c18 d=$c2
node $crd = SysRead i64x1 a=$cli b=0 c=$c16 d=$c2
node $ce0u = RegionLoad u8x1 a=0 b=$c16
node $ce1u = RegionLoad u8x1 a=0 b=$c17
node $ce0 = Cast i64x1 a=$ce0u b=0
node $ce1 = Cast i64x1 a=$ce1u b=0
node $tcp_sum = Add i64x1 a=$ce0 b=$ce1
node $cl_acc = SysClose i64x1 a=$acc b=0
node $cl_cli = SysClose i64x1 a=$cli b=0
node $cl_blkls = SysClose i64x1 a=$blk_ls b=0

# UDP: non-blocking first -> blocking second
node $rst2 = RegionStore u8x1 a=0 b=$c2 c=$u0
node $rst3 = RegionStore u8x1 a=0 b=$c3 c=$u0
node $unb = SysSocket i64x1 a=$c2 b=$udp_nb c=$z
node $unbo = SysSetsockopt i64x1 a=$unb b=$c3 c=$c1
node $unb_bd = SysBind i64x1 a=$unb b=0 c=$z d=$c16
node $ugsn = SysGetsockname i64x1 a=$unb b=0 c=$z d=$c16
node $ublk = SysSocket i64x1 a=$c2 b=$c2 c=$z
node $ublko = SysSetsockopt i64x1 a=$ublk b=$c3 c=$c1
node $ublk_bd = SysBind i64x1 a=$ublk b=0 c=$z d=$c16
node $ep_u = SysEpollCreate i64x1 a=$z b=0
node $ca_u = CallArg i64x1 a=$c1 b=$c1
node $ctl_u = SysEpollCtl i64x1 a=$ep_u b=$c1 c=$ublk
node $ca_wu = CallArg i64x1 a=$c1 b=$z
node $ep_u_n = SysEpollWait i64x1 a=$ep_u b=1 c=$z
node $cl_epu = SysClose i64x1 a=$ep_u b=0
node $ca_rnb = CallArg i64x1 a=none b=none c=none
node $unb_err = SysRecvFrom i64x1 a=$unb b=0 c=$c16 d=$c2
node $cl_unb = SysClose i64x1 a=$unb b=0
node $u21 = Cast u8x1 a=$c21 b=0
node $u23 = Cast u8x1 a=$c23 b=0
node $uw0 = RegionStore u8x1 a=0 b=$c16 c=$u21
node $uw1 = RegionStore u8x1 a=0 b=$c17 c=$u23
node $usnd = SysSocket i64x1 a=$c2 b=$c2 c=$z
node $ca_st = CallArg i64x1 a=0 b=$z c=$c16
node $udp_sent = SysSendTo i64x1 a=$usnd b=0 c=$c16 d=$c2
node $ep_u2 = SysEpollCreate i64x1 a=$z b=0
node $ca_u2 = CallArg i64x1 a=$c1 b=$c1
node $ctl_u2 = SysEpollCtl i64x1 a=$ep_u2 b=$c1 c=$ublk
node $ca_wu2 = CallArg i64x1 a=$c1 b=$c1000
node $nw_u2 = SysEpollWait i64x1 a=$ep_u2 b=1 c=$z
node $cl_epu2 = SysClose i64x1 a=$ep_u2 b=0
node $ca_rf = CallArg i64x1 a=none b=none c=none
node $urf = SysRecvFrom i64x1 a=$ublk b=0 c=$c18 d=$c2
node $ub0r = RegionLoad u8x1 a=0 b=$c18
node $ub1r = RegionLoad u8x1 a=0 b=$c19
node $uv0 = Cast i64x1 a=$ub0r b=0
node $uv1 = Cast i64x1 a=$ub1r b=0
node $udp_sum = Add i64x1 a=$uv0 b=$uv1
node $cl_usnd = SysClose i64x1 a=$usnd b=0
node $cl_ublk = SysClose i64x1 a=$ublk b=0

# Total = 0 + 0 + 0 + 0 + 0 + (-11) + 22 + 0 + 0 + 0 + (-11) + 2 + 44 = 46
node $s0 = Add i64x1 a=$nb_bd b=$nb_l
node $s1 = Add i64x1 a=$s0 b=$blk_bd
node $s2 = Add i64x1 a=$s1 b=$blk_l
node $s3 = Add i64x1 a=$s2 b=$ep_t_n
node $s4 = Add i64x1 a=$s3 b=$nb_acc_err
node $s5 = Add i64x1 a=$s4 b=$tcp_sum
node $s6 = Add i64x1 a=$s5 b=$unb_bd
node $s7 = Add i64x1 a=$s6 b=$ublk_bd
node $s8 = Add i64x1 a=$s7 b=$ep_u_n
node $s9 = Add i64x1 a=$s8 b=$unb_err
node $s10 = Add i64x1 a=$s9 b=$udp_sent
node $tot = Add i64x1 a=$s10 b=$udp_sum
node $ret = Return i64x1 a=$tot b=0
node $end = End i64x1 a=0 b=0
output $f0
"#;
    assemble_rls(rls).map_err(|e| format!("assemble reuseport nonblocking-first: {e}"))
}

/// Executes a compiled binary under a bounded wall-clock watchdog (`try_wait` loop killing the
/// child process on timeout) so socket/epoll regressions never hang CI indefinitely.
fn run_exe_with_watchdog(
    exe: &Path,
    timeout_secs: u64,
    label: &str,
) -> Result<(i32, Vec<u8>, Vec<u8>), String> {
    let mut attempt = 0u32;
    let mut child = loop {
        let mut cmd = Command::new(exe);
        cmd.stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        match cmd.spawn() {
            Ok(c) => break c,
            Err(e) if e.raw_os_error() == Some(26) && attempt < 200 => {
                attempt += 1;
                std::thread::sleep(Duration::from_micros(250));
            }
            Err(e) => return Err(format!("spawn {label} ({}): {e}", exe.display())),
        }
    };
    let deadline = Instant::now() + Duration::from_secs(timeout_secs);
    loop {
        match child.try_wait() {
            Ok(Some(_status)) => {
                let output = child
                    .wait_with_output()
                    .map_err(|e| format!("collect output for {label}: {e}"))?;
                let code = output.status.code().unwrap_or(-1);
                return Ok((code, output.stdout, output.stderr));
            }
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(format!(
                        "watchdog timeout ({timeout_secs}s) running {label} ({})",
                        exe.display()
                    ));
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("try_wait {label}: {e}"));
            }
        }
    }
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
    assert!(
        wsa_pe
            .windows(6)
            .any(|w| w == [0x41, 0xB8, 0x05, 0x00, 0x00, 0x00]),
        "Windows SysRead(eventfd) must bound blocking WSAPoll to 5 ms slices (`mov r8d, 5`)"
    );
    assert!(
        wsa_pe
            .windows(12)
            .any(|w| w == [0xB8, 0x05, 0x00, 0x00, 0x00, 0x48, 0x39, 0xC2, 0x48, 0x0F, 0x47, 0xD0]),
        "Windows SysEpollWait must bound positive timeout WSAPoll slices to min(remaining, 5 ms)"
    );
    assert!(
        !wsa_pe
            .windows(6)
            .any(|w| w == [0x41, 0xB8, 0xFF, 0xFF, 0xFF, 0xFF]),
        "Windows SysEpollWait and SysRead(eventfd) must never pass INFINITE (-1) to WSAPoll"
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
        // On Unix, POSIX `O_RDONLY|O_APPEND` on a directory (bit 8 = 0x100) may succeed; on macOS
        // (Darwin XNU), `O_RDONLY|O_CREAT` on an existing directory (bit 6 = 0x40) also ignores
        // `O_CREAT` and opens the directory rather than returning `-EISDIR`.
        let expected_unix_mask: u64 = if cfg!(target_os = "macos") {
            0x3EBF
        } else {
            0x3EFF
        };
        assert_eq!(
            t0_openat_host_bits & expected_unix_mask,
            expected_unix_mask,
            "Unix Tier 0 openat edge sanity checks (mask {expected_unix_mask:#x}) must pass, got {t0_openat_host_bits:#x}"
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

#[test]
fn v12_windows_reuseport_tcp_udp_pe64_structure_imports_and_host_parity() -> Result<(), String> {
    let rp_prog = build_v12_reuseport_tcp_udp_handoff_program()?;
    let (rp_pe, rp_rep) = compile_to_elf64_bytes_for_target(&rp_prog, AotTarget::X86_64Windows)
        .map_err(|e| format!("compile reuseport TCP+UDP PE32+: {e}"))?;
    assert_eq!(rp_rep.target, AotTarget::X86_64Windows);
    validate_pe64_image(&rp_pe, false, "reuseport_tcp_udp_handoff")?;

    let imps = list_pe64_imports(&rp_pe)?;
    for (dll, sym) in [
        ("ws2_32.dll", "WSAPoll"),
        ("ws2_32.dll", "ioctlsocket"),
        ("ws2_32.dll", "bind"),
        ("ws2_32.dll", "listen"),
        ("api-ms-win-core-synch-l1-2-0.dll", "WaitOnAddress"),
        ("kernel32.dll", "CreateThread"),
    ] {
        assert!(
            imps.iter()
                .any(|(d, s)| d.eq_ignore_ascii_case(dll) && s == sym),
            "expected ({dll}, {sym}) in reuseport TCP+UDP PE32+ imports, got {imps:?}"
        );
    }

    if let Some(asm) = disassemble_pe64_with_llvm_objdump(&rp_pe, "reuseport_tcp_udp")? {
        for line in asm.lines() {
            let trimmed = line.trim();
            assert!(
                !trimmed.ends_with("\tsyscall")
                    && !trimmed.contains("\tsyscall\t")
                    && !trimmed.contains(" syscall"),
                "reuseport_tcp_udp emitted forbidden Linux `syscall` instruction: {line}"
            );
            assert!(
                !trimmed.contains("<unknown>"),
                "reuseport_tcp_udp emitted undecodable x86_64 instruction: {line}"
            );
        }
    }
    if let Some(asm) =
        disassemble_pe64_with_mingw_objdump_intel(&rp_pe, "reuseport_tcp_udp_mingw", None)?
    {
        for line in asm.lines() {
            let trimmed = line.trim();
            assert!(
                !trimmed.contains("(bad)"),
                "reuseport_tcp_udp mingw objdump reported undecodable instruction: {line}"
            );
            assert!(
                !trimmed.ends_with("\tsyscall")
                    && !trimmed.contains("\tsyscall\t")
                    && !trimmed.contains(" syscall"),
                "reuseport_tcp_udp mingw objdump reported forbidden Linux syscall: {line}"
            );
        }
    }

    // Verify deterministic execution parity on host Tier 0 == host AOT (`117`).
    let t0 =
        crate::engine::execute_tier0_with_io(&rp_prog, &[], &crate::engine::Tier0IoEnv::default())
            .map_err(|e| format!("host Tier 0 reuseport TCP+UDP: {e}"))?;
    let t0_bits = t0
        .report
        .as_ref()
        .and_then(|r| r.output.as_typed_scalar())
        .ok_or_else(|| "missing host Tier 0 reuseport TCP+UDP scalar".to_owned())?
        .bits;
    assert_eq!(
        t0_bits, 117,
        "host Tier 0 reuseport TCP+UDP handoff must return 117, got {t0_bits}"
    );
    let dir = TempDirGuard::new("rp_host")?;
    let exe = dir.path().join(format!(
        "rp_host{}",
        if AotTarget::host().is_pe() {
            ".exe"
        } else {
            ""
        }
    ));
    crate::aot::compile_rl_to_executable_for_target(&rp_prog, &exe, AotTarget::host())
        .map_err(|e| format!("compile reuseport TCP+UDP host exe: {e}"))?;
    for round in 0..8 {
        let (exit_code, stdout, stderr) =
            run_exe_with_watchdog(&exe, 20, &format!("rp_host round {round}"))?;
        assert_eq!(
            exit_code,
            0,
            "host AOT reuseport TCP+UDP handoff round {round} exited non-zero ({exit_code}): stderr={}",
            String::from_utf8_lossy(&stderr)
        );
        let aot_bytes: [u8; 8] = stdout
            .as_slice()
            .try_into()
            .map_err(|_e| format!("expected 8-byte reuseport TCP+UDP stdout (round {round})"))?;
        assert_eq!(
            u64::from_le_bytes(aot_bytes),
            t0_bits,
            "host AOT reuseport TCP+UDP handoff round {round} must equal Tier 0 (117)"
        );
    }

    // Companion check: reverse bind ordering (non-blocking first -> blocking second) for TCP + UDP (`46`).
    let nb_first_prog = build_v12_reuseport_nonblocking_first_program()?;
    let (nbf_pe, nbf_rep) =
        compile_to_elf64_bytes_for_target(&nb_first_prog, AotTarget::X86_64Windows)
            .map_err(|e| format!("compile reuseport nonblocking-first PE32+: {e}"))?;
    assert_eq!(nbf_rep.target, AotTarget::X86_64Windows);
    validate_pe64_image(&nbf_pe, false, "reuseport_nonblocking_first")?;
    let t0_nbf = crate::engine::execute_tier0_with_io(
        &nb_first_prog,
        &[],
        &crate::engine::Tier0IoEnv::default(),
    )
    .map_err(|e| format!("host Tier 0 reuseport nonblocking-first: {e}"))?;
    let t0_nbf_bits = t0_nbf
        .report
        .as_ref()
        .and_then(|r| r.output.as_typed_scalar())
        .ok_or_else(|| "missing host Tier 0 reuseport nonblocking-first scalar".to_owned())?
        .bits;
    assert_eq!(
        t0_nbf_bits, 46,
        "host Tier 0 reuseport nonblocking-first must return 46, got {t0_nbf_bits}"
    );
    let nbf_exe = dir.path().join(format!(
        "rp_nbf_host{}",
        if AotTarget::host().is_pe() {
            ".exe"
        } else {
            ""
        }
    ));
    crate::aot::compile_rl_to_executable_for_target(&nb_first_prog, &nbf_exe, AotTarget::host())
        .map_err(|e| format!("compile reuseport nonblocking-first host exe: {e}"))?;
    for round in 0..4 {
        let (exit_code, stdout, stderr) =
            run_exe_with_watchdog(&nbf_exe, 20, &format!("rp_nbf_host round {round}"))?;
        assert_eq!(
            exit_code,
            0,
            "host AOT reuseport nonblocking-first round {round} exited non-zero ({exit_code}): stderr={}",
            String::from_utf8_lossy(&stderr)
        );
        let aot_bytes: [u8; 8] = stdout.as_slice().try_into().map_err(|_e| {
            format!("expected 8-byte reuseport nonblocking-first stdout (round {round})")
        })?;
        assert_eq!(
            u64::from_le_bytes(aot_bytes),
            t0_nbf_bits,
            "host AOT reuseport nonblocking-first round {round} must equal Tier 0 (46)"
        );
    }

    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies all PR #64 cross-OS CI & security findings: sqlite3_initialize imports, hardened bridge worker, SysRead/SysWrite cap-before-VFD order, and SysOpenAt GetFileAttributesExW-before-CreateFileW order"
)]
fn v12_windows_pr64_ci_and_security_regression_checks() -> Result<(), String> {
    // 1. `compile_windows_x86_64_ffi_bridge_worker_pe64`:
    //    - Imports `setsockopt` from `ws2_32.dll` (SO_EXCLUSIVEADDRUSE + SO_RCVTIMEO).
    //    - Imports `sqlite3_initialize` from `sqlite3.dll` when `ffi_meta` references `libsqlite3.so.0`.
    //    - Does NOT import `sqlite3.dll` when `ffi_meta` only references `libc.so.6`.
    let sql_prog = link_sqlite_service()?;
    let sql_ffi_meta = FfiMetadata::from_bytes(&sql_prog.ffi_meta)
        .map_err(|e| format!("decode sqlite_service FfiMetadata: {e}"))?;
    let sql_bridge_pe =
        crate::aot_windows::compile_windows_x86_64_ffi_bridge_worker_pe64(&sql_ffi_meta)
            .map_err(|e| format!("compile sqlite bridge PE: {e}"))?;
    validate_pe64_image(&sql_bridge_pe, false, "sqlite_bridge_pe")?;
    let sql_bridge_imps = list_pe64_imports(&sql_bridge_pe)?;
    assert!(
        sql_bridge_imps
            .iter()
            .any(|(d, s)| d.eq_ignore_ascii_case("ws2_32.dll") && s == "setsockopt"),
        "hardened bridge worker must import ws2_32.dll!setsockopt: {sql_bridge_imps:?}"
    );
    assert!(
        sql_bridge_imps
            .iter()
            .any(|(d, s)| d.eq_ignore_ascii_case("sqlite3.dll") && s == "sqlite3_initialize"),
        "sqlite bridge worker must import sqlite3.dll!sqlite3_initialize: {sql_bridge_imps:?}"
    );
    // Verify hardened bridge machine-code invariants: SO_EXCLUSIVEADDRUSE (-5), SO_RCVTIMEO (0x1006, 2000ms),
    // atomic slot cap (`lock xadd` + `cmp eax, 64`), and `lock dec` on both reject and thread-exit paths.
    assert!(
        sql_bridge_pe
            .windows(6)
            .any(|w| w == [0x41, 0xB8, 0xFB, 0xFF, 0xFF, 0xFF]),
        "bridge worker must pass SO_EXCLUSIVEADDRUSE (-5) to setsockopt before bind"
    );
    assert!(
        sql_bridge_pe
            .windows(6)
            .any(|w| w == [0x41, 0xB8, 0x06, 0x10, 0x00, 0x00])
            && sql_bridge_pe.windows(4).any(|w| w == 2000u32.to_le_bytes()),
        "bridge worker must set SO_RCVTIMEO = 2000ms on accepted sockets before auth"
    );
    assert!(
        sql_bridge_pe
            .windows(4)
            .any(|w| w == [0xF0, 0x0F, 0xC1, 0x05])
            && sql_bridge_pe.windows(3).any(|w| w == [0x83, 0xF8, 64]),
        "bridge worker must enforce 64-connection cap via `lock xadd` + `cmp eax, 64`"
    );
    assert!(
        sql_bridge_pe
            .windows(3)
            .filter(|w| *w == [0xF0, 0xFF, 0x0D])
            .count()
            >= 2,
        "bridge worker must execute `lock dec` on both reject and worker-thread cleanup paths"
    );

    let libc_only_meta = FfiMetadata {
        libs: vec!["libc.so.6".to_owned()],
        imports: vec![FfiImport {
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
            import_flags: 0,
            sym: "strlen".to_owned(),
        }],
    };
    let libc_bridge_pe =
        crate::aot_windows::compile_windows_x86_64_ffi_bridge_worker_pe64(&libc_only_meta)
            .map_err(|e| format!("compile libc-only bridge PE: {e}"))?;
    validate_pe64_image(&libc_bridge_pe, false, "libc_bridge_pe")?;
    let libc_bridge_imps = list_pe64_imports(&libc_bridge_pe)?;
    assert!(
        libc_bridge_imps
            .iter()
            .any(|(d, s)| d.eq_ignore_ascii_case("ws2_32.dll") && s == "setsockopt"),
        "libc-only bridge worker must still import ws2_32.dll!setsockopt: {libc_bridge_imps:?}"
    );
    assert!(
        !libc_bridge_imps
            .iter()
            .any(|(d, _)| d.eq_ignore_ascii_case("sqlite3.dll")),
        "libc-only bridge worker must NOT import sqlite3.dll: {libc_bridge_imps:?}"
    );

    // 2. Standalone `.exe` (`compile_to_elf64_bytes_for_target`) and shared `.dll`
    //    (`compile_shared_lib_elf64_for_target`) for `AotTarget::X86_64Windows`:
    //    - Import `sqlite3_initialize` when `ffi_meta` references `libsqlite3.so.0` (including RUL50-49).
    //    - Do NOT import `sqlite3.dll` when `ffi_meta` has no SQLite imports.
    let rul50_49_path = repo_root().join("bench/rul50/ref/RUL50-49.rls");
    let rul50_49_src = fs::read_to_string(&rul50_49_path)
        .map_err(|e| format!("read {}: {e}", rul50_49_path.display()))?;
    let rul50_49_prog =
        assemble_rls(&rul50_49_src).map_err(|e| format!("assemble RUL50-49.rls: {e}"))?;
    let (rul50_49_pe, _) =
        compile_to_elf64_bytes_for_target(&rul50_49_prog, AotTarget::X86_64Windows)
            .map_err(|e| format!("compile RUL50-49 Windows PE: {e}"))?;
    validate_pe64_image(&rul50_49_pe, false, "rul50_49_pe")?;
    let rul50_49_imps = list_pe64_imports(&rul50_49_pe)?;
    assert!(
        rul50_49_imps
            .iter()
            .any(|(d, s)| d.eq_ignore_ascii_case("sqlite3.dll") && s == "sqlite3_initialize"),
        "RUL50-49 standalone PE32+ must import sqlite3.dll!sqlite3_initialize: {rul50_49_imps:?}"
    );

    let (sql_svc_pe, _) = compile_to_elf64_bytes_for_target(&sql_prog, AotTarget::X86_64Windows)
        .map_err(|e| format!("compile sqlite_service Windows PE: {e}"))?;
    let sql_svc_imps = list_pe64_imports(&sql_svc_pe)?;
    assert!(
        sql_svc_imps
            .iter()
            .any(|(d, s)| d.eq_ignore_ascii_case("sqlite3.dll") && s == "sqlite3_initialize"),
        "sqlite_service standalone PE32+ must import sqlite3.dll!sqlite3_initialize: {sql_svc_imps:?}"
    );

    let non_sql_exe_prog = assemble_rls(
        "\
cap FFI
ffi 0 lib=\"libc.so.6\" sym=\"getpid\" params=none ret=i64
node $p = FfiCall i64x1 a=0 b=none c=none d=none
output $p
",
    )
    .map_err(|e| format!("assemble non_sql_exe_prog: {e}"))?;
    let (non_sql_exe_pe, _) =
        compile_to_elf64_bytes_for_target(&non_sql_exe_prog, AotTarget::X86_64Windows)
            .map_err(|e| format!("compile non_sql_exe Windows PE: {e}"))?;
    validate_pe64_image(&non_sql_exe_pe, false, "non_sql_exe_pe")?;
    let non_sql_exe_imps = list_pe64_imports(&non_sql_exe_pe)?;
    assert!(
        !non_sql_exe_imps
            .iter()
            .any(|(d, _)| d.eq_ignore_ascii_case("sqlite3.dll")),
        "non-SQLite standalone PE32+ must NOT import sqlite3.dll: {non_sql_exe_imps:?}"
    );

    let sql_dll_prog = assemble_rls(
        "\
cap FFI
ffi 0 lib=\"libsqlite3.so.0\" sym=\"sqlite3_libversion_number\" params=none ret=i64
c_export 0 func=0 sym=\"sql_ver\" params=none ret=i64
proof 1 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 2 rule=func_region_effect func=0 slot=none pre=owned post=owned
node $f0 = Func i64x1 a=0 b=0
node $v = FfiCall i64x1 a=0 b=none c=none d=none
node $e0 = End i64x1 a=$v b=1
output $f0
",
    )
    .map_err(|e| format!("assemble sql_dll_prog: {e}"))?;
    let dll_dir = TempDirGuard::new("pr64_dll")?;
    let sql_dll_path = dll_dir.path().join("sql_init_test.dll");
    compile_shared_lib_elf64_for_target(&sql_dll_prog, &sql_dll_path, AotTarget::X86_64Windows)
        .map_err(|e| format!("compile sql_init_test.dll: {e}"))?;
    let sql_dll_bytes =
        fs::read(&sql_dll_path).map_err(|e| format!("read sql_init_test.dll: {e}"))?;
    validate_pe64_image(&sql_dll_bytes, true, "sql_init_test.dll")?;
    let sql_dll_imps = list_pe64_imports(&sql_dll_bytes)?;
    assert!(
        sql_dll_imps
            .iter()
            .any(|(d, s)| d.eq_ignore_ascii_case("sqlite3.dll") && s == "sqlite3_initialize")
            && sql_dll_imps.iter().any(|(d, s)| {
                d.eq_ignore_ascii_case("sqlite3.dll") && s == "sqlite3_libversion_number"
            }),
        "SQLite PE32+ DLL must import both sqlite3_initialize and sqlite3_libversion_number: {sql_dll_imps:?}"
    );

    let non_sql_dll_prog = build_sample_rlfx_dll_program()?;
    let non_sql_dll_path = dll_dir.path().join("non_sql_test.dll");
    compile_shared_lib_elf64_for_target(
        &non_sql_dll_prog,
        &non_sql_dll_path,
        AotTarget::X86_64Windows,
    )
    .map_err(|e| format!("compile non_sql_test.dll: {e}"))?;
    let non_sql_dll_bytes =
        fs::read(&non_sql_dll_path).map_err(|e| format!("read non_sql_test.dll: {e}"))?;
    validate_pe64_image(&non_sql_dll_bytes, true, "non_sql_test.dll")?;
    let non_sql_dll_imps = list_pe64_imports(&non_sql_dll_bytes)?;
    assert!(
        !non_sql_dll_imps
            .iter()
            .any(|(d, _)| d.eq_ignore_ascii_case("sqlite3.dll")),
        "non-SQLite PE32+ DLL must NOT import sqlite3.dll: {non_sql_dll_imps:?}"
    );

    // 3. Verify `SysRead`/`SysWrite` check `(CAP_FS_READ | CAP_NET)` / `(CAP_FS_WRITE | CAP_NET)`
    //    BEFORE VFD lookup and `SysOpenAt` calls `GetFileAttributesExW` BEFORE `CreateFileW`.
    let openat_prog = build_v12_sys_openat_edge_parity_program()?;
    let (openat_pe, _) = compile_to_elf64_bytes_for_target(&openat_prog, AotTarget::X86_64Windows)
        .map_err(|e| format!("compile openat_pe: {e}"))?;
    validate_pe64_image(&openat_pe, false, "pr64_openat_pe")?;

    // Exact byte-sequence verification:
    // - `test rbp, 0x50` (CAP_FS_READ | CAP_NET); `jz rel32`; `cmp r12, 3` (start of emit_win_vfd_lookup)
    // - `test rbp, 0x60` (CAP_FS_WRITE | CAP_NET); `jz rel32`; `cmp r12, 3` (start of emit_win_vfd_lookup)
    let has_read_cap_before_vfd = openat_pe.windows(17).any(|w| {
        w.get(0..9) == Some(&[0x48, 0xF7, 0xC5, 0x50, 0x00, 0x00, 0x00, 0x0F, 0x84])
            && w.get(13..17) == Some(&[0x49, 0x83, 0xFC, 0x03])
    });
    assert!(
        has_read_cap_before_vfd,
        "emit_stub_sys_read must test (CAP_FS_READ | CAP_NET) (0x50) immediately before VFD lookup (`cmp r12, 3`)"
    );
    let has_write_cap_before_vfd = openat_pe.windows(17).any(|w| {
        w.get(0..9) == Some(&[0x48, 0xF7, 0xC5, 0x60, 0x00, 0x00, 0x00, 0x0F, 0x84])
            && w.get(13..17) == Some(&[0x49, 0x83, 0xFC, 0x03])
    });
    assert!(
        has_write_cap_before_vfd,
        "emit_stub_sys_write must test (CAP_FS_WRITE | CAP_NET) (0x60) immediately before VFD lookup (`cmp r12, 3`)"
    );

    // IAT-resolved `.text` offset order: `GetFileAttributesExW` must be called before `CreateFileW`
    // inside `emit_stub_sys_openat`.
    let gfa_calls = find_pe64_iat_call_offsets(&openat_pe, "kernel32.dll", "GetFileAttributesExW")?;
    let cf_calls = find_pe64_iat_call_offsets(&openat_pe, "kernel32.dll", "CreateFileW")?;
    let first_gfa = gfa_calls
        .first()
        .copied()
        .ok_or_else(|| "openat_pe missing GetFileAttributesExW call".to_owned())?;
    let first_cf = cf_calls
        .first()
        .copied()
        .ok_or_else(|| "openat_pe missing CreateFileW call".to_owned())?;
    assert!(
        first_gfa < first_cf,
        "SysOpenAt must call GetFileAttributesExW ({first_gfa:#x}) before CreateFileW ({first_cf:#x})"
    );

    // When `x86_64-w64-mingw32-objdump -d -M intel` is available, verify clean Intel disassembly
    // with zero `(bad)` or `syscall` instructions and confirm the expected instructions decode cleanly.
    // Note: `compile_windows_x86_64_ffi_bridge_worker_pe64` appends a trailing `import_count * 4`
    // PC-relative `i32` dispatch table at the tail of `.text`, so stop disassembly before that table.
    let sql_bridge_code_end =
        pe64_text_vsize(&sql_bridge_pe)?.saturating_sub(sql_ffi_meta.imports.len() * 4);
    let libc_bridge_code_end =
        pe64_text_vsize(&libc_bridge_pe)?.saturating_sub(libc_only_meta.imports.len() * 4);
    for (tag, img, stop_limit) in [
        ("pr64_openat_pe", openat_pe.as_slice(), None),
        (
            "pr64_sql_bridge_pe",
            sql_bridge_pe.as_slice(),
            Some(sql_bridge_code_end),
        ),
        (
            "pr64_libc_bridge_pe",
            libc_bridge_pe.as_slice(),
            Some(libc_bridge_code_end),
        ),
        ("pr64_sql_dll", sql_dll_bytes.as_slice(), None),
    ] {
        if let Some(asm) = disassemble_pe64_with_mingw_objdump_intel(img, tag, stop_limit)? {
            for line in asm.lines() {
                let trimmed = line.trim();
                assert!(
                    !trimmed.contains("(bad)"),
                    "{tag} mingw objdump reported undecodable instruction: {line}"
                );
                assert!(
                    !trimmed.ends_with("\tsyscall")
                        && !trimmed.contains("\tsyscall\t")
                        && !trimmed.contains(" syscall"),
                    "{tag} mingw objdump reported forbidden Linux syscall: {line}"
                );
            }
            if tag == "pr64_openat_pe" {
                assert!(
                    asm.contains("rbp,0x50") && asm.contains("rbp,0x60"),
                    "pr64_openat_pe Intel disassembly must include `test rbp,0x50` and `test rbp,0x60`"
                );
            }
            if tag == "pr64_sql_bridge_pe" {
                assert!(
                    asm.contains("lock xadd") && asm.contains("lock dec"),
                    "pr64_sql_bridge_pe Intel disassembly must include `lock xadd` and `lock dec`"
                );
            }
        }
    }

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

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end Tier 0 multicore SO_REUSEPORT keep-alive + RegionGrow + pipelining regression test"
)]
fn v12_tier0_http_kv_server_multicore_keepalive_and_region_grow() -> Result<(), String> {
    use std::io::{Read as _, Write as _};
    use std::net::{TcpListener, TcpStream};
    use std::thread;

    use crate::engine::{execute_tier0_with_io, Tier0IoEnv, Tier0IoReport};

    fn build_req(method: &str, path: &str, body: &[u8], keep_alive: bool) -> Vec<u8> {
        let conn = if keep_alive { "keep-alive" } else { "close" };
        let mut out = Vec::with_capacity(128 + body.len());
        let _ = write!(
            out,
            "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: {conn}\r\n"
        );
        if !body.is_empty() || method == "PUT" {
            let _ = write!(out, "Content-Length: {}\r\n", body.len());
        }
        out.extend_from_slice(b"\r\n");
        out.extend_from_slice(body);
        out
    }

    fn read_resp(stream: &mut TcpStream, stash: &mut Vec<u8>) -> Result<Vec<u8>, String> {
        let mut tmp = [0u8; 4096];
        let header_end = loop {
            if let Some(pos) = stash.windows(4).position(|w| w == b"\r\n\r\n") {
                break pos + 4;
            }
            let n = loop {
                match stream.read(&mut tmp) {
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    other => break other,
                }
            }
            .map_err(|e| format!("read http headers: {e}"))?;
            if n == 0 {
                return Err(format!(
                    "unexpected EOF reading HTTP headers (buffered={} B)",
                    stash.len()
                ));
            }
            if let Some(slice) = tmp.get(..n) {
                stash.extend_from_slice(slice);
            }
        };

        let header_bytes = stash
            .get(..header_end)
            .ok_or_else(|| "header_end out of range".to_owned())?;
        let mut content_len = 0usize;
        for line in String::from_utf8_lossy(header_bytes).split("\r\n").skip(1) {
            if let Some((name, val)) = line.split_once(':') {
                if name.trim().eq_ignore_ascii_case("content-length") {
                    content_len = val
                        .trim()
                        .parse::<usize>()
                        .map_err(|e| format!("invalid Content-Length {:?}: {e}", val))?;
                    break;
                }
            }
        }
        let total_needed = header_end + content_len;
        while stash.len() < total_needed {
            let n = loop {
                match stream.read(&mut tmp) {
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    other => break other,
                }
            }
            .map_err(|e| format!("read http body: {e}"))?;
            if n == 0 {
                return Err(format!(
                    "unexpected EOF reading HTTP body ({}/{} B)",
                    stash.len(),
                    total_needed
                ));
            }
            if let Some(slice) = tmp.get(..n) {
                stash.extend_from_slice(slice);
            }
        }
        let rest = stash.split_off(total_needed);
        Ok(std::mem::replace(stash, rest))
    }

    fn send_req(
        stream: &mut TcpStream,
        stash: &mut Vec<u8>,
        req: &[u8],
    ) -> Result<Vec<u8>, String> {
        stream
            .write_all(req)
            .map_err(|e| format!("write request: {e}"))?;
        read_resp(stream, stash)
    }

    fn connect_ka(port: u16) -> Result<TcpStream, String> {
        let s = TcpStream::connect(("127.0.0.1", port))
            .map_err(|e| format!("connect 127.0.0.1:{port}: {e}"))?;
        let _ = s.set_nodelay(true);
        let _ = s.set_read_timeout(Some(Duration::from_secs(10)));
        let _ = s.set_write_timeout(Some(Duration::from_secs(10)));
        Ok(s)
    }

    let listener =
        TcpListener::bind("127.0.0.1:0").map_err(|e| format!("bind ephemeral port: {e}"))?;
    let port = listener
        .local_addr()
        .map_err(|e| format!("local_addr: {e}"))?
        .port();
    drop(listener);

    let prog = link_http_kv_server()?;
    let t0_handle = thread::spawn(move || -> Result<Tier0IoReport, String> {
        let args = vec![port.to_string().into_bytes(), b"4".to_vec()];
        let env = Tier0IoEnv {
            args: &args,
            stdin: &[],
            cwd: None,
        };
        execute_tier0_with_io(&prog, &[], &env).map_err(|e| format!("Tier 0 exec error: {e}"))
    });

    // Wait for server readiness on 127.0.0.1:<port>.
    let ready_deadline = Instant::now() + Duration::from_secs(10);
    loop {
        if let Ok(mut s) = TcpStream::connect(("127.0.0.1", port)) {
            let _ = s.set_nodelay(true);
            let _ = s.set_read_timeout(Some(Duration::from_secs(2)));
            let _ = s
                .write_all(b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
            let mut buf = Vec::new();
            let _ = s.read_to_end(&mut buf);
            if buf.starts_with(b"HTTP/1.1 200 OK\r\n") {
                break;
            }
        }
        if Instant::now() >= ready_deadline {
            return Err(format!(
                "timed out waiting for Tier 0 HTTP KV server readiness on 127.0.0.1:{port}"
            ));
        }
        thread::sleep(Duration::from_millis(10));
    }

    // 1. Open 20 simultaneous persistent keep-alive connections (> 16 initial capacity -> RegionGrow).
    const NUM_CONNS: usize = 20;
    const NUM_KEYS: usize = 24;
    let mut conns: Vec<(TcpStream, Vec<u8>)> = Vec::with_capacity(NUM_CONNS);
    for cid in 0..NUM_CONNS {
        let s = connect_ka(port).map_err(|e| format!("open keep-alive conn {cid}: {e}"))?;
        conns.push((s, Vec::new()));
    }

    // Verify GET /health across all 20 simultaneous persistent connections.
    for (cid, (s, st)) in conns.iter_mut().enumerate() {
        let r = send_req(s, st, &build_req("GET", "/health", b"", true))
            .map_err(|e| format!("conn {cid} GET /health: {e}"))?;
        assert!(
            r.starts_with(b"HTTP/1.1 200 OK\r\n") && r.ends_with(b"\r\n\r\nok"),
            "conn {cid} unexpected /health response: {:?}",
            String::from_utf8_lossy(&r)
        );
    }

    // 2. Cross-worker PUT / GET / overwrite PUT / GET / DELETE / 404 rounds across all 20 connections.
    for k in 0..NUM_KEYS {
        let path = format!("/kv/t0_grow_{k:02}");
        let v1 = format!("v1-payload-{k:02}-across-20-conns");
        let c_put = k % NUM_CONNS;
        if let Some((s, st)) = conns.get_mut(c_put) {
            let r = send_req(s, st, &build_req("PUT", &path, v1.as_bytes(), true))
                .map_err(|e| format!("PUT {path} on conn {c_put}: {e}"))?;
            assert!(r.starts_with(b"HTTP/1.1 200 OK\r\n"));
        }
        let c_get = (k + 7) % NUM_CONNS;
        if let Some((s, st)) = conns.get_mut(c_get) {
            let r = send_req(s, st, &build_req("GET", &path, b"", true))
                .map_err(|e| format!("GET {path} on conn {c_get}: {e}"))?;
            assert!(
                r.starts_with(b"HTTP/1.1 200 OK\r\n") && r.ends_with(v1.as_bytes()),
                "cross-worker GET {path} mismatch: {:?}",
                String::from_utf8_lossy(&r)
            );
        }
    }

    for k in 0..NUM_KEYS {
        let path = format!("/kv/t0_grow_{k:02}");
        let v2 = format!("v2-updated-{k:02}-linearizable");
        let c_put2 = (k + 11) % NUM_CONNS;
        if let Some((s, st)) = conns.get_mut(c_put2) {
            let r = send_req(s, st, &build_req("PUT", &path, v2.as_bytes(), true))
                .map_err(|e| format!("overwrite PUT {path} on conn {c_put2}: {e}"))?;
            assert!(r.starts_with(b"HTTP/1.1 200 OK\r\n"));
        }
        let c_get2 = (k + 17) % NUM_CONNS;
        if let Some((s, st)) = conns.get_mut(c_get2) {
            let r = send_req(s, st, &build_req("GET", &path, b"", true))
                .map_err(|e| format!("overwrite GET {path} on conn {c_get2}: {e}"))?;
            assert!(
                r.starts_with(b"HTTP/1.1 200 OK\r\n") && r.ends_with(v2.as_bytes()),
                "overwrite GET {path} mismatch: {:?}",
                String::from_utf8_lossy(&r)
            );
        }
        let c_del = (k + 3) % NUM_CONNS;
        if let Some((s, st)) = conns.get_mut(c_del) {
            let r = send_req(s, st, &build_req("DELETE", &path, b"", true))
                .map_err(|e| format!("DELETE {path} on conn {c_del}: {e}"))?;
            assert!(r.starts_with(b"HTTP/1.1 200 OK\r\n"));
        }
        let c_miss = (k + 13) % NUM_CONNS;
        if let Some((s, st)) = conns.get_mut(c_miss) {
            let r = send_req(s, st, &build_req("GET", &path, b"", true))
                .map_err(|e| format!("post-DELETE GET {path} on conn {c_miss}: {e}"))?;
            assert!(
                r.starts_with(b"HTTP/1.1 404 Not Found\r\n"),
                "expected 404 after DELETE {path}, got {:?}",
                String::from_utf8_lossy(&r)
            );
        }
    }

    // 3. Pipelined keep-alive batch on an active persistent connection (strict FIFO order).
    if let Some((s, st)) = conns.get_mut(NUM_CONNS - 1) {
        let reqs = [
            build_req("GET", "/health", b"", true),
            build_req("PUT", "/kv/t0_pipe_a", b"pipe-alpha", true),
            build_req("PUT", "/kv/t0_pipe_b", b"pipe-beta", true),
            build_req("GET", "/kv/t0_pipe_a", b"", true),
            build_req("DELETE", "/kv/t0_pipe_a", b"", true),
            build_req("GET", "/kv/t0_pipe_a", b"", true),
            build_req("GET", "/kv/t0_pipe_b", b"", true),
        ];
        let mut batch = Vec::new();
        for req in &reqs {
            batch.extend_from_slice(req);
        }
        s.write_all(&batch)
            .map_err(|e| format!("write pipelined batch: {e}"))?;
        let mut resps = Vec::with_capacity(reqs.len());
        for idx in 0..reqs.len() {
            let resp = read_resp(s, st).map_err(|e| format!("read pipelined resp #{idx}: {e}"))?;
            resps.push(resp);
        }
        assert!(resps
            .first()
            .is_some_and(|r| r.starts_with(b"HTTP/1.1 200 OK\r\n") && r.ends_with(b"\r\n\r\nok")));
        assert!(resps
            .get(1)
            .is_some_and(|r| r.starts_with(b"HTTP/1.1 200 OK\r\n")));
        assert!(resps
            .get(2)
            .is_some_and(|r| r.starts_with(b"HTTP/1.1 200 OK\r\n")));
        assert!(resps
            .get(3)
            .is_some_and(|r| r.starts_with(b"HTTP/1.1 200 OK\r\n") && r.ends_with(b"pipe-alpha")));
        assert!(resps
            .get(4)
            .is_some_and(|r| r.starts_with(b"HTTP/1.1 200 OK\r\n")));
        assert!(resps
            .get(5)
            .is_some_and(|r| r.starts_with(b"HTTP/1.1 404 Not Found\r\n")));
        assert!(resps
            .get(6)
            .is_some_and(|r| r.starts_with(b"HTTP/1.1 200 OK\r\n") && r.ends_with(b"pipe-beta")));
    }

    // 4. Clean POST /shutdown and verify exit_code == 0 + READY stdout.
    {
        let mut sd_conn = connect_ka(port).map_err(|e| format!("connect for shutdown: {e}"))?;
        let mut sd_st = Vec::new();
        let r_sd = send_req(
            &mut sd_conn,
            &mut sd_st,
            &build_req("POST", "/shutdown", b"", false),
        )
        .map_err(|e| format!("POST /shutdown: {e}"))?;
        assert!(
            r_sd.starts_with(b"HTTP/1.1 200 OK\r\n"),
            "unexpected /shutdown response: {:?}",
            String::from_utf8_lossy(&r_sd)
        );
    }
    drop(conns);

    let rep = t0_handle
        .join()
        .map_err(|_err| "Tier 0 server thread panicked".to_owned())??;
    assert_eq!(rep.exit_code, 0, "Tier 0 server must exit cleanly with 0");
    assert_eq!(
        rep.stdout,
        format!("READY {port}\n").into_bytes(),
        "Tier 0 server stdout mismatch"
    );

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

    // 3c. Native Windows multi-worker SO_REUSEPORT TCP listener handoff (bootstrap listener close,
    //     mixed blocking/non-blocking shared FIONBIO sockets, authoritative EVENTFD timeout=0
    //     snapshot) and UDP SO_REUSEPORT parity (`Tier 0 == PE32+ == 117`).
    let rp_prog = build_v12_reuseport_tcp_udp_handoff_program()?;
    let t0_rp = execute_tier0_with_io(&rp_prog, &[], &Tier0IoEnv::default())
        .map_err(|e| format!("Tier 0 reuseport TCP+UDP handoff: {e}"))?;
    let t0_rp_bits = t0_rp
        .report
        .as_ref()
        .and_then(|r| r.output.as_typed_scalar())
        .ok_or_else(|| "missing Tier 0 reuseport TCP+UDP scalar".to_owned())?
        .bits;
    assert_eq!(
        t0_rp_bits, 117,
        "Windows Tier 0 reuseport TCP+UDP handoff must return 117, got {t0_rp_bits}"
    );
    let rp_exe = dir.path().join("reuseport_tcp_udp.exe");
    compile_rl_to_executable_for_target(&rp_prog, &rp_exe, AotTarget::X86_64Windows)
        .map_err(|e| format!("compile reuseport_tcp_udp.exe: {e}"))?;
    for round in 0..8 {
        let (exit_code, stdout, stderr) =
            run_exe_with_watchdog(&rp_exe, 20, &format!("reuseport_tcp_udp.exe round {round}"))?;
        assert_eq!(
            exit_code,
            0,
            "Windows PE32+ reuseport TCP+UDP handoff round {round} exited non-zero ({exit_code}): stderr={}",
            String::from_utf8_lossy(&stderr)
        );
        let aot_rp_bytes: [u8; 8] = stdout
            .as_slice()
            .try_into()
            .map_err(|_e| format!("expected 8-byte reuseport TCP+UDP stdout (round {round})"))?;
        let aot_rp_bits = u64::from_le_bytes(aot_rp_bytes);
        assert_eq!(
            aot_rp_bits, t0_rp_bits,
            "Windows PE32+ reuseport TCP+UDP handoff mismatch (round {round}): Tier0={t0_rp_bits} vs PE32+={aot_rp_bits}"
        );
    }

    // 3d. Native Windows reverse bind ordering (`non-blocking first -> blocking second`) for TCP+UDP (`46`).
    let nbf_prog = build_v12_reuseport_nonblocking_first_program()?;
    let t0_nbf = execute_tier0_with_io(&nbf_prog, &[], &Tier0IoEnv::default())
        .map_err(|e| format!("Tier 0 reuseport nonblocking-first: {e}"))?;
    let t0_nbf_bits = t0_nbf
        .report
        .as_ref()
        .and_then(|r| r.output.as_typed_scalar())
        .ok_or_else(|| "missing Tier 0 reuseport nonblocking-first scalar".to_owned())?
        .bits;
    assert_eq!(
        t0_nbf_bits, 46,
        "Windows Tier 0 reuseport nonblocking-first must return 46, got {t0_nbf_bits}"
    );
    let nbf_exe = dir.path().join("reuseport_nb_first.exe");
    compile_rl_to_executable_for_target(&nbf_prog, &nbf_exe, AotTarget::X86_64Windows)
        .map_err(|e| format!("compile reuseport_nb_first.exe: {e}"))?;
    for round in 0..4 {
        let (exit_code, stdout, stderr) = run_exe_with_watchdog(
            &nbf_exe,
            20,
            &format!("reuseport_nb_first.exe round {round}"),
        )?;
        assert_eq!(
            exit_code,
            0,
            "Windows PE32+ reuseport nonblocking-first round {round} exited non-zero ({exit_code}): stderr={}",
            String::from_utf8_lossy(&stderr)
        );
        let aot_nbf_bytes: [u8; 8] = stdout.as_slice().try_into().map_err(|_e| {
            format!("expected 8-byte reuseport nonblocking-first stdout (round {round})")
        })?;
        let aot_nbf_bits = u64::from_le_bytes(aot_nbf_bytes);
        assert_eq!(
            aot_nbf_bits, t0_nbf_bits,
            "Windows PE32+ reuseport nonblocking-first mismatch (round {round}): Tier0={t0_nbf_bits} vs PE32+={aot_nbf_bits}"
        );
    }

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
