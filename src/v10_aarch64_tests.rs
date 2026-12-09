//! Milestone 6a + 6b (`v1.0`): Zero-LLVM Linux `AArch64` (`EM_AARCH64 = 183`)
//! Full 105-Opcode Static & Dynamic `ELF64` Backend Test Suite (`v0.4` Columnar `NEON` SIMD,
//! `v0.5` Structured Core, `v0.6` Ownership / `const_data` / `BrTable` / `CallIndirect`,
//! `v0.7` Bridged `NEON` Kernels + 21 OS Syscalls / Sockets / `epoll`, `v0.8` Weak-Memory
//! MPMC Channels / `TaskSpawn` / `TaskJoin` / `eventfd`, and `v0.9` Dynamic `ELF64` `CAP_FFI`
//! + Out-of-Process `Tier 0` FFI Bridge Worker).
//!
//! On `x86_64` hosts this suite validates static and dynamic ELF64 structure, W^X segment
//! permissions, 64 KiB `p_align` congruence, `PT_INTERP = "/lib/ld-linux-aarch64.so.1"`,
//! `R_AARCH64_GLOB_DAT = 1025`, `AotCompileReport` metadata, MCP `"target"` dispatch, and
//! full `llvm-objdump --arch=aarch64 -d` disassembly with zero `<unknown>` or `udf`
//! instructions (including `svc #0` and `ldar`/`stlr`/`ldaxr`/`stlxr` verification).
//! On native `aarch64` Linux hosts (`#[cfg(all(target_os = "linux", target_arch = "aarch64"))]`, e.g. GitHub Actions
//! `ubuntu-24.04-arm`), every emitted binary is executed natively and verified against
//! `Tier 0` across all 10 `suite10` pipelines, `BM-HORNER-50`, bridged kernels,
//! exit programs, trap exit codes `70..=76`, and `v0.7`/`v0.8`/`v0.9` native execution.

use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::Duration;

use crate::aot::{
    compile_ffi_bridge_worker_elf64_for_target, compile_rl_to_executable_for_target,
    compile_to_elf64_bytes_for_target, run_compiled_executable, write_arena_data_file, AotTarget,
    AOT_EXIT_CAST_ERR, AOT_EXIT_CONTRACT_FAILED, AOT_EXIT_GATHER_OOB, AOT_EXIT_INDIRECT_CALL_OOB,
    AOT_EXIT_INT_DIV_ERR, AOT_EXIT_REGION_OOM, AOT_EXIT_STACK_OVERFLOW,
};
use crate::bytecode::{
    Opcode, ProofEntry, ProofRuleKind, RulProgram, ScheduleHint, TypeLane, CAP_DIVERGE, CAP_FFI,
    CAP_NET, CAP_NET_RING, CAP_NONE, CAP_STDIO, CAP_TASK,
};
use crate::engine::{
    execute_tier0_interpreter, execute_tier0_interpreter_with_input, ExecError, RuntimeValue,
};
use crate::linker::{link_modules, LinkOptions};
use crate::mcp::handle_mcp_request;
use crate::transpiler::{assemble_rls, SymbolicGraphBuilder};
use crate::verifier::{verify_module, verify_program};

static V10_TMP_SEQ: AtomicU64 = AtomicU64::new(0);
static HAS_LLVM_OBJDUMP: OnceLock<bool> = OnceLock::new();

fn tmp_path(tag: &str, ext: &str) -> PathBuf {
    let seq = V10_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "rul_v10_a64_{tag}_{}_{seq}{ext}",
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

fn read_u16_le(buf: &[u8], off: usize) -> Result<u16, String> {
    let bytes: [u8; 2] = buf
        .get(off..off + 2)
        .and_then(|s| s.try_into().ok())
        .ok_or_else(|| format!("ELF truncated at u16 offset {off}"))?;
    Ok(u16::from_le_bytes(bytes))
}

fn read_u32_le(buf: &[u8], off: usize) -> Result<u32, String> {
    let bytes: [u8; 4] = buf
        .get(off..off + 4)
        .and_then(|s| s.try_into().ok())
        .ok_or_else(|| format!("ELF truncated at u32 offset {off}"))?;
    Ok(u32::from_le_bytes(bytes))
}

fn read_u64_le(buf: &[u8], off: usize) -> Result<u64, String> {
    let bytes: [u8; 8] = buf
        .get(off..off + 8)
        .and_then(|s| s.try_into().ok())
        .ok_or_else(|| format!("ELF truncated at u64 offset {off}"))?;
    Ok(u64::from_le_bytes(bytes))
}

/// Validates static Linux `AArch64` `ELF64` headers, W^X segment permissions, 4-byte
/// ARM64 word alignment, and (when `llvm-objdump` is on PATH) disassembles every
/// executable word checking for zero `<unknown>` and zero `udf` decodings.
fn verify_aarch64_elf_and_objdump(
    elf: &[u8],
    expect_rodata: bool,
    tag: &str,
) -> Result<String, String> {
    if elf.len() < 120 {
        return Err(format!("{tag}: ELF too small ({} bytes)", elf.len()));
    }
    if elf.get(0..4) != Some(&[0x7F, b'E', b'L', b'F']) {
        return Err(format!("{tag}: invalid ELF magic"));
    }
    if elf.get(4).copied() != Some(2) || elf.get(5).copied() != Some(1) {
        return Err(format!("{tag}: expected ELFCLASS64 little-endian"));
    }
    let e_type = read_u16_le(elf, 16)?;
    let e_machine = read_u16_le(elf, 18)?;
    let e_entry = read_u64_le(elf, 24)?;
    let e_phoff = read_u64_le(elf, 32)?;
    let e_phentsize = read_u16_le(elf, 54)?;
    let e_phnum = read_u16_le(elf, 56)?;

    if e_type != 2 {
        return Err(format!("{tag}: expected ET_EXEC (2), got {e_type}"));
    }
    if e_machine != 183 {
        return Err(format!("{tag}: expected EM_AARCH64 (183), got {e_machine}"));
    }
    if e_phoff != 64 || e_phentsize != 56 {
        return Err(format!(
            "{tag}: unexpected phdr table layout (phoff={e_phoff}, phentsize={e_phentsize})"
        ));
    }
    if e_phnum == 0 || e_phnum > 2 {
        return Err(format!(
            "{tag}: expected 1 or 2 PT_LOAD segments, got {e_phnum}"
        ));
    }
    if expect_rodata && e_phnum < 2 {
        return Err(format!(
            "{tag}: expected PF_R rodata PT_LOAD#1 segment (e_phnum >= 2), got {e_phnum}"
        ));
    }

    // PT_LOAD #0: PF_R | PF_X pure code segment.
    let p0_type = read_u32_le(elf, 64)?;
    let p0_flags = read_u32_le(elf, 68)?;
    let p0_offset = read_u64_le(elf, 72)?;
    let p0_vaddr = read_u64_le(elf, 80)?;
    let p0_filesz = read_u64_le(elf, 96)?;
    if p0_type != 1 || p0_flags != 5 {
        return Err(format!(
            "{tag}: PT_LOAD#0 expected type=1 flags=5 (PF_R|PF_X), got type={p0_type} flags={p0_flags}"
        ));
    }
    if p0_offset % 4 != 0 || p0_filesz % 4 != 0 || e_entry % 4 != 0 {
        return Err(format!(
            "{tag}: ARM64 code segment or entry not 4-byte aligned (off={p0_offset}, filesz={p0_filesz}, entry={e_entry:#x})"
        ));
    }
    if e_entry < p0_vaddr || e_entry >= p0_vaddr.saturating_add(p0_filesz) {
        return Err(format!(
            "{tag}: e_entry ({e_entry:#x}) outside PT_LOAD#0 [{p0_vaddr:#x}..{:#x})",
            p0_vaddr.saturating_add(p0_filesz)
        ));
    }
    if p0_offset.saturating_add(p0_filesz) > elf.len() as u64 {
        return Err(format!("{tag}: PT_LOAD#0 exceeds ELF file size"));
    }

    // Optional PT_LOAD #1: W^X non-executable PF_R rodata segment.
    if e_phnum == 2 {
        let p1_type = read_u32_le(elf, 120)?;
        let p1_flags = read_u32_le(elf, 124)?;
        let p1_offset = read_u64_le(elf, 128)?;
        let p1_vaddr = read_u64_le(elf, 136)?;
        let p1_filesz = read_u64_le(elf, 152)?;
        if p1_type != 1 || p1_flags != 4 {
            return Err(format!(
                "{tag}: PT_LOAD#1 expected type=1 flags=4 (PF_R W^X), got type={p1_type} flags={p1_flags}"
            ));
        }
        if (p1_offset & 4095) != (p1_vaddr & 4095) {
            return Err(format!(
                "{tag}: PT_LOAD#1 page congruence violated (off={p1_offset:#x}, vaddr={p1_vaddr:#x})"
            ));
        }
        if p1_offset.saturating_add(p1_filesz) > elf.len() as u64 {
            return Err(format!("{tag}: PT_LOAD#1 exceeds ELF file size"));
        }
    }

    if !has_llvm_objdump() {
        return Ok(String::new());
    }

    let path = tmp_path(tag, ".elf");
    fs::write(&path, elf).map_err(|e| format!("{tag}: write temp ELF: {e}"))?;
    let output = Command::new("llvm-objdump")
        .arg("--arch=aarch64")
        .arg("-d")
        .arg(&path)
        .output();
    let _ = fs::remove_file(&path);
    let output = output.map_err(|e| format!("{tag}: invoke llvm-objdump: {e}"))?;
    if !output.status.success() {
        return Err(format!(
            "{tag}: llvm-objdump failed: {}",
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    let disasm = String::from_utf8_lossy(&output.stdout).into_owned();
    if disasm.trim().is_empty() {
        return Err(format!("{tag}: llvm-objdump produced empty disassembly"));
    }
    for line in disasm.lines() {
        if line.contains("<unknown>") || line.contains("\tudf\t") || line.ends_with("\tudf") {
            return Err(format!(
                "{tag}: illegal/unknown AArch64 instruction in objdump: {line}"
            ));
        }
    }
    Ok(disasm)
}

fn read_cstr_from(buf: &[u8], off: usize) -> Result<String, String> {
    let tail = buf
        .get(off..)
        .ok_or_else(|| format!("dynstr offset {off} out of bounds"))?;
    let end = tail
        .iter()
        .position(|&b| b == 0)
        .ok_or_else(|| format!("unterminated string at dynstr offset {off}"))?;
    let bytes = tail
        .get(..end)
        .ok_or_else(|| format!("invalid cstr slice at {off}"))?;
    String::from_utf8(bytes.to_vec()).map_err(|e| format!("invalid utf8 in dynstr: {e}"))
}

/// Validates dynamic Linux `AArch64` `ELF64` headers (`ET_EXEC`, `EM_AARCH64 = 183`,
/// `PT_PHDR`, `PT_INTERP = "/lib/ld-linux-aarch64.so.1\0"`, `PT_LOAD` 64 KiB `p_align`
/// congruence, `PT_DYNAMIC`, `PT_GNU_STACK`, `DT_NEEDED`, `.dynsym`, `R_AARCH64_GLOB_DAT = 1025`)
/// and disassembles the pure executable code segment with `llvm-objdump --arch=aarch64 -d`,
/// verifying zero `<unknown>` and zero `udf` instructions.
#[expect(
    clippy::too_many_lines,
    reason = "comprehensive ELF64 dynamic header, relocation, and llvm-objdump verification helper"
)]
fn verify_aarch64_dynamic_elf_and_objdump(
    elf: &[u8],
    expect_rodata: bool,
    expected_sonames: &[&str],
    expected_import_count: usize,
    tag: &str,
) -> Result<String, String> {
    if elf.len() < 120 {
        return Err(format!(
            "{tag}: dynamic ELF too small ({} bytes)",
            elf.len()
        ));
    }
    if elf.get(0..4) != Some(&[0x7F, b'E', b'L', b'F']) {
        return Err(format!("{tag}: invalid ELF magic"));
    }
    if elf.get(4).copied() != Some(2) || elf.get(5).copied() != Some(1) {
        return Err(format!("{tag}: expected ELFCLASS64 little-endian"));
    }
    let e_type = read_u16_le(elf, 16)?;
    let e_machine = read_u16_le(elf, 18)?;
    let e_entry = read_u64_le(elf, 24)?;
    let e_phoff = read_u64_le(elf, 32)?;
    let e_phentsize = read_u16_le(elf, 54)?;
    let e_phnum = usize::from(read_u16_le(elf, 56)?);

    if e_type != 2 || e_machine != 183 {
        return Err(format!(
            "{tag}: expected ET_EXEC(2)/EM_AARCH64(183), got type={e_type} machine={e_machine}"
        ));
    }
    if e_phoff != 64 || e_phentsize != 56 {
        return Err(format!(
            "{tag}: unexpected phdr layout phoff={e_phoff} phentsize={e_phentsize}"
        ));
    }
    let expected_phnum = if expect_rodata { 8 } else { 7 };
    if e_phnum != expected_phnum {
        return Err(format!(
            "{tag}: expected {expected_phnum} Phdrs (rodata={expect_rodata}), got {e_phnum}"
        ));
    }

    let mut interp_slice: Option<(usize, usize)> = None;
    let mut dynamic_slice: Option<(usize, usize)> = None;
    let mut rx_range: Option<(u64, u64)> = None;
    let mut rw_range: Option<(u64, u64)> = None;
    let mut load_count = 0usize;
    let mut has_phdr = false;
    let mut has_gnu_stack = false;
    for i in 0..e_phnum {
        let base = 64 + i * 56;
        let p_type = read_u32_le(elf, base)?;
        let p_flags = read_u32_le(elf, base + 4)?;
        let p_offset = usize::try_from(read_u64_le(elf, base + 8)?).map_err(|e| e.to_string())?;
        let p_vaddr = read_u64_le(elf, base + 16)?;
        let p_filesz = usize::try_from(read_u64_le(elf, base + 32)?).map_err(|e| e.to_string())?;
        let p_align = read_u64_le(elf, base + 48)?;
        match p_type {
            6 => has_phdr = true,
            3 => interp_slice = Some((p_offset, p_filesz)),
            2 => dynamic_slice = Some((p_offset, p_filesz)),
            0x6474_E551 => {
                has_gnu_stack = true;
                if p_flags != 6 {
                    return Err(format!("{tag}: PT_GNU_STACK must be RW (6), got {p_flags}"));
                }
            }
            1 => {
                load_count += 1;
                if p_align != 0x1_0000 {
                    return Err(format!(
                        "{tag}: PT_LOAD#{load_count} p_align expected 0x10000, got {p_align:#x}"
                    ));
                }
                if (p_vaddr & 0xFFFF) != ((p_offset as u64) & 0xFFFF) {
                    return Err(format!(
                        "{tag}: PT_LOAD#{load_count} 64K congruence violated (off={p_offset:#x}, vaddr={p_vaddr:#x})"
                    ));
                }
                if p_offset.saturating_add(p_filesz) > elf.len() {
                    return Err(format!("{tag}: PT_LOAD#{load_count} exceeds file size"));
                }
                if p_flags == 5 {
                    if p_offset % 4 != 0 || p_filesz % 4 != 0 {
                        return Err(format!(
                            "{tag}: RX text segment not 4-byte aligned (off={p_offset}, len={p_filesz})"
                        ));
                    }
                    rx_range = Some((p_vaddr, p_vaddr.saturating_add(p_filesz as u64)));
                } else if p_flags == 6 {
                    rw_range = Some((p_vaddr, p_vaddr.saturating_add(p_filesz as u64)));
                }
            }
            other => return Err(format!("{tag}: unexpected p_type {other:#x}")),
        }
    }
    if !has_phdr || !has_gnu_stack {
        return Err(format!("{tag}: missing PT_PHDR or PT_GNU_STACK"));
    }
    let expected_loads = if expect_rodata { 4 } else { 3 };
    if load_count != expected_loads {
        return Err(format!(
            "{tag}: expected {expected_loads} PT_LOAD segments, got {load_count}"
        ));
    }
    let (rx_lo, rx_hi) = rx_range.ok_or_else(|| format!("{tag}: missing RX PT_LOAD"))?;
    if e_entry < rx_lo || e_entry >= rx_hi || e_entry % 4 != 0 {
        return Err(format!(
            "{tag}: e_entry {e_entry:#x} invalid for RX PT_LOAD [{rx_lo:#x}, {rx_hi:#x})"
        ));
    }

    let (ioff, ilen) = interp_slice.ok_or_else(|| format!("{tag}: missing PT_INTERP"))?;
    if elf.get(ioff..ioff + ilen) != Some(b"/lib/ld-linux-aarch64.so.1\0".as_slice()) {
        return Err(format!("{tag}: unexpected PT_INTERP"));
    }

    let (doff, dlen) = dynamic_slice.ok_or_else(|| format!("{tag}: missing PT_DYNAMIC"))?;
    let mut dt_needed = Vec::new();
    let mut dt_strtab: Option<u64> = None;
    let mut dt_strsz: Option<u64> = None;
    let mut dt_rela: Option<u64> = None;
    let mut dt_relasz: Option<u64> = None;
    let mut dt_relaent: Option<u64> = None;
    let mut dt_syment: Option<u64> = None;
    let mut saw_null = false;
    let mut cur = doff;
    while cur < doff + dlen {
        let k = read_u64_le(elf, cur)?;
        let v = read_u64_le(elf, cur + 8)?;
        cur += 16;
        match k {
            0 => {
                saw_null = true;
                break;
            }
            1 => dt_needed.push(v),
            5 => dt_strtab = Some(v),
            7 => dt_rela = Some(v),
            8 => dt_relasz = Some(v),
            9 => dt_relaent = Some(v),
            10 => dt_strsz = Some(v),
            11 => dt_syment = Some(v),
            _ => {}
        }
    }
    if !saw_null || dt_syment != Some(24) || dt_relaent != Some(24) {
        return Err(format!("{tag}: malformed PT_DYNAMIC table"));
    }
    let expected_relasz = (expected_import_count as u64).saturating_mul(24);
    if dt_relasz != Some(expected_relasz) {
        return Err(format!(
            "{tag}: expected DT_RELASZ={expected_relasz}, got {dt_relasz:?}"
        ));
    }
    let base_vaddr = 0x0040_0000u64;
    let strtab_off =
        usize::try_from(dt_strtab.ok_or_else(|| format!("{tag}: missing DT_STRTAB"))? - base_vaddr)
            .map_err(|e| e.to_string())?;
    let strsz = usize::try_from(dt_strsz.ok_or_else(|| format!("{tag}: missing DT_STRSZ"))?)
        .map_err(|e| e.to_string())?;
    let dynstr = elf
        .get(strtab_off..strtab_off + strsz)
        .ok_or_else(|| format!("{tag}: .dynstr OOB"))?;
    let mut actual_sonames = Vec::new();
    for off in dt_needed {
        actual_sonames.push(read_cstr_from(
            dynstr,
            usize::try_from(off).map_err(|e| e.to_string())?,
        )?);
    }
    for exp in expected_sonames {
        if !actual_sonames.iter().any(|s| s == exp) {
            return Err(format!(
                "{tag}: missing DT_NEEDED '{exp}' in {actual_sonames:?}"
            ));
        }
    }
    let rela_off =
        usize::try_from(dt_rela.ok_or_else(|| format!("{tag}: missing DT_RELA"))? - base_vaddr)
            .map_err(|e| e.to_string())?;
    let (rw_lo, rw_hi) = rw_range.ok_or_else(|| format!("{tag}: missing RW PT_LOAD"))?;
    for k in 0..expected_import_count {
        let entry = rela_off + k * 24;
        let r_offset = read_u64_le(elf, entry)?;
        let r_info = read_u64_le(elf, entry + 8)?;
        if r_offset < rw_lo || r_offset + 8 > rw_hi {
            return Err(format!(
                "{tag}: relocation#{k} r_offset={r_offset:#x} outside RW [{rw_lo:#x}, {rw_hi:#x})"
            ));
        }
        if (r_info & 0xFFFF_FFFF) != 1025 {
            return Err(format!(
                "{tag}: relocation#{k} expected R_AARCH64_GLOB_DAT (1025), got {}",
                r_info & 0xFFFF_FFFF
            ));
        }
    }

    if !has_llvm_objdump() {
        return Ok(String::new());
    }

    let path = tmp_path(tag, ".elf");
    fs::write(&path, elf).map_err(|e| format!("{tag}: write temp dynamic ELF: {e}"))?;
    let output = Command::new("llvm-objdump")
        .arg("--arch=aarch64")
        .arg("-d")
        .arg(&path)
        .output();
    let _ = fs::remove_file(&path);
    let output = output.map_err(|e| format!("{tag}: invoke llvm-objdump: {e}"))?;
    if !output.status.success() {
        return Err(format!(
            "{tag}: llvm-objdump failed: {}",
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    let disasm = String::from_utf8_lossy(&output.stdout).into_owned();
    if disasm.trim().is_empty() {
        return Err(format!("{tag}: llvm-objdump produced empty disassembly"));
    }
    for line in disasm.lines() {
        if line.contains("<unknown>") || line.contains("\tudf\t") || line.ends_with("\tudf") {
            return Err(format!(
                "{tag}: illegal/unknown AArch64 instruction in dynamic objdump: {line}"
            ));
        }
    }
    Ok(disasm)
}

fn load_repo_rls(rel_path: &str) -> Result<RulProgram, String> {
    let full = Path::new(env!("CARGO_MANIFEST_DIR")).join(rel_path);
    let src = fs::read_to_string(&full).map_err(|e| format!("read {}: {e}", full.display()))?;
    assemble_rls(&src).map_err(|e| format!("assemble {rel_path}: {e:?}"))
}

type SuiteCase = (&'static str, RulProgram, Vec<Vec<f64>>, bool);

fn build_suite10_programs(elem_count: u32) -> Result<Vec<SuiteCase>, String> {
    let col_a: Vec<f64> = (0..elem_count).map(|i| f64::from(i % 2000) + 1.0).collect();
    let idx_mod = elem_count.clamp(1, 500);
    let col_b: Vec<f64> = (0..elem_count).map(|i| f64::from(i % idx_mod)).collect();
    let mut out = Vec::with_capacity(10);

    // P01: Filter (> 1000) -> Square -> ReduceSum
    {
        let mut b = SymbolicGraphBuilder::new(CAP_NONE);
        let a0 = b.add_arena(elem_count, TypeLane::F64X8, false);
        let s = ScheduleHint::fused_simd(1);
        b.emit_arena_input("$a", a0, 1, s)
            .map_err(|e| format!("{e}"))?;
        b.emit_const_f64("$thr", 1000.0, s)
            .map_err(|e| format!("{e}"))?;
        b.emit_binary_op("$m", Opcode::CmpGt, TypeLane::MASKX8, "$a", "$thr", s)
            .map_err(|e| format!("{e}"))?;
        b.emit_binary_op("$sq", Opcode::Mul, TypeLane::F64X8, "$a", "$a", s)
            .map_err(|e| format!("{e}"))?;
        b.emit_binary_op("$sel", Opcode::SelectZero, TypeLane::F64X8, "$m", "$sq", s)
            .map_err(|e| format!("{e}"))?;
        b.emit_unary_op("$sum", Opcode::ReduceSum, TypeLane::F64_SCALAR, "$sel", s)
            .map_err(|e| format!("{e}"))?;
        out.push((
            "P01_FilterSquareSum",
            b.finish("$sum").map_err(|e| format!("{e}"))?,
            vec![col_a.clone()],
            true,
        ));
    }

    // P02: Filter (> 500) -> Scale (* 0.15) -> ReduceSum
    {
        let mut b = SymbolicGraphBuilder::new(CAP_NONE);
        let a0 = b.add_arena(elem_count, TypeLane::F64X8, false);
        let s = ScheduleHint::fused_simd(1);
        b.emit_arena_input("$a", a0, 1, s)
            .map_err(|e| format!("{e}"))?;
        b.emit_const_f64("$thr", 500.0, s)
            .map_err(|e| format!("{e}"))?;
        b.emit_const_f64("$rate", 0.15, s)
            .map_err(|e| format!("{e}"))?;
        b.emit_binary_op("$m", Opcode::CmpGt, TypeLane::MASKX8, "$a", "$thr", s)
            .map_err(|e| format!("{e}"))?;
        b.emit_binary_op("$tax", Opcode::Mul, TypeLane::F64X8, "$a", "$rate", s)
            .map_err(|e| format!("{e}"))?;
        b.emit_binary_op("$sel", Opcode::SelectZero, TypeLane::F64X8, "$m", "$tax", s)
            .map_err(|e| format!("{e}"))?;
        b.emit_unary_op("$sum", Opcode::ReduceSum, TypeLane::F64_SCALAR, "$sel", s)
            .map_err(|e| format!("{e}"))?;
        out.push((
            "P02_ThresholdTaxSum",
            b.finish("$sum").map_err(|e| format!("{e}"))?,
            vec![col_a.clone()],
            true,
        ));
    }

    // P03: Filter (< 1500) -> Div 4.0 -> Clamp [50..300] -> ReduceSum
    {
        let mut b = SymbolicGraphBuilder::new(CAP_NONE);
        let a0 = b.add_arena(elem_count, TypeLane::F64X8, false);
        let s = ScheduleHint::fused_simd(1);
        b.emit_arena_input("$a", a0, 1, s)
            .map_err(|e| format!("{e}"))?;
        b.emit_const_f64("$thr", 1500.0, s)
            .map_err(|e| format!("{e}"))?;
        b.emit_binary_op("$m", Opcode::CmpLt, TypeLane::MASKX8, "$a", "$thr", s)
            .map_err(|e| format!("{e}"))?;
        b.emit_const_f64("$div_k", 4.0, s)
            .map_err(|e| format!("{e}"))?;
        b.emit_binary_op("$scaled", Opcode::Div, TypeLane::F64X8, "$a", "$div_k", s)
            .map_err(|e| format!("{e}"))?;
        b.emit_const_f64("$lo", 50.0, s)
            .map_err(|e| format!("{e}"))?;
        b.emit_const_f64("$hi", 300.0, s)
            .map_err(|e| format!("{e}"))?;
        b.emit_binary_op("$c_lo", Opcode::Max, TypeLane::F64X8, "$scaled", "$lo", s)
            .map_err(|e| format!("{e}"))?;
        b.emit_binary_op("$clamped", Opcode::Min, TypeLane::F64X8, "$c_lo", "$hi", s)
            .map_err(|e| format!("{e}"))?;
        b.emit_binary_op(
            "$sel",
            Opcode::SelectZero,
            TypeLane::F64X8,
            "$m",
            "$clamped",
            s,
        )
        .map_err(|e| format!("{e}"))?;
        b.emit_unary_op("$sum", Opcode::ReduceSum, TypeLane::F64_SCALAR, "$sel", s)
            .map_err(|e| format!("{e}"))?;
        out.push((
            "P03_CmpLtDivClampSum",
            b.finish("$sum").map_err(|e| format!("{e}"))?,
            vec![col_a.clone()],
            true,
        ));
    }

    // P04: Bounds-Proven ArenaSlice -> ReduceSum
    {
        let mut b = SymbolicGraphBuilder::new(CAP_NONE);
        let a0 = b.add_arena(elem_count, TypeLane::F64X8, false);
        let hi = elem_count.min(900);
        let lo = hi.min(100);
        let p1 = b.add_proof(ProofEntry {
            rule_kind: ProofRuleKind::SliceBounds,
            target_arena: 0,
            bound_lo: lo,
            bound_hi: hi,
            witness_node: 0,
        });
        let s = ScheduleHint::fused_simd(1);
        b.emit_arena_input("$a", a0, 1, s)
            .map_err(|e| format!("{e}"))?;
        b.emit_slice("$win", "$a", p1, s)
            .map_err(|e| format!("{e}"))?;
        b.emit_unary_op("$sum", Opcode::ReduceSum, TypeLane::F64_SCALAR, "$win", s)
            .map_err(|e| format!("{e}"))?;
        out.push((
            "P04_ProvenSliceWindowSum",
            b.finish("$sum").map_err(|e| format!("{e}"))?,
            vec![col_a.clone()],
            true,
        ));
    }

    // P05: Bounds-Proven ArenaSlice -> Square -> ReduceMax
    {
        let mut b = SymbolicGraphBuilder::new(CAP_NONE);
        let a0 = b.add_arena(elem_count, TypeLane::F64X8, false);
        let hi = elem_count.min(500);
        let p1 = b.add_proof(ProofEntry {
            rule_kind: ProofRuleKind::SliceBounds,
            target_arena: 0,
            bound_lo: 0,
            bound_hi: hi,
            witness_node: 0,
        });
        let s = ScheduleHint::fused_simd(1);
        b.emit_arena_input("$a", a0, 1, s)
            .map_err(|e| format!("{e}"))?;
        b.emit_slice("$win", "$a", p1, s)
            .map_err(|e| format!("{e}"))?;
        b.emit_binary_op("$sq", Opcode::Mul, TypeLane::F64X8, "$win", "$win", s)
            .map_err(|e| format!("{e}"))?;
        b.emit_unary_op("$max", Opcode::ReduceMax, TypeLane::F64_SCALAR, "$sq", s)
            .map_err(|e| format!("{e}"))?;
        out.push((
            "P05_SliceSquareMax",
            b.finish("$max").map_err(|e| format!("{e}"))?,
            vec![col_a.clone()],
            true,
        ));
    }

    // P06: Two-Column Spread -> Filter -> ReduceSum
    {
        let mut b = SymbolicGraphBuilder::new(CAP_NONE);
        let a0 = b.add_arena(elem_count, TypeLane::F64X8, false);
        let a1 = b.add_arena(elem_count, TypeLane::F64X8, false);
        let s = ScheduleHint::fused_simd(1);
        b.emit_arena_input("$a", a0, 1, s)
            .map_err(|e| format!("{e}"))?;
        b.emit_arena_input("$b", a1, 1, s)
            .map_err(|e| format!("{e}"))?;
        b.emit_binary_op("$diff", Opcode::Sub, TypeLane::F64X8, "$a", "$b", s)
            .map_err(|e| format!("{e}"))?;
        b.emit_const_f64("$thr", 10.0, s)
            .map_err(|e| format!("{e}"))?;
        b.emit_binary_op("$m", Opcode::CmpGt, TypeLane::MASKX8, "$diff", "$thr", s)
            .map_err(|e| format!("{e}"))?;
        b.emit_binary_op(
            "$sel",
            Opcode::SelectZero,
            TypeLane::F64X8,
            "$m",
            "$diff",
            s,
        )
        .map_err(|e| format!("{e}"))?;
        b.emit_unary_op("$sum", Opcode::ReduceSum, TypeLane::F64_SCALAR, "$sel", s)
            .map_err(|e| format!("{e}"))?;
        out.push((
            "P06_TwoColumnSpreadSum",
            b.finish("$sum").map_err(|e| format!("{e}"))?,
            vec![col_a.clone(), col_b.clone()],
            true,
        ));
    }

    // P07: Two-Column Weighted + CmpEq Bonus -> ReduceMax
    {
        let mut b = SymbolicGraphBuilder::new(CAP_NONE);
        let a0 = b.add_arena(elem_count, TypeLane::F64X8, false);
        let a1 = b.add_arena(elem_count, TypeLane::F64X8, false);
        let s = ScheduleHint::fused_simd(1);
        b.emit_arena_input("$a", a0, 1, s)
            .map_err(|e| format!("{e}"))?;
        b.emit_arena_input("$b", a1, 1, s)
            .map_err(|e| format!("{e}"))?;
        b.emit_binary_op("$prod", Opcode::Mul, TypeLane::F64X8, "$a", "$b", s)
            .map_err(|e| format!("{e}"))?;
        b.emit_binary_op("$w", Opcode::Add, TypeLane::F64X8, "$prod", "$a", s)
            .map_err(|e| format!("{e}"))?;
        b.emit_const_f64("$target", 100.0, s)
            .map_err(|e| format!("{e}"))?;
        b.emit_const_f64("$bonus_k", 250.0, s)
            .map_err(|e| format!("{e}"))?;
        b.emit_binary_op("$eq", Opcode::CmpEq, TypeLane::MASKX8, "$a", "$target", s)
            .map_err(|e| format!("{e}"))?;
        b.emit_binary_op(
            "$bonus",
            Opcode::SelectZero,
            TypeLane::F64X8,
            "$eq",
            "$bonus_k",
            s,
        )
        .map_err(|e| format!("{e}"))?;
        b.emit_binary_op("$w2", Opcode::Add, TypeLane::F64X8, "$w", "$bonus", s)
            .map_err(|e| format!("{e}"))?;
        b.emit_unary_op("$max", Opcode::ReduceMax, TypeLane::F64_SCALAR, "$w2", s)
            .map_err(|e| format!("{e}"))?;
        out.push((
            "P07_TwoColCmpEqWeightedMax",
            b.finish("$max").map_err(|e| format!("{e}"))?,
            vec![col_a.clone(), col_b.clone()],
            true,
        ));
    }

    // P08: FilterCompact -> Double -> ReduceSum
    {
        let mut b = SymbolicGraphBuilder::new(CAP_NONE);
        let a0 = b.add_arena(elem_count, TypeLane::F64X8, false);
        let s = ScheduleHint::UNFUSED;
        b.emit_arena_input("$a", a0, 1, s)
            .map_err(|e| format!("{e}"))?;
        b.emit_const_f64("$thr", 1200.0, s)
            .map_err(|e| format!("{e}"))?;
        b.emit_binary_op("$m", Opcode::CmpGt, TypeLane::MASKX8, "$a", "$thr", s)
            .map_err(|e| format!("{e}"))?;
        b.emit_binary_op(
            "$comp",
            Opcode::FilterCompact,
            TypeLane::F64X8,
            "$m",
            "$a",
            s,
        )
        .map_err(|e| format!("{e}"))?;
        b.emit_binary_op("$dbl", Opcode::Add, TypeLane::F64X8, "$comp", "$comp", s)
            .map_err(|e| format!("{e}"))?;
        b.emit_unary_op("$sum", Opcode::ReduceSum, TypeLane::F64_SCALAR, "$dbl", s)
            .map_err(|e| format!("{e}"))?;
        out.push((
            "P08_StreamCompactDoubleSum",
            b.finish("$sum").map_err(|e| format!("{e}"))?,
            vec![col_a.clone()],
            false,
        ));
    }

    // P09: Indirect Gather with GatherIndexInBounds ProofEntry
    {
        let mut b = SymbolicGraphBuilder::new(CAP_NONE);
        let a0 = b.add_arena(elem_count, TypeLane::F64X8, false);
        let a1 = b.add_arena(elem_count, TypeLane::F64X8, false);
        let p_gather = b.add_proof(ProofEntry {
            rule_kind: ProofRuleKind::GatherIndexInBounds,
            target_arena: 0,
            bound_lo: 0,
            bound_hi: elem_count,
            witness_node: 1,
        });
        let s = ScheduleHint::UNFUSED;
        b.emit_arena_input("$target", a0, 1, s)
            .map_err(|e| format!("{e}"))?;
        b.emit_arena_input("$idx", a1, 1, s)
            .map_err(|e| format!("{e}"))?;
        b.emit_gather("$gathered", "$target", "$idx", p_gather, s)
            .map_err(|e| format!("{e}"))?;
        b.emit_unary_op(
            "$sum",
            Opcode::ReduceSum,
            TypeLane::F64_SCALAR,
            "$gathered",
            s,
        )
        .map_err(|e| format!("{e}"))?;
        out.push((
            "P09_ProvenIndirectGather",
            b.finish("$sum").map_err(|e| format!("{e}"))?,
            vec![col_a.clone(), col_b],
            false,
        ));
    }

    // P10: Linear ArenaMutate + RingEnqueue (CAP_NET_RING)
    {
        let mut b = SymbolicGraphBuilder::new(CAP_NET_RING);
        let a0 = b.add_arena(elem_count, TypeLane::F64X8, true);
        let s = ScheduleHint::fused_simd(1);
        b.emit_arena_input("$a_v1", a0, 1, s)
            .map_err(|e| format!("{e}"))?;
        b.emit_const_f64("$bonus", 5.0, s)
            .map_err(|e| format!("{e}"))?;
        b.emit_binary_op(
            "$updated",
            Opcode::Add,
            TypeLane::F64X8,
            "$a_v1",
            "$bonus",
            s,
        )
        .map_err(|e| format!("{e}"))?;
        b.emit_mutate("$a_v2", a0, 1, "$updated", s)
            .map_err(|e| format!("{e}"))?;
        b.emit_unary_op("$sum", Opcode::ReduceSum, TypeLane::F64_SCALAR, "$a_v2", s)
            .map_err(|e| format!("{e}"))?;
        b.emit_unary_op("$net", Opcode::RingEnqueue, TypeLane::F64_SCALAR, "$sum", s)
            .map_err(|e| format!("{e}"))?;
        out.push((
            "P10_AffineMutateNetRing",
            b.finish("$net").map_err(|e| format!("{e}"))?,
            vec![col_a],
            true,
        ));
    }

    Ok(out)
}

fn build_horner50_pipeline(elem_count: u32, use_fma: bool) -> Result<RulProgram, String> {
    let mut b = SymbolicGraphBuilder::new(CAP_NONE);
    let a0 = b.add_arena(elem_count, TypeLane::F64X8, false);
    let s = ScheduleHint::fused_simd(1);
    b.emit_arena_input("$x", a0, 1, s)
        .map_err(|e| format!("{e}"))?;
    b.emit_const_f64("$c0", 1.0, s)
        .map_err(|e| format!("{e}"))?;
    let mut acc = "$c0".to_owned();
    for step in 1..=50u32 {
        let cname = format!("$c{step}");
        let coeff = 0.001 * f64::from((step % 7) + 1);
        b.emit_const_f64(&cname, coeff, s)
            .map_err(|e| format!("{e}"))?;
        let next = format!("$h{step}");
        if use_fma {
            b.emit_fma_op(&next, TypeLane::F64X8, &acc, "$x", &cname, s)
                .map_err(|e| format!("{e}"))?;
        } else {
            let mname = format!("$m{step}");
            b.emit_binary_op(&mname, Opcode::Mul, TypeLane::F64X8, &acc, "$x", s)
                .map_err(|e| format!("{e}"))?;
            b.emit_binary_op(&next, Opcode::Add, TypeLane::F64X8, &mname, &cname, s)
                .map_err(|e| format!("{e}"))?;
        }
        acc = next;
    }
    b.emit_unary_op("$sum", Opcode::ReduceSum, TypeLane::F64_SCALAR, &acc, s)
        .map_err(|e| format!("{e}"))?;
    b.finish("$sum").map_err(|e| format!("{e}"))
}

#[cfg_attr(
    not(all(target_os = "linux", target_arch = "aarch64")),
    allow(dead_code)
)]
fn run_exe_with_stdin_status(
    exe_path: &Path,
    stdin_bytes: &[u8],
) -> Result<(i32, Vec<u8>), String> {
    for attempt in 0..5u32 {
        match Command::new(exe_path)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
        {
            Ok(mut child) => {
                if let Some(mut sin) = child.stdin.take() {
                    let _ = sin.write_all(stdin_bytes);
                }
                let out = child
                    .wait_with_output()
                    .map_err(|e| format!("wait {}: {e}", exe_path.display()))?;
                return Ok((out.status.code().unwrap_or(-1), out.stdout));
            }
            Err(e) if e.raw_os_error() == Some(26) && attempt < 4 => {
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(e) => return Err(format!("spawn {}: {e}", exe_path.display())),
        }
    }
    Err(format!(
        "ETXTBSY retries exhausted for {}",
        exe_path.display()
    ))
}

#[cfg_attr(
    not(all(target_os = "linux", target_arch = "aarch64")),
    allow(dead_code)
)]
fn run_columnar_exe_status(exe_path: &Path, data_path: &Path) -> Result<(i32, Vec<u8>), String> {
    for attempt in 0..5u32 {
        match Command::new(exe_path)
            .arg(data_path)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .output()
        {
            Ok(out) => return Ok((out.status.code().unwrap_or(-1), out.stdout)),
            Err(e) if e.raw_os_error() == Some(26) && attempt < 4 => {
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(e) => return Err(format!("spawn {}: {e}", exe_path.display())),
        }
    }
    Err(format!(
        "ETXTBSY retries exhausted for {}",
        exe_path.display()
    ))
}

#[cfg_attr(
    not(all(target_os = "linux", target_arch = "aarch64")),
    allow(dead_code)
)]
fn check_columnar_scalar_parity(
    tag: &str,
    expected: f64,
    observed: f64,
    rel_tol: f64,
) -> Result<(), String> {
    if rel_tol == 0.0 {
        let bit_exact =
            (expected.is_nan() && observed.is_nan()) || (expected.to_bits() == observed.to_bits());
        if !bit_exact {
            return Err(format!(
                "{tag}: bit-for-bit mismatch: tier0={expected:?} ({:#018x}) vs aarch64={observed:?} ({:#018x})",
                expected.to_bits(),
                observed.to_bits()
            ));
        }
    } else {
        let denom = expected.abs().max(1.0);
        let rel = (expected - observed).abs() / denom;
        if rel.is_nan() || rel > rel_tol {
            return Err(format!(
                "{tag}: tolerance mismatch ({rel:.3e} > {rel_tol:.3e}): tier0={expected:?} vs aarch64={observed:?}"
            ));
        }
    }
    Ok(())
}

#[cfg_attr(
    not(all(target_os = "linux", target_arch = "aarch64")),
    allow(dead_code)
)]
fn assert_aarch64_columnar_parity(
    tag: &str,
    prog: &RulProgram,
    inputs: &[&[f64]],
    rel_tol: f64,
) -> Result<(), String> {
    let rep0 =
        execute_tier0_interpreter(prog, inputs).map_err(|e| format!("{tag}: tier0 failed: {e}"))?;
    let RuntimeValue::Scalar(expected) = rep0.output else {
        return Err(format!("{tag}: tier0 did not return Scalar"));
    };

    let exe_path = tmp_path(tag, "_exe");
    let data_path = tmp_path(tag, ".bin");
    let _aot_rep = compile_rl_to_executable_for_target(prog, &exe_path, AotTarget::AArch64Linux)
        .map_err(|e| format!("{tag}: aarch64 compile: {e}"))?;
    write_arena_data_file(&data_path, inputs).map_err(|e| format!("{tag}: write arena: {e}"))?;
    let obs_res = run_compiled_executable(&exe_path, &data_path);
    let _ = fs::remove_file(&exe_path);
    let _ = fs::remove_file(&data_path);
    let observed = obs_res.map_err(|e| format!("{tag}: native aarch64 run: {e}"))?;

    check_columnar_scalar_parity(tag, expected, observed, rel_tol)
}

#[cfg_attr(
    not(all(target_os = "linux", target_arch = "aarch64")),
    allow(dead_code)
)]
fn assert_aarch64_structured_parity(
    tag: &str,
    prog: &RulProgram,
    stdin_bytes: &[u8],
) -> Result<Vec<u8>, String> {
    let t0 = execute_tier0_interpreter_with_input(prog, &[], stdin_bytes)
        .map_err(|e| format!("{tag}: tier0 failed: {e}"))?;
    let expected_bytes: Vec<u8> = if let Some(out) = t0.output_bytes {
        out
    } else if let Some(ts) = t0.output.as_typed_scalar() {
        ts.bits.to_le_bytes().to_vec()
    } else {
        return Err(format!("{tag}: unexpected Tier 0 non-scalar output"));
    };
    let exe_path = tmp_path(tag, "_exe");
    let _rep = compile_rl_to_executable_for_target(prog, &exe_path, AotTarget::AArch64Linux)
        .map_err(|e| format!("{tag}: aarch64 compile: {e}"))?;
    let run_res = run_exe_with_stdin_status(&exe_path, stdin_bytes);
    let _ = fs::remove_file(&exe_path);
    let (code, stdout) = run_res?;
    if code != 0 {
        return Err(format!(
            "{tag}: expected exit 0, got exit {code} (stdout len={})",
            stdout.len()
        ));
    }
    if stdout != expected_bytes {
        return Err(format!(
            "{tag}: stdout mismatch: tier0={} bytes ({expected_bytes:02x?}) vs aarch64={} bytes ({stdout:02x?})",
            expected_bytes.len(),
            stdout.len()
        ));
    }
    Ok(stdout)
}

#[cfg_attr(
    not(all(target_os = "linux", target_arch = "aarch64")),
    allow(dead_code)
)]
fn assert_aarch64_trap_exit(
    tag: &str,
    prog: &RulProgram,
    stdin_bytes: &[u8],
    expected_exit: i32,
) -> Result<(), String> {
    let exe_path = tmp_path(tag, "_exe");
    let _ = compile_rl_to_executable_for_target(prog, &exe_path, AotTarget::AArch64Linux)
        .map_err(|e| format!("{tag} compile: {e}"))?;
    let res = run_exe_with_stdin_status(&exe_path, stdin_bytes);
    let _ = fs::remove_file(&exe_path);
    let (code, _) = res?;
    if code != expected_exit {
        return Err(format!(
            "{tag}: expected exit {expected_exit}, got exit {code}"
        ));
    }
    Ok(())
}

// =========================================================================
// AC-1: Target Dispatch, MCP `"target"`, Columnar `NEON` SIMD (suite10,
//       BM-HORNER-50, Fma, Ln, Exp, Gather, FilterCompact, RingEnqueue,
//       ArenaSlice, ArenaMutate, AssertContract) & v0.7 Bridged Kernels
// =========================================================================
#[test]
fn test_v10_aarch64_columnar_and_bridge() -> Result<(), String> {
    // 1. AotTarget parsing & machine identifiers.
    assert_eq!(AotTarget::parse("x86_64"), Ok(AotTarget::X86_64Linux));
    assert_eq!(AotTarget::parse("AMD64"), Ok(AotTarget::X86_64Linux));
    assert_eq!(AotTarget::parse("aarch64"), Ok(AotTarget::AArch64Linux));
    assert_eq!(AotTarget::parse("ARM64"), Ok(AotTarget::AArch64Linux));
    assert!(AotTarget::parse("mips").is_err());
    assert!(AotTarget::parse("").is_err());
    assert_eq!(AotTarget::X86_64Linux.elf_machine(), 62);
    assert_eq!(AotTarget::AArch64Linux.elf_machine(), 183);

    // 2. All 10 suite10 pipelines (2048 elems + odd 131-elem tail case).
    for &elem_count in &[2048u32, 131u32] {
        let suite = build_suite10_programs(elem_count)?;
        for (name, prog, inputs, expect_simd) in &suite {
            verify_program(prog).map_err(|e| format!("{name}({elem_count}) verify: {e}"))?;
            let (elf, report) = compile_to_elf64_bytes_for_target(prog, AotTarget::AArch64Linux)
                .map_err(|e| format!("{name}({elem_count}) aarch64 compile: {e}"))?;
            assert_eq!(report.target, AotTarget::AArch64Linux);
            assert!(!report.avx2_vectorized);
            assert_eq!(
                report.simd_vectorized, *expect_simd,
                "{name}({elem_count}): unexpected simd_vectorized"
            );
            let disasm = verify_aarch64_elf_and_objdump(&elf, false, name)?;
            if !disasm.is_empty() && *expect_simd {
                assert!(
                    disasm.contains("faddp") || disasm.contains("fmaxnmp"),
                    "{name}: expected NEON reduction mnemonic in disassembly"
                );
            }
            #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
            {
                let slices: Vec<&[f64]> = inputs.iter().map(Vec::as_slice).collect();
                assert_aarch64_columnar_parity(name, prog, &slices, 0.0)?;
            }
            #[cfg(not(all(target_os = "linux", target_arch = "aarch64")))]
            let _ = inputs;
        }
    }

    // 3. BM-HORNER-50 (both Mul+Add and explicit Fma).
    for (tag, use_fma) in [("horner50_muladd", false), ("horner50_fma", true)] {
        let prog = build_horner50_pipeline(259, use_fma)?;
        verify_program(&prog).map_err(|e| format!("{tag} verify: {e}"))?;
        let (elf, report) = compile_to_elf64_bytes_for_target(&prog, AotTarget::AArch64Linux)
            .map_err(|e| format!("{tag} compile: {e}"))?;
        assert_eq!(report.target, AotTarget::AArch64Linux);
        assert!(report.simd_vectorized);
        assert!(!report.avx2_vectorized);
        let disasm = verify_aarch64_elf_and_objdump(&elf, false, tag)?;
        if !disasm.is_empty() && use_fma {
            assert!(
                disasm.contains("fmla"),
                "{tag}: expected NEON fmla mnemonic in disassembly"
            );
        }
        #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
        {
            let xs: Vec<f64> = (0..259u32)
                .map(|i| 0.05 + f64::from(i % 17) * 0.03)
                .collect();
            assert_aarch64_columnar_parity(tag, &prog, &[&xs], 0.0)?;
        }
    }

    // 4. Math + Mask + AssertContract + ReduceMin/Max/Sum columnar pipeline (NEON Ln/Exp + rodata table).
    {
        let mut b = SymbolicGraphBuilder::new(CAP_NONE);
        let a0 = b.add_arena(137, TypeLane::F64X8, false);
        let s = ScheduleHint::fused_simd(1);
        b.emit_arena_input("$x", a0, 1, s)
            .map_err(|e| format!("{e}"))?;
        b.emit_unary_op("$ax", Opcode::Abs, TypeLane::F64X8, "$x", s)
            .map_err(|e| format!("{e}"))?;
        b.emit_const_f64("$one", 1.0, s)
            .map_err(|e| format!("{e}"))?;
        b.emit_binary_op("$pos", Opcode::Add, TypeLane::F64X8, "$ax", "$one", s)
            .map_err(|e| format!("{e}"))?;
        b.emit_unary_op("$sq", Opcode::Sqrt, TypeLane::F64X8, "$pos", s)
            .map_err(|e| format!("{e}"))?;
        b.emit_unary_op("$fl", Opcode::Floor, TypeLane::F64X8, "$sq", s)
            .map_err(|e| format!("{e}"))?;
        b.emit_unary_op("$cl", Opcode::Ceil, TypeLane::F64X8, "$sq", s)
            .map_err(|e| format!("{e}"))?;
        b.emit_unary_op("$lx", Opcode::Ln, TypeLane::F64X8, "$pos", s)
            .map_err(|e| format!("{e}"))?;
        b.emit_const_f64("$scale", 0.25, s)
            .map_err(|e| format!("{e}"))?;
        b.emit_binary_op("$sc", Opcode::Mul, TypeLane::F64X8, "$lx", "$scale", s)
            .map_err(|e| format!("{e}"))?;
        b.emit_unary_op("$ex", Opcode::Exp, TypeLane::F64X8, "$sc", s)
            .map_err(|e| format!("{e}"))?;
        b.emit_binary_op("$s1", Opcode::Add, TypeLane::F64X8, "$fl", "$cl", s)
            .map_err(|e| format!("{e}"))?;
        b.emit_binary_op("$s2", Opcode::Add, TypeLane::F64X8, "$s1", "$ex", s)
            .map_err(|e| format!("{e}"))?;
        b.emit_const_f64("$lo", 2.0, s)
            .map_err(|e| format!("{e}"))?;
        b.emit_const_f64("$hi", 50.0, s)
            .map_err(|e| format!("{e}"))?;
        b.emit_binary_op("$m1", Opcode::CmpGt, TypeLane::MASKX8, "$s2", "$lo", s)
            .map_err(|e| format!("{e}"))?;
        b.emit_binary_op("$m2", Opcode::CmpLt, TypeLane::MASKX8, "$s2", "$hi", s)
            .map_err(|e| format!("{e}"))?;
        b.emit_binary_op("$mand", Opcode::MaskAnd, TypeLane::MASKX8, "$m1", "$m2", s)
            .map_err(|e| format!("{e}"))?;
        b.emit_binary_op("$mor", Opcode::MaskOr, TypeLane::MASKX8, "$mand", "$m1", s)
            .map_err(|e| format!("{e}"))?;
        b.emit_binary_op(
            "$sel",
            Opcode::SelectZero,
            TypeLane::F64X8,
            "$mor",
            "$s2",
            s,
        )
        .map_err(|e| format!("{e}"))?;
        b.emit_unary_op("$rmin", Opcode::ReduceMin, TypeLane::F64_SCALAR, "$sel", s)
            .map_err(|e| format!("{e}"))?;
        b.emit_unary_op("$rsum", Opcode::ReduceSum, TypeLane::F64_SCALAR, "$sel", s)
            .map_err(|e| format!("{e}"))?;
        b.emit_binary_op(
            "$sum_both",
            Opcode::Add,
            TypeLane::F64_SCALAR,
            "$rmin",
            "$rsum",
            s,
        )
        .map_err(|e| format!("{e}"))?;
        b.emit_unary_op(
            "$out",
            Opcode::AssertContract,
            TypeLane::F64_SCALAR,
            "$sum_both",
            s,
        )
        .map_err(|e| format!("{e}"))?;
        let prog = b.finish("$out").map_err(|e| format!("{e}"))?;
        verify_program(&prog).map_err(|e| format!("math_all verify: {e}"))?;
        let (elf, report) = compile_to_elf64_bytes_for_target(&prog, AotTarget::AArch64Linux)
            .map_err(|e| format!("math_all compile: {e}"))?;
        assert!(report.simd_vectorized);
        // Ln/Exp require PF_R rodata math table in PT_LOAD#1.
        let disasm = verify_aarch64_elf_and_objdump(&elf, true, "col_math_ln_exp")?;
        if !disasm.is_empty() {
            for kw in ["frintm", "frintp", "fsqrt", "fminnmp", "bit", "bif", "adrp"] {
                assert!(
                    disasm.contains(kw),
                    "col_math_ln_exp: expected `{kw}` in AArch64 objdump"
                );
            }
        }
        let xs: Vec<f64> = (0..137u32).map(|i| f64::from(i) * 0.7 - 30.0).collect();
        #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
        assert_aarch64_columnar_parity("col_math_ln_exp", &prog, &[&xs], 1e-12)?;

        // Derive expected outcome for corrupted inputs from Tier 0:
        // - NaN at xs[7] is filtered to 0.0 by `SelectZero($mor, $s2)` because `CmpGt`/`CmpLt`
        //   are false for NaN, so both Tier 0 and AArch64 exit 0 with matching scalar output.
        // - +Inf at xs[7] passes `CmpGt($s2, 2.0)` -> `SelectZero` -> `ReduceSum` -> `AssertContract`,
        //   so Tier 0 returns `ContractAssertionFailed` and AArch64 traps with exit 70.
        let mut saw_contract_trap = false;
        let mut saw_masked_success = false;
        for (case_tag, bad_val) in [
            ("col_math_nan_masked", f64::NAN),
            ("col_math_inf_trap", f64::INFINITY),
        ] {
            let mut bad_xs = xs.clone();
            if let Some(slot) = bad_xs.get_mut(7) {
                *slot = bad_val;
            }
            match execute_tier0_interpreter(&prog, &[&bad_xs]) {
                Err(ExecError::ContractAssertionFailed { .. }) => {
                    saw_contract_trap = true;
                    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
                    {
                        let exe_path = tmp_path(case_tag, "_exe");
                        let data_path = tmp_path(case_tag, ".bin");
                        let _ = compile_rl_to_executable_for_target(
                            &prog,
                            &exe_path,
                            AotTarget::AArch64Linux,
                        )
                        .map_err(|e| format!("{case_tag}: compile: {e}"))?;
                        write_arena_data_file(&data_path, &[&bad_xs])
                            .map_err(|e| format!("{case_tag}: write: {e}"))?;
                        let (code, _) = run_columnar_exe_status(&exe_path, &data_path)?;
                        let _ = fs::remove_file(&exe_path);
                        let _ = fs::remove_file(&data_path);
                        assert_eq!(
                            code, AOT_EXIT_CONTRACT_FAILED,
                            "{case_tag}: expected exit 70"
                        );
                    }
                    #[cfg(not(all(target_os = "linux", target_arch = "aarch64")))]
                    let _ = case_tag;
                }
                Ok(rep0) => {
                    saw_masked_success = true;
                    let RuntimeValue::Scalar(expected) = rep0.output else {
                        return Err(format!("{case_tag}: tier0 did not return Scalar"));
                    };
                    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
                    {
                        let exe_path = tmp_path(case_tag, "_exe");
                        let data_path = tmp_path(case_tag, ".bin");
                        let _ = compile_rl_to_executable_for_target(
                            &prog,
                            &exe_path,
                            AotTarget::AArch64Linux,
                        )
                        .map_err(|e| format!("{case_tag}: compile: {e}"))?;
                        write_arena_data_file(&data_path, &[&bad_xs])
                            .map_err(|e| format!("{case_tag}: write: {e}"))?;
                        let (code, stdout) = run_columnar_exe_status(&exe_path, &data_path)?;
                        let _ = fs::remove_file(&exe_path);
                        let _ = fs::remove_file(&data_path);
                        assert_eq!(code, 0, "{case_tag}: expected exit 0");
                        let bytes: [u8; 8] = stdout.as_slice().try_into().map_err(|_e| {
                            format!(
                                "{case_tag}: expected 8-byte f64 stdout, got {} bytes",
                                stdout.len()
                            )
                        })?;
                        let observed = f64::from_le_bytes(bytes);
                        check_columnar_scalar_parity(case_tag, expected, observed, 1e-12)?;
                    }
                    #[cfg(not(all(target_os = "linux", target_arch = "aarch64")))]
                    let _ = (case_tag, expected);
                }
                Err(other) => {
                    return Err(format!("{case_tag}: unexpected tier0 error: {other}"));
                }
            }
        }
        assert!(
            saw_contract_trap && saw_masked_success,
            "col_math_ln_exp corrupted-input sweep must exercise both masked-NaN success and +Inf contract trap"
        );

        #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
        {
            // Short arena file -> exit(66) matching x86_64.
            let exe_path = tmp_path("short_arena", "_exe");
            let data_path = tmp_path("short_arena", ".bin");
            let _ = compile_rl_to_executable_for_target(&prog, &exe_path, AotTarget::AArch64Linux)
                .map_err(|e| format!("short_arena: compile: {e}"))?;
            fs::write(&data_path, [0u8; 16]).map_err(|e| format!("short_arena write: {e}"))?;
            let (code, _) = run_columnar_exe_status(&exe_path, &data_path)?;
            let _ = fs::remove_file(&exe_path);
            let _ = fs::remove_file(&data_path);
            assert_eq!(code, 66, "short_arena: expected exit 66");
        }
    }

    // 4b. Direct AssertContract NaN / +Inf / -Inf trap pipeline (`ArenaInput -> ReduceSum -> AssertContract`).
    {
        let mut b = SymbolicGraphBuilder::new(CAP_NONE);
        let a0 = b.add_arena(19, TypeLane::F64X8, false);
        let s = ScheduleHint::fused_simd(1);
        b.emit_arena_input("$x", a0, 1, s)
            .map_err(|e| format!("{e}"))?;
        b.emit_unary_op("$sum", Opcode::ReduceSum, TypeLane::F64_SCALAR, "$x", s)
            .map_err(|e| format!("{e}"))?;
        b.emit_unary_op(
            "$out",
            Opcode::AssertContract,
            TypeLane::F64_SCALAR,
            "$sum",
            s,
        )
        .map_err(|e| format!("{e}"))?;
        let prog = b.finish("$out").map_err(|e| format!("{e}"))?;
        verify_program(&prog).map_err(|e| format!("assert_contract_direct verify: {e}"))?;
        let (elf, report) = compile_to_elf64_bytes_for_target(&prog, AotTarget::AArch64Linux)
            .map_err(|e| format!("assert_contract_direct compile: {e}"))?;
        assert_eq!(report.target, AotTarget::AArch64Linux);
        assert!(report.simd_vectorized);
        let _ = verify_aarch64_elf_and_objdump(&elf, false, "assert_contract_direct")?;

        let base_xs: Vec<f64> = (0..19u32).map(|i| f64::from(i) + 0.5).collect();
        assert!(
            execute_tier0_interpreter(&prog, &[&base_xs]).is_ok(),
            "assert_contract_direct finite baseline must succeed on Tier 0"
        );
        #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
        assert_aarch64_columnar_parity("assert_contract_direct", &prog, &[&base_xs], 0.0)?;

        for (trap_tag, bad_val) in [
            ("direct_trap_nan", f64::NAN),
            ("direct_trap_pos_inf", f64::INFINITY),
            ("direct_trap_neg_inf", f64::NEG_INFINITY),
        ] {
            let mut bad_xs = base_xs.clone();
            if let Some(slot) = bad_xs.get_mut(5) {
                *slot = bad_val;
            }
            let tier0_res = execute_tier0_interpreter(&prog, &[&bad_xs]);
            assert!(
                matches!(tier0_res, Err(ExecError::ContractAssertionFailed { .. })),
                "{trap_tag}: expected Tier 0 ContractAssertionFailed, got {tier0_res:?}"
            );
            #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
            {
                let exe_path = tmp_path(trap_tag, "_exe");
                let data_path = tmp_path(trap_tag, ".bin");
                let _ =
                    compile_rl_to_executable_for_target(&prog, &exe_path, AotTarget::AArch64Linux)
                        .map_err(|e| format!("{trap_tag}: compile: {e}"))?;
                write_arena_data_file(&data_path, &[&bad_xs])
                    .map_err(|e| format!("{trap_tag}: write: {e}"))?;
                let (code, _) = run_columnar_exe_status(&exe_path, &data_path)?;
                let _ = fs::remove_file(&exe_path);
                let _ = fs::remove_file(&data_path);
                assert_eq!(
                    code, AOT_EXIT_CONTRACT_FAILED,
                    "{trap_tag}: expected exit 70"
                );
            }
            #[cfg(not(all(target_os = "linux", target_arch = "aarch64")))]
            let _ = trap_tag;
        }
    }

    // 5. Gather OOB trap verification on AArch64 (`exit(71)`).
    {
        let mut b = SymbolicGraphBuilder::new(CAP_NONE);
        let a0 = b.add_arena(16, TypeLane::F64X8, false);
        let a1 = b.add_arena(16, TypeLane::F64X8, false);
        let p_gather = b.add_proof(ProofEntry {
            rule_kind: ProofRuleKind::GatherIndexInBounds,
            target_arena: 0,
            bound_lo: 0,
            bound_hi: 16,
            witness_node: 1,
        });
        let s = ScheduleHint::UNFUSED;
        b.emit_arena_input("$t", a0, 1, s)
            .map_err(|e| format!("{e}"))?;
        b.emit_arena_input("$i", a1, 1, s)
            .map_err(|e| format!("{e}"))?;
        b.emit_gather("$g", "$t", "$i", p_gather, s)
            .map_err(|e| format!("{e}"))?;
        b.emit_unary_op("$sum", Opcode::ReduceSum, TypeLane::F64_SCALAR, "$g", s)
            .map_err(|e| format!("{e}"))?;
        let prog = b.finish("$sum").map_err(|e| format!("{e}"))?;
        verify_program(&prog).map_err(|e| format!("gather_oob verify: {e}"))?;
        let (elf, report) = compile_to_elf64_bytes_for_target(&prog, AotTarget::AArch64Linux)
            .map_err(|e| format!("gather_oob compile: {e}"))?;
        assert_eq!(report.target, AotTarget::AArch64Linux);
        let _ = verify_aarch64_elf_and_objdump(&elf, false, "gather_oob")?;
        #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
        {
            let exe_path = tmp_path("gather_oob", "_exe");
            let data_path = tmp_path("gather_oob", ".bin");
            let _ = compile_rl_to_executable_for_target(&prog, &exe_path, AotTarget::AArch64Linux)
                .map_err(|e| format!("gather_oob compile: {e}"))?;
            let target = vec![1.0f64; 16];
            let mut idx = vec![0.0f64; 16];
            if let Some(slot) = idx.get_mut(3) {
                *slot = 99.0;
            }
            write_arena_data_file(&data_path, &[&target, &idx])
                .map_err(|e| format!("gather_oob write: {e}"))?;
            let (code, _) = run_columnar_exe_status(&exe_path, &data_path)?;
            let _ = fs::remove_file(&exe_path);
            let _ = fs::remove_file(&data_path);
            assert_eq!(code, AOT_EXIT_GATHER_OOB, "gather_oob: expected exit 71");
        }
    }

    // 6. v0.7 Bridged `RegionColumn` / `RegionColumnStore` NEON SIMD Kernels.
    {
        let bridge_rls = "\
cap NONE
proof 1 rule=region_decl target=0 lo=0 hi=128 witness=f64:plain
proof 2 rule=region_decl target=1 lo=0 hi=128 witness=bool:plain
proof 3 rule=region_decl target=2 lo=0 hi=64 witness=u8:output
proof 4 rule=func_sig target=0 lo=2 hi=i64,f64 witness=f64
proof 5 rule=func_sig target=1 lo=0 hi=none witness=i64
proof 6 rule=func_region_effect func=0 slot=0 pre=owned post=owned
proof 7 rule=func_region_effect func=0 slot=1 pre=leased post=leased
proof 8 rule=func_region_effect func=1 slot=0 pre=owned post=owned
proof 9 rule=func_region_effect func=1 slot=1 pre=owned post=owned
proof 10 rule=func_region_effect func=1 slot=2 pre=owned post=owned
proof 11 rule=loop_bound target=0 lo=0 hi=256 witness=0
node $f0 = Func f64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $kn = LocalGet i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $kalpha = LocalGet f64x1 fg=0 pol=l1 proof=0 tok=pure a=1 b=0
node $kc1 = ConstF64 f64x1 fg=0 pol=l1 proof=0 tok=pure const=1.25
node $kx = RegionColumn f64x4 fg=1 pol=simd proof=0 tok=pure a=0 b=$kn
node $km = RegionColumn maskx4 fg=1 pol=simd proof=0 tok=pure a=1 b=$kn
node $ky = Fma f64x4 fg=1 pol=simd proof=0 tok=pure a=$kx b=$kalpha c=$kc1
node $kl = Ln f64x4 fg=1 pol=simd proof=0 tok=pure a=$ky b=0
node $ke = Exp f64x4 fg=1 pol=simd proof=0 tok=pure a=$kl b=0
node $kst = RegionColumnStore f64x4 fg=1 pol=simd proof=0 tok=pure a=0 b=$kn c=$ke
node $ksel = SelectZero f64x4 fg=1 pol=simd proof=0 tok=pure a=$km b=$ke
node $ksum = ReduceSum f64x1 fg=1 pol=simd proof=0 tok=pure a=$ksel b=0
node $kret = Return f64x1 fg=0 pol=l1 proof=0 tok=pure a=$ksum b=0
node $f0_end = End f64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $f1 = Func i64x1 fg=0 pol=l1 proof=0 tok=pure a=1 b=0
node $c37 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=37
node $c36 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=36
node $r0 = RegionNew f64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$c37
node $r1 = RegionNew maskx1 fg=0 pol=l1 proof=0 tok=pure a=1 b=$c37
node $c0 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=0
node $c1i = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=1
node $set_i = LocalSet i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$c0
node $blk = Block i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $lp = Loop i64x1 fg=0 pol=l1 proof=11 tok=pure a=0 b=0
node $gi = LocalGet i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $done = CmpGt maskx1 fg=0 pol=l1 proof=0 tok=pure a=$gi b=$c36
node $brk = BrIf i64x1 fg=0 pol=l1 proof=0 tok=pure a=$done b=1
node $fi = Cast f64x1 fg=0 pol=l1 proof=0 tok=pure a=$gi b=0
node $f_two = ConstF64 f64x1 fg=0 pol=l1 proof=0 tok=pure const=2.0
node $v = Add f64x1 fg=0 pol=l1 proof=0 tok=pure a=$fi b=$f_two
node $st0 = RegionStore f64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$gi c=$v
node $bit = BitAnd i64x1 fg=0 pol=l1 proof=0 tok=pure a=$gi b=$c1i
node $odd = CmpEq maskx1 fg=0 pol=l1 proof=0 tok=pure a=$bit b=$c1i
node $st1 = RegionStore maskx1 fg=0 pol=l1 proof=0 tok=pure a=1 b=$gi c=$odd
node $ni = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$gi b=$c1i
node $up = LocalSet i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$ni
node $cont = Br i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $lp_end = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $blk_end = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $ls1 = RegionLease maskx1 fg=0 pol=l1 proof=0 tok=pure a=1 b=0
node $alpha = ConstF64 f64x1 fg=0 pol=l1 proof=0 tok=pure const=1.5
node $sum = Call f64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$c37 c=$alpha
node $el1 = RegionEndLease maskx1 fg=0 pol=l1 proof=0 tok=pure a=1 b=0
node $el0 = RegionLoad f64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$c1i
node $tot = Add f64x1 fg=0 pol=l1 proof=0 tok=pure a=$sum b=$el0
node $itot = Cast i64x1 fg=0 pol=l1 proof=0 tok=pure a=$tot b=0
node $rout = RegionNew u8x1 fg=0 pol=l1 proof=0 tok=pure a=2 b=$c1i
node $c255 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=255
node $lo8 = BitAnd i64x1 fg=0 pol=l1 proof=0 tok=pure a=$itot b=$c255
node $u8v = Cast u8x1 fg=0 pol=l1 proof=0 tok=pure a=$lo8 b=0
node $wout = RegionStore u8x1 fg=0 pol=l1 proof=0 tok=pure a=2 b=$c0 c=$u8v
node $ret1 = Return i64x1 fg=0 pol=l1 proof=0 tok=pure a=$itot b=0
node $f1_end = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
output $f1
";
        let prog = assemble_rls(bridge_rls).map_err(|e| format!("bridge assemble: {e:?}"))?;
        verify_program(&prog).map_err(|e| format!("bridge verify: {e}"))?;
        let (elf, report) = compile_to_elf64_bytes_for_target(&prog, AotTarget::AArch64Linux)
            .map_err(|e| format!("bridge aarch64 compile: {e}"))?;
        assert_eq!(report.target, AotTarget::AArch64Linux);
        assert!(report.simd_vectorized);
        assert!(!report.avx2_vectorized);
        let disasm = verify_aarch64_elf_and_objdump(&elf, true, "v07_bridge_neon")?;
        if !disasm.is_empty() {
            assert!(disasm.contains("fmla"), "bridge: expected fmla in objdump");
            assert!(
                disasm.contains("faddp"),
                "bridge: expected faddp in objdump"
            );
        }
        #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
        {
            let _ = assert_aarch64_structured_parity("v07_bridge_neon", &prog, b"")?;
        }
    }

    // 7. MCP `rul_compile_standalone` with `"target": "aarch64"` and unknown target rejection.
    {
        let rls_src = "\
cap NONE
arena 0 len=64 lane=f64x8 mut=false
node $a = ArenaInput f64x8 fg=1 pol=simd proof=0 tok=read(0,1) a=0 b=1
node $k = ConstF64 f64x8 fg=1 pol=simd proof=0 tok=pure const=2.5
node $p = Mul f64x8 fg=1 pol=simd proof=0 tok=pure a=$a b=$k
node $s = ReduceSum f64x1 fg=1 pol=simd proof=0 tok=pure a=$p b=0
output $s
";
        let out_elf = tmp_path("mcp_a64", ".elf");
        let escaped_rls = rls_src.replace('\n', "\\n");
        let escaped_out = crate::mcp::escape_json_string(&out_elf.display().to_string());
        let req = format!(
            "{{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/call\",\"params\":{{\"name\":\"rul_compile_standalone\",\"arguments\":{{\"rls_source\":\"{escaped_rls}\",\"output_path\":\"{escaped_out}\",\"target\":\"aarch64\"}}}}}}"
        );
        let resp = handle_mcp_request(&req);
        assert!(
            resp.contains("TARGET: aarch64") && resp.contains("SIMD_VECTORIZED: true"),
            "unexpected MCP response: {resp}"
        );
        let elf_bytes = fs::read(&out_elf).map_err(|e| format!("read MCP ELF: {e}"))?;
        let _ = fs::remove_file(&out_elf);
        let _ = verify_aarch64_elf_and_objdump(&elf_bytes, false, "mcp_aarch64")?;

        // Unknown target rejected cleanly.
        let bad_req = format!(
            "{{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/call\",\"params\":{{\"name\":\"rul_compile_standalone\",\"arguments\":{{\"rls_source\":\"{escaped_rls}\",\"output_path\":\"{escaped_out}\",\"target\":\"mips\"}}}}}}"
        );
        let bad_resp = handle_mcp_request(&bad_req);
        assert!(
            bad_resp.contains("\"isError\":true") && bad_resp.contains("unknown target"),
            "expected MCP error for unknown target, got: {bad_resp}"
        );
    }

    Ok(())
}

// =========================================================================
// AC-2: Structured Core (`v0.5` + `v0.6`), All 8 Exit Programs, Fail-Closed
//       Rejection of `Sys*`/`Chan*`/`Task*`/`Ffi*`, and Native Trap Parity
// =========================================================================
#[test]
fn test_v10_aarch64_structured_and_v05_v06_exits() -> Result<(), String> {
    // 1. Comprehensive structured ISA program covering:
    //    Block/Loop/If/Else/End/Br/BrIf/BrTable, Func/Call/CallArg/CallIndirect/Return,
    //    LocalGet/LocalSet, I64/U8/F64/BoolMask ALU/bitwise/shifts/cmp/Cast,
    //    RegionNew/Grow/Len/Load/Store/Free/Lease/EndLease/Move/Drop,
    //    u8:input / u8:output stdio, ConstDataLen / ConstDataLoad (W^X PF_R).
    {
        let comprehensive_rls = "\
cap NONE
data seg 0 \"HelloRul\"
br_table 0 default=3 targets=0,1,2
call_table 0 funcs=0,1
proof 1 rule=region_decl target=0 lo=0 hi=64 witness=u8:input
proof 2 rule=region_decl target=1 lo=0 hi=64 witness=u8:output
proof 3 rule=region_decl target=2 lo=0 hi=64 witness=i64:plain
proof 4 rule=region_decl target=3 lo=0 hi=64 witness=i64:plain
proof 5 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 6 rule=func_sig target=1 lo=1 hi=i64 witness=i64
proof 7 rule=func_sig target=2 lo=0 hi=none witness=i64
proof 8 rule=func_region_effect func=0 slot=2 pre=leased post=leased
proof 9 rule=func_region_effect func=1 slot=2 pre=leased post=leased
proof 10 rule=func_region_effect func=2 slot=0 pre=owned post=owned
proof 11 rule=func_region_effect func=2 slot=1 pre=owned post=owned
proof 12 rule=func_region_effect func=2 slot=2 pre=owned post=moved
proof 13 rule=func_region_effect func=2 slot=3 pre=owned post=moved
node $f0 = Func i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $p0 = LocalGet i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $k3 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=3
node $z0 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=0
node $v0 = RegionLoad i64x1 fg=0 pol=l1 proof=0 tok=pure a=2 b=$z0
node $m0 = Mul i64x1 fg=0 pol=l1 proof=0 tok=pure a=$p0 b=$k3
node $a0 = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$m0 b=$v0
node $r0 = Return i64x1 fg=0 pol=l1 proof=0 tok=pure a=$a0 b=0
node $e0 = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $f1 = Func i64x1 fg=0 pol=l1 proof=0 tok=pure a=1 b=0
node $p1 = LocalGet i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $k7 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=7
node $a1 = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$p1 b=$k7
node $r1 = Return i64x1 fg=0 pol=l1 proof=0 tok=pure a=$a1 b=0
node $e1 = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $f2 = Func i64x1 fg=0 pol=l1 proof=0 tok=pure a=2 b=0
node $c0 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=0
node $c1 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=1
node $c2 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=2
node $c4 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=4
node $c8 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=8
node $c100 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=100
node $c_neg = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=-17
node $in_len = RegionLen i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $cd_len = ConstDataLen i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $cd_b0 = ConstDataLoad u8x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$c0
node $cd_i0 = Cast i64x1 fg=0 pol=l1 proof=0 tok=pure a=$cd_b0 b=0
node $r2 = RegionNew i64x1 fg=0 pol=l1 proof=0 tok=pure a=2 b=$c2
node $g2 = RegionGrow i64x1 fg=0 pol=l1 proof=0 tok=pure a=2 b=$c4
node $len2 = RegionLen i64x1 fg=0 pol=l1 proof=0 tok=pure a=2 b=0
node $st2 = RegionStore i64x1 fg=0 pol=l1 proof=0 tok=pure a=2 b=$c0 c=$cd_i0
node $ls2 = RegionLease i64x1 fg=0 pol=l1 proof=0 tok=pure a=2 b=0
node $ci0 = CallIndirect i64x1 fg=0 pol=l1 proof=0 tok=pure table=0 idx=$c0 b=$len2 c=none
node $ci1 = CallIndirect i64x1 fg=0 pol=l1 proof=0 tok=pure table=0 idx=$c1 b=$ci0 c=none
node $el2 = RegionEndLease i64x1 fg=0 pol=l1 proof=0 tok=pure a=2 b=0
node $dr3_pre = RegionDrop i64x1 fg=0 pol=l1 proof=0 tok=pure a=3 b=0
node $mv = RegionMove i64x1 fg=0 pol=l1 proof=0 tok=pure a=2 b=3
node $ld3 = RegionLoad i64x1 fg=0 pol=l1 proof=0 tok=pure a=3 b=$c0
node $dr3 = RegionDrop i64x1 fg=0 pol=l1 proof=0 tok=pure a=3 b=0
node $div = Div i64x1 fg=0 pol=l1 proof=0 tok=pure a=$c100 b=$c8
node $rem = Rem i64x1 fg=0 pol=l1 proof=0 tok=pure a=$c_neg b=$c4
node $shl = Shl i64x1 fg=0 pol=l1 proof=0 tok=pure a=$div b=$c2
node $shru = ShrU i64x1 fg=0 pol=l1 proof=0 tok=pure a=$shl b=$c1
node $shrs = ShrS i64x1 fg=0 pol=l1 proof=0 tok=pure a=$c_neg b=$c1
node $bor = BitOr i64x1 fg=0 pol=l1 proof=0 tok=pure a=$shru b=$cd_len
node $bxor = BitXor i64x1 fg=0 pol=l1 proof=0 tok=pure a=$bor b=$shrs
node $cm1 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=-1
node $bnot = BitXor i64x1 fg=0 pol=l1 proof=0 tok=pure a=$bxor b=$cm1
node $fcast = Cast f64x1 fg=0 pol=l1 proof=0 tok=pure a=$ci1 b=0
node $fsq = Sqrt f64x1 fg=0 pol=l1 proof=0 tok=pure a=$fcast b=0
node $ffl = Floor f64x1 fg=0 pol=l1 proof=0 tok=pure a=$fsq b=0
node $fcl = Ceil f64x1 fg=0 pol=l1 proof=0 tok=pure a=$fsq b=0
node $fadd = Add f64x1 fg=0 pol=l1 proof=0 tok=pure a=$ffl b=$fcl
node $fback = Cast i64x1 fg=0 pol=l1 proof=0 tok=pure a=$fadd b=0
node $bt_res_init = LocalSet i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$c0
node $b_out = Block i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $b_c2 = Block i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $b_c1 = Block i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $b_c0 = Block i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $bt = BrTable i64x1 fg=0 pol=l1 proof=0 tok=pure a=$c1 b=0
node $eb0 = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $s_c0 = LocalSet i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$c8
node $br_done0 = Br i64x1 fg=0 pol=l1 proof=0 tok=pure a=2 b=0
node $eb1 = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $s_c1 = LocalSet i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$c100
node $br_done1 = Br i64x1 fg=0 pol=l1 proof=0 tok=pure a=1 b=0
node $eb2 = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $s_c2 = LocalSet i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$c4
node $eb_out = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $bt_val = LocalGet i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $sum1 = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$ci1 b=$ld3
node $sum2 = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$sum1 b=$rem
node $sum3 = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$sum2 b=$bnot
node $sum4 = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$sum3 b=$fback
node $sum5 = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$sum4 b=$bt_val
node $sum6 = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$sum5 b=$in_len
node $rout = RegionNew u8x1 fg=0 pol=l1 proof=0 tok=pure a=1 b=$c2
node $c255 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=255
node $lo8 = BitAnd i64x1 fg=0 pol=l1 proof=0 tok=pure a=$sum6 b=$c255
node $b_out0 = Cast u8x1 fg=0 pol=l1 proof=0 tok=pure a=$lo8 b=0
node $st_o0 = RegionStore u8x1 fg=0 pol=l1 proof=0 tok=pure a=1 b=$c0 c=$b_out0
node $st_o1 = RegionStore u8x1 fg=0 pol=l1 proof=0 tok=pure a=1 b=$c1 c=$cd_b0
node $r2_ret = Return i64x1 fg=0 pol=l1 proof=0 tok=pure a=$sum6 b=0
node $e2 = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
output $f2
";
        let prog = assemble_rls(comprehensive_rls)
            .map_err(|e| format!("comprehensive assemble: {e:?}"))?;
        verify_program(&prog).map_err(|e| format!("comprehensive verify: {e}"))?;
        let (elf, report) = compile_to_elf64_bytes_for_target(&prog, AotTarget::AArch64Linux)
            .map_err(|e| format!("comprehensive aarch64 compile: {e}"))?;
        assert_eq!(report.target, AotTarget::AArch64Linux);
        assert!(!report.avx2_vectorized);
        let disasm = verify_aarch64_elf_and_objdump(&elf, true, "structured_comprehensive")?;
        if !disasm.is_empty() {
            for kw in ["sdiv", "msub", "fcvtzs", "scvtf", "adrp", "ldrsw", "svc"] {
                assert!(
                    disasm.contains(kw),
                    "structured_comprehensive: expected `{kw}` in AArch64 objdump"
                );
            }
        }
        #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
        {
            let _ = assert_aarch64_structured_parity("structured_comprehensive", &prog, b"abc")?;
        }
    }

    // 2. All 5 `v0.5` exit programs (`brainfuck`, `fib`, `quicksort`, `sieve`, `sha256`).
    let v05_programs = ["brainfuck", "fib", "quicksort", "sieve", "sha256"];
    for name in v05_programs {
        let rel = format!("perf/v0_5_exit/{name}.rls");
        let prog = load_repo_rls(&rel)?;
        verify_program(&prog).map_err(|e| format!("v0.5 {name} verify: {e}"))?;
        let (elf, report) = compile_to_elf64_bytes_for_target(&prog, AotTarget::AArch64Linux)
            .map_err(|e| format!("v0.5 {name} aarch64 compile: {e}"))?;
        assert_eq!(report.target, AotTarget::AArch64Linux);
        let _ = verify_aarch64_elf_and_objdump(&elf, !prog.const_data.is_empty(), name)?;
        #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
        {
            let input: Vec<u8> = match name {
                "fib" => 25i64.to_le_bytes().to_vec(),
                "quicksort" => {
                    let mut v = Vec::with_capacity(16);
                    v.extend_from_slice(&256i64.to_le_bytes());
                    v.extend_from_slice(&0x1234_5678_9ABC_DEF0_i64.to_le_bytes());
                    v
                }
                "sieve" => 10_000i64.to_le_bytes().to_vec(),
                "sha256" => b"The quick brown fox jumps over the lazy dog".to_vec(),
                "brainfuck" => b"++++++++[>++++[>++>+++>+++>+<<<<-]>+>+>->>+[<]<-]>>.>---.+++++++..+++.>>.<-.<.+++.------.--------.>>+.>++.".to_vec(),
                _ => Vec::new(),
            };
            let _ = assert_aarch64_structured_parity(name, &prog, &input)?;
        }
    }

    // 3. All 3 linked `v0.6` exit programs (`json_parser`, `kv_store`, `wc_grep`).
    let m_str = load_repo_rls("stdlib/string.rls")?;
    let m_vec = load_repo_rls("stdlib/vec.rls")?;
    let m_map = load_repo_rls("stdlib/hashmap.rls")?;

    let json_prog = {
        let m_app = load_repo_rls("perf/v0_6_exit/json_parser.rls")?;
        let rep = link_modules(&[m_str.clone(), m_vec, m_app], &LinkOptions::default())
            .map_err(|e| format!("link json_parser: {e}"))?;
        assert_eq!(rep.capability_mask, CAP_DIVERGE);
        rep.program
    };
    let kv_prog = {
        let m_app = load_repo_rls("perf/v0_6_exit/kv_store.rls")?;
        let rep = link_modules(&[m_map, m_str.clone(), m_app], &LinkOptions::default())
            .map_err(|e| format!("link kv_store: {e}"))?;
        assert_eq!(rep.capability_mask, CAP_DIVERGE);
        rep.program
    };
    let wc_prog = {
        let m_app = load_repo_rls("perf/v0_6_exit/wc_grep.rls")?;
        let rep = link_modules(&[m_str, m_app], &LinkOptions::default())
            .map_err(|e| format!("link wc_grep: {e}"))?;
        assert_eq!(rep.capability_mask, CAP_DIVERGE);
        rep.program
    };

    for (name, prog, sample_in, expected_out) in [
        (
            "json_parser",
            &json_prog,
            " { \"name\" : \"café 🚀 \\\"ok\\\" \\u0041\" , \"nums\" : [ 0 , -42 , 3.14e-2 , 1E+5 ] , \"flags\" : [ true , false , null ] , \"empty\" : {} } \n".as_bytes(),
            "OK obj=2 arr=2 str=5 num=4 bool=2 null=1 max_depth=2\n".as_bytes(),
        ),
        (
            "kv_store",
            &kv_prog,
            b"COUNT\nSET alpha 42\nSET beta -9223372036854775808\nGET alpha\nGET beta\nDEL alpha\nGET alpha\nCOUNT\n".as_slice(),
            b"0\nOK\nOK\n42\n-9223372036854775808\nOK\nMISS\n1\n".as_slice(),
        ),
        (
            "wc_grep",
            &wc_prog,
            b"needle\nfirst line\nsecond needle here\n\tthird\x0Bword  needle\nno trailing newline needle".as_slice(),
            b"lines=3 words=12 bytes=76 matches=3 digest=6685335052900319498\n".as_slice(),
        ),
    ] {
        verify_program(prog).map_err(|e| format!("v0.6 {name} verify: {e}"))?;
        let (elf, report) = compile_to_elf64_bytes_for_target(prog, AotTarget::AArch64Linux)
            .map_err(|e| format!("v0.6 {name} aarch64 compile: {e}"))?;
        assert_eq!(report.target, AotTarget::AArch64Linux);
        let _ = verify_aarch64_elf_and_objdump(&elf, true, name)?;
        #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
        {
            let stdout = assert_aarch64_structured_parity(name, prog, sample_in)?;
            assert_eq!(stdout, expected_out, "v0.6 {name}: golden output mismatch");
        }
        #[cfg(not(all(target_os = "linux", target_arch = "aarch64")))]
        let _ = (sample_in, expected_out);
    }

    // 4. Smoke-verify that `v0.7` (`Sys*`), `v0.8` (`Chan*`), and `v0.9` (`Ffi*`)
    //    now compile cleanly on `AArch64` (Slice 2 full 105-opcode parity).
    {
        let sys_rls = "\
cap CLOCK
node $z = ConstI64 i64x1 const_i64=1
node $t = SysClockGettime i64x1 a=$z b=0
output $t
";
        let sys_prog = assemble_rls(sys_rls).map_err(|e| format!("sys assemble: {e:?}"))?;
        verify_program(&sys_prog).map_err(|e| format!("sys verify: {e}"))?;
        let (sys_elf, sys_rep) =
            compile_to_elf64_bytes_for_target(&sys_prog, AotTarget::AArch64Linux)
                .map_err(|e| format!("sys compile aarch64: {e}"))?;
        assert_eq!(sys_rep.target, AotTarget::AArch64Linux);
        let sys_disasm = verify_aarch64_elf_and_objdump(&sys_elf, false, "slice2_sys_clock")?;
        if has_llvm_objdump() {
            assert!(
                sys_disasm.contains("svc\t#0") || sys_disasm.contains("svc #0"),
                "SysClockGettime AArch64 disassembly must contain svc #0"
            );
        }

        let chan_rls = "\
cap TASK
chan 0 cap=2 kind=i64
node $v = ConstI64 i64x1 const_i64=1
node $r = ChanTrySend i64x1 a=0 b=$v
output $r
";
        let chan_prog = assemble_rls(chan_rls).map_err(|e| format!("chan assemble: {e:?}"))?;
        verify_program(&chan_prog).map_err(|e| format!("chan verify: {e}"))?;
        let (chan_elf, chan_rep) =
            compile_to_elf64_bytes_for_target(&chan_prog, AotTarget::AArch64Linux)
                .map_err(|e| format!("chan compile aarch64: {e}"))?;
        assert_eq!(chan_rep.target, AotTarget::AArch64Linux);
        let chan_disasm = verify_aarch64_elf_and_objdump(&chan_elf, false, "slice2_chan_send")?;
        if has_llvm_objdump() {
            assert!(
                chan_disasm.contains("ldar")
                    && chan_disasm.contains("stlr")
                    && chan_disasm.contains("ldaxr")
                    && chan_disasm.contains("stlxr"),
                "ChanTrySend AArch64 disassembly must contain acquire/release atomics"
            );
        }

        let ffi_rls = "\
cap FFI
ffi 0 lib=\"libc.so.6\" sym=\"abs\" params=i64 ret=i64
node $cm5 = ConstI64 i64x1 const_i64=-5
node $res = FfiCall i64x1 a=0 b=$cm5 c=none d=none
output $res
";
        let ffi_prog = assemble_rls(ffi_rls).map_err(|e| format!("ffi assemble: {e:?}"))?;
        verify_program(&ffi_prog).map_err(|e| format!("ffi verify: {e}"))?;
        let (ffi_elf, ffi_rep) =
            compile_to_elf64_bytes_for_target(&ffi_prog, AotTarget::AArch64Linux)
                .map_err(|e| format!("ffi compile aarch64: {e}"))?;
        assert_eq!(ffi_rep.target, AotTarget::AArch64Linux);
        let _ = verify_aarch64_dynamic_elf_and_objdump(
            &ffi_elf,
            false,
            &["libc.so.6"],
            1,
            "slice2_ffi_abs",
        )?;
    }

    // 5. Exact trap exit code matrix (`70..=76`): verified & disassembled on all hosts,
    //    and executed natively on `aarch64` Linux.
    {
        let trap_cases: Vec<(&str, &str, &[u8], i32)> = vec![
            (
                "trap70_loop_bound",
                "\
cap NONE
proof 1 rule=func_sig target=0 lo=0 hi=none witness=i64
proof 2 rule=loop_bound target=0 lo=0 hi=4 witness=0
node $f0 = Func i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $lp = Loop i64x1 fg=0 pol=l1 proof=2 tok=pure a=0 b=0
node $br = Br i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $le = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $z = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=0
node $r = Return i64x1 fg=0 pol=l1 proof=0 tok=pure a=$z b=0
node $e = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
output $f0
",
                b"",
                AOT_EXIT_CONTRACT_FAILED,
            ),
            (
                "trap71_region_oob",
                "\
cap NONE
proof 1 rule=region_decl target=0 lo=0 hi=16 witness=i64:plain
proof 2 rule=func_sig target=0 lo=0 hi=none witness=i64
proof 3 rule=func_region_effect func=0 slot=0 pre=owned post=owned
node $f0 = Func i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $c2 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=2
node $c5 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=5
node $rn = RegionNew i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$c2
node $ld = RegionLoad i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$c5
node $r = Return i64x1 fg=0 pol=l1 proof=0 tok=pure a=$ld b=0
node $e = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
output $f0
",
                b"",
                AOT_EXIT_GATHER_OOB,
            ),
            (
                "trap71_constdata_oob",
                "\
cap NONE
data seg 0 \"AB\"
proof 1 rule=func_sig target=0 lo=0 hi=none witness=i64
node $f0 = Func i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $c5 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=5
node $ld = ConstDataLoad u8x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$c5
node $iv = Cast i64x1 fg=0 pol=l1 proof=0 tok=pure a=$ld b=0
node $r = Return i64x1 fg=0 pol=l1 proof=0 tok=pure a=$iv b=0
node $e = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
output $f0
",
                b"",
                AOT_EXIT_GATHER_OOB,
            ),
            (
                "trap72_div_zero",
                "\
cap NONE
proof 1 rule=func_sig target=0 lo=0 hi=none witness=i64
node $f0 = Func i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $c10 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=10
node $c0 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=0
node $d = Div i64x1 fg=0 pol=l1 proof=0 tok=pure a=$c10 b=$c0
node $r = Return i64x1 fg=0 pol=l1 proof=0 tok=pure a=$d b=0
node $e = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
output $f0
",
                b"",
                AOT_EXIT_INT_DIV_ERR,
            ),
            (
                "trap72_i64min_div_neg1",
                "\
cap NONE
proof 1 rule=func_sig target=0 lo=0 hi=none witness=i64
node $f0 = Func i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $cmin = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=-9223372036854775808
node $cm1 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=-1
node $d = Div i64x1 fg=0 pol=l1 proof=0 tok=pure a=$cmin b=$cm1
node $r = Return i64x1 fg=0 pol=l1 proof=0 tok=pure a=$d b=0
node $e = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
output $f0
",
                b"",
                AOT_EXIT_INT_DIV_ERR,
            ),
            (
                "trap72_i64min_rem_neg1",
                "\
cap NONE
proof 1 rule=func_sig target=0 lo=0 hi=none witness=i64
node $f0 = Func i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $cmin = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=-9223372036854775808
node $cm1 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=-1
node $d = Rem i64x1 fg=0 pol=l1 proof=0 tok=pure a=$cmin b=$cm1
node $r = Return i64x1 fg=0 pol=l1 proof=0 tok=pure a=$d b=0
node $e = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
output $f0
",
                b"",
                AOT_EXIT_INT_DIV_ERR,
            ),
            (
                "trap73_cast_nan_i64",
                "\
cap NONE
proof 1 rule=func_sig target=0 lo=0 hi=none witness=i64
node $f0 = Func i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $z = ConstF64 f64x1 fg=0 pol=l1 proof=0 tok=pure const=0.0
node $nan = Div f64x1 fg=0 pol=l1 proof=0 tok=pure a=$z b=$z
node $ci = Cast i64x1 fg=0 pol=l1 proof=0 tok=pure a=$nan b=0
node $r = Return i64x1 fg=0 pol=l1 proof=0 tok=pure a=$ci b=0
node $e = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
output $f0
",
                b"",
                AOT_EXIT_CAST_ERR,
            ),
            (
                "trap73_cast_u8_range",
                "\
cap NONE
proof 1 rule=func_sig target=0 lo=0 hi=none witness=i64
node $f0 = Func i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $big = ConstF64 f64x1 fg=0 pol=l1 proof=0 tok=pure const=256.0
node $cu = Cast u8x1 fg=0 pol=l1 proof=0 tok=pure a=$big b=0
node $ci = Cast i64x1 fg=0 pol=l1 proof=0 tok=pure a=$cu b=0
node $r = Return i64x1 fg=0 pol=l1 proof=0 tok=pure a=$ci b=0
node $e = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
output $f0
",
                b"",
                AOT_EXIT_CAST_ERR,
            ),
            (
                "trap74_region_oom",
                "\
cap NONE
proof 1 rule=region_decl target=0 lo=0 hi=8 witness=i64:plain
proof 2 rule=func_sig target=0 lo=0 hi=none witness=i64
proof 3 rule=func_region_effect func=0 slot=0 pre=owned post=owned
node $f0 = Func i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $c16 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=16
node $rn = RegionNew i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$c16
node $r = Return i64x1 fg=0 pol=l1 proof=0 tok=pure a=$c16 b=0
node $e = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
output $f0
",
                b"",
                AOT_EXIT_REGION_OOM,
            ),
            (
                "trap74_stdin_oversized",
                "\
cap NONE
proof 1 rule=region_decl target=0 lo=0 hi=4 witness=u8:input
proof 2 rule=func_sig target=0 lo=0 hi=none witness=i64
proof 3 rule=func_region_effect func=0 slot=0 pre=owned post=owned
node $f0 = Func i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $l = RegionLen i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $r = Return i64x1 fg=0 pol=l1 proof=0 tok=pure a=$l b=0
node $e = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
output $f0
",
                b"0123456789",
                AOT_EXIT_REGION_OOM,
            ),
            (
                "trap75_call_depth",
                "\
cap DIVERGE
proof 1 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 2 rule=func_sig target=1 lo=0 hi=none witness=i64
node $f0 = Func i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $x = LocalGet i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $c1 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=1
node $nx = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$x b=$c1
node $rc = Call i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$nx c=none
node $r0 = Return i64x1 fg=0 pol=l1 proof=0 tok=pure a=$rc b=0
node $e0 = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $f1 = Func i64x1 fg=0 pol=l1 proof=0 tok=pure a=1 b=0
node $z = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=0
node $c0 = Call i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$z c=none
node $r1 = Return i64x1 fg=0 pol=l1 proof=0 tok=pure a=$c0 b=0
node $e1 = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
output $f1
",
                b"",
                AOT_EXIT_STACK_OVERFLOW,
            ),
            (
                "trap76_call_indirect_oob",
                "\
cap NONE
call_table 0 funcs=0
proof 1 rule=func_sig target=0 lo=0 hi=none witness=i64
proof 2 rule=func_sig target=1 lo=0 hi=none witness=i64
node $f0 = Func i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $z = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=42
node $r0 = Return i64x1 fg=0 pol=l1 proof=0 tok=pure a=$z b=0
node $e0 = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $f1 = Func i64x1 fg=0 pol=l1 proof=0 tok=pure a=1 b=0
node $bad = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=5
node $ci = CallIndirect i64x1 fg=0 pol=l1 proof=0 tok=pure table=0 idx=$bad b=none c=none
node $r1 = Return i64x1 fg=0 pol=l1 proof=0 tok=pure a=$ci b=0
node $e1 = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
output $f1
",
                b"",
                AOT_EXIT_INDIRECT_CALL_OOB,
            ),
        ];

        for (tag, rls, stdin_bytes, expected_exit) in trap_cases {
            let prog = assemble_rls(rls).map_err(|e| format!("{tag} assemble: {e:?}"))?;
            verify_program(&prog).map_err(|e| format!("{tag} verify: {e}"))?;
            let (elf, report) = compile_to_elf64_bytes_for_target(&prog, AotTarget::AArch64Linux)
                .map_err(|e| format!("{tag} compile: {e}"))?;
            assert_eq!(report.target, AotTarget::AArch64Linux);
            let _ = verify_aarch64_elf_and_objdump(&elf, !prog.const_data.is_empty(), tag)?;
            #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
            {
                assert_aarch64_trap_exit(tag, &prog, stdin_bytes, expected_exit)?;
            }
            #[cfg(not(all(target_os = "linux", target_arch = "aarch64")))]
            let _ = (stdin_bytes, expected_exit);
        }
    }

    Ok(())
}

fn load_and_verify_repo_module(rel_path: &str) -> Result<RulProgram, String> {
    let prog = load_repo_rls(rel_path)?;
    verify_module(&prog).map_err(|e| format!("verify_module {rel_path}: {e}"))?;
    Ok(prog)
}

/// Milestone 6b (`v1.0` Slice 2) AC-1: Full 105-opcode `AArch64` parity across all `v0.7`
/// (`Sys*` + sockets + `epoll`), `v0.8` (`Chan*` + `Task*` + `eventfd` + `SysCpuCount`),
/// and `v0.9` (`FfiBuf` + `FfiCall` + out-of-process `Tier 0` FFI bridge worker) opcodes,
/// plus all linked exit programs (`cat`, `wc`, `grep`, `csv_agg`, `http_kv_server <= 64 KiB`,
/// `sqlite_service <= 64 KiB`) with `llvm-objdump --arch=aarch64 -d` verification.
#[expect(
    clippy::too_many_lines,
    reason = "AC-1 exercises all v0.7/v0.8/v0.9 opcodes, FFI bridge worker, and all 6 linked exit programs on AArch64"
)]
#[test]
fn test_v10_aarch64_sys_task_ffi_and_exit_programs() -> Result<(), String> {
    // 1. All 21 `v0.7` OS syscall, socket, and `epoll` opcodes in one verified program.
    {
        let sys_all_rls = "\
cap FS_READ|FS_WRITE|NET|CLOCK|STDIO
proof 1 rule=region_decl target=0 lo=128 hi=4096 witness=u8:plain
proof 2 rule=region_decl target=1 lo=128 hi=4096 witness=u8:plain
proof 3 rule=region_decl target=2 lo=128 hi=4096 witness=i64:plain
proof 4 rule=func_sig target=0 lo=0 hi=none witness=i64
node $f0 = Func i64x1 a=0 b=0
node $z = ConstI64 i64x1 const_i64=0
node $c1 = ConstI64 i64x1 const_i64=1
node $c2 = ConstI64 i64x1 const_i64=2
node $c4 = ConstI64 i64x1 const_i64=4
node $c16 = ConstI64 i64x1 const_i64=16
node $c28 = ConstI64 i64x1 const_i64=28
node $c64 = ConstI64 i64x1 const_i64=64
node $at_fdcwd = ConstI64 i64x1 const_i64=-100
node $o_dir = ConstI64 i64x1 const_i64=65536
node $argc = SysArgc i64x1 a=0 b=0
node $argv = SysArgv i64x1 a=$z b=0 c=$z d=$c64
node $l0 = RegionLease u8x1 a=0 b=0
node $ca_open = CallArg i64x1 a=$z b=$c4 c=$o_dir d=$z
node $ofd = SysOpenAt i64x1 a=$at_fdcwd b=0
node $ca_stat_p = CallArg i64x1 a=$z b=$c4 c=$z
node $st_p = SysStat i64x1 a=$at_fdcwd b=0 c=2 d=$z
node $u0 = RegionEndLease u8x1 a=0 b=0
node $ca_stat_f = CallArg i64x1 a=none b=none c=$z
node $st_f = SysStat i64x1 a=$ofd b=none c=2 d=$z
node $rd = SysRead i64x1 a=$ofd b=1 c=$z d=$c16
node $l1 = RegionLease u8x1 a=1 b=0
node $wr = SysWrite i64x1 a=$c1 b=1 c=$z d=$c4
node $u1 = RegionEndLease u8x1 a=1 b=0
node $cl1 = SysClose i64x1 a=$ofd b=0
node $clk = SysClockGettime i64x1 a=$c1 b=0
node $sk = SysSocket i64x1 a=$c2 b=$c1 c=$z
node $so = SysSetsockopt i64x1 a=$sk b=$c1 c=$c2
node $ls0 = RegionLease u8x1 a=0 b=0
node $bn = SysBind i64x1 a=$sk b=0 c=$z d=$c16
node $cn = SysConnect i64x1 a=$sk b=0 c=$z d=$c16
node $us0 = RegionEndLease u8x1 a=0 b=0
node $li = SysListen i64x1 a=$sk b=$c16
node $ac = SysAccept i64x1 a=$sk b=1 c=$z d=$z
node $gn = SysGetsockname i64x1 a=$sk b=1 c=$z d=$c28
node $ls1 = RegionLease u8x1 a=1 b=0
node $ca_s1 = CallArg i64x1 a=1 b=$c64 c=$c16
node $snt = SysSendTo i64x1 a=$sk b=1 c=$z d=$c4
node $us1 = RegionEndLease u8x1 a=1 b=0
node $ca_r1 = CallArg i64x1 a=1 b=$z c=$c28
node $rcv = SysRecvFrom i64x1 a=$sk b=0 c=$z d=$c16
node $ep = SysEpollCreate i64x1 a=$z b=0
node $ca_ctl = CallArg i64x1 a=$c1 b=$sk
node $ec = SysEpollCtl i64x1 a=$ep b=$c1 c=$sk
node $ca_wt = CallArg i64x1 a=$c4 b=$z
node $ew = SysEpollWait i64x1 a=$ep b=2 c=$z
node $cl2 = SysClose i64x1 a=$ac b=0
node $cl3 = SysClose i64x1 a=$ep b=0
node $cl4 = SysClose i64x1 a=$sk b=0
node $sum0 = Add i64x1 a=$argc b=$argv
node $sum1 = Add i64x1 a=$sum0 b=$st_p
node $sum2 = Add i64x1 a=$sum1 b=$st_f
node $sum3 = Add i64x1 a=$sum2 b=$rd
node $sum4 = Add i64x1 a=$sum3 b=$wr
node $sum5 = Add i64x1 a=$sum4 b=$cl1
node $sum6 = Add i64x1 a=$sum5 b=$clk
node $sum7 = Add i64x1 a=$sum6 b=$so
node $sum8 = Add i64x1 a=$sum7 b=$bn
node $sum9 = Add i64x1 a=$sum8 b=$cn
node $sum10 = Add i64x1 a=$sum9 b=$li
node $sum11 = Add i64x1 a=$sum10 b=$gn
node $sum12 = Add i64x1 a=$sum11 b=$snt
node $sum13 = Add i64x1 a=$sum12 b=$rcv
node $sum14 = Add i64x1 a=$sum13 b=$ec
node $sum15 = Add i64x1 a=$sum14 b=$ew
node $sum16 = Add i64x1 a=$sum15 b=$cl2
node $sum17 = Add i64x1 a=$sum16 b=$cl3
node $sum18 = Add i64x1 a=$sum17 b=$cl4
node $is_neg = CmpLt maskx1 a=$sum18 b=$c28
node $if0 = If i64x1 a=$is_neg b=0
node $ex = SysExit i64x1 a=$z b=0
node $ei0 = End i64x1 a=0 b=0
node $ret = Return i64x1 a=$sum18 b=0
node $end = End i64x1 a=0 b=0
output $f0
";
        let prog = assemble_rls(sys_all_rls).map_err(|e| format!("sys_all assemble: {e:?}"))?;
        verify_program(&prog).map_err(|e| format!("sys_all verify: {e}"))?;
        let (elf, report) = compile_to_elf64_bytes_for_target(&prog, AotTarget::AArch64Linux)
            .map_err(|e| format!("sys_all aarch64 compile: {e}"))?;
        assert_eq!(report.target, AotTarget::AArch64Linux);
        let disasm = verify_aarch64_elf_and_objdump(&elf, false, "v07_all_21_syscalls")?;
        if has_llvm_objdump() {
            assert!(
                disasm.contains("svc\t#0") || disasm.contains("svc #0"),
                "v0.7 syscall disassembly must contain svc #0"
            );
            assert!(
                disasm.contains("ldaxr") && disasm.contains("stlxr"),
                "v0.7 VFD table disassembly must contain ldaxr/stlxr"
            );
        }
    }

    // 2. All 12 `v0.8` concurrency opcodes (`ChanSend`, `ChanRecv`, `ChanTrySend`, `ChanTryRecv`,
    //    `ChanRecvVal`, `ChanClose`, `SysEventfd`, `ChanBindEventfd`, `TaskSpawn`, `TaskJoin`,
    //    `TaskSelf`, `SysCpuCount`), including linear region-channel ownership transfer.
    {
        let conc_all_rls = "\
cap TASK|NET|DIVERGE
chan 0 cap=4 kind=i64
chan 1 cap=4 kind=region:i64 max=16
proof 1 rule=region_decl target=0 lo=0 hi=16 witness=i64:plain
proof 2 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 3 rule=func_sig target=1 lo=0 hi=none witness=i64
proof 4 rule=func_sig target=2 lo=0 hi=none witness=i64
proof 5 rule=func_region_effect func=0 slot=0 pre=moved post=moved
proof 6 rule=func_region_effect func=1 slot=0 pre=moved post=moved
node $p_fn = Func i64x1 a=0 b=0
node $p_arg = LocalGet i64x1 a=0 b=0
node $p_z = ConstI64 i64x1 const_i64=0
node $p_c4 = ConstI64 i64x1 const_i64=4
node $p_c42 = ConstI64 i64x1 const_i64=42
node $p_rn = RegionNew i64x1 a=0 b=$p_c4
node $p_rs = RegionStore i64x1 a=0 b=$p_z c=$p_c42
node $p_sr = ChanSend i64x1 a=1 b=0
node $p_sum = Add i64x1 a=$p_arg b=$p_sr
node $p_ret = Return i64x1 a=$p_sum b=0
node $p_end = End i64x1 a=0 b=0
node $w_fn = Func i64x1 a=1 b=0
node $w_self = TaskSelf i64x1 a=0 b=0
node $w_z = ConstI64 i64x1 const_i64=0
node $w_r0 = ChanRecv i64x1 a=0 b=0
node $w_v = ChanRecvVal i64x1 a=0 b=0
node $w_rr = ChanRecv i64x1 a=1 b=0
node $w_el = RegionLoad i64x1 a=0 b=$w_z
node $w_dr = RegionDrop i64x1 a=0 b=0
node $w_s0 = Add i64x1 a=$w_v b=$w_el
node $w_s1 = Add i64x1 a=$w_s0 b=$w_r0
node $w_s2 = Add i64x1 a=$w_s1 b=$w_rr
node $w_s3 = Add i64x1 a=$w_s2 b=$w_self
node $w_ret = Return i64x1 a=$w_s3 b=0
node $w_end = End i64x1 a=0 b=0
node $m_fn = Func i64x1 a=2 b=0
node $z = ConstI64 i64x1 const_i64=0
node $c1 = ConstI64 i64x1 const_i64=1
node $c7 = ConstI64 i64x1 const_i64=7
node $c42 = ConstI64 i64x1 const_i64=42
node $cpus = SysCpuCount i64x1 a=0 b=0
node $efd = SysEventfd i64x1 a=$z b=$z
node $bnd = ChanBindEventfd i64x1 a=0 b=$efd
node $s_ok = ChanSend i64x1 a=0 b=$c42
node $ts_ok = ChanTrySend i64x1 a=0 b=$c7
node $tr_ok = ChanTryRecv i64x1 a=0 b=0
node $tr_v = ChanRecvVal i64x1 a=0 b=0
node $tp = TaskSpawn i64x1 a=0 b=$c1 c=none
node $tw = TaskSpawn i64x1 a=1 b=none c=none
node $jp = TaskJoin i64x1 a=$tp b=0
node $jw = TaskJoin i64x1 a=$tw b=0
node $cc0 = ChanClose i64x1 a=0 b=0
node $cc1 = ChanClose i64x1 a=1 b=0
node $m_self = TaskSelf i64x1 a=0 b=0
node $a0 = Add i64x1 a=$cpus b=$bnd
node $a1 = Add i64x1 a=$a0 b=$s_ok
node $a2 = Add i64x1 a=$a1 b=$ts_ok
node $a3 = Add i64x1 a=$a2 b=$tr_ok
node $a4 = Add i64x1 a=$a3 b=$tr_v
node $a5 = Add i64x1 a=$a4 b=$jp
node $a6 = Add i64x1 a=$a5 b=$jw
node $a7 = Add i64x1 a=$a6 b=$cc0
node $a8 = Add i64x1 a=$a7 b=$cc1
node $a9 = Add i64x1 a=$a8 b=$m_self
node $m_ret = Return i64x1 a=$a9 b=0
node $m_end = End i64x1 a=0 b=0
output $m_fn
";
        let prog = assemble_rls(conc_all_rls).map_err(|e| format!("conc_all assemble: {e:?}"))?;
        verify_program(&prog).map_err(|e| format!("conc_all verify: {e}"))?;
        let (elf, report) = compile_to_elf64_bytes_for_target(&prog, AotTarget::AArch64Linux)
            .map_err(|e| format!("conc_all aarch64 compile: {e}"))?;
        assert_eq!(report.target, AotTarget::AArch64Linux);
        let disasm = verify_aarch64_elf_and_objdump(&elf, false, "v08_all_12_concurrency")?;
        if has_llvm_objdump() {
            for mnemonic in ["svc", "ldar", "stlr", "ldaxr", "stlxr", "dmb"] {
                assert!(
                    disasm.contains(mnemonic),
                    "v0.8 concurrency AArch64 disassembly missing '{mnemonic}'"
                );
            }
        }
        #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
        {
            let _ = assert_aarch64_structured_parity("v08_conc_all_native", &prog, b"")?;
        }
    }

    // 3. `v0.9` dynamic `ELF64` `CAP_FFI` across `libc.so.6`, `libm.so.6`, `libcrypto.so.3`,
    //    and `libsqlite3.so.0` + out-of-process `Tier 0` FFI bridge worker binary for `AArch64`.
    {
        let ffi_all_rls = "\
cap FFI
data seg 0 \"hello\\0\"
ffi 0 lib=\"libc.so.6\" sym=\"strlen\" params=ptr_nul ret=i64
ffi 1 lib=\"libm.so.6\" sym=\"hypot\" params=f64,f64 ret=f64
ffi 2 lib=\"libcrypto.so.3\" sym=\"SHA256\" params=ptr_ro,i64,ptr_mut ret=void
ffi 3 lib=\"libsqlite3.so.0\" sym=\"sqlite3_libversion_number\" params=none ret=i64
proof 1 rule=region_decl target=0 lo=6 hi=64 witness=u8:plain
proof 2 rule=region_decl target=1 lo=32 hi=64 witness=u8:plain
proof 3 rule=func_sig target=0 lo=0 hi=none witness=i64
node $f0 = Func i64x1 a=0 b=0
node $z = ConstI64 i64x1 const_i64=0
node $n5 = ConstI64 i64x1 const_i64=5
node $n6 = ConstI64 i64x1 const_i64=6
node $n32 = ConstI64 i64x1 const_i64=32
node $i0 = ConstI64 i64x1 const_i64=0
node $i1 = ConstI64 i64x1 const_i64=1
node $i2 = ConstI64 i64x1 const_i64=2
node $i3 = ConstI64 i64x1 const_i64=3
node $i4 = ConstI64 i64x1 const_i64=4
node $i5 = ConstI64 i64x1 const_i64=5
node $c0 = ConstDataLoad u8x1 a=0 b=$i0
node $c1 = ConstDataLoad u8x1 a=0 b=$i1
node $c2 = ConstDataLoad u8x1 a=0 b=$i2
node $c3 = ConstDataLoad u8x1 a=0 b=$i3
node $c4 = ConstDataLoad u8x1 a=0 b=$i4
node $c5 = ConstDataLoad u8x1 a=0 b=$i5
node $w0 = RegionStore u8x1 a=0 b=$i0 c=$c0
node $w1 = RegionStore u8x1 a=0 b=$i1 c=$c1
node $w2 = RegionStore u8x1 a=0 b=$i2 c=$c2
node $w3 = RegionStore u8x1 a=0 b=$i3 c=$c3
node $w4 = RegionStore u8x1 a=0 b=$i4 c=$c4
node $w5 = RegionStore u8x1 a=0 b=$i5 c=$c5
node $l0 = RegionLease u8x1 a=0 b=0
node $b0 = FfiBuf i64x1 a=0 b=ptr_nul c=$z d=$n6
node $slen = FfiCall i64x1 a=0 b=$b0 c=none d=none
node $b1 = FfiBuf i64x1 a=0 b=ptr_ro c=$z d=$n5
node $b2 = FfiBuf i64x1 a=1 b=ptr_mut c=$z d=$n32
node $sha = FfiCall i64x1 a=2 b=$b1 c=$n5 d=$b2
node $u0 = RegionEndLease u8x1 a=0 b=0
node $f3 = ConstF64 f64x1 const=3.0
node $f4 = ConstF64 f64x1 const=4.0
node $hyp = FfiCall f64x1 a=1 b=$f3 c=$f4 d=none
node $hyp_i = Cast i64x1 a=$hyp b=0
node $sqlv = FfiCall i64x1 a=3 b=none c=none d=none
node $sql_pos = CmpGt maskx1 a=$sqlv b=$z
node $sql_ok = Cast i64x1 a=$sql_pos b=0
node $d0 = RegionLoad u8x1 a=1 b=$z
node $d0_i = Cast i64x1 a=$d0 b=0
node $s0 = Add i64x1 a=$slen b=$hyp_i
node $s1 = Add i64x1 a=$s0 b=$sql_ok
node $s2 = Add i64x1 a=$s1 b=$d0_i
node $ret = Return i64x1 a=$s2 b=0
node $end = End i64x1 a=0 b=0
output $f0
";
        let prog = assemble_rls(ffi_all_rls).map_err(|e| format!("ffi_all assemble: {e:?}"))?;
        verify_program(&prog).map_err(|e| format!("ffi_all verify: {e}"))?;
        let (elf, report) = compile_to_elf64_bytes_for_target(&prog, AotTarget::AArch64Linux)
            .map_err(|e| format!("ffi_all aarch64 compile: {e}"))?;
        assert_eq!(report.target, AotTarget::AArch64Linux);
        let _ = verify_aarch64_dynamic_elf_and_objdump(
            &elf,
            true,
            &[
                "libc.so.6",
                "libm.so.6",
                "libcrypto.so.3",
                "libsqlite3.so.0",
            ],
            4,
            "v09_ffi_all_4_libs",
        )?;

        // Also compile and disassemble the AArch64 out-of-process Tier 0 FFI bridge worker.
        let decoded_ffi = prog
            .decode_ffi_meta()
            .map_err(|e| format!("decode ffi_meta: {e:?}"))?;
        let worker_elf =
            compile_ffi_bridge_worker_elf64_for_target(&decoded_ffi, AotTarget::AArch64Linux)
                .map_err(|e| format!("ffi worker aarch64 compile: {e}"))?;
        let worker_disasm = verify_aarch64_dynamic_elf_and_objdump(
            &worker_elf,
            true,
            &[
                "libc.so.6",
                "libm.so.6",
                "libcrypto.so.3",
                "libsqlite3.so.0",
                "libpthread.so.0",
            ],
            6,
            "v09_ffi_bridge_worker_a64",
        )?;
        if has_llvm_objdump() {
            assert!(
                worker_disasm.contains("svc\t#0") || worker_disasm.contains("svc #0"),
                "AArch64 FFI bridge worker must invoke Linux syscalls via svc #0"
            );
            assert!(
                worker_disasm.contains("blr\tx16") || worker_disasm.contains("blr x16"),
                "AArch64 FFI bridge worker must dispatch GOT imports via blr x16"
            );
        }

        #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
        {
            let _ = assert_aarch64_structured_parity("v09_ffi_all_native", &prog, b"")?;
        }
    }

    // 4. All 6 linked `v0.7` / `v0.8` / `v0.9` exit programs on `AotTarget::AArch64Linux`.
    let m_io = load_and_verify_repo_module("stdlib/io.rls")?;
    let m_http = load_and_verify_repo_module("stdlib/http.rls")?;
    let m_sqlite = load_and_verify_repo_module("stdlib/sqlite.rls")?;

    // 4a. `v0.7` exit programs: `cat`, `wc`, `grep`, `csv_agg` (all static ELF64).
    let v07_specs: [(&str, &[&str], &str, bool); 4] = [
        ("cat", &["perf/v0_7_exit/cat.rls"], "cat::main", false),
        ("wc", &["perf/v0_7_exit/wc.rls"], "wc::main", false),
        ("grep", &["perf/v0_7_exit/grep.rls"], "grep::main", false),
        (
            "csv_agg",
            &[
                "perf/v0_7_exit/csv_kernel.rls",
                "perf/v0_7_exit/csv_agg.rls",
            ],
            "csv_agg::main",
            true,
        ),
    ];
    for (name, extra_mods, entry, expect_simd) in v07_specs {
        let mut mods = vec![m_io.clone()];
        for path in extra_mods {
            mods.push(load_and_verify_repo_module(path)?);
        }
        let linked = link_modules(
            &mods,
            &LinkOptions {
                entry_export: Some(entry.to_owned()),
                capability_mask: None,
            },
        )
        .map_err(|e| format!("link v0.7 {name}: {e}"))?;
        verify_program(&linked.program).map_err(|e| format!("verify v0.7 {name}: {e}"))?;
        let (elf, report) =
            compile_to_elf64_bytes_for_target(&linked.program, AotTarget::AArch64Linux)
                .map_err(|e| format!("compile v0.7 {name} aarch64: {e}"))?;
        assert_eq!(report.target, AotTarget::AArch64Linux);
        if expect_simd {
            assert!(
                report.simd_vectorized,
                "linked v0.7 {name} must be NEON SIMD-vectorized on AArch64"
            );
            assert!(!report.avx2_vectorized);
        }
        let disasm = verify_aarch64_elf_and_objdump(
            &elf,
            !linked.program.const_data.is_empty(),
            &format!("v07_exit_{name}"),
        )?;
        if has_llvm_objdump() {
            assert!(
                disasm.contains("svc\t#0") || disasm.contains("svc #0"),
                "v0.7 {name} AArch64 binary must contain svc #0"
            );
        }
    }

    // 4b. `v0.8` exit program: `http_kv_server` (static ELF64 <= 64 KiB).
    {
        let m_srv = load_and_verify_repo_module("perf/v0_8_exit/http_kv_server.rls")?;
        let cap = CAP_TASK | CAP_STDIO | CAP_NET | CAP_DIVERGE;
        let linked = link_modules(
            &[m_io.clone(), m_http.clone(), m_srv],
            &LinkOptions {
                entry_export: Some("http_kv::main".to_owned()),
                capability_mask: Some(cap),
            },
        )
        .map_err(|e| format!("link http_kv_server: {e}"))?;
        verify_program(&linked.program).map_err(|e| format!("verify http_kv_server: {e}"))?;
        let (elf, report) =
            compile_to_elf64_bytes_for_target(&linked.program, AotTarget::AArch64Linux)
                .map_err(|e| format!("compile http_kv_server aarch64: {e}"))?;
        assert_eq!(report.target, AotTarget::AArch64Linux);
        assert!(
            elf.len() <= 65_536,
            "http_kv_server AArch64 static ELF64 {} B exceeds 65,536 B (64 KiB)",
            elf.len()
        );
        let disasm = verify_aarch64_elf_and_objdump(
            &elf,
            !linked.program.const_data.is_empty(),
            "v08_exit_http_kv_server",
        )?;
        if has_llvm_objdump() {
            for mnemonic in ["svc", "ldar", "stlr", "ldaxr", "stlxr"] {
                assert!(
                    disasm.contains(mnemonic),
                    "http_kv_server AArch64 disassembly missing '{mnemonic}'"
                );
            }
        }
    }

    // 4c. `v0.9` exit program: `sqlite_service` (dynamic ELF64 <= 64 KiB).
    {
        let m_svc = load_and_verify_repo_module("perf/v0_9_exit/sqlite_service.rls")?;
        let cap = CAP_FFI | CAP_STDIO | CAP_NET | CAP_DIVERGE;
        let linked = link_modules(
            &[m_io, m_http, m_sqlite, m_svc],
            &LinkOptions {
                entry_export: Some("sqlite_svc::main".to_owned()),
                capability_mask: Some(cap),
            },
        )
        .map_err(|e| format!("link sqlite_service: {e}"))?;
        verify_program(&linked.program).map_err(|e| format!("verify sqlite_service: {e}"))?;
        let (elf, report) =
            compile_to_elf64_bytes_for_target(&linked.program, AotTarget::AArch64Linux)
                .map_err(|e| format!("compile sqlite_service aarch64: {e}"))?;
        assert_eq!(report.target, AotTarget::AArch64Linux);
        assert!(
            elf.len() <= 65_536,
            "sqlite_service AArch64 dynamic ELF64 {} B exceeds 65,536 B (64 KiB)",
            elf.len()
        );
        let svc_ffi = linked
            .program
            .decode_ffi_meta()
            .map_err(|e| format!("decode sqlite_service ffi_meta: {e:?}"))?;
        let disasm = verify_aarch64_dynamic_elf_and_objdump(
            &elf,
            !linked.program.const_data.is_empty(),
            &["libsqlite3.so.0", "libc.so.6", "libcrypto.so.3"],
            svc_ffi.imports.len(),
            "v09_exit_sqlite_service",
        )?;
        if has_llvm_objdump() {
            assert!(
                disasm.contains("svc\t#0") || disasm.contains("svc #0"),
                "sqlite_service AArch64 disassembly must contain svc #0"
            );
            assert!(
                disasm.contains("blr\tx16") || disasm.contains("blr x16"),
                "sqlite_service AArch64 disassembly must call GOT imports via blr x16"
            );
        }
    }

    // 5. Live-`X0` preservation across non-barrier `ChanRecvVal` and `TaskSelf`:
    //    `ChanRecvVal` and `TaskSelf` do not record call/syscall barriers, so `X0` may hold
    //    a live SSA value (`$ok` from `ChanTryRecv` or `arg0` pinned to `X0` in a `Func`).
    {
        let live_x0_rls = "\
cap TASK
chan 0 cap=4 kind=i64
proof 1 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 2 rule=func_sig target=1 lo=0 hi=none witness=i64
node $f0 = Func i64x1 a=0 b=0
node $arg0 = LocalGet i64x1 a=0 b=0
node $me = TaskSelf i64x1 a=0 b=0
node $fsum = Add i64x1 a=$arg0 b=$me
node $f0_ret = Return i64x1 a=$fsum b=0
node $f0_end = End i64x1 a=0 b=0
node $f1 = Func i64x1 a=1 b=0
node $v = ConstI64 i64x1 const_i64=41
node $s = ChanTrySend i64x1 a=0 b=$v
node $ok = ChanTryRecv i64x1 a=0 b=0
node $val = ChanRecvVal i64x1 a=0 b=0
node $csum = Add i64x1 a=$ok b=$val
node $fres = Call i64x1 a=0 b=$csum c=none
node $f1_ret = Return i64x1 a=$fres b=0
node $f1_end = End i64x1 a=0 b=0
output $f1
";
        let prog_x0 =
            assemble_rls(live_x0_rls).map_err(|e| format!("assemble live_x0_rls: {e}"))?;
        verify_program(&prog_x0).map_err(|e| format!("verify live_x0_rls: {e}"))?;
        let (elf_x0, _rep_x0) =
            compile_to_elf64_bytes_for_target(&prog_x0, AotTarget::AArch64Linux)
                .map_err(|e| format!("compile live_x0_rls aarch64: {e}"))?;
        let disasm_x0 =
            verify_aarch64_elf_and_objdump(&elf_x0, false, "v10_live_x0_chan_taskself")?;
        if has_llvm_objdump() {
            // Neither `A64_LAST_CHAN_VAL_OFF (0x8a0)` nor `A64_TASK_SELF_OFF (0x8a8)` may load into `x0`
            // when `x0` already holds live `$ok` / `$arg0`.
            assert!(
                !disasm_x0.contains("ldr\tx0, [x28, #0x8a0]")
                    && !disasm_x0.contains("ldr x0, [x28, #0x8a0]"),
                "ChanRecvVal must not clobber live x0:\n{disasm_x0}"
            );
            assert!(
                !disasm_x0.contains("ldr\tx0, [x28, #0x8a8]")
                    && !disasm_x0.contains("ldr x0, [x28, #0x8a8]"),
                "TaskSelf must not clobber live x0:\n{disasm_x0}"
            );
        }
        #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
        {
            let out = assert_aarch64_structured_parity("live_x0_rls", &prog_x0, b"")?;
            assert_eq!(out, 42i64.to_le_bytes().to_vec());
        }
    }

    Ok(())
}
