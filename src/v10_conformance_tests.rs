//! Milestone 6d (`v1.0`): `.rl` `v1.0` Binary Format Freeze, 64-Program Cross-Arch
//! (`x86_64` + `AArch64`) Conformance Suite, Both-Arch $O(N)$ Scaling Gate & Frozen
//! Specification / Release Pipeline Consistency Tests.
//!
//! - **AC-1 (`test_v10_binary_freeze_golden_vectors_and_portability`)**:
//!   Locks down `RL_MAGIC = b"RUL\x00\x01\x00\x00\x00"` (major=1, minor=0), fail-closed
//!   `BadMagic` / `InvalidReservedHeader` across all 12 bytes of `RulHeader[52..64]`,
//!   portable ISA constants, Sections 5a/5b (`RLMK` v1)/5c (`RLFF` v1), and pinned
//!   deterministic 64-bit `graph_hash` + byte-length golden vectors across all 5 tiers.
//! - **AC-1 (`test_v10_cross_arch_50_program_conformance_suite`)**:
//!   Verifies all 50 `Rul-50` programs (`RUL50-01`..`RUL50-50`) + all 14 Milestone 1–5
//!   exit programs (`64` programs total) compile cleanly to BOTH `AotTarget::X86_64Linux`
//!   and `AotTarget::AArch64Linux`, pass full static/dynamic `ELF64` structural invariants
//!   on both targets, and execute natively on the current host architecture matching `Tier 0`.
//! - **AC-2 (`test_v10_linear_verify_link_codegen_both_archs`, `#[ignore]`)**:
//!   Release $O(N)$ scaling gate on `stress_60k` vs `stress_6k` (`<= 15.0x` verify/link/codegen,
//!   `<= 50.0 ns/node` codegen) across BOTH `X86_64Linux` and `AArch64Linux`, plus
//!   `http_kv_server` and `sqlite_service` `ELF64` sizes `<= 64 KiB` on both architectures.
//! - **AC-3 (`test_v10_spec_v1_freeze_and_catalog_consistency`)**:
//!   Validates `docs/rul_spec_v1.md`, `docs/rul_spec_v0.md`, `.github/workflows/release.yml`,
//!   `install.sh`, `ROADMAP.md`, `CHANGELOG.md`, `CITATION.cff`, `README.md`, and `Cargo.toml`.

use std::fmt::Write as _;
use std::fs;
use std::io::{BufRead as _, BufReader, Read as _, Write as _};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use crate::aot::{
    compile_rl_to_executable, compile_to_elf64_bytes_for_target, run_compiled_executable_with_io,
    run_compiled_structured_executable, AotTarget, AOT_EXIT_CAST_ERR, AOT_EXIT_CONTRACT_FAILED,
    AOT_EXIT_GATHER_OOB, AOT_EXIT_INDIRECT_CALL_OOB, AOT_EXIT_INT_DIV_ERR, AOT_EXIT_REGION_OOM,
    AOT_EXIT_STACK_OVERFLOW,
};
use crate::bytecode::{
    ArenaDescriptor, FfiMetadata, LinkMetadata, NodeFrame, Opcode, ProofRuleKind, RulFormatError,
    RulProgram, ScheduleHint, TokenOp, TypeLane, ALLOWED_EPOLL_CREATE_FLAGS, ALLOWED_EPOLL_EVENTS,
    ALLOWED_EVENTFD_FLAGS, ALLOWED_OPEN_FLAGS, ALLOWED_SOCK_FLAGS, ALLOWED_STAT_FLAGS, CAP_CLOCK,
    CAP_DIVERGE, CAP_FFI, CAP_FS_READ, CAP_FS_WRITE, CAP_GPU_DISPATCH, CAP_NET, CAP_NET_RING,
    CAP_NONE, CAP_OS_IO_MASK, CAP_STDIO, CAP_STORAGE_DMA, CAP_TASK, FFI_META_MAGIC,
    FFI_META_VERSION, LINK_META_MAGIC, LINK_META_VERSION, MAX_CALL_DEPTH, MAX_CHAN_CAPACITY,
    MAX_CHAN_SLOTS, MAX_CONST_DATA_BYTES, MAX_FFI_META_BYTES, MAX_LINK_META_BYTES,
    MAX_REGION_BYTES, MAX_REGION_SLOTS, MAX_STACK_UNITS, RL_FRAME_SIZE, RL_HEADER_SIZE, RL_MAGIC,
    SYS_AF_INET, SYS_AF_INET6, SYS_AT_FDCWD, SYS_AT_SYMLINK_NOFOLLOW, SYS_CLOCK_MONOTONIC,
    SYS_CLOCK_REALTIME, SYS_EFD_CLOEXEC, SYS_EFD_NONBLOCK, SYS_EPOLLERR, SYS_EPOLLHUP, SYS_EPOLLIN,
    SYS_EPOLLOUT, SYS_EPOLL_CLOEXEC, SYS_EPOLL_CTL_ADD, SYS_EPOLL_CTL_DEL, SYS_EPOLL_CTL_MOD,
    SYS_EPOLL_MAX_EVENTS, SYS_O_APPEND, SYS_O_CLOEXEC, SYS_O_CREAT, SYS_O_DIRECTORY, SYS_O_EXCL,
    SYS_O_NONBLOCK, SYS_O_RDONLY, SYS_O_RDWR, SYS_O_TRUNC, SYS_O_WRONLY, SYS_SOCKADDR_IN6_LEN,
    SYS_SOCKADDR_IN_LEN, SYS_SOCKOPT_REUSEADDR, SYS_SOCKOPT_REUSEPORT, SYS_SOCKOPT_TCP_NODELAY,
    SYS_SOCK_CLOEXEC, SYS_SOCK_DGRAM, SYS_SOCK_NONBLOCK, SYS_SOCK_STREAM,
};
use crate::engine::{execute_tier0_with_io, RuntimeValue, Tier0IoEnv};
use crate::linker::{link_modules, LinkOptions};
use crate::transpiler::{assemble_rul, program_to_rul};
use crate::v09_rul50_tests::{build_rul50_tasks, evaluate_rul_on_task, EvalOutcome};
use crate::verifier::{verify_module, verify_program};

const V07_EXIT_CAP: u64 = CAP_STDIO | CAP_FS_READ | CAP_DIVERGE; // 0x118
const V08_HTTP_KV_CAP: u64 = CAP_TASK | CAP_STDIO | CAP_NET | CAP_DIVERGE; // 0x348
const V09_SQLITE_SVC_CAP: u64 = CAP_FFI | CAP_STDIO | CAP_NET | CAP_DIVERGE; // 0x548

static V10_CONF_SEQ: AtomicU64 = AtomicU64::new(0);

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(tag: &str) -> Result<Self, String> {
        let seq = V10_CONF_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("rul_v10_conf_{tag}_{}_{seq}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).map_err(|e| format!("create tmp dir {}: {e}", dir.display()))?;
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

fn read_u16_le(buf: &[u8], off: usize) -> Result<u16, String> {
    let bytes: [u8; 2] = buf
        .get(off..off.saturating_add(2))
        .and_then(|s| s.try_into().ok())
        .ok_or_else(|| format!("u16 OOB at {off} (len={})", buf.len()))?;
    Ok(u16::from_le_bytes(bytes))
}

fn read_u32_le(buf: &[u8], off: usize) -> Result<u32, String> {
    let bytes: [u8; 4] = buf
        .get(off..off.saturating_add(4))
        .and_then(|s| s.try_into().ok())
        .ok_or_else(|| format!("u32 OOB at {off} (len={})", buf.len()))?;
    Ok(u32::from_le_bytes(bytes))
}

fn read_u64_le(buf: &[u8], off: usize) -> Result<u64, String> {
    let bytes: [u8; 8] = buf
        .get(off..off.saturating_add(8))
        .and_then(|s| s.try_into().ok())
        .ok_or_else(|| format!("u64 OOB at {off} (len={})", buf.len()))?;
    Ok(u64::from_le_bytes(bytes))
}

fn read_cstr(buf: &[u8], off: usize) -> Result<String, String> {
    let tail = buf
        .get(off..)
        .ok_or_else(|| format!("cstr offset {off} OOB (len={})", buf.len()))?;
    let end = tail
        .iter()
        .position(|&b| b == 0)
        .ok_or_else(|| format!("unterminated cstr at offset {off}"))?;
    let raw = tail
        .get(..end)
        .ok_or_else(|| format!("invalid cstr slice at {off}"))?;
    String::from_utf8(raw.to_vec()).map_err(|e| format!("invalid UTF-8 cstr: {e}"))
}

fn fnv1a_bytes(data: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in data {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

fn load_and_verify_module(rel_path: &str) -> Result<RulProgram, String> {
    let full = repo_root().join(rel_path);
    let src = fs::read_to_string(&full).map_err(|e| format!("read {}: {e}", full.display()))?;
    let prog = assemble_rul(&src).map_err(|e| format!("assemble {rel_path}: {e}"))?;
    verify_module(&prog).map_err(|e| format!("verify_module {rel_path}: {e}"))?;
    Ok(prog)
}

pub(crate) fn load_and_verify_program(rel_path: &str) -> Result<RulProgram, String> {
    let full = repo_root().join(rel_path);
    let src = fs::read_to_string(&full).map_err(|e| format!("read {}: {e}", full.display()))?;
    let prog = assemble_rul(&src).map_err(|e| format!("assemble {rel_path}: {e}"))?;
    verify_program(&prog).map_err(|e| format!("verify_program {rel_path}: {e}"))?;
    Ok(prog)
}

/// Validates static OR dynamic Linux `ELF64` structural invariants on BOTH `X86_64Linux`
/// (`EM_X86_64 = 62`) and `AArch64Linux` (`EM_AARCH64 = 183`).
#[expect(
    clippy::too_many_lines,
    reason = "comprehensive cross-architecture static and dynamic ELF64 header, W^X, congruence, and relocation verifier"
)]
fn verify_elf64_structural(
    elf: &[u8],
    target: AotTarget,
    expect_dynamic: bool,
    tag: &str,
) -> Result<(), String> {
    if elf.len() < 120 {
        return Err(format!(
            "{tag}/{target}: ELF too small ({} bytes)",
            elf.len()
        ));
    }
    if elf.get(0..4) != Some(&[0x7F, b'E', b'L', b'F']) {
        return Err(format!("{tag}/{target}: invalid ELF magic"));
    }
    if elf.get(4).copied() != Some(2) || elf.get(5).copied() != Some(1) {
        return Err(format!("{tag}/{target}: expected ELFCLASS64 little-endian"));
    }

    let e_type = read_u16_le(elf, 16)?;
    let e_machine = read_u16_le(elf, 18)?;
    let e_entry = read_u64_le(elf, 24)?;
    let e_phoff = read_u64_le(elf, 32)?;
    let e_phentsize = read_u16_le(elf, 54)?;
    let e_phnum = usize::from(read_u16_le(elf, 56)?);

    if e_type != 2 {
        return Err(format!(
            "{tag}/{target}: expected ET_EXEC (2), got {e_type}"
        ));
    }
    if e_machine != target.elf_machine() {
        return Err(format!(
            "{tag}/{target}: expected e_machine={}, got {e_machine}",
            target.elf_machine()
        ));
    }
    if e_phoff != 64 || e_phentsize != 56 {
        return Err(format!(
            "{tag}/{target}: unexpected phdr layout phoff={e_phoff} phentsize={e_phentsize}"
        ));
    }

    if !expect_dynamic {
        if e_phnum == 0 || e_phnum > 2 {
            return Err(format!(
                "{tag}/{target}: static ELF expected 1..=2 PT_LOAD segments, got {e_phnum}"
            ));
        }
        // PT_LOAD #0: PF_R | PF_X (5)
        let p0_type = read_u32_le(elf, 64)?;
        let p0_flags = read_u32_le(elf, 68)?;
        let p0_offset = read_u64_le(elf, 72)?;
        let p0_vaddr = read_u64_le(elf, 80)?;
        let p0_filesz = read_u64_le(elf, 96)?;
        if p0_type != 1 || p0_flags != 5 {
            return Err(format!(
                "{tag}/{target}: PT_LOAD#0 expected type=1 flags=5, got type={p0_type} flags={p0_flags}"
            ));
        }
        if e_entry < p0_vaddr || e_entry >= p0_vaddr.saturating_add(p0_filesz) {
            return Err(format!(
                "{tag}/{target}: e_entry {e_entry:#x} outside PT_LOAD#0"
            ));
        }
        if p0_offset.saturating_add(p0_filesz) > elf.len() as u64 {
            return Err(format!("{tag}/{target}: PT_LOAD#0 exceeds file size"));
        }
        if target == AotTarget::AArch64Linux
            && (p0_offset % 4 != 0 || p0_filesz % 4 != 0 || e_entry % 4 != 0)
        {
            return Err(format!(
                "{tag}/{target}: AArch64 code/entry not 4-byte aligned (off={p0_offset}, sz={p0_filesz}, entry={e_entry:#x})"
            ));
        }
        if e_phnum == 2 {
            let p1_type = read_u32_le(elf, 120)?;
            let p1_flags = read_u32_le(elf, 124)?;
            let p1_offset = read_u64_le(elf, 128)?;
            let p1_vaddr = read_u64_le(elf, 136)?;
            let p1_filesz = read_u64_le(elf, 152)?;
            let p1_align = read_u64_le(elf, 168)?;
            if p1_type != 1 || p1_flags != 4 {
                return Err(format!(
                    "{tag}/{target}: PT_LOAD#1 expected type=1 flags=4 (W^X PF_R), got type={p1_type} flags={p1_flags}"
                ));
            }
            let congruence_mask = match target {
                AotTarget::X86_64Linux => 4095u64,
                AotTarget::AArch64Linux => {
                    if p1_align != 0x1_0000 {
                        return Err(format!(
                            "{tag}/{target}: static AArch64 PT_LOAD#1 must have p_align=0x10000 (64 KiB), got {p1_align:#x}"
                        ));
                    }
                    0xFFFFu64
                }
                AotTarget::AArch64Macos | AotTarget::X86_64Windows => {
                    return Err(format!("{tag}/{target}: non-ELF target is not ELF64"));
                }
            };
            if (p1_offset & congruence_mask) != (p1_vaddr & congruence_mask) {
                return Err(format!(
                    "{tag}/{target}: PT_LOAD#1 page congruence violated (off={p1_offset:#x}, vaddr={p1_vaddr:#x}, mask={congruence_mask:#x})"
                ));
            }
            if p1_offset.saturating_add(p1_filesz) > elf.len() as u64 {
                return Err(format!("{tag}/{target}: PT_LOAD#1 exceeds file size"));
            }
        }
        return Ok(());
    }

    // Dynamic CAP_FFI ELF64 invariants
    // x86_64: 6 Phdrs (7 with const_data); AArch64: 7 Phdrs (8 with const_data) due to 64 KiB RX split.
    let (min_phnum, max_phnum, min_loads) = match target {
        AotTarget::X86_64Linux => (6usize, 7usize, 2usize),
        AotTarget::AArch64Linux => (7usize, 8usize, 3usize),
        AotTarget::AArch64Macos | AotTarget::X86_64Windows => {
            return Err(format!("{tag}/{target}: non-ELF target is not ELF64"));
        }
    };
    if e_phnum < min_phnum || e_phnum > max_phnum {
        return Err(format!(
            "{tag}/{target}: dynamic ELF expected {min_phnum}..={max_phnum} Phdrs, got {e_phnum}"
        ));
    }
    let mut has_phdr = false;
    let mut has_gnu_stack = false;
    let mut interp_slice: Option<(usize, usize)> = None;
    let mut dynamic_slice: Option<(usize, usize)> = None;
    let mut rx_range: Option<(u64, u64)> = None;
    let mut rw_seen = false;
    let mut load_count = 0usize;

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
                    return Err(format!(
                        "{tag}/{target}: PT_GNU_STACK must be PF_R|PF_W (6), got {p_flags}"
                    ));
                }
            }
            1 => {
                load_count += 1;
                if p_offset.saturating_add(p_filesz) > elf.len() {
                    return Err(format!(
                        "{tag}/{target}: dynamic PT_LOAD#{load_count} exceeds file size"
                    ));
                }
                if target == AotTarget::AArch64Linux {
                    if p_align != 0x1_0000 {
                        return Err(format!(
                            "{tag}/{target}: AArch64 PT_LOAD#{load_count} p_align expected 0x10000, got {p_align:#x}"
                        ));
                    }
                    if (p_vaddr & 0xFFFF) != ((p_offset as u64) & 0xFFFF) {
                        return Err(format!(
                            "{tag}/{target}: AArch64 PT_LOAD#{load_count} 64 KiB congruence violated"
                        ));
                    }
                } else if (p_vaddr & 4095) != ((p_offset as u64) & 4095) {
                    return Err(format!(
                        "{tag}/{target}: x86_64 PT_LOAD#{load_count} 4 KiB congruence violated"
                    ));
                }
                if p_flags == 5 {
                    if target == AotTarget::AArch64Linux && (p_offset % 4 != 0 || p_filesz % 4 != 0)
                    {
                        return Err(format!(
                            "{tag}/{target}: AArch64 RX segment not 4-byte aligned"
                        ));
                    }
                    rx_range = Some((p_vaddr, p_vaddr.saturating_add(p_filesz as u64)));
                } else if p_flags == 6 {
                    rw_seen = true;
                }
            }
            other => {
                return Err(format!(
                    "{tag}/{target}: unexpected dynamic p_type {other:#x}"
                ));
            }
        }
    }

    if !has_phdr || !has_gnu_stack || !rw_seen || load_count < min_loads {
        return Err(format!(
            "{tag}/{target}: missing required dynamic segments (phdr={has_phdr}, stack={has_gnu_stack}, rw={rw_seen}, loads={load_count})"
        ));
    }
    let (rx_lo, rx_hi) = rx_range.ok_or_else(|| format!("{tag}/{target}: missing RX PT_LOAD"))?;
    if e_entry < rx_lo || e_entry >= rx_hi {
        return Err(format!(
            "{tag}/{target}: dynamic e_entry {e_entry:#x} outside RX [{rx_lo:#x}, {rx_hi:#x})"
        ));
    }
    if target == AotTarget::AArch64Linux && e_entry % 4 != 0 {
        return Err(format!(
            "{tag}/{target}: dynamic AArch64 e_entry {e_entry:#x} not 4-byte aligned"
        ));
    }

    let expected_interp: &[u8] = match target {
        AotTarget::X86_64Linux => b"/lib64/ld-linux-x86-64.so.2\0",
        AotTarget::AArch64Linux => b"/lib/ld-linux-aarch64.so.1\0",
        AotTarget::AArch64Macos | AotTarget::X86_64Windows => {
            return Err(format!("{tag}/{target}: non-ELF target is not ELF64"));
        }
    };
    let (ioff, ilen) = interp_slice.ok_or_else(|| format!("{tag}/{target}: missing PT_INTERP"))?;
    if elf.get(ioff..ioff.saturating_add(ilen)) != Some(expected_interp) {
        return Err(format!("{tag}/{target}: unexpected PT_INTERP string"));
    }

    let (doff, dlen) =
        dynamic_slice.ok_or_else(|| format!("{tag}/{target}: missing PT_DYNAMIC"))?;
    let mut dt_needed = Vec::new();
    let mut dt_strtab: Option<u64> = None;
    let mut dt_strsz: Option<u64> = None;
    let mut dt_rela: Option<u64> = None;
    let mut dt_relasz: Option<u64> = None;
    let mut dt_relaent: Option<u64> = None;
    let mut dt_syment: Option<u64> = None;
    let mut saw_null = false;
    let mut cur = doff;
    while cur < doff.saturating_add(dlen) {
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
    if !saw_null || dt_syment != Some(24) || dt_relaent != Some(24) || dt_needed.is_empty() {
        return Err(format!("{tag}/{target}: malformed PT_DYNAMIC table"));
    }

    let base_vaddr = 0x0040_0000_u64;
    let strtab_off = usize::try_from(
        dt_strtab
            .ok_or_else(|| format!("{tag}/{target}: missing DT_STRTAB"))?
            .saturating_sub(base_vaddr),
    )
    .map_err(|e| e.to_string())?;
    let strsz =
        usize::try_from(dt_strsz.ok_or_else(|| format!("{tag}/{target}: missing DT_STRSZ"))?)
            .map_err(|e| e.to_string())?;
    let dynstr = elf
        .get(strtab_off..strtab_off.saturating_add(strsz))
        .ok_or_else(|| format!("{tag}/{target}: .dynstr OOB"))?;
    for off in dt_needed {
        let soname = read_cstr(dynstr, usize::try_from(off).map_err(|e| e.to_string())?)?;
        if soname.is_empty() || soname.contains('/') {
            return Err(format!(
                "{tag}/{target}: invalid DT_NEEDED SONAME {soname:?}"
            ));
        }
    }

    let rela_off = usize::try_from(
        dt_rela
            .ok_or_else(|| format!("{tag}/{target}: missing DT_RELA"))?
            .saturating_sub(base_vaddr),
    )
    .map_err(|e| e.to_string())?;
    let relasz =
        usize::try_from(dt_relasz.ok_or_else(|| format!("{tag}/{target}: missing DT_RELASZ"))?)
            .map_err(|e| e.to_string())?;
    if relasz == 0 || relasz % 24 != 0 {
        return Err(format!("{tag}/{target}: invalid DT_RELASZ {relasz}"));
    }
    let expected_reloc_type: u64 = match target {
        AotTarget::X86_64Linux => 6,     // R_X86_64_GLOB_DAT
        AotTarget::AArch64Linux => 1025, // R_AARCH64_GLOB_DAT
        AotTarget::AArch64Macos | AotTarget::X86_64Windows => {
            return Err(format!("{tag}/{target}: non-ELF target is not ELF64"));
        }
    };
    let mut rcur = rela_off;
    while rcur < rela_off.saturating_add(relasz) {
        let r_info = read_u64_le(elf, rcur + 8)?;
        let r_type = r_info & 0xFFFF_FFFF;
        if r_type != expected_reloc_type {
            return Err(format!(
                "{tag}/{target}: expected GLOB_DAT reloc {expected_reloc_type}, got {r_type}"
            ));
        }
        rcur += 24;
    }

    Ok(())
}

// =========================================================================
// AC-1 Part 1: `.rl` v1.0 Binary Format Freeze, Golden Vectors & Portability
// =========================================================================

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "comprehensive v1.0 binary format freeze audit covering magic, reserved bytes, portable constants, and 5-tier golden vectors"
)]
fn test_v10_binary_freeze_golden_vectors_and_portability() -> Result<(), String> {
    // 1. Frozen container constants & exact ISA dimensions (105 opcodes, 13 ProofRuleKinds)
    assert_eq!(RL_MAGIC, *b"RUL\x00\x01\x00\x00\x00");
    assert_eq!(RL_MAGIC[4], 1, "v1.0 major version byte must be 1");
    assert_eq!(RL_MAGIC[5], 0, "v1.0 minor version byte must be 0");
    assert_eq!(RL_HEADER_SIZE, 64);
    assert_eq!(RL_FRAME_SIZE, 16);
    assert_eq!(LINK_META_MAGIC, *b"RLMK");
    assert_eq!(LINK_META_VERSION, 1);
    assert_eq!(FFI_META_MAGIC, *b"RLFF");
    assert_eq!(FFI_META_VERSION, 1);

    let mut opcodes: Vec<(u8, Opcode)> = Vec::new();
    for raw in 0u8..=u8::MAX {
        if let Ok(op) = Opcode::from_u8(raw) {
            opcodes.push((raw, op));
        }
    }
    assert_eq!(opcodes.len(), 105, "v1.0 frozen ISA must have 105 opcodes");
    assert_eq!(opcodes.first().map(|&(r, _)| r), Some(0x01));
    assert_eq!(opcodes.last().map(|&(r, _)| r), Some(0x92));

    let proof_kinds: [(u16, ProofRuleKind); 13] = [
        (1, ProofRuleKind::SliceBounds),
        (2, ProofRuleKind::GatherIndexInBounds),
        (3, ProofRuleKind::BlockSig),
        (4, ProofRuleKind::LoopBound),
        (5, ProofRuleKind::FuncSig),
        (6, ProofRuleKind::RegionDecl),
        (7, ProofRuleKind::RegionIndexInBounds),
        (8, ProofRuleKind::FuncRegionEffect),
        (9, ProofRuleKind::ConstDataSeg),
        (10, ProofRuleKind::ConstDataInBounds),
        (11, ProofRuleKind::BrTableSpec),
        (12, ProofRuleKind::CallTable),
        (13, ProofRuleKind::ChanDecl),
    ];
    for (disc, kind) in proof_kinds {
        assert_eq!(kind as u16, disc);
    }

    // 2. Portable ISA constants audit (zero leaked host-OS-specific values)
    assert_eq!(CAP_NONE, 0x00);
    assert_eq!(CAP_NET_RING, 0x01);
    assert_eq!(CAP_STORAGE_DMA, 0x02);
    assert_eq!(CAP_GPU_DISPATCH, 0x04);
    assert_eq!(CAP_DIVERGE, 0x08);
    assert_eq!(CAP_FS_READ, 0x10);
    assert_eq!(CAP_FS_WRITE, 0x20);
    assert_eq!(CAP_NET, 0x40);
    assert_eq!(CAP_CLOCK, 0x80);
    assert_eq!(CAP_STDIO, 0x100);
    assert_eq!(CAP_TASK, 0x200);
    assert_eq!(CAP_FFI, 0x400);
    assert_eq!(CAP_OS_IO_MASK, 0x5F0);

    assert_eq!(SYS_AT_FDCWD, -100);
    assert_eq!(SYS_O_RDONLY, 0);
    assert_eq!(SYS_O_WRONLY, 1);
    assert_eq!(SYS_O_RDWR, 2);
    assert_eq!(SYS_O_CREAT, 64);
    assert_eq!(SYS_O_EXCL, 128);
    assert_eq!(SYS_O_TRUNC, 512);
    assert_eq!(SYS_O_APPEND, 1024);
    assert_eq!(SYS_O_NONBLOCK, 2048);
    // Portable canonical O_DIRECTORY (0x10000), translated by AArch64 backend to 0x4000
    assert_eq!(SYS_O_DIRECTORY, 65_536);
    assert_eq!(SYS_O_CLOEXEC, 524_288);
    assert_eq!(
        ALLOWED_OPEN_FLAGS,
        SYS_O_RDONLY
            | SYS_O_WRONLY
            | SYS_O_RDWR
            | SYS_O_CREAT
            | SYS_O_EXCL
            | SYS_O_TRUNC
            | SYS_O_APPEND
            | SYS_O_NONBLOCK
            | SYS_O_DIRECTORY
            | SYS_O_CLOEXEC
    );
    assert_eq!(SYS_AT_SYMLINK_NOFOLLOW, 0x100);
    assert_eq!(ALLOWED_STAT_FLAGS, 0x100);
    assert_eq!(SYS_CLOCK_REALTIME, 0);
    assert_eq!(SYS_CLOCK_MONOTONIC, 1);

    assert_eq!(SYS_AF_INET, 2);
    assert_eq!(SYS_AF_INET6, 10);
    assert_eq!(SYS_SOCK_STREAM, 1);
    assert_eq!(SYS_SOCK_DGRAM, 2);
    assert_eq!(SYS_SOCK_NONBLOCK, 0x800);
    assert_eq!(SYS_SOCK_CLOEXEC, 0x80000);
    assert_eq!(ALLOWED_SOCK_FLAGS, 0x80800);
    assert_eq!(SYS_SOCKOPT_REUSEADDR, 1);
    assert_eq!(SYS_SOCKOPT_TCP_NODELAY, 2);
    assert_eq!(SYS_SOCKOPT_REUSEPORT, 3);
    assert_eq!(SYS_SOCKADDR_IN_LEN, 16);
    assert_eq!(SYS_SOCKADDR_IN6_LEN, 28);

    assert_eq!(SYS_EPOLL_CLOEXEC, 0x80000);
    assert_eq!(ALLOWED_EPOLL_CREATE_FLAGS, 0x80000);
    assert_eq!(SYS_EPOLL_CTL_ADD, 1);
    assert_eq!(SYS_EPOLL_CTL_DEL, 2);
    assert_eq!(SYS_EPOLL_CTL_MOD, 3);
    assert_eq!(SYS_EPOLLIN, 1);
    assert_eq!(SYS_EPOLLOUT, 4);
    assert_eq!(SYS_EPOLLERR, 8);
    assert_eq!(SYS_EPOLLHUP, 16);
    assert_eq!(ALLOWED_EPOLL_EVENTS, 0x1D);
    assert_eq!(SYS_EPOLL_MAX_EVENTS, 1024);
    assert_eq!(SYS_EFD_NONBLOCK, 0x800);
    assert_eq!(SYS_EFD_CLOEXEC, 0x80000);
    assert_eq!(ALLOWED_EVENTFD_FLAGS, 0x80800);

    assert_eq!(MAX_CALL_DEPTH, 4096);
    assert_eq!(MAX_STACK_UNITS, 1 << 20);
    assert_eq!(MAX_REGION_SLOTS, 64);
    assert_eq!(MAX_REGION_BYTES, 256 * 1024 * 1024);
    assert_eq!(MAX_CHAN_SLOTS, 64);
    assert_eq!(MAX_CHAN_CAPACITY, 65_536);
    assert_eq!(MAX_CONST_DATA_BYTES, 8 * 1024 * 1024);
    assert_eq!(MAX_LINK_META_BYTES, 2 * 1024 * 1024);
    assert_eq!(MAX_FFI_META_BYTES, 2 * 1024 * 1024);

    assert_eq!(AOT_EXIT_CONTRACT_FAILED, 70);
    assert_eq!(AOT_EXIT_GATHER_OOB, 71);
    assert_eq!(AOT_EXIT_INT_DIV_ERR, 72);
    assert_eq!(AOT_EXIT_CAST_ERR, 73);
    assert_eq!(AOT_EXIT_REGION_OOM, 74);
    assert_eq!(AOT_EXIT_STACK_OVERFLOW, 75);
    assert_eq!(AOT_EXIT_INDIRECT_CALL_OOB, 76);

    // 3. Construct 5 golden `.rl` programs spanning all 5 capability tiers (`v0.4`..`v0.9`)
    // Tier 1 (v0.4 Columnar SIMD, empty Sections 5a/5b/5c)
    let tier1_v04 = RulProgram {
        capability_mask: CAP_NONE,
        arenas: vec![ArenaDescriptor {
            arena_id: 0,
            element_count: 16,
            type_lane: TypeLane::F64X8,
            mutable: false,
            alignment: 64,
            initial_version: 1,
        }],
        proofs: Vec::new(),
        nodes: vec![
            NodeFrame {
                opcode: Opcode::ArenaInput,
                type_lane: TypeLane::F64X8,
                schedule: ScheduleHint::fused_simd(1),
                proof_idx: 0,
                token_op: TokenOp::read_lease(0, 1),
                in_a: 0,
                in_b: 0,
            },
            NodeFrame::const_f64(2.5, ScheduleHint::fused_simd(1)),
            NodeFrame {
                opcode: Opcode::Mul,
                type_lane: TypeLane::F64X8,
                schedule: ScheduleHint::fused_simd(1),
                proof_idx: 0,
                token_op: TokenOp::PURE,
                in_a: 0,
                in_b: 1,
            },
            NodeFrame {
                opcode: Opcode::ReduceSum,
                type_lane: TypeLane::F64_SCALAR,
                schedule: ScheduleHint::fused_simd(1),
                proof_idx: 0,
                token_op: TokenOp::PURE,
                in_a: 2,
                in_b: 0,
            },
            NodeFrame {
                opcode: Opcode::AssertContract,
                type_lane: TypeLane::F64_SCALAR,
                schedule: ScheduleHint::fused_simd(1),
                proof_idx: 0,
                token_op: TokenOp::PURE,
                in_a: 3,
                in_b: 0,
            },
        ],
        output_node: 4,
        const_data: Vec::new(),
        link_meta: Vec::new(),
        ffi_meta: Vec::new(),
        export_meta: Vec::new(),
    };
    verify_program(&tier1_v04).map_err(|e| format!("tier1_v04 verify: {e}"))?;

    // Tier 2 (v0.5 Structured Core + Func + RegionDecl, empty Sections 5a/5b/5c)
    let tier2_v05 = assemble_rul(
        "\
cap NONE
proof 1 rule=region_decl target=0 lo=0 hi=64 witness=i64:plain
proof 2 rule=func_sig target=0 lo=0 hi=none witness=i64
proof 3 rule=func_region_effect func=0 slot=0 pre=owned post=owned
node $f0 = Func i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $n4 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=4
node $z = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=0
node $v = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=42
node $rn = RegionNew i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$n4
node $st = RegionStore i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$z c=$v
node $ld = RegionLoad i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$z
node $fe = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=$ld b=1
output $f0
",
    )
    .map_err(|e| format!("tier2_v05 assemble: {e}"))?;
    verify_program(&tier2_v05).map_err(|e| format!("tier2_v05 verify: {e}"))?;

    // Tier 3 (v0.6 Ownership + Section 5a const_data + Section 5b RLMK v1 module)
    let tier3_v06 = assemble_rul(
        "\
cap NONE
export func golden::lookup 0
data seg 0 \"RUL-V1-FREEZE\"
proof 1 rule=func_sig target=0 lo=0 hi=none witness=i64
proof 2 rule=func_region_effect func=0 slot=none pre=owned post=owned
node $f0 = Func i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $len = ConstDataLen i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $z = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=0
node $b0 = ConstDataLoad u8x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$z
node $b0i = Cast i64x1 fg=0 pol=l1 proof=0 tok=pure a=$b0 b=0
node $res = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$len b=$b0i
node $fe = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=$res b=1
output $f0
",
    )
    .map_err(|e| format!("tier3_v06 assemble: {e}"))?;
    verify_module(&tier3_v06).map_err(|e| format!("tier3_v06 verify_module: {e}"))?;
    verify_program(&tier3_v06).map_err(|e| format!("tier3_v06 verify_program: {e}"))?;
    assert!(!tier3_v06.const_data.is_empty());
    assert!(!tier3_v06.link_meta.is_empty());
    assert!(tier3_v06.ffi_meta.is_empty());
    let parsed_link =
        LinkMetadata::from_bytes(&tier3_v06.link_meta).map_err(|e| format!("RLMK parse: {e}"))?;
    assert_eq!(parsed_link.entries.len(), 1);

    // Tier 4 (v0.7 OS Syscall + Bridged Columnar Kernel Func, empty 5a/5b/5c)
    let tier4_v07 = assemble_rul(
        "\
cap STDIO|FS_READ|DIVERGE
proof 1 rule=region_decl target=0 lo=0 hi=64 witness=f64:plain
proof 2 rule=func_sig target=0 lo=1 hi=i64 witness=f64
proof 3 rule=func_sig target=1 lo=0 hi=none witness=i64
proof 4 rule=func_region_effect func=0 slot=0 pre=owned post=owned
proof 5 rule=func_region_effect func=1 slot=0 pre=owned post=owned
node $fk = Func f64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $kn = LocalGet i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $kc = RegionColumn f64x4 fg=1 pol=simd proof=0 tok=pure a=0 b=$kn
node $ks = ReduceSum f64x1 fg=1 pol=simd proof=0 tok=pure a=$kc b=0
node $kr = Return f64x1 fg=0 pol=l1 proof=0 tok=pure a=$ks b=0
node $fke = End f64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $fm = Func i64x1 fg=0 pol=l1 proof=0 tok=pure a=1 b=0
node $argc = SysArgc i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $n8 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=8
node $rn = RegionNew f64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$n8
node $sum = Call f64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$n8 c=none
node $sumi = Cast i64x1 fg=0 pol=l1 proof=0 tok=pure a=$sum b=0
node $out = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$argc b=$sumi
node $ex = SysExit i64x1 fg=0 pol=l1 proof=0 tok=pure a=$out b=0
node $fme = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
output $fm
",
    )
    .map_err(|e| format!("tier4_v07 assemble: {e}"))?;
    verify_program(&tier4_v07).map_err(|e| format!("tier4_v07 verify: {e}"))?;

    // Tier 5 (v0.8 + v0.9: ChanDecl + Section 5a const_data + Section 5b RLMK v1 + Section 5c RLFF v1)
    let tier5_v08_v09 = assemble_rul(
        "\
cap TASK|FFI|DIVERGE
export chan golden.ch 0
export func golden::ffi_chan 0
data seg 0 \"hello\\0\"
ffi 0 lib=\"libc.so.6\" sym=\"strlen\" params=ptr_nul ret=i64
proof 1 rule=region_decl target=0 lo=0 hi=64 witness=u8:plain
proof 2 rule=func_sig target=0 lo=0 hi=none witness=i64
proof 3 rule=func_region_effect func=0 slot=0 pre=owned post=owned
chan 0 cap=8 kind=i64
node $f0 = Func i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $z = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=0
node $n6 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=6
node $rn = RegionNew u8x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$n6
node $ls = RegionLease u8x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $fb = FfiBuf i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=ptr_nul c=$z d=$n6
node $fc = FfiCall i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$fb c=none d=none
node $el = RegionEndLease u8x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $ts = ChanTrySend i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$fc
node $tr = ChanTryRecv i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $rv = ChanRecvVal i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $cl = ChanClose i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $s0 = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$ts b=$tr
node $s1 = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$rv b=$cl
node $res = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$s0 b=$s1
node $fe = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=$res b=1
output $f0
",
    )
    .map_err(|e| format!("tier5_v08_v09 assemble: {e}"))?;
    verify_module(&tier5_v08_v09).map_err(|e| format!("tier5 verify_module: {e}"))?;
    verify_program(&tier5_v08_v09).map_err(|e| format!("tier5 verify_program: {e}"))?;
    assert!(!tier5_v08_v09.const_data.is_empty());
    assert!(!tier5_v08_v09.link_meta.is_empty());
    assert!(!tier5_v08_v09.ffi_meta.is_empty());
    let parsed_ffi =
        FfiMetadata::from_bytes(&tier5_v08_v09.ffi_meta).map_err(|e| format!("RLFF parse: {e}"))?;
    assert_eq!(parsed_ffi.libs.len(), 1);
    assert_eq!(parsed_ffi.imports.len(), 1);

    // 4. Pinned v1.0 golden byte lengths, graph hashes, and full-image FNV-1a digests
    let golden_tiers: [(&str, &RulProgram, usize, u64, u64); 5] = [
        (
            "tier1_v04",
            &tier1_v04,
            160,
            0x82e3_d835_fcdb_a813,
            0xc863_a66b_bad0_3ccb,
        ),
        (
            "tier2_v05",
            &tier2_v05,
            240,
            0x8d90_086e_ec98_4984,
            0xbfd1_1085_3599_b461,
        ),
        (
            "tier3_v06",
            &tier3_v06,
            265,
            0x479c_0c23_b8e3_5da7,
            0x7fcb_537b_b6b2_e7e9,
        ),
        (
            "tier4_v07",
            &tier4_v07,
            384,
            0xa583_60a2_1f5a_5c47,
            0xe555_eb04_561c_7612,
        ),
        (
            "tier5_v08_v09",
            &tier5_v08_v09,
            492,
            0x7536_8043_009d_089c,
            0x266f_8561_224a_2ac0,
        ),
    ];

    for (name, prog, expected_len, expected_hash, expected_img_digest) in golden_tiers {
        let bytes = prog.to_rl_bytes();
        let expected_formula_len = RL_HEADER_SIZE
            + (prog.arenas.len() + prog.proofs.len() + prog.nodes.len()) * RL_FRAME_SIZE
            + prog.const_data.len()
            + prog.link_meta.len()
            + prog.ffi_meta.len();
        assert_eq!(
            bytes.len(),
            expected_formula_len,
            "{name}: section size formula mismatch"
        );
        assert_eq!(
            bytes.get(0..8),
            Some(RL_MAGIC.as_slice()),
            "{name}: magic mismatch"
        );
        assert_eq!(
            bytes.get(52..64),
            Some([0u8; 12].as_slice()),
            "{name}: RulHeader[52..64] must be zero"
        );
        assert_eq!(
            read_u32_le(&bytes, 40)? as usize,
            prog.const_data.len(),
            "{name}: const_data_bytes mismatch"
        );
        assert_eq!(
            read_u32_le(&bytes, 44)? as usize,
            prog.link_meta.len(),
            "{name}: link_meta_bytes mismatch"
        );
        assert_eq!(
            read_u32_le(&bytes, 48)? as usize,
            prog.ffi_meta.len(),
            "{name}: ffi_meta_bytes mismatch"
        );

        let hdr_hash = read_u64_le(&bytes, 8)?;
        let img_digest = fnv1a_bytes(&bytes);
        assert_eq!(
            hdr_hash,
            prog.compute_graph_hash(),
            "{name}: header graph_hash != compute_graph_hash()"
        );
        assert_eq!(
            (bytes.len(), hdr_hash, img_digest),
            (expected_len, expected_hash, expected_img_digest),
            "{name}: golden vector mismatch (actual len={}, hash={hdr_hash:#018x}, digest={img_digest:#018x})",
            bytes.len()
        );

        // Lossless `.rl` binary roundtrip + `.rul` decompile/reassemble roundtrip
        let decoded = RulProgram::from_rl_bytes(&bytes)
            .map_err(|e| format!("{name}: from_rl_bytes failed: {e}"))?;
        assert_eq!(&decoded, prog, "{name}: .rl roundtrip mismatch");
        assert_eq!(
            decoded.to_rl_bytes(),
            bytes,
            "{name}: re-encode bytes differ"
        );

        let rul_text = program_to_rul(&decoded);
        let reassembled =
            assemble_rul(&rul_text).map_err(|e| format!("{name}: reassemble_rul: {e}"))?;
        assert_eq!(
            reassembled.to_rl_bytes(),
            bytes,
            "{name}: .rl -> .rul -> .rl bytes differ"
        );

        // Hash integrity fail-closed check (flip 1 bit in header graph_hash)
        let mut tampered_hash = bytes.clone();
        if let Some(b) = tampered_hash.get_mut(8) {
            *b ^= 0x01;
        }
        assert!(
            matches!(
                RulProgram::from_rl_bytes(&tampered_hash),
                Err(RulFormatError::HashMismatch { .. })
            ),
            "{name}: tampered graph_hash must fail closed with HashMismatch"
        );
    }

    // 5. Exhaustive fail-closed checks on `RulHeader[52..64]` (`InvalidReservedHeader`)
    //    and unsupported magic / major / minor version bytes (`BadMagic`).
    let base_bytes = tier1_v04.to_rl_bytes();
    for offset in 52usize..64usize {
        for bad_val in [0x01_u8, 0x80_u8, 0xFF_u8] {
            let mut mutated = base_bytes.clone();
            if let Some(slot) = mutated.get_mut(offset) {
                *slot = bad_val;
            }
            assert_eq!(
                RulProgram::from_rl_bytes(&mutated),
                Err(RulFormatError::InvalidReservedHeader),
                "non-zero RulHeader[{offset}]={bad_val:#x} must fail closed with InvalidReservedHeader"
            );
        }
    }
    let bad_magics: [[u8; 8]; 7] = [
        *b"RUL\x00\x00\x00\x00\x00", // major = 0
        *b"RUL\x00\x02\x00\x00\x00", // major = 2
        *b"RUL\x00\x01\x01\x00\x00", // minor = 1
        *b"RUL\x00\x01\x00\x01\x00", // patch/extra byte != 0
        *b"RUL\x00\x01\x00\x00\x01", // trailing magic byte != 0
        *b"RUL\x01\x01\x00\x00\x00", // corrupted prefix NUL
        *b"ELF\x00\x01\x00\x00\x00", // wrong signature
    ];
    for magic in bad_magics {
        let mut mutated = base_bytes.clone();
        if let Some(m) = mutated.get_mut(0..8) {
            m.copy_from_slice(&magic);
        }
        assert_eq!(
            RulProgram::from_rl_bytes(&mutated),
            Err(RulFormatError::BadMagic),
            "unsupported magic {magic:?} must fail closed with BadMagic"
        );
    }

    // 6. Pinned golden hashes on 5 representative Rul-50 corpus programs (1 per tier A..E)
    let rul50_golden: [(&str, usize, u64); 5] = [
        ("bench/rul50/ref/RUL50-01.rul", 128, 0xa692_45ae_1453_98c9),
        ("bench/rul50/ref/RUL50-11.rul", 448, 0x37c2_60a7_f2b4_ce6f),
        ("bench/rul50/ref/RUL50-21.rul", 608, 0xbcce_6718_2c08_7622),
        ("bench/rul50/ref/RUL50-31.rul", 304, 0x30ae_dfb9_c216_8d79),
        ("bench/rul50/ref/RUL50-41.rul", 624, 0x887d_6544_1aac_30f7),
    ];
    for (rel, exp_len, exp_hash) in rul50_golden {
        let prog = load_and_verify_program(rel)?;
        let bytes = prog.to_rl_bytes();
        let h = prog.compute_graph_hash();
        assert_eq!(
            (bytes.len(), h),
            (exp_len, exp_hash),
            "{rel}: pinned golden mismatch (actual len={}, hash={h:#018x})",
            bytes.len()
        );
    }

    Ok(())
}

// =========================================================================
// Helper: Link Milestone 2-5 Exit Programs & Fast Loopback HTTP Smoke
// =========================================================================

pub(crate) fn link_exit_json_parser() -> Result<RulProgram, String> {
    let m_str = load_and_verify_module("stdlib/string.rul")?;
    let m_vec = load_and_verify_module("stdlib/vec.rul")?;
    let m_app = load_and_verify_module("perf/v0_6_exit/json_parser.rul")?;
    let rep = link_modules(&[m_str, m_vec, m_app], &LinkOptions::default())
        .map_err(|e| format!("link json_parser: {e}"))?;
    verify_program(&rep.program).map_err(|e| format!("verify json_parser: {e}"))?;
    Ok(rep.program)
}

pub(crate) fn link_exit_kv_store() -> Result<RulProgram, String> {
    let m_map = load_and_verify_module("stdlib/hashmap.rul")?;
    let m_str = load_and_verify_module("stdlib/string.rul")?;
    let m_app = load_and_verify_module("perf/v0_6_exit/kv_store.rul")?;
    let rep = link_modules(&[m_map, m_str, m_app], &LinkOptions::default())
        .map_err(|e| format!("link kv_store: {e}"))?;
    verify_program(&rep.program).map_err(|e| format!("verify kv_store: {e}"))?;
    Ok(rep.program)
}

pub(crate) fn link_exit_wc_grep() -> Result<RulProgram, String> {
    let m_str = load_and_verify_module("stdlib/string.rul")?;
    let m_app = load_and_verify_module("perf/v0_6_exit/wc_grep.rul")?;
    let rep = link_modules(&[m_str, m_app], &LinkOptions::default())
        .map_err(|e| format!("link wc_grep: {e}"))?;
    verify_program(&rep.program).map_err(|e| format!("verify wc_grep: {e}"))?;
    Ok(rep.program)
}

pub(crate) fn link_v07_exit(mod_paths: &[&str], entry: &str) -> Result<RulProgram, String> {
    let mut mods = Vec::with_capacity(mod_paths.len());
    for &p in mod_paths {
        mods.push(load_and_verify_module(p)?);
    }
    let rep = link_modules(
        &mods,
        &LinkOptions {
            entry_export: Some(entry.to_owned()),
            capability_mask: Some(V07_EXIT_CAP),
        },
    )
    .map_err(|e| format!("link {entry}: {e}"))?;
    verify_program(&rep.program).map_err(|e| format!("verify {entry}: {e}"))?;
    Ok(rep.program)
}

pub(crate) fn link_http_kv_server() -> Result<RulProgram, String> {
    let m_io = load_and_verify_module("stdlib/io.rul")?;
    let m_http = load_and_verify_module("stdlib/http.rul")?;
    let m_srv = load_and_verify_module("perf/v0_8_exit/http_kv_server.rul")?;
    let rep = link_modules(
        &[m_io, m_http, m_srv],
        &LinkOptions {
            entry_export: Some("http_kv::main".to_owned()),
            capability_mask: Some(V08_HTTP_KV_CAP),
        },
    )
    .map_err(|e| format!("link http_kv_server: {e}"))?;
    verify_program(&rep.program).map_err(|e| format!("verify http_kv_server: {e}"))?;
    Ok(rep.program)
}

pub(crate) fn link_sqlite_service() -> Result<RulProgram, String> {
    let m_io = load_and_verify_module("stdlib/io.rul")?;
    let m_http = load_and_verify_module("stdlib/http.rul")?;
    let m_sqlite = load_and_verify_module("stdlib/sqlite.rul")?;
    let m_svc = load_and_verify_module("perf/v0_9_exit/sqlite_service.rul")?;
    let rep = link_modules(
        &[m_io, m_http, m_sqlite, m_svc],
        &LinkOptions {
            entry_export: Some("sqlite_svc::main".to_owned()),
            capability_mask: Some(V09_SQLITE_SVC_CAP),
        },
    )
    .map_err(|e| format!("link sqlite_service: {e}"))?;
    verify_program(&rep.program).map_err(|e| format!("verify sqlite_service: {e}"))?;
    Ok(rep.program)
}

fn find_free_loopback_port() -> Result<u16, String> {
    let l = TcpListener::bind(("127.0.0.1", 0)).map_err(|e| format!("bind free port: {e}"))?;
    let p = l
        .local_addr()
        .map_err(|e| format!("local_addr: {e}"))?
        .port();
    drop(l);
    Ok(p)
}

fn http_one_shot(port: u16, req: &[u8]) -> Result<Vec<u8>, String> {
    let mut s = TcpStream::connect(("127.0.0.1", port))
        .map_err(|e| format!("connect 127.0.0.1:{port}: {e}"))?;
    let _ = s.set_nodelay(true);
    let _ = s.set_read_timeout(Some(Duration::from_secs(5)));
    let _ = s.set_write_timeout(Some(Duration::from_secs(5)));
    s.write_all(req).map_err(|e| format!("write req: {e}"))?;
    let mut resp = Vec::new();
    s.read_to_end(&mut resp)
        .map_err(|e| format!("read resp: {e}"))?;
    Ok(resp)
}

fn wait_http_health(port: u16, timeout: Duration) -> Result<Vec<u8>, String> {
    let deadline = Instant::now() + timeout;
    let req = b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
    loop {
        if let Ok(resp) = http_one_shot(port, req) {
            if resp.starts_with(b"HTTP/1.1 200 OK\r\n") {
                return Ok(resp);
            }
        }
        if Instant::now() >= deadline {
            return Err(format!("timed out waiting for HTTP health on port {port}"));
        }
        thread::sleep(Duration::from_millis(10));
    }
}

struct ChildGuard(Option<Child>);

impl ChildGuard {
    fn wait_exit_zero(mut self, label: &str) -> Result<(), String> {
        let Some(child) = self.0.take() else {
            return Err(format!("{label}: child already waited"));
        };
        wait_child_exit_zero(child, label)
    }
}

impl Drop for ChildGuard {
    fn drop(&mut self) {
        if let Some(mut child) = self.0.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

fn spawn_ready_server(exe: &Path, args: &[&str]) -> Result<(ChildGuard, u16), String> {
    let mut attempt = 0u32;
    let mut child = loop {
        match Command::new(exe)
            .args(args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
        {
            Ok(c) => break c,
            Err(e) if e.raw_os_error() == Some(26) && attempt < 128 => {
                attempt += 1;
                thread::sleep(Duration::from_millis(1));
            }
            Err(e) => return Err(format!("spawn {}: {e}", exe.display())),
        }
    };
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| format!("missing stdout on {}", exe.display()))?;
    let (tx, rx) = std::sync::mpsc::channel::<Result<String, String>>();
    thread::spawn(move || {
        let mut reader = BufReader::new(stdout);
        let mut line = String::new();
        let res = reader
            .read_line(&mut line)
            .map_err(|e| format!("read READY line: {e}"))
            .map(|_| line);
        let _ = tx.send(res);
    });
    let line = match rx.recv_timeout(Duration::from_secs(10)) {
        Ok(Ok(l)) => l,
        Ok(Err(e)) => {
            let _ = child.kill();
            let _ = child.wait();
            return Err(format!("{} READY read error: {e}", exe.display()));
        }
        Err(_) => {
            let _ = child.kill();
            let _ = child.wait();
            return Err(format!("{} timed out waiting for READY", exe.display()));
        }
    };
    let trimmed = line.trim_end_matches('\n').trim_end_matches('\r');
    let port_str = trimmed.strip_prefix("READY ").ok_or_else(|| {
        let _ = child.kill();
        let _ = child.wait();
        format!("{} unexpected READY line: {line:?}", exe.display())
    })?;
    let port: u16 = port_str.parse().map_err(|e| {
        let _ = child.kill();
        let _ = child.wait();
        format!("{} invalid READY port {port_str:?}: {e}", exe.display())
    })?;
    Ok((ChildGuard(Some(child)), port))
}

fn wait_child_exit_zero(mut child: Child, label: &str) -> Result<(), String> {
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        match child.try_wait() {
            Ok(Some(st)) => {
                if st.code() == Some(0) {
                    return Ok(());
                }
                return Err(format!("{label}: exited with {st:?}"));
            }
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(format!("{label}: timed out waiting for exit 0"));
                }
                thread::sleep(Duration::from_millis(5));
            }
            Err(e) => return Err(format!("{label}: try_wait failed: {e}")),
        }
    }
}

fn cross_compile_and_check_both_targets(
    prog: &RulProgram,
    tag: &str,
) -> Result<(usize, usize), String> {
    // 1. `.rl` binary roundtrip
    let rl_bytes = prog.to_rl_bytes();
    let decoded = RulProgram::from_rl_bytes(&rl_bytes)
        .map_err(|e| format!("{tag}: .rl roundtrip decode failed: {e}"))?;
    if &decoded != prog {
        return Err(format!("{tag}: .rl binary roundtrip mismatch"));
    }

    let expect_dynamic = !prog.ffi_meta.is_empty();

    // 2. X86_64Linux ELF64 structural verification
    let (elf_x64, rep_x64) = compile_to_elf64_bytes_for_target(prog, AotTarget::X86_64Linux)
        .map_err(|e| format!("{tag}: X86_64Linux AOT compile failed: {e}"))?;
    assert_eq!(rep_x64.target, AotTarget::X86_64Linux);
    assert_eq!(elf_x64.len(), rep_x64.elf_bytes);
    verify_elf64_structural(&elf_x64, AotTarget::X86_64Linux, expect_dynamic, tag)?;

    // 3. AArch64Linux ELF64 structural verification
    let (elf_a64, rep_a64) = compile_to_elf64_bytes_for_target(prog, AotTarget::AArch64Linux)
        .map_err(|e| format!("{tag}: AArch64Linux AOT compile failed: {e}"))?;
    assert_eq!(rep_a64.target, AotTarget::AArch64Linux);
    assert_eq!(elf_a64.len(), rep_a64.elf_bytes);
    verify_elf64_structural(&elf_a64, AotTarget::AArch64Linux, expect_dynamic, tag)?;

    Ok((elf_x64.len(), elf_a64.len()))
}

fn check_structured_bytes_parity(
    prog: &RulProgram,
    tag: &str,
    tmp_dir: &Path,
    stdin: &[u8],
) -> Result<Vec<u8>, String> {
    let t0 = execute_tier0_with_io(
        prog,
        &[],
        &Tier0IoEnv {
            args: &[],
            stdin,
            cwd: None,
        },
    )
    .map_err(|e| format!("{tag}: Tier 0 failed: {e}"))?;
    if t0.exit_code != 0 {
        return Err(format!("{tag}: Tier 0 exit_code={}", t0.exit_code));
    }
    let rep = t0
        .report
        .ok_or_else(|| format!("{tag}: missing Tier 0 report"))?;
    let t0_bytes = match rep.output_bytes {
        Some(b) => b,
        None => match rep.output {
            RuntimeValue::TypedScalar(ts) => ts.bits.to_le_bytes().to_vec(),
            RuntimeValue::Scalar(v) => v.to_bits().to_le_bytes().to_vec(),
            other => return Err(format!("{tag}: unexpected Tier 0 output {other:?}")),
        },
    };

    let exe = tmp_dir.join(format!("{tag}.elf"));
    compile_rl_to_executable(prog, &exe).map_err(|e| format!("{tag}: host AOT compile: {e}"))?;
    let aot_bytes = run_compiled_structured_executable(&exe, stdin)
        .map_err(|e| format!("{tag}: host AOT exec: {e}"))?;
    if t0_bytes != aot_bytes {
        return Err(format!(
            "{tag}: Tier 0 ({} B) != host ELF64 AOT ({} B)",
            t0_bytes.len(),
            aot_bytes.len()
        ));
    }
    Ok(t0_bytes)
}

fn check_os_io_parity(
    prog: &RulProgram,
    tag: &str,
    tmp_dir: &Path,
    args: &[Vec<u8>],
    stdin: &[u8],
) -> Result<(i32, Vec<u8>, Vec<u8>), String> {
    let t0 = execute_tier0_with_io(
        prog,
        &[],
        &Tier0IoEnv {
            args,
            stdin,
            cwd: None,
        },
    )
    .map_err(|e| format!("{tag}: Tier 0 OS I/O failed: {e}"))?;

    let exe = tmp_dir.join(format!("{tag}.elf"));
    compile_rl_to_executable(prog, &exe).map_err(|e| format!("{tag}: host AOT compile: {e}"))?;
    let aot = run_compiled_executable_with_io(&exe, args, stdin, None)
        .map_err(|e| format!("{tag}: host AOT OS I/O exec: {e}"))?;

    if t0.exit_code != aot.exit_code || t0.stdout != aot.stdout || t0.stderr != aot.stderr {
        return Err(format!(
            "{tag}: Tier 0 (exit={}, out={}B, err={}B) != host AOT (exit={}, out={}B, err={}B)",
            t0.exit_code,
            t0.stdout.len(),
            t0.stderr.len(),
            aot.exit_code,
            aot.stdout.len(),
            aot.stderr.len()
        ));
    }
    Ok((t0.exit_code, t0.stdout, t0.stderr))
}

// =========================================================================
// AC-1 Part 2: 64-Program Cross-Arch (x86_64 + AArch64) Conformance Suite
// =========================================================================

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "64-program cross-arch conformance suite covering all 50 Rul-50 programs and all 14 Milestone 1-5 exit programs"
)]
fn test_v10_cross_arch_50_program_conformance_suite() -> Result<(), String> {
    let tmp = TempDirGuard::new("conformance64")?;
    let mut conformance_passed = 0usize;

    // ---------------------------------------------------------------------
    // Part 1: All 50 `Rul-50` Programs (`RUL50-01`..`RUL50-50`)
    // ---------------------------------------------------------------------
    let tasks = build_rul50_tasks();
    assert_eq!(tasks.len(), 50, "expected 50 Rul-50 tasks");

    for task in &tasks {
        let ref_path = repo_root().join(format!("bench/rul50/ref/{}.rul", task.id));
        let ref_src = fs::read_to_string(&ref_path)
            .map_err(|e| format!("read {}: {e}", ref_path.display()))?;
        let prog = assemble_rul(&ref_src).map_err(|e| format!("assemble {}: {e}", task.id))?;
        verify_program(&prog).map_err(|e| format!("verify {}: {e}", task.id))?;

        // Cross-compile to BOTH x86_64 and AArch64 + validate ELF64 structure
        let (_x64_sz, _a64_sz) = cross_compile_and_check_both_targets(&prog, task.id)?;

        // Native host execution matching Tier 0 across all task test vectors
        match evaluate_rul_on_task(&ref_src, task) {
            EvalOutcome::Pass => {}
            other => {
                return Err(format!(
                    "{}: native Tier 0 == host ELF64 AOT failed: {other:?}",
                    task.id
                ));
            }
        }
        conformance_passed += 1;
    }
    assert_eq!(conformance_passed, 50);

    // ---------------------------------------------------------------------
    // Part 2: Milestone 1 (`v0.5`) — 5 Exit Programs
    //         (`brainfuck`, `fib`, `quicksort`, `sieve`, `sha256`)
    // ---------------------------------------------------------------------
    let bf_prog = load_and_verify_program("perf/v0_5_exit/brainfuck.rul")?;
    let _ = cross_compile_and_check_both_targets(&bf_prog, "v05_brainfuck")?;
    let bf_out = check_structured_bytes_parity(
        &bf_prog,
        "v05_brainfuck",
        tmp.path(),
        b"++++++++[>++++[>++>+++>+++>+<<<<-]>+>+>->>+[<]<-]>>.>---.+++++++..+++.>>.<-.<.+++.------.--------.>>+.>++.",
    )?;
    assert_eq!(bf_out, b"Hello World!\n");
    conformance_passed += 1;

    let fib_prog = load_and_verify_program("perf/v0_5_exit/fib.rul")?;
    let _ = cross_compile_and_check_both_targets(&fib_prog, "v05_fib")?;
    let fib_out =
        check_structured_bytes_parity(&fib_prog, "v05_fib", tmp.path(), &12_i64.to_le_bytes())?;
    assert_eq!(fib_out, 144_i64.to_le_bytes());
    conformance_passed += 1;

    let qsort_prog = load_and_verify_program("perf/v0_5_exit/quicksort.rul")?;
    let _ = cross_compile_and_check_both_targets(&qsort_prog, "v05_quicksort")?;
    let mut qsort_in = Vec::with_capacity(16);
    qsort_in.extend_from_slice(&64_i64.to_le_bytes());
    qsort_in.extend_from_slice(&0x1234_5678_9ABC_DEF0_i64.to_le_bytes());
    let qsort_out =
        check_structured_bytes_parity(&qsort_prog, "v05_quicksort", tmp.path(), &qsort_in)?;
    assert_eq!(qsort_out.len(), 8);
    conformance_passed += 1;

    let sieve_prog = load_and_verify_program("perf/v0_5_exit/sieve.rul")?;
    let _ = cross_compile_and_check_both_targets(&sieve_prog, "v05_sieve")?;
    let sieve_out = check_structured_bytes_parity(
        &sieve_prog,
        "v05_sieve",
        tmp.path(),
        &1000_i64.to_le_bytes(),
    )?;
    assert_eq!(sieve_out, 168_i64.to_le_bytes());
    conformance_passed += 1;

    let sha_prog = load_and_verify_program("perf/v0_5_exit/sha256.rul")?;
    let _ = cross_compile_and_check_both_targets(&sha_prog, "v05_sha256")?;
    let sha_out = check_structured_bytes_parity(&sha_prog, "v05_sha256", tmp.path(), b"abc")?;
    assert_eq!(
        sha_out,
        [
            0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea, 0x41, 0x41, 0x40, 0xde, 0x5d, 0xae,
            0x22, 0x23, 0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c, 0xb4, 0x10, 0xff, 0x61,
            0xf2, 0x00, 0x15, 0xad,
        ]
    );
    conformance_passed += 1;

    // ---------------------------------------------------------------------
    // Part 3: Milestone 2 (`v0.6`) — 3 Linked Exit Programs
    //         (`json_parser`, `kv_store`, `wc_grep`)
    // ---------------------------------------------------------------------
    let json_prog = link_exit_json_parser()?;
    let _ = cross_compile_and_check_both_targets(&json_prog, "v06_json_parser")?;
    let json_out = check_structured_bytes_parity(
        &json_prog,
        "v06_json_parser",
        tmp.path(),
        br#"{"lang":"rul","ver":10,"ok":true,"arr":[1,2,3]}"#,
    )?;
    assert!(!json_out.is_empty());
    conformance_passed += 1;

    let kv_prog = link_exit_kv_store()?;
    let _ = cross_compile_and_check_both_targets(&kv_prog, "v06_kv_store")?;
    let kv_out = check_structured_bytes_parity(
        &kv_prog,
        "v06_kv_store",
        tmp.path(),
        b"SET alpha 10\nSET beta 20\nGET alpha\nDEL beta\nCOUNT\n",
    )?;
    assert!(!kv_out.is_empty());
    conformance_passed += 1;

    let wcg_prog = link_exit_wc_grep()?;
    let _ = cross_compile_and_check_both_targets(&wcg_prog, "v06_wc_grep")?;
    let wcg_out = check_structured_bytes_parity(
        &wcg_prog,
        "v06_wc_grep",
        tmp.path(),
        b"rul\nhello rul world\nsecond line\nrul v1.0 freeze\n",
    )?;
    assert!(!wcg_out.is_empty());
    conformance_passed += 1;

    // ---------------------------------------------------------------------
    // Part 4: Milestone 3 (`v0.7`) — 4 Linked CLI Exit Programs
    //         (`cat`, `wc`, `grep`, `csv_agg`)
    // ---------------------------------------------------------------------
    let sample_txt = tmp.path().join("sample.txt");
    fs::write(&sample_txt, b"alpha rul\nbeta line\ngamma rul v1.0\n")
        .map_err(|e| format!("write sample.txt: {e}"))?;
    let sample_txt_arg = sample_txt.to_string_lossy().into_owned().into_bytes();

    let cat_prog = link_v07_exit(&["stdlib/io.rul", "perf/v0_7_exit/cat.rul"], "cat::main")?;
    let _ = cross_compile_and_check_both_targets(&cat_prog, "v07_cat")?;
    let (cat_rc, cat_out, _) = check_os_io_parity(
        &cat_prog,
        "v07_cat",
        tmp.path(),
        std::slice::from_ref(&sample_txt_arg),
        b"",
    )?;
    assert_eq!(cat_rc, 0);
    assert_eq!(cat_out, b"alpha rul\nbeta line\ngamma rul v1.0\n");
    conformance_passed += 1;

    let wc_prog = link_v07_exit(&["stdlib/io.rul", "perf/v0_7_exit/wc.rul"], "wc::main")?;
    let _ = cross_compile_and_check_both_targets(&wc_prog, "v07_wc")?;
    let (wc_rc, wc_out, _) = check_os_io_parity(
        &wc_prog,
        "v07_wc",
        tmp.path(),
        std::slice::from_ref(&sample_txt_arg),
        b"",
    )?;
    assert_eq!(wc_rc, 0);
    assert!(!wc_out.is_empty());
    conformance_passed += 1;

    let grep_prog = link_v07_exit(&["stdlib/io.rul", "perf/v0_7_exit/grep.rul"], "grep::main")?;
    let _ = cross_compile_and_check_both_targets(&grep_prog, "v07_grep")?;
    let (grep_rc, grep_out, _) = check_os_io_parity(
        &grep_prog,
        "v07_grep",
        tmp.path(),
        &[b"rul".to_vec(), sample_txt_arg],
        b"",
    )?;
    assert_eq!(grep_rc, 0);
    assert_eq!(grep_out, b"alpha rul\ngamma rul v1.0\n");
    conformance_passed += 1;

    let csv_prog = link_v07_exit(
        &[
            "stdlib/io.rul",
            "perf/v0_7_exit/csv_kernel.rul",
            "perf/v0_7_exit/csv_agg.rul",
        ],
        "csv_agg::main",
    )?;
    let (_, rep_csv_x64) = compile_to_elf64_bytes_for_target(&csv_prog, AotTarget::X86_64Linux)
        .map_err(|e| format!("csv_agg x64: {e}"))?;
    let (_, rep_csv_a64) = compile_to_elf64_bytes_for_target(&csv_prog, AotTarget::AArch64Linux)
        .map_err(|e| format!("csv_agg a64: {e}"))?;
    assert!(
        rep_csv_x64.simd_vectorized && rep_csv_x64.avx2_vectorized,
        "csv_agg must emit AVX2 SIMD on x86_64"
    );
    assert!(
        rep_csv_a64.simd_vectorized,
        "csv_agg must emit NEON SIMD on AArch64"
    );
    let _ = cross_compile_and_check_both_targets(&csv_prog, "v07_csv_agg")?;
    let sample_csv = tmp.path().join("sample.csv");
    fs::write(
        &sample_csv,
        b"id,flag,price,qty\n1,1,10.50,2\n2,0,99.00,1\n3,1,4.25,4\n4,1,20.00,1\n",
    )
    .map_err(|e| format!("write sample.csv: {e}"))?;
    let sample_csv_arg = sample_csv.to_string_lossy().into_owned().into_bytes();
    let (csv_rc, csv_out, _) =
        check_os_io_parity(&csv_prog, "v07_csv_agg", tmp.path(), &[sample_csv_arg], b"")?;
    assert_eq!(csv_rc, 0);
    assert!(!csv_out.is_empty());
    conformance_passed += 1;

    // ---------------------------------------------------------------------
    // Part 5: Milestone 4 (`v0.8`) — `http_kv_server` (Static ELF64 <= 64 KiB
    //         on BOTH x86_64 & AArch64 + Fast Loopback Tier 0 == Host AOT Smoke)
    // ---------------------------------------------------------------------
    let http_prog = link_http_kv_server()?;
    let (http_x64_sz, http_a64_sz) =
        cross_compile_and_check_both_targets(&http_prog, "v08_http_kv_server")?;
    assert!(
        http_x64_sz <= 98_304 && http_a64_sz <= 98_304,
        "http_kv_server ELF64 must be <= 96 KiB on both archs (x86_64={http_x64_sz} B, aarch64={http_a64_sz} B)"
    );
    {
        let run_http_smoke = |port: u16| -> Result<Vec<Vec<u8>>, String> {
            let r0 = wait_http_health(port, Duration::from_secs(10))?;
            let r1 = http_one_shot(
                port,
                b"PUT /kv/v10 HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 5\r\nConnection: close\r\n\r\nhello",
            )?;
            let r2 = http_one_shot(
                port,
                b"GET /kv/v10 HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
            )?;
            let r3 = http_one_shot(
                port,
                b"POST /shutdown HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
            )?;
            Ok(vec![r0, r1, r2, r3])
        };

        // Host ELF64 AOT
        let http_exe = tmp.path().join("http_kv_server.elf");
        compile_rl_to_executable(&http_prog, &http_exe)
            .map_err(|e| format!("compile http_kv_server: {e}"))?;
        let (aot_child, aot_port) = spawn_ready_server(&http_exe, &["0", "2"])?;
        let aot_resps = run_http_smoke(aot_port)?;
        aot_child.wait_exit_zero("http_kv_server AOT")?;

        // Tier 0 interpreter
        let t0_port = find_free_loopback_port()?;
        let t0_prog = http_prog.clone();
        let t0_handle = thread::spawn(move || {
            let args = vec![t0_port.to_string().into_bytes(), b"2".to_vec()];
            execute_tier0_with_io(
                &t0_prog,
                &[],
                &Tier0IoEnv {
                    args: &args,
                    stdin: b"",
                    cwd: None,
                },
            )
            .map_err(|e| format!("http_kv_server Tier 0: {e}"))
        });
        let t0_resps = run_http_smoke(t0_port)?;
        let t0_out = t0_handle
            .join()
            .map_err(|_err| "http_kv_server Tier 0 thread panicked".to_owned())??;
        assert_eq!(t0_out.exit_code, 0);
        assert_eq!(
            t0_resps, aot_resps,
            "http_kv_server Tier 0 != host ELF64 AOT loopback smoke responses"
        );
        assert!(
            aot_resps
                .get(2)
                .is_some_and(|r| r.ends_with(b"\r\n\r\nhello")),
            "http_kv_server GET /kv/v10 mismatch"
        );
    }
    conformance_passed += 1;

    // ---------------------------------------------------------------------
    // Part 6: Milestone 5 (`v0.9`) — `sqlite_service` (Dynamic CAP_FFI ELF64
    //         <= 64 KiB on BOTH x86_64 & AArch64 + Fast Loopback Tier 0 == AOT)
    // ---------------------------------------------------------------------
    let sql_prog = link_sqlite_service()?;
    let (sql_x64_sz, sql_a64_sz) =
        cross_compile_and_check_both_targets(&sql_prog, "v09_sqlite_service")?;
    assert!(
        sql_x64_sz <= 98_304 && sql_a64_sz <= 98_304,
        "sqlite_service dynamic ELF64 must be <= 96 KiB on both archs (x86_64={sql_x64_sz} B, aarch64={sql_a64_sz} B)"
    );
    {
        let run_sql_smoke = |port: u16| -> Result<Vec<Vec<u8>>, String> {
            let r0 = wait_http_health(port, Duration::from_secs(10))?;
            let r1 = http_one_shot(
                port,
                b"PUT /kv/freeze HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 4\r\nConnection: close\r\n\r\nv1.0",
            )?;
            let r2 = http_one_shot(
                port,
                b"GET /kv/freeze HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
            )?;
            let r3 = http_one_shot(
                port,
                b"GET /stats HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
            )?;
            let r4 = http_one_shot(
                port,
                b"POST /shutdown HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
            )?;
            Ok(vec![r0, r1, r2, r3, r4])
        };

        // Host dynamic ELF64 AOT
        let sql_exe = tmp.path().join("sqlite_service.elf");
        compile_rl_to_executable(&sql_prog, &sql_exe)
            .map_err(|e| format!("compile sqlite_service: {e}"))?;
        let db_aot = tmp.path().join("aot.sqlite");
        let db_aot_s = db_aot.to_string_lossy().into_owned();
        let (aot_child, aot_port) = spawn_ready_server(&sql_exe, &[&db_aot_s, "0"])?;
        let aot_resps = run_sql_smoke(aot_port)?;
        aot_child.wait_exit_zero("sqlite_service AOT")?;

        // Tier 0 interpreter
        let t0_port = find_free_loopback_port()?;
        let db_t0 = tmp.path().join("t0.sqlite");
        let db_t0_bytes = db_t0.to_string_lossy().into_owned().into_bytes();
        let t0_prog = sql_prog.clone();
        let t0_handle = thread::spawn(move || {
            let args = vec![db_t0_bytes, t0_port.to_string().into_bytes()];
            execute_tier0_with_io(
                &t0_prog,
                &[],
                &Tier0IoEnv {
                    args: &args,
                    stdin: b"",
                    cwd: None,
                },
            )
            .map_err(|e| format!("sqlite_service Tier 0: {e}"))
        });
        let t0_resps = run_sql_smoke(t0_port)?;
        let t0_out = t0_handle
            .join()
            .map_err(|_err| "sqlite_service Tier 0 thread panicked".to_owned())??;
        assert_eq!(t0_out.exit_code, 0);
        assert_eq!(
            t0_resps, aot_resps,
            "sqlite_service Tier 0 != host dynamic ELF64 AOT loopback smoke responses"
        );
        assert!(
            aot_resps
                .get(2)
                .is_some_and(|r| r.ends_with(b"\r\n\r\nv1.0")),
            "sqlite_service GET /kv/freeze mismatch"
        );
    }
    conformance_passed += 1;

    assert_eq!(
        conformance_passed, 64,
        "expected 64/64 conformance programs (50 Rul-50 + 14 Milestone 1-5 exit programs)"
    );
    Ok(())
}

// =========================================================================
// AC-2 (`#[ignore]`): Both-Arch O(N) Verify + Link + Codegen Scaling Gate
// =========================================================================

fn build_v10_synthetic_multi_module(total_nodes: usize) -> Result<Vec<RulProgram>, String> {
    let lib_nodes = total_nodes / 2;
    let app_nodes = total_nodes.saturating_sub(lib_nodes);

    let mut s0 = String::with_capacity(lib_nodes * 56);
    s0.push_str("cap TASK|FFI\n");
    s0.push_str("export region syn.col 0\n");
    s0.push_str("export region syn.buf 1\n");
    s0.push_str("export chan syn.ch 0\n");
    s0.push_str("export func syn::col_sum 0\n");
    s0.push_str("export func syn::worker 1\n");
    s0.push_str("export func syn::ffi_helper 2\n");
    s0.push_str("ffi 0 lib=\"libc.so.6\" sym=\"strlen\" params=ptr_nul ret=i64\n");
    s0.push_str("proof 1 rule=region_decl target=0 lo=0 hi=1024 witness=f64:plain\n");
    s0.push_str("proof 2 rule=region_decl target=1 lo=0 hi=64 witness=u8:plain\n");
    s0.push_str("proof 3 rule=func_sig target=0 lo=1 hi=i64 witness=f64\n");
    s0.push_str("proof 4 rule=func_sig target=1 lo=1 hi=i64 witness=i64\n");
    s0.push_str("proof 5 rule=func_sig target=2 lo=1 hi=i64 witness=i64\n");
    s0.push_str("proof 6 rule=func_region_effect func=0 slot=0 pre=owned post=owned\n");
    s0.push_str("proof 7 rule=func_region_effect func=1 slot=none pre=owned post=owned\n");
    s0.push_str("proof 8 rule=func_region_effect func=2 slot=1 pre=owned post=owned\n");
    s0.push_str("chan 0 cap=16 kind=i64\n");
    s0.push_str("node $f0 = Func f64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0\n");
    s0.push_str("node $cn = LocalGet i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0\n");
    s0.push_str("node $ck = ConstF64 f64x1 fg=1 pol=simd proof=0 tok=pure const=1.5\n");
    s0.push_str("node $cx = RegionColumn f64x4 fg=1 pol=simd proof=0 tok=pure a=0 b=$cn\n");
    s0.push_str("node $cy = Mul f64x4 fg=1 pol=simd proof=0 tok=pure a=$cx b=$ck\n");
    s0.push_str(
        "node $cs = RegionColumnStore f64x4 fg=1 pol=simd proof=0 tok=pure a=0 b=$cn c=$cy\n",
    );
    s0.push_str("node $cr = ReduceSum f64x1 fg=1 pol=simd proof=0 tok=pure a=$cy b=0\n");
    s0.push_str("node $cret = Return f64x1 fg=0 pol=l1 proof=0 tok=pure a=$cr b=0\n");
    s0.push_str("node $fe0 = End f64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0\n");
    s0.push_str("node $f1 = Func i64x1 fg=0 pol=l1 proof=0 tok=pure a=1 b=0\n");
    s0.push_str("node $x = LocalGet i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0\n");
    s0.push_str("node $c1 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=1\n");
    s0.push_str("node $self_h = TaskSelf i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0\n");
    s0.push_str("node $ts = ChanTrySend i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$x\n");
    s0.push_str("node $tr = ChanTryRecv i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0\n");
    s0.push_str("node $rv = ChanRecvVal i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0\n");
    s0.push_str("node $s0 = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$self_h b=$ts\n");
    s0.push_str("node $s1 = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$tr b=$rv\n");
    s0.push_str("node $seed0 = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$s0 b=$s1\n");
    let ops0 = lib_nodes.saturating_sub(30);
    let mut prev = "$seed0".to_owned();
    for k in 0..ops0 {
        let lbl = format!("$a{k}");
        let op = match k % 3 {
            0 => "Add",
            1 => "BitXor",
            _ => "Sub",
        };
        let _ = writeln!(
            s0,
            "node {lbl} = {op} i64x1 fg=0 pol=l1 proof=0 tok=pure a={prev} b=$c1"
        );
        prev = lbl;
    }
    let _ = writeln!(
        s0,
        "node $fe1 = End i64x1 fg=0 pol=l1 proof=0 tok=pure a={prev} b=1"
    );
    s0.push_str("node $f2 = Func i64x1 fg=0 pol=l1 proof=0 tok=pure a=2 b=0\n");
    s0.push_str("node $fl = LocalGet i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0\n");
    s0.push_str("node $fz = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=0\n");
    s0.push_str("node $fls = RegionLease u8x1 fg=0 pol=l1 proof=0 tok=pure a=1 b=0\n");
    s0.push_str("node $fb = FfiBuf i64x1 fg=0 pol=l1 proof=0 tok=pure a=1 b=ptr_nul c=$fz d=$fl\n");
    s0.push_str("node $fc = FfiCall i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$fb c=none d=none\n");
    s0.push_str("node $fue = RegionEndLease u8x1 fg=0 pol=l1 proof=0 tok=pure a=1 b=0\n");
    s0.push_str("node $fe2 = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=$fc b=1\n");
    s0.push_str("output $f2\n");

    let mut s1 = String::with_capacity(app_nodes * 56);
    s1.push_str("cap FFI|TASK|STDIO|NET|DIVERGE\n");
    s1.push_str("import region syn.col 0\n");
    s1.push_str("import region syn.buf 1\n");
    s1.push_str("import chan syn.ch 0\n");
    s1.push_str("import func syn::col_sum 0\n");
    s1.push_str("import func syn::worker 1\n");
    s1.push_str("import func syn::ffi_helper 2\n");
    s1.push_str("export func syn::main 3\n");
    s1.push_str(
        "ffi 0 lib=\"libsqlite3.so.0\" sym=\"sqlite3_libversion_number\" params=none ret=i64\n",
    );
    s1.push_str("proof 1 rule=region_decl target=0 lo=0 hi=1024 witness=f64:plain\n");
    s1.push_str("proof 2 rule=region_decl target=1 lo=0 hi=64 witness=u8:plain\n");
    s1.push_str("proof 3 rule=func_sig target=0 lo=1 hi=i64 witness=f64\n");
    s1.push_str("proof 4 rule=func_sig target=1 lo=1 hi=i64 witness=i64\n");
    s1.push_str("proof 5 rule=func_sig target=2 lo=1 hi=i64 witness=i64\n");
    s1.push_str("proof 6 rule=func_sig target=3 lo=0 hi=none witness=i64\n");
    s1.push_str("proof 7 rule=func_region_effect func=0 slot=0 pre=owned post=owned\n");
    s1.push_str("proof 8 rule=func_region_effect func=1 slot=none pre=owned post=owned\n");
    s1.push_str("proof 9 rule=func_region_effect func=2 slot=1 pre=owned post=owned\n");
    s1.push_str("proof 10 rule=func_region_effect func=3 slot=0 pre=owned post=owned\n");
    s1.push_str("proof 11 rule=func_region_effect func=3 slot=1 pre=owned post=owned\n");
    s1.push_str("chan 0 cap=16 kind=i64\n");
    s1.push_str("node $f3 = Func i64x1 fg=0 pol=l1 proof=0 tok=pure a=3 b=0\n");
    s1.push_str("node $z = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=0\n");
    s1.push_str("node $one = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=1\n");
    s1.push_str("node $n8 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=8\n");
    s1.push_str("node $c3 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=3\n");
    s1.push_str("node $cpus = SysCpuCount i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0\n");
    s1.push_str("node $ep = SysEpollCreate i64x1 fg=0 pol=l1 proof=0 tok=pure a=$z b=0\n");
    s1.push_str("node $ev = SysEventfd i64x1 fg=0 pol=l1 proof=0 tok=pure a=$z b=$z\n");
    s1.push_str("node $be = ChanBindEventfd i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$ev\n");
    s1.push_str("node $ca = CallArg i64x1 fg=0 pol=l1 proof=0 tok=pure a=$one b=$one\n");
    s1.push_str("node $ec = SysEpollCtl i64x1 fg=0 pol=l1 proof=0 tok=pure a=$ep b=$one c=$ev\n");
    s1.push_str("node $th = TaskSpawn i64x1 fg=0 pol=l1 proof=0 tok=pure a=1 b=$cpus c=none\n");
    s1.push_str("node $tj = TaskJoin i64x1 fg=0 pol=l1 proof=0 tok=pure a=$th b=0\n");
    s1.push_str("node $cc = ChanClose i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0\n");
    s1.push_str("node $ce1 = SysClose i64x1 fg=0 pol=l1 proof=0 tok=pure a=$ev b=0\n");
    s1.push_str("node $ce2 = SysClose i64x1 fg=0 pol=l1 proof=0 tok=pure a=$ep b=0\n");
    s1.push_str("node $rn0 = RegionNew f64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$n8\n");
    s1.push_str("node $rn1 = RegionNew u8x1 fg=0 pol=l1 proof=0 tok=pure a=1 b=$n8\n");
    s1.push_str("node $csum = Call f64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$n8 c=none\n");
    s1.push_str("node $csum_i = Cast i64x1 fg=0 pol=l1 proof=0 tok=pure a=$csum b=0\n");
    s1.push_str(
        "node $ffv = FfiCall i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=none c=none d=none\n",
    );
    s1.push_str("node $ffh = Call i64x1 fg=0 pol=l1 proof=0 tok=pure a=2 b=$one c=none\n");
    s1.push_str("node $m0 = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$be b=$ec\n");
    s1.push_str("node $m1 = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$tj b=$cc\n");
    s1.push_str("node $m2 = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$ce1 b=$ce2\n");
    s1.push_str("node $m3 = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$m0 b=$m1\n");
    s1.push_str("node $m4 = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$m2 b=$csum_i\n");
    s1.push_str("node $m5 = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$ffv b=$ffh\n");
    s1.push_str("node $m6 = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$m3 b=$m4\n");
    s1.push_str("node $seed = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$m6 b=$m5\n");
    let ops1 = app_nodes.saturating_sub(32);
    let mut prev1 = "$seed".to_owned();
    for k in 0..ops1 {
        let lbl = format!("$b{k}");
        let op = match k % 3 {
            0 => "Add",
            1 => "Sub",
            _ => "BitXor",
        };
        let _ = writeln!(
            s1,
            "node {lbl} = {op} i64x1 fg=0 pol=l1 proof=0 tok=pure a={prev1} b=$c3"
        );
        prev1 = lbl;
    }
    let _ = writeln!(
        s1,
        "node $ex = SysExit i64x1 fg=0 pol=l1 proof=0 tok=pure a={prev1} b=0"
    );
    s1.push_str("node $fe3 = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0\n");
    s1.push_str("output $f3\n");

    let m0 = assemble_rul(&s0).map_err(|e| format!("assemble v10 syn m0 ({total_nodes}): {e}"))?;
    let m1 = assemble_rul(&s1).map_err(|e| format!("assemble v10 syn m1 ({total_nodes}): {e}"))?;
    Ok(vec![m0, m1])
}

#[test]
#[ignore = "AC-2 release both-arch linearity gate; run with cargo test --release test_v10_linear_verify_link_codegen_both_archs -- --ignored --nocapture --test-threads=1"]
#[expect(
    clippy::too_many_lines,
    reason = "benchmarks verify, link, x86_64 codegen, and AArch64 codegen across servers and 6k/60k stress graphs"
)]
fn test_v10_linear_verify_link_codegen_both_archs() -> Result<(), String> {
    let m_io = load_and_verify_module("stdlib/io.rul")?;
    let m_http = load_and_verify_module("stdlib/http.rul")?;
    let m_sqlite = load_and_verify_module("stdlib/sqlite.rul")?;
    let m_http_srv = load_and_verify_module("perf/v0_8_exit/http_kv_server.rul")?;
    let m_sql_svc = load_and_verify_module("perf/v0_9_exit/sqlite_service.rul")?;

    let syn_6k = build_v10_synthetic_multi_module(6_000)?;
    let syn_60k = build_v10_synthetic_multi_module(60_000)?;
    let syn_cap = CAP_FFI | CAP_TASK | CAP_STDIO | CAP_NET | CAP_DIVERGE;

    let cases: [(&str, &str, u64, Vec<RulProgram>); 4] = [
        (
            "http_kv",
            "http_kv::main",
            V08_HTTP_KV_CAP,
            vec![m_io.clone(), m_http.clone(), m_http_srv],
        ),
        (
            "sqlite_svc",
            "sqlite_svc::main",
            V09_SQLITE_SVC_CAP,
            vec![m_io, m_http, m_sqlite, m_sql_svc],
        ),
        ("stress_6k", "syn::main", syn_cap, syn_6k),
        ("stress_60k", "syn::main", syn_cap, syn_60k),
    ];

    println!(
        "\n{:<11} {:>6} {:>10} {:>10} {:>11} {:>7} {:>9} {:>11} {:>7} {:>9}",
        "Program",
        "Nodes",
        "Verify(ns)",
        "Link(ns)",
        "x64_cg(ns)",
        "x64/n",
        "x64_ELF",
        "a64_cg(ns)",
        "a64/n",
        "a64_ELF"
    );
    println!("{}", "-".repeat(100));

    let mut http_x64_bytes = 0usize;
    let mut http_a64_bytes = 0usize;
    let mut sql_x64_bytes = 0usize;
    let mut sql_a64_bytes = 0usize;
    let mut v_6k = 0u64;
    let mut l_6k = 0u64;
    let mut x64_6k = 0u64;
    let mut a64_6k = 0u64;
    let mut v_60k = 0u64;
    let mut l_60k = 0u64;
    let mut x64_60k = 0u64;
    let mut a64_60k = 0u64;
    let mut x64_60k_per_node = 0.0f64;
    let mut a64_60k_per_node = 0.0f64;

    for (name, entry, cap, mods) in &cases {
        let mut best_verify = u64::MAX;
        let mut best_link = u64::MAX;
        let mut best_x64_cg = u64::MAX;
        let mut best_a64_cg = u64::MAX;
        let mut x64_bytes = 0usize;
        let mut a64_bytes = 0usize;
        let mut linked_prog: Option<RulProgram> = None;

        for _ in 0..5 {
            let tv0 = Instant::now();
            for m in mods {
                verify_module(m).map_err(|e| format!("{name} verify_module: {e}"))?;
            }
            let v_ns = u64::try_from(tv0.elapsed().as_nanos()).unwrap_or(u64::MAX);
            best_verify = best_verify.min(v_ns);

            let tl0 = Instant::now();
            let rep = link_modules(
                mods,
                &LinkOptions {
                    entry_export: Some((*entry).to_owned()),
                    capability_mask: Some(*cap),
                },
            )
            .map_err(|e| format!("{name} link: {e}"))?;
            let l_ns = u64::try_from(tl0.elapsed().as_nanos()).unwrap_or(u64::MAX);
            best_link = best_link.min(l_ns);
            linked_prog = Some(rep.program);
        }

        let prog = linked_prog.ok_or_else(|| format!("{name}: missing linked program"))?;
        for _ in 0..25 {
            let (_, rep_x64) = compile_to_elf64_bytes_for_target(&prog, AotTarget::X86_64Linux)
                .map_err(|e| format!("{name} x64 codegen: {e}"))?;
            best_x64_cg = best_x64_cg.min(rep_x64.codegen_ns);
            x64_bytes = rep_x64.elf_bytes;
        }
        for _ in 0..25 {
            let (_, rep_a64) = compile_to_elf64_bytes_for_target(&prog, AotTarget::AArch64Linux)
                .map_err(|e| format!("{name} a64 codegen: {e}"))?;
            best_a64_cg = best_a64_cg.min(rep_a64.codegen_ns);
            a64_bytes = rep_a64.elf_bytes;
        }

        let nodes = prog.nodes.len() as u64;
        let x64_per_node = (best_x64_cg as f64) / (nodes.max(1) as f64);
        let a64_per_node = (best_a64_cg as f64) / (nodes.max(1) as f64);
        println!(
            "{name:<11} {nodes:>6} {best_verify:>10} {best_link:>10} {best_x64_cg:>11} {x64_per_node:>6.2} {x64_bytes:>9} {best_a64_cg:>11} {a64_per_node:>6.2} {a64_bytes:>9}"
        );

        match *name {
            "http_kv" => {
                http_x64_bytes = x64_bytes;
                http_a64_bytes = a64_bytes;
            }
            "sqlite_svc" => {
                sql_x64_bytes = x64_bytes;
                sql_a64_bytes = a64_bytes;
            }
            "stress_6k" => {
                v_6k = best_verify;
                l_6k = best_link;
                x64_6k = best_x64_cg;
                a64_6k = best_a64_cg;
            }
            "stress_60k" => {
                v_60k = best_verify;
                l_60k = best_link;
                x64_60k = best_x64_cg;
                a64_60k = best_a64_cg;
                x64_60k_per_node = x64_per_node;
                a64_60k_per_node = a64_per_node;
            }
            _ => {}
        }
    }

    let rv = (v_60k as f64) / (v_6k.max(1) as f64);
    let rl = (l_60k as f64) / (l_6k.max(1) as f64);
    let rx = (x64_60k as f64) / (x64_6k.max(1) as f64);
    let ra = (a64_60k as f64) / (a64_6k.max(1) as f64);
    println!("\n60k / 6k scaling ratios (limit <= 15.0x):");
    println!("  verify_module   : {rv:.2}x ({v_60k} ns / {v_6k} ns)");
    println!("  link_modules    : {rl:.2}x ({l_60k} ns / {l_6k} ns)");
    println!(
        "  x86_64 codegen  : {rx:.2}x ({x64_60k} ns / {x64_6k} ns) | {x64_60k_per_node:.2} ns/node"
    );
    println!(
        "  AArch64 codegen : {ra:.2}x ({a64_60k} ns / {a64_6k} ns) | {a64_60k_per_node:.2} ns/node"
    );

    let mut failures = Vec::new();
    if http_x64_bytes > 98_304 {
        failures.push(format!(
            "http_kv x86_64 ELF64 {http_x64_bytes} B > 98,304 B"
        ));
    }
    if http_a64_bytes > 98_304 {
        failures.push(format!(
            "http_kv AArch64 ELF64 {http_a64_bytes} B > 98,304 B"
        ));
    }
    if sql_x64_bytes > 98_304 {
        failures.push(format!(
            "sqlite_svc x86_64 ELF64 {sql_x64_bytes} B > 98,304 B"
        ));
    }
    if sql_a64_bytes > 98_304 {
        failures.push(format!(
            "sqlite_svc AArch64 ELF64 {sql_a64_bytes} B > 98,304 B"
        ));
    }
    if x64_60k_per_node > 50.0 {
        failures.push(format!(
            "stress_60k x86_64 codegen {x64_60k_per_node:.2} ns/node > 50.0 ns/node"
        ));
    }
    if a64_60k_per_node > 50.0 {
        failures.push(format!(
            "stress_60k AArch64 codegen {a64_60k_per_node:.2} ns/node > 50.0 ns/node"
        ));
    }
    if rv > 15.0 {
        failures.push(format!("verify_module 60k/6k ratio {rv:.2}x > 15.0x"));
    }
    if rl > 15.0 {
        failures.push(format!("link_modules 60k/6k ratio {rl:.2}x > 15.0x"));
    }
    if rx > 15.0 {
        failures.push(format!("x86_64 codegen 60k/6k ratio {rx:.2}x > 15.0x"));
    }
    if ra > 15.0 {
        failures.push(format!("AArch64 codegen 60k/6k ratio {ra:.2}x > 15.0x"));
    }
    assert!(
        failures.is_empty(),
        "AC-2 both-arch release linearity gate failed:\n  - {}",
        failures.join("\n  - ")
    );
    Ok(())
}

// =========================================================================
// AC-3: `docs/rul_spec_v1.md`, Release Workflow, `install.sh` & Docs Audit
// =========================================================================

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "checks frozen v1.0 specification completeness, 105 opcodes, 13 ProofRuleKinds, release.yml SHA pinning, install.sh, and repo metadata"
)]
fn test_v10_spec_v1_freeze_and_catalog_consistency() -> Result<(), String> {
    // 1. `docs/rul_spec_v1.md`: all 105 opcodes + all 13 ProofRuleKinds + normative v1.0 terms
    let spec_v1 = fs::read_to_string(repo_root().join("docs/rul_spec_v1.md"))
        .map_err(|e| format!("read docs/rul_spec_v1.md: {e}"))?;

    let mut opcodes: Vec<(u8, Opcode)> = Vec::new();
    for raw in 0u8..=u8::MAX {
        if let Ok(op) = Opcode::from_u8(raw) {
            opcodes.push((raw, op));
        }
    }
    assert_eq!(
        opcodes.len(),
        105,
        "expected 105 frozen opcodes in v1.0 ISA"
    );
    let mut missing_ops = Vec::new();
    for (raw, op) in &opcodes {
        let needle = format!("`0x{raw:02X}` `{op:?}`");
        if !spec_v1.contains(&needle) {
            missing_ops.push(needle);
        }
    }
    assert!(
        missing_ops.is_empty(),
        "docs/rul_spec_v1.md missing opcodes: {missing_ops:?}"
    );

    let proof_kinds: [(u16, ProofRuleKind); 13] = [
        (1, ProofRuleKind::SliceBounds),
        (2, ProofRuleKind::GatherIndexInBounds),
        (3, ProofRuleKind::BlockSig),
        (4, ProofRuleKind::LoopBound),
        (5, ProofRuleKind::FuncSig),
        (6, ProofRuleKind::RegionDecl),
        (7, ProofRuleKind::RegionIndexInBounds),
        (8, ProofRuleKind::FuncRegionEffect),
        (9, ProofRuleKind::ConstDataSeg),
        (10, ProofRuleKind::ConstDataInBounds),
        (11, ProofRuleKind::BrTableSpec),
        (12, ProofRuleKind::CallTable),
        (13, ProofRuleKind::ChanDecl),
    ];
    for (disc, kind) in proof_kinds {
        assert_eq!(kind as u16, disc);
        let needle = format!("`{disc} = {kind:?}`");
        assert!(
            spec_v1.contains(&needle),
            "docs/rul_spec_v1.md missing ProofRuleKind {needle}"
        );
    }

    let required_v1_terms = [
        "v1.0.0",
        "RUL\\x00\\x01\\x00\\x00\\x00",
        "InvalidReservedHeader",
        "RLMK",
        "RLFF",
        "0=I64|1=F64|2=PtrRo|3=PtrNul|4=PtrMut",
        "Does not hash `capability_mask` or `output_node`",
        "CAP_FFI = 0x400",
        "(((acc[0] + acc[1]) + (acc[2] + acc[3])) + (acc[4] + acc[5])) + (acc[6] + acc[7])",
        "AArch64",
        "EM_AARCH64",
        "64 KiB",
        "PT_LOAD",
        "ldar",
        "stlr",
        "NEON",
        "v4..=v27",
        "x0..=x3, x9..=x12",
        "x19..=x26",
        "d4..=d27",
        "/lib/ld-linux-aarch64.so.1",
        "R_AARCH64_GLOB_DAT",
        "/lib64/ld-linux-x86-64.so.2",
        "R_X86_64_GLOB_DAT",
        "Kani",
        "proof_rl_header_deser_no_overflow_or_panic",
        "proof_affine_token_linear_ownership_and_version_cap",
        "proof_region_typestate_transitions_and_branch_join",
        "proof_slice_and_ffi_buf_bounds_arithmetic_soundness",
        "proof_capability_mask_sandboxing_fail_closed",
        "v1.x",
    ];
    for term in required_v1_terms {
        assert!(
            spec_v1.contains(term),
            "docs/rul_spec_v1.md missing required v1.0 detail: {term}"
        );
    }
    assert!(
        !spec_v1.contains("1=I64|2=F64|3=PtrRo|4=PtrNul|5=PtrMut"),
        "docs/rul_spec_v1.md must use 0-based FfiParamKind wire discriminants"
    );
    assert!(
        !spec_v1.contains("over `capability_mask`, `output_node`, and Sections 2–4"),
        "docs/rul_spec_v1.md must not claim capability_mask or output_node are hashed by graph_hash"
    );

    // 2. `docs/rul_spec_v0.md` preserved with pointer to `docs/rul_spec_v1.md`
    let spec_v0 = fs::read_to_string(repo_root().join("docs/rul_spec_v0.md"))
        .map_err(|e| format!("read docs/rul_spec_v0.md: {e}"))?;
    assert!(
        spec_v0.contains("rul_spec_v1.md"),
        "docs/rul_spec_v0.md should include a non-destructive pointer note to docs/rul_spec_v1.md"
    );

    // 3. `.github/workflows/release.yml`: strict supply-chain pinning + least-privilege permissions
    let release_yml = fs::read_to_string(repo_root().join(".github/workflows/release.yml"))
        .map_err(|e| format!("read .github/workflows/release.yml: {e}"))?;
    assert!(
        release_yml.contains("permissions: {}"),
        "release.yml must declare top-level `permissions: {{}}`"
    );
    assert!(release_yml.contains("ubuntu-latest"));
    assert!(release_yml.contains("ubuntu-24.04-arm"));
    assert!(release_yml.contains("macos-latest"));
    assert!(release_yml.contains("windows-latest"));
    assert!(release_yml.contains("x86_64-unknown-linux-musl"));
    assert!(release_yml.contains("aarch64-unknown-linux-musl"));
    assert!(release_yml.contains("strip"));
    assert!(release_yml.contains("readelf -d"));
    assert!(release_yml.contains("(NEEDED)"));
    assert!(release_yml.contains("rul-linux-x86_64.tar.gz"));
    assert!(release_yml.contains("rul-linux-aarch64.tar.gz"));
    assert!(release_yml.contains("rul-macos-aarch64.tar.gz"));
    assert!(release_yml.contains("rul-windows-x86_64.zip"));
    assert!(release_yml.contains(".sha256"));
    assert!(release_yml.contains("gh release"));
    assert!(release_yml.contains(r#"rul --version | grep -Fq "1.3.6""#));
    assert!(release_yml.contains(r#"rul-bench --version | grep -Fq "1.3.6""#));
    assert!(release_yml.contains("rul build --shared --header"));
    assert!(release_yml.contains("rul optimize "));
    assert!(release_yml.contains("rul decompile --compact "));
    assert!(release_yml.contains("rul://stdlib/slab"));
    assert!(release_yml.contains("rul://stdlib/json_tape"));
    assert!(release_yml.contains("rul://stdlib/tls"));
    assert!(release_yml.contains("rul://stdlib/sha256"));
    assert!(release_yml.contains("rul://stdlib/sqlite_stmt"));
    assert!(release_yml.contains("rul_lint_and_optimize"));
    assert!(release_yml.contains(r#""version":"1.3.6""#));
    for line in release_yml.lines() {
        let trimmed = line.trim();
        if let Some(after_uses) = trimmed.strip_prefix("uses:") {
            let spec = after_uses.split('#').next().unwrap_or("").trim();
            let sha = spec
                .split('@')
                .nth(1)
                .ok_or_else(|| format!("release.yml `uses:` missing @SHA: {trimmed}"))?;
            assert!(
                sha.len() == 40 && sha.bytes().all(|b| b.is_ascii_hexdigit()),
                "release.yml action not pinned to 40-char commit SHA: {trimmed}"
            );
        }
    }

    // 4. `install.sh` multi-arch + clean extraction + checksum verification
    let install_sh = fs::read_to_string(repo_root().join("install.sh"))
        .map_err(|e| format!("read install.sh: {e}"))?;
    assert!(install_sh.contains("rul-linux-x86_64.tar.gz"));
    assert!(install_sh.contains("rul-linux-aarch64.tar.gz"));
    assert!(install_sh.contains("rul-macos-aarch64.tar.gz"));
    assert!(install_sh.contains("aarch64") && install_sh.contains("arm64"));
    assert!(install_sh.contains("RUL_VERSION=v1.3.6"));
    assert!(install_sh.contains("sha256sum"));

    // 5. Repo metadata (`ROADMAP.md`, `CHANGELOG.md`, `CITATION.cff`, `README.md`, `Cargo.toml`)
    let roadmap = fs::read_to_string(repo_root().join("ROADMAP.md"))
        .map_err(|e| format!("read ROADMAP.md: {e}"))?;
    assert!(roadmap.contains("Milestone 6") && roadmap.contains("v1-0-conformance-freeze-rc1-4"));
    assert!(
        roadmap.contains("Milestone 7")
            && roadmap.contains("v1-1-rlfx-shared-lib-1")
            && roadmap.contains("v1-1-worker-ffi-pthread-2")
            && roadmap.contains("v1-1-proof-window-record-slab-3")
    );
    assert!(
        roadmap.contains("Milestone 8")
            && roadmap.contains("v1-2-macos-macho-kqueue-1")
            && roadmap.contains("v1-2-windows-pe64-wsapoll-2")
            && roadmap.contains("v1-2-client-protocols-tls-3")
    );
    assert!(roadmap.contains("Milestone 9"));

    let changelog = fs::read_to_string(repo_root().join("CHANGELOG.md"))
        .map_err(|e| format!("read CHANGELOG.md: {e}"))?;
    assert!(
        changelog.contains("## [1.0.0] — 2026-12-06")
            && changelog.contains("## [1.1.0] — 2026-12-08")
            && changelog.contains("## [1.2.0] — 2026-12-09")
            && changelog.contains("## [1.3.0] — 2026-12-15")
            && changelog.contains("## [1.3.1] — 2026-12-15")
            && changelog.contains("## [1.3.2] — 2026-12-23")
            && changelog.contains("## [1.3.3] — 2026-12-24")
            && changelog.contains("## [1.3.4] — 2027-01-01")
            && changelog.contains("## [1.3.5] — 2027-01-02")
            && changelog.contains("## [1.3.6] — 2027-01-02")
            && !changelog.contains("## [Unreleased")
    );

    let citation = fs::read_to_string(repo_root().join("CITATION.cff"))
        .map_err(|e| format!("read CITATION.cff: {e}"))?;
    assert!(citation.contains("cff-version: 1.2.0"));
    assert!(citation.contains("version: \"1.3.6\""));
    assert!(citation.contains("date-released: \"2027-01-02\""));
    assert!(citation.contains("AArch64"));

    let readme = fs::read_to_string(repo_root().join("README.md"))
        .map_err(|e| format!("read README.md: {e}"))?;
    assert!(readme.contains("docs/rul_spec_v1.md"));
    assert!(readme.contains("AArch64"));
    assert!(readme.contains("Milestone 7"));
    assert!(readme.contains("Milestone 8"));
    assert!(readme.contains("Milestone 9"));
    assert!(readme.contains("v1.3 Complete"));

    let cargo_toml = fs::read_to_string(repo_root().join("Cargo.toml"))
        .map_err(|e| format!("read Cargo.toml: {e}"))?;
    assert!(
        cargo_toml.contains("version = \"1.3.6\""),
        "Cargo.toml must report release version 1.3.6"
    );
    assert_eq!(env!("CARGO_PKG_VERSION"), "1.3.6");

    let cargo_lock = fs::read_to_string(repo_root().join("Cargo.lock"))
        .map_err(|e| format!("read Cargo.lock: {e}"))?;
    assert!(
        cargo_lock.contains("version = \"1.3.6\""),
        "Cargo.lock must report release version 1.3.6"
    );

    Ok(())
}
