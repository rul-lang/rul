//! Deterministic Adversarial Byte/Text Fuzzing & Multi-Tier Differential Fuzzing Harness (`v1.0`).
//!
//! Zero external crates: uses a self-contained [`SplitMix64`] PRNG in `std`, strictly preserving
//! `#![forbid(unsafe_code)]` and zero-panic library invariants across:
//! 1. **Adversarial Crash/DoS Fuzzing** ([`run_adversarial_fuzz`]): mutates `.rl` binaries,
//!    `.rul` symbolic text, Section 5b (`RLMK`) linker metadata, and Section 5c (`RLFF`) FFI tables
//!    and drives `RulProgram::from_rl_bytes`, `assemble_rul`, `verify_module`, `verify_program`,
//!    `link_modules`, structured diagnostics (`diagnose_*` + `.to_json()`), and cross-target
//!    `compile_to_elf64_bytes_for_target` (`X86_64Linux`, `AArch64Linux`, `AArch64Macos`, & `X86_64Windows`).
//! 2. **Grammar-Guided Differential Fuzzing** ([`run_differential_fuzz`]): synthesizes valid
//!    Columnar SIMD DAGs (`Tier 0 == Tier 1 == Tier 2 == host AOT`) and Structured /
//!    Region / Function / Branch / Loop / Channel programs (`Tier 0 == host AOT`), compiling
//!    `X86_64Linux` ELF64, `AArch64Linux` ELF64, `AArch64Macos` Mach-O 64, and `X86_64Windows` PE32+ outputs and sampling
//!    `llvm-objdump --arch=aarch64 -d` disassembly when available on the host.

use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

use crate::aot::{
    compile_rl_to_executable_for_target, compile_to_elf64_bytes_for_target,
    run_compiled_executable, run_compiled_structured_executable, write_arena_data_file, AotTarget,
};
use crate::bytecode::{
    ExecPolicy, FfiImport, FfiMetadata, FfiParamKind, FfiRetKind, LinkDirection, LinkMetadata,
    LinkSymbol, LinkSymbolKind, Opcode, ProofEntry, ProofRuleKind, RulProgram, ScheduleHint,
    TypeLane, CAP_DIVERGE, CAP_FFI, CAP_NONE, CAP_TASK, MAX_CONST_DATA_BYTES, MAX_FFI_ARITY,
    MAX_FFI_META_BYTES, MAX_LINK_META_BYTES, MAX_SECTION_ITEMS, RL_FRAME_SIZE, RL_HEADER_SIZE,
    RL_MAGIC,
};
use crate::diagnostics::{
    diagnose_format_error, diagnose_link_error, diagnose_rul_error, diagnose_verify_error,
    StructuredDiagnostic,
};
use crate::engine::{
    execute_tier0_interpreter, execute_tier1_stencil, execute_tier2_fused, RuntimeValue,
};
use crate::linker::{link_modules, LinkOptions};
use crate::transpiler::{assemble_rul, program_to_rul, SymbolicGraphBuilder};
use crate::verifier::{verify_module, verify_program, VerifiedSummary};

/// Default deterministic seed (`"RUL1"` in ASCII) for `rul-bench --fuzz`.
pub const DEFAULT_FUZZ_SEED: u64 = 0x5255_4C31;

/// Default iteration count for `rul-bench --fuzz`.
pub const DEFAULT_FUZZ_ITERATIONS: usize = 50_000;

/// Maximum mutated payload length kept in RAM during adversarial byte fuzzing (`8 KiB`).
const MAX_FUZZ_BUF_LEN: usize = 8192;

static FUZZ_TMP_SEQ: AtomicU64 = AtomicU64::new(0);
static HAS_LLVM_OBJDUMP: OnceLock<bool> = OnceLock::new();

/// Deterministic `SplitMix64` pseudo-random number generator (zero external dependencies).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// Creates a new [`SplitMix64`] stream initialized from `seed`.
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Advances the generator and returns the next 64-bit pseudo-random word.
    #[must_use]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Returns the next 32-bit pseudo-random word.
    #[must_use]
    pub fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }

    /// Returns a byte in `0..=255`.
    #[must_use]
    pub fn next_u8(&mut self) -> u8 {
        (self.next_u64() >> 56) as u8
    }

    /// Returns a uniform-modulo index in `0..bound` (or `0` if `bound == 0`).
    #[must_use]
    pub fn next_usize(&mut self, bound: usize) -> usize {
        if bound == 0 {
            return 0;
        }
        let b = u64::try_from(bound).unwrap_or(u64::MAX);
        usize::try_from(self.next_u64() % b).unwrap_or(0)
    }

    /// Returns a pseudo-random boolean.
    #[must_use]
    pub fn gen_bool(&mut self) -> bool {
        (self.next_u64() & 1) == 1
    }

    /// Returns an `i64` in `[lo, hi]` inclusive (if `lo >= hi`, returns `lo`).
    #[must_use]
    pub fn gen_range_i64(&mut self, lo: i64, hi: i64) -> i64 {
        if lo >= hi {
            return lo;
        }
        let span = lo.abs_diff(hi);
        let offset = if span == u64::MAX {
            self.next_u64()
        } else {
            self.next_u64() % (span + 1)
        };
        lo.wrapping_add_unsigned(offset)
    }
}

/// Configuration for adversarial byte/text/metadata crash & DoS fuzzing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AdversarialFuzzConfig {
    /// Total number of adversarial mutation iterations to execute.
    pub iterations: usize,
    /// Deterministic PRNG seed.
    pub seed: u64,
}

/// Deterministic summary metrics returned by [`run_adversarial_fuzz`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AdversarialFuzzReport {
    /// Total adversarial iterations executed.
    pub iterations: usize,
    /// Seed used for this run.
    pub seed: u64,
    /// Number of `.rl` binary mutation cases executed.
    pub rl_mutations: usize,
    /// Number of `.rul` text mutation cases executed.
    pub rul_mutations: usize,
    /// Number of Section 5b (`RLMK`) mutation cases executed.
    pub rlmk_mutations: usize,
    /// Number of Section 5c (`RLFF`) mutation cases executed.
    pub rlff_mutations: usize,
    /// Count of mutated inputs that decoded/assembled into a `RulProgram`.
    pub decoded_ok: usize,
    /// Count of mutated inputs accepted by `verify_program`.
    pub verified_ok: usize,
    /// Count of mutated inputs accepted by `verify_module`.
    pub module_verified_ok: usize,
    /// Count of mutated module pairs accepted by `link_modules`.
    pub linked_ok: usize,
    /// Count of verified mutated programs compiled to `X86_64Linux` `ELF64`.
    pub aot_x86_64_ok: usize,
    /// Count of verified mutated programs compiled to `AArch64Linux` `ELF64`.
    pub aot_aarch64_ok: usize,
    /// Count of structured diagnostic JSON payloads validated.
    pub diagnostics_checked: usize,
    /// Deterministic FNV-1a digest over all iteration outcomes (for reproducibility checks).
    pub digest: u64,
}

/// Configuration for grammar-guided valid program synthesis and multi-tier differential fuzzing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DifferentialFuzzConfig {
    /// Number of random valid Columnar SIMD graphs to synthesize and differentially execute.
    pub columnar_cases: usize,
    /// Number of random valid Structured / Region / Function / Branch / Loop / Channel graphs.
    pub structured_cases: usize,
    /// Deterministic PRNG seed.
    pub seed: u64,
    /// Whether to sample `llvm-objdump --arch=aarch64 -d` validation when available on PATH.
    pub check_aarch64_objdump: bool,
}

/// Summary metrics returned by [`run_differential_fuzz`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DifferentialFuzzReport {
    /// Seed used for this run.
    pub seed: u64,
    /// Number of Columnar SIMD differential cases verified (`Tier 0 == Tier 1 == Tier 2 == AOT`).
    pub columnar_passed: usize,
    /// Number of Structured differential cases verified (`Tier 0 == AOT`).
    pub structured_passed: usize,
    /// Number of `AArch64` `ELF64` binaries validated via `llvm-objdump --arch=aarch64 -d`.
    pub aarch64_disassembled: usize,
    /// Deterministic FNV-1a digest over all differential outputs.
    pub digest: u64,
}

/// Combined fuzzing campaign configuration for `rul-bench --fuzz`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FuzzCampaignConfig {
    /// Adversarial mutation iterations.
    pub iterations: usize,
    /// Columnar differential cases.
    pub columnar_cases: usize,
    /// Structured differential cases.
    pub structured_cases: usize,
    /// Deterministic seed.
    pub seed: u64,
}

/// Combined report returned by [`run_fuzz_campaign`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FuzzCampaignReport {
    /// Adversarial crash/DoS fuzzing report.
    pub adversarial: AdversarialFuzzReport,
    /// Differential execution fuzzing report.
    pub differential: DifferentialFuzzReport,
}

/// Decodes and verifies raw `.rl` bytes, returning either [`VerifiedSummary`] or a structured diagnostic.
///
/// # Errors
/// Returns a boxed [`StructuredDiagnostic`] for binary format or verification failures.
pub fn diagnose_rl_bytes(bytes: &[u8]) -> Result<VerifiedSummary, Box<StructuredDiagnostic>> {
    let prog =
        RulProgram::from_rl_bytes(bytes).map_err(|err| Box::new(diagnose_format_error(&err)))?;
    verify_program(&prog).map_err(|diag| Box::new(diagnose_verify_error(&prog, &diag)))
}

/// Assembles and verifies `.rul` symbolic source text, returning either [`VerifiedSummary`] or a structured diagnostic.
///
/// # Errors
/// Returns a boxed [`StructuredDiagnostic`] for assembly or verification failures.
pub fn diagnose_rul_source(src: &str) -> Result<VerifiedSummary, Box<StructuredDiagnostic>> {
    let prog = assemble_rul(src).map_err(|err| Box::new(diagnose_rul_error(&err)))?;
    verify_program(&prog).map_err(|diag| Box::new(diagnose_verify_error(&prog, &diag)))
}

fn mix_digest(digest: &mut u64, tag: u64) {
    *digest ^= tag;
    *digest = digest.wrapping_mul(0x0100_0000_01B3);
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

fn llvm_objdump_policy(
    available: bool,
    is_linux: bool,
    is_ci: bool,
    context: &str,
) -> Result<bool, String> {
    if available {
        return Ok(true);
    }
    if is_linux && is_ci {
        return Err(format!(
            "{context}: llvm-objdump is required on Linux CI (CI env var is set) but was not found on PATH"
        ));
    }
    Ok(false)
}

/// Checks whether `llvm-objdump` is available on `PATH`.
///
/// Returns `Ok(true)` when available, `Ok(false)` when absent outside Linux CI,
/// and `Err(...)` on Linux CI (`cfg!(target_os = "linux") && std::env::var_os("CI").is_some()`)
/// so machine-code disassembly scans never skip silently in Linux CI.
pub(crate) fn require_llvm_objdump(context: &str) -> Result<bool, String> {
    llvm_objdump_policy(
        has_llvm_objdump(),
        cfg!(target_os = "linux"),
        std::env::var_os("CI").is_some(),
        context,
    )
}

fn next_tmp_path(tag: &str, ext: &str) -> PathBuf {
    let seq = FUZZ_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "rul_v10_fuzz_{tag}_{}_{seq}{ext}",
        std::process::id()
    ))
}

fn read_u16_le(buf: &[u8], off: usize) -> Result<u16, String> {
    let bytes: [u8; 2] = buf
        .get(off..off.saturating_add(2))
        .and_then(|s| s.try_into().ok())
        .ok_or_else(|| format!("ELF truncated at u16 offset {off}"))?;
    Ok(u16::from_le_bytes(bytes))
}

fn read_u32_le(buf: &[u8], off: usize) -> Result<u32, String> {
    let bytes: [u8; 4] = buf
        .get(off..off.saturating_add(4))
        .and_then(|s| s.try_into().ok())
        .ok_or_else(|| format!("ELF truncated at u32 offset {off}"))?;
    Ok(u32::from_le_bytes(bytes))
}

fn read_u64_le(buf: &[u8], off: usize) -> Result<u64, String> {
    let bytes: [u8; 8] = buf
        .get(off..off.saturating_add(8))
        .and_then(|s| s.try_into().ok())
        .ok_or_else(|| format!("ELF truncated at u64 offset {off}"))?;
    Ok(u64::from_le_bytes(bytes))
}

fn validate_elf64_image(elf: &[u8], target: AotTarget, tag: &str) -> Result<(), String> {
    if elf.len() < 120 {
        return Err(format!("{tag}: ELF too small ({} bytes)", elf.len()));
    }
    if elf.get(0..4) != Some(&[0x7F, b'E', b'L', b'F']) {
        return Err(format!("{tag}: invalid ELF magic"));
    }
    if elf.get(4).copied() != Some(2) || elf.get(5).copied() != Some(1) {
        return Err(format!("{tag}: expected ELFCLASS64 little-endian"));
    }
    let e_machine = read_u16_le(elf, 18)?;
    if e_machine != target.elf_machine() {
        return Err(format!(
            "{tag}: expected e_machine={}, got {e_machine}",
            target.elf_machine()
        ));
    }
    let e_entry = read_u64_le(elf, 24)?;
    let e_phoff = read_u64_le(elf, 32)?;
    let e_phentsize = read_u16_le(elf, 54)?;
    let e_phnum = read_u16_le(elf, 56)?;
    if e_phoff != 64 || e_phentsize != 56 || e_phnum == 0 {
        return Err(format!(
            "{tag}: invalid phdr layout (phoff={e_phoff}, phentsize={e_phentsize}, phnum={e_phnum})"
        ));
    }
    if target == AotTarget::AArch64Linux && (e_entry % 4 != 0) {
        return Err(format!(
            "{tag}: AArch64 entry point {e_entry:#x} is not 4-byte aligned"
        ));
    }
    Ok(())
}

fn disassemble_aarch64_elf(elf: &[u8], tag: &str) -> Result<(), String> {
    if !require_llvm_objdump(tag)? {
        return Ok(());
    }
    // Check first PT_LOAD code segment size and verify zero <unknown>/udf decodings.
    let p0_type = read_u32_le(elf, 64)?;
    let p0_flags = read_u32_le(elf, 68)?;
    if p0_type != 1 || p0_flags != 5 {
        return Err(format!(
            "{tag}: PT_LOAD#0 expected type=1 flags=5 (PF_R|PF_X), got type={p0_type} flags={p0_flags}"
        ));
    }
    let path = next_tmp_path("objdump", ".elf");
    fs::write(&path, elf).map_err(|e| format!("{tag}: write temp ELF failed: {e}"))?;
    let out = Command::new("llvm-objdump")
        .args(["--arch=aarch64", "-d"])
        .arg(&path)
        .output();
    let _ = fs::remove_file(&path);
    let output = out.map_err(|e| format!("{tag}: llvm-objdump exec failed: {e}"))?;
    if !output.status.success() {
        return Err(format!(
            "{tag}: llvm-objdump failed: {}",
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    let disasm = String::from_utf8_lossy(&output.stdout);
    if disasm.trim().is_empty()
        || disasm.contains("<unknown>")
        || disasm.contains("\tudf\t")
        || disasm.contains(" udf ")
        || disasm
            .lines()
            .any(|line| line.trim_end().ends_with("\tudf"))
    {
        return Err(format!(
            "{tag}: llvm-objdump returned empty output or found <unknown>/udf instruction in AArch64 output"
        ));
    }
    Ok(())
}

/// Recomputes and patches the 64-bit FNV-1a `graph_hash` in `buf[8..16]` if `buf` has valid
/// header section lengths matching `buf.len()`. This allows bit-mutated `.rl` buffers to reach
/// deeper deserialization, verification, linking, and AOT stages rather than failing early on hash.
fn try_patch_rl_graph_hash(buf: &mut [u8]) {
    if buf.len() < RL_HEADER_SIZE {
        return;
    }
    let Some(hdr) = buf.get(0..RL_HEADER_SIZE) else {
        return;
    };
    let read_u32 = |off: usize| -> Option<u32> {
        let arr: [u8; 4] = hdr.get(off..off + 4)?.try_into().ok()?;
        Some(u32::from_le_bytes(arr))
    };
    let (
        Some(arena_count),
        Some(proof_count),
        Some(node_count),
        Some(const_len),
        Some(link_len),
        Some(ffi_len),
    ) = (
        read_u32(24),
        read_u32(28),
        read_u32(32),
        read_u32(40),
        read_u32(44),
        read_u32(48),
    )
    else {
        return;
    };
    let Some(total_frames) = (arena_count as usize)
        .checked_add(proof_count as usize)
        .and_then(|v| v.checked_add(node_count as usize))
    else {
        return;
    };
    let Some(frames_bytes) = total_frames.checked_mul(RL_FRAME_SIZE) else {
        return;
    };
    let Some(expected_len) = RL_HEADER_SIZE
        .checked_add(frames_bytes)
        .and_then(|v| v.checked_add(const_len as usize))
        .and_then(|v| v.checked_add(link_len as usize))
        .and_then(|v| v.checked_add(ffi_len as usize))
    else {
        return;
    };
    if buf.len() != expected_len {
        return;
    }

    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let prime: u64 = 0x0100_0000_01b3;
    let mut mix = |bytes: &[u8]| {
        for &b in bytes {
            hash ^= u64::from(b);
            hash = hash.wrapping_mul(prime);
        }
    };
    let frames_end = RL_HEADER_SIZE + frames_bytes;
    if let Some(frames_slice) = buf.get(RL_HEADER_SIZE..frames_end) {
        mix(frames_slice);
    }
    let const_end = frames_end + (const_len as usize);
    if const_len > 0 {
        mix(&[0xD5]);
        mix(&u64::from(const_len).to_le_bytes());
        if let Some(s) = buf.get(frames_end..const_end) {
            mix(s);
        }
    }
    let link_end = const_end + (link_len as usize);
    if link_len > 0 {
        mix(&[0xD6]);
        mix(&u64::from(link_len).to_le_bytes());
        if let Some(s) = buf.get(const_end..link_end) {
            mix(s);
        }
    }
    let ffi_end = link_end + (ffi_len as usize);
    if ffi_len > 0 {
        mix(&[0xD7]);
        mix(&u64::from(ffi_len).to_le_bytes());
        if let Some(s) = buf.get(link_end..ffi_end) {
            mix(s);
        }
    }
    if let Some(hash_slot) = buf.get_mut(8..16) {
        hash_slot.copy_from_slice(&hash.to_le_bytes());
    }
}

struct AdversarialCorpus {
    rl_seeds: Vec<Vec<u8>>,
    rul_seeds: Vec<String>,
    module_base: RulProgram,
    partner_module: RulProgram,
    rlmk_seed: Vec<u8>,
    ffi_base: RulProgram,
    rlff_seed: Vec<u8>,
}

fn build_adversarial_corpus() -> AdversarialCorpus {
    let mut rl_seeds = Vec::new();
    let mut rul_seeds = Vec::new();

    // 1. Canonical columnar pipeline
    let col_rul = "\
cap NONE
arena 0 len=16 lane=f64x8
node $a = ArenaInput f64x8 a=0
node $k = ConstF64 f64x1 const=2.5
node $m = CmpGt maskx8 a=$a b=$k
node $sq = Mul f64x8 a=$a b=$a
node $sel = SelectZero f64x8 a=$m b=$sq
node $sum = ReduceSum f64x1 a=$sel
output $sum
";
    rul_seeds.push(col_rul.to_owned());
    if let Ok(p) = assemble_rul(col_rul) {
        rl_seeds.push(p.to_rl_bytes());
    }

    // 2. Structured control-flow + region + loop + function seed
    let struct_rul = "\
cap NONE
proof 1 rule=region_decl target=0 lo=0 hi=16 witness=i64:plain
proof 2 rule=loop_bound target=0 lo=0 hi=8 witness=0
proof 3 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 4 rule=func_sig target=1 lo=0 hi=0 witness=i64
proof func_region_effect func=0 slot=none
proof func_region_effect func=1 slot=0 pre=owned post=owned
node $f0 = Func i64x1 a=0 b=0
node $p0 = LocalGet i64x1 a=0 b=0
node $k1 = ConstI64 i64x1 const_i64=3
node $r0 = Add i64x1 a=$p0 b=$k1
node $e0 = End i64x1 a=$r0 b=1
node $f1 = Func i64x1 a=1 b=0
node $z = ConstI64 i64x1 const_i64=0
node $sz = ConstI64 i64x1 const_i64=4
node $rn = RegionNew i64x1 a=0 b=$sz
node $v = Call i64x1 a=0 b=$sz c=none
node $st = RegionStore i64x1 a=0 b=$z c=$v
node $ls = RegionLease i64x1 a=0 b=0
node $ld = RegionLoad i64x1 a=0 b=$z
node $el = RegionEndLease i64x1 a=0 b=0
node $e1 = End i64x1 a=$ld b=1
output $f1
";
    rul_seeds.push(struct_rul.to_owned());
    if let Ok(p) = assemble_rul(struct_rul) {
        rl_seeds.push(p.to_rl_bytes());
    }

    // 3. Channel + TaskSelf seed
    let chan_rul = "\
cap TASK
chan 0 cap=4 kind=i64
node $t = TaskSelf i64x1 a=0 b=0
node $v = ConstI64 i64x1 const_i64=42
node $s = ChanTrySend i64x1 a=0 b=$v
node $r = ChanTryRecv i64x1 a=0 b=0
node $rv = ChanRecvVal i64x1 a=0 b=0
node $c = ChanClose i64x1 a=0 b=0
node $out = Add i64x1 a=$rv b=$t
output $out
";
    rul_seeds.push(chan_rul.to_owned());
    if let Ok(p) = assemble_rul(chan_rul) {
        rl_seeds.push(p.to_rl_bytes());
    }

    // 4. Multi-module Section 5b (RLMK) seeds
    let partner_rul = "\
cap NONE
export func helper.inc 0
proof 1 rule=func_sig target=0 lo=1 hi=i64 witness=i64
node $f0 = Func i64x1 a=0 b=0
node $p0 = LocalGet i64x1 a=0 b=0
node $one = ConstI64 i64x1 const_i64=1
node $sum = Add i64x1 a=$p0 b=$one
node $e0 = End i64x1 a=$sum b=1
output $f0
";
    let main_mod_rul = "\
cap NONE
import func helper.inc 0
export func app.main 1
proof 1 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 2 rule=func_sig target=1 lo=0 hi=0 witness=i64
node $f1 = Func i64x1 a=1 b=0
node $k = ConstI64 i64x1 const_i64=41
node $res = Call i64x1 a=0 b=$k c=none
node $e1 = End i64x1 a=$res b=1
output $f1
";
    rul_seeds.push(partner_rul.to_owned());
    rul_seeds.push(main_mod_rul.to_owned());
    let partner_module = assemble_rul(partner_rul).unwrap_or_else(|_| RulProgram {
        capability_mask: CAP_NONE,
        arenas: Vec::new(),
        proofs: Vec::new(),
        nodes: Vec::new(),
        output_node: 0,
        const_data: Vec::new(),
        link_meta: Vec::new(),
        ffi_meta: Vec::new(),
        export_meta: Vec::new(),
    });
    let module_base = assemble_rul(main_mod_rul).unwrap_or_else(|_| partner_module.clone());
    rl_seeds.push(module_base.to_rl_bytes());

    let rlmk_seed = if module_base.link_meta.is_empty() {
        LinkMetadata {
            entries: vec![
                LinkSymbol {
                    direction: LinkDirection::Import,
                    kind: LinkSymbolKind::Func,
                    local_id: 0,
                    name: "helper.inc".to_owned(),
                },
                LinkSymbol {
                    direction: LinkDirection::Export,
                    kind: LinkSymbolKind::Func,
                    local_id: 1,
                    name: "app.main".to_owned(),
                },
            ],
        }
        .to_bytes()
        .unwrap_or_default()
    } else {
        module_base.link_meta.clone()
    };

    // 5. Section 5c (RLFF) FFI seed
    let ffi_rul = "\
cap FFI
ffi_import 0 lib=libc.so.6 sym=abs params=i64 ret=i64
node $k = ConstI64 i64x1 const_i64=-7
node $c = FfiCall i64x1 a=0 b=$k
output $c
";
    rul_seeds.push(ffi_rul.to_owned());
    let ffi_base = assemble_rul(ffi_rul).unwrap_or_else(|_| {
        let meta = FfiMetadata {
            libs: vec!["libc.so.6".to_owned()],
            imports: vec![FfiImport {
                lib_idx: 0,
                sym: "abs".to_owned(),
                arity: 1,
                params: [FfiParamKind::I64; MAX_FFI_ARITY],
                ret: FfiRetKind::I64,
                import_flags: 0,
            }],
        };
        RulProgram {
            capability_mask: CAP_FFI,
            arenas: Vec::new(),
            proofs: Vec::new(),
            nodes: Vec::new(),
            output_node: 0,
            const_data: Vec::new(),
            link_meta: Vec::new(),
            ffi_meta: meta.to_bytes().unwrap_or_default(),
            export_meta: Vec::new(),
        }
    });
    rl_seeds.push(ffi_base.to_rl_bytes());
    let rlff_seed = ffi_base.ffi_meta.clone();

    AdversarialCorpus {
        rl_seeds,
        rul_seeds,
        module_base,
        partner_module,
        rlmk_seed,
        ffi_base,
        rlff_seed,
    }
}

fn mutate_bytes_generic(rng: &mut SplitMix64, buf: &mut Vec<u8>) {
    let ops = 1 + rng.next_usize(5);
    for _ in 0..ops {
        match rng.next_usize(9) {
            0 if !buf.is_empty() => {
                // Single bit flip
                let idx = rng.next_usize(buf.len());
                let bit = 1u8 << (rng.next_u8() & 7);
                if let Some(b) = buf.get_mut(idx) {
                    *b ^= bit;
                }
            }
            1 if !buf.is_empty() => {
                // Replace byte with interesting boundary value
                let idx = rng.next_usize(buf.len());
                let interesting = [0x00u8, 0x01, 0x02, 0x04, 0x7F, 0x80, 0xFE, 0xFF];
                let val = interesting
                    .get(rng.next_usize(interesting.len()))
                    .copied()
                    .unwrap_or(0xFF);
                if let Some(b) = buf.get_mut(idx) {
                    *b = val;
                }
            }
            2 if buf.len() >= 4 => {
                // Overwrite a u32 with overflow/boundary value
                let idx = rng.next_usize(buf.len() - 3);
                let boundary_u32 = [
                    0u32,
                    1,
                    0xFFFF,
                    0x0001_0000,
                    MAX_SECTION_ITEMS,
                    MAX_SECTION_ITEMS.saturating_add(1),
                    MAX_CONST_DATA_BYTES.saturating_add(1),
                    MAX_LINK_META_BYTES.saturating_add(1),
                    MAX_FFI_META_BYTES.saturating_add(1),
                    0x8000_0000,
                    u32::MAX - 1,
                    u32::MAX,
                ];
                let v = boundary_u32
                    .get(rng.next_usize(boundary_u32.len()))
                    .copied()
                    .unwrap_or(u32::MAX);
                if let Some(dst) = buf.get_mut(idx..idx + 4) {
                    dst.copy_from_slice(&v.to_le_bytes());
                }
            }
            3 if !buf.is_empty() => {
                // Truncate
                let new_len = rng.next_usize(buf.len());
                buf.truncate(new_len);
            }
            4 => {
                // Append 1..=32 random/NUL/invalid-UTF-8 bytes (bounded)
                let add = 1 + rng.next_usize(32);
                let avail = MAX_FUZZ_BUF_LEN.saturating_sub(buf.len());
                for _ in 0..add.min(avail) {
                    let b = match rng.next_usize(4) {
                        0 => 0x00,
                        1 => 0xFF,
                        2 => 0xC0,
                        _ => rng.next_u8(),
                    };
                    buf.push(b);
                }
            }
            5 if buf.len() >= 2 => {
                // Delete a short slice
                let start = rng.next_usize(buf.len());
                let del_len = 1 + rng.next_usize((buf.len() - start).min(16));
                buf.drain(start..start + del_len);
            }
            6 if buf.len() >= 16 => {
                // Swap two 16-byte frames or chunks
                let a = rng.next_usize(buf.len() - 15);
                let b = rng.next_usize(buf.len() - 15);
                if a != b {
                    let mut tmp = [0u8; 16];
                    if let Some(sa) = buf.get(a..a + 16) {
                        tmp.copy_from_slice(sa);
                    }
                    let mut tmp_b = [0u8; 16];
                    if let Some(sb) = buf.get(b..b + 16) {
                        tmp_b.copy_from_slice(sb);
                    }
                    if let Some(da) = buf.get_mut(a..a + 16) {
                        da.copy_from_slice(&tmp_b);
                    }
                    if let Some(db) = buf.get_mut(b..b + 16) {
                        db.copy_from_slice(&tmp);
                    }
                }
            }
            7 => {
                // Inject embedded NUL or invalid UTF-8 sequence
                let seq = if rng.gen_bool() {
                    &[0x00u8, 0xFF, 0xFE, 0xC0][..]
                } else {
                    &[0xEDu8, 0xA0, 0x80, 0x00][..]
                };
                if buf.len().saturating_add(seq.len()) <= MAX_FUZZ_BUF_LEN {
                    let pos = rng.next_usize(buf.len().saturating_add(1));
                    for (i, &b) in seq.iter().enumerate() {
                        buf.insert(pos + i, b);
                    }
                }
            }
            _ => {
                // Corrupt random byte range
                if !buf.is_empty() {
                    let pos = rng.next_usize(buf.len());
                    let count = 1 + rng.next_usize((buf.len() - pos).min(8));
                    for off in 0..count {
                        if let Some(slot) = buf.get_mut(pos + off) {
                            *slot = rng.next_u8();
                        }
                    }
                }
            }
        }
    }
}

fn mutate_rl_binary(rng: &mut SplitMix64, corpus: &AdversarialCorpus) -> Vec<u8> {
    let mode = rng.next_usize(10);
    if mode == 0 {
        // Synthesize deep control-flow nesting or cyclic/dangling relative operands directly
        let depth = 16 + rng.next_usize(192);
        let mut buf = Vec::with_capacity(RL_HEADER_SIZE + depth * RL_FRAME_SIZE);
        buf.extend_from_slice(&RL_MAGIC);
        buf.extend_from_slice(&0u64.to_le_bytes()); // hash patched below
        let cap = if rng.gen_bool() {
            CAP_NONE
        } else {
            CAP_DIVERGE | CAP_TASK | CAP_FFI
        };
        buf.extend_from_slice(&cap.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes()); // arena_count
        buf.extend_from_slice(&0u32.to_le_bytes()); // proof_count
        let node_count = u32::try_from(depth).unwrap_or(0);
        buf.extend_from_slice(&node_count.to_le_bytes());
        buf.extend_from_slice(&node_count.saturating_sub(1).to_le_bytes()); // output_node
        buf.extend_from_slice(&0u32.to_le_bytes()); // const
        buf.extend_from_slice(&0u32.to_le_bytes()); // link
        buf.extend_from_slice(&0u32.to_le_bytes()); // ffi
        buf.extend_from_slice(&[0u8; 12]);
        for i in 0..depth {
            let mut frame = [0u8; RL_FRAME_SIZE];
            let op = match rng.next_usize(6) {
                0 => Opcode::Block as u8,
                1 => Opcode::Loop as u8,
                2 => Opcode::If as u8,
                3 => Opcode::End as u8,
                4 => Opcode::Add as u8,
                _ => rng.next_u8(),
            };
            frame[0] = op;
            frame[1] = 0x20; // I64_SCALAR
            frame[2] = 0x00; // UNFUSED
            frame[3] = rng.next_u8() % 4;
            // Cyclic or dangling in_a / in_b
            let a: u32 = match rng.next_usize(4) {
                0 => u32::try_from(i).unwrap_or(0),            // self-cycle
                1 => u32::try_from(i + 1).unwrap_or(u32::MAX), // forward reference
                2 => u32::MAX,
                _ => 0xFFFF,
            };
            let b: u32 = if rng.gen_bool() { a } else { rng.next_u32() };
            frame[8..12].copy_from_slice(&a.to_le_bytes());
            frame[12..16].copy_from_slice(&b.to_le_bytes());
            buf.extend_from_slice(&frame);
        }
        if rng.gen_bool() {
            try_patch_rl_graph_hash(&mut buf);
        }
        return buf;
    }

    let seed = corpus
        .rl_seeds
        .get(rng.next_usize(corpus.rl_seeds.len()))
        .cloned()
        .unwrap_or_else(|| vec![0u8; RL_HEADER_SIZE]);
    let mut buf = seed;

    match mode {
        1 | 2 => {
            // Targeted header field overflow/reserved-byte attacks
            if buf.len() >= RL_HEADER_SIZE {
                let field_offsets = [24usize, 28, 32, 36, 40, 44, 48];
                let off = field_offsets
                    .get(rng.next_usize(field_offsets.len()))
                    .copied()
                    .unwrap_or(32);
                let bad_vals = [
                    0u32,
                    1,
                    MAX_SECTION_ITEMS,
                    MAX_SECTION_ITEMS + 1,
                    0x7FFF_FFFF,
                    0xFFFF_FFF0,
                    u32::MAX,
                ];
                let val = bad_vals
                    .get(rng.next_usize(bad_vals.len()))
                    .copied()
                    .unwrap_or(u32::MAX);
                if let Some(dst) = buf.get_mut(off..off + 4) {
                    dst.copy_from_slice(&val.to_le_bytes());
                }
                if rng.gen_bool() {
                    // Corrupt reserved header bytes [52..64]
                    let rpos = 52 + rng.next_usize(12);
                    if let Some(b) = buf.get_mut(rpos) {
                        *b ^= 0x01;
                    }
                }
            }
        }
        3..=6 => {
            // Frame-level opcode / TypeLane / ScheduleHint / ProofIdx / TokenOp / operand mutations
            if buf.len() > RL_HEADER_SIZE {
                let body_len = buf.len() - RL_HEADER_SIZE;
                let frame_count = body_len / RL_FRAME_SIZE;
                if frame_count > 0 {
                    let fidx = rng.next_usize(frame_count);
                    let base = RL_HEADER_SIZE + fidx * RL_FRAME_SIZE;
                    let byte_in_frame = rng.next_usize(RL_FRAME_SIZE);
                    if let Some(slot) = buf.get_mut(base + byte_in_frame) {
                        *slot = match byte_in_frame {
                            0 => rng.next_u8(), // arbitrary opcode 0..=255
                            1 => rng.next_u8(), // arbitrary TypeLane
                            2 => rng.next_u8(), // arbitrary ScheduleHint
                            3 => rng.next_u8(), // arbitrary proof_idx
                            _ => *slot ^ (1u8 << (rng.next_u8() & 7)),
                        };
                    }
                    if rng.gen_bool() {
                        // Also attack TokenOp version u16::MAX or cyclic operand
                        if let Some(tok_bytes) = buf.get_mut(base + 4..base + 8) {
                            let bad_tok: u32 = match rng.next_usize(4) {
                                0 => 0xFFFF_FFFF,
                                1 => (2u32 << 28) | (0xFFFFu32 << 12), // AffineConsume v=u16::MAX
                                2 => 3u32 << 28,                       // invalid TokenMode=3
                                _ => rng.next_u32(),
                            };
                            tok_bytes.copy_from_slice(&bad_tok.to_le_bytes());
                        }
                    }
                }
            }
            if rng.gen_bool() {
                try_patch_rl_graph_hash(&mut buf);
            }
        }
        _ => {
            mutate_bytes_generic(rng, &mut buf);
            if rng.gen_bool() {
                try_patch_rl_graph_hash(&mut buf);
            }
        }
    }
    buf
}

fn mutate_rul_text(rng: &mut SplitMix64, corpus: &AdversarialCorpus) -> Vec<u8> {
    if rng.next_usize(8) == 0 {
        // Generate deep structured nesting or adversarial syntax directly
        let mut s = String::with_capacity(512);
        s.push_str("cap NONE\n");
        let depth = 8 + rng.next_usize(96);
        match rng.next_usize(4) {
            0 => {
                // Deep nested Blocks / Loops / Ifs
                s.push_str("node $c = ConstI64 i64x1 const_i64=1\n");
                for i in 0..depth {
                    let kw = match rng.next_usize(3) {
                        0 => "Block",
                        1 => "Loop",
                        _ => "If",
                    };
                    let _ = writeln!(s, "node $b{i} = {kw} i64x1 a=$c b=0");
                }
                for i in 0..depth.saturating_sub(rng.next_usize(3)) {
                    let _ = writeln!(s, "node $e{i} = End i64x1 a=0 b=0");
                }
                s.push_str("output $c\n");
            }
            1 => {
                // Extreme numeric literals and embedded NUL
                let _ = writeln!(
                    s,
                    "node $a = ConstI64 i64x1 const_i64={}",
                    if rng.gen_bool() {
                        "99999999999999999999999999"
                    } else {
                        "-9223372036854775808"
                    }
                );
                s.push_str("node $b = ConstF64 f64x1 const=NaN\0trailing\n");
                s.push_str("output $a\n");
            }
            2 => {
                // Malformed ffi_import / export / import / br_table lines
                s.push_str("cap FFI\n");
                s.push_str("ffi_import 999999 lib=a\0b sym=bad params=i32,i32,i32,i32,i32,i32,i32 ret=void\n");
                s.push_str("export func bad..name 65535\n");
                s.push_str("br_table 0 default=999 targets=0,1,2,999999\n");
                s.push_str("output $missing\n");
            }
            _ => {
                // Invalid UTF-8 bytes
                let mut raw = s.into_bytes();
                raw.extend_from_slice(&[0xFF, 0xFE, 0x00, 0xC0, 0xAF, b'\n']);
                return raw;
            }
        }
        return s.into_bytes();
    }

    let seed = corpus
        .rul_seeds
        .get(rng.next_usize(corpus.rul_seeds.len()))
        .cloned()
        .unwrap_or_else(|| {
            "cap NONE\nnode $a = ConstI64 i64x1 const_i64=0\noutput $a\n".to_owned()
        });
    let mut raw = seed.into_bytes();
    mutate_bytes_generic(rng, &mut raw);
    raw
}

fn mutate_section_payload(rng: &mut SplitMix64, seed: &[u8]) -> Vec<u8> {
    let mut payload = seed.to_vec();
    mutate_bytes_generic(rng, &mut payload);
    if payload.len() > 2048 {
        payload.truncate(2048);
    }
    payload
}

fn exercise_program_pipeline(
    prog: &RulProgram,
    partner: &RulProgram,
    report: &mut AdversarialFuzzReport,
) {
    match verify_module(prog) {
        Ok(_) => {
            report.module_verified_ok += 1;
            mix_digest(&mut report.digest, 0x11);
        }
        Err(diag) => {
            let sd = diagnose_verify_error(prog, &diag);
            let json = sd.to_json();
            if !json.is_empty() {
                report.diagnostics_checked += 1;
            }
            mix_digest(&mut report.digest, 0x12 ^ u64::from(diag.node_idx));
        }
    }

    match verify_program(prog) {
        Ok(_) => {
            report.verified_ok += 1;
            mix_digest(&mut report.digest, 0x21);
            // Whenever verify_program succeeds, compile to ALL 4 targets (`X86_64Linux`, `AArch64Linux`, `AArch64Macos`, `X86_64Windows`)!
            if let Ok((elf_x64, _)) =
                compile_to_elf64_bytes_for_target(prog, AotTarget::X86_64Linux)
            {
                report.aot_x86_64_ok += 1;
                mix_digest(&mut report.digest, elf_x64.len() as u64);
            }
            if let Ok((elf_a64, _)) =
                compile_to_elf64_bytes_for_target(prog, AotTarget::AArch64Linux)
            {
                report.aot_aarch64_ok += 1;
                mix_digest(&mut report.digest, elf_a64.len() as u64);
            }
            if let Ok((macho_arm64, _)) =
                compile_to_elf64_bytes_for_target(prog, AotTarget::AArch64Macos)
            {
                mix_digest(&mut report.digest, macho_arm64.len() as u64);
            }
            if let Ok((pe_x64, _)) =
                compile_to_elf64_bytes_for_target(prog, AotTarget::X86_64Windows)
            {
                mix_digest(&mut report.digest, pe_x64.len() as u64);
            }
        }
        Err(diag) => {
            let sd = diagnose_verify_error(prog, &diag);
            let json = sd.to_json();
            if !json.is_empty() {
                report.diagnostics_checked += 1;
            }
            mix_digest(&mut report.digest, 0x22 ^ u64::from(diag.node_idx));
        }
    }

    // Exercise linker (both standalone and paired with a valid partner module)
    let link_opts = LinkOptions::default();
    match link_modules(std::slice::from_ref(prog), &link_opts) {
        Ok(_) => {
            report.linked_ok += 1;
            mix_digest(&mut report.digest, 0x31);
        }
        Err(err) => {
            let sd = diagnose_link_error(&err);
            let json = sd.to_json();
            if !json.is_empty() {
                report.diagnostics_checked += 1;
            }
            mix_digest(&mut report.digest, 0x32);
        }
    }
    if !prog.link_meta.is_empty() {
        let pair = [partner.clone(), prog.clone()];
        match link_modules(&pair, &link_opts) {
            Ok(_) => {
                report.linked_ok += 1;
                mix_digest(&mut report.digest, 0x33);
            }
            Err(err) => {
                let sd = diagnose_link_error(&err);
                let json = sd.to_json();
                if !json.is_empty() {
                    report.diagnostics_checked += 1;
                }
                mix_digest(&mut report.digest, 0x34);
            }
        }
    }
}

/// Runs deterministic adversarial byte/text/metadata crash & DoS fuzzing.
///
/// Exercises `from_rl_bytes`, `assemble_rul`, `verify_module`, `verify_program`, `link_modules`,
/// `diagnose_*` (+ JSON serialization), and cross-target `ELF64` codegen (`X86_64Linux` &
/// `AArch64Linux`) with zero panics and bounded memory/time.
#[must_use]
pub fn run_adversarial_fuzz(config: AdversarialFuzzConfig) -> AdversarialFuzzReport {
    let mut rng = SplitMix64::new(config.seed);
    let corpus = build_adversarial_corpus();
    let mut report = AdversarialFuzzReport {
        iterations: config.iterations,
        seed: config.seed,
        rl_mutations: 0,
        rul_mutations: 0,
        rlmk_mutations: 0,
        rlff_mutations: 0,
        decoded_ok: 0,
        verified_ok: 0,
        module_verified_ok: 0,
        linked_ok: 0,
        aot_x86_64_ok: 0,
        aot_aarch64_ok: 0,
        diagnostics_checked: 0,
        digest: 0xcbf2_9ce4_8422_2325,
    };

    for iter in 0..config.iterations {
        match iter % 4 {
            0 => {
                // 1. Adversarial .rl binary mutation
                report.rl_mutations += 1;
                let bytes = mutate_rl_binary(&mut rng, &corpus);
                if let Err(err) = crate::bytecode::ExportMetadata::from_bytes(&bytes) {
                    let sd = diagnose_format_error(&err);
                    if !sd.to_json().is_empty() {
                        report.diagnostics_checked += 1;
                    }
                }
                match RulProgram::from_rl_bytes(&bytes) {
                    Ok(prog) => {
                        report.decoded_ok += 1;
                        exercise_program_pipeline(&prog, &corpus.partner_module, &mut report);
                    }
                    Err(err) => {
                        let sd = diagnose_format_error(&err);
                        let json = sd.to_json();
                        if !json.is_empty() {
                            report.diagnostics_checked += 1;
                        }
                        mix_digest(&mut report.digest, 0x01);
                    }
                }
            }
            1 => {
                // 2. Adversarial .rul symbolic text mutation
                report.rul_mutations += 1;
                let raw = mutate_rul_text(&mut rng, &corpus);
                match std::str::from_utf8(&raw) {
                    Ok(src) => match assemble_rul(src) {
                        Ok(prog) => {
                            report.decoded_ok += 1;
                            let packed = prog.to_rl_bytes();
                            let _ = diagnose_rl_bytes(&packed);
                            exercise_program_pipeline(&prog, &corpus.partner_module, &mut report);
                        }
                        Err(err) => {
                            let sd = diagnose_rul_error(&err);
                            let json = sd.to_json();
                            if !json.is_empty() {
                                report.diagnostics_checked += 1;
                            }
                            mix_digest(&mut report.digest, 0x02);
                        }
                    },
                    Err(_) => {
                        // Also test lossy string with replacement chars / embedded NULs
                        let lossy = String::from_utf8_lossy(&raw);
                        match diagnose_rul_source(&lossy) {
                            Ok(_) => {
                                report.verified_ok += 1;
                                mix_digest(&mut report.digest, 0x03);
                            }
                            Err(sd) => {
                                let json = sd.to_json();
                                if !json.is_empty() {
                                    report.diagnostics_checked += 1;
                                }
                                mix_digest(&mut report.digest, 0x04);
                            }
                        }
                    }
                }
            }
            2 => {
                // 3. Adversarial Section 5b (RLMK) payload mutation
                report.rlmk_mutations += 1;
                let mut prog = corpus.module_base.clone();
                prog.link_meta = mutate_section_payload(&mut rng, &corpus.rlmk_seed);
                let mut bytes = prog.to_rl_bytes();
                if rng.next_usize(4) == 0 {
                    // Corrupt hash or length on 25% of RLMK cases
                    if let Some(b) = bytes.get_mut(10) {
                        *b ^= 0x5A;
                    }
                }
                match RulProgram::from_rl_bytes(&bytes) {
                    Ok(decoded) => {
                        report.decoded_ok += 1;
                        exercise_program_pipeline(&decoded, &corpus.partner_module, &mut report);
                    }
                    Err(err) => {
                        let sd = diagnose_format_error(&err);
                        let json = sd.to_json();
                        if !json.is_empty() {
                            report.diagnostics_checked += 1;
                        }
                        mix_digest(&mut report.digest, 0x05);
                    }
                }
            }
            _ => {
                // 4. Adversarial Section 5c (RLFF) payload mutation
                report.rlff_mutations += 1;
                let mut prog = corpus.ffi_base.clone();
                prog.ffi_meta = mutate_section_payload(&mut rng, &corpus.rlff_seed);
                if rng.next_usize(3) == 0 {
                    prog.capability_mask = CAP_NONE; // test CAP_FFI fail-closed rejection
                }
                let mut bytes = prog.to_rl_bytes();
                if rng.next_usize(4) == 0 {
                    if let Some(b) = bytes.get_mut(12) {
                        *b ^= 0xA5;
                    }
                }
                match RulProgram::from_rl_bytes(&bytes) {
                    Ok(decoded) => {
                        report.decoded_ok += 1;
                        exercise_program_pipeline(&decoded, &corpus.partner_module, &mut report);
                    }
                    Err(err) => {
                        let sd = diagnose_format_error(&err);
                        let json = sd.to_json();
                        if !json.is_empty() {
                            report.diagnostics_checked += 1;
                        }
                        mix_digest(&mut report.digest, 0x06);
                    }
                }
            }
        }
    }

    report
}

// ============================================================================
// Part 2: Grammar-Guided Valid Program Synthesizer & Differential Runner
// ============================================================================

fn f64_diff_matches(a: f64, b: f64, rel_tol: f64) -> bool {
    if a.is_nan() && b.is_nan() {
        return true;
    }
    if a.is_infinite() && b.is_infinite() {
        return a.is_sign_positive() == b.is_sign_positive();
    }
    if !a.is_finite() || !b.is_finite() {
        return false;
    }
    let scale = a.abs().max(b.abs()).max(1.0);
    (a - b).abs() <= scale * rel_tol
}

fn gen_columnar_data(
    rng: &mut SplitMix64,
    len: usize,
    include_ieee_edges: bool,
    as_indices_for_len: Option<usize>,
) -> Vec<f64> {
    let mut col = Vec::with_capacity(len);
    for i in 0..len {
        if let Some(max_len) = as_indices_for_len {
            let idx = rng.next_usize(max_len.max(1));
            col.push(idx as f64);
            continue;
        }
        if include_ieee_edges && (i % 7 == 0) {
            let edge = match rng.next_usize(8) {
                0 => -0.0_f64,
                1 => 0.0_f64,
                2 => f64::from_bits(1), // smallest positive subnormal (~5e-324)
                3 => -f64::from_bits(1), // smallest negative subnormal
                4 => f64::from_bits(0x0008_0000_0000_0000), // mid subnormal
                5 => -1e-310_f64,       // negative subnormal
                6 => 1.5_f64,
                _ => -2.25_f64,
            };
            col.push(edge);
        } else {
            let v = (rng.gen_range_i64(-200, 200) as f64) * 0.125;
            col.push(v);
        }
    }
    col
}

fn synthesize_columnar_case(
    rng: &mut SplitMix64,
    case_idx: usize,
) -> Result<(RulProgram, Vec<Vec<f64>>, bool), String> {
    const LENGTHS: [u32; 12] = [1, 2, 3, 5, 7, 8, 9, 16, 31, 65, 97, 131];
    let elem_count = LENGTHS
        .get(rng.next_usize(LENGTHS.len()))
        .copied()
        .unwrap_or(16);
    let variant = case_idx % 6;

    let sched = match rng.next_usize(4) {
        0 => ScheduleHint::fused_simd(1),
        1 => ScheduleHint {
            fusion_group: 1,
            policy: ExecPolicy::AutoL1Tile,
        },
        2 => ScheduleHint::UNFUSED,
        _ => ScheduleHint {
            fusion_group: 1,
            policy: ExecPolicy::MultiCore,
        },
    };

    let mut b = SymbolicGraphBuilder::new(CAP_NONE);

    // Variant 0: Gather with GatherIndexInBounds proof + post-reduce math
    if variant == 0 {
        let a0 = b.add_arena(elem_count, TypeLane::F64X8, false);
        let a1 = b.add_arena(elem_count, TypeLane::F64X8, false);
        let p_gather = b.add_proof(ProofEntry {
            rule_kind: ProofRuleKind::GatherIndexInBounds,
            target_arena: 0,
            bound_lo: 0,
            bound_hi: elem_count,
            witness_node: 1,
        });
        b.emit_arena_input("$target", a0, 1, sched)
            .map_err(|e| e.to_string())?;
        b.emit_arena_input("$idx", a1, 1, sched)
            .map_err(|e| e.to_string())?;
        b.emit_gather("$g", "$target", "$idx", p_gather, sched)
            .map_err(|e| e.to_string())?;
        b.emit_const_f64("$k", 0.5, sched)
            .map_err(|e| e.to_string())?;
        b.emit_binary_op("$adj", Opcode::Add, TypeLane::F64X8, "$g", "$k", sched)
            .map_err(|e| e.to_string())?;
        let red_op = match rng.next_usize(3) {
            0 => Opcode::ReduceSum,
            1 => Opcode::ReduceMax,
            _ => Opcode::ReduceMin,
        };
        b.emit_unary_op("$red", red_op, TypeLane::F64_SCALAR, "$adj", sched)
            .map_err(|e| e.to_string())?;
        b.emit_unary_op(
            "$out",
            Opcode::AssertContract,
            TypeLane::F64_SCALAR,
            "$red",
            sched,
        )
        .map_err(|e| e.to_string())?;
        let prog = b.finish("$out").map_err(|e| e.to_string())?;
        let col0 = gen_columnar_data(rng, elem_count as usize, true, None);
        let col1 = gen_columnar_data(rng, elem_count as usize, false, Some(elem_count as usize));
        return Ok((prog, vec![col0, col1], false));
    }

    // Variant 1: ArenaSlice with SliceBounds proof + FMA + Ln/Exp + post-reduce scalar math
    if variant == 1 {
        let a0 = b.add_arena(elem_count, TypeLane::F64X8, false);
        let lo = if elem_count > 1 {
            u32::try_from(rng.next_usize((elem_count as usize) - 1)).unwrap_or(0)
        } else {
            0
        };
        let hi = if lo + 1 < elem_count {
            lo + 1 + u32::try_from(rng.next_usize((elem_count - lo) as usize)).unwrap_or(0)
        } else {
            elem_count
        };
        let hi = hi.min(elem_count).max(lo + 1);
        let p_slice = b.add_proof(ProofEntry {
            rule_kind: ProofRuleKind::SliceBounds,
            target_arena: 0,
            bound_lo: lo,
            bound_hi: hi,
            witness_node: 0,
        });
        b.emit_arena_input("$a", a0, 1, sched)
            .map_err(|e| e.to_string())?;
        b.emit_slice("$sl", "$a", p_slice, sched)
            .map_err(|e| e.to_string())?;
        b.emit_const_f64("$k1", 1.25, sched)
            .map_err(|e| e.to_string())?;
        b.emit_const_f64("$k2", 0.25, sched)
            .map_err(|e| e.to_string())?;
        b.emit_const_f64("$k3", 2.0, sched)
            .map_err(|e| e.to_string())?;
        b.emit_unary_op("$abs", Opcode::Abs, TypeLane::F64X8, "$sl", sched)
            .map_err(|e| e.to_string())?;
        b.emit_binary_op("$pos", Opcode::Add, TypeLane::F64X8, "$abs", "$k1", sched)
            .map_err(|e| e.to_string())?;
        b.emit_unary_op("$lnv", Opcode::Ln, TypeLane::F64X8, "$pos", sched)
            .map_err(|e| e.to_string())?;
        b.emit_binary_op("$cl", Opcode::Min, TypeLane::F64X8, "$lnv", "$k3", sched)
            .map_err(|e| e.to_string())?;
        b.emit_unary_op("$exv", Opcode::Exp, TypeLane::F64X8, "$cl", sched)
            .map_err(|e| e.to_string())?;
        b.emit_fma_op("$fma", TypeLane::F64X8, "$exv", "$k2", "$sl", sched)
            .map_err(|e| e.to_string())?;
        b.emit_unary_op(
            "$red",
            Opcode::ReduceSum,
            TypeLane::F64_SCALAR,
            "$fma",
            sched,
        )
        .map_err(|e| e.to_string())?;
        b.emit_fma_op("$post", TypeLane::F64_SCALAR, "$red", "$k2", "$k1", sched)
            .map_err(|e| e.to_string())?;
        let prog = b.finish("$post").map_err(|e| e.to_string())?;
        let col0 = gen_columnar_data(rng, elem_count as usize, true, None);
        return Ok((prog, vec![col0], true));
    }

    // Variant 2: FilterCompact + MaskAnd/MaskOr + ReduceSum
    if variant == 2 {
        let a0 = b.add_arena(elem_count, TypeLane::F64X8, false);
        let a1 = b.add_arena(elem_count, TypeLane::F64X8, false);
        b.emit_arena_input("$a", a0, 1, sched)
            .map_err(|e| e.to_string())?;
        b.emit_arena_input("$b", a1, 1, sched)
            .map_err(|e| e.to_string())?;
        b.emit_const_f64("$thr", -5.0, sched)
            .map_err(|e| e.to_string())?;
        b.emit_const_f64("$hi", 15.0, sched)
            .map_err(|e| e.to_string())?;
        b.emit_binary_op("$m1", Opcode::CmpGt, TypeLane::MASKX8, "$a", "$thr", sched)
            .map_err(|e| e.to_string())?;
        b.emit_binary_op("$m2", Opcode::CmpLt, TypeLane::MASKX8, "$b", "$hi", sched)
            .map_err(|e| e.to_string())?;
        let comb_op = if rng.gen_bool() {
            Opcode::MaskAnd
        } else {
            Opcode::MaskOr
        };
        b.emit_binary_op("$mask", comb_op, TypeLane::MASKX8, "$m1", "$m2", sched)
            .map_err(|e| e.to_string())?;
        b.emit_binary_op("$sumab", Opcode::Add, TypeLane::F64X8, "$a", "$b", sched)
            .map_err(|e| e.to_string())?;
        b.emit_binary_op(
            "$comp",
            Opcode::FilterCompact,
            TypeLane::F64X8,
            "$mask",
            "$sumab",
            sched,
        )
        .map_err(|e| e.to_string())?;
        b.emit_unary_op(
            "$red",
            Opcode::ReduceSum,
            TypeLane::F64_SCALAR,
            "$comp",
            sched,
        )
        .map_err(|e| e.to_string())?;
        b.emit_unary_op("$absr", Opcode::Abs, TypeLane::F64_SCALAR, "$red", sched)
            .map_err(|e| e.to_string())?;
        let prog = b.finish("$absr").map_err(|e| e.to_string())?;
        let col0 = gen_columnar_data(rng, elem_count as usize, true, None);
        let col1 = gen_columnar_data(rng, elem_count as usize, true, None);
        return Ok((prog, vec![col0, col1], false));
    }

    // Variant 3: IEEE-754 masked NaN / ±Inf / -0.0 / subnormal safety path
    // Guarded via `CmpGt(val, -1e100) && CmpLt(val, 1e100)` so NaN and ±Inf lanes are masked to 0.0!
    if variant == 3 {
        let a0 = b.add_arena(elem_count, TypeLane::F64X8, false);
        let a1 = b.add_arena(elem_count, TypeLane::F64X8, false);
        b.emit_arena_input("$a", a0, 1, sched)
            .map_err(|e| e.to_string())?;
        b.emit_arena_input("$b", a1, 1, sched)
            .map_err(|e| e.to_string())?;
        b.emit_const_f64("$lo", -1.0e100, sched)
            .map_err(|e| e.to_string())?;
        b.emit_const_f64("$hi", 1.0e100, sched)
            .map_err(|e| e.to_string())?;
        b.emit_binary_op("$m_lo", Opcode::CmpGt, TypeLane::MASKX8, "$a", "$lo", sched)
            .map_err(|e| e.to_string())?;
        b.emit_binary_op("$m_hi", Opcode::CmpLt, TypeLane::MASKX8, "$a", "$hi", sched)
            .map_err(|e| e.to_string())?;
        b.emit_binary_op(
            "$m_fin",
            Opcode::MaskAnd,
            TypeLane::MASKX8,
            "$m_lo",
            "$m_hi",
            sched,
        )
        .map_err(|e| e.to_string())?;
        // SelectZero clears NaN / ±Inf lanes to 0.0 when mask is false
        b.emit_binary_op(
            "$clean_a",
            Opcode::SelectZero,
            TypeLane::F64X8,
            "$m_fin",
            "$a",
            sched,
        )
        .map_err(|e| e.to_string())?;
        b.emit_binary_op(
            "$prod",
            Opcode::Mul,
            TypeLane::F64X8,
            "$clean_a",
            "$b",
            sched,
        )
        .map_err(|e| e.to_string())?;
        b.emit_unary_op(
            "$red",
            Opcode::ReduceSum,
            TypeLane::F64_SCALAR,
            "$prod",
            sched,
        )
        .map_err(|e| e.to_string())?;
        b.emit_unary_op(
            "$out",
            Opcode::AssertContract,
            TypeLane::F64_SCALAR,
            "$red",
            sched,
        )
        .map_err(|e| e.to_string())?;
        let prog = b.finish("$out").map_err(|e| e.to_string())?;

        let mut col0 = gen_columnar_data(rng, elem_count as usize, true, None);
        let col1 = gen_columnar_data(rng, elem_count as usize, true, None);
        // Inject NaN, +Inf, -Inf, -0.0, subnormals into col0
        for (i, slot) in col0.iter_mut().enumerate() {
            match i % 9 {
                0 => *slot = f64::NAN,
                1 => *slot = f64::INFINITY,
                2 => *slot = f64::NEG_INFINITY,
                3 => *slot = -0.0_f64,
                4 => *slot = f64::from_bits(1),
                _ => {}
            }
        }
        return Ok((prog, vec![col0, col1], false));
    }

    // Variants 4 & 5: General 1..=3 arena random DAG (Add/Sub/Mul/Div/Min/Max/Abs/Sqrt/Floor/Ceil/Fma/Ln/Exp/Cmp/SelectZero)
    let arena_count = 1 + rng.next_usize(3);
    let mut col_vars = Vec::new();
    let mut cols = Vec::with_capacity(arena_count);
    for a_idx in 0..arena_count {
        let aid = b.add_arena(elem_count, TypeLane::F64X8, false);
        let var = format!("$in{a_idx}");
        b.emit_arena_input(&var, aid, 1, sched)
            .map_err(|e| e.to_string())?;
        col_vars.push(var);
        cols.push(gen_columnar_data(rng, elem_count as usize, true, None));
    }

    b.emit_const_f64("$k_one", 1.0, sched)
        .map_err(|e| e.to_string())?;
    b.emit_const_f64("$k_half", 0.5, sched)
        .map_err(|e| e.to_string())?;
    b.emit_const_f64("$k_two", 2.0, sched)
        .map_err(|e| e.to_string())?;
    b.emit_const_f64("$k_neg", -1.5, sched)
        .map_err(|e| e.to_string())?;

    let steps = 3 + rng.next_usize(6);
    let mut has_transcendental = false;
    for step in 0..steps {
        let lhs = col_vars
            .get(rng.next_usize(col_vars.len()))
            .cloned()
            .unwrap_or_else(|| "$in0".to_owned());
        let rhs = col_vars
            .get(rng.next_usize(col_vars.len()))
            .cloned()
            .unwrap_or_else(|| "$in0".to_owned());
        let third = col_vars
            .get(rng.next_usize(col_vars.len()))
            .cloned()
            .unwrap_or_else(|| "$k_half".to_owned());
        let out = format!("$v{step}");
        match rng.next_usize(13) {
            0 => {
                b.emit_binary_op(&out, Opcode::Add, TypeLane::F64X8, &lhs, &rhs, sched)
                    .map_err(|e| e.to_string())?;
            }
            1 => {
                b.emit_binary_op(&out, Opcode::Sub, TypeLane::F64X8, &lhs, &rhs, sched)
                    .map_err(|e| e.to_string())?;
            }
            2 => {
                b.emit_binary_op(&out, Opcode::Mul, TypeLane::F64X8, &lhs, "$k_half", sched)
                    .map_err(|e| e.to_string())?;
            }
            3 => {
                // Safe non-zero divisor: |rhs| + 1.0
                let abs_d = format!("$absd{step}");
                let den = format!("$den{step}");
                b.emit_unary_op(&abs_d, Opcode::Abs, TypeLane::F64X8, &rhs, sched)
                    .map_err(|e| e.to_string())?;
                b.emit_binary_op(&den, Opcode::Add, TypeLane::F64X8, &abs_d, "$k_one", sched)
                    .map_err(|e| e.to_string())?;
                b.emit_binary_op(&out, Opcode::Div, TypeLane::F64X8, &lhs, &den, sched)
                    .map_err(|e| e.to_string())?;
            }
            4 => {
                b.emit_binary_op(&out, Opcode::Min, TypeLane::F64X8, &lhs, &rhs, sched)
                    .map_err(|e| e.to_string())?;
            }
            5 => {
                b.emit_binary_op(&out, Opcode::Max, TypeLane::F64X8, &lhs, &rhs, sched)
                    .map_err(|e| e.to_string())?;
            }
            6 => {
                b.emit_unary_op(&out, Opcode::Abs, TypeLane::F64X8, &lhs, sched)
                    .map_err(|e| e.to_string())?;
            }
            7 => {
                let abs_s = format!("$abss{step}");
                let pos_s = format!("$poss{step}");
                b.emit_unary_op(&abs_s, Opcode::Abs, TypeLane::F64X8, &lhs, sched)
                    .map_err(|e| e.to_string())?;
                b.emit_binary_op(
                    &pos_s,
                    Opcode::Add,
                    TypeLane::F64X8,
                    &abs_s,
                    "$k_half",
                    sched,
                )
                .map_err(|e| e.to_string())?;
                b.emit_unary_op(&out, Opcode::Sqrt, TypeLane::F64X8, &pos_s, sched)
                    .map_err(|e| e.to_string())?;
            }
            8 => {
                let op = if rng.gen_bool() {
                    Opcode::Floor
                } else {
                    Opcode::Ceil
                };
                b.emit_unary_op(&out, op, TypeLane::F64X8, &lhs, sched)
                    .map_err(|e| e.to_string())?;
            }
            9 => {
                b.emit_fma_op(&out, TypeLane::F64X8, &lhs, "$k_half", &third, sched)
                    .map_err(|e| e.to_string())?;
            }
            10 => {
                has_transcendental = true;
                let abs_l = format!("$absl{step}");
                let pos_l = format!("$posl{step}");
                b.emit_unary_op(&abs_l, Opcode::Abs, TypeLane::F64X8, &lhs, sched)
                    .map_err(|e| e.to_string())?;
                b.emit_binary_op(
                    &pos_l,
                    Opcode::Add,
                    TypeLane::F64X8,
                    &abs_l,
                    "$k_one",
                    sched,
                )
                .map_err(|e| e.to_string())?;
                b.emit_unary_op(&out, Opcode::Ln, TypeLane::F64X8, &pos_l, sched)
                    .map_err(|e| e.to_string())?;
            }
            11 => {
                has_transcendental = true;
                let lo_b = format!("$lob{step}");
                let cl_b = format!("$clb{step}");
                b.emit_binary_op(&lo_b, Opcode::Max, TypeLane::F64X8, &lhs, "$k_neg", sched)
                    .map_err(|e| e.to_string())?;
                b.emit_binary_op(&cl_b, Opcode::Min, TypeLane::F64X8, &lo_b, "$k_two", sched)
                    .map_err(|e| e.to_string())?;
                b.emit_unary_op(&out, Opcode::Exp, TypeLane::F64X8, &cl_b, sched)
                    .map_err(|e| e.to_string())?;
            }
            _ => {
                let m = format!("$m{step}");
                let cmp_op = match rng.next_usize(3) {
                    0 => Opcode::CmpGt,
                    1 => Opcode::CmpLt,
                    _ => Opcode::CmpEq,
                };
                b.emit_binary_op(&m, cmp_op, TypeLane::MASKX8, &lhs, "$k_half", sched)
                    .map_err(|e| e.to_string())?;
                b.emit_binary_op(&out, Opcode::SelectZero, TypeLane::F64X8, &m, &lhs, sched)
                    .map_err(|e| e.to_string())?;
            }
        }
        col_vars.push(out);
    }

    let last = col_vars
        .last()
        .cloned()
        .unwrap_or_else(|| "$in0".to_owned());
    let red_op = match rng.next_usize(3) {
        0 => Opcode::ReduceSum,
        1 => Opcode::ReduceMax,
        _ => Opcode::ReduceMin,
    };
    b.emit_unary_op("$red", red_op, TypeLane::F64_SCALAR, &last, sched)
        .map_err(|e| e.to_string())?;

    // Optional post-reduce scalar math
    let final_var = match rng.next_usize(4) {
        0 => {
            b.emit_binary_op(
                "$post",
                Opcode::Add,
                TypeLane::F64_SCALAR,
                "$red",
                "$k_one",
                sched,
            )
            .map_err(|e| e.to_string())?;
            "$post"
        }
        1 => {
            b.emit_fma_op(
                "$post",
                TypeLane::F64_SCALAR,
                "$red",
                "$k_half",
                "$k_two",
                sched,
            )
            .map_err(|e| e.to_string())?;
            "$post"
        }
        2 => {
            b.emit_unary_op("$absr", Opcode::Abs, TypeLane::F64_SCALAR, "$red", sched)
                .map_err(|e| e.to_string())?;
            b.emit_binary_op(
                "$posr",
                Opcode::Add,
                TypeLane::F64_SCALAR,
                "$absr",
                "$k_one",
                sched,
            )
            .map_err(|e| e.to_string())?;
            b.emit_unary_op("$post", Opcode::Sqrt, TypeLane::F64_SCALAR, "$posr", sched)
                .map_err(|e| e.to_string())?;
            "$post"
        }
        _ => "$red",
    };

    let prog = b.finish(final_var).map_err(|e| e.to_string())?;
    Ok((prog, cols, has_transcendental))
}

fn synthesize_structured_case(
    rng: &mut SplitMix64,
    case_idx: usize,
) -> Result<(RulProgram, bool), String> {
    let family = case_idx % 6;
    let mut src = String::with_capacity(2048);

    match family {
        0 => {
            // Family 0: High register pressure (> 16 simultaneously live I64 & F64 values forcing spills)
            // + LocalGet / LocalSet + checked Div/Rem/Cast
            src.push_str("cap NONE\n");
            let live_i64 = 18 + rng.next_usize(6);
            let live_f64 = 18 + rng.next_usize(6);
            for i in 0..live_i64 {
                let v = rng.gen_range_i64(-5000, 5000);
                let _ = writeln!(src, "node $i{i} = ConstI64 i64x1 const_i64={v}");
            }
            for i in 0..live_f64 {
                let v = (rng.gen_range_i64(-200, 200) as f64) * 0.25;
                let _ = writeln!(src, "node $f{i} = ConstF64 f64x1 const={v:.6}");
            }
            // Store and reload a few values through locals
            let _ = writeln!(src, "node $ls0 = LocalSet i64x1 a=0 b=$i0");
            let _ = writeln!(src, "node $ls1 = LocalSet f64x1 a=1 b=$f0");
            // Fold all live I64 values so every one stays live across the full live range!
            let mut acc_i = "$i0".to_owned();
            for i in 1..live_i64 {
                let next = format!("$ai{i}");
                let op = match rng.next_usize(5) {
                    0 => "Add",
                    1 => "Sub",
                    2 => "BitXor",
                    3 => "BitOr",
                    _ => "BitAnd",
                };
                let _ = writeln!(src, "node {next} = {op} i64x1 a={acc_i} b=$i{i}");
                acc_i = next;
            }
            // Fold all live F64 values
            let mut acc_f = "$f0".to_owned();
            for i in 1..live_f64 {
                let next = format!("$af{i}");
                let op = if (i & 1) == 0 { "Add" } else { "Sub" };
                let _ = writeln!(src, "node {next} = {op} f64x1 a={acc_f} b=$f{i}");
                acc_f = next;
            }
            let _ = writeln!(src, "node $lg0 = LocalGet i64x1 a=0 b=0");
            let _ = writeln!(src, "node $lg1 = LocalGet f64x1 a=1 b=0");
            let _ = writeln!(src, "node $fsum = Add f64x1 a={acc_f} b=$lg1");
            let _ = writeln!(src, "node $f2i = Cast i64x1 a=$fsum b=0");
            let div_k = 1 + rng.gen_range_i64(1, 31);
            let _ = writeln!(src, "node $dk = ConstI64 i64x1 const_i64={div_k}");
            let _ = writeln!(src, "node $q = Div i64x1 a={acc_i} b=$dk");
            let _ = writeln!(src, "node $r = Rem i64x1 a=$lg0 b=$dk");
            let _ = writeln!(src, "node $s1 = Add i64x1 a=$q b=$r");
            let _ = writeln!(src, "node $out = Add i64x1 a=$s1 b=$f2i");
            src.push_str("output $out\n");
            let prog = assemble_rul(&src).map_err(|e| format!("family0 assemble: {e}\n{src}"))?;
            Ok((prog, false))
        }
        1 => {
            // Family 1: Multi-arg Func & Call (3 functions, 4-arg mixed I64/F64/U8/BoolMask call)
            let a0 = rng.gen_range_i64(-1000, 1000);
            let a1 = (rng.gen_range_i64(-100, 100) as f64) * 0.5;
            let a2 = rng.gen_range_i64(0, 200);
            let a3 = rng.gen_range_i64(-50, 50);
            let _ = write!(
                src,
                "\
cap NONE
proof 1 rule=func_sig target=0 lo=2 hi=i64,i64 witness=i64
proof 2 rule=func_sig target=1 lo=4 hi=i64,f64,u8,mask witness=i64
proof 3 rule=func_sig target=2 lo=0 hi=0 witness=i64
node $f0 = Func i64x1 a=0 b=0
node $x0 = LocalGet i64x1 a=0 b=0
node $y0 = LocalGet i64x1 a=1 b=0
node $p0 = Mul i64x1 a=$x0 b=$y0
node $s0 = Add i64x1 a=$p0 b=$x0
node $e0 = End i64x1 a=$s0 b=1
node $f1 = Func i64x1 a=1 b=0
node $p1_i = LocalGet i64x1 a=0 b=0
node $p1_f = LocalGet f64x1 a=1 b=0
node $p1_u = LocalGet u8x1 a=2 b=0
node $p1_m = LocalGet maskx1 a=3 b=0
node $fi = Cast i64x1 a=$p1_f b=0
node $ui = Cast i64x1 a=$p1_u b=0
node $c0 = Call i64x1 a=0 b=$p1_i c=$ui
node $if0 = If i64x1 a=$p1_m b=0
node $t1 = Add i64x1 a=$c0 b=$fi
node $ls_t = LocalSet i64x1 a=4 b=$t1
node $el0 = Else i64x1 a=0 b=0
node $t2 = Sub i64x1 a=$c0 b=$fi
node $ls_e = LocalSet i64x1 a=4 b=$t2
node $ef0 = End i64x1 a=0 b=0
node $res1 = LocalGet i64x1 a=4 b=0
node $e1 = End i64x1 a=$res1 b=1
node $f2 = Func i64x1 a=2 b=0
node $k0 = ConstI64 i64x1 const_i64={a0}
node $k1 = ConstF64 f64x1 const={a1:.6}
node $k2i = ConstI64 i64x1 const_i64={a2}
node $k2u = Cast u8x1 a=$k2i b=0
node $k3 = ConstI64 i64x1 const_i64={a3}
node $kz = ConstI64 i64x1 const_i64=0
node $km = CmpGt maskx1 a=$k3 b=$kz
node $ca = CallArg i64x1 a=$k2u b=$km
node $call1 = Call i64x1 a=1 b=$k0 c=$k1
node $e2 = End i64x1 a=$call1 b=1
output $f2
"
            );
            let prog = assemble_rul(&src).map_err(|e| format!("family1 assemble: {e}\n{src}"))?;
            Ok((prog, false))
        }
        2 => {
            // Family 2: Nested Block / Loop (bounded LoopBound) / If / Else / Br / BrIf / BrTable
            let n_iters = 2 + rng.next_usize(12);
            let sel = rng.gen_range_i64(-1, 5);
            let init_acc = rng.gen_range_i64(-50, 50);
            let step_val = rng.gen_range_i64(1, 17);
            let _ = write!(
                src,
                "\
cap NONE
proof 1 rule=loop_bound target=0 lo=0 hi=32 witness=0
br_table 0 default=3 targets=0,1,2
node $acc0 = ConstI64 i64x1 const_i64={init_acc}
node $idx0 = ConstI64 i64x1 const_i64=0
node $lim = ConstI64 i64x1 const_i64={n_iters}
node $one = ConstI64 i64x1 const_i64=1
node $step = ConstI64 i64x1 const_i64={step_val}
node $sel0 = ConstI64 i64x1 const_i64={sel}
node $s_acc = LocalSet i64x1 a=0 b=$acc0
node $s_idx = LocalSet i64x1 a=1 b=$idx0
node $b_outer = Block i64x1 a=0 b=0
node $lp = Loop i64x1 proof=1 a=0 b=0
node $cur_i = LocalGet i64x1 a=1 b=0
node $done = CmpEq maskx1 a=$cur_i b=$lim
node $brk = BrIf i64x1 a=$done b=1
node $cur_a = LocalGet i64x1 a=0 b=0
node $rem2 = BitAnd i64x1 a=$cur_i b=$one
node $is_odd = CmpEq maskx1 a=$rem2 b=$one
node $if1 = If i64x1 a=$is_odd b=0
node $na1 = Add i64x1 a=$cur_a b=$step
node $sa1 = LocalSet i64x1 a=0 b=$na1
node $el1 = Else i64x1 a=0 b=0
node $na2 = Sub i64x1 a=$cur_a b=$cur_i
node $sa2 = LocalSet i64x1 a=0 b=$na2
node $ef1 = End i64x1 a=0 b=0
node $ni = Add i64x1 a=$cur_i b=$one
node $si = LocalSet i64x1 a=1 b=$ni
node $cont = Br i64x1 a=0 b=0
node $e_lp = End i64x1 a=0 b=0
node $e_bo = End i64x1 a=0 b=0
node $sw_b3 = Block i64x1 a=0 b=0
node $sw_b2 = Block i64x1 a=0 b=0
node $sw_b1 = Block i64x1 a=0 b=0
node $sw_b0 = Block i64x1 a=0 b=0
node $bt = BrTable i64x1 a=$sel0 b=0
node $eb0 = End i64x1 a=0 b=0
node $a_c0 = LocalGet i64x1 a=0 b=0
node $k10 = ConstI64 i64x1 const_i64=10
node $r_c0 = Add i64x1 a=$a_c0 b=$k10
node $sr0 = LocalSet i64x1 a=0 b=$r_c0
node $br_out0 = Br i64x1 a=2 b=0
node $eb1 = End i64x1 a=0 b=0
node $a_c1 = LocalGet i64x1 a=0 b=0
node $k20 = ConstI64 i64x1 const_i64=20
node $r_c1 = Sub i64x1 a=$a_c1 b=$k20
node $sr1 = LocalSet i64x1 a=0 b=$r_c1
node $br_out1 = Br i64x1 a=1 b=0
node $eb2 = End i64x1 a=0 b=0
node $a_c2 = LocalGet i64x1 a=0 b=0
node $k3 = ConstI64 i64x1 const_i64=3
node $r_c2 = Mul i64x1 a=$a_c2 b=$k3
node $sr2 = LocalSet i64x1 a=0 b=$r_c2
node $eb3 = End i64x1 a=0 b=0
node $out = LocalGet i64x1 a=0 b=0
output $out
"
            );
            let prog = assemble_rul(&src).map_err(|e| format!("family2 assemble: {e}\n{src}"))?;
            Ok((prog, false))
        }
        3 => {
            // Family 3: RegionNew / RegionGrow / RegionStore / RegionLoad / RegionLease /
            // RegionEndLease / RegionMove / RegionDrop + typestate preservation across If/Else
            let init_len = 2 + rng.next_usize(6);
            let grow_by = 1 + rng.next_usize(6);
            let v0 = rng.gen_range_i64(-10_000, 10_000);
            let v1 = rng.gen_range_i64(-10_000, 10_000);
            let branch_flag = i64::from(rng.gen_bool());
            let _ = write!(
                src,
                "\
cap NONE
proof 1 rule=region_decl target=0 lo=0 hi=32 witness=i64:plain
proof 2 rule=region_decl target=1 lo=0 hi=32 witness=i64:plain
node $z = ConstI64 i64x1 const_i64=0
node $one = ConstI64 i64x1 const_i64=1
node $n0 = ConstI64 i64x1 const_i64={init_len}
node $ng = ConstI64 i64x1 const_i64={grow_by}
node $v0 = ConstI64 i64x1 const_i64={v0}
node $v1 = ConstI64 i64x1 const_i64={v1}
node $bf = ConstI64 i64x1 const_i64={branch_flag}
node $cond = CmpGt maskx1 a=$bf b=$z
node $dr1 = RegionDrop i64x1 a=1 b=0
node $rn0 = RegionNew i64x1 a=0 b=$n0
node $st0 = RegionStore i64x1 a=0 b=$z c=$v0
node $new_len = RegionGrow i64x1 a=0 b=$ng
node $last_idx = Sub i64x1 a=$new_len b=$one
node $st1 = RegionStore i64x1 a=0 b=$last_idx c=$v1
node $if0 = If i64x1 a=$cond b=0
node $ls_t = RegionLease i64x1 a=0 b=0
node $rd_t = RegionLoad i64x1 a=0 b=$z
node $el_t = RegionEndLease i64x1 a=0 b=0
node $set_t = LocalSet i64x1 a=0 b=$rd_t
node $el0 = Else i64x1 a=0 b=0
node $rd_e = RegionLoad i64x1 a=0 b=$last_idx
node $set_e = LocalSet i64x1 a=0 b=$rd_e
node $ef0 = End i64x1 a=0 b=0
node $mv = RegionMove i64x1 a=0 b=1
node $len1 = RegionLen i64x1 a=1 b=0
node $ld1 = RegionLoad i64x1 a=1 b=$last_idx
node $ld0 = RegionLoad i64x1 a=1 b=$z
node $dr_final = RegionDrop i64x1 a=1 b=0
node $branch_v = LocalGet i64x1 a=0 b=0
node $s1 = Add i64x1 a=$ld0 b=$ld1
node $s2 = Add i64x1 a=$s1 b=$len1
node $out = Add i64x1 a=$s2 b=$branch_v
output $out
"
            );
            let prog = assemble_rul(&src).map_err(|e| format!("family3 assemble: {e}\n{src}"))?;
            Ok((prog, false))
        }
        4 => {
            // Family 4: Scalar ChanTrySend / ChanTryRecv / ChanRecvVal / ChanClose + TaskSelf
            let cap = 2 + rng.next_usize(5);
            let m0 = rng.gen_range_i64(-50_000, 50_000);
            let m1 = rng.gen_range_i64(-50_000, 50_000);
            let m2 = rng.gen_range_i64(-50_000, 50_000);
            let _ = write!(
                src,
                "\
cap TASK
chan 0 cap={cap} kind=i64
node $self_id = TaskSelf i64x1 a=0 b=0
node $m0 = ConstI64 i64x1 const_i64={m0}
node $m1 = ConstI64 i64x1 const_i64={m1}
node $m2 = ConstI64 i64x1 const_i64={m2}
node $empty_r = ChanTryRecv i64x1 a=0 b=0
node $s0 = ChanTrySend i64x1 a=0 b=$m0
node $s1 = ChanTrySend i64x1 a=0 b=$m1
node $s2 = ChanTrySend i64x1 a=0 b=$m2
node $r0 = ChanTryRecv i64x1 a=0 b=0
node $v0 = ChanRecvVal i64x1 a=0 b=0
node $r1 = ChanTryRecv i64x1 a=0 b=0
node $v1 = ChanRecvVal i64x1 a=0 b=0
node $cl = ChanClose i64x1 a=0 b=0
node $s_closed = ChanTrySend i64x1 a=0 b=$m0
node $t0 = Add i64x1 a=$v0 b=$v1
node $t1 = Add i64x1 a=$t0 b=$empty_r
node $t2 = Add i64x1 a=$t1 b=$s2
node $t3 = Add i64x1 a=$t2 b=$s_closed
node $t4 = Add i64x1 a=$t3 b=$r0
node $t5 = Add i64x1 a=$t4 b=$r1
node $t6 = Add i64x1 a=$t5 b=$s0
node $t7 = Add i64x1 a=$t6 b=$s1
node $t8 = Add i64x1 a=$t7 b=$cl
node $out = Add i64x1 a=$t8 b=$self_id
output $out
"
            );
            let prog = assemble_rul(&src).map_err(|e| format!("family4 assemble: {e}\n{src}"))?;
            Ok((prog, false))
        }
        _ => {
            // Family 5: F64 scalar math + IEEE-754 -0.0 / subnormal / Cast / Div / Rem / Shift edge mix
            let f_edge = match rng.next_usize(6) {
                0 => -0.0_f64,
                1 => 0.0_f64,
                2 => 1.5_f64,
                3 => -12.75_f64,
                4 => 42.125_f64,
                _ => (rng.gen_range_i64(-100, 100) as f64) * 0.25,
            };
            let f_b = (rng.gen_range_i64(1, 50) as f64) * 0.5;
            let shift_amt = rng.gen_range_i64(0, 127);
            let iv = rng.gen_range_i64(-100_000, 100_000);
            let div_b = if rng.gen_bool() {
                rng.gen_range_i64(1, 37)
            } else {
                -rng.gen_range_i64(1, 37)
            };
            let _ = write!(
                src,
                "\
cap NONE
node $fa = ConstF64 f64x1 const={f_edge:.17e}
node $fb = ConstF64 f64x1 const={f_b:.17e}
node $fsum = Add f64x1 a=$fa b=$fb
node $fprod = Mul f64x1 a=$fsum b=$fb
node $fdiv = Div f64x1 a=$fprod b=$fb
node $fabs = Abs f64x1 a=$fdiv b=0
node $f2i = Cast i64x1 a=$fabs b=0
node $iv = ConstI64 i64x1 const_i64={iv}
node $db = ConstI64 i64x1 const_i64={div_b}
node $sh = ConstI64 i64x1 const_i64={shift_amt}
node $q = Div i64x1 a=$iv b=$db
node $rm = Rem i64x1 a=$iv b=$db
node $sl = Shl i64x1 a=$q b=$sh
node $sru = ShrU i64x1 a=$iv b=$sh
node $srs = ShrS i64x1 a=$iv b=$sh
node $x1 = BitXor i64x1 a=$sl b=$sru
node $x2 = BitXor i64x1 a=$x1 b=$srs
node $x3 = Add i64x1 a=$x2 b=$rm
node $x4 = Add i64x1 a=$x3 b=$f2i
node $out = Cast f64x1 a=$x4 b=0
output $out
"
            );
            let prog = assemble_rul(&src).map_err(|e| format!("family5 assemble: {e}\n{src}"))?;
            Ok((prog, true))
        }
    }
}

/// Runs grammar-guided valid program synthesis and multi-tier differential execution.
///
/// - Columnar SIMD cases verify `Tier 0 == Tier 1 == Tier 2 == host ELF64 AOT` plus cross-target
///   `X86_64Linux` and `AArch64Linux` `ELF64` emission.
/// - Structured/Region/Function/Branch/Loop/Channel cases verify `Tier 0 == host ELF64 AOT` plus
///   cross-target `X86_64Linux` and `AArch64Linux` `ELF64` emission.
///
/// # Errors
/// Returns a detailed diagnostic `String` on any verifier false-positive, codegen failure,
/// `llvm-objdump` error, or differential execution mismatch.
pub fn run_differential_fuzz(
    config: DifferentialFuzzConfig,
) -> Result<DifferentialFuzzReport, String> {
    let mut rng = SplitMix64::new(config.seed);
    let mut report = DifferentialFuzzReport {
        seed: config.seed,
        columnar_passed: 0,
        structured_passed: 0,
        aarch64_disassembled: 0,
        digest: 0xcbf2_9ce4_8422_2325,
    };

    let host_target = AotTarget::host();

    // (a) Columnar SIMD Differential Cases
    for case_idx in 0..config.columnar_cases {
        let (prog, cols, has_trans) = synthesize_columnar_case(&mut rng, case_idx)?;

        // Must pass O(N) verification with zero false-positives
        verify_program(&prog)
            .map_err(|d| format!("columnar case {case_idx} failed verify_program: {d}"))?;

        // Binary + .rul lossless roundtrip check
        let rl_bytes = prog.to_rl_bytes();
        let decoded = RulProgram::from_rl_bytes(&rl_bytes)
            .map_err(|e| format!("columnar case {case_idx} .rl roundtrip decode failed: {e}"))?;
        if decoded != prog {
            return Err(format!("columnar case {case_idx} .rl roundtrip mismatch"));
        }
        if case_idx % 8 == 0 {
            let rul = program_to_rul(&prog);
            let re = assemble_rul(&rul)
                .map_err(|e| format!("columnar case {case_idx} .rul roundtrip failed: {e}"))?;
            if re != prog {
                return Err(format!("columnar case {case_idx} .rul roundtrip mismatch"));
            }
        }

        // Cross-target compilation on ALL 4 targets (X86_64Linux, AArch64Linux, AArch64Macos, X86_64Windows)
        let (elf_x64, _) = compile_to_elf64_bytes_for_target(&prog, AotTarget::X86_64Linux)
            .map_err(|e| format!("columnar case {case_idx} x86_64 AOT compile failed: {e}"))?;
        validate_elf64_image(
            &elf_x64,
            AotTarget::X86_64Linux,
            &format!("col_{case_idx}_x64"),
        )?;

        let (elf_a64, _) = compile_to_elf64_bytes_for_target(&prog, AotTarget::AArch64Linux)
            .map_err(|e| format!("columnar case {case_idx} aarch64 AOT compile failed: {e}"))?;
        validate_elf64_image(
            &elf_a64,
            AotTarget::AArch64Linux,
            &format!("col_{case_idx}_a64"),
        )?;

        let (macho_arm64, _) = compile_to_elf64_bytes_for_target(&prog, AotTarget::AArch64Macos)
            .map_err(|e| {
                format!("columnar case {case_idx} aarch64-macos AOT compile failed: {e}")
            })?;
        crate::aot_macos::validate_macho64_image(
            &macho_arm64,
            false,
            &format!("col_{case_idx}_macos"),
        )?;

        let (pe_x64, _) = compile_to_elf64_bytes_for_target(&prog, AotTarget::X86_64Windows)
            .map_err(|e| {
                format!("columnar case {case_idx} x86_64-windows AOT compile failed: {e}")
            })?;
        crate::aot_windows::validate_pe64_image(&pe_x64, false, &format!("col_{case_idx}_win64"))?;

        if config.check_aarch64_objdump
            && (case_idx % 25 == 0)
            && require_llvm_objdump("differential_fuzz_columnar")?
        {
            disassemble_aarch64_elf(&elf_a64, &format!("col_{case_idx}_a64"))?;
            report.aarch64_disassembled += 1;
        }

        // Execute Tier 0, Tier 1, Tier 2, and host ELF64 AOT
        let refs: Vec<&[f64]> = cols.iter().map(Vec::as_slice).collect();
        let rep0 = execute_tier0_interpreter(&prog, &refs)
            .map_err(|e| format!("columnar case {case_idx} Tier 0 failed: {e}"))?;
        let rep1 = execute_tier1_stencil(&prog, &refs)
            .map_err(|e| format!("columnar case {case_idx} Tier 1 failed: {e}"))?;
        let rep2 = execute_tier2_fused(&prog, &refs)
            .map_err(|e| format!("columnar case {case_idx} Tier 2 failed: {e}"))?;

        let (RuntimeValue::Scalar(v0), RuntimeValue::Scalar(v1), RuntimeValue::Scalar(v2)) =
            (rep0.output, rep1.output, rep2.output)
        else {
            return Err(format!("columnar case {case_idx}: expected scalar output"));
        };

        let exe_ext = if host_target.is_pe() { ".exe" } else { "" };
        let exe_path = next_tmp_path("col", exe_ext);
        let data_path = next_tmp_path("col", ".bin");
        compile_rl_to_executable_for_target(&prog, &exe_path, host_target)
            .map_err(|e| format!("columnar case {case_idx} host AOT write failed: {e}"))?;
        if let Err(e) = write_arena_data_file(&data_path, &refs) {
            let _ = fs::remove_file(&exe_path);
            let _ = fs::remove_file(&data_path);
            return Err(format!(
                "columnar case {case_idx} write arena data failed: {e}"
            ));
        }
        let aot_res = run_compiled_executable(&exe_path, &data_path);
        let _ = fs::remove_file(&exe_path);
        let _ = fs::remove_file(&data_path);
        let vaot =
            aot_res.map_err(|e| format!("columnar case {case_idx} host AOT exec failed: {e}"))?;

        let tol = if has_trans { 1e-9 } else { 1e-10 };
        if !f64_diff_matches(v0, v1, tol)
            || !f64_diff_matches(v0, v2, tol)
            || !f64_diff_matches(v0, vaot, tol)
        {
            return Err(format!(
                "columnar case {case_idx} differential mismatch: Tier0={v0:?}, Tier1={v1:?}, Tier2={v2:?}, AOT={vaot:?}"
            ));
        }
        mix_digest(&mut report.digest, v0.to_bits());
        report.columnar_passed += 1;
    }

    // (b) Structured / Region / Function / Branch / Loop / Channel Differential Cases
    for case_idx in 0..config.structured_cases {
        let (prog, is_f64_out) = synthesize_structured_case(&mut rng, case_idx)?;

        verify_program(&prog)
            .map_err(|d| format!("structured case {case_idx} failed verify_program: {d}"))?;

        let rl_bytes = prog.to_rl_bytes();
        let decoded = RulProgram::from_rl_bytes(&rl_bytes)
            .map_err(|e| format!("structured case {case_idx} .rl roundtrip decode failed: {e}"))?;
        if decoded != prog {
            return Err(format!("structured case {case_idx} .rl roundtrip mismatch"));
        }

        // Cross-target compilation on ALL 4 targets (X86_64Linux, AArch64Linux, AArch64Macos, X86_64Windows)
        let (elf_x64, _) = compile_to_elf64_bytes_for_target(&prog, AotTarget::X86_64Linux)
            .map_err(|e| format!("structured case {case_idx} x86_64 AOT compile failed: {e}"))?;
        validate_elf64_image(
            &elf_x64,
            AotTarget::X86_64Linux,
            &format!("struct_{case_idx}_x64"),
        )?;

        let (elf_a64, _) = compile_to_elf64_bytes_for_target(&prog, AotTarget::AArch64Linux)
            .map_err(|e| format!("structured case {case_idx} aarch64 AOT compile failed: {e}"))?;
        validate_elf64_image(
            &elf_a64,
            AotTarget::AArch64Linux,
            &format!("struct_{case_idx}_a64"),
        )?;

        let (macho_arm64, _) = compile_to_elf64_bytes_for_target(&prog, AotTarget::AArch64Macos)
            .map_err(|e| {
                format!("structured case {case_idx} aarch64-macos AOT compile failed: {e}")
            })?;
        crate::aot_macos::validate_macho64_image(
            &macho_arm64,
            false,
            &format!("struct_{case_idx}_macos"),
        )?;

        let (pe_x64, _) = compile_to_elf64_bytes_for_target(&prog, AotTarget::X86_64Windows)
            .map_err(|e| {
                format!("structured case {case_idx} x86_64-windows AOT compile failed: {e}")
            })?;
        crate::aot_windows::validate_pe64_image(
            &pe_x64,
            false,
            &format!("struct_{case_idx}_win64"),
        )?;

        if config.check_aarch64_objdump
            && (case_idx % 25 == 0)
            && require_llvm_objdump("differential_fuzz_structured")?
        {
            disassemble_aarch64_elf(&elf_a64, &format!("struct_{case_idx}_a64"))?;
            report.aarch64_disassembled += 1;
        }

        // Execute Tier 0 and host ELF64 AOT
        let rep0 = execute_tier0_interpreter(&prog, &[])
            .map_err(|e| format!("structured case {case_idx} Tier 0 failed: {e}"))?;
        let Some(ts) = rep0.output.as_typed_scalar() else {
            return Err(format!(
                "structured case {case_idx}: expected typed scalar output, got {:?}",
                rep0.output
            ));
        };
        let t0_bits = ts.bits;

        let exe_ext = if host_target.is_pe() { ".exe" } else { "" };
        let exe_path = next_tmp_path("struct", exe_ext);
        compile_rl_to_executable_for_target(&prog, &exe_path, host_target)
            .map_err(|e| format!("structured case {case_idx} host AOT write failed: {e}"))?;
        let aot_res = run_compiled_structured_executable(&exe_path, &[]);
        let _ = fs::remove_file(&exe_path);
        let aot_stdout =
            aot_res.map_err(|e| format!("structured case {case_idx} host AOT exec failed: {e}"))?;
        let aot_arr: [u8; 8] = aot_stdout.as_slice().try_into().map_err(|_e| {
            format!(
                "structured case {case_idx}: expected 8-byte stdout, got {} bytes",
                aot_stdout.len()
            )
        })?;
        let aot_bits = u64::from_le_bytes(aot_arr);

        if is_f64_out {
            let f0 = f64::from_bits(t0_bits);
            let fa = f64::from_bits(aot_bits);
            if !f64_diff_matches(f0, fa, 1e-12) {
                return Err(format!(
                    "structured case {case_idx} f64 mismatch: Tier0={f0:?} ({t0_bits:#018x}) != AOT={fa:?} ({aot_bits:#018x})"
                ));
            }
        } else if t0_bits != aot_bits {
            return Err(format!(
                "structured case {case_idx} scalar mismatch: Tier0={t0_bits:#018x} != AOT={aot_bits:#018x}"
            ));
        }

        mix_digest(&mut report.digest, t0_bits);
        report.structured_passed += 1;
    }

    Ok(report)
}

/// Runs the combined adversarial + differential fuzzing campaign (used by `rul-bench --fuzz`).
///
/// # Errors
/// Returns an error if any differential case fails verification, AOT compilation, or Tier 0 vs AOT equality.
pub fn run_fuzz_campaign(config: FuzzCampaignConfig) -> Result<FuzzCampaignReport, String> {
    let adversarial = run_adversarial_fuzz(AdversarialFuzzConfig {
        iterations: config.iterations,
        seed: config.seed,
    });
    let differential = run_differential_fuzz(DifferentialFuzzConfig {
        columnar_cases: config.columnar_cases,
        structured_cases: config.structured_cases,
        seed: config.seed ^ 0xA5A5_5A5A_1234_5678,
        check_aarch64_objdump: true,
    })?;
    Ok(FuzzCampaignReport {
        adversarial,
        differential,
    })
}

#[cfg(test)]
mod objdump_policy_tests {
    use super::llvm_objdump_policy;

    #[test]
    fn missing_llvm_objdump_fails_on_linux_ci_and_skips_elsewhere() {
        assert_eq!(llvm_objdump_policy(true, true, true, "ctx"), Ok(true));
        assert_eq!(llvm_objdump_policy(true, false, true, "ctx"), Ok(true));
        assert_eq!(llvm_objdump_policy(true, true, false, "ctx"), Ok(true));
        assert_eq!(llvm_objdump_policy(true, false, false, "ctx"), Ok(true));
        assert_eq!(llvm_objdump_policy(false, true, false, "ctx"), Ok(false));
        assert_eq!(llvm_objdump_policy(false, false, true, "ctx"), Ok(false));
        assert_eq!(llvm_objdump_policy(false, false, false, "ctx"), Ok(false));
        let err = llvm_objdump_policy(false, true, true, "ctx");
        assert!(
            err.is_err(),
            "missing llvm-objdump on Linux CI must fail loudly"
        );
    }
}
