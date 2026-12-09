//! Zero-Runtime Standalone Native AOT Compiler (`rul compile`).
//!
//! Compiles a verified `.rl` binary instruction graph directly into a standalone,
//! statically-linked Linux `x86_64` `ELF64` executable in microseconds (`< 1 ms`)
//! using Copy-and-Patch machine code stencils — requiring **zero LLVM passes**,
//! **zero `libc`**, and **zero Rul runtime** at execution time.

use std::cell::{Cell, RefCell};
#[cfg(unix)]
use std::ffi::OsStr;
use std::fmt::{self, Write as _};
use std::fs::{self, File};
use std::io::{ErrorKind, Write};
#[cfg(unix)]
use std::os::unix::ffi::OsStrExt;
#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::Instant;

use crate::bytecode::{
    chan_block_bytes, columnar_func_frame_units, func_frame_units, resolve_func_proof_table_index,
    ChanKind, ElemType, ExportMetadata, ExportParamKind, ExportRetKind, ExportSymbol, FfiBufMode,
    FfiImport, FfiMetadata, FfiParamKind, FfiRetKind, FuncSigInfo, Opcode, ProofEntry,
    ProofRuleKind, RegionRole, RulProgram, ALLOWED_EPOLL_CREATE_FLAGS, ALLOWED_EPOLL_EVENTS,
    ALLOWED_EVENTFD_FLAGS, ALLOWED_OPEN_FLAGS, ALLOWED_SOCK_FLAGS, ALLOWED_STAT_FLAGS,
    CALL_ARG_SENTINEL, CAP_FS_READ, CAP_FS_WRITE, CAP_NET, CAP_STDIO, COLUMNAR_MATH_TOTAL_SLOTS,
    FFI_IMPORT_WORKER_SAFE, MAX_CALL_DEPTH, MAX_CHAN_SLOTS, MAX_C_EXPORT_ARITY, MAX_FFI_ARITY,
    MAX_LIVE_TASKS, MAX_REGION_SLOTS, MAX_STACK_UNITS, RUL_ABI_ERR_BAD_PTR, RUL_ABI_ERR_BOUNDS,
    RUL_ABI_ERR_NULL_DESC, RUL_ABI_ERR_OVERLAP, RUL_ABI_OK, SYS_EFD_CLOEXEC, SYS_EPOLL_CLOEXEC,
    SYS_EPOLL_MAX_EVENTS, SYS_O_APPEND, SYS_O_CLOEXEC, SYS_O_CREAT, SYS_O_TRUNC, SYS_SOCK_CLOEXEC,
};
use crate::verifier::{
    verify_program, verify_shared_library, ValueShape, VerifiedSummary, VerifyDiagnostic,
};

/// Base virtual address for standalone Linux `ELF64` executables.
pub(crate) const ELF_BASE_VADDR: u64 = 0x0040_0000;
/// Size of the 64-bit ELF file header (`Elf64_Ehdr`).
pub(crate) const ELF_EHDR_SIZE: usize = 64;
/// Size of a single 64-bit ELF program header (`Elf64_Phdr`).
pub(crate) const ELF_PHDR_SIZE: usize = 56;
/// Offset where machine code entry `_start` begins for a 1-PHDR static binary (`64 + 56 = 120`).
pub(crate) const ELF_CODE_OFFSET: usize = ELF_EHDR_SIZE + ELF_PHDR_SIZE;

/// Target architecture/OS ABI for standalone native AOT compilation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AotTarget {
    /// Linux `x86_64` (`EM_X86_64 = 62`) `ELF64` with AVX2 `YMM` + SSE2 `XMM` codegen.
    X86_64Linux,
    /// Linux `AArch64` (`EM_AARCH64 = 183`) `ELF64` with 128-bit `NEON` `v*.2d` + scalar `d` codegen.
    AArch64Linux,
    /// Apple Silicon macOS `AArch64` (`CPU_TYPE_ARM64 = 0x0100_000C`) `Mach-O 64` (`MH_EXECUTE` /
    /// `MH_DYLIB`) with 128-bit `NEON` codegen, `libSystem.B.dylib`, `kqueue`/`kevent64`, and
    /// embedded ad-hoc SHA-256 `LC_CODE_SIGNATURE`.
    AArch64Macos,
    /// Windows x64 (`IMAGE_FILE_MACHINE_AMD64 = 0x8664`) `PE32+` (`.exe` / `.dll`) with
    /// Microsoft Win64 ABI boundaries, AVX2/SSE2 codegen, `VirtualAlloc` + `PAGE_NOACCESS`,
    /// `CreateThread`, `WaitOnAddress` MPMC channels, and Winsock2 / `WSAPoll` readiness runtime.
    X86_64Windows,
}

impl AotTarget {
    /// Returns the native AOT target matching the host compilation OS and CPU architecture.
    #[must_use]
    pub const fn host() -> Self {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            Self::AArch64Macos
        }
        #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
        {
            Self::X86_64Windows
        }
        #[cfg(all(not(target_os = "macos"), target_arch = "aarch64"))]
        {
            Self::AArch64Linux
        }
        #[cfg(all(not(target_os = "windows"), not(target_arch = "aarch64")))]
        {
            Self::X86_64Linux
        }
    }

    /// Parses a CLI/MCP target name (`x86_64`/`amd64`/`x86_64-linux`, `aarch64`/`arm64`/`aarch64-linux`,
    /// `aarch64-macos`/`arm64-macos`/`aarch64-apple-darwin`/`macos-arm64`, or
    /// `x86_64-windows`/`win64`/`windows-x86_64`/`x86_64-pc-windows-msvc`/`x86_64-pc-windows-gnu`,
    /// case-insensitive).
    ///
    /// # Errors
    /// Returns a human-readable diagnostic when `raw` does not name a supported target.
    pub fn parse(raw: &str) -> Result<Self, String> {
        if raw.eq_ignore_ascii_case("x86_64")
            || raw.eq_ignore_ascii_case("amd64")
            || raw.eq_ignore_ascii_case("x86_64-linux")
        {
            Ok(Self::X86_64Linux)
        } else if raw.eq_ignore_ascii_case("aarch64")
            || raw.eq_ignore_ascii_case("arm64")
            || raw.eq_ignore_ascii_case("aarch64-linux")
        {
            Ok(Self::AArch64Linux)
        } else if raw.eq_ignore_ascii_case("aarch64-macos")
            || raw.eq_ignore_ascii_case("arm64-macos")
            || raw.eq_ignore_ascii_case("aarch64-apple-darwin")
            || raw.eq_ignore_ascii_case("macos-arm64")
        {
            Ok(Self::AArch64Macos)
        } else if raw.eq_ignore_ascii_case("x86_64-windows")
            || raw.eq_ignore_ascii_case("win64")
            || raw.eq_ignore_ascii_case("windows-x86_64")
            || raw.eq_ignore_ascii_case("x86_64-pc-windows-msvc")
            || raw.eq_ignore_ascii_case("x86_64-pc-windows-gnu")
        {
            Ok(Self::X86_64Windows)
        } else {
            Err(format!(
                "unknown target `{raw}` (expected `x86_64`/`amd64`, `aarch64`/`arm64`, `aarch64-macos`, or `x86_64-windows`/`win64`)"
            ))
        }
    }

    /// Returns the canonical lowercase target identifier (`"x86_64"`, `"aarch64"`, `"aarch64-macos"`, or `"x86_64-windows"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::X86_64Linux => "x86_64",
            Self::AArch64Linux => "aarch64",
            Self::AArch64Macos => "aarch64-macos",
            Self::X86_64Windows => "x86_64-windows",
        }
    }

    /// Returns the default standalone executable extension for this target (`"exe"` on Windows, `""` on Unix).
    #[must_use]
    pub const fn executable_extension(self) -> &'static str {
        match self {
            Self::X86_64Windows => "exe",
            Self::X86_64Linux | Self::AArch64Linux | Self::AArch64Macos => "",
        }
    }

    /// Returns the default shared-library filename prefix (`""` on Windows, `"lib"` on Unix).
    #[must_use]
    pub const fn shared_lib_prefix(self) -> &'static str {
        match self {
            Self::X86_64Windows => "",
            Self::X86_64Linux | Self::AArch64Linux | Self::AArch64Macos => "lib",
        }
    }

    /// Returns the default shared-library file extension for this target (`"dll"` on Windows, `"dylib"` on macOS, `"so"` on Linux).
    #[must_use]
    pub const fn shared_lib_extension(self) -> &'static str {
        match self {
            Self::X86_64Windows => "dll",
            Self::AArch64Macos => "dylib",
            Self::X86_64Linux | Self::AArch64Linux => "so",
        }
    }

    /// Returns `true` when this target emits Apple `Mach-O 64` images instead of Linux `ELF64`.
    #[must_use]
    pub const fn is_macho(self) -> bool {
        matches!(self, Self::AArch64Macos)
    }

    /// Returns `true` when this target emits Windows `PE32+` (`.exe` / `.dll`) images.
    #[must_use]
    pub const fn is_pe(self) -> bool {
        matches!(self, Self::X86_64Windows)
    }

    /// Returns the ELF64 `e_machine` constant (`EM_X86_64 = 62`, `EM_AARCH64 = 183`).
    #[must_use]
    pub const fn elf_machine(self) -> u16 {
        match self {
            Self::X86_64Linux | Self::X86_64Windows => 0x3E,
            Self::AArch64Linux | Self::AArch64Macos => 0xB7,
        }
    }
}

impl fmt::Display for AotTarget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Exit status code emitted by the standalone ELF binary when `AssertContract` fails (`NaN`/`Inf`) or a bounded loop exceeds `LoopBound`.
pub const AOT_EXIT_CONTRACT_FAILED: i32 = 70;
/// Exit status code emitted by the standalone ELF binary when `Gather` or `RegionLoad`/`RegionStore` index is out of bounds.
pub const AOT_EXIT_GATHER_OOB: i32 = 71;
/// Exit status code emitted by the standalone ELF binary on checked integer division/remainder by zero or `i64::MIN / -1`.
pub const AOT_EXIT_INT_DIV_ERR: i32 = 72;
/// Exit status code emitted by the standalone ELF binary on `NaN` or out-of-range float-to-integer `Cast`.
pub const AOT_EXIT_CAST_ERR: i32 = 73;
/// Exit status code emitted by the standalone ELF binary on region allocation/capacity/length failure.
pub const AOT_EXIT_REGION_OOM: i32 = 74;
/// Exit status code emitted by the standalone ELF binary when call depth (`MAX_CALL_DEPTH`) or stack budget (`MAX_STACK_UNITS`) is exceeded.
pub const AOT_EXIT_STACK_OVERFLOW: i32 = 75;
/// Exit status code emitted by the standalone ELF binary when `CallIndirect` index is out of range (`< 0` or `>= entry_count`).
pub const AOT_EXIT_INDIRECT_CALL_OOB: i32 = 76;

/// Report returned after compiling a `.rl` program into a standalone native executable.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AotCompileReport {
    /// Target architecture/OS ABI that was emitted.
    pub target: AotTarget,
    /// Total size of the standalone `ELF64` executable in bytes.
    pub elf_bytes: usize,
    /// Number of native machine code bytes emitted in the `.text` segment.
    pub machine_code_bytes: usize,
    /// `true` if SIMD vector stencils (`x86_64` AVX2 `YMM` or `AArch64` NEON `v*.2d`) were emitted for a columnar loop.
    pub simd_vectorized: bool,
    /// `true` if `x86_64` 256-bit AVX2 `YMM` vector stencils were emitted for the primary loop.
    pub avx2_vectorized: bool,
    /// Time spent in $O(N)$ verification in nanoseconds.
    pub verify_ns: u64,
    /// Time spent patching native machine code stencils in nanoseconds.
    pub codegen_ns: u64,
    /// Total compile latency (`verify_ns + codegen_ns`) in nanoseconds.
    pub total_compile_ns: u64,
}

/// Errors that can occur during AOT compilation or standalone native execution.
#[derive(Debug)]
pub enum AotError {
    /// Static $O(N)$ verification failed prior to codegen.
    VerificationFailed(VerifyDiagnostic),
    /// Program structure is invalid or unsupported for AOT emission.
    UnsupportedGraph(&'static str),
    /// File or process I/O error.
    Io(std::io::Error),
    /// `AssertContract` detected a non-finite (`NaN`/`Inf`) scalar output in the native binary.
    ContractAssertionFailed,
    /// `Gather` or `RegionLoad`/`RegionStore` index out-of-bounds detected by the native binary (`exit 71`).
    GatherOutOfBounds,
    /// Checked integer division or remainder fault detected by the native binary (`exit 72`).
    IntegerDivisionError,
    /// Float-to-integer `Cast` out-of-range or `NaN` fault detected by the native binary (`exit 73`).
    CastOutOfRange,
    /// Region allocation, growth, reset, or input size limit failure detected by the native binary (`exit 74`).
    RegionAllocationFailed,
    /// Call depth (`MAX_CALL_DEPTH`) or stack budget (`MAX_STACK_UNITS`) exceeded by the native binary (`exit 75`).
    StackOverflow,
    /// `CallIndirect` table index out-of-bounds detected by the native binary (`exit 76`).
    IndirectCallOutOfBounds,
    /// Native binary exited with a non-zero status code or invalid output.
    ExecutionFailed(String),
}

impl fmt::Display for AotError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::VerificationFailed(d) => write!(f, "AOT verification failed: {d}"),
            Self::UnsupportedGraph(msg) => write!(f, "unsupported AOT graph: {msg}"),
            Self::Io(e) => write!(f, "AOT I/O error: {e}"),
            Self::ContractAssertionFailed => {
                write!(
                    f,
                    "AOT native binary contract assertion failed (non-finite output)"
                )
            }
            Self::GatherOutOfBounds => {
                write!(
                    f,
                    "AOT native binary detected out-of-bounds Gather or Region index"
                )
            }
            Self::IntegerDivisionError => {
                write!(
                    f,
                    "AOT native binary detected integer division or remainder error"
                )
            }
            Self::CastOutOfRange => {
                write!(
                    f,
                    "AOT native binary detected out-of-range float-to-integer Cast"
                )
            }
            Self::RegionAllocationFailed => {
                write!(
                    f,
                    "AOT native binary detected region allocation or length limit failure"
                )
            }
            Self::StackOverflow => {
                write!(
                    f,
                    "AOT native binary exceeded call depth or stack budget guard (exit 75)"
                )
            }
            Self::IndirectCallOutOfBounds => {
                write!(
                    f,
                    "AOT native binary detected out-of-bounds CallIndirect table index (exit 76)"
                )
            }
            Self::ExecutionFailed(msg) => write!(f, "AOT native execution failed: {msg}"),
        }
    }
}

impl std::error::Error for AotError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AotReduction {
    Sum,
    Max,
    Min,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AotNodePhase {
    Dead,
    Const,
    Column,
    Reduce,
    PostReduceScalar,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AotReductionSpec {
    pub(crate) reduce_idx: usize,
    pub(crate) reduce_input_idx: usize,
    pub(crate) reduction: AotReduction,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AotColMeta {
    pub(crate) origin_arena: Option<usize>,
    pub(crate) slice_offset: u64,
    pub(crate) col_len: u64,
}

pub(crate) struct ColumnarAnalysis {
    pub(crate) live: Vec<bool>,
    pub(crate) phases: Vec<AotNodePhase>,
    pub(crate) col_metas: Vec<AotColMeta>,
    pub(crate) eval_in_loop: Vec<bool>,
    pub(crate) reductions: Vec<AotReductionSpec>,
    pub(crate) post_reduce_nodes: Vec<usize>,
    pub(crate) filter_mask_node: Option<usize>,
    pub(crate) has_gather: bool,
    pub(crate) arena_byte_offsets: Vec<u64>,
    pub(crate) total_arena_bytes: u64,
    pub(crate) domain_start: u64,
    pub(crate) final_domain_end: u64,
}

/// Compiles a verified [`RulProgram`] into an in-memory Linux `ELF64` executable image for the host target.
///
/// Dispatches to [`AotTarget::host()`]; use [`compile_to_elf64_bytes_for_target`]
/// to target a specific architecture (`x86_64` or `AArch64`) explicitly.
///
/// # Errors
/// Returns [`AotError`] if $O(N)$ verification fails or the graph structure is unsupported.
pub fn compile_to_elf64_bytes(
    program: &RulProgram,
) -> Result<(Vec<u8>, AotCompileReport), AotError> {
    compile_to_elf64_bytes_for_target(program, AotTarget::host())
}

/// Compiles a verified [`RulProgram`] into an in-memory Linux `ELF64` executable image for `target`.
///
/// The resulting binary has **zero runtime dependencies** (no `libc`, no VM for static targets)
/// and executes directly on the OS kernel.
///
/// # Errors
/// Returns [`AotError`] if $O(N)$ verification fails or the graph structure is unsupported on `target`.
pub fn compile_to_elf64_bytes_for_target(
    program: &RulProgram,
    target: AotTarget,
) -> Result<(Vec<u8>, AotCompileReport), AotError> {
    let t_ver = Instant::now();
    let summary = verify_program(program).map_err(AotError::VerificationFailed)?;
    let verify_ns = u64::try_from(t_ver.elapsed().as_nanos()).unwrap_or(u64::MAX);

    let t_cg = Instant::now();
    match target {
        AotTarget::X86_64Linux => {
            if program.uses_structured_control_or_locals() {
                return compile_structured_to_elf64_bytes(program, &summary, verify_ns, t_cg);
            }
            let analysis = analyze_columnar_program(program)?;
            let avx2_vectorized = !analysis.has_gather
                && analysis.filter_mask_node.is_none()
                && analysis
                    .final_domain_end
                    .saturating_sub(analysis.domain_start)
                    >= 4;

            let code = emit_x86_64_machine_code(
                program,
                &analysis.live,
                &analysis.phases,
                &analysis.col_metas,
                &analysis.eval_in_loop,
                &analysis.reductions,
                &analysis.post_reduce_nodes,
                analysis.domain_start,
                analysis.final_domain_end,
                analysis.filter_mask_node,
                avx2_vectorized,
                &analysis.arena_byte_offsets,
                analysis.total_arena_bytes,
            )?;

            let machine_code_bytes = code.len();
            let total_elf_size = ELF_CODE_OFFSET + machine_code_bytes;
            let mut elf = Vec::with_capacity(total_elf_size);
            write_elf64_headers(&mut elf, total_elf_size as u64);
            elf.extend_from_slice(&code);

            let codegen_ns = u64::try_from(t_cg.elapsed().as_nanos()).unwrap_or(u64::MAX);
            let report = AotCompileReport {
                target: AotTarget::X86_64Linux,
                elf_bytes: elf.len(),
                machine_code_bytes,
                simd_vectorized: avx2_vectorized,
                avx2_vectorized,
                verify_ns,
                codegen_ns,
                total_compile_ns: verify_ns.saturating_add(codegen_ns),
            };

            Ok((elf, report))
        }
        AotTarget::X86_64Windows => {
            if program.uses_structured_control_or_locals() {
                return compile_structured_to_pe64_bytes(program, &summary, verify_ns, t_cg);
            }
            let analysis = analyze_columnar_program(program)?;
            let avx2_vectorized = !analysis.has_gather
                && analysis.filter_mask_node.is_none()
                && analysis
                    .final_domain_end
                    .saturating_sub(analysis.domain_start)
                    >= 4;

            let _win_guard = WinEmitGuard::enter(true);
            let mut code = emit_x86_64_machine_code(
                program,
                &analysis.live,
                &analysis.phases,
                &analysis.col_metas,
                &analysis.eval_in_loop,
                &analysis.reductions,
                &analysis.post_reduce_nodes,
                analysis.domain_start,
                analysis.final_domain_end,
                analysis.filter_mask_node,
                avx2_vectorized,
                &analysis.arena_byte_offsets,
                analysis.total_arena_bytes,
            )?;
            let (win_iat, win_data) = win64_finalize_helpers(&mut code, false)?;
            let machine_code_bytes = code.len();
            let empty_ffi = FfiMetadata {
                libs: Vec::new(),
                imports: Vec::new(),
            };
            let pe = crate::aot_windows::build_pe64_image(crate::aot_windows::Pe64BuildInput {
                text_code: code,
                entry_point_text_offset: 0,
                const_data: &[],
                rodata_patches: &[],
                ffi_meta: &empty_ffi,
                got_patches: &[],
                win_iat_patches: &win_iat,
                win_data_patches: &win_data,
                exports: None,
            })?;

            let codegen_ns = u64::try_from(t_cg.elapsed().as_nanos()).unwrap_or(u64::MAX);
            let report = AotCompileReport {
                target: AotTarget::X86_64Windows,
                elf_bytes: pe.len(),
                machine_code_bytes,
                simd_vectorized: avx2_vectorized,
                avx2_vectorized,
                verify_ns,
                codegen_ns,
                total_compile_ns: verify_ns.saturating_add(codegen_ns),
            };
            Ok((pe, report))
        }
        AotTarget::AArch64Linux | AotTarget::AArch64Macos => {
            crate::aot_aarch64::compile_aarch64_to_elf64_bytes(
                program, &summary, verify_ns, t_cg, target,
            )
        }
    }
}

/// Generates a self-contained C99/C++ `extern "C"` header defining `rul_slice_t`,
/// `rul_slice_mut_t`, `rul_abi_result_t`, status/trap constants, and exact prototypes
/// for every Section 5d (`RLFX` v1) exported symbol in `program`.
///
/// # Errors
/// Returns [`AotError`] if `program` fails [`verify_shared_library`] or has invalid `export_meta`.
pub fn generate_c_header(program: &RulProgram) -> Result<String, AotError> {
    let _summary = verify_shared_library(program).map_err(AotError::VerificationFailed)?;
    let export_meta = program
        .decode_export_meta()
        .map_err(|_e| AotError::UnsupportedGraph("invalid Section 5d export_meta"))?;
    let mut regions: [Option<(u32, u32, ElemType)>; MAX_REGION_SLOTS] = [None; MAX_REGION_SLOTS];
    for proof in &program.proofs {
        if proof.rule_kind == ProofRuleKind::RegionDecl {
            if let Some((elem, _role)) = ProofEntry::decode_region_decl_witness(proof.witness_node)
            {
                if let Some(entry) = regions.get_mut(usize::from(proof.target_arena)) {
                    *entry = Some((proof.bound_lo, proof.bound_hi, elem));
                }
            }
        }
    }

    let hash = program.compute_graph_hash();
    let guard = format!("RUL_EXPORTS_{hash:016X}_H");
    let mut out = String::with_capacity(2048);
    let _ = writeln!(
        out,
        "/* Auto-generated by Rul v1.1 C-ABI shared library compiler (Section 5d RLFX v1). */"
    );
    let _ = writeln!(out, "#ifndef {guard}");
    let _ = writeln!(out, "#define {guard}");
    let _ = writeln!(out);
    let _ = writeln!(out, "#include <stddef.h>");
    let _ = writeln!(out, "#include <stdint.h>");
    let _ = writeln!(out);
    let _ = writeln!(out, "#ifdef __cplusplus");
    let _ = writeln!(out, "extern \"C\" {{");
    let _ = writeln!(out, "#endif");
    let _ = writeln!(out);
    let _ = writeln!(out, "#ifndef RUL_ABI_TYPES_DEFINED");
    let _ = writeln!(out, "#define RUL_ABI_TYPES_DEFINED");
    let _ = writeln!(out);
    let _ = writeln!(out, "typedef struct rul_slice_t {{");
    let _ = writeln!(out, "    const void *ptr;");
    let _ = writeln!(out, "    size_t      byte_len;");
    let _ = writeln!(out, "}} rul_slice_t;");
    let _ = writeln!(out);
    let _ = writeln!(out, "typedef struct rul_slice_mut_t {{");
    let _ = writeln!(out, "    void   *ptr;");
    let _ = writeln!(out, "    size_t  byte_len;");
    let _ = writeln!(out, "}} rul_slice_mut_t;");
    let _ = writeln!(out);
    let _ = writeln!(out, "typedef struct rul_abi_result_t {{");
    let _ = writeln!(
        out,
        "    int32_t  status;    /* 0 = OK, 70..76 = Rul ISA trap, <0 = ABI arg error */"
    );
    let _ = writeln!(out, "    uint32_t reserved;  /* always 0 */");
    let _ = writeln!(
        out,
        "    uint64_t bits;      /* i64 or IEEE-754 f64 return bits (0 on void or status != 0) */"
    );
    let _ = writeln!(out, "}} rul_abi_result_t;");
    let _ = writeln!(out);
    let _ = writeln!(out, "#define RUL_ABI_OK                  {RUL_ABI_OK}");
    let _ = writeln!(
        out,
        "#define RUL_ABI_ERR_NULL_DESC       ({RUL_ABI_ERR_NULL_DESC})"
    );
    let _ = writeln!(
        out,
        "#define RUL_ABI_ERR_BAD_PTR         ({RUL_ABI_ERR_BAD_PTR})"
    );
    let _ = writeln!(
        out,
        "#define RUL_ABI_ERR_BOUNDS          ({RUL_ABI_ERR_BOUNDS})"
    );
    let _ = writeln!(
        out,
        "#define RUL_ABI_ERR_OVERLAP         ({RUL_ABI_ERR_OVERLAP})"
    );
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "#define RUL_TRAP_CONTRACT_FAILED    {AOT_EXIT_CONTRACT_FAILED}"
    );
    let _ = writeln!(
        out,
        "#define RUL_TRAP_BOUNDS_OOB         {AOT_EXIT_GATHER_OOB}"
    );
    let _ = writeln!(
        out,
        "#define RUL_TRAP_INT_DIV_ERR        {AOT_EXIT_INT_DIV_ERR}"
    );
    let _ = writeln!(
        out,
        "#define RUL_TRAP_CAST_ERR           {AOT_EXIT_CAST_ERR}"
    );
    let _ = writeln!(
        out,
        "#define RUL_TRAP_REGION_OOM         {AOT_EXIT_REGION_OOM}"
    );
    let _ = writeln!(
        out,
        "#define RUL_TRAP_STACK_OVERFLOW     {AOT_EXIT_STACK_OVERFLOW}"
    );
    let _ = writeln!(
        out,
        "#define RUL_TRAP_INDIRECT_CALL_OOB  {AOT_EXIT_INDIRECT_CALL_OOB}"
    );
    let _ = writeln!(out);
    let _ = writeln!(out, "#endif /* RUL_ABI_TYPES_DEFINED */");
    let _ = writeln!(out);

    for exp in &export_meta.exports {
        let ret_doc = match exp.ret {
            ExportRetKind::Void => "void (bits=0)",
            ExportRetKind::I64 => "i64 (bits as int64_t)",
            ExportRetKind::F64 => "f64 (IEEE-754 double bits)",
        };
        let _ = writeln!(out, "/* Rul func #{}: returns {ret_doc} */", exp.func_id);
        let c_arity = usize::from(exp.c_arity);
        let _ = write!(out, "rul_abi_result_t {}(", exp.sym);
        if c_arity == 0 {
            out.push_str("void");
        } else {
            for (idx, (&p, &slot)) in exp
                .params
                .iter()
                .zip(exp.bound_slots.iter())
                .take(c_arity)
                .enumerate()
            {
                if idx > 0 {
                    out.push_str(", ");
                }
                match p {
                    ExportParamKind::I64 => {
                        let _ = write!(out, "int64_t arg{idx}");
                    }
                    ExportParamKind::F64 => {
                        let _ = write!(out, "double arg{idx}");
                    }
                    ExportParamKind::CallerBufRo => {
                        let _ = write!(out, "const rul_slice_t *arg{idx}");
                        if let Some((lo, hi, elem)) =
                            regions.get(usize::from(slot)).and_then(|r| *r)
                        {
                            let _ = write!(out, " /* r{slot}:{elem:?}[{lo}..={hi}] */");
                        }
                    }
                    ExportParamKind::CallerBufMut => {
                        let _ = write!(out, "rul_slice_mut_t *arg{idx}");
                        if let Some((lo, hi, elem)) =
                            regions.get(usize::from(slot)).and_then(|r| *r)
                        {
                            let _ = write!(out, " /* r{slot}:{elem:?}[{lo}..={hi}] */");
                        }
                    }
                }
            }
        }
        let _ = writeln!(out, ");");
    }

    let _ = writeln!(out);
    let _ = writeln!(out, "#ifdef __cplusplus");
    let _ = writeln!(out, "}}");
    let _ = writeln!(out, "#endif");
    let _ = writeln!(out);
    let _ = writeln!(out, "#endif /* {guard} */");
    Ok(out)
}

/// Compiles a verified shared-library [`RulProgram`] (`Section 5d RLFX` v1) into an in-memory
/// position-independent Linux `ELF64` `ET_DYN` (`.so`) image for the host target.
///
/// # Errors
/// Returns [`AotError`] if verification fails or the graph contains unsupported shared-library ops.
pub fn compile_shared_lib_elf64_bytes(
    program: &RulProgram,
) -> Result<(Vec<u8>, AotCompileReport), AotError> {
    compile_shared_lib_elf64_bytes_for_target(program, AotTarget::host())
}

/// Compiles a verified shared-library [`RulProgram`] (`Section 5d RLFX` v1) into an in-memory
/// position-independent Linux `ELF64` `ET_DYN` (`.so`) image for `target` (`x86_64` or `AArch64`).
///
/// # Errors
/// Returns [`AotError`] if verification fails, `export_meta` is empty/invalid, or the graph uses
/// `SysExit`.
pub fn compile_shared_lib_elf64_bytes_for_target(
    program: &RulProgram,
    target: AotTarget,
) -> Result<(Vec<u8>, AotCompileReport), AotError> {
    compile_shared_lib_elf64_bytes_for_target_with_id(program, target, None)
}

fn compile_shared_lib_elf64_bytes_for_target_with_id(
    program: &RulProgram,
    target: AotTarget,
    dylib_id: Option<&str>,
) -> Result<(Vec<u8>, AotCompileReport), AotError> {
    let t_ver = Instant::now();
    let summary = verify_shared_library(program).map_err(AotError::VerificationFailed)?;
    let verify_ns = u64::try_from(t_ver.elapsed().as_nanos()).unwrap_or(u64::MAX);

    for frame in &program.nodes {
        if frame.opcode == Opcode::SysExit {
            return Err(AotError::UnsupportedGraph(
                "Opcode::SysExit is forbidden in ET_DYN shared libraries (must never terminate host process)",
            ));
        }
    }

    let t_cg = Instant::now();
    match target {
        AotTarget::X86_64Linux => compile_shared_lib_x86_64_bytes(
            program,
            &summary,
            verify_ns,
            t_cg,
            AotTarget::X86_64Linux,
            None,
        ),
        AotTarget::X86_64Windows => compile_shared_lib_x86_64_bytes(
            program,
            &summary,
            verify_ns,
            t_cg,
            AotTarget::X86_64Windows,
            dylib_id,
        ),
        AotTarget::AArch64Linux | AotTarget::AArch64Macos => {
            crate::aot_aarch64::compile_shared_lib_aarch64_elf64_bytes(
                program, &summary, verify_ns, t_cg, target, dylib_id,
            )
        }
    }
}

/// Compiles a verified shared-library [`RulProgram`] to a position-independent Linux `ELF64`
/// `ET_DYN` (`.so`) or Apple Silicon `Mach-O 64` `MH_DYLIB` (`.dylib`) file on disk for `target`.
///
/// # Errors
/// Returns [`AotError`] if verification, compilation, or writing `output_path` fails.
pub fn compile_shared_lib_elf64_for_target(
    program: &RulProgram,
    output_path: &Path,
    target: AotTarget,
) -> Result<AotCompileReport, AotError> {
    let dylib_id = if target.is_macho() {
        output_path
            .file_name()
            .and_then(|n| n.to_str())
            .filter(|s| !s.is_empty())
            .map(|name| format!("@rpath/{name}"))
    } else if target.is_pe() {
        output_path
            .file_name()
            .and_then(|n| n.to_str())
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
    } else {
        None
    };
    let (elf_bytes, report) =
        compile_shared_lib_elf64_bytes_for_target_with_id(program, target, dylib_id.as_deref())?;
    let mut file = File::create(output_path).map_err(AotError::Io)?;
    file.write_all(&elf_bytes).map_err(AotError::Io)?;
    file.sync_all().map_err(AotError::Io)?;
    drop(file);
    #[cfg(unix)]
    {
        let perms = fs::Permissions::from_mode(0o755);
        fs::set_permissions(output_path, perms).map_err(AotError::Io)?;
    }
    Ok(report)
}

fn compile_shared_lib_x86_64_bytes(
    program: &RulProgram,
    summary: &VerifiedSummary,
    verify_ns: u64,
    t_cg: Instant,
    target: AotTarget,
    dll_name: Option<&str>,
) -> Result<(Vec<u8>, AotCompileReport), AotError> {
    if !program.arenas.is_empty() {
        return Err(AotError::UnsupportedGraph(
            "shared library AOT requires scalar/region Func programs without columnar arenas",
        ));
    }
    let scan = ScProgramFlags::scan_program(program)?;
    let flags = scan.flags;
    if !flags.func_mode {
        return Err(AotError::UnsupportedGraph(
            "shared library AOT requires Func-mode programs",
        ));
    }
    if summary.output_shape != ValueShape::Scalar {
        return Err(AotError::UnsupportedGraph(
            "shared library AOT requires scalar output shape",
        ));
    }
    let export_meta = program
        .decode_export_meta()
        .map_err(|_e| AotError::UnsupportedGraph("invalid Section 5d export_meta"))?;
    let _win_guard = WinEmitGuard::enter(target.is_pe());
    let ScalarElfLayout {
        elf,
        code_offset,
        text_end_offset,
        rodata_segment: _,
        headers_written: _,
        avx2_vectorized,
    } = emit_x86_64_scalar_control_flow(
        program,
        flags,
        &scan.func_spans,
        Some(&export_meta),
        dll_name,
    )?;

    let machine_code_bytes = text_end_offset.saturating_sub(code_offset);
    let codegen_ns = u64::try_from(t_cg.elapsed().as_nanos()).unwrap_or(u64::MAX);
    let report = AotCompileReport {
        target,
        elf_bytes: elf.len(),
        machine_code_bytes,
        simd_vectorized: avx2_vectorized,
        avx2_vectorized,
        verify_ns,
        codegen_ns,
        total_compile_ns: verify_ns.saturating_add(codegen_ns),
    };
    Ok((elf, report))
}

#[expect(
    clippy::too_many_lines,
    reason = "single-pass O(N) columnar phase classifier shared by x86_64 and AArch64 AOT backends"
)]
pub(crate) fn analyze_columnar_program(program: &RulProgram) -> Result<ColumnarAnalysis, AotError> {
    let live = compute_live_nodes(program);

    let out_idx = program.output_node as usize;
    let out_frame = program
        .nodes
        .get(out_idx)
        .ok_or(AotError::UnsupportedGraph("invalid output node index"))?;
    if out_frame.type_lane.elem != ElemType::F64 {
        return Err(AotError::UnsupportedGraph(
            "AOT binary requires F64 scalar or RingStream output",
        ));
    }

    let mut phases = vec![AotNodePhase::Dead; program.nodes.len()];
    let mut col_metas = vec![
        AotColMeta {
            origin_arena: None,
            slice_offset: 0,
            col_len: 0,
        };
        program.nodes.len()
    ];
    let mut reductions = Vec::new();
    let mut post_reduce_nodes = Vec::new();
    let mut filter_mask_node: Option<usize> = None;
    let mut has_gather = false;

    for (idx, frame) in program.nodes.iter().enumerate() {
        if !live.get(idx).copied().unwrap_or(false) {
            continue;
        }
        let phase_a = phases.get(frame.in_a as usize).copied();
        let phase_b = phases.get(frame.in_b as usize).copied();
        let phase = match frame.opcode {
            Opcode::ConstF64 => AotNodePhase::Const,
            Opcode::ArenaInput => {
                let arena_idx = frame.in_a as usize;
                let arena_len = program
                    .arenas
                    .get(arena_idx)
                    .map_or(0, |a| u64::from(a.element_count));
                if let Some(m) = col_metas.get_mut(idx) {
                    *m = AotColMeta {
                        origin_arena: Some(arena_idx),
                        slice_offset: 0,
                        col_len: arena_len,
                    };
                }
                AotNodePhase::Column
            }
            Opcode::ArenaSlice => {
                if phase_a != Some(AotNodePhase::Column) {
                    return Err(AotError::UnsupportedGraph("invalid ArenaSlice input phase"));
                }
                let src_meta = col_metas
                    .get(frame.in_a as usize)
                    .copied()
                    .unwrap_or(AotColMeta {
                        origin_arena: None,
                        slice_offset: 0,
                        col_len: 0,
                    });
                if src_meta.origin_arena.is_none() {
                    return Err(AotError::UnsupportedGraph(
                        "AOT ArenaSlice requires direct ArenaInput or ArenaSlice source",
                    ));
                }
                let proof = program
                    .proofs
                    .get(usize::from(frame.proof_idx.saturating_sub(1)))
                    .ok_or(AotError::UnsupportedGraph("missing slice ProofEntry"))?;
                let slice_len = u64::from(proof.bound_hi.saturating_sub(proof.bound_lo));
                if let Some(m) = col_metas.get_mut(idx) {
                    *m = AotColMeta {
                        origin_arena: src_meta.origin_arena,
                        slice_offset: src_meta
                            .slice_offset
                            .saturating_add(u64::from(proof.bound_lo)),
                        col_len: slice_len,
                    };
                }
                AotNodePhase::Column
            }
            Opcode::ArenaMutate => {
                if !matches!(phase_b, Some(AotNodePhase::Column | AotNodePhase::Const)) {
                    return Err(AotError::UnsupportedGraph(
                        "invalid ArenaMutate input phase",
                    ));
                }
                let arena_len = program
                    .arenas
                    .get(frame.in_a as usize)
                    .map_or(0, |a| u64::from(a.element_count));
                if let Some(m) = col_metas.get_mut(idx) {
                    *m = AotColMeta {
                        origin_arena: None,
                        slice_offset: 0,
                        col_len: arena_len,
                    };
                }
                AotNodePhase::Column
            }
            Opcode::FilterCompact => {
                if phase_a != Some(AotNodePhase::Column) || phase_b != Some(AotNodePhase::Column) {
                    return Err(AotError::UnsupportedGraph(
                        "invalid FilterCompact input phase",
                    ));
                }
                if filter_mask_node.is_some() {
                    return Err(AotError::UnsupportedGraph(
                        "AOT binary does not support multiple FilterCompact nodes",
                    ));
                }
                filter_mask_node = Some(frame.in_a as usize);
                let val_len = col_metas.get(frame.in_b as usize).map_or(0, |m| m.col_len);
                if let Some(m) = col_metas.get_mut(idx) {
                    *m = AotColMeta {
                        origin_arena: None,
                        slice_offset: 0,
                        col_len: val_len,
                    };
                }
                AotNodePhase::Column
            }
            Opcode::Gather => {
                if phase_a != Some(AotNodePhase::Column) || phase_b != Some(AotNodePhase::Column) {
                    return Err(AotError::UnsupportedGraph("invalid Gather input phase"));
                }
                let target_meta =
                    col_metas
                        .get(frame.in_a as usize)
                        .copied()
                        .unwrap_or(AotColMeta {
                            origin_arena: None,
                            slice_offset: 0,
                            col_len: 0,
                        });
                if target_meta.origin_arena.is_none() {
                    return Err(AotError::UnsupportedGraph(
                        "AOT Gather requires direct ArenaInput or ArenaSlice target",
                    ));
                }
                let idx_len = col_metas.get(frame.in_b as usize).map_or(0, |m| m.col_len);
                if let Some(m) = col_metas.get_mut(idx) {
                    *m = AotColMeta {
                        origin_arena: None,
                        slice_offset: 0,
                        col_len: idx_len,
                    };
                }
                has_gather = true;
                AotNodePhase::Column
            }
            Opcode::ReduceSum | Opcode::ReduceMax | Opcode::ReduceMin => {
                if phase_a != Some(AotNodePhase::Column) {
                    return Err(AotError::UnsupportedGraph(
                        "reduction input must be a Column node",
                    ));
                }
                let reduction = match frame.opcode {
                    Opcode::ReduceSum => AotReduction::Sum,
                    Opcode::ReduceMax => AotReduction::Max,
                    Opcode::ReduceMin => AotReduction::Min,
                    _ => AotReduction::Sum,
                };
                reductions.push(AotReductionSpec {
                    reduce_idx: idx,
                    reduce_input_idx: frame.in_a as usize,
                    reduction,
                });
                AotNodePhase::Reduce
            }
            Opcode::Abs
            | Opcode::Sqrt
            | Opcode::Floor
            | Opcode::Ceil
            | Opcode::Ln
            | Opcode::Exp => match phase_a {
                Some(AotNodePhase::Column) => {
                    let len_a = col_metas.get(frame.in_a as usize).map_or(0, |m| m.col_len);
                    if let Some(m) = col_metas.get_mut(idx) {
                        *m = AotColMeta {
                            origin_arena: None,
                            slice_offset: 0,
                            col_len: len_a,
                        };
                    }
                    AotNodePhase::Column
                }
                Some(
                    AotNodePhase::Const | AotNodePhase::Reduce | AotNodePhase::PostReduceScalar,
                ) => {
                    post_reduce_nodes.push(idx);
                    AotNodePhase::PostReduceScalar
                }
                _ => {
                    return Err(AotError::UnsupportedGraph(
                        "invalid input phase for unary math op",
                    ))
                }
            },
            Opcode::Add | Opcode::Sub | Opcode::Mul | Opcode::Div | Opcode::Min | Opcode::Max => {
                if phase_a == Some(AotNodePhase::Column) || phase_b == Some(AotNodePhase::Column) {
                    let a_ok = matches!(phase_a, Some(AotNodePhase::Column | AotNodePhase::Const));
                    let b_ok = matches!(phase_b, Some(AotNodePhase::Column | AotNodePhase::Const));
                    if !a_ok || !b_ok {
                        return Err(AotError::UnsupportedGraph(
                            "column operation depends on reduction output (requires multi-pass execution)",
                        ));
                    }
                    let len_a = col_metas.get(frame.in_a as usize).map_or(0, |m| m.col_len);
                    let len_b = col_metas.get(frame.in_b as usize).map_or(0, |m| m.col_len);
                    let col_len = if len_a > 0 { len_a } else { len_b };
                    if let Some(m) = col_metas.get_mut(idx) {
                        *m = AotColMeta {
                            origin_arena: None,
                            slice_offset: 0,
                            col_len,
                        };
                    }
                    AotNodePhase::Column
                } else {
                    let a_ok = matches!(
                        phase_a,
                        Some(
                            AotNodePhase::Const
                                | AotNodePhase::Reduce
                                | AotNodePhase::PostReduceScalar
                        )
                    );
                    let b_ok = matches!(
                        phase_b,
                        Some(
                            AotNodePhase::Const
                                | AotNodePhase::Reduce
                                | AotNodePhase::PostReduceScalar
                        )
                    );
                    if !a_ok || !b_ok {
                        return Err(AotError::UnsupportedGraph(
                            "invalid scalar binary input phase",
                        ));
                    }
                    post_reduce_nodes.push(idx);
                    AotNodePhase::PostReduceScalar
                }
            }
            Opcode::Fma => {
                let (in_b, in_c) = frame.decode_fma_bc();
                let phase_b = phases.get(in_b as usize).copied();
                let phase_c = phases.get(in_c as usize).copied();
                if phase_a == Some(AotNodePhase::Column)
                    || phase_b == Some(AotNodePhase::Column)
                    || phase_c == Some(AotNodePhase::Column)
                {
                    let a_ok = matches!(phase_a, Some(AotNodePhase::Column | AotNodePhase::Const));
                    let b_ok = matches!(phase_b, Some(AotNodePhase::Column | AotNodePhase::Const));
                    let c_ok = matches!(phase_c, Some(AotNodePhase::Column | AotNodePhase::Const));
                    if !a_ok || !b_ok || !c_ok {
                        return Err(AotError::UnsupportedGraph(
                            "column Fma op depends on reduction output",
                        ));
                    }
                    let len_a = col_metas.get(frame.in_a as usize).map_or(0, |m| m.col_len);
                    let len_b = col_metas.get(in_b as usize).map_or(0, |m| m.col_len);
                    let len_c = col_metas.get(in_c as usize).map_or(0, |m| m.col_len);
                    let col_len = if len_a > 0 {
                        len_a
                    } else if len_b > 0 {
                        len_b
                    } else {
                        len_c
                    };
                    if let Some(m) = col_metas.get_mut(idx) {
                        *m = AotColMeta {
                            origin_arena: None,
                            slice_offset: 0,
                            col_len,
                        };
                    }
                    AotNodePhase::Column
                } else {
                    let a_ok = matches!(
                        phase_a,
                        Some(
                            AotNodePhase::Const
                                | AotNodePhase::Reduce
                                | AotNodePhase::PostReduceScalar
                        )
                    );
                    let b_ok = matches!(
                        phase_b,
                        Some(
                            AotNodePhase::Const
                                | AotNodePhase::Reduce
                                | AotNodePhase::PostReduceScalar
                        )
                    );
                    let c_ok = matches!(
                        phase_c,
                        Some(
                            AotNodePhase::Const
                                | AotNodePhase::Reduce
                                | AotNodePhase::PostReduceScalar
                        )
                    );
                    if !a_ok || !b_ok || !c_ok {
                        return Err(AotError::UnsupportedGraph("invalid scalar Fma input phase"));
                    }
                    post_reduce_nodes.push(idx);
                    AotNodePhase::PostReduceScalar
                }
            }
            Opcode::CmpGt
            | Opcode::CmpLt
            | Opcode::CmpEq
            | Opcode::MaskAnd
            | Opcode::MaskOr
            | Opcode::SelectZero => {
                if phase_a != Some(AotNodePhase::Column) && phase_b != Some(AotNodePhase::Column) {
                    return Err(AotError::UnsupportedGraph(
                        "AOT binary supports comparison/mask/select ops only on Column shape",
                    ));
                }
                let a_ok = matches!(phase_a, Some(AotNodePhase::Column | AotNodePhase::Const));
                let b_ok = matches!(phase_b, Some(AotNodePhase::Column | AotNodePhase::Const));
                if !a_ok || !b_ok {
                    return Err(AotError::UnsupportedGraph(
                        "column comparison/mask/select op depends on reduction output",
                    ));
                }
                let len_a = col_metas.get(frame.in_a as usize).map_or(0, |m| m.col_len);
                let len_b = col_metas.get(frame.in_b as usize).map_or(0, |m| m.col_len);
                let col_len = if len_a > 0 { len_a } else { len_b };
                if let Some(m) = col_metas.get_mut(idx) {
                    *m = AotColMeta {
                        origin_arena: None,
                        slice_offset: 0,
                        col_len,
                    };
                }
                AotNodePhase::Column
            }
            Opcode::RingEnqueue | Opcode::AssertContract => {
                if !matches!(
                    phase_a,
                    Some(
                        AotNodePhase::Const | AotNodePhase::Reduce | AotNodePhase::PostReduceScalar
                    )
                ) {
                    return Err(AotError::UnsupportedGraph(
                        "AssertContract/RingEnqueue requires scalar/reduction input",
                    ));
                }
                post_reduce_nodes.push(idx);
                AotNodePhase::PostReduceScalar
            }
            Opcode::ConstI64
            | Opcode::LocalGet
            | Opcode::LocalSet
            | Opcode::MaskNot
            | Opcode::Cast
            | Opcode::BitAnd
            | Opcode::BitOr
            | Opcode::BitXor
            | Opcode::Shl
            | Opcode::ShrU
            | Opcode::Rem
            | Opcode::ShrS
            | Opcode::CmpLtU
            | Opcode::Block
            | Opcode::Loop
            | Opcode::If
            | Opcode::Else
            | Opcode::End
            | Opcode::Br
            | Opcode::BrIf
            | Opcode::RegionNew
            | Opcode::RegionGrow
            | Opcode::RegionLen
            | Opcode::RegionLoad
            | Opcode::RegionStore
            | Opcode::RegionFree
            | Opcode::RegionLease
            | Opcode::RegionEndLease
            | Opcode::RegionMove
            | Opcode::RegionDrop
            | Opcode::RegionColumn
            | Opcode::RegionColumnStore
            | Opcode::Func
            | Opcode::Return
            | Opcode::Call
            | Opcode::CallArg
            | Opcode::ConstDataLen
            | Opcode::ConstDataLoad
            | Opcode::BrTable
            | Opcode::CallIndirect
            | Opcode::SysArgc
            | Opcode::SysArgv
            | Opcode::SysOpenAt
            | Opcode::SysRead
            | Opcode::SysWrite
            | Opcode::SysClose
            | Opcode::SysStat
            | Opcode::SysClockGettime
            | Opcode::SysExit
            | Opcode::SysSocket
            | Opcode::SysSetsockopt
            | Opcode::SysBind
            | Opcode::SysListen
            | Opcode::SysAccept
            | Opcode::SysConnect
            | Opcode::SysGetsockname
            | Opcode::SysSendTo
            | Opcode::SysRecvFrom
            | Opcode::SysEpollCreate
            | Opcode::SysEpollCtl
            | Opcode::SysEpollWait
            | Opcode::ChanSend
            | Opcode::ChanTrySend
            | Opcode::ChanRecv
            | Opcode::ChanTryRecv
            | Opcode::ChanRecvVal
            | Opcode::ChanClose
            | Opcode::SysEventfd
            | Opcode::ChanBindEventfd
            | Opcode::TaskSpawn
            | Opcode::TaskJoin
            | Opcode::TaskSelf
            | Opcode::SysCpuCount
            | Opcode::FfiBuf
            | Opcode::FfiCall => {
                return Err(AotError::UnsupportedGraph(
                    "structured control-flow or region opcode reached columnar AOT pipeline",
                ));
            }
        };
        if let Some(slot) = phases.get_mut(idx) {
            *slot = phase;
        }
    }

    if reductions.is_empty() {
        return Err(AotError::UnsupportedGraph(
            "AOT binary requires at least one ReduceSum, ReduceMax, or ReduceMin node",
        ));
    }
    if (filter_mask_node.is_some() || has_gather) && reductions.len() > 1 {
        return Err(AotError::UnsupportedGraph(
            "AOT binary does not support FilterCompact or Gather with multiple reductions",
        ));
    }
    if !matches!(
        phases.get(out_idx).copied(),
        Some(AotNodePhase::Reduce | AotNodePhase::PostReduceScalar)
    ) {
        return Err(AotError::UnsupportedGraph(
            "AOT binary requires output_node to be a reduction or post-reduction scalar expression",
        ));
    }

    // Backward pass to determine which Column nodes are actually evaluated elementwise in the loop
    // (excluding nodes used solely as random-access `Gather` targets or `ArenaSlice` base inputs).
    let mut eval_in_loop = vec![false; program.nodes.len()];
    for spec in &reductions {
        if let Some(slot) = eval_in_loop.get_mut(spec.reduce_input_idx) {
            *slot = true;
        }
    }
    if let Some(mask_idx) = filter_mask_node {
        if let Some(slot) = eval_in_loop.get_mut(mask_idx) {
            *slot = true;
        }
    }
    for idx in (0..program.nodes.len()).rev() {
        if !eval_in_loop.get(idx).copied().unwrap_or(false) {
            continue;
        }
        let Some(frame) = program.nodes.get(idx) else {
            continue;
        };
        match frame.opcode {
            Opcode::ArenaInput | Opcode::ConstF64 | Opcode::ArenaSlice => {}
            Opcode::Gather | Opcode::ArenaMutate => {
                if let Some(b) = eval_in_loop.get_mut(frame.in_b as usize) {
                    *b = true;
                }
            }
            Opcode::Abs
            | Opcode::Sqrt
            | Opcode::Floor
            | Opcode::Ceil
            | Opcode::Ln
            | Opcode::Exp => {
                if let Some(a) = eval_in_loop.get_mut(frame.in_a as usize) {
                    *a = true;
                }
            }
            Opcode::Add
            | Opcode::Sub
            | Opcode::Mul
            | Opcode::Div
            | Opcode::Min
            | Opcode::Max
            | Opcode::CmpGt
            | Opcode::CmpLt
            | Opcode::CmpEq
            | Opcode::MaskAnd
            | Opcode::MaskOr
            | Opcode::SelectZero
            | Opcode::FilterCompact => {
                if let Some(a) = eval_in_loop.get_mut(frame.in_a as usize) {
                    *a = true;
                }
                if let Some(b) = eval_in_loop.get_mut(frame.in_b as usize) {
                    *b = true;
                }
            }
            Opcode::Fma => {
                let (in_b, in_c) = frame.decode_fma_bc();
                if let Some(a) = eval_in_loop.get_mut(frame.in_a as usize) {
                    *a = true;
                }
                if let Some(b) = eval_in_loop.get_mut(in_b as usize) {
                    *b = true;
                }
                if let Some(c) = eval_in_loop.get_mut(in_c as usize) {
                    *c = true;
                }
            }
            Opcode::ReduceSum
            | Opcode::ReduceMax
            | Opcode::ReduceMin
            | Opcode::RingEnqueue
            | Opcode::AssertContract
            | Opcode::ConstI64
            | Opcode::LocalGet
            | Opcode::LocalSet
            | Opcode::MaskNot
            | Opcode::Cast
            | Opcode::BitAnd
            | Opcode::BitOr
            | Opcode::BitXor
            | Opcode::Shl
            | Opcode::ShrU
            | Opcode::Rem
            | Opcode::ShrS
            | Opcode::CmpLtU
            | Opcode::Block
            | Opcode::Loop
            | Opcode::If
            | Opcode::Else
            | Opcode::End
            | Opcode::Br
            | Opcode::BrIf
            | Opcode::RegionNew
            | Opcode::RegionGrow
            | Opcode::RegionLen
            | Opcode::RegionLoad
            | Opcode::RegionStore
            | Opcode::RegionFree
            | Opcode::RegionLease
            | Opcode::RegionEndLease
            | Opcode::RegionMove
            | Opcode::RegionDrop
            | Opcode::RegionColumn
            | Opcode::RegionColumnStore
            | Opcode::Func
            | Opcode::Return
            | Opcode::Call
            | Opcode::CallArg
            | Opcode::ConstDataLen
            | Opcode::ConstDataLoad
            | Opcode::BrTable
            | Opcode::CallIndirect
            | Opcode::SysArgc
            | Opcode::SysArgv
            | Opcode::SysOpenAt
            | Opcode::SysRead
            | Opcode::SysWrite
            | Opcode::SysClose
            | Opcode::SysStat
            | Opcode::SysClockGettime
            | Opcode::SysExit
            | Opcode::SysSocket
            | Opcode::SysSetsockopt
            | Opcode::SysBind
            | Opcode::SysListen
            | Opcode::SysAccept
            | Opcode::SysConnect
            | Opcode::SysGetsockname
            | Opcode::SysSendTo
            | Opcode::SysRecvFrom
            | Opcode::SysEpollCreate
            | Opcode::SysEpollCtl
            | Opcode::SysEpollWait
            | Opcode::ChanSend
            | Opcode::ChanTrySend
            | Opcode::ChanRecv
            | Opcode::ChanTryRecv
            | Opcode::ChanRecvVal
            | Opcode::ChanClose
            | Opcode::SysEventfd
            | Opcode::ChanBindEventfd
            | Opcode::TaskSpawn
            | Opcode::TaskJoin
            | Opcode::TaskSelf
            | Opcode::SysCpuCount
            | Opcode::FfiBuf
            | Opcode::FfiCall => {}
        }
    }

    let mut loop_col_len: Option<u64> = None;
    for (idx, &in_loop) in eval_in_loop.iter().enumerate() {
        if !in_loop || phases.get(idx).copied() != Some(AotNodePhase::Column) {
            continue;
        }
        let c_len = col_metas.get(idx).map_or(0, |m| m.col_len);
        if let Some(prev) = loop_col_len {
            if prev != c_len {
                return Err(AotError::UnsupportedGraph(
                    "AOT binary requires all loop-evaluated columns to have matching length",
                ));
            }
        } else {
            loop_col_len = Some(c_len);
        }
    }

    // Compute byte offsets for each Arena inside the flat arena input file.
    let mut arena_byte_offsets = Vec::with_capacity(program.arenas.len());
    let mut total_arena_bytes: u64 = 0;
    for arena in &program.arenas {
        arena_byte_offsets.push(total_arena_bytes);
        total_arena_bytes =
            total_arena_bytes.saturating_add(u64::from(arena.element_count).saturating_mul(8));
    }
    let domain_start: u64 = 0;
    let final_domain_end: u64 = loop_col_len.unwrap_or(1);

    Ok(ColumnarAnalysis {
        live,
        phases,
        col_metas,
        eval_in_loop,
        reductions,
        post_reduce_nodes,
        filter_mask_node,
        has_gather,
        arena_byte_offsets,
        total_arena_bytes,
        domain_start,
        final_domain_end,
    })
}

/// Compiles a `.rl` program for the host target and writes the standalone executable (`chmod 0755`) to `output_path`.
///
/// Dispatches to [`AotTarget::host()`]; use [`compile_rl_to_executable_for_target`]
/// to target a specific architecture (`x86_64` or `AArch64`) explicitly.
///
/// # Errors
/// Returns [`AotError`] if verification, codegen, or file writing fails.
pub fn compile_rl_to_executable(
    program: &RulProgram,
    output_path: impl AsRef<Path>,
) -> Result<AotCompileReport, AotError> {
    compile_rl_to_executable_for_target(program, output_path, AotTarget::host())
}

/// Compiles a `.rl` program for `target` and writes the standalone executable (`chmod 0755`) to `output_path`.
///
/// # Errors
/// Returns [`AotError`] if verification, codegen, or file writing fails.
pub fn compile_rl_to_executable_for_target(
    program: &RulProgram,
    output_path: impl AsRef<Path>,
    target: AotTarget,
) -> Result<AotCompileReport, AotError> {
    let (elf_bytes, report) = compile_to_elf64_bytes_for_target(program, target)?;
    let path = output_path.as_ref();

    // Write to a temporary sibling file first and atomically rename to avoid `ETXTBSY` on Linux.
    let tmp_path = path.with_extension("rl_aot_tmp");
    {
        let mut file = File::create(&tmp_path).map_err(AotError::Io)?;
        file.write_all(&elf_bytes).map_err(AotError::Io)?;
        file.flush().map_err(AotError::Io)?;
    }
    #[cfg(unix)]
    {
        let perms = fs::Permissions::from_mode(0o755);
        fs::set_permissions(&tmp_path, perms).map_err(AotError::Io)?;
    }
    #[cfg(windows)]
    {
        let _ = fs::remove_file(path);
    }
    fs::rename(&tmp_path, path).map_err(AotError::Io)?;

    Ok(report)
}

/// Serializes one or more `f64` arena slices into a flat binary file ready for zero-copy `mmap`
/// by a compiled Rul standalone executable.
///
/// # Errors
/// Returns [`AotError::Io`] if writing the arena file fails.
pub fn write_arena_data_file(
    data_path: impl AsRef<Path>,
    inputs: &[&[f64]],
) -> Result<usize, AotError> {
    let total_elems: usize = inputs.iter().map(|s| s.len()).sum();
    let mut raw = Vec::with_capacity(total_elems * 8);
    for slice in inputs {
        for &val in *slice {
            raw.extend_from_slice(&val.to_le_bytes());
        }
    }
    let mut file = File::create(data_path.as_ref()).map_err(AotError::Io)?;
    file.write_all(&raw).map_err(AotError::Io)?;
    Ok(raw.len())
}

/// Executes a compiled standalone Rul `ELF64` binary as an independent OS process on `data_path`
/// and reads back its 8-byte `f64` scalar output from `stdout`.
///
/// # Errors
/// Returns [`AotError`] if the process fails, contracts are violated, or output is malformed.
pub fn run_compiled_executable(
    exe_path: impl AsRef<Path>,
    data_path: impl AsRef<Path>,
) -> Result<f64, AotError> {
    let exe_ref = exe_path.as_ref();
    let data_ref = data_path.as_ref();
    let mut attempt = 0u32;
    let output = loop {
        match Command::new(exe_ref).arg(data_ref).output() {
            Ok(out) => break out,
            Err(e) if e.raw_os_error() == Some(26) && attempt < 200 => {
                attempt += 1;
                std::thread::sleep(std::time::Duration::from_micros(250));
            }
            Err(e) => return Err(AotError::Io(e)),
        }
    };

    if !output.status.success() {
        match output.status.code() {
            Some(AOT_EXIT_CONTRACT_FAILED) => return Err(AotError::ContractAssertionFailed),
            Some(AOT_EXIT_GATHER_OOB) => return Err(AotError::GatherOutOfBounds),
            other => {
                return Err(AotError::ExecutionFailed(format!(
                    "standalone binary exited with status {other:?}"
                )))
            }
        }
    }

    let bytes: [u8; 8] = output.stdout.as_slice().try_into().map_err(|_e| {
        AotError::ExecutionFailed(format!(
            "expected 8-byte f64 output on stdout, got {} bytes",
            output.stdout.len()
        ))
    })?;
    Ok(f64::from_le_bytes(bytes))
}

/// Executes a compiled standalone structured Rul `ELF64` binary with caller-supplied `stdin_bytes`
/// and returns its raw `stdout` bytes (either the 8-byte scalar bit pattern or the declared output region's bytes).
///
/// Fails closed if the binary exits with a non-zero status or writes any bytes to stdout on a fail-closed exit.
///
/// # Errors
/// Returns [`AotError`] matching exit codes `70..=75`, I/O errors, or unexpected exit status.
pub fn run_compiled_structured_executable(
    exe_path: impl AsRef<Path>,
    stdin_bytes: &[u8],
) -> Result<Vec<u8>, AotError> {
    let exe_ref = exe_path.as_ref();
    let mut attempt = 0u32;
    let mut child = loop {
        match Command::new(exe_ref)
            .stdin(if stdin_bytes.is_empty() {
                Stdio::null()
            } else {
                Stdio::piped()
            })
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
        {
            Ok(child) => break child,
            Err(e) if e.raw_os_error() == Some(26) && attempt < 200 => {
                attempt += 1;
                std::thread::sleep(std::time::Duration::from_micros(250));
            }
            Err(e) => return Err(AotError::Io(e)),
        }
    };

    // Write stdin on a scoped thread while the main thread drains stdout/stderr via
    // `wait_with_output()`, preventing pipe-buffer deadlock when both stdin and stdout exceed 64 KiB
    // (including when an output-only binary never reads stdin).
    let child_stdin = child.stdin.take();
    let (write_res, wait_res) = std::thread::scope(|s| {
        let writer = child_stdin.map(|mut stdin| {
            s.spawn(move || -> Result<(), std::io::Error> {
                if let Err(e) = stdin.write_all(stdin_bytes) {
                    if e.kind() != ErrorKind::BrokenPipe {
                        return Err(e);
                    }
                }
                Ok(())
            })
        });
        let wait_out = child.wait_with_output();
        let write_out = match writer {
            Some(handle) => match handle.join() {
                Ok(res) => res,
                Err(_) => Ok(()),
            },
            None => Ok(()),
        };
        (write_out, wait_out)
    });
    write_res.map_err(AotError::Io)?;
    let output = wait_res.map_err(AotError::Io)?;

    if !output.status.success() {
        if !output.stdout.is_empty() {
            return Err(AotError::ExecutionFailed(format!(
                "standalone binary wrote {} unexpected stdout bytes on fail-closed exit {:?}",
                output.stdout.len(),
                output.status.code()
            )));
        }
        match output.status.code() {
            Some(AOT_EXIT_CONTRACT_FAILED) => return Err(AotError::ContractAssertionFailed),
            Some(AOT_EXIT_GATHER_OOB) => return Err(AotError::GatherOutOfBounds),
            Some(AOT_EXIT_INT_DIV_ERR) => return Err(AotError::IntegerDivisionError),
            Some(AOT_EXIT_CAST_ERR) => return Err(AotError::CastOutOfRange),
            Some(AOT_EXIT_REGION_OOM) => return Err(AotError::RegionAllocationFailed),
            Some(AOT_EXIT_STACK_OVERFLOW) => return Err(AotError::StackOverflow),
            Some(AOT_EXIT_INDIRECT_CALL_OOB) => return Err(AotError::IndirectCallOutOfBounds),
            other => {
                return Err(AotError::ExecutionFailed(format!(
                    "standalone binary exited with status {other:?}"
                )))
            }
        }
    }

    Ok(output.stdout)
}

/// Executes a compiled standalone scalar Rul `ELF64` binary (requiring no arena data file)
/// and reads back its 8-byte scalar output bit-pattern as `f64`.
///
/// # Errors
/// Returns [`AotError`] if the process exits with a fail-closed status (`70..=75`) or I/O fails.
pub fn run_compiled_scalar_executable(exe_path: impl AsRef<Path>) -> Result<f64, AotError> {
    let stdout = run_compiled_structured_executable(exe_path, &[])?;
    let bytes: [u8; 8] = stdout.as_slice().try_into().map_err(|_e| {
        AotError::ExecutionFailed(format!(
            "expected 8-byte scalar output on stdout, got {} bytes",
            stdout.len()
        ))
    })?;
    Ok(f64::from_le_bytes(bytes))
}

/// Captured process output from executing a compiled standalone Rul `ELF64` binary with OS I/O.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AotProcessOutput {
    /// Captured standard output bytes.
    pub stdout: Vec<u8>,
    /// Captured standard error bytes.
    pub stderr: Vec<u8>,
    /// Process exit code (`0..=63`).
    pub exit_code: i32,
}

/// Executes a compiled standalone Rul `ELF64` binary with explicit process arguments,
/// buffered `stdin`, and optional working directory, returning captured `stdout`, `stderr`,
/// and user exit code (`0..=63`), while mapping ISA trap exit codes `70..=76` to typed [`AotError`].
///
/// # Errors
/// Returns [`AotError`] on fail-closed ISA trap codes `70..=76`, signal termination, or I/O errors.
pub fn run_compiled_executable_with_io(
    exe_path: impl AsRef<Path>,
    args: &[Vec<u8>],
    stdin_bytes: &[u8],
    cwd: Option<&Path>,
) -> Result<AotProcessOutput, AotError> {
    let exe_ref = exe_path.as_ref();
    let mut attempt = 0u32;
    let mut child = loop {
        let mut cmd = Command::new(exe_ref);
        for arg in args {
            #[cfg(unix)]
            cmd.arg(OsStr::from_bytes(arg));
            #[cfg(not(unix))]
            cmd.arg(String::from_utf8_lossy(arg).into_owned());
        }
        if let Some(dir) = cwd {
            cmd.current_dir(dir);
        }
        cmd.stdin(if stdin_bytes.is_empty() {
            Stdio::null()
        } else {
            Stdio::piped()
        })
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

        match cmd.spawn() {
            Ok(child) => break child,
            Err(e) if e.raw_os_error() == Some(26) && attempt < 200 => {
                attempt += 1;
                std::thread::sleep(std::time::Duration::from_micros(250));
            }
            Err(e) => return Err(AotError::Io(e)),
        }
    };

    let child_stdin = child.stdin.take();
    let (write_res, wait_res) = std::thread::scope(|s| {
        let writer = child_stdin.map(|mut stdin| {
            s.spawn(move || -> Result<(), std::io::Error> {
                if let Err(e) = stdin.write_all(stdin_bytes) {
                    if e.kind() != ErrorKind::BrokenPipe {
                        return Err(e);
                    }
                }
                Ok(())
            })
        });
        let wait_out = child.wait_with_output();
        let write_out = match writer {
            Some(handle) => match handle.join() {
                Ok(res) => res,
                Err(_) => Ok(()),
            },
            None => Ok(()),
        };
        (write_out, wait_out)
    });
    write_res.map_err(AotError::Io)?;
    let output = wait_res.map_err(AotError::Io)?;

    match output.status.code() {
        Some(code) if (0..=63).contains(&code) => Ok(AotProcessOutput {
            stdout: output.stdout,
            stderr: output.stderr,
            exit_code: code,
        }),
        Some(AOT_EXIT_CONTRACT_FAILED) => Err(AotError::ContractAssertionFailed),
        Some(AOT_EXIT_GATHER_OOB) => Err(AotError::GatherOutOfBounds),
        Some(AOT_EXIT_INT_DIV_ERR) => Err(AotError::IntegerDivisionError),
        Some(AOT_EXIT_CAST_ERR) => Err(AotError::CastOutOfRange),
        Some(AOT_EXIT_REGION_OOM) => Err(AotError::RegionAllocationFailed),
        Some(AOT_EXIT_STACK_OVERFLOW) => Err(AotError::StackOverflow),
        Some(AOT_EXIT_INDIRECT_CALL_OOB) => Err(AotError::IndirectCallOutOfBounds),
        other => Err(AotError::ExecutionFailed(format!(
            "standalone binary exited with status {other:?}"
        ))),
    }
}

const SC_SHARED_CONC_OFF: i32 = 2048;
pub(crate) const SC_VFD_BASE_OFF: i32 = 2056;
pub(crate) const SC_SCRATCH_IO_OFF: i32 = 2064;
pub(crate) const SC_INIT_RSP_OFF: i32 = 2072;
pub(crate) const SC_R15_SAVE_OFF: i32 = 2080;
pub(crate) const SC_SYS_ARG0_OFF: i32 = 2136;
pub(crate) const SC_SYS_ARG1_OFF: i32 = 2144;
pub(crate) const SC_SYS_ARG2_OFF: i32 = 2152;
pub(crate) const SC_SYS_ARG3_OFF: i32 = 2160;
pub(crate) const SC_SYS_ARG4_OFF: i32 = 2168;
const SC_LAST_CHAN_VAL_OFF: i32 = 2184;
const SC_TASK_SELF_OFF: i32 = 2192;
const SC_SYS_STRUCT_OFF: i32 = 2200;

const CHAN_OFF_CLOSED: u8 = 4;
const CHAN_OFF_HEAD: u8 = 8;
const CHAN_OFF_TAIL: u8 = 12;
const CHAN_OFF_COUNT: u8 = 16;
const CHAN_OFF_CAP: u8 = 20;
const CHAN_OFF_NOT_EMPTY_SEQ: u8 = 24;
const CHAN_OFF_NOT_FULL_SEQ: u8 = 28;
const CHAN_OFF_WAKEUP_FD: u8 = 32;
const CHAN_OFF_ELEM_BYTES: u8 = 36;

const TASK_SLOT_BYTES: u64 = 64;
const TASK_STATE_FREE: u8 = 0;
const TASK_STATE_RUNNING: u8 = 1;
const TASK_STATE_JOINING: u8 = 2;
const TASK_STATE_SPAWNING: u8 = 3;
const TASK_OFF_GEN: u8 = 4;
const TASK_OFF_KERNEL_TID: u8 = 8;
const TASK_OFF_PTHREAD_ID: u8 = 8;
const TASK_OFF_RET_VAL: u8 = 16;
const TASK_OFF_STACK_BASE: u8 = 24;
const TASK_OFF_STACK_LEN: u8 = 32;
const TASK_OFF_R15_BASE: u8 = 40;
const TASK_OFF_R15_LEN: u8 = 48;
const TASK_OFF_TRAP_CODE: u8 = 56;

pub(crate) const SC_NET_SCRATCH_OFF: i32 = 2400;
const SC_EPOLL_EVENTS_OFF: i32 = 2432;
const SC_EPOLL_BATCH_MAX: i32 = 64;
pub(crate) const SC_LANDING_IP_OFF: i32 = 3584;
pub(crate) const SC_LANDING_SP_OFF: i32 = 3592;
pub(crate) const SC_STACK_BASE_OFF: i32 = 3600;
pub(crate) const SC_META_BYTES_OFF: i32 = 3608;
pub(crate) const SC_CALLER_PINNED_MASK_OFF: i32 = 3616;
pub(crate) const SC_SHARED_ZERO_ARGC_OFF: i32 = 3624;
pub(crate) const SC_WORKER_SLOT_PTR_OFF: i32 = 3632;
const SC_WIN_TEB_STACK_BASE_OFF: i32 = 3640;
const SC_WIN_TEB_STACK_LIMIT_OFF: i32 = 3648;
pub(crate) const SC_PATH_SCRATCH_OFF: i32 = 4096;
const SC_VFD_TABLE_OFF: i32 = 8192;
const SC_VFD_MAX_FDS: i32 = 1024;
const SC_VFD_KIND_MASK: u8 = 0x0F;
const SC_VFD_KIND_FILE: u8 = 1;
const SC_VFD_KIND_SOCKET: u8 = 2;
const SC_VFD_KIND_EPOLL: u8 = 3;
const SC_VFD_KIND_EVENTFD: u8 = 4;
const SC_VFD_CAN_READ: u8 = 0x10;
const SC_VFD_CAN_WRITE: u8 = 0x20;
const SC_VFD_SOCK_IPV6: u8 = 0x40;
const SC_VFD_SOCK_DGRAM: u8 = 0x80;
const SC_VFD_TAG_CLAIMING: u32 = 0x8000_0000;

const REG_RAX: u8 = 0;
const REG_RCX: u8 = 1;
const REG_RDX: u8 = 2;
const REG_RBX: u8 = 3;
const REG_RSP: u8 = 4;
const REG_RBP: u8 = 5;
const REG_RSI: u8 = 6;
const REG_RDI: u8 = 7;
const REG_R8: u8 = 8;
const REG_R9: u8 = 9;
const REG_R10: u8 = 10;
const REG_R11: u8 = 11;
const REG_R12: u8 = 12;
const REG_R13: u8 = 13;
const REG_R14: u8 = 14;
const REG_R15: u8 = 15;

const SC_ARG_GPRS: [u8; 4] = [REG_RDI, REG_RSI, REG_RDX, REG_RCX];
const SC_CALLEE_SAVED_GPRS: [u8; 6] = [REG_RBX, REG_R12, REG_R13, REG_R8, REG_R9, REG_R10];
const SC_ALL_GPRS_ORDER: [u8; 10] = [
    REG_RDI, REG_RSI, REG_RDX, REG_RCX, REG_RBX, REG_R12, REG_R13, REG_R8, REG_R9, REG_R10,
];
const SC_CALLEE_SAVED_MASK: u16 =
    (1 << 3) | (1 << 12) | (1 << 13) | (1 << 8) | (1 << 9) | (1 << 10);
const SC_CALLER_SAVED_MASK: u16 = (1 << 7) | (1 << 6) | (1 << 2) | (1 << 1);
const SC_ALLOC_GPR_MASK: u16 = SC_CALLER_SAVED_MASK | SC_CALLEE_SAVED_MASK;
const SC_ALLOC_XMM_MASK: u16 = 0xFFFC; // xmm2..=xmm15
const SC_R15_SAVE_GPRS: [u8; 7] = [REG_RBX, REG_R12, REG_R13, REG_R8, REG_R9, REG_R10, REG_R14];

const HOME_NONE: u8 = 0;
const HOME_GPR: u8 = 1;
const HOME_ALIAS_GPR: u8 = 2;
const HOME_XMM: u8 = 3;
const HOME_ALIAS_XMM: u8 = 4;
const HOME_SPILL: u8 = 5;
const HOME_CONST_I64: u8 = 6;
const HOME_CONST_U8: u8 = 7;
const HOME_CONST_F64: u8 = 8;

pub(crate) const FLAG_SCOPE_HAS_RESULT: u8 = 0x10;
const FLAG_BRANCH_FUSE_DIRECT: u8 = 0x20;
const FLAG_BRANCH_FUSE_INV: u8 = 0x40;
const FLAG_FUSED_BY_NEXT1: u8 = 0x80;
const FLAG_FUSED_BY_NEXT2: u8 = 0x08;

#[inline]
const fn encode_elem(elem: ElemType) -> u8 {
    match elem {
        ElemType::F64 => 0,
        ElemType::I64 => 1,
        ElemType::BoolMask => 2,
        ElemType::U8 => 3,
    }
}

#[inline]
const fn decode_elem(elem_flags: u8) -> ElemType {
    match elem_flags & 0x07 {
        0 => ElemType::F64,
        1 => ElemType::I64,
        2 => ElemType::BoolMask,
        _ => ElemType::U8,
    }
}

/// Compact 16-byte per-node analysis and allocation record (4 records per 64-byte cache line).
#[derive(Clone, Copy)]
pub(crate) struct ScNodeInfo {
    pub(crate) last_use: u32,
    pub(crate) outer_loop_header: u32,
    /// `scope_end` for `Block`/`Loop`/`If`, or `next_local_set` (and intrusive list link during scan) for `LocalGet`.
    pub(crate) aux: u32,
    /// Holds `def_loop_depth` during `sc_analyze_unit`, and `home_reg` / `spill_slot` during `sc_emit_unit`.
    pub(crate) home_data: u16,
    /// Low 4 bits = `home_tag` (`0..=8`), bits 4..6 = saturated use count (`0`, `1`, `2+`).
    pub(crate) home_tag_uc: u8,
    /// Low 3 bits = `ElemType`, bits 3..7 = scope/fusion flags.
    pub(crate) elem_flags: u8,
}

impl ScNodeInfo {
    const DEFAULT: Self = Self {
        last_use: 0,
        outer_loop_header: u32::MAX,
        aux: u32::MAX,
        home_data: 0,
        home_tag_uc: HOME_NONE,
        elem_flags: 1, // ElemType::I64
    };

    #[inline]
    pub(crate) const fn elem(self) -> ElemType {
        decode_elem(self.elem_flags)
    }

    #[inline]
    fn set_elem(&mut self, elem: ElemType) {
        self.elem_flags = (self.elem_flags & !0x07) | encode_elem(elem);
    }

    #[inline]
    const fn home_tag(self) -> u8 {
        self.home_tag_uc & 0x0F
    }

    #[inline]
    pub(crate) const fn use_count(self) -> u8 {
        self.home_tag_uc >> 4
    }

    #[inline]
    fn inc_use(&mut self) {
        let uc = self.home_tag_uc >> 4;
        if uc < 2 {
            self.home_tag_uc = (self.home_tag_uc & 0x0F) | ((uc + 1) << 4);
        }
    }

    #[inline]
    fn set_home_tag(&mut self, tag: u8) {
        self.home_tag_uc = (self.home_tag_uc & 0xF0) | (tag & 0x0F);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ScHome {
    None,
    Gpr(u8),
    AliasGpr(u8),
    Xmm(u8),
    AliasXmm(u8),
    Spill(u32),
    ConstI64(i64),
    ConstU8(u8),
    ConstF64(u64),
}

impl ScHome {
    #[inline]
    pub(crate) const fn gpr_reg(self) -> Option<u8> {
        match self {
            Self::Gpr(r) | Self::AliasGpr(r) => Some(r),
            _ => None,
        }
    }

    #[inline]
    pub(crate) const fn xmm_reg(self) -> Option<u8> {
        match self {
            Self::Xmm(x) | Self::AliasXmm(x) => Some(x),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ScLocalHome {
    Unused,
    Gpr(u8),
    Xmm(u8),
    Slot(i32),
}

#[derive(Debug)]
enum AotCtrlKind {
    Block {
        end_node_idx: usize,
    },
    Loop {
        body_start_offset: usize,
        loop_node_idx: usize,
        bounded: bool,
    },
    If {
        end_node_idx: usize,
        false_jump_patch: usize,
        else_end_patch: Option<usize>,
    },
}

#[derive(Debug)]
struct AotCtrlFrame {
    kind: AotCtrlKind,
    end_patches: Vec<usize>,
    table_patches: Vec<(usize, usize)>,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct AotConstSeg {
    pub(crate) offset: u32,
    pub(crate) len: u32,
}

#[derive(Debug, Clone)]
pub(crate) struct AotBrTable {
    pub(crate) default_depth: usize,
    pub(crate) case_depths: Vec<usize>,
}

#[derive(Debug, Clone)]
pub(crate) struct AotCallTable {
    pub(crate) sig: FuncSigInfo,
    pub(crate) func_ids: Vec<usize>,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct AotChanDecl {
    pub(crate) capacity: u32,
    pub(crate) kind: ChanKind,
    pub(crate) elem: ElemType,
    pub(crate) byte_offset: u64,
}

pub(crate) struct AotDispatchTables {
    pub(crate) const_segs: Vec<AotConstSeg>,
    pub(crate) br_tables: Vec<AotBrTable>,
    pub(crate) call_tables: Vec<AotCallTable>,
    pub(crate) chans: [Option<AotChanDecl>; MAX_CHAN_SLOTS],
    pub(crate) task_table_offset: u64,
    pub(crate) shared_trap_code_offset: u64,
    pub(crate) has_task_table: bool,
    pub(crate) total_chan_bytes: u64,
    pub(crate) ffi_meta: FfiMetadata,
    pub(crate) pthread_create_got_id: Option<u16>,
    pub(crate) pthread_join_got_id: Option<u16>,
    pub(crate) shared_lib: bool,
    pub(crate) func_proof_windows: Vec<(u32, u32)>,
}

/// Builds an augmented internal [`FfiMetadata`] for dynamic ELF64 emission that preserves all user
/// `0..M` import indices unchanged, ensures `"libpthread.so.0"` and `"libc.so.6"` appear in
/// `DT_NEEDED` (compatible across both `glibc < 2.34` and `glibc >= 2.34`), and resolves or
/// appends `"pthread_create"` plus either `"pthread_join"` (`use_detach == false`) or
/// `"pthread_detach"` (`use_detach == true`) after user imports `0..M`.
pub(crate) fn build_pthread_augmented_ffi_meta(
    base: &FfiMetadata,
    use_detach: bool,
) -> Result<(FfiMetadata, u16, u16), AotError> {
    let mut libs = base.libs.clone();
    let mut imports = base.imports.clone();

    let ensure_lib = |libs: &mut Vec<String>, name: &str| -> Result<u16, AotError> {
        if let Some(pos) = libs.iter().position(|l| l == name) {
            return u16::try_from(pos)
                .map_err(|_e| AotError::UnsupportedGraph("FFI library index exceeds u16"));
        }
        let idx = u16::try_from(libs.len())
            .map_err(|_e| AotError::UnsupportedGraph("FFI library count exceeds u16"))?;
        libs.push(name.to_owned());
        Ok(idx)
    };

    let libpthread_idx = ensure_lib(&mut libs, "libpthread.so.0")?;
    let _libc_idx = ensure_lib(&mut libs, "libc.so.6")?;

    let ensure_sym =
        |imports: &mut Vec<FfiImport>, sym: &str, arity: u8| -> Result<u16, AotError> {
            if let Some(pos) = imports.iter().position(|imp| imp.sym == sym) {
                return u16::try_from(pos)
                    .map_err(|_e| AotError::UnsupportedGraph("FFI symbol index exceeds u16"));
            }
            let idx = u16::try_from(imports.len())
                .map_err(|_e| AotError::UnsupportedGraph("FFI import count exceeds u16"))?;
            imports.push(FfiImport {
                lib_idx: libpthread_idx,
                sym: sym.to_owned(),
                arity,
                params: [FfiParamKind::I64; MAX_FFI_ARITY],
                ret: FfiRetKind::I64,
                import_flags: FFI_IMPORT_WORKER_SAFE,
            });
            Ok(idx)
        };

    let pt_create_id = ensure_sym(&mut imports, "pthread_create", 4)?;
    let second_sym = if use_detach {
        "pthread_detach"
    } else {
        "pthread_join"
    };
    let second_arity = if use_detach { 1 } else { 2 };
    let pt_second_id = ensure_sym(&mut imports, second_sym, second_arity)?;

    Ok((FfiMetadata { libs, imports }, pt_create_id, pt_second_id))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RuntimeStubKind {
    SysClose = 0,
    SysEpollCtl = 1,
    ChanSendRegion = 2,
    ChanTrySendRegion = 3,
    ChanRecvRegion = 4,
    ChanTryRecvRegion = 5,
    ChanBindEventfd = 6,
    ChanClose = 7,
    RegionNew = 8,
    RegionGrow = 9,
    RegionFree = 10,
    SysRead = 11,
    SysWrite = 12,
    SysSetsockopt = 13,
    ExitOob71 = 14,
}

const RUNTIME_STUB_COUNT: usize = 15;

struct AotPatchLists {
    call_patches: Vec<(usize, usize)>,
    call_table_patches: Vec<(usize, usize)>,
    rodata_patches: Vec<(usize, u32)>,
    worker_trampoline_patches: Vec<usize>,
    stub_patches: Vec<(usize, RuntimeStubKind)>,
    got_patches: Vec<(usize, u16)>,
}

fn emit_call_runtime_stub(out: &mut Vec<u8>, patches: &mut AotPatchLists, kind: RuntimeStubKind) {
    out.extend_from_slice(&[0xE8, 0x00, 0x00, 0x00, 0x00]); // call rel32
    patches.stub_patches.push((out.len() - 4, kind));
}

#[derive(Clone, Copy)]
pub(crate) struct ScProgramFlags {
    pub(crate) func_mode: bool,
    pub(crate) has_any_sys_op: bool,
    pub(crate) has_any_chan_op: bool,
    pub(crate) has_chan_bind_eventfd: bool,
    pub(crate) has_any_task_op: bool,
    pub(crate) has_task_spawn_or_join: bool,
    pub(crate) has_any_ffi_op: bool,
    pub(crate) needs_path_scratch: bool,
    pub(crate) needs_vfd_table: bool,
}

pub(crate) struct ScProgramScan {
    pub(crate) flags: ScProgramFlags,
    pub(crate) func_spans: Vec<(usize, usize, usize, bool)>,
}

impl ScProgramFlags {
    pub(crate) fn scan_program(program: &RulProgram) -> Result<ScProgramScan, AotError> {
        let mut func_mode = false;
        let mut has_any_sys_op = false;
        let mut has_any_chan_op = false;
        let mut has_chan_bind_eventfd = false;
        let mut has_any_task_op = false;
        let mut has_task_spawn_or_join = false;
        let mut has_any_ffi_op = !program.ffi_meta.is_empty();
        let mut needs_path_scratch = false;
        let mut needs_vfd_table = false;

        let mut func_spans: Vec<(usize, usize, usize, bool)> = Vec::new();
        let mut depth = 0usize;
        let mut cur_func_id = 0usize;
        let mut cur_func_start = 0usize;
        let mut cur_is_columnar = false;

        for (idx, node) in program.nodes.iter().enumerate() {
            let op = node.opcode;
            match op {
                Opcode::Func => {
                    func_mode = true;
                    if depth == 0 {
                        cur_func_id = node.in_a as usize;
                        cur_func_start = idx;
                        cur_is_columnar = false;
                    }
                    depth += 1;
                }
                Opcode::Block | Opcode::Loop | Opcode::If => {
                    if func_mode {
                        depth += 1;
                    }
                }
                Opcode::End => {
                    if func_mode {
                        depth = depth.saturating_sub(1);
                        if depth == 0 {
                            func_spans.push((cur_func_id, cur_func_start, idx, cur_is_columnar));
                        }
                    }
                }
                Opcode::RegionColumn | Opcode::RegionColumnStore => {
                    cur_is_columnar = true;
                }
                _ => {}
            }
            if op.is_sys_op() {
                has_any_sys_op = true;
                if op.needs_path_scratch() {
                    needs_path_scratch = true;
                }
                if op.allocates_vfd() {
                    needs_vfd_table = true;
                }
            }
            if op.is_chan_op() {
                has_any_chan_op = true;
                if op == Opcode::ChanBindEventfd {
                    has_chan_bind_eventfd = true;
                }
            }
            if op.is_task_op() {
                has_any_task_op = true;
                if matches!(op, Opcode::TaskSpawn | Opcode::TaskJoin) {
                    has_task_spawn_or_join = true;
                }
            }
            if op.is_ffi_op() {
                has_any_ffi_op = true;
            }
        }
        if func_mode && depth != 0 {
            return Err(AotError::UnsupportedGraph("unclosed Func scope in AOT"));
        }
        if !func_mode {
            func_mode = program
                .proofs
                .iter()
                .any(|proof| proof.rule_kind == ProofRuleKind::FuncSig);
        }
        Ok(ScProgramScan {
            flags: Self {
                func_mode,
                has_any_sys_op,
                has_any_chan_op,
                has_chan_bind_eventfd,
                has_any_task_op,
                has_task_spawn_or_join,
                has_any_ffi_op,
                needs_path_scratch,
                needs_vfd_table,
            },
            func_spans,
        })
    }
}

pub(crate) struct ScUnitScratch {
    has_any_sys_op: bool,
    has_any_chan_op: bool,
    has_chan_bind_eventfd: bool,
    has_any_task_op: bool,
    has_any_ffi_op: bool,
    needs_path_scratch: bool,
    needs_vfd_table: bool,
    pub(crate) nodes: Vec<ScNodeInfo>,
    pub(crate) barrier_positions: Vec<u32>,
    pub(crate) has_any_loop: bool,
    local_get_head: [u32; 64],
    loop_stack: Vec<u32>,
    ctrl_scan: Vec<(Opcode, u32)>,
    pub(crate) spill_expire_head: Vec<u32>,
    pub(crate) spill_entries: Vec<(u32, u32)>,
    pub(crate) free_spill_slots: Vec<u32>,
    ctrl_stack: Vec<AotCtrlFrame>,
    epilogue_patches: Vec<usize>,
    fn_body: Vec<u8>,
}

impl ScUnitScratch {
    pub(crate) fn new(flags: ScProgramFlags) -> Self {
        Self {
            has_any_sys_op: flags.has_any_sys_op,
            has_any_chan_op: flags.has_any_chan_op,
            has_chan_bind_eventfd: flags.has_chan_bind_eventfd,
            has_any_task_op: flags.has_any_task_op,
            has_any_ffi_op: flags.has_any_ffi_op,
            needs_path_scratch: flags.needs_path_scratch,
            needs_vfd_table: flags.needs_vfd_table,
            nodes: Vec::new(),
            barrier_positions: Vec::new(),
            has_any_loop: false,
            local_get_head: [u32::MAX; 64],
            loop_stack: Vec::new(),
            ctrl_scan: Vec::new(),
            spill_expire_head: Vec::new(),
            spill_entries: Vec::new(),
            free_spill_slots: Vec::new(),
            ctrl_stack: Vec::new(),
            epilogue_patches: Vec::new(),
            fn_body: Vec::new(),
        }
    }

    pub(crate) fn configure(&mut self, flags: ScProgramFlags) {
        self.has_any_sys_op = flags.has_any_sys_op;
        self.has_any_chan_op = flags.has_any_chan_op;
        self.has_chan_bind_eventfd = flags.has_chan_bind_eventfd;
        self.has_any_task_op = flags.has_any_task_op;
        self.has_any_ffi_op = flags.has_any_ffi_op;
        self.needs_path_scratch = flags.needs_path_scratch;
        self.needs_vfd_table = flags.needs_vfd_table;
    }

    fn reset_for_unit(&mut self, len: usize) {
        self.nodes.clear();
        self.nodes.resize(len, ScNodeInfo::DEFAULT);
        self.barrier_positions.clear();
        self.has_any_loop = false;
        self.local_get_head = [u32::MAX; 64];
        self.loop_stack.clear();
        self.ctrl_scan.clear();
        self.spill_expire_head.clear();
        self.spill_entries.clear();
        self.free_spill_slots.clear();
        self.ctrl_stack.clear();
        self.epilogue_patches.clear();
    }

    #[inline]
    pub(crate) fn get_home(&self, v: usize, unit_nodes: &[crate::bytecode::NodeFrame]) -> ScHome {
        let Some(info) = self.nodes.get(v) else {
            return ScHome::None;
        };
        match info.home_tag() {
            HOME_GPR => ScHome::Gpr(info.home_data as u8),
            HOME_ALIAS_GPR => ScHome::AliasGpr(info.home_data as u8),
            HOME_XMM => ScHome::Xmm(info.home_data as u8),
            HOME_ALIAS_XMM => ScHome::AliasXmm(info.home_data as u8),
            HOME_SPILL => ScHome::Spill(u32::from(info.home_data)),
            HOME_CONST_I64 => unit_nodes.get(v).map_or(ScHome::ConstI64(0), |f| {
                ScHome::ConstI64(f.decode_const_i64())
            }),
            HOME_CONST_U8 => ScHome::ConstU8(info.home_data as u8),
            HOME_CONST_F64 => unit_nodes.get(v).map_or(ScHome::ConstF64(0), |f| {
                ScHome::ConstF64(f.decode_const_f64().to_bits())
            }),
            _ => ScHome::None,
        }
    }

    #[inline]
    pub(crate) fn set_home(&mut self, v: usize, home: ScHome) -> Result<(), AotError> {
        let Some(info) = self.nodes.get_mut(v) else {
            return Ok(());
        };
        match home {
            ScHome::None => {
                info.set_home_tag(HOME_NONE);
            }
            ScHome::Gpr(r) => {
                info.set_home_tag(HOME_GPR);
                info.home_data = u16::from(r);
            }
            ScHome::AliasGpr(r) => {
                info.set_home_tag(HOME_ALIAS_GPR);
                info.home_data = u16::from(r);
            }
            ScHome::Xmm(x) => {
                info.set_home_tag(HOME_XMM);
                info.home_data = u16::from(x);
            }
            ScHome::AliasXmm(x) => {
                info.set_home_tag(HOME_ALIAS_XMM);
                info.home_data = u16::from(x);
            }
            ScHome::Spill(s) => {
                let spill_idx = u16::try_from(s)
                    .map_err(|_e| AotError::UnsupportedGraph("spill slot index overflow"))?;
                info.set_home_tag(HOME_SPILL);
                info.home_data = spill_idx;
            }
            ScHome::ConstI64(_) => {
                info.set_home_tag(HOME_CONST_I64);
            }
            ScHome::ConstU8(b) => {
                info.set_home_tag(HOME_CONST_U8);
                info.home_data = u16::from(b);
            }
            ScHome::ConstF64(_) => {
                info.set_home_tag(HOME_CONST_F64);
            }
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn node_elem(&self, v: usize) -> ElemType {
        self.nodes.get(v).map_or(ElemType::I64, |n| n.elem())
    }

    #[inline]
    pub(crate) fn eff_last_use(&self, v: usize) -> usize {
        let Some(info) = self.nodes.get(v) else {
            return 0;
        };
        let lu = info.last_use as usize;
        if !self.has_any_loop || info.outer_loop_header == u32::MAX {
            lu
        } else {
            let lend = self
                .nodes
                .get(info.outer_loop_header as usize)
                .map_or(0, |h| h.aux as usize);
            lu.max(lend)
        }
    }

    #[inline]
    pub(crate) fn spans_barrier(&self, start_idx: usize, end_idx: usize) -> bool {
        if self.barrier_positions.is_empty() || end_idx <= start_idx.saturating_add(1) {
            return false;
        }
        let s = u32::try_from(start_idx).unwrap_or(u32::MAX);
        let e = u32::try_from(end_idx).unwrap_or(u32::MAX);
        let pos = self.barrier_positions.partition_point(|&b| b <= s);
        self.barrier_positions.get(pos).is_some_and(|&b| b < e)
    }

    #[inline]
    pub(crate) fn is_branch_fused(&self, branch_idx: usize) -> Option<(usize, bool)> {
        let flags = self.nodes.get(branch_idx)?.elem_flags;
        if (flags & FLAG_BRANCH_FUSE_DIRECT) != 0 {
            let c = branch_idx.checked_sub(1)?;
            if self.nodes.get(c)?.use_count() == 1 {
                return Some((c, false));
            }
        } else if (flags & FLAG_BRANCH_FUSE_INV) != 0 {
            let c = branch_idx.checked_sub(2)?;
            if self.nodes.get(c)?.use_count() == 1
                && self.nodes.get(c.saturating_add(1))?.use_count() == 1
            {
                return Some((c, true));
            }
        }
        None
    }

    #[inline]
    pub(crate) fn is_node_fused_out(&self, idx: usize) -> bool {
        let Some(info) = self.nodes.get(idx) else {
            return false;
        };
        if (info.elem_flags & FLAG_FUSED_BY_NEXT1) != 0 {
            self.is_branch_fused(idx.saturating_add(1)).is_some()
        } else if (info.elem_flags & FLAG_FUSED_BY_NEXT2) != 0 {
            self.is_branch_fused(idx.saturating_add(2)).is_some()
        } else {
            false
        }
    }
}

struct ScalarElfLayout {
    elf: Vec<u8>,
    code_offset: usize,
    text_end_offset: usize,
    rodata_segment: Option<(u64, u64)>,
    headers_written: bool,
    avx2_vectorized: bool,
}

pub(crate) fn compile_structured_to_elf64_bytes(
    program: &RulProgram,
    summary: &VerifiedSummary,
    verify_ns: u64,
    t_cg: Instant,
) -> Result<(Vec<u8>, AotCompileReport), AotError> {
    if !program.arenas.is_empty() {
        return Err(AotError::UnsupportedGraph(
            "structured control-flow AOT requires scalar-only programs without columnar arenas",
        ));
    }
    let scan = ScProgramFlags::scan_program(program)?;
    let flags = scan.flags;
    if !flags.func_mode && program.nodes.len() > 65_536 {
        return Err(AotError::UnsupportedGraph(
            "structured control-flow AOT exceeds 65,536-node stack frame limit",
        ));
    }
    if program.nodes.get(program.output_node as usize).is_none() {
        return Err(AotError::UnsupportedGraph("invalid output node index"));
    }
    if summary.output_shape != ValueShape::Scalar {
        return Err(AotError::UnsupportedGraph(
            "structured control-flow AOT requires scalar output_node",
        ));
    }

    let ScalarElfLayout {
        mut elf,
        code_offset,
        text_end_offset,
        rodata_segment,
        headers_written,
        avx2_vectorized,
    } = emit_x86_64_scalar_control_flow(program, flags, &scan.func_spans, None, None)?;
    let total_elf_size = elf.len();
    let machine_code_bytes = text_end_offset.saturating_sub(code_offset);
    if !headers_written {
        let mut hdr = Vec::with_capacity(code_offset);
        write_elf64_headers_ex(
            &mut hdr,
            code_offset,
            text_end_offset as u64,
            rodata_segment,
        );
        if let Some(dst) = elf.get_mut(..code_offset) {
            dst.copy_from_slice(&hdr);
        }
    }

    let codegen_ns = u64::try_from(t_cg.elapsed().as_nanos()).unwrap_or(u64::MAX);
    let report = AotCompileReport {
        target: AotTarget::X86_64Linux,
        elf_bytes: total_elf_size,
        machine_code_bytes,
        simd_vectorized: avx2_vectorized,
        avx2_vectorized,
        verify_ns,
        codegen_ns,
        total_compile_ns: verify_ns.saturating_add(codegen_ns),
    };
    Ok((elf, report))
}

fn compile_structured_to_pe64_bytes(
    program: &RulProgram,
    summary: &VerifiedSummary,
    verify_ns: u64,
    t_cg: Instant,
) -> Result<(Vec<u8>, AotCompileReport), AotError> {
    if !program.arenas.is_empty() {
        return Err(AotError::UnsupportedGraph(
            "structured control-flow AOT requires scalar-only programs without columnar arenas",
        ));
    }
    let scan = ScProgramFlags::scan_program(program)?;
    let flags = scan.flags;
    if !flags.func_mode && program.nodes.len() > 65_536 {
        return Err(AotError::UnsupportedGraph(
            "structured control-flow AOT exceeds 65,536-node stack frame limit",
        ));
    }
    if program.nodes.get(program.output_node as usize).is_none() {
        return Err(AotError::UnsupportedGraph("invalid output node index"));
    }
    if summary.output_shape != ValueShape::Scalar {
        return Err(AotError::UnsupportedGraph(
            "structured control-flow AOT requires scalar output_node",
        ));
    }
    let _win_guard = WinEmitGuard::enter(true);
    let ScalarElfLayout {
        elf,
        code_offset,
        text_end_offset,
        rodata_segment: _,
        headers_written: _,
        avx2_vectorized,
    } = emit_x86_64_scalar_control_flow(program, flags, &scan.func_spans, None, None)?;

    let machine_code_bytes = text_end_offset.saturating_sub(code_offset);
    let codegen_ns = u64::try_from(t_cg.elapsed().as_nanos()).unwrap_or(u64::MAX);
    let report = AotCompileReport {
        target: AotTarget::X86_64Windows,
        elf_bytes: elf.len(),
        machine_code_bytes,
        simd_vectorized: avx2_vectorized,
        avx2_vectorized,
        verify_ns,
        codegen_ns,
        total_compile_ns: verify_ns.saturating_add(codegen_ns),
    };
    Ok((elf, report))
}

#[inline]
const fn sc_rex(w: bool, r: u8, x: u8, b: u8) -> u8 {
    0x40 | ((w as u8) << 3) | (((r >> 3) & 1) << 2) | (((x >> 3) & 1) << 1) | ((b >> 3) & 1)
}

fn emit_push_gpr(code: &mut Vec<u8>, reg: u8) {
    if reg >= 8 {
        code.push(0x41);
    }
    code.push(0x50 + (reg & 7));
}

fn emit_pop_gpr(code: &mut Vec<u8>, reg: u8) {
    if reg >= 8 {
        code.push(0x41);
    }
    code.push(0x58 + (reg & 7));
}

fn emit_mov_gpr_gpr(code: &mut Vec<u8>, dst: u8, src: u8) {
    if dst == src {
        return;
    }
    code.extend_from_slice(&[
        sc_rex(true, src, 0, dst),
        0x89,
        0xC0 | ((src & 7) << 3) | (dst & 7),
    ]);
}

/// Emits `mov dst32, src32`, zero-extending the lower 32 bits into `dst64` even when `dst == src`.
fn emit_mov_gpr32_gpr32(code: &mut Vec<u8>, dst: u8, src: u8) {
    if dst >= 8 || src >= 8 {
        code.push(sc_rex(false, src, 0, dst));
    }
    code.extend_from_slice(&[0x89, 0xC0 | ((src & 7) << 3) | (dst & 7)]);
}

fn emit_mov_gpr_imm64(code: &mut Vec<u8>, dst: u8, val: u64) {
    if val == 0 {
        if dst >= 8 {
            code.push(sc_rex(false, dst, 0, dst));
        }
        code.extend_from_slice(&[0x31, 0xC0 | ((dst & 7) << 3) | (dst & 7)]);
    } else if let Ok(v32) = u32::try_from(val) {
        if dst >= 8 {
            code.push(0x41);
        }
        code.push(0xB8 + (dst & 7));
        code.extend_from_slice(&v32.to_le_bytes());
    } else {
        #[expect(
            clippy::cast_possible_wrap,
            reason = "checking if 64-bit bit pattern fits in sign-extended imm32"
        )]
        let signed = val as i64;
        if let Ok(s32) = i32::try_from(signed) {
            code.extend_from_slice(&[sc_rex(true, 0, 0, dst), 0xC7, 0xC0 | (dst & 7)]);
            code.extend_from_slice(&s32.to_le_bytes());
        } else {
            emit_movabs_reg(code, dst, val);
        }
    }
}

fn emit_movabs_reg(code: &mut Vec<u8>, reg: u8, val: u64) {
    let rex = 0x48 | if reg >= 8 { 0x01 } else { 0 };
    code.push(rex);
    code.push(0xB8 + (reg & 7));
    code.extend_from_slice(&val.to_le_bytes());
}

fn emit_rbp_disp_modrm(code: &mut Vec<u8>, reg_field: u8, disp: i32) {
    if let Ok(d8) = i8::try_from(disp) {
        code.push(0x45 | ((reg_field & 7) << 3));
        code.push(d8.to_ne_bytes()[0]);
    } else {
        code.push(0x85 | ((reg_field & 7) << 3));
        code.extend_from_slice(&disp.to_le_bytes());
    }
}

fn emit_load_gpr_rbp(code: &mut Vec<u8>, dst: u8, disp: i32) {
    code.extend_from_slice(&[sc_rex(true, dst, 0, REG_RBP), 0x8B]);
    emit_rbp_disp_modrm(code, dst, disp);
}

fn emit_load_gpr32_rbp(code: &mut Vec<u8>, dst: u8, disp: i32) {
    if dst >= 8 {
        code.push(sc_rex(false, dst, 0, REG_RBP));
    }
    code.push(0x8B);
    emit_rbp_disp_modrm(code, dst, disp);
}

fn emit_store_rbp_gpr(code: &mut Vec<u8>, disp: i32, src: u8) {
    code.extend_from_slice(&[sc_rex(true, src, 0, REG_RBP), 0x89]);
    emit_rbp_disp_modrm(code, src, disp);
}

fn emit_load_xmm_rbp(code: &mut Vec<u8>, xmm: u8, disp: i32) {
    code.push(0xF2);
    if xmm >= 8 {
        code.push(sc_rex(false, xmm, 0, REG_RBP));
    }
    code.extend_from_slice(&[0x0F, 0x10]);
    emit_rbp_disp_modrm(code, xmm, disp);
}

fn emit_store_rbp_xmm(code: &mut Vec<u8>, disp: i32, xmm: u8) {
    code.push(0xF2);
    if xmm >= 8 {
        code.push(sc_rex(false, xmm, 0, REG_RBP));
    }
    code.extend_from_slice(&[0x0F, 0x11]);
    emit_rbp_disp_modrm(code, xmm, disp);
}

fn emit_mov_xmm_xmm(code: &mut Vec<u8>, dst: u8, src: u8) {
    if dst == src {
        return;
    }
    if dst >= 8 || src >= 8 {
        code.push(sc_rex(false, dst, 0, src));
    }
    // movaps dst, src (whole 128-bit reg rename move, no partial-reg dependency)
    code.extend_from_slice(&[0x0F, 0x28, 0xC0 | ((dst & 7) << 3) | (src & 7)]);
}

fn emit_movq_xmm_gpr(code: &mut Vec<u8>, xmm: u8, gpr: u8) {
    code.extend_from_slice(&[
        0x66,
        sc_rex(true, xmm, 0, gpr),
        0x0F,
        0x6E,
        0xC0 | ((xmm & 7) << 3) | (gpr & 7),
    ]);
}

fn emit_movq_gpr_xmm(code: &mut Vec<u8>, gpr: u8, xmm: u8) {
    code.extend_from_slice(&[
        0x66,
        sc_rex(true, xmm, 0, gpr),
        0x0F,
        0x7E,
        0xC0 | ((xmm & 7) << 3) | (gpr & 7),
    ]);
}

fn emit_movzx_gpr32_gpr8(code: &mut Vec<u8>, dst: u8, src: u8) {
    // Always emit REX so `src` 4..7 addresses `spl/bpl/sil/dil` instead of `ah/ch/dh/bh`.
    code.extend_from_slice(&[
        sc_rex(false, dst, 0, src),
        0x0F,
        0xB6,
        0xC0 | ((dst & 7) << 3) | (src & 7),
    ]);
}

fn emit_alu64_rr(code: &mut Vec<u8>, op: u8, dst: u8, src: u8) {
    // `op` in {0x03 add, 0x2B sub, 0x23 and, 0x0B or, 0x33 xor, 0x3B cmp} (reg=dst, rm=src)
    code.extend_from_slice(&[
        sc_rex(true, dst, 0, src),
        op,
        0xC0 | ((dst & 7) << 3) | (src & 7),
    ]);
}

fn emit_alu64_rm_rbp(code: &mut Vec<u8>, op: u8, dst: u8, disp: i32) {
    code.extend_from_slice(&[sc_rex(true, dst, 0, REG_RBP), op]);
    emit_rbp_disp_modrm(code, dst, disp);
}

#[inline]
fn emit_alu64_ri(code: &mut Vec<u8>, ext: u8, dst: u8, imm: i64) {
    // `ext`: 0=add, 1=or, 4=and, 5=sub, 6=xor, 7=cmp
    if let Ok(i8v) = i8::try_from(imm) {
        code.extend_from_slice(&[
            sc_rex(true, 0, 0, dst),
            0x83,
            0xC0 | (ext << 3) | (dst & 7),
            i8v.to_ne_bytes()[0],
        ]);
    } else if let Ok(i32v) = i32::try_from(imm) {
        code.extend_from_slice(&[sc_rex(true, 0, 0, dst), 0x81, 0xC0 | (ext << 3) | (dst & 7)]);
        code.extend_from_slice(&i32v.to_le_bytes());
    } else {
        #[expect(
            clippy::cast_sign_loss,
            reason = "two's-complement 64-bit immediate materialization"
        )]
        emit_mov_gpr_imm64(code, REG_R11, imm as u64);
        let op = match ext {
            0 => 0x03,
            1 => 0x0B,
            4 => 0x23,
            5 => 0x2B,
            6 => 0x33,
            _ => 0x3B,
        };
        emit_alu64_rr(code, op, dst, REG_R11);
    }
}

fn emit_alu32_rr(code: &mut Vec<u8>, op: u8, dst: u8, src: u8) {
    if dst >= 8 || src >= 8 {
        code.push(sc_rex(false, dst, 0, src));
    }
    code.extend_from_slice(&[op, 0xC0 | ((dst & 7) << 3) | (src & 7)]);
}

fn emit_alu32_rm_rbp(code: &mut Vec<u8>, op: u8, dst: u8, disp: i32) {
    if dst >= 8 {
        code.push(sc_rex(false, dst, 0, REG_RBP));
    }
    code.push(op);
    emit_rbp_disp_modrm(code, dst, disp);
}

fn emit_alu32_ri(code: &mut Vec<u8>, ext: u8, dst: u8, imm: i32) {
    if dst >= 8 {
        code.push(sc_rex(false, 0, 0, dst));
    }
    if let Ok(i8v) = i8::try_from(imm) {
        code.extend_from_slice(&[0x83, 0xC0 | (ext << 3) | (dst & 7), i8v.to_ne_bytes()[0]]);
    } else {
        code.extend_from_slice(&[0x81, 0xC0 | (ext << 3) | (dst & 7)]);
        code.extend_from_slice(&imm.to_le_bytes());
    }
}

fn emit_imul64_rr(code: &mut Vec<u8>, dst: u8, src: u8) {
    code.extend_from_slice(&[
        sc_rex(true, dst, 0, src),
        0x0F,
        0xAF,
        0xC0 | ((dst & 7) << 3) | (src & 7),
    ]);
}

fn emit_imul64_rm_rbp(code: &mut Vec<u8>, dst: u8, disp: i32) {
    code.extend_from_slice(&[sc_rex(true, dst, 0, REG_RBP), 0x0F, 0xAF]);
    emit_rbp_disp_modrm(code, dst, disp);
}

fn emit_imul64_rri(code: &mut Vec<u8>, dst: u8, src: u8, imm: i32) {
    if let Ok(i8v) = i8::try_from(imm) {
        code.extend_from_slice(&[
            sc_rex(true, dst, 0, src),
            0x6B,
            0xC0 | ((dst & 7) << 3) | (src & 7),
            i8v.to_ne_bytes()[0],
        ]);
    } else {
        code.extend_from_slice(&[
            sc_rex(true, dst, 0, src),
            0x69,
            0xC0 | ((dst & 7) << 3) | (src & 7),
        ]);
        code.extend_from_slice(&imm.to_le_bytes());
    }
}

fn emit_lea_reg_disp(code: &mut Vec<u8>, dst: u8, base: u8, disp: i32) {
    if disp == 0 {
        emit_mov_gpr_gpr(code, dst, base);
        return;
    }
    code.extend_from_slice(&[sc_rex(true, dst, 0, base), 0x8D]);
    if let Ok(d8) = i8::try_from(disp) {
        code.push(0x40 | ((dst & 7) << 3) | (base & 7));
        if (base & 7) == 4 {
            code.push(0x24);
        }
        code.push(d8.to_ne_bytes()[0]);
    } else {
        code.push(0x80 | ((dst & 7) << 3) | (base & 7));
        if (base & 7) == 4 {
            code.push(0x24);
        }
        code.extend_from_slice(&disp.to_le_bytes());
    }
}

fn emit_lea_reg_plus_reg(code: &mut Vec<u8>, dst: u8, a: u8, b: u8) {
    // Neither `a` nor `b` is `rsp (4)`; if `a` is `r13` (`a & 7 == 5`), swap so base has disp0.
    let (base, index) = if (a & 7) == 5 && (b & 7) != 5 {
        (b, a)
    } else {
        (a, b)
    };
    code.extend_from_slice(&[sc_rex(true, dst, index, base), 0x8D]);
    if (base & 7) == 5 {
        code.push(0x44 | ((dst & 7) << 3));
        code.push(((index & 7) << 3) | (base & 7));
        code.push(0x00);
    } else {
        code.push(0x04 | ((dst & 7) << 3));
        code.push(((index & 7) << 3) | (base & 7));
    }
}

fn emit_shift64_ri(code: &mut Vec<u8>, ext: u8, dst: u8, count: u8) {
    let c = count & 63;
    if c == 0 {
        return;
    }
    code.extend_from_slice(&[
        sc_rex(true, 0, 0, dst),
        0xC1,
        0xC0 | (ext << 3) | (dst & 7),
        c,
    ]);
}

fn emit_shift32_ri(code: &mut Vec<u8>, ext: u8, dst: u8, count: u8) {
    let c = count & 31;
    if c == 0 {
        return;
    }
    if dst >= 8 {
        code.push(sc_rex(false, 0, 0, dst));
    }
    code.extend_from_slice(&[0xC1, 0xC0 | (ext << 3) | (dst & 7), c]);
}

fn emit_sse2_sd_rr(code: &mut Vec<u8>, op: u8, dst: u8, src: u8) {
    code.push(0xF2);
    if dst >= 8 || src >= 8 {
        code.push(sc_rex(false, dst, 0, src));
    }
    code.extend_from_slice(&[0x0F, op, 0xC0 | ((dst & 7) << 3) | (src & 7)]);
}

fn emit_sse2_sd_rm_rbp(code: &mut Vec<u8>, op: u8, dst: u8, disp: i32) {
    code.push(0xF2);
    if dst >= 8 {
        code.push(sc_rex(false, dst, 0, REG_RBP));
    }
    code.extend_from_slice(&[0x0F, op]);
    emit_rbp_disp_modrm(code, dst, disp);
}

fn emit_roundsd_rr(code: &mut Vec<u8>, dst: u8, src: u8, mode: u8) {
    code.push(0x66);
    if dst >= 8 || src >= 8 {
        code.push(sc_rex(false, dst, 0, src));
    }
    code.extend_from_slice(&[0x0F, 0x3A, 0x0B, 0xC0 | ((dst & 7) << 3) | (src & 7), mode]);
}

fn emit_vex_fma213_xmm_rr(code: &mut Vec<u8>, dst: u8, src1: u8, src2: u8) {
    let r_inv = if (dst & 8) == 0 { 0x80 } else { 0x00 };
    let b_inv = if (src2 & 8) == 0 { 0x20 } else { 0x00 };
    let byte1 = r_inv | 0x40 | b_inv | 0x02;
    let vvvv_inv = (!src1) & 0x0F;
    let byte2 = 0x80 | (vvvv_inv << 3) | 0x01;
    let modrm = 0xC0 | ((dst & 7) << 3) | (src2 & 7);
    code.extend_from_slice(&[0xC4, byte1, byte2, 0xA9, modrm]);
}

fn emit_load_reg_r15(code: &mut Vec<u8>, reg: u8, disp: i32) {
    let rex = 0x49 | if reg >= 8 { 0x04 } else { 0 };
    if let Ok(d8) = i8::try_from(disp) {
        let modrm = 0x47 | ((reg & 7) << 3);
        code.extend_from_slice(&[rex, 0x8B, modrm, d8.to_ne_bytes()[0]]);
    } else {
        let modrm = 0x87 | ((reg & 7) << 3);
        code.extend_from_slice(&[rex, 0x8B, modrm]);
        code.extend_from_slice(&disp.to_le_bytes());
    }
}

fn emit_store_r15_reg(code: &mut Vec<u8>, reg: u8, disp: i32) {
    let rex = 0x49 | if reg >= 8 { 0x04 } else { 0 };
    if let Ok(d8) = i8::try_from(disp) {
        let modrm = 0x47 | ((reg & 7) << 3);
        code.extend_from_slice(&[rex, 0x89, modrm, d8.to_ne_bytes()[0]]);
    } else {
        let modrm = 0x87 | ((reg & 7) << 3);
        code.extend_from_slice(&[rex, 0x89, modrm]);
        code.extend_from_slice(&disp.to_le_bytes());
    }
}

fn emit_cmp_reg_r15(code: &mut Vec<u8>, reg: u8, disp: i32) {
    let rex = 0x49 | if reg >= 8 { 0x04 } else { 0 };
    if let Ok(d8) = i8::try_from(disp) {
        let modrm = 0x47 | ((reg & 7) << 3);
        code.extend_from_slice(&[rex, 0x3B, modrm, d8.to_ne_bytes()[0]]);
    } else {
        let modrm = 0x87 | ((reg & 7) << 3);
        code.extend_from_slice(&[rex, 0x3B, modrm]);
        code.extend_from_slice(&disp.to_le_bytes());
    }
}

fn emit_sc_save_callee_to_r15(code: &mut Vec<u8>) {
    for (k, &reg) in SC_R15_SAVE_GPRS.iter().enumerate() {
        let off = SC_R15_SAVE_OFF.saturating_add(i32::try_from(k).unwrap_or(0).saturating_mul(8));
        emit_store_r15_reg(code, reg, off);
    }
}

fn emit_sc_restore_callee_from_r15(code: &mut Vec<u8>) {
    for (k, &reg) in SC_R15_SAVE_GPRS.iter().enumerate() {
        let off = SC_R15_SAVE_OFF.saturating_add(i32::try_from(k).unwrap_or(0).saturating_mul(8));
        emit_load_reg_r15(code, reg, off);
    }
}

/// Resolves up to 4 simultaneous GPR-to-GPR moves `(dst, src)` with distinct `dst`s,
/// using `rax` as cycle-breaking temporary. Neither `dst` nor `src` may be `rax`.
fn emit_parallel_gpr_moves(code: &mut Vec<u8>, pairs: &[(u8, u8)]) {
    let mut pending: [(u8, u8); 4] = [(0, 0); 4];
    let mut len = 0usize;
    for &(d, s) in pairs {
        if d != s {
            if let Some(slot) = pending.get_mut(len) {
                *slot = (d, s);
                len += 1;
            }
        }
    }
    while len > 0 {
        let mut ready = None;
        for i in 0..len {
            let Some(&(d, _)) = pending.get(i) else {
                break;
            };
            let used_as_src = (0..len).any(|j| pending.get(j).is_some_and(|&(_, s)| s == d));
            if !used_as_src {
                ready = Some(i);
                break;
            }
        }
        if let Some(i) = ready {
            if let Some(&(d, s)) = pending.get(i) {
                emit_mov_gpr_gpr(code, d, s);
            }
            len -= 1;
            if i < len {
                if let Some(&last) = pending.get(len) {
                    if let Some(slot) = pending.get_mut(i) {
                        *slot = last;
                    }
                }
            }
        } else if let Some(&(d0, s0)) = pending.first() {
            // Break cycle using `rax`.
            emit_mov_gpr_gpr(code, REG_RAX, d0);
            emit_mov_gpr_gpr(code, d0, s0);
            len -= 1;
            if len > 0 {
                if let Some(&last) = pending.get(len) {
                    if let Some(slot) = pending.first_mut() {
                        *slot = last;
                    }
                }
            }
            for j in 0..len {
                if let Some(slot) = pending.get_mut(j) {
                    if slot.1 == d0 {
                        slot.1 = REG_RAX;
                    }
                }
            }
        } else {
            break;
        }
    }
}

#[inline]
fn sc_spill_disp(spill_base_slot: u32, spill_idx: u32) -> i32 {
    let total = spill_base_slot.saturating_add(spill_idx).saturating_add(1);
    (-8i32).saturating_mul(i32::try_from(total).unwrap_or(1))
}

fn emit_load_home_into_gpr(code: &mut Vec<u8>, dst: u8, home: ScHome, spill_base_slot: u32) {
    match home {
        ScHome::None => {}
        ScHome::Gpr(r) | ScHome::AliasGpr(r) => emit_mov_gpr_gpr(code, dst, r),
        ScHome::Xmm(x) | ScHome::AliasXmm(x) => emit_movq_gpr_xmm(code, dst, x),
        ScHome::Spill(s) => emit_load_gpr_rbp(code, dst, sc_spill_disp(spill_base_slot, s)),
        ScHome::ConstI64(v) => {
            #[expect(
                clippy::cast_sign_loss,
                reason = "two's-complement 64-bit constant bit pattern"
            )]
            emit_mov_gpr_imm64(code, dst, v as u64);
        }
        ScHome::ConstU8(b) => emit_mov_gpr_imm64(code, dst, u64::from(b)),
        ScHome::ConstF64(bits) => emit_mov_gpr_imm64(code, dst, bits),
    }
}

fn emit_store_gpr_into_home(code: &mut Vec<u8>, home: ScHome, src: u8, spill_base_slot: u32) {
    match home {
        ScHome::None | ScHome::ConstI64(_) | ScHome::ConstU8(_) | ScHome::ConstF64(_) => {}
        ScHome::Gpr(r) | ScHome::AliasGpr(r) => emit_mov_gpr_gpr(code, r, src),
        ScHome::Xmm(x) | ScHome::AliasXmm(x) => emit_movq_xmm_gpr(code, x, src),
        ScHome::Spill(s) => emit_store_rbp_gpr(code, sc_spill_disp(spill_base_slot, s), src),
    }
}

fn emit_load_home_into_xmm(code: &mut Vec<u8>, dst_xmm: u8, home: ScHome, spill_base_slot: u32) {
    match home {
        ScHome::None => {}
        ScHome::Xmm(x) | ScHome::AliasXmm(x) => emit_mov_xmm_xmm(code, dst_xmm, x),
        ScHome::Gpr(r) | ScHome::AliasGpr(r) => emit_movq_xmm_gpr(code, dst_xmm, r),
        ScHome::Spill(s) => emit_load_xmm_rbp(code, dst_xmm, sc_spill_disp(spill_base_slot, s)),
        ScHome::ConstF64(bits) => {
            if bits == 0 {
                // xorpd dst_xmm, dst_xmm
                code.push(0x66);
                if dst_xmm >= 8 {
                    code.push(sc_rex(false, dst_xmm, 0, dst_xmm));
                }
                code.extend_from_slice(&[0x0F, 0x57, 0xC0 | ((dst_xmm & 7) << 3) | (dst_xmm & 7)]);
            } else {
                emit_mov_gpr_imm64(code, REG_RAX, bits);
                emit_movq_xmm_gpr(code, dst_xmm, REG_RAX);
            }
        }
        ScHome::ConstI64(v) => {
            #[expect(clippy::cast_sign_loss, reason = "exact 64-bit constant bit pattern")]
            emit_mov_gpr_imm64(code, REG_RAX, v as u64);
            emit_movq_xmm_gpr(code, dst_xmm, REG_RAX);
        }
        ScHome::ConstU8(b) => {
            emit_mov_gpr_imm64(code, REG_RAX, u64::from(b));
            emit_movq_xmm_gpr(code, dst_xmm, REG_RAX);
        }
    }
}

fn emit_store_xmm_into_home(code: &mut Vec<u8>, home: ScHome, src_xmm: u8, spill_base_slot: u32) {
    match home {
        ScHome::None | ScHome::ConstI64(_) | ScHome::ConstU8(_) | ScHome::ConstF64(_) => {}
        ScHome::Xmm(x) | ScHome::AliasXmm(x) => emit_mov_xmm_xmm(code, x, src_xmm),
        ScHome::Gpr(r) | ScHome::AliasGpr(r) => emit_movq_gpr_xmm(code, r, src_xmm),
        ScHome::Spill(s) => emit_store_rbp_xmm(code, sc_spill_disp(spill_base_slot, s), src_xmm),
    }
}

fn emit_move_home_to_home(code: &mut Vec<u8>, dst: ScHome, src: ScHome, spill_base_slot: u32) {
    if dst == src {
        return;
    }
    match dst {
        ScHome::None | ScHome::ConstI64(_) | ScHome::ConstU8(_) | ScHome::ConstF64(_) => {}
        ScHome::Gpr(r) | ScHome::AliasGpr(r) => {
            emit_load_home_into_gpr(code, r, src, spill_base_slot);
        }
        ScHome::Xmm(x) | ScHome::AliasXmm(x) => {
            emit_load_home_into_xmm(code, x, src, spill_base_slot);
        }
        ScHome::Spill(s) => {
            let disp = sc_spill_disp(spill_base_slot, s);
            match src {
                ScHome::None => {}
                ScHome::Gpr(r) | ScHome::AliasGpr(r) => emit_store_rbp_gpr(code, disp, r),
                ScHome::Xmm(x) | ScHome::AliasXmm(x) => emit_store_rbp_xmm(code, disp, x),
                ScHome::Spill(_)
                | ScHome::ConstI64(_)
                | ScHome::ConstU8(_)
                | ScHome::ConstF64(_) => {
                    emit_load_home_into_gpr(code, REG_RAX, src, spill_base_slot);
                    emit_store_rbp_gpr(code, disp, REG_RAX);
                }
            }
        }
    }
}

fn emit_loop_backedge_jump(
    code: &mut Vec<u8>,
    body_start_offset: usize,
    fuel_home: ScHome,
    spill_base_slot: u32,
    bounded: bool,
) -> Result<(), AotError> {
    if bounded {
        match fuel_home {
            ScHome::Gpr(r) | ScHome::AliasGpr(r) => {
                // test r, r; jnz +12; exit(70); dec r
                code.extend_from_slice(&[
                    sc_rex(true, r, 0, r),
                    0x85,
                    0xC0 | ((r & 7) << 3) | (r & 7),
                    0x75,
                    0x0C,
                ]);
                emit_sys_exit(code, AOT_EXIT_CONTRACT_FAILED as u32);
                code.extend_from_slice(&[sc_rex(true, 0, 0, r), 0xFF, 0xC8 | (r & 7)]);
            }
            ScHome::Spill(s) => {
                let disp = sc_spill_disp(spill_base_slot, s);
                emit_load_gpr_rbp(code, REG_RAX, disp);
                code.extend_from_slice(&[0x48, 0x85, 0xC0, 0x75, 0x0C]);
                emit_sys_exit(code, AOT_EXIT_CONTRACT_FAILED as u32);
                code.extend_from_slice(&[0x48, 0xFF, 0xC8]);
                emit_store_rbp_gpr(code, disp, REG_RAX);
            }
            _ => {}
        }
    }
    // jmp rel32 -> body_start_offset
    code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]);
    let patch_pos = code.len() - 4;
    patch_rel32(code, patch_pos, body_start_offset)
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct AotRegionDecl {
    pub(crate) min_len: u64,
    pub(crate) max_len: u64,
    pub(crate) elem: ElemType,
    pub(crate) role: RegionRole,
}

pub(crate) const fn align_up_4096(bytes: u64) -> u64 {
    bytes.div_ceil(4096).saturating_mul(4096)
}

pub(crate) fn sc_region_off(slot: usize, field_off: i32) -> i32 {
    let slot_i32 = i32::try_from(slot).unwrap_or(0);
    slot_i32.saturating_mul(32).saturating_add(field_off)
}

/// Emits `SYS_mmap(NULL, rsi, PROT_READ|PROT_WRITE, MAP_PRIVATE|MAP_ANONYMOUS, -1, 0)`
/// and fails closed with exit `74` if the kernel returns an error (`rax >= -4095`).
fn emit_sc_sys_mmap_anon(code: &mut Vec<u8>) {
    if is_win64_target() {
        win64_call_helper(
            code,
            crate::aot_windows_rt::WinHelperStubKind::AllocRwOrTrap,
        );
        return;
    }
    code.extend_from_slice(&[0x31, 0xFF]); // xor edi, edi
    code.extend_from_slice(&[0xBA, 0x03, 0x00, 0x00, 0x00]); // mov edx, 3
    code.extend_from_slice(&[0x41, 0xBA, 0x22, 0x00, 0x00, 0x00]); // mov r10d, 0x22
    code.extend_from_slice(&[0x49, 0xC7, 0xC0, 0xFF, 0xFF, 0xFF, 0xFF]); // mov r8, -1
    code.extend_from_slice(&[0x45, 0x31, 0xC9]); // xor r9d, r9d
    code.extend_from_slice(&[0xB8, 0x09, 0x00, 0x00, 0x00]); // mov eax, 9
    code.extend_from_slice(&[0x0F, 0x05]); // syscall
    code.extend_from_slice(&[0x48, 0x3D, 0x01, 0xF0, 0xFF, 0xFF, 0x72, 0x0C]);
    emit_sys_exit(code, AOT_EXIT_REGION_OOM as u32);
}

/// Emits `SYS_mremap(rdi, rsi, rdx, MREMAP_MAYMOVE=1, 0)` and fails closed with exit `74` on error.
fn emit_sc_sys_mremap(code: &mut Vec<u8>) {
    if is_win64_target() {
        // rdi = old_base, rsi = old_cap, rdx = new_cap -> rax = new_base (VirtualAlloc + copy + VirtualFree).
        code.extend_from_slice(&[0x57, 0x56, 0x52]); // push rdi; push rsi; push rdx
        emit_mov_gpr_gpr(code, REG_RSI, REG_RDX); // rsi = new_cap
        win64_call_helper(
            code,
            crate::aot_windows_rt::WinHelperStubKind::AllocRwOrTrap,
        );
        code.extend_from_slice(&[0x5A, 0x5E, 0x5F]); // pop rdx(new_cap); pop rsi(old_cap); pop rdi(old_base)
                                                     // rcx = min(old_cap, new_cap)
        emit_mov_gpr_gpr(code, REG_RCX, REG_RSI);
        code.extend_from_slice(&[0x48, 0x39, 0xD1, 0x48, 0x0F, 0x47, 0xCA]); // cmp rcx, rdx; cmova rcx, rdx
                                                                             // Save old_base (rdi) and new_base (rax) while copying `[old_base..+rcx]` -> `[new_base..+rcx]`.
        code.extend_from_slice(&[0x57, 0x50]); // push old_base; push new_base
        emit_mov_gpr_gpr(code, REG_RSI, REG_RDI); // src = old_base
        emit_mov_gpr_gpr(code, REG_RDI, REG_RAX); // dst = new_base
        code.extend_from_slice(&[0xFC, 0xF3, 0xA4]); // cld; rep movsb
        code.extend_from_slice(&[0x48, 0x8B, 0x7C, 0x24, 0x08]); // mov rdi, [rsp + 8] (old_base)
        win64_call_helper(code, crate::aot_windows_rt::WinHelperStubKind::FreeMem);
        code.extend_from_slice(&[0x58, 0x48, 0x83, 0xC4, 0x08]); // pop rax (new_base); add rsp, 8
        return;
    }
    code.extend_from_slice(&[0x41, 0xBA, 0x01, 0x00, 0x00, 0x00]); // mov r10d, 1
    code.extend_from_slice(&[0x45, 0x31, 0xC0]); // xor r8d, r8d
    code.extend_from_slice(&[0xB8, 0x19, 0x00, 0x00, 0x00]); // mov eax, 25
    code.extend_from_slice(&[0x0F, 0x05]); // syscall
    code.extend_from_slice(&[0x48, 0x3D, 0x01, 0xF0, 0xFF, 0xFF, 0x72, 0x0C]);
    emit_sys_exit(code, AOT_EXIT_REGION_OOM as u32);
}

/// Emits `SYS_munmap(rdi, rsi)`.
fn emit_sc_sys_munmap(code: &mut Vec<u8>) {
    if is_win64_target() {
        win64_call_helper(code, crate::aot_windows_rt::WinHelperStubKind::FreeMem);
        return;
    }
    code.extend_from_slice(&[0xB8, 0x0B, 0x00, 0x00, 0x00]); // mov eax, 11
    code.extend_from_slice(&[0x0F, 0x05]); // syscall
}

/// Maps the program-global `r15` metadata/scratch buffer:
/// - `16384` bytes (`4` pages; `49152` on Windows) when `needs_vfd_table` is `true`,
/// - `8192` bytes (`2` pages; `16384` on Windows) when `needs_path_scratch` is `true`,
/// - `4096` bytes (`1` page) otherwise.
fn emit_sc_map_r15(code: &mut Vec<u8>, needs_path_scratch: bool, needs_vfd_table: bool) {
    let r15_len: u32 = if is_win64_target() {
        if needs_vfd_table {
            crate::aot_windows::WIN_META_BYTES_VFD
        } else if needs_path_scratch {
            crate::aot_windows::WIN_META_BYTES_PATH
        } else {
            crate::aot_windows::WIN_META_BYTES_BASE
        }
    } else if needs_vfd_table {
        16384
    } else if needs_path_scratch {
        8192
    } else {
        4096
    };
    code.push(0xBE); // mov esi, imm32
    code.extend_from_slice(&r15_len.to_le_bytes());
    emit_sc_sys_mmap_anon(code);
    code.extend_from_slice(&[0x49, 0x89, 0xC7]); // mov r15, rax
    if needs_vfd_table {
        let vfd_off = if is_win64_target() {
            crate::aot_windows::WIN_VFD_TABLE_OFF
        } else {
            SC_VFD_TABLE_OFF
        };
        emit_lea_r15_disp(code, REG_RAX, vfd_off);
        emit_store_r15_reg(code, REG_RAX, SC_VFD_BASE_OFF);
    }
}

/// Resolves guest `dirfd` in `REG_RDI` against the program-owned virtual FD table for relative paths
/// (`byte ptr [rsi] != b'/'`), leaving the host OS `dirfd` in `REG_RDI` and preserving `REG_RSI`,
/// `REG_R8`, `REG_R14`, and `REG_R15`.
fn emit_sc_resolve_relative_dirfd(
    code: &mut Vec<u8>,
    has_vfd_table: bool,
    ebadf_patches: &mut Vec<usize>,
    enotdir_patches: &mut Vec<usize>,
) -> Result<(), AotError> {
    // Absolute path ignores dirfd (matching Linux and Tier 0).
    code.extend_from_slice(&[0x80, 0x3E, b'/', 0x0F, 0x84, 0x00, 0x00, 0x00, 0x00]); // cmp byte [rsi], '/'; je abs_path
    let abs_path_patch = code.len() - 4;
    // Relative path with AT_FDCWD (-100) uses process cwd directly.
    code.extend_from_slice(&[0x48, 0x83, 0xFF, 0x9C, 0x0F, 0x84, 0x00, 0x00, 0x00, 0x00]); // cmp rdi, -100; je dirfd_ok
    let at_fdcwd_patch = code.len() - 4;
    // Any other negative dirfd -> -EBADF (-9).
    code.extend_from_slice(&[0x48, 0x85, 0xFF, 0x0F, 0x88, 0x00, 0x00, 0x00, 0x00]); // test rdi, rdi; js ebadf
    ebadf_patches.push(code.len() - 4);
    // 0 <= dirfd <= 2 -> -ENOTDIR (-20).
    code.extend_from_slice(&[0x48, 0x83, 0xFF, 0x02, 0x0F, 0x86, 0x00, 0x00, 0x00, 0x00]); // cmp rdi, 2; jbe enotdir
    enotdir_patches.push(code.len() - 4);

    if !has_vfd_table {
        // No virtual FD >= 3 can ever be open; reject without reading [r15 + 8192).
        code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]); // jmp ebadf
        ebadf_patches.push(code.len() - 4);
    } else {
        // dirfd >= 1024 -> -EBADF (-9).
        code.extend_from_slice(&[0x48, 0x81, 0xFF]);
        code.extend_from_slice(&SC_VFD_MAX_FDS.to_le_bytes());
        code.extend_from_slice(&[0x0F, 0x83, 0x00, 0x00, 0x00, 0x00]); // jae ebadf
        ebadf_patches.push(code.len() - 4);

        // rcx = &vfd_table[dirfd]
        emit_load_reg_r15(code, REG_RCX, SC_VFD_BASE_OFF);
        code.extend_from_slice(&[0x48, 0x8D, 0x0C, 0xF9]); // lea rcx, [rcx + rdi*8]
        code.extend_from_slice(&[0x8B, 0x41, 0x04]); // mov eax, dword ptr [rcx + 4] (tag_flags)
        code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x8E, 0x00, 0x00, 0x00, 0x00]); // test eax, eax; jle ebadf
        ebadf_patches.push(code.len() - 4);
        // Only FD_KIND_FILE descriptors can serve as relative dirfd; non-file -> -ENOTDIR (-20).
        code.extend_from_slice(&[
            0x83,
            0xE0,
            SC_VFD_KIND_MASK,
            0x83,
            0xF8,
            SC_VFD_KIND_FILE,
            0x0F,
            0x85,
            0x00,
            0x00,
            0x00,
            0x00,
        ]); // and eax, 0x0F; cmp eax, 1; jne enotdir
        enotdir_patches.push(code.len() - 4);
        // Load os_fd (i32 sign-extended) into rdi.
        code.extend_from_slice(&[0x48, 0x63, 0x39]); // movsxd rdi, dword ptr [rcx]
    }

    let ok_pos = code.len();
    patch_rel32(code, abs_path_patch, ok_pos)?;
    patch_rel32(code, at_fdcwd_patch, ok_pos)?;
    Ok(())
}

/// Emits `lea dst_reg, [r15 + disp32]`.
fn emit_lea_r15_disp(code: &mut Vec<u8>, dst_reg: u8, disp: i32) {
    let rex = 0x49 | if dst_reg >= 8 { 0x04 } else { 0 };
    let modrm = 0x87 | ((dst_reg & 7) << 3);
    code.extend_from_slice(&[rex, 0x8D, modrm]);
    code.extend_from_slice(&disp.to_le_bytes());
}

/// Emits fail-closed region slice bounds validation (`off >= 0 && len >= 0 && off + len <= region.len`),
/// trapping with `exit(71)` on any violation.
/// Loads `region.base` into `REG_RBX` and uses `REG_R8`/`REG_R9` as scratch.
/// Expects `off` in `REG_R12` and `len` in `REG_R13`.
fn emit_sc_check_region_slice_r12_r13(code: &mut Vec<u8>, slot: usize) {
    let off_base = sc_region_off(slot, 0);
    let off_len = sc_region_off(slot, 8);
    emit_load_reg_r15(code, REG_RBX, off_base);
    emit_load_reg_r15(code, REG_R8, off_len);
    emit_sc_check_region_slice_bounds_r12_r13(code);
}

fn emit_sc_check_region_slice_r12_r13_from_arg3(code: &mut Vec<u8>) {
    emit_load_reg_r15(code, REG_RAX, SC_SYS_ARG3_OFF); // slot_off
    emit_mov_gpr_gpr(code, REG_R9, REG_R15);
    emit_alu64_rr(code, 0x03, REG_R9, REG_RAX); // r9 = &desc
    code.extend_from_slice(&[0x49, 0x8B, 0x19]); // mov rbx, [r9 + 0]
    code.extend_from_slice(&[0x4D, 0x8B, 0x41, 0x08]); // mov r8, [r9 + 8]
    emit_sc_check_region_slice_bounds_r12_r13(code);
}

fn emit_sc_check_region_slice_bounds_r12_r13(code: &mut Vec<u8>) {
    // test r12, r12; jns +12; exit(71)
    code.extend_from_slice(&[0x4D, 0x85, 0xE4, 0x79, 0x0C]);
    emit_sys_exit(code, AOT_EXIT_GATHER_OOB as u32);
    // test r13, r13; jns +12; exit(71)
    code.extend_from_slice(&[0x4D, 0x85, 0xED, 0x79, 0x0C]);
    emit_sys_exit(code, AOT_EXIT_GATHER_OOB as u32);
    // r9 = r12 + r13; jnc +12; exit(71)
    emit_mov_gpr_gpr(code, REG_R9, REG_R12);
    emit_alu64_rr(code, 0x03, REG_R9, REG_R13);
    code.extend_from_slice(&[0x73, 0x0C]);
    emit_sys_exit(code, AOT_EXIT_GATHER_OOB as u32);
    // cmp r9, r8; jbe +12; exit(71)
    emit_alu64_rr(code, 0x3B, REG_R9, REG_R8);
    code.extend_from_slice(&[0x76, 0x0C]);
    emit_sys_exit(code, AOT_EXIT_GATHER_OOB as u32);
}

/// Emits validation and copy of a Rul `U8` path slice (`base = rbx`, `off = r12`, `len = r13`)
/// into `[r15 + SC_PATH_SCRATCH_OFF..)` with trailing NUL byte without mutating the source region.
/// Appends `rel32` jump patches for `-ENOENT` (`len == 0`), `-ENAMETOOLONG` (`len >= 4096`),
/// and `-EINVAL` (interior `0x00` byte).
fn emit_sc_copy_validate_path(
    code: &mut Vec<u8>,
    enoent_patches: &mut Vec<usize>,
    enametoolong_patches: &mut Vec<usize>,
    einval_patches: &mut Vec<usize>,
) -> Result<(), AotError> {
    // test r13, r13; jz enoent
    code.extend_from_slice(&[0x4D, 0x85, 0xED, 0x0F, 0x84, 0x00, 0x00, 0x00, 0x00]);
    enoent_patches.push(code.len() - 4);
    // cmp r13, 4096; jae enametoolong
    code.extend_from_slice(&[
        0x49, 0x81, 0xFD, 0x00, 0x10, 0x00, 0x00, 0x0F, 0x83, 0x00, 0x00, 0x00, 0x00,
    ]);
    enametoolong_patches.push(code.len() - 4);

    // rsi = rbx + r12; rdi = r15 + 4096; rcx = 0
    emit_mov_gpr_gpr(code, REG_RSI, REG_RBX);
    emit_alu64_rr(code, 0x03, REG_RSI, REG_R12);
    emit_lea_r15_disp(code, REG_RDI, SC_PATH_SCRATCH_OFF);
    code.extend_from_slice(&[0x31, 0xC9]); // xor ecx, ecx

    let loop_pos = code.len();
    emit_alu64_rr(code, 0x3B, REG_RCX, REG_R13); // cmp rcx, r13
    code.extend_from_slice(&[0x0F, 0x83, 0x00, 0x00, 0x00, 0x00]); // jae loop_done
    let loop_done_patch = code.len() - 4;
    // movzx eax, byte ptr [rsi + rcx]
    code.extend_from_slice(&[0x0F, 0xB6, 0x04, 0x0E]);
    // test al, al; jz einval
    code.extend_from_slice(&[0x84, 0xC0, 0x0F, 0x84, 0x00, 0x00, 0x00, 0x00]);
    einval_patches.push(code.len() - 4);
    // mov byte ptr [rdi + rcx], al; inc rcx; jmp loop_pos
    code.extend_from_slice(&[
        0x88, 0x04, 0x0F, 0x48, 0xFF, 0xC1, 0xE9, 0x00, 0x00, 0x00, 0x00,
    ]);
    let back_patch = code.len() - 4;
    patch_rel32(code, back_patch, loop_pos)?;

    let loop_done_pos = code.len();
    patch_rel32(code, loop_done_patch, loop_done_pos)?;
    // mov byte ptr [rdi + rcx], 0 (rcx == r13)
    code.extend_from_slice(&[0xC6, 0x04, 0x0F, 0x00]);
    Ok(())
}

/// Emits `SysArgc` into `REG_RAX`: returns `max(0, argc - 1)` from saved initial `_start` `rsp`.
fn emit_sc_sys_argc(code: &mut Vec<u8>) {
    emit_load_reg_r15(code, REG_RAX, SC_INIT_RSP_OFF);
    code.extend_from_slice(&[0x48, 0x8B, 0x00]); // mov rax, [rax]
    code.extend_from_slice(&[0x31, 0xD2]); // xor edx, edx (before `sub` so SF is preserved!)
    code.extend_from_slice(&[0x48, 0x83, 0xE8, 0x01]); // sub rax, 1
    code.extend_from_slice(&[0x48, 0x0F, 0x48, 0xC2]); // cmovs rax, rdx
}

/// Emits `SysArgv(arg_idx, dst_slot, dst_off, max_len)` with result in `REG_RAX`.
fn emit_sc_sys_argv(
    code: &mut Vec<u8>,
    dst_slot: usize,
    arg_idx_home: ScHome,
    dst_off_home: ScHome,
    max_len_home: ScHome,
    spill_base_slot: u32,
) -> Result<(), AotError> {
    emit_load_home_into_gpr(code, REG_RAX, arg_idx_home, spill_base_slot);
    emit_store_r15_reg(code, REG_RAX, SC_SYS_ARG0_OFF);
    emit_load_home_into_gpr(code, REG_RAX, dst_off_home, spill_base_slot);
    emit_store_r15_reg(code, REG_RAX, SC_SYS_ARG1_OFF);
    emit_load_home_into_gpr(code, REG_RAX, max_len_home, spill_base_slot);
    emit_store_r15_reg(code, REG_RAX, SC_SYS_ARG2_OFF);

    emit_sc_save_callee_to_r15(code);

    emit_load_reg_r15(code, REG_R12, SC_SYS_ARG1_OFF); // dst_off
    emit_load_reg_r15(code, REG_R13, SC_SYS_ARG2_OFF); // max_len
    emit_sc_check_region_slice_r12_r13(code, dst_slot);

    // Load init_rsp -> r14; user_argc -> rax
    emit_load_reg_r15(code, REG_R14, SC_INIT_RSP_OFF);
    code.extend_from_slice(&[0x49, 0x8B, 0x06]); // mov rax, [r14]
    code.extend_from_slice(&[0x31, 0xD2]); // xor edx, edx (before `sub` so SF is preserved!)
    code.extend_from_slice(&[0x48, 0x83, 0xE8, 0x01]); // sub rax, 1
    code.extend_from_slice(&[0x48, 0x0F, 0x48, 0xC2]); // cmovs rax, rdx

    // Validate 0 <= arg_idx < user_argc
    emit_load_reg_r15(code, REG_R8, SC_SYS_ARG0_OFF);
    code.extend_from_slice(&[0x4D, 0x85, 0xC0, 0x0F, 0x88, 0x00, 0x00, 0x00, 0x00]); // test r8, r8; js einval
    let einval_patch_1 = code.len() - 4;
    emit_alu64_rr(code, 0x3B, REG_R8, REG_RAX); // cmp r8, rax
    code.extend_from_slice(&[0x0F, 0x83, 0x00, 0x00, 0x00, 0x00]); // jae einval
    let einval_patch_2 = code.len() - 4;

    // rsi = [r14 + r8*8 + 16] (argv[arg_idx + 1])
    code.extend_from_slice(&[0x4B, 0x8B, 0x74, 0xC6, 0x10]);
    // rcx = strlen(rsi)
    code.extend_from_slice(&[0x31, 0xC9]); // xor ecx, ecx
    let strlen_loop = code.len();
    code.extend_from_slice(&[0x80, 0x3C, 0x0E, 0x00]); // cmp byte ptr [rsi + rcx], 0
    code.extend_from_slice(&[0x0F, 0x84, 0x00, 0x00, 0x00, 0x00]); // je strlen_done
    let strlen_done_patch = code.len() - 4;
    code.extend_from_slice(&[0x48, 0xFF, 0xC1, 0xE9, 0x00, 0x00, 0x00, 0x00]); // inc rcx; jmp strlen_loop
    let strlen_back_patch = code.len() - 4;
    patch_rel32(code, strlen_back_patch, strlen_loop)?;

    let strlen_done_pos = code.len();
    patch_rel32(code, strlen_done_patch, strlen_done_pos)?;

    // if arg_len > max_len -> return -34 (-ERANGE) with zero bytes written
    emit_alu64_rr(code, 0x3B, REG_RCX, REG_R13); // cmp rcx, r13
    code.extend_from_slice(&[0x0F, 0x87, 0x00, 0x00, 0x00, 0x00]); // ja erange
    let erange_patch = code.len() - 4;

    // Copy rcx bytes from rsi to rdi = rbx + r12; return rax = rcx
    emit_mov_gpr_gpr(code, REG_RAX, REG_RCX);
    emit_mov_gpr_gpr(code, REG_RDI, REG_RBX);
    emit_alu64_rr(code, 0x03, REG_RDI, REG_R12);
    code.extend_from_slice(&[0xFC, 0xF3, 0xA4]); // cld; rep movsb
    code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]); // jmp done
    let done_patch_1 = code.len() - 4;

    let einval_pos = code.len();
    patch_rel32(code, einval_patch_1, einval_pos)?;
    patch_rel32(code, einval_patch_2, einval_pos)?;
    #[expect(
        clippy::cast_sign_loss,
        reason = "negative Linux errno two's complement"
    )]
    emit_mov_gpr_imm64(code, REG_RAX, (-22_i64) as u64);
    code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]); // jmp done
    let done_patch_2 = code.len() - 4;

    let erange_pos = code.len();
    patch_rel32(code, erange_patch, erange_pos)?;
    #[expect(
        clippy::cast_sign_loss,
        reason = "negative Linux errno two's complement"
    )]
    emit_mov_gpr_imm64(code, REG_RAX, (-34_i64) as u64);

    let done_pos = code.len();
    patch_rel32(code, done_patch_1, done_pos)?;
    patch_rel32(code, done_patch_2, done_pos)?;

    emit_sc_restore_callee_from_r15(code);
    Ok(())
}

/// Emits `SysOpenAt(dirfd, path_slot, path_off, path_len, flags, mode)` with result in `REG_RAX`.
/// Allocates the lowest free virtual FD slot `3..1024` in `[r15 + 8192..16384)` so inherited host
/// descriptors are completely isolated and virtual FD numbering matches `Tier0FdTable`.
#[expect(
    clippy::too_many_arguments,
    reason = "complete self-contained SysOpenAt x86_64 emitter"
)]
fn emit_sc_sys_openat(
    code: &mut Vec<u8>,
    cap: u64,
    path_slot: usize,
    dirfd_home: ScHome,
    path_off_home: ScHome,
    path_len_home: ScHome,
    flags_home: ScHome,
    mode_home: ScHome,
    spill_base_slot: u32,
) -> Result<(), AotError> {
    emit_load_home_into_gpr(code, REG_RAX, dirfd_home, spill_base_slot);
    emit_store_r15_reg(code, REG_RAX, SC_SYS_ARG0_OFF);
    emit_load_home_into_gpr(code, REG_RAX, path_off_home, spill_base_slot);
    emit_store_r15_reg(code, REG_RAX, SC_SYS_ARG1_OFF);
    emit_load_home_into_gpr(code, REG_RAX, path_len_home, spill_base_slot);
    emit_store_r15_reg(code, REG_RAX, SC_SYS_ARG2_OFF);
    emit_load_home_into_gpr(code, REG_RAX, flags_home, spill_base_slot);
    emit_store_r15_reg(code, REG_RAX, SC_SYS_ARG3_OFF);
    emit_load_home_into_gpr(code, REG_RAX, mode_home, spill_base_slot);
    emit_store_r15_reg(code, REG_RAX, SC_SYS_ARG4_OFF);

    emit_sc_save_callee_to_r15(code);

    emit_load_reg_r15(code, REG_R12, SC_SYS_ARG1_OFF); // path_off
    emit_load_reg_r15(code, REG_R13, SC_SYS_ARG2_OFF); // path_len
    emit_sc_check_region_slice_r12_r13(code, path_slot);

    let mut einval_patches: Vec<usize> = Vec::new();
    let mut eperm_patches: Vec<usize> = Vec::new();
    let mut enoent_patches: Vec<usize> = Vec::new();
    let mut enametoolong_patches: Vec<usize> = Vec::new();
    let mut enotdir_patches: Vec<usize> = Vec::new();
    let mut ebadf_patches: Vec<usize> = Vec::new();
    let mut emfile_patches: Vec<usize> = Vec::new();

    // Load flags -> r14; check (flags & !ALLOWED_OPEN_FLAGS) == 0 and (flags & 3) != 3.
    emit_load_reg_r15(code, REG_R14, SC_SYS_ARG3_OFF);
    #[expect(clippy::cast_sign_loss, reason = "bitmask two's complement")]
    let disallowed_mask = (!ALLOWED_OPEN_FLAGS) as u64;
    emit_movabs_reg(code, REG_RAX, disallowed_mask);
    emit_alu64_rr(code, 0x85, REG_R14, REG_RAX); // test r14, rax
    code.extend_from_slice(&[0x0F, 0x85, 0x00, 0x00, 0x00, 0x00]); // jnz einval
    einval_patches.push(code.len() - 4);

    emit_mov_gpr_gpr(code, REG_RAX, REG_R14);
    code.extend_from_slice(&[0x83, 0xE0, 0x03]); // and eax, 3
    code.extend_from_slice(&[0x83, 0xF8, 0x03, 0x0F, 0x84, 0x00, 0x00, 0x00, 0x00]); // cmp eax, 3; je einval
    einval_patches.push(code.len() - 4);

    if (cap & CAP_FS_READ) == 0 {
        // Reject O_RDONLY (0) and O_RDWR (2): (acc & 1) == 0 -> -EPERM.
        code.extend_from_slice(&[0xA8, 0x01, 0x0F, 0x84, 0x00, 0x00, 0x00, 0x00]); // test al, 1; jz eperm
        eperm_patches.push(code.len() - 4);
    }
    if (cap & CAP_FS_WRITE) == 0 {
        // Reject O_WRONLY (1), O_RDWR (2), O_CREAT, O_TRUNC, O_APPEND -> -EPERM.
        code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x85, 0x00, 0x00, 0x00, 0x00]); // test eax, eax; jnz eperm
        eperm_patches.push(code.len() - 4);
        let write_flag_bits = (SYS_O_CREAT | SYS_O_TRUNC | SYS_O_APPEND) as u64;
        emit_movabs_reg(code, REG_RAX, write_flag_bits);
        emit_alu64_rr(code, 0x85, REG_R14, REG_RAX); // test r14, rax
        code.extend_from_slice(&[0x0F, 0x85, 0x00, 0x00, 0x00, 0x00]); // jnz eperm
        eperm_patches.push(code.len() - 4);
    }

    emit_sc_copy_validate_path(
        code,
        &mut enoent_patches,
        &mut enametoolong_patches,
        &mut einval_patches,
    )?;

    if is_win64_target() {
        win64_call_helper(code, crate::aot_windows_rt::WinHelperStubKind::SysOpenAt);
        let mut done_patches = vec![];
        code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]);
        done_patches.push(code.len() - 4);
        let error_blocks: [(&[usize], i64); 4] = [
            (&einval_patches, -22),
            (&eperm_patches, -1),
            (&enoent_patches, -2),
            (&enametoolong_patches, -36),
        ];
        for (plist, errno) in error_blocks {
            if !plist.is_empty() {
                let pos = code.len();
                for &p in plist {
                    patch_rel32(code, p, pos)?;
                }
                #[expect(
                    clippy::cast_sign_loss,
                    reason = "negative Linux errno two's complement"
                )]
                emit_mov_gpr_imm64(code, REG_RAX, errno as u64);
                code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]);
                done_patches.push(code.len() - 4);
            }
        }
        let done_pos = code.len();
        for p in done_patches {
            patch_rel32(code, p, done_pos)?;
        }
        emit_sc_restore_callee_from_r15(code);
        return Ok(());
    }

    // Resolve guest dirfd through virtual FD table when path is relative BEFORE claiming a VFD slot.
    emit_load_reg_r15(code, REG_RDI, SC_SYS_ARG0_OFF);
    emit_lea_r15_disp(code, REG_RSI, SC_PATH_SCRATCH_OFF);
    emit_sc_resolve_relative_dirfd(code, true, &mut ebadf_patches, &mut enotdir_patches)?;

    // Atomically claim the lowest free vfd in 3..1024 BEFORE invoking SYS_openat.
    // Result `vfd` stays in `r8` (preserved across Linux syscalls).
    emit_sc_vfd_alloc_slot_r8(code, &mut emfile_patches)?;

    // rdx = flags | O_CLOEXEC; r10 = mode & 0o7777
    emit_mov_gpr_gpr(code, REG_RDX, REG_R14);
    let cloexec_bits = SYS_O_CLOEXEC as u64;
    emit_movabs_reg(code, REG_RAX, cloexec_bits);
    emit_alu64_rr(code, 0x0B, REG_RDX, REG_RAX); // or rdx, rax
    emit_load_reg_r15(code, REG_R10, SC_SYS_ARG4_OFF);
    code.extend_from_slice(&[0x49, 0x81, 0xE2, 0xFF, 0x0F, 0x00, 0x00]); // and r10, 0o7777 (0xFFF)

    let retry_pos = code.len();
    code.extend_from_slice(&[0xB8, 0x01, 0x01, 0x00, 0x00]); // mov eax, 257 (SYS_openat)
    code.extend_from_slice(&[0x0F, 0x05]); // syscall
    code.extend_from_slice(&[0x48, 0x83, 0xF8, 0xFC, 0x0F, 0x84, 0x00, 0x00, 0x00, 0x00]); // cmp rax, -4; je retry
    let eintr_patch = code.len() - 4;
    patch_rel32(code, eintr_patch, retry_pos)?;

    // On kernel error (rax < 0), release claimed VFD slot and return negative -errno.
    code.extend_from_slice(&[0x48, 0x85, 0xC0, 0x0F, 0x88, 0x00, 0x00, 0x00, 0x00]); // test rax, rax; js release_fail
    let mut release_fail_patches: Vec<usize> = vec![code.len() - 4];

    emit_sc_relocate_os_fd_ge3(code, &mut release_fail_patches)?;

    // Build tag_flags in edx: FD_KIND_FILE | (FD_CAN_READ if acc in {0,2}) | (FD_CAN_WRITE if acc in {1,2}).
    code.extend_from_slice(&[0xBA, SC_VFD_KIND_FILE, 0x00, 0x00, 0x00]); // mov edx, FD_KIND_FILE
    emit_mov_gpr_gpr(code, REG_RCX, REG_R14);
    code.extend_from_slice(&[0x83, 0xE1, 0x03]); // and ecx, 3
    code.extend_from_slice(&[0xF6, 0xC1, 0x01, 0x75, 0x03, 0x83, 0xCA, SC_VFD_CAN_READ]); // test cl, 1; jnz +3; or edx, FD_CAN_READ
    code.extend_from_slice(&[0x85, 0xC9, 0x74, 0x03, 0x83, 0xCA, SC_VFD_CAN_WRITE]); // test ecx, ecx; jz +3; or edx, FD_CAN_WRITE

    // Store [os_fd: eax, tag_flags: edx] at `[vfd_base + r8 * 8]` and return rax = r8 (vfd).
    emit_load_reg_r15(code, REG_RCX, SC_VFD_BASE_OFF);
    code.extend_from_slice(&[0x4A, 0x8D, 0x0C, 0xC1]); // lea rcx, [rcx + r8*8]
    code.extend_from_slice(&[0x89, 0x01]); // mov dword ptr [rcx], eax
    code.extend_from_slice(&[0x89, 0x51, 0x04]); // mov dword ptr [rcx + 4], edx
    emit_mov_gpr_gpr(code, REG_RAX, REG_R8);
    code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]); // jmp done
    let mut done_patches: Vec<usize> = vec![code.len() - 4];

    let release_fail_pos = code.len();
    for p in release_fail_patches {
        patch_rel32(code, p, release_fail_pos)?;
    }
    emit_sc_vfd_release_r8(code);
    code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]); // jmp done
    done_patches.push(code.len() - 4);

    let error_blocks: [(&[usize], i64); 7] = [
        (&einval_patches, -22),
        (&eperm_patches, -1),
        (&enoent_patches, -2),
        (&enametoolong_patches, -36),
        (&enotdir_patches, -20),
        (&ebadf_patches, -9),
        (&emfile_patches, -24),
    ];
    for (plist, errno) in error_blocks {
        if !plist.is_empty() {
            let pos = code.len();
            for &p in plist {
                patch_rel32(code, p, pos)?;
            }
            #[expect(
                clippy::cast_sign_loss,
                reason = "negative Linux errno two's complement"
            )]
            emit_mov_gpr_imm64(code, REG_RAX, errno as u64);
            code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]);
            done_patches.push(code.len() - 4);
        }
    }

    let done_pos = code.len();
    for p in done_patches {
        patch_rel32(code, p, done_pos)?;
    }
    emit_sc_restore_callee_from_r15(code);
    Ok(())
}

/// Emits `SysRead(fd, dst_slot, dst_off, len)` with result in `REG_RAX`.
/// Resolves `fd >= 3` through the program-owned virtual FD table (`[r15 + 8192..16384)`) with
/// per-descriptor-kind capability enforcement (`FD_KIND_FILE` -> `CAP_FS_READ`, `FD_KIND_SOCKET` -> `CAP_NET`).
#[expect(
    clippy::too_many_arguments,
    reason = "complete self-contained SysRead x86_64 emitter"
)]
fn emit_sc_sys_read(
    code: &mut Vec<u8>,
    cap: u64,
    has_vfd_table: bool,
    dst_slot: usize,
    fd_home: ScHome,
    dst_off_home: ScHome,
    len_home: ScHome,
    spill_base_slot: u32,
) -> Result<(), AotError> {
    emit_load_home_into_gpr(code, REG_RAX, fd_home, spill_base_slot);
    emit_store_r15_reg(code, REG_RAX, SC_SYS_ARG0_OFF);
    emit_load_home_into_gpr(code, REG_RAX, dst_off_home, spill_base_slot);
    emit_store_r15_reg(code, REG_RAX, SC_SYS_ARG1_OFF);
    emit_load_home_into_gpr(code, REG_RAX, len_home, spill_base_slot);
    emit_store_r15_reg(code, REG_RAX, SC_SYS_ARG2_OFF);

    emit_sc_sys_read_body(code, cap, has_vfd_table, Some(dst_slot))
}

fn emit_sc_sys_read_body(
    code: &mut Vec<u8>,
    cap: u64,
    has_vfd_table: bool,
    dst_slot_opt: Option<usize>,
) -> Result<(), AotError> {
    emit_sc_save_callee_to_r15(code);

    if is_win64_target() {
        emit_load_reg_r15(code, REG_R12, SC_SYS_ARG1_OFF);
        emit_load_reg_r15(code, REG_R13, SC_SYS_ARG2_OFF);
        if let Some(dst_slot) = dst_slot_opt {
            emit_sc_check_region_slice_r12_r13(code, dst_slot);
        } else {
            emit_sc_check_region_slice_r12_r13_from_arg3(code);
        }
        // rbx = base, r12 = off, r13 = len -> rdi = vfd, rsi = base + off, rdx = len, rcx = cap
        emit_load_reg_r15(code, REG_RDI, SC_SYS_ARG0_OFF);
        emit_mov_gpr_gpr(code, REG_RSI, REG_RBX);
        emit_alu64_rr(code, 0x03, REG_RSI, REG_R12);
        emit_mov_gpr_gpr(code, REG_RDX, REG_R13);
        emit_mov_gpr_imm64(code, REG_RCX, cap);
        win64_call_helper(code, crate::aot_windows_rt::WinHelperStubKind::SysRead);
        emit_sc_restore_callee_from_r15(code);
        return Ok(());
    }

    emit_load_reg_r15(code, REG_R12, SC_SYS_ARG1_OFF); // dst_off
    emit_load_reg_r15(code, REG_R13, SC_SYS_ARG2_OFF); // len
    if let Some(dst_slot) = dst_slot_opt {
        emit_sc_check_region_slice_r12_r13(code, dst_slot);
    } else {
        emit_sc_check_region_slice_r12_r13_from_arg3(code);
    }

    let mut ebadf_patches: Vec<usize> = Vec::new();
    let mut eperm_patches: Vec<usize> = Vec::new();
    let mut einval_patches: Vec<usize> = Vec::new();
    let mut do_syscall_patch: Option<usize> = None;

    emit_load_reg_r15(code, REG_R14, SC_SYS_ARG0_OFF); // fd
                                                       // fd < 0 -> -EBADF
    code.extend_from_slice(&[0x4D, 0x85, 0xF6, 0x0F, 0x88, 0x00, 0x00, 0x00, 0x00]); // test r14, r14; js ebadf
    ebadf_patches.push(code.len() - 4);
    // fd == 1 || fd == 2 -> -EBADF
    code.extend_from_slice(&[0x49, 0x83, 0xFE, 0x01, 0x0F, 0x84, 0x00, 0x00, 0x00, 0x00]); // cmp r14, 1; je ebadf
    ebadf_patches.push(code.len() - 4);
    code.extend_from_slice(&[0x49, 0x83, 0xFE, 0x02, 0x0F, 0x84, 0x00, 0x00, 0x00, 0x00]); // cmp r14, 2; je ebadf
    ebadf_patches.push(code.len() - 4);

    // Split fd == 0 (stdin) vs fd >= 3 (virtual FD table).
    code.extend_from_slice(&[0x4D, 0x85, 0xF6, 0x0F, 0x85, 0x00, 0x00, 0x00, 0x00]); // test r14, r14; jnz fd_ge3
    let fd_ge3_patch = code.len() - 4;
    if (cap & CAP_STDIO) == 0 {
        code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]); // jmp eperm
        eperm_patches.push(code.len() - 4);
    } else {
        code.extend_from_slice(&[0x31, 0xFF]); // xor edi, edi (os_fd = 0)
        code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]); // jmp do_syscall
        do_syscall_patch = Some(code.len() - 4);
    }

    let fd_ge3_pos = code.len();
    patch_rel32(code, fd_ge3_patch, fd_ge3_pos)?;
    if (cap & (CAP_FS_READ | CAP_NET)) == 0 {
        code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]); // jmp eperm
        eperm_patches.push(code.len() - 4);
    } else if !has_vfd_table {
        // No virtual FD >= 3 can ever be open; reject without touching host FDs or [r15 + 8192).
        code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]); // jmp ebadf
        ebadf_patches.push(code.len() - 4);
    } else {
        // vfd >= 1024 -> -EBADF
        code.extend_from_slice(&[0x49, 0x81, 0xFE]); // cmp r14, 1024
        code.extend_from_slice(&SC_VFD_MAX_FDS.to_le_bytes());
        code.extend_from_slice(&[0x0F, 0x83, 0x00, 0x00, 0x00, 0x00]); // jae ebadf
        ebadf_patches.push(code.len() - 4);

        // rcx = &vfd_table[vfd]; eax = tag_flags
        emit_load_reg_r15(code, REG_RCX, SC_VFD_BASE_OFF);
        code.extend_from_slice(&[0x4A, 0x8D, 0x0C, 0xF1]); // lea rcx, [rcx + r14*8]
        code.extend_from_slice(&[0x8B, 0x41, 0x04]); // mov eax, dword ptr [rcx + 4]
        code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x8E, 0x00, 0x00, 0x00, 0x00]); // test eax, eax; jle ebadf
        ebadf_patches.push(code.len() - 4);

        // Per-descriptor-kind capability enforcement BEFORE FD_CAN_READ check.
        if (cap & CAP_FS_READ) == 0 {
            code.extend_from_slice(&[
                0x89,
                0xC2,
                0x83,
                0xE2,
                SC_VFD_KIND_MASK,
                0x83,
                0xFA,
                SC_VFD_KIND_FILE,
                0x0F,
                0x84,
                0x00,
                0x00,
                0x00,
                0x00,
            ]); // mov edx, eax; and edx, 0x0F; cmp edx, 1; je eperm
            eperm_patches.push(code.len() - 4);
        }
        if (cap & CAP_NET) == 0 {
            code.extend_from_slice(&[
                0x89,
                0xC2,
                0x83,
                0xE2,
                SC_VFD_KIND_MASK,
                0x83,
                0xFA,
                SC_VFD_KIND_SOCKET,
                0x0F,
                0x84,
                0x00,
                0x00,
                0x00,
                0x00,
            ]); // mov edx, eax; and edx, 0x0F; cmp edx, 2; je eperm
            eperm_patches.push(code.len() - 4);
            code.extend_from_slice(&[
                0x89,
                0xC2,
                0x83,
                0xE2,
                SC_VFD_KIND_MASK,
                0x83,
                0xFA,
                SC_VFD_KIND_EVENTFD,
                0x0F,
                0x84,
                0x00,
                0x00,
                0x00,
                0x00,
            ]); // mov edx, eax; and edx, 0x0F; cmp edx, 4; je eperm
            eperm_patches.push(code.len() - 4);
        }
        // FD_KIND_EPOLL: requires CAP_NET (-EPERM if missing), else returns -EINVAL (-22).
        code.extend_from_slice(&[
            0x89,
            0xC2,
            0x83,
            0xE2,
            SC_VFD_KIND_MASK,
            0x83,
            0xFA,
            SC_VFD_KIND_EPOLL,
            0x0F,
            0x84,
            0x00,
            0x00,
            0x00,
            0x00,
        ]);
        if (cap & CAP_NET) == 0 {
            eperm_patches.push(code.len() - 4);
        } else {
            einval_patches.push(code.len() - 4);
        }

        // Verify descriptor was opened for reading.
        code.extend_from_slice(&[0xA8, SC_VFD_CAN_READ, 0x0F, 0x84, 0x00, 0x00, 0x00, 0x00]); // test al, 0x10; jz ebadf
        ebadf_patches.push(code.len() - 4);
        // Load os_fd into rdi.
        code.extend_from_slice(&[0x48, 0x63, 0x39]); // movsxd rdi, dword ptr [rcx]
    }

    if let Some(p) = do_syscall_patch {
        let do_sys_pos = code.len();
        patch_rel32(code, p, do_sys_pos)?;
    }
    emit_mov_gpr_gpr(code, REG_RSI, REG_RBX);
    emit_alu64_rr(code, 0x03, REG_RSI, REG_R12);
    emit_mov_gpr_gpr(code, REG_RDX, REG_R13);
    let retry_pos = code.len();
    code.extend_from_slice(&[0x31, 0xC0, 0x0F, 0x05]); // xor eax, eax (SYS_read); syscall
    code.extend_from_slice(&[0x48, 0x83, 0xF8, 0xFC, 0x0F, 0x84, 0x00, 0x00, 0x00, 0x00]); // cmp rax, -4; je retry
    let eintr_patch = code.len() - 4;
    patch_rel32(code, eintr_patch, retry_pos)?;
    code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]); // jmp done
    let mut done_patches = vec![code.len() - 4];

    if !ebadf_patches.is_empty() {
        let pos = code.len();
        for p in ebadf_patches {
            patch_rel32(code, p, pos)?;
        }
        #[expect(
            clippy::cast_sign_loss,
            reason = "negative Linux errno two's complement"
        )]
        emit_mov_gpr_imm64(code, REG_RAX, (-9_i64) as u64);
        code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]);
        done_patches.push(code.len() - 4);
    }
    if !einval_patches.is_empty() {
        let pos = code.len();
        for p in einval_patches {
            patch_rel32(code, p, pos)?;
        }
        #[expect(
            clippy::cast_sign_loss,
            reason = "negative Linux errno two's complement"
        )]
        emit_mov_gpr_imm64(code, REG_RAX, (-22_i64) as u64);
        code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]);
        done_patches.push(code.len() - 4);
    }
    if !eperm_patches.is_empty() {
        let pos = code.len();
        for p in eperm_patches {
            patch_rel32(code, p, pos)?;
        }
        #[expect(
            clippy::cast_sign_loss,
            reason = "negative Linux errno two's complement"
        )]
        emit_mov_gpr_imm64(code, REG_RAX, (-1_i64) as u64);
    }

    let done_pos = code.len();
    for p in done_patches {
        patch_rel32(code, p, done_pos)?;
    }
    emit_sc_restore_callee_from_r15(code);
    Ok(())
}

/// Emits `SysWrite(fd, src_slot, src_off, len)` with result in `REG_RAX`.
/// Resolves `fd >= 3` through the program-owned virtual FD table (`[r15 + 8192..16384)`) with
/// per-descriptor-kind capability enforcement (`FD_KIND_FILE` -> `CAP_FS_WRITE`, `FD_KIND_SOCKET` -> `CAP_NET`).
#[expect(
    clippy::too_many_arguments,
    reason = "complete self-contained SysWrite x86_64 emitter"
)]
fn emit_sc_sys_write(
    code: &mut Vec<u8>,
    cap: u64,
    has_vfd_table: bool,
    src_slot: usize,
    fd_home: ScHome,
    src_off_home: ScHome,
    len_home: ScHome,
    spill_base_slot: u32,
) -> Result<(), AotError> {
    emit_load_home_into_gpr(code, REG_RAX, fd_home, spill_base_slot);
    emit_store_r15_reg(code, REG_RAX, SC_SYS_ARG0_OFF);
    emit_load_home_into_gpr(code, REG_RAX, src_off_home, spill_base_slot);
    emit_store_r15_reg(code, REG_RAX, SC_SYS_ARG1_OFF);
    emit_load_home_into_gpr(code, REG_RAX, len_home, spill_base_slot);
    emit_store_r15_reg(code, REG_RAX, SC_SYS_ARG2_OFF);

    emit_sc_sys_write_body(code, cap, has_vfd_table, Some(src_slot))
}

fn emit_sc_sys_write_body(
    code: &mut Vec<u8>,
    cap: u64,
    has_vfd_table: bool,
    src_slot_opt: Option<usize>,
) -> Result<(), AotError> {
    emit_sc_save_callee_to_r15(code);

    if is_win64_target() {
        emit_load_reg_r15(code, REG_R12, SC_SYS_ARG1_OFF);
        emit_load_reg_r15(code, REG_R13, SC_SYS_ARG2_OFF);
        if let Some(src_slot) = src_slot_opt {
            emit_sc_check_region_slice_r12_r13(code, src_slot);
        } else {
            emit_sc_check_region_slice_r12_r13_from_arg3(code);
        }
        emit_load_reg_r15(code, REG_RDI, SC_SYS_ARG0_OFF);
        emit_mov_gpr_gpr(code, REG_RSI, REG_RBX);
        emit_alu64_rr(code, 0x03, REG_RSI, REG_R12);
        emit_mov_gpr_gpr(code, REG_RDX, REG_R13);
        emit_mov_gpr_imm64(code, REG_RCX, cap);
        win64_call_helper(code, crate::aot_windows_rt::WinHelperStubKind::SysWrite);
        emit_sc_restore_callee_from_r15(code);
        return Ok(());
    }

    emit_load_reg_r15(code, REG_R12, SC_SYS_ARG1_OFF); // src_off
    emit_load_reg_r15(code, REG_R13, SC_SYS_ARG2_OFF); // len
    if let Some(src_slot) = src_slot_opt {
        emit_sc_check_region_slice_r12_r13(code, src_slot);
    } else {
        emit_sc_check_region_slice_r12_r13_from_arg3(code);
    }

    let mut ebadf_patches: Vec<usize> = Vec::new();
    let mut eperm_patches: Vec<usize> = Vec::new();
    let mut einval_patches: Vec<usize> = Vec::new();
    let mut do_syscall_patch: Option<usize> = None;

    emit_load_reg_r15(code, REG_R14, SC_SYS_ARG0_OFF); // fd
                                                       // fd <= 0 -> -EBADF
    code.extend_from_slice(&[0x49, 0x83, 0xFE, 0x00, 0x0F, 0x8E, 0x00, 0x00, 0x00, 0x00]); // cmp r14, 0; jle ebadf
    ebadf_patches.push(code.len() - 4);

    // Split fd in {1, 2} (stdout/stderr) vs fd >= 3 (virtual FD table).
    code.extend_from_slice(&[0x49, 0x83, 0xFE, 0x02, 0x0F, 0x8F, 0x00, 0x00, 0x00, 0x00]); // cmp r14, 2; jg fd_ge3
    let fd_ge3_patch = code.len() - 4;
    if (cap & CAP_STDIO) == 0 {
        code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]); // jmp eperm
        eperm_patches.push(code.len() - 4);
    } else {
        emit_mov_gpr_gpr(code, REG_RDI, REG_R14); // os_fd = 1 or 2
        code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]); // jmp do_syscall
        do_syscall_patch = Some(code.len() - 4);
    }

    let fd_ge3_pos = code.len();
    patch_rel32(code, fd_ge3_patch, fd_ge3_pos)?;
    if (cap & (CAP_FS_WRITE | CAP_NET)) == 0 {
        code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]); // jmp eperm
        eperm_patches.push(code.len() - 4);
    } else if !has_vfd_table {
        // No virtual FD >= 3 can ever be open; reject without touching host FDs or [r15 + 8192).
        code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]); // jmp ebadf
        ebadf_patches.push(code.len() - 4);
    } else {
        // vfd >= 1024 -> -EBADF
        code.extend_from_slice(&[0x49, 0x81, 0xFE]); // cmp r14, 1024
        code.extend_from_slice(&SC_VFD_MAX_FDS.to_le_bytes());
        code.extend_from_slice(&[0x0F, 0x83, 0x00, 0x00, 0x00, 0x00]); // jae ebadf
        ebadf_patches.push(code.len() - 4);

        // rcx = &vfd_table[vfd]; eax = tag_flags
        emit_load_reg_r15(code, REG_RCX, SC_VFD_BASE_OFF);
        code.extend_from_slice(&[0x4A, 0x8D, 0x0C, 0xF1]); // lea rcx, [rcx + r14*8]
        code.extend_from_slice(&[0x8B, 0x41, 0x04]); // mov eax, dword ptr [rcx + 4]
        code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x8E, 0x00, 0x00, 0x00, 0x00]); // test eax, eax; jle ebadf
        ebadf_patches.push(code.len() - 4);

        // Per-descriptor-kind capability enforcement BEFORE FD_CAN_WRITE check.
        if (cap & CAP_FS_WRITE) == 0 {
            code.extend_from_slice(&[
                0x89,
                0xC2,
                0x83,
                0xE2,
                SC_VFD_KIND_MASK,
                0x83,
                0xFA,
                SC_VFD_KIND_FILE,
                0x0F,
                0x84,
                0x00,
                0x00,
                0x00,
                0x00,
            ]); // mov edx, eax; and edx, 0x0F; cmp edx, 1; je eperm
            eperm_patches.push(code.len() - 4);
        }
        if (cap & CAP_NET) == 0 {
            code.extend_from_slice(&[
                0x89,
                0xC2,
                0x83,
                0xE2,
                SC_VFD_KIND_MASK,
                0x83,
                0xFA,
                SC_VFD_KIND_SOCKET,
                0x0F,
                0x84,
                0x00,
                0x00,
                0x00,
                0x00,
            ]); // mov edx, eax; and edx, 0x0F; cmp edx, 2; je eperm
            eperm_patches.push(code.len() - 4);
            code.extend_from_slice(&[
                0x89,
                0xC2,
                0x83,
                0xE2,
                SC_VFD_KIND_MASK,
                0x83,
                0xFA,
                SC_VFD_KIND_EVENTFD,
                0x0F,
                0x84,
                0x00,
                0x00,
                0x00,
                0x00,
            ]); // mov edx, eax; and edx, 0x0F; cmp edx, 4; je eperm
            eperm_patches.push(code.len() - 4);
        }
        // FD_KIND_EPOLL: requires CAP_NET (-EPERM if missing), else returns -EINVAL (-22).
        code.extend_from_slice(&[
            0x89,
            0xC2,
            0x83,
            0xE2,
            SC_VFD_KIND_MASK,
            0x83,
            0xFA,
            SC_VFD_KIND_EPOLL,
            0x0F,
            0x84,
            0x00,
            0x00,
            0x00,
            0x00,
        ]);
        if (cap & CAP_NET) == 0 {
            eperm_patches.push(code.len() - 4);
        } else {
            einval_patches.push(code.len() - 4);
        }

        // Verify descriptor was opened for writing.
        code.extend_from_slice(&[0xA8, SC_VFD_CAN_WRITE, 0x0F, 0x84, 0x00, 0x00, 0x00, 0x00]); // test al, 0x20; jz ebadf
        ebadf_patches.push(code.len() - 4);
        // Load os_fd into rdi.
        code.extend_from_slice(&[0x48, 0x63, 0x39]); // movsxd rdi, dword ptr [rcx]
    }

    // Route socket VFDs to SYS_sendto(..., MSG_NOSIGNAL, NULL, 0) so peer-closed / unconnected
    // TCP writes return -EPIPE (-32) instead of killing the standalone binary with SIGPIPE.
    let mut socket_sendto_patch: Option<usize> = None;
    if has_vfd_table && (cap & CAP_NET) != 0 {
        code.extend_from_slice(&[
            0x89,
            0xC2,
            0x83,
            0xE2,
            SC_VFD_KIND_MASK,
            0x83,
            0xFA,
            SC_VFD_KIND_SOCKET,
            0x0F,
            0x84,
            0x00,
            0x00,
            0x00,
            0x00,
        ]); // mov edx, eax; and edx, 0x0F; cmp edx, 2 (SOCKET); je do_sendto
        socket_sendto_patch = Some(code.len() - 4);
    }

    if let Some(p) = do_syscall_patch {
        let do_sys_pos = code.len();
        patch_rel32(code, p, do_sys_pos)?;
    }
    emit_mov_gpr_gpr(code, REG_RSI, REG_RBX);
    emit_alu64_rr(code, 0x03, REG_RSI, REG_R12);
    emit_mov_gpr_gpr(code, REG_RDX, REG_R13);
    let retry_pos = code.len();
    code.extend_from_slice(&[0xB8, 0x01, 0x00, 0x00, 0x00, 0x0F, 0x05]); // mov eax, 1 (SYS_write); syscall
    code.extend_from_slice(&[0x48, 0x83, 0xF8, 0xFC, 0x0F, 0x84, 0x00, 0x00, 0x00, 0x00]); // cmp rax, -4; je retry
    let eintr_patch = code.len() - 4;
    patch_rel32(code, eintr_patch, retry_pos)?;
    code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]); // jmp done
    let mut done_patches = vec![code.len() - 4];

    if let Some(p) = socket_sendto_patch {
        let do_sendto_pos = code.len();
        patch_rel32(code, p, do_sendto_pos)?;
        emit_mov_gpr_gpr(code, REG_RSI, REG_RBX);
        emit_alu64_rr(code, 0x03, REG_RSI, REG_R12);
        emit_mov_gpr_gpr(code, REG_RDX, REG_R13);
        code.extend_from_slice(&[0x41, 0xBA, 0x00, 0x40, 0x00, 0x00]); // mov r10d, 0x4000 (MSG_NOSIGNAL)
        code.extend_from_slice(&[0x45, 0x31, 0xC0, 0x45, 0x31, 0xC9]); // xor r8d, r8d; xor r9d, r9d
        let sendto_retry_pos = code.len();
        code.extend_from_slice(&[0xB8, 44, 0x00, 0x00, 0x00, 0x0F, 0x05]); // mov eax, 44 (SYS_sendto); syscall
        code.extend_from_slice(&[0x48, 0x83, 0xF8, 0xFC, 0x0F, 0x84, 0x00, 0x00, 0x00, 0x00]); // cmp rax, -4; je sendto_retry
        let sendto_eintr_patch = code.len() - 4;
        patch_rel32(code, sendto_eintr_patch, sendto_retry_pos)?;
        code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]); // jmp done
        done_patches.push(code.len() - 4);
    }

    if !ebadf_patches.is_empty() {
        let pos = code.len();
        for p in ebadf_patches {
            patch_rel32(code, p, pos)?;
        }
        #[expect(
            clippy::cast_sign_loss,
            reason = "negative Linux errno two's complement"
        )]
        emit_mov_gpr_imm64(code, REG_RAX, (-9_i64) as u64);
        code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]);
        done_patches.push(code.len() - 4);
    }
    if !einval_patches.is_empty() {
        let pos = code.len();
        for p in einval_patches {
            patch_rel32(code, p, pos)?;
        }
        #[expect(
            clippy::cast_sign_loss,
            reason = "negative Linux errno two's complement"
        )]
        emit_mov_gpr_imm64(code, REG_RAX, (-22_i64) as u64);
        code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]);
        done_patches.push(code.len() - 4);
    }
    if !eperm_patches.is_empty() {
        let pos = code.len();
        for p in eperm_patches {
            patch_rel32(code, p, pos)?;
        }
        #[expect(
            clippy::cast_sign_loss,
            reason = "negative Linux errno two's complement"
        )]
        emit_mov_gpr_imm64(code, REG_RAX, (-1_i64) as u64);
    }

    let done_pos = code.len();
    for p in done_patches {
        patch_rel32(code, p, done_pos)?;
    }
    emit_sc_restore_callee_from_r15(code);
    Ok(())
}

/// Emits `SysClose(fd)` with result in `REG_RAX` (preserves all callee-saved registers).
/// Only closes program-owned virtual FDs in `[r15 + 8192..16384)`, never inherited host descriptors.
/// When closing an `EVENTFD` VFD in a program that uses `ChanBindEventfd`, clears any matching
/// `CHAN_OFF_WAKEUP_FD` under each channel lock BEFORE calling `SYS_close` so a reused OS fd can
/// never receive a stale eventfd wakeup write.
fn emit_sc_sys_close(
    code: &mut Vec<u8>,
    has_vfd_table: bool,
    has_chan_bind_eventfd: bool,
    chans: &[Option<AotChanDecl>; MAX_CHAN_SLOTS],
    fd_home: ScHome,
    spill_base_slot: u32,
) -> Result<(), AotError> {
    emit_load_home_into_gpr(code, REG_RDI, fd_home, spill_base_slot);
    emit_sc_sys_close_body(code, has_vfd_table, has_chan_bind_eventfd, chans)
}

fn emit_sc_sys_close_body(
    code: &mut Vec<u8>,
    has_vfd_table: bool,
    has_chan_bind_eventfd: bool,
    chans: &[Option<AotChanDecl>; MAX_CHAN_SLOTS],
) -> Result<(), AotError> {
    if is_win64_target() {
        emit_sc_save_callee_to_r15(code);
        let mut ebadf_patches: Vec<usize> = Vec::new();
        let mut done_patches: Vec<usize> = Vec::new();
        code.extend_from_slice(&[0x48, 0x85, 0xFF, 0x0F, 0x88, 0, 0, 0, 0]);
        ebadf_patches.push(code.len() - 4);
        code.extend_from_slice(&[0x48, 0x83, 0xFF, 2, 0x0F, 0x86, 0, 0, 0, 0]);
        let eperm_patch = code.len() - 4;
        if !has_vfd_table {
            code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
            ebadf_patches.push(code.len() - 4);
        } else {
            // Validate `vfd < SC_VFD_MAX_FDS` (1024) before inspecting VFD table or channels so an
            // invalid 64-bit VFD with matching low 32 bits cannot unbind a live eventfd.
            code.extend_from_slice(&[0x48, 0x81, 0xFF]); // cmp rdi, 1024
            code.extend_from_slice(&SC_VFD_MAX_FDS.to_le_bytes());
            code.extend_from_slice(&[0x0F, 0x83, 0, 0, 0, 0]); // jae ebadf
            ebadf_patches.push(code.len() - 4);
            if has_chan_bind_eventfd && chans.iter().any(Option::is_some) {
                emit_load_reg_r15(code, REG_RCX, SC_VFD_BASE_OFF);
                code.extend_from_slice(&[0x48, 0x85, 0xC9, 0x0F, 0x84, 0, 0, 0, 0]); // test rcx, rcx; jz ebadf
                ebadf_patches.push(code.len() - 4);
                code.extend_from_slice(&[0x48, 0x89, 0xF8]); // mov rax, rdi
                code.extend_from_slice(&[0x48, 0xC1, 0xE0, 0x05]); // shl rax, 5 (32B Windows VFD stride)
                code.extend_from_slice(&[0x48, 0x01, 0xC1]); // add rcx, rax
                                                             // Atomically claim live tag_flags (`eax > 0`) -> VFD_TAG_CLAIMING (`0x8000_0000`)
                                                             // BEFORE locking channels and unbinding `CHAN_OFF_WAKEUP_FD`, matching Linux ordering
                                                             // so concurrent `ChanBindEventfd` cannot store a dying VFD and concurrent double-close
                                                             // losers exit `-EBADF` without unbinding a reused slot.
                code.extend_from_slice(&[0xBA, 0x00, 0x00, 0x00, 0x80]); // mov edx, VFD_TAG_CLAIMING
                code.extend_from_slice(&[0x8B, 0x41, 0x08]); // mov eax, dword ptr [rcx + 8]
                let claim_lp = code.len();
                code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x8E, 0, 0, 0, 0]); // test eax, eax; jle ebadf
                ebadf_patches.push(code.len() - 4);
                code.extend_from_slice(&[0xF0, 0x0F, 0xB1, 0x51, 0x08]); // lock cmpxchg dword ptr [rcx + 8], edx
                code.extend_from_slice(&[0x0F, 0x85, 0, 0, 0, 0]); // jnz claim_lp
                let claim_back = code.len() - 4;
                patch_rel32(code, claim_back, claim_lp)?;
                code.extend_from_slice(&[0x89, 0xC6]); // mov esi, eax (pass preclaimed tag to WinHelperStubKind::SysClose)
                code.extend_from_slice(&[
                    0x83,
                    0xE0,
                    SC_VFD_KIND_MASK,
                    0x83,
                    0xF8,
                    SC_VFD_KIND_EVENTFD,
                    0x0F,
                    0x85,
                    0,
                    0,
                    0,
                    0,
                ]); // and eax, 0x0F; cmp eax, EVENTFD; jne skip_unbind
                let skip_unbind = code.len() - 4;
                for chan in chans.iter().flatten() {
                    emit_chan_load_base_rbx(code, *chan);
                    emit_chan_lock_rbx(code);
                    code.extend_from_slice(&[0x39, 0x7B, CHAN_OFF_WAKEUP_FD, 0x75, 0x07]); // cmp [rbx+32], edi; jne +7
                    code.extend_from_slice(&[
                        0xC7,
                        0x43,
                        CHAN_OFF_WAKEUP_FD,
                        0xFF,
                        0xFF,
                        0xFF,
                        0xFF,
                    ]);
                    emit_chan_unlock_rbx(code);
                }
                let skip_unbind_pos = code.len();
                patch_rel32(code, skip_unbind, skip_unbind_pos)?;
            } else {
                code.extend_from_slice(&[0x31, 0xF6]); // xor esi, esi (not pre-claimed)
            }
            win64_call_helper(code, crate::aot_windows_rt::WinHelperStubKind::SysClose);
            code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
            done_patches.push(code.len() - 4);
        }
        let eperm_pos = code.len();
        patch_rel32(code, eperm_patch, eperm_pos)?;
        emit_mov_gpr_imm64(code, REG_RAX, (-1_i64).cast_unsigned());
        code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
        done_patches.push(code.len() - 4);
        let ebadf_pos = code.len();
        for p in ebadf_patches {
            patch_rel32(code, p, ebadf_pos)?;
        }
        emit_mov_gpr_imm64(code, REG_RAX, (-9_i64).cast_unsigned());
        let done_pos = code.len();
        for p in done_patches {
            patch_rel32(code, p, done_pos)?;
        }
        emit_sc_restore_callee_from_r15(code);
        return Ok(());
    }
    let mut ebadf_patches: Vec<usize> = Vec::new();
    let mut done_patches: Vec<usize> = Vec::new();

    // fd < 0 -> -EBADF (-9)
    code.extend_from_slice(&[0x48, 0x85, 0xFF, 0x0F, 0x88, 0x00, 0x00, 0x00, 0x00]); // test rdi, rdi; js ebadf
    ebadf_patches.push(code.len() - 4);
    // fd in {0, 1, 2} -> -EPERM (-1)
    code.extend_from_slice(&[0x48, 0x83, 0xFF, 0x02, 0x0F, 0x86, 0x00, 0x00, 0x00, 0x00]); // cmp rdi, 2; jbe eperm
    let eperm_patch = code.len() - 4;

    if !has_vfd_table {
        // No virtual FD >= 3 can ever be open; return -EBADF without calling SYS_close.
        code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]); // jmp ebadf
        ebadf_patches.push(code.len() - 4);
    } else {
        // vfd >= 1024 -> -EBADF (-9)
        code.extend_from_slice(&[0x48, 0x81, 0xFF]); // cmp rdi, 1024
        code.extend_from_slice(&SC_VFD_MAX_FDS.to_le_bytes());
        code.extend_from_slice(&[0x0F, 0x83, 0x00, 0x00, 0x00, 0x00]); // jae ebadf
        ebadf_patches.push(code.len() - 4);

        // rcx = &vfd_table[vfd]; atomically claim & clear [os_fd, tag_flags] via lock cmpxchg
        // to prevent double-close races across concurrent worker threads.
        emit_load_reg_r15(code, REG_RCX, SC_VFD_BASE_OFF);
        code.extend_from_slice(&[0x48, 0x8D, 0x0C, 0xF9]); // lea rcx, [rcx + rdi*8]
        let close_retry = code.len();
        code.extend_from_slice(&[0x48, 0x8B, 0x01]); // mov rax, qword ptr [rcx]
        code.extend_from_slice(&[0x48, 0x89, 0xC2]); // mov rdx, rax
        code.extend_from_slice(&[0x48, 0xC1, 0xFA, 0x20]); // sar rdx, 32 (signed tag_flags)
        code.extend_from_slice(&[0x85, 0xD2, 0x0F, 0x8E, 0x00, 0x00, 0x00, 0x00]); // test edx, edx; jle ebadf
        ebadf_patches.push(code.len() - 4);
        code.extend_from_slice(&[0x31, 0xF6]); // xor esi, esi
        code.extend_from_slice(&[0xF0, 0x48, 0x0F, 0xB1, 0x31]); // lock cmpxchg qword ptr [rcx], rsi
        code.extend_from_slice(&[0x0F, 0x85, 0x00, 0x00, 0x00, 0x00]); // jnz close_retry
        let close_retry_patch = code.len() - 4;
        patch_rel32(code, close_retry_patch, close_retry)?;
        code.extend_from_slice(&[0x48, 0x63, 0xF8]); // movsxd rdi, eax (os_fd)
        if has_chan_bind_eventfd && chans.iter().any(Option::is_some) {
            // If closing an eventfd VFD, clear any channel WAKEUP_FD matching edi under each
            // channel lock BEFORE SYS_close(rdi) so no stale wakeup can ever hit a reused OS fd.
            code.extend_from_slice(&[
                0x83,
                0xE2,
                SC_VFD_KIND_MASK,
                0x83,
                0xFA,
                SC_VFD_KIND_EVENTFD,
                0x0F,
                0x85,
                0x00,
                0x00,
                0x00,
                0x00,
            ]); // and edx, 0x0F; cmp edx, EVENTFD; jne skip_unbind
            let skip_unbind_patch = code.len() - 4;
            emit_store_r15_reg(code, REG_RBX, SC_R15_SAVE_OFF);
            for decl in chans.iter().flatten() {
                emit_chan_load_base_rbx(code, *decl);
                emit_chan_lock_rbx(code);
                // cmp dword ptr [rbx + CHAN_OFF_WAKEUP_FD], edi; jne +7
                code.extend_from_slice(&[0x39, 0x7B, CHAN_OFF_WAKEUP_FD, 0x75, 0x07]);
                // mov dword ptr [rbx + CHAN_OFF_WAKEUP_FD], -1 (7 bytes)
                code.extend_from_slice(&[0xC7, 0x43, CHAN_OFF_WAKEUP_FD, 0xFF, 0xFF, 0xFF, 0xFF]);
                emit_chan_unlock_rbx(code);
            }
            emit_load_reg_r15(code, REG_RBX, SC_R15_SAVE_OFF);
            let skip_unbind_pos = code.len();
            patch_rel32(code, skip_unbind_patch, skip_unbind_pos)?;
        }
        code.extend_from_slice(&[0xB8, 0x03, 0x00, 0x00, 0x00, 0x0F, 0x05]); // mov eax, 3 (SYS_close); syscall
                                                                             // Treat -EINTR (-4) as 0 per Linux close(2) semantics.
        code.extend_from_slice(&[0x48, 0x83, 0xF8, 0xFC, 0x0F, 0x85, 0x00, 0x00, 0x00, 0x00]); // cmp rax, -4; jne done
        done_patches.push(code.len() - 4);
        code.extend_from_slice(&[0x31, 0xC0, 0xE9, 0x00, 0x00, 0x00, 0x00]); // xor eax, eax; jmp done
        done_patches.push(code.len() - 4);
    }

    let ebadf_pos = code.len();
    for p in ebadf_patches {
        patch_rel32(code, p, ebadf_pos)?;
    }
    #[expect(
        clippy::cast_sign_loss,
        reason = "negative Linux errno two's complement"
    )]
    emit_mov_gpr_imm64(code, REG_RAX, (-9_i64) as u64);
    code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]);
    done_patches.push(code.len() - 4);

    let eperm_pos = code.len();
    patch_rel32(code, eperm_patch, eperm_pos)?;
    #[expect(
        clippy::cast_sign_loss,
        reason = "negative Linux errno two's complement"
    )]
    emit_mov_gpr_imm64(code, REG_RAX, (-1_i64) as u64);

    let done_pos = code.len();
    for p in done_patches {
        patch_rel32(code, p, done_pos)?;
    }
    Ok(())
}

/// Emits `SysStat` (both fd-mode `SYS_fstat` and path-mode `SYS_newfstatat`) writing 8 canonical
/// `I64` fields into `out_slot[out_off..out_off+8]`, with result in `REG_RAX`.
/// Resolves `fd` / relative `dirfd` through the program-owned virtual FD table (`[r15 + 8192..16384)`).
#[expect(
    clippy::too_many_arguments,
    reason = "complete self-contained SysStat x86_64 emitter for both fstat and newfstatat modes"
)]
fn emit_sc_sys_stat(
    code: &mut Vec<u8>,
    has_vfd_table: bool,
    fd_or_dirfd_home: ScHome,
    path_slot_opt: Option<usize>,
    path_off_home: Option<ScHome>,
    path_len_home: Option<ScHome>,
    flags_home: Option<ScHome>,
    out_slot: usize,
    out_off_home: ScHome,
    spill_base_slot: u32,
) -> Result<(), AotError> {
    emit_load_home_into_gpr(code, REG_RAX, fd_or_dirfd_home, spill_base_slot);
    emit_store_r15_reg(code, REG_RAX, SC_SYS_ARG0_OFF);
    emit_load_home_into_gpr(code, REG_RAX, out_off_home, spill_base_slot);
    emit_store_r15_reg(code, REG_RAX, SC_SYS_ARG1_OFF);
    if let Some(h) = path_off_home {
        emit_load_home_into_gpr(code, REG_RAX, h, spill_base_slot);
        emit_store_r15_reg(code, REG_RAX, SC_SYS_ARG2_OFF);
    }
    if let Some(h) = path_len_home {
        emit_load_home_into_gpr(code, REG_RAX, h, spill_base_slot);
        emit_store_r15_reg(code, REG_RAX, SC_SYS_ARG3_OFF);
    }
    if let Some(h) = flags_home {
        emit_load_home_into_gpr(code, REG_RAX, h, spill_base_slot);
        emit_store_r15_reg(code, REG_RAX, SC_SYS_ARG4_OFF);
    }

    emit_sc_save_callee_to_r15(code);

    let mut einval_patches: Vec<usize> = Vec::new();
    let mut enoent_patches: Vec<usize> = Vec::new();
    let mut enametoolong_patches: Vec<usize> = Vec::new();
    let mut enotdir_patches: Vec<usize> = Vec::new();
    let mut ebadf_patches: Vec<usize> = Vec::new();

    // 1. Validate path slice bounds (if path-mode) BEFORE host syscall.
    if let Some(path_slot) = path_slot_opt {
        emit_load_reg_r15(code, REG_R12, SC_SYS_ARG2_OFF);
        emit_load_reg_r15(code, REG_R13, SC_SYS_ARG3_OFF);
        emit_sc_check_region_slice_r12_r13(code, path_slot);
    }

    // 2. Validate output I64 region slice bounds (`out_off >= 0 && out_off + 8 <= out.len`) BEFORE host syscall.
    emit_load_reg_r15(code, REG_R12, SC_SYS_ARG1_OFF);
    emit_mov_gpr_imm64(code, REG_R13, 8);
    emit_sc_check_region_slice_r12_r13(code, out_slot);

    if is_win64_target() {
        let mut done_patches: Vec<usize> = Vec::new();
        if let Some(path_slot) = path_slot_opt {
            emit_load_reg_r15(code, REG_RBX, sc_region_off(path_slot, 0));
            emit_load_reg_r15(code, REG_R12, SC_SYS_ARG2_OFF);
            emit_load_reg_r15(code, REG_R13, SC_SYS_ARG3_OFF);
            emit_load_reg_r15(code, REG_R14, SC_SYS_ARG4_OFF);
            #[expect(clippy::cast_sign_loss, reason = "bitmask two's complement")]
            let disallowed_stat = (!ALLOWED_STAT_FLAGS) as u64;
            emit_movabs_reg(code, REG_RAX, disallowed_stat);
            emit_alu64_rr(code, 0x85, REG_R14, REG_RAX);
            code.extend_from_slice(&[0x0F, 0x85, 0, 0, 0, 0]);
            einval_patches.push(code.len() - 4);
            emit_sc_copy_validate_path(
                code,
                &mut enoent_patches,
                &mut enametoolong_patches,
                &mut einval_patches,
            )?;
            emit_load_reg_r15(code, REG_RDI, SC_SYS_ARG0_OFF); // dirfd
            emit_mov_gpr_gpr(code, REG_RSI, REG_R14); // flags
            emit_load_reg_r15(code, REG_RDX, sc_region_off(out_slot, 0));
            emit_load_reg_r15(code, REG_RAX, SC_SYS_ARG1_OFF);
            code.extend_from_slice(&[0x48, 0xC1, 0xE0, 0x03, 0x48, 0x01, 0xC2]); // rdx = out_base + out_off*8
            win64_call_helper(code, crate::aot_windows_rt::WinHelperStubKind::SysStatPath);
            code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
            done_patches.push(code.len() - 4);
        } else {
            if flags_home.is_some() {
                emit_load_reg_r15(code, REG_RAX, SC_SYS_ARG4_OFF);
                code.extend_from_slice(&[0x48, 0x85, 0xC0, 0x0F, 0x85, 0, 0, 0, 0]);
                einval_patches.push(code.len() - 4);
            }
            emit_load_reg_r15(code, REG_RDI, SC_SYS_ARG0_OFF); // vfd
            emit_load_reg_r15(code, REG_RDX, sc_region_off(out_slot, 0));
            emit_load_reg_r15(code, REG_RAX, SC_SYS_ARG1_OFF);
            code.extend_from_slice(&[0x48, 0xC1, 0xE0, 0x03, 0x48, 0x01, 0xC2]);
            win64_call_helper(code, crate::aot_windows_rt::WinHelperStubKind::SysStatFd);
            code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
            done_patches.push(code.len() - 4);
        }
        emit_sc_error_stubs(
            code,
            &[
                (&einval_patches, -22),
                (&enoent_patches, -2),
                (&enametoolong_patches, -36),
            ],
            &mut done_patches,
        )?;
        let done_pos = code.len();
        for p in done_patches {
            patch_rel32(code, p, done_pos)?;
        }
        emit_sc_restore_callee_from_r15(code);
        return Ok(());
    }

    // 3. Execute fstat or newfstatat into `[r15 + SC_SYS_STRUCT_OFF]`.
    if let Some(path_slot) = path_slot_opt {
        // Reload path slice registers for path copy & validation.
        emit_load_reg_r15(code, REG_RBX, sc_region_off(path_slot, 0));
        emit_load_reg_r15(code, REG_R12, SC_SYS_ARG2_OFF);
        emit_load_reg_r15(code, REG_R13, SC_SYS_ARG3_OFF);
        emit_load_reg_r15(code, REG_R14, SC_SYS_ARG4_OFF); // flags

        #[expect(clippy::cast_sign_loss, reason = "bitmask two's complement")]
        let disallowed_stat = (!ALLOWED_STAT_FLAGS) as u64;
        emit_movabs_reg(code, REG_RAX, disallowed_stat);
        emit_alu64_rr(code, 0x85, REG_R14, REG_RAX); // test r14, rax
        code.extend_from_slice(&[0x0F, 0x85, 0x00, 0x00, 0x00, 0x00]); // jnz einval
        einval_patches.push(code.len() - 4);

        emit_sc_copy_validate_path(
            code,
            &mut enoent_patches,
            &mut enametoolong_patches,
            &mut einval_patches,
        )?;

        emit_load_reg_r15(code, REG_RDI, SC_SYS_ARG0_OFF); // dirfd
        emit_lea_r15_disp(code, REG_RSI, SC_PATH_SCRATCH_OFF); // pathname
        emit_sc_resolve_relative_dirfd(
            code,
            has_vfd_table,
            &mut ebadf_patches,
            &mut enotdir_patches,
        )?;

        emit_lea_r15_disp(code, REG_RDX, SC_SYS_STRUCT_OFF); // statbuf
        emit_mov_gpr_gpr(code, REG_R10, REG_R14); // flags
        let retry_pos = code.len();
        code.extend_from_slice(&[0xB8, 0x06, 0x01, 0x00, 0x00, 0x0F, 0x05]); // mov eax, 262 (SYS_newfstatat); syscall
        code.extend_from_slice(&[0x48, 0x83, 0xF8, 0xFC, 0x0F, 0x84, 0x00, 0x00, 0x00, 0x00]);
        let eintr_patch = code.len() - 4;
        patch_rel32(code, eintr_patch, retry_pos)?;
    } else {
        if flags_home.is_some() {
            emit_load_reg_r15(code, REG_RAX, SC_SYS_ARG4_OFF);
            code.extend_from_slice(&[0x48, 0x85, 0xC0, 0x0F, 0x85, 0x00, 0x00, 0x00, 0x00]); // test rax, rax; jnz einval
            einval_patches.push(code.len() - 4);
        }
        emit_load_reg_r15(code, REG_RDI, SC_SYS_ARG0_OFF); // fd
        code.extend_from_slice(&[0x48, 0x83, 0xFF, 0x03, 0x0F, 0x8C, 0x00, 0x00, 0x00, 0x00]); // cmp rdi, 3; jl ebadf
        ebadf_patches.push(code.len() - 4);

        if !has_vfd_table {
            // No virtual FD >= 3 can ever be open; return -EBADF without calling SYS_fstat.
            code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]); // jmp ebadf
            ebadf_patches.push(code.len() - 4);
        } else {
            code.extend_from_slice(&[0x48, 0x81, 0xFF]); // cmp rdi, 1024
            code.extend_from_slice(&SC_VFD_MAX_FDS.to_le_bytes());
            code.extend_from_slice(&[0x0F, 0x83, 0x00, 0x00, 0x00, 0x00]); // jae ebadf
            ebadf_patches.push(code.len() - 4);

            emit_load_reg_r15(code, REG_RCX, SC_VFD_BASE_OFF);
            code.extend_from_slice(&[0x48, 0x8D, 0x0C, 0xF9]); // lea rcx, [rcx + rdi*8]
            code.extend_from_slice(&[0x8B, 0x41, 0x04]); // mov eax, dword ptr [rcx + 4]
            code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x8E, 0x00, 0x00, 0x00, 0x00]); // test eax, eax; jle ebadf
            ebadf_patches.push(code.len() - 4);
            code.extend_from_slice(&[
                0x83,
                0xE0,
                SC_VFD_KIND_MASK,
                0x83,
                0xF8,
                SC_VFD_KIND_FILE,
                0x0F,
                0x85,
                0x00,
                0x00,
                0x00,
                0x00,
            ]); // and eax, 0x0F; cmp eax, FD_KIND_FILE; jne ebadf
            ebadf_patches.push(code.len() - 4);
            code.extend_from_slice(&[0x48, 0x63, 0x39]); // movsxd rdi, dword ptr [rcx]

            emit_lea_r15_disp(code, REG_RSI, SC_SYS_STRUCT_OFF); // statbuf
            let retry_pos = code.len();
            code.extend_from_slice(&[0xB8, 0x05, 0x00, 0x00, 0x00, 0x0F, 0x05]); // mov eax, 5 (SYS_fstat); syscall
            code.extend_from_slice(&[0x48, 0x83, 0xF8, 0xFC, 0x0F, 0x84, 0x00, 0x00, 0x00, 0x00]);
            let eintr_patch = code.len() - 4;
            patch_rel32(code, eintr_patch, retry_pos)?;
        }
    }

    // If kernel returned negative -errno, jump straight to done (do not modify out_region).
    code.extend_from_slice(&[0x48, 0x85, 0xC0, 0x0F, 0x88, 0x00, 0x00, 0x00, 0x00]); // test rax, rax; js done
    let mut done_patches = vec![code.len() - 4];

    // Unpack canonical 8 I64 fields from Linux x86_64 `struct stat` at `[r15 + SC_SYS_STRUCT_OFF]`
    // into `out_slot[out_off..out_off+8]`.
    emit_load_reg_r15(code, REG_RBX, sc_region_off(out_slot, 0));
    emit_load_reg_r15(code, REG_RCX, SC_SYS_ARG1_OFF);
    code.extend_from_slice(&[0x48, 0x8D, 0x3C, 0xCB]); // lea rdi, [rbx + rcx*8]
    emit_lea_r15_disp(code, REG_RSI, SC_SYS_STRUCT_OFF);

    // [0] = st_size (+48, qword)
    code.extend_from_slice(&[0x48, 0x8B, 0x46, 48, 0x48, 0x89, 0x07]);
    // [1] = st_mode (+24, u32 zero-extended)
    code.extend_from_slice(&[0x8B, 0x46, 24, 0x48, 0x89, 0x47, 8]);
    // [2] = st_mtim.tv_sec (+88, qword)
    code.extend_from_slice(&[0x48, 0x8B, 0x46, 88, 0x48, 0x89, 0x47, 16]);
    // [3] = st_mtim.tv_nsec (+96, qword)
    code.extend_from_slice(&[0x48, 0x8B, 0x46, 96, 0x48, 0x89, 0x47, 24]);
    // [4] = st_ino (+8, qword)
    code.extend_from_slice(&[0x48, 0x8B, 0x46, 8, 0x48, 0x89, 0x47, 32]);
    // [5] = st_dev (+0, qword)
    code.extend_from_slice(&[0x48, 0x8B, 0x06, 0x48, 0x89, 0x47, 40]);
    // [6] = st_nlink (+16, qword)
    code.extend_from_slice(&[0x48, 0x8B, 0x46, 16, 0x48, 0x89, 0x47, 48]);
    // [7] = ((st_uid as i64) << 32) | (st_gid as i64) (+28 u32, +32 u32)
    code.extend_from_slice(&[
        0x8B, 0x46, 28, // mov eax, [rsi + 28]
        0x48, 0xC1, 0xE0, 32, // shl rax, 32
        0x8B, 0x56, 32, // mov edx, [rsi + 32]
        0x48, 0x09, 0xD0, // or rax, rdx
        0x48, 0x89, 0x47, 56, // mov [rdi + 56], rax
        0x31, 0xC0, // xor eax, eax (return 0)
    ]);
    code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]); // jmp done
    done_patches.push(code.len() - 4);

    let error_blocks: [(&[usize], i64); 5] = [
        (&einval_patches, -22),
        (&enoent_patches, -2),
        (&enametoolong_patches, -36),
        (&enotdir_patches, -20),
        (&ebadf_patches, -9),
    ];
    for (plist, errno) in error_blocks {
        if !plist.is_empty() {
            let pos = code.len();
            for &p in plist {
                patch_rel32(code, p, pos)?;
            }
            #[expect(
                clippy::cast_sign_loss,
                reason = "negative Linux errno two's complement"
            )]
            emit_mov_gpr_imm64(code, REG_RAX, errno as u64);
            code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]);
            done_patches.push(code.len() - 4);
        }
    }

    let done_pos = code.len();
    for p in done_patches {
        patch_rel32(code, p, done_pos)?;
    }
    emit_sc_restore_callee_from_r15(code);
    Ok(())
}

/// Emits `SysClockGettime(clock_id)` with result in `REG_RAX` (uses only caller-saved GPRs).
fn emit_sc_sys_clock_gettime(
    code: &mut Vec<u8>,
    clock_id_home: ScHome,
    spill_base_slot: u32,
) -> Result<(), AotError> {
    emit_load_home_into_gpr(code, REG_RDI, clock_id_home, spill_base_slot);
    if is_win64_target() {
        emit_sc_save_callee_to_r15(code);
        win64_call_helper(
            code,
            crate::aot_windows_rt::WinHelperStubKind::SysClockGettime,
        );
        emit_sc_restore_callee_from_r15(code);
        return Ok(());
    }
    // Unsigned compare: only 0 (CLOCK_REALTIME) and 1 (CLOCK_MONOTONIC) are valid.
    code.extend_from_slice(&[0x48, 0x83, 0xFF, 0x01, 0x0F, 0x87, 0x00, 0x00, 0x00, 0x00]); // cmp rdi, 1; ja einval
    let einval_patch = code.len() - 4;

    emit_lea_r15_disp(code, REG_RSI, SC_SYS_STRUCT_OFF);
    code.extend_from_slice(&[0xB8, 0xE4, 0x00, 0x00, 0x00, 0x0F, 0x05]); // mov eax, 228 (SYS_clock_gettime); syscall
    code.extend_from_slice(&[0x48, 0x85, 0xC0, 0x0F, 0x88, 0x00, 0x00, 0x00, 0x00]); // test rax, rax; js done
    let done_patch_err = code.len() - 4;

    // rax = tv_sec * 1_000_000_000 + tv_nsec
    emit_load_reg_r15(code, REG_RAX, SC_SYS_STRUCT_OFF);
    code.extend_from_slice(&[0x48, 0x69, 0xC0, 0x00, 0xCA, 0x9A, 0x3B]); // imul rax, rax, 1_000_000_000
    emit_load_reg_r15(code, REG_RDX, SC_SYS_STRUCT_OFF + 8);
    emit_alu64_rr(code, 0x03, REG_RAX, REG_RDX); // add rax, rdx
    code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]); // jmp done
    let done_patch_ok = code.len() - 4;

    let einval_pos = code.len();
    patch_rel32(code, einval_patch, einval_pos)?;
    #[expect(
        clippy::cast_sign_loss,
        reason = "negative Linux errno two's complement"
    )]
    emit_mov_gpr_imm64(code, REG_RAX, (-22_i64) as u64);

    let done_pos = code.len();
    patch_rel32(code, done_patch_err, done_pos)?;
    patch_rel32(code, done_patch_ok, done_pos)?;
    Ok(())
}

/// Emits `SysExit(code)` clamping `code` to `0..=63` and invoking `SYS_exit_group (231)`.
fn emit_sc_sys_exit_clamped(code: &mut Vec<u8>, code_home: ScHome, spill_base_slot: u32) {
    emit_load_home_into_gpr(code, REG_RDI, code_home, spill_base_slot);
    code.extend_from_slice(&[0x31, 0xC0]); // xor eax, eax
    code.extend_from_slice(&[0x48, 0x85, 0xFF]); // test rdi, rdi
    code.extend_from_slice(&[0x48, 0x0F, 0x48, 0xF8]); // cmovs rdi, rax (code < 0 -> 0)
    code.extend_from_slice(&[0xB8, 0x3F, 0x00, 0x00, 0x00]); // mov eax, 63
    code.extend_from_slice(&[0x48, 0x83, 0xFF, 0x3F]); // cmp rdi, 63
    code.extend_from_slice(&[0x48, 0x0F, 0x4F, 0xF8]); // cmovg rdi, rax (code > 63 -> 63)
    if is_win64_target() {
        code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]); // jmp win_exit_process_stub
        let patch_pos = code.len() - 4;
        WIN64_EXIT_JUMPS.with(|v| v.borrow_mut().push(patch_pos));
    } else {
        code.extend_from_slice(&[0xB8, 0xE7, 0x00, 0x00, 0x00]); // mov eax, 231 (SYS_exit_group)
        code.extend_from_slice(&[0x0F, 0x05]); // syscall
    }
}

/// Scans `[r15 + SC_VFD_BASE_OFF]` (`vfd = 3..1024`) for the lowest free slot (`tag_flags == 0`),
/// atomically claims it with `SC_VFD_TAG_CLAIMING` via `lock cmpxchg`, and leaves `vfd` in `REG_R8`
/// (preserved across Linux syscalls) or jumps to `emfile_patches`.
fn emit_sc_vfd_alloc_slot_r8(
    code: &mut Vec<u8>,
    emfile_patches: &mut Vec<usize>,
) -> Result<(), AotError> {
    code.extend_from_slice(&[0x41, 0xB8, 0x03, 0x00, 0x00, 0x00]); // mov r8d, 3
    emit_load_reg_r15(code, REG_RCX, SC_VFD_BASE_OFF);
    code.extend_from_slice(&[0x48, 0x83, 0xC1, 24]); // add rcx, 3 * 8
    let scan_loop = code.len();
    code.extend_from_slice(&[0x8B, 0x41, 0x04]); // mov eax, dword ptr [rcx + 4]
    code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x85, 0x00, 0x00, 0x00, 0x00]); // test eax, eax; jnz next_slot
    let next_slot_patch = code.len() - 4;
    // eax == 0; try atomic claim: lock cmpxchg dword ptr [rcx + 4], SC_VFD_TAG_CLAIMING
    code.push(0xBA); // mov edx, imm32
    code.extend_from_slice(&SC_VFD_TAG_CLAIMING.to_le_bytes());
    code.extend_from_slice(&[0xF0, 0x0F, 0xB1, 0x51, 0x04]); // lock cmpxchg dword ptr [rcx + 4], edx
    code.extend_from_slice(&[0x0F, 0x84, 0x00, 0x00, 0x00, 0x00]); // jz found
    let found_patch = code.len() - 4;
    let next_slot_pos = code.len();
    patch_rel32(code, next_slot_patch, next_slot_pos)?;
    code.extend_from_slice(&[0x48, 0x83, 0xC1, 0x08]); // add rcx, 8
    code.extend_from_slice(&[0x49, 0xFF, 0xC0]); // inc r8
    code.extend_from_slice(&[0x49, 0x81, 0xF8]); // cmp r8, 1024
    code.extend_from_slice(&SC_VFD_MAX_FDS.to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x82, 0x00, 0x00, 0x00, 0x00]); // jb scan_loop
    let back_patch = code.len() - 4;
    patch_rel32(code, back_patch, scan_loop)?;
    code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]); // jmp emfile
    emfile_patches.push(code.len() - 4);
    let found_pos = code.len();
    patch_rel32(code, found_patch, found_pos)?;
    Ok(())
}

/// Releases a previously claimed VFD slot in `REG_R8` (`tag_flags = 0`) when the underlying
/// Linux syscall fails, preserving `REG_RAX` (negative `-errno`).
fn emit_sc_vfd_release_r8(code: &mut Vec<u8>) {
    emit_load_reg_r15(code, REG_RCX, SC_VFD_BASE_OFF);
    code.extend_from_slice(&[0x4A, 0x8D, 0x0C, 0xC1]); // lea rcx, [rcx + r8*8]
    code.extend_from_slice(&[0xC7, 0x41, 0x04, 0x00, 0x00, 0x00, 0x00]); // mov dword ptr [rcx + 4], 0
}

/// If kernel `os_fd` in `REG_RAX` is `< 3` (parent closed stdio), relocates it to `>= 3` via
/// `SYS_fcntl(F_DUPFD_CLOEXEC = 1030, 3)` + `SYS_close(old)`, preserving `r8`/`rbx`/`r12`/`r13`/`r14`/`r15`.
fn emit_sc_relocate_os_fd_ge3(
    code: &mut Vec<u8>,
    done_patches: &mut Vec<usize>,
) -> Result<(), AotError> {
    code.extend_from_slice(&[0x48, 0x83, 0xF8, 0x03, 0x0F, 0x83, 0x00, 0x00, 0x00, 0x00]); // cmp rax, 3; jae ok
    let ok_patch = code.len() - 4;
    emit_mov_gpr_gpr(code, REG_R9, REG_RAX);
    emit_mov_gpr_gpr(code, REG_RDI, REG_R9);
    code.extend_from_slice(&[0xBE, 0x06, 0x04, 0x00, 0x00]); // mov esi, 1030 (F_DUPFD_CLOEXEC)
    code.extend_from_slice(&[0xBA, 0x03, 0x00, 0x00, 0x00]); // mov edx, 3
    code.extend_from_slice(&[0xB8, 0x48, 0x00, 0x00, 0x00, 0x0F, 0x05]); // mov eax, 72 (SYS_fcntl); syscall
    emit_mov_gpr_gpr(code, REG_R10, REG_RAX);
    emit_mov_gpr_gpr(code, REG_RDI, REG_R9);
    code.extend_from_slice(&[0xB8, 0x03, 0x00, 0x00, 0x00, 0x0F, 0x05]); // mov eax, 3 (SYS_close); syscall
    emit_mov_gpr_gpr(code, REG_RAX, REG_R10);
    code.extend_from_slice(&[0x48, 0x85, 0xC0, 0x0F, 0x88, 0x00, 0x00, 0x00, 0x00]); // test rax, rax; js done
    done_patches.push(code.len() - 4);
    let ok_pos = code.len();
    patch_rel32(code, ok_patch, ok_pos)?;
    Ok(())
}

/// Resolves guest socket `vfd` in `REG_R14` through the virtual FD table (`[r15 + 8192..16384)`).
/// Jumps to `ebadf_patches` (`-9`) on `< 0` or unallocated `>= 3`, and `enotsock_patches` (`-88`)
/// on `0..=2` or non-socket owned FDs. Leaves `os_fd` in `REG_RDI`, `tag_flags` in `eax`, and entry ptr in `REG_RCX`.
fn emit_sc_resolve_socket_vfd(
    code: &mut Vec<u8>,
    has_vfd_table: bool,
    ebadf_patches: &mut Vec<usize>,
    enotsock_patches: &mut Vec<usize>,
) {
    // r14 < 0 -> -EBADF
    code.extend_from_slice(&[0x4D, 0x85, 0xF6, 0x0F, 0x88, 0x00, 0x00, 0x00, 0x00]);
    ebadf_patches.push(code.len() - 4);
    // 0 <= r14 <= 2 -> -ENOTSOCK
    code.extend_from_slice(&[0x49, 0x83, 0xFE, 0x02, 0x0F, 0x86, 0x00, 0x00, 0x00, 0x00]);
    enotsock_patches.push(code.len() - 4);
    if !has_vfd_table {
        code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]);
        ebadf_patches.push(code.len() - 4);
    } else {
        // r14 >= 1024 -> -EBADF
        code.extend_from_slice(&[0x49, 0x81, 0xFE]);
        code.extend_from_slice(&SC_VFD_MAX_FDS.to_le_bytes());
        code.extend_from_slice(&[0x0F, 0x83, 0x00, 0x00, 0x00, 0x00]);
        ebadf_patches.push(code.len() - 4);
        emit_load_reg_r15(code, REG_RCX, SC_VFD_BASE_OFF);
        code.extend_from_slice(&[0x4A, 0x8D, 0x0C, 0xF1]); // lea rcx, [rcx + r14*8]
        code.extend_from_slice(&[0x8B, 0x41, 0x04]); // mov eax, dword ptr [rcx + 4]
        code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x8E, 0x00, 0x00, 0x00, 0x00]); // test eax, eax; jle ebadf
        ebadf_patches.push(code.len() - 4);
        code.extend_from_slice(&[
            0x89,
            0xC2,
            0x83,
            0xE2,
            SC_VFD_KIND_MASK,
            0x83,
            0xFA,
            SC_VFD_KIND_SOCKET,
            0x0F,
            0x85,
            0x00,
            0x00,
            0x00,
            0x00,
        ]); // mov edx, eax; and edx, 0x0F; cmp edx, 2; jne enotsock
        enotsock_patches.push(code.len() - 4);
        code.extend_from_slice(&[0x48, 0x63, 0x39]); // movsxd rdi, dword ptr [rcx]
    }
}

/// Resolves guest epoll `epfd` in `REG_R14` through the virtual FD table (`[r15 + 8192..16384)`).
/// Jumps to `ebadf_patches` (`-9`) on `< 0` or unallocated `>= 3`, and `einval_patches` (`-22`)
/// on `0..=2` or non-epoll owned FDs. Leaves `os_epfd` in `REG_RDI`.
fn emit_sc_resolve_epoll_vfd(
    code: &mut Vec<u8>,
    has_vfd_table: bool,
    ebadf_patches: &mut Vec<usize>,
    einval_patches: &mut Vec<usize>,
) {
    // r14 < 0 -> -EBADF
    code.extend_from_slice(&[0x4D, 0x85, 0xF6, 0x0F, 0x88, 0x00, 0x00, 0x00, 0x00]);
    ebadf_patches.push(code.len() - 4);
    // 0 <= r14 <= 2 -> -EINVAL
    code.extend_from_slice(&[0x49, 0x83, 0xFE, 0x02, 0x0F, 0x86, 0x00, 0x00, 0x00, 0x00]);
    einval_patches.push(code.len() - 4);
    if !has_vfd_table {
        code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]);
        ebadf_patches.push(code.len() - 4);
    } else {
        code.extend_from_slice(&[0x49, 0x81, 0xFE]);
        code.extend_from_slice(&SC_VFD_MAX_FDS.to_le_bytes());
        code.extend_from_slice(&[0x0F, 0x83, 0x00, 0x00, 0x00, 0x00]);
        ebadf_patches.push(code.len() - 4);
        emit_load_reg_r15(code, REG_RCX, SC_VFD_BASE_OFF);
        code.extend_from_slice(&[0x4A, 0x8D, 0x0C, 0xF1]); // lea rcx, [rcx + r14*8]
        code.extend_from_slice(&[0x8B, 0x41, 0x04]); // mov eax, dword ptr [rcx + 4]
        code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x8E, 0x00, 0x00, 0x00, 0x00]); // test eax, eax; jle ebadf
        ebadf_patches.push(code.len() - 4);
        code.extend_from_slice(&[
            0x89,
            0xC2,
            0x83,
            0xE2,
            SC_VFD_KIND_MASK,
            0x83,
            0xFA,
            SC_VFD_KIND_EPOLL,
            0x0F,
            0x85,
            0x00,
            0x00,
            0x00,
            0x00,
        ]); // mov edx, eax; and edx, 0x0F; cmp edx, 3; jne einval
        einval_patches.push(code.len() - 4);
        code.extend_from_slice(&[0x48, 0x63, 0x39]); // movsxd rdi, dword ptr [rcx]
    }
}

/// Validates `sockaddr` byte length (`rdx`) and `sa_family` (`word ptr [rsi]`) against the socket's
/// `SC_VFD_SOCK_IPV6` flag in `eax`. Jumps to `einval_patches` (`-22`) on mismatch. Clobbers `rcx`.
fn emit_sc_validate_sockaddr_in_rsi_rdx(
    code: &mut Vec<u8>,
    einval_patches: &mut Vec<usize>,
) -> Result<(), AotError> {
    code.extend_from_slice(&[0xA8, SC_VFD_SOCK_IPV6, 0x0F, 0x85, 0x00, 0x00, 0x00, 0x00]); // test al, 0x40; jnz v6
    let v6_patch = code.len() - 4;
    // IPv4: require rdx == 16 and word ptr [rsi] == 2 (AF_INET).
    code.extend_from_slice(&[0x48, 0x83, 0xFA, 16, 0x0F, 0x85, 0x00, 0x00, 0x00, 0x00]);
    einval_patches.push(code.len() - 4);
    code.extend_from_slice(&[0x0F, 0xB7, 0x0E]); // movzx ecx, word ptr [rsi]
    code.extend_from_slice(&[0x83, 0xF9, 2, 0x0F, 0x85, 0x00, 0x00, 0x00, 0x00]);
    einval_patches.push(code.len() - 4);
    code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]); // jmp ok
    let ok_patch = code.len() - 4;

    let v6_pos = code.len();
    patch_rel32(code, v6_patch, v6_pos)?;
    // IPv6: require rdx == 28 and word ptr [rsi] == 10 (AF_INET6).
    code.extend_from_slice(&[0x48, 0x83, 0xFA, 28, 0x0F, 0x85, 0x00, 0x00, 0x00, 0x00]);
    einval_patches.push(code.len() - 4);
    code.extend_from_slice(&[0x0F, 0xB7, 0x0E]); // movzx ecx, word ptr [rsi]
    code.extend_from_slice(&[0x83, 0xF9, 10, 0x0F, 0x85, 0x00, 0x00, 0x00, 0x00]);
    einval_patches.push(code.len() - 4);

    let ok_pos = code.len();
    patch_rel32(code, ok_patch, ok_pos)?;
    Ok(())
}

fn emit_sc_error_stubs(
    code: &mut Vec<u8>,
    blocks: &[(&[usize], i64)],
    done_patches: &mut Vec<usize>,
) -> Result<(), AotError> {
    for &(plist, errno) in blocks {
        if !plist.is_empty() {
            let pos = code.len();
            for &p in plist {
                patch_rel32(code, p, pos)?;
            }
            #[expect(
                clippy::cast_sign_loss,
                reason = "negative Linux errno two's complement"
            )]
            emit_mov_gpr_imm64(code, REG_RAX, errno as u64);
            code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]);
            done_patches.push(code.len() - 4);
        }
    }
    Ok(())
}

/// Emits `SysSocket(domain, sock_type, flags)` with pre-validation before `SYS_socket (41)`
/// and Virtual FD Table registration (`[r15 + 8192..16384)`).
fn emit_sc_sys_socket(
    code: &mut Vec<u8>,
    domain_home: ScHome,
    type_home: ScHome,
    flags_home: ScHome,
    spill_base_slot: u32,
) -> Result<(), AotError> {
    emit_load_home_into_gpr(code, REG_RAX, domain_home, spill_base_slot);
    emit_store_r15_reg(code, REG_RAX, SC_SYS_ARG0_OFF);
    emit_load_home_into_gpr(code, REG_RAX, type_home, spill_base_slot);
    emit_store_r15_reg(code, REG_RAX, SC_SYS_ARG1_OFF);
    emit_load_home_into_gpr(code, REG_RAX, flags_home, spill_base_slot);
    emit_store_r15_reg(code, REG_RAX, SC_SYS_ARG2_OFF);

    emit_sc_save_callee_to_r15(code);

    if is_win64_target() {
        emit_load_reg_r15(code, REG_RDI, SC_SYS_ARG0_OFF);
        emit_load_reg_r15(code, REG_RSI, SC_SYS_ARG1_OFF);
        emit_load_reg_r15(code, REG_RDX, SC_SYS_ARG2_OFF);
        win64_call_helper(code, crate::aot_windows_rt::WinHelperStubKind::SysSocket);
        emit_sc_restore_callee_from_r15(code);
        return Ok(());
    }

    let mut eafnosupport_patches: Vec<usize> = Vec::new();
    let mut einval_patches: Vec<usize> = Vec::new();
    let mut emfile_patches: Vec<usize> = Vec::new();

    // 1. Validate domain in {2 (AF_INET), 10 (AF_INET6)} -> else -97 (-EAFNOSUPPORT).
    emit_load_reg_r15(code, REG_R12, SC_SYS_ARG0_OFF); // domain
    code.extend_from_slice(&[0x49, 0x83, 0xFC, 2, 0x0F, 0x84, 0x00, 0x00, 0x00, 0x00]); // cmp r12, 2; je dom_ok
    let dom_ok_1 = code.len() - 4;
    code.extend_from_slice(&[0x49, 0x83, 0xFC, 10, 0x0F, 0x85, 0x00, 0x00, 0x00, 0x00]); // cmp r12, 10; jne eafnosupport
    eafnosupport_patches.push(code.len() - 4);
    let dom_ok_pos = code.len();
    patch_rel32(code, dom_ok_1, dom_ok_pos)?;

    // 2. Validate flags subset of ALLOWED_SOCK_FLAGS -> else -22 (-EINVAL).
    emit_load_reg_r15(code, REG_R14, SC_SYS_ARG2_OFF); // flags
    #[expect(clippy::cast_sign_loss, reason = "bitmask two's complement")]
    let disallowed_sock_flags = (!ALLOWED_SOCK_FLAGS) as u64;
    emit_movabs_reg(code, REG_RAX, disallowed_sock_flags);
    emit_alu64_rr(code, 0x85, REG_R14, REG_RAX); // test r14, rax
    code.extend_from_slice(&[0x0F, 0x85, 0x00, 0x00, 0x00, 0x00]); // jnz einval
    einval_patches.push(code.len() - 4);

    // 3. Validate base_type = sock_type & !ALLOWED_SOCK_FLAGS in {1 (SOCK_STREAM), 2 (SOCK_DGRAM)}.
    emit_load_reg_r15(code, REG_R13, SC_SYS_ARG1_OFF); // sock_type
    emit_mov_gpr_gpr(code, REG_RBX, REG_R13);
    emit_alu64_rr(code, 0x23, REG_RBX, REG_RAX); // rbx = sock_type & !ALLOWED_SOCK_FLAGS
    code.extend_from_slice(&[0x48, 0x83, 0xFB, 1, 0x0F, 0x84, 0x00, 0x00, 0x00, 0x00]); // cmp rbx, 1; je type_ok
    let type_ok_1 = code.len() - 4;
    code.extend_from_slice(&[0x48, 0x83, 0xFB, 2, 0x0F, 0x85, 0x00, 0x00, 0x00, 0x00]); // cmp rbx, 2; jne einval
    einval_patches.push(code.len() - 4);
    let type_ok_pos = code.len();
    patch_rel32(code, type_ok_1, type_ok_pos)?;

    // 4. Allocate lowest free vfd in 3..1024 BEFORE invoking SYS_socket.
    emit_sc_vfd_alloc_slot_r8(code, &mut emfile_patches)?;

    // 5. Invoke SYS_socket(domain, sock_type | flags | SOCK_CLOEXEC, 0).
    emit_mov_gpr_gpr(code, REG_RDI, REG_R12);
    emit_mov_gpr_gpr(code, REG_RSI, REG_R13);
    emit_alu64_rr(code, 0x0B, REG_RSI, REG_R14); // or rsi, flags
    let cloexec_bits = SYS_SOCK_CLOEXEC as u64;
    emit_movabs_reg(code, REG_RAX, cloexec_bits);
    emit_alu64_rr(code, 0x0B, REG_RSI, REG_RAX); // or rsi, SOCK_CLOEXEC
    code.extend_from_slice(&[0x31, 0xD2]); // xor edx, edx (protocol = 0)
    code.extend_from_slice(&[0xB8, 41, 0x00, 0x00, 0x00, 0x0F, 0x05]); // mov eax, 41 (SYS_socket); syscall

    code.extend_from_slice(&[0x48, 0x85, 0xC0, 0x0F, 0x88, 0x00, 0x00, 0x00, 0x00]); // test rax, rax; js release_fail
    let mut release_fail_patches = vec![code.len() - 4];

    emit_sc_relocate_os_fd_ge3(code, &mut release_fail_patches)?;

    // Build tag_flags in edx: KIND_SOCKET | CAN_READ | CAN_WRITE | (IPV6 if r12==10) | (DGRAM if rbx==2).
    code.extend_from_slice(&[
        0xBA,
        SC_VFD_KIND_SOCKET | SC_VFD_CAN_READ | SC_VFD_CAN_WRITE,
        0x00,
        0x00,
        0x00,
    ]);
    code.extend_from_slice(&[
        0x49,
        0x83,
        0xFC,
        10,
        0x75,
        0x03,
        0x83,
        0xCA,
        SC_VFD_SOCK_IPV6,
    ]); // cmp r12, 10; jne +3; or edx, 0x40
    code.extend_from_slice(&[
        0x48,
        0x83,
        0xFB,
        2,
        0x75,
        0x06,
        0x81,
        0xCA,
        SC_VFD_SOCK_DGRAM,
        0x00,
        0x00,
        0x00,
    ]); // cmp rbx, 2; jne +6; or edx, 0x80

    emit_load_reg_r15(code, REG_RCX, SC_VFD_BASE_OFF);
    code.extend_from_slice(&[0x4A, 0x8D, 0x0C, 0xC1]); // lea rcx, [rcx + r8*8]
    code.extend_from_slice(&[0x89, 0x01]); // mov dword ptr [rcx], eax
    code.extend_from_slice(&[0x89, 0x51, 0x04]); // mov dword ptr [rcx + 4], edx
    emit_mov_gpr_gpr(code, REG_RAX, REG_R8);
    code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]); // jmp done
    let mut done_patches = vec![code.len() - 4];

    let release_fail_pos = code.len();
    for p in release_fail_patches {
        patch_rel32(code, p, release_fail_pos)?;
    }
    emit_sc_vfd_release_r8(code);
    code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]);
    done_patches.push(code.len() - 4);

    emit_sc_error_stubs(
        code,
        &[
            (&eafnosupport_patches, -97),
            (&einval_patches, -22),
            (&emfile_patches, -24),
        ],
        &mut done_patches,
    )?;

    let done_pos = code.len();
    for p in done_patches {
        patch_rel32(code, p, done_pos)?;
    }
    emit_sc_restore_callee_from_r15(code);
    Ok(())
}

/// Emits `SysSetsockopt(fd, opt_kind, val)` via `SYS_setsockopt (54)` (`1 = SO_REUSEADDR`, `2 = TCP_NODELAY`).
fn emit_sc_sys_setsockopt(
    code: &mut Vec<u8>,
    has_vfd_table: bool,
    fd_home: ScHome,
    opt_kind_home: ScHome,
    val_home: ScHome,
    spill_base_slot: u32,
) -> Result<(), AotError> {
    emit_load_home_into_gpr(code, REG_RAX, fd_home, spill_base_slot);
    emit_store_r15_reg(code, REG_RAX, SC_SYS_ARG0_OFF);
    emit_load_home_into_gpr(code, REG_RAX, opt_kind_home, spill_base_slot);
    emit_store_r15_reg(code, REG_RAX, SC_SYS_ARG1_OFF);
    emit_load_home_into_gpr(code, REG_RAX, val_home, spill_base_slot);
    emit_store_r15_reg(code, REG_RAX, SC_SYS_ARG2_OFF);

    emit_sc_sys_setsockopt_body(code, has_vfd_table)
}

fn emit_sc_sys_setsockopt_body(code: &mut Vec<u8>, has_vfd_table: bool) -> Result<(), AotError> {
    emit_sc_save_callee_to_r15(code);

    if is_win64_target() {
        emit_load_reg_r15(code, REG_RDI, SC_SYS_ARG0_OFF);
        emit_load_reg_r15(code, REG_RSI, SC_SYS_ARG1_OFF);
        emit_load_reg_r15(code, REG_RDX, SC_SYS_ARG2_OFF);
        win64_call_helper(
            code,
            crate::aot_windows_rt::WinHelperStubKind::SysSetsockopt,
        );
        emit_sc_restore_callee_from_r15(code);
        return Ok(());
    }

    let mut ebadf_patches: Vec<usize> = Vec::new();
    let mut enotsock_patches: Vec<usize> = Vec::new();
    let mut enoprotoopt_patches: Vec<usize> = Vec::new();
    let mut eopnotsupp_patches: Vec<usize> = Vec::new();
    let mut done_patches: Vec<usize> = Vec::new();

    emit_load_reg_r15(code, REG_R14, SC_SYS_ARG0_OFF);
    emit_sc_resolve_socket_vfd(
        code,
        has_vfd_table,
        &mut ebadf_patches,
        &mut enotsock_patches,
    );
    if has_vfd_table {
        emit_mov_gpr_gpr(code, REG_R13, REG_RAX); // save tag_flags
        emit_load_reg_r15(code, REG_RCX, SC_SYS_ARG1_OFF); // opt_kind

        code.extend_from_slice(&[0x48, 0x83, 0xF9, 1, 0x0F, 0x85, 0x00, 0x00, 0x00, 0x00]); // cmp rcx, 1; jne check_nodelay
        let check_nodelay_patch = code.len() - 4;
        code.extend_from_slice(&[0xBE, 1, 0x00, 0x00, 0x00]); // mov esi, 1 (SOL_SOCKET)
        code.extend_from_slice(&[0xBA, 2, 0x00, 0x00, 0x00]); // mov edx, 2 (SO_REUSEADDR)
        code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]); // jmp do_opt
        let do_opt_patch = code.len() - 4;

        let check_nodelay_pos = code.len();
        patch_rel32(code, check_nodelay_patch, check_nodelay_pos)?;
        code.extend_from_slice(&[0x48, 0x83, 0xF9, 2, 0x0F, 0x85, 0x00, 0x00, 0x00, 0x00]); // cmp rcx, 2; jne check_reuseport
        let check_reuseport_patch = code.len() - 4;
        // Reject TCP_NODELAY on UDP sockets with -95 (-EOPNOTSUPP), matching Tier 0.
        code.extend_from_slice(&[
            0x41,
            0xF6,
            0xC5,
            SC_VFD_SOCK_DGRAM,
            0x0F,
            0x85,
            0x00,
            0x00,
            0x00,
            0x00,
        ]);
        eopnotsupp_patches.push(code.len() - 4);
        code.extend_from_slice(&[0xBE, 6, 0x00, 0x00, 0x00]); // mov esi, 6 (IPPROTO_TCP)
        code.extend_from_slice(&[0xBA, 1, 0x00, 0x00, 0x00]); // mov edx, 1 (TCP_NODELAY)
        code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]); // jmp do_opt
        let do_opt_patch2 = code.len() - 4;

        let check_reuseport_pos = code.len();
        patch_rel32(code, check_reuseport_patch, check_reuseport_pos)?;
        code.extend_from_slice(&[0x48, 0x83, 0xF9, 3, 0x0F, 0x85, 0x00, 0x00, 0x00, 0x00]); // cmp rcx, 3; jne enoprotoopt
        enoprotoopt_patches.push(code.len() - 4);
        code.extend_from_slice(&[0xBE, 1, 0x00, 0x00, 0x00]); // mov esi, 1 (SOL_SOCKET)
        code.extend_from_slice(&[0xBA, 15, 0x00, 0x00, 0x00]); // mov edx, 15 (SO_REUSEPORT)

        let do_opt_pos = code.len();
        patch_rel32(code, do_opt_patch, do_opt_pos)?;
        patch_rel32(code, do_opt_patch2, do_opt_pos)?;
        emit_load_reg_r15(code, REG_RAX, SC_SYS_ARG2_OFF);
        code.extend_from_slice(&[0x31, 0xC9, 0x48, 0x85, 0xC0, 0x0F, 0x95, 0xC1]); // xor ecx, ecx; test rax, rax; setne cl
        emit_lea_r15_disp(code, REG_R10, SC_NET_SCRATCH_OFF);
        code.extend_from_slice(&[0x41, 0x89, 0x0A]); // mov dword ptr [r10], ecx
        code.extend_from_slice(&[0x41, 0xB8, 4, 0x00, 0x00, 0x00]); // mov r8d, 4
        code.extend_from_slice(&[0xB8, 54, 0x00, 0x00, 0x00, 0x0F, 0x05]); // mov eax, 54 (SYS_setsockopt); syscall
        code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]); // jmp done
        done_patches.push(code.len() - 4);
    }

    emit_sc_error_stubs(
        code,
        &[
            (&ebadf_patches, -9),
            (&enotsock_patches, -88),
            (&enoprotoopt_patches, -92),
            (&eopnotsupp_patches, -95),
        ],
        &mut done_patches,
    )?;

    let done_pos = code.len();
    for p in done_patches {
        patch_rel32(code, p, done_pos)?;
    }
    emit_sc_restore_callee_from_r15(code);
    Ok(())
}

/// Emits `SysBind` (`syscall 49`) or `SysConnect` (`syscall 42`) with region bounds check (`exit 71`),
/// virtual FD resolution, and `(addr_len, sa_family)` validation.
#[expect(
    clippy::too_many_arguments,
    reason = "complete self-contained SysBind/SysConnect x86_64 emitter"
)]
fn emit_sc_sys_bind_or_connect(
    code: &mut Vec<u8>,
    is_connect: bool,
    has_vfd_table: bool,
    addr_slot: usize,
    fd_home: ScHome,
    addr_off_home: ScHome,
    addr_len_home: ScHome,
    spill_base_slot: u32,
) -> Result<(), AotError> {
    emit_load_home_into_gpr(code, REG_RAX, fd_home, spill_base_slot);
    emit_store_r15_reg(code, REG_RAX, SC_SYS_ARG0_OFF);
    emit_load_home_into_gpr(code, REG_RAX, addr_off_home, spill_base_slot);
    emit_store_r15_reg(code, REG_RAX, SC_SYS_ARG1_OFF);
    emit_load_home_into_gpr(code, REG_RAX, addr_len_home, spill_base_slot);
    emit_store_r15_reg(code, REG_RAX, SC_SYS_ARG2_OFF);

    emit_sc_save_callee_to_r15(code);

    emit_load_reg_r15(code, REG_R12, SC_SYS_ARG1_OFF); // addr_off
    emit_load_reg_r15(code, REG_R13, SC_SYS_ARG2_OFF); // addr_len
    emit_sc_check_region_slice_r12_r13(code, addr_slot);

    if is_win64_target() {
        emit_load_reg_r15(code, REG_RDI, SC_SYS_ARG0_OFF);
        emit_mov_gpr_gpr(code, REG_RSI, REG_RBX);
        emit_alu64_rr(code, 0x03, REG_RSI, REG_R12);
        emit_mov_gpr_gpr(code, REG_RDX, REG_R13);
        win64_call_helper(
            code,
            if is_connect {
                crate::aot_windows_rt::WinHelperStubKind::SysConnect
            } else {
                crate::aot_windows_rt::WinHelperStubKind::SysBind
            },
        );
        emit_sc_restore_callee_from_r15(code);
        return Ok(());
    }

    let mut ebadf_patches: Vec<usize> = Vec::new();
    let mut enotsock_patches: Vec<usize> = Vec::new();
    let mut einval_patches: Vec<usize> = Vec::new();
    let mut done_patches: Vec<usize> = Vec::new();

    emit_load_reg_r15(code, REG_R14, SC_SYS_ARG0_OFF);
    emit_sc_resolve_socket_vfd(
        code,
        has_vfd_table,
        &mut ebadf_patches,
        &mut enotsock_patches,
    );
    if has_vfd_table {
        emit_mov_gpr_gpr(code, REG_RSI, REG_RBX);
        emit_alu64_rr(code, 0x03, REG_RSI, REG_R12); // addr_ptr = base + addr_off
        emit_mov_gpr_gpr(code, REG_RDX, REG_R13); // addr_len
        emit_sc_validate_sockaddr_in_rsi_rdx(code, &mut einval_patches)?;

        let retry_pos = code.len();
        let sys_no: u8 = if is_connect { 42 } else { 49 };
        code.extend_from_slice(&[0xB8, sys_no, 0x00, 0x00, 0x00, 0x0F, 0x05]);
        if is_connect {
            code.extend_from_slice(&[0x48, 0x83, 0xF8, 0xFC, 0x0F, 0x84, 0x00, 0x00, 0x00, 0x00]); // cmp rax, -4; je retry
            let eintr_patch = code.len() - 4;
            patch_rel32(code, eintr_patch, retry_pos)?;

            // Match Tier 0 blocking-connect semantics on SOCK_NONBLOCK TCP sockets:
            // when connect(2) returns -EINPROGRESS (-115), wait via poll(fd, POLLOUT, -1)
            // (retrying on -EINTR) and read getsockopt(fd, SOL_SOCKET, SO_ERROR).
            code.extend_from_slice(&[0x48, 0x83, 0xF8, 0x8D, 0x0F, 0x85, 0x00, 0x00, 0x00, 0x00]); // cmp rax, -115; jne done
            done_patches.push(code.len() - 4);

            emit_mov_gpr_gpr(code, REG_R12, REG_RDI); // r12 = os_fd
            emit_lea_r15_disp(code, REG_RDI, SC_NET_SCRATCH_OFF); // rdi = &pollfd
            code.extend_from_slice(&[0x44, 0x89, 0x27]); // mov dword ptr [rdi], r12d (pollfd.fd)
            code.extend_from_slice(&[0xC7, 0x47, 0x04, 0x04, 0x00, 0x00, 0x00]); // mov dword ptr [rdi+4], POLLOUT(4)
            code.extend_from_slice(&[0xBE, 0x01, 0x00, 0x00, 0x00]); // mov esi, 1 (nfds)
            code.extend_from_slice(&[0x48, 0xC7, 0xC2, 0xFF, 0xFF, 0xFF, 0xFF]); // mov rdx, -1 (timeout)
            let poll_retry_pos = code.len();
            code.extend_from_slice(&[0xB8, 7, 0x00, 0x00, 0x00, 0x0F, 0x05]); // mov eax, 7 (SYS_poll); syscall
            code.extend_from_slice(&[0x48, 0x83, 0xF8, 0xFC, 0x0F, 0x84, 0x00, 0x00, 0x00, 0x00]); // cmp rax, -4; je poll_retry
            let poll_eintr_patch = code.len() - 4;
            patch_rel32(code, poll_eintr_patch, poll_retry_pos)?;
            code.extend_from_slice(&[0x48, 0x85, 0xC0, 0x0F, 0x88, 0x00, 0x00, 0x00, 0x00]); // test rax, rax; js done
            done_patches.push(code.len() - 4);

            emit_mov_gpr_gpr(code, REG_RDI, REG_R12);
            code.extend_from_slice(&[0xBE, 0x01, 0x00, 0x00, 0x00]); // mov esi, 1 (SOL_SOCKET)
            code.extend_from_slice(&[0xBA, 0x04, 0x00, 0x00, 0x00]); // mov edx, 4 (SO_ERROR)
            emit_lea_r15_disp(code, REG_R10, SC_NET_SCRATCH_OFF + 8); // r10 = &optval
            emit_lea_r15_disp(code, REG_R8, SC_NET_SCRATCH_OFF + 12); // r8 = &optlen
            code.extend_from_slice(&[0x41, 0xC7, 0x02, 0x00, 0x00, 0x00, 0x00]); // mov dword ptr [r10], 0
            code.extend_from_slice(&[0x41, 0xC7, 0x00, 0x04, 0x00, 0x00, 0x00]); // mov dword ptr [r8], 4
            code.extend_from_slice(&[0xB8, 55, 0x00, 0x00, 0x00, 0x0F, 0x05]); // mov eax, 55 (SYS_getsockopt); syscall
            code.extend_from_slice(&[0x48, 0x85, 0xC0, 0x0F, 0x88, 0x00, 0x00, 0x00, 0x00]); // test rax, rax; js done
            done_patches.push(code.len() - 4);
            code.extend_from_slice(&[0x49, 0x63, 0x02]); // movsxd rax, dword ptr [r10]
            code.extend_from_slice(&[0x48, 0xF7, 0xD8]); // neg rax
        }
        code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]);
        done_patches.push(code.len() - 4);
    }

    emit_sc_error_stubs(
        code,
        &[
            (&ebadf_patches, -9),
            (&enotsock_patches, -88),
            (&einval_patches, -22),
        ],
        &mut done_patches,
    )?;

    let done_pos = code.len();
    for p in done_patches {
        patch_rel32(code, p, done_pos)?;
    }
    emit_sc_restore_callee_from_r15(code);
    Ok(())
}

/// Emits `SysListen(fd, backlog)` via `SYS_listen (50)`.
fn emit_sc_sys_listen(
    code: &mut Vec<u8>,
    has_vfd_table: bool,
    fd_home: ScHome,
    backlog_home: ScHome,
    spill_base_slot: u32,
) -> Result<(), AotError> {
    emit_load_home_into_gpr(code, REG_RAX, fd_home, spill_base_slot);
    emit_store_r15_reg(code, REG_RAX, SC_SYS_ARG0_OFF);
    emit_load_home_into_gpr(code, REG_RAX, backlog_home, spill_base_slot);
    emit_store_r15_reg(code, REG_RAX, SC_SYS_ARG1_OFF);

    emit_sc_save_callee_to_r15(code);

    if is_win64_target() {
        emit_load_reg_r15(code, REG_RDI, SC_SYS_ARG0_OFF);
        emit_load_reg_r15(code, REG_RSI, SC_SYS_ARG1_OFF);
        win64_call_helper(code, crate::aot_windows_rt::WinHelperStubKind::SysListen);
        emit_sc_restore_callee_from_r15(code);
        return Ok(());
    }

    let mut ebadf_patches: Vec<usize> = Vec::new();
    let mut enotsock_patches: Vec<usize> = Vec::new();
    let mut done_patches: Vec<usize> = Vec::new();

    emit_load_reg_r15(code, REG_R14, SC_SYS_ARG0_OFF);
    emit_sc_resolve_socket_vfd(
        code,
        has_vfd_table,
        &mut ebadf_patches,
        &mut enotsock_patches,
    );
    if has_vfd_table {
        emit_load_reg_r15(code, REG_RSI, SC_SYS_ARG1_OFF);
        code.extend_from_slice(&[0xB8, 50, 0x00, 0x00, 0x00, 0x0F, 0x05]); // mov eax, 50 (SYS_listen); syscall
        code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]);
        done_patches.push(code.len() - 4);
    }

    emit_sc_error_stubs(
        code,
        &[(&ebadf_patches, -9), (&enotsock_patches, -88)],
        &mut done_patches,
    )?;

    let done_pos = code.len();
    for p in done_patches {
        patch_rel32(code, p, done_pos)?;
    }
    emit_sc_restore_callee_from_r15(code);
    Ok(())
}

/// Emits `SysAccept(fd, addr_slot_opt, addr_off_opt, flags)` via `SYS_accept4 (288)` with
/// Virtual FD Table allocation and 28-byte bounds check / trailing-zero padding when `addr_slot_opt` is `Some`.
fn emit_sc_sys_accept(
    code: &mut Vec<u8>,
    fd_home: ScHome,
    addr_slot_opt: Option<usize>,
    addr_off_home: Option<ScHome>,
    flags_home: ScHome,
    spill_base_slot: u32,
) -> Result<(), AotError> {
    emit_load_home_into_gpr(code, REG_RAX, fd_home, spill_base_slot);
    emit_store_r15_reg(code, REG_RAX, SC_SYS_ARG0_OFF);
    if let Some(h) = addr_off_home {
        emit_load_home_into_gpr(code, REG_RAX, h, spill_base_slot);
        emit_store_r15_reg(code, REG_RAX, SC_SYS_ARG1_OFF);
    }
    emit_load_home_into_gpr(code, REG_RAX, flags_home, spill_base_slot);
    emit_store_r15_reg(code, REG_RAX, SC_SYS_ARG2_OFF);

    emit_sc_save_callee_to_r15(code);

    if let Some(addr_slot) = addr_slot_opt {
        emit_load_reg_r15(code, REG_R12, SC_SYS_ARG1_OFF);
        emit_mov_gpr_imm64(code, REG_R13, 28);
        emit_sc_check_region_slice_r12_r13(code, addr_slot);
        // Save addr_ptr = base + addr_off in rbx (preserved across VFD helpers & syscalls).
        emit_alu64_rr(code, 0x03, REG_RBX, REG_R12);
    }

    if is_win64_target() {
        emit_load_reg_r15(code, REG_RDI, SC_SYS_ARG0_OFF);
        if addr_slot_opt.is_some() {
            emit_mov_gpr_gpr(code, REG_RSI, REG_RBX);
            emit_mov_gpr_imm64(code, REG_RDX, 28);
        } else {
            code.extend_from_slice(&[0x31, 0xF6, 0x31, 0xD2]); // rsi=0, rdx=0
        }
        emit_load_reg_r15(code, REG_RCX, SC_SYS_ARG2_OFF);
        win64_call_helper(code, crate::aot_windows_rt::WinHelperStubKind::SysAccept);
        emit_sc_restore_callee_from_r15(code);
        return Ok(());
    }

    let mut ebadf_patches: Vec<usize> = Vec::new();
    let mut enotsock_patches: Vec<usize> = Vec::new();
    let mut einval_patches: Vec<usize> = Vec::new();
    let mut emfile_patches: Vec<usize> = Vec::new();

    // 1. Validate flags subset of ALLOWED_SOCK_FLAGS.
    emit_load_reg_r15(code, REG_R12, SC_SYS_ARG2_OFF); // flags
    #[expect(clippy::cast_sign_loss, reason = "bitmask two's complement")]
    let disallowed_sock_flags = (!ALLOWED_SOCK_FLAGS) as u64;
    emit_movabs_reg(code, REG_RAX, disallowed_sock_flags);
    emit_alu64_rr(code, 0x85, REG_R12, REG_RAX);
    code.extend_from_slice(&[0x0F, 0x85, 0x00, 0x00, 0x00, 0x00]); // jnz einval
    einval_patches.push(code.len() - 4);

    // 2. Resolve listening socket VFD (`SysAccept` always sets `needs_vfd_table = true`).
    emit_load_reg_r15(code, REG_R14, SC_SYS_ARG0_OFF);
    emit_sc_resolve_socket_vfd(code, true, &mut ebadf_patches, &mut enotsock_patches);
    emit_mov_gpr_gpr(code, REG_R14, REG_RDI); // save listener os_fd
    emit_mov_gpr_gpr(code, REG_R13, REG_RAX); // save listener tag_flags

    // 3. Allocate lowest free vfd in 3..1024 BEFORE invoking SYS_accept4.
    emit_sc_vfd_alloc_slot_r8(code, &mut emfile_patches)?;

    // 4. Invoke SYS_accept4(os_fd, addr_ptr_or_0, addrlen_ptr_or_0, flags | SOCK_CLOEXEC).
    emit_mov_gpr_gpr(code, REG_RDI, REG_R14);
    if addr_slot_opt.is_some() {
        emit_mov_gpr_gpr(code, REG_RSI, REG_RBX);
        emit_lea_r15_disp(code, REG_RDX, SC_NET_SCRATCH_OFF);
        code.extend_from_slice(&[0xC7, 0x02, 28, 0x00, 0x00, 0x00]); // mov dword ptr [rdx], 28
    } else {
        code.extend_from_slice(&[0x31, 0xF6, 0x31, 0xD2]); // xor esi, esi; xor edx, edx
    }
    emit_mov_gpr_gpr(code, REG_R10, REG_R12);
    let cloexec_bits = SYS_SOCK_CLOEXEC as u64;
    emit_movabs_reg(code, REG_RAX, cloexec_bits);
    emit_alu64_rr(code, 0x0B, REG_R10, REG_RAX); // or r10, SOCK_CLOEXEC

    let retry_pos = code.len();
    code.extend_from_slice(&[0xB8, 0x20, 0x01, 0x00, 0x00, 0x0F, 0x05]); // mov eax, 288 (SYS_accept4); syscall
    code.extend_from_slice(&[0x48, 0x83, 0xF8, 0xFC, 0x0F, 0x84, 0x00, 0x00, 0x00, 0x00]); // cmp rax, -4; je retry
    let eintr_patch = code.len() - 4;
    patch_rel32(code, eintr_patch, retry_pos)?;

    code.extend_from_slice(&[0x48, 0x85, 0xC0, 0x0F, 0x88, 0x00, 0x00, 0x00, 0x00]); // test rax, rax; js release_fail
    let mut release_fail_patches = vec![code.len() - 4];

    if addr_slot_opt.is_some() {
        // Zero trailing 12 bytes [16..28) when kernel wrote a 16-byte AF_INET sockaddr.
        emit_lea_r15_disp(code, REG_RCX, SC_NET_SCRATCH_OFF);
        code.extend_from_slice(&[0x83, 0x39, 28, 0x0F, 0x83, 0x00, 0x00, 0x00, 0x00]); // cmp dword [rcx], 28; jae skip_zero
        let skip_zero_patch = code.len() - 4;
        code.extend_from_slice(&[0x31, 0xC9]); // xor ecx, ecx
        code.extend_from_slice(&[0x48, 0x89, 0x4B, 16]); // mov qword ptr [rbx + 16], rcx
        code.extend_from_slice(&[0x89, 0x4B, 24]); // mov dword ptr [rbx + 24], ecx
        let skip_zero_pos = code.len();
        patch_rel32(code, skip_zero_patch, skip_zero_pos)?;
    }

    emit_sc_relocate_os_fd_ge3(code, &mut release_fail_patches)?;

    // Build child tag_flags inheriting parent's IPv6 bit.
    code.extend_from_slice(&[0x44, 0x89, 0xEA]); // mov edx, r13d
    code.extend_from_slice(&[0x83, 0xE2, SC_VFD_SOCK_IPV6]); // and edx, 0x40
    code.extend_from_slice(&[
        0x83,
        0xCA,
        SC_VFD_KIND_SOCKET | SC_VFD_CAN_READ | SC_VFD_CAN_WRITE,
    ]); // or edx, 0x32

    emit_load_reg_r15(code, REG_RCX, SC_VFD_BASE_OFF);
    code.extend_from_slice(&[0x4A, 0x8D, 0x0C, 0xC1]); // lea rcx, [rcx + r8*8]
    code.extend_from_slice(&[0x89, 0x01]); // mov dword ptr [rcx], eax
    code.extend_from_slice(&[0x89, 0x51, 0x04]); // mov dword ptr [rcx + 4], edx
    emit_mov_gpr_gpr(code, REG_RAX, REG_R8);
    code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]);
    let mut done_patches = vec![code.len() - 4];

    let release_fail_pos = code.len();
    for p in release_fail_patches {
        patch_rel32(code, p, release_fail_pos)?;
    }
    emit_sc_vfd_release_r8(code);
    code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]);
    done_patches.push(code.len() - 4);

    emit_sc_error_stubs(
        code,
        &[
            (&ebadf_patches, -9),
            (&enotsock_patches, -88),
            (&einval_patches, -22),
            (&emfile_patches, -24),
        ],
        &mut done_patches,
    )?;

    let done_pos = code.len();
    for p in done_patches {
        patch_rel32(code, p, done_pos)?;
    }
    emit_sc_restore_callee_from_r15(code);
    Ok(())
}

/// Emits `SysGetsockname(fd, addr_slot, addr_off, max_len)` via `SYS_getsockname (51)`,
/// returning the written address length (`16` or `28`) or negative `-errno`.
fn emit_sc_sys_getsockname(
    code: &mut Vec<u8>,
    has_vfd_table: bool,
    addr_slot: usize,
    fd_home: ScHome,
    addr_off_home: ScHome,
    max_len_home: ScHome,
    spill_base_slot: u32,
) -> Result<(), AotError> {
    emit_load_home_into_gpr(code, REG_RAX, fd_home, spill_base_slot);
    emit_store_r15_reg(code, REG_RAX, SC_SYS_ARG0_OFF);
    emit_load_home_into_gpr(code, REG_RAX, addr_off_home, spill_base_slot);
    emit_store_r15_reg(code, REG_RAX, SC_SYS_ARG1_OFF);
    emit_load_home_into_gpr(code, REG_RAX, max_len_home, spill_base_slot);
    emit_store_r15_reg(code, REG_RAX, SC_SYS_ARG2_OFF);

    emit_sc_save_callee_to_r15(code);

    emit_load_reg_r15(code, REG_R12, SC_SYS_ARG1_OFF); // addr_off
    emit_load_reg_r15(code, REG_R13, SC_SYS_ARG2_OFF); // max_len
    emit_sc_check_region_slice_r12_r13(code, addr_slot);

    if is_win64_target() {
        emit_load_reg_r15(code, REG_RDI, SC_SYS_ARG0_OFF);
        emit_mov_gpr_gpr(code, REG_RSI, REG_RBX);
        emit_alu64_rr(code, 0x03, REG_RSI, REG_R12);
        emit_mov_gpr_gpr(code, REG_RDX, REG_R13);
        win64_call_helper(
            code,
            crate::aot_windows_rt::WinHelperStubKind::SysGetsockname,
        );
        emit_sc_restore_callee_from_r15(code);
        return Ok(());
    }

    let mut ebadf_patches: Vec<usize> = Vec::new();
    let mut enotsock_patches: Vec<usize> = Vec::new();
    let mut einval_patches: Vec<usize> = Vec::new();
    let mut done_patches: Vec<usize> = Vec::new();

    emit_load_reg_r15(code, REG_R14, SC_SYS_ARG0_OFF);
    emit_sc_resolve_socket_vfd(
        code,
        has_vfd_table,
        &mut ebadf_patches,
        &mut enotsock_patches,
    );
    if has_vfd_table {
        // expected_len = (tag_flags & IPV6) != 0 ? 28 : 16 in ecx.
        code.extend_from_slice(&[
            0xB9,
            16,
            0x00,
            0x00,
            0x00,
            0xA8,
            SC_VFD_SOCK_IPV6,
            0x74,
            0x05,
            0xB9,
            28,
            0x00,
            0x00,
            0x00,
        ]);
        emit_alu64_rr(code, 0x3B, REG_R13, REG_RCX); // cmp max_len, expected_len
        code.extend_from_slice(&[0x0F, 0x82, 0x00, 0x00, 0x00, 0x00]); // jb einval
        einval_patches.push(code.len() - 4);

        emit_mov_gpr_gpr(code, REG_RSI, REG_RBX);
        emit_alu64_rr(code, 0x03, REG_RSI, REG_R12);
        emit_lea_r15_disp(code, REG_RDX, SC_NET_SCRATCH_OFF);
        code.extend_from_slice(&[0x89, 0x0A]); // mov dword ptr [rdx], ecx
        code.extend_from_slice(&[0xB8, 51, 0x00, 0x00, 0x00, 0x0F, 0x05]); // mov eax, 51 (SYS_getsockname); syscall
        code.extend_from_slice(&[0x48, 0x85, 0xC0, 0x0F, 0x88, 0x00, 0x00, 0x00, 0x00]); // test rax, rax; js done
        done_patches.push(code.len() - 4);
        emit_lea_r15_disp(code, REG_RCX, SC_NET_SCRATCH_OFF);
        code.extend_from_slice(&[0x8B, 0x01]); // mov eax, dword ptr [rcx]
        code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]);
        done_patches.push(code.len() - 4);
    }

    emit_sc_error_stubs(
        code,
        &[
            (&ebadf_patches, -9),
            (&enotsock_patches, -88),
            (&einval_patches, -22),
        ],
        &mut done_patches,
    )?;

    let done_pos = code.len();
    for p in done_patches {
        patch_rel32(code, p, done_pos)?;
    }
    emit_sc_restore_callee_from_r15(code);
    Ok(())
}

/// Emits `SysSendTo` (`syscall 44`) or `SysRecvFrom` (`syscall 45`) with fail-closed bounds checks
/// on both payload and optional `sockaddr` regions and virtual FD resolution.
#[expect(
    clippy::too_many_arguments,
    reason = "complete self-contained SysSendTo/SysRecvFrom x86_64 emitter"
)]
fn emit_sc_sys_sendto_or_recvfrom(
    code: &mut Vec<u8>,
    is_send: bool,
    has_vfd_table: bool,
    buf_slot: usize,
    fd_home: ScHome,
    buf_off_home: ScHome,
    buf_len_home: ScHome,
    addr_slot_opt: Option<usize>,
    addr_off_home: Option<ScHome>,
    addr_len_home: Option<ScHome>,
    spill_base_slot: u32,
) -> Result<(), AotError> {
    emit_load_home_into_gpr(code, REG_RAX, fd_home, spill_base_slot);
    emit_store_r15_reg(code, REG_RAX, SC_SYS_ARG0_OFF);
    emit_load_home_into_gpr(code, REG_RAX, buf_off_home, spill_base_slot);
    emit_store_r15_reg(code, REG_RAX, SC_SYS_ARG1_OFF);
    emit_load_home_into_gpr(code, REG_RAX, buf_len_home, spill_base_slot);
    emit_store_r15_reg(code, REG_RAX, SC_SYS_ARG2_OFF);
    if let Some(h) = addr_off_home {
        emit_load_home_into_gpr(code, REG_RAX, h, spill_base_slot);
        emit_store_r15_reg(code, REG_RAX, SC_SYS_ARG3_OFF);
    }
    if let Some(h) = addr_len_home {
        emit_load_home_into_gpr(code, REG_RAX, h, spill_base_slot);
        emit_store_r15_reg(code, REG_RAX, SC_SYS_ARG4_OFF);
    }

    emit_sc_save_callee_to_r15(code);

    // 1. Validate payload region bounds.
    emit_load_reg_r15(code, REG_R12, SC_SYS_ARG1_OFF);
    emit_load_reg_r15(code, REG_R13, SC_SYS_ARG2_OFF);
    emit_sc_check_region_slice_r12_r13(code, buf_slot);

    // 2. Validate optional sockaddr region bounds.
    if let Some(addr_slot) = addr_slot_opt {
        emit_load_reg_r15(code, REG_R12, SC_SYS_ARG3_OFF);
        emit_load_reg_r15(code, REG_R13, SC_SYS_ARG4_OFF);
        emit_sc_check_region_slice_r12_r13(code, addr_slot);
    }

    if is_win64_target() {
        emit_load_reg_r15(code, REG_RDI, SC_SYS_ARG0_OFF);
        emit_load_reg_r15(code, REG_RSI, sc_region_off(buf_slot, 0));
        emit_load_reg_r15(code, REG_RAX, SC_SYS_ARG1_OFF);
        emit_alu64_rr(code, 0x03, REG_RSI, REG_RAX);
        emit_load_reg_r15(code, REG_RDX, SC_SYS_ARG2_OFF);
        if let Some(addr_slot) = addr_slot_opt {
            emit_load_reg_r15(code, REG_RCX, sc_region_off(addr_slot, 0));
            emit_load_reg_r15(code, REG_RAX, SC_SYS_ARG3_OFF);
            emit_alu64_rr(code, 0x03, REG_RCX, REG_RAX);
            emit_load_reg_r15(code, REG_R8, SC_SYS_ARG4_OFF);
        } else {
            code.extend_from_slice(&[0x31, 0xC9, 0x45, 0x31, 0xC0]); // rcx=0, r8=0
        }
        win64_call_helper(
            code,
            if is_send {
                crate::aot_windows_rt::WinHelperStubKind::SysSendTo
            } else {
                crate::aot_windows_rt::WinHelperStubKind::SysRecvFrom
            },
        );
        emit_sc_restore_callee_from_r15(code);
        return Ok(());
    }

    let mut ebadf_patches: Vec<usize> = Vec::new();
    let mut enotsock_patches: Vec<usize> = Vec::new();
    let mut einval_patches: Vec<usize> = Vec::new();
    let mut done_patches: Vec<usize> = Vec::new();

    emit_load_reg_r15(code, REG_R14, SC_SYS_ARG0_OFF);
    emit_sc_resolve_socket_vfd(
        code,
        has_vfd_table,
        &mut ebadf_patches,
        &mut enotsock_patches,
    );
    if has_vfd_table {
        if let Some(addr_slot) = addr_slot_opt {
            emit_load_reg_r15(code, REG_RSI, sc_region_off(addr_slot, 0));
            emit_load_reg_r15(code, REG_RDX, SC_SYS_ARG3_OFF);
            emit_alu64_rr(code, 0x03, REG_RSI, REG_RDX); // addr_ptr
            emit_load_reg_r15(code, REG_RDX, SC_SYS_ARG4_OFF); // addr_len or addr_max_len
            if is_send {
                emit_sc_validate_sockaddr_in_rsi_rdx(code, &mut einval_patches)?;
                emit_mov_gpr_gpr(code, REG_R8, REG_RSI);
                emit_mov_gpr_gpr(code, REG_R9, REG_RDX);
            } else {
                // expected_len = (tag_flags & IPV6) != 0 ? 28 : 16 in ecx.
                code.extend_from_slice(&[
                    0xB9,
                    16,
                    0x00,
                    0x00,
                    0x00,
                    0xA8,
                    SC_VFD_SOCK_IPV6,
                    0x74,
                    0x05,
                    0xB9,
                    28,
                    0x00,
                    0x00,
                    0x00,
                ]);
                emit_alu64_rr(code, 0x3B, REG_RDX, REG_RCX); // cmp addr_max_len, expected_len
                code.extend_from_slice(&[0x0F, 0x82, 0x00, 0x00, 0x00, 0x00]); // jb einval
                einval_patches.push(code.len() - 4);
                emit_mov_gpr_gpr(code, REG_R8, REG_RSI);
                emit_lea_r15_disp(code, REG_R9, SC_NET_SCRATCH_OFF);
                code.extend_from_slice(&[0x41, 0x89, 0x09]); // mov dword ptr [r9], ecx
            }
        } else {
            code.extend_from_slice(&[0x45, 0x31, 0xC0, 0x45, 0x31, 0xC9]); // xor r8d, r8d; xor r9d, r9d
        }

        emit_load_reg_r15(code, REG_RSI, sc_region_off(buf_slot, 0));
        emit_load_reg_r15(code, REG_RCX, SC_SYS_ARG1_OFF);
        emit_alu64_rr(code, 0x03, REG_RSI, REG_RCX); // buf_ptr
        emit_load_reg_r15(code, REG_RDX, SC_SYS_ARG2_OFF); // buf_len
        if is_send {
            code.extend_from_slice(&[0x41, 0xBA, 0x00, 0x40, 0x00, 0x00]); // mov r10d, 0x4000 (MSG_NOSIGNAL)
        } else {
            code.extend_from_slice(&[0x45, 0x31, 0xD2]); // xor r10d, r10d
        }

        let retry_pos = code.len();
        let sys_no: u8 = if is_send { 44 } else { 45 };
        code.extend_from_slice(&[0xB8, sys_no, 0x00, 0x00, 0x00, 0x0F, 0x05]);
        code.extend_from_slice(&[0x48, 0x83, 0xF8, 0xFC, 0x0F, 0x84, 0x00, 0x00, 0x00, 0x00]); // cmp rax, -4; je retry
        let eintr_patch = code.len() - 4;
        patch_rel32(code, eintr_patch, retry_pos)?;
        code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]);
        done_patches.push(code.len() - 4);
    }

    emit_sc_error_stubs(
        code,
        &[
            (&ebadf_patches, -9),
            (&enotsock_patches, -88),
            (&einval_patches, -22),
        ],
        &mut done_patches,
    )?;

    let done_pos = code.len();
    for p in done_patches {
        patch_rel32(code, p, done_pos)?;
    }
    emit_sc_restore_callee_from_r15(code);
    Ok(())
}

/// Emits `SysEpollCreate(flags)` via `SYS_epoll_create1 (291)` with `EPOLL_CLOEXEC` always OR-ed
/// and Virtual FD Table registration (`SC_VFD_KIND_EPOLL`).
fn emit_sc_sys_epoll_create(
    code: &mut Vec<u8>,
    flags_home: ScHome,
    spill_base_slot: u32,
) -> Result<(), AotError> {
    emit_load_home_into_gpr(code, REG_RAX, flags_home, spill_base_slot);
    emit_store_r15_reg(code, REG_RAX, SC_SYS_ARG0_OFF);

    emit_sc_save_callee_to_r15(code);

    if is_win64_target() {
        emit_load_reg_r15(code, REG_RDI, SC_SYS_ARG0_OFF);
        win64_call_helper(
            code,
            crate::aot_windows_rt::WinHelperStubKind::SysEpollCreate,
        );
        emit_sc_restore_callee_from_r15(code);
        return Ok(());
    }

    let mut einval_patches: Vec<usize> = Vec::new();
    let mut emfile_patches: Vec<usize> = Vec::new();

    emit_load_reg_r15(code, REG_R14, SC_SYS_ARG0_OFF);
    #[expect(clippy::cast_sign_loss, reason = "bitmask two's complement")]
    let disallowed_epoll = (!ALLOWED_EPOLL_CREATE_FLAGS) as u64;
    emit_movabs_reg(code, REG_RAX, disallowed_epoll);
    emit_alu64_rr(code, 0x85, REG_R14, REG_RAX);
    code.extend_from_slice(&[0x0F, 0x85, 0x00, 0x00, 0x00, 0x00]); // jnz einval
    einval_patches.push(code.len() - 4);

    emit_sc_vfd_alloc_slot_r8(code, &mut emfile_patches)?;

    emit_mov_gpr_gpr(code, REG_RDI, REG_R14);
    let cloexec_bits = SYS_EPOLL_CLOEXEC as u64;
    emit_movabs_reg(code, REG_RAX, cloexec_bits);
    emit_alu64_rr(code, 0x0B, REG_RDI, REG_RAX);
    code.extend_from_slice(&[0xB8, 0x23, 0x01, 0x00, 0x00, 0x0F, 0x05]); // mov eax, 291 (SYS_epoll_create1); syscall

    code.extend_from_slice(&[0x48, 0x85, 0xC0, 0x0F, 0x88, 0x00, 0x00, 0x00, 0x00]); // test rax, rax; js release_fail
    let mut release_fail_patches = vec![code.len() - 4];

    emit_sc_relocate_os_fd_ge3(code, &mut release_fail_patches)?;

    emit_load_reg_r15(code, REG_RCX, SC_VFD_BASE_OFF);
    code.extend_from_slice(&[0x4A, 0x8D, 0x0C, 0xC1]); // lea rcx, [rcx + r8*8]
    code.extend_from_slice(&[0x89, 0x01]); // mov dword ptr [rcx], eax
    code.extend_from_slice(&[0xC7, 0x41, 0x04, SC_VFD_KIND_EPOLL, 0x00, 0x00, 0x00]); // mov dword ptr [rcx + 4], 3
    emit_mov_gpr_gpr(code, REG_RAX, REG_R8);
    code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]);
    let mut done_patches = vec![code.len() - 4];

    let release_fail_pos = code.len();
    for p in release_fail_patches {
        patch_rel32(code, p, release_fail_pos)?;
    }
    emit_sc_vfd_release_r8(code);
    code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]);
    done_patches.push(code.len() - 4);

    emit_sc_error_stubs(
        code,
        &[(&einval_patches, -22), (&emfile_patches, -24)],
        &mut done_patches,
    )?;

    let done_pos = code.len();
    for p in done_patches {
        patch_rel32(code, p, done_pos)?;
    }
    emit_sc_restore_callee_from_r15(code);
    Ok(())
}

/// Emits `SysEpollCtl(epfd, op, fd, events, token)` via `SYS_epoll_ctl (233)` resolving BOTH `epfd`
/// (`SC_VFD_KIND_EPOLL`) and target `fd` (`SC_VFD_KIND_SOCKET`) through the Virtual FD Table.
#[expect(
    clippy::too_many_arguments,
    reason = "complete self-contained SysEpollCtl x86_64 emitter"
)]
fn emit_sc_sys_epoll_ctl(
    code: &mut Vec<u8>,
    has_vfd_table: bool,
    epfd_home: ScHome,
    op_home: ScHome,
    fd_home: ScHome,
    events_home: ScHome,
    token_home: ScHome,
    spill_base_slot: u32,
) -> Result<(), AotError> {
    emit_load_home_into_gpr(code, REG_RAX, epfd_home, spill_base_slot);
    emit_store_r15_reg(code, REG_RAX, SC_SYS_ARG0_OFF);
    emit_load_home_into_gpr(code, REG_RAX, op_home, spill_base_slot);
    emit_store_r15_reg(code, REG_RAX, SC_SYS_ARG1_OFF);
    emit_load_home_into_gpr(code, REG_RAX, fd_home, spill_base_slot);
    emit_store_r15_reg(code, REG_RAX, SC_SYS_ARG2_OFF);
    emit_load_home_into_gpr(code, REG_RAX, events_home, spill_base_slot);
    emit_store_r15_reg(code, REG_RAX, SC_SYS_ARG3_OFF);
    emit_load_home_into_gpr(code, REG_RAX, token_home, spill_base_slot);
    emit_store_r15_reg(code, REG_RAX, SC_SYS_ARG4_OFF);

    emit_sc_sys_epoll_ctl_body(code, has_vfd_table)
}

fn emit_sc_sys_epoll_ctl_body(code: &mut Vec<u8>, has_vfd_table: bool) -> Result<(), AotError> {
    emit_sc_save_callee_to_r15(code);

    if is_win64_target() {
        emit_load_reg_r15(code, REG_RDI, SC_SYS_ARG0_OFF);
        emit_load_reg_r15(code, REG_RSI, SC_SYS_ARG1_OFF);
        emit_load_reg_r15(code, REG_RDX, SC_SYS_ARG2_OFF);
        emit_load_reg_r15(code, REG_RCX, SC_SYS_ARG3_OFF);
        emit_load_reg_r15(code, REG_R8, SC_SYS_ARG4_OFF);
        win64_call_helper(code, crate::aot_windows_rt::WinHelperStubKind::SysEpollCtl);
        emit_sc_restore_callee_from_r15(code);
        return Ok(());
    }

    let mut ebadf_patches: Vec<usize> = Vec::new();
    let mut einval_patches: Vec<usize> = Vec::new();
    let mut done_patches: Vec<usize> = Vec::new();

    // 1. Validate epfd (EBADF on <0 or unallocated >=3; EINVAL on 0..=2 or non-epoll).
    emit_load_reg_r15(code, REG_R14, SC_SYS_ARG0_OFF);
    emit_sc_resolve_epoll_vfd(code, has_vfd_table, &mut ebadf_patches, &mut einval_patches);
    if has_vfd_table {
        emit_mov_gpr_gpr(code, REG_R9, REG_RDI); // save os_epfd in r9
        emit_mov_gpr_gpr(code, REG_R12, REG_R14); // save guest epfd in r12

        // 2. Validate target fd: <0 -> EBADF; 0..=2 or ==epfd -> EINVAL; >=1024/empty -> EBADF; kind!=SOCKET -> EINVAL.
        emit_load_reg_r15(code, REG_R14, SC_SYS_ARG2_OFF);
        code.extend_from_slice(&[0x4D, 0x85, 0xF6, 0x0F, 0x88, 0x00, 0x00, 0x00, 0x00]); // test r14, r14; js ebadf
        ebadf_patches.push(code.len() - 4);
        code.extend_from_slice(&[0x49, 0x83, 0xFE, 2, 0x0F, 0x86, 0x00, 0x00, 0x00, 0x00]); // cmp r14, 2; jbe einval
        einval_patches.push(code.len() - 4);
        emit_alu64_rr(code, 0x3B, REG_R14, REG_R12); // cmp fd, epfd
        code.extend_from_slice(&[0x0F, 0x84, 0x00, 0x00, 0x00, 0x00]); // je einval
        einval_patches.push(code.len() - 4);
        code.extend_from_slice(&[0x49, 0x81, 0xFE]); // cmp r14, 1024
        code.extend_from_slice(&SC_VFD_MAX_FDS.to_le_bytes());
        code.extend_from_slice(&[0x0F, 0x83, 0x00, 0x00, 0x00, 0x00]); // jae ebadf
        ebadf_patches.push(code.len() - 4);
        emit_load_reg_r15(code, REG_RCX, SC_VFD_BASE_OFF);
        code.extend_from_slice(&[0x4A, 0x8D, 0x0C, 0xF1]); // lea rcx, [rcx + r14*8]
        code.extend_from_slice(&[0x8B, 0x41, 0x04]); // mov eax, dword ptr [rcx + 4]
        code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x8E, 0x00, 0x00, 0x00, 0x00]); // test eax, eax; jle ebadf
        ebadf_patches.push(code.len() - 4);
        // Allow SC_VFD_KIND_SOCKET (2) or SC_VFD_KIND_EVENTFD (4); reject all others with -EINVAL.
        code.extend_from_slice(&[
            0x83,
            0xE0,
            SC_VFD_KIND_MASK,
            0x83,
            0xF8,
            SC_VFD_KIND_SOCKET,
            0x0F,
            0x84,
            0x00,
            0x00,
            0x00,
            0x00,
        ]); // and eax, 0x0F; cmp eax, SOCKET; je kind_ok
        let kind_ok_patch = code.len() - 4;
        code.extend_from_slice(&[
            0x83,
            0xF8,
            SC_VFD_KIND_EVENTFD,
            0x0F,
            0x85,
            0x00,
            0x00,
            0x00,
            0x00,
        ]); // cmp eax, EVENTFD; jne einval
        einval_patches.push(code.len() - 4);
        let kind_ok_pos = code.len();
        patch_rel32(code, kind_ok_patch, kind_ok_pos)?;
        code.extend_from_slice(&[0x48, 0x63, 0x11]); // movsxd rdx, dword ptr [rcx] (os_target_fd)

        // 3. Validate op in {1 (ADD), 2 (DEL), 3 (MOD)}.
        emit_load_reg_r15(code, REG_RSI, SC_SYS_ARG1_OFF);
        code.extend_from_slice(&[0x48, 0x83, 0xFE, 1, 0x0F, 0x8C, 0x00, 0x00, 0x00, 0x00]); // cmp rsi, 1; jl einval
        einval_patches.push(code.len() - 4);
        code.extend_from_slice(&[0x48, 0x83, 0xFE, 3, 0x0F, 0x8F, 0x00, 0x00, 0x00, 0x00]); // cmp rsi, 3; jg einval
        einval_patches.push(code.len() - 4);

        // 4. For DEL (op == 2): r10 = NULL; for ADD/MOD: validate events & stage packed 12B epoll_event.
        code.extend_from_slice(&[0x48, 0x83, 0xFE, 2, 0x0F, 0x84, 0x00, 0x00, 0x00, 0x00]); // cmp rsi, 2; je is_del
        let is_del_patch = code.len() - 4;
        emit_load_reg_r15(code, REG_RCX, SC_SYS_ARG3_OFF); // events
        #[expect(clippy::cast_sign_loss, reason = "bitmask two's complement")]
        let disallowed_events = (!ALLOWED_EPOLL_EVENTS) as u64;
        emit_movabs_reg(code, REG_RAX, disallowed_events);
        emit_alu64_rr(code, 0x85, REG_RCX, REG_RAX);
        code.extend_from_slice(&[0x0F, 0x85, 0x00, 0x00, 0x00, 0x00]); // jnz einval
        einval_patches.push(code.len() - 4);
        emit_lea_r15_disp(code, REG_R10, SC_NET_SCRATCH_OFF);
        code.extend_from_slice(&[0x41, 0x89, 0x0A]); // mov dword ptr [r10], ecx (events)
        emit_load_reg_r15(code, REG_RAX, SC_SYS_ARG4_OFF); // token
        code.extend_from_slice(&[0x49, 0x89, 0x42, 0x04]); // mov qword ptr [r10 + 4], rax (data)
        code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]); // jmp do_ctl
        let do_ctl_patch = code.len() - 4;

        let is_del_pos = code.len();
        patch_rel32(code, is_del_patch, is_del_pos)?;
        code.extend_from_slice(&[0x45, 0x31, 0xD2]); // xor r10d, r10d (NULL)

        let do_ctl_pos = code.len();
        patch_rel32(code, do_ctl_patch, do_ctl_pos)?;
        emit_mov_gpr_gpr(code, REG_RDI, REG_R9); // os_epfd
        code.extend_from_slice(&[0xB8, 0xE9, 0x00, 0x00, 0x00, 0x0F, 0x05]); // mov eax, 233 (SYS_epoll_ctl); syscall
        code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]);
        done_patches.push(code.len() - 4);
    }

    emit_sc_error_stubs(
        code,
        &[(&ebadf_patches, -9), (&einval_patches, -22)],
        &mut done_patches,
    )?;

    let done_pos = code.len();
    for p in done_patches {
        patch_rel32(code, p, done_pos)?;
    }
    emit_sc_restore_callee_from_r15(code);
    Ok(())
}

/// Emits `SysEpollWait(epfd, out_slot, out_off, max_events, timeout_ms)` via `SYS_epoll_wait (232)`,
/// staging up to 64 packed 12-byte `x86_64` `epoll_event` records at `[r15 + 2432..3200)` and
/// unpacking `[events_mask: i64, user_token: i64]` pairs into `out_slot[out_off..]`.
#[expect(
    clippy::too_many_arguments,
    reason = "complete self-contained SysEpollWait x86_64 emitter"
)]
fn emit_sc_sys_epoll_wait(
    code: &mut Vec<u8>,
    has_vfd_table: bool,
    out_slot: usize,
    epfd_home: ScHome,
    out_off_home: ScHome,
    max_events_home: ScHome,
    timeout_ms_home: ScHome,
    spill_base_slot: u32,
) -> Result<(), AotError> {
    emit_load_home_into_gpr(code, REG_RAX, epfd_home, spill_base_slot);
    emit_store_r15_reg(code, REG_RAX, SC_SYS_ARG0_OFF);
    emit_load_home_into_gpr(code, REG_RAX, out_off_home, spill_base_slot);
    emit_store_r15_reg(code, REG_RAX, SC_SYS_ARG1_OFF);
    emit_load_home_into_gpr(code, REG_RAX, max_events_home, spill_base_slot);
    emit_store_r15_reg(code, REG_RAX, SC_SYS_ARG2_OFF);
    emit_load_home_into_gpr(code, REG_RAX, timeout_ms_home, spill_base_slot);
    emit_store_r15_reg(code, REG_RAX, SC_SYS_ARG3_OFF);

    emit_sc_save_callee_to_r15(code);

    let mut ebadf_patches: Vec<usize> = Vec::new();
    let mut einval_patches: Vec<usize> = Vec::new();
    let mut done_patches: Vec<usize> = Vec::new();

    // 1. Validate 1 <= max_events <= 1024 -> else -22 (-EINVAL).
    emit_load_reg_r15(code, REG_R13, SC_SYS_ARG2_OFF);
    code.extend_from_slice(&[0x49, 0x83, 0xFD, 1, 0x0F, 0x8C, 0x00, 0x00, 0x00, 0x00]); // cmp r13, 1; jl einval
    einval_patches.push(code.len() - 4);
    code.extend_from_slice(&[0x49, 0x81, 0xFD]); // cmp r13, 1024
    let max_ev_i32 = i32::try_from(SYS_EPOLL_MAX_EVENTS).unwrap_or(1024);
    code.extend_from_slice(&max_ev_i32.to_le_bytes());
    code.extend_from_slice(&[0x0F, 0x8F, 0x00, 0x00, 0x00, 0x00]); // jg einval
    einval_patches.push(code.len() - 4);

    // 2. Fail-closed bounds check on `out_slot[out_off .. out_off + 2 * max_events]` (exit 71).
    emit_load_reg_r15(code, REG_R12, SC_SYS_ARG1_OFF);
    code.extend_from_slice(&[0x49, 0xD1, 0xE5]); // shl r13, 1 (2 * max_events)
    emit_sc_check_region_slice_r12_r13(code, out_slot);

    if is_win64_target() {
        emit_load_reg_r15(code, REG_RDI, SC_SYS_ARG0_OFF); // epfd
        emit_load_reg_r15(code, REG_RSI, sc_region_off(out_slot, 0));
        emit_load_reg_r15(code, REG_RAX, SC_SYS_ARG1_OFF);
        code.extend_from_slice(&[0x48, 0xC1, 0xE0, 0x03, 0x48, 0x01, 0xC6]); // rsi = out_base + out_off*8
        emit_load_reg_r15(code, REG_RDX, SC_SYS_ARG2_OFF); // max_events
        emit_load_reg_r15(code, REG_RCX, SC_SYS_ARG3_OFF); // timeout_ms
        win64_call_helper(code, crate::aot_windows_rt::WinHelperStubKind::SysEpollWait);
        code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
        done_patches.push(code.len() - 4);
        emit_sc_error_stubs(code, &[(&einval_patches, -22)], &mut done_patches)?;
        let done_pos = code.len();
        for p in done_patches {
            patch_rel32(code, p, done_pos)?;
        }
        emit_sc_restore_callee_from_r15(code);
        return Ok(());
    }

    // 3. Resolve epfd through the Virtual FD Table.
    emit_load_reg_r15(code, REG_R14, SC_SYS_ARG0_OFF);
    emit_sc_resolve_epoll_vfd(code, has_vfd_table, &mut ebadf_patches, &mut einval_patches);
    if has_vfd_table {
        // rsi = r15 + SC_EPOLL_EVENTS_OFF; rdx = min(max_events, 64)
        emit_lea_r15_disp(code, REG_RSI, SC_EPOLL_EVENTS_OFF);
        emit_load_reg_r15(code, REG_RDX, SC_SYS_ARG2_OFF);
        code.extend_from_slice(&[0xB8]);
        code.extend_from_slice(&SC_EPOLL_BATCH_MAX.to_le_bytes()); // mov eax, 64
        code.extend_from_slice(&[0x48, 0x39, 0xC2, 0x48, 0x0F, 0x4F, 0xD0]); // cmp rdx, rax; cmovg rdx, rax

        // Clamp timeout_ms in r10 to [-1, i32::MAX].
        emit_load_reg_r15(code, REG_R10, SC_SYS_ARG3_OFF);
        code.extend_from_slice(&[0x48, 0xC7, 0xC0, 0xFF, 0xFF, 0xFF, 0xFF]); // mov rax, -1
        code.extend_from_slice(&[0x49, 0x83, 0xFA, 0xFF]); // cmp r10, -1
        code.extend_from_slice(&[0x4C, 0x0F, 0x4C, 0xD0]); // cmovl r10, rax
        code.extend_from_slice(&[0xB8, 0xFF, 0xFF, 0xFF, 0x7F]); // mov eax, 0x7FFFFFFF
        emit_alu64_rr(code, 0x3B, REG_R10, REG_RAX); // cmp r10, rax
        code.extend_from_slice(&[0x4C, 0x0F, 0x4F, 0xD0]); // cmovg r10, rax

        let retry_pos = code.len();
        code.extend_from_slice(&[0xB8, 0xE8, 0x00, 0x00, 0x00, 0x0F, 0x05]); // mov eax, 232 (SYS_epoll_wait); syscall
        code.extend_from_slice(&[0x48, 0x83, 0xF8, 0xFC, 0x0F, 0x84, 0x00, 0x00, 0x00, 0x00]); // cmp rax, -4; je retry
        let eintr_patch = code.len() - 4;
        patch_rel32(code, eintr_patch, retry_pos)?;

        // If rax <= 0 (0 ready or negative -errno), jump straight to done.
        code.extend_from_slice(&[0x48, 0x85, 0xC0, 0x0F, 0x8E, 0x00, 0x00, 0x00, 0x00]); // test rax, rax; jle done
        done_patches.push(code.len() - 4);

        // Unpack rax (`n_ready`) packed 12-byte records into `out_slot[out_off..]`.
        emit_mov_gpr_gpr(code, REG_R8, REG_RAX);
        emit_load_reg_r15(code, REG_RBX, sc_region_off(out_slot, 0));
        emit_load_reg_r15(code, REG_RCX, SC_SYS_ARG1_OFF);
        code.extend_from_slice(&[0x48, 0x8D, 0x3C, 0xCB]); // lea rdi, [rbx + rcx*8]
        emit_lea_r15_disp(code, REG_RSI, SC_EPOLL_EVENTS_OFF);
        code.extend_from_slice(&[0x31, 0xC9]); // xor ecx, ecx

        let unpack_loop = code.len();
        emit_alu64_rr(code, 0x3B, REG_RCX, REG_R8); // cmp rcx, r8
        code.extend_from_slice(&[0x0F, 0x83, 0x00, 0x00, 0x00, 0x00]); // jae unpack_done
        let unpack_done_patch = code.len() - 4;
        code.extend_from_slice(&[0x8B, 0x06]); // mov eax, dword ptr [rsi] (zero-extended events)
        code.extend_from_slice(&[0x48, 0x89, 0x07]); // mov qword ptr [rdi], rax
        code.extend_from_slice(&[0x48, 0x8B, 0x46, 0x04]); // mov rax, qword ptr [rsi + 4] (token)
        code.extend_from_slice(&[0x48, 0x89, 0x47, 0x08]); // mov qword ptr [rdi + 8], rax
        code.extend_from_slice(&[0x48, 0x83, 0xC6, 12]); // add rsi, 12
        code.extend_from_slice(&[0x48, 0x83, 0xC7, 16]); // add rdi, 16
        code.extend_from_slice(&[0x48, 0xFF, 0xC1]); // inc rcx
        code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]); // jmp unpack_loop
        let unpack_back_patch = code.len() - 4;
        patch_rel32(code, unpack_back_patch, unpack_loop)?;

        let unpack_done_pos = code.len();
        patch_rel32(code, unpack_done_patch, unpack_done_pos)?;
        emit_mov_gpr_gpr(code, REG_RAX, REG_R8);
        code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]);
        done_patches.push(code.len() - 4);
    }

    emit_sc_error_stubs(
        code,
        &[(&ebadf_patches, -9), (&einval_patches, -22)],
        &mut done_patches,
    )?;

    let done_pos = code.len();
    for p in done_patches {
        patch_rel32(code, p, done_pos)?;
    }
    emit_sc_restore_callee_from_r15(code);
    Ok(())
}

/// Maps the process-shared concurrency arena (`total_chan_bytes` page-aligned, containing
/// declared bounded channels followed by an optional 64-slot `TaskSlot` table) via `SYS_mmap`,
/// stores its pointer at `[r15 + SC_SHARED_CONC_OFF]`, initializes each channel's 64-byte header,
/// and initializes each `TaskSlot.gen = 1` when `has_task_table` is `true`.
fn emit_sc_chan_startup(
    code: &mut Vec<u8>,
    chans: &[Option<AotChanDecl>; MAX_CHAN_SLOTS],
    task_table_offset: u64,
    has_task_table: bool,
    total_chan_bytes: u64,
) -> Result<(), AotError> {
    if total_chan_bytes == 0 {
        return Ok(());
    }
    emit_mov_gpr_imm64(code, REG_RSI, total_chan_bytes);
    emit_sc_sys_mmap_anon(code);
    emit_store_r15_reg(code, REG_RAX, SC_SHARED_CONC_OFF);
    // mov rbx, rax
    code.extend_from_slice(&[0x48, 0x89, 0xC3]);
    for decl in chans.iter().flatten() {
        // mov rcx, rbx
        code.extend_from_slice(&[0x48, 0x89, 0xD9]);
        if decl.byte_offset > 0 {
            emit_mov_gpr_imm64(code, REG_RDX, decl.byte_offset);
            // add rcx, rdx
            code.extend_from_slice(&[0x48, 0x01, 0xD1]);
        }
        // mov dword ptr [rcx + CHAN_OFF_CAP], decl.capacity
        code.extend_from_slice(&[0xC7, 0x41, CHAN_OFF_CAP]);
        code.extend_from_slice(&decl.capacity.to_le_bytes());
        // mov dword ptr [rcx + CHAN_OFF_WAKEUP_FD], -1
        code.extend_from_slice(&[0xC7, 0x41, CHAN_OFF_WAKEUP_FD, 0xFF, 0xFF, 0xFF, 0xFF]);
        // mov dword ptr [rcx + CHAN_OFF_ELEM_BYTES], elem_bytes
        let eb = u32::try_from(decl.elem.region_elem_bytes()).unwrap_or(8);
        code.extend_from_slice(&[0xC7, 0x41, CHAN_OFF_ELEM_BYTES]);
        code.extend_from_slice(&eb.to_le_bytes());
    }
    if has_task_table {
        // Initialize 64 TaskSlot entries (`gen = 1` at +4; `state = 0`, `kernel_tid = 0` already zeroed).
        code.extend_from_slice(&[0x48, 0x89, 0xD9]); // mov rcx, rbx
        if task_table_offset > 0 {
            emit_mov_gpr_imm64(code, REG_RDX, task_table_offset);
            code.extend_from_slice(&[0x48, 0x01, 0xD1]); // add rcx, rdx
        }
        code.extend_from_slice(&[0xBA]); // mov edx, MAX_LIVE_TASKS
        let max_tasks_u32 = u32::try_from(MAX_LIVE_TASKS).unwrap_or(64);
        code.extend_from_slice(&max_tasks_u32.to_le_bytes());
        let init_loop = code.len();
        code.extend_from_slice(&[0xC7, 0x41, TASK_OFF_GEN, 0x01, 0x00, 0x00, 0x00]); // mov dword ptr [rcx + 4], 1
        code.extend_from_slice(&[0x48, 0x83, 0xC1, 64]); // add rcx, 64
        code.extend_from_slice(&[0xFF, 0xCA, 0x0F, 0x85, 0x00, 0x00, 0x00, 0x00]); // dec edx; jnz init_loop
        let back_patch = code.len() - 4;
        patch_rel32(code, back_patch, init_loop)?;
    }
    Ok(())
}

/// If `r13d >= 0`, writes `1u64` to the bound `eventfd` OS descriptor via `SYS_write(1)` so
/// any thread blocked in `SYS_epoll_wait` wakes immediately. Preserves `rbx` and `r15`.
fn emit_chan_wakeup_eventfd_r13d(code: &mut Vec<u8>) -> Result<(), AotError> {
    code.extend_from_slice(&[0x45, 0x85, 0xED, 0x0F, 0x88, 0x00, 0x00, 0x00, 0x00]); // test r13d, r13d; js skip
    let skip_patch = code.len() - 4;
    if is_win64_target() {
        win64_call_helper(
            code,
            crate::aot_windows_rt::WinHelperStubKind::ChanWakeupEventfd,
        );
    } else {
        code.extend_from_slice(&[0xB8, 0x01, 0x00, 0x00, 0x00]); // mov eax, 1
        emit_store_r15_reg(code, REG_RAX, SC_SCRATCH_IO_OFF);
        code.extend_from_slice(&[0x49, 0x63, 0xFD]); // movsxd rdi, r13d
        emit_lea_r15_disp(code, REG_RSI, SC_SCRATCH_IO_OFF);
        code.extend_from_slice(&[0xBA, 0x08, 0x00, 0x00, 0x00]); // mov edx, 8
        code.extend_from_slice(&[0xB8, 0x01, 0x00, 0x00, 0x00, 0x0F, 0x05]); // mov eax, 1 (SYS_write); syscall
    }
    let skip_pos = code.len();
    patch_rel32(code, skip_patch, skip_pos)?;
    Ok(())
}

/// Loads the 64-byte cache-line-aligned channel header address for `chan` into `REG_RBX`.
fn emit_chan_load_base_rbx(code: &mut Vec<u8>, chan: AotChanDecl) {
    emit_load_reg_r15(code, REG_RBX, SC_SHARED_CONC_OFF);
    if chan.byte_offset > 0 {
        emit_mov_gpr_imm64(code, REG_RAX, chan.byte_offset);
        // add rbx, rax
        code.extend_from_slice(&[0x48, 0x01, 0xC3]);
    }
}

/// Acquires the per-channel atomic spinlock at `[rbx + 0]` via `xchg` + `pause`.
fn emit_chan_lock_rbx(code: &mut Vec<u8>) {
    // .loop:
    //   mov eax, 1               (5 bytes)
    //   xchg dword ptr [rbx], eax (2 bytes, implicit LOCK#)
    //   test eax, eax            (2 bytes)
    //   jz +4                    (2 bytes -> skips pause + jmp)
    //   pause                    (2 bytes)
    //   jmp -15                  (2 bytes -> back to .loop)
    code.extend_from_slice(&[
        0xB8, 0x01, 0x00, 0x00, 0x00, 0x87, 0x03, 0x85, 0xC0, 0x74, 0x04, 0xF3, 0x90, 0xEB, 0xF1,
    ]);
}

/// Releases the per-channel lock at `[rbx + 0]` with full visibility barrier (`mfence`), preserving `rax`.
fn emit_chan_unlock_rbx(code: &mut Vec<u8>) {
    // mov dword ptr [rbx], 0; mfence
    code.extend_from_slice(&[0xC7, 0x03, 0x00, 0x00, 0x00, 0x00, 0x0F, 0xAE, 0xF0]);
}

/// Invokes `SYS_futex(rbx + seq_off, FUTEX_WAIT_PRIVATE=128, edx, NULL, 0, 0)`.
/// Caller must load expected sequence into `edx` BEFORE releasing the lock.
fn emit_chan_futex_wait_rbx(code: &mut Vec<u8>, seq_off: u8) {
    if is_win64_target() {
        // lea rcx, [rbx + seq_off]; edx already expected_seq -> WaitOnAddress(rcx, &edx, 4, INFINITE)
        code.extend_from_slice(&[0x48, 0x8D, 0x4B, seq_off]);
        win64_call_helper(
            code,
            crate::aot_windows_rt::WinHelperStubKind::ChanWaitOnAddress,
        );
        return;
    }
    // lea rdi, [rbx + seq_off]
    code.extend_from_slice(&[0x48, 0x8D, 0x7B, seq_off]);
    // mov esi, 128 (FUTEX_WAIT_PRIVATE)
    code.extend_from_slice(&[0xBE, 0x80, 0x00, 0x00, 0x00]);
    // xor r10d, r10d; xor r8d, r8d; xor r9d, r9d
    code.extend_from_slice(&[0x45, 0x31, 0xD2, 0x45, 0x31, 0xC0, 0x45, 0x31, 0xC9]);
    // mov eax, 202 (SYS_futex); syscall
    code.extend_from_slice(&[0xB8, 0xCA, 0x00, 0x00, 0x00, 0x0F, 0x05]);
}

/// Invokes `SYS_futex(rbx + seq_off, FUTEX_WAKE_PRIVATE=129, wake_count, 0, 0, 0)` (or `WakeByAddressAll` on Windows).
fn emit_chan_futex_wake_rbx(code: &mut Vec<u8>, seq_off: u8, wake_count: u32) {
    if is_win64_target() {
        code.extend_from_slice(&[0x48, 0x8D, 0x4B, seq_off]); // lea rcx, [rbx + seq_off]
        win64_call_helper(
            code,
            crate::aot_windows_rt::WinHelperStubKind::ChanWakeByAddressAll,
        );
        return;
    }
    // lea rdi, [rbx + seq_off]
    code.extend_from_slice(&[0x48, 0x8D, 0x7B, seq_off]);
    // mov esi, 129 (FUTEX_WAKE_PRIVATE)
    code.extend_from_slice(&[0xBE, 0x81, 0x00, 0x00, 0x00]);
    // mov edx, wake_count
    code.push(0xBA);
    code.extend_from_slice(&wake_count.to_le_bytes());
    // xor r10d, r10d; xor r8d, r8d; xor r9d, r9d
    code.extend_from_slice(&[0x45, 0x31, 0xD2, 0x45, 0x31, 0xC0, 0x45, 0x31, 0xC9]);
    // mov eax, 202 (SYS_futex); syscall
    code.extend_from_slice(&[0xB8, 0xCA, 0x00, 0x00, 0x00, 0x0F, 0x05]);
}

/// Emits `ChanSend` (`is_blocking = true`) or `ChanTrySend` (`is_blocking = false`) leaving status in `REG_RAX`.
fn emit_sc_chan_send_or_trysend(
    code: &mut Vec<u8>,
    chan: AotChanDecl,
    is_blocking: bool,
    val_home: ScHome,
    src_region_slot: usize,
    spill_base_slot: u32,
) -> Result<(), AotError> {
    emit_sc_save_callee_to_r15(code);
    if chan.kind == ChanKind::Scalar {
        emit_load_home_into_gpr(code, REG_R12, val_home, spill_base_slot);
    }
    emit_chan_load_base_rbx(code, chan);

    let retry_pos = code.len();
    emit_chan_lock_rbx(code);

    // if [rbx + CHAN_OFF_CLOSED] != 0 -> closed
    code.extend_from_slice(&[0x83, 0x7B, CHAN_OFF_CLOSED, 0x00, 0x0F, 0x85, 0, 0, 0, 0]);
    let closed_patch = code.len() - 4;

    // mov eax, [rbx + CHAN_OFF_COUNT]; cmp eax, [rbx + CHAN_OFF_CAP]; jb has_space
    code.extend_from_slice(&[
        0x8B,
        0x43,
        CHAN_OFF_COUNT,
        0x3B,
        0x43,
        CHAN_OFF_CAP,
        0x0F,
        0x82,
        0,
        0,
        0,
        0,
    ]);
    let has_space_patch = code.len() - 4;

    // Full path:
    let mut done_patches: Vec<usize> = Vec::new();
    if is_blocking {
        // mov edx, [rbx + CHAN_OFF_NOT_FULL_SEQ]
        code.extend_from_slice(&[0x8B, 0x53, CHAN_OFF_NOT_FULL_SEQ]);
        emit_chan_unlock_rbx(code);
        emit_chan_futex_wait_rbx(code, CHAN_OFF_NOT_FULL_SEQ);
        // jmp retry
        code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
        let retry_patch = code.len() - 4;
        patch_rel32(code, retry_patch, retry_pos)?;
    } else {
        emit_chan_unlock_rbx(code);
        #[expect(clippy::cast_sign_loss, reason = "-EAGAIN (-11) two's complement")]
        emit_mov_gpr_imm64(code, REG_RAX, (-11_i64) as u64);
        code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
        done_patches.push(code.len() - 4);
    }

    // has_space:
    let has_space_pos = code.len();
    patch_rel32(code, has_space_patch, has_space_pos)?;

    // eax = tail; rdx = tail * 32; rsi = rbx + rdx + 64
    code.extend_from_slice(&[
        0x8B,
        0x43,
        CHAN_OFF_TAIL,
        0x48,
        0x89,
        0xC2,
        0x48,
        0xC1,
        0xE2,
        0x05,
        0x48,
        0x8D,
        0x74,
        0x13,
        0x40,
    ]);
    match chan.kind {
        ChanKind::Scalar => {
            // mov [rsi], r12; xor edx, edx; mov [rsi + 8], rdx; mov [rsi + 16], rdx
            code.extend_from_slice(&[
                0x4C, 0x89, 0x26, 0x31, 0xD2, 0x48, 0x89, 0x56, 0x08, 0x48, 0x89, 0x56, 0x10,
            ]);
        }
        ChanKind::Region => {
            let off_base = sc_region_off(src_region_slot, 0);
            let off_len = sc_region_off(src_region_slot, 8);
            let off_cap = sc_region_off(src_region_slot, 16);
            emit_load_reg_r15(code, REG_RCX, off_base);
            emit_load_reg_r15(code, REG_RDX, off_len);
            emit_load_reg_r15(code, REG_R8, off_cap);
            // mov [rsi], rcx; mov [rsi + 8], rdx; mov [rsi + 16], r8
            code.extend_from_slice(&[
                0x48, 0x89, 0x0E, 0x48, 0x89, 0x56, 0x08, 0x4C, 0x89, 0x46, 0x10,
            ]);
            // Zero src_slot descriptor (`Owned -> Moved` on ChanSend, empty `Owned` on ChanTrySend)
            code.extend_from_slice(&[0x31, 0xC9]); // xor ecx, ecx
            emit_store_r15_reg(code, REG_RCX, off_base);
            emit_store_r15_reg(code, REG_RCX, off_len);
            emit_store_r15_reg(code, REG_RCX, off_cap);
        }
    }
    // tail = (tail + 1 == cap) ? 0 : tail + 1; count += 1; not_empty_seq += 1
    code.extend_from_slice(&[
        0xFF,
        0xC0,
        0x31,
        0xC9,
        0x3B,
        0x43,
        CHAN_OFF_CAP,
        0x0F,
        0x44,
        0xC1,
        0x89,
        0x43,
        CHAN_OFF_TAIL,
        0xFF,
        0x43,
        CHAN_OFF_COUNT,
        0xFF,
        0x43,
        CHAN_OFF_NOT_EMPTY_SEQ,
    ]);
    // Signal bound eventfd while still holding the channel lock so concurrent SysClose(evfd)
    // cannot close and reuse the OS fd before SYS_write completes.
    code.extend_from_slice(&[0x44, 0x8B, 0x6B, CHAN_OFF_WAKEUP_FD]); // mov r13d, dword ptr [rbx + CHAN_OFF_WAKEUP_FD]
    emit_chan_wakeup_eventfd_r13d(code)?;
    emit_chan_unlock_rbx(code);
    emit_chan_futex_wake_rbx(code, CHAN_OFF_NOT_EMPTY_SEQ, 1);
    code.extend_from_slice(&[0x31, 0xC0]); // xor eax, eax (status 0)
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    done_patches.push(code.len() - 4);

    // closed:
    let closed_pos = code.len();
    patch_rel32(code, closed_patch, closed_pos)?;
    emit_chan_unlock_rbx(code);
    if is_blocking && chan.kind == ChanKind::Region {
        // Immediately unmap `src_region_slot` so `Owned -> Moved` has zero VMA leak.
        let off_base = sc_region_off(src_region_slot, 0);
        let off_len = sc_region_off(src_region_slot, 8);
        let off_cap = sc_region_off(src_region_slot, 16);
        emit_load_reg_r15(code, REG_RSI, off_cap);
        code.extend_from_slice(&[0x48, 0x85, 0xF6, 0x0F, 0x84, 0, 0, 0, 0]); // test rsi, rsi; jz skip
        let skip_munmap_patch = code.len() - 4;
        emit_load_reg_r15(code, REG_RDI, off_base);
        emit_sc_sys_munmap(code);
        let skip_munmap_pos = code.len();
        patch_rel32(code, skip_munmap_patch, skip_munmap_pos)?;
        code.extend_from_slice(&[0x31, 0xC0]); // xor eax, eax
        emit_store_r15_reg(code, REG_RAX, off_base);
        emit_store_r15_reg(code, REG_RAX, off_len);
        emit_store_r15_reg(code, REG_RAX, off_cap);
    }
    #[expect(clippy::cast_sign_loss, reason = "-EPIPE (-32) two's complement")]
    emit_mov_gpr_imm64(code, REG_RAX, (-32_i64) as u64);

    let done_pos = code.len();
    for p in done_patches {
        patch_rel32(code, p, done_pos)?;
    }
    emit_sc_restore_callee_from_r15(code);
    Ok(())
}

/// Emits `ChanRecv` (`is_blocking = true`) or `ChanTryRecv` (`is_blocking = false`) leaving status in `REG_RAX`.
fn emit_sc_chan_recv_or_tryrecv(
    code: &mut Vec<u8>,
    chan: AotChanDecl,
    is_blocking: bool,
    dst_region_slot: usize,
) -> Result<(), AotError> {
    emit_sc_save_callee_to_r15(code);
    emit_chan_load_base_rbx(code, chan);

    let retry_pos = code.len();
    emit_chan_lock_rbx(code);

    // if [rbx + CHAN_OFF_COUNT] != 0 -> has_item
    code.extend_from_slice(&[0x83, 0x7B, CHAN_OFF_COUNT, 0x00, 0x0F, 0x85, 0, 0, 0, 0]);
    let has_item_patch = code.len() - 4;

    // Empty path: check closed
    code.extend_from_slice(&[0x83, 0x7B, CHAN_OFF_CLOSED, 0x00, 0x0F, 0x85, 0, 0, 0, 0]);
    let closed_empty_patch = code.len() - 4;

    // Open & empty:
    let mut done_patches: Vec<usize> = Vec::new();
    if is_blocking {
        // mov edx, [rbx + CHAN_OFF_NOT_EMPTY_SEQ]
        code.extend_from_slice(&[0x8B, 0x53, CHAN_OFF_NOT_EMPTY_SEQ]);
        emit_chan_unlock_rbx(code);
        emit_chan_futex_wait_rbx(code, CHAN_OFF_NOT_EMPTY_SEQ);
        code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
        let retry_patch = code.len() - 4;
        patch_rel32(code, retry_patch, retry_pos)?;
    } else {
        emit_chan_unlock_rbx(code);
        code.extend_from_slice(&[0x31, 0xC0]); // xor eax, eax
        match chan.kind {
            ChanKind::Scalar => {
                emit_store_r15_reg(code, REG_RAX, SC_LAST_CHAN_VAL_OFF);
            }
            ChanKind::Region => {
                emit_store_r15_reg(code, REG_RAX, sc_region_off(dst_region_slot, 0));
                emit_store_r15_reg(code, REG_RAX, sc_region_off(dst_region_slot, 8));
                emit_store_r15_reg(code, REG_RAX, sc_region_off(dst_region_slot, 16));
            }
        }
        #[expect(clippy::cast_sign_loss, reason = "-EAGAIN (-11) two's complement")]
        emit_mov_gpr_imm64(code, REG_RAX, (-11_i64) as u64);
        code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
        done_patches.push(code.len() - 4);
    }

    // closed_empty:
    let closed_empty_pos = code.len();
    patch_rel32(code, closed_empty_patch, closed_empty_pos)?;
    emit_chan_unlock_rbx(code);
    code.extend_from_slice(&[0x31, 0xC0]); // xor eax, eax (status 0)
    match chan.kind {
        ChanKind::Scalar => {
            emit_store_r15_reg(code, REG_RAX, SC_LAST_CHAN_VAL_OFF);
        }
        ChanKind::Region => {
            emit_store_r15_reg(code, REG_RAX, sc_region_off(dst_region_slot, 0));
            emit_store_r15_reg(code, REG_RAX, sc_region_off(dst_region_slot, 8));
            emit_store_r15_reg(code, REG_RAX, sc_region_off(dst_region_slot, 16));
        }
    }
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    done_patches.push(code.len() - 4);

    // has_item:
    let has_item_pos = code.len();
    patch_rel32(code, has_item_patch, has_item_pos)?;

    // eax = head; rdx = head * 32; rsi = rbx + rdx + 64
    code.extend_from_slice(&[
        0x8B,
        0x43,
        CHAN_OFF_HEAD,
        0x48,
        0x89,
        0xC2,
        0x48,
        0xC1,
        0xE2,
        0x05,
        0x48,
        0x8D,
        0x74,
        0x13,
        0x40,
    ]);
    match chan.kind {
        ChanKind::Scalar => {
            // mov rcx, [rsi]
            code.extend_from_slice(&[0x48, 0x8B, 0x0E]);
            emit_store_r15_reg(code, REG_RCX, SC_LAST_CHAN_VAL_OFF);
        }
        ChanKind::Region => {
            // mov rcx, [rsi]; mov rdx, [rsi + 8]; mov r8, [rsi + 16]
            code.extend_from_slice(&[
                0x48, 0x8B, 0x0E, 0x48, 0x8B, 0x56, 0x08, 0x4C, 0x8B, 0x46, 0x10,
            ]);
            emit_store_r15_reg(code, REG_RCX, sc_region_off(dst_region_slot, 0));
            emit_store_r15_reg(code, REG_RDX, sc_region_off(dst_region_slot, 8));
            emit_store_r15_reg(code, REG_R8, sc_region_off(dst_region_slot, 16));
        }
    }
    // head = (head + 1 == cap) ? 0 : head + 1; count -= 1; not_full_seq += 1
    code.extend_from_slice(&[
        0xFF,
        0xC0,
        0x31,
        0xC9,
        0x3B,
        0x43,
        CHAN_OFF_CAP,
        0x0F,
        0x44,
        0xC1,
        0x89,
        0x43,
        CHAN_OFF_HEAD,
        0xFF,
        0x4B,
        CHAN_OFF_COUNT,
        0xFF,
        0x43,
        CHAN_OFF_NOT_FULL_SEQ,
    ]);
    emit_chan_unlock_rbx(code);
    emit_chan_futex_wake_rbx(code, CHAN_OFF_NOT_FULL_SEQ, 1);
    // mov eax, 1 (status 1)
    code.extend_from_slice(&[0xB8, 0x01, 0x00, 0x00, 0x00]);

    let done_pos = code.len();
    for p in done_patches {
        patch_rel32(code, p, done_pos)?;
    }
    emit_sc_restore_callee_from_r15(code);
    Ok(())
}

/// Shared out-of-line stub for `ChanSend` (`is_blocking = true`) or `ChanTrySend` (`is_blocking = false`)
/// on `ChanKind::Region` channels. Calling convention: `rdi = chan.byte_offset`, `rsi = slot_off`, returns `rax`.
fn emit_sc_chan_send_region_stub(
    code: &mut Vec<u8>,
    is_blocking: bool,
    shared_lib: bool,
) -> Result<(), AotError> {
    emit_sc_save_callee_to_r15(code);
    if shared_lib {
        emit_sc_check_not_pinned_reg(code, REG_RSI);
    }
    emit_mov_gpr_gpr(code, REG_R12, REG_RSI); // r12 = region slot byte offset in r15
    emit_load_reg_r15(code, REG_RBX, SC_SHARED_CONC_OFF);
    emit_alu64_rr(code, 0x03, REG_RBX, REG_RDI); // rbx = shared_conc + chan.byte_offset

    let retry_pos = code.len();
    emit_chan_lock_rbx(code);

    // if [rbx + CHAN_OFF_CLOSED] != 0 -> closed
    code.extend_from_slice(&[0x83, 0x7B, CHAN_OFF_CLOSED, 0x00, 0x0F, 0x85, 0, 0, 0, 0]);
    let closed_patch = code.len() - 4;

    // if [rbx + CHAN_OFF_COUNT] < [rbx + CHAN_OFF_CAP] -> has_space
    code.extend_from_slice(&[
        0x8B,
        0x43,
        CHAN_OFF_COUNT,
        0x3B,
        0x43,
        CHAN_OFF_CAP,
        0x0F,
        0x82,
        0,
        0,
        0,
        0,
    ]);
    let has_space_patch = code.len() - 4;

    let mut done_patches: Vec<usize> = Vec::new();
    if is_blocking {
        code.extend_from_slice(&[0x8B, 0x53, CHAN_OFF_NOT_FULL_SEQ]);
        emit_chan_unlock_rbx(code);
        emit_chan_futex_wait_rbx(code, CHAN_OFF_NOT_FULL_SEQ);
        code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
        let retry_patch = code.len() - 4;
        patch_rel32(code, retry_patch, retry_pos)?;
    } else {
        emit_chan_unlock_rbx(code);
        #[expect(clippy::cast_sign_loss, reason = "-EAGAIN (-11) two's complement")]
        emit_mov_gpr_imm64(code, REG_RAX, (-11_i64) as u64);
        code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
        done_patches.push(code.len() - 4);
    }

    let has_space_pos = code.len();
    patch_rel32(code, has_space_patch, has_space_pos)?;

    // eax = tail; rdx = tail * 32; rsi = rbx + rdx + 64
    code.extend_from_slice(&[
        0x8B,
        0x43,
        CHAN_OFF_TAIL,
        0x48,
        0x89,
        0xC2,
        0x48,
        0xC1,
        0xE2,
        0x05,
        0x48,
        0x8D,
        0x74,
        0x13,
        0x40,
    ]);
    // r9 = r15 + r12 (&region_desc); copy (base, len, cap) to [rsi] and zero [r9]
    emit_mov_gpr_gpr(code, REG_R9, REG_R15);
    emit_alu64_rr(code, 0x03, REG_R9, REG_R12);
    // mov rcx, [r9]; mov rdx, [r9+8]; mov r8, [r9+16]
    code.extend_from_slice(&[
        0x49, 0x8B, 0x09, 0x49, 0x8B, 0x51, 0x08, 0x4D, 0x8B, 0x41, 0x10,
    ]);
    // mov [rsi], rcx; mov [rsi+8], rdx; mov [rsi+16], r8
    code.extend_from_slice(&[
        0x48, 0x89, 0x0E, 0x48, 0x89, 0x56, 0x08, 0x4C, 0x89, 0x46, 0x10,
    ]);
    // xor ecx, ecx; mov [r9], rcx; mov [r9+8], rcx; mov [r9+16], rcx
    code.extend_from_slice(&[
        0x31, 0xC9, 0x49, 0x89, 0x09, 0x49, 0x89, 0x49, 0x08, 0x49, 0x89, 0x49, 0x10,
    ]);
    // tail = (tail + 1 == cap) ? 0 : tail + 1; count += 1; not_empty_seq += 1
    code.extend_from_slice(&[
        0xFF,
        0xC0,
        0x31,
        0xC9,
        0x3B,
        0x43,
        CHAN_OFF_CAP,
        0x0F,
        0x44,
        0xC1,
        0x89,
        0x43,
        CHAN_OFF_TAIL,
        0xFF,
        0x43,
        CHAN_OFF_COUNT,
        0xFF,
        0x43,
        CHAN_OFF_NOT_EMPTY_SEQ,
    ]);
    code.extend_from_slice(&[0x44, 0x8B, 0x6B, CHAN_OFF_WAKEUP_FD]);
    emit_chan_wakeup_eventfd_r13d(code)?;
    emit_chan_unlock_rbx(code);
    emit_chan_futex_wake_rbx(code, CHAN_OFF_NOT_EMPTY_SEQ, 1);
    code.extend_from_slice(&[0x31, 0xC0]); // xor eax, eax
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    done_patches.push(code.len() - 4);

    let closed_pos = code.len();
    patch_rel32(code, closed_patch, closed_pos)?;
    emit_chan_unlock_rbx(code);
    if is_blocking {
        emit_mov_gpr_gpr(code, REG_R9, REG_R15);
        emit_alu64_rr(code, 0x03, REG_R9, REG_R12);
        code.extend_from_slice(&[0x49, 0x8B, 0x71, 0x10]); // mov rsi, [r9 + 16]
        code.extend_from_slice(&[0x48, 0x85, 0xF6, 0x0F, 0x84, 0, 0, 0, 0]); // test rsi, rsi; jz skip
        let skip_munmap_patch = code.len() - 4;
        code.extend_from_slice(&[0x49, 0x8B, 0x39]); // mov rdi, [r9]
        emit_sc_sys_munmap(code);
        let skip_munmap_pos = code.len();
        patch_rel32(code, skip_munmap_patch, skip_munmap_pos)?;
        emit_mov_gpr_gpr(code, REG_R9, REG_R15);
        emit_alu64_rr(code, 0x03, REG_R9, REG_R12);
        code.extend_from_slice(&[
            0x31, 0xC0, 0x49, 0x89, 0x01, 0x49, 0x89, 0x41, 0x08, 0x49, 0x89, 0x41, 0x10,
        ]);
    }
    #[expect(clippy::cast_sign_loss, reason = "-EPIPE (-32) two's complement")]
    emit_mov_gpr_imm64(code, REG_RAX, (-32_i64) as u64);

    let done_pos = code.len();
    for p in done_patches {
        patch_rel32(code, p, done_pos)?;
    }
    emit_sc_restore_callee_from_r15(code);
    code.push(0xC3); // ret
    Ok(())
}

/// Shared out-of-line stub for `ChanRecv` (`is_blocking = true`) or `ChanTryRecv` (`is_blocking = false`)
/// on `ChanKind::Region` channels. Calling convention: `rdi = chan.byte_offset`, `rsi = slot_off`, returns `rax`.
fn emit_sc_chan_recv_region_stub(
    code: &mut Vec<u8>,
    is_blocking: bool,
    shared_lib: bool,
) -> Result<(), AotError> {
    emit_sc_save_callee_to_r15(code);
    if shared_lib {
        emit_sc_check_not_pinned_reg(code, REG_RSI);
    }
    emit_mov_gpr_gpr(code, REG_R12, REG_RSI); // r12 = region slot byte offset in r15
    emit_load_reg_r15(code, REG_RBX, SC_SHARED_CONC_OFF);
    emit_alu64_rr(code, 0x03, REG_RBX, REG_RDI);

    let retry_pos = code.len();
    emit_chan_lock_rbx(code);

    code.extend_from_slice(&[0x83, 0x7B, CHAN_OFF_COUNT, 0x00, 0x0F, 0x85, 0, 0, 0, 0]);
    let has_item_patch = code.len() - 4;

    code.extend_from_slice(&[0x83, 0x7B, CHAN_OFF_CLOSED, 0x00, 0x0F, 0x85, 0, 0, 0, 0]);
    let closed_empty_patch = code.len() - 4;

    let mut done_patches: Vec<usize> = Vec::new();
    if is_blocking {
        code.extend_from_slice(&[0x8B, 0x53, CHAN_OFF_NOT_EMPTY_SEQ]);
        emit_chan_unlock_rbx(code);
        emit_chan_futex_wait_rbx(code, CHAN_OFF_NOT_EMPTY_SEQ);
        code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
        let retry_patch = code.len() - 4;
        patch_rel32(code, retry_patch, retry_pos)?;
    } else {
        emit_chan_unlock_rbx(code);
        emit_mov_gpr_gpr(code, REG_R9, REG_R15);
        emit_alu64_rr(code, 0x03, REG_R9, REG_R12);
        code.extend_from_slice(&[
            0x31, 0xC0, 0x49, 0x89, 0x01, 0x49, 0x89, 0x41, 0x08, 0x49, 0x89, 0x41, 0x10,
        ]);
        #[expect(clippy::cast_sign_loss, reason = "-EAGAIN (-11) two's complement")]
        emit_mov_gpr_imm64(code, REG_RAX, (-11_i64) as u64);
        code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
        done_patches.push(code.len() - 4);
    }

    let closed_empty_pos = code.len();
    patch_rel32(code, closed_empty_patch, closed_empty_pos)?;
    emit_chan_unlock_rbx(code);
    emit_mov_gpr_gpr(code, REG_R9, REG_R15);
    emit_alu64_rr(code, 0x03, REG_R9, REG_R12);
    code.extend_from_slice(&[
        0x31, 0xC0, 0x49, 0x89, 0x01, 0x49, 0x89, 0x41, 0x08, 0x49, 0x89, 0x41, 0x10,
    ]);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    done_patches.push(code.len() - 4);

    let has_item_pos = code.len();
    patch_rel32(code, has_item_patch, has_item_pos)?;

    code.extend_from_slice(&[
        0x8B,
        0x43,
        CHAN_OFF_HEAD,
        0x48,
        0x89,
        0xC2,
        0x48,
        0xC1,
        0xE2,
        0x05,
        0x48,
        0x8D,
        0x74,
        0x13,
        0x40,
    ]);
    emit_mov_gpr_gpr(code, REG_R9, REG_R15);
    emit_alu64_rr(code, 0x03, REG_R9, REG_R12);
    // mov rcx, [rsi]; mov rdx, [rsi+8]; mov r8, [rsi+16]
    code.extend_from_slice(&[
        0x48, 0x8B, 0x0E, 0x48, 0x8B, 0x56, 0x08, 0x4C, 0x8B, 0x46, 0x10,
    ]);
    // mov [r9], rcx; mov [r9+8], rdx; mov [r9+16], r8
    code.extend_from_slice(&[
        0x49, 0x89, 0x09, 0x49, 0x89, 0x51, 0x08, 0x4D, 0x89, 0x41, 0x10,
    ]);
    code.extend_from_slice(&[
        0xFF,
        0xC0,
        0x31,
        0xC9,
        0x3B,
        0x43,
        CHAN_OFF_CAP,
        0x0F,
        0x44,
        0xC1,
        0x89,
        0x43,
        CHAN_OFF_HEAD,
        0xFF,
        0x4B,
        CHAN_OFF_COUNT,
        0xFF,
        0x43,
        CHAN_OFF_NOT_FULL_SEQ,
    ]);
    emit_chan_unlock_rbx(code);
    emit_chan_futex_wake_rbx(code, CHAN_OFF_NOT_FULL_SEQ, 1);
    code.extend_from_slice(&[0xB8, 0x01, 0x00, 0x00, 0x00]); // mov eax, 1

    let done_pos = code.len();
    for p in done_patches {
        patch_rel32(code, p, done_pos)?;
    }
    emit_sc_restore_callee_from_r15(code);
    code.push(0xC3); // ret
    Ok(())
}

/// Shared out-of-line stub for `ChanClose`. Calling convention: `rdi = chan.byte_offset`, returns `rax = 0`.
fn emit_sc_chan_close_stub(code: &mut Vec<u8>) -> Result<(), AotError> {
    emit_sc_save_callee_to_r15(code);
    emit_load_reg_r15(code, REG_RBX, SC_SHARED_CONC_OFF);
    emit_alu64_rr(code, 0x03, REG_RBX, REG_RDI);
    emit_chan_lock_rbx(code);
    code.extend_from_slice(&[0xC7, 0x43, CHAN_OFF_CLOSED, 0x01, 0x00, 0x00, 0x00]);
    code.extend_from_slice(&[
        0xFF,
        0x43,
        CHAN_OFF_NOT_EMPTY_SEQ,
        0xFF,
        0x43,
        CHAN_OFF_NOT_FULL_SEQ,
    ]);
    code.extend_from_slice(&[0x44, 0x8B, 0x6B, CHAN_OFF_WAKEUP_FD]);
    emit_chan_wakeup_eventfd_r13d(code)?;
    emit_chan_unlock_rbx(code);
    emit_chan_futex_wake_rbx(code, CHAN_OFF_NOT_EMPTY_SEQ, i32::MAX as u32);
    emit_chan_futex_wake_rbx(code, CHAN_OFF_NOT_FULL_SEQ, i32::MAX as u32);
    code.extend_from_slice(&[0x31, 0xC0]);
    emit_sc_restore_callee_from_r15(code);
    code.push(0xC3); // ret
    Ok(())
}

/// Emits `ChanClose(chan)` setting `closed = 1` idempotently, waking all futex and bound-eventfd waiters, and returning `0` in `REG_RAX`.
fn emit_sc_chan_close(code: &mut Vec<u8>, chan: AotChanDecl) -> Result<(), AotError> {
    emit_sc_save_callee_to_r15(code);
    emit_chan_load_base_rbx(code, chan);
    emit_chan_lock_rbx(code);
    // mov dword ptr [rbx + CHAN_OFF_CLOSED], 1
    code.extend_from_slice(&[0xC7, 0x43, CHAN_OFF_CLOSED, 0x01, 0x00, 0x00, 0x00]);
    // inc dword ptr [rbx + CHAN_OFF_NOT_EMPTY_SEQ]; inc dword ptr [rbx + CHAN_OFF_NOT_FULL_SEQ]
    code.extend_from_slice(&[
        0xFF,
        0x43,
        CHAN_OFF_NOT_EMPTY_SEQ,
        0xFF,
        0x43,
        CHAN_OFF_NOT_FULL_SEQ,
    ]);
    // Signal bound eventfd while still holding the channel lock so concurrent SysClose(evfd)
    // cannot close and reuse the OS fd before SYS_write completes.
    code.extend_from_slice(&[0x44, 0x8B, 0x6B, CHAN_OFF_WAKEUP_FD]); // mov r13d, dword ptr [rbx + CHAN_OFF_WAKEUP_FD]
    emit_chan_wakeup_eventfd_r13d(code)?;
    emit_chan_unlock_rbx(code);
    emit_chan_futex_wake_rbx(code, CHAN_OFF_NOT_EMPTY_SEQ, i32::MAX as u32);
    emit_chan_futex_wake_rbx(code, CHAN_OFF_NOT_FULL_SEQ, i32::MAX as u32);
    code.extend_from_slice(&[0x31, 0xC0]); // xor eax, eax (status 0)
    emit_sc_restore_callee_from_r15(code);
    Ok(())
}

/// Emits `SysEventfd(initval, flags)` via `SYS_eventfd2 (290)` allocating a VFD slot tagged
/// `SC_VFD_KIND_EVENTFD | SC_VFD_CAN_READ | SC_VFD_CAN_WRITE` and returning VFD or `-errno` in `REG_RAX`.
fn emit_sc_sys_eventfd(
    code: &mut Vec<u8>,
    initval_home: ScHome,
    flags_home: ScHome,
    spill_base_slot: u32,
) -> Result<(), AotError> {
    emit_load_home_into_gpr(code, REG_RAX, initval_home, spill_base_slot);
    emit_store_r15_reg(code, REG_RAX, SC_SYS_ARG0_OFF);
    emit_load_home_into_gpr(code, REG_RAX, flags_home, spill_base_slot);
    emit_store_r15_reg(code, REG_RAX, SC_SYS_ARG1_OFF);
    if is_win64_target() {
        emit_sc_save_callee_to_r15(code);
        emit_load_reg_r15(code, REG_RDI, SC_SYS_ARG0_OFF);
        emit_load_reg_r15(code, REG_RSI, SC_SYS_ARG1_OFF);
        win64_call_helper(code, crate::aot_windows_rt::WinHelperStubKind::SysEventfd);
        emit_sc_restore_callee_from_r15(code);
        return Ok(());
    }

    emit_sc_save_callee_to_r15(code);

    let mut einval_patches: Vec<usize> = Vec::new();
    let mut emfile_patches: Vec<usize> = Vec::new();

    // 1. Validate 0 <= initval <= u32::MAX (upper 32 bits must be 0).
    emit_load_reg_r15(code, REG_R12, SC_SYS_ARG0_OFF);
    emit_movabs_reg(code, REG_RAX, 0xFFFF_FFFF_0000_0000);
    emit_alu64_rr(code, 0x85, REG_R12, REG_RAX);
    code.extend_from_slice(&[0x0F, 0x85, 0x00, 0x00, 0x00, 0x00]); // jnz einval
    einval_patches.push(code.len() - 4);

    // 2. Validate flags subset of ALLOWED_EVENTFD_FLAGS.
    emit_load_reg_r15(code, REG_R14, SC_SYS_ARG1_OFF);
    #[expect(clippy::cast_sign_loss, reason = "bitmask two's complement")]
    let disallowed_efd = (!ALLOWED_EVENTFD_FLAGS) as u64;
    emit_movabs_reg(code, REG_RAX, disallowed_efd);
    emit_alu64_rr(code, 0x85, REG_R14, REG_RAX);
    code.extend_from_slice(&[0x0F, 0x85, 0x00, 0x00, 0x00, 0x00]); // jnz einval
    einval_patches.push(code.len() - 4);

    // 3. Atomically claim VFD slot in r8.
    emit_sc_vfd_alloc_slot_r8(code, &mut emfile_patches)?;

    // 4. SYS_eventfd2(initval, flags | EFD_CLOEXEC) -> syscall 290 (0x122).
    emit_mov_gpr_gpr(code, REG_RDI, REG_R12);
    emit_mov_gpr_gpr(code, REG_RSI, REG_R14);
    let cloexec_bits = SYS_EFD_CLOEXEC as u64;
    emit_movabs_reg(code, REG_RAX, cloexec_bits);
    emit_alu64_rr(code, 0x0B, REG_RSI, REG_RAX);
    code.extend_from_slice(&[0xB8, 0x22, 0x01, 0x00, 0x00, 0x0F, 0x05]); // mov eax, 290; syscall

    code.extend_from_slice(&[0x48, 0x85, 0xC0, 0x0F, 0x88, 0x00, 0x00, 0x00, 0x00]); // test rax, rax; js release_fail
    let mut release_fail_patches = vec![code.len() - 4];

    emit_sc_relocate_os_fd_ge3(code, &mut release_fail_patches)?;

    emit_load_reg_r15(code, REG_RCX, SC_VFD_BASE_OFF);
    code.extend_from_slice(&[0x4A, 0x8D, 0x0C, 0xC1]); // lea rcx, [rcx + r8*8]
    code.extend_from_slice(&[0x89, 0x01]); // mov dword ptr [rcx], eax
    code.extend_from_slice(&[
        0xC7,
        0x41,
        0x04,
        SC_VFD_KIND_EVENTFD | SC_VFD_CAN_READ | SC_VFD_CAN_WRITE,
        0x00,
        0x00,
        0x00,
    ]); // mov dword ptr [rcx + 4], 0x34
    emit_mov_gpr_gpr(code, REG_RAX, REG_R8);
    code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]);
    let mut done_patches = vec![code.len() - 4];

    let release_fail_pos = code.len();
    for p in release_fail_patches {
        patch_rel32(code, p, release_fail_pos)?;
    }
    emit_sc_vfd_release_r8(code);
    code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]);
    done_patches.push(code.len() - 4);

    emit_sc_error_stubs(
        code,
        &[(&einval_patches, -22), (&emfile_patches, -24)],
        &mut done_patches,
    )?;

    let done_pos = code.len();
    for p in done_patches {
        patch_rel32(code, p, done_pos)?;
    }
    emit_sc_restore_callee_from_r15(code);
    Ok(())
}

/// Emits `ChanBindEventfd(chan, evfd)` binding an open `EVENTFD` VFD (or `-1` to unbind) into
/// `ChannelHeader[chan].wakeup_os_fd`, returning `0`, `-9` (`-EBADF`), or `-22` (`-EINVAL`) in `REG_RAX`.
fn emit_sc_chan_bind_eventfd(
    code: &mut Vec<u8>,
    chan: AotChanDecl,
    has_vfd_table: bool,
    evfd_home: ScHome,
    spill_base_slot: u32,
) -> Result<(), AotError> {
    emit_load_home_into_gpr(code, REG_RAX, evfd_home, spill_base_slot);
    emit_store_r15_reg(code, REG_RAX, SC_SYS_ARG0_OFF);

    emit_sc_save_callee_to_r15(code);

    let mut ebadf_patches: Vec<usize> = Vec::new();
    let mut einval_patches: Vec<usize> = Vec::new();
    let mut done_patches: Vec<usize> = Vec::new();

    emit_load_reg_r15(code, REG_R14, SC_SYS_ARG0_OFF);
    // Check evfd == -1 (unbind).
    code.extend_from_slice(&[0x49, 0x83, 0xFE, 0xFF, 0x0F, 0x85, 0x00, 0x00, 0x00, 0x00]); // cmp r14, -1; jne check_vfd
    let check_vfd_patch = code.len() - 4;
    emit_chan_load_base_rbx(code, chan);
    emit_chan_lock_rbx(code);
    code.extend_from_slice(&[0xC7, 0x43, CHAN_OFF_WAKEUP_FD, 0xFF, 0xFF, 0xFF, 0xFF]); // mov dword ptr [rbx + CHAN_OFF_WAKEUP_FD], -1
    emit_chan_unlock_rbx(code);
    code.extend_from_slice(&[0x31, 0xC0]); // xor eax, eax (0)
    code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]); // jmp done
    done_patches.push(code.len() - 4);

    let check_vfd_pos = code.len();
    patch_rel32(code, check_vfd_patch, check_vfd_pos)?;
    // r14 < 0 -> -EBADF
    code.extend_from_slice(&[0x4D, 0x85, 0xF6, 0x0F, 0x88, 0x00, 0x00, 0x00, 0x00]);
    ebadf_patches.push(code.len() - 4);
    // 0 <= r14 <= 2 -> -EINVAL
    code.extend_from_slice(&[0x49, 0x83, 0xFE, 2, 0x0F, 0x86, 0x00, 0x00, 0x00, 0x00]);
    einval_patches.push(code.len() - 4);
    if !has_vfd_table {
        code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]);
        ebadf_patches.push(code.len() - 4);
    } else {
        code.extend_from_slice(&[0x49, 0x81, 0xFE]);
        code.extend_from_slice(&SC_VFD_MAX_FDS.to_le_bytes());
        code.extend_from_slice(&[0x0F, 0x83, 0x00, 0x00, 0x00, 0x00]); // jae ebadf
        ebadf_patches.push(code.len() - 4);

        // Lock channel BEFORE reading the VFD slot so concurrent SysClose(evfd)
        // (which atomically clears the VFD slot before locking each channel) cannot
        // leave a stale closed OS fd stored in CHAN_OFF_WAKEUP_FD.
        emit_chan_load_base_rbx(code, chan);
        emit_chan_lock_rbx(code);
        emit_load_reg_r15(code, REG_RCX, SC_VFD_BASE_OFF);
        if is_win64_target() {
            // Windows 32-byte VFD slot: tag_flags at `[rcx + r14*32 + 8]`, store guest VFD `r14d` in CHAN_OFF_WAKEUP_FD.
            emit_mov_gpr_gpr(code, REG_RAX, REG_R14);
            code.extend_from_slice(&[0x48, 0xC1, 0xE0, 0x05, 0x48, 0x01, 0xC1]); // rcx += r14 * 32
            code.extend_from_slice(&[0x8B, 0x51, 0x08]); // mov edx, dword ptr [rcx + 8] (tag_flags)
            code.extend_from_slice(&[0x85, 0xD2, 0x0F, 0x8E, 0x00, 0x00, 0x00, 0x00]); // test edx, edx; jle unlock_ebadf
            let unlock_ebadf_patch = code.len() - 4;
            code.extend_from_slice(&[
                0x83,
                0xE2,
                SC_VFD_KIND_MASK,
                0x83,
                0xFA,
                SC_VFD_KIND_EVENTFD,
                0x0F,
                0x85,
                0x00,
                0x00,
                0x00,
                0x00,
            ]); // and edx, 0x0F; cmp edx, EVENTFD; jne unlock_einval
            let unlock_einval_patch = code.len() - 4;
            code.extend_from_slice(&[0x44, 0x89, 0x73, CHAN_OFF_WAKEUP_FD]); // mov [rbx+32], r14d (guest VFD!)
            emit_chan_unlock_rbx(code);
            code.extend_from_slice(&[0x31, 0xC0]); // xor eax, eax (0)
            code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]); // jmp done
            done_patches.push(code.len() - 4);

            let unlock_ebadf_pos = code.len();
            patch_rel32(code, unlock_ebadf_patch, unlock_ebadf_pos)?;
            emit_chan_unlock_rbx(code);
            code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]); // jmp ebadf
            ebadf_patches.push(code.len() - 4);

            let unlock_einval_pos = code.len();
            patch_rel32(code, unlock_einval_patch, unlock_einval_pos)?;
            emit_chan_unlock_rbx(code);
            code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]); // jmp einval
            einval_patches.push(code.len() - 4);
        } else {
            code.extend_from_slice(&[0x4A, 0x8D, 0x0C, 0xF1]); // lea rcx, [rcx + r14*8]
            code.extend_from_slice(&[0x48, 0x8B, 0x01]); // mov rax, qword ptr [rcx] (atomic 64-bit load: eax=os_fd, high32=tag_flags)
            code.extend_from_slice(&[0x48, 0x89, 0xC2]); // mov rdx, rax
            code.extend_from_slice(&[0x48, 0xC1, 0xFA, 0x20]); // sar rdx, 32 (signed tag_flags)
            code.extend_from_slice(&[0x85, 0xD2, 0x0F, 0x8E, 0x00, 0x00, 0x00, 0x00]); // test edx, edx; jle unlock_ebadf
            let unlock_ebadf_patch = code.len() - 4;
            code.extend_from_slice(&[
                0x83,
                0xE2,
                SC_VFD_KIND_MASK,
                0x83,
                0xFA,
                SC_VFD_KIND_EVENTFD,
                0x0F,
                0x85,
                0x00,
                0x00,
                0x00,
                0x00,
            ]); // and edx, 0x0F; cmp edx, EVENTFD; jne unlock_einval
            let unlock_einval_patch = code.len() - 4;
            code.extend_from_slice(&[0x89, 0x43, CHAN_OFF_WAKEUP_FD]); // mov dword ptr [rbx + CHAN_OFF_WAKEUP_FD], eax
            emit_chan_unlock_rbx(code);
            code.extend_from_slice(&[0x31, 0xC0]); // xor eax, eax (0)
            code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]); // jmp done
            done_patches.push(code.len() - 4);

            let unlock_ebadf_pos = code.len();
            patch_rel32(code, unlock_ebadf_patch, unlock_ebadf_pos)?;
            emit_chan_unlock_rbx(code);
            code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]); // jmp ebadf
            ebadf_patches.push(code.len() - 4);

            let unlock_einval_pos = code.len();
            patch_rel32(code, unlock_einval_patch, unlock_einval_pos)?;
            emit_chan_unlock_rbx(code);
            code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]); // jmp einval
            einval_patches.push(code.len() - 4);
        }
    }

    emit_sc_error_stubs(
        code,
        &[(&ebadf_patches, -9), (&einval_patches, -22)],
        &mut done_patches,
    )?;

    let done_pos = code.len();
    for p in done_patches {
        patch_rel32(code, p, done_pos)?;
    }
    emit_sc_restore_callee_from_r15(code);
    Ok(())
}

/// Shared out-of-line stub for `ChanBindEventfd`.
/// Calling convention: `[r15 + SC_SYS_ARG0_OFF] = evfd`, `[r15 + SC_SYS_ARG1_OFF] = chan.byte_offset`, returns `rax`.
fn emit_sc_chan_bind_eventfd_stub(code: &mut Vec<u8>, has_vfd_table: bool) -> Result<(), AotError> {
    emit_sc_save_callee_to_r15(code);

    let mut ebadf_patches: Vec<usize> = Vec::new();
    let mut einval_patches: Vec<usize> = Vec::new();
    let mut done_patches: Vec<usize> = Vec::new();

    emit_load_reg_r15(code, REG_R14, SC_SYS_ARG0_OFF);
    code.extend_from_slice(&[0x49, 0x83, 0xFE, 0xFF, 0x0F, 0x85, 0x00, 0x00, 0x00, 0x00]); // cmp r14, -1; jne check_vfd
    let check_vfd_patch = code.len() - 4;
    emit_load_reg_r15(code, REG_RBX, SC_SHARED_CONC_OFF);
    emit_load_reg_r15(code, REG_RAX, SC_SYS_ARG1_OFF);
    emit_alu64_rr(code, 0x03, REG_RBX, REG_RAX);
    emit_chan_lock_rbx(code);
    code.extend_from_slice(&[0xC7, 0x43, CHAN_OFF_WAKEUP_FD, 0xFF, 0xFF, 0xFF, 0xFF]);
    emit_chan_unlock_rbx(code);
    code.extend_from_slice(&[0x31, 0xC0]);
    code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]);
    done_patches.push(code.len() - 4);

    let check_vfd_pos = code.len();
    patch_rel32(code, check_vfd_patch, check_vfd_pos)?;
    code.extend_from_slice(&[0x4D, 0x85, 0xF6, 0x0F, 0x88, 0x00, 0x00, 0x00, 0x00]);
    ebadf_patches.push(code.len() - 4);
    code.extend_from_slice(&[0x49, 0x83, 0xFE, 2, 0x0F, 0x86, 0x00, 0x00, 0x00, 0x00]);
    einval_patches.push(code.len() - 4);
    if !has_vfd_table {
        code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]);
        ebadf_patches.push(code.len() - 4);
    } else {
        code.extend_from_slice(&[0x49, 0x81, 0xFE]);
        code.extend_from_slice(&SC_VFD_MAX_FDS.to_le_bytes());
        code.extend_from_slice(&[0x0F, 0x83, 0x00, 0x00, 0x00, 0x00]);
        ebadf_patches.push(code.len() - 4);

        emit_load_reg_r15(code, REG_RBX, SC_SHARED_CONC_OFF);
        emit_load_reg_r15(code, REG_RAX, SC_SYS_ARG1_OFF);
        emit_alu64_rr(code, 0x03, REG_RBX, REG_RAX);
        emit_chan_lock_rbx(code);
        emit_load_reg_r15(code, REG_RCX, SC_VFD_BASE_OFF);
        if is_win64_target() {
            // Windows 32-byte VFD slot: tag_flags at `[rcx + r14*32 + 8]`, store guest VFD `r14d` in CHAN_OFF_WAKEUP_FD.
            emit_mov_gpr_gpr(code, REG_RAX, REG_R14);
            code.extend_from_slice(&[0x48, 0xC1, 0xE0, 0x05, 0x48, 0x01, 0xC1]); // rcx += r14 * 32
            code.extend_from_slice(&[0x8B, 0x51, 0x08]); // mov edx, dword ptr [rcx + 8] (tag_flags)
            code.extend_from_slice(&[0x85, 0xD2, 0x0F, 0x8E, 0x00, 0x00, 0x00, 0x00]);
            let unlock_ebadf_patch = code.len() - 4;
            code.extend_from_slice(&[
                0x83,
                0xE2,
                SC_VFD_KIND_MASK,
                0x83,
                0xFA,
                SC_VFD_KIND_EVENTFD,
                0x0F,
                0x85,
                0x00,
                0x00,
                0x00,
                0x00,
            ]);
            let unlock_einval_patch = code.len() - 4;
            code.extend_from_slice(&[0x44, 0x89, 0x73, CHAN_OFF_WAKEUP_FD]); // mov [rbx+32], r14d (guest VFD!)
            emit_chan_unlock_rbx(code);
            code.extend_from_slice(&[0x31, 0xC0]);
            code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]);
            done_patches.push(code.len() - 4);

            let unlock_ebadf_pos = code.len();
            patch_rel32(code, unlock_ebadf_patch, unlock_ebadf_pos)?;
            emit_chan_unlock_rbx(code);
            code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]);
            ebadf_patches.push(code.len() - 4);

            let unlock_einval_pos = code.len();
            patch_rel32(code, unlock_einval_patch, unlock_einval_pos)?;
            emit_chan_unlock_rbx(code);
            code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]);
            einval_patches.push(code.len() - 4);
        } else {
            code.extend_from_slice(&[0x4A, 0x8D, 0x0C, 0xF1]);
            code.extend_from_slice(&[0x48, 0x8B, 0x01]);
            code.extend_from_slice(&[0x48, 0x89, 0xC2]);
            code.extend_from_slice(&[0x48, 0xC1, 0xFA, 0x20]);
            code.extend_from_slice(&[0x85, 0xD2, 0x0F, 0x8E, 0x00, 0x00, 0x00, 0x00]);
            let unlock_ebadf_patch = code.len() - 4;
            code.extend_from_slice(&[
                0x83,
                0xE2,
                SC_VFD_KIND_MASK,
                0x83,
                0xFA,
                SC_VFD_KIND_EVENTFD,
                0x0F,
                0x85,
                0x00,
                0x00,
                0x00,
                0x00,
            ]);
            let unlock_einval_patch = code.len() - 4;
            code.extend_from_slice(&[0x89, 0x43, CHAN_OFF_WAKEUP_FD]);
            emit_chan_unlock_rbx(code);
            code.extend_from_slice(&[0x31, 0xC0]);
            code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]);
            done_patches.push(code.len() - 4);

            let unlock_ebadf_pos = code.len();
            patch_rel32(code, unlock_ebadf_patch, unlock_ebadf_pos)?;
            emit_chan_unlock_rbx(code);
            code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]);
            ebadf_patches.push(code.len() - 4);

            let unlock_einval_pos = code.len();
            patch_rel32(code, unlock_einval_patch, unlock_einval_pos)?;
            emit_chan_unlock_rbx(code);
            code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]);
            einval_patches.push(code.len() - 4);
        }
    }

    emit_sc_error_stubs(
        code,
        &[(&ebadf_patches, -9), (&einval_patches, -22)],
        &mut done_patches,
    )?;

    let done_pos = code.len();
    for p in done_patches {
        patch_rel32(code, p, done_pos)?;
    }
    emit_sc_restore_callee_from_r15(code);
    code.push(0xC3); // ret
    Ok(())
}

/// Emits `SysCpuCount` via `SYS_sched_getaffinity (204)` into `[r15 + SC_SYS_STRUCT_OFF..+128)`,
/// counting set CPU bits with a portable bit-clear loop and clamping the result to `>= 1`.
fn emit_sc_sys_cpu_count(code: &mut Vec<u8>) -> Result<(), AotError> {
    if is_win64_target() {
        emit_sc_save_callee_to_r15(code);
        win64_call_helper(code, crate::aot_windows_rt::WinHelperStubKind::SysCpuCount);
        emit_sc_restore_callee_from_r15(code);
        return Ok(());
    }
    emit_sc_save_callee_to_r15(code);

    // Zero 128 bytes at `[r15 + SC_SYS_STRUCT_OFF]` (16 qwords).
    emit_lea_r15_disp(code, REG_RCX, SC_SYS_STRUCT_OFF);
    code.extend_from_slice(&[0x31, 0xC0]); // xor eax, eax
    code.extend_from_slice(&[0xBA, 16, 0x00, 0x00, 0x00]); // mov edx, 16
    let zero_loop = code.len();
    code.extend_from_slice(&[0x48, 0x89, 0x01]); // mov qword ptr [rcx], rax
    code.extend_from_slice(&[0x48, 0x83, 0xC1, 8]); // add rcx, 8
    code.extend_from_slice(&[0xFF, 0xCA, 0x0F, 0x85, 0x00, 0x00, 0x00, 0x00]); // dec edx; jnz zero_loop
    let zero_back = code.len() - 4;
    patch_rel32(code, zero_back, zero_loop)?;

    // SYS_sched_getaffinity(pid = 0, cpusetsize = 128, mask = &buf) -> syscall 204 (0xCC).
    code.extend_from_slice(&[0x31, 0xFF]); // xor edi, edi
    code.extend_from_slice(&[0xBE, 128, 0x00, 0x00, 0x00]); // mov esi, 128
    emit_lea_r15_disp(code, REG_RDX, SC_SYS_STRUCT_OFF);
    code.extend_from_slice(&[0xB8, 0xCC, 0x00, 0x00, 0x00, 0x0F, 0x05]); // mov eax, 204; syscall

    code.extend_from_slice(&[0x48, 0x85, 0xC0, 0x0F, 0x8E, 0x00, 0x00, 0x00, 0x00]); // test rax, rax; jle fallback_one
    let fallback_patch = code.len() - 4;

    // Count set bits across all 16 qwords into rdx.
    emit_lea_r15_disp(code, REG_RCX, SC_SYS_STRUCT_OFF);
    code.extend_from_slice(&[0x31, 0xD2]); // xor edx, edx (total count)
    code.extend_from_slice(&[0x41, 0xBA, 16, 0x00, 0x00, 0x00]); // mov r10d, 16
    let qword_loop = code.len();
    code.extend_from_slice(&[0x4C, 0x8B, 0x01]); // mov r8, qword ptr [rcx]
    let bit_loop = code.len();
    code.extend_from_slice(&[0x4D, 0x85, 0xC0, 0x0F, 0x84, 0x00, 0x00, 0x00, 0x00]); // test r8, r8; jz next_qword
    let next_qword_patch = code.len() - 4;
    code.extend_from_slice(&[0x4D, 0x8D, 0x48, 0xFF]); // lea r9, [r8 - 1]
    emit_alu64_rr(code, 0x23, REG_R8, REG_R9); // and r8, r9
    code.extend_from_slice(&[0x48, 0xFF, 0xC2]); // inc rdx
    code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]); // jmp bit_loop
    let bit_back = code.len() - 4;
    patch_rel32(code, bit_back, bit_loop)?;

    let next_qword_pos = code.len();
    patch_rel32(code, next_qword_patch, next_qword_pos)?;
    code.extend_from_slice(&[0x48, 0x83, 0xC1, 8]); // add rcx, 8
    code.extend_from_slice(&[0x41, 0xFF, 0xCA, 0x0F, 0x85, 0x00, 0x00, 0x00, 0x00]); // dec r10d; jnz qword_loop
    let qword_back = code.len() - 4;
    patch_rel32(code, qword_back, qword_loop)?;

    // Clamp rdx >= 1 and move to rax.
    code.extend_from_slice(&[0xB8, 0x01, 0x00, 0x00, 0x00]); // mov eax, 1
    code.extend_from_slice(&[0x48, 0x85, 0xD2]); // test rdx, rdx
    code.extend_from_slice(&[0x48, 0x0F, 0x4F, 0xC2]); // cmovg rax, rdx
    code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]); // jmp done
    let done_patch = code.len() - 4;

    let fallback_pos = code.len();
    patch_rel32(code, fallback_patch, fallback_pos)?;
    code.extend_from_slice(&[0xB8, 0x01, 0x00, 0x00, 0x00]); // mov eax, 1

    let done_pos = code.len();
    patch_rel32(code, done_patch, done_pos)?;
    emit_sc_restore_callee_from_r15(code);
    Ok(())
}

/// Emits `mov qword ptr [r9 + disp32], src_reg`.
fn emit_store_r9_disp(code: &mut Vec<u8>, src_reg: u8, disp: i32) {
    let rex = 0x49 | if src_reg >= 8 { 0x04 } else { 0 };
    let modrm = 0x81 | ((src_reg & 7) << 3);
    code.extend_from_slice(&[rex, 0x89, modrm]);
    code.extend_from_slice(&disp.to_le_bytes());
}

/// Closes and wakes all declared MPMC channels in `shared_conc` (preserving `rbx`, `r12`, `r13`, `r14`).
fn emit_sc_close_all_chans(
    code: &mut Vec<u8>,
    chans: &[Option<AotChanDecl>; MAX_CHAN_SLOTS],
) -> Result<(), AotError> {
    if !chans.iter().any(Option::is_some) {
        return Ok(());
    }
    // Save rbx, r12, r13, r14 (4 pushes = 32 bytes, keeps rsp alignment unchanged).
    code.extend_from_slice(&[0x53, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56]);
    for chan_opt in chans {
        let Some(chan) = *chan_opt else {
            continue;
        };
        emit_chan_load_base_rbx(code, chan);
        emit_chan_lock_rbx(code);
        code.extend_from_slice(&[0xC7, 0x43, CHAN_OFF_CLOSED, 0x01, 0x00, 0x00, 0x00]);
        code.extend_from_slice(&[
            0xFF,
            0x43,
            CHAN_OFF_NOT_EMPTY_SEQ,
            0xFF,
            0x43,
            CHAN_OFF_NOT_FULL_SEQ,
        ]);
        code.extend_from_slice(&[0x44, 0x8B, 0x6B, CHAN_OFF_WAKEUP_FD]);
        emit_chan_wakeup_eventfd_r13d(code)?;
        emit_chan_unlock_rbx(code);
        emit_chan_futex_wake_rbx(code, CHAN_OFF_NOT_EMPTY_SEQ, i32::MAX as u32);
        emit_chan_futex_wake_rbx(code, CHAN_OFF_NOT_FULL_SEQ, i32::MAX as u32);
    }
    code.extend_from_slice(&[0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0x5B]);
    Ok(())
}

/// Invokes `SYS_mmap(NULL, rsi, PROT_READ|PROT_WRITE, MAP_PRIVATE|MAP_ANON, -1, 0)`, branching
/// to `fail_patches` if `rax >= -4095` instead of trapping directly (allowing slot cleanup first).
fn emit_sc_sys_mmap_anon_or_branch(code: &mut Vec<u8>, fail_patches: &mut Vec<usize>) {
    if is_win64_target() {
        code.extend_from_slice(&[0x31, 0xC9]); // xor ecx, ecx
        emit_mov_gpr_gpr(code, REG_RDX, REG_RSI); // rdx = size
        code.extend_from_slice(&[0x41, 0xB8]);
        code.extend_from_slice(&crate::aot_windows::WIN_MEM_COMMIT_RESERVE.to_le_bytes());
        code.extend_from_slice(&[0x41, 0xB9]);
        code.extend_from_slice(&crate::aot_windows::WIN_PAGE_READWRITE.to_le_bytes());
        win64_call_iat(code, crate::aot_windows::WinImportKind::VirtualAlloc);
        code.extend_from_slice(&[0x48, 0x85, 0xC0, 0x0F, 0x84, 0, 0, 0, 0]);
        fail_patches.push(code.len() - 4);
        return;
    }
    code.extend_from_slice(&[0x31, 0xFF]); // xor edi, edi
    code.extend_from_slice(&[0xBA, 0x03, 0x00, 0x00, 0x00]); // mov edx, 3
    code.extend_from_slice(&[0x41, 0xBA, 0x22, 0x00, 0x00, 0x00]); // mov r10d, 0x22
    code.extend_from_slice(&[0x49, 0xC7, 0xC0, 0xFF, 0xFF, 0xFF, 0xFF]); // mov r8, -1
    code.extend_from_slice(&[0x45, 0x31, 0xC9]); // xor r9d, r9d
    code.extend_from_slice(&[0xB8, 0x09, 0x00, 0x00, 0x00, 0x0F, 0x05]); // SYS_mmap
    code.extend_from_slice(&[0x48, 0x3D, 0x01, 0xF0, 0xFF, 0xFF, 0x0F, 0x83, 0, 0, 0, 0]);
    fail_patches.push(code.len() - 4);
}

/// Emits the shared POSIX `pthread_create` worker entry trampoline (`void *fn(void *startup_ptr)`).
///
/// Preserves `libc`'s native TLS block (`%fs`) and System V AMD64 callee-saved registers on the
/// `pthread` stack, switches to Rul's `PROT_NONE`-guarded `8 MiB + 4 KiB` execution stack to invoke
/// `target_func(arg0..arg3)`, catches runtime traps (`70..=76`) cleanly in `ET_DYN` shared-library
/// mode without terminating the host process, unmaps worker-local `Plain` regions, restores the
/// `pthread` stack and callee-saved registers, and returns `NULL` (`0`) to `libc`.
fn emit_sc_pthread_worker_trampoline(
    code: &mut Vec<u8>,
    shared_lib: bool,
    chans: &[Option<AotChanDecl>; MAX_CHAN_SLOTS],
    shared_trap_code_offset: u64,
) -> Result<(), AotError> {
    // 1. Save callee-saved GPRs (plus Win64 RDI, RSI, XMM6..XMM15 on Windows) on OS thread stack.
    if is_win64_target() {
        // 8 pushes (64B) + sub rsp, 184 -> (8 + 64 + 184 = 256 = 16*16 -> rsp % 16 == 0).
        // [rsp + 0..160) saved XMM6..XMM15.
        code.extend_from_slice(&[
            0x53, 0x55, 0x57, 0x56, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57,
        ]);
        code.extend_from_slice(&[0x48, 0x81, 0xEC, 184, 0, 0, 0]);
        crate::aot_windows::emit_win64_save_xmm6_15(code, 0);
        // Move Win64 arg0 (`rcx` = startup_ptr) into `rdi` so rest of trampoline is shared!
        emit_mov_gpr_gpr(code, REG_RDI, REG_RCX);
    } else {
        // 6 pushes (48 bytes) + sub rsp, 8 -> `rsp % 16 == 0`.
        code.extend_from_slice(&[0x53, 0x55, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57]);
        code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x08]); // sub rsp, 8
    }

    // 2. Load worker metadata and slot pointer from `[rdi]` (`startup_ptr`).
    code.extend_from_slice(&[0x4C, 0x8B, 0x7F, 0x10]); // mov r15, [rdi + 16] (worker_r15)
    code.extend_from_slice(&[0x4C, 0x8B, 0x67, 0x08]); // mov r12, [rdi + 8]  (task_slot_ptr)
    code.extend_from_slice(&[0x4C, 0x8B, 0x6F, 0x18]); // mov r13, [rdi + 24] (is_void_flag)

    // Save pthread's `rsp` in `[r15 + SC_LANDING_SP_OFF]` (used on normal return and ET_DYN trap).
    code.extend_from_slice(&[0x48, 0x89, 0xE0]); // mov rax, rsp
    emit_store_r15_reg(code, REG_RAX, SC_LANDING_SP_OFF);
    if is_win64_target() {
        emit_win64_save_teb_stack_bounds(code);
    }

    let worker_trap_ip_patch = if shared_lib {
        code.extend_from_slice(&[0x48, 0x8D, 0x05, 0, 0, 0, 0]); // lea rax, [rip + worker_trap_landing]
        let p = code.len() - 4;
        emit_store_r15_reg(code, REG_RAX, SC_LANDING_IP_OFF);
        Some(p)
    } else {
        None
    };

    // 3. Atomically publish `(Spawning | gen) -> (Running | gen)` via 64-bit `lock cmpxchg`.
    emit_mov_gpr_gpr(code, REG_RBX, REG_R12);
    emit_load_reg_r15(code, REG_RAX, SC_TASK_SELF_OFF);
    code.extend_from_slice(&[0x48, 0xC1, 0xE8, 16]); // shr rax, 16 (gen)
    code.extend_from_slice(&[0x48, 0xC1, 0xE0, 32]); // shl rax, 32 (gen << 32)
    emit_mov_gpr_gpr(code, REG_RDX, REG_RAX);
    code.extend_from_slice(&[0x48, 0x83, 0xC8, TASK_STATE_SPAWNING]); // or rax, 3
    code.extend_from_slice(&[0x48, 0x83, 0xCA, TASK_STATE_RUNNING]); // or rdx, 1
    code.extend_from_slice(&[0xF0, 0x48, 0x0F, 0xB1, 0x13]); // lock cmpxchg qword ptr [rbx], rdx

    // 4. Switch `rsp` to Rul's guarded stack (`startup_ptr`), load target + arg0..arg3, call.
    if is_win64_target() {
        emit_win64_set_teb_stack_bounds_from_task_r12(code);
    }
    code.extend_from_slice(&[0x48, 0x89, 0xFC]); // mov rsp, rdi
    code.extend_from_slice(&[0x48, 0x8B, 0x04, 0x24]); // mov rax, [rsp + 0]  (func_entry_addr)
    code.extend_from_slice(&[0x48, 0x8B, 0x7C, 0x24, 0x20]); // mov rdi, [rsp + 32] (arg0)
    code.extend_from_slice(&[0x48, 0x8B, 0x74, 0x24, 0x28]); // mov rsi, [rsp + 40] (arg1)
    code.extend_from_slice(&[0x48, 0x8B, 0x54, 0x24, 0x30]); // mov rdx, [rsp + 48] (arg2)
    code.extend_from_slice(&[0x48, 0x8B, 0x4C, 0x24, 0x38]); // mov rcx, [rsp + 56] (arg3)
    code.extend_from_slice(&[0x48, 0x83, 0xC4, 0x40]); // add rsp, 64 (16-byte aligned stack_top)
    code.extend_from_slice(&[0x31, 0xED]); // xor ebp, ebp
    let init_budget = (u64::from(MAX_CALL_DEPTH) << 22) | u64::from(MAX_STACK_UNITS);
    emit_movabs_reg(code, REG_R14, init_budget);
    code.extend_from_slice(&[0xFF, 0xD0]); // call rax

    // 5. Normal return: normalize void return, store `ret_val`, restore pthread's `rsp`.
    code.extend_from_slice(&[0x4D, 0x85, 0xED, 0x74, 0x02, 0x31, 0xC0]); // test r13, r13; jz +2; xor eax, eax
    emit_mov_gpr_gpr(code, REG_RBX, REG_R12);
    code.extend_from_slice(&[0x48, 0x89, 0x43, TASK_OFF_RET_VAL]); // mov [rbx + 16], rax
    emit_load_reg_r15(code, REG_RSP, SC_LANDING_SP_OFF);
    if is_win64_target() {
        emit_win64_restore_teb_stack_bounds(code);
    }

    let normal_to_cleanup_patch = if let Some(ip_patch) = worker_trap_ip_patch {
        code.extend_from_slice(&[0xE9, 0, 0, 0, 0]); // jmp worker_cleanup
        let j = code.len() - 4;

        // 5b. ET_DYN worker trap landing pad (`edi = trap_code`, `r15 = worker_r15`).
        let trap_pos = code.len();
        patch_rel32(code, ip_patch, trap_pos)?;
        emit_load_reg_r15(code, REG_RSP, SC_LANDING_SP_OFF);
        if is_win64_target() {
            emit_win64_restore_teb_stack_bounds(code);
        }
        code.extend_from_slice(&[0x41, 0x89, 0xFC]); // mov r12d, edi (zero-extended trap_code)
        emit_load_reg_r15(code, REG_RBX, SC_WORKER_SLOT_PTR_OFF);
        code.extend_from_slice(&[0x4C, 0x89, 0x63, TASK_OFF_TRAP_CODE]); // mov [rbx + 56], r12
                                                                         // Atomically record first non-zero trap_code in `[shared_conc + shared_trap_code_offset]`.
        emit_load_reg_r15(code, REG_RBX, SC_SHARED_CONC_OFF);
        if shared_trap_code_offset > 0 {
            emit_movabs_reg(code, REG_RCX, shared_trap_code_offset);
            code.extend_from_slice(&[0x48, 0x01, 0xCB]); // add rbx, rcx
        }
        code.extend_from_slice(&[0x31, 0xC0]); // xor eax, eax (expected = 0)
        code.extend_from_slice(&[0xF0, 0x4C, 0x0F, 0xB1, 0x23]); // lock cmpxchg qword ptr [rbx], r12
        emit_sc_close_all_chans(code, chans)?;
        Some(j)
    } else {
        None
    };

    // 6. Common worker cleanup: unmap un-dropped worker-local regions `[r15 + 0..2048)` and return NULL.
    let cleanup_pos = code.len();
    if let Some(j) = normal_to_cleanup_patch {
        patch_rel32(code, j, cleanup_pos)?;
    }
    emit_mov_gpr_gpr(code, REG_R13, REG_R15);
    emit_lea_r15_disp(code, REG_R14, 2048);
    let unmap_loop = code.len();
    emit_alu64_rr(code, 0x3B, REG_R13, REG_R14); // cmp r13, r14
    code.extend_from_slice(&[0x0F, 0x83, 0, 0, 0, 0]); // jae unmap_done
    let unmap_done_patch = code.len() - 4;
    code.extend_from_slice(&[0x49, 0x8B, 0x75, 0x10]); // mov rsi, [r13 + 16]
    code.extend_from_slice(&[0x48, 0x85, 0xF6, 0x0F, 0x84, 0, 0, 0, 0]); // test rsi, rsi; jz unmap_next
    let skip1_patch = code.len() - 4;
    code.extend_from_slice(&[0x49, 0x8B, 0x7D, 0x00]); // mov rdi, [r13 + 0]
    code.extend_from_slice(&[0x48, 0x85, 0xFF, 0x0F, 0x84, 0, 0, 0, 0]); // test rdi, rdi; jz unmap_next
    let skip2_patch = code.len() - 4;
    emit_sc_sys_munmap(code);
    let unmap_next_pos = code.len();
    patch_rel32(code, skip1_patch, unmap_next_pos)?;
    patch_rel32(code, skip2_patch, unmap_next_pos)?;
    code.extend_from_slice(&[0x49, 0x83, 0xC5, 32]); // add r13, 32
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]); // jmp unmap_loop
    let unmap_back_patch = code.len() - 4;
    patch_rel32(code, unmap_back_patch, unmap_loop)?;

    let unmap_done_pos = code.len();
    patch_rel32(code, unmap_done_patch, unmap_done_pos)?;
    code.extend_from_slice(&[0x0F, 0xAE, 0xF0]); // mfence
    if is_win64_target() {
        crate::aot_windows::emit_win64_restore_xmm6_15(code, 0);
        code.extend_from_slice(&[0x48, 0x81, 0xC4, 184, 0, 0, 0]);
        code.extend_from_slice(&[
            0x41, 0x5F, 0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0x5E, 0x5F, 0x5D, 0x5B,
        ]);
        code.extend_from_slice(&[0x31, 0xC0, 0xC3]); // xor eax, eax; ret (DWORD 0 to Win32)
    } else {
        code.extend_from_slice(&[0x48, 0x83, 0xC4, 0x08]); // add rsp, 8
        code.extend_from_slice(&[0x41, 0x5F, 0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0x5D, 0x5B]);
        code.extend_from_slice(&[0x31, 0xC0, 0xC3]); // xor eax, eax; ret (return NULL to libc)
    }
    Ok(())
}

/// Emits the shared child-thread entry trampoline jumped to by `SYS_clone` (`rax == 0`).
/// Expects a 64-byte startup frame at `[rsp..rsp+64)`:
/// `[0] func_entry_addr`, `[8] task_slot_ptr`, `[16] worker_r15_base`, `[24] is_void_flag`,
/// `[32..64) arg0..arg3`.
fn emit_sc_worker_trampoline(code: &mut Vec<u8>) -> Result<(), AotError> {
    code.extend_from_slice(&[0x4C, 0x8B, 0x7C, 0x24, 0x10]); // mov r15, [rsp + 16] (worker_r15)
    code.extend_from_slice(&[0x4C, 0x8B, 0x64, 0x24, 0x08]); // mov r12, [rsp + 8]  (task_slot_ptr)
    code.extend_from_slice(&[0x4C, 0x8B, 0x6C, 0x24, 0x18]); // mov r13, [rsp + 24] (is_void_flag)

    // Atomically publish slot state Spawning (3) -> Running (1) for this task's generation
    // before invoking target_func, so even if the child sends TaskSelf over a channel before
    // the parent resumes from SYS_clone, TaskJoin sees Running (1). 64-bit generation-tagged
    // lock cmpxchg never clobbers Joining (2), Free (0), or a reused future generation.
    emit_mov_gpr_gpr(code, REG_RBX, REG_R12);
    emit_load_reg_r15(code, REG_RAX, SC_TASK_SELF_OFF);
    code.extend_from_slice(&[0x48, 0xC1, 0xE8, 16]); // shr rax, 16 (gen)
    code.extend_from_slice(&[0x48, 0xC1, 0xE0, 32]); // shl rax, 32 (gen << 32)
    emit_mov_gpr_gpr(code, REG_RDX, REG_RAX);
    code.extend_from_slice(&[0x48, 0x83, 0xC8, TASK_STATE_SPAWNING]); // or rax, 3 (expected: Spawning | gen)
    code.extend_from_slice(&[0x48, 0x83, 0xCA, TASK_STATE_RUNNING]); // or rdx, 1 (desired: Running | gen)
    code.extend_from_slice(&[0xF0, 0x48, 0x0F, 0xB1, 0x13]); // lock cmpxchg qword ptr [rbx], rdx

    code.extend_from_slice(&[0x48, 0x8B, 0x04, 0x24]); // mov rax, [rsp + 0]  (func_entry_addr)
    code.extend_from_slice(&[0x48, 0x8B, 0x7C, 0x24, 0x20]); // mov rdi, [rsp + 32] (arg0)
    code.extend_from_slice(&[0x48, 0x8B, 0x74, 0x24, 0x28]); // mov rsi, [rsp + 40] (arg1)
    code.extend_from_slice(&[0x48, 0x8B, 0x54, 0x24, 0x30]); // mov rdx, [rsp + 48] (arg2)
    code.extend_from_slice(&[0x48, 0x8B, 0x4C, 0x24, 0x38]); // mov rcx, [rsp + 56] (arg3)
    code.extend_from_slice(&[0x48, 0x83, 0xC4, 0x40]); // add rsp, 64 (16-byte aligned stack_top)
    code.extend_from_slice(&[0x31, 0xED]); // xor ebp, ebp
    let init_budget = (u64::from(MAX_CALL_DEPTH) << 22) | u64::from(MAX_STACK_UNITS);
    emit_movabs_reg(code, REG_R14, init_budget);
    code.extend_from_slice(&[0xFF, 0xD0]); // call rax

    // If worker returns void (r13 != 0), normalize return value to 0.
    code.extend_from_slice(&[0x4D, 0x85, 0xED, 0x74, 0x02, 0x31, 0xC0]); // test r13, r13; jz +2; xor eax, eax
    emit_mov_gpr_gpr(code, REG_RBX, REG_R12);
    code.extend_from_slice(&[0x48, 0x89, 0x43, TASK_OFF_RET_VAL]); // mov [rbx + 16], rax

    // Unmap any un-dropped worker-local Owned regions in `[r15 + 0..2048)` before thread exit.
    emit_mov_gpr_gpr(code, REG_R13, REG_R15);
    emit_lea_r15_disp(code, REG_R14, 2048);
    let unmap_loop = code.len();
    emit_alu64_rr(code, 0x3B, REG_R13, REG_R14); // cmp r13, r14
    code.extend_from_slice(&[0x0F, 0x83, 0x00, 0x00, 0x00, 0x00]); // jae unmap_done
    let unmap_done_patch = code.len() - 4;
    code.extend_from_slice(&[0x49, 0x8B, 0x75, 0x10]); // mov rsi, qword ptr [r13 + 16] (cap_bytes)
    code.extend_from_slice(&[0x48, 0x85, 0xF6, 0x0F, 0x84, 0x00, 0x00, 0x00, 0x00]); // test rsi, rsi; jz unmap_next
    let skip1_patch = code.len() - 4;
    code.extend_from_slice(&[0x49, 0x8B, 0x7D, 0x00]); // mov rdi, qword ptr [r13 + 0] (base_ptr)
    code.extend_from_slice(&[0x48, 0x85, 0xFF, 0x0F, 0x84, 0x00, 0x00, 0x00, 0x00]); // test rdi, rdi; jz unmap_next
    let skip2_patch = code.len() - 4;
    emit_sc_sys_munmap(code);
    let unmap_next_pos = code.len();
    patch_rel32(code, skip1_patch, unmap_next_pos)?;
    patch_rel32(code, skip2_patch, unmap_next_pos)?;
    code.extend_from_slice(&[0x49, 0x83, 0xC5, 32]); // add r13, 32
    code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]); // jmp unmap_loop
    let unmap_back_patch = code.len() - 4;
    patch_rel32(code, unmap_back_patch, unmap_loop)?;

    let unmap_done_pos = code.len();
    patch_rel32(code, unmap_done_patch, unmap_done_pos)?;
    // Publish ret_val before single-thread SYS_exit(0) triggers CLONE_CHILD_CLEARTID + FUTEX_WAKE.
    code.extend_from_slice(&[0x0F, 0xAE, 0xF0]); // mfence
    code.extend_from_slice(&[0x31, 0xFF, 0xB8, 0x3C, 0x00, 0x00, 0x00, 0x0F, 0x05]); // xor edi, edi; mov eax, 60; syscall
    Ok(())
}

/// Emits `TaskSpawn(target_func_id, arg0..arg3)` claiming a free `TaskSlot` into `Spawning (3)`
/// via `lock cmpxchg`, mapping a private `PROT_NONE`-guarded stack and 8192-byte `worker_r15`,
/// invoking either raw `SYS_clone(56)` (`pthread_create_got_id == None`) or POSIX `pthread_create`
/// via `.got` (`pthread_create_got_id == Some(id)`), publishing `Spawning (3) -> Running (1)`,
/// and returning the generation-tagged handle `(gen << 16) | slot` or `-11` (`-EAGAIN`) in `REG_RAX`.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "handles both static zero-libc SYS_clone and dynamic pthread_create worker lifecycle"
)]
fn emit_sc_task_spawn(
    code: &mut Vec<u8>,
    target_func_id: usize,
    is_void_return: bool,
    arg_homes: &[Option<ScHome>; 4],
    task_table_offset: u64,
    pthread_create_got_id: Option<u16>,
    spill_base_slot: u32,
    patches: &mut AotPatchLists,
) -> Result<(), AotError> {
    for (i, opt_home) in arg_homes.iter().enumerate() {
        if let Some(h) = *opt_home {
            emit_load_home_into_gpr(code, REG_RAX, h, spill_base_slot);
        } else {
            code.extend_from_slice(&[0x31, 0xC0]); // xor eax, eax
        }
        emit_store_r15_reg(
            code,
            REG_RAX,
            SC_SYS_ARG0_OFF + i32::try_from(i).unwrap_or(0) * 8,
        );
    }

    emit_sc_save_callee_to_r15(code);

    let mut eagain_patches: Vec<usize> = Vec::new();
    let mut done_patches: Vec<usize> = Vec::new();

    // 1. Scan 64 TaskSlots and atomically claim a free slot (`state: 0 -> 3` Spawning).
    emit_load_reg_r15(code, REG_RBX, SC_SHARED_CONC_OFF);
    if task_table_offset > 0 {
        emit_mov_gpr_imm64(code, REG_RAX, task_table_offset);
        code.extend_from_slice(&[0x48, 0x01, 0xC3]); // add rbx, rax
    }
    code.extend_from_slice(&[0x45, 0x31, 0xC0]); // xor r8d, r8d (slot_idx = 0)
    let claim_loop = code.len();
    code.extend_from_slice(&[0x31, 0xC0]); // xor eax, eax (expected = 0 = Free)
    code.extend_from_slice(&[0xBA, TASK_STATE_SPAWNING, 0x00, 0x00, 0x00]); // mov edx, 3 (desired = Spawning)
    code.extend_from_slice(&[0xF0, 0x0F, 0xB1, 0x13]); // lock cmpxchg dword ptr [rbx], edx
    code.extend_from_slice(&[0x0F, 0x84, 0x00, 0x00, 0x00, 0x00]); // jz claimed
    let claimed_patch = code.len() - 4;
    code.extend_from_slice(&[0x48, 0x83, 0xC3, 64]); // add rbx, 64
    code.extend_from_slice(&[0x49, 0xFF, 0xC0]); // inc r8
    code.extend_from_slice(&[0x49, 0x83, 0xF8, 64, 0x0F, 0x82, 0x00, 0x00, 0x00, 0x00]); // cmp r8, 64; jb claim_loop
    let claim_back = code.len() - 4;
    patch_rel32(code, claim_back, claim_loop)?;
    code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]); // jmp eagain
    eagain_patches.push(code.len() - 4);

    let claimed_pos = code.len();
    patch_rel32(code, claimed_patch, claimed_pos)?;

    // 2. Compute generation-tagged handle `(gen << 16) | (slot_idx + 1)` in r13.
    code.extend_from_slice(&[0x44, 0x8B, 0x6B, TASK_OFF_GEN]); // mov r13d, dword ptr [rbx + 4]
    code.extend_from_slice(&[0x49, 0xC1, 0xE5, 16]); // shl r13, 16
    code.extend_from_slice(&[0x49, 0x8D, 0x40, 0x01]); // lea rax, [r8 + 1]
    emit_alu64_rr(code, 0x0B, REG_R13, REG_RAX); // or r13, rax

    let stack_total_bytes = u64::from(MAX_STACK_UNITS)
        .saturating_mul(8)
        .saturating_add(4096);

    if let Some(pt_create_id) = pthread_create_got_id {
        // Zero 64-bit `pthread_id`, `trap_code`, `stack_base`, `r15_base` while in Spawning (3).
        code.extend_from_slice(&[0x31, 0xC0]); // xor eax, eax
        code.extend_from_slice(&[0x48, 0x89, 0x43, TASK_OFF_PTHREAD_ID]);
        code.extend_from_slice(&[0x48, 0x89, 0x43, TASK_OFF_STACK_BASE]);
        code.extend_from_slice(&[0x48, 0x89, 0x43, TASK_OFF_R15_BASE]);
        code.extend_from_slice(&[0x48, 0x89, 0x43, TASK_OFF_TRAP_CODE]);

        let mut oom_patches: Vec<usize> = Vec::new();

        // 3. Map private guarded stack (`8 * MAX_STACK_UNITS + 4096`) + `PROT_NONE` bottom page.
        emit_movabs_reg(code, REG_RSI, stack_total_bytes);
        emit_sc_sys_mmap_anon_or_branch(code, &mut oom_patches);
        emit_mov_gpr_gpr(code, REG_R12, REG_RAX); // r12 = stack_mmap_base
        code.extend_from_slice(&[0x4C, 0x89, 0x63, TASK_OFF_STACK_BASE]);
        emit_movabs_reg(code, REG_RAX, stack_total_bytes);
        code.extend_from_slice(&[0x48, 0x89, 0x43, TASK_OFF_STACK_LEN]);
        emit_mov_gpr_gpr(code, REG_RDI, REG_R12);
        if is_win64_target() {
            win64_call_helper(
                code,
                crate::aot_windows_rt::WinHelperStubKind::ProtectGuardPage,
            );
            code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x84, 0, 0, 0, 0]); // test eax, eax; jz oom
            oom_patches.push(code.len() - 4);
        } else {
            code.extend_from_slice(&[0xBE, 0x00, 0x10, 0x00, 0x00]); // mov esi, 4096
            code.extend_from_slice(&[0x31, 0xD2]); // xor edx, edx (PROT_NONE)
            code.extend_from_slice(&[0xB8, 0x0A, 0x00, 0x00, 0x00, 0x0F, 0x05]); // SYS_mprotect
            code.extend_from_slice(&[0x48, 0x3D, 0x01, 0xF0, 0xFF, 0xFF, 0x0F, 0x83, 0, 0, 0, 0]);
            oom_patches.push(code.len() - 4);
        }

        // 4. Map private `worker_r15` (8192B on Linux, 16384B on Windows for UTF-16 path scratch).
        let worker_r15_bytes: u32 = if is_win64_target() {
            crate::aot_windows::WIN_META_BYTES_PATH
        } else {
            8192
        };
        code.push(0xBE); // mov esi, worker_r15_bytes
        code.extend_from_slice(&worker_r15_bytes.to_le_bytes());
        emit_sc_sys_mmap_anon_or_branch(code, &mut oom_patches);
        emit_mov_gpr_gpr(code, REG_R9, REG_RAX); // r9 = worker_r15_base
        code.extend_from_slice(&[0x4C, 0x89, 0x4B, TASK_OFF_R15_BASE]);
        code.push(0xB8); // mov eax, worker_r15_bytes
        code.extend_from_slice(&worker_r15_bytes.to_le_bytes());
        code.extend_from_slice(&[0x48, 0x89, 0x43, TASK_OFF_R15_LEN]);

        // Populate shared pointers, `TaskSelf`, and `SC_WORKER_SLOT_PTR_OFF` in `worker_r15`.
        emit_load_reg_r15(code, REG_RAX, SC_SHARED_CONC_OFF);
        emit_store_r9_disp(code, REG_RAX, SC_SHARED_CONC_OFF);
        emit_load_reg_r15(code, REG_RAX, SC_VFD_BASE_OFF);
        emit_store_r9_disp(code, REG_RAX, SC_VFD_BASE_OFF);
        emit_load_reg_r15(code, REG_RAX, SC_INIT_RSP_OFF);
        emit_store_r9_disp(code, REG_RAX, SC_INIT_RSP_OFF);
        emit_store_r9_disp(code, REG_R13, SC_TASK_SELF_OFF);
        emit_store_r9_disp(code, REG_RBX, SC_WORKER_SLOT_PTR_OFF);

        // 5. Build 64-byte startup frame at `r10 = stack_mmap_base + stack_total_bytes - 64`.
        emit_movabs_reg(code, REG_R10, stack_total_bytes - 64);
        emit_alu64_rr(code, 0x03, REG_R10, REG_R12); // add r10, r12
        code.extend_from_slice(&[0x48, 0x8D, 0x05, 0, 0, 0, 0]); // lea rax, [rip + func_entry]
        patches.call_patches.push((code.len() - 4, target_func_id));
        code.extend_from_slice(&[0x49, 0x89, 0x02]); // mov [r10 + 0], rax
        code.extend_from_slice(&[0x49, 0x89, 0x5A, 0x08]); // mov [r10 + 8], rbx
        code.extend_from_slice(&[0x4D, 0x89, 0x4A, 0x10]); // mov [r10 + 16], r9
        if is_void_return {
            code.extend_from_slice(&[0xB8, 0x01, 0x00, 0x00, 0x00]); // mov eax, 1
        } else {
            code.extend_from_slice(&[0x31, 0xC0]); // xor eax, eax
        }
        code.extend_from_slice(&[0x49, 0x89, 0x42, 0x18]); // mov [r10 + 24], rax
        for i in 0..4i32 {
            emit_load_reg_r15(code, REG_RAX, SC_SYS_ARG0_OFF + i * 8);
            let frame_off = u8::try_from(32 + i * 8).unwrap_or(32);
            code.extend_from_slice(&[0x49, 0x89, 0x42, frame_off]); // mov [r10 + 32 + i*8], rax
        }

        // 6. Publish frame before spawning OS worker thread (`CreateThread` on Windows, `pthread_create` on Linux).
        code.extend_from_slice(&[0x0F, 0xAE, 0xF0]); // mfence
        let pt_fail_patch = if is_win64_target() {
            // CreateThread(NULL, 0, trampoline, r10 = startup_ptr, 0, NULL) -> rax = HANDLE (NULL on fail)
            emit_mov_gpr_gpr(code, REG_R11, REG_RSP);
            code.extend_from_slice(&[0x48, 0x83, 0xE4, 0xF0]); // and rsp, -16
            code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x40]); // sub rsp, 64 ([0..32) shadow, [32]=0, [40]=0, [48]=orig_rsp)
            code.extend_from_slice(&[0x4C, 0x89, 0x5C, 0x24, 0x30]); // [rsp+48] = orig_rsp
            code.extend_from_slice(&[0x48, 0xC7, 0x44, 0x24, 0x20, 0, 0, 0, 0]); // dwCreationFlags = 0
            code.extend_from_slice(&[0x48, 0xC7, 0x44, 0x24, 0x28, 0, 0, 0, 0]); // lpThreadId = NULL
            code.extend_from_slice(&[0x31, 0xC9, 0x31, 0xD2]); // rcx=NULL, rdx=0
            code.extend_from_slice(&[0x4C, 0x8D, 0x05, 0, 0, 0, 0]); // lea r8, [rip + trampoline]
            patches.worker_trampoline_patches.push(code.len() - 4);
            emit_mov_gpr_gpr(code, REG_R9, REG_R10); // r9 = startup_ptr
            code.extend_from_slice(&[0xFF, 0x15, 0, 0, 0, 0]); // call [rip + CreateThread]
            win64_record_iat(
                code.len() - 4,
                crate::aot_windows::WinImportKind::CreateThread,
            );
            code.extend_from_slice(&[0x48, 0x8B, 0x64, 0x24, 0x30]); // mov rsp, [rsp+48]
            code.extend_from_slice(&[0x48, 0x85, 0xC0, 0x0F, 0x84, 0, 0, 0, 0]); // test rax, rax; jz pt_fail
            let fp = code.len() - 4;
            code.extend_from_slice(&[0x48, 0x89, 0x43, TASK_OFF_PTHREAD_ID]); // store HANDLE in [rbx+8]
            fp
        } else {
            code.extend_from_slice(&[0x48, 0x8D, 0x7B, TASK_OFF_PTHREAD_ID]); // lea rdi, [rbx + 8]
            code.extend_from_slice(&[0x31, 0xF6]); // xor esi, esi (attr = NULL)
            code.extend_from_slice(&[0x48, 0x8D, 0x15, 0, 0, 0, 0]); // lea rdx, [rip + trampoline]
            patches.worker_trampoline_patches.push(code.len() - 4);
            code.extend_from_slice(&[0x4C, 0x89, 0xD1]); // mov rcx, r10 (startup_ptr)
            code.extend_from_slice(&[0x31, 0xC0]); // xor eax, eax
                                                   // 16-byte stack alignment around GOT call:
            emit_mov_gpr_gpr(code, REG_R11, REG_RSP);
            code.extend_from_slice(&[0x48, 0x83, 0xE4, 0xF0]); // and rsp, -16
            code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x08]); // sub rsp, 8
            emit_push_gpr(code, REG_R11);
            code.extend_from_slice(&[0xFF, 0x15, 0, 0, 0, 0]); // call [rip + got_pthread_create]
            patches.got_patches.push((code.len() - 4, pt_create_id));
            code.push(0x5C); // pop rsp

            code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x85, 0, 0, 0, 0]); // test eax, eax; jnz pt_fail
            code.len() - 4
        };

        // Parent success: publish `pthread_id` and CAS `(Spawning | gen) -> (Running | gen)`.
        code.extend_from_slice(&[0x0F, 0xAE, 0xF0]); // mfence
        emit_mov_gpr_gpr(code, REG_RAX, REG_R13);
        code.extend_from_slice(&[0x48, 0xC1, 0xE8, 16]);
        code.extend_from_slice(&[0x48, 0xC1, 0xE0, 32]);
        emit_mov_gpr_gpr(code, REG_RDX, REG_RAX);
        code.extend_from_slice(&[0x48, 0x83, 0xC8, TASK_STATE_SPAWNING]);
        code.extend_from_slice(&[0x48, 0x83, 0xCA, TASK_STATE_RUNNING]);
        code.extend_from_slice(&[0xF0, 0x48, 0x0F, 0xB1, 0x13]);
        emit_mov_gpr_gpr(code, REG_RAX, REG_R13);
        code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
        done_patches.push(code.len() - 4);

        // OOM during stack/worker_r15 mapping: release slot to Free before trapping 74 so ET_DYN epilogue never hangs on Spawning!
        let oom_pos = code.len();
        for p in oom_patches {
            patch_rel32(code, p, oom_pos)?;
        }
        code.extend_from_slice(&[0x48, 0x8B, 0x7B, TASK_OFF_STACK_BASE]);
        code.extend_from_slice(&[0x48, 0x85, 0xFF, 0x0F, 0x84, 0, 0, 0, 0]);
        let skip_oom_unmap = code.len() - 4;
        code.extend_from_slice(&[0x48, 0x8B, 0x73, TASK_OFF_STACK_LEN]);
        emit_sc_sys_munmap(code);
        let skip_oom_unmap_pos = code.len();
        patch_rel32(code, skip_oom_unmap, skip_oom_unmap_pos)?;
        code.extend_from_slice(&[
            0xC7,
            0x03,
            TASK_STATE_FREE,
            0x00,
            0x00,
            0x00,
            0x0F,
            0xAE,
            0xF0,
        ]);
        emit_sys_exit(code, AOT_EXIT_REGION_OOM as u32);

        // `pthread_create` failed: unmap worker_r15 + stack, release slot to Free, return -EAGAIN.
        let pt_fail_pos = code.len();
        patch_rel32(code, pt_fail_patch, pt_fail_pos)?;
        code.extend_from_slice(&[0x48, 0x8B, 0x7B, TASK_OFF_R15_BASE]);
        code.extend_from_slice(&[0x48, 0x8B, 0x73, TASK_OFF_R15_LEN]);
        emit_sc_sys_munmap(code);
        code.extend_from_slice(&[0x48, 0x8B, 0x7B, TASK_OFF_STACK_BASE]);
        code.extend_from_slice(&[0x48, 0x8B, 0x73, TASK_OFF_STACK_LEN]);
        emit_sc_sys_munmap(code);
        code.extend_from_slice(&[
            0xC7,
            0x03,
            TASK_STATE_FREE,
            0x00,
            0x00,
            0x00,
            0x0F,
            0xAE,
            0xF0,
        ]);
    } else {
        // Pure static zero-libc `SYS_clone` path (unchanged from v1.0).
        // Zero slot.kernel_tid while in Spawning (3) before SYS_clone sets it via CLONE_PARENT_SETTID.
        code.extend_from_slice(&[0xC7, 0x43, TASK_OFF_KERNEL_TID, 0x00, 0x00, 0x00, 0x00]); // mov dword ptr [rbx + 8], 0

        // 3. Map private worker stack (`8 * MAX_STACK_UNITS + 4096`) with bottom `PROT_NONE` guard page.
        emit_movabs_reg(code, REG_RSI, stack_total_bytes);
        emit_sc_sys_mmap_anon(code);
        emit_mov_gpr_gpr(code, REG_R12, REG_RAX); // r12 = stack_mmap_base
        code.extend_from_slice(&[0x4C, 0x89, 0x63, TASK_OFF_STACK_BASE]); // mov [rbx + 24], r12
        emit_movabs_reg(code, REG_RAX, stack_total_bytes);
        code.extend_from_slice(&[0x48, 0x89, 0x43, TASK_OFF_STACK_LEN]); // mov [rbx + 32], rax
        emit_mov_gpr_gpr(code, REG_RDI, REG_R12);
        code.extend_from_slice(&[0xBE, 0x00, 0x10, 0x00, 0x00]); // mov esi, 4096
        code.extend_from_slice(&[0x31, 0xD2]); // xor edx, edx (PROT_NONE)
        code.extend_from_slice(&[0xB8, 0x0A, 0x00, 0x00, 0x00, 0x0F, 0x05]); // SYS_mprotect
        code.extend_from_slice(&[0x48, 0x3D, 0x01, 0xF0, 0xFF, 0xFF, 0x72, 0x0C]);
        emit_sys_exit(code, AOT_EXIT_REGION_OOM as u32);

        // 4. Map private 8192-byte `worker_r15` (zeroed `[0..2048)` regions + private scratch + path scratch).
        code.extend_from_slice(&[0xBE, 0x00, 0x20, 0x00, 0x00]); // mov esi, 8192
        emit_sc_sys_mmap_anon(code);
        emit_mov_gpr_gpr(code, REG_R9, REG_RAX); // r9 = worker_r15_base
        code.extend_from_slice(&[0x4C, 0x89, 0x4B, TASK_OFF_R15_BASE]); // mov [rbx + 40], r9
        code.extend_from_slice(&[0xB8, 0x00, 0x20, 0x00, 0x00]); // mov eax, 8192
        code.extend_from_slice(&[0x48, 0x89, 0x43, TASK_OFF_R15_LEN]); // mov [rbx + 48], rax

        // Populate shared pointers and `TaskSelf` handle in `worker_r15`.
        emit_load_reg_r15(code, REG_RAX, SC_SHARED_CONC_OFF);
        emit_store_r9_disp(code, REG_RAX, SC_SHARED_CONC_OFF);
        emit_load_reg_r15(code, REG_RAX, SC_VFD_BASE_OFF);
        emit_store_r9_disp(code, REG_RAX, SC_VFD_BASE_OFF);
        emit_load_reg_r15(code, REG_RAX, SC_INIT_RSP_OFF);
        emit_store_r9_disp(code, REG_RAX, SC_INIT_RSP_OFF);
        emit_store_r9_disp(code, REG_R13, SC_TASK_SELF_OFF);

        // 5. Build 64-byte startup frame at `rsi = stack_mmap_base + stack_total_bytes - 64`.
        emit_movabs_reg(code, REG_RSI, stack_total_bytes - 64);
        emit_alu64_rr(code, 0x03, REG_RSI, REG_R12); // add rsi, r12
        code.extend_from_slice(&[0x48, 0x8D, 0x05, 0x00, 0x00, 0x00, 0x00]); // lea rax, [rip + disp32]
        patches.call_patches.push((code.len() - 4, target_func_id));
        code.extend_from_slice(&[0x48, 0x89, 0x06]); // mov [rsi + 0], rax (func_entry_addr)
        code.extend_from_slice(&[0x48, 0x89, 0x5E, 0x08]); // mov [rsi + 8], rbx (task_slot_ptr)
        code.extend_from_slice(&[0x4C, 0x89, 0x4E, 0x10]); // mov [rsi + 16], r9 (worker_r15_base)
        if is_void_return {
            code.extend_from_slice(&[0xB8, 0x01, 0x00, 0x00, 0x00]); // mov eax, 1
        } else {
            code.extend_from_slice(&[0x31, 0xC0]); // xor eax, eax
        }
        code.extend_from_slice(&[0x48, 0x89, 0x46, 0x18]); // mov [rsi + 24], rax (is_void_flag)
        for i in 0..4i32 {
            emit_load_reg_r15(code, REG_RAX, SC_SYS_ARG0_OFF + i * 8);
            let frame_off = u8::try_from(32 + i * 8).unwrap_or(32);
            code.extend_from_slice(&[0x48, 0x89, 0x46, frame_off]); // mov [rsi + 32 + i*8], rax
        }

        // 6. SYS_clone(0x00350F00, child_rsp, &slot.kernel_tid, &slot.kernel_tid, 0).
        code.extend_from_slice(&[0xBF, 0x00, 0x0F, 0x35, 0x00]); // mov edi, 0x00350F00
        code.extend_from_slice(&[0x48, 0x8D, 0x53, TASK_OFF_KERNEL_TID]); // lea rdx, [rbx + 8]
        emit_mov_gpr_gpr(code, REG_R10, REG_RDX);
        code.extend_from_slice(&[0x45, 0x31, 0xC0]); // xor r8d, r8d (tls = 0)
        code.extend_from_slice(&[0xB8, 0x38, 0x00, 0x00, 0x00, 0x0F, 0x05]); // mov eax, 56 (SYS_clone); syscall

        code.extend_from_slice(&[0x48, 0x85, 0xC0]); // test rax, rax
        code.extend_from_slice(&[0x0F, 0x84, 0x00, 0x00, 0x00, 0x00]); // jz worker_trampoline (child!)
        patches.worker_trampoline_patches.push(code.len() - 4);
        code.extend_from_slice(&[0x0F, 0x88, 0x00, 0x00, 0x00, 0x00]); // js clone_failed
        let clone_fail_patch = code.len() - 4;

        // Parent success: atomically publish (Spawning | gen) -> (Running | gen) via 64-bit
        // lock cmpxchg (no-op if child already published or slot was already joined/reused) and
        // return handle in rax.
        emit_mov_gpr_gpr(code, REG_RAX, REG_R13);
        code.extend_from_slice(&[0x48, 0xC1, 0xE8, 16]); // shr rax, 16 (gen)
        code.extend_from_slice(&[0x48, 0xC1, 0xE0, 32]); // shl rax, 32 (gen << 32)
        emit_mov_gpr_gpr(code, REG_RDX, REG_RAX);
        code.extend_from_slice(&[0x48, 0x83, 0xC8, TASK_STATE_SPAWNING]); // or rax, 3 (expected: Spawning | gen)
        code.extend_from_slice(&[0x48, 0x83, 0xCA, TASK_STATE_RUNNING]); // or rdx, 1 (desired: Running | gen)
        code.extend_from_slice(&[0xF0, 0x48, 0x0F, 0xB1, 0x13]); // lock cmpxchg qword ptr [rbx], rdx
        emit_mov_gpr_gpr(code, REG_RAX, REG_R13);
        code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]);
        done_patches.push(code.len() - 4);

        // Clone failed: while still in Spawning (3), unmap worker_r15 & stack_mmap, then release slot to Free (0).
        let clone_fail_pos = code.len();
        patch_rel32(code, clone_fail_patch, clone_fail_pos)?;
        code.extend_from_slice(&[0x48, 0x8B, 0x7B, TASK_OFF_R15_BASE]); // mov rdi, [rbx + 40]
        code.extend_from_slice(&[0x48, 0x8B, 0x73, TASK_OFF_R15_LEN]); // mov rsi, [rbx + 48]
        emit_sc_sys_munmap(code);
        code.extend_from_slice(&[0x48, 0x8B, 0x7B, TASK_OFF_STACK_BASE]); // mov rdi, [rbx + 24]
        code.extend_from_slice(&[0x48, 0x8B, 0x73, TASK_OFF_STACK_LEN]); // mov rsi, [rbx + 32]
        emit_sc_sys_munmap(code);
        code.extend_from_slice(&[
            0xC7,
            0x03,
            TASK_STATE_FREE,
            0x00,
            0x00,
            0x00,
            0x0F,
            0xAE,
            0xF0,
        ]); // mov dword [rbx], 0; mfence
    }

    let eagain_pos = code.len();
    for p in eagain_patches {
        patch_rel32(code, p, eagain_pos)?;
    }
    #[expect(clippy::cast_sign_loss, reason = "-EAGAIN (-11) two's complement")]
    emit_mov_gpr_imm64(code, REG_RAX, (-11_i64) as u64);

    let done_pos = code.len();
    for p in done_patches {
        patch_rel32(code, p, done_pos)?;
    }
    emit_sc_restore_callee_from_r15(code);
    Ok(())
}

/// Emits `TaskJoin(handle)` validating `(gen << 16) | slot`, checking self-join (`-35` `-EDEADLK`),
/// atomically transitioning `(Running, gen) -> (Joining, gen)` via 64-bit `lock cmpxchg` (`-3` `-ESRCH`
/// on mismatch), waiting via `SYS_futex` (static `SYS_clone` mode) or `pthread_join` via `.got`
/// (`pthread` mode), unmapping child stack & `worker_r15`, incrementing `gen`, freeing slot,
/// propagating worker traps in `ET_DYN` mode, and returning `slot.ret_val` in `REG_RAX`.
#[expect(
    clippy::too_many_lines,
    reason = "handles both static SYS_futex join and dynamic pthread_join with ET_DYN trap propagation"
)]
fn emit_sc_task_join(
    code: &mut Vec<u8>,
    handle_home: ScHome,
    task_table_offset: u64,
    pthread_join_got_id: Option<u16>,
    shared_lib: bool,
    spill_base_slot: u32,
    patches: &mut AotPatchLists,
) -> Result<(), AotError> {
    emit_load_home_into_gpr(code, REG_RAX, handle_home, spill_base_slot);
    emit_store_r15_reg(code, REG_RAX, SC_SYS_ARG0_OFF);

    emit_sc_save_callee_to_r15(code);

    let mut einval_patches: Vec<usize> = Vec::new();
    let mut edeadlk_patches: Vec<usize> = Vec::new();
    let mut esrch_patches: Vec<usize> = Vec::new();
    let mut done_patches: Vec<usize> = Vec::new();

    emit_load_reg_r15(code, REG_R12, SC_SYS_ARG0_OFF); // handle
                                                       // handle <= 0 -> -EINVAL
    code.extend_from_slice(&[0x4D, 0x85, 0xE4, 0x0F, 0x8E, 0x00, 0x00, 0x00, 0x00]); // test r12, r12; jle einval
    einval_patches.push(code.len() - 4);
    // (handle >> 48) != 0 -> -EINVAL
    emit_mov_gpr_gpr(code, REG_RCX, REG_R12);
    code.extend_from_slice(&[
        0x48, 0xC1, 0xE9, 48, 0x48, 0x85, 0xC9, 0x0F, 0x85, 0, 0, 0, 0,
    ]);
    einval_patches.push(code.len() - 4);
    // slot = handle & 0xFFFF must be in 1..=64
    emit_mov_gpr_gpr(code, REG_RAX, REG_R12);
    code.extend_from_slice(&[0x25, 0xFF, 0xFF, 0x00, 0x00]); // and eax, 0xFFFF
    code.extend_from_slice(&[0x48, 0x83, 0xF8, 1, 0x0F, 0x82, 0, 0, 0, 0]); // cmp rax, 1; jb einval
    einval_patches.push(code.len() - 4);
    code.extend_from_slice(&[0x48, 0x83, 0xF8, 64, 0x0F, 0x87, 0, 0, 0, 0]); // cmp rax, 64; ja einval
    einval_patches.push(code.len() - 4);
    // expected_gen = handle >> 16 must be != 0
    emit_mov_gpr_gpr(code, REG_R13, REG_R12);
    code.extend_from_slice(&[0x49, 0xC1, 0xED, 16]); // shr r13, 16
    code.extend_from_slice(&[0x45, 0x85, 0xED, 0x0F, 0x84, 0, 0, 0, 0]); // test r13d, r13d; jz einval
    einval_patches.push(code.len() - 4);

    // Self-join check: handle == TaskSelf -> -EDEADLK (-35).
    emit_load_reg_r15(code, REG_RCX, SC_TASK_SELF_OFF);
    emit_alu64_rr(code, 0x3B, REG_R12, REG_RCX);
    code.extend_from_slice(&[0x0F, 0x84, 0, 0, 0, 0]); // je edeadlk
    edeadlk_patches.push(code.len() - 4);

    // Compute rbx = shared_conc + task_table_offset + (slot - 1) * 64.
    code.extend_from_slice(&[0x48, 0xFF, 0xC8, 0x48, 0xC1, 0xE0, 6]); // dec rax; shl rax, 6
    emit_load_reg_r15(code, REG_RBX, SC_SHARED_CONC_OFF);
    if task_table_offset > 0 {
        emit_mov_gpr_imm64(code, REG_RCX, task_table_offset);
        code.extend_from_slice(&[0x48, 0x01, 0xCB]); // add rbx, rcx
    }
    code.extend_from_slice(&[0x48, 0x01, 0xC3]); // add rbx, rax

    // Atomically verify (state == 1 && gen == expected_gen) and transition state 1 -> 2.
    emit_mov_gpr_gpr(code, REG_RAX, REG_R13);
    code.extend_from_slice(&[0x48, 0xC1, 0xE0, 32]); // shl rax, 32
    emit_mov_gpr_gpr(code, REG_RDX, REG_RAX);
    code.extend_from_slice(&[0x48, 0x83, 0xC8, TASK_STATE_RUNNING]); // or rax, 1
    code.extend_from_slice(&[0x48, 0x83, 0xCA, TASK_STATE_JOINING]); // or rdx, 2
    code.extend_from_slice(&[0xF0, 0x48, 0x0F, 0xB1, 0x13]); // lock cmpxchg qword ptr [rbx], rdx
    code.extend_from_slice(&[0x0F, 0x85, 0, 0, 0, 0]); // jnz esrch
    esrch_patches.push(code.len() - 4);

    if let Some(pt_join_id) = pthread_join_got_id {
        // Wait until parent's `pthread_create` has published non-zero `pthread_t` at `[rbx + 8]`.
        let wait_pt_pos = code.len();
        code.extend_from_slice(&[0x48, 0x8B, 0x7B, TASK_OFF_PTHREAD_ID]); // mov rdi, [rbx + 8]
        code.extend_from_slice(&[0x48, 0x85, 0xFF, 0x0F, 0x85, 0, 0, 0, 0]); // test rdi, rdi; jnz got_pt
        let got_pt_patch = code.len() - 4;
        code.extend_from_slice(&[0xF3, 0x90]); // pause
        code.extend_from_slice(&[0xE9, 0, 0, 0, 0]); // jmp wait_pt
        let wait_pt_back = code.len() - 4;
        patch_rel32(code, wait_pt_back, wait_pt_pos)?;
        let got_pt_pos = code.len();
        patch_rel32(code, got_pt_patch, got_pt_pos)?;

        // Join OS worker thread (`WaitForSingleObject + CloseHandle` on Windows, `pthread_join` on Linux).
        if is_win64_target() {
            emit_mov_gpr_gpr(code, REG_RCX, REG_RDI); // rcx = thread HANDLE
            code.extend_from_slice(&[0xBA, 0xFF, 0xFF, 0xFF, 0xFF]); // mov edx, INFINITE
            win64_call_iat(code, crate::aot_windows::WinImportKind::WaitForSingleObject);
            code.extend_from_slice(&[0x48, 0x8B, 0x4B, TASK_OFF_PTHREAD_ID]); // rcx = thread HANDLE
            win64_call_iat(code, crate::aot_windows::WinImportKind::CloseHandle);
        } else {
            // Call `pthread_join(rdi = pthread_id, rsi = NULL)` via `.got` with 16-byte aligned `rsp`.
            code.extend_from_slice(&[0x31, 0xF6]); // xor esi, esi
            code.extend_from_slice(&[0x31, 0xC0]); // xor eax, eax
            emit_mov_gpr_gpr(code, REG_R11, REG_RSP);
            code.extend_from_slice(&[0x48, 0x83, 0xE4, 0xF0]); // and rsp, -16
            code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x08]); // sub rsp, 8
            emit_push_gpr(code, REG_R11);
            code.extend_from_slice(&[0xFF, 0x15, 0, 0, 0, 0]); // call [rip + got_pthread_join]
            patches.got_patches.push((code.len() - 4, pt_join_id));
            code.push(0x5C); // pop rsp
        }

        // Child pthread fully joined; read `ret_val` (`r12`) and `trap_code` (`r14`), unmap, advance gen, free slot.
        code.extend_from_slice(&[0x4C, 0x8B, 0x63, TASK_OFF_RET_VAL]); // mov r12, [rbx + 16]
        code.extend_from_slice(&[0x4C, 0x8B, 0x73, TASK_OFF_TRAP_CODE]); // mov r14, [rbx + 56]
        code.extend_from_slice(&[0x48, 0x8B, 0x7B, TASK_OFF_STACK_BASE]);
        code.extend_from_slice(&[0x48, 0x8B, 0x73, TASK_OFF_STACK_LEN]);
        emit_sc_sys_munmap(code);
        code.extend_from_slice(&[0x48, 0x8B, 0x7B, TASK_OFF_R15_BASE]);
        code.extend_from_slice(&[0x48, 0x8B, 0x73, TASK_OFF_R15_LEN]);
        emit_sc_sys_munmap(code);

        code.extend_from_slice(&[0x31, 0xC0]); // xor eax, eax
        code.extend_from_slice(&[0x48, 0x89, 0x43, TASK_OFF_PTHREAD_ID]);
        code.extend_from_slice(&[0x48, 0x89, 0x43, TASK_OFF_TRAP_CODE]);
        code.extend_from_slice(&[0x41, 0xFF, 0xC5]); // inc r13d
        code.extend_from_slice(&[0xB8, 0x01, 0x00, 0x00, 0x00]); // mov eax, 1
        code.extend_from_slice(&[0x45, 0x85, 0xED, 0x44, 0x0F, 0x44, 0xE8]); // test r13d, r13d; cmovz r13d, eax
        code.extend_from_slice(&[0x44, 0x89, 0xE8]); // mov eax, r13d
        code.extend_from_slice(&[0x48, 0xC1, 0xE0, 32]); // shl rax, 32
        code.extend_from_slice(&[0x48, 0x89, 0x03, 0x0F, 0xAE, 0xF0]); // mov [rbx], rax; mfence

        if shared_lib {
            // Propagate any worker runtime trap (`70..=76`) immediately to this thread's landing pad.
            code.extend_from_slice(&[0x4D, 0x85, 0xF6, 0x0F, 0x84, 0, 0, 0, 0]); // test r14, r14; jz no_trap
            let no_trap_patch = code.len() - 4;
            code.extend_from_slice(&[0x44, 0x89, 0xF7]); // mov edi, r14d
            code.extend_from_slice(&[0x41, 0xFF, 0xA7]); // jmp qword ptr [r15 + SC_LANDING_IP_OFF]
            code.extend_from_slice(&SC_LANDING_IP_OFF.to_le_bytes());
            let no_trap_pos = code.len();
            patch_rel32(code, no_trap_patch, no_trap_pos)?;
        }

        emit_mov_gpr_gpr(code, REG_RAX, REG_R12);
        code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
        done_patches.push(code.len() - 4);
    } else {
        // Pure static zero-libc `SYS_futex` wait path (unchanged from v1.0).
        let wait_tid_pos = code.len();
        code.extend_from_slice(&[0x8B, 0x53, TASK_OFF_KERNEL_TID]); // mov edx, dword ptr [rbx + 8]
        code.extend_from_slice(&[0x85, 0xD2, 0x0F, 0x84, 0, 0, 0, 0]); // test edx, edx; jz tid_exited
        let tid_exited_patch = code.len() - 4;
        code.extend_from_slice(&[0x48, 0x8D, 0x7B, TASK_OFF_KERNEL_TID]); // lea rdi, [rbx + 8]
        code.extend_from_slice(&[0x31, 0xF6]); // xor esi, esi (FUTEX_WAIT = 0)
        code.extend_from_slice(&[0x45, 0x31, 0xD2, 0x45, 0x31, 0xC0, 0x45, 0x31, 0xC9]);
        code.extend_from_slice(&[0xB8, 0xCA, 0x00, 0x00, 0x00, 0x0F, 0x05]); // SYS_futex
        code.extend_from_slice(&[0xE9, 0, 0, 0, 0]); // jmp wait_tid
        let wait_back = code.len() - 4;
        patch_rel32(code, wait_back, wait_tid_pos)?;

        let tid_exited_pos = code.len();
        patch_rel32(code, tid_exited_patch, tid_exited_pos)?;

        // Child thread is fully terminated; read ret_val, unmap stack + worker_r15, advance gen, free slot.
        code.extend_from_slice(&[0x4C, 0x8B, 0x63, TASK_OFF_RET_VAL]); // mov r12, [rbx + 16]
        code.extend_from_slice(&[0x48, 0x8B, 0x7B, TASK_OFF_STACK_BASE]);
        code.extend_from_slice(&[0x48, 0x8B, 0x73, TASK_OFF_STACK_LEN]);
        emit_sc_sys_munmap(code);
        code.extend_from_slice(&[0x48, 0x8B, 0x7B, TASK_OFF_R15_BASE]);
        code.extend_from_slice(&[0x48, 0x8B, 0x73, TASK_OFF_R15_LEN]);
        emit_sc_sys_munmap(code);

        code.extend_from_slice(&[0x41, 0xFF, 0xC5]); // inc r13d
        code.extend_from_slice(&[0xB8, 0x01, 0x00, 0x00, 0x00]); // mov eax, 1
        code.extend_from_slice(&[0x45, 0x85, 0xED, 0x44, 0x0F, 0x44, 0xE8]);
        code.extend_from_slice(&[0x44, 0x89, 0xE8]);
        code.extend_from_slice(&[0x48, 0xC1, 0xE0, 32]);
        code.extend_from_slice(&[0x48, 0x89, 0x03, 0x0F, 0xAE, 0xF0]);
        emit_mov_gpr_gpr(code, REG_RAX, REG_R12);
        code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
        done_patches.push(code.len() - 4);
    }

    emit_sc_error_stubs(
        code,
        &[
            (&einval_patches, -22),
            (&edeadlk_patches, -35),
            (&esrch_patches, -3),
        ],
        &mut done_patches,
    )?;

    let done_pos = code.len();
    for p in done_patches {
        patch_rel32(code, p, done_pos)?;
    }
    emit_sc_restore_callee_from_r15(code);
    Ok(())
}

/// Allocates the 4096-byte program-global region table in `r15` (unless already mapped),
/// maps all `min_len > 0` regions, and reads stdin to EOF into the declared `RegionRole::Input` region if present.
fn emit_sc_region_startup(
    code: &mut Vec<u8>,
    regions: &[Option<AotRegionDecl>; MAX_REGION_SLOTS],
    r15_already_mapped: bool,
) -> Result<(), AotError> {
    if !r15_already_mapped {
        code.extend_from_slice(&[0xBE, 0x00, 0x10, 0x00, 0x00]);
        emit_sc_sys_mmap_anon(code);
        code.extend_from_slice(&[0x49, 0x89, 0xC7]); // mov r15, rax
    }

    for (slot, opt_decl) in regions.iter().enumerate() {
        let Some(decl) = *opt_decl else {
            continue;
        };
        let off_base = sc_region_off(slot, 0);
        let off_len = sc_region_off(slot, 8);
        let off_cap = sc_region_off(slot, 16);

        if decl.role == RegionRole::Input {
            if is_win64_target() {
                if decl.max_len == 0 {
                    code.extend_from_slice(&[0x31, 0xFF]); // rdi = 0 (stdin)
                    emit_lea_r15_disp(code, REG_RSI, SC_SCRATCH_IO_OFF);
                    code.extend_from_slice(&[0xBA, 1, 0, 0, 0]); // rdx = 1
                    emit_mov_gpr_imm64(code, REG_RCX, CAP_STDIO);
                    win64_call_helper(code, crate::aot_windows_rt::WinHelperStubKind::SysRead);
                    code.extend_from_slice(&[0x48, 0x85, 0xC0, 0x74, 0x0C]);
                    emit_sys_exit(code, AOT_EXIT_REGION_OOM as u32);
                } else {
                    let max_cap = align_up_4096(decl.max_len);
                    code.extend_from_slice(&[0x45, 0x31, 0xE4]); // r12 = len
                    code.extend_from_slice(&[0x45, 0x31, 0xED]); // r13 = cap
                    code.extend_from_slice(&[0x45, 0x31, 0xF6]); // r14 = base

                    let read_loop_pos = code.len();
                    emit_movabs_reg(code, 0, decl.max_len);
                    code.extend_from_slice(&[0x49, 0x39, 0xC4, 0x0F, 0x82, 0, 0, 0, 0]);
                    let not_full_patch = code.len() - 4;
                    // Probe 1 extra byte for overflow past max_len
                    code.extend_from_slice(&[0x31, 0xFF]);
                    emit_lea_r15_disp(code, REG_RSI, SC_SCRATCH_IO_OFF);
                    code.extend_from_slice(&[0xBA, 1, 0, 0, 0]);
                    emit_mov_gpr_imm64(code, REG_RCX, CAP_STDIO);
                    win64_call_helper(code, crate::aot_windows_rt::WinHelperStubKind::SysRead);
                    code.extend_from_slice(&[0x48, 0x85, 0xC0, 0x0F, 0x84, 0, 0, 0, 0]);
                    let probe_done_patch = code.len() - 4;
                    emit_sys_exit(code, AOT_EXIT_REGION_OOM as u32);

                    let not_full_pos = code.len();
                    patch_rel32(code, not_full_patch, not_full_pos)?;
                    code.extend_from_slice(&[0x4D, 0x39, 0xEC, 0x0F, 0x82, 0, 0, 0, 0]);
                    let have_cap_1 = code.len() - 4;
                    code.extend_from_slice(&[0x4D, 0x85, 0xED, 0x0F, 0x85, 0, 0, 0, 0]);
                    let grow_patch = code.len() - 4;
                    code.extend_from_slice(&[0xBE, 0x00, 0x10, 0x00, 0x00]);
                    emit_sc_sys_mmap_anon(code);
                    code.extend_from_slice(&[0x49, 0x89, 0xC6, 0x41, 0xBD, 0x00, 0x10, 0x00, 0x00]);
                    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
                    let have_cap_2 = code.len() - 4;

                    let grow_pos = code.len();
                    patch_rel32(code, grow_patch, grow_pos)?;
                    code.extend_from_slice(&[0x4C, 0x89, 0xEA, 0x48, 0xD1, 0xE2]);
                    emit_movabs_reg(code, 0, max_cap);
                    code.extend_from_slice(&[0x48, 0x39, 0xC2, 0x48, 0x0F, 0x47, 0xD0]);
                    code.extend_from_slice(&[0x48, 0x89, 0xD3, 0x4C, 0x89, 0xF7, 0x4C, 0x89, 0xEE]);
                    emit_sc_sys_mremap(code);
                    code.extend_from_slice(&[0x49, 0x89, 0xC6, 0x49, 0x89, 0xDD]);

                    let have_cap_pos = code.len();
                    patch_rel32(code, have_cap_1, have_cap_pos)?;
                    patch_rel32(code, have_cap_2, have_cap_pos)?;
                    emit_movabs_reg(code, 2, decl.max_len);
                    code.extend_from_slice(&[0x49, 0x39, 0xD5, 0x49, 0x0F, 0x42, 0xD5]);
                    code.extend_from_slice(&[0x4C, 0x29, 0xE2, 0x4C, 0x89, 0xF6, 0x4C, 0x01, 0xE6]);
                    code.extend_from_slice(&[0x31, 0xFF]); // rdi = 0
                    emit_mov_gpr_imm64(code, REG_RCX, CAP_STDIO);
                    win64_call_helper(code, crate::aot_windows_rt::WinHelperStubKind::SysRead);
                    code.extend_from_slice(&[0x48, 0x85, 0xC0, 0x79, 0x0C]);
                    emit_sys_exit(code, AOT_EXIT_REGION_OOM as u32);
                    code.extend_from_slice(&[0x0F, 0x84, 0, 0, 0, 0]);
                    let read_done_patch = code.len() - 4;
                    code.extend_from_slice(&[0x49, 0x01, 0xC4, 0xE9, 0, 0, 0, 0]);
                    let loop_back = code.len() - 4;
                    patch_rel32(code, loop_back, read_loop_pos)?;

                    let input_done_pos = code.len();
                    patch_rel32(code, probe_done_patch, input_done_pos)?;
                    patch_rel32(code, read_done_patch, input_done_pos)?;
                    emit_store_r15_reg(code, 14, off_base);
                    emit_store_r15_reg(code, 12, off_len);
                    emit_store_r15_reg(code, 13, off_cap);
                }
            } else if decl.max_len == 0 {
                let probe_pos = code.len();
                code.extend_from_slice(&[0x31, 0xFF]);
                code.extend_from_slice(&[0x49, 0x8D, 0xB7]);
                code.extend_from_slice(&SC_SCRATCH_IO_OFF.to_le_bytes());
                code.extend_from_slice(&[0xBA, 0x01, 0x00, 0x00, 0x00]);
                code.extend_from_slice(&[0x31, 0xC0, 0x0F, 0x05]);
                code.extend_from_slice(&[0x48, 0x83, 0xF8, 0xFC]);
                code.extend_from_slice(&[0x0F, 0x84, 0x00, 0x00, 0x00, 0x00]);
                let eintr_patch = code.len() - 4;
                patch_rel32(code, eintr_patch, probe_pos)?;
                code.extend_from_slice(&[0x48, 0x85, 0xC0, 0x74, 0x0C]);
                emit_sys_exit(code, AOT_EXIT_REGION_OOM as u32);
            } else {
                let max_cap = align_up_4096(decl.max_len);
                code.extend_from_slice(&[0x45, 0x31, 0xE4]); // xor r12d, r12d
                code.extend_from_slice(&[0x45, 0x31, 0xED]); // xor r13d, r13d
                code.extend_from_slice(&[0x45, 0x31, 0xF6]); // xor r14d, r14d

                let read_loop_pos = code.len();
                emit_movabs_reg(code, 0, decl.max_len);
                code.extend_from_slice(&[0x49, 0x39, 0xC4]);
                code.extend_from_slice(&[0x0F, 0x82, 0x00, 0x00, 0x00, 0x00]);
                let not_full_patch = code.len() - 4;

                let probe_eof_pos = code.len();
                code.extend_from_slice(&[0x31, 0xFF]);
                code.extend_from_slice(&[0x49, 0x8D, 0xB7]);
                code.extend_from_slice(&SC_SCRATCH_IO_OFF.to_le_bytes());
                code.extend_from_slice(&[0xBA, 0x01, 0x00, 0x00, 0x00]);
                code.extend_from_slice(&[0x31, 0xC0, 0x0F, 0x05]);
                code.extend_from_slice(&[0x48, 0x83, 0xF8, 0xFC]);
                code.extend_from_slice(&[0x0F, 0x84, 0x00, 0x00, 0x00, 0x00]);
                let probe_eintr_patch = code.len() - 4;
                patch_rel32(code, probe_eintr_patch, probe_eof_pos)?;
                code.extend_from_slice(&[0x48, 0x85, 0xC0]);
                code.extend_from_slice(&[0x0F, 0x84, 0x00, 0x00, 0x00, 0x00]);
                let probe_done_patch = code.len() - 4;
                emit_sys_exit(code, AOT_EXIT_REGION_OOM as u32);

                let not_full_pos = code.len();
                patch_rel32(code, not_full_patch, not_full_pos)?;

                code.extend_from_slice(&[0x4D, 0x39, 0xEC]);
                code.extend_from_slice(&[0x0F, 0x82, 0x00, 0x00, 0x00, 0x00]);
                let have_cap_patch_1 = code.len() - 4;

                code.extend_from_slice(&[0x4D, 0x85, 0xED]);
                code.extend_from_slice(&[0x0F, 0x85, 0x00, 0x00, 0x00, 0x00]);
                let grow_mremap_patch = code.len() - 4;

                code.extend_from_slice(&[0xBE, 0x00, 0x10, 0x00, 0x00]);
                emit_sc_sys_mmap_anon(code);
                code.extend_from_slice(&[0x49, 0x89, 0xC6]);
                code.extend_from_slice(&[0x41, 0xBD, 0x00, 0x10, 0x00, 0x00]);
                code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]);
                let have_cap_patch_2 = code.len() - 4;

                let grow_mremap_pos = code.len();
                patch_rel32(code, grow_mremap_patch, grow_mremap_pos)?;
                code.extend_from_slice(&[0x4C, 0x89, 0xEA]);
                code.extend_from_slice(&[0x48, 0xD1, 0xE2]);
                emit_movabs_reg(code, 0, max_cap);
                code.extend_from_slice(&[0x48, 0x39, 0xC2, 0x48, 0x0F, 0x47, 0xD0]);
                code.extend_from_slice(&[0x48, 0x89, 0xD3]);
                code.extend_from_slice(&[0x4C, 0x89, 0xF7]);
                code.extend_from_slice(&[0x4C, 0x89, 0xEE]);
                emit_sc_sys_mremap(code);
                code.extend_from_slice(&[0x49, 0x89, 0xC6]);
                code.extend_from_slice(&[0x49, 0x89, 0xDD]);

                let have_cap_pos = code.len();
                patch_rel32(code, have_cap_patch_1, have_cap_pos)?;
                patch_rel32(code, have_cap_patch_2, have_cap_pos)?;

                emit_movabs_reg(code, 2, decl.max_len);
                code.extend_from_slice(&[0x49, 0x39, 0xD5, 0x49, 0x0F, 0x42, 0xD5]);
                code.extend_from_slice(&[0x4C, 0x29, 0xE2]);
                code.extend_from_slice(&[0x4C, 0x89, 0xF6]);
                code.extend_from_slice(&[0x4C, 0x01, 0xE6]);
                code.extend_from_slice(&[0x31, 0xFF, 0x31, 0xC0, 0x0F, 0x05]);
                code.extend_from_slice(&[0x48, 0x83, 0xF8, 0xFC]);
                code.extend_from_slice(&[0x0F, 0x84, 0x00, 0x00, 0x00, 0x00]);
                let read_eintr_patch = code.len() - 4;
                patch_rel32(code, read_eintr_patch, read_loop_pos)?;
                code.extend_from_slice(&[0x48, 0x85, 0xC0, 0x79, 0x0C]);
                emit_sys_exit(code, AOT_EXIT_REGION_OOM as u32);
                code.extend_from_slice(&[0x0F, 0x84, 0x00, 0x00, 0x00, 0x00]);
                let read_done_patch = code.len() - 4;
                code.extend_from_slice(&[0x49, 0x01, 0xC4]);
                code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]);
                let loop_back_patch = code.len() - 4;
                patch_rel32(code, loop_back_patch, read_loop_pos)?;

                let input_done_pos = code.len();
                patch_rel32(code, probe_done_patch, input_done_pos)?;
                patch_rel32(code, read_done_patch, input_done_pos)?;

                emit_store_r15_reg(code, 14, off_base);
                emit_store_r15_reg(code, 12, off_len);
                emit_store_r15_reg(code, 13, off_cap);
            }
        } else if decl.min_len > 0 {
            let elem_bytes = decl.elem.region_elem_bytes() as u64;
            let init_cap = align_up_4096(decl.min_len.saturating_mul(elem_bytes));
            emit_movabs_reg(code, 6, init_cap);
            emit_sc_sys_mmap_anon(code);
            emit_store_r15_reg(code, 0, off_base);
            emit_movabs_reg(code, 0, decl.min_len);
            emit_store_r15_reg(code, 0, off_len);
            emit_movabs_reg(code, 0, init_cap);
            emit_store_r15_reg(code, 0, off_cap);
        }
    }
    Ok(())
}

fn emit_sc_region_new(
    code: &mut Vec<u8>,
    slot: usize,
    decl: AotRegionDecl,
    len_home: ScHome,
    spill_base_slot: u32,
) -> Result<(), AotError> {
    let off_base = sc_region_off(slot, 0);
    let off_len = sc_region_off(slot, 8);
    let off_cap = sc_region_off(slot, 16);
    let elem_bytes = decl.elem.region_elem_bytes();

    emit_load_home_into_gpr(code, REG_RAX, len_home, spill_base_slot);
    emit_sc_save_callee_to_r15(code);
    emit_mov_gpr_gpr(code, REG_R12, REG_RAX);

    if decl.min_len > 0 {
        emit_movabs_reg(code, 0, decl.min_len);
        code.extend_from_slice(&[0x49, 0x39, 0xC4, 0x73, 0x0C]);
        emit_sys_exit(code, AOT_EXIT_REGION_OOM as u32);
    }
    emit_movabs_reg(code, 0, decl.max_len);
    code.extend_from_slice(&[0x49, 0x39, 0xC4, 0x76, 0x0C]);
    emit_sys_exit(code, AOT_EXIT_REGION_OOM as u32);

    code.extend_from_slice(&[0x4C, 0x89, 0xE3]); // mov rbx, r12
    if elem_bytes == 8 {
        code.extend_from_slice(&[0x48, 0xC1, 0xE3, 0x03]);
    }

    emit_load_reg_r15(code, 6, off_cap);
    code.extend_from_slice(&[0x48, 0x39, 0xF3]);
    code.extend_from_slice(&[0x0F, 0x86, 0x00, 0x00, 0x00, 0x00]);
    let reuse_patch = code.len() - 4;

    code.extend_from_slice(&[0x48, 0x85, 0xF6]);
    code.extend_from_slice(&[0x0F, 0x84, 0x00, 0x00, 0x00, 0x00]);
    let skip_unmap_patch = code.len() - 4;
    emit_load_reg_r15(code, 7, off_base);
    emit_sc_sys_munmap(code);
    code.extend_from_slice(&[0x31, 0xC0]);
    emit_store_r15_reg(code, 0, off_base);
    emit_store_r15_reg(code, 0, off_len);
    emit_store_r15_reg(code, 0, off_cap);

    let skip_unmap_pos = code.len();
    patch_rel32(code, skip_unmap_patch, skip_unmap_pos)?;

    code.extend_from_slice(&[0x48, 0x81, 0xC3, 0xFF, 0x0F, 0x00, 0x00]);
    code.extend_from_slice(&[0x48, 0x81, 0xE3, 0x00, 0xF0, 0xFF, 0xFF]);
    code.extend_from_slice(&[0x48, 0x89, 0xDE]);
    emit_sc_sys_mmap_anon(code);
    emit_store_r15_reg(code, 0, off_base);
    emit_store_r15_reg(code, 12, off_len);
    emit_store_r15_reg(code, 3, off_cap);
    code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]);
    let done_patch = code.len() - 4;

    let reuse_pos = code.len();
    patch_rel32(code, reuse_patch, reuse_pos)?;
    emit_load_reg_r15(code, 7, off_base);
    code.extend_from_slice(&[0x48, 0x89, 0xD9]);
    code.extend_from_slice(&[0x31, 0xC0, 0xFC, 0xF3, 0xAA]);
    emit_store_r15_reg(code, 12, off_len);

    let done_pos = code.len();
    patch_rel32(code, done_patch, done_pos)?;
    emit_sc_restore_callee_from_r15(code);
    Ok(())
}

/// Emits a fail-closed check rejecting region lifecycle or ownership-transfer operations on a
/// pinned caller-owned buffer slot (`((pinned_mask >> (slot_off_reg >> 5)) & 1) != 0`), trapping
/// with `74` without clobbering `rax, rdi, rsi, rdx, rcx`.
fn emit_sc_check_not_pinned_reg(code: &mut Vec<u8>, slot_off_reg: u8) {
    // mov r11, slot_off_reg; shr r11, 5; bt qword ptr [r15 + SC_CALLER_PINNED_MASK_OFF], r11; jnc +12; trap(74)
    emit_mov_gpr_gpr(code, REG_R11, slot_off_reg);
    code.extend_from_slice(&[0x49, 0xC1, 0xEB, 0x05]); // shr r11, 5
    code.extend_from_slice(&[0x4D, 0x0F, 0xA3, 0x9F]); // bt qword ptr [r15 + disp32], r11
    code.extend_from_slice(&SC_CALLER_PINNED_MASK_OFF.to_le_bytes());
    code.extend_from_slice(&[0x73, 0x0C]); // jnc +12
    emit_sys_exit(code, AOT_EXIT_REGION_OOM as u32);
}

/// Convenience wrapper for `emit_sc_check_not_pinned_reg` with `slot_off` in `rdi`.
fn emit_sc_check_not_pinned_rdi(code: &mut Vec<u8>) {
    emit_sc_check_not_pinned_reg(code, REG_RDI);
}

/// Shared out-of-line stub for `RegionNew`.
/// Calling convention: `rax = len`, `rdi = slot_off`, `rsi = elem_shift (0|3)`, `rdx = min_len`, `rcx = max_len`.
fn emit_sc_region_new_stub(code: &mut Vec<u8>, shared_lib: bool) -> Result<(), AotError> {
    emit_sc_save_callee_to_r15(code);
    if shared_lib {
        emit_sc_check_not_pinned_rdi(code);
    }
    emit_mov_gpr_gpr(code, REG_R12, REG_RAX); // r12 = len
    emit_mov_gpr_gpr(code, REG_R13, REG_R15);
    emit_alu64_rr(code, 0x03, REG_R13, REG_RDI); // r13 = &desc

    // Check r12 >= rdx (min_len) -> else exit(74)
    emit_alu64_rr(code, 0x3B, REG_R12, REG_RDX);
    code.extend_from_slice(&[0x73, 0x0C]); // jae +12
    emit_sys_exit(code, AOT_EXIT_REGION_OOM as u32);
    // Check r12 <= rcx (max_len) -> else exit(74)
    emit_alu64_rr(code, 0x3B, REG_R12, REG_RCX);
    code.extend_from_slice(&[0x76, 0x0C]); // jbe +12
    emit_sys_exit(code, AOT_EXIT_REGION_OOM as u32);

    // rbx = r12 << sil (needed bytes)
    emit_mov_gpr_gpr(code, REG_RBX, REG_R12);
    emit_mov_gpr_gpr(code, REG_RCX, REG_RSI);
    code.extend_from_slice(&[0x48, 0xD3, 0xE3]); // shl rbx, cl

    // rsi = [r13 + 16] (cap); if rbx <= rsi -> reuse
    code.extend_from_slice(&[0x49, 0x8B, 0x75, 0x10]);
    code.extend_from_slice(&[0x48, 0x39, 0xF3, 0x0F, 0x86, 0, 0, 0, 0]);
    let reuse_patch = code.len() - 4;

    // if rsi != 0 -> munmap([r13 + 0], rsi)
    code.extend_from_slice(&[0x48, 0x85, 0xF6, 0x0F, 0x84, 0, 0, 0, 0]);
    let skip_unmap_patch = code.len() - 4;
    code.extend_from_slice(&[0x49, 0x8B, 0x7D, 0x00]); // mov rdi, [r13 + 0]
    emit_sc_sys_munmap(code);
    code.extend_from_slice(&[
        0x31, 0xC0, 0x49, 0x89, 0x45, 0x00, 0x49, 0x89, 0x45, 0x08, 0x49, 0x89, 0x45, 0x10,
    ]);

    let skip_unmap_pos = code.len();
    patch_rel32(code, skip_unmap_patch, skip_unmap_pos)?;

    code.extend_from_slice(&[0x48, 0x81, 0xC3, 0xFF, 0x0F, 0x00, 0x00]);
    code.extend_from_slice(&[0x48, 0x81, 0xE3, 0x00, 0xF0, 0xFF, 0xFF]);
    code.extend_from_slice(&[0x48, 0x89, 0xDE]); // mov rsi, rbx
    emit_sc_sys_mmap_anon(code);
    // [r13 + 0] = rax; [r13 + 8] = r12; [r13 + 16] = rbx
    code.extend_from_slice(&[
        0x49, 0x89, 0x45, 0x00, 0x4D, 0x89, 0x65, 0x08, 0x49, 0x89, 0x5D, 0x10,
    ]);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    let done_patch = code.len() - 4;

    let reuse_pos = code.len();
    patch_rel32(code, reuse_patch, reuse_pos)?;
    code.extend_from_slice(&[0x49, 0x8B, 0x7D, 0x00]); // mov rdi, [r13 + 0]
    code.extend_from_slice(&[0x48, 0x89, 0xD9, 0x31, 0xC0, 0xFC, 0xF3, 0xAA]); // mov rcx, rbx; xor eax, eax; cld; rep stosb
    code.extend_from_slice(&[0x4D, 0x89, 0x65, 0x08]); // mov [r13 + 8], r12

    let done_pos = code.len();
    patch_rel32(code, done_patch, done_pos)?;
    emit_sc_restore_callee_from_r15(code);
    code.push(0xC3); // ret
    Ok(())
}

/// Shared out-of-line stub for `RegionGrow`.
/// Calling convention: `rax = add_len`, `rdi = slot_off`, `rsi = elem_shift (0|3)`, `rdx = max_len`; returns `rax = new_len`.
fn emit_sc_region_grow_stub(code: &mut Vec<u8>, shared_lib: bool) -> Result<(), AotError> {
    emit_sc_save_callee_to_r15(code);
    if shared_lib {
        emit_sc_check_not_pinned_rdi(code);
    }
    emit_mov_gpr_gpr(code, REG_R12, REG_RAX); // r12 = add_len
    emit_mov_gpr_gpr(code, REG_R9, REG_R15);
    emit_alu64_rr(code, 0x03, REG_R9, REG_RDI); // r9 = &desc
    emit_mov_gpr_gpr(code, REG_R10, REG_RSI); // r10 = elem_shift (0|3)
    emit_mov_gpr_gpr(code, REG_R8, REG_RDX); // r8 = max_len

    // Check r12 <= r8
    emit_alu64_rr(code, 0x3B, REG_R12, REG_R8);
    code.extend_from_slice(&[0x76, 0x0C]);
    emit_sys_exit(code, AOT_EXIT_REGION_OOM as u32);

    // r13 = [r9 + 8] (old_len); r14 = r13 + r12 (new_len); check r14 <= r8
    code.extend_from_slice(&[0x4D, 0x8B, 0x69, 0x08]); // mov r13, [r9 + 8]
    code.extend_from_slice(&[0x4D, 0x89, 0xEE, 0x4D, 0x01, 0xE6]); // mov r14, r13; add r14, r12
    emit_alu64_rr(code, 0x3B, REG_R14, REG_R8);
    code.extend_from_slice(&[0x76, 0x0C]);
    emit_sys_exit(code, AOT_EXIT_REGION_OOM as u32);

    // if r12 == 0 -> done
    code.extend_from_slice(&[0x4D, 0x85, 0xE4, 0x0F, 0x84, 0, 0, 0, 0]);
    let done_patch = code.len() - 4;

    // rbx = r14 << r10 (needed bytes)
    emit_mov_gpr_gpr(code, REG_RBX, REG_R14);
    emit_mov_gpr_gpr(code, REG_RCX, REG_R10);
    code.extend_from_slice(&[0x48, 0xD3, 0xE3]); // shl rbx, cl

    // rsi = [r9 + 16] (cap); if rbx <= rsi -> zero_tail
    code.extend_from_slice(&[0x49, 0x8B, 0x71, 0x10]); // mov rsi, [r9 + 16]
    code.extend_from_slice(&[0x48, 0x39, 0xF3, 0x0F, 0x86, 0, 0, 0, 0]);
    let zero_tail_patch_1 = code.len() - 4;

    // rdx = align_up_4096(rbx)
    code.extend_from_slice(&[
        0x48, 0x89, 0xDA, 0x48, 0x81, 0xC2, 0xFF, 0x0F, 0x00, 0x00, 0x48, 0x81, 0xE2, 0x00, 0xF0,
        0xFF, 0xFF,
    ]);
    // Save r9, r10, r8 across syscalls (SYS_mmap/mremap clobber r8/r9/r10/rcx/r11!)
    emit_store_r15_reg(code, REG_R9, SC_SYS_ARG0_OFF);
    emit_store_r15_reg(code, REG_R10, SC_SYS_ARG1_OFF);
    emit_store_r15_reg(code, REG_R8, SC_SYS_ARG2_OFF);

    // if rsi != 0 -> mremap
    code.extend_from_slice(&[0x48, 0x85, 0xF6, 0x0F, 0x85, 0, 0, 0, 0]);
    let mremap_patch = code.len() - 4;

    code.extend_from_slice(&[0x48, 0x89, 0xD3, 0x48, 0x89, 0xD6]); // mov rbx, rdx; mov rsi, rdx
    emit_sc_sys_mmap_anon(code);
    emit_load_reg_r15(code, REG_R9, SC_SYS_ARG0_OFF);
    code.extend_from_slice(&[0x49, 0x89, 0x01, 0x49, 0x89, 0x59, 0x10]); // mov [r9], rax; mov [r9+16], rbx
    emit_load_reg_r15(code, REG_R10, SC_SYS_ARG1_OFF);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    let zero_tail_patch_2 = code.len() - 4;

    let mremap_pos = code.len();
    patch_rel32(code, mremap_patch, mremap_pos)?;
    // rdx = max(rdx, rsi * 2), clamped to align_up_4096(max_len << elem_shift)
    code.extend_from_slice(&[0x48, 0x89, 0xF0, 0x48, 0xD1, 0xE0]); // mov rax, rsi; shl rax, 1
    code.extend_from_slice(&[0x48, 0x39, 0xD0, 0x48, 0x0F, 0x47, 0xD0]); // cmp rax, rdx; cmova rdx, rax
                                                                         // rax = align_up_4096(r8 << r10)
    emit_mov_gpr_gpr(code, REG_RAX, REG_R8);
    emit_mov_gpr_gpr(code, REG_RCX, REG_R10);
    code.extend_from_slice(&[0x48, 0xD3, 0xE0]); // shl rax, cl
    code.extend_from_slice(&[
        0x48, 0x05, 0xFF, 0x0F, 0x00, 0x00, 0x48, 0x25, 0x00, 0xF0, 0xFF, 0xFF,
    ]); // add rax, 4095; and rax, -4096
    code.extend_from_slice(&[0x48, 0x39, 0xC2, 0x48, 0x0F, 0x47, 0xD0]); // cmp rdx, rax; cmova rdx, rax
    code.extend_from_slice(&[0x48, 0x89, 0xD3]); // mov rbx, rdx
    code.extend_from_slice(&[0x49, 0x8B, 0x39]); // mov rdi, [r9]
    emit_sc_sys_mremap(code);
    emit_load_reg_r15(code, REG_R9, SC_SYS_ARG0_OFF);
    code.extend_from_slice(&[0x49, 0x89, 0x01, 0x49, 0x89, 0x59, 0x10]); // mov [r9], rax; mov [r9+16], rbx
    emit_load_reg_r15(code, REG_R10, SC_SYS_ARG1_OFF);

    let zero_tail_pos = code.len();
    patch_rel32(code, zero_tail_patch_1, zero_tail_pos)?;
    patch_rel32(code, zero_tail_patch_2, zero_tail_pos)?;

    // rdi = [r9] + (r13 << r10); rcx = r12 << r10; rep stosb; [r9 + 8] = r14
    code.extend_from_slice(&[0x49, 0x8B, 0x39]); // mov rdi, [r9]
    emit_mov_gpr_gpr(code, REG_RCX, REG_R10);
    code.extend_from_slice(&[0x4C, 0x89, 0xE8, 0x48, 0xD3, 0xE0, 0x48, 0x01, 0xC7]); // mov rax, r13; shl rax, cl; add rdi, rax
    code.extend_from_slice(&[0x4C, 0x89, 0xE0, 0x48, 0xD3, 0xE0, 0x48, 0x89, 0xC1]); // mov rax, r12; shl rax, cl; mov rcx, rax
    code.extend_from_slice(&[0x31, 0xC0, 0xFC, 0xF3, 0xAA]); // xor eax, eax; cld; rep stosb
    code.extend_from_slice(&[0x4D, 0x89, 0x71, 0x08]); // mov [r9 + 8], r14

    let done_pos = code.len();
    patch_rel32(code, done_patch, done_pos)?;
    code.extend_from_slice(&[0x4C, 0x89, 0xF0]); // mov rax, r14
    emit_sc_restore_callee_from_r15(code);
    code.push(0xC3); // ret
    Ok(())
}

/// Shared out-of-line stub for `RegionFree` and `RegionDrop`.
/// Calling convention: `rdi = slot_off`.
fn emit_sc_region_free_stub(code: &mut Vec<u8>, shared_lib: bool) -> Result<(), AotError> {
    emit_sc_save_callee_to_r15(code);
    if shared_lib {
        emit_sc_check_not_pinned_rdi(code);
    }
    emit_mov_gpr_gpr(code, REG_RBX, REG_R15);
    emit_alu64_rr(code, 0x03, REG_RBX, REG_RDI); // rbx = &desc
    code.extend_from_slice(&[0x48, 0x8B, 0x73, 0x10]); // mov rsi, [rbx + 16]
    code.extend_from_slice(&[0x48, 0x85, 0xF6, 0x0F, 0x84, 0, 0, 0, 0]); // test rsi, rsi; jz skip
    let skip_patch = code.len() - 4;
    code.extend_from_slice(&[0x48, 0x8B, 0x3B]); // mov rdi, [rbx]
    emit_sc_sys_munmap(code);
    let skip_pos = code.len();
    patch_rel32(code, skip_patch, skip_pos)?;
    code.extend_from_slice(&[
        0x31, 0xC0, 0x48, 0x89, 0x03, 0x48, 0x89, 0x43, 0x08, 0x48, 0x89, 0x43, 0x10,
    ]);
    emit_sc_restore_callee_from_r15(code);
    code.push(0xC3); // ret
    Ok(())
}

fn emit_sc_region_grow(
    code: &mut Vec<u8>,
    slot: usize,
    decl: AotRegionDecl,
    add_home: ScHome,
    dst_home: ScHome,
    spill_base_slot: u32,
) -> Result<(), AotError> {
    let off_base = sc_region_off(slot, 0);
    let off_len = sc_region_off(slot, 8);
    let off_cap = sc_region_off(slot, 16);
    let elem_bytes = decl.elem.region_elem_bytes();
    let max_cap = align_up_4096(decl.max_len.saturating_mul(elem_bytes as u64));

    emit_load_home_into_gpr(code, REG_RAX, add_home, spill_base_slot);
    emit_sc_save_callee_to_r15(code);
    emit_mov_gpr_gpr(code, REG_R12, REG_RAX);

    emit_movabs_reg(code, 0, decl.max_len);
    code.extend_from_slice(&[0x49, 0x39, 0xC4, 0x76, 0x0C]);
    emit_sys_exit(code, AOT_EXIT_REGION_OOM as u32);

    emit_load_reg_r15(code, 13, off_len);
    code.extend_from_slice(&[0x4D, 0x89, 0xEE]); // mov r14, r13
    code.extend_from_slice(&[0x4D, 0x01, 0xE6]); // add r14, r12
    code.extend_from_slice(&[0x49, 0x39, 0xC6, 0x76, 0x0C]);
    emit_sys_exit(code, AOT_EXIT_REGION_OOM as u32);

    code.extend_from_slice(&[0x4D, 0x85, 0xE4]);
    code.extend_from_slice(&[0x0F, 0x84, 0x00, 0x00, 0x00, 0x00]);
    let done_patch = code.len() - 4;

    code.extend_from_slice(&[0x4C, 0x89, 0xF3]);
    if elem_bytes == 8 {
        code.extend_from_slice(&[0x48, 0xC1, 0xE3, 0x03]);
    }

    emit_load_reg_r15(code, 6, off_cap);
    code.extend_from_slice(&[0x48, 0x39, 0xF3]);
    code.extend_from_slice(&[0x0F, 0x86, 0x00, 0x00, 0x00, 0x00]);
    let zero_tail_patch_1 = code.len() - 4;

    code.extend_from_slice(&[0x48, 0x89, 0xDA]);
    code.extend_from_slice(&[0x48, 0x81, 0xC2, 0xFF, 0x0F, 0x00, 0x00]);
    code.extend_from_slice(&[0x48, 0x81, 0xE2, 0x00, 0xF0, 0xFF, 0xFF]);

    code.extend_from_slice(&[0x48, 0x85, 0xF6]);
    code.extend_from_slice(&[0x0F, 0x85, 0x00, 0x00, 0x00, 0x00]);
    let mremap_patch = code.len() - 4;

    code.extend_from_slice(&[0x48, 0x89, 0xD3]);
    code.extend_from_slice(&[0x48, 0x89, 0xD6]);
    emit_sc_sys_mmap_anon(code);
    emit_store_r15_reg(code, 0, off_base);
    emit_store_r15_reg(code, 3, off_cap);
    code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]);
    let zero_tail_patch_2 = code.len() - 4;

    let mremap_pos = code.len();
    patch_rel32(code, mremap_patch, mremap_pos)?;
    code.extend_from_slice(&[0x48, 0x89, 0xF0, 0x48, 0xD1, 0xE0]);
    code.extend_from_slice(&[0x48, 0x39, 0xD0, 0x48, 0x0F, 0x47, 0xD0]);
    emit_movabs_reg(code, 0, max_cap);
    code.extend_from_slice(&[0x48, 0x39, 0xC2, 0x48, 0x0F, 0x47, 0xD0]);
    code.extend_from_slice(&[0x48, 0x89, 0xD3]);
    emit_load_reg_r15(code, 7, off_base);
    emit_sc_sys_mremap(code);
    emit_store_r15_reg(code, 0, off_base);
    emit_store_r15_reg(code, 3, off_cap);

    let zero_tail_pos = code.len();
    patch_rel32(code, zero_tail_patch_1, zero_tail_pos)?;
    patch_rel32(code, zero_tail_patch_2, zero_tail_pos)?;

    emit_load_reg_r15(code, 7, off_base);
    code.extend_from_slice(&[0x4C, 0x89, 0xE8]);
    if elem_bytes == 8 {
        code.extend_from_slice(&[0x48, 0xC1, 0xE0, 0x03]);
    }
    code.extend_from_slice(&[0x48, 0x01, 0xC7]);
    code.extend_from_slice(&[0x4C, 0x89, 0xE1]);
    if elem_bytes == 8 {
        code.extend_from_slice(&[0x48, 0xC1, 0xE1, 0x03]);
    }
    code.extend_from_slice(&[0x31, 0xC0, 0xFC, 0xF3, 0xAA]);
    emit_store_r15_reg(code, 14, off_len);

    let done_pos = code.len();
    patch_rel32(code, done_patch, done_pos)?;
    code.extend_from_slice(&[0x4C, 0x89, 0xF0]); // mov rax, r14
    emit_sc_restore_callee_from_r15(code);
    emit_store_gpr_into_home(code, dst_home, REG_RAX, spill_base_slot);
    Ok(())
}

fn emit_sc_region_free(code: &mut Vec<u8>, slot: usize) -> Result<(), AotError> {
    let off_base = sc_region_off(slot, 0);
    let off_len = sc_region_off(slot, 8);
    let off_cap = sc_region_off(slot, 16);

    emit_sc_save_callee_to_r15(code);
    emit_load_reg_r15(code, 6, off_cap);
    code.extend_from_slice(&[0x48, 0x85, 0xF6]);
    code.extend_from_slice(&[0x0F, 0x84, 0x00, 0x00, 0x00, 0x00]);
    let skip_patch = code.len() - 4;

    emit_load_reg_r15(code, 7, off_base);
    emit_sc_sys_munmap(code);

    let skip_pos = code.len();
    patch_rel32(code, skip_patch, skip_pos)?;
    code.extend_from_slice(&[0x31, 0xC0]);
    emit_store_r15_reg(code, 0, off_base);
    emit_store_r15_reg(code, 0, off_len);
    emit_store_r15_reg(code, 0, off_cap);
    emit_sc_restore_callee_from_r15(code);
    Ok(())
}

/// Emits $O(1)$ 24-byte descriptor transfer (`base`, `len`, `cap`) from `src_slot` to `dst_slot`
/// using scratch `rax`/`r11` and zeroes `src_slot`'s descriptor (no syscall barrier).
/// In shared-library mode, fails closed with trap `74` if either `src_slot` or `dst_slot` is a
/// pinned caller-owned buffer.
fn emit_sc_region_move(code: &mut Vec<u8>, src_slot: usize, dst_slot: usize) {
    if EMIT_SHARED_LIB_TRAP.with(Cell::get) {
        let check_mask = (1u64 << src_slot) | (1u64 << dst_slot);
        emit_movabs_reg(code, REG_RAX, check_mask);
        emit_load_reg_r15(code, REG_R11, SC_CALLER_PINNED_MASK_OFF);
        code.extend_from_slice(&[0x49, 0x85, 0xC3]); // test r11, rax
        code.extend_from_slice(&[0x74, 0x0C]); // jz +12
        emit_sys_exit(code, AOT_EXIT_REGION_OOM as u32);
    }

    let src_base = sc_region_off(src_slot, 0);
    let src_len = sc_region_off(src_slot, 8);
    let src_cap = sc_region_off(src_slot, 16);
    let dst_base = sc_region_off(dst_slot, 0);
    let dst_len = sc_region_off(dst_slot, 8);
    let dst_cap = sc_region_off(dst_slot, 16);

    emit_load_reg_r15(code, REG_RAX, src_base);
    emit_load_reg_r15(code, REG_R11, src_len);
    emit_store_r15_reg(code, REG_RAX, dst_base);
    emit_store_r15_reg(code, REG_R11, dst_len);
    emit_load_reg_r15(code, REG_RAX, src_cap);
    emit_store_r15_reg(code, REG_RAX, dst_cap);

    code.extend_from_slice(&[0x31, 0xC0]); // xor eax, eax
    emit_store_r15_reg(code, REG_RAX, src_base);
    emit_store_r15_reg(code, REG_RAX, src_len);
    emit_store_r15_reg(code, REG_RAX, src_cap);
}

fn emit_sc_output_region_epilogue(code: &mut Vec<u8>, out_slot: usize) -> Result<(), AotError> {
    let off_base = sc_region_off(out_slot, 0);
    let off_len = sc_region_off(out_slot, 8);

    if is_win64_target() {
        emit_load_reg_r15(code, REG_RSI, off_base);
        emit_load_reg_r15(code, REG_RDX, off_len);
        win64_call_helper(
            code,
            crate::aot_windows_rt::WinHelperStubKind::StdoutWriteAll,
        );
        code.extend_from_slice(&[0x48, 0x85, 0xC0, 0x79, 0x0C]); // test rax, rax; jns +12
        emit_sys_exit(code, AOT_EXIT_REGION_OOM as u32);
        emit_sys_exit(code, 0);
        return Ok(());
    }

    emit_load_reg_r15(code, 12, off_base);
    emit_load_reg_r15(code, 13, off_len);
    code.extend_from_slice(&[0x45, 0x31, 0xF6]);

    let write_loop_pos = code.len();
    code.extend_from_slice(&[0x4D, 0x39, 0xEE]);
    code.extend_from_slice(&[0x0F, 0x83, 0x00, 0x00, 0x00, 0x00]);
    let done_patch = code.len() - 4;

    code.extend_from_slice(&[0xBF, 0x01, 0x00, 0x00, 0x00]);
    code.extend_from_slice(&[0x4C, 0x89, 0xE6]);
    code.extend_from_slice(&[0x4C, 0x01, 0xF6]);
    code.extend_from_slice(&[0x4C, 0x89, 0xEA]);
    code.extend_from_slice(&[0x4C, 0x29, 0xF2]);
    code.extend_from_slice(&[0xB8, 0x01, 0x00, 0x00, 0x00]);
    code.extend_from_slice(&[0x0F, 0x05]);
    code.extend_from_slice(&[0x48, 0x83, 0xF8, 0xFC]);
    code.extend_from_slice(&[0x0F, 0x84, 0x00, 0x00, 0x00, 0x00]);
    let eintr_patch = code.len() - 4;
    patch_rel32(code, eintr_patch, write_loop_pos)?;
    code.extend_from_slice(&[0x48, 0x85, 0xC0, 0x7F, 0x0C]);
    emit_sys_exit(code, AOT_EXIT_REGION_OOM as u32);
    code.extend_from_slice(&[0x49, 0x01, 0xC6]);
    code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]);
    let back_patch = code.len() - 4;
    patch_rel32(code, back_patch, write_loop_pos)?;

    let done_pos = code.len();
    patch_rel32(code, done_patch, done_pos)?;
    emit_sys_exit(code, 0);
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "self-contained checked integer division/remainder emitter"
)]
fn emit_sc_int_div_rem(
    code: &mut Vec<u8>,
    is_u8: bool,
    is_rem: bool,
    home_a: ScHome,
    home_b: ScHome,
    dst_home: ScHome,
    rdx_live: bool,
    spill_base_slot: u32,
) -> Result<(), AotError> {
    emit_load_home_into_gpr(code, REG_R11, home_b, spill_base_slot);
    // test r11, r11; jnz +12; exit(72)
    code.extend_from_slice(&[0x4D, 0x85, 0xDB, 0x75, 0x0C]);
    emit_sys_exit(code, AOT_EXIT_INT_DIV_ERR as u32);

    emit_load_home_into_gpr(code, REG_RAX, home_a, spill_base_slot);
    let save_rdx = rdx_live && dst_home.gpr_reg() != Some(REG_RDX);
    if save_rdx {
        emit_push_gpr(code, REG_RDX);
    }

    if is_u8 {
        // xor edx, edx; div r11
        code.extend_from_slice(&[0x31, 0xD2, 0x49, 0xF7, 0xF3]);
    } else {
        // Guard against i64::MIN / -1 and i64::MIN % -1 -> exit(72).
        emit_movabs_reg(code, REG_RDX, 0x8000_0000_0000_0000);
        code.extend_from_slice(&[0x48, 0x39, 0xD0]); // cmp rax, rdx
        code.extend_from_slice(&[0x0F, 0x85, 0x00, 0x00, 0x00, 0x00]);
        let ok_patch_1 = code.len() - 4;
        code.extend_from_slice(&[0x49, 0x83, 0xFB, 0xFF]); // cmp r11, -1
        code.extend_from_slice(&[0x0F, 0x85, 0x00, 0x00, 0x00, 0x00]);
        let ok_patch_2 = code.len() - 4;
        emit_sys_exit(code, AOT_EXIT_INT_DIV_ERR as u32);

        let ok_pos = code.len();
        patch_rel32(code, ok_patch_1, ok_pos)?;
        patch_rel32(code, ok_patch_2, ok_pos)?;
        // cqo; idiv r11
        code.extend_from_slice(&[0x48, 0x99, 0x49, 0xF7, 0xFB]);
    }

    if is_rem {
        emit_mov_gpr_gpr(code, REG_RAX, REG_RDX);
    }
    if save_rdx {
        emit_pop_gpr(code, REG_RDX);
    }
    emit_store_gpr_into_home(code, dst_home, REG_RAX, spill_base_slot);
    Ok(())
}

fn emit_sc_cast(
    code: &mut Vec<u8>,
    src_elem: ElemType,
    dst_elem: ElemType,
    home_a: ScHome,
    dst_home: ScHome,
    spill_base_slot: u32,
) -> Result<(), AotError> {
    match (src_elem, dst_elem) {
        (ElemType::I64, ElemType::U8) | (ElemType::U8, ElemType::I64) => {
            let dst_r = dst_home.gpr_reg().unwrap_or(REG_RAX);
            if let Some(src_r) = home_a.gpr_reg() {
                emit_movzx_gpr32_gpr8(code, dst_r, src_r);
            } else {
                emit_load_home_into_gpr(code, dst_r, home_a, spill_base_slot);
                emit_movzx_gpr32_gpr8(code, dst_r, dst_r);
            }
            emit_store_gpr_into_home(code, dst_home, dst_r, spill_base_slot);
        }
        (ElemType::BoolMask, ElemType::I64) => {
            let dst_r = dst_home.gpr_reg().unwrap_or(REG_RAX);
            emit_load_home_into_gpr(code, dst_r, home_a, spill_base_slot);
            emit_alu32_ri(code, 4, dst_r, 1);
            emit_store_gpr_into_home(code, dst_home, dst_r, spill_base_slot);
        }
        (ElemType::I64, ElemType::F64) => {
            let dst_x = dst_home.xmm_reg().unwrap_or(0);
            if let Some(src_r) = home_a.gpr_reg() {
                // cvtsi2sd dst_x, src_r
                code.extend_from_slice(&[
                    0xF2,
                    sc_rex(true, dst_x, 0, src_r),
                    0x0F,
                    0x2A,
                    0xC0 | ((dst_x & 7) << 3) | (src_r & 7),
                ]);
            } else if let ScHome::Spill(s) = home_a {
                let disp = sc_spill_disp(spill_base_slot, s);
                code.extend_from_slice(&[0xF2, sc_rex(true, dst_x, 0, REG_RBP), 0x0F, 0x2A]);
                emit_rbp_disp_modrm(code, dst_x, disp);
            } else {
                emit_load_home_into_gpr(code, REG_RAX, home_a, spill_base_slot);
                code.extend_from_slice(&[
                    0xF2,
                    sc_rex(true, dst_x, 0, REG_RAX),
                    0x0F,
                    0x2A,
                    0xC0 | ((dst_x & 7) << 3),
                ]);
            }
            emit_store_xmm_into_home(code, dst_home, dst_x, spill_base_slot);
        }
        (ElemType::U8, ElemType::F64) => {
            let dst_x = dst_home.xmm_reg().unwrap_or(0);
            if let Some(src_r) = home_a.gpr_reg() {
                emit_movzx_gpr32_gpr8(code, REG_RAX, src_r);
            } else {
                emit_load_home_into_gpr(code, REG_RAX, home_a, spill_base_slot);
                emit_movzx_gpr32_gpr8(code, REG_RAX, REG_RAX);
            }
            code.extend_from_slice(&[
                0xF2,
                sc_rex(true, dst_x, 0, REG_RAX),
                0x0F,
                0x2A,
                0xC0 | ((dst_x & 7) << 3),
            ]);
            emit_store_xmm_into_home(code, dst_home, dst_x, spill_base_slot);
        }
        (ElemType::F64, ElemType::I64) => {
            emit_load_home_into_xmm(code, 0, home_a, spill_base_slot);
            emit_movabs_reg(code, 0, (-9_223_372_036_854_775_808.0_f64).to_bits());
            code.extend_from_slice(&[0x66, 0x48, 0x0F, 0x6E, 0xC8]);
            code.extend_from_slice(&[0x66, 0x0F, 0x2E, 0xC1, 0x73, 0x0C]);
            emit_sys_exit(code, AOT_EXIT_CAST_ERR as u32);
            emit_movabs_reg(code, 0, (9_223_372_036_854_775_808.0_f64).to_bits());
            code.extend_from_slice(&[0x66, 0x48, 0x0F, 0x6E, 0xC8]);
            code.extend_from_slice(&[0x66, 0x0F, 0x2E, 0xC8, 0x77, 0x0C]);
            emit_sys_exit(code, AOT_EXIT_CAST_ERR as u32);
            let dst_r = dst_home.gpr_reg().unwrap_or(REG_RAX);
            code.extend_from_slice(&[
                0xF2,
                sc_rex(true, dst_r, 0, 0),
                0x0F,
                0x2C,
                0xC0 | ((dst_r & 7) << 3),
            ]);
            emit_store_gpr_into_home(code, dst_home, dst_r, spill_base_slot);
        }
        (ElemType::F64, ElemType::U8) => {
            emit_load_home_into_xmm(code, 0, home_a, spill_base_slot);
            code.extend_from_slice(&[0x66, 0x0F, 0x3A, 0x0B, 0xC0, 0x0B]);
            code.extend_from_slice(&[0x66, 0x0F, 0x57, 0xC9, 0x66, 0x0F, 0x2E, 0xC1, 0x73, 0x0C]);
            emit_sys_exit(code, AOT_EXIT_CAST_ERR as u32);
            emit_movabs_reg(code, 0, 255.0_f64.to_bits());
            code.extend_from_slice(&[0x66, 0x48, 0x0F, 0x6E, 0xC8]);
            code.extend_from_slice(&[0x66, 0x0F, 0x2E, 0xC8, 0x73, 0x0C]);
            emit_sys_exit(code, AOT_EXIT_CAST_ERR as u32);
            let dst_r = dst_home.gpr_reg().unwrap_or(REG_RAX);
            code.push(0xF2);
            if dst_r >= 8 {
                code.push(sc_rex(false, dst_r, 0, 0));
            }
            code.extend_from_slice(&[0x0F, 0x2C, 0xC0 | ((dst_r & 7) << 3)]);
            emit_store_gpr_into_home(code, dst_home, dst_r, spill_base_slot);
        }
        _ => {
            return Err(AotError::UnsupportedGraph(
                "unsupported Cast element-type pair in structured AOT",
            ));
        }
    }
    Ok(())
}

/// Emits integer comparison (`I64` signed, `U8` unsigned, or `CmpLtU` unsigned) and returns the
/// `jcc rel32` second opcode byte (`0x82..=0x8F`) for the TRUE condition.
fn emit_sc_int_cmp(
    code: &mut Vec<u8>,
    opcode: Opcode,
    elem: ElemType,
    home_a: ScHome,
    home_b: ScHome,
    spill_base_slot: u32,
) -> u8 {
    let mut op = opcode;
    let mut ha = home_a;
    let mut hb = home_b;

    // If `a` is a constant and `b` is a register, swap operands and flip Lt/Gt so we can use `cmp r, imm`.
    let a_is_const = matches!(ha, ScHome::ConstI64(_) | ScHome::ConstU8(_));
    let b_is_gpr = hb.gpr_reg().is_some();
    if a_is_const && b_is_gpr {
        std::mem::swap(&mut ha, &mut hb);
        op = match op {
            Opcode::CmpLt => Opcode::CmpGt,
            Opcode::CmpGt => Opcode::CmpLt,
            Opcode::CmpLtU => Opcode::CmpGt, // handled below via swapped_unsigned flag
            other => other,
        };
        if opcode == Opcode::CmpLtU {
            // Original `const <u reg` == `reg >u const` -> `ja` (`0x87`).
            if let Some(reg_a) = ha.gpr_reg() {
                match hb {
                    ScHome::ConstI64(v) => emit_alu64_ri(code, 7, reg_a, v),
                    ScHome::ConstU8(b) => emit_alu64_ri(code, 7, reg_a, i64::from(b)),
                    _ => {}
                }
                return 0x87;
            }
        }
    }

    let reg_a = if let Some(r) = ha.gpr_reg() {
        r
    } else {
        emit_load_home_into_gpr(code, REG_RAX, ha, spill_base_slot);
        REG_RAX
    };
    match hb {
        ScHome::Gpr(r) | ScHome::AliasGpr(r) => emit_alu64_rr(code, 0x3B, reg_a, r),
        ScHome::Spill(s) => emit_alu64_rm_rbp(code, 0x3B, reg_a, sc_spill_disp(spill_base_slot, s)),
        ScHome::ConstI64(v) => emit_alu64_ri(code, 7, reg_a, v),
        ScHome::ConstU8(b) => emit_alu64_ri(code, 7, reg_a, i64::from(b)),
        _ => {
            emit_load_home_into_gpr(code, REG_R11, hb, spill_base_slot);
            emit_alu64_rr(code, 0x3B, reg_a, REG_R11);
        }
    }

    if opcode == Opcode::CmpLtU {
        0x82 // jb
    } else if elem == ElemType::U8 {
        match op {
            Opcode::CmpGt => 0x87, // ja
            Opcode::CmpLt => 0x82, // jb
            _ => 0x84,             // je
        }
    } else {
        match op {
            Opcode::CmpGt => 0x8F, // jg
            Opcode::CmpLt => 0x8C, // jl
            _ => 0x84,             // je
        }
    }
}

#[inline]
fn emit_sc_int_binary(
    code: &mut Vec<u8>,
    opcode: Opcode,
    elem: ElemType,
    home_a: ScHome,
    home_b: ScHome,
    dst_home: ScHome,
    spill_base_slot: u32,
) {
    // Fast path: in-place I64 register-immediate ALU (`dst == a`, `b` is ConstI64).
    if elem != ElemType::U8 && opcode != Opcode::Mul {
        if let (
            ScHome::Gpr(ra) | ScHome::AliasGpr(ra),
            ScHome::ConstI64(v),
            ScHome::Gpr(rd) | ScHome::AliasGpr(rd),
        ) = (home_a, home_b, dst_home)
        {
            if ra == rd && !(opcode == Opcode::BitAnd && v == 0xFFFF_FFFF) {
                let ext = match opcode {
                    Opcode::Add => 0,
                    Opcode::Sub => 5,
                    Opcode::BitAnd | Opcode::MaskAnd => 4,
                    Opcode::BitOr | Opcode::MaskOr => 1,
                    _ => 6, // BitXor
                };
                emit_alu64_ri(code, ext, rd, v);
                return;
            }
        }
    }

    // Fast path: `BitAnd` with `0xFFFF_FFFF` lowers to a single 32-bit zero-extending move.
    if opcode == Opcode::BitAnd && elem == ElemType::I64 {
        let masked_src = match (home_a, home_b) {
            (other, ScHome::ConstI64(0xFFFF_FFFF)) | (ScHome::ConstI64(0xFFFF_FFFF), other) => {
                Some(other)
            }
            _ => None,
        };
        if let Some(src) = masked_src {
            let dst_r = dst_home.gpr_reg().unwrap_or(REG_RAX);
            match src {
                ScHome::Gpr(r) | ScHome::AliasGpr(r) => emit_mov_gpr32_gpr32(code, dst_r, r),
                ScHome::Spill(s) => {
                    emit_load_gpr32_rbp(code, dst_r, sc_spill_disp(spill_base_slot, s));
                }
                ScHome::ConstI64(v) => {
                    #[expect(clippy::cast_sign_loss, reason = "masking lower 32 bits")]
                    emit_mov_gpr_imm64(code, dst_r, (v as u64) & 0xFFFF_FFFF);
                }
                ScHome::ConstU8(b) => emit_mov_gpr_imm64(code, dst_r, u64::from(b)),
                _ => {
                    emit_load_home_into_gpr(code, dst_r, src, spill_base_slot);
                    emit_mov_gpr32_gpr32(code, dst_r, dst_r);
                }
            }
            emit_store_gpr_into_home(code, dst_home, dst_r, spill_base_slot);
            return;
        }
    }

    let is_u8 = elem == ElemType::U8;
    let commutative = matches!(
        opcode,
        Opcode::Add
            | Opcode::Mul
            | Opcode::BitAnd
            | Opcode::BitOr
            | Opcode::BitXor
            | Opcode::MaskAnd
            | Opcode::MaskOr
    );
    let dst_r = dst_home.gpr_reg().unwrap_or(REG_RAX);

    // 3-operand `lea` fast paths for `I64` `Add`/`Sub` when `dst_r` differs from source.
    if !is_u8 && dst_home.gpr_reg().is_some() {
        if opcode == Opcode::Add {
            match (home_a, home_b) {
                (ScHome::Gpr(ra) | ScHome::AliasGpr(ra), ScHome::ConstI64(v))
                | (ScHome::ConstI64(v), ScHome::Gpr(ra) | ScHome::AliasGpr(ra))
                    if ra != dst_r =>
                {
                    if let Ok(d32) = i32::try_from(v) {
                        emit_lea_reg_disp(code, dst_r, ra, d32);
                        return;
                    }
                }
                (
                    ScHome::Gpr(ra) | ScHome::AliasGpr(ra),
                    ScHome::Gpr(rb) | ScHome::AliasGpr(rb),
                ) if ra != dst_r && rb != dst_r => {
                    emit_lea_reg_plus_reg(code, dst_r, ra, rb);
                    return;
                }
                _ => {}
            }
        } else if opcode == Opcode::Sub {
            if let (ScHome::Gpr(ra) | ScHome::AliasGpr(ra), ScHome::ConstI64(v)) = (home_a, home_b)
            {
                if ra != dst_r {
                    if let Some(neg) = v.checked_neg().and_then(|n| i32::try_from(n).ok()) {
                        emit_lea_reg_disp(code, dst_r, ra, neg);
                        return;
                    }
                }
            }
        } else if opcode == Opcode::Mul {
            match (home_a, home_b) {
                (ScHome::Gpr(ra) | ScHome::AliasGpr(ra), ScHome::ConstI64(v))
                | (ScHome::ConstI64(v), ScHome::Gpr(ra) | ScHome::AliasGpr(ra)) => {
                    if let Ok(i32v) = i32::try_from(v) {
                        emit_imul64_rri(code, dst_r, ra, i32v);
                        return;
                    }
                }
                _ => {}
            }
        }
    }

    // Order operands so if `dst_r == b` on a commutative op we swap `(a, b)`;
    // on non-commutative `Sub`, if `dst_r == b`, compute in `REG_RAX` first.
    let (mut ha, mut hb) = (home_a, home_b);
    let mut work_r = dst_r;
    if commutative
        && ((hb.gpr_reg() == Some(dst_r) && ha.gpr_reg() != Some(dst_r))
            || (matches!(ha, ScHome::ConstI64(_) | ScHome::ConstU8(_))
                && !matches!(hb, ScHome::ConstI64(_) | ScHome::ConstU8(_))))
    {
        std::mem::swap(&mut ha, &mut hb);
    }
    if !commutative && hb.gpr_reg() == Some(work_r) && ha.gpr_reg() != Some(work_r) {
        work_r = REG_RAX;
    }

    emit_load_home_into_gpr(code, work_r, ha, spill_base_slot);

    if is_u8 {
        match opcode {
            Opcode::Add | Opcode::Sub => {
                let (op, ext) = if opcode == Opcode::Add {
                    (0x03, 0)
                } else {
                    (0x2B, 5)
                };
                match hb {
                    ScHome::Gpr(r) | ScHome::AliasGpr(r) => emit_alu32_rr(code, op, work_r, r),
                    ScHome::Spill(s) => {
                        emit_alu32_rm_rbp(code, op, work_r, sc_spill_disp(spill_base_slot, s));
                    }
                    ScHome::ConstU8(b) => emit_alu32_ri(code, ext, work_r, i32::from(b)),
                    ScHome::ConstI64(v) => {
                        emit_alu32_ri(code, ext, work_r, i32::try_from(v & 0xFF).unwrap_or(0));
                    }
                    _ => {
                        emit_load_home_into_gpr(code, REG_R11, hb, spill_base_slot);
                        emit_alu32_rr(code, op, work_r, REG_R11);
                    }
                }
                // and work_r32, 0xFF
                emit_alu32_ri(code, 4, work_r, 0xFF);
            }
            Opcode::Mul => {
                match hb {
                    ScHome::Gpr(r) | ScHome::AliasGpr(r) => {
                        if work_r >= 8 || r >= 8 {
                            code.push(sc_rex(false, work_r, 0, r));
                        }
                        code.extend_from_slice(&[0x0F, 0xAF, 0xC0 | ((work_r & 7) << 3) | (r & 7)]);
                    }
                    ScHome::Spill(s) => {
                        if work_r >= 8 {
                            code.push(sc_rex(false, work_r, 0, REG_RBP));
                        }
                        code.extend_from_slice(&[0x0F, 0xAF]);
                        emit_rbp_disp_modrm(code, work_r, sc_spill_disp(spill_base_slot, s));
                    }
                    ScHome::ConstU8(b) => {
                        if work_r >= 8 {
                            code.push(sc_rex(false, work_r, 0, work_r));
                        }
                        code.extend_from_slice(&[0x69, 0xC0 | ((work_r & 7) << 3) | (work_r & 7)]);
                        code.extend_from_slice(&i32::from(b).to_le_bytes());
                    }
                    _ => {
                        emit_load_home_into_gpr(code, REG_R11, hb, spill_base_slot);
                        code.extend_from_slice(&[
                            sc_rex(false, work_r, 0, REG_R11),
                            0x0F,
                            0xAF,
                            0xC0 | ((work_r & 7) << 3) | (REG_R11 & 7),
                        ]);
                    }
                }
                emit_alu32_ri(code, 4, work_r, 0xFF);
            }
            Opcode::BitAnd | Opcode::BitOr | Opcode::BitXor => {
                let (op, ext) = match opcode {
                    Opcode::BitAnd => (0x23, 4),
                    Opcode::BitOr => (0x0B, 1),
                    _ => (0x33, 6),
                };
                match hb {
                    ScHome::Gpr(r) | ScHome::AliasGpr(r) => emit_alu64_rr(code, op, work_r, r),
                    ScHome::Spill(s) => {
                        emit_alu64_rm_rbp(code, op, work_r, sc_spill_disp(spill_base_slot, s));
                    }
                    ScHome::ConstU8(b) => emit_alu64_ri(code, ext, work_r, i64::from(b)),
                    _ => {
                        emit_load_home_into_gpr(code, REG_R11, hb, spill_base_slot);
                        emit_alu64_rr(code, op, work_r, REG_R11);
                    }
                }
            }
            _ => {}
        }
    } else if opcode == Opcode::Mul {
        match hb {
            ScHome::Gpr(r) | ScHome::AliasGpr(r) => emit_imul64_rr(code, work_r, r),
            ScHome::Spill(s) => {
                emit_imul64_rm_rbp(code, work_r, sc_spill_disp(spill_base_slot, s));
            }
            ScHome::ConstI64(v) => {
                if let Ok(i32v) = i32::try_from(v) {
                    emit_imul64_rri(code, work_r, work_r, i32v);
                } else {
                    emit_load_home_into_gpr(code, REG_R11, hb, spill_base_slot);
                    emit_imul64_rr(code, work_r, REG_R11);
                }
            }
            _ => {
                emit_load_home_into_gpr(code, REG_R11, hb, spill_base_slot);
                emit_imul64_rr(code, work_r, REG_R11);
            }
        }
    } else {
        let (op, ext) = match opcode {
            Opcode::Add => (0x03, 0),
            Opcode::Sub => (0x2B, 5),
            Opcode::BitAnd | Opcode::MaskAnd => (0x23, 4),
            Opcode::BitOr | Opcode::MaskOr => (0x0B, 1),
            _ => (0x33, 6), // BitXor
        };
        match hb {
            ScHome::Gpr(r) | ScHome::AliasGpr(r) => emit_alu64_rr(code, op, work_r, r),
            ScHome::Spill(s) => {
                emit_alu64_rm_rbp(code, op, work_r, sc_spill_disp(spill_base_slot, s));
            }
            ScHome::ConstI64(v) => emit_alu64_ri(code, ext, work_r, v),
            ScHome::ConstU8(b) => emit_alu64_ri(code, ext, work_r, i64::from(b)),
            _ => {
                emit_load_home_into_gpr(code, REG_R11, hb, spill_base_slot);
                emit_alu64_rr(code, op, work_r, REG_R11);
            }
        }
    }

    emit_store_gpr_into_home(code, dst_home, work_r, spill_base_slot);
}

#[expect(
    clippy::too_many_arguments,
    reason = "self-contained shift emitter handling immediate and dynamic shift counts"
)]
fn emit_sc_shift(
    code: &mut Vec<u8>,
    opcode: Opcode,
    elem: ElemType,
    home_a: ScHome,
    home_b: ScHome,
    dst_home: ScHome,
    rcx_live: bool,
    spill_base_slot: u32,
) {
    let is_u8 = elem == ElemType::U8;
    // Constant shift amount fast path (zero `rcx` traffic).
    let const_cnt = match home_b {
        ScHome::ConstI64(v) => Some(u8::try_from(v & 63).unwrap_or(0)),
        ScHome::ConstU8(b) => Some(b),
        _ => None,
    };
    if let Some(cnt) = const_cnt {
        let dst_r = dst_home.gpr_reg().unwrap_or(REG_RAX);
        emit_load_home_into_gpr(code, dst_r, home_a, spill_base_slot);
        if is_u8 {
            let c = cnt & 7;
            if opcode == Opcode::Shl {
                emit_shift32_ri(code, 4, dst_r, c);
                emit_alu32_ri(code, 4, dst_r, 0xFF);
            } else {
                emit_shift32_ri(code, 5, dst_r, c);
            }
        } else {
            let ext = match opcode {
                Opcode::Shl => 4,
                Opcode::ShrU => 5,
                _ => 7,
            };
            emit_shift64_ri(code, ext, dst_r, cnt);
        }
        emit_store_gpr_into_home(code, dst_home, dst_r, spill_base_slot);
        return;
    }

    // Dynamic shift amount requires `cl` (`REG_RCX`).
    emit_load_home_into_gpr(code, REG_RAX, home_a, spill_base_slot);
    let save_rcx = rcx_live && dst_home.gpr_reg() != Some(REG_RCX);
    if save_rcx {
        emit_push_gpr(code, REG_RCX);
    }
    emit_load_home_into_gpr(code, REG_RCX, home_b, spill_base_slot);
    if is_u8 {
        code.extend_from_slice(&[0x83, 0xE1, 0x07]); // and ecx, 7
        if opcode == Opcode::Shl {
            code.extend_from_slice(&[0xD3, 0xE0, 0x25, 0xFF, 0x00, 0x00, 0x00]);
        } else {
            code.extend_from_slice(&[0xD3, 0xE8]);
        }
    } else {
        let shift_modrm = match opcode {
            Opcode::Shl => 0xE0,
            Opcode::ShrU => 0xE8,
            _ => 0xF8,
        };
        code.extend_from_slice(&[0x48, 0xD3, shift_modrm]);
    }
    if save_rcx {
        emit_pop_gpr(code, REG_RCX);
    }
    emit_store_gpr_into_home(code, dst_home, REG_RAX, spill_base_slot);
}

pub(crate) struct ScUnitMeta {
    pub(crate) local_elem: [ElemType; 64],
    pub(crate) local_used: [bool; 64],
    pub(crate) local_score: [u64; 64],
    pub(crate) has_x87: bool,
}

#[inline]
fn sc_record_use(scratch: &mut ScUnitScratch, v: usize, at_idx: usize) -> Option<ElemType> {
    let at_u32 = u32::try_from(at_idx).unwrap_or(u32::MAX);
    if let Some(info) = scratch.nodes.get_mut(v) {
        info.inc_use();
        if at_u32 > info.last_use {
            info.last_use = at_u32;
        }
        if !scratch.loop_stack.is_empty() {
            let d = usize::from(info.home_data);
            if let Some(&hdr) = scratch.loop_stack.get(d) {
                info.outer_loop_header = hdr;
            }
        }
        Some(info.elem())
    } else {
        None
    }
}

#[cold]
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "cold outlined analysis for OS/channel/task opcodes"
)]
#[expect(
    clippy::too_many_lines,
    reason = "exhaustive OS/channel/task opcode analysis"
)]
fn sc_analyze_sys_chan_task_op(
    frame: &crate::bytecode::NodeFrame,
    idx: usize,
    idx_u32: u32,
    a_idx: usize,
    b_idx: usize,
    tables: &AotDispatchTables,
    pending_call_args: &mut Option<(u32, u32)>,
    scratch: &mut ScUnitScratch,
) {
    match frame.opcode {
        Opcode::SysArgc => {
            if let Some(info) = scratch.nodes.get_mut(idx) {
                info.set_elem(ElemType::I64);
            }
            scratch.barrier_positions.push(idx_u32);
        }
        Opcode::SysArgv | Opcode::SysRead | Opcode::SysWrite => {
            let (a_node, _slot) = frame.decode_in_a_u16_pair();
            let (c_node, d_node) = frame.decode_u16_pair();
            sc_record_use(scratch, a_node as usize, idx);
            sc_record_use(scratch, c_node as usize, idx);
            sc_record_use(scratch, d_node as usize, idx);
            if let Some(info) = scratch.nodes.get_mut(idx) {
                info.set_elem(ElemType::I64);
            }
            scratch.barrier_positions.push(idx_u32);
        }
        Opcode::SysOpenAt => {
            sc_record_use(scratch, a_idx, idx);
            if let Some((raw_a, raw_b)) = pending_call_args.take() {
                sc_record_use(scratch, (raw_a & 0xFFFF) as usize, idx);
                sc_record_use(scratch, (raw_a >> 16) as usize, idx);
                sc_record_use(scratch, (raw_b & 0xFFFF) as usize, idx);
                sc_record_use(scratch, (raw_b >> 16) as usize, idx);
            }
            if let Some(info) = scratch.nodes.get_mut(idx) {
                info.set_elem(ElemType::I64);
            }
            scratch.barrier_positions.push(idx_u32);
        }
        Opcode::SysClose | Opcode::SysClockGettime => {
            sc_record_use(scratch, a_idx, idx);
            if let Some(info) = scratch.nodes.get_mut(idx) {
                info.set_elem(ElemType::I64);
            }
            scratch.barrier_positions.push(idx_u32);
        }
        Opcode::SysStat => {
            let sentinel = u32::from(CALL_ARG_SENTINEL);
            let (fd_node, _path_slot) = frame.decode_in_a_u16_pair();
            let (_out_slot, out_off) = frame.decode_u16_pair();
            sc_record_use(scratch, fd_node as usize, idx);
            sc_record_use(scratch, out_off as usize, idx);
            if let Some((raw_a, raw_b)) = pending_call_args.take() {
                let p_off = raw_a & 0xFFFF;
                let p_len = raw_a >> 16;
                if p_off != sentinel {
                    sc_record_use(scratch, p_off as usize, idx);
                }
                if p_len != sentinel {
                    sc_record_use(scratch, p_len as usize, idx);
                }
                if raw_b != sentinel {
                    sc_record_use(scratch, raw_b as usize, idx);
                }
            }
            if let Some(info) = scratch.nodes.get_mut(idx) {
                info.set_elem(ElemType::I64);
            }
            scratch.barrier_positions.push(idx_u32);
        }
        Opcode::SysExit => {
            sc_record_use(scratch, a_idx, idx);
            scratch.barrier_positions.push(idx_u32);
        }
        Opcode::SysSocket | Opcode::SysSetsockopt => {
            let (a_node, b_node) = frame.decode_in_a_u16_pair();
            sc_record_use(scratch, a_node as usize, idx);
            sc_record_use(scratch, b_node as usize, idx);
            sc_record_use(scratch, b_idx, idx);
            if let Some(info) = scratch.nodes.get_mut(idx) {
                info.set_elem(ElemType::I64);
            }
            scratch.barrier_positions.push(idx_u32);
        }
        Opcode::SysBind | Opcode::SysConnect | Opcode::SysGetsockname => {
            let (fd_node, _slot) = frame.decode_in_a_u16_pair();
            let (off_node, len_node) = frame.decode_u16_pair();
            sc_record_use(scratch, fd_node as usize, idx);
            sc_record_use(scratch, off_node as usize, idx);
            sc_record_use(scratch, len_node as usize, idx);
            if let Some(info) = scratch.nodes.get_mut(idx) {
                info.set_elem(ElemType::I64);
            }
            scratch.barrier_positions.push(idx_u32);
        }
        Opcode::SysListen => {
            sc_record_use(scratch, a_idx, idx);
            sc_record_use(scratch, b_idx, idx);
            if let Some(info) = scratch.nodes.get_mut(idx) {
                info.set_elem(ElemType::I64);
            }
            scratch.barrier_positions.push(idx_u32);
        }
        Opcode::SysAccept => {
            let sentinel = u32::from(CALL_ARG_SENTINEL);
            let (fd_node, _addr_slot) = frame.decode_in_a_u16_pair();
            let (addr_off, flags_node) = frame.decode_u16_pair();
            sc_record_use(scratch, fd_node as usize, idx);
            if addr_off != sentinel {
                sc_record_use(scratch, addr_off as usize, idx);
            }
            sc_record_use(scratch, flags_node as usize, idx);
            if let Some(info) = scratch.nodes.get_mut(idx) {
                info.set_elem(ElemType::I64);
            }
            scratch.barrier_positions.push(idx_u32);
        }
        Opcode::SysSendTo | Opcode::SysRecvFrom => {
            let sentinel = u32::from(CALL_ARG_SENTINEL);
            let (fd_node, _buf_slot) = frame.decode_in_a_u16_pair();
            let (buf_off, buf_len) = frame.decode_u16_pair();
            sc_record_use(scratch, fd_node as usize, idx);
            sc_record_use(scratch, buf_off as usize, idx);
            sc_record_use(scratch, buf_len as usize, idx);
            if let Some((raw_a, raw_b)) = pending_call_args.take() {
                let addr_off = raw_a >> 16;
                if addr_off != sentinel {
                    sc_record_use(scratch, addr_off as usize, idx);
                }
                if raw_b != sentinel {
                    sc_record_use(scratch, raw_b as usize, idx);
                }
            }
            if let Some(info) = scratch.nodes.get_mut(idx) {
                info.set_elem(ElemType::I64);
            }
            scratch.barrier_positions.push(idx_u32);
        }
        Opcode::SysEpollCreate => {
            sc_record_use(scratch, a_idx, idx);
            if let Some(info) = scratch.nodes.get_mut(idx) {
                info.set_elem(ElemType::I64);
            }
            scratch.barrier_positions.push(idx_u32);
        }
        Opcode::SysEpollCtl => {
            let (epfd_node, op_node) = frame.decode_in_a_u16_pair();
            sc_record_use(scratch, epfd_node as usize, idx);
            sc_record_use(scratch, op_node as usize, idx);
            sc_record_use(scratch, b_idx, idx);
            if let Some((raw_a, raw_b)) = pending_call_args.take() {
                sc_record_use(scratch, raw_a as usize, idx);
                sc_record_use(scratch, raw_b as usize, idx);
            }
            if let Some(info) = scratch.nodes.get_mut(idx) {
                info.set_elem(ElemType::I64);
            }
            scratch.barrier_positions.push(idx_u32);
        }
        Opcode::SysEpollWait => {
            let (epfd_node, _out_slot) = frame.decode_in_a_u16_pair();
            sc_record_use(scratch, epfd_node as usize, idx);
            sc_record_use(scratch, b_idx, idx);
            if let Some((raw_a, raw_b)) = pending_call_args.take() {
                sc_record_use(scratch, raw_a as usize, idx);
                sc_record_use(scratch, raw_b as usize, idx);
            }
            if let Some(info) = scratch.nodes.get_mut(idx) {
                info.set_elem(ElemType::I64);
            }
            scratch.barrier_positions.push(idx_u32);
        }
        Opcode::ChanSend | Opcode::ChanTrySend => {
            if let Some(cdecl) = tables.chans.get(a_idx).copied().flatten() {
                if cdecl.kind == ChanKind::Scalar {
                    sc_record_use(scratch, b_idx, idx);
                }
            }
            if let Some(info) = scratch.nodes.get_mut(idx) {
                info.set_elem(ElemType::I64);
            }
            scratch.barrier_positions.push(idx_u32);
        }
        Opcode::ChanRecv | Opcode::ChanTryRecv | Opcode::ChanClose => {
            if let Some(info) = scratch.nodes.get_mut(idx) {
                info.set_elem(ElemType::I64);
            }
            scratch.barrier_positions.push(idx_u32);
        }
        Opcode::ChanRecvVal | Opcode::TaskSelf => {
            if let Some(info) = scratch.nodes.get_mut(idx) {
                info.set_elem(ElemType::I64);
            }
        }
        Opcode::SysEventfd => {
            sc_record_use(scratch, a_idx, idx);
            sc_record_use(scratch, b_idx, idx);
            if let Some(info) = scratch.nodes.get_mut(idx) {
                info.set_elem(ElemType::I64);
            }
            scratch.barrier_positions.push(idx_u32);
        }
        Opcode::ChanBindEventfd => {
            sc_record_use(scratch, b_idx, idx);
            if let Some(info) = scratch.nodes.get_mut(idx) {
                info.set_elem(ElemType::I64);
            }
            scratch.barrier_positions.push(idx_u32);
        }
        Opcode::TaskSpawn => {
            let (arg0_raw, arg1_raw) = frame.decode_u16_pair();
            let sentinel = u32::from(CALL_ARG_SENTINEL);
            if arg0_raw != sentinel {
                sc_record_use(scratch, arg0_raw as usize, idx);
            }
            if arg1_raw != sentinel {
                sc_record_use(scratch, arg1_raw as usize, idx);
            }
            if let Some((a2, a3)) = pending_call_args.take() {
                if a2 != sentinel {
                    sc_record_use(scratch, a2 as usize, idx);
                }
                if a3 != sentinel {
                    sc_record_use(scratch, a3 as usize, idx);
                }
            }
            if let Some(info) = scratch.nodes.get_mut(idx) {
                info.set_elem(ElemType::I64);
            }
            scratch.barrier_positions.push(idx_u32);
        }
        Opcode::TaskJoin => {
            sc_record_use(scratch, a_idx, idx);
            if let Some(info) = scratch.nodes.get_mut(idx) {
                info.set_elem(ElemType::I64);
            }
            scratch.barrier_positions.push(idx_u32);
        }
        Opcode::SysCpuCount => {
            if let Some(info) = scratch.nodes.get_mut(idx) {
                info.set_elem(ElemType::I64);
            }
            scratch.barrier_positions.push(idx_u32);
        }
        _ => {}
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "single-pass O(N) liveness, loop-extension, local-scoring, and branch-fusion pre-scan"
)]
pub(crate) fn sc_analyze_unit(
    unit_nodes: &[crate::bytecode::NodeFrame],
    regions: &[Option<AotRegionDecl>; MAX_REGION_SLOTS],
    func_sigs: &[Option<FuncSigInfo>],
    tables: &AotDispatchTables,
    cur_sig: Option<FuncSigInfo>,
    output_node_opt: Option<usize>,
    scratch: &mut ScUnitScratch,
) -> Result<ScUnitMeta, AotError> {
    let len = unit_nodes.len();
    scratch.reset_for_unit(len);

    let mut local_elem: [ElemType; 64] = [ElemType::I64; 64];
    let mut local_used: [bool; 64] = [false; 64];
    let mut local_score: [u64; 64] = [0; 64];
    let mut has_x87 = false;
    let mut pending_call_args: Option<(u32, u32)> = None;

    if let Some(sig) = cur_sig {
        for i in 0..usize::from(sig.arity) {
            if let (Some(&pe), Some(le), Some(lu), Some(ls)) = (
                sig.params.get(i),
                local_elem.get_mut(i),
                local_used.get_mut(i),
                local_score.get_mut(i),
            ) {
                *le = pe;
                *lu = true;
                *ls = 1;
            }
        }
    }

    let record_use = sc_record_use;

    for (idx, frame) in unit_nodes.iter().enumerate() {
        let loop_depth_u16 = u16::try_from(scratch.loop_stack.len()).unwrap_or(u16::MAX);
        if loop_depth_u16 != 0 {
            if let Some(info) = scratch.nodes.get_mut(idx) {
                info.home_data = loop_depth_u16;
            }
        }
        let idx_u32 = u32::try_from(idx).unwrap_or(0);
        let a_idx = frame.in_a as usize;
        let b_idx = frame.in_b as usize;

        match frame.opcode {
            Opcode::Func => {
                if let Some(info) = scratch.nodes.get_mut(idx) {
                    info.set_elem(ElemType::I64);
                }
                scratch.ctrl_scan.push((Opcode::Func, idx_u32));
            }
            Opcode::ConstF64 => {
                if let Some(info) = scratch.nodes.get_mut(idx) {
                    info.set_elem(ElemType::F64);
                }
            }
            Opcode::ConstI64 => {
                if let Some(info) = scratch.nodes.get_mut(idx) {
                    info.set_elem(ElemType::I64);
                }
            }
            Opcode::LocalGet => {
                let slot = frame.in_a as usize;
                let el_val = local_elem
                    .get(slot)
                    .copied()
                    .unwrap_or(frame.type_lane.elem);
                let prev_head = scratch
                    .local_get_head
                    .get(slot)
                    .copied()
                    .unwrap_or(u32::MAX);
                if let Some(info) = scratch.nodes.get_mut(idx) {
                    info.set_elem(el_val);
                    info.aux = prev_head;
                }
                if let Some(h) = scratch.local_get_head.get_mut(slot) {
                    *h = idx_u32;
                }
                let weight = 1u64 << u32::from(loop_depth_u16.min(20));
                if let Some(lu) = local_used.get_mut(slot) {
                    *lu = true;
                }
                if let Some(ls) = local_score.get_mut(slot) {
                    *ls = ls.saturating_add(weight);
                }
            }
            Opcode::LocalSet => {
                let slot = frame.in_a as usize;
                record_use(scratch, b_idx, idx);
                let el_val = scratch
                    .nodes
                    .get(b_idx)
                    .map_or(frame.type_lane.elem, |n| n.elem());
                if let Some(le) = local_elem.get_mut(slot) {
                    *le = el_val;
                }
                if let Some(info) = scratch.nodes.get_mut(idx) {
                    info.set_elem(el_val);
                }
                let weight = 1u64 << u32::from(loop_depth_u16.min(20));
                if let Some(lu) = local_used.get_mut(slot) {
                    *lu = true;
                }
                if let Some(ls) = local_score.get_mut(slot) {
                    *ls = ls.saturating_add(weight);
                }
                let mut cur = scratch
                    .local_get_head
                    .get_mut(slot)
                    .map_or(u32::MAX, |h| std::mem::replace(h, u32::MAX));
                while cur != u32::MAX {
                    if let Some(info) = scratch.nodes.get_mut(cur as usize) {
                        let next = info.aux;
                        info.aux = idx_u32;
                        cur = next;
                    } else {
                        break;
                    }
                }
            }
            Opcode::Add
            | Opcode::Sub
            | Opcode::Mul
            | Opcode::Div
            | Opcode::Rem
            | Opcode::BitAnd
            | Opcode::BitOr
            | Opcode::BitXor
            | Opcode::Shl
            | Opcode::ShrU
            | Opcode::ShrS => {
                let el_a = record_use(scratch, a_idx, idx).unwrap_or(frame.type_lane.elem);
                record_use(scratch, b_idx, idx);
                if el_a != ElemType::I64 {
                    if let Some(info) = scratch.nodes.get_mut(idx) {
                        info.set_elem(el_a);
                    }
                }
            }
            Opcode::Min | Opcode::Max => {
                record_use(scratch, a_idx, idx);
                record_use(scratch, b_idx, idx);
                if let Some(info) = scratch.nodes.get_mut(idx) {
                    info.set_elem(ElemType::F64);
                }
            }
            Opcode::Fma => {
                let (in_b, in_c) = frame.decode_fma_bc();
                record_use(scratch, a_idx, idx);
                record_use(scratch, in_b as usize, idx);
                record_use(scratch, in_c as usize, idx);
                if let Some(info) = scratch.nodes.get_mut(idx) {
                    info.set_elem(ElemType::F64);
                }
            }
            Opcode::Abs | Opcode::Sqrt | Opcode::Floor | Opcode::Ceil => {
                record_use(scratch, a_idx, idx);
                if let Some(info) = scratch.nodes.get_mut(idx) {
                    info.set_elem(ElemType::F64);
                }
            }
            Opcode::Ln | Opcode::Exp => {
                has_x87 = true;
                record_use(scratch, a_idx, idx);
                if let Some(info) = scratch.nodes.get_mut(idx) {
                    info.set_elem(ElemType::F64);
                }
            }
            Opcode::MaskNot => {
                record_use(scratch, a_idx, idx);
                if let Some(info) = scratch.nodes.get_mut(idx) {
                    info.set_elem(ElemType::BoolMask);
                }
            }
            Opcode::Cast => {
                record_use(scratch, a_idx, idx);
                if let Some(info) = scratch.nodes.get_mut(idx) {
                    info.set_elem(frame.type_lane.elem);
                }
            }
            Opcode::CmpGt | Opcode::CmpLt | Opcode::CmpEq | Opcode::CmpLtU => {
                record_use(scratch, a_idx, idx);
                record_use(scratch, b_idx, idx);
                if let Some(info) = scratch.nodes.get_mut(idx) {
                    info.set_elem(ElemType::BoolMask);
                }
            }
            Opcode::MaskAnd | Opcode::MaskOr => {
                record_use(scratch, a_idx, idx);
                record_use(scratch, b_idx, idx);
                if let Some(info) = scratch.nodes.get_mut(idx) {
                    info.set_elem(ElemType::BoolMask);
                }
            }
            Opcode::SelectZero => {
                record_use(scratch, a_idx, idx);
                record_use(scratch, b_idx, idx);
                let el_b = scratch
                    .nodes
                    .get(b_idx)
                    .map_or(frame.type_lane.elem, |n| n.elem());
                if let Some(info) = scratch.nodes.get_mut(idx) {
                    info.set_elem(el_b);
                }
            }
            Opcode::RingEnqueue | Opcode::AssertContract => {
                record_use(scratch, a_idx, idx);
                let el_a = scratch
                    .nodes
                    .get(a_idx)
                    .map_or(frame.type_lane.elem, |n| n.elem());
                if let Some(info) = scratch.nodes.get_mut(idx) {
                    info.set_elem(el_a);
                }
            }
            Opcode::Block => {
                scratch.ctrl_scan.push((Opcode::Block, idx_u32));
            }
            Opcode::Loop => {
                scratch.has_any_loop = true;
                scratch.ctrl_scan.push((Opcode::Loop, idx_u32));
                scratch.loop_stack.push(idx_u32);
            }
            Opcode::If | Opcode::BrIf => {
                record_use(scratch, a_idx, idx);
                // Detect adjacent integer `Cmp*` or `MaskNot(Cmp*)` fusion candidate.
                let mut cand: Option<(usize, bool)> = None;
                if a_idx.saturating_add(1) == idx {
                    if let Some(cf) = unit_nodes.get(a_idx) {
                        let is_int_cmp = matches!(
                            cf.opcode,
                            Opcode::CmpGt | Opcode::CmpLt | Opcode::CmpEq | Opcode::CmpLtU
                        ) && matches!(
                            scratch.nodes.get(cf.in_a as usize).map(|n| n.elem()),
                            Some(ElemType::I64 | ElemType::U8)
                        );
                        if is_int_cmp {
                            cand = Some((a_idx, false));
                        } else if cf.opcode == Opcode::MaskNot && a_idx > 0 {
                            let c_idx = cf.in_a as usize;
                            if c_idx.saturating_add(1) == a_idx {
                                if let Some(cf2) = unit_nodes.get(c_idx) {
                                    let is_int_cmp2 = matches!(
                                        cf2.opcode,
                                        Opcode::CmpGt
                                            | Opcode::CmpLt
                                            | Opcode::CmpEq
                                            | Opcode::CmpLtU
                                    ) && matches!(
                                        scratch.nodes.get(cf2.in_a as usize).map(|n| n.elem()),
                                        Some(ElemType::I64 | ElemType::U8)
                                    );
                                    if is_int_cmp2 {
                                        cand = Some((c_idx, true));
                                    }
                                }
                            }
                        }
                    }
                }
                if let Some((c_idx, inverted)) = cand {
                    if let Some(info) = scratch.nodes.get_mut(idx) {
                        info.elem_flags |= if inverted {
                            FLAG_BRANCH_FUSE_INV
                        } else {
                            FLAG_BRANCH_FUSE_DIRECT
                        };
                    }
                    if let Some(info) = scratch.nodes.get_mut(c_idx) {
                        info.elem_flags |= if inverted {
                            FLAG_FUSED_BY_NEXT2
                        } else {
                            FLAG_FUSED_BY_NEXT1
                        };
                    }
                    if inverted {
                        if let Some(info) = scratch.nodes.get_mut(c_idx.saturating_add(1)) {
                            info.elem_flags |= FLAG_FUSED_BY_NEXT1;
                        }
                    }
                    // Extend operand lifetimes of `c_idx` to `idx` so they remain live at the branch.
                    if let Some(cf) = unit_nodes.get(c_idx) {
                        let ca = cf.in_a as usize;
                        let cb = cf.in_b as usize;
                        if let Some(info) = scratch.nodes.get_mut(ca) {
                            if idx_u32 > info.last_use {
                                info.last_use = idx_u32;
                            }
                        }
                        if let Some(info) = scratch.nodes.get_mut(cb) {
                            if idx_u32 > info.last_use {
                                info.last_use = idx_u32;
                            }
                        }
                    }
                }
                if frame.opcode == Opcode::If {
                    scratch.ctrl_scan.push((Opcode::If, idx_u32));
                }
            }
            Opcode::Else => {
                if frame.in_b != 0 {
                    record_use(scratch, a_idx, idx);
                }
            }
            Opcode::End => {
                if frame.in_b != 0 {
                    record_use(scratch, a_idx, idx);
                    let el_res = scratch
                        .nodes
                        .get(a_idx)
                        .map_or(frame.type_lane.elem, |n| n.elem());
                    if let Some(info) = scratch.nodes.get_mut(idx) {
                        info.set_elem(el_res);
                    }
                }
                let Some((hdr_op, hdr_idx)) = scratch.ctrl_scan.pop() else {
                    return Err(AotError::UnsupportedGraph("End without open block"));
                };
                if let Some(hdr_info) = scratch.nodes.get_mut(hdr_idx as usize) {
                    hdr_info.aux = idx_u32;
                    if matches!(hdr_op, Opcode::If | Opcode::Block) && frame.in_b != 0 {
                        hdr_info.elem_flags |= FLAG_SCOPE_HAS_RESULT;
                    }
                }
                if hdr_op == Opcode::Loop {
                    let _ = scratch.loop_stack.pop();
                }
                // Update `def_loop_depth` (stored in `home_data` during analysis) of `End` to match its header.
                let hdr_depth = scratch
                    .nodes
                    .get(hdr_idx as usize)
                    .map_or(0, |n| n.home_data);
                if let Some(info) = scratch.nodes.get_mut(idx) {
                    info.home_data = hdr_depth;
                }
            }
            Opcode::Br => {}
            Opcode::BrTable => {
                record_use(scratch, a_idx, idx);
            }
            Opcode::ConstDataLen => {
                if let Some(info) = scratch.nodes.get_mut(idx) {
                    info.set_elem(ElemType::I64);
                }
            }
            Opcode::ConstDataLoad => {
                record_use(scratch, b_idx, idx);
                if let Some(info) = scratch.nodes.get_mut(idx) {
                    info.set_elem(frame.type_lane.elem);
                }
            }
            Opcode::CallIndirect => {
                let (table_id, index_node) = frame.decode_in_a_u16_pair();
                let table = tables
                    .call_tables
                    .get(table_id as usize)
                    .ok_or(AotError::UnsupportedGraph("unknown CallIndirect table"))?;
                record_use(scratch, index_node as usize, idx);
                let (arg0_raw, arg1_raw) = frame.decode_u16_pair();
                let sentinel = u32::from(CALL_ARG_SENTINEL);
                if arg0_raw != sentinel {
                    record_use(scratch, arg0_raw as usize, idx);
                }
                if arg1_raw != sentinel {
                    record_use(scratch, arg1_raw as usize, idx);
                }
                if let Some((raw_a, raw_b)) = pending_call_args.take() {
                    record_use(scratch, raw_a as usize, idx);
                    if raw_b != sentinel {
                        record_use(scratch, raw_b as usize, idx);
                    }
                }
                if let Some(ret_elem) = table.sig.ret_elem {
                    if let Some(info) = scratch.nodes.get_mut(idx) {
                        info.set_elem(ret_elem);
                    }
                }
                scratch.barrier_positions.push(idx_u32);
            }
            Opcode::Return => {
                if frame.in_a != 0 {
                    record_use(scratch, a_idx, idx);
                }
            }
            Opcode::CallArg => {
                pending_call_args = Some((frame.in_a, frame.in_b));
            }
            Opcode::Call => {
                let target_id = frame.in_a as usize;
                let callee_sig = func_sigs
                    .get(target_id)
                    .copied()
                    .flatten()
                    .ok_or(AotError::UnsupportedGraph("unknown callee FuncSig"))?;
                let (arg0_raw, arg1_raw) = frame.decode_u16_pair();
                let sentinel = u32::from(CALL_ARG_SENTINEL);
                if arg0_raw != sentinel {
                    record_use(scratch, arg0_raw as usize, idx);
                }
                if arg1_raw != sentinel {
                    record_use(scratch, arg1_raw as usize, idx);
                }
                if let Some((raw_a, raw_b)) = pending_call_args.take() {
                    record_use(scratch, raw_a as usize, idx);
                    if raw_b != sentinel {
                        record_use(scratch, raw_b as usize, idx);
                    }
                }
                if let Some(ret_elem) = callee_sig.ret_elem {
                    if let Some(info) = scratch.nodes.get_mut(idx) {
                        info.set_elem(ret_elem);
                    }
                }
                scratch.barrier_positions.push(idx_u32);
            }
            Opcode::RegionNew => {
                record_use(scratch, b_idx, idx);
                scratch.barrier_positions.push(idx_u32);
            }
            Opcode::RegionGrow => {
                record_use(scratch, b_idx, idx);
                if let Some(info) = scratch.nodes.get_mut(idx) {
                    info.set_elem(ElemType::I64);
                }
                scratch.barrier_positions.push(idx_u32);
            }
            Opcode::RegionFree | Opcode::RegionDrop => {
                scratch.barrier_positions.push(idx_u32);
            }
            Opcode::RegionLease | Opcode::RegionEndLease | Opcode::RegionMove => {}
            Opcode::RegionLen => {
                if let Some(info) = scratch.nodes.get_mut(idx) {
                    info.set_elem(ElemType::I64);
                }
            }
            Opcode::RegionLoad => {
                record_use(scratch, b_idx, idx);
                let slot = frame.in_a as usize;
                let decl = regions
                    .get(slot)
                    .and_then(|d| *d)
                    .ok_or(AotError::UnsupportedGraph("undeclared RegionLoad slot"))?;
                if let Some(info) = scratch.nodes.get_mut(idx) {
                    info.set_elem(decl.elem);
                }
            }
            Opcode::RegionStore => {
                let (idx_node, val_node) = frame.decode_u16_pair();
                record_use(scratch, idx_node as usize, idx);
                record_use(scratch, val_node as usize, idx);
            }
            Opcode::SysArgc
            | Opcode::SysArgv
            | Opcode::SysOpenAt
            | Opcode::SysRead
            | Opcode::SysWrite
            | Opcode::SysClose
            | Opcode::SysStat
            | Opcode::SysClockGettime
            | Opcode::SysExit
            | Opcode::SysSocket
            | Opcode::SysSetsockopt
            | Opcode::SysBind
            | Opcode::SysListen
            | Opcode::SysAccept
            | Opcode::SysConnect
            | Opcode::SysGetsockname
            | Opcode::SysSendTo
            | Opcode::SysRecvFrom
            | Opcode::SysEpollCreate
            | Opcode::SysEpollCtl
            | Opcode::SysEpollWait
            | Opcode::ChanSend
            | Opcode::ChanTrySend
            | Opcode::ChanRecv
            | Opcode::ChanTryRecv
            | Opcode::ChanRecvVal
            | Opcode::ChanClose
            | Opcode::SysEventfd
            | Opcode::ChanBindEventfd
            | Opcode::TaskSpawn
            | Opcode::TaskJoin
            | Opcode::TaskSelf
            | Opcode::SysCpuCount => {
                sc_analyze_sys_chan_task_op(
                    frame,
                    idx,
                    idx_u32,
                    a_idx,
                    b_idx,
                    tables,
                    &mut pending_call_args,
                    scratch,
                );
            }
            Opcode::FfiBuf => {
                let (off_node, len_node) = frame.decode_u16_pair();
                record_use(scratch, off_node as usize, idx);
                record_use(scratch, len_node as usize, idx);
                if let Some(info) = scratch.nodes.get_mut(idx) {
                    info.set_elem(ElemType::I64);
                }
                scratch.barrier_positions.push(idx_u32);
            }
            Opcode::FfiCall => {
                let (_ffi_id_raw, arg0_raw) = frame.decode_in_a_u16_pair();
                let (arg1_raw, arg2_raw) = frame.decode_u16_pair();
                let sentinel = u32::from(CALL_ARG_SENTINEL);
                if arg0_raw != sentinel {
                    record_use(scratch, arg0_raw as usize, idx);
                }
                if arg1_raw != sentinel {
                    record_use(scratch, arg1_raw as usize, idx);
                }
                if arg2_raw != sentinel {
                    record_use(scratch, arg2_raw as usize, idx);
                }
                if let Some((raw_a, raw_b)) = pending_call_args.take() {
                    let arg3_raw = raw_a & 0xFFFF;
                    let arg4_raw = raw_a >> 16;
                    let arg5_raw = raw_b & 0xFFFF;
                    if arg3_raw != sentinel {
                        record_use(scratch, arg3_raw as usize, idx);
                    }
                    if arg4_raw != sentinel {
                        record_use(scratch, arg4_raw as usize, idx);
                    }
                    if arg5_raw != sentinel {
                        record_use(scratch, arg5_raw as usize, idx);
                    }
                }
                if let Some(info) = scratch.nodes.get_mut(idx) {
                    info.set_elem(frame.type_lane.elem);
                }
                scratch.barrier_positions.push(idx_u32);
            }
            Opcode::ArenaInput
            | Opcode::ArenaSlice
            | Opcode::ArenaMutate
            | Opcode::FilterCompact
            | Opcode::ReduceSum
            | Opcode::ReduceMax
            | Opcode::ReduceMin
            | Opcode::Gather
            | Opcode::RegionColumn
            | Opcode::RegionColumnStore => {
                return Err(AotError::UnsupportedGraph(
                    "columnar opcode in scalar structured control-flow AOT",
                ));
            }
        }
    }

    if let Some(out_idx) = output_node_opt {
        record_use(scratch, out_idx, len);
    }
    // Any remaining unclosed `LocalGet` nodes have no later `LocalSet` (`aux = u32::MAX`).
    for head in &mut scratch.local_get_head {
        let mut cur = std::mem::replace(head, u32::MAX);
        while cur != u32::MAX {
            if let Some(info) = scratch.nodes.get_mut(cur as usize) {
                let next = info.aux;
                info.aux = u32::MAX;
                cur = next;
            } else {
                break;
            }
        }
    }

    Ok(ScUnitMeta {
        local_elem,
        local_used,
        local_score,
        has_x87,
    })
}

struct ScRegAllocState {
    free_gpr_mask: u16,
    free_xmm_mask: u16,
    live_gpr_mask: u16,
    gpr_expire: [u32; 16],
    xmm_expire: [u32; 16],
    min_gpr_expire: u32,
    min_xmm_expire: u32,
    min_spill_expire: u32,
    used_callee_saved_mask: u16,
    next_spill_slot: u32,
}

impl ScRegAllocState {
    fn new(free_gpr_mask: u16, free_xmm_mask: u16, used_callee_saved_mask: u16) -> Self {
        Self {
            free_gpr_mask,
            free_xmm_mask,
            live_gpr_mask: 0,
            gpr_expire: [u32::MAX; 16],
            xmm_expire: [u32::MAX; 16],
            min_gpr_expire: u32::MAX,
            min_xmm_expire: u32::MAX,
            min_spill_expire: u32::MAX,
            used_callee_saved_mask,
            next_spill_slot: 0,
        }
    }

    #[inline]
    fn alloc_spill(&mut self, eff_last_use: usize, scratch: &mut ScUnitScratch) -> u32 {
        let slot = if let Some(slot) = scratch.free_spill_slots.pop() {
            slot
        } else {
            let slot = self.next_spill_slot;
            self.next_spill_slot = self.next_spill_slot.saturating_add(1);
            slot
        };
        let len_plus_1 = scratch.nodes.len().saturating_add(1);
        if scratch.spill_expire_head.is_empty() {
            scratch.spill_expire_head.resize(len_plus_1, u32::MAX);
        }
        let lu_bucket = eff_last_use.min(len_plus_1.saturating_sub(1));
        let lu_u32 = u32::try_from(lu_bucket).unwrap_or(u32::MAX);
        if lu_u32 < self.min_spill_expire {
            self.min_spill_expire = lu_u32;
        }
        if let Some(eh) = scratch.spill_expire_head.get_mut(lu_bucket) {
            let entry_idx = u32::try_from(scratch.spill_entries.len()).unwrap_or(u32::MAX);
            scratch.spill_entries.push((slot, *eh));
            *eh = entry_idx;
        }
        slot
    }

    #[inline]
    fn alloc_home(
        &mut self,
        node_idx: usize,
        elem: ElemType,
        eff_last_use: usize,
        spans_barrier: bool,
        scratch: &mut ScUnitScratch,
    ) -> ScHome {
        let dist = eff_last_use.saturating_sub(node_idx);
        let lu_u32 = u32::try_from(eff_last_use).unwrap_or(u32::MAX);

        if elem == ElemType::F64 {
            if spans_barrier {
                ScHome::Spill(self.alloc_spill(eff_last_use, scratch))
            } else {
                let avail = self.free_xmm_mask;
                if avail != 0 && !(avail.count_ones() <= 2 && dist > 256) {
                    let reg = u8::try_from(avail.trailing_zeros()).unwrap_or(2);
                    self.free_xmm_mask &= !(1u16 << reg);
                    if let Some(ex) = self.xmm_expire.get_mut(usize::from(reg)) {
                        *ex = lu_u32;
                    }
                    if lu_u32 < self.min_xmm_expire {
                        self.min_xmm_expire = lu_u32;
                    }
                    ScHome::Xmm(reg)
                } else {
                    ScHome::Spill(self.alloc_spill(eff_last_use, scratch))
                }
            }
        } else {
            let candidate_mask = if spans_barrier {
                self.free_gpr_mask & SC_CALLEE_SAVED_MASK
            } else {
                self.free_gpr_mask
            };
            let prefer_spill = candidate_mask.count_ones() <= 2 && dist > 256 && !spans_barrier;
            let chosen = if candidate_mask != 0 && !prefer_spill {
                let order: &[u8] = if spans_barrier {
                    &SC_CALLEE_SAVED_GPRS
                } else {
                    &SC_ALL_GPRS_ORDER
                };
                order
                    .iter()
                    .copied()
                    .find(|&r| (candidate_mask & (1u16 << r)) != 0)
            } else {
                None
            };
            if let Some(reg) = chosen {
                self.free_gpr_mask &= !(1u16 << reg);
                self.live_gpr_mask |= 1u16 << reg;
                if (SC_CALLEE_SAVED_MASK & (1u16 << reg)) != 0 {
                    self.used_callee_saved_mask |= 1u16 << reg;
                }
                if let Some(ex) = self.gpr_expire.get_mut(usize::from(reg)) {
                    *ex = lu_u32;
                }
                if lu_u32 < self.min_gpr_expire {
                    self.min_gpr_expire = lu_u32;
                }
                ScHome::Gpr(reg)
            } else {
                ScHome::Spill(self.alloc_spill(eff_last_use, scratch))
            }
        }
    }

    #[inline]
    fn try_reuse_gpr(
        &mut self,
        src_idx: usize,
        dst_idx: usize,
        dst_eff_lu: usize,
        dst_spans_barrier: bool,
        scratch: &ScUnitScratch,
    ) -> Option<ScHome> {
        let info = scratch.nodes.get(src_idx)?;
        if info.home_tag() != HOME_GPR {
            return None;
        }
        let r = info.home_data as u8;
        let src_elu = if !scratch.has_any_loop || info.outer_loop_header == u32::MAX {
            info.last_use as usize
        } else {
            scratch.eff_last_use(src_idx)
        };
        if src_elu != dst_idx {
            return None;
        }
        if dst_spans_barrier && (SC_CALLEE_SAVED_MASK & (1u16 << r)) == 0 {
            return None;
        }
        let lu_u32 = u32::try_from(dst_eff_lu).unwrap_or(u32::MAX);
        if let Some(ex) = self.gpr_expire.get_mut(usize::from(r)) {
            *ex = lu_u32;
        }
        if self.live_gpr_mask == (1u16 << r) || lu_u32 < self.min_gpr_expire {
            self.min_gpr_expire = lu_u32;
        }
        Some(ScHome::Gpr(r))
    }

    #[inline]
    fn try_reuse_xmm(
        &mut self,
        src_idx: usize,
        dst_idx: usize,
        dst_eff_lu: usize,
        dst_spans_barrier: bool,
        scratch: &ScUnitScratch,
    ) -> Option<ScHome> {
        if dst_spans_barrier {
            return None;
        }
        let info = scratch.nodes.get(src_idx)?;
        if info.home_tag() != HOME_XMM {
            return None;
        }
        let x = info.home_data as u8;
        if scratch.eff_last_use(src_idx) != dst_idx {
            return None;
        }
        let lu_u32 = u32::try_from(dst_eff_lu).unwrap_or(u32::MAX);
        if let Some(ex) = self.xmm_expire.get_mut(usize::from(x)) {
            *ex = lu_u32;
        }
        if lu_u32 < self.min_xmm_expire {
            self.min_xmm_expire = lu_u32;
        }
        Some(ScHome::Xmm(x))
    }

    #[inline]
    fn expire_at(&mut self, idx: usize, scratch: &mut ScUnitScratch) {
        let idx_u32 = u32::try_from(idx).unwrap_or(u32::MAX);
        if idx_u32 >= self.min_gpr_expire {
            let mut next_min = u32::MAX;
            let mut mask = self.live_gpr_mask;
            while mask != 0 {
                let r = u8::try_from(mask.trailing_zeros()).unwrap_or(0);
                mask &= mask - 1;
                if let Some(ex) = self.gpr_expire.get_mut(usize::from(r)) {
                    let v = *ex;
                    if v <= idx_u32 {
                        *ex = u32::MAX;
                        self.free_gpr_mask |= 1u16 << r;
                        self.live_gpr_mask &= !(1u16 << r);
                    } else if v < next_min {
                        next_min = v;
                    }
                }
            }
            self.min_gpr_expire = next_min;
        }
        if idx_u32 >= self.min_xmm_expire {
            let mut next_min = u32::MAX;
            for x in 2u8..16u8 {
                if let Some(ex) = self.xmm_expire.get_mut(usize::from(x)) {
                    let v = *ex;
                    if v <= idx_u32 {
                        *ex = u32::MAX;
                        self.free_xmm_mask |= 1u16 << x;
                    } else if v < next_min {
                        next_min = v;
                    }
                }
            }
            self.min_xmm_expire = next_min;
        }
        if idx_u32 >= self.min_spill_expire {
            let mut cur = scratch
                .spill_expire_head
                .get_mut(idx)
                .map_or(u32::MAX, |h| std::mem::replace(h, u32::MAX));
            while cur != u32::MAX {
                if let Some(&(slot, next)) = scratch.spill_entries.get(cur as usize) {
                    scratch.free_spill_slots.push(slot);
                    cur = next;
                } else {
                    break;
                }
            }
        }
    }
}

/// Detects a pure early-return base-case `If` guard at the entry of a `Func`
/// (`Func`, prelude of `LocalGet(0..arity)`/`ConstI64`/`Cmp*`/`MaskNot`, `If`,
/// body of `LocalGet(0..arity)`/`ConstI64` ending in `Return`, `End`) where no
/// node in `1..=guard_end` is referenced after `guard_end`.
fn detect_early_return_guard(
    unit_nodes: &[crate::bytecode::NodeFrame],
    scratch: &ScUnitScratch,
    sig: FuncSigInfo,
) -> Option<(usize, usize)> {
    let len = unit_nodes.len();
    if len <= 3 {
        return None;
    }
    let arity = usize::from(sig.arity);
    let mut if_idx = None;
    for i in 1..len.min(7) {
        let f = unit_nodes.get(i)?;
        match f.opcode {
            Opcode::LocalGet => {
                if (f.in_a as usize) >= arity || scratch.node_elem(i) == ElemType::F64 {
                    return None;
                }
            }
            Opcode::ConstI64 | Opcode::MaskNot => {}
            Opcode::CmpGt | Opcode::CmpLt | Opcode::CmpEq | Opcode::CmpLtU => {
                if scratch.node_elem(f.in_a as usize) == ElemType::F64 {
                    return None;
                }
            }
            Opcode::If => {
                if_idx = Some(i);
                break;
            }
            _ => return None,
        }
    }
    let if_idx = if_idx?;
    let if_info = scratch.nodes.get(if_idx)?;
    if (if_info.elem_flags & FLAG_SCOPE_HAS_RESULT) != 0 {
        return None;
    }
    let guard_end = if_info.aux as usize;
    if guard_end <= if_idx + 1 || guard_end >= len - 1 || guard_end > 14 {
        return None;
    }
    let (cmp_idx, _inv) = scratch.is_branch_fused(if_idx)?;
    let cmp_f = unit_nodes.get(cmp_idx)?;
    for op_idx in [cmp_f.in_a as usize, cmp_f.in_b as usize] {
        let op_f = unit_nodes.get(op_idx)?;
        match op_f.opcode {
            Opcode::ConstI64 => {}
            Opcode::LocalGet if (op_f.in_a as usize) < arity => {}
            _ => return None,
        }
    }
    let ret_idx = guard_end - 1;
    let ret_f = unit_nodes.get(ret_idx)?;
    if ret_f.opcode != Opcode::Return {
        return None;
    }
    for k in (if_idx + 1)..ret_idx {
        let kf = unit_nodes.get(k)?;
        match kf.opcode {
            Opcode::ConstI64 => {}
            Opcode::LocalGet
                if (kf.in_a as usize) < arity && scratch.node_elem(k) != ElemType::F64 => {}
            _ => return None,
        }
    }
    if ret_f.in_a != 0 {
        let rv = ret_f.in_a as usize;
        if rv == 0 || rv >= ret_idx {
            return None;
        }
        let rvf = unit_nodes.get(rv)?;
        match rvf.opcode {
            Opcode::ConstI64 => {}
            Opcode::LocalGet if (rvf.in_a as usize) < arity => {}
            _ => return None,
        }
    }
    for k in 1..=guard_end {
        if scratch.eff_last_use(k) > guard_end {
            return None;
        }
    }
    Some((if_idx, guard_end))
}

fn early_guard_arg_home(unit_nodes: &[crate::bytecode::NodeFrame], idx: usize) -> Option<ScHome> {
    let f = unit_nodes.get(idx)?;
    match f.opcode {
        Opcode::ConstI64 => Some(ScHome::ConstI64(f.decode_const_i64())),
        Opcode::LocalGet => SC_ARG_GPRS
            .get(f.in_a as usize)
            .copied()
            .map(ScHome::AliasGpr),
        _ => None,
    }
}

/// Emits pure-register macro-fused `sub reg, imm32(delta); js target` and (unless `depth_only`
/// is true because every function in the program has `func_frame_units <= MAX_STACK_UNITS / MAX_CALL_DEPTH`)
/// `test reg32, 0x0020_0000; jnz target`.
/// When `short_patches` is `Some`, emits 2-byte `js rel8` / `jnz rel8` and pushes the patch offsets.
fn emit_sc_budget_sub_check(
    code: &mut Vec<u8>,
    reg: u8,
    delta: u32,
    stack_overflow_stub: usize,
    depth_only: bool,
    mut short_patches: Option<&mut Vec<usize>>,
) -> Result<(), AotError> {
    if reg == REG_RAX {
        // sub rax, imm32 (6B)
        code.extend_from_slice(&[0x48, 0x2D]);
        code.extend_from_slice(&delta.to_le_bytes());
    } else {
        // sub reg, imm32 (7B)
        code.extend_from_slice(&[sc_rex(true, 0, 0, reg), 0x81, 0xE8 | (reg & 7)]);
        code.extend_from_slice(&delta.to_le_bytes());
    }
    if let Some(patches) = short_patches.as_deref_mut() {
        code.extend_from_slice(&[0x78, 0x00]); // js rel8
        patches.push(code.len() - 1);
    } else {
        // js rel32 (macro-fused with `sub`)
        code.extend_from_slice(&[0x0F, 0x88, 0x00, 0x00, 0x00, 0x00]);
        let p1 = code.len() - 4;
        patch_rel32(code, p1, stack_overflow_stub)?;
    }
    if depth_only {
        return Ok(());
    }
    if reg == REG_RAX {
        // test eax, 0x0020_0000 (5B)
        code.extend_from_slice(&[0xA9, 0x00, 0x00, 0x20, 0x00]);
    } else {
        // test reg32, 0x0020_0000 (7B)
        code.extend_from_slice(&[
            sc_rex(false, 0, 0, reg),
            0xF7,
            0xC0 | (reg & 7),
            0x00,
            0x00,
            0x20,
            0x00,
        ]);
    }
    if let Some(patches) = short_patches {
        code.extend_from_slice(&[0x75, 0x00]); // jnz rel8
        patches.push(code.len() - 1);
        Ok(())
    } else {
        // jnz rel32 (macro-fused with `test`)
        code.extend_from_slice(&[0x0F, 0x85, 0x00, 0x00, 0x00, 0x00]);
        let p2 = code.len() - 4;
        patch_rel32(code, p2, stack_overflow_stub)
    }
}

/// Returns true when an integer-class node that would otherwise spill to the stack
/// can stay in scratch `REG_RAX` because its only use is the immediately following
/// commutative integer binary op or `Sub` (as `in_a`) whose partner operand is any
/// non-`F64` home that will not clobber `rax` before `emit_sc_int_binary` consumes it.
#[inline]
fn can_use_transient_rax(
    unit_nodes: &[crate::bytecode::NodeFrame],
    scratch: &ScUnitScratch,
    idx: usize,
    elem: ElemType,
    uc: u8,
    eff_lu: usize,
    spans_bar: bool,
) -> bool {
    if elem == ElemType::F64 || spans_bar || uc != 1 || eff_lu != idx.saturating_add(1) {
        return false;
    }
    let next_idx = idx.saturating_add(1);
    let Some(next_f) = unit_nodes.get(next_idx) else {
        return false;
    };
    if scratch.node_elem(next_idx) == ElemType::F64 {
        return false;
    }
    let other_idx = if matches!(
        next_f.opcode,
        Opcode::Add
            | Opcode::Mul
            | Opcode::BitAnd
            | Opcode::BitOr
            | Opcode::BitXor
            | Opcode::MaskAnd
            | Opcode::MaskOr
    ) {
        if next_f.in_a as usize == idx {
            next_f.in_b as usize
        } else if next_f.in_b as usize == idx {
            next_f.in_a as usize
        } else {
            return false;
        }
    } else if next_f.opcode == Opcode::Sub && next_f.in_a as usize == idx {
        next_f.in_b as usize
    } else {
        return false;
    };
    if other_idx == idx {
        return false;
    }
    match scratch.get_home(other_idx, unit_nodes) {
        ScHome::Gpr(r) | ScHome::AliasGpr(r) => r != REG_RAX,
        ScHome::Spill(_) | ScHome::ConstI64(_) | ScHome::ConstU8(_) => true,
        ScHome::Xmm(_) | ScHome::AliasXmm(_) | ScHome::ConstF64(_) | ScHome::None => false,
    }
}

/// Returns true when a single-use integer binary node at `cur_idx` immediately precedes
/// `Opcode::Call` as `arg0` and can target `ScHome::AliasGpr(REG_RDI)` directly without
/// clobbering any other argument of that `Call` or `home_b` on `Sub`.
#[inline]
fn sc_is_direct_call_arg0(
    unit_nodes: &[crate::bytecode::NodeFrame],
    scratch: &ScUnitScratch,
    pending_call_args: Option<(u32, u32)>,
    cur_idx: usize,
    home_b_is_rdi_on_sub: bool,
) -> bool {
    if home_b_is_rdi_on_sub {
        return false;
    }
    let Some(nf) = unit_nodes.get(cur_idx.saturating_add(1)) else {
        return false;
    };
    if nf.opcode != Opcode::Call {
        return false;
    }
    let sentinel = u32::from(CALL_ARG_SENTINEL);
    let (arg0_raw, arg1_raw) = nf.decode_u16_pair();
    if arg0_raw == sentinel || arg0_raw as usize != cur_idx {
        return false;
    }
    if arg1_raw != sentinel
        && scratch.get_home(arg1_raw as usize, unit_nodes).gpr_reg() == Some(REG_RDI)
    {
        return false;
    }
    if let Some((raw_a, raw_b)) = pending_call_args {
        if scratch.get_home(raw_a as usize, unit_nodes).gpr_reg() == Some(REG_RDI) {
            return false;
        }
        if raw_b != sentinel
            && scratch.get_home(raw_b as usize, unit_nodes).gpr_reg() == Some(REG_RDI)
        {
            return false;
        }
    }
    true
}

#[inline]
fn sc_direct_local_dst(
    unit_nodes: &[crate::bytecode::NodeFrame],
    scratch: &ScUnitScratch,
    local_home: &[ScLocalHome; 64],
    cur_idx: usize,
) -> Option<ScHome> {
    if scratch.nodes.get(cur_idx).map_or(0, |n| n.use_count()) != 1 {
        return None;
    }
    let next_idx = cur_idx.saturating_add(1);
    let next_f = unit_nodes.get(next_idx)?;
    if next_f.opcode != Opcode::LocalSet || next_f.in_b as usize != cur_idx {
        return None;
    }
    if scratch.nodes.get(next_idx).map_or(0, |n| n.use_count()) != 0 {
        return None;
    }
    match local_home.get(next_f.in_a as usize).copied()? {
        ScLocalHome::Gpr(r) => Some(ScHome::AliasGpr(r)),
        ScLocalHome::Xmm(x) => Some(ScHome::AliasXmm(x)),
        ScLocalHome::Slot(_) | ScLocalHome::Unused => None,
    }
}

struct ScColdEmitCtx<'a> {
    capability_mask: u64,
    unit_nodes: &'a [crate::bytecode::NodeFrame],
    regions: &'a [Option<AotRegionDecl>; MAX_REGION_SLOTS],
    func_sigs: &'a [Option<FuncSigInfo>],
    tables: &'a AotDispatchTables,
    local_home: &'a [ScLocalHome; 64],
    spill_base_slot: u32,
    func_mode: bool,
}

#[cold]
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "cold outlined emission for OS/channel/task opcodes"
)]
#[expect(
    clippy::too_many_lines,
    reason = "exhaustive OS/channel/task opcode lowering"
)]
fn sc_emit_sys_chan_task_op(
    out: &mut Vec<u8>,
    ctx: &ScColdEmitCtx<'_>,
    frame: &crate::bytecode::NodeFrame,
    idx: usize,
    a_idx: usize,
    b_idx: usize,
    home_a: ScHome,
    home_b: ScHome,
    uc: u8,
    eff_lu: usize,
    spans_bar: bool,
    alloc: &mut ScRegAllocState,
    scratch: &mut ScUnitScratch,
    patches: &mut AotPatchLists,
    pending_call_args: &mut Option<(u32, u32)>,
) -> Result<(), AotError> {
    let unit_nodes = ctx.unit_nodes;
    let regions = ctx.regions;
    let func_sigs = ctx.func_sigs;
    let tables = ctx.tables;
    let local_home = *ctx.local_home;
    let spill_base_slot = ctx.spill_base_slot;
    let func_mode = ctx.func_mode;
    let _ = (regions, func_sigs);
    match frame.opcode {
        Opcode::SysArgc => {
            emit_sc_sys_argc(out);
            alloc.expire_at(idx, scratch);
            if uc > 0 {
                let dst = sc_direct_local_dst(unit_nodes, scratch, &local_home, idx)
                    .unwrap_or_else(|| {
                        alloc.alloc_home(idx, ElemType::I64, eff_lu, spans_bar, scratch)
                    });
                emit_store_gpr_into_home(out, dst, REG_RAX, spill_base_slot);
                scratch.set_home(idx, dst)?;
            }
            Ok(())
        }
        Opcode::SysArgv => {
            let (arg_idx_node, dst_slot) = frame.decode_in_a_u16_pair();
            let (dst_off_node, max_len_node) = frame.decode_u16_pair();
            let arg_idx_home = scratch.get_home(arg_idx_node as usize, unit_nodes);
            let dst_off_home = scratch.get_home(dst_off_node as usize, unit_nodes);
            let max_len_home = scratch.get_home(max_len_node as usize, unit_nodes);
            emit_sc_sys_argv(
                out,
                dst_slot as usize,
                arg_idx_home,
                dst_off_home,
                max_len_home,
                spill_base_slot,
            )?;
            alloc.expire_at(idx, scratch);
            if uc > 0 {
                let dst = sc_direct_local_dst(unit_nodes, scratch, &local_home, idx)
                    .unwrap_or_else(|| {
                        alloc.alloc_home(idx, ElemType::I64, eff_lu, spans_bar, scratch)
                    });
                emit_store_gpr_into_home(out, dst, REG_RAX, spill_base_slot);
                scratch.set_home(idx, dst)?;
            }
            Ok(())
        }
        Opcode::SysOpenAt => {
            let Some((raw_a, raw_b)) = pending_call_args.take() else {
                return Err(AotError::UnsupportedGraph(
                    "SysOpenAt missing preceding CallArg",
                ));
            };
            let path_off_home = scratch.get_home((raw_a & 0xFFFF) as usize, unit_nodes);
            let path_len_home = scratch.get_home((raw_a >> 16) as usize, unit_nodes);
            let flags_home = scratch.get_home((raw_b & 0xFFFF) as usize, unit_nodes);
            let mode_home = scratch.get_home((raw_b >> 16) as usize, unit_nodes);
            emit_sc_sys_openat(
                out,
                ctx.capability_mask,
                frame.in_b as usize,
                home_a,
                path_off_home,
                path_len_home,
                flags_home,
                mode_home,
                spill_base_slot,
            )?;
            alloc.expire_at(idx, scratch);
            if uc > 0 {
                let dst = sc_direct_local_dst(unit_nodes, scratch, &local_home, idx)
                    .unwrap_or_else(|| {
                        alloc.alloc_home(idx, ElemType::I64, eff_lu, spans_bar, scratch)
                    });
                emit_store_gpr_into_home(out, dst, REG_RAX, spill_base_slot);
                scratch.set_home(idx, dst)?;
            }
            Ok(())
        }
        Opcode::SysRead => {
            let (fd_node, dst_slot) = frame.decode_in_a_u16_pair();
            let (dst_off_node, len_node) = frame.decode_u16_pair();
            let fd_home = scratch.get_home(fd_node as usize, unit_nodes);
            let dst_off_home = scratch.get_home(dst_off_node as usize, unit_nodes);
            let len_home = scratch.get_home(len_node as usize, unit_nodes);
            if func_mode {
                emit_load_home_into_gpr(out, REG_RAX, fd_home, spill_base_slot);
                emit_store_r15_reg(out, REG_RAX, SC_SYS_ARG0_OFF);
                emit_load_home_into_gpr(out, REG_RAX, dst_off_home, spill_base_slot);
                emit_store_r15_reg(out, REG_RAX, SC_SYS_ARG1_OFF);
                emit_load_home_into_gpr(out, REG_RAX, len_home, spill_base_slot);
                emit_store_r15_reg(out, REG_RAX, SC_SYS_ARG2_OFF);
                emit_mov_gpr_imm64(out, REG_RAX, sc_region_off(dst_slot as usize, 0) as u64);
                emit_store_r15_reg(out, REG_RAX, SC_SYS_ARG3_OFF);
                emit_call_runtime_stub(out, patches, RuntimeStubKind::SysRead);
            } else {
                emit_sc_sys_read(
                    out,
                    ctx.capability_mask,
                    scratch.needs_vfd_table,
                    dst_slot as usize,
                    fd_home,
                    dst_off_home,
                    len_home,
                    spill_base_slot,
                )?;
            }
            alloc.expire_at(idx, scratch);
            if uc > 0 {
                let dst = sc_direct_local_dst(unit_nodes, scratch, &local_home, idx)
                    .unwrap_or_else(|| {
                        alloc.alloc_home(idx, ElemType::I64, eff_lu, spans_bar, scratch)
                    });
                emit_store_gpr_into_home(out, dst, REG_RAX, spill_base_slot);
                scratch.set_home(idx, dst)?;
            }
            Ok(())
        }
        Opcode::SysWrite => {
            let (fd_node, src_slot) = frame.decode_in_a_u16_pair();
            let (src_off_node, len_node) = frame.decode_u16_pair();
            let fd_home = scratch.get_home(fd_node as usize, unit_nodes);
            let src_off_home = scratch.get_home(src_off_node as usize, unit_nodes);
            let len_home = scratch.get_home(len_node as usize, unit_nodes);
            if func_mode {
                emit_load_home_into_gpr(out, REG_RAX, fd_home, spill_base_slot);
                emit_store_r15_reg(out, REG_RAX, SC_SYS_ARG0_OFF);
                emit_load_home_into_gpr(out, REG_RAX, src_off_home, spill_base_slot);
                emit_store_r15_reg(out, REG_RAX, SC_SYS_ARG1_OFF);
                emit_load_home_into_gpr(out, REG_RAX, len_home, spill_base_slot);
                emit_store_r15_reg(out, REG_RAX, SC_SYS_ARG2_OFF);
                emit_mov_gpr_imm64(out, REG_RAX, sc_region_off(src_slot as usize, 0) as u64);
                emit_store_r15_reg(out, REG_RAX, SC_SYS_ARG3_OFF);
                emit_call_runtime_stub(out, patches, RuntimeStubKind::SysWrite);
            } else {
                emit_sc_sys_write(
                    out,
                    ctx.capability_mask,
                    scratch.needs_vfd_table,
                    src_slot as usize,
                    fd_home,
                    src_off_home,
                    len_home,
                    spill_base_slot,
                )?;
            }
            alloc.expire_at(idx, scratch);
            if uc > 0 {
                let dst = sc_direct_local_dst(unit_nodes, scratch, &local_home, idx)
                    .unwrap_or_else(|| {
                        alloc.alloc_home(idx, ElemType::I64, eff_lu, spans_bar, scratch)
                    });
                emit_store_gpr_into_home(out, dst, REG_RAX, spill_base_slot);
                scratch.set_home(idx, dst)?;
            }
            Ok(())
        }
        Opcode::SysClose => {
            if func_mode {
                emit_load_home_into_gpr(out, REG_RDI, home_a, spill_base_slot);
                emit_call_runtime_stub(out, patches, RuntimeStubKind::SysClose);
            } else {
                emit_sc_sys_close(
                    out,
                    scratch.needs_vfd_table,
                    scratch.has_chan_bind_eventfd,
                    &tables.chans,
                    home_a,
                    spill_base_slot,
                )?;
            }
            alloc.expire_at(idx, scratch);
            if uc > 0 {
                let dst = sc_direct_local_dst(unit_nodes, scratch, &local_home, idx)
                    .unwrap_or_else(|| {
                        alloc.alloc_home(idx, ElemType::I64, eff_lu, spans_bar, scratch)
                    });
                emit_store_gpr_into_home(out, dst, REG_RAX, spill_base_slot);
                scratch.set_home(idx, dst)?;
            }
            Ok(())
        }
        Opcode::SysStat => {
            let sentinel = u32::from(CALL_ARG_SENTINEL);
            let (fd_or_dirfd_node, path_slot_raw) = frame.decode_in_a_u16_pair();
            let (out_slot, out_off_node) = frame.decode_u16_pair();
            let fd_or_dirfd_home = scratch.get_home(fd_or_dirfd_node as usize, unit_nodes);
            let out_off_home = scratch.get_home(out_off_node as usize, unit_nodes);
            let path_slot_opt = if path_slot_raw == sentinel {
                None
            } else {
                Some(path_slot_raw as usize)
            };
            let (path_off_home, path_len_home, flags_home) =
                if let Some((raw_a, raw_b)) = pending_call_args.take() {
                    let p_off = raw_a & 0xFFFF;
                    let p_len = raw_a >> 16;
                    (
                        if p_off == sentinel {
                            None
                        } else {
                            Some(scratch.get_home(p_off as usize, unit_nodes))
                        },
                        if p_len == sentinel {
                            None
                        } else {
                            Some(scratch.get_home(p_len as usize, unit_nodes))
                        },
                        if raw_b == sentinel {
                            None
                        } else {
                            Some(scratch.get_home(raw_b as usize, unit_nodes))
                        },
                    )
                } else {
                    (None, None, None)
                };
            emit_sc_sys_stat(
                out,
                scratch.needs_vfd_table,
                fd_or_dirfd_home,
                path_slot_opt,
                path_off_home,
                path_len_home,
                flags_home,
                out_slot as usize,
                out_off_home,
                spill_base_slot,
            )?;
            alloc.expire_at(idx, scratch);
            if uc > 0 {
                let dst = sc_direct_local_dst(unit_nodes, scratch, &local_home, idx)
                    .unwrap_or_else(|| {
                        alloc.alloc_home(idx, ElemType::I64, eff_lu, spans_bar, scratch)
                    });
                emit_store_gpr_into_home(out, dst, REG_RAX, spill_base_slot);
                scratch.set_home(idx, dst)?;
            }
            Ok(())
        }
        Opcode::SysClockGettime => {
            emit_sc_sys_clock_gettime(out, home_a, spill_base_slot)?;
            alloc.expire_at(idx, scratch);
            if uc > 0 {
                let dst = sc_direct_local_dst(unit_nodes, scratch, &local_home, idx)
                    .unwrap_or_else(|| {
                        alloc.alloc_home(idx, ElemType::I64, eff_lu, spans_bar, scratch)
                    });
                emit_store_gpr_into_home(out, dst, REG_RAX, spill_base_slot);
                scratch.set_home(idx, dst)?;
            }
            Ok(())
        }
        Opcode::SysExit => {
            emit_sc_sys_exit_clamped(out, home_a, spill_base_slot);
            alloc.expire_at(idx, scratch);
            Ok(())
        }
        Opcode::SysSocket => {
            let (domain_node, type_node) = frame.decode_in_a_u16_pair();
            let domain_home = scratch.get_home(domain_node as usize, unit_nodes);
            let type_home = scratch.get_home(type_node as usize, unit_nodes);
            emit_sc_sys_socket(out, domain_home, type_home, home_b, spill_base_slot)?;
            alloc.expire_at(idx, scratch);
            if uc > 0 {
                let dst = sc_direct_local_dst(unit_nodes, scratch, &local_home, idx)
                    .unwrap_or_else(|| {
                        alloc.alloc_home(idx, ElemType::I64, eff_lu, spans_bar, scratch)
                    });
                emit_store_gpr_into_home(out, dst, REG_RAX, spill_base_slot);
                scratch.set_home(idx, dst)?;
            }
            Ok(())
        }
        Opcode::SysSetsockopt => {
            let (fd_node, opt_kind_node) = frame.decode_in_a_u16_pair();
            let fd_home = scratch.get_home(fd_node as usize, unit_nodes);
            let opt_kind_home = scratch.get_home(opt_kind_node as usize, unit_nodes);
            if func_mode {
                emit_load_home_into_gpr(out, REG_RAX, fd_home, spill_base_slot);
                emit_store_r15_reg(out, REG_RAX, SC_SYS_ARG0_OFF);
                emit_load_home_into_gpr(out, REG_RAX, opt_kind_home, spill_base_slot);
                emit_store_r15_reg(out, REG_RAX, SC_SYS_ARG1_OFF);
                emit_load_home_into_gpr(out, REG_RAX, home_b, spill_base_slot);
                emit_store_r15_reg(out, REG_RAX, SC_SYS_ARG2_OFF);
                emit_call_runtime_stub(out, patches, RuntimeStubKind::SysSetsockopt);
            } else {
                emit_sc_sys_setsockopt(
                    out,
                    scratch.needs_vfd_table,
                    fd_home,
                    opt_kind_home,
                    home_b,
                    spill_base_slot,
                )?;
            }
            alloc.expire_at(idx, scratch);
            if uc > 0 {
                let dst = sc_direct_local_dst(unit_nodes, scratch, &local_home, idx)
                    .unwrap_or_else(|| {
                        alloc.alloc_home(idx, ElemType::I64, eff_lu, spans_bar, scratch)
                    });
                emit_store_gpr_into_home(out, dst, REG_RAX, spill_base_slot);
                scratch.set_home(idx, dst)?;
            }
            Ok(())
        }
        Opcode::SysBind | Opcode::SysConnect => {
            let (fd_node, addr_slot) = frame.decode_in_a_u16_pair();
            let (addr_off_node, addr_len_node) = frame.decode_u16_pair();
            let fd_home = scratch.get_home(fd_node as usize, unit_nodes);
            let addr_off_home = scratch.get_home(addr_off_node as usize, unit_nodes);
            let addr_len_home = scratch.get_home(addr_len_node as usize, unit_nodes);
            emit_sc_sys_bind_or_connect(
                out,
                frame.opcode == Opcode::SysConnect,
                scratch.needs_vfd_table,
                addr_slot as usize,
                fd_home,
                addr_off_home,
                addr_len_home,
                spill_base_slot,
            )?;
            alloc.expire_at(idx, scratch);
            if uc > 0 {
                let dst = sc_direct_local_dst(unit_nodes, scratch, &local_home, idx)
                    .unwrap_or_else(|| {
                        alloc.alloc_home(idx, ElemType::I64, eff_lu, spans_bar, scratch)
                    });
                emit_store_gpr_into_home(out, dst, REG_RAX, spill_base_slot);
                scratch.set_home(idx, dst)?;
            }
            Ok(())
        }
        Opcode::SysListen => {
            emit_sc_sys_listen(
                out,
                scratch.needs_vfd_table,
                home_a,
                home_b,
                spill_base_slot,
            )?;
            alloc.expire_at(idx, scratch);
            if uc > 0 {
                let dst = sc_direct_local_dst(unit_nodes, scratch, &local_home, idx)
                    .unwrap_or_else(|| {
                        alloc.alloc_home(idx, ElemType::I64, eff_lu, spans_bar, scratch)
                    });
                emit_store_gpr_into_home(out, dst, REG_RAX, spill_base_slot);
                scratch.set_home(idx, dst)?;
            }
            Ok(())
        }
        Opcode::SysAccept => {
            let sentinel = u32::from(CALL_ARG_SENTINEL);
            let (fd_node, addr_slot_raw) = frame.decode_in_a_u16_pair();
            let (addr_off_node, flags_node) = frame.decode_u16_pair();
            let fd_home = scratch.get_home(fd_node as usize, unit_nodes);
            let flags_home = scratch.get_home(flags_node as usize, unit_nodes);
            let (addr_slot_opt, addr_off_home) = if addr_slot_raw == sentinel {
                (None, None)
            } else {
                (
                    Some(addr_slot_raw as usize),
                    Some(scratch.get_home(addr_off_node as usize, unit_nodes)),
                )
            };
            emit_sc_sys_accept(
                out,
                fd_home,
                addr_slot_opt,
                addr_off_home,
                flags_home,
                spill_base_slot,
            )?;
            alloc.expire_at(idx, scratch);
            if uc > 0 {
                let dst = sc_direct_local_dst(unit_nodes, scratch, &local_home, idx)
                    .unwrap_or_else(|| {
                        alloc.alloc_home(idx, ElemType::I64, eff_lu, spans_bar, scratch)
                    });
                emit_store_gpr_into_home(out, dst, REG_RAX, spill_base_slot);
                scratch.set_home(idx, dst)?;
            }
            Ok(())
        }
        Opcode::SysGetsockname => {
            let (fd_node, addr_slot) = frame.decode_in_a_u16_pair();
            let (addr_off_node, max_len_node) = frame.decode_u16_pair();
            let fd_home = scratch.get_home(fd_node as usize, unit_nodes);
            let addr_off_home = scratch.get_home(addr_off_node as usize, unit_nodes);
            let max_len_home = scratch.get_home(max_len_node as usize, unit_nodes);
            emit_sc_sys_getsockname(
                out,
                scratch.needs_vfd_table,
                addr_slot as usize,
                fd_home,
                addr_off_home,
                max_len_home,
                spill_base_slot,
            )?;
            alloc.expire_at(idx, scratch);
            if uc > 0 {
                let dst = sc_direct_local_dst(unit_nodes, scratch, &local_home, idx)
                    .unwrap_or_else(|| {
                        alloc.alloc_home(idx, ElemType::I64, eff_lu, spans_bar, scratch)
                    });
                emit_store_gpr_into_home(out, dst, REG_RAX, spill_base_slot);
                scratch.set_home(idx, dst)?;
            }
            Ok(())
        }
        Opcode::SysSendTo | Opcode::SysRecvFrom => {
            let sentinel = u32::from(CALL_ARG_SENTINEL);
            let Some((raw_a, raw_b)) = pending_call_args.take() else {
                return Err(AotError::UnsupportedGraph(
                    "SysSendTo/SysRecvFrom missing preceding CallArg",
                ));
            };
            let addr_slot_raw = raw_a & 0xFFFF;
            let addr_off_node = raw_a >> 16;
            let addr_len_node = raw_b;
            let (fd_node, buf_slot) = frame.decode_in_a_u16_pair();
            let (buf_off_node, buf_len_node) = frame.decode_u16_pair();
            let fd_home = scratch.get_home(fd_node as usize, unit_nodes);
            let buf_off_home = scratch.get_home(buf_off_node as usize, unit_nodes);
            let buf_len_home = scratch.get_home(buf_len_node as usize, unit_nodes);
            let (addr_slot_opt, addr_off_home, addr_len_home) = if addr_slot_raw == sentinel {
                (None, None, None)
            } else {
                (
                    Some(addr_slot_raw as usize),
                    Some(scratch.get_home(addr_off_node as usize, unit_nodes)),
                    Some(scratch.get_home(addr_len_node as usize, unit_nodes)),
                )
            };
            emit_sc_sys_sendto_or_recvfrom(
                out,
                frame.opcode == Opcode::SysSendTo,
                scratch.needs_vfd_table,
                buf_slot as usize,
                fd_home,
                buf_off_home,
                buf_len_home,
                addr_slot_opt,
                addr_off_home,
                addr_len_home,
                spill_base_slot,
            )?;
            alloc.expire_at(idx, scratch);
            if uc > 0 {
                let dst = sc_direct_local_dst(unit_nodes, scratch, &local_home, idx)
                    .unwrap_or_else(|| {
                        alloc.alloc_home(idx, ElemType::I64, eff_lu, spans_bar, scratch)
                    });
                emit_store_gpr_into_home(out, dst, REG_RAX, spill_base_slot);
                scratch.set_home(idx, dst)?;
            }
            Ok(())
        }
        Opcode::SysEpollCreate => {
            emit_sc_sys_epoll_create(out, home_a, spill_base_slot)?;
            alloc.expire_at(idx, scratch);
            if uc > 0 {
                let dst = sc_direct_local_dst(unit_nodes, scratch, &local_home, idx)
                    .unwrap_or_else(|| {
                        alloc.alloc_home(idx, ElemType::I64, eff_lu, spans_bar, scratch)
                    });
                emit_store_gpr_into_home(out, dst, REG_RAX, spill_base_slot);
                scratch.set_home(idx, dst)?;
            }
            Ok(())
        }
        Opcode::SysEpollCtl => {
            let Some((events_node, token_node)) = pending_call_args.take() else {
                return Err(AotError::UnsupportedGraph(
                    "SysEpollCtl missing preceding CallArg",
                ));
            };
            let (epfd_node, op_node) = frame.decode_in_a_u16_pair();
            let epfd_home = scratch.get_home(epfd_node as usize, unit_nodes);
            let op_home = scratch.get_home(op_node as usize, unit_nodes);
            let events_home = scratch.get_home(events_node as usize, unit_nodes);
            let token_home = scratch.get_home(token_node as usize, unit_nodes);
            if func_mode {
                emit_load_home_into_gpr(out, REG_RAX, epfd_home, spill_base_slot);
                emit_store_r15_reg(out, REG_RAX, SC_SYS_ARG0_OFF);
                emit_load_home_into_gpr(out, REG_RAX, op_home, spill_base_slot);
                emit_store_r15_reg(out, REG_RAX, SC_SYS_ARG1_OFF);
                emit_load_home_into_gpr(out, REG_RAX, home_b, spill_base_slot);
                emit_store_r15_reg(out, REG_RAX, SC_SYS_ARG2_OFF);
                emit_load_home_into_gpr(out, REG_RAX, events_home, spill_base_slot);
                emit_store_r15_reg(out, REG_RAX, SC_SYS_ARG3_OFF);
                emit_load_home_into_gpr(out, REG_RAX, token_home, spill_base_slot);
                emit_store_r15_reg(out, REG_RAX, SC_SYS_ARG4_OFF);
                emit_call_runtime_stub(out, patches, RuntimeStubKind::SysEpollCtl);
            } else {
                emit_sc_sys_epoll_ctl(
                    out,
                    scratch.needs_vfd_table,
                    epfd_home,
                    op_home,
                    home_b,
                    events_home,
                    token_home,
                    spill_base_slot,
                )?;
            }
            alloc.expire_at(idx, scratch);
            if uc > 0 {
                let dst = sc_direct_local_dst(unit_nodes, scratch, &local_home, idx)
                    .unwrap_or_else(|| {
                        alloc.alloc_home(idx, ElemType::I64, eff_lu, spans_bar, scratch)
                    });
                emit_store_gpr_into_home(out, dst, REG_RAX, spill_base_slot);
                scratch.set_home(idx, dst)?;
            }
            Ok(())
        }
        Opcode::SysEpollWait => {
            let Some((max_events_node, timeout_ms_node)) = pending_call_args.take() else {
                return Err(AotError::UnsupportedGraph(
                    "SysEpollWait missing preceding CallArg",
                ));
            };
            let (epfd_node, out_slot) = frame.decode_in_a_u16_pair();
            let epfd_home = scratch.get_home(epfd_node as usize, unit_nodes);
            let max_events_home = scratch.get_home(max_events_node as usize, unit_nodes);
            let timeout_ms_home = scratch.get_home(timeout_ms_node as usize, unit_nodes);
            emit_sc_sys_epoll_wait(
                out,
                scratch.needs_vfd_table,
                out_slot as usize,
                epfd_home,
                home_b,
                max_events_home,
                timeout_ms_home,
                spill_base_slot,
            )?;
            alloc.expire_at(idx, scratch);
            if uc > 0 {
                let dst = sc_direct_local_dst(unit_nodes, scratch, &local_home, idx)
                    .unwrap_or_else(|| {
                        alloc.alloc_home(idx, ElemType::I64, eff_lu, spans_bar, scratch)
                    });
                emit_store_gpr_into_home(out, dst, REG_RAX, spill_base_slot);
                scratch.set_home(idx, dst)?;
            }
            Ok(())
        }
        Opcode::ChanSend | Opcode::ChanTrySend => {
            let chan =
                tables
                    .chans
                    .get(a_idx)
                    .copied()
                    .flatten()
                    .ok_or(AotError::UnsupportedGraph(
                        "ChanSend/ChanTrySend unknown channel",
                    ))?;
            let is_blocking = frame.opcode == Opcode::ChanSend;
            if func_mode && chan.kind == ChanKind::Region {
                emit_mov_gpr_imm64(out, REG_RDI, chan.byte_offset);
                emit_mov_gpr_imm64(out, REG_RSI, sc_region_off(b_idx, 0) as u64);
                emit_call_runtime_stub(
                    out,
                    patches,
                    if is_blocking {
                        RuntimeStubKind::ChanSendRegion
                    } else {
                        RuntimeStubKind::ChanTrySendRegion
                    },
                );
            } else {
                emit_sc_chan_send_or_trysend(
                    out,
                    chan,
                    is_blocking,
                    home_b,
                    b_idx,
                    spill_base_slot,
                )?;
            }
            alloc.expire_at(idx, scratch);
            if uc > 0 {
                let dst = sc_direct_local_dst(unit_nodes, scratch, &local_home, idx)
                    .unwrap_or_else(|| {
                        alloc.alloc_home(idx, ElemType::I64, eff_lu, spans_bar, scratch)
                    });
                emit_store_gpr_into_home(out, dst, REG_RAX, spill_base_slot);
                scratch.set_home(idx, dst)?;
            }
            Ok(())
        }
        Opcode::ChanRecv | Opcode::ChanTryRecv => {
            let chan =
                tables
                    .chans
                    .get(a_idx)
                    .copied()
                    .flatten()
                    .ok_or(AotError::UnsupportedGraph(
                        "ChanRecv/ChanTryRecv unknown channel",
                    ))?;
            let is_blocking = frame.opcode == Opcode::ChanRecv;
            if func_mode && chan.kind == ChanKind::Region {
                emit_mov_gpr_imm64(out, REG_RDI, chan.byte_offset);
                emit_mov_gpr_imm64(out, REG_RSI, sc_region_off(b_idx, 0) as u64);
                emit_call_runtime_stub(
                    out,
                    patches,
                    if is_blocking {
                        RuntimeStubKind::ChanRecvRegion
                    } else {
                        RuntimeStubKind::ChanTryRecvRegion
                    },
                );
            } else {
                emit_sc_chan_recv_or_tryrecv(out, chan, is_blocking, b_idx)?;
            }
            alloc.expire_at(idx, scratch);
            if uc > 0 {
                let dst = sc_direct_local_dst(unit_nodes, scratch, &local_home, idx)
                    .unwrap_or_else(|| {
                        alloc.alloc_home(idx, ElemType::I64, eff_lu, spans_bar, scratch)
                    });
                emit_store_gpr_into_home(out, dst, REG_RAX, spill_base_slot);
                scratch.set_home(idx, dst)?;
            }
            Ok(())
        }
        Opcode::ChanRecvVal => {
            alloc.expire_at(idx, scratch);
            if uc > 0 {
                let dst = sc_direct_local_dst(unit_nodes, scratch, &local_home, idx)
                    .unwrap_or_else(|| {
                        alloc.alloc_home(idx, ElemType::I64, eff_lu, spans_bar, scratch)
                    });
                emit_load_reg_r15(out, REG_RAX, SC_LAST_CHAN_VAL_OFF);
                emit_store_gpr_into_home(out, dst, REG_RAX, spill_base_slot);
                scratch.set_home(idx, dst)?;
            }
            Ok(())
        }
        Opcode::ChanClose => {
            let chan = tables
                .chans
                .get(a_idx)
                .copied()
                .flatten()
                .ok_or(AotError::UnsupportedGraph("ChanClose unknown channel"))?;
            if func_mode {
                emit_mov_gpr_imm64(out, REG_RDI, chan.byte_offset);
                emit_call_runtime_stub(out, patches, RuntimeStubKind::ChanClose);
            } else {
                emit_sc_chan_close(out, chan)?;
            }
            alloc.expire_at(idx, scratch);
            if uc > 0 {
                let dst = sc_direct_local_dst(unit_nodes, scratch, &local_home, idx)
                    .unwrap_or_else(|| {
                        alloc.alloc_home(idx, ElemType::I64, eff_lu, spans_bar, scratch)
                    });
                emit_store_gpr_into_home(out, dst, REG_RAX, spill_base_slot);
                scratch.set_home(idx, dst)?;
            }
            Ok(())
        }
        Opcode::SysEventfd => {
            emit_sc_sys_eventfd(out, home_a, home_b, spill_base_slot)?;
            alloc.expire_at(idx, scratch);
            if uc > 0 {
                let dst = sc_direct_local_dst(unit_nodes, scratch, &local_home, idx)
                    .unwrap_or_else(|| {
                        alloc.alloc_home(idx, ElemType::I64, eff_lu, spans_bar, scratch)
                    });
                emit_store_gpr_into_home(out, dst, REG_RAX, spill_base_slot);
                scratch.set_home(idx, dst)?;
            }
            Ok(())
        }
        Opcode::ChanBindEventfd => {
            let chan =
                tables
                    .chans
                    .get(a_idx)
                    .copied()
                    .flatten()
                    .ok_or(AotError::UnsupportedGraph(
                        "ChanBindEventfd unknown channel",
                    ))?;
            if func_mode {
                emit_load_home_into_gpr(out, REG_RAX, home_b, spill_base_slot);
                emit_store_r15_reg(out, REG_RAX, SC_SYS_ARG0_OFF);
                emit_mov_gpr_imm64(out, REG_RAX, chan.byte_offset);
                emit_store_r15_reg(out, REG_RAX, SC_SYS_ARG1_OFF);
                emit_call_runtime_stub(out, patches, RuntimeStubKind::ChanBindEventfd);
            } else {
                emit_sc_chan_bind_eventfd(
                    out,
                    chan,
                    scratch.needs_vfd_table,
                    home_b,
                    spill_base_slot,
                )?;
            }
            alloc.expire_at(idx, scratch);
            if uc > 0 {
                let dst = sc_direct_local_dst(unit_nodes, scratch, &local_home, idx)
                    .unwrap_or_else(|| {
                        alloc.alloc_home(idx, ElemType::I64, eff_lu, spans_bar, scratch)
                    });
                emit_store_gpr_into_home(out, dst, REG_RAX, spill_base_slot);
                scratch.set_home(idx, dst)?;
            }
            Ok(())
        }
        Opcode::TaskSpawn => {
            let target_id = frame.in_a as usize;
            let callee_sig =
                func_sigs
                    .get(target_id)
                    .copied()
                    .flatten()
                    .ok_or(AotError::UnsupportedGraph(
                        "TaskSpawn unknown worker FuncSig",
                    ))?;
            let (arg0_raw, arg1_raw) = frame.decode_u16_pair();
            let sentinel = u32::from(CALL_ARG_SENTINEL);
            let mut raw_args = [sentinel; 4];
            raw_args[0] = arg0_raw;
            raw_args[1] = arg1_raw;
            if let Some((a2, a3)) = pending_call_args.take() {
                raw_args[2] = a2;
                raw_args[3] = a3;
            }
            let mut arg_homes: [Option<ScHome>; 4] = [None; 4];
            for (i, &r) in raw_args.iter().enumerate() {
                if r != sentinel {
                    if let Some(slot) = arg_homes.get_mut(i) {
                        *slot = Some(scratch.get_home(r as usize, unit_nodes));
                    }
                }
            }
            emit_sc_task_spawn(
                out,
                target_id,
                callee_sig.ret_elem.is_none(),
                &arg_homes,
                tables.task_table_offset,
                tables.pthread_create_got_id,
                spill_base_slot,
                patches,
            )?;
            alloc.expire_at(idx, scratch);
            if uc > 0 {
                let dst = sc_direct_local_dst(unit_nodes, scratch, &local_home, idx)
                    .unwrap_or_else(|| {
                        alloc.alloc_home(idx, ElemType::I64, eff_lu, spans_bar, scratch)
                    });
                emit_store_gpr_into_home(out, dst, REG_RAX, spill_base_slot);
                scratch.set_home(idx, dst)?;
            }
            Ok(())
        }
        Opcode::TaskJoin => {
            emit_sc_task_join(
                out,
                home_a,
                tables.task_table_offset,
                tables.pthread_join_got_id,
                tables.shared_lib,
                spill_base_slot,
                patches,
            )?;
            alloc.expire_at(idx, scratch);
            if uc > 0 {
                let dst = sc_direct_local_dst(unit_nodes, scratch, &local_home, idx)
                    .unwrap_or_else(|| {
                        alloc.alloc_home(idx, ElemType::I64, eff_lu, spans_bar, scratch)
                    });
                emit_store_gpr_into_home(out, dst, REG_RAX, spill_base_slot);
                scratch.set_home(idx, dst)?;
            }
            Ok(())
        }
        Opcode::TaskSelf => {
            alloc.expire_at(idx, scratch);
            if uc > 0 {
                let dst = sc_direct_local_dst(unit_nodes, scratch, &local_home, idx)
                    .unwrap_or_else(|| {
                        alloc.alloc_home(idx, ElemType::I64, eff_lu, spans_bar, scratch)
                    });
                emit_load_reg_r15(out, REG_RAX, SC_TASK_SELF_OFF);
                emit_store_gpr_into_home(out, dst, REG_RAX, spill_base_slot);
                scratch.set_home(idx, dst)?;
            }
            Ok(())
        }
        Opcode::SysCpuCount => {
            emit_sc_sys_cpu_count(out)?;
            alloc.expire_at(idx, scratch);
            if uc > 0 {
                let dst = sc_direct_local_dst(unit_nodes, scratch, &local_home, idx)
                    .unwrap_or_else(|| {
                        alloc.alloc_home(idx, ElemType::I64, eff_lu, spans_bar, scratch)
                    });
                emit_store_gpr_into_home(out, dst, REG_RAX, spill_base_slot);
                scratch.set_home(idx, dst)?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "single-pass O(N) structured x86_64 register-allocating unit emitter"
)]
fn sc_emit_unit(
    code: &mut Vec<u8>,
    program: &RulProgram,
    unit_nodes: &[crate::bytecode::NodeFrame],
    regions: &[Option<AotRegionDecl>; MAX_REGION_SLOTS],
    func_sigs: &[Option<FuncSigInfo>],
    tables: &AotDispatchTables,
    cur_sig: Option<FuncSigInfo>,
    output_region_slot: Option<usize>,
    stack_overflow_stub: Option<usize>,
    depth_dominates_stack_units: bool,
    patches: &mut AotPatchLists,
    scratch: &mut ScUnitScratch,
) -> Result<(), AotError> {
    let func_mode = cur_sig.is_some();
    let len = unit_nodes.len();
    let output_node_opt = if func_mode {
        None
    } else {
        Some(program.output_node as usize)
    };

    let ScUnitMeta {
        local_elem,
        local_used,
        local_score,
        has_x87,
    } = sc_analyze_unit(
        unit_nodes,
        regions,
        func_sigs,
        tables,
        cur_sig,
        output_node_opt,
        scratch,
    )?;

    let has_any_barrier = !scratch.barrier_positions.is_empty();

    // Assign homes to hot locals (pinned registers first, ties broken by slot number).
    let mut gpr_candidates_buf = [(0u64, 0usize); 64];
    let mut gpr_cand_len = 0usize;
    let mut xmm_candidates_buf = [(0u64, 0usize); 64];
    let mut xmm_cand_len = 0usize;
    for slot in 0..64usize {
        if !local_used.get(slot).copied().unwrap_or(false) {
            continue;
        }
        let score = local_score.get(slot).copied().unwrap_or(0);
        if local_elem.get(slot).copied() == Some(ElemType::F64) {
            if let Some(dst) = xmm_candidates_buf.get_mut(xmm_cand_len) {
                *dst = (score, slot);
                xmm_cand_len += 1;
            }
        } else if let Some(dst) = gpr_candidates_buf.get_mut(gpr_cand_len) {
            *dst = (score, slot);
            gpr_cand_len += 1;
        }
    }
    let gpr_candidates = gpr_candidates_buf
        .get_mut(..gpr_cand_len)
        .unwrap_or(&mut []);
    let xmm_candidates = xmm_candidates_buf
        .get_mut(..xmm_cand_len)
        .unwrap_or(&mut []);
    gpr_candidates.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    xmm_candidates.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    let mut local_home: [ScLocalHome; 64] = [ScLocalHome::Unused; 64];
    let mut free_gpr_mask = SC_ALLOC_GPR_MASK;
    let mut free_xmm_mask = SC_ALLOC_XMM_MASK;
    let mut used_callee_saved_mask: u16 = 0;

    let max_pinned_gpr = if has_any_barrier { 5usize } else { 7usize };
    let winner_count = gpr_candidates.len().min(max_pinned_gpr);
    let gpr_winners = gpr_candidates.get(..winner_count).unwrap_or(&[]);

    // In leaf functions, if an incoming param `slot < arity` earned a top-scored pinned spot,
    // assign it to its incoming arg register `SC_ARG_GPRS[slot]` to eliminate a prologue move.
    if !has_any_barrier {
        if let Some(sig) = cur_sig {
            let arity = usize::from(sig.arity);
            for &(_score, slot) in gpr_winners {
                if slot < arity {
                    if let Some(&arg_reg) = SC_ARG_GPRS.get(slot) {
                        if (free_gpr_mask & (1u16 << arg_reg)) != 0 {
                            free_gpr_mask &= !(1u16 << arg_reg);
                            if let Some(lh) = local_home.get_mut(slot) {
                                *lh = ScLocalHome::Gpr(arg_reg);
                            }
                        }
                    }
                }
            }
        }
    }

    let gpr_pool: &[u8] = if has_any_barrier {
        &SC_CALLEE_SAVED_GPRS
    } else {
        &SC_ALL_GPRS_ORDER
    };
    for &(_score, slot) in gpr_winners {
        if local_home.get(slot).copied() != Some(ScLocalHome::Unused) {
            continue;
        }
        if let Some(reg) = gpr_pool
            .iter()
            .copied()
            .find(|&r| (free_gpr_mask & (1u16 << r)) != 0)
        {
            free_gpr_mask &= !(1u16 << reg);
            if (SC_CALLEE_SAVED_MASK & (1u16 << reg)) != 0 {
                used_callee_saved_mask |= 1u16 << reg;
            }
            if let Some(lh) = local_home.get_mut(slot) {
                *lh = ScLocalHome::Gpr(reg);
            }
        }
    }

    if !has_any_barrier {
        for (pinned_xmm_count, &(_score, slot)) in xmm_candidates.iter().enumerate() {
            if pinned_xmm_count >= 10 || free_xmm_mask == 0 {
                break;
            }
            let xreg = u8::try_from(free_xmm_mask.trailing_zeros()).unwrap_or(2);
            free_xmm_mask &= !(1u16 << xreg);
            if let Some(lh) = local_home.get_mut(slot) {
                *lh = ScLocalHome::Xmm(xreg);
            }
        }
    }

    // Assign frame slots to all remaining used locals, optional x87 scratch, and non-func stdout staging.
    let mut fixed_slots: u32 = 0;
    for slot in 0..64usize {
        if local_used.get(slot).copied().unwrap_or(false)
            && local_home.get(slot).copied() == Some(ScLocalHome::Unused)
        {
            let disp =
                (-8i32).saturating_mul(i32::try_from(fixed_slots.saturating_add(1)).unwrap_or(1));
            if let Some(lh) = local_home.get_mut(slot) {
                *lh = ScLocalHome::Slot(disp);
            }
            fixed_slots = fixed_slots.saturating_add(1);
        }
    }
    let x87_scratch_disp = if has_x87 {
        let disp =
            (-8i32).saturating_mul(i32::try_from(fixed_slots.saturating_add(1)).unwrap_or(1));
        fixed_slots = fixed_slots.saturating_add(1);
        disp
    } else {
        0
    };
    let stdout_disp = if !func_mode && output_region_slot.is_none() {
        let disp =
            (-8i32).saturating_mul(i32::try_from(fixed_slots.saturating_add(1)).unwrap_or(1));
        fixed_slots = fixed_slots.saturating_add(1);
        disp
    } else {
        0
    };
    let spill_base_slot = fixed_slots;

    let mut alloc = ScRegAllocState::new(free_gpr_mask, free_xmm_mask, used_callee_saved_mask);

    let mut top_frame_sub_patch: Option<usize> = None;
    let fn_frame_units = func_frame_units(len);
    let budget_delta_u32: u32 = (1u32 << 22) | fn_frame_units;
    let early_guard = cur_sig.and_then(|sig| detect_early_return_guard(unit_nodes, scratch, sig));
    let start_idx: usize = early_guard.map_or(0, |(_if_idx, guard_end)| guard_end + 1);

    if !func_mode {
        let has_any_region = regions.iter().any(Option::is_some);
        let map_r15 = has_any_region
            || scratch.has_any_sys_op
            || scratch.has_any_chan_op
            || scratch.has_any_task_op
            || scratch.has_any_ffi_op
            || tables.total_chan_bytes > 0;
        if map_r15 {
            // Preserve original `_start` rsp before stack alignment for SysArgc/SysArgv.
            code.extend_from_slice(&[0x49, 0x89, 0xE5]); // mov r13, rsp
        }
        // Top-level structured program prologue.
        code.extend_from_slice(&[0x48, 0x83, 0xE4, 0xE0]); // and rsp, -32
        code.extend_from_slice(&[0x48, 0x89, 0xE5]); // mov rbp, rsp
        code.extend_from_slice(&[0x48, 0x81, 0xEC, 0x00, 0x00, 0x00, 0x00]); // sub rsp, imm32
        top_frame_sub_patch = Some(code.len() - 4);
        if map_r15 {
            if is_win64_target() {
                emit_sc_map_r15(code, scratch.needs_path_scratch, scratch.needs_vfd_table);
                if scratch.has_any_sys_op {
                    win64_call_helper(code, crate::aot_windows_rt::WinHelperStubKind::InitArgv);
                } else {
                    emit_lea_r15_disp(code, REG_RAX, SC_SHARED_ZERO_ARGC_OFF);
                    emit_store_r15_reg(code, REG_RAX, SC_INIT_RSP_OFF);
                }
            } else {
                emit_sc_map_r15(code, scratch.needs_path_scratch, scratch.needs_vfd_table);
                emit_store_r15_reg(code, REG_R13, SC_INIT_RSP_OFF);
            }
            if has_any_region {
                emit_sc_region_startup(code, regions, true)?;
            }
            if tables.total_chan_bytes > 0 {
                emit_sc_chan_startup(
                    code,
                    &tables.chans,
                    tables.task_table_offset,
                    tables.has_task_table,
                    tables.total_chan_bytes,
                )?;
            }
        }
    }

    let mut fn_body_buf = std::mem::take(&mut scratch.fn_body);
    fn_body_buf.clear();
    if func_mode {
        fn_body_buf.reserve(len.saturating_mul(8));
    }
    let body_call_patch_start = patches.call_patches.len();
    let body_call_table_patch_start = patches.call_table_patches.len();
    let body_rodata_patch_start = patches.rodata_patches.len();
    let body_worker_trampoline_patch_start = patches.worker_trampoline_patches.len();
    let body_stub_patch_start = patches.stub_patches.len();
    let body_got_patch_start = patches.got_patches.len();
    let body_win64_marks = if is_win64_target() {
        Some(win64_patch_marks())
    } else {
        None
    };
    let mut pending_call_args: Option<(u32, u32)> = None;

    {
        let out: &mut Vec<u8> = if func_mode { &mut fn_body_buf } else { code };

        let direct_local_dst = sc_direct_local_dst;

        // Helper: check if an integer node `cur_idx` is immediately returned by `Return` or `Func End`.
        let is_immediate_func_return = |cur_idx: usize| -> bool {
            if !func_mode {
                return false;
            }
            let next_idx = cur_idx.saturating_add(1);
            let Some(next_f) = unit_nodes.get(next_idx) else {
                return false;
            };
            (next_f.opcode == Opcode::Return && next_f.in_a as usize == cur_idx)
                || (next_idx.saturating_add(1) == len
                    && next_f.opcode == Opcode::End
                    && next_f.in_b != 0
                    && next_f.in_a as usize == cur_idx)
        };

        let mut next_barrier_cursor = 0usize;
        for (idx, frame) in unit_nodes.iter().enumerate().skip(start_idx) {
            let a_idx = frame.in_a as usize;
            let b_idx = frame.in_b as usize;
            let home_a = if a_idx < idx {
                scratch.get_home(a_idx, unit_nodes)
            } else {
                ScHome::None
            };
            let home_b = if b_idx < idx {
                scratch.get_home(b_idx, unit_nodes)
            } else {
                ScHome::None
            };
            let (uc, eff_lu) = if let Some(info) = scratch.nodes.get(idx) {
                let lu = info.last_use as usize;
                let elu = if !scratch.has_any_loop || info.outer_loop_header == u32::MAX {
                    lu
                } else {
                    let lend = scratch
                        .nodes
                        .get(info.outer_loop_header as usize)
                        .map_or(0, |h| h.aux as usize);
                    lu.max(lend)
                };
                (info.use_count(), elu)
            } else {
                (0, 0)
            };
            while scratch
                .barrier_positions
                .get(next_barrier_cursor)
                .is_some_and(|&b| (b as usize) <= idx)
            {
                next_barrier_cursor += 1;
            }
            let spans_bar = scratch
                .barrier_positions
                .get(next_barrier_cursor)
                .is_some_and(|&b| (b as usize) < eff_lu);

            match frame.opcode {
                Opcode::Func => {}
                Opcode::ConstF64 => {
                    scratch.set_home(idx, ScHome::ConstF64(0))?;
                }
                Opcode::ConstI64 => {
                    scratch.set_home(idx, ScHome::ConstI64(0))?;
                }
                Opcode::LocalGet => {
                    if uc > 0 {
                        let slot = frame.in_a as usize;
                        let nls = scratch.nodes.get(idx).map_or(u32::MAX, |n| n.aux) as usize;
                        let can_alias = eff_lu < nls;
                        let lh = local_home.get(slot).copied().unwrap_or(ScLocalHome::Unused);
                        let dst = match lh {
                            ScLocalHome::Gpr(r) if can_alias => ScHome::AliasGpr(r),
                            ScLocalHome::Xmm(x) if can_alias => ScHome::AliasXmm(x),
                            ScLocalHome::Gpr(r) => {
                                let h = alloc.alloc_home(
                                    idx,
                                    scratch.node_elem(idx),
                                    eff_lu,
                                    spans_bar,
                                    scratch,
                                );
                                emit_store_gpr_into_home(out, h, r, spill_base_slot);
                                h
                            }
                            ScLocalHome::Xmm(x) => {
                                let h = alloc.alloc_home(
                                    idx,
                                    ElemType::F64,
                                    eff_lu,
                                    spans_bar,
                                    scratch,
                                );
                                emit_store_xmm_into_home(out, h, x, spill_base_slot);
                                h
                            }
                            ScLocalHome::Slot(disp) => {
                                let el = scratch.node_elem(idx);
                                let h = if alloc.free_gpr_mask == 0
                                    && can_use_transient_rax(
                                        unit_nodes, scratch, idx, el, uc, eff_lu, spans_bar,
                                    ) {
                                    ScHome::AliasGpr(REG_RAX)
                                } else {
                                    alloc.alloc_home(idx, el, eff_lu, spans_bar, scratch)
                                };
                                match h {
                                    ScHome::Gpr(r) | ScHome::AliasGpr(r) => {
                                        emit_load_gpr_rbp(out, r, disp);
                                    }
                                    ScHome::Xmm(x) | ScHome::AliasXmm(x) => {
                                        emit_load_xmm_rbp(out, x, disp);
                                    }
                                    ScHome::Spill(s) => {
                                        emit_load_gpr_rbp(out, REG_RAX, disp);
                                        emit_store_rbp_gpr(
                                            out,
                                            sc_spill_disp(spill_base_slot, s),
                                            REG_RAX,
                                        );
                                    }
                                    _ => {}
                                }
                                h
                            }
                            ScLocalHome::Unused => ScHome::None,
                        };
                        scratch.set_home(idx, dst)?;
                    }
                }
                Opcode::LocalSet => {
                    let slot = frame.in_a as usize;
                    let lh = local_home.get(slot).copied().unwrap_or(ScLocalHome::Unused);
                    match lh {
                        ScLocalHome::Gpr(r) => {
                            if home_b.gpr_reg() != Some(r) {
                                emit_load_home_into_gpr(out, r, home_b, spill_base_slot);
                            }
                        }
                        ScLocalHome::Xmm(x) => {
                            if home_b.xmm_reg() != Some(x) {
                                emit_load_home_into_xmm(out, x, home_b, spill_base_slot);
                            }
                        }
                        ScLocalHome::Slot(disp) => match home_b {
                            ScHome::Gpr(r) | ScHome::AliasGpr(r) => {
                                emit_store_rbp_gpr(out, disp, r);
                            }
                            ScHome::Xmm(x) | ScHome::AliasXmm(x) => {
                                emit_store_rbp_xmm(out, disp, x);
                            }
                            _ => {
                                emit_load_home_into_gpr(out, REG_RAX, home_b, spill_base_slot);
                                emit_store_rbp_gpr(out, disp, REG_RAX);
                            }
                        },
                        ScLocalHome::Unused => {}
                    }
                    if uc > 0 {
                        let el = scratch.node_elem(idx);
                        let dst = alloc.alloc_home(idx, el, eff_lu, spans_bar, scratch);
                        emit_move_home_to_home(out, dst, home_b, spill_base_slot);
                        scratch.set_home(idx, dst)?;
                    }
                }
                Opcode::Add | Opcode::Sub | Opcode::Mul => {
                    if uc > 0 {
                        let elem_a = scratch.node_elem(a_idx);
                        if elem_a == ElemType::F64 {
                            let dst = direct_local_dst(unit_nodes, scratch, &local_home, idx)
                                .or_else(|| {
                                    alloc.try_reuse_xmm(a_idx, idx, eff_lu, spans_bar, scratch)
                                })
                                .or_else(|| {
                                    if frame.opcode != Opcode::Sub {
                                        alloc.try_reuse_xmm(b_idx, idx, eff_lu, spans_bar, scratch)
                                    } else {
                                        None
                                    }
                                })
                                .unwrap_or_else(|| {
                                    alloc.alloc_home(idx, ElemType::F64, eff_lu, spans_bar, scratch)
                                });
                            let op_byte = match frame.opcode {
                                Opcode::Add => 0x58,
                                Opcode::Sub => 0x5C,
                                _ => 0x59,
                            };
                            let (mut ha, mut hb) = (home_a, home_b);
                            let mut work_x = dst.xmm_reg().unwrap_or(0);
                            if frame.opcode != Opcode::Sub
                                && hb.xmm_reg() == Some(work_x)
                                && ha.xmm_reg() != Some(work_x)
                            {
                                std::mem::swap(&mut ha, &mut hb);
                            }
                            if frame.opcode == Opcode::Sub
                                && hb.xmm_reg() == Some(work_x)
                                && ha.xmm_reg() != Some(work_x)
                            {
                                work_x = 0;
                            }
                            emit_load_home_into_xmm(out, work_x, ha, spill_base_slot);
                            match hb {
                                ScHome::Xmm(x) | ScHome::AliasXmm(x) => {
                                    emit_sse2_sd_rr(out, op_byte, work_x, x);
                                }
                                ScHome::Spill(s) => {
                                    emit_sse2_sd_rm_rbp(
                                        out,
                                        op_byte,
                                        work_x,
                                        sc_spill_disp(spill_base_slot, s),
                                    );
                                }
                                _ => {
                                    emit_load_home_into_xmm(out, 1, hb, spill_base_slot);
                                    emit_sse2_sd_rr(out, op_byte, work_x, 1);
                                }
                            }
                            emit_store_xmm_into_home(out, dst, work_x, spill_base_slot);
                            scratch.set_home(idx, dst)?;
                        } else {
                            let direct = if uc == 1
                                && unit_nodes.get(idx + 1).is_some_and(|nf| {
                                    matches!(
                                        nf.opcode,
                                        Opcode::LocalSet
                                            | Opcode::Return
                                            | Opcode::End
                                            | Opcode::Call
                                    )
                                }) {
                                if is_immediate_func_return(idx)
                                    && !(frame.opcode == Opcode::Sub
                                        && home_b.gpr_reg() == Some(REG_RAX))
                                {
                                    Some(ScHome::AliasGpr(REG_RAX))
                                } else if !spans_bar
                                    && eff_lu == idx.saturating_add(1)
                                    && (alloc.free_gpr_mask & (1u16 << REG_RDI)) != 0
                                    && sc_is_direct_call_arg0(
                                        unit_nodes,
                                        scratch,
                                        pending_call_args,
                                        idx,
                                        frame.opcode == Opcode::Sub
                                            && home_b.gpr_reg() == Some(REG_RDI),
                                    )
                                {
                                    Some(ScHome::AliasGpr(REG_RDI))
                                } else {
                                    direct_local_dst(unit_nodes, scratch, &local_home, idx)
                                }
                            } else {
                                None
                            };
                            let dst = direct
                                .or_else(|| {
                                    alloc.try_reuse_gpr(a_idx, idx, eff_lu, spans_bar, scratch)
                                })
                                .or_else(|| {
                                    if frame.opcode != Opcode::Sub {
                                        alloc.try_reuse_gpr(b_idx, idx, eff_lu, spans_bar, scratch)
                                    } else {
                                        None
                                    }
                                })
                                .unwrap_or_else(|| {
                                    if alloc.free_gpr_mask == 0
                                        && can_use_transient_rax(
                                            unit_nodes, scratch, idx, elem_a, uc, eff_lu, spans_bar,
                                        )
                                    {
                                        ScHome::AliasGpr(REG_RAX)
                                    } else {
                                        alloc.alloc_home(idx, elem_a, eff_lu, spans_bar, scratch)
                                    }
                                });
                            emit_sc_int_binary(
                                out,
                                frame.opcode,
                                elem_a,
                                home_a,
                                home_b,
                                dst,
                                spill_base_slot,
                            );
                            scratch.set_home(idx, dst)?;
                        }
                    }
                }
                Opcode::Div => {
                    let elem_a = scratch.node_elem(a_idx);
                    if matches!(elem_a, ElemType::I64 | ElemType::U8) {
                        // Integer division can trap (`exit(72)`), so always emit even if `uc == 0`.
                        let dst = if uc > 0 {
                            direct_local_dst(unit_nodes, scratch, &local_home, idx).unwrap_or_else(
                                || alloc.alloc_home(idx, elem_a, eff_lu, spans_bar, scratch),
                            )
                        } else {
                            ScHome::None
                        };
                        let rdx_live = (alloc.free_gpr_mask & (1u16 << REG_RDX)) == 0;
                        emit_sc_int_div_rem(
                            out,
                            elem_a == ElemType::U8,
                            false,
                            home_a,
                            home_b,
                            dst,
                            rdx_live,
                            spill_base_slot,
                        )?;
                        scratch.set_home(idx, dst)?;
                    } else if uc > 0 {
                        let dst = direct_local_dst(unit_nodes, scratch, &local_home, idx)
                            .or_else(|| alloc.try_reuse_xmm(a_idx, idx, eff_lu, spans_bar, scratch))
                            .unwrap_or_else(|| {
                                alloc.alloc_home(idx, ElemType::F64, eff_lu, spans_bar, scratch)
                            });
                        let mut work_x = dst.xmm_reg().unwrap_or(0);
                        if home_b.xmm_reg() == Some(work_x) && home_a.xmm_reg() != Some(work_x) {
                            work_x = 0;
                        }
                        emit_load_home_into_xmm(out, work_x, home_a, spill_base_slot);
                        match home_b {
                            ScHome::Xmm(x) | ScHome::AliasXmm(x) => {
                                emit_sse2_sd_rr(out, 0x5E, work_x, x);
                            }
                            ScHome::Spill(s) => {
                                emit_sse2_sd_rm_rbp(
                                    out,
                                    0x5E,
                                    work_x,
                                    sc_spill_disp(spill_base_slot, s),
                                );
                            }
                            _ => {
                                emit_load_home_into_xmm(out, 1, home_b, spill_base_slot);
                                emit_sse2_sd_rr(out, 0x5E, work_x, 1);
                            }
                        }
                        emit_store_xmm_into_home(out, dst, work_x, spill_base_slot);
                        scratch.set_home(idx, dst)?;
                    }
                }
                Opcode::Rem => {
                    let elem_a = scratch.node_elem(a_idx);
                    let dst = if uc > 0 {
                        direct_local_dst(unit_nodes, scratch, &local_home, idx).unwrap_or_else(
                            || alloc.alloc_home(idx, elem_a, eff_lu, spans_bar, scratch),
                        )
                    } else {
                        ScHome::None
                    };
                    let rdx_live = (alloc.free_gpr_mask & (1u16 << REG_RDX)) == 0;
                    emit_sc_int_div_rem(
                        out,
                        elem_a == ElemType::U8,
                        true,
                        home_a,
                        home_b,
                        dst,
                        rdx_live,
                        spill_base_slot,
                    )?;
                    scratch.set_home(idx, dst)?;
                }
                Opcode::BitAnd
                | Opcode::BitOr
                | Opcode::BitXor
                | Opcode::MaskAnd
                | Opcode::MaskOr => {
                    if uc > 0 {
                        let elem = scratch.node_elem(idx);
                        let direct = if uc == 1
                            && unit_nodes.get(idx + 1).is_some_and(|nf| {
                                matches!(
                                    nf.opcode,
                                    Opcode::LocalSet | Opcode::Return | Opcode::End | Opcode::Call
                                )
                            }) {
                            if is_immediate_func_return(idx) {
                                Some(ScHome::AliasGpr(REG_RAX))
                            } else if matches!(
                                frame.opcode,
                                Opcode::BitAnd | Opcode::BitOr | Opcode::BitXor
                            ) && !spans_bar
                                && eff_lu == idx.saturating_add(1)
                                && (alloc.free_gpr_mask & (1u16 << REG_RDI)) != 0
                                && sc_is_direct_call_arg0(
                                    unit_nodes,
                                    scratch,
                                    pending_call_args,
                                    idx,
                                    false,
                                )
                            {
                                Some(ScHome::AliasGpr(REG_RDI))
                            } else {
                                direct_local_dst(unit_nodes, scratch, &local_home, idx)
                            }
                        } else {
                            None
                        };
                        let dst = direct
                            .or_else(|| alloc.try_reuse_gpr(a_idx, idx, eff_lu, spans_bar, scratch))
                            .or_else(|| alloc.try_reuse_gpr(b_idx, idx, eff_lu, spans_bar, scratch))
                            .unwrap_or_else(|| {
                                if alloc.free_gpr_mask == 0
                                    && can_use_transient_rax(
                                        unit_nodes, scratch, idx, elem, uc, eff_lu, spans_bar,
                                    )
                                {
                                    ScHome::AliasGpr(REG_RAX)
                                } else {
                                    alloc.alloc_home(idx, elem, eff_lu, spans_bar, scratch)
                                }
                            });
                        emit_sc_int_binary(
                            out,
                            frame.opcode,
                            elem,
                            home_a,
                            home_b,
                            dst,
                            spill_base_slot,
                        );
                        scratch.set_home(idx, dst)?;
                    }
                }
                Opcode::Shl | Opcode::ShrU | Opcode::ShrS => {
                    if uc > 0 {
                        let elem_a = scratch.node_elem(a_idx);
                        let dst = direct_local_dst(unit_nodes, scratch, &local_home, idx)
                            .or_else(|| alloc.try_reuse_gpr(a_idx, idx, eff_lu, spans_bar, scratch))
                            .unwrap_or_else(|| {
                                if alloc.free_gpr_mask == 0
                                    && can_use_transient_rax(
                                        unit_nodes, scratch, idx, elem_a, uc, eff_lu, spans_bar,
                                    )
                                {
                                    ScHome::AliasGpr(REG_RAX)
                                } else {
                                    alloc.alloc_home(idx, elem_a, eff_lu, spans_bar, scratch)
                                }
                            });
                        let rcx_live = (alloc.free_gpr_mask & (1u16 << REG_RCX)) == 0;
                        emit_sc_shift(
                            out,
                            frame.opcode,
                            elem_a,
                            home_a,
                            home_b,
                            dst,
                            rcx_live,
                            spill_base_slot,
                        );
                        scratch.set_home(idx, dst)?;
                    }
                }
                Opcode::MaskNot => {
                    if uc > 0 && !scratch.is_node_fused_out(idx) {
                        let dst = direct_local_dst(unit_nodes, scratch, &local_home, idx)
                            .or_else(|| alloc.try_reuse_gpr(a_idx, idx, eff_lu, spans_bar, scratch))
                            .unwrap_or_else(|| {
                                alloc.alloc_home(
                                    idx,
                                    ElemType::BoolMask,
                                    eff_lu,
                                    spans_bar,
                                    scratch,
                                )
                            });
                        let dst_r = dst.gpr_reg().unwrap_or(REG_RAX);
                        emit_load_home_into_gpr(out, dst_r, home_a, spill_base_slot);
                        emit_alu32_ri(out, 6, dst_r, 1);
                        emit_store_gpr_into_home(out, dst, dst_r, spill_base_slot);
                        scratch.set_home(idx, dst)?;
                    }
                }
                Opcode::Cast => {
                    let src_elem = scratch.node_elem(a_idx);
                    let dst_elem = frame.type_lane.elem;
                    // Fold `Cast(ConstI64(v), U8)` directly into `ScHome::ConstU8` (zero instructions).
                    if src_elem == ElemType::I64 && dst_elem == ElemType::U8 {
                        if let ScHome::ConstI64(v) = home_a {
                            scratch.set_home(
                                idx,
                                ScHome::ConstU8(u8::try_from(v & 0xFF).unwrap_or(0)),
                            )?;
                            alloc.expire_at(idx, scratch);
                            continue;
                        }
                    }
                    let can_trap = src_elem == ElemType::F64
                        && matches!(dst_elem, ElemType::I64 | ElemType::U8);
                    if uc > 0 || can_trap {
                        let dst = if uc > 0 {
                            direct_local_dst(unit_nodes, scratch, &local_home, idx)
                                .or_else(|| {
                                    if dst_elem != ElemType::F64 && src_elem != ElemType::F64 {
                                        alloc.try_reuse_gpr(a_idx, idx, eff_lu, spans_bar, scratch)
                                    } else {
                                        None
                                    }
                                })
                                .unwrap_or_else(|| {
                                    alloc.alloc_home(idx, dst_elem, eff_lu, spans_bar, scratch)
                                })
                        } else {
                            ScHome::None
                        };
                        emit_sc_cast(out, src_elem, dst_elem, home_a, dst, spill_base_slot)?;
                        scratch.set_home(idx, dst)?;
                    }
                }
                Opcode::Min | Opcode::Max => {
                    if uc > 0 {
                        let dst = direct_local_dst(unit_nodes, scratch, &local_home, idx)
                            .or_else(|| alloc.try_reuse_xmm(a_idx, idx, eff_lu, spans_bar, scratch))
                            .unwrap_or_else(|| {
                                alloc.alloc_home(idx, ElemType::F64, eff_lu, spans_bar, scratch)
                            });
                        let op_byte = if frame.opcode == Opcode::Min {
                            0x5D
                        } else {
                            0x5F
                        };
                        let mut work_x = dst.xmm_reg().unwrap_or(0);
                        if home_b.xmm_reg() == Some(work_x) && home_a.xmm_reg() != Some(work_x) {
                            work_x = 0;
                        }
                        emit_load_home_into_xmm(out, work_x, home_a, spill_base_slot);
                        match home_b {
                            ScHome::Xmm(x) | ScHome::AliasXmm(x) => {
                                emit_sse2_sd_rr(out, op_byte, work_x, x);
                            }
                            ScHome::Spill(s) => {
                                emit_sse2_sd_rm_rbp(
                                    out,
                                    op_byte,
                                    work_x,
                                    sc_spill_disp(spill_base_slot, s),
                                );
                            }
                            _ => {
                                emit_load_home_into_xmm(out, 1, home_b, spill_base_slot);
                                emit_sse2_sd_rr(out, op_byte, work_x, 1);
                            }
                        }
                        emit_store_xmm_into_home(out, dst, work_x, spill_base_slot);
                        scratch.set_home(idx, dst)?;
                    }
                }
                Opcode::Fma => {
                    if uc > 0 {
                        let (in_b, in_c) = frame.decode_fma_bc();
                        let hb_fma = scratch.get_home(in_b as usize, unit_nodes);
                        let hc_fma = scratch.get_home(in_c as usize, unit_nodes);
                        let dst = direct_local_dst(unit_nodes, scratch, &local_home, idx)
                            .or_else(|| alloc.try_reuse_xmm(a_idx, idx, eff_lu, spans_bar, scratch))
                            .unwrap_or_else(|| {
                                alloc.alloc_home(idx, ElemType::F64, eff_lu, spans_bar, scratch)
                            });
                        let mut work_x = dst.xmm_reg().unwrap_or(0);
                        if (hb_fma.xmm_reg() == Some(work_x) || hc_fma.xmm_reg() == Some(work_x))
                            && home_a.xmm_reg() != Some(work_x)
                        {
                            work_x = 0;
                        }
                        emit_load_home_into_xmm(out, work_x, home_a, spill_base_slot);
                        let reg_b = if let Some(xb) = hb_fma.xmm_reg() {
                            xb
                        } else {
                            emit_load_home_into_xmm(out, 1, hb_fma, spill_base_slot);
                            1
                        };
                        match hc_fma {
                            ScHome::Xmm(xc) | ScHome::AliasXmm(xc) => {
                                emit_vex_fma213_xmm_rr(out, work_x, reg_b, xc);
                            }
                            ScHome::Spill(s) => {
                                emit_vex_fma213_xmm_rm_rbp(
                                    out,
                                    work_x,
                                    reg_b,
                                    sc_spill_disp(spill_base_slot, s),
                                );
                            }
                            _ => {
                                if reg_b == 1 {
                                    emit_load_home_into_xmm(out, 0, home_a, spill_base_slot);
                                    emit_load_home_into_xmm(out, 1, hb_fma, spill_base_slot);
                                    if let ScHome::ConstF64(bits) = hc_fma {
                                        emit_mov_gpr_imm64(out, REG_RAX, bits);
                                    } else {
                                        emit_load_home_into_gpr(
                                            out,
                                            REG_RAX,
                                            hc_fma,
                                            spill_base_slot,
                                        );
                                    }
                                    emit_push_gpr(out, REG_RAX);
                                    // vfmadd213sd xmm0, xmm1, [rsp]
                                    out.extend_from_slice(&[0xC4, 0xE2, 0xF1, 0xA9, 0x04, 0x24]);
                                    out.extend_from_slice(&[0x48, 0x83, 0xC4, 0x08]); // add rsp, 8
                                    work_x = 0;
                                } else {
                                    emit_load_home_into_xmm(out, 1, hc_fma, spill_base_slot);
                                    emit_vex_fma213_xmm_rr(out, work_x, reg_b, 1);
                                }
                            }
                        }
                        emit_store_xmm_into_home(out, dst, work_x, spill_base_slot);
                        scratch.set_home(idx, dst)?;
                    }
                }
                Opcode::Abs => {
                    if uc > 0 {
                        let dst = direct_local_dst(unit_nodes, scratch, &local_home, idx)
                            .or_else(|| alloc.try_reuse_xmm(a_idx, idx, eff_lu, spans_bar, scratch))
                            .unwrap_or_else(|| {
                                alloc.alloc_home(idx, ElemType::F64, eff_lu, spans_bar, scratch)
                            });
                        emit_load_home_into_gpr(out, REG_RAX, home_a, spill_base_slot);
                        out.extend_from_slice(&[0x48, 0x0F, 0xBA, 0xF0, 0x3F]); // btr rax, 63
                        emit_store_gpr_into_home(out, dst, REG_RAX, spill_base_slot);
                        scratch.set_home(idx, dst)?;
                    }
                }
                Opcode::Sqrt => {
                    if uc > 0 {
                        let dst = direct_local_dst(unit_nodes, scratch, &local_home, idx)
                            .or_else(|| alloc.try_reuse_xmm(a_idx, idx, eff_lu, spans_bar, scratch))
                            .unwrap_or_else(|| {
                                alloc.alloc_home(idx, ElemType::F64, eff_lu, spans_bar, scratch)
                            });
                        let dst_x = dst.xmm_reg().unwrap_or(0);
                        match home_a {
                            ScHome::Xmm(xa) | ScHome::AliasXmm(xa) => {
                                emit_sse2_sd_rr(out, 0x51, dst_x, xa);
                            }
                            ScHome::Spill(s) => {
                                emit_sse2_sd_rm_rbp(
                                    out,
                                    0x51,
                                    dst_x,
                                    sc_spill_disp(spill_base_slot, s),
                                );
                            }
                            _ => {
                                emit_load_home_into_xmm(out, dst_x, home_a, spill_base_slot);
                                emit_sse2_sd_rr(out, 0x51, dst_x, dst_x);
                            }
                        }
                        emit_store_xmm_into_home(out, dst, dst_x, spill_base_slot);
                        scratch.set_home(idx, dst)?;
                    }
                }
                Opcode::Floor | Opcode::Ceil => {
                    if uc > 0 {
                        let dst = direct_local_dst(unit_nodes, scratch, &local_home, idx)
                            .or_else(|| alloc.try_reuse_xmm(a_idx, idx, eff_lu, spans_bar, scratch))
                            .unwrap_or_else(|| {
                                alloc.alloc_home(idx, ElemType::F64, eff_lu, spans_bar, scratch)
                            });
                        let mode = if frame.opcode == Opcode::Floor {
                            0x09
                        } else {
                            0x0A
                        };
                        let dst_x = dst.xmm_reg().unwrap_or(0);
                        if let Some(xa) = home_a.xmm_reg() {
                            emit_roundsd_rr(out, dst_x, xa, mode);
                        } else {
                            emit_load_home_into_xmm(out, dst_x, home_a, spill_base_slot);
                            emit_roundsd_rr(out, dst_x, dst_x, mode);
                        }
                        emit_store_xmm_into_home(out, dst, dst_x, spill_base_slot);
                        scratch.set_home(idx, dst)?;
                    }
                }
                Opcode::Ln | Opcode::Exp => {
                    if uc > 0 {
                        let dst = direct_local_dst(unit_nodes, scratch, &local_home, idx)
                            .or_else(|| alloc.try_reuse_xmm(a_idx, idx, eff_lu, spans_bar, scratch))
                            .unwrap_or_else(|| {
                                alloc.alloc_home(idx, ElemType::F64, eff_lu, spans_bar, scratch)
                            });
                        let src_disp = if let ScHome::Spill(s) = home_a {
                            sc_spill_disp(spill_base_slot, s)
                        } else {
                            emit_load_home_into_xmm(out, 0, home_a, spill_base_slot);
                            emit_store_rbp_xmm(out, x87_scratch_disp, 0);
                            x87_scratch_disp
                        };
                        let dst_disp = if let ScHome::Spill(s) = dst {
                            sc_spill_disp(spill_base_slot, s)
                        } else {
                            x87_scratch_disp
                        };
                        if frame.opcode == Opcode::Ln {
                            emit_x87_ln_slot(out, src_disp, dst_disp);
                        } else {
                            emit_x87_exp_slot(out, src_disp, dst_disp);
                        }
                        if let Some(dx) = dst.xmm_reg() {
                            emit_load_xmm_rbp(out, dx, x87_scratch_disp);
                        }
                        scratch.set_home(idx, dst)?;
                    }
                }
                Opcode::CmpGt | Opcode::CmpLt | Opcode::CmpEq | Opcode::CmpLtU => {
                    if uc > 0 && !scratch.is_node_fused_out(idx) {
                        let elem_a = scratch.node_elem(a_idx);
                        let dst = direct_local_dst(unit_nodes, scratch, &local_home, idx)
                            .unwrap_or_else(|| {
                                alloc.alloc_home(
                                    idx,
                                    ElemType::BoolMask,
                                    eff_lu,
                                    spans_bar,
                                    scratch,
                                )
                            });
                        let dst_r = dst.gpr_reg().unwrap_or(REG_RAX);
                        if elem_a == ElemType::I64 || elem_a == ElemType::U8 {
                            let jcc = emit_sc_int_cmp(
                                out,
                                frame.opcode,
                                elem_a,
                                home_a,
                                home_b,
                                spill_base_slot,
                            );
                            let setcc = jcc.saturating_add(0x10); // 0x8x -> 0x9x (`setcc`)
                            out.extend_from_slice(&[
                                sc_rex(false, 0, 0, dst_r),
                                0x0F,
                                setcc,
                                0xC0 | (dst_r & 7),
                            ]);
                            emit_movzx_gpr32_gpr8(out, dst_r, dst_r);
                        } else {
                            match frame.opcode {
                                Opcode::CmpGt => {
                                    emit_load_home_into_xmm(out, 0, home_b, spill_base_slot);
                                    emit_load_home_into_xmm(out, 1, home_a, spill_base_slot);
                                    out.extend_from_slice(&[0xF2, 0x0F, 0xC2, 0xC1, 0x01]);
                                }
                                Opcode::CmpLt => {
                                    emit_load_home_into_xmm(out, 0, home_a, spill_base_slot);
                                    emit_load_home_into_xmm(out, 1, home_b, spill_base_slot);
                                    out.extend_from_slice(&[0xF2, 0x0F, 0xC2, 0xC1, 0x01]);
                                }
                                _ => {
                                    emit_load_home_into_xmm(out, 0, home_a, spill_base_slot);
                                    emit_load_home_into_xmm(out, 1, home_b, spill_base_slot);
                                    out.extend_from_slice(&[0xF2, 0x0F, 0xC2, 0xC1, 0x00]);
                                }
                            }
                            emit_movq_gpr_xmm(out, dst_r, 0);
                            emit_alu32_ri(out, 4, dst_r, 1);
                        }
                        emit_store_gpr_into_home(out, dst, dst_r, spill_base_slot);
                        scratch.set_home(idx, dst)?;
                    }
                }
                Opcode::SelectZero => {
                    if uc > 0 {
                        let el_b = scratch.node_elem(b_idx);
                        let dst = direct_local_dst(unit_nodes, scratch, &local_home, idx)
                            .unwrap_or_else(|| {
                                alloc.alloc_home(idx, el_b, eff_lu, spans_bar, scratch)
                            });
                        emit_load_home_into_gpr(out, REG_RAX, home_a, spill_base_slot);
                        out.extend_from_slice(&[0x48, 0xF7, 0xD8]); // neg rax
                        match home_b {
                            ScHome::Gpr(r) | ScHome::AliasGpr(r) => {
                                emit_alu64_rr(out, 0x23, REG_RAX, r);
                            }
                            ScHome::Spill(s) => {
                                emit_alu64_rm_rbp(
                                    out,
                                    0x23,
                                    REG_RAX,
                                    sc_spill_disp(spill_base_slot, s),
                                );
                            }
                            _ => {
                                emit_load_home_into_gpr(out, REG_R11, home_b, spill_base_slot);
                                emit_alu64_rr(out, 0x23, REG_RAX, REG_R11);
                            }
                        }
                        emit_store_gpr_into_home(out, dst, REG_RAX, spill_base_slot);
                        scratch.set_home(idx, dst)?;
                    }
                }
                Opcode::RingEnqueue => {
                    if uc > 0 {
                        let el_a = scratch.node_elem(a_idx);
                        let dst = alloc.alloc_home(idx, el_a, eff_lu, spans_bar, scratch);
                        emit_move_home_to_home(out, dst, home_a, spill_base_slot);
                        scratch.set_home(idx, dst)?;
                    }
                }
                Opcode::AssertContract => {
                    let el_a = scratch.node_elem(a_idx);
                    let dst = if uc > 0 {
                        alloc.alloc_home(idx, el_a, eff_lu, spans_bar, scratch)
                    } else {
                        ScHome::None
                    };
                    if el_a == ElemType::F64 {
                        emit_load_home_into_gpr(out, REG_RAX, home_a, spill_base_slot);
                        emit_store_gpr_into_home(out, dst, REG_RAX, spill_base_slot);
                        emit_movabs_reg(out, REG_R11, 0x7FF0_0000_0000_0000);
                        out.extend_from_slice(&[0x4C, 0x21, 0xD8]); // and rax, r11
                        out.extend_from_slice(&[0x4C, 0x39, 0xD8]); // cmp rax, r11
                        out.extend_from_slice(&[0x75, 0x0C]); // jne +12
                        emit_sys_exit(out, AOT_EXIT_CONTRACT_FAILED as u32);
                    } else {
                        emit_move_home_to_home(out, dst, home_a, spill_base_slot);
                    }
                    scratch.set_home(idx, dst)?;
                }
                Opcode::Block => {
                    let hdr_info = scratch.nodes.get(idx).copied();
                    let end_idx = hdr_info.map_or(0, |n| n.aux as usize);
                    if hdr_info.is_some_and(|n| (n.elem_flags & FLAG_SCOPE_HAS_RESULT) != 0) {
                        let end_uc = scratch.nodes.get(end_idx).map_or(0, |n| n.use_count());
                        if end_uc > 0 {
                            let end_el = scratch.node_elem(end_idx);
                            let end_lu = scratch.eff_last_use(end_idx);
                            let end_spans = scratch.spans_barrier(end_idx, end_lu);
                            let res_home =
                                alloc.alloc_home(end_idx, end_el, end_lu, end_spans, scratch);
                            scratch.set_home(end_idx, res_home)?;
                        }
                    }
                    scratch.ctrl_stack.push(AotCtrlFrame {
                        kind: AotCtrlKind::Block {
                            end_node_idx: end_idx,
                        },
                        end_patches: Vec::new(),
                        table_patches: Vec::new(),
                    });
                }
                Opcode::Loop => {
                    let end_idx = scratch.nodes.get(idx).map_or(0, |n| n.aux as usize);
                    let bounded = if frame.proof_idx > 0 {
                        let proof_count = u32::try_from(program.proofs.len()).unwrap_or(u32::MAX);
                        let (proof_base, window_len) = cur_sig
                            .and_then(|s| {
                                tables
                                    .func_proof_windows
                                    .get(usize::from(s.func_id))
                                    .copied()
                            })
                            .unwrap_or((0, proof_count.min(255)));
                        let proof_table_idx = resolve_func_proof_table_index(
                            proof_base,
                            window_len,
                            proof_count,
                            frame.proof_idx,
                        )
                        .ok_or(AotError::UnsupportedGraph("missing LoopBound proof"))?;
                        let proof = program
                            .proofs
                            .get(proof_table_idx)
                            .ok_or(AotError::UnsupportedGraph("missing LoopBound proof"))?;
                        let fuel_spans = scratch.spans_barrier(idx, end_idx);
                        let fuel_home =
                            alloc.alloc_home(idx, ElemType::I64, end_idx, fuel_spans, scratch);
                        match fuel_home {
                            ScHome::Gpr(r) | ScHome::AliasGpr(r) => {
                                emit_mov_gpr_imm64(out, r, u64::from(proof.bound_hi));
                            }
                            ScHome::Spill(s) => {
                                emit_mov_gpr_imm64(out, REG_RAX, u64::from(proof.bound_hi));
                                emit_store_rbp_gpr(out, sc_spill_disp(spill_base_slot, s), REG_RAX);
                            }
                            _ => {}
                        }
                        scratch.set_home(idx, fuel_home)?;
                        true
                    } else {
                        false
                    };
                    let body_start_offset = out.len();
                    scratch.ctrl_stack.push(AotCtrlFrame {
                        kind: AotCtrlKind::Loop {
                            body_start_offset,
                            loop_node_idx: idx,
                            bounded,
                        },
                        end_patches: Vec::new(),
                        table_patches: Vec::new(),
                    });
                }
                Opcode::If => {
                    let hdr_info = scratch.nodes.get(idx).copied();
                    let end_idx = hdr_info.map_or(0, |n| n.aux as usize);
                    if hdr_info.is_some_and(|n| (n.elem_flags & FLAG_SCOPE_HAS_RESULT) != 0) {
                        let end_uc = scratch.nodes.get(end_idx).map_or(0, |n| n.use_count());
                        if end_uc > 0 {
                            let end_el = scratch.node_elem(end_idx);
                            let end_lu = scratch.eff_last_use(end_idx);
                            let end_spans = scratch.spans_barrier(end_idx, end_lu);
                            let res_home =
                                alloc.alloc_home(end_idx, end_el, end_lu, end_spans, scratch);
                            scratch.set_home(end_idx, res_home)?;
                        }
                    }
                    let jcc_false = if let Some((cmp_idx, inverted)) = scratch.is_branch_fused(idx)
                    {
                        let cf = unit_nodes
                            .get(cmp_idx)
                            .ok_or(AotError::UnsupportedGraph("missing fused cmp node"))?;
                        let ca_home = scratch.get_home(cf.in_a as usize, unit_nodes);
                        let cb_home = scratch.get_home(cf.in_b as usize, unit_nodes);
                        let cel = scratch.node_elem(cf.in_a as usize);
                        let true_cc =
                            emit_sc_int_cmp(out, cf.opcode, cel, ca_home, cb_home, spill_base_slot);
                        if inverted {
                            true_cc
                        } else {
                            true_cc ^ 1
                        }
                    } else {
                        if let Some(r) = home_a.gpr_reg() {
                            out.extend_from_slice(&[
                                sc_rex(true, r, 0, r),
                                0x85,
                                0xC0 | ((r & 7) << 3) | (r & 7),
                            ]);
                        } else {
                            emit_load_home_into_gpr(out, REG_RAX, home_a, spill_base_slot);
                            out.extend_from_slice(&[0x48, 0x85, 0xC0]);
                        }
                        0x84 // jz
                    };
                    out.extend_from_slice(&[0x0F, jcc_false, 0x00, 0x00, 0x00, 0x00]);
                    let false_jump_patch = out.len() - 4;
                    scratch.ctrl_stack.push(AotCtrlFrame {
                        kind: AotCtrlKind::If {
                            end_node_idx: end_idx,
                            false_jump_patch,
                            else_end_patch: None,
                        },
                        end_patches: Vec::new(),
                        table_patches: Vec::new(),
                    });
                }
                Opcode::Else => {
                    let (end_node_idx, false_jump_patch) = {
                        let top = scratch
                            .ctrl_stack
                            .last()
                            .ok_or(AotError::UnsupportedGraph("Else without open If"))?;
                        let AotCtrlKind::If {
                            end_node_idx,
                            false_jump_patch,
                            ..
                        } = top.kind
                        else {
                            return Err(AotError::UnsupportedGraph("Else without matching If"));
                        };
                        (end_node_idx, false_jump_patch)
                    };
                    if frame.in_b != 0 {
                        let res_home = scratch.get_home(end_node_idx, unit_nodes);
                        emit_move_home_to_home(out, res_home, home_a, spill_base_slot);
                    }
                    out.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]);
                    let end_patch = out.len() - 4;
                    let else_body_pos = out.len();
                    patch_rel32(out, false_jump_patch, else_body_pos)?;
                    if let Some(top) = scratch.ctrl_stack.last_mut() {
                        if let AotCtrlKind::If {
                            ref mut else_end_patch,
                            ..
                        } = top.kind
                        {
                            *else_end_patch = Some(end_patch);
                        }
                    }
                }
                Opcode::End => {
                    if let Some(popped) = scratch.ctrl_stack.pop() {
                        match popped.kind {
                            AotCtrlKind::Block { end_node_idx } => {
                                if frame.in_b != 0 {
                                    let res_home = scratch.get_home(end_node_idx, unit_nodes);
                                    emit_move_home_to_home(out, res_home, home_a, spill_base_slot);
                                }
                                let end_pos = out.len();
                                for p in popped.end_patches {
                                    patch_rel32(out, p, end_pos)?;
                                }
                                for (slot_pos, table_base) in popped.table_patches {
                                    patch_table_rel32(out, slot_pos, table_base, end_pos)?;
                                }
                            }
                            AotCtrlKind::Loop { .. } => {
                                let end_pos = out.len();
                                for p in popped.end_patches {
                                    patch_rel32(out, p, end_pos)?;
                                }
                                for (slot_pos, table_base) in popped.table_patches {
                                    patch_table_rel32(out, slot_pos, table_base, end_pos)?;
                                }
                            }
                            AotCtrlKind::If {
                                end_node_idx,
                                false_jump_patch,
                                else_end_patch,
                            } => {
                                if let Some(ep) = else_end_patch {
                                    if frame.in_b != 0 {
                                        let res_home = scratch.get_home(end_node_idx, unit_nodes);
                                        emit_move_home_to_home(
                                            out,
                                            res_home,
                                            home_a,
                                            spill_base_slot,
                                        );
                                    }
                                    let join_pos = out.len();
                                    patch_rel32(out, ep, join_pos)?;
                                    for p in popped.end_patches {
                                        patch_rel32(out, p, join_pos)?;
                                    }
                                    for (slot_pos, table_base) in popped.table_patches {
                                        patch_table_rel32(out, slot_pos, table_base, join_pos)?;
                                    }
                                } else {
                                    let end_pos = out.len();
                                    patch_rel32(out, false_jump_patch, end_pos)?;
                                    for p in popped.end_patches {
                                        patch_rel32(out, p, end_pos)?;
                                    }
                                    for (slot_pos, table_base) in popped.table_patches {
                                        patch_table_rel32(out, slot_pos, table_base, end_pos)?;
                                    }
                                }
                            }
                        }
                    } else if func_mode {
                        // End of `Func`: emit return value move and epilogue into `out`.
                        if frame.in_b != 0 {
                            emit_load_home_into_gpr(out, REG_RAX, home_a, spill_base_slot);
                        }
                        let epilogue_pos = out.len();
                        for p in scratch.epilogue_patches.drain(..) {
                            patch_rel32(out, p, epilogue_pos)?;
                        }
                        let total_slots = spill_base_slot.saturating_add(alloc.next_spill_slot);
                        let frame_bytes = total_slots.saturating_mul(8);
                        let saved_mask = alloc.used_callee_saved_mask;
                        if frame_bytes > 0 {
                            out.extend_from_slice(&[0x48, 0x89, 0xEC, 0x5D]); // mov rsp, rbp; pop rbp
                        }
                        for &reg in SC_CALLEE_SAVED_GPRS.iter().rev() {
                            if (saved_mask & (1u16 << reg)) != 0 {
                                emit_pop_gpr(out, reg);
                            }
                        }
                        // add r14, imm32(budget_delta_u32); ret
                        out.extend_from_slice(&[0x49, 0x81, 0xC6]);
                        out.extend_from_slice(&budget_delta_u32.to_le_bytes());
                        out.push(0xC3);
                    } else {
                        return Err(AotError::UnsupportedGraph("End without open block"));
                    }
                }
                Opcode::Br => {
                    let depth = frame.in_a as usize;
                    let pos = scratch
                        .ctrl_stack
                        .len()
                        .checked_sub(1 + depth)
                        .ok_or(AotError::UnsupportedGraph("Br depth overflow"))?;
                    let target = scratch
                        .ctrl_stack
                        .get_mut(pos)
                        .ok_or(AotError::UnsupportedGraph("Br target missing"))?;
                    match target.kind {
                        AotCtrlKind::Loop {
                            body_start_offset,
                            loop_node_idx,
                            bounded,
                        } => {
                            let fuel_home = scratch.get_home(loop_node_idx, unit_nodes);
                            emit_loop_backedge_jump(
                                out,
                                body_start_offset,
                                fuel_home,
                                spill_base_slot,
                                bounded,
                            )?;
                        }
                        AotCtrlKind::Block { .. } | AotCtrlKind::If { .. } => {
                            out.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]);
                            target.end_patches.push(out.len() - 4);
                        }
                    }
                }
                Opcode::BrIf => {
                    let depth = frame.in_b as usize;
                    let pos = scratch
                        .ctrl_stack
                        .len()
                        .checked_sub(1 + depth)
                        .ok_or(AotError::UnsupportedGraph("BrIf depth overflow"))?;
                    let jcc_true = if let Some((cmp_idx, inverted)) = scratch.is_branch_fused(idx) {
                        let cf = unit_nodes
                            .get(cmp_idx)
                            .ok_or(AotError::UnsupportedGraph("missing fused cmp node"))?;
                        let ca_home = scratch.get_home(cf.in_a as usize, unit_nodes);
                        let cb_home = scratch.get_home(cf.in_b as usize, unit_nodes);
                        let cel = scratch.node_elem(cf.in_a as usize);
                        let cc =
                            emit_sc_int_cmp(out, cf.opcode, cel, ca_home, cb_home, spill_base_slot);
                        if inverted {
                            cc ^ 1
                        } else {
                            cc
                        }
                    } else {
                        if let Some(r) = home_a.gpr_reg() {
                            out.extend_from_slice(&[
                                sc_rex(true, r, 0, r),
                                0x85,
                                0xC0 | ((r & 7) << 3) | (r & 7),
                            ]);
                        } else {
                            emit_load_home_into_gpr(out, REG_RAX, home_a, spill_base_slot);
                            out.extend_from_slice(&[0x48, 0x85, 0xC0]);
                        }
                        0x85 // jnz
                    };

                    let target_kind = match scratch.ctrl_stack.get(pos).map(|f| &f.kind) {
                        Some(AotCtrlKind::Loop {
                            body_start_offset,
                            loop_node_idx,
                            bounded,
                        }) => Some((*body_start_offset, *loop_node_idx, *bounded)),
                        Some(AotCtrlKind::Block { .. } | AotCtrlKind::If { .. }) => None,
                        None => return Err(AotError::UnsupportedGraph("BrIf target missing")),
                    };
                    if let Some((body_start_offset, loop_node_idx, bounded)) = target_kind {
                        if bounded {
                            out.extend_from_slice(&[0x0F, jcc_true ^ 1, 0x00, 0x00, 0x00, 0x00]);
                            let skip_patch = out.len() - 4;
                            let fuel_home = scratch.get_home(loop_node_idx, unit_nodes);
                            emit_loop_backedge_jump(
                                out,
                                body_start_offset,
                                fuel_home,
                                spill_base_slot,
                                true,
                            )?;
                            let after_pos = out.len();
                            patch_rel32(out, skip_patch, after_pos)?;
                        } else {
                            out.extend_from_slice(&[0x0F, jcc_true, 0x00, 0x00, 0x00, 0x00]);
                            let patch_pos = out.len() - 4;
                            patch_rel32(out, patch_pos, body_start_offset)?;
                        }
                    } else if let Some(target) = scratch.ctrl_stack.get_mut(pos) {
                        out.extend_from_slice(&[0x0F, jcc_true, 0x00, 0x00, 0x00, 0x00]);
                        target.end_patches.push(out.len() - 4);
                    }
                }
                Opcode::BrTable => {
                    let br_table_id = frame.in_b as usize;
                    let spec = tables
                        .br_tables
                        .get(br_table_id)
                        .ok_or(AotError::UnsupportedGraph("unknown BrTable id"))?;
                    let sel_elem = scratch.node_elem(a_idx);
                    if sel_elem == ElemType::U8 {
                        if let Some(r) = home_a.gpr_reg() {
                            emit_movzx_gpr32_gpr8(out, REG_RAX, r);
                        } else {
                            emit_load_home_into_gpr(out, REG_RAX, home_a, spill_base_slot);
                            emit_movzx_gpr32_gpr8(out, REG_RAX, REG_RAX);
                        }
                    } else {
                        emit_load_home_into_gpr(out, REG_RAX, home_a, spill_base_slot);
                    }

                    let case_count = spec.case_depths.len();
                    let case_count_i32 = i32::try_from(case_count)
                        .map_err(|_e| AotError::UnsupportedGraph("BrTable case count overflow"))?;
                    if let Ok(c8) = i8::try_from(case_count_i32) {
                        out.extend_from_slice(&[0x48, 0x83, 0xF8, c8 as u8]); // cmp rax, imm8
                    } else {
                        out.extend_from_slice(&[0x48, 0x3D]); // cmp rax, imm32
                        out.extend_from_slice(&case_count_i32.to_le_bytes());
                    }

                    // Range guard: if (rax as u64) >= case_count -> jump to default target.
                    let def_pos = scratch
                        .ctrl_stack
                        .len()
                        .checked_sub(1 + spec.default_depth)
                        .ok_or(AotError::UnsupportedGraph("BrTable default depth overflow"))?;
                    out.extend_from_slice(&[0x0F, 0x83, 0x00, 0x00, 0x00, 0x00]); // jae default
                    let def_patch = out.len() - 4;
                    let def_target = scratch
                        .ctrl_stack
                        .get_mut(def_pos)
                        .ok_or(AotError::UnsupportedGraph("BrTable default target missing"))?;
                    match def_target.kind {
                        AotCtrlKind::Loop {
                            body_start_offset, ..
                        } => {
                            patch_rel32(out, def_patch, body_start_offset)?;
                        }
                        AotCtrlKind::Block { .. } | AotCtrlKind::If { .. } => {
                            def_target.end_patches.push(def_patch);
                        }
                    }

                    // O(1) inline PC-relative i32 displacement jump table right after `jmp r11`:
                    //   lea r11, [rip + 10]             ; 7 bytes -> table_base
                    //   movsxd rax, dword [r11 + rax*4] ; 4 bytes
                    //   add r11, rax                    ; 3 bytes
                    //   jmp r11                         ; 3 bytes
                    out.extend_from_slice(&[0x4C, 0x8D, 0x1D, 0x0A, 0x00, 0x00, 0x00]);
                    out.extend_from_slice(&[0x49, 0x63, 0x04, 0x83]);
                    out.extend_from_slice(&[0x49, 0x01, 0xC3]);
                    out.extend_from_slice(&[0x41, 0xFF, 0xE3]);
                    let table_base = out.len();

                    for &depth in &spec.case_depths {
                        let slot_pos = out.len();
                        out.extend_from_slice(&[0x00, 0x00, 0x00, 0x00]);
                        let pos = scratch
                            .ctrl_stack
                            .len()
                            .checked_sub(1 + depth)
                            .ok_or(AotError::UnsupportedGraph("BrTable case depth overflow"))?;
                        let target = scratch
                            .ctrl_stack
                            .get_mut(pos)
                            .ok_or(AotError::UnsupportedGraph("BrTable case target missing"))?;
                        match target.kind {
                            AotCtrlKind::Loop {
                                body_start_offset, ..
                            } => {
                                patch_table_rel32(out, slot_pos, table_base, body_start_offset)?;
                            }
                            AotCtrlKind::Block { .. } | AotCtrlKind::If { .. } => {
                                target.table_patches.push((slot_pos, table_base));
                            }
                        }
                    }
                }
                Opcode::ConstDataLen => {
                    if uc > 0 {
                        let seg =
                            tables.const_segs.get(frame.in_a as usize).copied().ok_or(
                                AotError::UnsupportedGraph("unknown ConstDataLen segment"),
                            )?;
                        let dst = direct_local_dst(unit_nodes, scratch, &local_home, idx)
                            .unwrap_or_else(|| {
                                alloc.alloc_home(idx, ElemType::I64, eff_lu, spans_bar, scratch)
                            });
                        let dst_r = dst.gpr_reg().unwrap_or(REG_RAX);
                        emit_mov_gpr_imm64(out, dst_r, u64::from(seg.len));
                        emit_store_gpr_into_home(out, dst, dst_r, spill_base_slot);
                        scratch.set_home(idx, dst)?;
                    }
                }
                Opcode::ConstDataLoad => {
                    let seg = tables
                        .const_segs
                        .get(frame.in_a as usize)
                        .copied()
                        .ok_or(AotError::UnsupportedGraph("unknown ConstDataLoad segment"))?;
                    let elem = frame.type_lane.elem;
                    let elem_bytes: u64 = if elem == ElemType::I64 { 8 } else { 1 };
                    let dst = if uc > 0 {
                        direct_local_dst(unit_nodes, scratch, &local_home, idx).unwrap_or_else(
                            || {
                                if alloc.free_gpr_mask == 0
                                    && can_use_transient_rax(
                                        unit_nodes, scratch, idx, elem, uc, eff_lu, spans_bar,
                                    )
                                {
                                    ScHome::AliasGpr(REG_RAX)
                                } else {
                                    alloc.alloc_home(idx, elem, eff_lu, spans_bar, scratch)
                                }
                            },
                        )
                    } else {
                        ScHome::None
                    };

                    if u64::from(seg.len) < elem_bytes {
                        emit_sys_exit(out, AOT_EXIT_GATHER_OOB as u32);
                    } else {
                        let const_proven_off = if frame.proof_idx != 0 {
                            if let ScHome::ConstI64(c) = home_b {
                                u32::try_from(c)
                                    .ok()
                                    .and_then(|off| seg.offset.checked_add(off))
                            } else {
                                None
                            }
                        } else {
                            None
                        };

                        if let Some(abs_const_off) = const_proven_off {
                            if uc > 0 {
                                // lea r11, [rip + disp32] -> seg_base + c
                                out.extend_from_slice(&[0x4C, 0x8D, 0x1D, 0x00, 0x00, 0x00, 0x00]);
                                patches.rodata_patches.push((out.len() - 4, abs_const_off));
                                let dr = dst.gpr_reg().unwrap_or(REG_RAX);
                                if elem == ElemType::U8 {
                                    out.extend_from_slice(&[
                                        sc_rex(false, dr, 0, REG_R11),
                                        0x0F,
                                        0xB6,
                                        ((dr & 7) << 3) | 0x03,
                                    ]);
                                } else {
                                    out.extend_from_slice(&[
                                        sc_rex(true, dr, 0, REG_R11),
                                        0x8B,
                                        ((dr & 7) << 3) | 0x03,
                                    ]);
                                }
                                emit_store_gpr_into_home(out, dst, dr, spill_base_slot);
                            }
                        } else {
                            let r_idx = if let Some(r) = home_b.gpr_reg() {
                                r
                            } else {
                                emit_load_home_into_gpr(out, REG_RAX, home_b, spill_base_slot);
                                REG_RAX
                            };
                            if frame.proof_idx == 0 {
                                let max_valid = i32::try_from(u64::from(seg.len) - elem_bytes)
                                    .map_err(|_e| {
                                        AotError::UnsupportedGraph("const_data segment too large")
                                    })?;
                                // cmp r_idx, max_valid (unsigned <= covers 0 <= idx && idx + elem_bytes <= seg.len)
                                out.extend_from_slice(&[
                                    sc_rex(true, 0, 0, r_idx),
                                    0x81,
                                    0xF8 | (r_idx & 7),
                                ]);
                                out.extend_from_slice(&max_valid.to_le_bytes());
                                if func_mode {
                                    out.extend_from_slice(&[0x0F, 0x87, 0x00, 0x00, 0x00, 0x00]); // ja ExitOob71
                                    patches
                                        .stub_patches
                                        .push((out.len() - 4, RuntimeStubKind::ExitOob71));
                                } else {
                                    out.extend_from_slice(&[0x76, 0x0C]); // jbe +12
                                    emit_sys_exit(out, AOT_EXIT_GATHER_OOB as u32);
                                }
                            }
                            if uc > 0 {
                                // lea r11, [rip + disp32] -> &const_data[seg.offset]
                                out.extend_from_slice(&[0x4C, 0x8D, 0x1D, 0x00, 0x00, 0x00, 0x00]);
                                patches.rodata_patches.push((out.len() - 4, seg.offset));
                                let dr = dst.gpr_reg().unwrap_or(REG_RAX);
                                if elem == ElemType::U8 {
                                    // movzx dr32, byte [r11 + r_idx]
                                    out.extend_from_slice(&[
                                        sc_rex(false, dr, r_idx, REG_R11),
                                        0x0F,
                                        0xB6,
                                        ((dr & 7) << 3) | 0x04,
                                        ((r_idx & 7) << 3) | 0x03,
                                    ]);
                                } else {
                                    // mov dr64, qword [r11 + r_idx] (byte-addressed, scale = 1)
                                    out.extend_from_slice(&[
                                        sc_rex(true, dr, r_idx, REG_R11),
                                        0x8B,
                                        ((dr & 7) << 3) | 0x04,
                                        ((r_idx & 7) << 3) | 0x03,
                                    ]);
                                }
                                emit_store_gpr_into_home(out, dst, dr, spill_base_slot);
                            }
                        }
                    }
                    scratch.set_home(idx, dst)?;
                }
                Opcode::RegionNew => {
                    let slot = frame.in_a as usize;
                    let decl = regions
                        .get(slot)
                        .and_then(|d| *d)
                        .ok_or(AotError::UnsupportedGraph("undeclared RegionNew slot"))?;
                    if func_mode {
                        emit_load_home_into_gpr(out, REG_RAX, home_b, spill_base_slot);
                        emit_mov_gpr_imm64(out, REG_RDI, sc_region_off(slot, 0) as u64);
                        emit_mov_gpr_imm64(
                            out,
                            REG_RSI,
                            if decl.elem.region_elem_bytes() == 8 {
                                3
                            } else {
                                0
                            },
                        );
                        emit_mov_gpr_imm64(out, REG_RDX, decl.min_len);
                        emit_mov_gpr_imm64(out, REG_RCX, decl.max_len);
                        emit_call_runtime_stub(out, patches, RuntimeStubKind::RegionNew);
                    } else {
                        emit_sc_region_new(out, slot, decl, home_b, spill_base_slot)?;
                    }
                }
                Opcode::RegionGrow => {
                    let slot = frame.in_a as usize;
                    let decl = regions
                        .get(slot)
                        .and_then(|d| *d)
                        .ok_or(AotError::UnsupportedGraph("undeclared RegionGrow slot"))?;
                    let dst = if uc > 0 {
                        alloc.alloc_home(idx, ElemType::I64, eff_lu, spans_bar, scratch)
                    } else {
                        ScHome::None
                    };
                    if func_mode {
                        emit_load_home_into_gpr(out, REG_RAX, home_b, spill_base_slot);
                        emit_mov_gpr_imm64(out, REG_RDI, sc_region_off(slot, 0) as u64);
                        emit_mov_gpr_imm64(
                            out,
                            REG_RSI,
                            if decl.elem.region_elem_bytes() == 8 {
                                3
                            } else {
                                0
                            },
                        );
                        emit_mov_gpr_imm64(out, REG_RDX, decl.max_len);
                        emit_call_runtime_stub(out, patches, RuntimeStubKind::RegionGrow);
                        emit_store_gpr_into_home(out, dst, REG_RAX, spill_base_slot);
                    } else {
                        emit_sc_region_grow(out, slot, decl, home_b, dst, spill_base_slot)?;
                    }
                    scratch.set_home(idx, dst)?;
                }
                Opcode::RegionLen => {
                    if uc > 0 {
                        let slot = frame.in_a as usize;
                        let off_len = sc_region_off(slot, 8);
                        let dst = direct_local_dst(unit_nodes, scratch, &local_home, idx)
                            .unwrap_or_else(|| {
                                alloc.alloc_home(idx, ElemType::I64, eff_lu, spans_bar, scratch)
                            });
                        let dst_r = dst.gpr_reg().unwrap_or(REG_RAX);
                        emit_load_reg_r15(out, dst_r, off_len);
                        emit_store_gpr_into_home(out, dst, dst_r, spill_base_slot);
                        scratch.set_home(idx, dst)?;
                    }
                }
                Opcode::RegionLoad => {
                    let slot = frame.in_a as usize;
                    let decl = regions
                        .get(slot)
                        .and_then(|d| *d)
                        .ok_or(AotError::UnsupportedGraph("undeclared RegionLoad slot"))?;
                    let off_base = sc_region_off(slot, 0);
                    let off_len = sc_region_off(slot, 8);
                    let dst = if uc > 0 {
                        direct_local_dst(unit_nodes, scratch, &local_home, idx).unwrap_or_else(
                            || {
                                if alloc.free_gpr_mask == 0
                                    && can_use_transient_rax(
                                        unit_nodes, scratch, idx, decl.elem, uc, eff_lu, spans_bar,
                                    )
                                {
                                    ScHome::AliasGpr(REG_RAX)
                                } else {
                                    alloc.alloc_home(idx, decl.elem, eff_lu, spans_bar, scratch)
                                }
                            },
                        )
                    } else {
                        ScHome::None
                    };

                    // Fast path: proven-in-bounds constant index.
                    let const_proven_disp = if frame.proof_idx != 0 {
                        if let ScHome::ConstI64(c) = home_b {
                            let scale = i64::try_from(decl.elem.region_elem_bytes()).unwrap_or(8);
                            if c >= 0 {
                                c.checked_mul(scale).and_then(|off| i32::try_from(off).ok())
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    } else {
                        None
                    };

                    if let Some(byte_disp) = const_proven_disp {
                        if uc > 0 {
                            emit_load_reg_r15(out, REG_R11, off_base);
                            if decl.elem == ElemType::F64 {
                                let dx = dst.xmm_reg().unwrap_or(0);
                                out.extend_from_slice(&[
                                    0xF2,
                                    sc_rex(false, dx, 0, REG_R11),
                                    0x0F,
                                    0x10,
                                    0x83 | ((dx & 7) << 3),
                                ]);
                                out.extend_from_slice(&byte_disp.to_le_bytes());
                                emit_store_xmm_into_home(out, dst, dx, spill_base_slot);
                            } else {
                                let dr = dst.gpr_reg().unwrap_or(REG_RAX);
                                if matches!(decl.elem, ElemType::U8 | ElemType::BoolMask) {
                                    out.extend_from_slice(&[
                                        sc_rex(false, dr, 0, REG_R11),
                                        0x0F,
                                        0xB6,
                                        0x83 | ((dr & 7) << 3),
                                    ]);
                                } else {
                                    out.extend_from_slice(&[
                                        sc_rex(true, dr, 0, REG_R11),
                                        0x8B,
                                        0x83 | ((dr & 7) << 3),
                                    ]);
                                }
                                out.extend_from_slice(&byte_disp.to_le_bytes());
                                emit_store_gpr_into_home(out, dst, dr, spill_base_slot);
                            }
                        }
                    } else {
                        let r_idx = if let Some(r) = home_b.gpr_reg() {
                            r
                        } else {
                            emit_load_home_into_gpr(out, REG_RAX, home_b, spill_base_slot);
                            REG_RAX
                        };
                        if frame.proof_idx == 0 {
                            emit_cmp_reg_r15(out, r_idx, off_len);
                            if func_mode {
                                out.extend_from_slice(&[0x0F, 0x83, 0x00, 0x00, 0x00, 0x00]); // jae ExitOob71
                                patches
                                    .stub_patches
                                    .push((out.len() - 4, RuntimeStubKind::ExitOob71));
                            } else {
                                out.extend_from_slice(&[0x72, 0x0C]);
                                emit_sys_exit(out, AOT_EXIT_GATHER_OOB as u32);
                            }
                        }
                        if uc > 0 {
                            emit_load_reg_r15(out, REG_R11, off_base);
                            if decl.elem == ElemType::F64 {
                                let dx = dst.xmm_reg().unwrap_or(0);
                                out.extend_from_slice(&[
                                    0xF2,
                                    sc_rex(false, dx, r_idx, REG_R11),
                                    0x0F,
                                    0x10,
                                    ((dx & 7) << 3) | 0x04,
                                    0xC0 | ((r_idx & 7) << 3) | 0x03,
                                ]);
                                emit_store_xmm_into_home(out, dst, dx, spill_base_slot);
                            } else {
                                let dr = dst.gpr_reg().unwrap_or(REG_RAX);
                                if matches!(decl.elem, ElemType::U8 | ElemType::BoolMask) {
                                    out.extend_from_slice(&[
                                        sc_rex(false, dr, r_idx, REG_R11),
                                        0x0F,
                                        0xB6,
                                        ((dr & 7) << 3) | 0x04,
                                        ((r_idx & 7) << 3) | 0x03,
                                    ]);
                                } else {
                                    out.extend_from_slice(&[
                                        sc_rex(true, dr, r_idx, REG_R11),
                                        0x8B,
                                        ((dr & 7) << 3) | 0x04,
                                        0xC0 | ((r_idx & 7) << 3) | 0x03,
                                    ]);
                                }
                                emit_store_gpr_into_home(out, dst, dr, spill_base_slot);
                            }
                        }
                    }
                    scratch.set_home(idx, dst)?;
                }
                Opcode::RegionStore => {
                    let slot = frame.in_a as usize;
                    let decl = regions
                        .get(slot)
                        .and_then(|d| *d)
                        .ok_or(AotError::UnsupportedGraph("undeclared RegionStore slot"))?;
                    let (idx_node, val_node) = frame.decode_u16_pair();
                    let idx_home = scratch.get_home(idx_node as usize, unit_nodes);
                    let val_home = scratch.get_home(val_node as usize, unit_nodes);
                    let off_base = sc_region_off(slot, 0);
                    let off_len = sc_region_off(slot, 8);

                    let r_idx = if let Some(r) = idx_home.gpr_reg() {
                        r
                    } else {
                        emit_load_home_into_gpr(out, REG_RAX, idx_home, spill_base_slot);
                        REG_RAX
                    };
                    if frame.proof_idx == 0 {
                        emit_cmp_reg_r15(out, r_idx, off_len);
                        if func_mode {
                            out.extend_from_slice(&[0x0F, 0x83, 0x00, 0x00, 0x00, 0x00]); // jae ExitOob71
                            patches
                                .stub_patches
                                .push((out.len() - 4, RuntimeStubKind::ExitOob71));
                        } else {
                            out.extend_from_slice(&[0x72, 0x0C]);
                            emit_sys_exit(out, AOT_EXIT_GATHER_OOB as u32);
                        }
                    }
                    emit_load_reg_r15(out, REG_R11, off_base);

                    match (decl.elem, val_home) {
                        (ElemType::U8 | ElemType::BoolMask, ScHome::ConstU8(b)) => {
                            out.extend_from_slice(&[
                                sc_rex(false, 0, r_idx, REG_R11),
                                0xC6,
                                0x04,
                                ((r_idx & 7) << 3) | 0x03,
                                b,
                            ]);
                        }
                        (
                            ElemType::U8 | ElemType::BoolMask,
                            ScHome::Gpr(rv) | ScHome::AliasGpr(rv),
                        ) => {
                            out.extend_from_slice(&[
                                sc_rex(false, rv, r_idx, REG_R11),
                                0x88,
                                ((rv & 7) << 3) | 0x04,
                                ((r_idx & 7) << 3) | 0x03,
                            ]);
                        }
                        (ElemType::I64, ScHome::Gpr(rv) | ScHome::AliasGpr(rv)) => {
                            out.extend_from_slice(&[
                                sc_rex(true, rv, r_idx, REG_R11),
                                0x89,
                                ((rv & 7) << 3) | 0x04,
                                0xC0 | ((r_idx & 7) << 3) | 0x03,
                            ]);
                        }
                        (ElemType::I64, ScHome::ConstI64(v)) if i32::try_from(v).is_ok() => {
                            let i32v = i32::try_from(v).unwrap_or(0);
                            out.extend_from_slice(&[
                                sc_rex(true, 0, r_idx, REG_R11),
                                0xC7,
                                0x04,
                                0xC0 | ((r_idx & 7) << 3) | 0x03,
                            ]);
                            out.extend_from_slice(&i32v.to_le_bytes());
                        }
                        (ElemType::F64, ScHome::Xmm(xv) | ScHome::AliasXmm(xv)) => {
                            out.extend_from_slice(&[
                                0xF2,
                                sc_rex(false, xv, r_idx, REG_R11),
                                0x0F,
                                0x11,
                                ((xv & 7) << 3) | 0x04,
                                0xC0 | ((r_idx & 7) << 3) | 0x03,
                            ]);
                        }
                        _ => {
                            if matches!(decl.elem, ElemType::U8 | ElemType::BoolMask) {
                                emit_alu64_rr(out, 0x03, REG_R11, r_idx);
                                emit_load_home_into_gpr(out, REG_RAX, val_home, spill_base_slot);
                                out.extend_from_slice(&[0x41, 0x88, 0x03]);
                            } else {
                                out.extend_from_slice(&[
                                    sc_rex(true, REG_R11, r_idx, REG_R11),
                                    0x8D,
                                    0x1C,
                                    0xC0 | ((r_idx & 7) << 3) | 0x03,
                                ]);
                                emit_load_home_into_gpr(out, REG_RAX, val_home, spill_base_slot);
                                out.extend_from_slice(&[0x49, 0x89, 0x03]);
                            }
                        }
                    }
                }
                Opcode::RegionFree | Opcode::RegionDrop => {
                    let slot = frame.in_a as usize;
                    if func_mode {
                        emit_mov_gpr_imm64(out, REG_RDI, sc_region_off(slot, 0) as u64);
                        emit_call_runtime_stub(out, patches, RuntimeStubKind::RegionFree);
                    } else {
                        emit_sc_region_free(out, slot)?;
                    }
                }
                Opcode::RegionLease | Opcode::RegionEndLease => {}
                Opcode::RegionMove => {
                    emit_sc_region_move(out, frame.in_a as usize, frame.in_b as usize);
                }
                Opcode::Return => {
                    if frame.in_a != 0 {
                        emit_load_home_into_gpr(out, REG_RAX, home_a, spill_base_slot);
                    }
                    out.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]);
                    scratch.epilogue_patches.push(out.len() - 4);
                }
                Opcode::CallArg => {
                    pending_call_args = Some((frame.in_a, frame.in_b));
                }
                Opcode::Call => {
                    let target_id = frame.in_a as usize;
                    let callee_sig = func_sigs
                        .get(target_id)
                        .copied()
                        .flatten()
                        .ok_or(AotError::UnsupportedGraph("unknown callee FuncSig"))?;
                    let (arg0_raw, arg1_raw) = frame.decode_u16_pair();
                    let sentinel = u32::from(CALL_ARG_SENTINEL);
                    let mut arg_homes: [Option<ScHome>; 4] = [None; 4];
                    if arg0_raw != sentinel {
                        arg_homes[0] = Some(scratch.get_home(arg0_raw as usize, unit_nodes));
                    }
                    if arg1_raw != sentinel {
                        arg_homes[1] = Some(scratch.get_home(arg1_raw as usize, unit_nodes));
                    }
                    if let Some((raw_a, raw_b)) = pending_call_args.take() {
                        arg_homes[2] = Some(scratch.get_home(raw_a as usize, unit_nodes));
                        if raw_b != sentinel {
                            arg_homes[3] = Some(scratch.get_home(raw_b as usize, unit_nodes));
                        }
                    }
                    // 1. Parallel-move all GPR arguments into their target arg registers first.
                    let mut gpr_moves: [(u8, u8); 4] = [(0, 0); 4];
                    let mut gm_len = 0usize;
                    for (i, opt_h) in arg_homes.iter().enumerate() {
                        if let (Some(&dst_arg), Some(h)) = (SC_ARG_GPRS.get(i), *opt_h) {
                            if let Some(src_r) = h.gpr_reg() {
                                if let Some(slot) = gpr_moves.get_mut(gm_len) {
                                    *slot = (dst_arg, src_r);
                                    gm_len += 1;
                                }
                            }
                        }
                    }
                    if let Some(slice) = gpr_moves.get(..gm_len) {
                        emit_parallel_gpr_moves(out, slice);
                    }
                    // 2. Materialize non-GPR arguments (constants, spills, XMMs) into their target arg registers.
                    for (i, opt_h) in arg_homes.iter().enumerate() {
                        if let (Some(&dst_arg), Some(h)) = (SC_ARG_GPRS.get(i), *opt_h) {
                            if h.gpr_reg().is_none() {
                                emit_load_home_into_gpr(out, dst_arg, h, spill_base_slot);
                            }
                        }
                    }

                    // Expire arguments that die at this Call BEFORE allocating the return value's home.
                    alloc.expire_at(idx, scratch);

                    out.extend_from_slice(&[0xE8, 0x00, 0x00, 0x00, 0x00]); // call rel32
                    patches.call_patches.push((out.len() - 4, target_id));

                    if let Some(ret_elem) = callee_sig.ret_elem {
                        if uc > 0 {
                            let keep_in_rax_local_set = ret_elem != ElemType::F64
                                && uc == 1
                                && !spans_bar
                                && eff_lu > idx
                                && eff_lu <= idx.saturating_add(4)
                                && unit_nodes.get(eff_lu).is_some_and(|ls_f| {
                                    ls_f.opcode == Opcode::LocalSet
                                        && ls_f.in_b as usize == idx
                                        && scratch.nodes.get(eff_lu).map_or(0, |n| n.use_count())
                                            == 0
                                        && matches!(
                                            local_home.get(ls_f.in_a as usize).copied(),
                                            Some(ScLocalHome::Gpr(_))
                                        )
                                })
                                && {
                                    // Each live Add/Sub in `(idx + 1)..eff_lu` allocates at most
                                    // one fresh GPR while `ConstI64` and aliased `LocalGet` take
                                    // none. Require enough free GPRs up front so no window node
                                    // can spill or fall back to scratch `rax` before `eff_lu`.
                                    let mut window_gprs_needed = 0usize;
                                    let mut window_ok = true;
                                    for k in (idx + 1)..eff_lu {
                                        let Some(kf) = unit_nodes.get(k) else {
                                            window_ok = false;
                                            break;
                                        };
                                        match kf.opcode {
                                            Opcode::ConstI64 => {}
                                            Opcode::LocalGet => {
                                                let nls = scratch
                                                    .nodes
                                                    .get(k)
                                                    .map_or(u32::MAX, |n| n.aux)
                                                    as usize;
                                                if !matches!(
                                                    local_home.get(kf.in_a as usize).copied(),
                                                    Some(ScLocalHome::Gpr(_))
                                                ) || scratch.eff_last_use(k) >= nls
                                                {
                                                    window_ok = false;
                                                    break;
                                                }
                                            }
                                            Opcode::Add | Opcode::Sub => {
                                                let ka = kf.in_a as usize;
                                                let kb = kf.in_b as usize;
                                                let k_lu = scratch.eff_last_use(k);
                                                let k_ok = ka != idx
                                                    && kb != idx
                                                    && scratch.node_elem(k) == ElemType::I64
                                                    && !scratch.spans_barrier(k, k_lu)
                                                    && k_lu.saturating_sub(k) <= 256
                                                    && unit_nodes.get(ka).is_some_and(|af| {
                                                        af.opcode == Opcode::LocalGet
                                                            && matches!(
                                                                local_home
                                                                    .get(af.in_a as usize)
                                                                    .copied(),
                                                                Some(ScLocalHome::Gpr(_))
                                                            )
                                                    })
                                                    && unit_nodes.get(kb).is_some_and(|bf| {
                                                        if bf.opcode != Opcode::ConstI64 {
                                                            return false;
                                                        }
                                                        let v = bf.decode_const_i64();
                                                        if kf.opcode == Opcode::Sub {
                                                            v.checked_neg()
                                                                .and_then(|n| i32::try_from(n).ok())
                                                                .is_some()
                                                        } else {
                                                            i32::try_from(v).is_ok()
                                                        }
                                                    });
                                                if !k_ok {
                                                    window_ok = false;
                                                    break;
                                                }
                                                if scratch.nodes.get(k).map_or(0, |n| n.use_count())
                                                    > 0
                                                {
                                                    window_gprs_needed += 1;
                                                }
                                            }
                                            _ => {
                                                window_ok = false;
                                                break;
                                            }
                                        }
                                    }
                                    window_ok
                                        && (alloc.free_gpr_mask.count_ones() as usize)
                                            >= window_gprs_needed
                                };
                            let keep_in_rax = keep_in_rax_local_set
                                || (ret_elem != ElemType::F64
                                    && uc == 1
                                    && (is_immediate_func_return(idx)
                                        || unit_nodes.get(idx.saturating_add(1)).is_some_and(
                                            |nf| {
                                                let next_idx = idx.saturating_add(1);
                                                matches!(
                                                    nf.opcode,
                                                    Opcode::Add
                                                        | Opcode::Sub
                                                        | Opcode::Mul
                                                        | Opcode::BitAnd
                                                        | Opcode::BitOr
                                                        | Opcode::BitXor
                                                ) && scratch.node_elem(next_idx) != ElemType::F64
                                                    && (nf.in_a as usize == idx
                                                        || (nf.opcode != Opcode::Sub
                                                            && nf.in_b as usize == idx))
                                                    && scratch
                                                        .nodes
                                                        .get(next_idx)
                                                        .map_or(0, |n| n.use_count())
                                                        == 1
                                                    && is_immediate_func_return(next_idx)
                                            },
                                        )));
                            let dst = if keep_in_rax {
                                ScHome::AliasGpr(REG_RAX)
                            } else {
                                direct_local_dst(unit_nodes, scratch, &local_home, idx)
                                    .unwrap_or_else(|| {
                                        alloc.alloc_home(idx, ret_elem, eff_lu, spans_bar, scratch)
                                    })
                            };
                            emit_store_gpr_into_home(out, dst, REG_RAX, spill_base_slot);
                            scratch.set_home(idx, dst)?;
                        }
                    }
                    continue;
                }
                Opcode::CallIndirect => {
                    let (table_id, index_node) = frame.decode_in_a_u16_pair();
                    let table = tables
                        .call_tables
                        .get(table_id as usize)
                        .ok_or(AotError::UnsupportedGraph("unknown CallIndirect table"))?;
                    let idx_home = scratch.get_home(index_node as usize, unit_nodes);
                    let (arg0_raw, arg1_raw) = frame.decode_u16_pair();
                    let sentinel = u32::from(CALL_ARG_SENTINEL);
                    let mut arg_homes: [Option<ScHome>; 4] = [None; 4];
                    if arg0_raw != sentinel {
                        arg_homes[0] = Some(scratch.get_home(arg0_raw as usize, unit_nodes));
                    }
                    if arg1_raw != sentinel {
                        arg_homes[1] = Some(scratch.get_home(arg1_raw as usize, unit_nodes));
                    }
                    if let Some((raw_a, raw_b)) = pending_call_args.take() {
                        arg_homes[2] = Some(scratch.get_home(raw_a as usize, unit_nodes));
                        if raw_b != sentinel {
                            arg_homes[3] = Some(scratch.get_home(raw_b as usize, unit_nodes));
                        }
                    }

                    // 1. Evaluate table index in `rax`, bounds-check BEFORE touching arg regs `rdi/rsi/rdx/rcx`,
                    //    and compute target function address into `r11`.
                    emit_load_home_into_gpr(out, REG_RAX, idx_home, spill_base_slot);
                    let entry_count_i32 = i32::try_from(table.func_ids.len()).map_err(|_e| {
                        AotError::UnsupportedGraph("CallTable entry count overflow")
                    })?;
                    if let Ok(c8) = i8::try_from(entry_count_i32) {
                        out.extend_from_slice(&[0x48, 0x83, 0xF8, c8 as u8]); // cmp rax, imm8
                    } else {
                        out.extend_from_slice(&[0x48, 0x3D]); // cmp rax, imm32
                        out.extend_from_slice(&entry_count_i32.to_le_bytes());
                    }
                    out.extend_from_slice(&[0x72, 0x0C]); // jb +12
                    emit_sys_exit(out, AOT_EXIT_INDIRECT_CALL_OOB as u32);

                    // lea r11, [rip + rel32] -> call_table_i base
                    out.extend_from_slice(&[0x4C, 0x8D, 0x1D, 0x00, 0x00, 0x00, 0x00]);
                    patches
                        .call_table_patches
                        .push((out.len() - 4, table_id as usize));
                    // movsxd rax, dword [r11 + rax*4]; add r11, rax
                    out.extend_from_slice(&[0x49, 0x63, 0x04, 0x83]);
                    out.extend_from_slice(&[0x49, 0x01, 0xC3]);

                    // 2. Materialize args 0..4 into `rdi`, `rsi`, `rdx`, `rcx` (never clobbers `r11`).
                    let mut gpr_moves: [(u8, u8); 4] = [(0, 0); 4];
                    let mut gm_len = 0usize;
                    for (i, opt_h) in arg_homes.iter().enumerate() {
                        if let (Some(&dst_arg), Some(h)) = (SC_ARG_GPRS.get(i), *opt_h) {
                            if let Some(src_r) = h.gpr_reg() {
                                if let Some(slot) = gpr_moves.get_mut(gm_len) {
                                    *slot = (dst_arg, src_r);
                                    gm_len += 1;
                                }
                            }
                        }
                    }
                    if let Some(slice) = gpr_moves.get(..gm_len) {
                        emit_parallel_gpr_moves(out, slice);
                    }
                    for (i, opt_h) in arg_homes.iter().enumerate() {
                        if let (Some(&dst_arg), Some(h)) = (SC_ARG_GPRS.get(i), *opt_h) {
                            if h.gpr_reg().is_none() {
                                emit_load_home_into_gpr(out, dst_arg, h, spill_base_slot);
                            }
                        }
                    }

                    // 3. Expire dying operands and invoke `call r11`.
                    alloc.expire_at(idx, scratch);
                    out.extend_from_slice(&[0x41, 0xFF, 0xD3]); // call r11

                    if let Some(ret_elem) = table.sig.ret_elem {
                        if uc > 0 {
                            let dst = direct_local_dst(unit_nodes, scratch, &local_home, idx)
                                .unwrap_or_else(|| {
                                    alloc.alloc_home(idx, ret_elem, eff_lu, spans_bar, scratch)
                                });
                            emit_store_gpr_into_home(out, dst, REG_RAX, spill_base_slot);
                            scratch.set_home(idx, dst)?;
                        }
                    }
                    continue;
                }
                Opcode::SysArgc
                | Opcode::SysArgv
                | Opcode::SysOpenAt
                | Opcode::SysRead
                | Opcode::SysWrite
                | Opcode::SysClose
                | Opcode::SysStat
                | Opcode::SysClockGettime
                | Opcode::SysExit
                | Opcode::SysSocket
                | Opcode::SysSetsockopt
                | Opcode::SysBind
                | Opcode::SysListen
                | Opcode::SysAccept
                | Opcode::SysConnect
                | Opcode::SysGetsockname
                | Opcode::SysSendTo
                | Opcode::SysRecvFrom
                | Opcode::SysEpollCreate
                | Opcode::SysEpollCtl
                | Opcode::SysEpollWait
                | Opcode::ChanSend
                | Opcode::ChanTrySend
                | Opcode::ChanRecv
                | Opcode::ChanTryRecv
                | Opcode::ChanRecvVal
                | Opcode::ChanClose
                | Opcode::SysEventfd
                | Opcode::ChanBindEventfd
                | Opcode::TaskSpawn
                | Opcode::TaskJoin
                | Opcode::TaskSelf
                | Opcode::SysCpuCount => {
                    let ctx = ScColdEmitCtx {
                        capability_mask: program.capability_mask,
                        unit_nodes,
                        regions,
                        func_sigs,
                        tables,
                        local_home: &local_home,
                        spill_base_slot,
                        func_mode,
                    };
                    sc_emit_sys_chan_task_op(
                        out,
                        &ctx,
                        frame,
                        idx,
                        a_idx,
                        b_idx,
                        home_a,
                        home_b,
                        uc,
                        eff_lu,
                        spans_bar,
                        &mut alloc,
                        scratch,
                        patches,
                        &mut pending_call_args,
                    )?;
                    continue;
                }
                Opcode::FfiBuf => {
                    let (slot_raw, mode_raw) = frame.decode_in_a_u16_pair();
                    let (off_node, len_node) = frame.decode_u16_pair();
                    let mode = u16::try_from(mode_raw)
                        .ok()
                        .and_then(FfiBufMode::from_u16)
                        .ok_or(AotError::UnsupportedGraph("invalid FfiBuf mode in AOT"))?;
                    let slot = slot_raw as usize;
                    let decl = regions
                        .get(slot)
                        .and_then(|d| *d)
                        .ok_or(AotError::UnsupportedGraph("undeclared FfiBuf region slot"))?;
                    let off_home = scratch.get_home(off_node as usize, unit_nodes);
                    let len_home = scratch.get_home(len_node as usize, unit_nodes);
                    emit_sc_ffi_buf(
                        out,
                        slot,
                        decl.elem,
                        mode,
                        off_home,
                        len_home,
                        spill_base_slot,
                    )?;
                    alloc.expire_at(idx, scratch);
                    if uc > 0 {
                        let dst = alloc.alloc_home(idx, ElemType::I64, eff_lu, spans_bar, scratch);
                        emit_store_gpr_into_home(out, dst, REG_RAX, spill_base_slot);
                        scratch.set_home(idx, dst)?;
                    }
                    continue;
                }
                Opcode::FfiCall => {
                    let (ffi_id_raw, arg0_raw) = frame.decode_in_a_u16_pair();
                    let (arg1_raw, arg2_raw) = frame.decode_u16_pair();
                    let imp = tables
                        .ffi_meta
                        .imports
                        .get(ffi_id_raw as usize)
                        .ok_or(AotError::UnsupportedGraph("unknown FfiCall import id"))?;
                    let sentinel = u32::from(CALL_ARG_SENTINEL);
                    let mut arg_homes: [Option<ScHome>; 6] = [None; 6];
                    if arg0_raw != sentinel {
                        arg_homes[0] = Some(scratch.get_home(arg0_raw as usize, unit_nodes));
                    }
                    if arg1_raw != sentinel {
                        arg_homes[1] = Some(scratch.get_home(arg1_raw as usize, unit_nodes));
                    }
                    if arg2_raw != sentinel {
                        arg_homes[2] = Some(scratch.get_home(arg2_raw as usize, unit_nodes));
                    }
                    if let Some((raw_a, raw_b)) = pending_call_args.take() {
                        let arg3_raw = raw_a & 0xFFFF;
                        let arg4_raw = raw_a >> 16;
                        let arg5_raw = raw_b & 0xFFFF;
                        if arg3_raw != sentinel {
                            arg_homes[3] = Some(scratch.get_home(arg3_raw as usize, unit_nodes));
                        }
                        if arg4_raw != sentinel {
                            arg_homes[4] = Some(scratch.get_home(arg4_raw as usize, unit_nodes));
                        }
                        if arg5_raw != sentinel {
                            arg_homes[5] = Some(scratch.get_home(arg5_raw as usize, unit_nodes));
                        }
                    }
                    let ffi_id_u16 = u16::try_from(ffi_id_raw)
                        .map_err(|_e| AotError::UnsupportedGraph("FfiCall id exceeds u16"))?;
                    emit_sc_ffi_call(
                        out,
                        ffi_id_u16,
                        imp,
                        &tables.ffi_meta,
                        &arg_homes,
                        spill_base_slot,
                        patches,
                    )?;
                    alloc.expire_at(idx, scratch);
                    if uc > 0 {
                        let ret_elem = match imp.ret {
                            FfiRetKind::Void | FfiRetKind::I64 => ElemType::I64,
                            FfiRetKind::F64 => ElemType::F64,
                        };
                        let dst = direct_local_dst(unit_nodes, scratch, &local_home, idx)
                            .unwrap_or_else(|| {
                                alloc.alloc_home(idx, ret_elem, eff_lu, spans_bar, scratch)
                            });
                        match imp.ret {
                            FfiRetKind::Void => {
                                out.extend_from_slice(&[0x31, 0xC0]); // xor eax, eax
                                emit_store_gpr_into_home(out, dst, REG_RAX, spill_base_slot);
                            }
                            FfiRetKind::I64 => {
                                emit_store_gpr_into_home(out, dst, REG_RAX, spill_base_slot);
                            }
                            FfiRetKind::F64 => {
                                emit_store_xmm_into_home(out, dst, 0, spill_base_slot);
                            }
                        }
                        scratch.set_home(idx, dst)?;
                    }
                    continue;
                }
                Opcode::ArenaInput
                | Opcode::ArenaSlice
                | Opcode::ArenaMutate
                | Opcode::FilterCompact
                | Opcode::ReduceSum
                | Opcode::ReduceMax
                | Opcode::ReduceMin
                | Opcode::Gather
                | Opcode::RegionColumn
                | Opcode::RegionColumnStore => {
                    return Err(AotError::UnsupportedGraph(
                        "columnar opcode in scalar structured control-flow AOT",
                    ));
                }
            }

            alloc.expire_at(idx, scratch);
        }
    }

    if let Some(sig) = cur_sig {
        let stub_pos =
            stack_overflow_stub.ok_or(AotError::UnsupportedGraph("missing stack overflow stub"))?;
        let total_slots = spill_base_slot.saturating_add(alloc.next_spill_slot);
        let frame_bytes = total_slots.saturating_mul(8);
        let saved_mask = alloc.used_callee_saved_mask;
        // Use compact 2-byte `js rel8` / `jnz rel8` into a trailing 5-byte `jmp stack_overflow_stub`
        // when the entire function (including early guard and prologue) is guaranteed <= 127 bytes.
        let use_short_budget_jumps = fn_body_buf.len() <= 48 && frame_bytes == 0 && sig.arity <= 2;
        let mut short_oom_patches: Vec<usize> = Vec::new();

        // 1. Optional early-return base-case `If` guard (non-mutating `r14` budget check).
        if let Some((if_idx, guard_end)) = early_guard {
            if let Some((cmp_idx, inverted)) = scratch.is_branch_fused(if_idx) {
                if let (Some(cf), Some(ret_f)) =
                    (unit_nodes.get(cmp_idx), unit_nodes.get(guard_end - 1))
                {
                    if let (Some(ca_home), Some(cb_home)) = (
                        early_guard_arg_home(unit_nodes, cf.in_a as usize),
                        early_guard_arg_home(unit_nodes, cf.in_b as usize),
                    ) {
                        let cel = scratch.node_elem(cf.in_a as usize);
                        let true_cc = emit_sc_int_cmp(code, cf.opcode, cel, ca_home, cb_home, 0);
                        let jcc_false = if inverted { true_cc } else { true_cc ^ 1 };
                        code.extend_from_slice(&[0x70 | (jcc_false & 0x0F), 0x00]);
                        let skip_patch = code.len() - 1;
                        if depth_dominates_stack_units {
                            // Single non-mutating unsigned compare (`cmp r14, imm32; jb`):
                            // every function has frame_units <= MAX_STACK_UNITS / MAX_CALL_DEPTH (256),
                            // so remaining_stack_units cannot underflow before remaining_depth reaches 0.
                            code.extend_from_slice(&[
                                sc_rex(true, 0, 0, REG_R14),
                                0x81,
                                0xF8 | (REG_R14 & 7),
                            ]);
                            code.extend_from_slice(&budget_delta_u32.to_le_bytes());
                            if use_short_budget_jumps {
                                code.extend_from_slice(&[0x72, 0x00]); // jb rel8
                                short_oom_patches.push(code.len() - 1);
                            } else {
                                code.extend_from_slice(&[0x0F, 0x82, 0x00, 0x00, 0x00, 0x00]); // jb rel32
                                let p = code.len() - 4;
                                patch_rel32(code, p, stub_pos)?;
                            }
                        } else {
                            emit_mov_gpr_gpr(code, REG_RAX, REG_R14);
                            emit_sc_budget_sub_check(
                                code,
                                REG_RAX,
                                budget_delta_u32,
                                stub_pos,
                                false,
                                if use_short_budget_jumps {
                                    Some(&mut short_oom_patches)
                                } else {
                                    None
                                },
                            )?;
                        }
                        if ret_f.in_a != 0 {
                            if let Some(ret_home) =
                                early_guard_arg_home(unit_nodes, ret_f.in_a as usize)
                            {
                                emit_load_home_into_gpr(code, REG_RAX, ret_home, 0);
                            }
                        }
                        code.push(0xC3); // ret
                        let rel8 = code.len().saturating_sub(skip_patch + 1);
                        if let (Ok(r8), Some(slot)) = (u8::try_from(rel8), code.get_mut(skip_patch))
                        {
                            *slot = r8;
                        } else {
                            return Err(AotError::UnsupportedGraph(
                                "early guard short branch overflow",
                            ));
                        }
                    }
                }
            }
        }

        // 2. Main-path packed depth + stack-unit budget check using `r14` (zero L1D loads, macro-fused).
        emit_sc_budget_sub_check(
            code,
            REG_R14,
            budget_delta_u32,
            stub_pos,
            depth_dominates_stack_units,
            if use_short_budget_jumps {
                Some(&mut short_oom_patches)
            } else {
                None
            },
        )?;

        // 3. Emit exact minimal prologue (zero NOPs) + param moves, then append `fn_body_buf`.
        for &reg in &SC_CALLEE_SAVED_GPRS {
            if (saved_mask & (1u16 << reg)) != 0 {
                emit_push_gpr(code, reg);
            }
        }
        if frame_bytes > 0 {
            code.extend_from_slice(&[0x55, 0x48, 0x89, 0xE5]); // push rbp; mov rbp, rsp
            if let Ok(fb8) = i8::try_from(frame_bytes) {
                code.extend_from_slice(&[0x48, 0x83, 0xEC, fb8 as u8]); // sub rsp, imm8
            } else {
                code.extend_from_slice(&[0x48, 0x81, 0xEC]); // sub rsp, imm32
                code.extend_from_slice(&frame_bytes.to_le_bytes());
            }
        }
        let arity = usize::from(sig.arity);
        for i in 0..arity {
            let Some(&arg_reg) = SC_ARG_GPRS.get(i) else {
                continue;
            };
            match local_home.get(i).copied().unwrap_or(ScLocalHome::Unused) {
                ScLocalHome::Slot(disp) => emit_store_rbp_gpr(code, disp, arg_reg),
                ScLocalHome::Xmm(x) => emit_movq_xmm_gpr(code, x, arg_reg),
                ScLocalHome::Gpr(_) | ScLocalHome::Unused => {}
            }
        }
        let mut param_moves: [(u8, u8); 4] = [(0, 0); 4];
        let mut pm_len = 0usize;
        for i in 0..arity {
            if let (Some(&arg_reg), Some(ScLocalHome::Gpr(dst_r))) =
                (SC_ARG_GPRS.get(i), local_home.get(i).copied())
            {
                if let Some(slot) = param_moves.get_mut(pm_len) {
                    *slot = (dst_r, arg_reg);
                    pm_len += 1;
                }
            }
        }
        if let Some(slice) = param_moves.get(..pm_len) {
            emit_parallel_gpr_moves(code, slice);
        }

        let body_base = code.len();
        code.extend_from_slice(&fn_body_buf);
        if !short_oom_patches.is_empty() {
            let local_oom_pos = code.len();
            for p in short_oom_patches {
                let rel = local_oom_pos.saturating_sub(p + 1);
                if let (Ok(r8), Some(slot)) = (i8::try_from(rel), code.get_mut(p)) {
                    *slot = r8 as u8;
                } else {
                    return Err(AotError::UnsupportedGraph("short budget branch overflow"));
                }
            }
            code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]); // jmp stack_overflow_stub
            let jp = code.len() - 4;
            patch_rel32(code, jp, stub_pos)?;
        }
        if let Some(slice) = patches.call_patches.get_mut(body_call_patch_start..) {
            for (patch_pos, _) in slice {
                *patch_pos = patch_pos.saturating_add(body_base);
            }
        }
        if let Some(slice) = patches
            .call_table_patches
            .get_mut(body_call_table_patch_start..)
        {
            for (patch_pos, _) in slice {
                *patch_pos = patch_pos.saturating_add(body_base);
            }
        }
        if let Some(slice) = patches.rodata_patches.get_mut(body_rodata_patch_start..) {
            for (patch_pos, _) in slice {
                *patch_pos = patch_pos.saturating_add(body_base);
            }
        }
        if let Some(slice) = patches
            .worker_trampoline_patches
            .get_mut(body_worker_trampoline_patch_start..)
        {
            for patch_pos in slice {
                *patch_pos = patch_pos.saturating_add(body_base);
            }
        }
        if let Some(slice) = patches.stub_patches.get_mut(body_stub_patch_start..) {
            for (patch_pos, _) in slice {
                *patch_pos = patch_pos.saturating_add(body_base);
            }
        }
        if let Some(slice) = patches.got_patches.get_mut(body_got_patch_start..) {
            for (patch_pos, _) in slice {
                *patch_pos = patch_pos.saturating_add(body_base);
            }
        }
        if let Some(marks) = body_win64_marks {
            win64_shift_patches(marks, body_base);
        }
        scratch.fn_body = fn_body_buf;
    } else {
        scratch.fn_body = fn_body_buf;
        let total_slots = spill_base_slot.saturating_add(alloc.next_spill_slot);
        let raw_bytes = usize::try_from(total_slots).unwrap_or(0).saturating_mul(8);
        let frame_bytes = u32::try_from(raw_bytes.div_ceil(32) * 32)
            .map_err(|_e| AotError::UnsupportedGraph("stack frame overflow"))?;
        if let Some(patch_pos) = top_frame_sub_patch {
            if let Some(dst) = code.get_mut(patch_pos..patch_pos + 4) {
                dst.copy_from_slice(&frame_bytes.to_le_bytes());
            }
        }
        if let Some(out_slot) = output_region_slot {
            emit_sc_output_region_epilogue(code, out_slot)?;
        } else {
            let out_home = scratch.get_home(program.output_node as usize, unit_nodes);
            emit_load_home_into_gpr(code, REG_RAX, out_home, spill_base_slot);
            emit_store_rbp_gpr(code, stdout_disp, REG_RAX);
            if is_win64_target() {
                code.extend_from_slice(&[0x48, 0x8D, 0xB5]); // lea rsi, [rbp + stdout_disp]
                code.extend_from_slice(&stdout_disp.to_le_bytes());
                code.extend_from_slice(&[0xBA, 0x08, 0x00, 0x00, 0x00]); // mov edx, 8
                win64_call_helper(
                    code,
                    crate::aot_windows_rt::WinHelperStubKind::StdoutWriteAll,
                );
                emit_sys_exit(code, 0);
            } else {
                code.extend_from_slice(&[0xB8, 0x01, 0x00, 0x00, 0x00]); // mov eax, 1 (SYS_write)
                code.extend_from_slice(&[0xBF, 0x01, 0x00, 0x00, 0x00]); // mov edi, 1
                code.extend_from_slice(&[0x48, 0x8D, 0xB5]); // lea rsi, [rbp + stdout_disp]
                code.extend_from_slice(&stdout_disp.to_le_bytes());
                code.extend_from_slice(&[0xBA, 0x08, 0x00, 0x00, 0x00]); // mov edx, 8
                code.extend_from_slice(&[0x0F, 0x05]); // syscall
                emit_sys_exit(code, 0);
            }
        }
    }

    Ok(())
}

#[expect(
    clippy::too_many_lines,
    reason = "single-pass scalar/function ELF64 codegen with PC-relative jump/call tables and PF_R const_data segment"
)]
fn emit_x86_64_scalar_control_flow(
    program: &RulProgram,
    flags: ScProgramFlags,
    func_spans: &[(usize, usize, usize, bool)],
    export_meta: Option<&ExportMetadata>,
    dll_name: Option<&str>,
) -> Result<ScalarElfLayout, AotError> {
    let is_windows = is_win64_target();
    let shared_lib = export_meta.is_some();
    let _trap_guard = SharedLibTrapGuard::enter(shared_lib);
    let node_count = program.nodes.len();
    let func_mode = flags.func_mode;
    let has_const_data = !program.const_data.is_empty();
    let ffi_meta = program
        .decode_ffi_meta()
        .map_err(|_e| AotError::UnsupportedGraph("invalid Section 5c ffi_meta"))?;
    let use_pthread_workers =
        flags.has_task_spawn_or_join && (is_windows || shared_lib || !program.ffi_meta.is_empty());
    let (effective_ffi_meta, pthread_create_got_id, pthread_join_got_id) = if use_pthread_workers {
        if is_windows {
            // Windows uses Win32 CreateThread/WaitForSingleObject/CloseHandle via WinImportKind (no libpthread.so.0).
            (ffi_meta.clone(), Some(0), Some(0))
        } else {
            let (eff, pt_c, pt_j) = build_pthread_augmented_ffi_meta(&ffi_meta, false)?;
            (eff, Some(pt_c), Some(pt_j))
        }
    } else {
        (ffi_meta.clone(), None, None)
    };
    let dyn_prep = if is_windows {
        None
    } else if let Some(exports) = export_meta {
        Some(prepare_shared_lib_elf64_prefix(
            &effective_ffi_meta,
            exports,
            has_const_data,
        )?)
    } else if !use_pthread_workers && program.ffi_meta.is_empty() {
        None
    } else {
        Some(prepare_dynamic_elf64_prefix(
            &effective_ffi_meta,
            has_const_data,
        )?)
    };
    let code_offset = if is_windows {
        0
    } else if let Some(ref prep) = dyn_prep {
        prep.code_offset
    } else if has_const_data {
        ELF_EHDR_SIZE + 2 * ELF_PHDR_SIZE
    } else {
        ELF_CODE_OFFSET
    };
    let mut code: Vec<u8> = Vec::with_capacity(code_offset + 512 + node_count.saturating_mul(8));
    if let Some(ref prep) = dyn_prep {
        code.extend_from_slice(&prep.prefix_bytes);
    } else {
        code.resize(code_offset, 0);
    }
    if is_windows && shared_lib {
        // Minimal 6-byte `DllMain`: `mov eax, 1; ret` at RVA 0x1000 (`AddressOfEntryPoint`).
        code.extend_from_slice(&[0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3]);
    }

    let mut regions: [Option<AotRegionDecl>; MAX_REGION_SLOTS] = [None; MAX_REGION_SLOTS];
    let mut raw_chans: [Option<crate::bytecode::ChanDeclInfo>; MAX_CHAN_SLOTS] =
        [None; MAX_CHAN_SLOTS];
    let mut has_any_region = false;
    let mut output_region_slot: Option<usize> = None;
    let mut func_sigs_raw: Vec<FuncSigInfo> = Vec::new();
    let mut raw_func_proof_windows: Vec<(u16, (u32, u32))> = Vec::new();
    let mut raw_const_segs: Vec<(usize, AotConstSeg)> = Vec::new();
    let mut raw_br_tables: Vec<(usize, AotBrTable)> = Vec::new();
    let mut raw_call_tables: Vec<(usize, Vec<usize>)> = Vec::new();

    for proof in &program.proofs {
        match proof.rule_kind {
            ProofRuleKind::RegionDecl => {
                let Some((elem, role)) = ProofEntry::decode_region_decl_witness(proof.witness_node)
                else {
                    return Err(AotError::UnsupportedGraph("invalid RegionDecl witness"));
                };
                let slot = usize::from(proof.target_arena);
                if let Some(entry) = regions.get_mut(slot) {
                    *entry = Some(AotRegionDecl {
                        min_len: u64::from(proof.bound_lo),
                        max_len: u64::from(proof.bound_hi),
                        elem,
                        role,
                    });
                    has_any_region = true;
                    if role == RegionRole::Output {
                        output_region_slot = Some(slot);
                    }
                }
            }
            ProofRuleKind::FuncSig => {
                let sig = proof
                    .decode_func_sig()
                    .ok_or(AotError::UnsupportedGraph("invalid FuncSig proof"))?;
                func_sigs_raw.push(sig);
            }
            ProofRuleKind::FuncProofBase => {
                raw_func_proof_windows.push((proof.target_arena, (proof.bound_lo, proof.bound_hi)));
            }
            ProofRuleKind::ConstDataSeg => {
                raw_const_segs.push((
                    usize::from(proof.target_arena),
                    AotConstSeg {
                        offset: proof.bound_lo,
                        len: proof.bound_hi,
                    },
                ));
            }
            ProofRuleKind::BrTableSpec => {
                let lo = proof.bound_lo as usize;
                let count = proof.bound_hi as usize;
                let slice = program
                    .const_data
                    .get(lo..lo.saturating_add(count.saturating_mul(4)))
                    .ok_or(AotError::UnsupportedGraph("BrTableSpec payload OOB"))?;
                let mut case_depths = Vec::with_capacity(count);
                for chunk in slice.as_chunks::<4>().0 {
                    let d = u32::from_le_bytes(*chunk);
                    case_depths.push(d as usize);
                }
                raw_br_tables.push((
                    proof.witness_node as usize,
                    AotBrTable {
                        default_depth: usize::from(proof.target_arena),
                        case_depths,
                    },
                ));
            }
            ProofRuleKind::CallTable => {
                let lo = proof.bound_lo as usize;
                let count = proof.bound_hi as usize;
                let slice = program
                    .const_data
                    .get(lo..lo.saturating_add(count.saturating_mul(4)))
                    .ok_or(AotError::UnsupportedGraph("CallTable payload OOB"))?;
                let mut func_ids = Vec::with_capacity(count);
                for chunk in slice.as_chunks::<4>().0 {
                    let fid = u32::from_le_bytes(*chunk);
                    func_ids.push(fid as usize);
                }
                raw_call_tables.push((usize::from(proof.target_arena), func_ids));
            }
            ProofRuleKind::ChanDecl => {
                let info = proof
                    .decode_chan_decl()
                    .ok_or(AotError::UnsupportedGraph("invalid ChanDecl proof"))?;
                if let Some(entry) = raw_chans.get_mut(usize::from(info.slot)) {
                    *entry = Some(info);
                }
            }
            _ => {}
        }
    }

    let func_count = func_sigs_raw.len();
    let mut func_sigs: Vec<Option<FuncSigInfo>> = vec![None; func_count];
    for sig in func_sigs_raw {
        if let Some(slot) = func_sigs.get_mut(usize::from(sig.func_id)) {
            *slot = Some(sig);
        }
    }

    let mut const_segs = vec![AotConstSeg { offset: 0, len: 0 }; raw_const_segs.len()];
    for (id, seg) in raw_const_segs {
        if let Some(slot) = const_segs.get_mut(id) {
            *slot = seg;
        }
    }
    let mut br_tables = vec![
        AotBrTable {
            default_depth: 0,
            case_depths: Vec::new(),
        };
        raw_br_tables.len()
    ];
    for (id, bt) in raw_br_tables {
        if let Some(slot) = br_tables.get_mut(id) {
            *slot = bt;
        }
    }
    let dummy_sig = FuncSigInfo {
        func_id: 0,
        arity: 0,
        params: [ElemType::I64; 4],
        ret_elem: None,
    };
    let mut call_tables = vec![
        AotCallTable {
            sig: dummy_sig,
            func_ids: Vec::new(),
        };
        raw_call_tables.len()
    ];
    for (id, func_ids) in raw_call_tables {
        let rep_sig = func_ids
            .first()
            .and_then(|&fid| func_sigs.get(fid).copied().flatten())
            .ok_or(AotError::UnsupportedGraph("CallTable missing FuncSig"))?;
        if let Some(slot) = call_tables.get_mut(id) {
            *slot = AotCallTable {
                sig: rep_sig,
                func_ids,
            };
        }
    }
    let mut chans: [Option<AotChanDecl>; MAX_CHAN_SLOTS] = [None; MAX_CHAN_SLOTS];
    let mut chan_cursor: u64 = 0;
    for (slot, opt_info) in raw_chans.iter().enumerate() {
        let Some(info) = *opt_info else {
            continue;
        };
        if let Some(entry) = chans.get_mut(slot) {
            *entry = Some(AotChanDecl {
                capacity: info.capacity,
                kind: info.kind,
                elem: info.elem,
                byte_offset: chan_cursor,
            });
            chan_cursor = chan_cursor.saturating_add(chan_block_bytes(info.capacity));
        }
    }
    let task_table_offset = chan_cursor;
    let has_task_table = flags.has_task_spawn_or_join;
    let shared_trap_code_offset =
        task_table_offset.saturating_add((MAX_LIVE_TASKS as u64).saturating_mul(TASK_SLOT_BYTES));
    let shared_conc_cursor = if has_task_table {
        if shared_lib {
            shared_trap_code_offset.saturating_add(8)
        } else {
            shared_trap_code_offset
        }
    } else {
        chan_cursor
    };
    let total_chan_bytes = if shared_conc_cursor == 0 {
        0
    } else {
        align_up_4096(shared_conc_cursor)
    };
    let proof_count = u32::try_from(program.proofs.len()).unwrap_or(u32::MAX);
    let default_proof_window = (0, proof_count.min(255));
    let mut func_proof_windows: Vec<(u32, u32)> = vec![default_proof_window; func_count];
    for (fid, window) in raw_func_proof_windows {
        if let Some(slot) = func_proof_windows.get_mut(usize::from(fid)) {
            *slot = window;
        }
    }
    let tables = AotDispatchTables {
        const_segs,
        br_tables,
        call_tables,
        chans,
        task_table_offset,
        shared_trap_code_offset,
        has_task_table,
        total_chan_bytes,
        ffi_meta,
        pthread_create_got_id,
        pthread_join_got_id,
        shared_lib,
        func_proof_windows,
    };

    let mut func_offsets: Vec<Option<usize>> = vec![None; func_count];
    let mut patches = AotPatchLists {
        call_patches: Vec::new(),
        call_table_patches: Vec::new(),
        rodata_patches: Vec::new(),
        worker_trampoline_patches: Vec::new(),
        stub_patches: Vec::new(),
        got_patches: Vec::new(),
    };
    thread_local! {
        static SC_SCRATCH_TLS: std::cell::RefCell<Option<ScUnitScratch>> =
            const { std::cell::RefCell::new(None) };
    }
    struct ScScratchGuard(Option<ScUnitScratch>);
    impl Drop for ScScratchGuard {
        fn drop(&mut self) {
            if let Some(s) = self.0.take() {
                let _ = SC_SCRATCH_TLS.try_with(|cell| {
                    if let Ok(mut slot) = cell.try_borrow_mut() {
                        *slot = Some(s);
                    }
                });
            }
        }
    }
    let taken_scratch = SC_SCRATCH_TLS
        .try_with(|cell| cell.try_borrow_mut().ok().and_then(|mut s| s.take()))
        .ok()
        .flatten();
    let mut scratch_guard = ScScratchGuard(Some(match taken_scratch {
        Some(mut s) => {
            s.configure(flags);
            s
        }
        None => ScUnitScratch::new(flags),
    }));
    let scratch = scratch_guard
        .0
        .as_mut()
        .ok_or(AotError::UnsupportedGraph("missing scratch pool"))?;
    let mut any_avx2_vectorized = false;
    let mut export_stub_spans: Vec<(usize, usize)> = Vec::new();

    if func_mode {
        if let Some(exports) = export_meta {
            let stack_total_bytes = u64::from(MAX_STACK_UNITS)
                .saturating_mul(8)
                .saturating_add(4096);
            // 1. Emit shared trap landing pad & cleanup epilogue.
            while (code.len() & 15) != 0 {
                code.push(0x90);
            }
            let trap_landing_off = code.len();
            let epilogue_off = emit_sc_shared_trap_and_epilogue(
                &mut code,
                flags.needs_vfd_table,
                &tables,
                stack_total_bytes,
                &mut patches,
            )?;

            // 2. Emit one position-independent C-ABI export stub per Section 5d ExportSymbol.
            for exp in &exports.exports {
                while (code.len() & 15) != 0 {
                    code.push(0x90);
                }
                let stub_start = code.len();
                emit_sc_shared_export_stub(
                    &mut code,
                    exp,
                    &regions,
                    &tables,
                    flags.needs_path_scratch,
                    flags.needs_vfd_table,
                    stack_total_bytes,
                    trap_landing_off,
                    epilogue_off,
                    &mut patches,
                )?;
                let stub_len = code.len().saturating_sub(stub_start);
                export_stub_spans.push((stub_start, stub_len));
            }
        } else {
            // 1. Entry stub: map global metadata/scratch page range in `r15`.
            if is_windows {
                // Align stack to 16B before initial Win32 calls.
                code.extend_from_slice(&[0x48, 0x83, 0xE4, 0xF0]);
                emit_sc_map_r15(&mut code, flags.needs_path_scratch, flags.needs_vfd_table);
                if flags.has_any_sys_op {
                    win64_call_helper(
                        &mut code,
                        crate::aot_windows_rt::WinHelperStubKind::InitArgv,
                    );
                } else {
                    emit_lea_r15_disp(&mut code, REG_RAX, SC_SHARED_ZERO_ARGC_OFF);
                    emit_store_r15_reg(&mut code, REG_RAX, SC_INIT_RSP_OFF);
                }
            } else {
                emit_sc_map_r15(&mut code, flags.needs_path_scratch, flags.needs_vfd_table);
                // Preserve original `_start` rsp before switching to the private guarded stack.
                code.extend_from_slice(&[0x48, 0x89, 0xE0]); // mov rax, rsp
                emit_store_r15_reg(&mut code, REG_RAX, SC_INIT_RSP_OFF);
            }

            // 2. Map private stack (`8 * MAX_STACK_UNITS + 4096`) with bottom guard page.
            let stack_total_bytes = u64::from(MAX_STACK_UNITS)
                .saturating_mul(8)
                .saturating_add(4096);
            emit_movabs_reg(&mut code, 6, stack_total_bytes);
            emit_sc_sys_mmap_anon(&mut code);
            code.extend_from_slice(&[0x49, 0x89, 0xC4]); // mov r12, rax
            code.extend_from_slice(&[0x48, 0x89, 0xC7]); // mov rdi, rax
            if is_windows {
                win64_call_helper(
                    &mut code,
                    crate::aot_windows_rt::WinHelperStubKind::ProtectGuardPage,
                );
                code.extend_from_slice(&[0x85, 0xC0, 0x75, 0x0C]); // test eax, eax; jnz +12
                emit_sys_exit(&mut code, AOT_EXIT_REGION_OOM as u32);
            } else {
                code.extend_from_slice(&[0xBE, 0x00, 0x10, 0x00, 0x00]); // mov esi, 4096
                code.extend_from_slice(&[0x31, 0xD2]); // xor edx, edx (PROT_NONE)
                code.extend_from_slice(&[0xB8, 0x0A, 0x00, 0x00, 0x00]); // mov eax, 10 (SYS_mprotect)
                code.extend_from_slice(&[0x0F, 0x05]);
                code.extend_from_slice(&[0x48, 0x3D, 0x01, 0xF0, 0xFF, 0xFF, 0x72, 0x0C]);
                emit_sys_exit(&mut code, AOT_EXIT_REGION_OOM as u32);
            }

            if is_windows {
                emit_win64_set_teb_stack_bounds_from_r12(&mut code, stack_total_bytes);
            }
            emit_movabs_reg(&mut code, 0, stack_total_bytes);
            code.extend_from_slice(&[0x49, 0x01, 0xC4]); // add r12, rax
            code.extend_from_slice(&[0x4C, 0x89, 0xE4]); // mov rsp, r12
            code.extend_from_slice(&[0x48, 0x89, 0xE5]); // mov rbp, rsp

            if has_any_region {
                emit_sc_region_startup(&mut code, &regions, true)?;
            }
            if tables.total_chan_bytes > 0 {
                emit_sc_chan_startup(
                    &mut code,
                    &tables.chans,
                    tables.task_table_offset,
                    tables.has_task_table,
                    tables.total_chan_bytes,
                )?;
            }

            // 3. Initialize packed remaining depth + stack-unit budget register `r14` AFTER region startup.
            // Layout: bits 22..63 = remaining call depth, bit 21 = unit underflow guard, bits 0..20 = remaining stack units.
            let init_budget = (u64::from(MAX_CALL_DEPTH) << 22) | u64::from(MAX_STACK_UNITS);
            emit_movabs_reg(&mut code, REG_R14, init_budget);

            // 4. Call entry function (`func_count - 1`).
            let entry_func_id = func_count
                .checked_sub(1)
                .ok_or(AotError::UnsupportedGraph("empty function table"))?;
            code.extend_from_slice(&[0xE8, 0x00, 0x00, 0x00, 0x00]);
            patches.call_patches.push((code.len() - 4, entry_func_id));

            if let Some(out_slot) = output_region_slot {
                emit_sc_output_region_epilogue(&mut code, out_slot)?;
            } else if is_windows {
                emit_store_r15_reg(&mut code, 0, SC_SCRATCH_IO_OFF);
                emit_lea_r15_disp(&mut code, REG_RSI, SC_SCRATCH_IO_OFF);
                code.extend_from_slice(&[0xBA, 0x08, 0x00, 0x00, 0x00]);
                win64_call_helper(
                    &mut code,
                    crate::aot_windows_rt::WinHelperStubKind::StdoutWriteAll,
                );
                code.extend_from_slice(&[0x48, 0x85, 0xC0, 0x79, 0x0C]);
                emit_sys_exit(&mut code, AOT_EXIT_REGION_OOM as u32);
                emit_sys_exit(&mut code, 0);
            } else {
                emit_store_r15_reg(&mut code, 0, SC_SCRATCH_IO_OFF);
                code.extend_from_slice(&[0x45, 0x31, 0xE4]); // xor r12d, r12d
                let write_loop_pos = code.len();
                code.extend_from_slice(&[0x49, 0x83, 0xFC, 0x08]);
                code.extend_from_slice(&[0x0F, 0x83, 0x00, 0x00, 0x00, 0x00]);
                let done_patch = code.len() - 4;
                code.extend_from_slice(&[0xBF, 0x01, 0x00, 0x00, 0x00]);
                code.extend_from_slice(&[0x49, 0x8D, 0xB7]);
                code.extend_from_slice(&SC_SCRATCH_IO_OFF.to_le_bytes());
                code.extend_from_slice(&[0x4C, 0x01, 0xE6]);
                code.extend_from_slice(&[0xBA, 0x08, 0x00, 0x00, 0x00]);
                code.extend_from_slice(&[0x4C, 0x29, 0xE2]);
                code.extend_from_slice(&[0xB8, 0x01, 0x00, 0x00, 0x00]);
                code.extend_from_slice(&[0x0F, 0x05]);
                code.extend_from_slice(&[0x48, 0x83, 0xF8, 0xFC]);
                code.extend_from_slice(&[0x0F, 0x84, 0x00, 0x00, 0x00, 0x00]);
                let eintr_patch = code.len() - 4;
                patch_rel32(&mut code, eintr_patch, write_loop_pos)?;
                code.extend_from_slice(&[0x48, 0x85, 0xC0, 0x7F, 0x0C]);
                emit_sys_exit(&mut code, AOT_EXIT_REGION_OOM as u32);
                code.extend_from_slice(&[0x49, 0x01, 0xC4]);
                code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]);
                let back_patch = code.len() - 4;
                patch_rel32(&mut code, back_patch, write_loop_pos)?;
                let done_pos = code.len();
                patch_rel32(&mut code, done_patch, done_pos)?;
                emit_sys_exit(&mut code, 0);
            }
        }

        // Shared out-of-line fail-closed stack/call-depth overflow stub (`exit(75)`).
        let stack_overflow_stub = code.len();
        emit_sys_exit(&mut code, AOT_EXIT_STACK_OVERFLOW as u32);

        // Shared child-thread entry trampoline for `TaskSpawn` (`SYS_clone` or `pthread_create`).
        let worker_trampoline_off = if flags.has_task_spawn_or_join {
            let off = code.len();
            if use_pthread_workers {
                emit_sc_pthread_worker_trampoline(
                    &mut code,
                    shared_lib,
                    &tables.chans,
                    tables.shared_trap_code_offset,
                )?;
            } else {
                emit_sc_worker_trampoline(&mut code)?;
            }
            Some(off)
        } else {
            None
        };

        // 5. Emit each `Func..End` unit independently with its own O(N) pre-scan and linear-scan allocation.
        // When `!flags.has_task_spawn_or_join` and every function is non-columnar with
        // `func_frame_units(fn_len) <= MAX_STACK_UNITS / MAX_CALL_DEPTH` (256), `remaining_stack_units`
        // mathematically cannot underflow across `<= MAX_CALL_DEPTH` (4096) live frames.
        let max_units_per_depth = MAX_STACK_UNITS / MAX_CALL_DEPTH;
        let depth_dominates_stack_units = !flags.has_task_spawn_or_join
            && func_spans.iter().all(|&(_fid, fn_start, fn_end, is_col)| {
                !is_col
                    && func_frame_units(fn_end.saturating_sub(fn_start).saturating_add(1))
                        <= max_units_per_depth
            });
        let mut covered_nodes = 0usize;
        for &(func_id, fn_start, fn_end, is_columnar_kernel) in func_spans {
            if fn_start != covered_nodes {
                return Err(AotError::UnsupportedGraph(
                    "expected Func header at top level of function program",
                ));
            }
            let sig = func_sigs
                .get(func_id)
                .copied()
                .flatten()
                .ok_or(AotError::UnsupportedGraph("missing FuncSig in AOT"))?;
            // Align each function entry to a 16-byte boundary (never executed padding between functions).
            while (code.len() & 15) != 0 {
                code.push(0x90);
            }
            if let Some(slot) = func_offsets.get_mut(func_id) {
                *slot = Some(code.len());
            }
            let unit_slice = program
                .nodes
                .get(fn_start..=fn_end)
                .ok_or(AotError::UnsupportedGraph("Func slice out of bounds"))?;
            if is_columnar_kernel {
                let used_avx2 = emit_sc_columnar_func(
                    &mut code,
                    unit_slice,
                    &regions,
                    sig,
                    stack_overflow_stub,
                )?;
                if used_avx2 {
                    any_avx2_vectorized = true;
                }
            } else {
                sc_emit_unit(
                    &mut code,
                    program,
                    unit_slice,
                    &regions,
                    &func_sigs,
                    &tables,
                    Some(sig),
                    output_region_slot,
                    Some(stack_overflow_stub),
                    depth_dominates_stack_units,
                    &mut patches,
                    scratch,
                )?;
            }
            covered_nodes = fn_end + 1;
        }
        if covered_nodes != node_count {
            return Err(AotError::UnsupportedGraph(
                "expected Func header at top level of function program",
            ));
        }

        // 6. Emit PC-relative `CallTable` i32 displacement tables in `.text` after all functions.
        let mut call_table_offsets: Vec<usize> = Vec::with_capacity(tables.call_tables.len());
        for ct in &tables.call_tables {
            while (code.len() & 3) != 0 {
                code.push(0x00);
            }
            let table_base = code.len();
            call_table_offsets.push(table_base);
            for &fid in &ct.func_ids {
                let target_off = func_offsets
                    .get(fid)
                    .copied()
                    .flatten()
                    .ok_or(AotError::UnsupportedGraph("unresolved CallTable target"))?;
                let rel = i32::try_from(
                    i64::try_from(target_off).unwrap_or(0) - i64::try_from(table_base).unwrap_or(0),
                )
                .map_err(|_e| AotError::UnsupportedGraph("CallTable displacement exceeds rel32"))?;
                code.extend_from_slice(&rel.to_le_bytes());
            }
        }

        for (patch_pos, target_id) in patches.call_patches {
            let target_offset = func_offsets
                .get(target_id)
                .copied()
                .flatten()
                .ok_or(AotError::UnsupportedGraph("unresolved Call target"))?;
            patch_rel32(&mut code, patch_pos, target_offset)?;
        }
        for (patch_pos, table_id) in patches.call_table_patches {
            let table_offset = call_table_offsets
                .get(table_id)
                .copied()
                .ok_or(AotError::UnsupportedGraph("unresolved CallTable patch"))?;
            patch_rel32(&mut code, patch_pos, table_offset)?;
        }
        if let Some(tramp_off) = worker_trampoline_off {
            for patch_pos in patches.worker_trampoline_patches {
                patch_rel32(&mut code, patch_pos, tramp_off)?;
            }
        }

        // 7. Emit shared out-of-line runtime helper stubs (only those actually referenced) and patch calls.
        if !patches.stub_patches.is_empty() {
            let mut used = [false; RUNTIME_STUB_COUNT];
            for &(_, kind) in &patches.stub_patches {
                if let Some(u) = used.get_mut(kind as usize) {
                    *u = true;
                }
            }
            let mut stub_offsets: [Option<usize>; RUNTIME_STUB_COUNT] = [None; RUNTIME_STUB_COUNT];
            let all_kinds = [
                RuntimeStubKind::SysClose,
                RuntimeStubKind::SysEpollCtl,
                RuntimeStubKind::ChanSendRegion,
                RuntimeStubKind::ChanTrySendRegion,
                RuntimeStubKind::ChanRecvRegion,
                RuntimeStubKind::ChanTryRecvRegion,
                RuntimeStubKind::ChanBindEventfd,
                RuntimeStubKind::ChanClose,
                RuntimeStubKind::RegionNew,
                RuntimeStubKind::RegionGrow,
                RuntimeStubKind::RegionFree,
                RuntimeStubKind::SysRead,
                RuntimeStubKind::SysWrite,
                RuntimeStubKind::SysSetsockopt,
                RuntimeStubKind::ExitOob71,
            ];
            for kind in all_kinds {
                if !used.get(kind as usize).copied().unwrap_or(false) {
                    continue;
                }
                while (code.len() & 15) != 0 {
                    code.push(0x90);
                }
                let off = code.len();
                if let Some(slot) = stub_offsets.get_mut(kind as usize) {
                    *slot = Some(off);
                }
                match kind {
                    RuntimeStubKind::SysClose => {
                        emit_sc_sys_close_body(
                            &mut code,
                            flags.needs_vfd_table,
                            flags.has_chan_bind_eventfd,
                            &tables.chans,
                        )?;
                        code.push(0xC3);
                    }
                    RuntimeStubKind::SysEpollCtl => {
                        emit_sc_sys_epoll_ctl_body(&mut code, flags.needs_vfd_table)?;
                        code.push(0xC3);
                    }
                    RuntimeStubKind::ChanSendRegion => {
                        emit_sc_chan_send_region_stub(&mut code, true, shared_lib)?;
                    }
                    RuntimeStubKind::ChanTrySendRegion => {
                        emit_sc_chan_send_region_stub(&mut code, false, shared_lib)?;
                    }
                    RuntimeStubKind::ChanRecvRegion => {
                        emit_sc_chan_recv_region_stub(&mut code, true, shared_lib)?;
                    }
                    RuntimeStubKind::ChanTryRecvRegion => {
                        emit_sc_chan_recv_region_stub(&mut code, false, shared_lib)?;
                    }
                    RuntimeStubKind::ChanBindEventfd => {
                        emit_sc_chan_bind_eventfd_stub(&mut code, flags.needs_vfd_table)?;
                    }
                    RuntimeStubKind::ChanClose => {
                        emit_sc_chan_close_stub(&mut code)?;
                    }
                    RuntimeStubKind::RegionNew => {
                        emit_sc_region_new_stub(&mut code, shared_lib)?;
                    }
                    RuntimeStubKind::RegionGrow => {
                        emit_sc_region_grow_stub(&mut code, shared_lib)?;
                    }
                    RuntimeStubKind::RegionFree => {
                        emit_sc_region_free_stub(&mut code, shared_lib)?;
                    }
                    RuntimeStubKind::SysRead => {
                        emit_sc_sys_read_body(
                            &mut code,
                            program.capability_mask,
                            flags.needs_vfd_table,
                            None,
                        )?;
                        code.push(0xC3);
                    }
                    RuntimeStubKind::SysWrite => {
                        emit_sc_sys_write_body(
                            &mut code,
                            program.capability_mask,
                            flags.needs_vfd_table,
                            None,
                        )?;
                        code.push(0xC3);
                    }
                    RuntimeStubKind::SysSetsockopt => {
                        emit_sc_sys_setsockopt_body(&mut code, flags.needs_vfd_table)?;
                        code.push(0xC3);
                    }
                    RuntimeStubKind::ExitOob71 => {
                        emit_sys_exit(&mut code, AOT_EXIT_GATHER_OOB as u32);
                    }
                }
            }
            for (patch_pos, kind) in patches.stub_patches {
                let target_off = stub_offsets
                    .get(kind as usize)
                    .copied()
                    .flatten()
                    .ok_or(AotError::UnsupportedGraph("unresolved runtime stub"))?;
                patch_rel32(&mut code, patch_pos, target_off)?;
            }
        }
    } else {
        sc_emit_unit(
            &mut code,
            program,
            &program.nodes,
            &regions,
            &func_sigs,
            &tables,
            None,
            output_region_slot,
            None,
            false,
            &mut patches,
            scratch,
        )?;
    }

    if is_windows {
        let (win_iat, win_data) = win64_finalize_helpers(&mut code, shared_lib)?;
        let text_end_offset = code.len();
        let pe_exports: Option<(String, Vec<crate::aot_windows::Pe64Export>)> =
            export_meta.map(|exports| {
                let name = dll_name.unwrap_or("rul_out.dll").to_owned();
                let list = exports
                    .exports
                    .iter()
                    .zip(export_stub_spans.iter())
                    .map(|(exp, &(start, _len))| crate::aot_windows::Pe64Export {
                        name: exp.sym.clone(),
                        text_offset: start,
                    })
                    .collect();
                (name, list)
            });
        let exports_ref = pe_exports
            .as_ref()
            .map(|(n, list)| (n.as_str(), list.as_slice()));
        let pe = crate::aot_windows::build_pe64_image(crate::aot_windows::Pe64BuildInput {
            text_code: code,
            entry_point_text_offset: 0,
            const_data: &program.const_data,
            rodata_patches: &patches.rodata_patches,
            ffi_meta: &effective_ffi_meta,
            got_patches: &patches.got_patches,
            win_iat_patches: &win_iat,
            win_data_patches: &win_data,
            exports: exports_ref,
        })?;
        return Ok(ScalarElfLayout {
            elf: pe,
            code_offset: 0,
            text_end_offset,
            rodata_segment: None,
            headers_written: true,
            avx2_vectorized: any_avx2_vectorized,
        });
    }

    let text_end_offset = code.len();
    let rodata_segment = if has_const_data {
        let rodata_file_offset =
            usize::try_from(align_up_4096(text_end_offset as u64)).map_err(|_e| {
                AotError::UnsupportedGraph("const_data segment offset exceeds address space")
            })?;
        code.resize(rodata_file_offset, 0);
        for (patch_pos, seg_offset) in patches.rodata_patches {
            let target_pos = rodata_file_offset.saturating_add(seg_offset as usize);
            patch_rel32(&mut code, patch_pos, target_pos)?;
        }
        code.extend_from_slice(&program.const_data);
        Some((rodata_file_offset as u64, program.const_data.len() as u64))
    } else {
        None
    };

    let headers_written = if let Some(ref prep) = dyn_prep {
        if shared_lib {
            finalize_shared_lib_elf64(
                &mut code,
                prep,
                text_end_offset,
                rodata_segment,
                &patches.got_patches,
                &export_stub_spans,
            )?;
        } else {
            finalize_dynamic_elf64(
                &mut code,
                prep,
                text_end_offset,
                rodata_segment,
                &patches.got_patches,
            )?;
        }
        true
    } else {
        false
    };

    Ok(ScalarElfLayout {
        elf: code,
        code_offset,
        text_end_offset,
        rodata_segment,
        headers_written,
        avx2_vectorized: any_avx2_vectorized,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ColFuncPhase {
    Control,
    PreLoopScalar,
    Column,
    Reduce,
    PostReduceScalar,
}

#[derive(Debug, Clone, Copy)]
struct ColFuncReduction {
    reduce_idx: usize,
    reduce_input_idx: usize,
    reduction: AotReduction,
    is_compacted: bool,
}

const COL_ARG_DISPS: [i32; 4] = [-16, -24, -32, -72];
const COL_BASE_GPRS: [u8; 5] = [REG_R12, REG_R13, REG_R8, REG_R9, REG_R10];

#[inline]
fn col_node_spill_home(idx: usize) -> Result<ScHome, AotError> {
    let slot = u32::try_from(idx)
        .ok()
        .and_then(|i| i.checked_mul(4))
        .and_then(|v| v.checked_add(15))
        .ok_or(AotError::UnsupportedGraph(
            "columnar kernel node index overflow",
        ))?;
    Ok(ScHome::Spill(slot))
}

fn emit_vex_vmovupd_mem(
    code: &mut Vec<u8>,
    is_store: bool,
    ymm_reg: u8,
    base_gpr: u8,
    index_gpr: u8,
    scale_bits: u8,
) {
    let r_inv = if (ymm_reg & 8) == 0 { 0x80 } else { 0x00 };
    let x_inv = if (index_gpr & 8) == 0 { 0x40 } else { 0x00 };
    let b_inv = if (base_gpr & 8) == 0 { 0x20 } else { 0x00 };
    let byte1 = r_inv | x_inv | b_inv | 0x01; // mmmmm = 0F
    let byte2 = 0x7D; // W=0, ~vvvv=1111, L=1 (256-bit), pp=01 (66)
    let op = if is_store { 0x11 } else { 0x10 };
    let mod_bits = if (base_gpr & 7) == 5 { 0x40 } else { 0x00 };
    let modrm = mod_bits | ((ymm_reg & 7) << 3) | 0x04;
    let sib = ((scale_bits & 3) << 6) | ((index_gpr & 7) << 3) | (base_gpr & 7);
    code.extend_from_slice(&[0xC4, byte1, byte2, op, modrm, sib]);
    if mod_bits == 0x40 {
        code.push(0x00);
    }
}

fn emit_avx2_load_boolmask4_ymm(code: &mut Vec<u8>, dst_ymm: u8, base_gpr: u8) {
    let r_inv = if (dst_ymm & 8) == 0 { 0x80 } else { 0x00 };
    let b_inv = if (base_gpr & 8) == 0 { 0x20 } else { 0x00 };
    // vpmovzxbq ymm_dst, dword ptr [base_gpr + rcx]
    let byte1 = r_inv | 0x40 | b_inv | 0x02; // ~X=1, mmmmm=0F38
    let byte2 = 0x7D; // W=0, ~vvvv=1111, L=1, pp=01
    let mod_bits = if (base_gpr & 7) == 5 { 0x40 } else { 0x00 };
    let modrm = mod_bits | ((dst_ymm & 7) << 3) | 0x04;
    let sib = (1 << 3) | (base_gpr & 7); // scale=1, index=rcx, base=base_gpr
    code.extend_from_slice(&[0xC4, byte1, byte2, 0x32, modrm, sib]);
    if mod_bits == 0x40 {
        code.push(0x00);
    }
    // vpxor ymm1, ymm1, ymm1
    code.extend_from_slice(&[0xC5, 0xF5, 0xEF, 0xC9]);
    // vpcmpgtq ymm_dst, ymm_dst, ymm1 (0 -> 0, 1..=255 -> 0xFFFF_FFFF_FFFF_FFFF)
    let cmp_b1 = r_inv | 0x62; // ~X=1, ~B=1, mmmmm=0F38
    let cmp_b2 = (((!dst_ymm) & 0x0F) << 3) | 0x05; // W=0, ~vvvv=!dst, L=1, pp=01
    let cmp_modrm = 0xC0 | ((dst_ymm & 7) << 3) | 1;
    code.extend_from_slice(&[0xC4, cmp_b1, cmp_b2, 0x37, cmp_modrm]);
}

fn emit_avx2_store_boolmask4_ymm(code: &mut Vec<u8>, src_ymm: u8, base_gpr: u8) {
    // vmovmskpd edx, ymm_src
    let b_inv = if (src_ymm & 8) == 0 { 0x20 } else { 0x00 };
    let byte1 = 0xC0 | b_inv | 0x01; // ~R=1, ~X=1, mmmmm=0F
    let byte2 = 0x7D; // W=0, ~vvvv=1111, L=1, pp=01
    let modrm = 0xC0 | (2 << 3) | (src_ymm & 7); // reg = edx (2)
    code.extend_from_slice(&[0xC4, byte1, byte2, 0x50, modrm]);
    // Spread 4 low mask bits (b0..b3) into 4 exact 0x00/0x01 bytes with zero carries:
    // imul edx, edx, 0x0020_4081
    code.extend_from_slice(&[0x69, 0xD2, 0x81, 0x40, 0x20, 0x00]);
    // and edx, 0x0101_0101
    code.extend_from_slice(&[0x81, 0xE2, 0x01, 0x01, 0x01, 0x01]);
    // mov dword ptr [base_gpr + rcx], edx
    if base_gpr >= 8 {
        code.push(0x41);
    }
    let mod_bits = if (base_gpr & 7) == 5 { 0x40 } else { 0x00 };
    code.extend_from_slice(&[0x89, mod_bits | (2 << 3) | 0x04, (1 << 3) | (base_gpr & 7)]);
    if mod_bits == 0x40 {
        code.push(0x00);
    }
}

fn emit_sse2_movsd_mem(code: &mut Vec<u8>, is_store: bool, xmm: u8, base_gpr: u8) {
    code.push(0xF2);
    let rex = sc_rex(false, xmm, REG_RCX, base_gpr);
    if rex != 0x40 {
        code.push(rex);
    }
    let op = if is_store { 0x11 } else { 0x10 };
    let mod_bits = if (base_gpr & 7) == 5 { 0x40 } else { 0x00 };
    code.extend_from_slice(&[
        0x0F,
        op,
        mod_bits | ((xmm & 7) << 3) | 0x04,
        0xC8 | (base_gpr & 7),
    ]);
    if mod_bits == 0x40 {
        code.push(0x00);
    }
}

fn emit_load_boolmask1_mem(code: &mut Vec<u8>, base_gpr: u8, dst_disp: i32) {
    // movzx edx, byte ptr [base_gpr + rcx]
    if base_gpr >= 8 {
        code.push(0x41);
    }
    let mod_bits = if (base_gpr & 7) == 5 { 0x40 } else { 0x00 };
    code.extend_from_slice(&[
        0x0F,
        0xB6,
        mod_bits | (2 << 3) | 0x04,
        (1 << 3) | (base_gpr & 7),
    ]);
    if mod_bits == 0x40 {
        code.push(0x00);
    }
    // neg rdx; sbb rdx, rdx (0 -> 0, nonzero -> 0xFFFF_FFFF_FFFF_FFFF)
    code.extend_from_slice(&[0x48, 0xF7, 0xDA, 0x48, 0x19, 0xD2]);
    emit_store_rbp_gpr(code, dst_disp, REG_RDX);
}

fn emit_store_boolmask1_mem(code: &mut Vec<u8>, base_gpr: u8, src_disp: i32) {
    emit_load_gpr_rbp(code, REG_RDX, src_disp);
    // test rdx, rdx; setne dl
    code.extend_from_slice(&[0x48, 0x85, 0xD2, 0x0F, 0x95, 0xC2]);
    // mov byte ptr [base_gpr + rcx], dl
    if base_gpr >= 8 {
        code.push(0x41);
    }
    let mod_bits = if (base_gpr & 7) == 5 { 0x40 } else { 0x00 };
    code.extend_from_slice(&[0x88, mod_bits | (2 << 3) | 0x04, (1 << 3) | (base_gpr & 7)]);
    if mod_bits == 0x40 {
        code.push(0x00);
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "emits all scalar pre-loop and post-reduction opcodes inside a Columnar Kernel Func"
)]
fn emit_col_scalar_node(
    code: &mut Vec<u8>,
    frame: &crate::bytecode::NodeFrame,
    idx: usize,
    elems: &[ElemType],
    used_as_col_scalar: &[bool],
    local_node_disp: &mut [Option<(i32, bool)>; 64],
    is_post_reduce: bool,
) -> Result<(), AotError> {
    let disp = node_disp(idx);
    let a = frame.in_a as usize;
    let b = frame.in_b as usize;
    let disp_a = node_disp(a);
    let disp_b = node_disp(b);
    let elem = elems.get(idx).copied().unwrap_or(ElemType::F64);
    let elem_a = elems.get(a).copied().unwrap_or(ElemType::F64);

    let load_bool_scalar_rax = |out: &mut Vec<u8>, src_idx: usize, src_disp: i32| {
        emit_load_gpr_rbp(out, REG_RAX, src_disp);
        if is_post_reduce && used_as_col_scalar.get(src_idx).copied().unwrap_or(false) {
            // Normalize broadcast 0xFFFF_FFFF_FFFF_FFFF back to canonical 0/1 BoolMask scalar.
            out.extend_from_slice(&[0x48, 0x85, 0xC0, 0x0F, 0x95, 0xC0, 0x0F, 0xB6, 0xC0]);
        }
    };

    match frame.opcode {
        Opcode::ConstF64 => {
            let bits = frame.decode_const_f64().to_bits();
            emit_movabs_reg(code, REG_RAX, bits);
            emit_store_rbp_gpr(code, disp, REG_RAX);
        }
        Opcode::ConstI64 => {
            let val = frame.decode_const_i64();
            #[expect(
                clippy::cast_sign_loss,
                reason = "preserving exact 64-bit two's-complement bit pattern"
            )]
            emit_movabs_reg(code, REG_RAX, val as u64);
            emit_store_rbp_gpr(code, disp, REG_RAX);
        }
        Opcode::LocalGet => {
            let (src_disp, needs_norm) =
                local_node_disp
                    .get(a)
                    .copied()
                    .flatten()
                    .ok_or(AotError::UnsupportedGraph(
                        "uninitialized LocalGet in columnar kernel",
                    ))?;
            emit_load_gpr_rbp(code, REG_RAX, src_disp);
            if elem == ElemType::BoolMask && is_post_reduce && needs_norm {
                code.extend_from_slice(&[0x48, 0x85, 0xC0, 0x0F, 0x95, 0xC0, 0x0F, 0xB6, 0xC0]);
            }
            emit_store_rbp_gpr(code, disp, REG_RAX);
        }
        Opcode::LocalSet => {
            if elem == ElemType::BoolMask {
                load_bool_scalar_rax(code, b, disp_b);
            } else {
                emit_load_gpr_rbp(code, REG_RAX, disp_b);
            }
            emit_store_rbp_gpr(code, disp, REG_RAX);
            if let Some(slot) = local_node_disp.get_mut(a) {
                *slot = Some((
                    disp,
                    !is_post_reduce && used_as_col_scalar.get(idx).copied().unwrap_or(false),
                ));
            }
        }
        Opcode::RegionLen => {
            let off_len = sc_region_off(a, 8);
            emit_load_reg_r15(code, REG_RAX, off_len);
            emit_store_rbp_gpr(code, disp, REG_RAX);
        }
        Opcode::Add | Opcode::Sub | Opcode::Mul | Opcode::Div => {
            if elem == ElemType::F64 {
                let op = match frame.opcode {
                    Opcode::Add => 0x58,
                    Opcode::Sub => 0x5C,
                    Opcode::Mul => 0x59,
                    _ => 0x5E,
                };
                emit_load_xmm0_rbp(code, disp_a);
                code.extend_from_slice(&[0xF2, 0x0F, op, 0x85]);
                code.extend_from_slice(&disp_b.to_le_bytes());
                emit_store_xmm0_rbp(code, disp);
            } else if frame.opcode == Opcode::Div {
                let ha = col_node_spill_home(a)?;
                let hb = col_node_spill_home(b)?;
                let hd = col_node_spill_home(idx)?;
                emit_sc_int_div_rem(code, elem == ElemType::U8, false, ha, hb, hd, false, 0)?;
            } else {
                emit_load_gpr_rbp(code, REG_RAX, disp_a);
                match frame.opcode {
                    Opcode::Add => emit_alu64_rm_rbp(code, 0x03, REG_RAX, disp_b),
                    Opcode::Sub => emit_alu64_rm_rbp(code, 0x2B, REG_RAX, disp_b),
                    _ => emit_imul64_rm_rbp(code, REG_RAX, disp_b),
                }
                if elem == ElemType::U8 {
                    emit_movzx_gpr32_gpr8(code, REG_RAX, REG_RAX);
                }
                emit_store_rbp_gpr(code, disp, REG_RAX);
            }
        }
        Opcode::Rem => {
            let ha = col_node_spill_home(a)?;
            let hb = col_node_spill_home(b)?;
            let hd = col_node_spill_home(idx)?;
            emit_sc_int_div_rem(code, elem == ElemType::U8, true, ha, hb, hd, false, 0)?;
        }
        Opcode::BitAnd | Opcode::BitOr | Opcode::BitXor => {
            emit_load_gpr_rbp(code, REG_RAX, disp_a);
            let op = match frame.opcode {
                Opcode::BitAnd => 0x23,
                Opcode::BitOr => 0x0B,
                _ => 0x33,
            };
            emit_alu64_rm_rbp(code, op, REG_RAX, disp_b);
            if elem == ElemType::U8 {
                emit_movzx_gpr32_gpr8(code, REG_RAX, REG_RAX);
            }
            emit_store_rbp_gpr(code, disp, REG_RAX);
        }
        Opcode::Shl | Opcode::ShrU | Opcode::ShrS => {
            emit_load_gpr_rbp(code, REG_RAX, disp_a);
            emit_load_gpr_rbp(code, REG_RCX, disp_b);
            if elem == ElemType::U8 {
                // and ecx, 7
                code.extend_from_slice(&[0x83, 0xE1, 0x07]);
                let ext = if frame.opcode == Opcode::Shl {
                    0xE0
                } else {
                    0xE8
                };
                code.extend_from_slice(&[0xD2, ext]); // shl/shr al, cl
                emit_movzx_gpr32_gpr8(code, REG_RAX, REG_RAX);
            } else {
                let ext = match frame.opcode {
                    Opcode::Shl => 0xE0,
                    Opcode::ShrU => 0xE8,
                    _ => 0xF8,
                };
                code.extend_from_slice(&[0x48, 0xD3, ext]); // shl/shr/sar rax, cl
            }
            emit_store_rbp_gpr(code, disp, REG_RAX);
        }
        Opcode::Min | Opcode::Max => {
            let op = if frame.opcode == Opcode::Min {
                0x5D
            } else {
                0x5F
            };
            emit_load_xmm0_rbp(code, disp_a);
            code.extend_from_slice(&[0xF2, 0x0F, op, 0x85]);
            code.extend_from_slice(&disp_b.to_le_bytes());
            emit_store_xmm0_rbp(code, disp);
        }
        Opcode::Fma => {
            let (in_b, in_c) = frame.decode_fma_bc();
            let disp_b_fma = node_disp(in_b as usize);
            let disp_c_fma = node_disp(in_c as usize);
            emit_load_xmm0_rbp(code, disp_a);
            code.extend_from_slice(&[0xF2, 0x0F, 0x10, 0x8D]);
            code.extend_from_slice(&disp_b_fma.to_le_bytes());
            emit_vex_fma213_xmm_rm_rbp(code, 0, 1, disp_c_fma);
            emit_store_xmm0_rbp(code, disp);
        }
        Opcode::Abs => {
            emit_load_gpr_rbp(code, REG_RAX, disp_a);
            code.extend_from_slice(&[0x48, 0x0F, 0xBA, 0xF0, 0x3F]); // btr rax, 63
            emit_store_rbp_gpr(code, disp, REG_RAX);
        }
        Opcode::Sqrt => {
            code.extend_from_slice(&[0xF2, 0x0F, 0x51, 0x85]);
            code.extend_from_slice(&disp_a.to_le_bytes());
            emit_store_xmm0_rbp(code, disp);
        }
        Opcode::Floor | Opcode::Ceil => {
            let imm8 = if frame.opcode == Opcode::Floor {
                0x09
            } else {
                0x0A
            };
            emit_load_xmm0_rbp(code, disp_a);
            code.extend_from_slice(&[0x66, 0x0F, 0x3A, 0x0B, 0xC0, imm8]);
            emit_store_xmm0_rbp(code, disp);
        }
        Opcode::Ln => emit_x87_ln_slot(code, disp_a, disp),
        Opcode::Exp => emit_x87_exp_slot(code, disp_a, disp),
        Opcode::CmpGt | Opcode::CmpLt | Opcode::CmpEq | Opcode::CmpLtU => {
            if elem_a == ElemType::F64 {
                match frame.opcode {
                    Opcode::CmpGt => {
                        emit_load_xmm0_rbp(code, disp_b);
                        code.extend_from_slice(&[0xF2, 0x0F, 0x10, 0x8D]);
                        code.extend_from_slice(&disp_a.to_le_bytes());
                        code.extend_from_slice(&[0xF2, 0x0F, 0xC2, 0xC1, 0x01]);
                    }
                    Opcode::CmpLt => {
                        emit_load_xmm0_rbp(code, disp_a);
                        code.extend_from_slice(&[0xF2, 0x0F, 0x10, 0x8D]);
                        code.extend_from_slice(&disp_b.to_le_bytes());
                        code.extend_from_slice(&[0xF2, 0x0F, 0xC2, 0xC1, 0x01]);
                    }
                    _ => {
                        emit_load_xmm0_rbp(code, disp_a);
                        code.extend_from_slice(&[0xF2, 0x0F, 0x10, 0x8D]);
                        code.extend_from_slice(&disp_b.to_le_bytes());
                        code.extend_from_slice(&[0xF2, 0x0F, 0xC2, 0xC1, 0x00]);
                    }
                }
                emit_movq_gpr_xmm(code, REG_RAX, 0);
                // Convert 0 / 0xFFFF_FFFF_FFFF_FFFF -> 0 / 1
                code.extend_from_slice(&[0x83, 0xE0, 0x01]); // and eax, 1
                emit_store_rbp_gpr(code, disp, REG_RAX);
            } else {
                let ha = col_node_spill_home(a)?;
                let hb = col_node_spill_home(b)?;
                let cc = emit_sc_int_cmp(code, frame.opcode, elem_a, ha, hb, 0);
                // setcc al; movzx eax, al
                code.extend_from_slice(&[0x0F, 0x90 | (cc & 0x0F), 0xC0, 0x0F, 0xB6, 0xC0]);
                emit_store_rbp_gpr(code, disp, REG_RAX);
            }
        }
        Opcode::MaskAnd | Opcode::MaskOr => {
            load_bool_scalar_rax(code, a, disp_a);
            emit_mov_gpr_gpr(code, REG_RDX, REG_RAX);
            load_bool_scalar_rax(code, b, disp_b);
            if frame.opcode == Opcode::MaskAnd {
                emit_alu64_rr(code, 0x23, REG_RAX, REG_RDX);
            } else {
                emit_alu64_rr(code, 0x0B, REG_RAX, REG_RDX);
            }
            emit_store_rbp_gpr(code, disp, REG_RAX);
        }
        Opcode::MaskNot => {
            load_bool_scalar_rax(code, a, disp_a);
            code.extend_from_slice(&[0x48, 0x83, 0xF0, 0x01]); // xor rax, 1
            emit_store_rbp_gpr(code, disp, REG_RAX);
        }
        Opcode::SelectZero => {
            load_bool_scalar_rax(code, a, disp_a);
            // neg rax; sbb rax, rax (0 or !0)
            code.extend_from_slice(&[0x48, 0xF7, 0xD8, 0x48, 0x19, 0xC0]);
            if elem == ElemType::BoolMask {
                emit_mov_gpr_gpr(code, REG_RDX, REG_RAX);
                load_bool_scalar_rax(code, b, disp_b);
                emit_alu64_rr(code, 0x23, REG_RAX, REG_RDX);
            } else {
                emit_alu64_rm_rbp(code, 0x23, REG_RAX, disp_b);
            }
            emit_store_rbp_gpr(code, disp, REG_RAX);
        }
        Opcode::Cast => {
            let ha = if elem_a == ElemType::BoolMask
                && is_post_reduce
                && used_as_col_scalar.get(a).copied().unwrap_or(false)
            {
                load_bool_scalar_rax(code, a, disp_a);
                ScHome::AliasGpr(REG_RAX)
            } else {
                col_node_spill_home(a)?
            };
            let hd = col_node_spill_home(idx)?;
            emit_sc_cast(code, elem_a, elem, ha, hd, 0)?;
        }
        Opcode::AssertContract => {
            if elem_a == ElemType::BoolMask {
                load_bool_scalar_rax(code, a, disp_a);
            } else {
                emit_load_gpr_rbp(code, REG_RAX, disp_a);
            }
            emit_store_rbp_gpr(code, disp, REG_RAX);
            if elem_a == ElemType::F64 {
                emit_movabs_reg(code, REG_RDX, 0x7FF0_0000_0000_0000_u64);
                code.extend_from_slice(&[0x48, 0x21, 0xD0, 0x48, 0x39, 0xD0, 0x75, 0x0C]);
                emit_sys_exit(code, AOT_EXIT_CONTRACT_FAILED as u32);
            }
        }
        _ => {
            return Err(AotError::UnsupportedGraph(
                "unsupported scalar opcode in Columnar Kernel Func",
            ));
        }
    }
    Ok(())
}

/// Compiles a verified **Columnar Kernel `Func`** (`RegionColumn` / `RegionColumnStore`) into
/// native `x86_64` 256-bit AVX2 `YMM` machine code conforming to Rul's internal `Func` ABI
/// (`SC_ARG_GPRS`, `r14` budget, `r15` region table, return in `rax`, 32-byte `rsp` alignment,
/// `vzeroupper` before `ret`).
///
/// Returns `Ok(true)` when the 256-bit AVX2 vector loop was emitted (`filter_mask_node.is_none()`).
#[expect(
    clippy::too_many_lines,
    reason = "self-contained single-pass Columnar Kernel Func AVX2 + scalar-tail emitter"
)]
fn emit_sc_columnar_func(
    code: &mut Vec<u8>,
    unit_nodes: &[crate::bytecode::NodeFrame],
    regions: &[Option<AotRegionDecl>; MAX_REGION_SLOTS],
    sig: FuncSigInfo,
    stack_overflow_stub: usize,
) -> Result<bool, AotError> {
    let node_count = unit_nodes.len();
    if node_count < 2 {
        return Err(AotError::UnsupportedGraph("malformed Columnar Kernel Func"));
    }

    // 1. Single forward pass over `unit_nodes`: classify phases, types, region slots, and reductions.
    let mut phases = vec![ColFuncPhase::Control; node_count];
    let mut elems = vec![ElemType::F64; node_count];
    let mut is_compacted = vec![false; node_count];
    let mut local_elems: [Option<ElemType>; 64] = [None; 64];
    let mut local_post_reduce = [false; 64];
    for i in 0..usize::from(sig.arity) {
        if let (Some(slot), Some(&el)) = (local_elems.get_mut(i), sig.params.get(i)) {
            *slot = Some(el);
        }
    }

    let mut len_key: u16 = CALL_ARG_SENTINEL;
    let mut seen_slots_mask: u64 = 0;
    let mut region_slots: Vec<u16> = Vec::new();
    let mut reductions: Vec<ColFuncReduction> = Vec::new();
    let mut filter_mask_node: Option<usize> = None;
    let mut pre_loop_nodes: Vec<usize> = Vec::new();
    let mut post_reduce_nodes: Vec<usize> = Vec::new();
    let mut store_nodes: Vec<usize> = Vec::new();
    let mut return_node: Option<usize> = None;
    let mut total_red_count = 0usize;
    let mut has_any_ln_or_exp = false;
    let mut reached_return = false;

    for (idx, frame) in unit_nodes.iter().enumerate() {
        if matches!(
            frame.opcode,
            Opcode::ReduceSum | Opcode::ReduceMax | Opcode::ReduceMin
        ) {
            total_red_count = total_red_count.saturating_add(1);
        }
        if matches!(frame.opcode, Opcode::Ln | Opcode::Exp) {
            has_any_ln_or_exp = true;
        }
        if reached_return {
            continue;
        }

        let a = frame.in_a as usize;
        let b = frame.in_b as usize;
        let phase_a = phases.get(a).copied();
        let phase_b = phases.get(b).copied();
        let elem_a = elems.get(a).copied().unwrap_or(ElemType::F64);
        let elem_b = elems.get(b).copied().unwrap_or(ElemType::F64);
        let comp_a = is_compacted.get(a).copied().unwrap_or(false);
        let comp_b = is_compacted.get(b).copied().unwrap_or(false);

        let (phase, elem, compacted) = match frame.opcode {
            Opcode::Func => (ColFuncPhase::Control, ElemType::I64, false),
            Opcode::Return => {
                if sig.ret_elem.is_some() {
                    return_node = Some(a);
                }
                reached_return = true;
                (ColFuncPhase::Control, ElemType::I64, false)
            }
            Opcode::End => {
                if sig.ret_elem.is_some() && frame.in_b != 0 {
                    return_node = Some(a);
                }
                reached_return = true;
                (ColFuncPhase::Control, ElemType::I64, false)
            }
            Opcode::ConstF64 => {
                pre_loop_nodes.push(idx);
                (ColFuncPhase::PreLoopScalar, ElemType::F64, false)
            }
            Opcode::ConstI64 => {
                pre_loop_nodes.push(idx);
                (ColFuncPhase::PreLoopScalar, ElemType::I64, false)
            }
            Opcode::LocalGet => {
                let el = local_elems
                    .get(a)
                    .copied()
                    .flatten()
                    .unwrap_or(ElemType::I64);
                let is_post = local_post_reduce.get(a).copied().unwrap_or(false);
                if is_post {
                    post_reduce_nodes.push(idx);
                    (ColFuncPhase::PostReduceScalar, el, false)
                } else {
                    pre_loop_nodes.push(idx);
                    (ColFuncPhase::PreLoopScalar, el, false)
                }
            }
            Opcode::LocalSet => {
                if let Some(slot) = local_elems.get_mut(a) {
                    *slot = Some(elem_b);
                }
                let is_post = matches!(
                    phase_b,
                    Some(ColFuncPhase::Reduce | ColFuncPhase::PostReduceScalar)
                );
                if let Some(flag) = local_post_reduce.get_mut(a) {
                    *flag = is_post;
                }
                if is_post {
                    post_reduce_nodes.push(idx);
                    (ColFuncPhase::PostReduceScalar, elem_b, false)
                } else {
                    pre_loop_nodes.push(idx);
                    (ColFuncPhase::PreLoopScalar, elem_b, false)
                }
            }
            Opcode::RegionLen => {
                pre_loop_nodes.push(idx);
                (ColFuncPhase::PreLoopScalar, ElemType::I64, false)
            }
            Opcode::RegionColumn => {
                let slot = u16::try_from(frame.in_a).unwrap_or(0);
                len_key = u16::try_from(frame.in_b).unwrap_or(CALL_ARG_SENTINEL);
                if usize::from(slot) < MAX_REGION_SLOTS && (seen_slots_mask & (1u64 << slot)) == 0 {
                    seen_slots_mask |= 1u64 << slot;
                    region_slots.push(slot);
                }
                let decl = regions
                    .get(usize::from(slot))
                    .and_then(|d| *d)
                    .ok_or(AotError::UnsupportedGraph("undeclared RegionColumn slot"))?;
                (ColFuncPhase::Column, decl.elem, false)
            }
            Opcode::RegionColumnStore => {
                let (slot_raw, len_raw) = frame.decode_in_a_u16_pair();
                let slot = u16::try_from(slot_raw).unwrap_or(0);
                len_key = u16::try_from(len_raw).unwrap_or(CALL_ARG_SENTINEL);
                if usize::from(slot) < MAX_REGION_SLOTS && (seen_slots_mask & (1u64 << slot)) == 0 {
                    seen_slots_mask |= 1u64 << slot;
                    region_slots.push(slot);
                }
                let decl = regions.get(usize::from(slot)).and_then(|d| *d).ok_or(
                    AotError::UnsupportedGraph("undeclared RegionColumnStore slot"),
                )?;
                store_nodes.push(idx);
                (ColFuncPhase::Column, decl.elem, false)
            }
            Opcode::FilterCompact => {
                if phase_a != Some(ColFuncPhase::Column) && phase_b != Some(ColFuncPhase::Column) {
                    return Err(AotError::UnsupportedGraph(
                        "FilterCompact in Columnar Kernel Func requires Column operand",
                    ));
                }
                if matches!(
                    phase_a,
                    Some(ColFuncPhase::Reduce | ColFuncPhase::PostReduceScalar)
                ) || matches!(
                    phase_b,
                    Some(ColFuncPhase::Reduce | ColFuncPhase::PostReduceScalar)
                ) {
                    return Err(AotError::UnsupportedGraph(
                        "FilterCompact in Columnar Kernel Func depends on reduction output",
                    ));
                }
                if let Some(prev) = filter_mask_node {
                    if prev != a {
                        return Err(AotError::UnsupportedGraph(
                            "Columnar Kernel Func supports at most one distinct FilterCompact mask",
                        ));
                    }
                } else {
                    filter_mask_node = Some(a);
                }
                (ColFuncPhase::Column, elem_b, true)
            }
            Opcode::ReduceSum | Opcode::ReduceMax | Opcode::ReduceMin => {
                if phase_a != Some(ColFuncPhase::Column) {
                    return Err(AotError::UnsupportedGraph(
                        "Reduce* in Columnar Kernel Func requires Column operand",
                    ));
                }
                let reduction = match frame.opcode {
                    Opcode::ReduceSum => AotReduction::Sum,
                    Opcode::ReduceMax => AotReduction::Max,
                    _ => AotReduction::Min,
                };
                reductions.push(ColFuncReduction {
                    reduce_idx: idx,
                    reduce_input_idx: a,
                    reduction,
                    is_compacted: comp_a,
                });
                (ColFuncPhase::Reduce, ElemType::F64, false)
            }
            Opcode::Add | Opcode::Sub | Opcode::Mul | Opcode::Div | Opcode::Min | Opcode::Max => {
                if phase_a == Some(ColFuncPhase::Column) || phase_b == Some(ColFuncPhase::Column) {
                    if matches!(
                        phase_a,
                        Some(ColFuncPhase::Reduce | ColFuncPhase::PostReduceScalar)
                    ) || matches!(
                        phase_b,
                        Some(ColFuncPhase::Reduce | ColFuncPhase::PostReduceScalar)
                    ) {
                        return Err(AotError::UnsupportedGraph(
                            "column arithmetic in Columnar Kernel Func depends on reduction output",
                        ));
                    }
                    (ColFuncPhase::Column, ElemType::F64, comp_a || comp_b)
                } else if matches!(
                    phase_a,
                    Some(ColFuncPhase::Reduce | ColFuncPhase::PostReduceScalar)
                ) || matches!(
                    phase_b,
                    Some(ColFuncPhase::Reduce | ColFuncPhase::PostReduceScalar)
                ) {
                    post_reduce_nodes.push(idx);
                    (ColFuncPhase::PostReduceScalar, elem_a, false)
                } else {
                    pre_loop_nodes.push(idx);
                    (ColFuncPhase::PreLoopScalar, elem_a, false)
                }
            }
            Opcode::Fma => {
                let (in_b, in_c) = frame.decode_fma_bc();
                let pb = phases.get(in_b as usize).copied();
                let pc = phases.get(in_c as usize).copied();
                let cb = is_compacted.get(in_b as usize).copied().unwrap_or(false);
                let cc = is_compacted.get(in_c as usize).copied().unwrap_or(false);
                if phase_a == Some(ColFuncPhase::Column)
                    || pb == Some(ColFuncPhase::Column)
                    || pc == Some(ColFuncPhase::Column)
                {
                    if matches!(
                        phase_a,
                        Some(ColFuncPhase::Reduce | ColFuncPhase::PostReduceScalar)
                    ) || matches!(
                        pb,
                        Some(ColFuncPhase::Reduce | ColFuncPhase::PostReduceScalar)
                    ) || matches!(
                        pc,
                        Some(ColFuncPhase::Reduce | ColFuncPhase::PostReduceScalar)
                    ) {
                        return Err(AotError::UnsupportedGraph(
                            "column Fma in Columnar Kernel Func depends on reduction output",
                        ));
                    }
                    (ColFuncPhase::Column, ElemType::F64, comp_a || cb || cc)
                } else if matches!(
                    phase_a,
                    Some(ColFuncPhase::Reduce | ColFuncPhase::PostReduceScalar)
                ) || matches!(
                    pb,
                    Some(ColFuncPhase::Reduce | ColFuncPhase::PostReduceScalar)
                ) || matches!(
                    pc,
                    Some(ColFuncPhase::Reduce | ColFuncPhase::PostReduceScalar)
                ) {
                    post_reduce_nodes.push(idx);
                    (ColFuncPhase::PostReduceScalar, ElemType::F64, false)
                } else {
                    pre_loop_nodes.push(idx);
                    (ColFuncPhase::PreLoopScalar, ElemType::F64, false)
                }
            }
            Opcode::Abs
            | Opcode::Sqrt
            | Opcode::Floor
            | Opcode::Ceil
            | Opcode::Ln
            | Opcode::Exp => {
                if phase_a == Some(ColFuncPhase::Column) {
                    (ColFuncPhase::Column, ElemType::F64, comp_a)
                } else if matches!(
                    phase_a,
                    Some(ColFuncPhase::Reduce | ColFuncPhase::PostReduceScalar)
                ) {
                    post_reduce_nodes.push(idx);
                    (ColFuncPhase::PostReduceScalar, ElemType::F64, false)
                } else {
                    pre_loop_nodes.push(idx);
                    (ColFuncPhase::PreLoopScalar, ElemType::F64, false)
                }
            }
            Opcode::CmpGt | Opcode::CmpLt | Opcode::CmpEq => {
                if phase_a == Some(ColFuncPhase::Column) || phase_b == Some(ColFuncPhase::Column) {
                    if matches!(
                        phase_a,
                        Some(ColFuncPhase::Reduce | ColFuncPhase::PostReduceScalar)
                    ) || matches!(
                        phase_b,
                        Some(ColFuncPhase::Reduce | ColFuncPhase::PostReduceScalar)
                    ) {
                        return Err(AotError::UnsupportedGraph(
                            "column comparison in Columnar Kernel Func depends on reduction output",
                        ));
                    }
                    (ColFuncPhase::Column, ElemType::BoolMask, comp_a || comp_b)
                } else if matches!(
                    phase_a,
                    Some(ColFuncPhase::Reduce | ColFuncPhase::PostReduceScalar)
                ) || matches!(
                    phase_b,
                    Some(ColFuncPhase::Reduce | ColFuncPhase::PostReduceScalar)
                ) {
                    post_reduce_nodes.push(idx);
                    (ColFuncPhase::PostReduceScalar, ElemType::BoolMask, false)
                } else {
                    pre_loop_nodes.push(idx);
                    (ColFuncPhase::PreLoopScalar, ElemType::BoolMask, false)
                }
            }
            Opcode::MaskAnd | Opcode::MaskOr => {
                if phase_a == Some(ColFuncPhase::Column) || phase_b == Some(ColFuncPhase::Column) {
                    if matches!(
                        phase_a,
                        Some(ColFuncPhase::Reduce | ColFuncPhase::PostReduceScalar)
                    ) || matches!(
                        phase_b,
                        Some(ColFuncPhase::Reduce | ColFuncPhase::PostReduceScalar)
                    ) {
                        return Err(AotError::UnsupportedGraph(
                            "column mask op in Columnar Kernel Func depends on reduction output",
                        ));
                    }
                    (ColFuncPhase::Column, ElemType::BoolMask, comp_a || comp_b)
                } else if matches!(
                    phase_a,
                    Some(ColFuncPhase::Reduce | ColFuncPhase::PostReduceScalar)
                ) || matches!(
                    phase_b,
                    Some(ColFuncPhase::Reduce | ColFuncPhase::PostReduceScalar)
                ) {
                    post_reduce_nodes.push(idx);
                    (ColFuncPhase::PostReduceScalar, ElemType::BoolMask, false)
                } else {
                    pre_loop_nodes.push(idx);
                    (ColFuncPhase::PreLoopScalar, ElemType::BoolMask, false)
                }
            }
            Opcode::SelectZero => {
                if phase_a == Some(ColFuncPhase::Column) || phase_b == Some(ColFuncPhase::Column) {
                    if matches!(
                        phase_a,
                        Some(ColFuncPhase::Reduce | ColFuncPhase::PostReduceScalar)
                    ) || matches!(
                        phase_b,
                        Some(ColFuncPhase::Reduce | ColFuncPhase::PostReduceScalar)
                    ) {
                        return Err(AotError::UnsupportedGraph(
                            "column SelectZero in Columnar Kernel Func depends on reduction output",
                        ));
                    }
                    (ColFuncPhase::Column, elem_b, comp_a || comp_b)
                } else if matches!(
                    phase_a,
                    Some(ColFuncPhase::Reduce | ColFuncPhase::PostReduceScalar)
                ) || matches!(
                    phase_b,
                    Some(ColFuncPhase::Reduce | ColFuncPhase::PostReduceScalar)
                ) {
                    post_reduce_nodes.push(idx);
                    (ColFuncPhase::PostReduceScalar, elem_b, false)
                } else {
                    pre_loop_nodes.push(idx);
                    (ColFuncPhase::PreLoopScalar, elem_b, false)
                }
            }
            Opcode::CmpLtU => {
                if matches!(
                    phase_a,
                    Some(ColFuncPhase::Reduce | ColFuncPhase::PostReduceScalar)
                ) || matches!(
                    phase_b,
                    Some(ColFuncPhase::Reduce | ColFuncPhase::PostReduceScalar)
                ) {
                    post_reduce_nodes.push(idx);
                    (ColFuncPhase::PostReduceScalar, ElemType::BoolMask, false)
                } else {
                    pre_loop_nodes.push(idx);
                    (ColFuncPhase::PreLoopScalar, ElemType::BoolMask, false)
                }
            }
            Opcode::Rem
            | Opcode::BitAnd
            | Opcode::BitOr
            | Opcode::BitXor
            | Opcode::Shl
            | Opcode::ShrU
            | Opcode::ShrS => {
                if matches!(
                    phase_a,
                    Some(ColFuncPhase::Reduce | ColFuncPhase::PostReduceScalar)
                ) || matches!(
                    phase_b,
                    Some(ColFuncPhase::Reduce | ColFuncPhase::PostReduceScalar)
                ) {
                    post_reduce_nodes.push(idx);
                    (ColFuncPhase::PostReduceScalar, elem_a, false)
                } else {
                    pre_loop_nodes.push(idx);
                    (ColFuncPhase::PreLoopScalar, elem_a, false)
                }
            }
            Opcode::MaskNot => {
                if matches!(
                    phase_a,
                    Some(ColFuncPhase::Reduce | ColFuncPhase::PostReduceScalar)
                ) {
                    post_reduce_nodes.push(idx);
                    (ColFuncPhase::PostReduceScalar, ElemType::BoolMask, false)
                } else {
                    pre_loop_nodes.push(idx);
                    (ColFuncPhase::PreLoopScalar, ElemType::BoolMask, false)
                }
            }
            Opcode::Cast => {
                let dst_el = frame.type_lane.elem;
                if matches!(
                    phase_a,
                    Some(ColFuncPhase::Reduce | ColFuncPhase::PostReduceScalar)
                ) {
                    post_reduce_nodes.push(idx);
                    (ColFuncPhase::PostReduceScalar, dst_el, false)
                } else {
                    pre_loop_nodes.push(idx);
                    (ColFuncPhase::PreLoopScalar, dst_el, false)
                }
            }
            Opcode::AssertContract => {
                if phase_a == Some(ColFuncPhase::Column) {
                    return Err(AotError::UnsupportedGraph(
                        "AssertContract on a column in Columnar Kernel Func",
                    ));
                }
                if matches!(
                    phase_a,
                    Some(ColFuncPhase::Reduce | ColFuncPhase::PostReduceScalar)
                ) {
                    post_reduce_nodes.push(idx);
                    (ColFuncPhase::PostReduceScalar, elem_a, false)
                } else {
                    pre_loop_nodes.push(idx);
                    (ColFuncPhase::PreLoopScalar, elem_a, false)
                }
            }
            _ => {
                return Err(AotError::UnsupportedGraph(
                    "unsupported opcode inside Columnar Kernel Func",
                ));
            }
        };

        if let Some(p) = phases.get_mut(idx) {
            *p = phase;
        }
        if let Some(e) = elems.get_mut(idx) {
            *e = elem;
        }
        if let Some(c) = is_compacted.get_mut(idx) {
            *c = compacted;
        }
    }

    if region_slots.is_empty() {
        return Err(AotError::UnsupportedGraph(
            "Columnar Kernel Func has no RegionColumn or RegionColumnStore",
        ));
    }

    // 2. Single backward pass for `eval_in_loop` and `used_as_col_scalar`.
    let mut eval_in_loop = vec![false; node_count];
    let mut used_as_col_scalar = vec![false; node_count];
    for spec in &reductions {
        if let Some(slot) = eval_in_loop.get_mut(spec.reduce_input_idx) {
            *slot = true;
        }
    }
    for &st_idx in &store_nodes {
        if let Some(slot) = eval_in_loop.get_mut(st_idx) {
            *slot = true;
        }
    }
    if let Some(mask_idx) = filter_mask_node {
        if let Some(slot) = eval_in_loop.get_mut(mask_idx) {
            *slot = true;
        }
    }
    let mark_col_input = |op_idx: usize,
                          phases: &[ColFuncPhase],
                          eval_in_loop: &mut [bool],
                          used_as_col_scalar: &mut [bool]| {
        match phases.get(op_idx).copied() {
            Some(ColFuncPhase::Column) => {
                if let Some(s) = eval_in_loop.get_mut(op_idx) {
                    *s = true;
                }
            }
            Some(ColFuncPhase::PreLoopScalar) => {
                if let Some(s) = used_as_col_scalar.get_mut(op_idx) {
                    *s = true;
                }
            }
            _ => {}
        }
    };
    let mut has_live_abs = false;
    let mut has_live_ln = false;
    let mut has_live_exp = false;
    for idx in (0..node_count).rev() {
        if !eval_in_loop.get(idx).copied().unwrap_or(false)
            || phases.get(idx).copied() != Some(ColFuncPhase::Column)
        {
            continue;
        }
        let Some(frame) = unit_nodes.get(idx) else {
            continue;
        };
        match frame.opcode {
            Opcode::RegionColumn => {}
            Opcode::RegionColumnStore => {
                mark_col_input(
                    frame.in_b as usize,
                    &phases,
                    &mut eval_in_loop,
                    &mut used_as_col_scalar,
                );
            }
            Opcode::Abs
            | Opcode::Sqrt
            | Opcode::Floor
            | Opcode::Ceil
            | Opcode::Ln
            | Opcode::Exp => {
                if frame.opcode == Opcode::Abs {
                    has_live_abs = true;
                } else if frame.opcode == Opcode::Ln {
                    has_live_ln = true;
                } else if frame.opcode == Opcode::Exp {
                    has_live_exp = true;
                }
                mark_col_input(
                    frame.in_a as usize,
                    &phases,
                    &mut eval_in_loop,
                    &mut used_as_col_scalar,
                );
            }
            Opcode::Add
            | Opcode::Sub
            | Opcode::Mul
            | Opcode::Div
            | Opcode::Min
            | Opcode::Max
            | Opcode::CmpGt
            | Opcode::CmpLt
            | Opcode::CmpEq
            | Opcode::MaskAnd
            | Opcode::MaskOr
            | Opcode::SelectZero
            | Opcode::FilterCompact => {
                mark_col_input(
                    frame.in_a as usize,
                    &phases,
                    &mut eval_in_loop,
                    &mut used_as_col_scalar,
                );
                mark_col_input(
                    frame.in_b as usize,
                    &phases,
                    &mut eval_in_loop,
                    &mut used_as_col_scalar,
                );
            }
            Opcode::Fma => {
                let (in_b, in_c) = frame.decode_fma_bc();
                mark_col_input(
                    frame.in_a as usize,
                    &phases,
                    &mut eval_in_loop,
                    &mut used_as_col_scalar,
                );
                mark_col_input(
                    in_b as usize,
                    &phases,
                    &mut eval_in_loop,
                    &mut used_as_col_scalar,
                );
                mark_col_input(
                    in_c as usize,
                    &phases,
                    &mut eval_in_loop,
                    &mut used_as_col_scalar,
                );
            }
            _ => {}
        }
    }

    let avx2_vectorized = filter_mask_node.is_none();
    let needs_vec_math = avx2_vectorized && (has_live_ln || has_live_exp);
    let math_frame_bytes = if needs_vec_math {
        MATH_TOTAL_SLOTS.saturating_mul(32)
    } else {
        0
    };
    let raw_frame = 128usize
        .saturating_add(node_count.saturating_mul(32))
        .saturating_add(reductions.len().saturating_mul(64))
        .saturating_add(math_frame_bytes);
    let frame_bytes = u32::try_from(raw_frame.div_ceil(32).saturating_mul(32))
        .map_err(|_e| AotError::UnsupportedGraph("Columnar Kernel Func frame size overflow"))?;
    let fn_frame_units = columnar_func_frame_units(node_count, total_red_count, has_any_ln_or_exp);
    let budget_delta_u32: u32 = (1u32 << 22) | fn_frame_units;

    // 3. Function prologue: `r14` budget check, callee-saved GPRs, 32-byte `rsp` alignment, save args.
    emit_sc_budget_sub_check(
        code,
        REG_R14,
        budget_delta_u32,
        stack_overflow_stub,
        false,
        None,
    )?;
    for &reg in &[REG_RBP, REG_RBX, REG_R12, REG_R13, REG_R8, REG_R9, REG_R10] {
        emit_push_gpr(code, reg);
    }
    // mov rax, rsp; and rsp, -32; mov rbp, rsp; sub rsp, frame_bytes; mov [rbp - 8], rax
    code.extend_from_slice(&[0x48, 0x89, 0xE0, 0x48, 0x83, 0xE4, 0xE0, 0x48, 0x89, 0xE5]);
    code.extend_from_slice(&[0x48, 0x81, 0xEC]);
    code.extend_from_slice(&frame_bytes.to_le_bytes());
    emit_store_rbp_gpr(code, -8, REG_RAX);

    let mut local_node_disp: [Option<(i32, bool)>; 64] = [None; 64];
    for i in 0..usize::from(sig.arity) {
        if let (Some(&arg_gpr), Some(&arg_disp)) = (SC_ARG_GPRS.get(i), COL_ARG_DISPS.get(i)) {
            emit_store_rbp_gpr(code, arg_disp, arg_gpr);
            if let Some(slot) = local_node_disp.get_mut(i) {
                *slot = Some((arg_disp, false));
            }
        }
    }

    // 4. Evaluate all `PreLoopScalar` nodes in topological SSA order.
    for &idx in &pre_loop_nodes {
        let Some(frame) = unit_nodes.get(idx) else {
            continue;
        };
        emit_col_scalar_node(
            code,
            frame,
            idx,
            &elems,
            &used_as_col_scalar,
            &mut local_node_disp,
            false,
        )?;
    }

    // 5. Upfront runtime slice/length bounds check BEFORE any load or store!
    //    `rbx` receives the validated element count `N` (`0 <= N <= region[slot].len`).
    if len_key != CALL_ARG_SENTINEL {
        emit_load_gpr_rbp(code, REG_RBX, node_disp(usize::from(len_key)));
        // test rbx, rbx; jns +12 (reject N < 0)
        code.extend_from_slice(&[0x48, 0x85, 0xDB, 0x79, 0x0C]);
        emit_sys_exit(code, AOT_EXIT_GATHER_OOB as u32);
        for &slot in &region_slots {
            let off_len = sc_region_off(usize::from(slot), 8);
            emit_cmp_reg_r15(code, REG_RBX, off_len);
            // jbe +12 (unsigned N <= region[slot].len)
            code.extend_from_slice(&[0x76, 0x0C]);
            emit_sys_exit(code, AOT_EXIT_GATHER_OOB as u32);
        }
    } else {
        let first_slot = region_slots.first().copied().unwrap_or(0);
        emit_load_reg_r15(code, REG_RBX, sc_region_off(usize::from(first_slot), 8));
        for &slot in region_slots.get(1..).unwrap_or(&[]) {
            let off_len = sc_region_off(usize::from(slot), 8);
            emit_cmp_reg_r15(code, REG_RBX, off_len);
            // je +12 (region[slot].len == region[first_slot].len)
            code.extend_from_slice(&[0x74, 0x0C]);
            emit_sys_exit(code, AOT_EXIT_GATHER_OOB as u32);
        }
    }

    // 6. Broadcast `PreLoopScalar` nodes consumed by `Column` ops into all 4 lanes of their 32B YMM slot.
    if has_live_abs {
        emit_movabs_reg(code, REG_RAX, 0x7FFF_FFFF_FFFF_FFFF_u64);
        for lane_off in [0i32, 8, 16, 24] {
            emit_store_rbp_gpr(code, (-64i32).saturating_add(lane_off), REG_RAX);
        }
    }
    for &idx in &pre_loop_nodes {
        if !used_as_col_scalar.get(idx).copied().unwrap_or(false) {
            continue;
        }
        let disp = node_disp(idx);
        let el = elems.get(idx).copied().unwrap_or(ElemType::F64);
        emit_load_gpr_rbp(code, REG_RAX, disp);
        if el == ElemType::BoolMask {
            // Convert canonical 0/1 to 0x0000_0000_0000_0000 / 0xFFFF_FFFF_FFFF_FFFF.
            code.extend_from_slice(&[0x48, 0xF7, 0xD8, 0x48, 0x19, 0xC0]);
            emit_store_rbp_gpr(code, disp, REG_RAX);
        }
        for lane_off in [8i32, 16, 24] {
            emit_store_rbp_gpr(code, disp.saturating_add(lane_off), REG_RAX);
        }
    }
    if needs_vec_math {
        for &(slot_idx, bits) in MATH_CONST_TABLE {
            let disp = math_slot_disp(node_count, reductions.len(), slot_idx);
            if bits == 0 {
                code.extend_from_slice(&[0x31, 0xC0]); // xor eax, eax
            } else {
                emit_movabs_reg(code, REG_RAX, bits);
            }
            for lane_off in [0i32, 8, 16, 24] {
                emit_store_rbp_gpr(code, disp.saturating_add(lane_off), REG_RAX);
            }
        }
    }

    // 7. Preload up to 5 region base pointers into callee-saved GPRs (`r12, r13, r8, r9, r10`).
    let mut slot_base_gpr: [Option<u8>; MAX_REGION_SLOTS] = [None; MAX_REGION_SLOTS];
    for (k, &slot) in region_slots.iter().enumerate() {
        if let (Some(&gpr), Some(entry)) = (
            COL_BASE_GPRS.get(k),
            slot_base_gpr.get_mut(usize::from(slot)),
        ) {
            emit_load_reg_r15(code, gpr, sc_region_off(usize::from(slot), 0));
            *entry = Some(gpr);
        }
    }

    // 8. Initialize loop index (`rcx = 0`), active counter (`r11 = 0`), and reduction accumulators.
    code.extend_from_slice(&[0x31, 0xC9]); // xor ecx, ecx
    code.extend_from_slice(&[0x45, 0x31, 0xDB]); // xor r11d, r11d
    for (red_k, spec) in reductions.iter().enumerate() {
        let init_bits = match spec.reduction {
            AotReduction::Sum => 0.0_f64.to_bits(),
            AotReduction::Max => f64::NEG_INFINITY.to_bits(),
            AotReduction::Min => f64::INFINITY.to_bits(),
        };
        if init_bits == 0 {
            code.extend_from_slice(&[0x31, 0xC0]);
        } else {
            emit_movabs_reg(code, REG_RAX, init_bits);
        }
        for lane in 0..8i32 {
            emit_store_rbp_gpr(code, red_acc_disp(node_count, red_k, lane), REG_RAX);
        }
    }

    // 9a. Primary 256-Bit AVX2 `YMM` Vector Loop (`4` elements per step; `ymm2..ymm13` linear scan
    //     + `ymm14`/`ymm15` alternating 8-lane reduction accumulators).
    if avx2_vectorized {
        let mut last_use = vec![0usize; node_count];
        for (idx, frame) in unit_nodes.iter().enumerate() {
            if !eval_in_loop.get(idx).copied().unwrap_or(false)
                || phases.get(idx).copied() != Some(ColFuncPhase::Column)
            {
                continue;
            }
            match frame.opcode {
                Opcode::RegionColumn => {}
                Opcode::RegionColumnStore => {
                    if let Some(lu) = last_use.get_mut(frame.in_b as usize) {
                        *lu = idx;
                    }
                }
                Opcode::Abs
                | Opcode::Sqrt
                | Opcode::Floor
                | Opcode::Ceil
                | Opcode::Ln
                | Opcode::Exp => {
                    if let Some(lu) = last_use.get_mut(frame.in_a as usize) {
                        *lu = idx;
                    }
                }
                Opcode::Add
                | Opcode::Sub
                | Opcode::Mul
                | Opcode::Div
                | Opcode::Min
                | Opcode::Max
                | Opcode::CmpGt
                | Opcode::CmpLt
                | Opcode::CmpEq
                | Opcode::MaskAnd
                | Opcode::MaskOr
                | Opcode::SelectZero => {
                    if let Some(lu) = last_use.get_mut(frame.in_a as usize) {
                        *lu = idx;
                    }
                    if let Some(lu) = last_use.get_mut(frame.in_b as usize) {
                        *lu = idx;
                    }
                }
                Opcode::Fma => {
                    let (in_b, in_c) = frame.decode_fma_bc();
                    if let Some(lu) = last_use.get_mut(frame.in_a as usize) {
                        *lu = idx;
                    }
                    if let Some(lu) = last_use.get_mut(in_b as usize) {
                        *lu = idx;
                    }
                    if let Some(lu) = last_use.get_mut(in_c as usize) {
                        *lu = idx;
                    }
                }
                _ => {}
            }
        }
        for spec in &reductions {
            if let Some(lu) = last_use.get_mut(spec.reduce_input_idx) {
                *lu = node_count;
            }
        }

        if reductions.len() == 1 {
            emit_load_ymm_rbp(code, 14, red_acc_disp(node_count, 0, 0));
            emit_load_ymm_rbp(code, 15, red_acc_disp(node_count, 0, 4));
        }

        let mut free_ymm_mask: u16 = 0x3FFC;
        let mut node_ymm: Vec<Option<u8>> = vec![None; node_count];

        let avx2_loop_top = code.len();
        // lea rax, [rcx + 4]; cmp rax, rbx; ja avx2_exit
        code.extend_from_slice(&[
            0x48, 0x8D, 0x41, 0x04, 0x48, 0x39, 0xD8, 0x0F, 0x87, 0, 0, 0, 0,
        ]);
        let ja_avx2_exit_patch = code.len() - 4;

        for (idx, frame) in unit_nodes.iter().enumerate() {
            if !eval_in_loop.get(idx).copied().unwrap_or(false)
                || phases.get(idx).copied() != Some(ColFuncPhase::Column)
            {
                continue;
            }
            let a = frame.in_a as usize;
            let b = frame.in_b as usize;
            let disp = node_disp(idx);
            let disp_a = node_disp(a);
            let disp_b = node_disp(b);

            match frame.opcode {
                Opcode::RegionColumn => {
                    let slot = a;
                    let base_gpr = if let Some(g) = slot_base_gpr.get(slot).copied().flatten() {
                        g
                    } else {
                        emit_load_reg_r15(code, REG_RAX, sc_region_off(slot, 0));
                        REG_RAX
                    };
                    let dst_reg = alloc_ymm_slot(idx, &mut free_ymm_mask, &mut node_ymm);
                    let el = elems.get(idx).copied().unwrap_or(ElemType::F64);
                    if el == ElemType::BoolMask {
                        emit_avx2_load_boolmask4_ymm(code, dst_reg, base_gpr);
                    } else {
                        emit_vex_vmovupd_mem(code, false, dst_reg, base_gpr, REG_RCX, 3);
                    }
                    if dst_reg == 0 {
                        emit_store_ymm_rbp(code, 0, disp);
                    }
                }
                Opcode::RegionColumnStore => {
                    let (slot_raw, _) = frame.decode_in_a_u16_pair();
                    let slot = slot_raw as usize;
                    let reg_val = if let Some(rv) = node_ymm.get(b).copied().flatten() {
                        rv
                    } else {
                        emit_load_ymm_rbp(code, 0, disp_b);
                        0
                    };
                    free_if_dying(b, idx, &last_use, &mut free_ymm_mask, &mut node_ymm);
                    let base_gpr = if let Some(g) = slot_base_gpr.get(slot).copied().flatten() {
                        g
                    } else {
                        emit_load_reg_r15(code, REG_RAX, sc_region_off(slot, 0));
                        REG_RAX
                    };
                    let el = elems.get(idx).copied().unwrap_or(ElemType::F64);
                    if el == ElemType::BoolMask {
                        emit_avx2_store_boolmask4_ymm(code, reg_val, base_gpr);
                    } else {
                        emit_vex_vmovupd_mem(code, true, reg_val, base_gpr, REG_RCX, 3);
                    }
                }
                Opcode::Add
                | Opcode::Sub
                | Opcode::Mul
                | Opcode::Div
                | Opcode::Min
                | Opcode::Max => {
                    let vex_op = match frame.opcode {
                        Opcode::Add => 0x58,
                        Opcode::Sub => 0x5C,
                        Opcode::Mul => 0x59,
                        Opcode::Div => 0x5E,
                        Opcode::Min => 0x5D,
                        _ => 0x5F,
                    };
                    let reg_a = if let Some(ra) = node_ymm.get(a).copied().flatten() {
                        ra
                    } else {
                        emit_load_ymm_rbp(code, 0, disp_a);
                        0
                    };
                    let opt_rb = node_ymm.get(b).copied().flatten();
                    free_if_dying(a, idx, &last_use, &mut free_ymm_mask, &mut node_ymm);
                    if b != a {
                        free_if_dying(b, idx, &last_use, &mut free_ymm_mask, &mut node_ymm);
                    }
                    let dst_reg = alloc_ymm_slot(idx, &mut free_ymm_mask, &mut node_ymm);
                    if let Some(rb) = opt_rb {
                        emit_vex_ymm_rr(code, vex_op, dst_reg, reg_a, rb);
                    } else {
                        emit_vex_ymm_rm_rbp(code, vex_op, dst_reg, reg_a, disp_b);
                    }
                    if dst_reg == 0 {
                        emit_store_ymm_rbp(code, 0, disp);
                    }
                }
                Opcode::Fma => {
                    let (in_b, in_c) = frame.decode_fma_bc();
                    let b_idx = in_b as usize;
                    let c_idx = in_c as usize;
                    let disp_b_fma = node_disp(b_idx);
                    let disp_c_fma = node_disp(c_idx);

                    let reg_a = if let Some(ra) = node_ymm.get(a).copied().flatten() {
                        ra
                    } else {
                        emit_load_ymm_rbp(code, 0, disp_a);
                        0
                    };
                    let reg_b = if let Some(rb) = node_ymm.get(b_idx).copied().flatten() {
                        rb
                    } else if b_idx == a {
                        reg_a
                    } else {
                        emit_load_ymm_rbp(code, 1, disp_b_fma);
                        1
                    };
                    let opt_rc = if c_idx == a {
                        Some(reg_a)
                    } else if c_idx == b_idx {
                        Some(reg_b)
                    } else {
                        node_ymm.get(c_idx).copied().flatten()
                    };

                    free_if_dying(a, idx, &last_use, &mut free_ymm_mask, &mut node_ymm);
                    if b_idx != a {
                        free_if_dying(b_idx, idx, &last_use, &mut free_ymm_mask, &mut node_ymm);
                    }
                    if c_idx != a && c_idx != b_idx {
                        free_if_dying(c_idx, idx, &last_use, &mut free_ymm_mask, &mut node_ymm);
                    }
                    let dst_reg = alloc_ymm_slot(idx, &mut free_ymm_mask, &mut node_ymm);

                    if dst_reg == reg_a {
                        if let Some(rc) = opt_rc {
                            emit_vex_fma_ymm_rr(code, 0xA8, dst_reg, reg_b, rc);
                        } else {
                            emit_vex_fma_ymm_rm_rbp(code, 0xA8, dst_reg, reg_b, disp_c_fma);
                        }
                    } else if dst_reg == reg_b {
                        if let Some(rc) = opt_rc {
                            emit_vex_fma_ymm_rr(code, 0xA8, dst_reg, reg_a, rc);
                        } else {
                            emit_vex_fma_ymm_rm_rbp(code, 0xA8, dst_reg, reg_a, disp_c_fma);
                        }
                    } else if Some(dst_reg) == opt_rc {
                        emit_vex_fma_ymm_rr(code, 0xB8, dst_reg, reg_a, reg_b);
                    } else {
                        emit_vex_ymm_rr(code, 0x28, dst_reg, 0, reg_a);
                        if let Some(rc) = opt_rc {
                            emit_vex_fma_ymm_rr(code, 0xA8, dst_reg, reg_b, rc);
                        } else {
                            emit_vex_fma_ymm_rm_rbp(code, 0xA8, dst_reg, reg_b, disp_c_fma);
                        }
                    }
                    if dst_reg == 0 {
                        emit_store_ymm_rbp(code, 0, disp);
                    }
                }
                Opcode::CmpGt | Opcode::CmpLt | Opcode::CmpEq => {
                    let (lhs, disp_lhs, rhs, disp_rhs, imm8) = match frame.opcode {
                        Opcode::CmpGt => (b, disp_b, a, disp_a, 0x01u8),
                        Opcode::CmpLt => (a, disp_a, b, disp_b, 0x01u8),
                        _ => (a, disp_a, b, disp_b, 0x00u8),
                    };
                    let reg_lhs = if let Some(rl) = node_ymm.get(lhs).copied().flatten() {
                        rl
                    } else {
                        emit_load_ymm_rbp(code, 0, disp_lhs);
                        0
                    };
                    let reg_rhs = if let Some(rr) = node_ymm.get(rhs).copied().flatten() {
                        rr
                    } else {
                        emit_load_ymm_rbp(code, 1, disp_rhs);
                        1
                    };
                    free_if_dying(a, idx, &last_use, &mut free_ymm_mask, &mut node_ymm);
                    if b != a {
                        free_if_dying(b, idx, &last_use, &mut free_ymm_mask, &mut node_ymm);
                    }
                    let dst_reg = alloc_ymm_slot(idx, &mut free_ymm_mask, &mut node_ymm);
                    emit_vex_ymm_rr(code, 0xC2, dst_reg, reg_lhs, reg_rhs);
                    code.push(imm8);
                    if dst_reg == 0 {
                        emit_store_ymm_rbp(code, 0, disp);
                    }
                }
                Opcode::SelectZero | Opcode::MaskAnd | Opcode::MaskOr => {
                    let vex_op = if frame.opcode == Opcode::MaskOr {
                        0x56
                    } else {
                        0x54
                    };
                    let reg_a = if let Some(ra) = node_ymm.get(a).copied().flatten() {
                        ra
                    } else {
                        emit_load_ymm_rbp(code, 0, disp_a);
                        0
                    };
                    let opt_rb = node_ymm.get(b).copied().flatten();
                    free_if_dying(a, idx, &last_use, &mut free_ymm_mask, &mut node_ymm);
                    if b != a {
                        free_if_dying(b, idx, &last_use, &mut free_ymm_mask, &mut node_ymm);
                    }
                    let dst_reg = alloc_ymm_slot(idx, &mut free_ymm_mask, &mut node_ymm);
                    if let Some(rb) = opt_rb {
                        emit_vex_ymm_rr(code, vex_op, dst_reg, reg_a, rb);
                    } else {
                        emit_vex_ymm_rm_rbp(code, vex_op, dst_reg, reg_a, disp_b);
                    }
                    if dst_reg == 0 {
                        emit_store_ymm_rbp(code, 0, disp);
                    }
                }
                Opcode::Sqrt => {
                    let opt_ra = node_ymm.get(a).copied().flatten();
                    free_if_dying(a, idx, &last_use, &mut free_ymm_mask, &mut node_ymm);
                    let dst_reg = alloc_ymm_slot(idx, &mut free_ymm_mask, &mut node_ymm);
                    if let Some(ra) = opt_ra {
                        emit_vex_ymm_rr(code, 0x51, dst_reg, 0, ra);
                    } else {
                        emit_vex_ymm_rm_rbp(code, 0x51, dst_reg, 0, disp_a);
                    }
                    if dst_reg == 0 {
                        emit_store_ymm_rbp(code, 0, disp);
                    }
                }
                Opcode::Floor | Opcode::Ceil => {
                    let imm8 = if frame.opcode == Opcode::Floor {
                        0x09u8
                    } else {
                        0x0Au8
                    };
                    let opt_ra = node_ymm.get(a).copied().flatten();
                    free_if_dying(a, idx, &last_use, &mut free_ymm_mask, &mut node_ymm);
                    let dst_reg = alloc_ymm_slot(idx, &mut free_ymm_mask, &mut node_ymm);
                    if let Some(ra) = opt_ra {
                        emit_vex_roundpd_rr(code, dst_reg, ra, imm8);
                    } else {
                        emit_vex_roundpd_rm_rbp(code, dst_reg, disp_a, imm8);
                    }
                    if dst_reg == 0 {
                        emit_store_ymm_rbp(code, 0, disp);
                    }
                }
                Opcode::Abs => {
                    let reg_a = if let Some(ra) = node_ymm.get(a).copied().flatten() {
                        ra
                    } else {
                        emit_load_ymm_rbp(code, 0, disp_a);
                        0
                    };
                    free_if_dying(a, idx, &last_use, &mut free_ymm_mask, &mut node_ymm);
                    let dst_reg = alloc_ymm_slot(idx, &mut free_ymm_mask, &mut node_ymm);
                    emit_vex_ymm_rm_rbp(code, 0x54, dst_reg, reg_a, -64);
                    if dst_reg == 0 {
                        emit_store_ymm_rbp(code, 0, disp);
                    }
                }
                Opcode::Ln => {
                    if let Some(ra) = node_ymm.get(a).copied().flatten() {
                        emit_vex_ymm_rr(code, 0x28, 0, 0, ra);
                    } else {
                        emit_load_ymm_rbp(code, 0, disp_a);
                    }
                    free_if_dying(a, idx, &last_use, &mut free_ymm_mask, &mut node_ymm);
                    emit_avx2_ln_ymm(code, node_count, reductions.len(), disp);
                    let dst_reg = alloc_ymm_slot(idx, &mut free_ymm_mask, &mut node_ymm);
                    if dst_reg == 0 {
                        emit_store_ymm_rbp(code, 0, disp);
                    } else {
                        emit_vex_ymm_rr(code, 0x28, dst_reg, 0, 0);
                    }
                }
                Opcode::Exp => {
                    if let Some(ra) = node_ymm.get(a).copied().flatten() {
                        emit_vex_ymm_rr(code, 0x28, 0, 0, ra);
                    } else {
                        emit_load_ymm_rbp(code, 0, disp_a);
                    }
                    free_if_dying(a, idx, &last_use, &mut free_ymm_mask, &mut node_ymm);
                    emit_avx2_exp_ymm(code, node_count, reductions.len(), disp);
                    let dst_reg = alloc_ymm_slot(idx, &mut free_ymm_mask, &mut node_ymm);
                    if dst_reg == 0 {
                        emit_store_ymm_rbp(code, 0, disp);
                    } else {
                        emit_vex_ymm_rr(code, 0x28, dst_reg, 0, 0);
                    }
                }
                _ => {}
            }
        }

        if let [spec] = reductions.as_slice() {
            let reg_in = if let Some(r) = node_ymm.get(spec.reduce_input_idx).copied().flatten() {
                r
            } else {
                emit_load_ymm_rbp(code, 0, node_disp(spec.reduce_input_idx));
                0
            };
            match spec.reduction {
                AotReduction::Sum => {
                    code.extend_from_slice(&[0x41, 0xF6, 0xC3, 0x01, 0x75, 0x07]);
                    emit_vex_ymm_rr(code, 0x58, 14, 14, reg_in);
                    code.extend_from_slice(&[0xEB, 0x05]);
                    emit_vex_ymm_rr(code, 0x58, 15, 15, reg_in);
                    code.extend_from_slice(&[0x49, 0xFF, 0xC3]);
                }
                AotReduction::Max => {
                    emit_vex_ymm_rr(code, 0x5F, 14, reg_in, 14);
                    code.extend_from_slice(&[0x49, 0xFF, 0xC3]);
                }
                AotReduction::Min => {
                    emit_vex_ymm_rr(code, 0x5D, 14, reg_in, 14);
                    code.extend_from_slice(&[0x49, 0xFF, 0xC3]);
                }
            }
        } else if !reductions.is_empty() {
            for spec in &reductions {
                if let Some(r) = node_ymm.get(spec.reduce_input_idx).copied().flatten() {
                    emit_store_ymm_rbp(code, r, node_disp(spec.reduce_input_idx));
                }
            }
            code.extend_from_slice(&[
                0x4C, 0x89, 0xDA, 0x83, 0xE2, 0x01, 0x48, 0xC1, 0xE2, 0x05, 0x49, 0xFF, 0xC3,
            ]);
            for (red_k, spec) in reductions.iter().enumerate() {
                let disp_red_in = node_disp(spec.reduce_input_idx);
                let acc0 = red_acc_disp(node_count, red_k, 0);
                match spec.reduction {
                    AotReduction::Sum => {
                        code.extend_from_slice(&[0xC5, 0xFD, 0x10, 0x84, 0x15]);
                        code.extend_from_slice(&acc0.to_le_bytes());
                        code.extend_from_slice(&[0xC5, 0xFD, 0x58, 0x85]);
                        code.extend_from_slice(&disp_red_in.to_le_bytes());
                        code.extend_from_slice(&[0xC5, 0xFD, 0x11, 0x84, 0x15]);
                        code.extend_from_slice(&acc0.to_le_bytes());
                    }
                    AotReduction::Max => {
                        emit_load_ymm0_rbp(code, disp_red_in);
                        code.extend_from_slice(&[0xC5, 0xFD, 0x5F, 0x85]);
                        code.extend_from_slice(&acc0.to_le_bytes());
                        emit_store_ymm0_rbp(code, acc0);
                    }
                    AotReduction::Min => {
                        emit_load_ymm0_rbp(code, disp_red_in);
                        code.extend_from_slice(&[0xC5, 0xFD, 0x5D, 0x85]);
                        code.extend_from_slice(&acc0.to_le_bytes());
                        emit_store_ymm0_rbp(code, acc0);
                    }
                }
            }
        }

        // add rcx, 4; jmp avx2_loop_top
        code.extend_from_slice(&[0x48, 0x83, 0xC1, 0x04, 0xE9, 0, 0, 0, 0]);
        let jmp_avx2_back = code.len() - 4;
        patch_rel32(code, jmp_avx2_back, avx2_loop_top)?;

        let avx2_exit_pos = code.len();
        patch_rel32(code, ja_avx2_exit_patch, avx2_exit_pos)?;

        if reductions.len() == 1 {
            emit_store_ymm_rbp(code, 14, red_acc_disp(node_count, 0, 0));
            if reductions.first().map(|s| s.reduction) == Some(AotReduction::Sum) {
                emit_store_ymm_rbp(code, 15, red_acc_disp(node_count, 0, 4));
            }
        }
        // vzeroupper
        code.extend_from_slice(&[0xC5, 0xF8, 0x77]);
        if !reductions.is_empty() {
            // shl r11, 2
            code.extend_from_slice(&[0x49, 0xC1, 0xE3, 0x02]);
        }
    }

    // 9b. Scalar Cleanup / `FilterCompact` Loop (`rcx .. rbx`).
    let loop_top = code.len();
    // cmp rcx, rbx; jae loop_exit
    code.extend_from_slice(&[0x48, 0x39, 0xD9, 0x0F, 0x83, 0, 0, 0, 0]);
    let jae_exit_patch = code.len() - 4;

    for (idx, frame) in unit_nodes.iter().enumerate() {
        if !eval_in_loop.get(idx).copied().unwrap_or(false)
            || phases.get(idx).copied() != Some(ColFuncPhase::Column)
        {
            continue;
        }
        let disp = node_disp(idx);
        let disp_a = node_disp(frame.in_a as usize);
        let disp_b = node_disp(frame.in_b as usize);

        match frame.opcode {
            Opcode::RegionColumn => {
                let slot = frame.in_a as usize;
                let base_gpr = if let Some(g) = slot_base_gpr.get(slot).copied().flatten() {
                    g
                } else {
                    emit_load_reg_r15(code, REG_RAX, sc_region_off(slot, 0));
                    REG_RAX
                };
                let el = elems.get(idx).copied().unwrap_or(ElemType::F64);
                if el == ElemType::BoolMask {
                    emit_load_boolmask1_mem(code, base_gpr, disp);
                } else {
                    emit_sse2_movsd_mem(code, false, 0, base_gpr);
                    emit_store_xmm0_rbp(code, disp);
                }
            }
            Opcode::RegionColumnStore => {
                let (slot_raw, _) = frame.decode_in_a_u16_pair();
                let slot = slot_raw as usize;
                let base_gpr = if let Some(g) = slot_base_gpr.get(slot).copied().flatten() {
                    g
                } else {
                    emit_load_reg_r15(code, REG_RAX, sc_region_off(slot, 0));
                    REG_RAX
                };
                let el = elems.get(idx).copied().unwrap_or(ElemType::F64);
                if el == ElemType::BoolMask {
                    emit_store_boolmask1_mem(code, base_gpr, disp_b);
                } else {
                    emit_load_xmm0_rbp(code, disp_b);
                    emit_sse2_movsd_mem(code, true, 0, base_gpr);
                }
            }
            Opcode::FilterCompact => {
                emit_load_xmm0_rbp(code, disp_b);
                emit_store_xmm0_rbp(code, disp);
            }
            Opcode::Add | Opcode::Sub | Opcode::Mul | Opcode::Div | Opcode::Min | Opcode::Max => {
                let op = match frame.opcode {
                    Opcode::Add => 0x58,
                    Opcode::Sub => 0x5C,
                    Opcode::Mul => 0x59,
                    Opcode::Div => 0x5E,
                    Opcode::Min => 0x5D,
                    _ => 0x5F,
                };
                emit_load_xmm0_rbp(code, disp_a);
                code.extend_from_slice(&[0xF2, 0x0F, op, 0x85]);
                code.extend_from_slice(&disp_b.to_le_bytes());
                emit_store_xmm0_rbp(code, disp);
            }
            Opcode::Fma => {
                let (in_b, in_c) = frame.decode_fma_bc();
                let disp_b_fma = node_disp(in_b as usize);
                let disp_c_fma = node_disp(in_c as usize);
                emit_load_xmm0_rbp(code, disp_a);
                code.extend_from_slice(&[0xF2, 0x0F, 0x10, 0x8D]);
                code.extend_from_slice(&disp_b_fma.to_le_bytes());
                emit_vex_fma213_xmm_rm_rbp(code, 0, 1, disp_c_fma);
                emit_store_xmm0_rbp(code, disp);
            }
            Opcode::CmpGt => {
                emit_load_xmm0_rbp(code, disp_b);
                code.extend_from_slice(&[0xF2, 0x0F, 0x10, 0x8D]);
                code.extend_from_slice(&disp_a.to_le_bytes());
                code.extend_from_slice(&[0xF2, 0x0F, 0xC2, 0xC1, 0x01]);
                emit_store_xmm0_rbp(code, disp);
            }
            Opcode::CmpLt => {
                emit_load_xmm0_rbp(code, disp_a);
                code.extend_from_slice(&[0xF2, 0x0F, 0x10, 0x8D]);
                code.extend_from_slice(&disp_b.to_le_bytes());
                code.extend_from_slice(&[0xF2, 0x0F, 0xC2, 0xC1, 0x01]);
                emit_store_xmm0_rbp(code, disp);
            }
            Opcode::CmpEq => {
                emit_load_xmm0_rbp(code, disp_a);
                code.extend_from_slice(&[0xF2, 0x0F, 0x10, 0x8D]);
                code.extend_from_slice(&disp_b.to_le_bytes());
                code.extend_from_slice(&[0xF2, 0x0F, 0xC2, 0xC1, 0x00]);
                emit_store_xmm0_rbp(code, disp);
            }
            Opcode::SelectZero | Opcode::MaskAnd => {
                emit_load_xmm0_rbp(code, disp_a);
                code.extend_from_slice(&[0xF2, 0x0F, 0x10, 0x8D]);
                code.extend_from_slice(&disp_b.to_le_bytes());
                code.extend_from_slice(&[0x66, 0x0F, 0x54, 0xC1]);
                emit_store_xmm0_rbp(code, disp);
            }
            Opcode::MaskOr => {
                emit_load_xmm0_rbp(code, disp_a);
                code.extend_from_slice(&[0xF2, 0x0F, 0x10, 0x8D]);
                code.extend_from_slice(&disp_b.to_le_bytes());
                code.extend_from_slice(&[0x66, 0x0F, 0x56, 0xC1]);
                emit_store_xmm0_rbp(code, disp);
            }
            Opcode::Abs => {
                emit_load_gpr_rbp(code, REG_RAX, disp_a);
                code.extend_from_slice(&[0x48, 0x0F, 0xBA, 0xF0, 0x3F]);
                emit_store_rbp_gpr(code, disp, REG_RAX);
            }
            Opcode::Sqrt => {
                code.extend_from_slice(&[0xF2, 0x0F, 0x51, 0x85]);
                code.extend_from_slice(&disp_a.to_le_bytes());
                emit_store_xmm0_rbp(code, disp);
            }
            Opcode::Floor => {
                emit_load_xmm0_rbp(code, disp_a);
                code.extend_from_slice(&[0x66, 0x0F, 0x3A, 0x0B, 0xC0, 0x09]);
                emit_store_xmm0_rbp(code, disp);
            }
            Opcode::Ceil => {
                emit_load_xmm0_rbp(code, disp_a);
                code.extend_from_slice(&[0x66, 0x0F, 0x3A, 0x0B, 0xC0, 0x0A]);
                emit_store_xmm0_rbp(code, disp);
            }
            Opcode::Ln => emit_x87_ln_slot(code, disp_a, disp),
            Opcode::Exp => emit_x87_exp_slot(code, disp_a, disp),
            _ => {}
        }
    }

    if !reductions.is_empty() {
        let emit_scalar_red_accum = |out: &mut Vec<u8>, red_k: usize, spec: ColFuncReduction| {
            let disp_red_in = node_disp(spec.reduce_input_idx);
            let acc0 = red_acc_disp(node_count, red_k, 0);
            let acc4 = red_acc_disp(node_count, red_k, 4);
            match spec.reduction {
                AotReduction::Sum => {
                    out.extend_from_slice(&[0xF2, 0x0F, 0x10, 0x84, 0xD5]);
                    out.extend_from_slice(&acc0.to_le_bytes());
                    out.extend_from_slice(&[0xF2, 0x0F, 0x58, 0x85]);
                    out.extend_from_slice(&disp_red_in.to_le_bytes());
                    out.extend_from_slice(&[0xF2, 0x0F, 0x11, 0x84, 0xD5]);
                    out.extend_from_slice(&acc0.to_le_bytes());
                }
                AotReduction::Max => {
                    emit_load_xmm0_rbp(out, disp_red_in);
                    out.extend_from_slice(&[0xF2, 0x0F, 0x5F, 0x85]);
                    out.extend_from_slice(&acc4.to_le_bytes());
                    emit_store_xmm0_rbp(out, acc4);
                }
                AotReduction::Min => {
                    emit_load_xmm0_rbp(out, disp_red_in);
                    out.extend_from_slice(&[0xF2, 0x0F, 0x5D, 0x85]);
                    out.extend_from_slice(&acc4.to_le_bytes());
                    emit_store_xmm0_rbp(out, acc4);
                }
            }
        };

        if let Some(mask_idx) = filter_mask_node {
            // Uncompacted reductions accumulate unconditionally at lane `rcx & 7`.
            let has_uncompacted = reductions.iter().any(|r| !r.is_compacted);
            if has_uncompacted {
                // mov rdx, rcx; and edx, 7
                code.extend_from_slice(&[0x48, 0x89, 0xCA, 0x83, 0xE2, 0x07]);
                for (red_k, &spec) in reductions.iter().enumerate() {
                    if !spec.is_compacted {
                        emit_scalar_red_accum(code, red_k, spec);
                    }
                }
            }
            // Compacted reductions accumulate only when `[rbp + disp_mask] != 0` at lane `r11 & 7`.
            let has_compacted = reductions.iter().any(|r| r.is_compacted);
            if has_compacted {
                let disp_mask = node_disp(mask_idx);
                emit_load_gpr_rbp(code, REG_RAX, disp_mask);
                code.extend_from_slice(&[0x48, 0x85, 0xC0, 0x0F, 0x84, 0, 0, 0, 0]);
                let jz_skip_patch = code.len() - 4;
                // mov rdx, r11; and edx, 7; inc r11
                code.extend_from_slice(&[0x4C, 0x89, 0xDA, 0x83, 0xE2, 0x07, 0x49, 0xFF, 0xC3]);
                for (red_k, &spec) in reductions.iter().enumerate() {
                    if spec.is_compacted {
                        emit_scalar_red_accum(code, red_k, spec);
                    }
                }
                let target = code.len();
                patch_rel32(code, jz_skip_patch, target)?;
            }
        } else {
            // mov rdx, r11; and edx, 7; inc r11
            code.extend_from_slice(&[0x4C, 0x89, 0xDA, 0x83, 0xE2, 0x07, 0x49, 0xFF, 0xC3]);
            for (red_k, &spec) in reductions.iter().enumerate() {
                emit_scalar_red_accum(code, red_k, spec);
            }
        }
    }

    // inc rcx; jmp loop_top
    code.extend_from_slice(&[0x48, 0xFF, 0xC1, 0xE9, 0, 0, 0, 0]);
    let jmp_back_pos = code.len() - 4;
    patch_rel32(code, jmp_back_pos, loop_top)?;

    let loop_exit_pos = code.len();
    patch_rel32(code, jae_exit_patch, loop_exit_pos)?;

    // 10. Post-loop horizontal reduction fold matching `stencil_reduce_sum_f64x8` bit-for-bit.
    for (red_k, spec) in reductions.iter().enumerate() {
        match spec.reduction {
            AotReduction::Sum => {
                let d0 = red_acc_disp(node_count, red_k, 0);
                let d1 = red_acc_disp(node_count, red_k, 1);
                let d2 = red_acc_disp(node_count, red_k, 2);
                let d3 = red_acc_disp(node_count, red_k, 3);
                let d4 = red_acc_disp(node_count, red_k, 4);
                let d5 = red_acc_disp(node_count, red_k, 5);
                let d6 = red_acc_disp(node_count, red_k, 6);
                let d7 = red_acc_disp(node_count, red_k, 7);

                emit_load_xmm0_rbp(code, d0);
                code.extend_from_slice(&[0xF2, 0x0F, 0x58, 0x85]);
                code.extend_from_slice(&d1.to_le_bytes());
                code.extend_from_slice(&[0xF2, 0x0F, 0x10, 0x8D]);
                code.extend_from_slice(&d2.to_le_bytes());
                code.extend_from_slice(&[0xF2, 0x0F, 0x58, 0x8D]);
                code.extend_from_slice(&d3.to_le_bytes());
                code.extend_from_slice(&[0xF2, 0x0F, 0x58, 0xC1]);
                code.extend_from_slice(&[0xF2, 0x0F, 0x10, 0x8D]);
                code.extend_from_slice(&d4.to_le_bytes());
                code.extend_from_slice(&[0xF2, 0x0F, 0x58, 0x8D]);
                code.extend_from_slice(&d5.to_le_bytes());
                code.extend_from_slice(&[0xF2, 0x0F, 0x58, 0xC1]);
                code.extend_from_slice(&[0xF2, 0x0F, 0x10, 0x8D]);
                code.extend_from_slice(&d6.to_le_bytes());
                code.extend_from_slice(&[0xF2, 0x0F, 0x58, 0x8D]);
                code.extend_from_slice(&d7.to_le_bytes());
                code.extend_from_slice(&[0xF2, 0x0F, 0x58, 0xC1]);
            }
            AotReduction::Max => {
                emit_load_xmm0_rbp(code, red_acc_disp(node_count, red_k, 4));
                for lane in 0..4i32 {
                    let dl = red_acc_disp(node_count, red_k, lane);
                    code.extend_from_slice(&[0xF2, 0x0F, 0x5F, 0x85]);
                    code.extend_from_slice(&dl.to_le_bytes());
                }
            }
            AotReduction::Min => {
                emit_load_xmm0_rbp(code, red_acc_disp(node_count, red_k, 4));
                for lane in 0..4i32 {
                    let dl = red_acc_disp(node_count, red_k, lane);
                    code.extend_from_slice(&[0xF2, 0x0F, 0x5D, 0x85]);
                    code.extend_from_slice(&dl.to_le_bytes());
                }
            }
        }
        emit_store_xmm0_rbp(code, node_disp(spec.reduce_idx));
    }

    // 11. Post-reduction scalar epilogue nodes.
    for &idx in &post_reduce_nodes {
        let Some(frame) = unit_nodes.get(idx) else {
            continue;
        };
        emit_col_scalar_node(
            code,
            frame,
            idx,
            &elems,
            &used_as_col_scalar,
            &mut local_node_disp,
            true,
        )?;
    }

    // 12. Epilogue: load return value into `rax`, restore `rsp`, callee-saved GPRs, `r14`, `vzeroupper`, `ret`.
    if sig.ret_elem.is_some() {
        if let Some(ret_idx) = return_node {
            emit_load_gpr_rbp(code, REG_RAX, node_disp(ret_idx));
            if elems.get(ret_idx).copied() == Some(ElemType::BoolMask)
                && used_as_col_scalar.get(ret_idx).copied().unwrap_or(false)
            {
                code.extend_from_slice(&[0x48, 0x85, 0xC0, 0x0F, 0x95, 0xC0, 0x0F, 0xB6, 0xC0]);
            }
        }
    }
    emit_load_gpr_rbp(code, REG_RSP, -8);
    for &reg in &[REG_R10, REG_R9, REG_R8, REG_R13, REG_R12, REG_RBX, REG_RBP] {
        emit_pop_gpr(code, reg);
    }
    emit_alu64_ri(code, 0, REG_R14, i64::from(budget_delta_u32));
    if avx2_vectorized {
        code.extend_from_slice(&[0xC5, 0xF8, 0x77]); // vzeroupper
    }
    code.push(0xC3); // ret

    Ok(avx2_vectorized)
}

// =========================================================================
// Rul AOT x86_64 Structured Scalar Register Contract (`v0-5-tc-core-4`)
// =========================================================================
// - Fixed Non-Allocatable Registers:
//   * `rsp`: native stack pointer (private `8 * MAX_STACK_UNITS + 4096` mmap stack with bottom
//     `PROT_NONE` guard page in function programs).
//   * `rbp`: activation frame base pointer for unpinned locals, x87 scratch, and spill slots
//     (omitted in zero-spill functions whose active locals are all pinned to registers).
//   * `r15`: 4096-byte per-thread descriptor page (`[0..2048)` = 64 x 32B region descriptors,
//     `[2064..2072)` = scalar stdout / EOF probe scratch, `[2080..2136)` = callee-save spill area
//     used around out-of-line runtime stubs and OS syscall wrappers (`RegionNew`/`RegionGrow`/
//     `RegionFree`, `Chan*` send/recv/close/`ChanBindEventfd`, `Sys*` I/O/net/epoll/eventfd,
//     `Task*`)).
//   * `r14`: in function programs, packed remaining stack budget
//     `((MAX_CALL_DEPTH - live_call_depth) << 22) | (MAX_STACK_UNITS - live_stack_units)`.
//     Each `Func` prologue subtracts the 32-bit immediate `(1 << 22) | func_frame_units(node_count)`
//     and fails closed with exit `75` if bit 63 (call-depth underflow) or bit 21 (stack-unit
//     underflow) is set; each `Func` epilogue adds the same 32-bit delta back.
//   * Functions starting with a pure early-return base-case `If` guard evaluate that guard before
//     pushing callee-saved registers or allocating a frame, checking the packed `r14` budget via a
//     non-mutating copy in `rax` into a shared out-of-line `exit(75)` stub; the remaining body is
//     emitted into a reusable scratch buffer so the prologue has zero NOPs.
// - Scratch Registers (clobberable within any single opcode emission):
//   * GPR: `rax` (primary ALU scratch, function return value, `div`/`idiv` dividend/quotient, and
//     transient home for immediately-consumed single-use commutative integer spills),
//     `r11` (secondary scratch, region base pointer, syscall clobber).
//   * SIMD: `xmm0`, `xmm1` (FP scratch and FMA/cast/comparison temporaries).
// - Allocatable GPR Pool (10 registers for `I64`, `U8`, `BoolMask`, and loop fuel):
//   * Caller-saved (4): `rdi` (arg0), `rsi` (arg1), `rdx` (arg2), `rcx` (arg3).
//     Preferred first for non-call-spanning intervals so leaf functions avoid prologue pushes.
//     `rdx` (`Div`/`Rem`) and `rcx` (dynamic shift) are preserved on the stack only if live.
//   * Callee-saved (6): `rbx`, `r12`, `r13`, `r8`, `r9`, `r10`.
//     Intervals spanning any barrier (`Call` / `CallIndirect` / `RegionNew` / `RegionGrow` /
//     `RegionFree` / `Sys*` / `Chan*` / `Task*` runtime stubs) take a callee-saved GPR or a
//     frame spill slot. Each `Func` saves only the subset it assigns.
// - Allocatable XMM Pool (14 registers for `F64`):
//   * `xmm2 ..= xmm15` (all caller-saved across `Call` barriers; `F64` values spanning a barrier
//     take an 8-byte frame spill slot).
// - Frame Layout & Stack Budget Guarantee:
//   * Below `rbp`: `[unpinned used locals] [optional 8B x87 scratch] [optional 8B stdout slot]
//     [reused 8B spill slots]`.
//   * Native frame size per activation (`ret_addr + saved_callee_gprs + saved_rbp + frame_bytes`)
//     is strictly `<= 8 * func_frame_units(node_count) = 8 * (72 + node_count)` bytes.
//   * Every SSA scalar and local has exactly one home for its lifetime (no interval splitting or
//     join reconciliation). `ConstI64`/`ConstF64`/`Cast(ConstI64, U8)` materialize on demand;
//     adjacent integer `Cmp*` (and `MaskNot(Cmp*)`) fuse into `cmp` + `jcc`; `BitAnd 0xFFFF_FFFF`
//     lowers to a 32-bit zero-extending move; dying operands reuse their home in two-operand ops.
//
// =========================================================================
// Rul AOT x86_64 Columnar AVX2 Register Contract (`RegisterContract`)
// =========================================================================
// - Fixed Frame / Loop Registers:
//   * `rbp`: 32-byte aligned stack frame base pointer
//   * `r12`: read-only `mmap` arena file base pointer
//   * `rcx`: loop element index (`0 .. final_domain_end`)
//   * `rbx`: `final_domain_end` (`loop_col_len`)
//   * `r11`: active element/vector step counter for 8-lane deterministic reductions
// - Scratch Registers (clobberable within any single opcode stencil):
//   * GPR: `rax`, `rdx`, `r8` (plus `rdi`, `rsi`, `r9`, `r10`, `r13`, `r14`, `r15` in syscalls)
//   * SIMD: `ymm0`/`xmm0`, `ymm1`/`xmm1`
// - Primary Reduction Accumulators (in `5a` AVX2 loop when `reductions.len() == 1`):
//   * `ymm14`: lanes `0..4` (`acc[0..4]`)
//   * `ymm15`: lanes `4..8` (`acc[4..8]`)
// - SSA Column Register Pool (in `5a` AVX2 loop):
//   * `ymm2 .. ymm13` (12 x 256-bit `4 x f64` registers, `free_ymm_mask = 0x3FFC`)
//   * Allocated in a single linear pass via `last_use[node_idx]`; spilled to `[rbp + disp]`
//     only if > 12 column values are simultaneously live.
//   * LICM `ConstF64` nodes remain pre-broadcast in `[rbp + disp]` as memory operands.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "self-contained linear x86_64 AVX2 + scalar stencil emitter"
)]
fn emit_x86_64_machine_code(
    program: &RulProgram,
    live: &[bool],
    phases: &[AotNodePhase],
    col_metas: &[AotColMeta],
    eval_in_loop: &[bool],
    reductions: &[AotReductionSpec],
    post_reduce_nodes: &[usize],
    domain_start: u64,
    domain_end: u64,
    filter_mask_node: Option<usize>,
    avx2_vectorized: bool,
    arena_byte_offsets: &[u64],
    total_arena_bytes: u64,
) -> Result<Vec<u8>, AotError> {
    let mut code: Vec<u8> = Vec::with_capacity(1024);
    let node_count = program.nodes.len();

    // 1. Entry prologue: capture `argc` (`r14`) and `argv[1]` (`r13`) on Linux, align stack to 32B, allocate frame.
    if !is_win64_target() {
        // mov r14, [rsp]
        code.extend_from_slice(&[0x4C, 0x8B, 0x34, 0x24]);
        // mov r13, [rsp + 16]
        code.extend_from_slice(&[0x4C, 0x8B, 0x6C, 0x24, 0x10]);
    }
    // and rsp, -32 (32-byte alignment for 256-bit AVX2 YMM stack slots)
    code.extend_from_slice(&[0x48, 0x83, 0xE4, 0xE0]);
    // mov rbp, rsp
    code.extend_from_slice(&[0x48, 0x89, 0xE5]);

    // Stack frame layout below `rbp` (all 32-byte aligned):
    // [rbp - 64 .. rbp - 32]                               : 32-byte (4 x f64) IEEE-754 sign-clear mask (`0x7FFF_FFFF_FFFF_FFFF`) for `Opcode::Abs`
    // [rbp - 72]                                           : 8-byte stdout staging slot
    // [rbp - 128 - idx * 32]                               : 32-byte (256-bit YMM / 64-bit XMM) SSA slot for each node `idx`
    // [rbp - 128 - node_count * 32 - (red_k + 1) * 64 ..]  : 64-byte (8 x f64) accumulator lanes per reduction `red_k`
    // [below reduction accumulators]                       : 32-byte AVX2 transcendental math constant & scratch slots (allocated only when `needs_vec_math`)
    let has_live_ln = program.nodes.iter().enumerate().any(|(idx, frame)| {
        eval_in_loop.get(idx).copied().unwrap_or(false)
            && phases.get(idx).copied() == Some(AotNodePhase::Column)
            && frame.opcode == Opcode::Ln
    });
    let has_live_exp = program.nodes.iter().enumerate().any(|(idx, frame)| {
        eval_in_loop.get(idx).copied().unwrap_or(false)
            && phases.get(idx).copied() == Some(AotNodePhase::Column)
            && frame.opcode == Opcode::Exp
    });
    let needs_vec_math = avx2_vectorized && (has_live_ln || has_live_exp);
    let math_frame_bytes = if needs_vec_math {
        MATH_TOTAL_SLOTS.saturating_mul(32)
    } else {
        0
    };
    let raw_frame = 128usize
        .saturating_add(node_count.saturating_mul(32))
        .saturating_add(reductions.len().saturating_mul(64))
        .saturating_add(math_frame_bytes);
    let frame_bytes = u32::try_from(raw_frame.div_ceil(32) * 32).unwrap_or(16384);
    if is_win64_target() && frame_bytes > 4096 {
        let mut probed = 4096u32;
        while probed < frame_bytes {
            let neg = i32::try_from(probed).map_or(-4096, i32::wrapping_neg);
            code.extend_from_slice(&[0x85, 0x84, 0x24]); // test dword ptr [rsp - probed], eax
            code.extend_from_slice(&neg.to_le_bytes());
            probed = probed.saturating_add(4096);
        }
    }
    // sub rsp, frame_bytes
    code.extend_from_slice(&[0x48, 0x81, 0xEC]);
    code.extend_from_slice(&frame_bytes.to_le_bytes());

    // 2. Zero-copy `mmap` (or Win32 `CreateFileW` + `VirtualAlloc` + `ReadFile`) of the arena data file (`argv[1]`) if `total_arena_bytes > 0`.
    if total_arena_bytes > 0 && is_win64_target() {
        WIN64_IAT_PATCHES.with(|iat_cell| {
            WIN64_DATA_PATCHES.with(|data_cell| {
                WIN64_HELPER_CALLS.with(|hc_cell| {
                    WIN64_EXIT_JUMPS.with(|ex_cell| {
                        let mut sink = crate::aot_windows_rt::WinStubPatchSink {
                            iat: &mut iat_cell.borrow_mut(),
                            data: &mut data_cell.borrow_mut(),
                            helper_calls: &mut hc_cell.borrow_mut(),
                            exit_jumps: &mut ex_cell.borrow_mut(),
                        };
                        crate::aot_windows_rt::emit_win_columnar_arena_loader(
                            &mut code,
                            total_arena_bytes,
                            &mut sink,
                        )
                    })
                })
            })
        })?;
    } else if total_arena_bytes > 0 {
        // cmp r14, 2
        code.extend_from_slice(&[0x49, 0x83, 0xFE, 0x02]);
        // jae +12 (skip exit(64))
        code.extend_from_slice(&[0x73, 0x0C]);
        emit_sys_exit(&mut code, 64);

        // SYS_open(argv[1], O_RDONLY=0, mode=0) -> rax
        // mov rdi, r13
        code.extend_from_slice(&[0x4C, 0x89, 0xEF]);
        // xor esi, esi
        code.extend_from_slice(&[0x31, 0xF6]);
        // xor edx, edx
        code.extend_from_slice(&[0x31, 0xD2]);
        // mov eax, 2
        code.extend_from_slice(&[0xB8, 0x02, 0x00, 0x00, 0x00]);
        // syscall
        code.extend_from_slice(&[0x0F, 0x05]);
        // test rax, rax
        code.extend_from_slice(&[0x48, 0x85, 0xC0]);
        // jns +12 (skip exit(66))
        code.extend_from_slice(&[0x79, 0x0C]);
        emit_sys_exit(&mut code, 66);

        // Save `fd` in `r15`: mov r15, rax
        code.extend_from_slice(&[0x49, 0x89, 0xC7]);

        // Verify file size >= `total_arena_bytes` via `SYS_lseek(fd=r15, offset=0, whence=SEEK_END=2)`
        // before `SYS_mmap` so a truncated/short file exits cleanly with code 66 instead of `SIGBUS`.
        // Note: A residual TOCTOU window remains only if an external process concurrently truncates
        // the backing file after `SYS_lseek` while the `MAP_PRIVATE` mapping is actively faulted in.
        // mov rdi, r15
        code.extend_from_slice(&[0x4C, 0x89, 0xFF]);
        // xor esi, esi
        code.extend_from_slice(&[0x31, 0xF6]);
        // mov edx, 2 (SEEK_END = 2)
        code.extend_from_slice(&[0xBA, 0x02, 0x00, 0x00, 0x00]);
        // mov eax, 8 (SYS_lseek = 8)
        code.extend_from_slice(&[0xB8, 0x08, 0x00, 0x00, 0x00]);
        // syscall
        code.extend_from_slice(&[0x0F, 0x05]);
        // test rax, rax
        code.extend_from_slice(&[0x48, 0x85, 0xC0]);
        // js +15 (jump to exit(66) on negative error return)
        code.extend_from_slice(&[0x78, 0x0F]);
        // movabs rcx, total_arena_bytes
        code.extend_from_slice(&[0x48, 0xB9]);
        code.extend_from_slice(&total_arena_bytes.to_le_bytes());
        // cmp rax, rcx
        code.extend_from_slice(&[0x48, 0x39, 0xC8]);
        // jae +12 (skip exit(66))
        code.extend_from_slice(&[0x73, 0x0C]);
        emit_sys_exit(&mut code, 66);

        // SYS_mmap(NULL, total_arena_bytes, PROT_READ=1, MAP_PRIVATE=2, fd=r15, offset=0)
        // xor edi, edi
        code.extend_from_slice(&[0x31, 0xFF]);
        // movabs rsi, total_arena_bytes
        code.extend_from_slice(&[0x48, 0xBE]);
        code.extend_from_slice(&total_arena_bytes.to_le_bytes());
        // mov edx, 1
        code.extend_from_slice(&[0xBA, 0x01, 0x00, 0x00, 0x00]);
        // mov r10d, 2
        code.extend_from_slice(&[0x41, 0xBA, 0x02, 0x00, 0x00, 0x00]);
        // mov r8, r15
        code.extend_from_slice(&[0x4D, 0x89, 0xF8]);
        // xor r9d, r9d
        code.extend_from_slice(&[0x45, 0x31, 0xC9]);
        // mov eax, 9
        code.extend_from_slice(&[0xB8, 0x09, 0x00, 0x00, 0x00]);
        // syscall
        code.extend_from_slice(&[0x0F, 0x05]);
        // cmp rax, -4096
        code.extend_from_slice(&[0x48, 0x3D, 0x00, 0xF0, 0xFF, 0xFF]);
        // jb +12 (skip exit(66))
        code.extend_from_slice(&[0x72, 0x0C]);
        emit_sys_exit(&mut code, 66);

        // Save `mmap` base pointer in `r12`: mov r12, rax
        code.extend_from_slice(&[0x49, 0x89, 0xC4]);

        // Close `fd` (SYS_close = 3): mov rdi, r15; mov eax, 3; syscall
        code.extend_from_slice(&[0x4C, 0x89, 0xFF]);
        code.extend_from_slice(&[0xB8, 0x03, 0x00, 0x00, 0x00]);
        code.extend_from_slice(&[0x0F, 0x05]);
    }

    // 3. Loop-Invariant Code Motion (LICM): pre-broadcast all `ConstF64` nodes into all 4 lanes
    //    of their 32-byte YMM slot `[rbp + disp + 0..32]` before the loop!
    let has_live_abs =
        program.nodes.iter().enumerate().any(|(idx, frame)| {
            live.get(idx).copied().unwrap_or(false) && frame.opcode == Opcode::Abs
        });
    if has_live_abs {
        // Pre-broadcast IEEE-754 sign-clear mask `0x7FFF_FFFF_FFFF_FFFF` into `[rbp - 64 .. rbp - 32]`.
        let abs_mask_bits = 0x7FFF_FFFF_FFFF_FFFF_u64;
        code.extend_from_slice(&[0x48, 0xB8]);
        code.extend_from_slice(&abs_mask_bits.to_le_bytes());
        for lane_off in [0i32, 8, 16, 24] {
            let d = (-64i32).saturating_add(lane_off);
            code.extend_from_slice(&[0x48, 0x89, 0x85]);
            code.extend_from_slice(&d.to_le_bytes());
        }
    }
    for (idx, frame) in program.nodes.iter().enumerate() {
        if !live.get(idx).copied().unwrap_or(false) {
            continue;
        }
        if frame.opcode == Opcode::ConstF64 {
            let bits = frame.decode_const_f64().to_bits();
            let disp = node_disp(idx);
            // movabs rax, bits
            code.extend_from_slice(&[0x48, 0xB8]);
            code.extend_from_slice(&bits.to_le_bytes());
            for lane_off in [0i32, 8, 16, 24] {
                let d = disp.saturating_add(lane_off);
                // mov [rbp + d], rax
                code.extend_from_slice(&[0x48, 0x89, 0x85]);
                code.extend_from_slice(&d.to_le_bytes());
            }
        }
    }
    if needs_vec_math {
        for &(slot_idx, bits) in MATH_CONST_TABLE {
            let disp = math_slot_disp(node_count, reductions.len(), slot_idx);
            if bits == 0 {
                // xor eax, eax
                code.extend_from_slice(&[0x31, 0xC0]);
            } else {
                // movabs rax, bits
                code.extend_from_slice(&[0x48, 0xB8]);
                code.extend_from_slice(&bits.to_le_bytes());
            }
            for lane_off in [0i32, 8, 16, 24] {
                let d = disp.saturating_add(lane_off);
                // mov [rbp + d], rax
                code.extend_from_slice(&[0x48, 0x89, 0x85]);
                code.extend_from_slice(&d.to_le_bytes());
            }
        }
    }

    // 4. Initialize reduction accumulators across all `reductions`.
    // xor r11d, r11d (active element/vector counter for Sum reductions)
    code.extend_from_slice(&[0x45, 0x31, 0xDB]);
    for (red_k, spec) in reductions.iter().enumerate() {
        let init_bits = match spec.reduction {
            AotReduction::Sum => 0.0_f64.to_bits(),
            AotReduction::Max => f64::NEG_INFINITY.to_bits(),
            AotReduction::Min => f64::INFINITY.to_bits(),
        };
        if init_bits == 0 {
            // xor eax, eax
            code.extend_from_slice(&[0x31, 0xC0]);
        } else {
            // movabs rax, init_bits
            code.extend_from_slice(&[0x48, 0xB8]);
            code.extend_from_slice(&init_bits.to_le_bytes());
        }
        for lane in 0..8i32 {
            let acc_disp = red_acc_disp(node_count, red_k, lane);
            // mov [rbp + acc_disp], rax
            code.extend_from_slice(&[0x48, 0x89, 0x85]);
            code.extend_from_slice(&acc_disp.to_le_bytes());
        }
    }

    // 5. Initialize domain bounds: `rcx` = `domain_start`, `rbx` = `domain_end`.
    // movabs rcx, domain_start
    code.extend_from_slice(&[0x48, 0xB9]);
    code.extend_from_slice(&domain_start.to_le_bytes());
    // movabs rbx, domain_end
    code.extend_from_slice(&[0x48, 0xBB]);
    code.extend_from_slice(&domain_end.to_le_bytes());

    // 5a. Primary 256-Bit AVX2 `YMM` Vector Loop (`4 x f64` = `32 bytes` per step,
    //     with single-pass O(N) `last_use` register allocation across `ymm2..ymm13`
    //     and primary reduction accumulators pinned in `ymm14` & `ymm15`).
    if avx2_vectorized {
        let mut last_use = vec![0usize; node_count];
        for (idx, frame) in program.nodes.iter().enumerate() {
            if !eval_in_loop.get(idx).copied().unwrap_or(false)
                || phases.get(idx).copied() != Some(AotNodePhase::Column)
            {
                continue;
            }
            match frame.opcode {
                Opcode::ArenaInput | Opcode::ConstF64 | Opcode::ArenaSlice => {}
                Opcode::ArenaMutate => {
                    if let Some(lu) = last_use.get_mut(frame.in_b as usize) {
                        *lu = idx;
                    }
                }
                Opcode::Abs
                | Opcode::Sqrt
                | Opcode::Floor
                | Opcode::Ceil
                | Opcode::Ln
                | Opcode::Exp => {
                    if let Some(lu) = last_use.get_mut(frame.in_a as usize) {
                        *lu = idx;
                    }
                }
                Opcode::Add
                | Opcode::Sub
                | Opcode::Mul
                | Opcode::Div
                | Opcode::Min
                | Opcode::Max
                | Opcode::CmpGt
                | Opcode::CmpLt
                | Opcode::CmpEq
                | Opcode::MaskAnd
                | Opcode::MaskOr
                | Opcode::SelectZero
                | Opcode::FilterCompact => {
                    if let Some(lu) = last_use.get_mut(frame.in_a as usize) {
                        *lu = idx;
                    }
                    if let Some(lu) = last_use.get_mut(frame.in_b as usize) {
                        *lu = idx;
                    }
                }
                Opcode::Fma => {
                    let (in_b, in_c) = frame.decode_fma_bc();
                    if let Some(lu) = last_use.get_mut(frame.in_a as usize) {
                        *lu = idx;
                    }
                    if let Some(lu) = last_use.get_mut(in_b as usize) {
                        *lu = idx;
                    }
                    if let Some(lu) = last_use.get_mut(in_c as usize) {
                        *lu = idx;
                    }
                }
                Opcode::Gather
                | Opcode::ReduceSum
                | Opcode::ReduceMax
                | Opcode::ReduceMin
                | Opcode::RingEnqueue
                | Opcode::AssertContract
                | Opcode::ConstI64
                | Opcode::LocalGet
                | Opcode::LocalSet
                | Opcode::MaskNot
                | Opcode::Cast
                | Opcode::BitAnd
                | Opcode::BitOr
                | Opcode::BitXor
                | Opcode::Shl
                | Opcode::ShrU
                | Opcode::Rem
                | Opcode::ShrS
                | Opcode::CmpLtU
                | Opcode::Block
                | Opcode::Loop
                | Opcode::If
                | Opcode::Else
                | Opcode::End
                | Opcode::Br
                | Opcode::BrIf
                | Opcode::RegionNew
                | Opcode::RegionGrow
                | Opcode::RegionLen
                | Opcode::RegionLoad
                | Opcode::RegionStore
                | Opcode::RegionFree
                | Opcode::RegionLease
                | Opcode::RegionEndLease
                | Opcode::RegionMove
                | Opcode::RegionDrop
                | Opcode::RegionColumn
                | Opcode::RegionColumnStore
                | Opcode::Func
                | Opcode::Return
                | Opcode::Call
                | Opcode::CallArg
                | Opcode::ConstDataLen
                | Opcode::ConstDataLoad
                | Opcode::BrTable
                | Opcode::CallIndirect
                | Opcode::SysArgc
                | Opcode::SysArgv
                | Opcode::SysOpenAt
                | Opcode::SysRead
                | Opcode::SysWrite
                | Opcode::SysClose
                | Opcode::SysStat
                | Opcode::SysClockGettime
                | Opcode::SysExit
                | Opcode::SysSocket
                | Opcode::SysSetsockopt
                | Opcode::SysBind
                | Opcode::SysListen
                | Opcode::SysAccept
                | Opcode::SysConnect
                | Opcode::SysGetsockname
                | Opcode::SysSendTo
                | Opcode::SysRecvFrom
                | Opcode::SysEpollCreate
                | Opcode::SysEpollCtl
                | Opcode::SysEpollWait
                | Opcode::ChanSend
                | Opcode::ChanTrySend
                | Opcode::ChanRecv
                | Opcode::ChanTryRecv
                | Opcode::ChanRecvVal
                | Opcode::ChanClose
                | Opcode::SysEventfd
                | Opcode::ChanBindEventfd
                | Opcode::TaskSpawn
                | Opcode::TaskJoin
                | Opcode::TaskSelf
                | Opcode::SysCpuCount
                | Opcode::FfiBuf
                | Opcode::FfiCall => {}
            }
        }
        for spec in reductions {
            if let Some(lu) = last_use.get_mut(spec.reduce_input_idx) {
                *lu = node_count;
            }
        }

        // Pin primary reduction accumulator in `ymm14` (`acc[0..4]`) and `ymm15` (`acc[4..8]`)
        // before entering the AVX2 vector loop when `reductions.len() == 1`.
        if reductions.len() == 1 {
            emit_load_ymm_rbp(&mut code, 14, red_acc_disp(node_count, 0, 0));
            emit_load_ymm_rbp(&mut code, 15, red_acc_disp(node_count, 0, 4));
        }

        let mut free_ymm_mask: u16 = 0x3FFC; // bits 2..=13 (`ymm2..ymm13`)
        let mut node_ymm: Vec<Option<u8>> = vec![None; node_count];

        let avx2_loop_top = code.len();
        // lea rax, [rcx + 4]
        code.extend_from_slice(&[0x48, 0x8D, 0x41, 0x04]);
        // cmp rax, rbx
        code.extend_from_slice(&[0x48, 0x39, 0xD8]);
        // ja avx2_loop_exit (0F 87 <rel32>)
        code.extend_from_slice(&[0x0F, 0x87, 0x00, 0x00, 0x00, 0x00]);
        let ja_avx2_exit_patch_pos = code.len() - 4;

        for (idx, frame) in program.nodes.iter().enumerate() {
            if !eval_in_loop.get(idx).copied().unwrap_or(false)
                || phases.get(idx).copied() != Some(AotNodePhase::Column)
            {
                continue;
            }
            let a = frame.in_a as usize;
            let b = frame.in_b as usize;
            let disp = node_disp(idx);
            let disp_a = node_disp(a);
            let disp_b = node_disp(b);

            match frame.opcode {
                Opcode::ConstF64 => {}
                Opcode::ArenaInput | Opcode::ArenaSlice => {
                    let meta = col_metas.get(idx).copied().unwrap_or(AotColMeta {
                        origin_arena: None,
                        slice_offset: 0,
                        col_len: 0,
                    });
                    let orig_arena = meta.origin_arena.unwrap_or(a);
                    let arena_off = arena_byte_offsets
                        .get(orig_arena)
                        .copied()
                        .unwrap_or(0)
                        .saturating_add(meta.slice_offset.saturating_mul(8));

                    let dst_reg = alloc_ymm_slot(idx, &mut free_ymm_mask, &mut node_ymm);
                    // mov rax, r12
                    code.extend_from_slice(&[0x4C, 0x89, 0xE0]);
                    if arena_off > 0 {
                        // movabs rdx, arena_off; add rax, rdx
                        code.extend_from_slice(&[0x48, 0xBA]);
                        code.extend_from_slice(&arena_off.to_le_bytes());
                        code.extend_from_slice(&[0x48, 0x01, 0xD0]);
                    }
                    emit_load_ymm_rax_rcx8(&mut code, dst_reg);
                    if dst_reg == 0 {
                        emit_store_ymm_rbp(&mut code, 0, disp);
                    }
                }
                Opcode::ArenaMutate | Opcode::FilterCompact => {
                    let reg_b = if let Some(rb) = node_ymm.get(b).copied().flatten() {
                        rb
                    } else {
                        emit_load_ymm_rbp(&mut code, 0, disp_b);
                        0
                    };
                    free_if_dying(b, idx, &last_use, &mut free_ymm_mask, &mut node_ymm);
                    let dst_reg = alloc_ymm_slot(idx, &mut free_ymm_mask, &mut node_ymm);
                    if dst_reg == 0 {
                        emit_store_ymm_rbp(&mut code, reg_b, disp);
                    } else if dst_reg != reg_b {
                        // vmovapd ymm_dst, ymm_reg_b
                        emit_vex_ymm_rr(&mut code, 0x28, dst_reg, 0, reg_b);
                    }
                }
                Opcode::Add
                | Opcode::Sub
                | Opcode::Mul
                | Opcode::Div
                | Opcode::Min
                | Opcode::Max => {
                    let vex_op = match frame.opcode {
                        Opcode::Add => 0x58,
                        Opcode::Sub => 0x5C,
                        Opcode::Mul => 0x59,
                        Opcode::Div => 0x5E,
                        Opcode::Min => 0x5D,
                        _ => 0x5F,
                    };
                    let reg_a = if let Some(ra) = node_ymm.get(a).copied().flatten() {
                        ra
                    } else {
                        emit_load_ymm_rbp(&mut code, 0, disp_a);
                        0
                    };
                    let opt_rb = node_ymm.get(b).copied().flatten();
                    free_if_dying(a, idx, &last_use, &mut free_ymm_mask, &mut node_ymm);
                    if b != a {
                        free_if_dying(b, idx, &last_use, &mut free_ymm_mask, &mut node_ymm);
                    }
                    let dst_reg = alloc_ymm_slot(idx, &mut free_ymm_mask, &mut node_ymm);
                    if let Some(rb) = opt_rb {
                        emit_vex_ymm_rr(&mut code, vex_op, dst_reg, reg_a, rb);
                    } else {
                        emit_vex_ymm_rm_rbp(&mut code, vex_op, dst_reg, reg_a, disp_b);
                    }
                    if dst_reg == 0 {
                        emit_store_ymm_rbp(&mut code, 0, disp);
                    }
                }
                Opcode::Fma => {
                    let (in_b, in_c) = frame.decode_fma_bc();
                    let b_idx = in_b as usize;
                    let c_idx = in_c as usize;
                    let disp_b_fma = node_disp(b_idx);
                    let disp_c_fma = node_disp(c_idx);

                    let reg_a = if let Some(ra) = node_ymm.get(a).copied().flatten() {
                        ra
                    } else {
                        emit_load_ymm_rbp(&mut code, 0, disp_a);
                        0
                    };
                    let reg_b = if let Some(rb) = node_ymm.get(b_idx).copied().flatten() {
                        rb
                    } else if b_idx == a {
                        reg_a
                    } else {
                        emit_load_ymm_rbp(&mut code, 1, disp_b_fma);
                        1
                    };
                    let opt_rc = if c_idx == a {
                        Some(reg_a)
                    } else if c_idx == b_idx {
                        Some(reg_b)
                    } else {
                        node_ymm.get(c_idx).copied().flatten()
                    };

                    free_if_dying(a, idx, &last_use, &mut free_ymm_mask, &mut node_ymm);
                    if b_idx != a {
                        free_if_dying(b_idx, idx, &last_use, &mut free_ymm_mask, &mut node_ymm);
                    }
                    if c_idx != a && c_idx != b_idx {
                        free_if_dying(c_idx, idx, &last_use, &mut free_ymm_mask, &mut node_ymm);
                    }
                    let dst_reg = alloc_ymm_slot(idx, &mut free_ymm_mask, &mut node_ymm);

                    if dst_reg == reg_a {
                        if let Some(rc) = opt_rc {
                            emit_vex_fma_ymm_rr(&mut code, 0xA8, dst_reg, reg_b, rc);
                        } else {
                            emit_vex_fma_ymm_rm_rbp(&mut code, 0xA8, dst_reg, reg_b, disp_c_fma);
                        }
                    } else if dst_reg == reg_b {
                        if let Some(rc) = opt_rc {
                            emit_vex_fma_ymm_rr(&mut code, 0xA8, dst_reg, reg_a, rc);
                        } else {
                            emit_vex_fma_ymm_rm_rbp(&mut code, 0xA8, dst_reg, reg_a, disp_c_fma);
                        }
                    } else if Some(dst_reg) == opt_rc {
                        emit_vex_fma_ymm_rr(&mut code, 0xB8, dst_reg, reg_a, reg_b);
                    } else {
                        emit_vex_ymm_rr(&mut code, 0x28, dst_reg, 0, reg_a);
                        if let Some(rc) = opt_rc {
                            emit_vex_fma_ymm_rr(&mut code, 0xA8, dst_reg, reg_b, rc);
                        } else {
                            emit_vex_fma_ymm_rm_rbp(&mut code, 0xA8, dst_reg, reg_b, disp_c_fma);
                        }
                    }
                    if dst_reg == 0 {
                        emit_store_ymm_rbp(&mut code, 0, disp);
                    }
                }
                Opcode::CmpGt | Opcode::CmpLt | Opcode::CmpEq => {
                    let (lhs, disp_lhs, rhs, disp_rhs, imm8) = match frame.opcode {
                        Opcode::CmpGt => (b, disp_b, a, disp_a, 0x01u8),
                        Opcode::CmpLt => (a, disp_a, b, disp_b, 0x01u8),
                        _ => (a, disp_a, b, disp_b, 0x00u8),
                    };
                    let reg_lhs = if let Some(rl) = node_ymm.get(lhs).copied().flatten() {
                        rl
                    } else {
                        emit_load_ymm_rbp(&mut code, 0, disp_lhs);
                        0
                    };
                    let reg_rhs = if let Some(rr) = node_ymm.get(rhs).copied().flatten() {
                        rr
                    } else {
                        emit_load_ymm_rbp(&mut code, 1, disp_rhs);
                        1
                    };
                    free_if_dying(a, idx, &last_use, &mut free_ymm_mask, &mut node_ymm);
                    if b != a {
                        free_if_dying(b, idx, &last_use, &mut free_ymm_mask, &mut node_ymm);
                    }
                    let dst_reg = alloc_ymm_slot(idx, &mut free_ymm_mask, &mut node_ymm);
                    emit_vex_ymm_rr(&mut code, 0xC2, dst_reg, reg_lhs, reg_rhs);
                    code.push(imm8);
                    if dst_reg == 0 {
                        emit_store_ymm_rbp(&mut code, 0, disp);
                    }
                }
                Opcode::SelectZero | Opcode::MaskAnd | Opcode::MaskOr => {
                    let vex_op = if frame.opcode == Opcode::MaskOr {
                        0x56
                    } else {
                        0x54
                    };
                    let reg_a = if let Some(ra) = node_ymm.get(a).copied().flatten() {
                        ra
                    } else {
                        emit_load_ymm_rbp(&mut code, 0, disp_a);
                        0
                    };
                    let opt_rb = node_ymm.get(b).copied().flatten();
                    free_if_dying(a, idx, &last_use, &mut free_ymm_mask, &mut node_ymm);
                    if b != a {
                        free_if_dying(b, idx, &last_use, &mut free_ymm_mask, &mut node_ymm);
                    }
                    let dst_reg = alloc_ymm_slot(idx, &mut free_ymm_mask, &mut node_ymm);
                    if let Some(rb) = opt_rb {
                        emit_vex_ymm_rr(&mut code, vex_op, dst_reg, reg_a, rb);
                    } else {
                        emit_vex_ymm_rm_rbp(&mut code, vex_op, dst_reg, reg_a, disp_b);
                    }
                    if dst_reg == 0 {
                        emit_store_ymm_rbp(&mut code, 0, disp);
                    }
                }
                Opcode::Sqrt => {
                    let opt_ra = node_ymm.get(a).copied().flatten();
                    free_if_dying(a, idx, &last_use, &mut free_ymm_mask, &mut node_ymm);
                    let dst_reg = alloc_ymm_slot(idx, &mut free_ymm_mask, &mut node_ymm);
                    if let Some(ra) = opt_ra {
                        emit_vex_ymm_rr(&mut code, 0x51, dst_reg, 0, ra);
                    } else {
                        emit_vex_ymm_rm_rbp(&mut code, 0x51, dst_reg, 0, disp_a);
                    }
                    if dst_reg == 0 {
                        emit_store_ymm_rbp(&mut code, 0, disp);
                    }
                }
                Opcode::Floor | Opcode::Ceil => {
                    let imm8 = if frame.opcode == Opcode::Floor {
                        0x09u8
                    } else {
                        0x0Au8
                    };
                    let opt_ra = node_ymm.get(a).copied().flatten();
                    free_if_dying(a, idx, &last_use, &mut free_ymm_mask, &mut node_ymm);
                    let dst_reg = alloc_ymm_slot(idx, &mut free_ymm_mask, &mut node_ymm);
                    if let Some(ra) = opt_ra {
                        emit_vex_roundpd_rr(&mut code, dst_reg, ra, imm8);
                    } else {
                        emit_vex_roundpd_rm_rbp(&mut code, dst_reg, disp_a, imm8);
                    }
                    if dst_reg == 0 {
                        emit_store_ymm_rbp(&mut code, 0, disp);
                    }
                }
                Opcode::Abs => {
                    let reg_a = if let Some(ra) = node_ymm.get(a).copied().flatten() {
                        ra
                    } else {
                        emit_load_ymm_rbp(&mut code, 0, disp_a);
                        0
                    };
                    free_if_dying(a, idx, &last_use, &mut free_ymm_mask, &mut node_ymm);
                    let dst_reg = alloc_ymm_slot(idx, &mut free_ymm_mask, &mut node_ymm);
                    // vandpd ymm_dst, ymm_reg_a, ymmword ptr [rbp - 64]
                    emit_vex_ymm_rm_rbp(&mut code, 0x54, dst_reg, reg_a, -64);
                    if dst_reg == 0 {
                        emit_store_ymm_rbp(&mut code, 0, disp);
                    }
                }
                Opcode::Ln => {
                    if let Some(ra) = node_ymm.get(a).copied().flatten() {
                        emit_vex_ymm_rr(&mut code, 0x28, 0, 0, ra);
                    } else {
                        emit_load_ymm_rbp(&mut code, 0, disp_a);
                    }
                    free_if_dying(a, idx, &last_use, &mut free_ymm_mask, &mut node_ymm);
                    emit_avx2_ln_ymm(&mut code, node_count, reductions.len(), disp);
                    let dst_reg = alloc_ymm_slot(idx, &mut free_ymm_mask, &mut node_ymm);
                    if dst_reg == 0 {
                        emit_store_ymm_rbp(&mut code, 0, disp);
                    } else {
                        emit_vex_ymm_rr(&mut code, 0x28, dst_reg, 0, 0);
                    }
                }
                Opcode::Exp => {
                    if let Some(ra) = node_ymm.get(a).copied().flatten() {
                        emit_vex_ymm_rr(&mut code, 0x28, 0, 0, ra);
                    } else {
                        emit_load_ymm_rbp(&mut code, 0, disp_a);
                    }
                    free_if_dying(a, idx, &last_use, &mut free_ymm_mask, &mut node_ymm);
                    emit_avx2_exp_ymm(&mut code, node_count, reductions.len(), disp);
                    let dst_reg = alloc_ymm_slot(idx, &mut free_ymm_mask, &mut node_ymm);
                    if dst_reg == 0 {
                        emit_store_ymm_rbp(&mut code, 0, disp);
                    } else {
                        emit_vex_ymm_rr(&mut code, 0x28, dst_reg, 0, 0);
                    }
                }
                Opcode::Gather
                | Opcode::ReduceSum
                | Opcode::ReduceMax
                | Opcode::ReduceMin
                | Opcode::RingEnqueue
                | Opcode::AssertContract
                | Opcode::ConstI64
                | Opcode::LocalGet
                | Opcode::LocalSet
                | Opcode::MaskNot
                | Opcode::Cast
                | Opcode::BitAnd
                | Opcode::BitOr
                | Opcode::BitXor
                | Opcode::Shl
                | Opcode::ShrU
                | Opcode::Rem
                | Opcode::ShrS
                | Opcode::CmpLtU
                | Opcode::Block
                | Opcode::Loop
                | Opcode::If
                | Opcode::Else
                | Opcode::End
                | Opcode::Br
                | Opcode::BrIf
                | Opcode::RegionNew
                | Opcode::RegionGrow
                | Opcode::RegionLen
                | Opcode::RegionLoad
                | Opcode::RegionStore
                | Opcode::RegionFree
                | Opcode::RegionLease
                | Opcode::RegionEndLease
                | Opcode::RegionMove
                | Opcode::RegionDrop
                | Opcode::RegionColumn
                | Opcode::RegionColumnStore
                | Opcode::Func
                | Opcode::Return
                | Opcode::Call
                | Opcode::CallArg
                | Opcode::ConstDataLen
                | Opcode::ConstDataLoad
                | Opcode::BrTable
                | Opcode::CallIndirect
                | Opcode::SysArgc
                | Opcode::SysArgv
                | Opcode::SysOpenAt
                | Opcode::SysRead
                | Opcode::SysWrite
                | Opcode::SysClose
                | Opcode::SysStat
                | Opcode::SysClockGettime
                | Opcode::SysExit
                | Opcode::SysSocket
                | Opcode::SysSetsockopt
                | Opcode::SysBind
                | Opcode::SysListen
                | Opcode::SysAccept
                | Opcode::SysConnect
                | Opcode::SysGetsockname
                | Opcode::SysSendTo
                | Opcode::SysRecvFrom
                | Opcode::SysEpollCreate
                | Opcode::SysEpollCtl
                | Opcode::SysEpollWait
                | Opcode::ChanSend
                | Opcode::ChanTrySend
                | Opcode::ChanRecv
                | Opcode::ChanTryRecv
                | Opcode::ChanRecvVal
                | Opcode::ChanClose
                | Opcode::SysEventfd
                | Opcode::ChanBindEventfd
                | Opcode::TaskSpawn
                | Opcode::TaskJoin
                | Opcode::TaskSelf
                | Opcode::SysCpuCount
                | Opcode::FfiBuf
                | Opcode::FfiCall => {}
            }
        }

        if let [spec] = reductions {
            let reg_in = if let Some(r) = node_ymm.get(spec.reduce_input_idx).copied().flatten() {
                r
            } else {
                emit_load_ymm_rbp(&mut code, 0, node_disp(spec.reduce_input_idx));
                0
            };
            match spec.reduction {
                AotReduction::Sum => {
                    // test r11b, 1
                    code.extend_from_slice(&[0x41, 0xF6, 0xC3, 0x01]);
                    // jnz +7 (skip 5-byte vaddpd ymm14 + 2-byte jmp)
                    code.extend_from_slice(&[0x75, 0x07]);
                    emit_vex_ymm_rr(&mut code, 0x58, 14, 14, reg_in);
                    // jmp +5 (skip 5-byte vaddpd ymm15)
                    code.extend_from_slice(&[0xEB, 0x05]);
                    emit_vex_ymm_rr(&mut code, 0x58, 15, 15, reg_in);
                    // inc r11
                    code.extend_from_slice(&[0x49, 0xFF, 0xC3]);
                }
                AotReduction::Max => {
                    // vmaxpd ymm14, ymm_reg_in, ymm14 (preserves non-NaN accumulator in src2)
                    emit_vex_ymm_rr(&mut code, 0x5F, 14, reg_in, 14);
                    // inc r11
                    code.extend_from_slice(&[0x49, 0xFF, 0xC3]);
                }
                AotReduction::Min => {
                    // vminpd ymm14, ymm_reg_in, ymm14 (preserves non-NaN accumulator in src2)
                    emit_vex_ymm_rr(&mut code, 0x5D, 14, reg_in, 14);
                    // inc r11
                    code.extend_from_slice(&[0x49, 0xFF, 0xC3]);
                }
            }
        } else {
            // Multi-reduction fallback: flush any register-allocated reduction inputs to stack slots
            // and accumulate into `[rbp + acc0 + rdx]`.
            for spec in reductions {
                if let Some(r) = node_ymm.get(spec.reduce_input_idx).copied().flatten() {
                    emit_store_ymm_rbp(&mut code, r, node_disp(spec.reduce_input_idx));
                }
            }
            // mov rdx, r11; and edx, 1; shl rdx, 5; inc r11
            code.extend_from_slice(&[0x4C, 0x89, 0xDA]);
            code.extend_from_slice(&[0x83, 0xE2, 0x01]);
            code.extend_from_slice(&[0x48, 0xC1, 0xE2, 0x05]);
            code.extend_from_slice(&[0x49, 0xFF, 0xC3]);

            for (red_k, spec) in reductions.iter().enumerate() {
                let disp_red_in = node_disp(spec.reduce_input_idx);
                let acc0 = red_acc_disp(node_count, red_k, 0);
                match spec.reduction {
                    AotReduction::Sum => {
                        code.extend_from_slice(&[0xC5, 0xFD, 0x10, 0x84, 0x15]);
                        code.extend_from_slice(&acc0.to_le_bytes());
                        code.extend_from_slice(&[0xC5, 0xFD, 0x58, 0x85]);
                        code.extend_from_slice(&disp_red_in.to_le_bytes());
                        code.extend_from_slice(&[0xC5, 0xFD, 0x11, 0x84, 0x15]);
                        code.extend_from_slice(&acc0.to_le_bytes());
                    }
                    AotReduction::Max => {
                        emit_load_ymm0_rbp(&mut code, disp_red_in);
                        code.extend_from_slice(&[0xC5, 0xFD, 0x5F, 0x85]);
                        code.extend_from_slice(&acc0.to_le_bytes());
                        emit_store_ymm0_rbp(&mut code, acc0);
                    }
                    AotReduction::Min => {
                        emit_load_ymm0_rbp(&mut code, disp_red_in);
                        code.extend_from_slice(&[0xC5, 0xFD, 0x5D, 0x85]);
                        code.extend_from_slice(&acc0.to_le_bytes());
                        emit_store_ymm0_rbp(&mut code, acc0);
                    }
                }
            }
        }

        // add rcx, 4
        code.extend_from_slice(&[0x48, 0x83, 0xC1, 0x04]);
        // jmp avx2_loop_top (E9 <rel32>)
        code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]);
        let jmp_avx2_back = code.len() - 4;
        patch_rel32(&mut code, jmp_avx2_back, avx2_loop_top)?;

        let avx2_exit_pos = code.len();
        patch_rel32(&mut code, ja_avx2_exit_patch_pos, avx2_exit_pos)?;

        // Flush register-pinned primary reduction accumulators (`ymm14`, `ymm15`) back to stack
        // slots before `vzeroupper` and scalar cleanup.
        if reductions.len() == 1 {
            emit_store_ymm_rbp(&mut code, 14, red_acc_disp(node_count, 0, 0));
            if reductions.first().map(|s| s.reduction) == Some(AotReduction::Sum) {
                emit_store_ymm_rbp(&mut code, 15, red_acc_disp(node_count, 0, 4));
            }
        }

        // Clear upper 128 bits of all YMM registers (`vzeroupper`) before scalar tail/reduction.
        code.extend_from_slice(&[0xC5, 0xF8, 0x77]);

        // Convert `r11` from 4-element vector count to scalar element index (`shl r11, 2`)
        // so any scalar tail elements land in the exact matching `(r11 & 7)` lane.
        // shl r11, 2
        code.extend_from_slice(&[0x49, 0xC1, 0xE3, 0x02]);
    }

    // 5b. Scalar Cleanup / Indirect-Gather / FilterCompact Loop (`rcx` .. `rbx`).
    let loop_top = code.len();
    // cmp rcx, rbx
    code.extend_from_slice(&[0x48, 0x39, 0xD9]);
    // jae loop_exit (0F 83 <rel32>)
    code.extend_from_slice(&[0x0F, 0x83, 0x00, 0x00, 0x00, 0x00]);
    let jae_exit_patch_pos = code.len() - 4;

    // Emit native stencils for each loop-evaluated Column node.
    for (idx, frame) in program.nodes.iter().enumerate() {
        if !eval_in_loop.get(idx).copied().unwrap_or(false)
            || phases.get(idx).copied() != Some(AotNodePhase::Column)
        {
            continue;
        }
        let disp = node_disp(idx);
        let disp_a = node_disp(frame.in_a as usize);
        let disp_b = node_disp(frame.in_b as usize);

        match frame.opcode {
            Opcode::ConstF64 => {}
            Opcode::ArenaInput | Opcode::ArenaSlice => {
                let meta = col_metas.get(idx).copied().unwrap_or(AotColMeta {
                    origin_arena: None,
                    slice_offset: 0,
                    col_len: 0,
                });
                let orig_arena = meta.origin_arena.unwrap_or(frame.in_a as usize);
                let arena_off = arena_byte_offsets
                    .get(orig_arena)
                    .copied()
                    .unwrap_or(0)
                    .saturating_add(meta.slice_offset.saturating_mul(8));
                // mov rax, r12
                code.extend_from_slice(&[0x4C, 0x89, 0xE0]);
                if arena_off > 0 {
                    // movabs rdx, arena_off; add rax, rdx
                    code.extend_from_slice(&[0x48, 0xBA]);
                    code.extend_from_slice(&arena_off.to_le_bytes());
                    code.extend_from_slice(&[0x48, 0x01, 0xD0]);
                }
                // movsd xmm0, [rax + rcx * 8]
                code.extend_from_slice(&[0xF2, 0x0F, 0x10, 0x04, 0xC8]);
                emit_store_xmm0_rbp(&mut code, disp);
            }
            Opcode::ArenaMutate | Opcode::FilterCompact => {
                emit_load_xmm0_rbp(&mut code, disp_b);
                emit_store_xmm0_rbp(&mut code, disp);
            }
            Opcode::Add => {
                emit_load_xmm0_rbp(&mut code, disp_a);
                // addsd xmm0, [rbp + disp_b]
                code.extend_from_slice(&[0xF2, 0x0F, 0x58, 0x85]);
                code.extend_from_slice(&disp_b.to_le_bytes());
                emit_store_xmm0_rbp(&mut code, disp);
            }
            Opcode::Sub => {
                emit_load_xmm0_rbp(&mut code, disp_a);
                // subsd xmm0, [rbp + disp_b]
                code.extend_from_slice(&[0xF2, 0x0F, 0x5C, 0x85]);
                code.extend_from_slice(&disp_b.to_le_bytes());
                emit_store_xmm0_rbp(&mut code, disp);
            }
            Opcode::Mul => {
                emit_load_xmm0_rbp(&mut code, disp_a);
                // mulsd xmm0, [rbp + disp_b]
                code.extend_from_slice(&[0xF2, 0x0F, 0x59, 0x85]);
                code.extend_from_slice(&disp_b.to_le_bytes());
                emit_store_xmm0_rbp(&mut code, disp);
            }
            Opcode::Div => {
                emit_load_xmm0_rbp(&mut code, disp_a);
                // divsd xmm0, [rbp + disp_b]
                code.extend_from_slice(&[0xF2, 0x0F, 0x5E, 0x85]);
                code.extend_from_slice(&disp_b.to_le_bytes());
                emit_store_xmm0_rbp(&mut code, disp);
            }
            Opcode::Min => {
                emit_load_xmm0_rbp(&mut code, disp_a);
                // minsd xmm0, [rbp + disp_b]
                code.extend_from_slice(&[0xF2, 0x0F, 0x5D, 0x85]);
                code.extend_from_slice(&disp_b.to_le_bytes());
                emit_store_xmm0_rbp(&mut code, disp);
            }
            Opcode::Max => {
                emit_load_xmm0_rbp(&mut code, disp_a);
                // maxsd xmm0, [rbp + disp_b]
                code.extend_from_slice(&[0xF2, 0x0F, 0x5F, 0x85]);
                code.extend_from_slice(&disp_b.to_le_bytes());
                emit_store_xmm0_rbp(&mut code, disp);
            }
            Opcode::Fma => {
                let (in_b, in_c) = frame.decode_fma_bc();
                let disp_b_fma = node_disp(in_b as usize);
                let disp_c_fma = node_disp(in_c as usize);
                emit_load_xmm0_rbp(&mut code, disp_a);
                // movsd xmm1, [rbp + disp_b_fma]
                code.extend_from_slice(&[0xF2, 0x0F, 0x10, 0x8D]);
                code.extend_from_slice(&disp_b_fma.to_le_bytes());
                emit_vex_fma213_xmm_rm_rbp(&mut code, 0, 1, disp_c_fma);
                emit_store_xmm0_rbp(&mut code, disp);
            }
            Opcode::CmpGt => {
                // Load `b` into xmm0 and `a` into xmm1; `cmpltsd xmm0, xmm1` computes `b < a` (`a > b`).
                emit_load_xmm0_rbp(&mut code, disp_b);
                // movsd xmm1, [rbp + disp_a]
                code.extend_from_slice(&[0xF2, 0x0F, 0x10, 0x8D]);
                code.extend_from_slice(&disp_a.to_le_bytes());
                // cmpltsd xmm0, xmm1 (F2 0F C2 C1 01)
                code.extend_from_slice(&[0xF2, 0x0F, 0xC2, 0xC1, 0x01]);
                emit_store_xmm0_rbp(&mut code, disp);
            }
            Opcode::CmpLt => {
                emit_load_xmm0_rbp(&mut code, disp_a);
                // movsd xmm1, [rbp + disp_b]
                code.extend_from_slice(&[0xF2, 0x0F, 0x10, 0x8D]);
                code.extend_from_slice(&disp_b.to_le_bytes());
                // cmpltsd xmm0, xmm1 (F2 0F C2 C1 01)
                code.extend_from_slice(&[0xF2, 0x0F, 0xC2, 0xC1, 0x01]);
                emit_store_xmm0_rbp(&mut code, disp);
            }
            Opcode::CmpEq => {
                emit_load_xmm0_rbp(&mut code, disp_a);
                // movsd xmm1, [rbp + disp_b]
                code.extend_from_slice(&[0xF2, 0x0F, 0x10, 0x8D]);
                code.extend_from_slice(&disp_b.to_le_bytes());
                // cmpeqsd xmm0, xmm1 (F2 0F C2 C1 00)
                code.extend_from_slice(&[0xF2, 0x0F, 0xC2, 0xC1, 0x00]);
                emit_store_xmm0_rbp(&mut code, disp);
            }
            Opcode::SelectZero | Opcode::MaskAnd => {
                emit_load_xmm0_rbp(&mut code, disp_a);
                // movsd xmm1, [rbp + disp_b]
                code.extend_from_slice(&[0xF2, 0x0F, 0x10, 0x8D]);
                code.extend_from_slice(&disp_b.to_le_bytes());
                // andpd xmm0, xmm1 (branchless bitmask select / conjunction)
                code.extend_from_slice(&[0x66, 0x0F, 0x54, 0xC1]);
                emit_store_xmm0_rbp(&mut code, disp);
            }
            Opcode::MaskOr => {
                emit_load_xmm0_rbp(&mut code, disp_a);
                // movsd xmm1, [rbp + disp_b]
                code.extend_from_slice(&[0xF2, 0x0F, 0x10, 0x8D]);
                code.extend_from_slice(&disp_b.to_le_bytes());
                // orpd xmm0, xmm1 (branchless bitmask disjunction)
                code.extend_from_slice(&[0x66, 0x0F, 0x56, 0xC1]);
                emit_store_xmm0_rbp(&mut code, disp);
            }
            Opcode::Abs => {
                // mov rax, [rbp + disp_a]; btr rax, 63; mov [rbp + disp], rax
                code.extend_from_slice(&[0x48, 0x8B, 0x85]);
                code.extend_from_slice(&disp_a.to_le_bytes());
                code.extend_from_slice(&[0x48, 0x0F, 0xBA, 0xF0, 0x3F]);
                code.extend_from_slice(&[0x48, 0x89, 0x85]);
                code.extend_from_slice(&disp.to_le_bytes());
            }
            Opcode::Sqrt => {
                // sqrtsd xmm0, [rbp + disp_a]
                code.extend_from_slice(&[0xF2, 0x0F, 0x51, 0x85]);
                code.extend_from_slice(&disp_a.to_le_bytes());
                emit_store_xmm0_rbp(&mut code, disp);
            }
            Opcode::Floor => {
                emit_load_xmm0_rbp(&mut code, disp_a);
                // roundsd xmm0, xmm0, 0x09
                code.extend_from_slice(&[0x66, 0x0F, 0x3A, 0x0B, 0xC0, 0x09]);
                emit_store_xmm0_rbp(&mut code, disp);
            }
            Opcode::Ceil => {
                emit_load_xmm0_rbp(&mut code, disp_a);
                // roundsd xmm0, xmm0, 0x0A
                code.extend_from_slice(&[0x66, 0x0F, 0x3A, 0x0B, 0xC0, 0x0A]);
                emit_store_xmm0_rbp(&mut code, disp);
            }
            Opcode::Ln => {
                emit_x87_ln_slot(&mut code, disp_a, disp);
            }
            Opcode::Exp => {
                emit_x87_exp_slot(&mut code, disp_a, disp);
            }
            Opcode::Gather => {
                let proof = program
                    .proofs
                    .get(usize::from(frame.proof_idx.saturating_sub(1)))
                    .ok_or(AotError::UnsupportedGraph("missing gather ProofEntry"))?;
                let target_meta =
                    col_metas
                        .get(frame.in_a as usize)
                        .copied()
                        .unwrap_or(AotColMeta {
                            origin_arena: None,
                            slice_offset: 0,
                            col_len: 0,
                        });
                let target_arena_idx = target_meta
                    .origin_arena
                    .unwrap_or(usize::from(proof.target_arena));
                let target_off = arena_byte_offsets
                    .get(target_arena_idx)
                    .copied()
                    .unwrap_or(0)
                    .saturating_add(target_meta.slice_offset.saturating_mul(8));
                let bound_hi = u64::from(proof.bound_hi).min(target_meta.col_len);

                // Load index f64 into xmm0: movsd xmm0, [rbp + disp_b]
                emit_load_xmm0_rbp(&mut code, disp_b);
                // Convert f64 to signed 64-bit integer in rdx: cvttsd2si rdx, xmm0
                code.extend_from_slice(&[0xF2, 0x48, 0x0F, 0x2C, 0xD0]);
                // Verify exact integer round-trip (`xmm0 == (f64)rdx` and not NaN) to reject
                // fractional indices (`1.5`), negative fractions (`-0.5`), and NaN/Inf:
                // xorpd xmm1, xmm1
                code.extend_from_slice(&[0x66, 0x0F, 0x57, 0xC9]);
                // cvtsi2sd xmm1, rdx
                code.extend_from_slice(&[0xF2, 0x48, 0x0F, 0x2A, 0xCA]);
                // ucomisd xmm0, xmm1
                code.extend_from_slice(&[0x66, 0x0F, 0x2E, 0xC1]);
                // jp +17 (NaN parity -> jump to exit(71))
                code.extend_from_slice(&[0x7A, 0x11]);
                // jne +15 (fractional/non-integer -> jump to exit(71))
                code.extend_from_slice(&[0x75, 0x0F]);
                // Bounds check: cmp rdx, bound_hi (unsigned comparison catches < 0 and >= bound_hi)
                code.extend_from_slice(&[0x48, 0xB8]);
                code.extend_from_slice(&bound_hi.to_le_bytes());
                // cmp rdx, rax
                code.extend_from_slice(&[0x48, 0x39, 0xC2]);
                // jb +12 (skip exit(71))
                code.extend_from_slice(&[0x72, 0x0C]);
                emit_sys_exit(&mut code, AOT_EXIT_GATHER_OOB as u32);

                // mov rax, r12
                code.extend_from_slice(&[0x4C, 0x89, 0xE0]);
                if target_off > 0 {
                    // movabs r8, target_off; add rax, r8
                    code.extend_from_slice(&[0x49, 0xB8]);
                    code.extend_from_slice(&target_off.to_le_bytes());
                    code.extend_from_slice(&[0x4C, 0x01, 0xC0]);
                }
                // movsd xmm0, [rax + rdx * 8]
                code.extend_from_slice(&[0xF2, 0x0F, 0x10, 0x04, 0xD0]);
                emit_store_xmm0_rbp(&mut code, disp);
            }
            Opcode::ReduceSum
            | Opcode::ReduceMax
            | Opcode::ReduceMin
            | Opcode::RingEnqueue
            | Opcode::AssertContract
            | Opcode::ConstI64
            | Opcode::LocalGet
            | Opcode::LocalSet
            | Opcode::MaskNot
            | Opcode::Cast
            | Opcode::BitAnd
            | Opcode::BitOr
            | Opcode::BitXor
            | Opcode::Shl
            | Opcode::ShrU
            | Opcode::Rem
            | Opcode::ShrS
            | Opcode::CmpLtU
            | Opcode::Block
            | Opcode::Loop
            | Opcode::If
            | Opcode::Else
            | Opcode::End
            | Opcode::Br
            | Opcode::BrIf
            | Opcode::RegionNew
            | Opcode::RegionGrow
            | Opcode::RegionLen
            | Opcode::RegionLoad
            | Opcode::RegionStore
            | Opcode::RegionFree
            | Opcode::RegionLease
            | Opcode::RegionEndLease
            | Opcode::RegionMove
            | Opcode::RegionDrop
            | Opcode::RegionColumn
            | Opcode::RegionColumnStore
            | Opcode::Func
            | Opcode::Return
            | Opcode::Call
            | Opcode::CallArg
            | Opcode::ConstDataLen
            | Opcode::ConstDataLoad
            | Opcode::BrTable
            | Opcode::CallIndirect
            | Opcode::SysArgc
            | Opcode::SysArgv
            | Opcode::SysOpenAt
            | Opcode::SysRead
            | Opcode::SysWrite
            | Opcode::SysClose
            | Opcode::SysStat
            | Opcode::SysClockGettime
            | Opcode::SysExit
            | Opcode::SysSocket
            | Opcode::SysSetsockopt
            | Opcode::SysBind
            | Opcode::SysListen
            | Opcode::SysAccept
            | Opcode::SysConnect
            | Opcode::SysGetsockname
            | Opcode::SysSendTo
            | Opcode::SysRecvFrom
            | Opcode::SysEpollCreate
            | Opcode::SysEpollCtl
            | Opcode::SysEpollWait
            | Opcode::ChanSend
            | Opcode::ChanTrySend
            | Opcode::ChanRecv
            | Opcode::ChanTryRecv
            | Opcode::ChanRecvVal
            | Opcode::ChanClose
            | Opcode::SysEventfd
            | Opcode::ChanBindEventfd
            | Opcode::TaskSpawn
            | Opcode::TaskJoin
            | Opcode::TaskSelf
            | Opcode::SysCpuCount
            | Opcode::FfiBuf
            | Opcode::FfiCall => {}
        }
    }

    // 6. Accumulate each reduction's input into its scalar accumulator lane.
    let mut jz_skip_accum_patch: Option<usize> = None;
    if let Some(mask_idx) = filter_mask_node {
        let disp_mask = node_disp(mask_idx);
        // mov rax, [rbp + disp_mask]
        code.extend_from_slice(&[0x48, 0x8B, 0x85]);
        code.extend_from_slice(&disp_mask.to_le_bytes());
        // test rax, rax
        code.extend_from_slice(&[0x48, 0x85, 0xC0]);
        // jz skip_accum (0F 84 <rel32>)
        code.extend_from_slice(&[0x0F, 0x84, 0x00, 0x00, 0x00, 0x00]);
        jz_skip_accum_patch = Some(code.len() - 4);
    }

    // rdx = r11 & 7; r11 += 1
    // mov rdx, r11
    code.extend_from_slice(&[0x4C, 0x89, 0xDA]);
    // and edx, 7
    code.extend_from_slice(&[0x83, 0xE2, 0x07]);
    // inc r11
    code.extend_from_slice(&[0x49, 0xFF, 0xC3]);

    for (red_k, spec) in reductions.iter().enumerate() {
        let disp_red_in = node_disp(spec.reduce_input_idx);
        let acc0 = red_acc_disp(node_count, red_k, 0);
        let acc4 = red_acc_disp(node_count, red_k, 4);
        match spec.reduction {
            AotReduction::Sum => {
                // movsd xmm0, [rbp + rdx * 8 + acc0]
                code.extend_from_slice(&[0xF2, 0x0F, 0x10, 0x84, 0xD5]);
                code.extend_from_slice(&acc0.to_le_bytes());
                // addsd xmm0, [rbp + disp_red_in]
                code.extend_from_slice(&[0xF2, 0x0F, 0x58, 0x85]);
                code.extend_from_slice(&disp_red_in.to_le_bytes());
                // movsd [rbp + rdx * 8 + acc0], xmm0
                code.extend_from_slice(&[0xF2, 0x0F, 0x11, 0x84, 0xD5]);
                code.extend_from_slice(&acc0.to_le_bytes());
            }
            AotReduction::Max => {
                // Load input into xmm0 (`src1`) and accumulator `[rbp + acc4]` as `src2`:
                // x86 `maxsd` returns `src2` on NaN, preserving the non-NaN accumulator (matching `f64::max`).
                emit_load_xmm0_rbp(&mut code, disp_red_in);
                // maxsd xmm0, [rbp + acc4]
                code.extend_from_slice(&[0xF2, 0x0F, 0x5F, 0x85]);
                code.extend_from_slice(&acc4.to_le_bytes());
                emit_store_xmm0_rbp(&mut code, acc4);
            }
            AotReduction::Min => {
                // Load input into xmm0 (`src1`) and accumulator `[rbp + acc4]` as `src2`:
                // x86 `minsd` returns `src2` on NaN, preserving the non-NaN accumulator (matching `f64::min`).
                emit_load_xmm0_rbp(&mut code, disp_red_in);
                // minsd xmm0, [rbp + acc4]
                code.extend_from_slice(&[0xF2, 0x0F, 0x5D, 0x85]);
                code.extend_from_slice(&acc4.to_le_bytes());
                emit_store_xmm0_rbp(&mut code, acc4);
            }
        }
    }

    if let Some(patch_pos) = jz_skip_accum_patch {
        let target = code.len();
        patch_rel32(&mut code, patch_pos, target)?;
    }

    // Loop increment & jump back to `loop_top`:
    // inc rcx
    code.extend_from_slice(&[0x48, 0xFF, 0xC1]);
    // jmp loop_top (E9 <rel32>)
    code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]);
    let jmp_back_pos = code.len() - 4;
    patch_rel32(&mut code, jmp_back_pos, loop_top)?;

    // Patch `loop_exit` target:
    let loop_exit_pos = code.len();
    patch_rel32(&mut code, jae_exit_patch_pos, loop_exit_pos)?;

    // 7. Post-loop reduction across accumulator lanes for each `AotReductionSpec`,
    //    storing the scalar reduction result into `[rbp + node_disp(spec.reduce_idx)]`.
    for (red_k, spec) in reductions.iter().enumerate() {
        match spec.reduction {
            AotReduction::Sum => {
                // ((acc[0] + acc[1]) + (acc[2] + acc[3])) + (acc[4] + acc[5]) + (acc[6] + acc[7]) -> xmm0
                let d0 = red_acc_disp(node_count, red_k, 0);
                let d1 = red_acc_disp(node_count, red_k, 1);
                let d2 = red_acc_disp(node_count, red_k, 2);
                let d3 = red_acc_disp(node_count, red_k, 3);
                let d4 = red_acc_disp(node_count, red_k, 4);
                let d5 = red_acc_disp(node_count, red_k, 5);
                let d6 = red_acc_disp(node_count, red_k, 6);
                let d7 = red_acc_disp(node_count, red_k, 7);

                emit_load_xmm0_rbp(&mut code, d0);
                // addsd xmm0, [rbp + d1]
                code.extend_from_slice(&[0xF2, 0x0F, 0x58, 0x85]);
                code.extend_from_slice(&d1.to_le_bytes());
                // movsd xmm1, [rbp + d2]
                code.extend_from_slice(&[0xF2, 0x0F, 0x10, 0x8D]);
                code.extend_from_slice(&d2.to_le_bytes());
                // addsd xmm1, [rbp + d3]
                code.extend_from_slice(&[0xF2, 0x0F, 0x58, 0x8D]);
                code.extend_from_slice(&d3.to_le_bytes());
                // addsd xmm0, xmm1
                code.extend_from_slice(&[0xF2, 0x0F, 0x58, 0xC1]);
                // movsd xmm1, [rbp + d4]
                code.extend_from_slice(&[0xF2, 0x0F, 0x10, 0x8D]);
                code.extend_from_slice(&d4.to_le_bytes());
                // addsd xmm1, [rbp + d5]
                code.extend_from_slice(&[0xF2, 0x0F, 0x58, 0x8D]);
                code.extend_from_slice(&d5.to_le_bytes());
                // addsd xmm0, xmm1
                code.extend_from_slice(&[0xF2, 0x0F, 0x58, 0xC1]);
                // movsd xmm1, [rbp + d6]
                code.extend_from_slice(&[0xF2, 0x0F, 0x10, 0x8D]);
                code.extend_from_slice(&d6.to_le_bytes());
                // addsd xmm1, [rbp + d7]
                code.extend_from_slice(&[0xF2, 0x0F, 0x58, 0x8D]);
                code.extend_from_slice(&d7.to_le_bytes());
                // addsd xmm0, xmm1
                code.extend_from_slice(&[0xF2, 0x0F, 0x58, 0xC1]);
            }
            AotReduction::Max => {
                emit_load_xmm0_rbp(&mut code, red_acc_disp(node_count, red_k, 4));
                for lane in 0..4i32 {
                    let dl = red_acc_disp(node_count, red_k, lane);
                    // maxsd xmm0, [rbp + dl]
                    code.extend_from_slice(&[0xF2, 0x0F, 0x5F, 0x85]);
                    code.extend_from_slice(&dl.to_le_bytes());
                }
            }
            AotReduction::Min => {
                emit_load_xmm0_rbp(&mut code, red_acc_disp(node_count, red_k, 4));
                for lane in 0..4i32 {
                    let dl = red_acc_disp(node_count, red_k, lane);
                    // minsd xmm0, [rbp + dl]
                    code.extend_from_slice(&[0xF2, 0x0F, 0x5D, 0x85]);
                    code.extend_from_slice(&dl.to_le_bytes());
                }
            }
        }
        emit_store_xmm0_rbp(&mut code, node_disp(spec.reduce_idx));
    }

    // 8. Post-loop scalar epilogue: evaluate all `PostReduceScalar` nodes in topological SSA order.
    for &idx in post_reduce_nodes {
        let Some(frame) = program.nodes.get(idx) else {
            continue;
        };
        let disp = node_disp(idx);
        let disp_a = node_disp(frame.in_a as usize);
        let disp_b = node_disp(frame.in_b as usize);

        match frame.opcode {
            Opcode::Add => {
                emit_load_xmm0_rbp(&mut code, disp_a);
                // addsd xmm0, [rbp + disp_b]
                code.extend_from_slice(&[0xF2, 0x0F, 0x58, 0x85]);
                code.extend_from_slice(&disp_b.to_le_bytes());
                emit_store_xmm0_rbp(&mut code, disp);
            }
            Opcode::Sub => {
                emit_load_xmm0_rbp(&mut code, disp_a);
                // subsd xmm0, [rbp + disp_b]
                code.extend_from_slice(&[0xF2, 0x0F, 0x5C, 0x85]);
                code.extend_from_slice(&disp_b.to_le_bytes());
                emit_store_xmm0_rbp(&mut code, disp);
            }
            Opcode::Mul => {
                emit_load_xmm0_rbp(&mut code, disp_a);
                // mulsd xmm0, [rbp + disp_b]
                code.extend_from_slice(&[0xF2, 0x0F, 0x59, 0x85]);
                code.extend_from_slice(&disp_b.to_le_bytes());
                emit_store_xmm0_rbp(&mut code, disp);
            }
            Opcode::Div => {
                emit_load_xmm0_rbp(&mut code, disp_a);
                // divsd xmm0, [rbp + disp_b]
                code.extend_from_slice(&[0xF2, 0x0F, 0x5E, 0x85]);
                code.extend_from_slice(&disp_b.to_le_bytes());
                emit_store_xmm0_rbp(&mut code, disp);
            }
            Opcode::Min => {
                emit_load_xmm0_rbp(&mut code, disp_a);
                // minsd xmm0, [rbp + disp_b]
                code.extend_from_slice(&[0xF2, 0x0F, 0x5D, 0x85]);
                code.extend_from_slice(&disp_b.to_le_bytes());
                emit_store_xmm0_rbp(&mut code, disp);
            }
            Opcode::Max => {
                emit_load_xmm0_rbp(&mut code, disp_a);
                // maxsd xmm0, [rbp + disp_b]
                code.extend_from_slice(&[0xF2, 0x0F, 0x5F, 0x85]);
                code.extend_from_slice(&disp_b.to_le_bytes());
                emit_store_xmm0_rbp(&mut code, disp);
            }
            Opcode::Fma => {
                let (in_b, in_c) = frame.decode_fma_bc();
                let disp_b_fma = node_disp(in_b as usize);
                let disp_c_fma = node_disp(in_c as usize);
                emit_load_xmm0_rbp(&mut code, disp_a);
                // movsd xmm1, [rbp + disp_b_fma]
                code.extend_from_slice(&[0xF2, 0x0F, 0x10, 0x8D]);
                code.extend_from_slice(&disp_b_fma.to_le_bytes());
                emit_vex_fma213_xmm_rm_rbp(&mut code, 0, 1, disp_c_fma);
                emit_store_xmm0_rbp(&mut code, disp);
            }
            Opcode::Abs => {
                // mov rax, [rbp + disp_a]; btr rax, 63; mov [rbp + disp], rax
                code.extend_from_slice(&[0x48, 0x8B, 0x85]);
                code.extend_from_slice(&disp_a.to_le_bytes());
                code.extend_from_slice(&[0x48, 0x0F, 0xBA, 0xF0, 0x3F]);
                code.extend_from_slice(&[0x48, 0x89, 0x85]);
                code.extend_from_slice(&disp.to_le_bytes());
            }
            Opcode::Sqrt => {
                // sqrtsd xmm0, [rbp + disp_a]
                code.extend_from_slice(&[0xF2, 0x0F, 0x51, 0x85]);
                code.extend_from_slice(&disp_a.to_le_bytes());
                emit_store_xmm0_rbp(&mut code, disp);
            }
            Opcode::Floor => {
                emit_load_xmm0_rbp(&mut code, disp_a);
                // roundsd xmm0, xmm0, 0x09
                code.extend_from_slice(&[0x66, 0x0F, 0x3A, 0x0B, 0xC0, 0x09]);
                emit_store_xmm0_rbp(&mut code, disp);
            }
            Opcode::Ceil => {
                emit_load_xmm0_rbp(&mut code, disp_a);
                // roundsd xmm0, xmm0, 0x0A
                code.extend_from_slice(&[0x66, 0x0F, 0x3A, 0x0B, 0xC0, 0x0A]);
                emit_store_xmm0_rbp(&mut code, disp);
            }
            Opcode::Ln => {
                emit_x87_ln_slot(&mut code, disp_a, disp);
            }
            Opcode::Exp => {
                emit_x87_exp_slot(&mut code, disp_a, disp);
            }
            Opcode::RingEnqueue => {
                emit_load_xmm0_rbp(&mut code, disp_a);
                emit_store_xmm0_rbp(&mut code, disp);
            }
            Opcode::AssertContract => {
                emit_load_xmm0_rbp(&mut code, disp_a);
                emit_store_xmm0_rbp(&mut code, disp);
                // mov rax, [rbp + disp_a]
                code.extend_from_slice(&[0x48, 0x8B, 0x85]);
                code.extend_from_slice(&disp_a.to_le_bytes());
                // movabs rdx, 0x7FF0_0000_0000_0000
                code.extend_from_slice(&[0x48, 0xBA]);
                code.extend_from_slice(&0x7FF0_0000_0000_0000_u64.to_le_bytes());
                // and rax, rdx
                code.extend_from_slice(&[0x48, 0x21, 0xD0]);
                // cmp rax, rdx
                code.extend_from_slice(&[0x48, 0x39, 0xD0]);
                // jne +12 (skip exit(70))
                code.extend_from_slice(&[0x75, 0x0C]);
                emit_sys_exit(&mut code, AOT_EXIT_CONTRACT_FAILED as u32);
            }
            _ => {
                return Err(AotError::UnsupportedGraph(
                    "unsupported opcode in post-reduction scalar phase",
                ))
            }
        }
    }

    // 9. Store final scalar `output_node` to `[rbp - 72]` (`disp8 = 0xB8`),
    //    write 8-byte little-endian `f64` to `stdout`, and exit(0).
    emit_load_xmm0_rbp(&mut code, node_disp(program.output_node as usize));
    // movsd [rbp - 72], xmm0
    code.extend_from_slice(&[0xF2, 0x0F, 0x11, 0x45, 0xB8]);

    if is_win64_target() {
        WIN64_IAT_PATCHES.with(|iat_cell| {
            WIN64_DATA_PATCHES.with(|data_cell| {
                WIN64_HELPER_CALLS.with(|hc_cell| {
                    WIN64_EXIT_JUMPS.with(|ex_cell| {
                        let mut sink = crate::aot_windows_rt::WinStubPatchSink {
                            iat: &mut iat_cell.borrow_mut(),
                            data: &mut data_cell.borrow_mut(),
                            helper_calls: &mut hc_cell.borrow_mut(),
                            exit_jumps: &mut ex_cell.borrow_mut(),
                        };
                        crate::aot_windows_rt::emit_win_columnar_stdout_exit(&mut code, &mut sink);
                    })
                })
            })
        });
    } else {
        // mov eax, 1
        code.extend_from_slice(&[0xB8, 0x01, 0x00, 0x00, 0x00]);
        // mov edi, 1
        code.extend_from_slice(&[0xBF, 0x01, 0x00, 0x00, 0x00]);
        // lea rsi, [rbp - 72]
        code.extend_from_slice(&[0x48, 0x8D, 0x75, 0xB8]);
        // mov edx, 8
        code.extend_from_slice(&[0xBA, 0x08, 0x00, 0x00, 0x00]);
        // syscall
        code.extend_from_slice(&[0x0F, 0x05]);

        emit_sys_exit(&mut code, 0);
    }
    Ok(code)
}

fn free_if_dying(
    src_node: usize,
    cur_idx: usize,
    last_use: &[usize],
    free_ymm_mask: &mut u16,
    node_ymm: &mut [Option<u8>],
) {
    if last_use.get(src_node).copied() == Some(cur_idx) {
        if let Some(slot) = node_ymm.get_mut(src_node) {
            if let Some(reg) = *slot {
                *free_ymm_mask |= 1u16 << reg;
                *slot = None;
            }
        }
    }
}

fn alloc_ymm_slot(node_idx: usize, free_ymm_mask: &mut u16, node_ymm: &mut [Option<u8>]) -> u8 {
    if *free_ymm_mask != 0 {
        let reg = u8::try_from(free_ymm_mask.trailing_zeros()).unwrap_or(0);
        *free_ymm_mask &= !(1u16 << reg);
        if let Some(slot) = node_ymm.get_mut(node_idx) {
            *slot = Some(reg);
        }
        reg
    } else {
        if let Some(slot) = node_ymm.get_mut(node_idx) {
            *slot = None;
        }
        0
    }
}

fn node_disp(node_idx: usize) -> i32 {
    let idx_i32 = i32::try_from(node_idx).unwrap_or(0);
    (-128i32).saturating_sub(idx_i32.saturating_mul(32))
}

fn red_acc_disp(node_count: usize, red_k: usize, lane: i32) -> i32 {
    let base_nodes =
        (-128i32).saturating_sub(i32::try_from(node_count).unwrap_or(0).saturating_mul(32));
    let red_base = base_nodes.saturating_sub(
        i32::try_from(red_k.saturating_add(1))
            .unwrap_or(1)
            .saturating_mul(64),
    );
    red_base.saturating_add(lane.saturating_mul(8))
}

fn emit_load_ymm_rax_rcx8(code: &mut Vec<u8>, dst: u8) {
    // vmovupd ymm_dst, ymmword ptr [rax + rcx * 8]
    let r_inv = if (dst & 8) == 0 { 0x80 } else { 0x00 };
    let byte1 = r_inv | 0x61; // ~X = 1, ~B = 1, mmmmm = 0x01 (0F)
    let byte2 = 0x7D; // W = 0, ~vvvv = 1111, L = 1 (256b), pp = 01 (0x66)
    let modrm = 0x04 | ((dst & 7) << 3);
    code.extend_from_slice(&[0xC4, byte1, byte2, 0x10, modrm, 0xC8]);
}

fn emit_load_ymm_rbp(code: &mut Vec<u8>, dst: u8, disp: i32) {
    // vmovupd ymm_dst, ymmword ptr [rbp + disp32]
    let r_inv = if (dst & 8) == 0 { 0x80 } else { 0x00 };
    let byte1 = r_inv | 0x61;
    let byte2 = 0x7D;
    let modrm = 0x85 | ((dst & 7) << 3);
    code.extend_from_slice(&[0xC4, byte1, byte2, 0x10, modrm]);
    code.extend_from_slice(&disp.to_le_bytes());
}

fn emit_store_ymm_rbp(code: &mut Vec<u8>, src: u8, disp: i32) {
    // vmovupd ymmword ptr [rbp + disp32], ymm_src
    let r_inv = if (src & 8) == 0 { 0x80 } else { 0x00 };
    let byte1 = r_inv | 0x61;
    let byte2 = 0x7D;
    let modrm = 0x85 | ((src & 7) << 3);
    code.extend_from_slice(&[0xC4, byte1, byte2, 0x11, modrm]);
    code.extend_from_slice(&disp.to_le_bytes());
}

fn emit_vex_ymm_rr(code: &mut Vec<u8>, opcode: u8, dst: u8, src1: u8, src2: u8) {
    let r_inv = if (dst & 8) == 0 { 0x80 } else { 0x00 };
    let b_inv = if (src2 & 8) == 0 { 0x20 } else { 0x00 };
    let byte1 = r_inv | 0x40 | b_inv | 0x01; // mmmmm = 0x01 (0F)
    let vvvv_inv = (!src1) & 0x0F;
    let byte2 = (vvvv_inv << 3) | 0x05; // L = 1 (256b), pp = 01 (0x66)
    let modrm = 0xC0 | ((dst & 7) << 3) | (src2 & 7);
    code.extend_from_slice(&[0xC4, byte1, byte2, opcode, modrm]);
}

fn emit_vex_ymm_rm_rbp(code: &mut Vec<u8>, opcode: u8, dst: u8, src1: u8, disp: i32) {
    let r_inv = if (dst & 8) == 0 { 0x80 } else { 0x00 };
    let byte1 = r_inv | 0x61; // ~X = 1, ~B = 1 (rbp), mmmmm = 0x01 (0F)
    let vvvv_inv = (!src1) & 0x0F;
    let byte2 = (vvvv_inv << 3) | 0x05; // L = 1 (256b), pp = 01 (0x66)
    let modrm = 0x85 | ((dst & 7) << 3);
    code.extend_from_slice(&[0xC4, byte1, byte2, opcode, modrm]);
    code.extend_from_slice(&disp.to_le_bytes());
}

fn emit_vex_roundpd_rr(code: &mut Vec<u8>, dst: u8, src: u8, imm8: u8) {
    let r_inv = if (dst & 8) == 0 { 0x80 } else { 0x00 };
    let b_inv = if (src & 8) == 0 { 0x20 } else { 0x00 };
    let byte1 = r_inv | 0x40 | b_inv | 0x03; // mmmmm = 0x03 (0F 3A)
    let byte2 = 0x7D; // ~vvvv = 1111, L = 1, pp = 01 (0x66)
    let modrm = 0xC0 | ((dst & 7) << 3) | (src & 7);
    code.extend_from_slice(&[0xC4, byte1, byte2, 0x09, modrm, imm8]);
}

fn emit_vex_roundpd_rm_rbp(code: &mut Vec<u8>, dst: u8, disp: i32, imm8: u8) {
    let r_inv = if (dst & 8) == 0 { 0x80 } else { 0x00 };
    let byte1 = r_inv | 0x63; // ~X = 1, ~B = 1, mmmmm = 0x03 (0F 3A)
    let byte2 = 0x7D;
    let modrm = 0x85 | ((dst & 7) << 3);
    code.extend_from_slice(&[0xC4, byte1, byte2, 0x09, modrm]);
    code.extend_from_slice(&disp.to_le_bytes());
    code.push(imm8);
}

fn emit_vex_fma_ymm_rr(code: &mut Vec<u8>, opcode: u8, dst: u8, src1: u8, src2: u8) {
    let r_inv = if (dst & 8) == 0 { 0x80 } else { 0x00 };
    let b_inv = if (src2 & 8) == 0 { 0x20 } else { 0x00 };
    let byte1 = r_inv | 0x40 | b_inv | 0x02; // mmmmm = 0x02 (0F 38)
    let vvvv_inv = (!src1) & 0x0F;
    let byte2 = 0x80 | (vvvv_inv << 3) | 0x05; // W = 1 (f64), L = 1 (256b), pp = 01 (0x66)
    let modrm = 0xC0 | ((dst & 7) << 3) | (src2 & 7);
    code.extend_from_slice(&[0xC4, byte1, byte2, opcode, modrm]);
}

fn emit_vex_fma_ymm_rm_rbp(code: &mut Vec<u8>, opcode: u8, dst: u8, src1: u8, disp: i32) {
    let r_inv = if (dst & 8) == 0 { 0x80 } else { 0x00 };
    let byte1 = r_inv | 0x62; // ~X = 1, ~B = 1 (rbp), mmmmm = 0x02 (0F 38)
    let vvvv_inv = (!src1) & 0x0F;
    let byte2 = 0x80 | (vvvv_inv << 3) | 0x05; // W = 1 (f64), L = 1 (256b), pp = 01 (0x66)
    let modrm = 0x85 | ((dst & 7) << 3);
    code.extend_from_slice(&[0xC4, byte1, byte2, opcode, modrm]);
    code.extend_from_slice(&disp.to_le_bytes());
}

fn emit_vex_fma213_xmm_rm_rbp(code: &mut Vec<u8>, dst: u8, src1: u8, disp: i32) {
    let r_inv = if (dst & 8) == 0 { 0x80 } else { 0x00 };
    let byte1 = r_inv | 0x62; // ~X = 1, ~B = 1 (rbp), mmmmm = 0x02 (0F 38)
    let vvvv_inv = (!src1) & 0x0F;
    let byte2 = 0x80 | (vvvv_inv << 3) | 0x01; // W = 1 (f64), L = 0 (scalar), pp = 01 (0x66)
    let modrm = 0x85 | ((dst & 7) << 3);
    code.extend_from_slice(&[0xC4, byte1, byte2, 0xA9, modrm]);
    code.extend_from_slice(&disp.to_le_bytes());
}

fn emit_vex_vpsrlq_ymm(code: &mut Vec<u8>, dst: u8, src: u8, imm8: u8) {
    let b_inv = if (src & 8) == 0 { 0x20 } else { 0x00 };
    let byte1 = 0xC0 | b_inv | 0x01; // ~R = 1, ~X = 1, ~B, mmmmm = 0x01 (0F)
    let vvvv_inv = (!dst) & 0x0F;
    let byte2 = (vvvv_inv << 3) | 0x05; // W = 0, L = 1 (256b), pp = 01 (0x66)
    let modrm = 0xD0 | (src & 7); // /2
    code.extend_from_slice(&[0xC4, byte1, byte2, 0x73, modrm, imm8]);
}

fn emit_vex_vpsllq_ymm(code: &mut Vec<u8>, dst: u8, src: u8, imm8: u8) {
    let b_inv = if (src & 8) == 0 { 0x20 } else { 0x00 };
    let byte1 = 0xC0 | b_inv | 0x01; // ~R = 1, ~X = 1, ~B, mmmmm = 0x01 (0F)
    let vvvv_inv = (!dst) & 0x0F;
    let byte2 = (vvvv_inv << 3) | 0x05; // W = 0, L = 1 (256b), pp = 01 (0x66)
    let modrm = 0xF0 | (src & 7); // /6
    code.extend_from_slice(&[0xC4, byte1, byte2, 0x73, modrm, imm8]);
}

const MATH_SCRATCH_YMM2: usize = 0;
const MATH_SCRATCH_YMM3: usize = 1;
pub(crate) const MATH_ZERO: usize = 2;
pub(crate) const MATH_ONE: usize = 3;
pub(crate) const MATH_EXP_MASK: usize = 4;
pub(crate) const MATH_MANT_MASK: usize = 5;
pub(crate) const MATH_HALF_EXP: usize = 6;
pub(crate) const MATH_SQRT_HALF: usize = 7;
pub(crate) const MATH_TWO52_BITS: usize = 8;
pub(crate) const MATH_TWO52_PLUS_1022: usize = 9;
pub(crate) const MATH_TWO52_PLUS_1023: usize = 10;
pub(crate) const MATH_LN2_HI: usize = 11;
pub(crate) const MATH_LN2_LO: usize = 12;
pub(crate) const MATH_LOG2_E: usize = 13;
pub(crate) const MATH_NEG_INF: usize = 14;
pub(crate) const MATH_QNAN: usize = 15;
pub(crate) const MATH_LG1: usize = 16;
pub(crate) const MATH_LG2: usize = 17;
pub(crate) const MATH_LG3: usize = 18;
pub(crate) const MATH_LG4: usize = 19;
pub(crate) const MATH_LG5: usize = 20;
pub(crate) const MATH_LG6: usize = 21;
pub(crate) const MATH_LG7: usize = 22;
pub(crate) const MATH_EXP_CLAMP_LO: usize = 23;
pub(crate) const MATH_EXP_CLAMP_HI: usize = 24;
pub(crate) const MATH_EXP_C3: usize = 25;
pub(crate) const MATH_EXP_C4: usize = 26;
pub(crate) const MATH_EXP_C5: usize = 27;
pub(crate) const MATH_EXP_C6: usize = 28;
pub(crate) const MATH_EXP_C7: usize = 29;
pub(crate) const MATH_EXP_C8: usize = 30;
pub(crate) const MATH_EXP_C9: usize = 31;
pub(crate) const MATH_EXP_C10: usize = 32;
pub(crate) const MATH_EXP_C11: usize = 33;
pub(crate) const MATH_EXP_C12: usize = 34;
pub(crate) const MATH_DBL_MIN: usize = 35;
pub(crate) const MATH_TWO54: usize = 36;
pub(crate) const MATH_FIFTY_FOUR: usize = 37;
const MATH_TOTAL_SLOTS: usize = COLUMNAR_MATH_TOTAL_SLOTS;

pub(crate) const MATH_CONST_TABLE: &[(usize, u64)] = &[
    (MATH_ZERO, 0x0000_0000_0000_0000),
    (MATH_ONE, 0x3FF0_0000_0000_0000),
    (MATH_EXP_MASK, 0x7FF0_0000_0000_0000),
    (MATH_MANT_MASK, 0x000F_FFFF_FFFF_FFFF),
    (MATH_HALF_EXP, 0x3FE0_0000_0000_0000),
    (MATH_SQRT_HALF, 0x3FE6_A09E_667F_3BCD),
    (MATH_TWO52_BITS, 0x4330_0000_0000_0000),
    (MATH_TWO52_PLUS_1022, 0x4330_0000_0000_03FE),
    (MATH_TWO52_PLUS_1023, 0x4330_0000_0000_03FF),
    (MATH_LN2_HI, 0x3FE6_2E42_FEE0_0000),
    (MATH_LN2_LO, 0x3DEA_39EF_3579_3C76),
    (MATH_LOG2_E, 0x3FF7_1547_652B_82FE),
    (MATH_NEG_INF, 0xFFF0_0000_0000_0000),
    (MATH_QNAN, 0x7FF8_0000_0000_0000),
    (MATH_LG1, 0x3FE5_5555_5555_5593),
    (MATH_LG2, 0x3FD9_9999_9997_FA04),
    (MATH_LG3, 0x3FD2_4924_9422_9359),
    (MATH_LG4, 0x3FCC_71C5_1D8E_78AF),
    (MATH_LG5, 0x3FC7_4664_96CB_03DE),
    (MATH_LG6, 0x3FC3_9A09_D078_C69F),
    (MATH_LG7, 0x3FC2_F112_DF3E_5244),
    (MATH_EXP_CLAMP_LO, 0xC087_4910_D52D_3052),
    (MATH_EXP_CLAMP_HI, 0x4086_2E42_FEFA_39EF),
    (MATH_EXP_C3, (1.0_f64 / 6.0_f64).to_bits()),
    (MATH_EXP_C4, (1.0_f64 / 24.0_f64).to_bits()),
    (MATH_EXP_C5, (1.0_f64 / 120.0_f64).to_bits()),
    (MATH_EXP_C6, (1.0_f64 / 720.0_f64).to_bits()),
    (MATH_EXP_C7, (1.0_f64 / 5_040.0_f64).to_bits()),
    (MATH_EXP_C8, (1.0_f64 / 40_320.0_f64).to_bits()),
    (MATH_EXP_C9, (1.0_f64 / 362_880.0_f64).to_bits()),
    (MATH_EXP_C10, (1.0_f64 / 3_628_800.0_f64).to_bits()),
    (MATH_EXP_C11, (1.0_f64 / 39_916_800.0_f64).to_bits()),
    (MATH_EXP_C12, (1.0_f64 / 479_001_600.0_f64).to_bits()),
    (MATH_DBL_MIN, 0x0010_0000_0000_0000),
    (MATH_TWO54, 0x4350_0000_0000_0000),
    (MATH_FIFTY_FOUR, 0x404B_0000_0000_0000),
];

fn math_slot_disp(node_count: usize, red_count: usize, slot_idx: usize) -> i32 {
    let base_nodes =
        (-128i32).saturating_sub(i32::try_from(node_count).unwrap_or(0).saturating_mul(32));
    let base_reds =
        base_nodes.saturating_sub(i32::try_from(red_count).unwrap_or(0).saturating_mul(64));
    base_reds.saturating_sub(
        i32::try_from(slot_idx.saturating_add(1))
            .unwrap_or(1)
            .saturating_mul(32),
    )
}

/// Emits a 4-way vectorized 256-bit AVX2 + FMA3 natural logarithm (`ln(x)`) evaluating `ymm0 -> ymm0`
/// using fdlibm's rational transformation `s = (m - 1) / (m + 1)` and degree-7 minimax series `Lg1..Lg7`
/// with full IEEE-754 special-case masking (`x == 0 -> -Inf`, `x < 0 -> NaN`, `+Inf -> +Inf`, `NaN -> NaN`).
fn emit_avx2_ln_ymm(code: &mut Vec<u8>, node_count: usize, red_count: usize, scratch_disp: i32) {
    let mslot = |s: usize| math_slot_disp(node_count, red_count, s);

    // Save `ymm2` and `ymm3` to scratch slots and save original input `x` (`ymm0`) to `[rbp + scratch_disp]`.
    emit_store_ymm_rbp(code, 2, mslot(MATH_SCRATCH_YMM2));
    emit_store_ymm_rbp(code, 3, mslot(MATH_SCRATCH_YMM3));
    emit_store_ymm_rbp(code, 0, scratch_disp);

    // 0. Normalize subnormal inputs (`0 < x < 2^-1022`) by scaling `x * 2^54` and subtracting `54.0` from `e0`:
    // vcmppd ymm3, ymm0, [MATH_DBL_MIN], 0x01 (_CMP_LT_OS)
    emit_vex_ymm_rm_rbp(code, 0xC2, 3, 0, mslot(MATH_DBL_MIN));
    code.push(0x01);
    // vmulpd ymm2, ymm0, [MATH_TWO54]
    emit_vex_ymm_rm_rbp(code, 0x59, 2, 0, mslot(MATH_TWO54));
    // vandpd ymm2, ymm3, ymm2
    emit_vex_ymm_rr(code, 0x54, 2, 3, 2);
    // vandnpd ymm0, ymm3, ymm0
    emit_vex_ymm_rr(code, 0x55, 0, 3, 0);
    // vorpd ymm0, ymm0, ymm2
    emit_vex_ymm_rr(code, 0x56, 0, 0, 2);

    // 1. Extract unbiased exponent `e0 = ((bits >> 52) & 0x7FF) - 1022` as f64 in `ymm1`:
    // vandpd ymm1, ymm0, [MATH_EXP_MASK]
    emit_vex_ymm_rm_rbp(code, 0x54, 1, 0, mslot(MATH_EXP_MASK));
    // vpsrlq ymm1, ymm1, 52
    emit_vex_vpsrlq_ymm(code, 1, 1, 52);
    // vorpd ymm1, ymm1, [MATH_TWO52_BITS]
    emit_vex_ymm_rm_rbp(code, 0x56, 1, 1, mslot(MATH_TWO52_BITS));
    // vsubpd ymm1, ymm1, [MATH_TWO52_PLUS_1022]
    emit_vex_ymm_rm_rbp(code, 0x5C, 1, 1, mslot(MATH_TWO52_PLUS_1022));
    // vandpd ymm3, ymm3, [MATH_FIFTY_FOUR]
    emit_vex_ymm_rm_rbp(code, 0x54, 3, 3, mslot(MATH_FIFTY_FOUR));
    // vsubpd ymm1, ymm1, ymm3 (`e0 -= 54.0` for subnormal lanes)
    emit_vex_ymm_rr(code, 0x5C, 1, 1, 3);

    // 2. Extract mantissa `m in [0.5, 1.0)` in `ymm2`:
    // vandpd ymm2, ymm0, [MATH_MANT_MASK]
    emit_vex_ymm_rm_rbp(code, 0x54, 2, 0, mslot(MATH_MANT_MASK));
    // vorpd ymm2, ymm2, [MATH_HALF_EXP]
    emit_vex_ymm_rm_rbp(code, 0x56, 2, 2, mslot(MATH_HALF_EXP));

    // 3. Center `m` into `[sqrt(0.5), sqrt(2))`: if `m < sqrt(0.5)`, `m *= 2` and `e -= 1.0`:
    // vcmppd ymm3, ymm2, [MATH_SQRT_HALF], 0x01 (_CMP_LT_OS)
    emit_vex_ymm_rm_rbp(code, 0xC2, 3, 2, mslot(MATH_SQRT_HALF));
    code.push(0x01);
    // vandpd ymm0, ymm2, ymm3
    emit_vex_ymm_rr(code, 0x54, 0, 2, 3);
    // vaddpd ymm2, ymm2, ymm0
    emit_vex_ymm_rr(code, 0x58, 2, 2, 0);
    // vandpd ymm3, ymm3, [MATH_ONE]
    emit_vex_ymm_rm_rbp(code, 0x54, 3, 3, mslot(MATH_ONE));
    // vsubpd ymm1, ymm1, ymm3 (`ymm1 = e`)
    emit_vex_ymm_rr(code, 0x5C, 1, 1, 3);

    // 4. Compute `s = (m - 1.0) / (m + 1.0)` in `ymm2` and `z = s * s` in `ymm3`:
    // vsubpd ymm0, ymm2, [MATH_ONE]
    emit_vex_ymm_rm_rbp(code, 0x5C, 0, 2, mslot(MATH_ONE));
    // vaddpd ymm2, ymm2, [MATH_ONE]
    emit_vex_ymm_rm_rbp(code, 0x58, 2, 2, mslot(MATH_ONE));
    // vdivpd ymm2, ymm0, ymm2 (`ymm2 = s`)
    emit_vex_ymm_rr(code, 0x5E, 2, 0, 2);
    // vmulpd ymm3, ymm2, ymm2 (`ymm3 = z = s * s`)
    emit_vex_ymm_rr(code, 0x59, 3, 2, 2);

    // 5. Horner evaluation of `R(z) = z * (Lg1 + z * (Lg2 + ... + z * Lg7))` in `ymm0`:
    emit_load_ymm_rbp(code, 0, mslot(MATH_LG7));
    for &lg_slot in &[MATH_LG6, MATH_LG5, MATH_LG4, MATH_LG3, MATH_LG2, MATH_LG1] {
        emit_vex_fma_ymm_rm_rbp(code, 0xA8, 0, 3, mslot(lg_slot));
    }
    // vmulpd ymm0, ymm0, ymm3 (`ymm0 = R(z)`)
    emit_vex_ymm_rr(code, 0x59, 0, 0, 3);
    // vaddpd ymm3, ymm2, ymm2 (`ymm3 = 2.0 * s`)
    emit_vex_ymm_rr(code, 0x58, 3, 2, 2);
    // vfmadd213pd ymm0, ymm2, ymm3 (`ymm0 = R(z) * s + 2.0 * s = ln(m)`)
    emit_vex_fma_ymm_rr(code, 0xA8, 0, 2, 3);

    // 6. Combine with `e * ln(2)` using Cody-Waite `LN2_HI + LN2_LO`:
    emit_load_ymm_rbp(code, 2, mslot(MATH_LN2_LO));
    // vfmadd213pd ymm2, ymm1, ymm0 (`ymm2 = e * LN2_LO + ln(m)`)
    emit_vex_fma_ymm_rr(code, 0xA8, 2, 1, 0);
    emit_load_ymm_rbp(code, 0, mslot(MATH_LN2_HI));
    // vfmadd213pd ymm0, ymm1, ymm2 (`ymm0 = e * LN2_HI + (e * LN2_LO + ln(m))`)
    emit_vex_fma_ymm_rr(code, 0xA8, 0, 1, 2);

    // 7. IEEE-754 special cases using saved input `x` in `[rbp + scratch_disp]`:
    emit_load_ymm_rbp(code, 1, scratch_disp);
    // 7a. `x == 0.0` (including `-0.0`) -> `-Inf`:
    emit_vex_ymm_rm_rbp(code, 0xC2, 2, 1, mslot(MATH_ZERO));
    code.push(0x00); // _CMP_EQ_OQ
    emit_vex_ymm_rr(code, 0x55, 0, 2, 0); // vandnpd ymm0, ymm2, ymm0
    emit_vex_ymm_rm_rbp(code, 0x54, 2, 2, mslot(MATH_NEG_INF));
    emit_vex_ymm_rr(code, 0x56, 0, 0, 2);
    // 7b. `x == +Inf` -> `+Inf`:
    emit_vex_ymm_rm_rbp(code, 0xC2, 2, 1, mslot(MATH_EXP_MASK));
    code.push(0x00); // _CMP_EQ_OQ
    emit_vex_ymm_rr(code, 0x55, 0, 2, 0);
    emit_vex_ymm_rm_rbp(code, 0x54, 2, 2, mslot(MATH_EXP_MASK));
    emit_vex_ymm_rr(code, 0x56, 0, 0, 2);
    // 7c. `x < 0.0 || x.is_nan()` -> `QNaN`:
    emit_vex_ymm_rm_rbp(code, 0xC2, 2, 1, mslot(MATH_ZERO));
    code.push(0x09); // _CMP_NGE_UQ (`!(x >= 0.0)`)
    emit_vex_ymm_rr(code, 0x55, 0, 2, 0);
    emit_vex_ymm_rm_rbp(code, 0x54, 2, 2, mslot(MATH_QNAN));
    emit_vex_ymm_rr(code, 0x56, 0, 0, 2);

    // Restore `ymm2` and `ymm3`.
    emit_load_ymm_rbp(code, 2, mslot(MATH_SCRATCH_YMM2));
    emit_load_ymm_rbp(code, 3, mslot(MATH_SCRATCH_YMM3));
}

/// Emits a 4-way vectorized 256-bit AVX2 + FMA3 exponential (`exp(x)`) evaluating `ymm0 -> ymm0`
/// using Cody-Waite range reduction `x = k * ln(2) + r` (`|r| <= ln(2)/2`) and degree-12 Taylor/minimax
/// evaluation with IEEE-754 overflow (`+Inf`), underflow (`0.0`), and `NaN` preservation.
fn emit_avx2_exp_ymm(code: &mut Vec<u8>, node_count: usize, red_count: usize, scratch_disp: i32) {
    let mslot = |s: usize| math_slot_disp(node_count, red_count, s);

    // Save `ymm2` and `ymm3` to scratch slots and save original input `x` (`ymm0`) to `[rbp + scratch_disp]`.
    emit_store_ymm_rbp(code, 2, mslot(MATH_SCRATCH_YMM2));
    emit_store_ymm_rbp(code, 3, mslot(MATH_SCRATCH_YMM3));
    emit_store_ymm_rbp(code, 0, scratch_disp);

    // 1. Clamp `x` into `[-745.1332191019412, 709.78271289338397]` so `k` stays in `[-1075, 1024]`:
    emit_vex_ymm_rm_rbp(code, 0x5F, 0, 0, mslot(MATH_EXP_CLAMP_LO)); // vmaxpd
    emit_vex_ymm_rm_rbp(code, 0x5D, 0, 0, mslot(MATH_EXP_CLAMP_HI)); // vminpd

    // 2. Range reduction `k = round_nearest_even(x * LOG2_E)` in `ymm1` and `r = (x - k*LN2_HI) - k*LN2_LO` in `ymm0`:
    emit_vex_ymm_rm_rbp(code, 0x59, 1, 0, mslot(MATH_LOG2_E));
    emit_vex_roundpd_rr(code, 1, 1, 0x08);
    emit_vex_ymm_rm_rbp(code, 0x59, 2, 1, mslot(MATH_LN2_HI));
    emit_vex_ymm_rr(code, 0x5C, 0, 0, 2);
    emit_vex_ymm_rm_rbp(code, 0x59, 2, 1, mslot(MATH_LN2_LO));
    emit_vex_ymm_rr(code, 0x5C, 0, 0, 2);

    // 3. Split `k = k1 + k2` (`k1 = floor(k * 0.5)` in `ymm3`, `k2 = k - k1` in `ymm1`) so both
    //    `2^k1` and `2^k2` stay normal in `[-538, 512]`, avoiding `2^1024` overflow and supporting gradual underflow:
    emit_vex_ymm_rm_rbp(code, 0x59, 3, 1, mslot(MATH_HALF_EXP));
    emit_vex_roundpd_rr(code, 3, 3, 0x09); // floor(k * 0.5)
    emit_vex_ymm_rr(code, 0x5C, 1, 1, 3); // k2 = k - k1
    emit_vex_ymm_rm_rbp(code, 0x58, 3, 3, mslot(MATH_TWO52_PLUS_1023));
    emit_vex_vpsllq_ymm(code, 3, 3, 52); // ymm3 = 2^k1
    emit_vex_ymm_rm_rbp(code, 0x58, 1, 1, mslot(MATH_TWO52_PLUS_1023));
    emit_vex_vpsllq_ymm(code, 1, 1, 52); // ymm1 = 2^k2

    // 4. Horner evaluation of `exp(r)` (`|r| <= ln(2)/2`) in `ymm2` using `r` in `ymm0`:
    emit_load_ymm_rbp(code, 2, mslot(MATH_EXP_C12));
    for &c_slot in &[
        MATH_EXP_C11,
        MATH_EXP_C10,
        MATH_EXP_C9,
        MATH_EXP_C8,
        MATH_EXP_C7,
        MATH_EXP_C6,
        MATH_EXP_C5,
        MATH_EXP_C4,
        MATH_EXP_C3,
        MATH_HALF_EXP,
        MATH_ONE,
        MATH_ONE,
    ] {
        emit_vex_fma_ymm_rm_rbp(code, 0xA8, 2, 0, mslot(c_slot));
    }
    // vmulpd ymm0, ymm2, ymm3 (`ymm0 = exp(r) * 2^k1`)
    emit_vex_ymm_rr(code, 0x59, 0, 2, 3);
    // vmulpd ymm0, ymm0, ymm1 (`ymm0 = (exp(r) * 2^k1) * 2^k2`)
    emit_vex_ymm_rr(code, 0x59, 0, 0, 1);

    // 5. IEEE-754 special cases using saved input `x` in `[rbp + scratch_disp]`:
    emit_load_ymm_rbp(code, 1, scratch_disp);
    // 5a. `x < -745.1332191019412` (including `-Inf`) -> `+0.0`:
    emit_vex_ymm_rm_rbp(code, 0xC2, 2, 1, mslot(MATH_EXP_CLAMP_LO));
    code.push(0x01); // _CMP_LT_OS
    emit_vex_ymm_rr(code, 0x55, 0, 2, 0); // vandnpd ymm0, ymm2, ymm0
                                          // 5b. `x > 709.782712893384` (including `+Inf`) -> `+Inf`:
    emit_load_ymm_rbp(code, 2, mslot(MATH_EXP_CLAMP_HI));
    emit_vex_ymm_rr(code, 0xC2, 2, 2, 1);
    code.push(0x01); // _CMP_LT_OS (`EXP_CLAMP_HI < x`)
    emit_vex_ymm_rr(code, 0x55, 0, 2, 0);
    emit_vex_ymm_rm_rbp(code, 0x54, 2, 2, mslot(MATH_EXP_MASK));
    emit_vex_ymm_rr(code, 0x56, 0, 0, 2);
    // 5c. `x.is_nan()` -> `QNaN`:
    emit_vex_ymm_rr(code, 0xC2, 2, 1, 1);
    code.push(0x03); // _CMP_UNORD_Q
    emit_vex_ymm_rr(code, 0x55, 0, 2, 0);
    emit_vex_ymm_rm_rbp(code, 0x54, 2, 2, mslot(MATH_QNAN));
    emit_vex_ymm_rr(code, 0x56, 0, 0, 2);

    // Restore `ymm2` and `ymm3`.
    emit_load_ymm_rbp(code, 2, mslot(MATH_SCRATCH_YMM2));
    emit_load_ymm_rbp(code, 3, mslot(MATH_SCRATCH_YMM3));
}

fn emit_load_ymm0_rbp(code: &mut Vec<u8>, disp: i32) {
    emit_load_ymm_rbp(code, 0, disp);
}

fn emit_store_ymm0_rbp(code: &mut Vec<u8>, disp: i32) {
    emit_store_ymm_rbp(code, 0, disp);
}

fn emit_load_xmm0_rbp(code: &mut Vec<u8>, disp: i32) {
    // movsd xmm0, [rbp + disp32]
    code.extend_from_slice(&[0xF2, 0x0F, 0x10, 0x85]);
    code.extend_from_slice(&disp.to_le_bytes());
}

fn emit_store_xmm0_rbp(code: &mut Vec<u8>, disp: i32) {
    // movsd [rbp + disp32], xmm0
    code.extend_from_slice(&[0xF2, 0x0F, 0x11, 0x85]);
    code.extend_from_slice(&disp.to_le_bytes());
}

fn emit_x87_ln_slot(code: &mut Vec<u8>, src_disp: i32, dst_disp: i32) {
    // fldln2
    code.extend_from_slice(&[0xD9, 0xED]);
    // fld qword ptr [rbp + src_disp]
    code.extend_from_slice(&[0xDD, 0x85]);
    code.extend_from_slice(&src_disp.to_le_bytes());
    // fyl2x (computes ln(2) * log2(x) = ln(x) and pops ST)
    code.extend_from_slice(&[0xD9, 0xF1]);
    // fstp qword ptr [rbp + dst_disp]
    code.extend_from_slice(&[0xDD, 0x9D]);
    code.extend_from_slice(&dst_disp.to_le_bytes());
}

fn emit_x87_exp_slot(code: &mut Vec<u8>, src_disp: i32, dst_disp: i32) {
    // fld qword ptr [rbp + src_disp]
    code.extend_from_slice(&[0xDD, 0x85]);
    code.extend_from_slice(&src_disp.to_le_bytes());
    // fldl2e; fmulp; fld st(0); frndint; fsub st(1), st(0); fxch st(1);
    // f2xm1; fld1; faddp; fscale; fstp st(1)
    code.extend_from_slice(&[
        0xD9, 0xEA, 0xDE, 0xC9, 0xD9, 0xC0, 0xD9, 0xFC, 0xDC, 0xE9, 0xD9, 0xC9, 0xD9, 0xF0, 0xD9,
        0xE8, 0xDE, 0xC1, 0xD9, 0xFD, 0xDD, 0xD9,
    ]);
    // fstp qword ptr [rbp + dst_disp]
    code.extend_from_slice(&[0xDD, 0x9D]);
    code.extend_from_slice(&dst_disp.to_le_bytes());
}

thread_local! {
    static EMIT_SHARED_LIB_TRAP: Cell<bool> = const { Cell::new(false) };
    static EMIT_WIN64_TARGET: Cell<bool> = const { Cell::new(false) };
    static WIN64_EXIT_JUMPS: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
    static WIN64_IAT_PATCHES: RefCell<Vec<(usize, crate::aot_windows::WinImportKind)>> =
        const { RefCell::new(Vec::new()) };
    static WIN64_DATA_PATCHES: RefCell<Vec<(usize, crate::aot_windows::WinDataKind)>> =
        const { RefCell::new(Vec::new()) };
    static WIN64_HELPER_CALLS: RefCell<Vec<(usize, crate::aot_windows_rt::WinHelperStubKind)>> =
        const { RefCell::new(Vec::new()) };
}

struct SharedLibTrapGuard {
    prev: bool,
}

impl SharedLibTrapGuard {
    fn enter(enabled: bool) -> Self {
        let prev = EMIT_SHARED_LIB_TRAP.with(|flag| {
            let old = flag.get();
            flag.set(enabled);
            old
        });
        Self { prev }
    }
}

impl Drop for SharedLibTrapGuard {
    fn drop(&mut self) {
        let prev = self.prev;
        let _ = EMIT_SHARED_LIB_TRAP.try_with(|flag| flag.set(prev));
    }
}

struct WinEmitGuard {
    prev: bool,
}

impl WinEmitGuard {
    fn enter(enabled: bool) -> Self {
        let prev = EMIT_WIN64_TARGET.with(|flag| {
            let old = flag.get();
            flag.set(enabled);
            old
        });
        if enabled {
            WIN64_EXIT_JUMPS.with(|v| v.borrow_mut().clear());
            WIN64_IAT_PATCHES.with(|v| v.borrow_mut().clear());
            WIN64_DATA_PATCHES.with(|v| v.borrow_mut().clear());
            WIN64_HELPER_CALLS.with(|v| v.borrow_mut().clear());
        }
        Self { prev }
    }
}

impl Drop for WinEmitGuard {
    fn drop(&mut self) {
        let prev = self.prev;
        let _ = EMIT_WIN64_TARGET.try_with(|flag| flag.set(prev));
        if !prev {
            let _ = WIN64_EXIT_JUMPS.try_with(|v| v.borrow_mut().clear());
            let _ = WIN64_IAT_PATCHES.try_with(|v| v.borrow_mut().clear());
            let _ = WIN64_DATA_PATCHES.try_with(|v| v.borrow_mut().clear());
            let _ = WIN64_HELPER_CALLS.try_with(|v| v.borrow_mut().clear());
        }
    }
}

#[inline]
fn is_win64_target() -> bool {
    EMIT_WIN64_TARGET.with(Cell::get)
}

#[inline]
fn win64_call_helper(code: &mut Vec<u8>, kind: crate::aot_windows_rt::WinHelperStubKind) {
    code.extend_from_slice(&[0xE8, 0, 0, 0, 0]);
    let pos = code.len() - 4;
    WIN64_HELPER_CALLS.with(|v| v.borrow_mut().push((pos, kind)));
}

#[inline]
fn win64_call_iat(code: &mut Vec<u8>, kind: crate::aot_windows::WinImportKind) {
    WIN64_IAT_PATCHES.with(|v| {
        crate::aot_windows::emit_win64_iat_call(code, &mut v.borrow_mut(), kind);
    });
}

#[inline]
fn win64_record_iat(pos: usize, kind: crate::aot_windows::WinImportKind) {
    WIN64_IAT_PATCHES.with(|v| v.borrow_mut().push((pos, kind)));
}

/// Saves the Windows x64 TEB `NT_TIB.StackBase` (`gs:[0x08]`) and `NT_TIB.StackLimit` (`gs:[0x10]`)
/// into `[r15 + SC_WIN_TEB_STACK_BASE_OFF / LIMIT_OFF]`. Clobbers `rax`.
fn emit_win64_save_teb_stack_bounds(code: &mut Vec<u8>) {
    code.extend_from_slice(&[0x65, 0x48, 0x8B, 0x04, 0x25, 0x08, 0x00, 0x00, 0x00]); // mov rax, gs:[0x08]
    emit_store_r15_reg(code, REG_RAX, SC_WIN_TEB_STACK_BASE_OFF);
    code.extend_from_slice(&[0x65, 0x48, 0x8B, 0x04, 0x25, 0x10, 0x00, 0x00, 0x00]); // mov rax, gs:[0x10]
    emit_store_r15_reg(code, REG_RAX, SC_WIN_TEB_STACK_LIMIT_OFF);
}

/// Restores Windows x64 TEB `StackBase` (`gs:[0x08]`) and `StackLimit` (`gs:[0x10]`)
/// from `[r15 + SC_WIN_TEB_STACK_BASE_OFF / LIMIT_OFF]`. Clobbers `rax`.
fn emit_win64_restore_teb_stack_bounds(code: &mut Vec<u8>) {
    emit_load_reg_r15(code, REG_RAX, SC_WIN_TEB_STACK_BASE_OFF);
    code.extend_from_slice(&[0x65, 0x48, 0x89, 0x04, 0x25, 0x08, 0x00, 0x00, 0x00]); // mov gs:[0x08], rax
    emit_load_reg_r15(code, REG_RAX, SC_WIN_TEB_STACK_LIMIT_OFF);
    code.extend_from_slice(&[0x65, 0x48, 0x89, 0x04, 0x25, 0x10, 0x00, 0x00, 0x00]);
    // mov gs:[0x10], rax
}

/// Updates Windows x64 TEB `StackBase` (`gs:[0x08]`) = `r12 + stack_total_bytes` and
/// `StackLimit` (`gs:[0x10]`) = `r12 + 4096` (above the `PAGE_NOACCESS` guard page).
/// Preserves `r12` and `SC_ARG_GPRS`; clobbers `rax`.
fn emit_win64_set_teb_stack_bounds_from_r12(code: &mut Vec<u8>, stack_total_bytes: u64) {
    code.extend_from_slice(&[0x49, 0x8D, 0x84, 0x24, 0x00, 0x10, 0x00, 0x00]); // lea rax, [r12 + 4096]
    code.extend_from_slice(&[0x65, 0x48, 0x89, 0x04, 0x25, 0x10, 0x00, 0x00, 0x00]); // mov gs:[0x10], rax
    emit_movabs_reg(code, REG_RAX, stack_total_bytes);
    code.extend_from_slice(&[0x4C, 0x01, 0xE0]); // add rax, r12
    code.extend_from_slice(&[0x65, 0x48, 0x89, 0x04, 0x25, 0x08, 0x00, 0x00, 0x00]);
    // mov gs:[0x08], rax
}

/// Updates Windows x64 TEB `StackBase`/`StackLimit` from worker task slot `r12`
/// (`[r12 + TASK_OFF_STACK_BASE]` and `[r12 + TASK_OFF_STACK_LEN]`). Preserves `rdi`/`r12`; clobbers `rax`.
fn emit_win64_set_teb_stack_bounds_from_task_r12(code: &mut Vec<u8>) {
    code.extend_from_slice(&[0x49, 0x8B, 0x44, 0x24, TASK_OFF_STACK_BASE]); // mov rax, [r12 + 24]
    code.extend_from_slice(&[0x48, 0x05, 0x00, 0x10, 0x00, 0x00]); // add rax, 4096
    code.extend_from_slice(&[0x65, 0x48, 0x89, 0x04, 0x25, 0x10, 0x00, 0x00, 0x00]); // mov gs:[0x10], rax
    code.extend_from_slice(&[0x49, 0x8B, 0x44, 0x24, TASK_OFF_STACK_BASE]); // mov rax, [r12 + 24]
    code.extend_from_slice(&[0x49, 0x03, 0x44, 0x24, TASK_OFF_STACK_LEN]); // add rax, [r12 + 32]
    code.extend_from_slice(&[0x65, 0x48, 0x89, 0x04, 0x25, 0x08, 0x00, 0x00, 0x00]);
    // mov gs:[0x08], rax
}

fn win64_patch_marks() -> (usize, usize, usize, usize) {
    (
        WIN64_EXIT_JUMPS.with(|v| v.borrow().len()),
        WIN64_IAT_PATCHES.with(|v| v.borrow().len()),
        WIN64_DATA_PATCHES.with(|v| v.borrow().len()),
        WIN64_HELPER_CALLS.with(|v| v.borrow().len()),
    )
}

fn win64_shift_patches(marks: (usize, usize, usize, usize), delta: usize) {
    if delta == 0 {
        return;
    }
    WIN64_EXIT_JUMPS.with(|v| {
        if let Some(s) = v.borrow_mut().get_mut(marks.0..) {
            for p in s {
                *p = p.saturating_add(delta);
            }
        }
    });
    WIN64_IAT_PATCHES.with(|v| {
        if let Some(s) = v.borrow_mut().get_mut(marks.1..) {
            for (p, _) in s {
                *p = p.saturating_add(delta);
            }
        }
    });
    WIN64_DATA_PATCHES.with(|v| {
        if let Some(s) = v.borrow_mut().get_mut(marks.2..) {
            for (p, _) in s {
                *p = p.saturating_add(delta);
            }
        }
    });
    WIN64_HELPER_CALLS.with(|v| {
        if let Some(s) = v.borrow_mut().get_mut(marks.3..) {
            for (p, _) in s {
                *p = p.saturating_add(delta);
            }
        }
    });
}

type Win64FinalizedPatches = (
    Vec<(usize, crate::aot_windows::WinImportKind)>,
    Vec<(usize, crate::aot_windows::WinDataKind)>,
);

/// Emits all transitively referenced out-of-line Windows x64 runtime helper stubs at the tail of
/// `.text`, patches all `WIN64_HELPER_CALLS` and `WIN64_EXIT_JUMPS`, and drains the collected
/// `(win_iat_patches, win_data_patches)` lists for `build_pe64_image`.
fn win64_finalize_helpers(
    code: &mut Vec<u8>,
    shared_lib: bool,
) -> Result<Win64FinalizedPatches, AotError> {
    use crate::aot_windows_rt::{
        emit_win_helper_stub, WinHelperStubKind, WinStubPatchSink, ALL_WIN_HELPER_STUBS,
        WIN_HELPER_STUB_COUNT,
    };

    let mut exit_jumps = WIN64_EXIT_JUMPS.with(|v| std::mem::take(&mut *v.borrow_mut()));
    let mut iat = WIN64_IAT_PATCHES.with(|v| std::mem::take(&mut *v.borrow_mut()));
    let mut data = WIN64_DATA_PATCHES.with(|v| std::mem::take(&mut *v.borrow_mut()));
    let mut helper_calls = WIN64_HELPER_CALLS.with(|v| std::mem::take(&mut *v.borrow_mut()));

    let mut emitted = [false; WIN_HELPER_STUB_COUNT];
    let mut offsets: [Option<usize>; WIN_HELPER_STUB_COUNT] = [None; WIN_HELPER_STUB_COUNT];

    loop {
        let mut needed = [false; WIN_HELPER_STUB_COUNT];
        if !exit_jumps.is_empty() {
            if let Some(slot) = needed.get_mut(WinHelperStubKind::ExitProcess as usize) {
                *slot = true;
            }
        }
        for &(_, k) in &helper_calls {
            if let Some(slot) = needed.get_mut(k as usize) {
                *slot = true;
            }
        }
        let mut any_new = false;
        for kind in ALL_WIN_HELPER_STUBS {
            let idx = kind as usize;
            if needed.get(idx).copied().unwrap_or(false)
                && !emitted.get(idx).copied().unwrap_or(true)
            {
                any_new = true;
                if let Some(e) = emitted.get_mut(idx) {
                    *e = true;
                }
                while (code.len() & 15) != 0 {
                    code.push(0x90);
                }
                let off = code.len();
                if let Some(o) = offsets.get_mut(idx) {
                    *o = Some(off);
                }
                let mut sink = WinStubPatchSink {
                    iat: &mut iat,
                    data: &mut data,
                    helper_calls: &mut helper_calls,
                    exit_jumps: &mut exit_jumps,
                };
                emit_win_helper_stub(code, kind, shared_lib, &mut sink)?;
            }
        }
        if !any_new {
            break;
        }
    }

    if let Some(exit_off) = offsets
        .get(WinHelperStubKind::ExitProcess as usize)
        .copied()
        .flatten()
    {
        for p in exit_jumps {
            patch_rel32(code, p, exit_off)?;
        }
    }
    for (p, kind) in helper_calls {
        let target_off = offsets
            .get(kind as usize)
            .copied()
            .flatten()
            .ok_or(AotError::UnsupportedGraph("unresolved Win64 helper stub"))?;
        patch_rel32(code, p, target_off)?;
    }

    Ok((iat, data))
}

fn emit_sys_exit(code: &mut Vec<u8>, status: u32) {
    // mov edi, status (5 bytes)
    code.push(0xBF);
    code.extend_from_slice(&status.to_le_bytes());
    let shared_trap = EMIT_SHARED_LIB_TRAP.with(Cell::get);
    if shared_trap {
        // jmp qword ptr [r15 + SC_LANDING_IP_OFF] (7 bytes) -> 12 bytes total (zero jump displacement shift!)
        code.extend_from_slice(&[0x41, 0xFF, 0xA7]);
        code.extend_from_slice(&SC_LANDING_IP_OFF.to_le_bytes());
    } else if is_win64_target() {
        // jmp rel32 win_exit_process_stub (5 bytes) + 2-byte NOP (0x66 0x90) -> 12 bytes total!
        code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]);
        let patch_pos = code.len() - 4;
        WIN64_EXIT_JUMPS.with(|v| v.borrow_mut().push(patch_pos));
        code.extend_from_slice(&[0x66, 0x90]);
    } else {
        // mov eax, 231 (SYS_exit_group) (5 bytes)
        code.extend_from_slice(&[0xB8, 0xE7, 0x00, 0x00, 0x00]);
        // syscall (2 bytes) -> 12 bytes total
        code.extend_from_slice(&[0x0F, 0x05]);
    }
}

fn patch_rel32(code: &mut [u8], patch_pos: usize, target_pos: usize) -> Result<(), AotError> {
    let next_ip = i64::try_from(patch_pos + 4).unwrap_or(0);
    let target = i64::try_from(target_pos).unwrap_or(0);
    let rel = i32::try_from(target - next_ip)
        .map_err(|_e| AotError::UnsupportedGraph("jump displacement exceeds rel32"))?;
    let bytes = rel.to_le_bytes();
    let dst = code
        .get_mut(patch_pos..patch_pos + 4)
        .ok_or(AotError::UnsupportedGraph("invalid rel32 patch offset"))?;
    dst.copy_from_slice(&bytes);
    Ok(())
}

fn patch_table_rel32(
    code: &mut [u8],
    slot_pos: usize,
    table_base: usize,
    target_pos: usize,
) -> Result<(), AotError> {
    let base = i64::try_from(table_base).unwrap_or(0);
    let target = i64::try_from(target_pos).unwrap_or(0);
    let rel = i32::try_from(target - base)
        .map_err(|_e| AotError::UnsupportedGraph("jump table displacement exceeds rel32"))?;
    let bytes = rel.to_le_bytes();
    let dst = code
        .get_mut(slot_pos..slot_pos + 4)
        .ok_or(AotError::UnsupportedGraph(
            "invalid table rel32 patch offset",
        ))?;
    dst.copy_from_slice(&bytes);
    Ok(())
}

fn write_elf64_headers(buf: &mut Vec<u8>, total_file_size: u64) {
    write_elf64_headers_ex(buf, ELF_CODE_OFFSET, total_file_size, None);
}

fn write_elf64_headers_ex(
    buf: &mut Vec<u8>,
    code_offset: usize,
    text_filesz: u64,
    rodata_segment: Option<(u64, u64)>,
) {
    let entry_vaddr = ELF_BASE_VADDR + (code_offset as u64);
    let phnum: u16 = if rodata_segment.is_some() { 2 } else { 1 };

    // 1. Elf64_Ehdr (64 bytes)
    buf.extend_from_slice(&[
        0x7F, b'E', b'L', b'F', // Magic
        2,    // EI_CLASS = ELFCLASS64
        1,    // EI_DATA = ELFDATA2LSB
        1,    // EI_VERSION = EV_CURRENT
        0,    // EI_OSABI = ELFOSABI_NONE
        0, 0, 0, 0, 0, 0, 0, 0, // EI_PAD
    ]);
    buf.extend_from_slice(&2u16.to_le_bytes()); // e_type = ET_EXEC (2)
    buf.extend_from_slice(&0x3Eu16.to_le_bytes()); // e_machine = EM_X86_64 (62)
    buf.extend_from_slice(&1u32.to_le_bytes()); // e_version = EV_CURRENT (1)
    buf.extend_from_slice(&entry_vaddr.to_le_bytes()); // e_entry
    buf.extend_from_slice(&(ELF_EHDR_SIZE as u64).to_le_bytes()); // e_phoff = 64
    buf.extend_from_slice(&0u64.to_le_bytes()); // e_shoff = 0
    buf.extend_from_slice(&0u32.to_le_bytes()); // e_flags = 0
    buf.extend_from_slice(&(ELF_EHDR_SIZE as u16).to_le_bytes()); // e_ehsize = 64
    buf.extend_from_slice(&(ELF_PHDR_SIZE as u16).to_le_bytes()); // e_phentsize = 56
    buf.extend_from_slice(&phnum.to_le_bytes()); // e_phnum = 1 or 2
    buf.extend_from_slice(&0u16.to_le_bytes()); // e_shentsize = 0
    buf.extend_from_slice(&0u16.to_le_bytes()); // e_shnum = 0
    buf.extend_from_slice(&0u16.to_le_bytes()); // e_shstrndx = 0

    // 2. Elf64_Phdr #0 (56 bytes) — Executable `.text` + displacement tables (PF_R | PF_X = 5)
    buf.extend_from_slice(&1u32.to_le_bytes()); // p_type = PT_LOAD (1)
    buf.extend_from_slice(&5u32.to_le_bytes()); // p_flags = PF_R | PF_X (5)
    buf.extend_from_slice(&0u64.to_le_bytes()); // p_offset = 0
    buf.extend_from_slice(&ELF_BASE_VADDR.to_le_bytes()); // p_vaddr
    buf.extend_from_slice(&ELF_BASE_VADDR.to_le_bytes()); // p_paddr
    buf.extend_from_slice(&text_filesz.to_le_bytes()); // p_filesz
    buf.extend_from_slice(&text_filesz.to_le_bytes()); // p_memsz
    buf.extend_from_slice(&0x1000u64.to_le_bytes()); // p_align = 4096

    // 3. Optional Elf64_Phdr #1 (56 bytes) — Read-only, non-executable `const_data` (PF_R = 4, W^X)
    if let Some((rodata_offset, rodata_len)) = rodata_segment {
        let rodata_vaddr = ELF_BASE_VADDR.saturating_add(rodata_offset);
        buf.extend_from_slice(&1u32.to_le_bytes()); // p_type = PT_LOAD (1)
        buf.extend_from_slice(&4u32.to_le_bytes()); // p_flags = PF_R (4, non-executable)
        buf.extend_from_slice(&rodata_offset.to_le_bytes()); // p_offset (page-aligned)
        buf.extend_from_slice(&rodata_vaddr.to_le_bytes()); // p_vaddr
        buf.extend_from_slice(&rodata_vaddr.to_le_bytes()); // p_paddr
        buf.extend_from_slice(&rodata_len.to_le_bytes()); // p_filesz
        buf.extend_from_slice(&rodata_len.to_le_bytes()); // p_memsz
        buf.extend_from_slice(&0x1000u64.to_le_bytes()); // p_align = 4096
    }
}

const ELF_INTERP_PATH: &[u8] = b"/lib64/ld-linux-x86-64.so.2\0";
const SYSV_INT_ARG_GPRS: [u8; 6] = [REG_RDI, REG_RSI, REG_RDX, REG_RCX, REG_R8, REG_R9];

struct DynamicElfPrep {
    phnum: u16,
    interp_off: usize,
    hash_off: usize,
    hash_sz: usize,
    dynsym_off: usize,
    dynsym_count: usize,
    dynstr_off: usize,
    dynstr_sz: usize,
    rela_off: usize,
    rela_count: usize,
    code_offset: usize,
    lib_str_offs: Vec<u64>,
    prefix_bytes: Vec<u8>,
}

/// Computes the standard SysV ELF symbol hash (`DT_HASH`) for `name`.
#[must_use]
pub(crate) fn elf_sysv_hash(name: &[u8]) -> u32 {
    let mut h: u32 = 0;
    for &b in name {
        h = (h << 4).wrapping_add(u32::from(b));
        let g = h & 0xF000_0000;
        if g != 0 {
            h ^= g >> 24;
        }
        h &= !g;
    }
    h
}

/// Builds a populated SysV `DT_HASH` table (`nbucket`, `nchain`, `buckets[..]`, `chains[..]`)
/// indexing exported `.dynsym` entries `first_export_sym_idx..first_export_sym_idx + exports.len()`.
pub(crate) fn build_sysv_dt_hash(
    exports: &ExportMetadata,
    import_count: usize,
) -> Result<Vec<u8>, AotError> {
    let export_count = exports.exports.len();
    let total_syms = 1usize
        .saturating_add(import_count)
        .saturating_add(export_count);
    let nchain = u32::try_from(total_syms)
        .map_err(|_e| AotError::UnsupportedGraph(".dynsym count exceeds u32"))?;
    let nbucket_usize = (export_count.saturating_mul(2).saturating_add(1)).clamp(1, 4099);
    let nbucket = u32::try_from(nbucket_usize).unwrap_or(1);

    let mut buckets = vec![0u32; nbucket_usize];
    let mut chains = vec![0u32; total_syms];

    for (e_idx, exp) in exports.exports.iter().enumerate() {
        let sym_idx = 1usize.saturating_add(import_count).saturating_add(e_idx);
        let sym_u32 = u32::try_from(sym_idx)
            .map_err(|_e| AotError::UnsupportedGraph(".dynsym export index exceeds u32"))?;
        let bucket_idx = (elf_sysv_hash(exp.sym.as_bytes()) as usize) % nbucket_usize;
        let prev = buckets.get(bucket_idx).copied().unwrap_or(0);
        if let Some(c) = chains.get_mut(sym_idx) {
            *c = prev;
        }
        if let Some(b) = buckets.get_mut(bucket_idx) {
            *b = sym_u32;
        }
    }

    let mut out = Vec::with_capacity((2 + nbucket_usize + total_syms).saturating_mul(4));
    out.extend_from_slice(&nbucket.to_le_bytes());
    out.extend_from_slice(&nchain.to_le_bytes());
    for b in buckets {
        out.extend_from_slice(&b.to_le_bytes());
    }
    for c in chains {
        out.extend_from_slice(&c.to_le_bytes());
    }
    Ok(out)
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Elf64ShdrSpec {
    pub(crate) sh_name: u32,
    pub(crate) sh_type: u32,
    pub(crate) sh_flags: u64,
    pub(crate) sh_addr: u64,
    pub(crate) sh_offset: u64,
    pub(crate) sh_size: u64,
    pub(crate) sh_link: u32,
    pub(crate) sh_info: u32,
    pub(crate) sh_addralign: u64,
    pub(crate) sh_entsize: u64,
}

pub(crate) fn push_elf64_shdr(buf: &mut Vec<u8>, spec: Elf64ShdrSpec) {
    buf.extend_from_slice(&spec.sh_name.to_le_bytes());
    buf.extend_from_slice(&spec.sh_type.to_le_bytes());
    buf.extend_from_slice(&spec.sh_flags.to_le_bytes());
    buf.extend_from_slice(&spec.sh_addr.to_le_bytes());
    buf.extend_from_slice(&spec.sh_offset.to_le_bytes());
    buf.extend_from_slice(&spec.sh_size.to_le_bytes());
    buf.extend_from_slice(&spec.sh_link.to_le_bytes());
    buf.extend_from_slice(&spec.sh_info.to_le_bytes());
    buf.extend_from_slice(&spec.sh_addralign.to_le_bytes());
    buf.extend_from_slice(&spec.sh_entsize.to_le_bytes());
}

/// Appends `.shstrtab` + 7-entry ELF64 Section Header Table (`SHT_NULL`, `.text`, `.dynstr`,
/// `.dynsym`, `.hash`, `.dynamic`, `.shstrtab`) so `ld` (`-L/-l`), `readelf`, and `llvm-objdump`
/// inspect and link `ET_DYN` shared libraries cleanly on both `x86_64` and `AArch64`.
#[expect(
    clippy::too_many_arguments,
    reason = "explicit ELF64 section offsets and addresses for all 6 emitted sections"
)]
pub(crate) fn append_shared_lib_section_headers(
    elf: &mut Vec<u8>,
    text_off: u64,
    text_vaddr: u64,
    text_sz: u64,
    dynstr_off: u64,
    dynstr_vaddr: u64,
    dynstr_sz: u64,
    dynsym_off: u64,
    dynsym_vaddr: u64,
    dynsym_sz: u64,
    hash_off: u64,
    hash_vaddr: u64,
    hash_sz: u64,
    dyn_off: u64,
    dyn_vaddr: u64,
    dyn_sz: u64,
) -> (u64, u16, u16) {
    let shstrtab_off = elf.len() as u64;
    let mut shstrtab = Vec::with_capacity(64);
    shstrtab.push(0);
    let name_text = u32::try_from(shstrtab.len()).unwrap_or(0);
    shstrtab.extend_from_slice(b".text\0");
    let name_dynstr = u32::try_from(shstrtab.len()).unwrap_or(0);
    shstrtab.extend_from_slice(b".dynstr\0");
    let name_dynsym = u32::try_from(shstrtab.len()).unwrap_or(0);
    shstrtab.extend_from_slice(b".dynsym\0");
    let name_hash = u32::try_from(shstrtab.len()).unwrap_or(0);
    shstrtab.extend_from_slice(b".hash\0");
    let name_dynamic = u32::try_from(shstrtab.len()).unwrap_or(0);
    shstrtab.extend_from_slice(b".dynamic\0");
    let name_shstrtab = u32::try_from(shstrtab.len()).unwrap_or(0);
    shstrtab.extend_from_slice(b".shstrtab\0");
    let shstrtab_sz = shstrtab.len() as u64;
    elf.extend_from_slice(&shstrtab);

    while (elf.len() & 7) != 0 {
        elf.push(0);
    }
    let shoff = elf.len() as u64;

    // 0: SHT_NULL
    push_elf64_shdr(
        elf,
        Elf64ShdrSpec {
            sh_name: 0,
            sh_type: 0,
            sh_flags: 0,
            sh_addr: 0,
            sh_offset: 0,
            sh_size: 0,
            sh_link: 0,
            sh_info: 0,
            sh_addralign: 0,
            sh_entsize: 0,
        },
    );
    // 1: .text (st_shndx = 1 for all exported functions)
    push_elf64_shdr(
        elf,
        Elf64ShdrSpec {
            sh_name: name_text,
            sh_type: 1,  // SHT_PROGBITS
            sh_flags: 6, // SHF_ALLOC | SHF_EXECINSTR
            sh_addr: text_vaddr,
            sh_offset: text_off,
            sh_size: text_sz,
            sh_link: 0,
            sh_info: 0,
            sh_addralign: 16,
            sh_entsize: 0,
        },
    );
    // 2: .dynstr
    push_elf64_shdr(
        elf,
        Elf64ShdrSpec {
            sh_name: name_dynstr,
            sh_type: 3,  // SHT_STRTAB
            sh_flags: 2, // SHF_ALLOC
            sh_addr: dynstr_vaddr,
            sh_offset: dynstr_off,
            sh_size: dynstr_sz,
            sh_link: 0,
            sh_info: 0,
            sh_addralign: 1,
            sh_entsize: 0,
        },
    );
    // 3: .dynsym
    push_elf64_shdr(
        elf,
        Elf64ShdrSpec {
            sh_name: name_dynsym,
            sh_type: 11, // SHT_DYNSYM
            sh_flags: 2, // SHF_ALLOC
            sh_addr: dynsym_vaddr,
            sh_offset: dynsym_off,
            sh_size: dynsym_sz,
            sh_link: 2, // .dynstr
            sh_info: 1, // first non-local symbol index
            sh_addralign: 8,
            sh_entsize: 24,
        },
    );
    // 4: .hash
    push_elf64_shdr(
        elf,
        Elf64ShdrSpec {
            sh_name: name_hash,
            sh_type: 5,  // SHT_HASH
            sh_flags: 2, // SHF_ALLOC
            sh_addr: hash_vaddr,
            sh_offset: hash_off,
            sh_size: hash_sz,
            sh_link: 3, // .dynsym
            sh_info: 0,
            sh_addralign: 4,
            sh_entsize: 4,
        },
    );
    // 5: .dynamic
    push_elf64_shdr(
        elf,
        Elf64ShdrSpec {
            sh_name: name_dynamic,
            sh_type: 6,  // SHT_DYNAMIC
            sh_flags: 3, // SHF_WRITE | SHF_ALLOC
            sh_addr: dyn_vaddr,
            sh_offset: dyn_off,
            sh_size: dyn_sz,
            sh_link: 2, // .dynstr
            sh_info: 0,
            sh_addralign: 8,
            sh_entsize: 16,
        },
    );
    // 6: .shstrtab
    push_elf64_shdr(
        elf,
        Elf64ShdrSpec {
            sh_name: name_shstrtab,
            sh_type: 3, // SHT_STRTAB
            sh_flags: 0,
            sh_addr: 0,
            sh_offset: shstrtab_off,
            sh_size: shstrtab_sz,
            sh_link: 0,
            sh_info: 0,
            sh_addralign: 1,
            sh_entsize: 0,
        },
    );

    (shoff, 7, 6)
}

struct Elf64PhdrSpec {
    p_type: u32,
    p_flags: u32,
    p_offset: u64,
    p_vaddr: u64,
    p_filesz: u64,
    p_memsz: u64,
    p_align: u64,
}

fn push_elf64_phdr(buf: &mut Vec<u8>, spec: Elf64PhdrSpec) {
    buf.extend_from_slice(&spec.p_type.to_le_bytes());
    buf.extend_from_slice(&spec.p_flags.to_le_bytes());
    buf.extend_from_slice(&spec.p_offset.to_le_bytes());
    buf.extend_from_slice(&spec.p_vaddr.to_le_bytes());
    buf.extend_from_slice(&spec.p_vaddr.to_le_bytes());
    buf.extend_from_slice(&spec.p_filesz.to_le_bytes());
    buf.extend_from_slice(&spec.p_memsz.to_le_bytes());
    buf.extend_from_slice(&spec.p_align.to_le_bytes());
}

fn push_elf64_dyn(buf: &mut Vec<u8>, tag: u64, val: u64) {
    buf.extend_from_slice(&tag.to_le_bytes());
    buf.extend_from_slice(&val.to_le_bytes());
}

/// Builds the read-only dynamic ELF64 prefix (`Ehdr` + `Phdrs` placeholder + `.interp` + SysV `.hash`
/// + `.dynsym` + `.dynstr` + `.rela.dyn` placeholder) padded to a 16-byte-aligned `code_offset`.
fn prepare_dynamic_elf64_prefix(
    ffi_meta: &FfiMetadata,
    has_const_data: bool,
) -> Result<DynamicElfPrep, AotError> {
    // Phdrs: PT_PHDR, PT_INTERP, PT_LOAD(RX), [PT_LOAD(R rodata)], PT_LOAD(RW dyn+got), PT_DYNAMIC, PT_GNU_STACK
    let phnum: u16 = if has_const_data { 7 } else { 6 };
    let hdr_bytes = ELF_EHDR_SIZE.saturating_add(usize::from(phnum).saturating_mul(ELF_PHDR_SIZE));
    let mut prefix = vec![0u8; hdr_bytes];

    // 1. `.interp`
    let interp_off = prefix.len();
    prefix.extend_from_slice(ELF_INTERP_PATH);

    // 2. SysV `.hash` (4-byte aligned): nbucket=1, nchain=M+1, bucket[0]=0, chain[0..M+1]=0.
    while (prefix.len() & 3) != 0 {
        prefix.push(0);
    }
    let hash_off = prefix.len();
    let import_count = ffi_meta.imports.len();
    let nchain = u32::try_from(import_count.saturating_add(1))
        .map_err(|_e| AotError::UnsupportedGraph("FFI import count exceeds u32"))?;
    prefix.extend_from_slice(&1u32.to_le_bytes()); // nbucket = 1
    prefix.extend_from_slice(&nchain.to_le_bytes()); // nchain = M + 1
    prefix.extend_from_slice(&0u32.to_le_bytes()); // bucket[0] = 0
    for _ in 0..nchain {
        prefix.extend_from_slice(&0u32.to_le_bytes());
    }

    // 3. Build `.dynstr` in memory first to collect string offsets for `.dynsym` and `DT_NEEDED`.
    let mut dynstr: Vec<u8> = Vec::with_capacity(256);
    dynstr.push(0); // mandatory empty string at offset 0
    let mut lib_str_offs = Vec::with_capacity(ffi_meta.libs.len());
    for lib in &ffi_meta.libs {
        let off = u64::try_from(dynstr.len())
            .map_err(|_e| AotError::UnsupportedGraph(".dynstr overflow"))?;
        lib_str_offs.push(off);
        dynstr.extend_from_slice(lib.as_bytes());
        dynstr.push(0);
    }
    let mut sym_str_offs = Vec::with_capacity(import_count);
    for imp in &ffi_meta.imports {
        let off = u32::try_from(dynstr.len())
            .map_err(|_e| AotError::UnsupportedGraph(".dynstr overflow"))?;
        sym_str_offs.push(off);
        dynstr.extend_from_slice(imp.sym.as_bytes());
        dynstr.push(0);
    }

    // 4. `.dynsym` (8-byte aligned): Elf64_Sym[0] (null) + Elf64_Sym[1..=M] (STB_GLOBAL|STT_FUNC, SHN_UNDEF).
    while (prefix.len() & 7) != 0 {
        prefix.push(0);
    }
    let dynsym_off = prefix.len();
    prefix.extend_from_slice(&[0u8; 24]); // STN_UNDEF
    for &st_name in &sym_str_offs {
        prefix.extend_from_slice(&st_name.to_le_bytes()); // st_name (u32)
        prefix.push(0x12); // st_info = (STB_GLOBAL=1 << 4) | STT_FUNC=2
        prefix.push(0x00); // st_other = STV_DEFAULT
        prefix.extend_from_slice(&0u16.to_le_bytes()); // st_shndx = SHN_UNDEF
        prefix.extend_from_slice(&0u64.to_le_bytes()); // st_value = 0
        prefix.extend_from_slice(&0u64.to_le_bytes()); // st_size = 0
    }

    // 5. `.dynstr`
    let dynstr_off = prefix.len();
    let dynstr_sz = dynstr.len();
    prefix.extend_from_slice(&dynstr);

    // 6. `.rela.dyn` (8-byte aligned): M x Elf64_Rela with R_X86_64_GLOB_DAT (6); r_offset patched on finalize.
    while (prefix.len() & 7) != 0 {
        prefix.push(0);
    }
    let rela_off = prefix.len();
    for k in 0..import_count {
        let sym_idx = u64::try_from(k.saturating_add(1))
            .map_err(|_e| AotError::UnsupportedGraph("FFI symbol index overflow"))?;
        let r_info = (sym_idx << 32) | 6u64; // R_X86_64_GLOB_DAT = 6
        prefix.extend_from_slice(&0u64.to_le_bytes()); // r_offset (patched on finalize)
        prefix.extend_from_slice(&r_info.to_le_bytes()); // r_info
        prefix.extend_from_slice(&0i64.to_le_bytes()); // r_addend = 0
    }

    // 7. Pad to 16-byte-aligned `_start` entry point (`code_offset`).
    while (prefix.len() & 15) != 0 {
        prefix.push(0);
    }
    let code_offset = prefix.len();

    Ok(DynamicElfPrep {
        phnum,
        interp_off,
        hash_off,
        hash_sz: (3usize.saturating_add(import_count.saturating_add(1))).saturating_mul(4),
        dynsym_off,
        dynsym_count: import_count.saturating_add(1),
        dynstr_off,
        dynstr_sz,
        rela_off,
        rela_count: import_count,
        code_offset,
        lib_str_offs,
        prefix_bytes: prefix,
    })
}

/// Builds the read-only `ET_DYN` shared-library prefix (`Ehdr` + `Phdrs` without `PT_INTERP` +
/// populated SysV `.hash` + `.dynsym` (`1 + M + E`) + `.dynstr` + `.rela.dyn`) padded to 16 bytes.
fn prepare_shared_lib_elf64_prefix(
    ffi_meta: &FfiMetadata,
    export_meta: &ExportMetadata,
    has_const_data: bool,
) -> Result<DynamicElfPrep, AotError> {
    // Phdrs: PT_PHDR, PT_LOAD(RX), [PT_LOAD(R rodata)], PT_LOAD(RW dyn+got), PT_DYNAMIC, PT_GNU_STACK
    let phnum: u16 = if has_const_data { 6 } else { 5 };
    let hdr_bytes = ELF_EHDR_SIZE.saturating_add(usize::from(phnum).saturating_mul(ELF_PHDR_SIZE));
    let mut prefix = vec![0u8; hdr_bytes];

    let import_count = ffi_meta.imports.len();
    let export_count = export_meta.exports.len();

    // 1. Populated SysV `.hash` (4-byte aligned) over all exported symbols `M+1..=M+E`.
    while (prefix.len() & 3) != 0 {
        prefix.push(0);
    }
    let hash_off = prefix.len();
    let hash_bytes = build_sysv_dt_hash(export_meta, import_count)?;
    let hash_sz = hash_bytes.len();
    prefix.extend_from_slice(&hash_bytes);

    // 2. `.dynstr` in memory: `\0` + FFI libs + FFI import syms + RLFX export syms.
    let mut dynstr: Vec<u8> = Vec::with_capacity(256);
    dynstr.push(0);
    let mut lib_str_offs = Vec::with_capacity(ffi_meta.libs.len());
    for lib in &ffi_meta.libs {
        let off = u64::try_from(dynstr.len())
            .map_err(|_e| AotError::UnsupportedGraph(".dynstr overflow"))?;
        lib_str_offs.push(off);
        dynstr.extend_from_slice(lib.as_bytes());
        dynstr.push(0);
    }
    let mut imp_sym_offs = Vec::with_capacity(import_count);
    for imp in &ffi_meta.imports {
        let off = u32::try_from(dynstr.len())
            .map_err(|_e| AotError::UnsupportedGraph(".dynstr overflow"))?;
        imp_sym_offs.push(off);
        dynstr.extend_from_slice(imp.sym.as_bytes());
        dynstr.push(0);
    }
    let mut exp_sym_offs = Vec::with_capacity(export_count);
    for exp in &export_meta.exports {
        let off = u32::try_from(dynstr.len())
            .map_err(|_e| AotError::UnsupportedGraph(".dynstr overflow"))?;
        exp_sym_offs.push(off);
        dynstr.extend_from_slice(exp.sym.as_bytes());
        dynstr.push(0);
    }

    // 3. `.dynsym` (8-byte aligned): STN_UNDEF + M imports (SHN_UNDEF) + E exports (st_shndx = 1).
    while (prefix.len() & 7) != 0 {
        prefix.push(0);
    }
    let dynsym_off = prefix.len();
    prefix.extend_from_slice(&[0u8; 24]); // STN_UNDEF
    for &st_name in &imp_sym_offs {
        prefix.extend_from_slice(&st_name.to_le_bytes());
        prefix.push(0x12); // STB_GLOBAL | STT_FUNC
        prefix.push(0x00); // STV_DEFAULT
        prefix.extend_from_slice(&0u16.to_le_bytes()); // SHN_UNDEF
        prefix.extend_from_slice(&0u64.to_le_bytes());
        prefix.extend_from_slice(&0u64.to_le_bytes());
    }
    for &st_name in &exp_sym_offs {
        prefix.extend_from_slice(&st_name.to_le_bytes());
        prefix.push(0x12); // STB_GLOBAL | STT_FUNC
        prefix.push(0x00); // STV_DEFAULT
        prefix.extend_from_slice(&1u16.to_le_bytes()); // st_shndx = 1 (.text)
        prefix.extend_from_slice(&0u64.to_le_bytes()); // st_value (patched on finalize)
        prefix.extend_from_slice(&0u64.to_le_bytes()); // st_size (patched on finalize)
    }

    // 4. `.dynstr`
    let dynstr_off = prefix.len();
    let dynstr_sz = dynstr.len();
    prefix.extend_from_slice(&dynstr);

    // 5. `.rela.dyn` (8-byte aligned): M x R_X86_64_GLOB_DAT (6).
    while (prefix.len() & 7) != 0 {
        prefix.push(0);
    }
    let rela_off = prefix.len();
    for k in 0..import_count {
        let sym_idx = u64::try_from(k.saturating_add(1))
            .map_err(|_e| AotError::UnsupportedGraph("FFI symbol index overflow"))?;
        let r_info = (sym_idx << 32) | 6u64; // R_X86_64_GLOB_DAT = 6
        prefix.extend_from_slice(&0u64.to_le_bytes());
        prefix.extend_from_slice(&r_info.to_le_bytes());
        prefix.extend_from_slice(&0i64.to_le_bytes());
    }

    // 6. Pad to 16-byte boundary before `.text`.
    while (prefix.len() & 15) != 0 {
        prefix.push(0);
    }
    let code_offset = prefix.len();

    Ok(DynamicElfPrep {
        phnum,
        interp_off: 0,
        hash_off,
        hash_sz,
        dynsym_off,
        dynsym_count: 1usize
            .saturating_add(import_count)
            .saturating_add(export_count),
        dynstr_off,
        dynstr_sz,
        rela_off,
        rela_count: import_count,
        code_offset,
        lib_str_offs,
        prefix_bytes: prefix,
    })
}

/// Finalizes a position-independent `ET_DYN` `ELF64` shared library on `x86_64` (`base_vaddr = 0`).
fn finalize_shared_lib_elf64(
    elf: &mut Vec<u8>,
    prep: &DynamicElfPrep,
    text_end_offset: usize,
    rodata_segment: Option<(u64, u64)>,
    got_patches: &[(usize, u16)],
    export_stub_spans: &[(usize, usize)],
) -> Result<(), AotError> {
    // 1. Patch `.dynsym` entries M+1..=M+E with `st_value` (0-based vaddr) and `st_size`.
    let first_export_sym = 1usize.saturating_add(prep.rela_count);
    for (e_idx, &(stub_start, stub_len)) in export_stub_spans.iter().enumerate() {
        let sym_off = prep
            .dynsym_off
            .saturating_add(first_export_sym.saturating_add(e_idx).saturating_mul(24));
        let val_dst = elf
            .get_mut(sym_off.saturating_add(8)..sym_off.saturating_add(16))
            .ok_or(AotError::UnsupportedGraph(".dynsym export st_value OOB"))?;
        val_dst.copy_from_slice(&(stub_start as u64).to_le_bytes());
        let sz_dst = elf
            .get_mut(sym_off.saturating_add(16)..sym_off.saturating_add(24))
            .ok_or(AotError::UnsupportedGraph(".dynsym export st_size OOB"))?;
        sz_dst.copy_from_slice(&(stub_len as u64).to_le_bytes());
    }

    // 2. Append 4 KiB-aligned RW `.dynamic` + `.got` segment (`base_vaddr = 0`).
    let rw_file_offset = usize::try_from(align_up_4096(elf.len() as u64))
        .map_err(|_e| AotError::UnsupportedGraph("shared RW segment offset overflow"))?;
    elf.resize(rw_file_offset, 0);
    let rw_vaddr = rw_file_offset as u64;

    let dyn_start = elf.len();
    for &lib_off in &prep.lib_str_offs {
        push_elf64_dyn(elf, 1, lib_off); // DT_NEEDED
    }
    push_elf64_dyn(elf, 4, prep.hash_off as u64); // DT_HASH
    push_elf64_dyn(elf, 5, prep.dynstr_off as u64); // DT_STRTAB
    push_elf64_dyn(elf, 6, prep.dynsym_off as u64); // DT_SYMTAB
    push_elf64_dyn(elf, 10, prep.dynstr_sz as u64); // DT_STRSZ
    push_elf64_dyn(elf, 11, 24); // DT_SYMENT
    if prep.rela_count > 0 {
        push_elf64_dyn(elf, 7, prep.rela_off as u64); // DT_RELA
        push_elf64_dyn(elf, 8, (prep.rela_count.saturating_mul(24)) as u64); // DT_RELASZ
        push_elf64_dyn(elf, 9, 24); // DT_RELAENT
    }
    push_elf64_dyn(elf, 0, 0); // DT_NULL
    let dyn_bytes = elf.len().saturating_sub(dyn_start);

    let got_file_offset = elf.len();
    let got_vaddr = got_file_offset as u64;
    elf.resize(
        got_file_offset.saturating_add(prep.rela_count.saturating_mul(8)),
        0,
    );
    let rw_total_bytes = elf.len().saturating_sub(rw_file_offset);

    // 3. Patch `.rela.dyn` `r_offset` entries (0-based vaddr).
    for k in 0..prep.rela_count {
        let entry_off = prep.rela_off.saturating_add(k.saturating_mul(24));
        let slot_vaddr = got_vaddr.saturating_add((k.saturating_mul(8)) as u64);
        let dst = elf
            .get_mut(entry_off..entry_off.saturating_add(8))
            .ok_or(AotError::UnsupportedGraph(".rela.dyn patch out of bounds"))?;
        dst.copy_from_slice(&slot_vaddr.to_le_bytes());
    }

    // 4. Patch all `call qword ptr [rip + disp32]` sites in `.text`.
    for &(patch_pos, ffi_id) in got_patches {
        let idx = usize::from(ffi_id);
        if idx >= prep.rela_count {
            return Err(AotError::UnsupportedGraph("GOT patch ffi_id out of range"));
        }
        let target_pos = got_file_offset.saturating_add(idx.saturating_mul(8));
        patch_rel32(elf, patch_pos, target_pos)?;
    }

    // 5. Append `.shstrtab` and 7-entry ELF64 Section Header Table for `-l` linking & `readelf`.
    let (shoff, shnum, shstrndx) = append_shared_lib_section_headers(
        elf,
        prep.code_offset as u64,
        prep.code_offset as u64,
        text_end_offset.saturating_sub(prep.code_offset) as u64,
        prep.dynstr_off as u64,
        prep.dynstr_off as u64,
        prep.dynstr_sz as u64,
        prep.dynsym_off as u64,
        prep.dynsym_off as u64,
        (prep.dynsym_count.saturating_mul(24)) as u64,
        prep.hash_off as u64,
        prep.hash_off as u64,
        prep.hash_sz as u64,
        rw_file_offset as u64,
        rw_vaddr,
        dyn_bytes as u64,
    );

    // 6. Write `Elf64_Ehdr` (`ET_DYN = 3`, `e_entry = 0`) + `Elf64_Phdr`s.
    let hdr_len =
        ELF_EHDR_SIZE.saturating_add(usize::from(prep.phnum).saturating_mul(ELF_PHDR_SIZE));
    let mut hdr = Vec::with_capacity(hdr_len);
    hdr.extend_from_slice(&[0x7F, b'E', b'L', b'F', 2, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    hdr.extend_from_slice(&3u16.to_le_bytes()); // e_type = ET_DYN (3)
    hdr.extend_from_slice(&0x3Eu16.to_le_bytes()); // e_machine = EM_X86_64 (62)
    hdr.extend_from_slice(&1u32.to_le_bytes()); // e_version = EV_CURRENT
    hdr.extend_from_slice(&0u64.to_le_bytes()); // e_entry = 0
    hdr.extend_from_slice(&(ELF_EHDR_SIZE as u64).to_le_bytes()); // e_phoff = 64
    hdr.extend_from_slice(&shoff.to_le_bytes()); // e_shoff
    hdr.extend_from_slice(&0u32.to_le_bytes()); // e_flags = 0
    hdr.extend_from_slice(&(ELF_EHDR_SIZE as u16).to_le_bytes()); // e_ehsize = 64
    hdr.extend_from_slice(&(ELF_PHDR_SIZE as u16).to_le_bytes()); // e_phentsize = 56
    hdr.extend_from_slice(&prep.phnum.to_le_bytes()); // e_phnum
    hdr.extend_from_slice(&64u16.to_le_bytes()); // e_shentsize = 64
    hdr.extend_from_slice(&shnum.to_le_bytes()); // e_shnum = 7
    hdr.extend_from_slice(&shstrndx.to_le_bytes()); // e_shstrndx = 6

    let phdr_table_bytes = (usize::from(prep.phnum).saturating_mul(ELF_PHDR_SIZE)) as u64;
    // Phdr 0: PT_PHDR (6)
    push_elf64_phdr(
        &mut hdr,
        Elf64PhdrSpec {
            p_type: 6,
            p_flags: 4,
            p_offset: ELF_EHDR_SIZE as u64,
            p_vaddr: ELF_EHDR_SIZE as u64,
            p_filesz: phdr_table_bytes,
            p_memsz: phdr_table_bytes,
            p_align: 8,
        },
    );
    // Phdr 1: PT_LOAD RX (headers + dynamic tables + .text)
    push_elf64_phdr(
        &mut hdr,
        Elf64PhdrSpec {
            p_type: 1,
            p_flags: 5,
            p_offset: 0,
            p_vaddr: 0,
            p_filesz: text_end_offset as u64,
            p_memsz: text_end_offset as u64,
            p_align: 0x1000,
        },
    );
    // Optional Phdr 2: PT_LOAD R (const_data)
    if let Some((rodata_offset, rodata_len)) = rodata_segment {
        push_elf64_phdr(
            &mut hdr,
            Elf64PhdrSpec {
                p_type: 1,
                p_flags: 4,
                p_offset: rodata_offset,
                p_vaddr: rodata_offset,
                p_filesz: rodata_len,
                p_memsz: rodata_len,
                p_align: 0x1000,
            },
        );
    }
    // PT_LOAD RW (.dynamic + .got)
    push_elf64_phdr(
        &mut hdr,
        Elf64PhdrSpec {
            p_type: 1,
            p_flags: 6,
            p_offset: rw_file_offset as u64,
            p_vaddr: rw_vaddr,
            p_filesz: rw_total_bytes as u64,
            p_memsz: rw_total_bytes as u64,
            p_align: 0x1000,
        },
    );
    // PT_DYNAMIC (2)
    push_elf64_phdr(
        &mut hdr,
        Elf64PhdrSpec {
            p_type: 2,
            p_flags: 6,
            p_offset: rw_file_offset as u64,
            p_vaddr: rw_vaddr,
            p_filesz: dyn_bytes as u64,
            p_memsz: dyn_bytes as u64,
            p_align: 8,
        },
    );
    // PT_GNU_STACK (0x6474_E551), non-executable RW stack
    push_elf64_phdr(
        &mut hdr,
        Elf64PhdrSpec {
            p_type: 0x6474_E551,
            p_flags: 6,
            p_offset: 0,
            p_vaddr: 0,
            p_filesz: 0,
            p_memsz: 0,
            p_align: 16,
        },
    );

    let dst = elf
        .get_mut(..hdr_len)
        .ok_or(AotError::UnsupportedGraph("shared ELF header slice OOB"))?;
    dst.copy_from_slice(&hdr);
    Ok(())
}

/// Emits `mov [rsp + disp32], gpr`.
fn emit_store_rsp_gpr(code: &mut Vec<u8>, disp: i32, gpr: u8) {
    code.push(sc_rex(true, gpr, 0, REG_RSP));
    code.push(0x89);
    code.push(0x80 | ((gpr & 7) << 3) | 4);
    code.push(0x24);
    code.extend_from_slice(&disp.to_le_bytes());
}

/// Emits `mov gpr, [rsp + disp32]`.
fn emit_load_gpr_rsp(code: &mut Vec<u8>, gpr: u8, disp: i32) {
    code.push(sc_rex(true, gpr, 0, REG_RSP));
    code.push(0x8B);
    code.push(0x80 | ((gpr & 7) << 3) | 4);
    code.push(0x24);
    code.extend_from_slice(&disp.to_le_bytes());
}

/// Emits `movq [rsp + disp32], xmm` (for `xmm` in `0..8`).
fn emit_store_rsp_xmm(code: &mut Vec<u8>, disp: i32, xmm: u8) {
    code.extend_from_slice(&[0x66, 0x0F, 0xD6]);
    code.push(0x80 | ((xmm & 7) << 3) | 4);
    code.push(0x24);
    code.extend_from_slice(&disp.to_le_bytes());
}

/// Emits the shared trap landing pad (`edi = trap_code`, clears `rdx = 0`) followed immediately by
/// the shared epilogue & cleanup routine (`edi = status`, `rdx = bits`, `r15 = meta_base`) that:
/// 0. When `tables.has_task_table`, closes/wakes all channels, `pthread_join`s & unmaps every
///    remaining live worker thread, and propagates any recorded worker `trap_code`,
/// 1. Restores host `rsp` from `[r15 + SC_LANDING_SP_OFF]`,
/// 2. Closes any open VFDs in `[r15 + 8192..16384)`,
/// 3. Unmaps every unpinned `Plain` region (`cap > 0 && ((pinned_mask >> slot) & 1) == 0`),
/// 4. Unmaps the optional channel arena, guarded execution stack, and `r15` metadata page(s),
/// 5. Restores host callee-saved GPRs and returns `rul_abi_result_t` in `(rax, rdx)`.
///
/// Returns the `.text` offset of the normal-return `epilogue_off`.
#[expect(
    clippy::too_many_lines,
    reason = "complete ET_DYN trap/epilogue cleanup including unjoined pthread workers, VFDs, regions, and channels"
)]
fn emit_sc_shared_trap_and_epilogue(
    code: &mut Vec<u8>,
    needs_vfd_table: bool,
    tables: &AotDispatchTables,
    stack_total_bytes: u64,
    patches: &mut AotPatchLists,
) -> Result<usize, AotError> {
    let chans = &tables.chans;
    let total_chan_bytes = tables.total_chan_bytes;
    // Trap landing pad entry: `edi = trap_code`, clear `rdx = 0` and fall through to epilogue.
    code.extend_from_slice(&[0x31, 0xD2]); // xor edx, edx

    // Normal-return epilogue entry: `edi = status (0 or trap)`, `rdx = bits`, `r15 = meta_base`.
    let epilogue_off = code.len();
    // Switch back to the host stack frame (`rsp = [r15 + SC_LANDING_SP_OFF]`).
    emit_load_reg_r15(code, REG_RSP, SC_LANDING_SP_OFF);
    if is_win64_target() {
        emit_win64_restore_teb_stack_bounds(code);
    }
    // Preserve status in `r12d` and bits in `r13` across cleanup syscalls & pthread_join.
    code.extend_from_slice(&[0x41, 0x89, 0xFC]); // mov r12d, edi
    code.extend_from_slice(&[0x49, 0x89, 0xD5]); // mov r13, rdx

    // 0. Join and reclaim all remaining live `pthread` workers BEFORE closing VFDs or unmapping `shared_conc`.
    if tables.has_task_table {
        if let Some(pt_join_id) = tables.pthread_join_got_id {
            emit_load_reg_r15(code, REG_RAX, SC_SHARED_CONC_OFF);
            code.extend_from_slice(&[0x48, 0x85, 0xC0, 0x0F, 0x84, 0, 0, 0, 0]); // test rax, rax; jz skip_workers
            let skip_workers_patch = code.len() - 4;

            emit_sc_close_all_chans(code, chans)?;

            let sweep_start = code.len();
            code.extend_from_slice(&[0x31, 0xED]); // xor ebp, ebp (any_active = 0)
            emit_load_reg_r15(code, REG_R14, SC_SHARED_CONC_OFF);
            if tables.task_table_offset > 0 {
                emit_movabs_reg(code, REG_RAX, tables.task_table_offset);
                emit_alu64_rr(code, 0x03, REG_R14, REG_RAX);
            }
            code.extend_from_slice(&[0x31, 0xDB]); // xor ebx, ebx (slot_idx = 0)
            let slot_loop = code.len();
            code.extend_from_slice(&[0x49, 0x8B, 0x06]); // mov rax, qword ptr [r14] (state | gen<<32)
            code.extend_from_slice(&[0x89, 0xC1]); // mov ecx, eax (state)
            code.extend_from_slice(&[0x85, 0xC9, 0x0F, 0x84, 0, 0, 0, 0]); // test ecx, ecx; jz slot_next
            let free_next_patch = code.len() - 4;
            code.extend_from_slice(&[0x83, 0xF9, TASK_STATE_RUNNING, 0x0F, 0x85, 0, 0, 0, 0]); // cmp ecx, 1; jne slot_busy
            let busy_patch1 = code.len() - 4;

            // Attempt 64-bit CAS `(Running | gen) -> (Joining | gen)` (`rdx = rax + 1`).
            emit_mov_gpr_gpr(code, REG_RDX, REG_RAX);
            code.extend_from_slice(&[0x48, 0xFF, 0xC2]); // inc rdx
            code.extend_from_slice(&[0xF0, 0x49, 0x0F, 0xB1, 0x16]); // lock cmpxchg qword ptr [r14], rdx
            code.extend_from_slice(&[0x0F, 0x85, 0, 0, 0, 0]); // jnz slot_busy
            let busy_patch2 = code.len() - 4;

            // Won slot: mark `any_active = 1` so we re-sweep in case worker spawned children.
            code.extend_from_slice(&[0xBD, 0x01, 0x00, 0x00, 0x00]); // mov ebp, 1
            let wait_pt = code.len();
            code.extend_from_slice(&[0x49, 0x8B, 0x7E, TASK_OFF_PTHREAD_ID]); // mov rdi, [r14 + 8]
            code.extend_from_slice(&[0x48, 0x85, 0xFF, 0x0F, 0x85, 0, 0, 0, 0]);
            let got_pt = code.len() - 4;
            code.extend_from_slice(&[0xF3, 0x90]); // pause
            code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
            let wait_pt_back = code.len() - 4;
            patch_rel32(code, wait_pt_back, wait_pt)?;
            let got_pt_pos = code.len();
            patch_rel32(code, got_pt, got_pt_pos)?;

            // Join worker thread (`WaitForSingleObject + CloseHandle` on Windows, `pthread_join` on Linux).
            if is_win64_target() {
                emit_mov_gpr_gpr(code, REG_RCX, REG_RDI);
                code.extend_from_slice(&[0xBA, 0xFF, 0xFF, 0xFF, 0xFF]); // INFINITE
                win64_call_iat(code, crate::aot_windows::WinImportKind::WaitForSingleObject);
                code.extend_from_slice(&[0x49, 0x8B, 0x4E, TASK_OFF_PTHREAD_ID]); // rcx = handle
                win64_call_iat(code, crate::aot_windows::WinImportKind::CloseHandle);
            } else {
                // Call `pthread_join(rdi = pthread_id, rsi = NULL)` via `.got` (rsp % 16 == 0).
                code.extend_from_slice(&[0x31, 0xF6, 0x31, 0xC0]); // xor esi, esi; xor eax, eax
                emit_mov_gpr_gpr(code, REG_R11, REG_RSP);
                code.extend_from_slice(&[0x48, 0x83, 0xE4, 0xF0]); // and rsp, -16
                code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x08]); // sub rsp, 8
                emit_push_gpr(code, REG_R11);
                code.extend_from_slice(&[0xFF, 0x15, 0, 0, 0, 0]); // call [rip + got_pthread_join]
                patches.got_patches.push((code.len() - 4, pt_join_id));
                code.push(0x5C); // pop rsp
            }

            // Unmap worker stack + worker_r15.
            code.extend_from_slice(&[0x49, 0x8B, 0x7E, TASK_OFF_STACK_BASE]);
            code.extend_from_slice(&[0x49, 0x8B, 0x76, TASK_OFF_STACK_LEN]);
            emit_sc_sys_munmap(code);
            code.extend_from_slice(&[0x49, 0x8B, 0x7E, TASK_OFF_R15_BASE]);
            code.extend_from_slice(&[0x49, 0x8B, 0x76, TASK_OFF_R15_LEN]);
            emit_sc_sys_munmap(code);

            // Clear slot fields, advance non-zero generation (`u32::MAX -> 1`), and publish `((new_gen << 32) | Free)`.
            code.extend_from_slice(&[0x31, 0xC0]); // xor eax, eax
            code.extend_from_slice(&[0x49, 0x89, 0x46, TASK_OFF_PTHREAD_ID]);
            code.extend_from_slice(&[0x49, 0x89, 0x46, TASK_OFF_TRAP_CODE]);
            code.extend_from_slice(&[0x41, 0x8B, 0x46, TASK_OFF_GEN]); // mov eax, dword ptr [r14 + 4]
            code.extend_from_slice(&[0xFF, 0xC0]); // inc eax
            code.extend_from_slice(&[0xB9, 0x01, 0x00, 0x00, 0x00]); // mov ecx, 1
            code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x44, 0xC1]); // test eax, eax; cmovz eax, ecx
            code.extend_from_slice(&[0x48, 0xC1, 0xE0, 32]); // shl rax, 32
            code.extend_from_slice(&[0x49, 0x89, 0x06, 0x0F, 0xAE, 0xF0]); // mov qword ptr [r14], rax; mfence
            code.extend_from_slice(&[0xE9, 0, 0, 0, 0]); // jmp slot_next
            let joined_next_patch = code.len() - 4;

            let busy_pos = code.len();
            patch_rel32(code, busy_patch1, busy_pos)?;
            patch_rel32(code, busy_patch2, busy_pos)?;
            code.extend_from_slice(&[0xBD, 0x01, 0x00, 0x00, 0x00, 0xF3, 0x90]); // mov ebp, 1; pause

            let slot_next_pos = code.len();
            patch_rel32(code, free_next_patch, slot_next_pos)?;
            patch_rel32(code, joined_next_patch, slot_next_pos)?;
            code.extend_from_slice(&[0x49, 0x83, 0xC6, 64]); // add r14, 64
            code.extend_from_slice(&[0xFF, 0xC3]); // inc ebx
            code.extend_from_slice(&[0x83, 0xFB, MAX_LIVE_TASKS as u8, 0x0F, 0x82, 0, 0, 0, 0]);
            let slot_back = code.len() - 4;
            patch_rel32(code, slot_back, slot_loop)?;

            code.extend_from_slice(&[0x85, 0xED, 0x0F, 0x85, 0, 0, 0, 0]); // test ebp, ebp; jnz sweep_start
            let sweep_back = code.len() - 4;
            patch_rel32(code, sweep_back, sweep_start)?;

            // Propagate any recorded worker trap_code if parent status is currently 0.
            emit_load_reg_r15(code, REG_RAX, SC_SHARED_CONC_OFF);
            if tables.shared_trap_code_offset > 0 {
                emit_movabs_reg(code, REG_RCX, tables.shared_trap_code_offset);
                code.extend_from_slice(&[0x48, 0x01, 0xC8]); // add rax, rcx
            }
            code.extend_from_slice(&[0x48, 0x8B, 0x00]); // mov rax, [rax]
            code.extend_from_slice(&[0x45, 0x85, 0xE4, 0x0F, 0x85, 0, 0, 0, 0]); // test r12d, r12d; jnz keep_status
            let keep_status1 = code.len() - 4;
            code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x84, 0, 0, 0, 0]); // test eax, eax; jz keep_status
            let keep_status2 = code.len() - 4;
            code.extend_from_slice(&[0x41, 0x89, 0xC4]); // mov r12d, eax
            code.extend_from_slice(&[0x45, 0x31, 0xED]); // xor r13d, r13d (bits = 0 on trap)
            let keep_status_pos = code.len();
            patch_rel32(code, keep_status1, keep_status_pos)?;
            patch_rel32(code, keep_status2, keep_status_pos)?;

            let skip_workers_pos = code.len();
            patch_rel32(code, skip_workers_patch, skip_workers_pos)?;
        }
    }

    // 1. Close any open guest VFDs (`fd = 3..1024`) when `needs_vfd_table`.
    if needs_vfd_table && is_win64_target() {
        // Call `WinHelperStubKind::SysClose` for every active Windows VFD slot `3..1024`.
        code.extend_from_slice(&[0xBB, 3, 0, 0, 0]); // mov ebx, 3 (vfd index)
        emit_lea_r15_disp(
            code,
            REG_R14,
            crate::aot_windows::WIN_VFD_TABLE_OFF + 3 * crate::aot_windows::WIN_VFD_SLOT_BYTES,
        );
        let vfd_loop = code.len();
        code.extend_from_slice(&[0x41, 0x8B, 0x46, 0x08]); // mov eax, [r14 + 8] (tag_flags)
        code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x8E, 0, 0, 0, 0]);
        let skip_vfd = code.len() - 4;
        emit_mov_gpr_gpr(code, REG_RDI, REG_RBX);
        code.extend_from_slice(&[0x31, 0xF6]); // xor esi, esi (not pre-claimed)
        win64_call_helper(code, crate::aot_windows_rt::WinHelperStubKind::SysClose);
        let vfd_next = code.len();
        patch_rel32(code, skip_vfd, vfd_next)?;
        code.extend_from_slice(&[
            0x49,
            0x83,
            0xC6,
            crate::aot_windows::WIN_VFD_SLOT_BYTES as u8,
        ]);
        code.extend_from_slice(&[0xFF, 0xC3, 0x81, 0xFB]);
        code.extend_from_slice(&SC_VFD_MAX_FDS.to_le_bytes());
        code.extend_from_slice(&[0x0F, 0x82, 0, 0, 0, 0]);
        let vfd_back = code.len() - 4;
        patch_rel32(code, vfd_back, vfd_loop)?;
    } else if needs_vfd_table {
        // r14 = r15 + SC_VFD_TABLE_OFF + 3*8; rbx = 1021
        emit_lea_r15_disp(code, REG_R14, SC_VFD_TABLE_OFF + 24);
        code.extend_from_slice(&[0xBB]); // mov ebx, 1021
        code.extend_from_slice(&((SC_VFD_MAX_FDS - 3) as u32).to_le_bytes());
        let vfd_loop = code.len();
        code.extend_from_slice(&[0x41, 0x8B, 0x46, 0x04]); // mov eax, dword ptr [r14 + 4] (tag_flags)
        code.extend_from_slice(&[0x85, 0xC0]); // test eax, eax
        code.extend_from_slice(&[0x0F, 0x8E, 0, 0, 0, 0]); // jle vfd_next (skip 0 and CLAIMING 0x80000000)
        let skip_vfd_0 = code.len() - 4;
        code.extend_from_slice(&[0xA8, SC_VFD_KIND_MASK]); // test al, 0x0F
        code.extend_from_slice(&[0x0F, 0x84, 0, 0, 0, 0]); // jz vfd_next
        let skip_vfd_1 = code.len() - 4;
        code.extend_from_slice(&[0x49, 0x63, 0x3E]); // movsxd rdi, dword ptr [r14] (os_fd)
        code.extend_from_slice(&[0x85, 0xFF]); // test edi, edi
        code.extend_from_slice(&[0x0F, 0x88, 0, 0, 0, 0]); // js vfd_next
        let skip_vfd_2 = code.len() - 4;
        code.extend_from_slice(&[0xB8, 0x03, 0x00, 0x00, 0x00, 0x0F, 0x05]); // SYS_close(edi)
        let vfd_next = code.len();
        patch_rel32(code, skip_vfd_0, vfd_next)?;
        patch_rel32(code, skip_vfd_1, vfd_next)?;
        patch_rel32(code, skip_vfd_2, vfd_next)?;
        code.extend_from_slice(&[0x49, 0x83, 0xC6, 0x08]); // add r14, 8
        code.extend_from_slice(&[0xFF, 0xCB]); // dec ebx
        code.extend_from_slice(&[0x0F, 0x85, 0, 0, 0, 0]); // jnz vfd_loop
        let vfd_back = code.len() - 4;
        patch_rel32(code, vfd_back, vfd_loop)?;
    }

    // 2. Unmap all unpinned regions (`slot = 0..64`, `cap > 0 && ((pinned_mask >> slot) & 1) == 0`).
    emit_load_reg_r15(code, REG_R14, SC_CALLER_PINNED_MASK_OFF);
    code.extend_from_slice(&[0x31, 0xDB]); // xor ebx, ebx
    let reg_loop = code.len();
    code.extend_from_slice(&[0x49, 0x0F, 0xA3, 0xDE]); // bt r14, rbx
    code.extend_from_slice(&[0x0F, 0x82, 0, 0, 0, 0]); // jc reg_next (pinned caller buffer!)
    let skip_reg_1 = code.len() - 4;
    code.extend_from_slice(&[0x48, 0x89, 0xD8]); // mov rax, rbx
    code.extend_from_slice(&[0x48, 0xC1, 0xE0, 0x05]); // shl rax, 5
    code.extend_from_slice(&[0x4C, 0x01, 0xF8]); // add rax, r15
    code.extend_from_slice(&[0x48, 0x8B, 0x70, 0x10]); // mov rsi, [rax + 16] (cap)
    code.extend_from_slice(&[0x48, 0x85, 0xF6]); // test rsi, rsi
    code.extend_from_slice(&[0x0F, 0x84, 0, 0, 0, 0]); // jz reg_next
    let skip_reg_2 = code.len() - 4;
    code.extend_from_slice(&[0x48, 0x8B, 0x38]); // mov rdi, [rax] (ptr)
    emit_sc_sys_munmap(code);
    let reg_next = code.len();
    patch_rel32(code, skip_reg_1, reg_next)?;
    patch_rel32(code, skip_reg_2, reg_next)?;
    code.extend_from_slice(&[0x48, 0xFF, 0xC3]); // inc rbx
    code.extend_from_slice(&[0x48, 0x83, 0xFB, MAX_REGION_SLOTS as u8]); // cmp rbx, 64
    code.extend_from_slice(&[0x0F, 0x82, 0, 0, 0, 0]); // jb reg_loop
    let reg_back = code.len() - 4;
    patch_rel32(code, reg_back, reg_loop)?;

    // 3. Drain queued `ChanKind::Region` buffers and unmap optional channel arena if mapped.
    if total_chan_bytes > 0 {
        emit_load_reg_r15(code, REG_RDI, SC_SHARED_CONC_OFF);
        code.extend_from_slice(&[0x48, 0x85, 0xFF]); // test rdi, rdi
        code.extend_from_slice(&[0x0F, 0x84, 0, 0, 0, 0]); // jz skip_chan
        let skip_chan = code.len() - 4;
        for chan_opt in chans {
            let Some(chan) = *chan_opt else {
                continue;
            };
            if chan.kind != ChanKind::Region {
                continue;
            }
            emit_load_reg_r15(code, REG_R14, SC_SHARED_CONC_OFF);
            if chan.byte_offset != 0 {
                emit_movabs_reg(code, REG_RAX, chan.byte_offset);
                emit_alu64_rr(code, 0x03, REG_R14, REG_RAX); // add r14, rax
            }
            // mov ebx, dword ptr [r14 + CHAN_OFF_COUNT]; test ebx, ebx; jz chan_done
            code.extend_from_slice(&[0x41, 0x8B, 0x5E, CHAN_OFF_COUNT]);
            code.extend_from_slice(&[0x85, 0xDB, 0x0F, 0x84, 0, 0, 0, 0]);
            let chan_done_patch = code.len() - 4;
            // mov ebp, dword ptr [r14 + CHAN_OFF_HEAD]
            code.extend_from_slice(&[0x41, 0x8B, 0x6E, CHAN_OFF_HEAD]);
            let drain_loop = code.len();
            // rax = r14 + (u64)ebp * 32 + 64
            code.extend_from_slice(&[0x89, 0xE8]); // mov eax, ebp
            code.extend_from_slice(&[0x48, 0xC1, 0xE0, 0x05]); // shl rax, 5
            code.extend_from_slice(&[0x4C, 0x01, 0xF0]); // add rax, r14
            code.extend_from_slice(&[0x48, 0x83, 0xC0, 0x40]); // add rax, 64
                                                               // rsi = [rax + 16] (cap); test rsi, rsi; jz drain_next
            code.extend_from_slice(&[0x48, 0x8B, 0x70, 0x10]);
            code.extend_from_slice(&[0x48, 0x85, 0xF6, 0x0F, 0x84, 0, 0, 0, 0]);
            let skip_unmap_patch = code.len() - 4;
            code.extend_from_slice(&[0x48, 0x8B, 0x38]); // mov rdi, [rax] (base)
            emit_sc_sys_munmap(code);
            let drain_next = code.len();
            patch_rel32(code, skip_unmap_patch, drain_next)?;
            // ebp = (ebp + 1 == [r14 + CHAN_OFF_CAP]) ? 0 : ebp + 1
            code.extend_from_slice(&[0xFF, 0xC5]); // inc ebp
            code.extend_from_slice(&[0x31, 0xC9]); // xor ecx, ecx
            code.extend_from_slice(&[0x41, 0x3B, 0x6E, CHAN_OFF_CAP]); // cmp ebp, [r14 + CHAN_OFF_CAP]
            code.extend_from_slice(&[0x0F, 0x44, 0xE9]); // cmove ebp, ecx
                                                         // dec ebx; jnz drain_loop
            code.extend_from_slice(&[0xFF, 0xCB, 0x0F, 0x85, 0, 0, 0, 0]);
            let drain_back = code.len() - 4;
            patch_rel32(code, drain_back, drain_loop)?;
            let chan_done_pos = code.len();
            patch_rel32(code, chan_done_patch, chan_done_pos)?;
        }
        emit_load_reg_r15(code, REG_RDI, SC_SHARED_CONC_OFF);
        emit_movabs_reg(code, REG_RSI, total_chan_bytes);
        emit_sc_sys_munmap(code);
        let skip_chan_pos = code.len();
        patch_rel32(code, skip_chan, skip_chan_pos)?;
    }

    // 4. Unmap private guarded stack if mapped (`[r15 + SC_STACK_BASE_OFF] != 0`).
    emit_load_reg_r15(code, REG_RDI, SC_STACK_BASE_OFF);
    code.extend_from_slice(&[0x48, 0x85, 0xFF]); // test rdi, rdi
    code.extend_from_slice(&[0x0F, 0x84, 0, 0, 0, 0]); // jz skip_stack
    let skip_stack = code.len() - 4;
    emit_movabs_reg(code, REG_RSI, stack_total_bytes);
    emit_sc_sys_munmap(code);
    let skip_stack_pos = code.len();
    patch_rel32(code, skip_stack, skip_stack_pos)?;

    // 5. Unmap `r15` metadata page(s) (`[r15 + SC_META_BYTES_OFF]`).
    code.extend_from_slice(&[0x4C, 0x89, 0xFF]); // mov rdi, r15
    emit_load_reg_r15(code, REG_RSI, SC_META_BYTES_OFF);
    emit_sc_sys_munmap(code);

    // 6. Populate `rul_abi_result_t`, restore host stack/regs, `ret`.
    if is_win64_target() {
        // Microsoft Win64 ABI: write `{ status: r12d, reserved: 0, bits: r13 }` into `[saved_sret]`
        // at `[rsp + 176]`, restore `XMM6..XMM15` from `[rsp + 200..360)` and all 8 Win64 non-volatile
        // GPRs, and return `rax = saved_sret`.
        emit_load_gpr_rsp(code, REG_RAX, 176); // rax = sret
        code.extend_from_slice(&[0x44, 0x89, 0x20]); // mov dword ptr [rax + 0], r12d
        code.extend_from_slice(&[0xC7, 0x40, 0x04, 0, 0, 0, 0]); // mov dword ptr [rax + 4], 0
        code.extend_from_slice(&[0x4C, 0x89, 0x68, 0x08]); // mov qword ptr [rax + 8], r13
        crate::aot_windows::emit_win64_restore_xmm6_15(code, 200);
        code.extend_from_slice(&[0x48, 0x81, 0xC4, 0x78, 0x01, 0x00, 0x00]); // add rsp, 376
        code.extend_from_slice(&[
            0x41, 0x5F, 0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0x5E, 0x5F, 0x5D, 0x5B, 0xC3,
        ]);
    } else {
        code.extend_from_slice(&[0x44, 0x89, 0xE0]); // mov eax, r12d (zero-extends to rax -> reserved=0)
        code.extend_from_slice(&[0x4C, 0x89, 0xEA]); // mov rdx, r13
        code.extend_from_slice(&[0x48, 0x81, 0xC4, 0xC8, 0x00, 0x00, 0x00]); // add rsp, 200
        code.extend_from_slice(&[
            0x41, 0x5F, 0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0x5D, 0x5B, 0xC3,
        ]);
    }
    Ok(epilogue_off)
}

/// Emits one position-independent System V AMD64 C-ABI export stub for `exp`.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "complete C-ABI prologue, argument validation, isolated context setup, call, and return stub"
)]
fn emit_sc_shared_export_stub(
    code: &mut Vec<u8>,
    exp: &ExportSymbol,
    regions: &[Option<AotRegionDecl>; MAX_REGION_SLOTS],
    tables: &AotDispatchTables,
    needs_path_scratch: bool,
    needs_vfd_table: bool,
    stack_total_bytes: u64,
    trap_landing_off: usize,
    epilogue_off: usize,
    patches: &mut AotPatchLists,
) -> Result<(), AotError> {
    // 1. Save host callee-saved registers and allocate 16-byte-aligned host stack frame (`rsp % 16 == 0`).
    let is_windows = is_win64_target();
    if is_windows {
        // Microsoft Win64 ABI: push all 8 non-volatile GPRs (64B) + sub rsp, 376 (8+64+376=448=28*16).
        // [rsp + 0..32)   Rul scalar args; [rsp + 32..176) CallerBuf*; [rsp + 176] saved hidden sret (RCX);
        // [rsp + 200..360) saved XMM6..XMM15 (160B). Caller stack args w=4..6 live at [rsp + 480..496].
        code.extend_from_slice(&[
            0x53, 0x55, 0x57, 0x56, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57,
        ]);
        code.extend_from_slice(&[0x48, 0x81, 0xEC, 0x78, 0x01, 0x00, 0x00]); // sub rsp, 376
        emit_store_rsp_gpr(code, 176, REG_RCX); // save hidden sret pointer (slot 0)
        crate::aot_windows::emit_win64_save_xmm6_15(code, 200);
    } else {
        code.extend_from_slice(&[0x53, 0x55, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57]);
        code.extend_from_slice(&[0x48, 0x81, 0xEC, 0xC8, 0x00, 0x00, 0x00]); // sub rsp, 200
    }

    // 2. Spill all incoming C-ABI arguments onto the host stack before any scratch work.
    let c_arity = usize::from(exp.c_arity);
    let mut int_idx: usize = 0;
    let mut fp_idx: usize = 0;
    let mut scalar_count: usize = 0;
    let mut buf_specs: Vec<(usize, AotRegionDecl)> = Vec::with_capacity(MAX_C_EXPORT_ARITY);
    let mut pinned_mask: u64 = 0;

    for (c_idx, (&p, &slot_u8)) in exp
        .params
        .iter()
        .zip(exp.bound_slots.iter())
        .take(c_arity)
        .enumerate()
    {
        if is_windows {
            // Microsoft Win64 positional slots shifted by +1 (w = 0 is hidden sret in RCX):
            // w = 1 -> RDX/XMM1, w = 2 -> R8/XMM2, w = 3 -> R9/XMM3, w >= 4 -> [rsp + 440 + 8 + w*8] = [rsp + 448 + w*8]?
            // Check: entry_rsp = rsp + 64 + 376 = rsp + 440. [entry_rsp + 8 + 32 + (w-4)*8] = [rsp + 480 + (w-4)*8].
            let w = c_idx + 1;
            match p {
                ExportParamKind::I64 => {
                    let disp = i32::try_from(scalar_count.saturating_mul(8)).unwrap_or(0);
                    match w {
                        1 => emit_store_rsp_gpr(code, disp, REG_RDX),
                        2 => emit_store_rsp_gpr(code, disp, REG_R8),
                        3 => emit_store_rsp_gpr(code, disp, REG_R9),
                        _ => {
                            let stack_off = 480 + i32::try_from(w - 4).unwrap_or(0) * 8;
                            emit_load_gpr_rsp(code, REG_RAX, stack_off);
                            emit_store_rsp_gpr(code, disp, REG_RAX);
                        }
                    }
                    scalar_count += 1;
                }
                ExportParamKind::F64 => {
                    let disp = i32::try_from(scalar_count.saturating_mul(8)).unwrap_or(0);
                    match w {
                        1 => emit_store_rsp_xmm(code, disp, 1),
                        2 => emit_store_rsp_xmm(code, disp, 2),
                        3 => emit_store_rsp_xmm(code, disp, 3),
                        _ => {
                            let stack_off = 480 + i32::try_from(w - 4).unwrap_or(0) * 8;
                            emit_load_gpr_rsp(code, REG_RAX, stack_off);
                            emit_store_rsp_gpr(code, disp, REG_RAX);
                        }
                    }
                    scalar_count += 1;
                }
                ExportParamKind::CallerBufRo | ExportParamKind::CallerBufMut => {
                    let slot = usize::from(slot_u8);
                    let decl =
                        regions
                            .get(slot)
                            .and_then(|r| *r)
                            .ok_or(AotError::UnsupportedGraph(
                                "C export references undeclared region",
                            ))?;
                    let buf_idx = buf_specs.len();
                    let disp = i32::try_from(32usize.saturating_add(buf_idx.saturating_mul(8)))
                        .unwrap_or(32);
                    match w {
                        1 => emit_store_rsp_gpr(code, disp, REG_RDX),
                        2 => emit_store_rsp_gpr(code, disp, REG_R8),
                        3 => emit_store_rsp_gpr(code, disp, REG_R9),
                        _ => {
                            let stack_off = 480 + i32::try_from(w - 4).unwrap_or(0) * 8;
                            emit_load_gpr_rsp(code, REG_RAX, stack_off);
                            emit_store_rsp_gpr(code, disp, REG_RAX);
                        }
                    }
                    buf_specs.push((slot, decl));
                    pinned_mask |= 1u64 << slot;
                }
            }
            continue;
        }
        match p {
            ExportParamKind::I64 => {
                let gpr =
                    SYSV_INT_ARG_GPRS
                        .get(int_idx)
                        .copied()
                        .ok_or(AotError::UnsupportedGraph(
                            "C export int arg register overflow",
                        ))?;
                int_idx += 1;
                let disp = i32::try_from(scalar_count.saturating_mul(8)).unwrap_or(0);
                emit_store_rsp_gpr(code, disp, gpr);
                scalar_count += 1;
            }
            ExportParamKind::F64 => {
                let xmm = u8::try_from(fp_idx).map_err(|_e| {
                    AotError::UnsupportedGraph("C export fp arg register overflow")
                })?;
                fp_idx += 1;
                let disp = i32::try_from(scalar_count.saturating_mul(8)).unwrap_or(0);
                emit_store_rsp_xmm(code, disp, xmm);
                scalar_count += 1;
            }
            ExportParamKind::CallerBufRo | ExportParamKind::CallerBufMut => {
                let gpr =
                    SYSV_INT_ARG_GPRS
                        .get(int_idx)
                        .copied()
                        .ok_or(AotError::UnsupportedGraph(
                            "C export buf arg register overflow",
                        ))?;
                int_idx += 1;
                let slot = usize::from(slot_u8);
                let decl = regions
                    .get(slot)
                    .and_then(|r| *r)
                    .ok_or(AotError::UnsupportedGraph(
                        "C export references undeclared region",
                    ))?;
                let buf_idx = buf_specs.len();
                let disp =
                    i32::try_from(32usize.saturating_add(buf_idx.saturating_mul(8))).unwrap_or(32);
                emit_store_rsp_gpr(code, disp, gpr);
                buf_specs.push((slot, decl));
                pinned_mask |= 1u64 << slot;
            }
        }
    }

    // 3. Validate all CallerBuf* descriptors BEFORE performing any `mmap` syscall!
    let mut fail_null_patches: Vec<usize> = Vec::new();
    let mut fail_bad_ptr_patches: Vec<usize> = Vec::new();
    let mut fail_bounds_patches: Vec<usize> = Vec::new();
    let mut fail_overlap_patches: Vec<usize> = Vec::new();

    for (b_idx, &(_slot, decl)) in buf_specs.iter().enumerate() {
        let desc_disp = i32::try_from(32 + b_idx * 8).unwrap_or(32);
        let ptr_disp = i32::try_from(80 + b_idx * 8).unwrap_or(80);
        let len_disp = i32::try_from(128 + b_idx * 8).unwrap_or(128);
        let elem_bytes = decl.elem.region_elem_bytes();

        // rax = desc_ptr; if rax == 0 -> -1
        emit_load_gpr_rsp(code, REG_RAX, desc_disp);
        code.extend_from_slice(&[0x48, 0x85, 0xC0, 0x0F, 0x84, 0, 0, 0, 0]);
        fail_null_patches.push(code.len() - 4);

        // rcx = desc->ptr; rdx = desc->byte_len
        code.extend_from_slice(&[0x48, 0x8B, 0x08]); // mov rcx, [rax]
        code.extend_from_slice(&[0x48, 0x8B, 0x50, 0x08]); // mov rdx, [rax + 8]
        emit_store_rsp_gpr(code, ptr_disp, REG_RCX);
        emit_store_rsp_gpr(code, len_disp, REG_RDX);

        // if byte_len == 0 -> skip ptr/align/overflow checks
        code.extend_from_slice(&[0x48, 0x85, 0xD2, 0x0F, 0x84, 0, 0, 0, 0]);
        let skip_ptr_patch = code.len() - 4;
        // ptr == 0 -> -2
        code.extend_from_slice(&[0x48, 0x85, 0xC9, 0x0F, 0x84, 0, 0, 0, 0]);
        fail_bad_ptr_patches.push(code.len() - 4);
        if elem_bytes == 8 {
            // (ptr & 7) != 0 -> -2
            code.extend_from_slice(&[0xF6, 0xC1, 0x07, 0x0F, 0x85, 0, 0, 0, 0]);
            fail_bad_ptr_patches.push(code.len() - 4);
        }
        // ptr + byte_len overflow (CF=1) -> -2
        code.extend_from_slice(&[0x49, 0x89, 0xC8]); // mov r8, rcx
        code.extend_from_slice(&[0x49, 0x01, 0xD0]); // add r8, rdx
        code.extend_from_slice(&[0x0F, 0x82, 0, 0, 0, 0]); // jc fail_bad_ptr
        fail_bad_ptr_patches.push(code.len() - 4);

        let skip_ptr_pos = code.len();
        patch_rel32(code, skip_ptr_patch, skip_ptr_pos)?;

        if elem_bytes == 8 {
            // (byte_len & 7) != 0 -> -3
            code.extend_from_slice(&[0xF6, 0xC2, 0x07, 0x0F, 0x85, 0, 0, 0, 0]);
            fail_bounds_patches.push(code.len() - 4);
            // rdx = elem_len = byte_len >> 3
            code.extend_from_slice(&[0x48, 0xC1, 0xEA, 0x03]);
        }
        if decl.min_len > 0 {
            emit_movabs_reg(code, REG_R8, decl.min_len);
            code.extend_from_slice(&[0x4C, 0x39, 0xC2, 0x0F, 0x82, 0, 0, 0, 0]); // cmp rdx, r8; jb fail_bounds
            fail_bounds_patches.push(code.len() - 4);
        }
        emit_movabs_reg(code, REG_R8, decl.max_len);
        code.extend_from_slice(&[0x4C, 0x39, 0xC2, 0x0F, 0x87, 0, 0, 0, 0]); // cmp rdx, r8; ja fail_bounds
        fail_bounds_patches.push(code.len() - 4);
    }

    // Pairwise non-overlap check across all active buffer parameters (`byte_len > 0`).
    for i in 0..buf_specs.len() {
        for j in (i + 1)..buf_specs.len() {
            let len_i_disp = i32::try_from(128 + i * 8).unwrap_or(128);
            let len_j_disp = i32::try_from(128 + j * 8).unwrap_or(128);
            let ptr_i_disp = i32::try_from(80 + i * 8).unwrap_or(80);
            let ptr_j_disp = i32::try_from(80 + j * 8).unwrap_or(80);

            emit_load_gpr_rsp(code, REG_R8, len_i_disp);
            code.extend_from_slice(&[0x4D, 0x85, 0xC0, 0x0F, 0x84, 0, 0, 0, 0]); // test r8, r8; jz pair_ok
            let ok_1 = code.len() - 4;
            emit_load_gpr_rsp(code, REG_R9, len_j_disp);
            code.extend_from_slice(&[0x4D, 0x85, 0xC9, 0x0F, 0x84, 0, 0, 0, 0]); // test r9, r9; jz pair_ok
            let ok_2 = code.len() - 4;
            emit_load_gpr_rsp(code, REG_RAX, ptr_i_disp);
            emit_load_gpr_rsp(code, REG_RCX, ptr_j_disp);
            code.extend_from_slice(&[0x49, 0x89, 0xC2, 0x4D, 0x01, 0xC2]); // mov r10, rax; add r10, r8 (end_i)
            code.extend_from_slice(&[0x49, 0x89, 0xCB, 0x4D, 0x01, 0xCB]); // mov r11, rcx; add r11, r9 (end_j)
            code.extend_from_slice(&[0x4C, 0x39, 0xD8, 0x0F, 0x83, 0, 0, 0, 0]); // cmp rax, r11; jae pair_ok
            let ok_3 = code.len() - 4;
            code.extend_from_slice(&[0x4C, 0x39, 0xD1, 0x0F, 0x83, 0, 0, 0, 0]); // cmp rcx, r10; jae pair_ok
            let ok_4 = code.len() - 4;
            code.extend_from_slice(&[0xE9, 0, 0, 0, 0]); // jmp fail_overlap
            fail_overlap_patches.push(code.len() - 4);

            let pair_ok_pos = code.len();
            patch_rel32(code, ok_1, pair_ok_pos)?;
            patch_rel32(code, ok_2, pair_ok_pos)?;
            patch_rel32(code, ok_3, pair_ok_pos)?;
            patch_rel32(code, ok_4, pair_ok_pos)?;
        }
    }

    // 4. Map isolated `r15` metadata page(s) (before `r15` is valid, OOM returns 74 directly on host stack!).
    let r15_len: u32 = if is_windows {
        if needs_vfd_table {
            crate::aot_windows::WIN_META_BYTES_VFD
        } else if needs_path_scratch {
            crate::aot_windows::WIN_META_BYTES_PATH
        } else {
            crate::aot_windows::WIN_META_BYTES_BASE
        }
    } else if needs_vfd_table {
        16384
    } else if needs_path_scratch {
        8192
    } else {
        4096
    };
    let fail_r15_oom_patch = if is_windows {
        code.extend_from_slice(&[0x31, 0xC9]); // NULL
        code.push(0xBA); // mov edx, r15_len
        code.extend_from_slice(&r15_len.to_le_bytes());
        code.extend_from_slice(&[0x41, 0xB8]);
        code.extend_from_slice(&crate::aot_windows::WIN_MEM_COMMIT_RESERVE.to_le_bytes());
        code.extend_from_slice(&[0x41, 0xB9]);
        code.extend_from_slice(&crate::aot_windows::WIN_PAGE_READWRITE.to_le_bytes());
        win64_call_iat(code, crate::aot_windows::WinImportKind::VirtualAlloc);
        code.extend_from_slice(&[0x48, 0x85, 0xC0, 0x0F, 0x84, 0, 0, 0, 0]);
        code.len() - 4
    } else {
        code.push(0xBE); // mov esi, r15_len
        code.extend_from_slice(&r15_len.to_le_bytes());
        code.extend_from_slice(&[0x31, 0xFF]); // xor edi, edi
        code.extend_from_slice(&[0xBA, 0x03, 0x00, 0x00, 0x00]); // mov edx, 3 (PROT_READ|PROT_WRITE)
        code.extend_from_slice(&[0x41, 0xBA, 0x22, 0x00, 0x00, 0x00]); // mov r10d, 0x22 (MAP_PRIVATE|MAP_ANON)
        code.extend_from_slice(&[0x49, 0xC7, 0xC0, 0xFF, 0xFF, 0xFF, 0xFF]); // mov r8, -1
        code.extend_from_slice(&[0x45, 0x31, 0xC9]); // xor r9d, r9d
        code.extend_from_slice(&[0xB8, 0x09, 0x00, 0x00, 0x00, 0x0F, 0x05]); // SYS_mmap
        code.extend_from_slice(&[0x48, 0x3D, 0x01, 0xF0, 0xFF, 0xFF, 0x0F, 0x83, 0, 0, 0, 0]); // cmp rax, -4095; jae fail_oom_74
        code.len() - 4
    };

    code.extend_from_slice(&[0x49, 0x89, 0xC7]); // mov r15, rax
    emit_movabs_reg(code, REG_RAX, u64::from(r15_len));
    emit_store_r15_reg(code, REG_RAX, SC_META_BYTES_OFF);
    code.extend_from_slice(&[0x48, 0x89, 0xE0]); // mov rax, rsp
    emit_store_r15_reg(code, REG_RAX, SC_LANDING_SP_OFF);
    if is_windows {
        emit_win64_save_teb_stack_bounds(code);
    }
    emit_lea_r15_disp(code, REG_RAX, SC_SHARED_ZERO_ARGC_OFF);
    emit_store_r15_reg(code, REG_RAX, SC_INIT_RSP_OFF);
    code.extend_from_slice(&[0x48, 0x8D, 0x05, 0, 0, 0, 0]); // lea rax, [rip + trap_landing_off]
    let landing_ip_patch = code.len() - 4;
    patch_rel32(code, landing_ip_patch, trap_landing_off)?;
    emit_store_r15_reg(code, REG_RAX, SC_LANDING_IP_OFF);
    emit_movabs_reg(code, REG_RAX, pinned_mask);
    emit_store_r15_reg(code, REG_RAX, SC_CALLER_PINNED_MASK_OFF);
    if needs_vfd_table {
        let vfd_off = if is_windows {
            crate::aot_windows::WIN_VFD_TABLE_OFF
        } else {
            SC_VFD_TABLE_OFF
        };
        emit_lea_r15_disp(code, REG_RAX, vfd_off);
        emit_store_r15_reg(code, REG_RAX, SC_VFD_BASE_OFF);
    }

    // 5. Map private guarded execution stack (`8 * MAX_STACK_UNITS + 4096`) + bottom guard page.
    emit_movabs_reg(code, REG_RSI, stack_total_bytes);
    emit_sc_sys_mmap_anon(code);
    emit_store_r15_reg(code, REG_RAX, SC_STACK_BASE_OFF);
    code.extend_from_slice(&[0x48, 0x89, 0xC7]); // mov rdi, rax
    if is_windows {
        win64_call_helper(
            code,
            crate::aot_windows_rt::WinHelperStubKind::ProtectGuardPage,
        );
        code.extend_from_slice(&[0x85, 0xC0, 0x75, 0x0C]);
        emit_sys_exit(code, AOT_EXIT_REGION_OOM as u32);
    } else {
        code.extend_from_slice(&[0xBE, 0x00, 0x10, 0x00, 0x00]); // mov esi, 4096
        code.extend_from_slice(&[0x31, 0xD2]); // xor edx, edx (PROT_NONE)
        code.extend_from_slice(&[0xB8, 0x0A, 0x00, 0x00, 0x00, 0x0F, 0x05]); // SYS_mprotect
        code.extend_from_slice(&[0x48, 0x3D, 0x01, 0xF0, 0xFF, 0xFF, 0x72, 0x0C]);
        emit_sys_exit(code, AOT_EXIT_REGION_OOM as u32);
    }

    // 6. Pre-map unbound `Plain` regions with `min_len > 0` (e.g. linked stdlib internal buffers) and channel arena.
    for (slot, decl_opt) in regions.iter().enumerate() {
        let Some(decl) = *decl_opt else {
            continue;
        };
        if ((pinned_mask >> slot) & 1) != 0 {
            continue;
        }
        if decl.role == RegionRole::Plain && decl.min_len > 0 {
            let elem_bytes = decl.elem.region_elem_bytes() as u64;
            let cap_bytes = align_up_4096(decl.min_len.saturating_mul(elem_bytes));
            emit_movabs_reg(code, REG_RSI, cap_bytes);
            emit_sc_sys_mmap_anon(code);
            emit_store_r15_reg(code, REG_RAX, sc_region_off(slot, 0));
            emit_movabs_reg(code, REG_RAX, decl.min_len);
            emit_store_r15_reg(code, REG_RAX, sc_region_off(slot, 8));
            emit_movabs_reg(code, REG_RAX, cap_bytes);
            emit_store_r15_reg(code, REG_RAX, sc_region_off(slot, 16));
        }
    }
    if tables.total_chan_bytes > 0 {
        emit_sc_chan_startup(
            code,
            &tables.chans,
            tables.task_table_offset,
            tables.has_task_table,
            tables.total_chan_bytes,
        )?;
    }

    // 7. Install validated CallerBuf* slices `[ptr, elem_len, byte_len]` into `[r15 + slot * 32]`.
    for (b_idx, &(slot, decl)) in buf_specs.iter().enumerate() {
        let ptr_disp = i32::try_from(80 + b_idx * 8).unwrap_or(80);
        let len_disp = i32::try_from(128 + b_idx * 8).unwrap_or(128);
        emit_load_gpr_rsp(code, REG_RAX, ptr_disp);
        emit_store_r15_reg(code, REG_RAX, sc_region_off(slot, 0));
        emit_load_gpr_rsp(code, REG_RDX, len_disp);
        emit_store_r15_reg(code, REG_RDX, sc_region_off(slot, 16));
        if decl.elem.region_elem_bytes() == 8 {
            code.extend_from_slice(&[0x48, 0xC1, 0xEA, 0x03]); // shr rdx, 3
        }
        emit_store_r15_reg(code, REG_RDX, sc_region_off(slot, 8));
    }

    // 8. Load Rul scalar parameters into `SC_ARG_GPRS = [rdi, rsi, rdx, rcx]` BEFORE switching `rsp`!
    for s_idx in 0..scalar_count {
        if let Some(&dst_gpr) = SC_ARG_GPRS.get(s_idx) {
            let disp = i32::try_from(s_idx * 8).unwrap_or(0);
            emit_load_gpr_rsp(code, dst_gpr, disp);
        }
    }

    // 9. Switch to private guarded stack, initialize `r14` budget, and `call exp.func_id`.
    emit_load_reg_r15(code, REG_R12, SC_STACK_BASE_OFF);
    if is_windows {
        emit_win64_set_teb_stack_bounds_from_r12(code, stack_total_bytes);
    }
    emit_movabs_reg(code, REG_RAX, stack_total_bytes);
    code.extend_from_slice(&[0x49, 0x01, 0xC4]); // add r12, rax
    code.extend_from_slice(&[0x4C, 0x89, 0xE4]); // mov rsp, r12
    code.extend_from_slice(&[0x48, 0x89, 0xE5]); // mov rbp, rsp
    let init_budget = (u64::from(MAX_CALL_DEPTH) << 22) | u64::from(MAX_STACK_UNITS);
    emit_movabs_reg(code, REG_R14, init_budget);

    code.extend_from_slice(&[0xE8, 0, 0, 0, 0]); // call rel32 exp.func_id
    patches
        .call_patches
        .push((code.len() - 4, usize::from(exp.func_id)));

    // 10. Normal return: pack return bits into `rdx`, `edi = 0`, jump to `epilogue_off`.
    match exp.ret {
        ExportRetKind::Void => {
            code.extend_from_slice(&[0x31, 0xD2]); // xor edx, edx
        }
        ExportRetKind::I64 | ExportRetKind::F64 => {
            code.extend_from_slice(&[0x48, 0x89, 0xC2]); // mov rdx, rax
        }
    }
    code.extend_from_slice(&[0x31, 0xFF]); // xor edi, edi
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    let ok_epilogue_patch = code.len() - 4;
    patch_rel32(code, ok_epilogue_patch, epilogue_off)?;

    // 11. Cold host-stack early-exit blocks (zero `mmap` syscalls to clean up!).
    let emit_early_err = |code: &mut Vec<u8>,
                          patches_list: &[usize],
                          status: i32|
     -> Result<(), AotError> {
        if patches_list.is_empty() {
            return Ok(());
        }
        let target = code.len();
        for &p in patches_list {
            patch_rel32(code, p, target)?;
        }
        #[expect(
            clippy::cast_sign_loss,
            reason = "32-bit two's-complement status zero-extended into 64-bit rax clears reserved=0"
        )]
        let status_u32 = status as u32;
        if is_windows {
            emit_load_gpr_rsp(code, REG_RAX, 176); // rax = saved sret
            code.extend_from_slice(&[0xC7, 0x00]); // mov dword ptr [rax], status_u32
            code.extend_from_slice(&status_u32.to_le_bytes());
            code.extend_from_slice(&[0xC7, 0x40, 0x04, 0, 0, 0, 0]); // reserved = 0
            code.extend_from_slice(&[0x48, 0xC7, 0x40, 0x08, 0, 0, 0, 0]); // bits = 0
            crate::aot_windows::emit_win64_restore_xmm6_15(code, 200);
            code.extend_from_slice(&[0x48, 0x81, 0xC4, 0x78, 0x01, 0x00, 0x00]); // add rsp, 376
            code.extend_from_slice(&[
                0x41, 0x5F, 0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0x5E, 0x5F, 0x5D, 0x5B, 0xC3,
            ]);
        } else {
            code.push(0xB8); // mov eax, status_u32
            code.extend_from_slice(&status_u32.to_le_bytes());
            code.extend_from_slice(&[0x31, 0xD2]); // xor edx, edx
            code.extend_from_slice(&[0x48, 0x81, 0xC4, 0xC8, 0x00, 0x00, 0x00]); // add rsp, 200
            code.extend_from_slice(&[
                0x41, 0x5F, 0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0x5D, 0x5B, 0xC3,
            ]);
        }
        Ok(())
    };
    emit_early_err(code, &fail_null_patches, RUL_ABI_ERR_NULL_DESC)?;
    emit_early_err(code, &fail_bad_ptr_patches, RUL_ABI_ERR_BAD_PTR)?;
    emit_early_err(code, &fail_bounds_patches, RUL_ABI_ERR_BOUNDS)?;
    emit_early_err(code, &fail_overlap_patches, RUL_ABI_ERR_OVERLAP)?;
    emit_early_err(code, &[fail_r15_oom_patch], AOT_EXIT_REGION_OOM)?;

    Ok(())
}

/// Appends the page-aligned RW `.dynamic` + `.got` segment, patches `.rela.dyn` GOT offsets and
/// `.text` `call [rip + got_disp32]` sites, and writes `Elf64_Ehdr` + dynamic `Elf64_Phdr`s.
fn finalize_dynamic_elf64(
    elf: &mut Vec<u8>,
    prep: &DynamicElfPrep,
    text_end_offset: usize,
    rodata_segment: Option<(u64, u64)>,
    got_patches: &[(usize, u16)],
) -> Result<(), AotError> {
    let rw_file_offset = usize::try_from(align_up_4096(elf.len() as u64))
        .map_err(|_e| AotError::UnsupportedGraph("dynamic RW segment offset overflow"))?;
    elf.resize(rw_file_offset, 0);
    let rw_vaddr = ELF_BASE_VADDR.saturating_add(rw_file_offset as u64);

    // 1. `.dynamic` table
    let dyn_start = elf.len();
    for &lib_off in &prep.lib_str_offs {
        push_elf64_dyn(elf, 1, lib_off); // DT_NEEDED = 1
    }
    push_elf64_dyn(elf, 4, ELF_BASE_VADDR.saturating_add(prep.hash_off as u64)); // DT_HASH = 4
    push_elf64_dyn(
        elf,
        5,
        ELF_BASE_VADDR.saturating_add(prep.dynstr_off as u64),
    ); // DT_STRTAB = 5
    push_elf64_dyn(
        elf,
        6,
        ELF_BASE_VADDR.saturating_add(prep.dynsym_off as u64),
    ); // DT_SYMTAB = 6
    push_elf64_dyn(elf, 10, prep.dynstr_sz as u64); // DT_STRSZ = 10
    push_elf64_dyn(elf, 11, 24); // DT_SYMENT = 11
    if prep.rela_count > 0 {
        push_elf64_dyn(elf, 7, ELF_BASE_VADDR.saturating_add(prep.rela_off as u64)); // DT_RELA = 7
        push_elf64_dyn(elf, 8, (prep.rela_count.saturating_mul(24)) as u64); // DT_RELASZ = 8
        push_elf64_dyn(elf, 9, 24); // DT_RELAENT = 9
    }
    push_elf64_dyn(elf, 0, 0); // DT_NULL = 0
    let dyn_bytes = elf.len().saturating_sub(dyn_start);

    // 2. `.got` (`M * 8` zeroed bytes; populated by `ld-linux-x86-64.so.2` via `R_X86_64_GLOB_DAT`)
    let got_file_offset = elf.len();
    let got_vaddr = ELF_BASE_VADDR.saturating_add(got_file_offset as u64);
    elf.resize(
        got_file_offset.saturating_add(prep.rela_count.saturating_mul(8)),
        0,
    );
    let rw_total_bytes = elf.len().saturating_sub(rw_file_offset);

    // 3. Patch `.rela.dyn` `r_offset` entries to point to each `.got` slot's virtual address.
    for k in 0..prep.rela_count {
        let entry_off = prep.rela_off.saturating_add(k.saturating_mul(24));
        let slot_vaddr = got_vaddr.saturating_add((k.saturating_mul(8)) as u64);
        let dst = elf
            .get_mut(entry_off..entry_off.saturating_add(8))
            .ok_or(AotError::UnsupportedGraph(".rela.dyn patch out of bounds"))?;
        dst.copy_from_slice(&slot_vaddr.to_le_bytes());
    }

    // 4. Patch all `call qword ptr [rip + disp32]` sites in `.text` to their `.got[ffi_id]` slot.
    for &(patch_pos, ffi_id) in got_patches {
        let idx = usize::from(ffi_id);
        if idx >= prep.rela_count {
            return Err(AotError::UnsupportedGraph("GOT patch ffi_id out of range"));
        }
        let target_pos = got_file_offset.saturating_add(idx.saturating_mul(8));
        patch_rel32(elf, patch_pos, target_pos)?;
    }

    // 5. Write `Elf64_Ehdr` + dynamic `Elf64_Phdr`s into `elf[..hdr_len]`.
    let hdr_len =
        ELF_EHDR_SIZE.saturating_add(usize::from(prep.phnum).saturating_mul(ELF_PHDR_SIZE));
    let mut hdr = Vec::with_capacity(hdr_len);
    let entry_vaddr = ELF_BASE_VADDR.saturating_add(prep.code_offset as u64);
    hdr.extend_from_slice(&[
        0x7F, b'E', b'L', b'F', // Magic
        2,    // EI_CLASS = ELFCLASS64
        1,    // EI_DATA = ELFDATA2LSB
        1,    // EI_VERSION = EV_CURRENT
        0,    // EI_OSABI = ELFOSABI_NONE
        0, 0, 0, 0, 0, 0, 0, 0, // EI_PAD
    ]);
    hdr.extend_from_slice(&2u16.to_le_bytes()); // e_type = ET_EXEC (2)
    hdr.extend_from_slice(&0x3Eu16.to_le_bytes()); // e_machine = EM_X86_64 (62)
    hdr.extend_from_slice(&1u32.to_le_bytes()); // e_version = EV_CURRENT (1)
    hdr.extend_from_slice(&entry_vaddr.to_le_bytes()); // e_entry
    hdr.extend_from_slice(&(ELF_EHDR_SIZE as u64).to_le_bytes()); // e_phoff = 64
    hdr.extend_from_slice(&0u64.to_le_bytes()); // e_shoff = 0
    hdr.extend_from_slice(&0u32.to_le_bytes()); // e_flags = 0
    hdr.extend_from_slice(&(ELF_EHDR_SIZE as u16).to_le_bytes()); // e_ehsize = 64
    hdr.extend_from_slice(&(ELF_PHDR_SIZE as u16).to_le_bytes()); // e_phentsize = 56
    hdr.extend_from_slice(&prep.phnum.to_le_bytes()); // e_phnum
    hdr.extend_from_slice(&0u16.to_le_bytes()); // e_shentsize = 0
    hdr.extend_from_slice(&0u16.to_le_bytes()); // e_shnum = 0
    hdr.extend_from_slice(&0u16.to_le_bytes()); // e_shstrndx = 0

    let phdr_table_bytes = (usize::from(prep.phnum).saturating_mul(ELF_PHDR_SIZE)) as u64;
    // Phdr 0: PT_PHDR (6)
    push_elf64_phdr(
        &mut hdr,
        Elf64PhdrSpec {
            p_type: 6,
            p_flags: 4,
            p_offset: ELF_EHDR_SIZE as u64,
            p_vaddr: ELF_BASE_VADDR.saturating_add(ELF_EHDR_SIZE as u64),
            p_filesz: phdr_table_bytes,
            p_memsz: phdr_table_bytes,
            p_align: 8,
        },
    );
    // Phdr 1: PT_INTERP (3)
    push_elf64_phdr(
        &mut hdr,
        Elf64PhdrSpec {
            p_type: 3,
            p_flags: 4,
            p_offset: prep.interp_off as u64,
            p_vaddr: ELF_BASE_VADDR.saturating_add(prep.interp_off as u64),
            p_filesz: ELF_INTERP_PATH.len() as u64,
            p_memsz: ELF_INTERP_PATH.len() as u64,
            p_align: 1,
        },
    );
    // Phdr 2: PT_LOAD RX (headers + .interp + dynamic tables + .text)
    push_elf64_phdr(
        &mut hdr,
        Elf64PhdrSpec {
            p_type: 1,
            p_flags: 5,
            p_offset: 0,
            p_vaddr: ELF_BASE_VADDR,
            p_filesz: text_end_offset as u64,
            p_memsz: text_end_offset as u64,
            p_align: 0x1000,
        },
    );
    // Optional Phdr 3: PT_LOAD R (const_data)
    if let Some((rodata_offset, rodata_len)) = rodata_segment {
        push_elf64_phdr(
            &mut hdr,
            Elf64PhdrSpec {
                p_type: 1,
                p_flags: 4,
                p_offset: rodata_offset,
                p_vaddr: ELF_BASE_VADDR.saturating_add(rodata_offset),
                p_filesz: rodata_len,
                p_memsz: rodata_len,
                p_align: 0x1000,
            },
        );
    }
    // PT_LOAD RW (.dynamic + .got)
    push_elf64_phdr(
        &mut hdr,
        Elf64PhdrSpec {
            p_type: 1,
            p_flags: 6,
            p_offset: rw_file_offset as u64,
            p_vaddr: rw_vaddr,
            p_filesz: rw_total_bytes as u64,
            p_memsz: rw_total_bytes as u64,
            p_align: 0x1000,
        },
    );
    // PT_DYNAMIC (2)
    push_elf64_phdr(
        &mut hdr,
        Elf64PhdrSpec {
            p_type: 2,
            p_flags: 6,
            p_offset: rw_file_offset as u64,
            p_vaddr: rw_vaddr,
            p_filesz: dyn_bytes as u64,
            p_memsz: dyn_bytes as u64,
            p_align: 8,
        },
    );
    // PT_GNU_STACK (0x6474_E551), non-executable RW stack
    push_elf64_phdr(
        &mut hdr,
        Elf64PhdrSpec {
            p_type: 0x6474_E551,
            p_flags: 6,
            p_offset: 0,
            p_vaddr: 0,
            p_filesz: 0,
            p_memsz: 0,
            p_align: 16,
        },
    );

    let dst = elf
        .get_mut(..hdr_len)
        .ok_or(AotError::UnsupportedGraph("dynamic ELF header slice OOB"))?;
    dst.copy_from_slice(&hdr);
    Ok(())
}

/// Emits bounds- and NUL-checked `FfiBuf` lowering into `REG_RAX` (the raw C pointer or `0` for
/// the explicit `off == -1 && len == 0` `NULL` sentinel on `PtrRo`/`PtrMut`).
///
/// Only clobbers caller-saved registers (`rax, rdi, rsi, rdx, rcx, r11`); preserves all Rul
/// callee-saved registers (`rbx, rbp, r12, r13, r14, r15, r8, r9, r10`).
fn emit_sc_ffi_buf(
    out: &mut Vec<u8>,
    slot: usize,
    elem: ElemType,
    mode: FfiBufMode,
    off_home: ScHome,
    len_home: ScHome,
    spill_base_slot: u32,
) -> Result<(), AotError> {
    // Stage `off` into `[r15 + SC_SYS_ARG0_OFF]`, then load `len` -> `rsi` and `off` -> `rdi`
    // so arbitrary source homes (`Gpr(RSI)`/`Gpr(RDI)`/etc.) never alias.
    emit_load_home_into_gpr(out, REG_RAX, off_home, spill_base_slot);
    emit_store_r15_reg(out, REG_RAX, SC_SYS_ARG0_OFF);
    emit_load_home_into_gpr(out, REG_RSI, len_home, spill_base_slot);
    emit_load_reg_r15(out, REG_RDI, SC_SYS_ARG0_OFF);

    let mut trap_patches: Vec<usize> = Vec::new();
    let mut done_patches: Vec<usize> = Vec::new();

    if mode != FfiBufMode::PtrNul {
        // Explicit C NULL sentinel: `off == -1 && len == 0` -> `rax = 0`.
        out.extend_from_slice(&[0x48, 0x83, 0xFF, 0xFF]); // cmp rdi, -1
        out.extend_from_slice(&[0x0F, 0x85, 0, 0, 0, 0]); // jne not_null
        let not_null_patch = out.len() - 4;
        out.extend_from_slice(&[0x48, 0x85, 0xF6]); // test rsi, rsi
        out.extend_from_slice(&[0x0F, 0x85, 0, 0, 0, 0]); // jne trap_71
        trap_patches.push(out.len() - 4);
        out.extend_from_slice(&[0x31, 0xC0]); // xor eax, eax
        out.extend_from_slice(&[0xE9, 0, 0, 0, 0]); // jmp done
        done_patches.push(out.len() - 4);
        let not_null_pos = out.len();
        patch_rel32(out, not_null_patch, not_null_pos)?;
    }

    // Require `off >= 0` and `len >= 0`.
    out.extend_from_slice(&[0x48, 0x85, 0xFF, 0x0F, 0x88, 0, 0, 0, 0]); // test rdi, rdi; js trap_71
    trap_patches.push(out.len() - 4);
    out.extend_from_slice(&[0x48, 0x85, 0xF6, 0x0F, 0x88, 0, 0, 0, 0]); // test rsi, rsi; js trap_71
    trap_patches.push(out.len() - 4);

    // Load `rcx = region.base`, `rdx = region.len` (element count).
    let off_base = sc_region_off(slot, 0);
    let off_len = sc_region_off(slot, 8);
    emit_load_reg_r15(out, REG_RCX, off_base);
    emit_load_reg_r15(out, REG_RDX, off_len);

    // Check `off + len` does not overflow u64 and `off + len <= region.len`.
    emit_mov_gpr_gpr(out, REG_R11, REG_RDI);
    emit_alu64_rr(out, 0x03, REG_R11, REG_RSI); // add r11, rsi
    out.extend_from_slice(&[0x0F, 0x82, 0, 0, 0, 0]); // jc trap_71
    trap_patches.push(out.len() - 4);
    emit_alu64_rr(out, 0x3B, REG_R11, REG_RDX); // cmp r11, rdx
    out.extend_from_slice(&[0x0F, 0x87, 0, 0, 0, 0]); // ja trap_71
    trap_patches.push(out.len() - 4);

    if mode == FfiBufMode::PtrNul {
        // PtrNul requires `len >= 1`, `region[off + len - 1] == 0`, and no interior NUL in `region[off .. off + len - 1]`.
        out.extend_from_slice(&[0x48, 0x85, 0xF6, 0x0F, 0x84, 0, 0, 0, 0]); // test rsi, rsi; jz trap_71
        trap_patches.push(out.len() - 4);
        // rdx = base + off (slice start)
        emit_mov_gpr_gpr(out, REG_RDX, REG_RCX);
        emit_alu64_rr(out, 0x03, REG_RDX, REG_RDI);
        // r11 = len - 1
        emit_lea_reg_disp(out, REG_R11, REG_RSI, -1);
        // cmp byte ptr [rdx + r11], 0; jne trap_71
        out.extend_from_slice(&[0x42, 0x80, 0x3C, 0x1A, 0x00, 0x0F, 0x85, 0, 0, 0, 0]);
        trap_patches.push(out.len() - 4);
        // Check interior bytes [rdx + 0 .. r11) != 0
        out.extend_from_slice(&[0x31, 0xC9]); // xor ecx, ecx
        let loop_pos = out.len();
        emit_alu64_rr(out, 0x3B, REG_RCX, REG_R11); // cmp rcx, r11
        out.extend_from_slice(&[0x0F, 0x83, 0, 0, 0, 0]); // jae ptr_nul_ok
        let ok_patch = out.len() - 4;
        // cmp byte ptr [rdx + rcx], 0; je trap_71
        out.extend_from_slice(&[0x80, 0x3C, 0x0A, 0x00, 0x0F, 0x84, 0, 0, 0, 0]);
        trap_patches.push(out.len() - 4);
        out.extend_from_slice(&[0x48, 0xFF, 0xC1, 0xE9, 0, 0, 0, 0]); // inc rcx; jmp loop_pos
        let back_patch = out.len() - 4;
        patch_rel32(out, back_patch, loop_pos)?;
        let ok_pos = out.len();
        patch_rel32(out, ok_patch, ok_pos)?;
        emit_mov_gpr_gpr(out, REG_RAX, REG_RDX);
        out.extend_from_slice(&[0xE9, 0, 0, 0, 0]); // jmp done
        done_patches.push(out.len() - 4);
    } else {
        // Non-NULL slice for PtrRo / PtrMut. If base == 0 (only possible when len == 0 && region.len == 0),
        // return a valid mapped non-NULL 8-byte-aligned address (`r15 + SC_SCRATCH_IO_OFF`) so C never sees NULL.
        out.extend_from_slice(&[0x48, 0x85, 0xC9, 0x0F, 0x85, 0, 0, 0, 0]); // test rcx, rcx; jnz has_base
        let has_base_patch = out.len() - 4;
        emit_lea_r15_disp(out, REG_RAX, SC_SCRATCH_IO_OFF);
        out.extend_from_slice(&[0xE9, 0, 0, 0, 0]); // jmp done
        done_patches.push(out.len() - 4);

        let has_base_pos = out.len();
        patch_rel32(out, has_base_patch, has_base_pos)?;
        if elem.region_elem_bytes() == 8 {
            emit_shift64_ri(out, 4, REG_RDI, 3); // shl rdi, 3
        }
        emit_mov_gpr_gpr(out, REG_RAX, REG_RCX);
        emit_alu64_rr(out, 0x03, REG_RAX, REG_RDI); // rax = base + off * elem_bytes
        out.extend_from_slice(&[0xE9, 0, 0, 0, 0]); // jmp done
        done_patches.push(out.len() - 4);
    }

    let trap_pos = out.len();
    for p in trap_patches {
        patch_rel32(out, p, trap_pos)?;
    }
    emit_sys_exit(out, AOT_EXIT_GATHER_OOB as u32);

    let done_pos = out.len();
    for p in done_patches {
        patch_rel32(out, p, done_pos)?;
    }
    Ok(())
}

/// Emits a System V AMD64 C ABI indirect GOT call (`call qword ptr [rip + got_disp32]`) for `FfiCall`,
/// preserving Rul's `r8`/`r9`/`r10` (caller-saved in SysV C ABI, callee-saved in Rul), aligning `rsp` to
/// 16 bytes prior to `call`, and setting `eax` to the number of `xmm` float arguments for variadic C functions.
fn emit_sc_ffi_call(
    out: &mut Vec<u8>,
    ffi_id: u16,
    imp: &crate::bytecode::FfiImport,
    ffi_meta: &FfiMetadata,
    arg_homes: &[Option<ScHome>; 6],
    spill_base_slot: u32,
    patches: &mut AotPatchLists,
) -> Result<(), AotError> {
    // 1. Preserve Rul callee-saved GPRs that are caller-saved under System V AMD64 (`r8, r9, r10`).
    //    (`rbx, rbp, r12, r13, r14, r15` are already callee-saved under System V AMD64!)
    emit_store_r15_reg(out, REG_R8, SC_R15_SAVE_OFF + 24);
    emit_store_r15_reg(out, REG_R9, SC_R15_SAVE_OFF + 32);
    emit_store_r15_reg(out, REG_R10, SC_R15_SAVE_OFF + 40);

    // 2. Stage all 0..arity argument bit patterns into `[r15 + SC_SYS_ARG0_OFF + i*8]`.
    let arity = usize::from(imp.arity);
    for i in 0..arity {
        let h = arg_homes
            .get(i)
            .copied()
            .flatten()
            .ok_or(AotError::UnsupportedGraph("FfiCall missing argument home"))?;
        let slot_off =
            SC_SYS_ARG0_OFF.saturating_add(i32::try_from(i).unwrap_or(0).saturating_mul(8));
        emit_load_home_into_gpr(out, REG_RAX, h, spill_base_slot);
        emit_store_r15_reg(out, REG_RAX, slot_off);
    }

    // 3. Populate platform C-ABI argument registers and align stack.
    if is_win64_target() {
        if crate::aot_windows::ffi_import_targets_sqlite3_dll(ffi_meta, imp) {
            win64_call_helper(
                out,
                crate::aot_windows_rt::WinHelperStubKind::EnsureSqliteInit,
            );
        }
        // Microsoft Win64 x64 ABI: 16-byte aligned RSP + 32-byte shadow space + stack slots [rsp+32], [rsp+40]
        // + saved orig_rsp at [rsp+48] (`sub rsp, 64`).
        emit_mov_gpr_gpr(out, REG_R11, REG_RSP);
        out.extend_from_slice(&[0x48, 0x83, 0xE4, 0xF0]); // and rsp, -16
        out.extend_from_slice(&[0x48, 0x83, 0xEC, 0x40]); // sub rsp, 64
        out.extend_from_slice(&[0x4C, 0x89, 0x5C, 0x24, 0x30]); // mov [rsp + 48], r11
        if arity >= 5 {
            emit_load_reg_r15(out, REG_RAX, SC_SYS_ARG0_OFF + 32);
            emit_store_rsp_gpr(out, 32, REG_RAX);
        }
        if arity >= 6 {
            emit_load_reg_r15(out, REG_RAX, SC_SYS_ARG0_OFF + 40);
            emit_store_rsp_gpr(out, 40, REG_RAX);
        }
        const WIN64_GPRS: [u8; 4] = [REG_RCX, REG_RDX, REG_R8, REG_R9];
        for i in 0..arity.min(4) {
            let slot_off =
                SC_SYS_ARG0_OFF.saturating_add(i32::try_from(i).unwrap_or(0).saturating_mul(8));
            let param = imp
                .params
                .get(i)
                .copied()
                .ok_or(AotError::UnsupportedGraph(
                    "FfiCall param index out of bounds",
                ))?;
            if let Some(&gpr) = WIN64_GPRS.get(i) {
                emit_load_reg_r15(out, gpr, slot_off);
                if param == FfiParamKind::F64 {
                    emit_movq_xmm_gpr(out, u8::try_from(i).unwrap_or(0), gpr);
                }
            }
        }
        out.extend_from_slice(&[0xFF, 0x15, 0, 0, 0, 0]); // call qword ptr [rip + iat_disp32]
        patches.got_patches.push((out.len() - 4, ffi_id));
        out.extend_from_slice(&[0x48, 0x8B, 0x64, 0x24, 0x30]); // mov rsp, [rsp + 48]

        emit_load_reg_r15(out, REG_R8, SC_R15_SAVE_OFF + 24);
        emit_load_reg_r15(out, REG_R9, SC_R15_SAVE_OFF + 32);
        emit_load_reg_r15(out, REG_R10, SC_R15_SAVE_OFF + 40);
        return Ok(());
    }

    // System V AMD64 integer (`rdi..r9`) and SSE (`xmm0..xmm5`) argument registers.
    let mut int_idx = 0usize;
    let mut fp_idx = 0u8;
    for i in 0..arity {
        let param = imp
            .params
            .get(i)
            .copied()
            .ok_or(AotError::UnsupportedGraph(
                "FfiCall param index out of bounds",
            ))?;
        let slot_off =
            SC_SYS_ARG0_OFF.saturating_add(i32::try_from(i).unwrap_or(0).saturating_mul(8));
        if param == FfiParamKind::F64 {
            emit_load_reg_r15(out, REG_RAX, slot_off);
            emit_movq_xmm_gpr(out, fp_idx, REG_RAX);
            fp_idx = fp_idx.saturating_add(1);
        } else {
            let dst_reg = SYSV_INT_ARG_GPRS
                .get(int_idx)
                .copied()
                .ok_or(AotError::UnsupportedGraph("FfiCall integer arg overflow"))?;
            emit_load_reg_r15(out, dst_reg, slot_off);
            int_idx = int_idx.saturating_add(1);
        }
    }

    // 4. System V AMD64 variadic ABI: `al` holds the count of vector (`xmm`) arguments passed.
    if fp_idx == 0 {
        out.extend_from_slice(&[0x31, 0xC0]); // xor eax, eax
    } else {
        out.extend_from_slice(&[0xB8, fp_idx, 0x00, 0x00, 0x00]); // mov eax, fp_idx
    }

    // 5. Align `rsp` to 16 bytes before `call`, saving original `rsp` at `[rsp]`, then restore via `pop rsp`.
    emit_mov_gpr_gpr(out, REG_R11, REG_RSP);
    out.extend_from_slice(&[0x48, 0x83, 0xE4, 0xF0]); // and rsp, -16
    out.extend_from_slice(&[0x48, 0x83, 0xEC, 0x08]); // sub rsp, 8
    emit_push_gpr(out, REG_R11); // rsp % 16 == 0, [rsp] = orig_rsp
    out.extend_from_slice(&[0xFF, 0x15, 0, 0, 0, 0]); // call qword ptr [rip + got_disp32]
    patches.got_patches.push((out.len() - 4, ffi_id));
    out.push(0x5C); // pop rsp (restores exact original rsp without modifying rax/xmm0)

    // 6. Restore Rul's `r8, r9, r10` without modifying `rax` or `xmm0`.
    emit_load_reg_r15(out, REG_R8, SC_R15_SAVE_OFF + 24);
    emit_load_reg_r15(out, REG_R9, SC_R15_SAVE_OFF + 32);
    emit_load_reg_r15(out, REG_R10, SC_R15_SAVE_OFF + 40);
    Ok(())
}

/// Compiles an out-of-process dynamic `ELF64` FFI bridge worker for [`AotTarget::host()`].
///
/// # Errors
/// Returns [`AotError`] if `ffi_meta` exceeds ELF64 encoding limits.
pub(crate) fn compile_ffi_bridge_worker_elf64(ffi_meta: &FfiMetadata) -> Result<Vec<u8>, AotError> {
    compile_ffi_bridge_worker_elf64_for_target(ffi_meta, AotTarget::host())
}

/// Compiles an out-of-process dynamic `ELF64` FFI bridge worker for `target`.
///
/// # Errors
/// Returns [`AotError`] if `ffi_meta` exceeds ELF64 encoding limits.
pub(crate) fn compile_ffi_bridge_worker_elf64_for_target(
    ffi_meta: &FfiMetadata,
    target: AotTarget,
) -> Result<Vec<u8>, AotError> {
    match target {
        AotTarget::X86_64Linux => compile_x86_64_ffi_bridge_worker_elf64(ffi_meta),
        AotTarget::X86_64Windows => {
            crate::aot_windows::compile_windows_x86_64_ffi_bridge_worker_pe64(ffi_meta)
        }
        AotTarget::AArch64Linux | AotTarget::AArch64Macos => {
            crate::aot_aarch64::compile_aarch64_ffi_bridge_worker_elf64(ffi_meta, target)
        }
    }
}

/// Compiles a standalone dynamically linked `x86_64` `ELF64` FFI bridge worker executable for `Tier 0`
/// from `ffi_meta`.
///
/// The worker communicates over `stdin` (`fd 0`) -> `stdout` (`fd 1`) using a framed binary protocol:
/// - Request: 64-byte header `[ffi_id: u16][arg_kinds: [u8; 6]][arg_vals: [u64; 6]][reserved: u64]`
///   followed by `arg_vals[i]` raw bytes for each arg with `arg_kinds[i] in {2 (PtrRo/PtrNul), 3 (PtrMut)}`.
///   `arg_kinds[i] == 0` passes `arg_vals[i]` directly (scalar or `0` for explicit `NULL`);
///   `arg_kinds[i] == 1` passes a valid 8-byte-aligned non-NULL dummy address for empty slices (`len == 0`).
///   Clean EOF at header byte 0 or `ffi_id == 0xFFFF` exits cleanly with status `0`.
/// - Response: `[raw_ret_bits: u64]` followed by `arg_vals[i]` updated bytes for each arg with `arg_kinds[i] == 3`.
///
/// # Errors
/// Returns [`AotError`] if `ffi_meta` exceeds ELF64 encoding limits.
#[expect(
    clippy::too_many_lines,
    reason = "self-contained x86_64 ELF64 FFI bridge worker with framed pipe I/O and GOT dispatch"
)]
fn compile_x86_64_ffi_bridge_worker_elf64(ffi_meta: &FfiMetadata) -> Result<Vec<u8>, AotError> {
    let (effective_ffi_meta, pt_create_id, pt_detach_id) =
        build_pthread_augmented_ffi_meta(ffi_meta, true)?;
    let prep = prepare_dynamic_elf64_prefix(&effective_ffi_meta, false)?;
    let mut code = Vec::with_capacity(prep.code_offset + 1536 + ffi_meta.imports.len() * 64);
    code.extend_from_slice(&prep.prefix_bytes);

    let import_count = ffi_meta.imports.len();
    let mut read_exact_calls: Vec<usize> = Vec::new();
    let mut write_all_calls: Vec<usize> = Vec::new();
    let mut err_exit_patches: Vec<usize> = Vec::new();
    let mut conn_cleanup_patches: Vec<usize> = Vec::new();
    let mut got_patches: Vec<(usize, u16)> = Vec::new();

    // _start: save initial `argc/argv` stack pointer in `rbx`, align `rsp` to 16 bytes,
    // map 4096-byte server state page into `r15`, bind/listen on AF_UNIX `argv[1]`,
    // signal `'R'` on stdout, and spawn one detached `pthread` per accepted client connection.
    code.extend_from_slice(&[0x48, 0x89, 0xE3]); // mov rbx, rsp
    code.extend_from_slice(&[0x48, 0x83, 0xE4, 0xF0]); // and rsp, -16
    code.extend_from_slice(&[0xBE, 0x00, 0x10, 0x00, 0x00]); // mov esi, 4096
    emit_sc_sys_mmap_anon(&mut code);
    code.extend_from_slice(&[0x49, 0x89, 0xC7]); // mov r15, rax

    // Require argc >= 2 (`argv[1]` = AF_UNIX socket path).
    code.extend_from_slice(&[0x48, 0x83, 0x3B, 0x02, 0x0F, 0x82, 0, 0, 0, 0]); // cmp qword [rbx], 2; jb err_exit
    err_exit_patches.push(code.len() - 4);

    // Populate `struct sockaddr_un` at `[r15 + 0..110]` (`sun_family = AF_UNIX = 1`).
    code.extend_from_slice(&[0x66, 0x41, 0xC7, 0x07, 0x01, 0x00]); // mov word ptr [r15], 1
    code.extend_from_slice(&[0x48, 0x8B, 0x73, 0x10]); // mov rsi, [rbx + 16] (argv[1])
    code.extend_from_slice(&[0x31, 0xC9]); // xor ecx, ecx
    let copy_path_loop = code.len();
    code.extend_from_slice(&[0x0F, 0xB6, 0x04, 0x0E]); // movzx eax, byte ptr [rsi + rcx]
    code.extend_from_slice(&[0x41, 0x88, 0x44, 0x0F, 0x02]); // mov byte ptr [r15 + rcx + 2], al
    code.extend_from_slice(&[0x84, 0xC0, 0x0F, 0x84, 0, 0, 0, 0]); // test al, al; jz copy_path_done
    let copy_done_patch = code.len() - 4;
    code.extend_from_slice(&[0x48, 0xFF, 0xC1]); // inc rcx
    code.extend_from_slice(&[0x48, 0x83, 0xF9, 107, 0x0F, 0x83, 0, 0, 0, 0]); // cmp rcx, 107; jae err_exit
    err_exit_patches.push(code.len() - 4);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    let copy_back_patch = code.len() - 4;
    patch_rel32(&mut code, copy_back_patch, copy_path_loop)?;

    let copy_done_pos = code.len();
    patch_rel32(&mut code, copy_done_patch, copy_done_pos)?;
    code.extend_from_slice(&[0x48, 0x85, 0xC9, 0x0F, 0x84, 0, 0, 0, 0]); // test rcx, rcx; jz err_exit
    err_exit_patches.push(code.len() - 4);
    code.extend_from_slice(&[0x4C, 0x8D, 0x61, 0x03]); // lea r12, [rcx + 3] (addrlen = 2 + len + 1)

    // SYS_socket(AF_UNIX=1, SOCK_STREAM=1, 0) -> r13 = listen_fd.
    code.extend_from_slice(&[0xBF, 0x01, 0x00, 0x00, 0x00]); // mov edi, 1
    code.extend_from_slice(&[0xBE, 0x01, 0x00, 0x00, 0x00]); // mov esi, 1
    code.extend_from_slice(&[0x31, 0xD2]); // xor edx, edx
    code.extend_from_slice(&[0xB8, 0x29, 0x00, 0x00, 0x00, 0x0F, 0x05]); // mov eax, 41 (SYS_socket); syscall
    code.extend_from_slice(&[0x48, 0x85, 0xC0, 0x0F, 0x88, 0, 0, 0, 0]); // test rax, rax; js err_exit
    err_exit_patches.push(code.len() - 4);
    emit_mov_gpr_gpr(&mut code, REG_R13, REG_RAX);

    // SYS_bind(r13, r15, r12).
    emit_mov_gpr_gpr(&mut code, REG_RDI, REG_R13);
    emit_mov_gpr_gpr(&mut code, REG_RSI, REG_R15);
    emit_mov_gpr_gpr(&mut code, REG_RDX, REG_R12);
    code.extend_from_slice(&[0xB8, 0x31, 0x00, 0x00, 0x00, 0x0F, 0x05]); // mov eax, 49 (SYS_bind); syscall
    code.extend_from_slice(&[0x48, 0x85, 0xC0, 0x0F, 0x88, 0, 0, 0, 0]);
    err_exit_patches.push(code.len() - 4);

    // SYS_listen(r13, 128).
    emit_mov_gpr_gpr(&mut code, REG_RDI, REG_R13);
    code.extend_from_slice(&[0xBE, 0x80, 0x00, 0x00, 0x00]); // mov esi, 128
    code.extend_from_slice(&[0xB8, 0x32, 0x00, 0x00, 0x00, 0x0F, 0x05]); // mov eax, 50 (SYS_listen); syscall
    code.extend_from_slice(&[0x48, 0x85, 0xC0, 0x0F, 0x88, 0, 0, 0, 0]);
    err_exit_patches.push(code.len() - 4);

    // Signal readiness to parent Rust host by writing `'R'` (`0x52`) to stdout (fd 1).
    code.extend_from_slice(&[0x41, 0xC6, 0x87, 0x90, 0x00, 0x00, 0x00, 0x52]); // mov byte [r15 + 144], 'R'
    let ready_loop = code.len();
    code.extend_from_slice(&[0xBF, 0x01, 0x00, 0x00, 0x00]); // mov edi, 1
    emit_lea_r15_disp(&mut code, REG_RSI, 144);
    code.extend_from_slice(&[0xBA, 0x01, 0x00, 0x00, 0x00]); // mov edx, 1
    code.extend_from_slice(&[0xB8, 0x01, 0x00, 0x00, 0x00, 0x0F, 0x05]); // SYS_write
    code.extend_from_slice(&[0x48, 0x83, 0xF8, 0xFC, 0x0F, 0x84, 0, 0, 0, 0]); // -EINTR
    let ready_eintr = code.len() - 4;
    patch_rel32(&mut code, ready_eintr, ready_loop)?;
    code.extend_from_slice(&[0x48, 0x83, 0xF8, 0x01, 0x0F, 0x85, 0, 0, 0, 0]);
    err_exit_patches.push(code.len() - 4);

    // Accept loop: spawn one persistent detached pthread per connected Tier 0 thread.
    let accept_loop = code.len();
    emit_mov_gpr_gpr(&mut code, REG_RDI, REG_R13);
    code.extend_from_slice(&[0x31, 0xF6, 0x31, 0xD2, 0x45, 0x31, 0xD2]); // rsi=0, rdx=0, r10=0
    code.extend_from_slice(&[0xB8, 0x20, 0x01, 0x00, 0x00, 0x0F, 0x05]); // mov eax, 288 (SYS_accept4); syscall
    code.extend_from_slice(&[0x48, 0x83, 0xF8, 0xFC, 0x0F, 0x84, 0, 0, 0, 0]); // cmp rax, -4; je accept_loop
    let acc_eintr = code.len() - 4;
    patch_rel32(&mut code, acc_eintr, accept_loop)?;
    code.extend_from_slice(&[0x48, 0x85, 0xC0, 0x0F, 0x88, 0, 0, 0, 0]); // js err_exit
    err_exit_patches.push(code.len() - 4);
    emit_mov_gpr_gpr(&mut code, REG_R14, REG_RAX); // r14 = conn_fd

    // pthread_create(&[r15 + 136], NULL, conn_thread_fn, (void*)conn_fd) (`rsp % 16 == 0`).
    emit_lea_r15_disp(&mut code, REG_RDI, 136);
    code.extend_from_slice(&[0x31, 0xF6]); // xor esi, esi
    code.extend_from_slice(&[0x48, 0x8D, 0x15, 0, 0, 0, 0]); // lea rdx, [rip + conn_thread_fn]
    let conn_fn_lea_patch = code.len() - 4;
    emit_mov_gpr_gpr(&mut code, REG_RCX, REG_R14);
    code.extend_from_slice(&[0x31, 0xC0]); // xor eax, eax
    code.extend_from_slice(&[0xFF, 0x15, 0, 0, 0, 0]); // call [rip + got_pthread_create]
    got_patches.push((code.len() - 4, pt_create_id));
    code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x85, 0, 0, 0, 0]); // test eax, eax; jnz pt_spawn_fail
    let pt_spawn_fail_patch = code.len() - 4;

    // pthread_detach([r15 + 136]).
    emit_load_reg_r15(&mut code, REG_RDI, 136);
    code.extend_from_slice(&[0x31, 0xC0]);
    code.extend_from_slice(&[0xFF, 0x15, 0, 0, 0, 0]); // call [rip + got_pthread_detach]
    got_patches.push((code.len() - 4, pt_detach_id));
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]); // jmp accept_loop
    let acc_back1 = code.len() - 4;
    patch_rel32(&mut code, acc_back1, accept_loop)?;

    let pt_spawn_fail_pos = code.len();
    patch_rel32(&mut code, pt_spawn_fail_patch, pt_spawn_fail_pos)?;
    emit_mov_gpr_gpr(&mut code, REG_RDI, REG_R14);
    code.extend_from_slice(&[0xB8, 0x03, 0x00, 0x00, 0x00, 0x0F, 0x05]); // SYS_close(conn_fd)
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]); // jmp accept_loop
    let acc_back2 = code.len() - 4;
    patch_rel32(&mut code, acc_back2, accept_loop)?;

    // Per-connection worker thread: `void *conn_thread_fn(void *conn_fd_arg)`.
    while (code.len() & 15) != 0 {
        code.push(0x90);
    }
    let conn_fn_pos = code.len();
    patch_rel32(&mut code, conn_fn_lea_patch, conn_fn_pos)?;
    // Save SysV callee-saved GPRs and keep `rsp % 16 == 0`.
    code.extend_from_slice(&[0x53, 0x55, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57]);
    code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x08]); // sub rsp, 8
    emit_mov_gpr_gpr(&mut code, REG_RBX, REG_RDI); // rbx = conn_fd
    code.extend_from_slice(&[0xBE, 0x00, 0x10, 0x00, 0x00]); // mov esi, 4096
    emit_sc_sys_mmap_anon(&mut code);
    code.extend_from_slice(&[0x49, 0x89, 0xC7]); // mov r15, rax
    emit_store_r15_reg(&mut code, REG_RBX, 224); // [r15 + 224] = conn_fd

    // main_loop:
    let main_loop_pos = code.len();
    // 1. Read 64-byte request header into [r15 + 0..64].
    emit_mov_gpr_gpr(&mut code, REG_RDI, REG_R15);
    code.extend_from_slice(&[0xBE, 64, 0x00, 0x00, 0x00]); // mov esi, 64
    code.extend_from_slice(&[0xE8, 0, 0, 0, 0]); // call read_exact
    read_exact_calls.push(code.len() - 4);
    // If rax != 1 (clean EOF or socket error) -> exit this thread cleanly.
    code.extend_from_slice(&[0x48, 0x83, 0xF8, 0x01, 0x0F, 0x85, 0, 0, 0, 0]); // cmp rax, 1; jne conn_cleanup
    conn_cleanup_patches.push(code.len() - 4);

    // 2. Decode r12 = u16 [r15 + 0] (ffi_id).
    code.extend_from_slice(&[0x41, 0x0F, 0xB7, 0x07]); // movzx eax, word ptr [r15]
    emit_mov_gpr_gpr(&mut code, REG_R12, REG_RAX);
    // If ffi_id == 0xFFFF -> clean process-wide shutdown exit(0).
    code.extend_from_slice(&[0x49, 0x81, 0xFC, 0xFF, 0xFF, 0x00, 0x00]); // cmp r12, 0xFFFF
    code.extend_from_slice(&[0x0F, 0x85, 0, 0, 0, 0]); // jne not_shutdown
    let not_shutdown_patch = code.len() - 4;
    emit_sys_exit(&mut code, 0);
    let not_shutdown_pos = code.len();
    patch_rel32(&mut code, not_shutdown_patch, not_shutdown_pos)?;

    // Check r12 < import_count, else exit(79).
    let import_count_u64 = u64::try_from(import_count).unwrap_or(0);
    emit_mov_gpr_imm64(&mut code, REG_RAX, import_count_u64);
    emit_alu64_rr(&mut code, 0x3B, REG_R12, REG_RAX); // cmp r12, import_count
    code.extend_from_slice(&[0x0F, 0x83, 0, 0, 0, 0]); // jae err_exit
    err_exit_patches.push(code.len() - 4);

    // 3. Prepare 6 arguments (`r13 = 0..6`): resolve scalars/NULL, empty ptr, or read payloads into per-thread cached mmap buffers.
    code.extend_from_slice(&[0x45, 0x31, 0xED]); // xor r13d, r13d
    let arg_loop_pos = code.len();
    code.extend_from_slice(&[0x49, 0x83, 0xFD, 6, 0x0F, 0x83, 0, 0, 0, 0]); // cmp r13, 6; jae arg_loop_done
    let arg_loop_done_patch = code.len() - 4;

    code.extend_from_slice(&[0x43, 0x0F, 0xB6, 0x44, 0x2F, 0x02]);
    code.extend_from_slice(&[0x4B, 0x8B, 0x5C, 0xEF, 0x08]);

    // Case 0: scalar or NULL -> resolved_args[r13] = rbx
    code.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x85, 0, 0, 0, 0]);
    let not_kind0_patch = code.len() - 4;
    code.extend_from_slice(&[0x4B, 0x89, 0x5C, 0xEF, 0x40]);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    let next_arg_patch0 = code.len() - 4;

    // Case 1: non-NULL empty slice -> resolved_args[r13] = r15 + 216 (&dummy_empty)
    let not_kind0_pos = code.len();
    patch_rel32(&mut code, not_kind0_patch, not_kind0_pos)?;
    code.extend_from_slice(&[0x83, 0xF8, 1, 0x0F, 0x85, 0, 0, 0, 0]);
    let kind_buf_patch = code.len() - 4;
    emit_lea_r15_disp(&mut code, REG_RAX, 216);
    code.extend_from_slice(&[0x4B, 0x89, 0x44, 0xEF, 0x40]);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    let next_arg_patch1 = code.len() - 4;

    // Case 2 or 3: buffer payload of `rbx` bytes -> ensure per-thread cached mmap slot `buf_slots[r13]` has cap >= rbx.
    let kind_buf_pos = code.len();
    patch_rel32(&mut code, kind_buf_patch, kind_buf_pos)?;
    emit_mov_gpr_gpr(&mut code, REG_R14, REG_R13);
    emit_shift64_ri(&mut code, 4, REG_R14, 4);
    emit_alu64_rr(&mut code, 0x03, REG_R14, REG_R15);
    emit_alu64_ri(&mut code, 0, REG_R14, 112);
    code.extend_from_slice(&[0x49, 0x8B, 0x3E]);
    code.extend_from_slice(&[0x49, 0x8B, 0x76, 0x08]);
    emit_alu64_rr(&mut code, 0x3B, REG_RBX, REG_RSI);
    code.extend_from_slice(&[0x0F, 0x86, 0, 0, 0, 0]);
    let reuse_buf_patch = code.len() - 4;

    code.extend_from_slice(&[0x48, 0x85, 0xF6, 0x0F, 0x84, 0, 0, 0, 0]);
    let skip_unmap_patch = code.len() - 4;
    emit_sc_sys_munmap(&mut code);
    code.extend_from_slice(&[0x31, 0xC0]); // xor eax, eax
    code.extend_from_slice(&[0x49, 0x89, 0x06]); // mov qword ptr [r14], rax
    code.extend_from_slice(&[0x49, 0x89, 0x46, 0x08]); // mov qword ptr [r14 + 8], rax
    let skip_unmap_pos = code.len();
    patch_rel32(&mut code, skip_unmap_patch, skip_unmap_pos)?;

    emit_mov_gpr_gpr(&mut code, REG_RSI, REG_RBX);
    code.extend_from_slice(&[0x48, 0x81, 0xC6, 0xFF, 0x0F, 0x00, 0x00]);
    code.extend_from_slice(&[0x0F, 0x82, 0, 0, 0, 0]);
    conn_cleanup_patches.push(code.len() - 4);
    code.extend_from_slice(&[0x48, 0x81, 0xE6, 0x00, 0xF0, 0xFF, 0xFF]);
    code.extend_from_slice(&[0x48, 0x85, 0xF6, 0x0F, 0x84, 0, 0, 0, 0]);
    conn_cleanup_patches.push(code.len() - 4);
    code.extend_from_slice(&[0x49, 0x89, 0x76, 0x08]);
    emit_sc_sys_mmap_anon(&mut code);
    code.extend_from_slice(&[0x49, 0x89, 0x06]);
    emit_mov_gpr_gpr(&mut code, REG_RDI, REG_RAX);

    let reuse_buf_pos = code.len();
    patch_rel32(&mut code, reuse_buf_patch, reuse_buf_pos)?;
    code.extend_from_slice(&[0x4B, 0x89, 0x7C, 0xEF, 0x40]);
    emit_mov_gpr_gpr(&mut code, REG_RSI, REG_RBX);
    code.extend_from_slice(&[0xE8, 0, 0, 0, 0]);
    read_exact_calls.push(code.len() - 4);
    code.extend_from_slice(&[0x48, 0x83, 0xF8, 0x01, 0x0F, 0x85, 0, 0, 0, 0]);
    conn_cleanup_patches.push(code.len() - 4);

    let next_arg_pos = code.len();
    patch_rel32(&mut code, next_arg_patch0, next_arg_pos)?;
    patch_rel32(&mut code, next_arg_patch1, next_arg_pos)?;
    code.extend_from_slice(&[0x49, 0xFF, 0xC5, 0xE9, 0, 0, 0, 0]);
    let arg_back_patch = code.len() - 4;
    patch_rel32(&mut code, arg_back_patch, arg_loop_pos)?;

    let arg_loop_done_pos = code.len();
    patch_rel32(&mut code, arg_loop_done_patch, arg_loop_done_pos)?;

    // 4. Dispatch C call via PC-relative stub table (`r12 = ffi_id`).
    code.extend_from_slice(&[0x48, 0x8D, 0x0D, 0, 0, 0, 0]);
    let table_lea_patch = code.len() - 4;
    code.extend_from_slice(&[0x4A, 0x63, 0x14, 0xA1]);
    emit_alu64_rr(&mut code, 0x03, REG_RCX, REG_RDX);
    code.extend_from_slice(&[0xFF, 0xD1]);

    // 5. Write 8-byte response return value at [r15 + 208].
    emit_store_r15_reg(&mut code, REG_RAX, 208);
    emit_lea_r15_disp(&mut code, REG_RDI, 208);
    code.extend_from_slice(&[0xBE, 8, 0x00, 0x00, 0x00]);
    code.extend_from_slice(&[0xE8, 0, 0, 0, 0]);
    write_all_calls.push(code.len() - 4);
    code.extend_from_slice(&[0x48, 0x85, 0xC0, 0x0F, 0x84, 0, 0, 0, 0]);
    conn_cleanup_patches.push(code.len() - 4);

    // 6. Write back updated bytes for every arg with `arg_kinds[r13] == 3` (non-empty PtrMut).
    code.extend_from_slice(&[0x45, 0x31, 0xED]);
    let wb_loop_pos = code.len();
    code.extend_from_slice(&[0x49, 0x83, 0xFD, 6, 0x0F, 0x83, 0, 0, 0, 0]);
    let wb_done_patch = code.len() - 4;
    code.extend_from_slice(&[0x43, 0x0F, 0xB6, 0x44, 0x2F, 0x02]);
    code.extend_from_slice(&[0x83, 0xF8, 3, 0x0F, 0x85, 0, 0, 0, 0]);
    let wb_next_patch = code.len() - 4;
    code.extend_from_slice(&[0x4B, 0x8B, 0x7C, 0xEF, 0x40]);
    code.extend_from_slice(&[0x4B, 0x8B, 0x74, 0xEF, 0x08]);
    code.extend_from_slice(&[0xE8, 0, 0, 0, 0]);
    write_all_calls.push(code.len() - 4);
    code.extend_from_slice(&[0x48, 0x85, 0xC0, 0x0F, 0x84, 0, 0, 0, 0]);
    conn_cleanup_patches.push(code.len() - 4);
    let wb_next_pos = code.len();
    patch_rel32(&mut code, wb_next_patch, wb_next_pos)?;
    code.extend_from_slice(&[0x49, 0xFF, 0xC5, 0xE9, 0, 0, 0, 0]);
    let wb_back_patch = code.len() - 4;
    patch_rel32(&mut code, wb_back_patch, wb_loop_pos)?;

    let wb_done_pos = code.len();
    patch_rel32(&mut code, wb_done_patch, wb_done_pos)?;
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    let main_back_patch = code.len() - 4;
    patch_rel32(&mut code, main_back_patch, main_loop_pos)?;

    // Per-connection clean exit: unmap cached arg buffers, close conn_fd, unmap state page, return NULL.
    let conn_cleanup_pos = code.len();
    for p in conn_cleanup_patches {
        patch_rel32(&mut code, p, conn_cleanup_pos)?;
    }
    code.extend_from_slice(&[0x45, 0x31, 0xED]); // xor r13d, r13d
    let cl_loop = code.len();
    code.extend_from_slice(&[0x49, 0x83, 0xFD, 6, 0x0F, 0x83, 0, 0, 0, 0]);
    let cl_done = code.len() - 4;
    emit_mov_gpr_gpr(&mut code, REG_R14, REG_R13);
    emit_shift64_ri(&mut code, 4, REG_R14, 4);
    emit_alu64_rr(&mut code, 0x03, REG_R14, REG_R15);
    emit_alu64_ri(&mut code, 0, REG_R14, 112);
    code.extend_from_slice(&[0x49, 0x8B, 0x76, 0x08]); // mov rsi, [r14 + 8]
    code.extend_from_slice(&[0x48, 0x85, 0xF6, 0x0F, 0x84, 0, 0, 0, 0]);
    let cl_skip = code.len() - 4;
    code.extend_from_slice(&[0x49, 0x8B, 0x3E]); // mov rdi, [r14]
    emit_sc_sys_munmap(&mut code);
    let cl_skip_pos = code.len();
    patch_rel32(&mut code, cl_skip, cl_skip_pos)?;
    code.extend_from_slice(&[0x49, 0xFF, 0xC5, 0xE9, 0, 0, 0, 0]);
    let cl_back = code.len() - 4;
    patch_rel32(&mut code, cl_back, cl_loop)?;

    let cl_done_pos = code.len();
    patch_rel32(&mut code, cl_done, cl_done_pos)?;
    emit_load_reg_r15(&mut code, REG_RDI, 224);
    code.extend_from_slice(&[0xB8, 0x03, 0x00, 0x00, 0x00, 0x0F, 0x05]); // SYS_close(conn_fd)
    emit_mov_gpr_gpr(&mut code, REG_RDI, REG_R15);
    code.extend_from_slice(&[0xBE, 0x00, 0x10, 0x00, 0x00]); // mov esi, 4096
    emit_sc_sys_munmap(&mut code);
    code.extend_from_slice(&[0x48, 0x83, 0xC4, 0x08]); // add rsp, 8
    code.extend_from_slice(&[0x41, 0x5F, 0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0x5D, 0x5B]);
    code.extend_from_slice(&[0x31, 0xC0, 0xC3]); // xor eax, eax; ret

    // Shared fatal error exit (79).
    let err_exit_pos = code.len();
    for p in err_exit_patches {
        patch_rel32(&mut code, p, err_exit_pos)?;
    }
    emit_sys_exit(&mut code, 79);

    // Helper: read_exact(rdi=buf, rsi=len) -> rax (0 = clean EOF at byte 0, 1 = full read, -1 = error).
    while (code.len() & 15) != 0 {
        code.push(0x90);
    }
    let read_exact_pos = code.len();
    emit_mov_gpr_gpr(&mut code, REG_R8, REG_RDI);
    emit_mov_gpr_gpr(&mut code, REG_R9, REG_RSI);
    code.extend_from_slice(&[0x45, 0x31, 0xD2]); // xor r10d, r10d
    let re_loop = code.len();
    code.extend_from_slice(&[0x4D, 0x85, 0xC9, 0x0F, 0x84, 0, 0, 0, 0]);
    let re_done_patch = code.len() - 4;
    emit_load_reg_r15(&mut code, REG_RDI, 224); // conn_fd
    emit_mov_gpr_gpr(&mut code, REG_RSI, REG_R8);
    emit_mov_gpr_gpr(&mut code, REG_RDX, REG_R9);
    code.extend_from_slice(&[0x31, 0xC0, 0x0F, 0x05]); // SYS_read
    code.extend_from_slice(&[0x48, 0x83, 0xF8, 0xFC, 0x0F, 0x84, 0, 0, 0, 0]); // -EINTR
    let re_eintr_patch = code.len() - 4;
    patch_rel32(&mut code, re_eintr_patch, re_loop)?;
    code.extend_from_slice(&[0x48, 0x85, 0xC0, 0x0F, 0x8F, 0, 0, 0, 0]); // jg re_got
    let re_got_patch = code.len() - 4;
    code.extend_from_slice(&[0x0F, 0x88, 0, 0, 0, 0]); // js re_err
    let re_err1 = code.len() - 4;
    code.extend_from_slice(&[0x4D, 0x85, 0xD2, 0x0F, 0x85, 0, 0, 0, 0]); // mid-frame EOF -> re_err
    let re_err2 = code.len() - 4;
    code.extend_from_slice(&[0x31, 0xC0, 0xC3]); // xor eax, eax; ret (clean EOF)
    let re_err_pos = code.len();
    patch_rel32(&mut code, re_err1, re_err_pos)?;
    patch_rel32(&mut code, re_err2, re_err_pos)?;
    code.extend_from_slice(&[0x48, 0xC7, 0xC0, 0xFF, 0xFF, 0xFF, 0xFF, 0xC3]); // mov rax, -1; ret
    let re_got_pos = code.len();
    patch_rel32(&mut code, re_got_patch, re_got_pos)?;
    emit_alu64_rr(&mut code, 0x03, REG_R8, REG_RAX);
    emit_alu64_rr(&mut code, 0x03, REG_R10, REG_RAX);
    emit_alu64_rr(&mut code, 0x2B, REG_R9, REG_RAX);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    let re_back_patch = code.len() - 4;
    patch_rel32(&mut code, re_back_patch, re_loop)?;
    let re_done_pos = code.len();
    patch_rel32(&mut code, re_done_patch, re_done_pos)?;
    code.extend_from_slice(&[0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3]); // mov eax, 1; ret

    // Helper: write_all(rdi=buf, rsi=len) -> rax (1 = ok, 0 = error/EPIPE).
    // Uses `SYS_sendto(..., MSG_NOSIGNAL = 0x4000, NULL, 0)` so a closed peer never kills the bridge with SIGPIPE.
    while (code.len() & 15) != 0 {
        code.push(0x90);
    }
    let write_all_pos = code.len();
    emit_mov_gpr_gpr(&mut code, REG_R8, REG_RDI);
    emit_mov_gpr_gpr(&mut code, REG_R9, REG_RSI);
    let wa_loop = code.len();
    code.extend_from_slice(&[0x4D, 0x85, 0xC9, 0x0F, 0x84, 0, 0, 0, 0]);
    let wa_done_patch = code.len() - 4;
    emit_load_reg_r15(&mut code, REG_RDI, 224); // conn_fd
    emit_mov_gpr_gpr(&mut code, REG_RSI, REG_R8);
    emit_mov_gpr_gpr(&mut code, REG_RDX, REG_R9);
    code.extend_from_slice(&[0x41, 0xBA, 0x00, 0x40, 0x00, 0x00]); // mov r10d, 0x4000 (MSG_NOSIGNAL)
                                                                   // Save r8/r9 across SYS_sendto (r8=dest_addr=NULL, r9=addrlen=0).
    code.extend_from_slice(&[0x41, 0x50, 0x41, 0x51]); // push r8; push r9
    code.extend_from_slice(&[0x45, 0x31, 0xC0, 0x45, 0x31, 0xC9]); // xor r8d, r8d; xor r9d, r9d
    code.extend_from_slice(&[0xB8, 0x2C, 0x00, 0x00, 0x00, 0x0F, 0x05]); // mov eax, 44 (SYS_sendto); syscall
    code.extend_from_slice(&[0x41, 0x59, 0x41, 0x58]); // pop r9; pop r8
    code.extend_from_slice(&[0x48, 0x83, 0xF8, 0xFC, 0x0F, 0x84, 0, 0, 0, 0]); // -EINTR
    let wa_eintr_patch = code.len() - 4;
    patch_rel32(&mut code, wa_eintr_patch, wa_loop)?;
    code.extend_from_slice(&[0x48, 0x85, 0xC0, 0x0F, 0x8E, 0, 0, 0, 0]); // jle wa_err
    let wa_err = code.len() - 4;
    emit_alu64_rr(&mut code, 0x03, REG_R8, REG_RAX);
    emit_alu64_rr(&mut code, 0x2B, REG_R9, REG_RAX);
    code.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    let wa_back_patch = code.len() - 4;
    patch_rel32(&mut code, wa_back_patch, wa_loop)?;
    let wa_err_pos = code.len();
    patch_rel32(&mut code, wa_err, wa_err_pos)?;
    code.extend_from_slice(&[0x31, 0xC0, 0xC3]); // xor eax, eax; ret
    let wa_done_pos = code.len();
    patch_rel32(&mut code, wa_done_patch, wa_done_pos)?;
    code.extend_from_slice(&[0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3]); // mov eax, 1; ret

    for p in read_exact_calls {
        patch_rel32(&mut code, p, read_exact_pos)?;
    }
    for p in write_all_calls {
        patch_rel32(&mut code, p, write_all_pos)?;
    }

    // Per-import SysV ABI call stubs (`0..M`).
    let mut stub_offsets: Vec<usize> = Vec::with_capacity(import_count);
    for (k, imp) in ffi_meta.imports.iter().enumerate() {
        while (code.len() & 15) != 0 {
            code.push(0x90);
        }
        stub_offsets.push(code.len());
        code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x08]); // sub rsp, 8 -> rsp % 16 == 0
        let arity = usize::from(imp.arity);
        let mut int_idx = 0usize;
        let mut fp_idx = 0u8;
        for i in 0..arity {
            let param = imp
                .params
                .get(i)
                .copied()
                .ok_or(AotError::UnsupportedGraph("worker FFI param OOB"))?;
            let slot_off = 64i32.saturating_add(i32::try_from(i).unwrap_or(0).saturating_mul(8));
            if param == FfiParamKind::F64 {
                emit_load_reg_r15(&mut code, REG_RAX, slot_off);
                emit_movq_xmm_gpr(&mut code, fp_idx, REG_RAX);
                fp_idx = fp_idx.saturating_add(1);
            } else {
                let dst_reg = SYSV_INT_ARG_GPRS
                    .get(int_idx)
                    .copied()
                    .ok_or(AotError::UnsupportedGraph("worker FFI int arg overflow"))?;
                emit_load_reg_r15(&mut code, dst_reg, slot_off);
                int_idx = int_idx.saturating_add(1);
            }
        }
        if fp_idx == 0 {
            code.extend_from_slice(&[0x31, 0xC0]); // xor eax, eax
        } else {
            code.extend_from_slice(&[0xB8, fp_idx, 0x00, 0x00, 0x00]); // mov eax, fp_idx
        }
        code.extend_from_slice(&[0xFF, 0x15, 0, 0, 0, 0]); // call qword ptr [rip + got_disp32]
        let ffi_id = u16::try_from(k)
            .map_err(|_e| AotError::UnsupportedGraph("worker FFI import id exceeds u16"))?;
        got_patches.push((code.len() - 4, ffi_id));
        match imp.ret {
            FfiRetKind::Void => {
                code.extend_from_slice(&[0x31, 0xC0]); // xor eax, eax
            }
            FfiRetKind::I64 => {}
            FfiRetKind::F64 => {
                emit_movq_gpr_xmm(&mut code, REG_RAX, 0);
            }
        }
        code.extend_from_slice(&[0x48, 0x83, 0xC4, 0x08, 0xC3]); // add rsp, 8; ret
    }

    // PC-relative dispatch table (`M x i32`).
    while (code.len() & 3) != 0 {
        code.push(0);
    }
    let table_base = code.len();
    patch_rel32(&mut code, table_lea_patch, table_base)?;
    for target_off in stub_offsets {
        let rel = i32::try_from(
            i64::try_from(target_off).unwrap_or(0) - i64::try_from(table_base).unwrap_or(0),
        )
        .map_err(|_e| AotError::UnsupportedGraph("worker dispatch displacement overflow"))?;
        code.extend_from_slice(&rel.to_le_bytes());
    }

    let text_end_offset = code.len();
    finalize_dynamic_elf64(&mut code, &prep, text_end_offset, None, &got_patches)?;
    Ok(code)
}

fn compute_live_nodes(program: &RulProgram) -> Vec<bool> {
    let n = program.nodes.len();
    let mut live = vec![false; n];
    let out_idx = program.output_node as usize;
    if let Some(slot) = live.get_mut(out_idx) {
        *slot = true;
    }

    for idx in (0..n).rev() {
        if !live.get(idx).copied().unwrap_or(false) {
            continue;
        }
        let Some(frame) = program.nodes.get(idx) else {
            continue;
        };
        match frame.opcode {
            Opcode::ArenaInput
            | Opcode::ConstF64
            | Opcode::ConstI64
            | Opcode::LocalGet
            | Opcode::Block
            | Opcode::Loop
            | Opcode::Br
            | Opcode::RegionLen
            | Opcode::RegionFree
            | Opcode::RegionLease
            | Opcode::RegionEndLease
            | Opcode::RegionMove
            | Opcode::RegionDrop
            | Opcode::Func
            | Opcode::Return
            | Opcode::Call
            | Opcode::CallArg
            | Opcode::ConstDataLen
            | Opcode::ConstDataLoad
            | Opcode::BrTable
            | Opcode::CallIndirect
            | Opcode::SysArgc
            | Opcode::ChanSend
            | Opcode::ChanTrySend
            | Opcode::ChanRecv
            | Opcode::ChanTryRecv
            | Opcode::ChanRecvVal
            | Opcode::ChanClose
            | Opcode::SysEventfd
            | Opcode::ChanBindEventfd
            | Opcode::TaskSpawn
            | Opcode::TaskJoin
            | Opcode::TaskSelf
            | Opcode::SysCpuCount
            | Opcode::FfiBuf
            | Opcode::FfiCall => {}
            Opcode::ArenaSlice
            | Opcode::Abs
            | Opcode::Sqrt
            | Opcode::Floor
            | Opcode::Ceil
            | Opcode::Ln
            | Opcode::Exp
            | Opcode::MaskNot
            | Opcode::Cast
            | Opcode::ReduceSum
            | Opcode::ReduceMax
            | Opcode::ReduceMin
            | Opcode::RingEnqueue
            | Opcode::AssertContract
            | Opcode::If
            | Opcode::BrIf
            | Opcode::SysOpenAt
            | Opcode::SysClose
            | Opcode::SysClockGettime
            | Opcode::SysExit
            | Opcode::SysEpollCreate => {
                if let Some(a) = live.get_mut(frame.in_a as usize) {
                    *a = true;
                }
            }
            Opcode::SysArgv
            | Opcode::SysRead
            | Opcode::SysWrite
            | Opcode::SysBind
            | Opcode::SysConnect
            | Opcode::SysGetsockname
            | Opcode::SysSendTo
            | Opcode::SysRecvFrom => {
                let (a_node, _slot) = frame.decode_in_a_u16_pair();
                let (c_node, d_node) = frame.decode_u16_pair();
                for n_idx in [a_node, c_node, d_node] {
                    if let Some(slot) = live.get_mut(n_idx as usize) {
                        *slot = true;
                    }
                }
            }
            Opcode::SysSocket | Opcode::SysSetsockopt | Opcode::SysEpollCtl => {
                let (a_node, b_node) = frame.decode_in_a_u16_pair();
                for n_idx in [a_node, b_node, frame.in_b] {
                    if let Some(slot) = live.get_mut(n_idx as usize) {
                        *slot = true;
                    }
                }
            }
            Opcode::SysAccept => {
                let sentinel = u32::from(CALL_ARG_SENTINEL);
                let (fd_node, _addr_slot) = frame.decode_in_a_u16_pair();
                let (addr_off, flags_node) = frame.decode_u16_pair();
                for n_idx in [fd_node, flags_node] {
                    if let Some(slot) = live.get_mut(n_idx as usize) {
                        *slot = true;
                    }
                }
                if addr_off != sentinel {
                    if let Some(slot) = live.get_mut(addr_off as usize) {
                        *slot = true;
                    }
                }
            }
            Opcode::SysEpollWait => {
                let (epfd_node, _out_slot) = frame.decode_in_a_u16_pair();
                for n_idx in [epfd_node, frame.in_b] {
                    if let Some(slot) = live.get_mut(n_idx as usize) {
                        *slot = true;
                    }
                }
            }
            Opcode::SysListen => {
                for n_idx in [frame.in_a, frame.in_b] {
                    if let Some(slot) = live.get_mut(n_idx as usize) {
                        *slot = true;
                    }
                }
            }
            Opcode::SysStat => {
                let (fd_node, _path_slot) = frame.decode_in_a_u16_pair();
                let (_out_slot, out_off) = frame.decode_u16_pair();
                for n_idx in [fd_node, out_off] {
                    if let Some(slot) = live.get_mut(n_idx as usize) {
                        *slot = true;
                    }
                }
            }
            Opcode::ArenaMutate
            | Opcode::LocalSet
            | Opcode::RegionNew
            | Opcode::RegionGrow
            | Opcode::RegionLoad => {
                if let Some(b) = live.get_mut(frame.in_b as usize) {
                    *b = true;
                }
            }
            Opcode::RegionStore => {
                let (idx_node, val_node) = frame.decode_u16_pair();
                if let Some(a) = live.get_mut(idx_node as usize) {
                    *a = true;
                }
                if let Some(b) = live.get_mut(val_node as usize) {
                    *b = true;
                }
            }
            Opcode::RegionColumn => {
                if frame.in_b != u32::from(CALL_ARG_SENTINEL) {
                    if let Some(b) = live.get_mut(frame.in_b as usize) {
                        *b = true;
                    }
                }
            }
            Opcode::RegionColumnStore => {
                let (_slot, len_raw) = frame.decode_in_a_u16_pair();
                if len_raw != u32::from(CALL_ARG_SENTINEL) {
                    if let Some(a) = live.get_mut(len_raw as usize) {
                        *a = true;
                    }
                }
                if let Some(b) = live.get_mut(frame.in_b as usize) {
                    *b = true;
                }
            }
            Opcode::Else | Opcode::End => {
                if frame.in_b != 0 {
                    if let Some(a) = live.get_mut(frame.in_a as usize) {
                        *a = true;
                    }
                }
            }
            Opcode::Add
            | Opcode::Sub
            | Opcode::Mul
            | Opcode::Div
            | Opcode::Rem
            | Opcode::BitAnd
            | Opcode::BitOr
            | Opcode::BitXor
            | Opcode::Shl
            | Opcode::ShrU
            | Opcode::ShrS
            | Opcode::Min
            | Opcode::Max
            | Opcode::CmpGt
            | Opcode::CmpLt
            | Opcode::CmpEq
            | Opcode::CmpLtU
            | Opcode::MaskAnd
            | Opcode::MaskOr
            | Opcode::SelectZero
            | Opcode::FilterCompact
            | Opcode::Gather => {
                if let Some(a) = live.get_mut(frame.in_a as usize) {
                    *a = true;
                }
                if let Some(b) = live.get_mut(frame.in_b as usize) {
                    *b = true;
                }
            }
            Opcode::Fma => {
                let (in_b, in_c) = frame.decode_fma_bc();
                if let Some(a) = live.get_mut(frame.in_a as usize) {
                    *a = true;
                }
                if let Some(b) = live.get_mut(in_b as usize) {
                    *b = true;
                }
                if let Some(c) = live.get_mut(in_c as usize) {
                    *c = true;
                }
            }
        }
    }
    live
}
