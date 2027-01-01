//! `rul` — Official Standalone Toolchain CLI for the Rul (`.rl`) Programming Language.
//!
//! Provides a complete Cargo-free / `rustc`-free project workflow for Rul (`.rul` / `.rl`):
//! - `rul new <dir>`      : Create a pure Rul project (`rul.toml`, `.gitattributes`, `src/main.rul`, `data/arena_0.bin`)
//! - `rul check [path]`   : Run the single-pass O(N) static verifier
//! - `rul link <mods...> -o <out.rl>`: Verify and link modular `.rul`/`.rl` libraries into one verified `.rl`
//! - `rul build [path]`   : Assemble `.rul` -> `.rl` and compile a standalone native binary
//! - `rul run [path]`     : Execute `.rul`/`.rl` via Tier 2 Fused SIMD + native AOT with telemetry
//! - `rul autotune [path]`: Sweep hardware schedules (`AutoL1Tile`, `SimdStream`, `MultiCore`) for max reward
//! - `rul trace [path]`   : Run white-box node-by-node execution trace (`min`, `max`, `sum`, `NaN/Inf`, samples)
//! - `rul inspect <path>` : Disassemble a `.rl` or `.rul` program into a 128-bit `NodeFrame` table
//! - `rul decompile [--compact] <rl>` : Decompile a `.rl` binary into lossless flat symbolic (or Compact) `.rul` text
//! - `rul graph <path>`   : Export the program DAG (nodes/edges) as JSON, Graphviz DOT, or Mermaid
//! - `rul report-issue`   : Draft, sanitize, deduplicate, and confirmation-gate GitHub issue reports

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used)]
#![deny(clippy::expect_used)]
#![deny(clippy::panic)]
#![deny(clippy::todo)]
#![deny(clippy::unimplemented)]
#![deny(clippy::indexing_slicing)]

#[cfg(unix)]
use std::ffi::OsStr;
use std::fs::{self, File};
use std::io::{self, Read, Write};
#[cfg(unix)]
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};
use std::time::Instant;

use rul::aot::{
    compile_rl_to_executable_with_options, compile_shared_lib_elf64_with_options,
    generate_c_header, run_compiled_executable, run_compiled_executable_with_io,
    run_compiled_scalar_executable, run_compiled_structured_executable, write_arena_data_file,
    AotCompileOptions, AotTarget, TargetCpu,
};
use rul::bytecode::{
    ElemType, RulProgram, CAP_CLOCK, CAP_DIVERGE, CAP_FFI, CAP_FS_READ, CAP_FS_WRITE,
    CAP_GPU_DISPATCH, CAP_NET, CAP_NET_RING, CAP_NONE, CAP_OS_IO_MASK, CAP_STDIO, CAP_STORAGE_DMA,
    CAP_TASK,
};
use rul::diagnostics::{
    diagnose_format_error, diagnose_link_error_with_modules, diagnose_rul_error,
    diagnose_verify_error, escape_json_string, StructuredDiagnostic,
};
use rul::engine::{
    autotune_schedule, execute_tier0_interpreter, execute_tier0_interpreter_with_input,
    execute_tier0_with_io, execute_tier2_fused, format_trace_table, scalars_equivalent_f64,
    tier2_scalar_matches_tier0, trace_program, RuntimeValue, Tier0IoEnv,
};
use rul::graph::{build_program_graph, GraphFormat, HUMAN_READABLE_NODE_LIMIT};
use rul::issue_report::{
    execute_issue_report, IssueAction, IssueCategory, IssueReportEnv, IssueReportError,
    IssueReportOutcome, IssueReportRequest, IssueTarget, MAX_ISSUE_RUL_SOURCE_BYTES,
};
use rul::linker::{link_modules, link_shared_modules, LinkError, LinkOptions, LinkReport};
use rul::optimizer::{
    optimize_executable_program, optimize_program, optimize_shared_library_program, OptimizeError,
    OptimizeReport,
};
use rul::suite10::{load_rl_file, save_rl_file, SuiteError, MAX_RL_FILE_BYTES};
use rul::transpiler::{assemble_rul, disassemble_rl, program_to_compact_rul, program_to_rul};
use rul::verifier::{
    verify_module, verify_program, verify_shared_library, StaticCostSummary, VerifiedSummary,
};

const RUL_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Maximum allowed byte size for an input `.bin` columnar arena data file (`1 GiB`),
/// allowing 10M+ `f64` element benchmark arenas (`80 MB+`) while bounding memory usage.
const MAX_ARENA_DATA_BYTES: u64 = 1024 * 1024 * 1024;

const DEFAULT_MAIN_RUL: &str = r#"# Rul Source (.rul) — Zero Rust / Zero Cargo
# Computes: sum_{x > 100.0} (x * x) on a 4,096-element f64 Columnar Arena
cap 0x0
arena 0 len=4096 lane=f64x8 mut=false align=64 ver=1
node $n0 = ArenaInput f64x8 fg=1 pol=simd proof=0 tok=read(0,1) a=0 b=0
node $n1 = ConstF64 f64x1 fg=1 pol=simd proof=0 tok=pure const=100.0
node $n2 = CmpGt maskx8 fg=1 pol=simd proof=0 tok=pure a=$n0 b=$n1
node $n3 = Mul f64x8 fg=1 pol=simd proof=0 tok=pure a=$n0 b=$n0
node $n4 = SelectZero f64x8 fg=1 pol=simd proof=0 tok=pure a=$n2 b=$n3
node $n5 = ReduceSum f64x1 fg=1 pol=simd proof=0 tok=pure a=$n4 b=0
node $n6 = AssertContract f64x1 fg=1 pol=simd proof=0 tok=pure a=$n5 b=0
output $n6
"#;

const DEFAULT_GITATTRIBUTES: &str = "\
# Rul Source (.rul) & 128-Bit Binary IR (.rl) — GitHub Linguist Configuration
*.rul text eol=lf linguist-language=Rul
*.rl binary diff=rul

# Exclude auxiliary test harnesses & build scripts from GitHub repository language statistics
tests/*.ts -linguist-detectable
tests/**/*.ts -linguist-detectable
scripts/*.sh -linguist-detectable
scripts/**/*.sh -linguist-detectable
";

fn print_help() {
    println!(
        "\
rul {RUL_VERSION} — The AI-Native 128-Bit Binary Programming Language Toolchain (.rul / .rl)

USAGE:
    rul <COMMAND> [ARGS]

COMMANDS:
    new <dir>             Create a new pure Rul project (rul.toml, .gitattributes, src/main.rul, data/arena_0.bin)
    check [--module] [--json] [file]
                          Run the single-pass O(N) static verifier (defaults to src/main.rul)
    link [--json] [--optimize|-O] <mods...> -o <out.rl> [--entry <name>] [--cap <hex>]
                          Verify and link modular .rul/.rl files into a single verified .rl executable
    optimize <in.rul|in.rl> [-o <out.rl|out.rul>] [--compact] [--json]
                          Run the single-pass O(N) SSA peephole optimizer (const pooling, DCE, cmp sinking)
    build [--optimize|-O] [--target x86_64|aarch64|aarch64-macos|x86_64-windows] [--target-cpu baseline|native|x86-64-v3|x86-64-v3+sha|x86-64-v4|armv8.2-a+crypto] [file]
                        Pack .rul -> build/*.rl and compile standalone native binary (defaults to host OS/CPU, portable baseline)
    run [--tier0 | --diff-ro] [--target-cpu <profile>] [file] [-- <args...>]
                        Verify and execute (.rul/.rl); defaults to dual Tier 0 == AOT for pure compute or single native AOT for OS I/O
    autotune [file]     Autotune hardware ScheduleHint (AutoL1Tile, SimdStream, MultiCore)
    trace [file]        Execute in white-box trace mode (inspect per-node min/max/sum/NaN/samples)
    inspect <file>      Disassemble a .rl or .rul file into a 128-bit NodeFrame table
    decompile [--compact] <file.rl>
                        Decompile a binary .rl graph into lossless canonical (or --compact) .rul symbolic text
    graph [--format dot|mermaid|json] [--output <path>] [file]
                        Export the program DAG (nodes/edges) as JSON (default), Graphviz DOT, or Mermaid
    report-issue [OPTS] Draft, deduplicate, sanitize, and confirmation-gate GitHub issue reports (preview by default; requires --submit --confirm-token <tok> --yes to create)
    version             Print the Rul toolchain version"
    );
}

fn read_bounded_utf8(path: &Path) -> Result<String, String> {
    let file = File::open(path).map_err(|e| format!("failed to open {}: {e}", path.display()))?;
    let mut buf = Vec::new();
    let max_limit = MAX_RL_FILE_BYTES;
    file.take(max_limit.saturating_add(1))
        .read_to_end(&mut buf)
        .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    if u64::try_from(buf.len()).unwrap_or(u64::MAX) > max_limit {
        return Err(format!(
            "file {} exceeds maximum size limit ({MAX_RL_FILE_BYTES} bytes)",
            path.display()
        ));
    }
    String::from_utf8(buf).map_err(|e| format!("invalid UTF-8 in {}: {e}", path.display()))
}

fn read_bounded_f64_column(path: &Path, expected_len: usize) -> Result<Vec<f64>, String> {
    let file = File::open(path).map_err(|e| format!("failed to open {}: {e}", path.display()))?;
    let mut raw = Vec::new();
    let max_limit = MAX_ARENA_DATA_BYTES;
    file.take(max_limit.saturating_add(1))
        .read_to_end(&mut raw)
        .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    if u64::try_from(raw.len()).unwrap_or(u64::MAX) > max_limit {
        return Err(format!(
            "arena file {} exceeds maximum size limit ({MAX_ARENA_DATA_BYTES} bytes)",
            path.display()
        ));
    }
    let expected_bytes = expected_len.saturating_mul(8);
    if raw.len() < expected_bytes {
        return Err(format!(
            "arena file {} has {} bytes, expected at least {} bytes ({} x f64)",
            path.display(),
            raw.len(),
            expected_bytes,
            expected_len
        ));
    }
    let mut out = Vec::with_capacity(expected_len);
    for &bytes in raw.as_chunks::<8>().0.iter().take(expected_len) {
        out.push(f64::from_le_bytes(bytes));
    }
    Ok(out)
}

fn resolve_entry_path(arg: Option<&str>) -> Result<PathBuf, String> {
    if let Some(p) = arg {
        return Ok(PathBuf::from(p));
    }
    let candidates = ["src/main.rul", "src/main.rl", "main.rul", "main.rl"];
    for c in candidates {
        let path = PathBuf::from(c);
        if path.exists() {
            return Ok(path);
        }
    }
    Err(
        "no entry file found (expected `src/main.rul` or pass a `.rul`/`.rl` path explicitly)"
            .to_owned(),
    )
}

fn is_rul_source_extension(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("rul"))
}

fn load_program_with_diag(
    path: &Path,
) -> Result<RulProgram, (String, Option<Box<StructuredDiagnostic>>)> {
    if is_rul_source_extension(path) {
        let text = read_bounded_utf8(path).map_err(|e| (e, None))?;
        assemble_rul(&text).map_err(|e| (e.to_string(), Some(Box::new(diagnose_rul_error(&e)))))
    } else {
        let path_str = path
            .to_str()
            .ok_or_else(|| (format!("non-UTF8 path: {}", path.display()), None))?;
        load_rl_file(path_str).map_err(|e| {
            let diag = match &e {
                SuiteError::Format(fe) => Some(Box::new(diagnose_format_error(fe))),
                _ => None,
            };
            (e.to_string(), diag)
        })
    }
}

fn load_program(path: &Path) -> Result<RulProgram, String> {
    load_program_with_diag(path).map_err(|(msg, _)| msg)
}

fn cmd_new(project_arg: &str) -> Result<(), String> {
    let root = PathBuf::from(project_arg);
    if root.exists() {
        return Err(format!("directory `{}` already exists", root.display()));
    }
    let src_dir = root.join("src");
    let data_dir = root.join("data");
    let build_dir = root.join("build");
    fs::create_dir_all(&src_dir).map_err(|e| format!("failed to create src/: {e}"))?;
    fs::create_dir_all(&data_dir).map_err(|e| format!("failed to create data/: {e}"))?;
    fs::create_dir_all(&build_dir).map_err(|e| format!("failed to create build/: {e}"))?;

    let project_name = root
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("rul_app");

    let rul_toml = format!(
        "# Rul (.rul / .rl) Project Manifest — Zero Rust / Zero Cargo\n\
         [project]\n\
         name = \"{project_name}\"\n\
         version = \"0.1.0\"\n\
         entry = \"src/main.rul\"\n\
         binary_out = \"build/{project_name}.rl\"\n\
         native_out = \"build/{project_name}\"\n\
         arena_0 = \"data/arena_0.bin\"\n"
    );
    fs::write(root.join("rul.toml"), rul_toml)
        .map_err(|e| format!("failed to write rul.toml: {e}"))?;
    fs::write(src_dir.join("main.rul"), DEFAULT_MAIN_RUL)
        .map_err(|e| format!("failed to write src/main.rul: {e}"))?;
    fs::write(root.join(".gitignore"), "build/\n")
        .map_err(|e| format!("failed to write .gitignore: {e}"))?;
    fs::write(root.join(".gitattributes"), DEFAULT_GITATTRIBUTES)
        .map_err(|e| format!("failed to write .gitattributes: {e}"))?;

    // Generate deterministic 4,096-element f64 sample column in `data/arena_0.bin`
    let sample_col: Vec<f64> = (0..4096_u32).map(|i| f64::from(i % 250) + 0.5).collect();
    let arena_path = data_dir.join("arena_0.bin");
    let arena_bytes = write_arena_data_file(&arena_path, &[&sample_col])
        .map_err(|e| format!("failed to write data/arena_0.bin: {e}"))?;

    println!(
        "[RUL NEW] Created pure Rul (.rul) project `{project_name}` at `{}`",
        root.display()
    );
    println!("  ├── rul.toml          (Rul project manifest)");
    println!("  ├── .gitattributes    (GitHub Linguist configuration for .rul & .rl)");
    println!("  ├── src/main.rul      (7-node 128-bit symbolic SSA-DAG program)");
    println!("  └── data/arena_0.bin  ({arena_bytes} bytes = 4,096 x f64 columnar arena)");
    println!("\nNext steps:");
    println!("  cd {}", root.display());
    println!("  rul check");
    println!("  rul build");
    println!("  rul run");
    Ok(())
}

fn format_static_cost_inline(
    static_cost: Option<StaticCostSummary>,
    capability_mask: u64,
) -> String {
    match static_cost {
        Some(c) => format!(
            "Cost(steps={}, depth={}, stack_units={}, stack_bytes={}, region_bytes={})",
            c.worst_case_steps,
            c.max_call_depth,
            c.max_stack_units,
            c.max_stack_bytes,
            c.max_region_bytes
        ),
        // `static_cost` is `None` for two distinct reasons: the verifier
        // skips cost analysis entirely under `CAP_DIVERGE` (genuinely
        // unbounded), or it defers the cost of a bounded library / partial
        // module (unresolved imports, or no 0-arity entry matching
        // `output_node`) until link time. Only the first may be labelled
        // `unbounded` — a `CAP_DIVERGE`-free program always terminates.
        None if (capability_mask & CAP_DIVERGE) != 0 => "Cost=unbounded(CAP_DIVERGE)".to_owned(),
        None => "Cost=deferred(module)".to_owned(),
    }
}

fn format_static_cost_json(static_cost: Option<StaticCostSummary>) -> String {
    match static_cost {
        Some(c) => format!(
            "{{\"worst_case_steps\":{},\"max_call_depth\":{},\"max_stack_units\":{},\"max_stack_bytes\":{},\"max_region_bytes\":{}}}",
            c.worst_case_steps,
            c.max_call_depth,
            c.max_stack_units,
            c.max_stack_bytes,
            c.max_region_bytes
        ),
        None => "null".to_owned(),
    }
}

fn format_check_json_ok(
    entry: &Path,
    capability_mask: u64,
    summary: &VerifiedSummary,
    verify_ns: u128,
    ffi_import_count: usize,
) -> String {
    let file_esc = escape_json_string(&entry.display().to_string());
    let shape_esc = escape_json_string(&format!("{:?}", summary.output_shape));
    let elem_esc = escape_json_string(&format!("{:?}", summary.output_elem));
    let cost_json = format_static_cost_json(summary.static_cost);
    format!(
        "{{\"status\":\"ok\",\"file\":\"{file_esc}\",\"capability_mask\":\"{capability_mask:#x}\",\"node_count\":{},\"fusion_groups\":{},\"output_shape\":\"{shape_esc}\",\"output_elem\":\"{elem_esc}\",\"zero_runtime_bounds_checks\":{},\"verify_ns\":{verify_ns},\"static_cost\":{cost_json},\"ffi_import_count\":{ffi_import_count}}}",
        summary.node_count,
        summary.fusion_groups,
        summary.zero_runtime_bounds_checks
    )
}

fn format_link_json_ok(
    out_file: &Path,
    report: &LinkReport,
    out_bytes: usize,
    verify_ns: u128,
    ffi_import_count: usize,
) -> String {
    let file_esc = escape_json_string(&out_file.display().to_string());
    let shape_esc = escape_json_string(&format!("{:?}", report.summary.output_shape));
    let elem_esc = escape_json_string(&format!("{:?}", report.summary.output_elem));
    let cost_json = format_static_cost_json(report.summary.static_cost);
    format!(
        "{{\"status\":\"ok\",\"file\":\"{file_esc}\",\"capability_mask\":\"{:#x}\",\"node_count\":{},\"fusion_groups\":{},\"output_shape\":\"{shape_esc}\",\"output_elem\":\"{elem_esc}\",\"zero_runtime_bounds_checks\":{},\"verify_ns\":{verify_ns},\"static_cost\":{cost_json},\"ffi_import_count\":{ffi_import_count},\"module_count\":{},\"func_count\":{},\"region_count\":{},\"const_data_bytes\":{},\"output_bytes\":{out_bytes}}}",
        report.capability_mask,
        report.summary.node_count,
        report.summary.fusion_groups,
        report.summary.zero_runtime_bounds_checks,
        report.module_count,
        report.func_count,
        report.region_count,
        report.const_data_bytes,
    )
}

fn format_check_json_err(
    entry_label: &str,
    message: &str,
    diagnostic: Option<&StructuredDiagnostic>,
) -> String {
    let file_esc = escape_json_string(entry_label);
    let err_esc = escape_json_string(message);
    let diag_json = diagnostic.map_or_else(|| "null".to_owned(), StructuredDiagnostic::to_json);
    format!(
        "{{\"status\":\"error\",\"file\":\"{file_esc}\",\"error\":\"{err_esc}\",\"diagnostic\":{diag_json}}}"
    )
}

fn format_text_err_with_diag(message: &str, diagnostic: Option<&StructuredDiagnostic>) -> String {
    match diagnostic {
        Some(d) => format!(
            "{message}\n  [{}] hint: {}\n  fix: {}",
            d.code, d.repair_hint, d.example_fix
        ),
        None => message.to_owned(),
    }
}

fn parse_check_args(args: &[String]) -> Result<(bool, bool, bool, Option<&str>), String> {
    let mut json_mode = false;
    let mut module_mode = false;
    let mut shared_mode = false;
    let mut file_arg: Option<&str> = None;
    for raw in args {
        let a = raw.as_str();
        if a == "--json" {
            json_mode = true;
        } else if a == "--module" {
            module_mode = true;
        } else if a == "--shared" {
            shared_mode = true;
        } else if a.starts_with('-') {
            return Err(format!("unknown flag `{a}` for `rul check`"));
        } else if file_arg.is_none() {
            file_arg = Some(a);
        } else {
            return Err(format!("unexpected extra argument `{a}` for `rul check`"));
        }
    }
    if module_mode && shared_mode {
        return Err("cannot combine `--module` and `--shared` for `rul check`".to_owned());
    }
    Ok((json_mode, module_mode, shared_mode, file_arg))
}

fn cmd_check(args: &[String]) -> Result<ExitCode, String> {
    let json_hint = args.iter().any(|a| a == "--json");
    let (json_mode, module_mode, shared_mode, file_arg) = match parse_check_args(args) {
        Ok(parsed) => parsed,
        Err(e) => {
            if json_hint {
                println!("{}", format_check_json_err("", &e, None));
                return Ok(ExitCode::FAILURE);
            }
            return Err(e);
        }
    };
    let entry = match resolve_entry_path(file_arg) {
        Ok(p) => p,
        Err(e) => {
            if json_mode {
                println!(
                    "{}",
                    format_check_json_err(file_arg.unwrap_or(""), &e, None)
                );
                return Ok(ExitCode::FAILURE);
            }
            return Err(e);
        }
    };
    let entry_label = entry.display().to_string();
    let t0 = Instant::now();
    let prog = match load_program_with_diag(&entry) {
        Ok(p) => p,
        Err((msg, diag)) => {
            if json_mode {
                println!(
                    "{}",
                    format_check_json_err(&entry_label, &msg, diag.as_deref())
                );
                return Ok(ExitCode::FAILURE);
            }
            return Err(format_text_err_with_diag(&msg, diag.as_deref()));
        }
    };
    let verify_res = if shared_mode {
        verify_shared_library(&prog)
    } else if module_mode {
        verify_module(&prog)
    } else {
        verify_program(&prog)
    };
    let summary = match verify_res {
        Ok(s) => s,
        Err(e) => {
            let msg = e.to_string();
            let sdiag = diagnose_verify_error(&prog, &e);
            if json_mode {
                println!(
                    "{}",
                    format_check_json_err(&entry_label, &msg, Some(&sdiag))
                );
                return Ok(ExitCode::FAILURE);
            }
            return Err(format_text_err_with_diag(&msg, Some(&sdiag)));
        }
    };
    let elapsed_ns = t0.elapsed().as_nanos();
    let ffi_import_count = prog.decode_ffi_meta().map_or(0, |m| m.imports.len());
    if json_mode {
        println!(
            "{}",
            format_check_json_ok(
                &entry,
                prog.capability_mask,
                &summary,
                elapsed_ns,
                ffi_import_count
            )
        );
    } else {
        let cost_inline = format_static_cost_inline(summary.static_cost, prog.capability_mask);
        let mode_suffix = if shared_mode {
            " | Mode=shared"
        } else if module_mode {
            " | Mode=module"
        } else {
            ""
        };
        println!(
            "[RUL CHECK OK] {} | Nodes={} | FusionGroups={} | OutputShape={:?} | ZeroBoundsChecks={} | {cost_inline}{mode_suffix} | Time={elapsed_ns} ns",
            entry.display(),
            summary.node_count,
            summary.fusion_groups,
            summary.output_shape,
            summary.zero_runtime_bounds_checks
        );
    }
    Ok(ExitCode::SUCCESS)
}

fn parse_cap_flag(raw: &str) -> Result<u64, String> {
    let mut mask = 0u64;
    for part in raw.split('|') {
        let tok = part.trim();
        if tok.is_empty() {
            return Err(format!("invalid --cap value `{raw}`"));
        }
        let bit = match tok {
            "none" | "NONE" | "CAP_NONE" => CAP_NONE,
            "net_ring" | "NET_RING" | "CAP_NET_RING" => CAP_NET_RING,
            "storage_dma" | "STORAGE_DMA" | "CAP_STORAGE_DMA" => CAP_STORAGE_DMA,
            "gpu_dispatch" | "GPU_DISPATCH" | "CAP_GPU_DISPATCH" => CAP_GPU_DISPATCH,
            "diverge" | "DIVERGE" | "CAP_DIVERGE" => CAP_DIVERGE,
            "fs_read" | "FS_READ" | "CAP_FS_READ" => CAP_FS_READ,
            "fs_write" | "FS_WRITE" | "CAP_FS_WRITE" => CAP_FS_WRITE,
            "net" | "NET" | "CAP_NET" => CAP_NET,
            "clock" | "CLOCK" | "CAP_CLOCK" => CAP_CLOCK,
            "stdio" | "STDIO" | "CAP_STDIO" => CAP_STDIO,
            "task" | "TASK" | "CAP_TASK" => CAP_TASK,
            "ffi" | "FFI" | "CAP_FFI" => CAP_FFI,
            other => {
                if let Some(hex) = other
                    .strip_prefix("0x")
                    .or_else(|| other.strip_prefix("0X"))
                {
                    if hex.is_empty() {
                        return Err(format!("invalid --cap hex value `{raw}`"));
                    }
                    u64::from_str_radix(hex, 16)
                        .map_err(|_e| format!("invalid --cap hex value `{raw}`"))?
                } else {
                    other.parse::<u64>().map_err(|_e| {
                        format!(
                            "invalid --cap value `{raw}` (expected hex like 0x118 or symbolic mask like STDIO|FS_READ|DIVERGE)"
                        )
                    })?
                }
            }
        };
        mask |= bit;
    }
    Ok(mask)
}

struct ParsedLinkArgs {
    json_mode: bool,
    shared_mode: bool,
    optimize: bool,
    input_paths: Vec<PathBuf>,
    out_path: PathBuf,
    entry_export: Option<String>,
    capability_mask: Option<u64>,
}

fn parse_link_args(args: &[String]) -> Result<ParsedLinkArgs, String> {
    let mut json_mode = false;
    let mut shared_mode = false;
    let mut optimize = false;
    let mut input_paths: Vec<PathBuf> = Vec::new();
    let mut out_path: Option<PathBuf> = None;
    let mut entry_export: Option<String> = None;
    let mut capability_mask: Option<u64> = None;

    let mut i = 0usize;
    while i < args.len() {
        let Some(tok) = args.get(i).map(String::as_str) else {
            break;
        };
        match tok {
            "--json" => {
                json_mode = true;
            }
            "--shared" => {
                shared_mode = true;
            }
            "--optimize" | "-O" => {
                optimize = true;
            }
            "-o" | "--output" => {
                if out_path.is_some() {
                    return Err("duplicate `-o` output path for `rul link`".to_owned());
                }
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| "missing output path after `-o`".to_owned())?;
                out_path = Some(PathBuf::from(val));
            }
            "--entry" => {
                if entry_export.is_some() {
                    return Err("duplicate `--entry` flag for `rul link`".to_owned());
                }
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| "missing export name after `--entry`".to_owned())?;
                entry_export = Some(val.clone());
            }
            "--cap" => {
                if capability_mask.is_some() {
                    return Err("duplicate `--cap` flag for `rul link`".to_owned());
                }
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| "missing hex mask after `--cap`".to_owned())?;
                capability_mask = Some(parse_cap_flag(val)?);
            }
            other if other.starts_with('-') => {
                return Err(format!("unknown flag `{other}` for `rul link`"));
            }
            path_str => {
                input_paths.push(PathBuf::from(path_str));
            }
        }
        i += 1;
    }

    if shared_mode && entry_export.is_some() {
        return Err("cannot combine `--shared` and `--entry` for `rul link`".to_owned());
    }
    if input_paths.is_empty() {
        return Err(
            "usage: rul link [--json] [--shared] <mod1> <mod2> ... -o <out.rl> [--entry <name>] [--cap <hex>]"
                .to_owned(),
        );
    }
    let out_file = out_path.ok_or_else(|| {
        "missing required `-o <out.rl>` output path (usage: rul link [--json] [--shared] <mod1> <mod2> ... -o <out.rl> [--entry <name>] [--cap <hex>])"
            .to_owned()
    })?;

    Ok(ParsedLinkArgs {
        json_mode,
        shared_mode,
        optimize,
        input_paths,
        out_path: out_file,
        entry_export,
        capability_mask,
    })
}

fn link_error_module_index(err: &LinkError) -> Option<usize> {
    match err {
        LinkError::ModuleVerifyFailed { module_index, .. }
        | LinkError::InvalidLinkMetadata { module_index, .. }
        | LinkError::InvalidFfiMetadata { module_index, .. }
        | LinkError::InvalidExportMetadata { module_index, .. }
        | LinkError::UnsupportedColumnarModule { module_index }
        | LinkError::UnsupportedNonFunctionModule { module_index }
        | LinkError::CapabilityEscalation { module_index, .. }
        | LinkError::UnresolvedSymbol { module_index, .. } => Some(*module_index),
        LinkError::DuplicateExport { second_module, .. }
        | LinkError::ConflictingFfiImport { second_module, .. }
        | LinkError::DuplicateCExport { second_module, .. } => Some(*second_module),
        LinkError::FuncSigMismatch {
            importer_module, ..
        }
        | LinkError::FuncRegionEffectMismatch {
            importer_module, ..
        }
        | LinkError::RegionDeclMismatch {
            importer_module, ..
        }
        | LinkError::ChanDeclMismatch {
            importer_module, ..
        } => Some(*importer_module),
        _ => None,
    }
}

fn cmd_link(args: &[String]) -> Result<ExitCode, String> {
    let json_hint = args.iter().any(|a| a == "--json");
    let parsed = match parse_link_args(args) {
        Ok(p) => p,
        Err(e) => {
            if json_hint {
                println!("{}", format_check_json_err("", &e, None));
                return Ok(ExitCode::FAILURE);
            }
            return Err(e);
        }
    };
    let json_mode = parsed.json_mode;
    let out_file = parsed.out_path;
    let out_label = out_file.display().to_string();

    let t0 = Instant::now();
    let mut modules = Vec::with_capacity(parsed.input_paths.len());
    for path in &parsed.input_paths {
        match load_program_with_diag(path) {
            Ok(prog) => modules.push(prog),
            Err((msg, diag)) => {
                let path_label = path.display().to_string();
                if json_mode {
                    println!(
                        "{}",
                        format_check_json_err(&path_label, &msg, diag.as_deref())
                    );
                    return Ok(ExitCode::FAILURE);
                }
                return Err(format!(
                    "{path_label}: {}",
                    format_text_err_with_diag(&msg, diag.as_deref())
                ));
            }
        }
    }

    let link_res = if parsed.shared_mode {
        link_shared_modules(&modules, parsed.capability_mask)
    } else {
        let options = LinkOptions {
            entry_export: parsed.entry_export,
            capability_mask: parsed.capability_mask,
        };
        link_modules(&modules, &options)
    };
    let mut report = match link_res {
        Ok(r) => r,
        Err(link_err) => {
            let msg = link_err.to_string();
            let sdiag = diagnose_link_error_with_modules(&modules, &link_err);
            let file_label = link_error_module_index(&link_err)
                .and_then(|idx| parsed.input_paths.get(idx))
                .map_or_else(|| out_label.clone(), |p| p.display().to_string());
            if json_mode {
                println!("{}", format_check_json_err(&file_label, &msg, Some(&sdiag)));
                return Ok(ExitCode::FAILURE);
            }
            return Err(format_text_err_with_diag(&msg, Some(&sdiag)));
        }
    };
    if parsed.optimize {
        let opt_res = if parsed.shared_mode {
            optimize_shared_library_program(&report.program)
        } else {
            optimize_executable_program(&report.program)
        };
        match opt_res {
            Ok((opt_prog, opt_rep, summary)) => {
                report.program = opt_prog;
                report.summary = summary;
                report.func_count = report
                    .func_count
                    .saturating_sub(opt_rep.eliminated_dead_funcs);
            }
            Err(opt_err) => {
                let msg = opt_err.to_string();
                let sdiag = match &opt_err {
                    OptimizeError::InputVerifyFailed(d) => {
                        Some(diagnose_verify_error(&report.program, d))
                    }
                    OptimizeError::OutputVerifyFailed(_)
                    | OptimizeError::OperandIndexOverflow { .. } => None,
                };
                if json_mode {
                    println!(
                        "{}",
                        format_check_json_err(&out_label, &msg, sdiag.as_ref())
                    );
                    return Ok(ExitCode::FAILURE);
                }
                return Err(format_text_err_with_diag(&msg, sdiag.as_ref()));
            }
        }
    }

    if let Some(parent) = out_file.parent() {
        if !parent.as_os_str().is_empty() {
            if let Err(e) = fs::create_dir_all(parent) {
                let msg = format!("failed to create {}: {e}", parent.display());
                if json_mode {
                    println!("{}", format_check_json_err(&out_label, &msg, None));
                    return Ok(ExitCode::FAILURE);
                }
                return Err(msg);
            }
        }
    }
    let Some(out_str) = out_file.to_str() else {
        let msg = format!("non-UTF8 output path: {}", out_file.display());
        if json_mode {
            println!("{}", format_check_json_err(&out_label, &msg, None));
            return Ok(ExitCode::FAILURE);
        }
        return Err(msg);
    };
    let out_bytes = match save_rl_file(out_str, &report.program) {
        Ok(n) => n,
        Err(e) => {
            let msg = e.to_string();
            if json_mode {
                println!("{}", format_check_json_err(&out_label, &msg, None));
                return Ok(ExitCode::FAILURE);
            }
            return Err(msg);
        }
    };
    let elapsed_ns = t0.elapsed().as_nanos();
    let ffi_import_count = report
        .program
        .decode_ffi_meta()
        .map_or(0, |m| m.imports.len());

    if json_mode {
        println!(
            "{}",
            format_link_json_ok(&out_file, &report, out_bytes, elapsed_ns, ffi_import_count)
        );
    } else {
        let elapsed_us = (elapsed_ns as f64) / 1e3;
        println!(
            "[RUL LINK OK] -> {} ({out_bytes} B) | Cap={:#x} | Modules={} | Funcs={} | Regions={} | ConstData={} B | Time={elapsed_us:.1} us",
            out_file.display(),
            report.capability_mask,
            report.module_count,
            report.func_count,
            report.region_count,
            report.const_data_bytes,
        );
    }
    Ok(ExitCode::SUCCESS)
}

struct ParsedBuildArgs<'a> {
    file_arg: Option<&'a str>,
    target: AotTarget,
    target_cpu: TargetCpu,
    shared: bool,
    optimize: bool,
    header_path: Option<PathBuf>,
    output_path: Option<PathBuf>,
}

fn parse_build_args(args: &[String]) -> Result<ParsedBuildArgs<'_>, String> {
    let mut file_arg: Option<&str> = None;
    let mut target = AotTarget::host();
    let mut target_cpu = TargetCpu::Baseline;
    let mut shared = false;
    let mut optimize = false;
    let mut header_path: Option<PathBuf> = None;
    let mut output_path: Option<PathBuf> = None;
    let mut i = 0usize;
    while i < args.len() {
        let Some(arg) = args.get(i).map(String::as_str) else {
            break;
        };
        if arg == "--target" {
            let val = args.get(i + 1).map(String::as_str).ok_or_else(|| {
                "missing value after `--target` (expected `x86_64`, `aarch64`, `aarch64-macos`, or `x86_64-windows`)"
                    .to_owned()
            })?;
            target = AotTarget::parse(val)?;
            i += 2;
        } else if let Some(val) = arg.strip_prefix("--target=") {
            target = AotTarget::parse(val)?;
            i += 1;
        } else if arg == "--target-cpu" {
            let val = args.get(i + 1).map(String::as_str).ok_or_else(|| {
                "missing value after `--target-cpu` (expected `baseline`/`portable`, `native`, `x86-64-v3`, `x86-64-v3+sha`, `x86-64-v4`, `x86-64-v4+sha`, or `armv8.2-a+crypto`)"
                    .to_owned()
            })?;
            target_cpu = TargetCpu::parse(val)?;
            i += 2;
        } else if let Some(val) = arg.strip_prefix("--target-cpu=") {
            target_cpu = TargetCpu::parse(val)?;
            i += 1;
        } else if arg == "--shared" {
            shared = true;
            i += 1;
        } else if arg == "--optimize" || arg == "-O" {
            optimize = true;
            i += 1;
        } else if arg == "--header" {
            let val = args
                .get(i + 1)
                .map(String::as_str)
                .ok_or_else(|| "missing path after `--header` (expected `<out.h>`)".to_owned())?;
            header_path = Some(PathBuf::from(val));
            i += 2;
        } else if let Some(val) = arg.strip_prefix("--header=") {
            header_path = Some(PathBuf::from(val));
            i += 1;
        } else if arg == "-o" || arg == "--output" {
            let val = args
                .get(i + 1)
                .map(String::as_str)
                .ok_or_else(|| "missing path after `-o` / `--output`".to_owned())?;
            output_path = Some(PathBuf::from(val));
            i += 2;
        } else if let Some(val) = arg
            .strip_prefix("-o=")
            .or_else(|| arg.strip_prefix("--output="))
        {
            output_path = Some(PathBuf::from(val));
            i += 1;
        } else if arg.starts_with('-') {
            return Err(format!(
                "unknown flag `{arg}` for `rul build` (supported: `--optimize`/`-O`, `--shared`, `--header <path.h>`, `-o <out>`, `--target x86_64|aarch64|aarch64-macos|x86_64-windows`, `--target-cpu baseline|native|x86-64-v3|x86-64-v3+sha|x86-64-v4|armv8.2-a+crypto`)"
            ));
        } else if file_arg.is_none() {
            file_arg = Some(arg);
            i += 1;
        } else {
            return Err(format!(
                "unexpected extra argument `{arg}` for `rul build` (usage: `rul build [--optimize|-O] [--shared] [--header <path.h>] [-o <out>] [--target <target>] [--target-cpu <profile>] [file]`)"
            ));
        }
    }
    if header_path.is_some() && !shared {
        return Err("`--header <path.h>` requires `--shared` for `rul build`".to_owned());
    }
    let _ = target_cpu.resolve_features(target)?;
    Ok(ParsedBuildArgs {
        file_arg,
        target,
        target_cpu,
        shared,
        optimize,
        header_path,
        output_path,
    })
}

fn cmd_build(args: &[String]) -> Result<(PathBuf, PathBuf, RulProgram, VerifiedSummary), String> {
    let parsed = parse_build_args(args)?;
    if parsed.shared {
        build_shared_library_for_target(
            parsed.file_arg,
            parsed.target,
            parsed.target_cpu,
            parsed.output_path,
            parsed.header_path,
            parsed.optimize,
        )
    } else {
        build_program_for_target_with_out(
            parsed.file_arg,
            parsed.target,
            parsed.target_cpu,
            parsed.output_path,
            false,
            parsed.optimize,
        )
    }
}

fn build_shared_library_for_target(
    arg: Option<&str>,
    target: AotTarget,
    target_cpu: TargetCpu,
    output_path: Option<PathBuf>,
    header_path: Option<PathBuf>,
    optimize: bool,
) -> Result<(PathBuf, PathBuf, RulProgram, VerifiedSummary), String> {
    let entry = resolve_entry_path(arg)?;
    let t0 = Instant::now();
    let loaded_prog = load_program(&entry)?;
    let (prog, summary) = if optimize {
        let (opt_prog, _rep, summary) =
            optimize_shared_library_program(&loaded_prog).map_err(|e| match e {
                OptimizeError::InputVerifyFailed(ref d) => {
                    let sdiag = diagnose_verify_error(&loaded_prog, d);
                    format_text_err_with_diag(&d.to_string(), Some(&sdiag))
                }
                other => other.to_string(),
            })?;
        (opt_prog, summary)
    } else {
        let summary = verify_shared_library(&loaded_prog).map_err(|e| {
            let sdiag = diagnose_verify_error(&loaded_prog, &e);
            format_text_err_with_diag(&e.to_string(), Some(&sdiag))
        })?;
        (loaded_prog, summary)
    };

    let stem = entry
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("program");
    let (rl_out, so_out) = if let Some(custom_so) = output_path {
        if let Some(parent) = custom_so.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
            }
        }
        (entry.clone(), custom_so)
    } else {
        let build_dir = PathBuf::from("build");
        fs::create_dir_all(&build_dir).map_err(|e| format!("failed to create build/: {e}"))?;
        let rl_path = build_dir.join(format!("{stem}.rl"));
        let rl_str = rl_path
            .to_str()
            .ok_or_else(|| "invalid UTF-8 output path".to_owned())?;
        let _ = save_rl_file(rl_str, &prog).map_err(|e| e.to_string())?;
        let prefix = target.shared_lib_prefix();
        let ext = target.shared_lib_extension();
        (rl_path, build_dir.join(format!("{prefix}{stem}.{ext}")))
    };

    let aot_rep = compile_shared_lib_elf64_with_options(
        &prog,
        &so_out,
        AotCompileOptions::with_target_cpu(target, target_cpu),
    )
    .map_err(|e| e.to_string())?;

    let header_note = if let Some(ref h_path) = header_path {
        if let Some(parent) = h_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
            }
        }
        let header_src = generate_c_header(&prog).map_err(|e| e.to_string())?;
        fs::write(h_path, header_src.as_bytes())
            .map_err(|e| format!("failed to write {}: {e}", h_path.display()))?;
        format!(" + {} ({} B C header)", h_path.display(), header_src.len())
    } else {
        String::new()
    };

    let total_us = t0.elapsed().as_secs_f64() * 1e6;
    let export_count = prog.decode_export_meta().map_or(0, |m| m.exports.len());
    let fmt_label = if aot_rep.target.is_pe() {
        "PE32+ DLL"
    } else if aot_rep.target.is_macho() {
        "Mach-O 64 MH_DYLIB"
    } else {
        "ELF64 ET_DYN"
    };
    println!(
        "[RUL BUILD SHARED OK] {} -> {} ({} B {fmt_label} {}, Exports={export_count}, SIMD={}, AVX2={}){header_note} | TargetCpu={} | CpuFeatures={} | RlSha256={} | Nodes={} | Verify={} ns | Codegen={} ns | Total={total_us:.1} us",
        entry.display(),
        so_out.display(),
        aot_rep.elf_bytes,
        aot_rep.target,
        aot_rep.simd_vectorized,
        aot_rep.avx2_vectorized,
        aot_rep.target_cpu,
        aot_rep.cpu_features,
        aot_rep.rl_sha256_hex(),
        summary.node_count,
        aot_rep.verify_ns,
        aot_rep.codegen_ns
    );
    Ok((rl_out, so_out, prog, summary))
}

fn build_program(
    arg: Option<&str>,
    target_cpu: TargetCpu,
    status_to_stderr: bool,
) -> Result<(PathBuf, PathBuf, RulProgram, VerifiedSummary), String> {
    build_program_for_target_with_out(
        arg,
        AotTarget::host(),
        target_cpu,
        None,
        status_to_stderr,
        false,
    )
}

fn build_program_for_target_with_out(
    arg: Option<&str>,
    target: AotTarget,
    target_cpu: TargetCpu,
    output_path: Option<PathBuf>,
    status_to_stderr: bool,
    optimize: bool,
) -> Result<(PathBuf, PathBuf, RulProgram, VerifiedSummary), String> {
    let entry = resolve_entry_path(arg)?;
    let t0 = Instant::now();
    let loaded_prog = load_program(&entry)?;
    let (prog, summary) = if optimize {
        let (opt_prog, _rep, summary) =
            optimize_executable_program(&loaded_prog).map_err(|e| e.to_string())?;
        (opt_prog, summary)
    } else {
        let summary = verify_program(&loaded_prog).map_err(|e| e.to_string())?;
        (loaded_prog, summary)
    };

    let stem = entry
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("program");
    let (rl_out, exe_out, rl_bytes) = if let Some(custom_exe) = output_path {
        if let Some(parent) = custom_exe.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
            }
        }
        let rl_len = prog.to_rl_bytes().len();
        (entry.clone(), custom_exe, rl_len)
    } else {
        let build_dir = PathBuf::from("build");
        fs::create_dir_all(&build_dir).map_err(|e| format!("failed to create build/: {e}"))?;
        let rl_path = build_dir.join(format!("{stem}.rl"));
        let rl_str = rl_path
            .to_str()
            .ok_or_else(|| "invalid UTF-8 output path".to_owned())?;
        let n = save_rl_file(rl_str, &prog).map_err(|e| e.to_string())?;
        let exe_name = if target.is_pe() {
            format!("{stem}.exe")
        } else {
            stem.to_owned()
        };
        (rl_path, build_dir.join(exe_name), n)
    };
    let aot_rep = compile_rl_to_executable_with_options(
        &prog,
        &exe_out,
        AotCompileOptions::with_target_cpu(target, target_cpu),
    )
    .map_err(|e| e.to_string())?;
    let total_us = t0.elapsed().as_secs_f64() * 1e6;
    let fmt_label = if aot_rep.target.is_pe() {
        "PE32+"
    } else if aot_rep.target.is_macho() {
        "Mach-O 64"
    } else {
        "ELF64"
    };

    if status_to_stderr {
        eprintln!(
            "[RUL BUILD OK] {} -> {} ({rl_bytes} B) + {} ({} B {fmt_label} {}, SIMD={}, AVX2={}) | TargetCpu={} | CpuFeatures={} | RlSha256={} | Nodes={} | Verify={} ns | Codegen={} ns | Total={total_us:.1} us",
            entry.display(),
            rl_out.display(),
            exe_out.display(),
            aot_rep.elf_bytes,
            aot_rep.target,
            aot_rep.simd_vectorized,
            aot_rep.avx2_vectorized,
            aot_rep.target_cpu,
            aot_rep.cpu_features,
            aot_rep.rl_sha256_hex(),
            summary.node_count,
            aot_rep.verify_ns,
            aot_rep.codegen_ns
        );
    } else {
        println!(
            "[RUL BUILD OK] {} -> {} ({rl_bytes} B) + {} ({} B {fmt_label} {}, SIMD={}, AVX2={}) | TargetCpu={} | CpuFeatures={} | RlSha256={} | Nodes={} | Verify={} ns | Codegen={} ns | Total={total_us:.1} us",
            entry.display(),
            rl_out.display(),
            exe_out.display(),
            aot_rep.elf_bytes,
            aot_rep.target,
            aot_rep.simd_vectorized,
            aot_rep.avx2_vectorized,
            aot_rep.target_cpu,
            aot_rep.cpu_features,
            aot_rep.rl_sha256_hex(),
            summary.node_count,
            aot_rep.verify_ns,
            aot_rep.codegen_ns
        );
    }
    Ok((rl_out, exe_out, prog, summary))
}

fn load_or_synthesize_arenas_in_dir(
    prog: &RulProgram,
    data_dir: &Path,
) -> Result<(Vec<Vec<f64>>, bool), String> {
    if prog.arenas.is_empty() {
        return Ok((Vec::new(), false));
    }
    // Load every declared arena from `<data_dir>/arena_<idx>.bin`, for any arena
    // count. Real user data must never be silently replaced by synthetic
    // data: a program that declares N arenas runs on the user's N columns,
    // fails loudly, or — only when no arena files exist at all — runs on
    // clearly-labelled synthetic demo data.
    let mut cols: Vec<Vec<f64>> = Vec::with_capacity(prog.arenas.len());
    let mut loaded = 0usize;
    for (idx, desc) in prog.arenas.iter().enumerate() {
        let path = data_dir.join(format!("arena_{idx}.bin"));
        if path.exists() {
            let col = read_bounded_f64_column(&path, desc.element_count as usize)
                .map_err(|e| format!("arena #{idx}: {e}"))?;
            cols.push(col);
            loaded += 1;
        }
    }
    if !prog.arenas.is_empty() && loaded == prog.arenas.len() {
        return Ok((cols, false));
    }
    if loaded > 0 {
        return Err(format!(
            "found data files for {loaded} of {} declared arenas; refusing to mix real and synthetic data — provide data/arena_<idx>.bin for every arena, or remove all arena files to run on synthetic demo data",
            prog.arenas.len()
        ));
    }

    eprintln!(
        "[RUL WARN] No data/arena_*.bin files found — executing on SYNTHETIC demo data; results are NOT computed from user data."
    );
    for (idx, desc) in prog.arenas.iter().enumerate() {
        let len = desc.element_count as usize;
        let col: Vec<f64> = (0..len)
            .map(|i| {
                let v = ((i.saturating_mul(idx.saturating_add(1))) % 250) as f64;
                v + 0.5
            })
            .collect();
        cols.push(col);
    }

    Ok((cols, true))
}

fn load_or_synthesize_arenas(prog: &RulProgram) -> Result<(Vec<Vec<f64>>, bool), String> {
    load_or_synthesize_arenas_in_dir(prog, Path::new("data"))
}

fn prepare_aot_arena_file(
    cols: &[Vec<f64>],
    data_dir: &Path,
    is_synthetic: bool,
) -> Result<PathBuf, String> {
    // Fast zero-copy path: when a single real arena file is exactly sized on disk,
    // pass `data/arena_0.bin` directly to the standalone ELF64 binary without rewriting `build/arena_input.bin`.
    if !is_synthetic && cols.len() == 1 {
        if let Some(first_col) = cols.first() {
            let direct_path = data_dir.join("arena_0.bin");
            let expected_bytes = u64::try_from(first_col.len().saturating_mul(8)).unwrap_or(0);
            if let Ok(meta) = fs::metadata(&direct_path) {
                if meta.len() == expected_bytes {
                    return Ok(direct_path);
                }
            }
        }
    }

    let build_dir = PathBuf::from("build");
    fs::create_dir_all(&build_dir).map_err(|e| format!("failed to create build/: {e}"))?;
    let combined_path = build_dir.join("arena_input.bin");
    let refs: Vec<&[f64]> = cols.iter().map(Vec::as_slice).collect();
    write_arena_data_file(&combined_path, &refs).map_err(|e| e.to_string())?;
    Ok(combined_path)
}

fn scalar_outputs_equivalent(output_elem: ElemType, expected_bits: u64, actual_bits: u64) -> bool {
    match output_elem {
        ElemType::F64 => {
            scalars_equivalent_f64(f64::from_bits(expected_bits), f64::from_bits(actual_bits))
        }
        ElemType::I64 | ElemType::U8 | ElemType::BoolMask => expected_bits == actual_bits,
    }
}

fn read_bounded_input_bytes(reader: impl Read, max_len: u32) -> Result<Vec<u8>, String> {
    let cap_bytes = u64::from(max_len).saturating_add(1);
    let mut buf = Vec::new();
    reader
        .take(cap_bytes)
        .read_to_end(&mut buf)
        .map_err(|e| format!("failed to read stdin for input region: {e}"))?;
    Ok(buf)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RunMode {
    Default,
    Tier0,
    DiffRo,
}

struct ParsedRunArgs<'a> {
    mode: RunMode,
    target_cpu: TargetCpu,
    file_arg: Option<&'a str>,
    has_user_args: bool,
    user_args: Vec<Vec<u8>>,
}

fn parse_run_args(args: &[String]) -> Result<ParsedRunArgs<'_>, String> {
    let mut mode = RunMode::Default;
    let mut target_cpu = TargetCpu::Baseline;
    let mut file_arg: Option<&str> = None;
    let mut has_user_args = false;
    let mut user_args: Vec<Vec<u8>> = Vec::new();

    let mut i = 0usize;
    while i < args.len() {
        let Some(tok) = args.get(i).map(String::as_str) else {
            break;
        };
        if tok == "--" {
            has_user_args = true;
            for raw in args.get(i + 1..).unwrap_or(&[]) {
                user_args.push(raw.as_bytes().to_vec());
            }
            break;
        }
        if tok == "--target-cpu" {
            let val = args.get(i + 1).map(String::as_str).ok_or_else(|| {
                "missing value after `--target-cpu` (expected `baseline`/`portable`, `native`, `x86-64-v3`, `x86-64-v3+sha`, `x86-64-v4`, `x86-64-v4+sha`, or `armv8.2-a+crypto`)"
                    .to_owned()
            })?;
            target_cpu = TargetCpu::parse(val)?;
            i += 2;
            continue;
        }
        if let Some(val) = tok.strip_prefix("--target-cpu=") {
            target_cpu = TargetCpu::parse(val)?;
            i += 1;
            continue;
        }
        match tok {
            "--tier0" => {
                if mode == RunMode::DiffRo {
                    return Err("cannot combine `--tier0` and `--diff-ro` for `rul run`".to_owned());
                }
                mode = RunMode::Tier0;
            }
            "--diff-ro" => {
                if mode == RunMode::Tier0 {
                    return Err("cannot combine `--tier0` and `--diff-ro` for `rul run`".to_owned());
                }
                mode = RunMode::DiffRo;
            }
            other if other.starts_with('-') => {
                return Err(format!("unknown flag `{other}` for `rul run`"));
            }
            path_str => {
                if file_arg.is_none() {
                    file_arg = Some(path_str);
                } else {
                    return Err(format!(
                        "unexpected extra argument `{path_str}` for `rul run` (use `--` before program arguments)"
                    ));
                }
            }
        }
        i += 1;
    }

    let _ = target_cpu.resolve_features(AotTarget::host())?;
    Ok(ParsedRunArgs {
        mode,
        target_cpu,
        file_arg,
        has_user_args,
        user_args,
    })
}

fn runtime_value_to_bits(val: &RuntimeValue) -> u64 {
    match val.as_typed_scalar() {
        Some(ts) => ts.bits,
        None => match val {
            RuntimeValue::ColumnF64(c) => c.iter().copied().sum::<f64>().to_bits(),
            RuntimeValue::ColumnMask(m) => (m.iter().filter(|&&b| b).count() as f64).to_bits(),
            RuntimeValue::Scalar(v) => v.to_bits(),
            RuntimeValue::TypedScalar(ts) => ts.bits,
        },
    }
}

fn exit_code_from_i32(code: i32) -> ExitCode {
    let clamped = code.clamp(0, 255);
    #[expect(clippy::cast_sign_loss, reason = "clamped to 0..=255")]
    let byte = clamped as u8;
    ExitCode::from(byte)
}

fn read_stdin_for_program(prog: &RulProgram) -> Result<Vec<u8>, String> {
    if (prog.capability_mask & CAP_STDIO) != 0 {
        let mut buf = Vec::new();
        io::stdin()
            .read_to_end(&mut buf)
            .map_err(|e| format!("failed to read stdin: {e}"))?;
        Ok(buf)
    } else if let Some(max_len) = prog.input_region_max_len() {
        read_bounded_input_bytes(io::stdin(), max_len)
    } else {
        Ok(Vec::new())
    }
}

fn spawn_native_streaming(exe_path: &Path, user_args: &[Vec<u8>]) -> Result<ExitCode, String> {
    let mut attempt = 0u32;
    let status = loop {
        let mut cmd = Command::new(exe_path);
        for arg in user_args {
            #[cfg(unix)]
            cmd.arg(OsStr::from_bytes(arg));
            #[cfg(not(unix))]
            cmd.arg(String::from_utf8_lossy(arg).as_ref());
        }
        cmd.stdin(Stdio::inherit())
            .stdout(Stdio::inherit())
            .stderr(Stdio::inherit());
        match cmd.status() {
            Ok(st) => break st,
            Err(e) if e.raw_os_error() == Some(26) && attempt < 64 => {
                attempt += 1;
                std::thread::sleep(std::time::Duration::from_micros(250));
            }
            Err(e) => {
                return Err(format!("failed to execute {}: {e}", exe_path.display()));
            }
        }
    };
    match status.code() {
        Some(code) => Ok(exit_code_from_i32(code)),
        None => Err(format!(
            "native executable {} terminated by signal",
            exe_path.display()
        )),
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "handles default pure dual-verify, single-run native OS I/O, --tier0, and --diff-ro modes"
)]
fn cmd_run(args: &[String]) -> Result<ExitCode, String> {
    let parsed = parse_run_args(args)?;
    let entry = resolve_entry_path(parsed.file_arg)?;
    let prog = load_program(&entry)?;
    let summary = verify_program(&prog).map_err(|e| e.to_string())?;
    let has_os_io = (prog.capability_mask & CAP_OS_IO_MASK) != 0;

    // `--diff-ro` rejects programs declaring mutating or non-deterministic OS capabilities.
    if parsed.mode == RunMode::DiffRo {
        let forbidden = prog.capability_mask & (CAP_FS_WRITE | CAP_NET | CAP_CLOCK | CAP_FFI);
        if forbidden != 0 {
            return Err(format!(
                "`rul run --diff-ro` forbids programs declaring CAP_FS_WRITE, CAP_NET, CAP_CLOCK, or CAP_FFI (found forbidden bits {forbidden:#x} in capability_mask {:#x})",
                prog.capability_mask
            ));
        }
        let (_rl_path, exe_path, prog, summary) =
            build_program(parsed.file_arg, parsed.target_cpu, true)?;
        let (cols, _is_synthetic) = load_or_synthesize_arenas(&prog)?;
        let refs: Vec<&[f64]> = cols.iter().map(Vec::as_slice).collect();
        let stdin_bytes = read_stdin_for_program(&prog)?;
        let io_env = Tier0IoEnv {
            args: &parsed.user_args,
            stdin: &stdin_bytes,
            cwd: None,
        };
        let t0 = execute_tier0_with_io(&prog, &refs, &io_env).map_err(|e| e.to_string())?;
        let t_aot = Instant::now();
        let aot = run_compiled_executable_with_io(&exe_path, &parsed.user_args, &stdin_bytes, None)
            .map_err(|e| e.to_string())?;
        let aot_us = t_aot.elapsed().as_secs_f64() * 1e6;

        if t0.exit_code != aot.exit_code {
            return Err(format!(
                "[RUL RUN ERROR] --diff-ro exit code mismatch: Tier0={} != Native ELF64={}",
                t0.exit_code, aot.exit_code
            ));
        }
        if t0.stderr != aot.stderr {
            return Err(format!(
                "[RUL RUN ERROR] --diff-ro stderr mismatch: Tier0 len={} != Native ELF64 len={}",
                t0.stderr.len(),
                aot.stderr.len()
            ));
        }
        if let Some(rep) = t0.report {
            if prog.has_output_region() {
                let mut expected_stdout = t0.stdout;
                expected_stdout.extend_from_slice(rep.output_bytes.as_deref().unwrap_or(&[]));
                if expected_stdout != aot.stdout {
                    return Err(format!(
                        "[RUL RUN ERROR] --diff-ro stdout mismatch (OutputRegion): Tier0 len={} != Native ELF64 len={}",
                        expected_stdout.len(),
                        aot.stdout.len()
                    ));
                }
                io::stdout()
                    .write_all(&aot.stdout)
                    .map_err(|e| format!("failed to write stdout: {e}"))?;
                io::stderr()
                    .write_all(&aot.stderr)
                    .map_err(|e| format!("failed to write stderr: {e}"))?;
                return Ok(exit_code_from_i32(aot.exit_code));
            }
            if aot.stdout.len() < 8 {
                return Err(format!(
                    "[RUL RUN ERROR] --diff-ro expected at least 8 trailing scalar bytes on AOT stdout, got {}",
                    aot.stdout.len()
                ));
            }
            let split_at = aot.stdout.len() - 8;
            let (aot_stream_stdout, aot_scalar_slice) = aot.stdout.split_at(split_at);
            if t0.stdout.as_slice() != aot_stream_stdout {
                return Err(format!(
                    "[RUL RUN ERROR] --diff-ro stdout mismatch: Tier0 len={} != Native ELF64 len={}",
                    t0.stdout.len(),
                    aot_stream_stdout.len()
                ));
            }
            let aot_bits = u64::from_le_bytes(aot_scalar_slice.try_into().map_err(|_e| {
                "[RUL RUN ERROR] failed to decode 8-byte scalar return".to_owned()
            })?);
            let tier0_bits = runtime_value_to_bits(&rep.output);
            if !scalar_outputs_equivalent(summary.output_elem, tier0_bits, aot_bits) {
                return Err(format!(
                    "[RUL RUN ERROR] --diff-ro scalar mismatch ({:?}): Tier0=0x{tier0_bits:016x} != Native ELF64=0x{aot_bits:016x}",
                    summary.output_elem
                ));
            }
            if has_os_io || parsed.has_user_args {
                io::stdout()
                    .write_all(aot_stream_stdout)
                    .map_err(|e| format!("failed to write stdout: {e}"))?;
                io::stderr()
                    .write_all(&aot.stderr)
                    .map_err(|e| format!("failed to write stderr: {e}"))?;
            } else {
                print_scalar_run_ok(summary.output_elem, tier0_bits, aot_us);
            }
            return Ok(exit_code_from_i32(aot.exit_code));
        }
        // Early exit via SysExit(code): assert exact byte-identical stdout, stderr, and exit_code.
        if t0.stdout != aot.stdout {
            return Err(format!(
                "[RUL RUN ERROR] --diff-ro stdout mismatch: Tier0 len={} != Native ELF64 len={}",
                t0.stdout.len(),
                aot.stdout.len()
            ));
        }
        io::stdout()
            .write_all(&aot.stdout)
            .map_err(|e| format!("failed to write stdout: {e}"))?;
        io::stderr()
            .write_all(&aot.stderr)
            .map_err(|e| format!("failed to write stderr: {e}"))?;
        return Ok(exit_code_from_i32(aot.exit_code));
    }

    // `--tier0`: execute once in Tier 0 reference interpreter (no duplicate side-effects).
    if parsed.mode == RunMode::Tier0 {
        let (cols, _is_synthetic) = load_or_synthesize_arenas(&prog)?;
        let refs: Vec<&[f64]> = cols.iter().map(Vec::as_slice).collect();
        let stdin_bytes = read_stdin_for_program(&prog)?;
        let io_env = Tier0IoEnv {
            args: &parsed.user_args,
            stdin: &stdin_bytes,
            cwd: None,
        };
        let t0 = execute_tier0_with_io(&prog, &refs, &io_env).map_err(|e| e.to_string())?;
        io::stdout()
            .write_all(&t0.stdout)
            .map_err(|e| format!("failed to write stdout: {e}"))?;
        io::stderr()
            .write_all(&t0.stderr)
            .map_err(|e| format!("failed to write stderr: {e}"))?;
        if let Some(rep) = t0.report {
            if prog.has_output_region() {
                io::stdout()
                    .write_all(rep.output_bytes.as_deref().unwrap_or(&[]))
                    .map_err(|e| format!("failed to write output region to stdout: {e}"))?;
            } else if !has_os_io && !parsed.has_user_args {
                let bits = runtime_value_to_bits(&rep.output);
                print_scalar_run_ok(
                    summary.output_elem,
                    bits,
                    rep.telemetry.exec_ns as f64 / 1000.0,
                );
            }
        }
        return Ok(exit_code_from_i32(t0.exit_code));
    }

    // Default mode with OS I/O capabilities or explicit `-- <args...>`:
    // build and execute the native ELF64 binary ONCE with streaming stdio & exit-code propagation.
    if has_os_io || parsed.has_user_args {
        let (_rl_path, exe_path, _prog, _summary) =
            build_program(parsed.file_arg, parsed.target_cpu, true)?;
        return spawn_native_streaming(&exe_path, &parsed.user_args);
    }

    // Pure compute default mode (`(cap & CAP_OS_IO_MASK) == 0` and no `-- <args...>`):
    // preserve v0.6 automatic dual Tier 0 == ELF64 AOT (and Tier 2 for columnar) execution.
    let (_rl_path, exe_path, prog, summary) =
        build_program(parsed.file_arg, parsed.target_cpu, prog.has_output_region())?;
    let (cols, is_synthetic) = load_or_synthesize_arenas(&prog)?;
    let refs: Vec<&[f64]> = cols.iter().map(Vec::as_slice).collect();

    if prog.uses_structured_control_or_locals() {
        let stdin_bytes = if let Some(max_len) = prog.input_region_max_len() {
            read_bounded_input_bytes(io::stdin(), max_len)?
        } else {
            Vec::new()
        };
        let tier0 = execute_tier0_interpreter_with_input(&prog, &refs, &stdin_bytes)
            .map_err(|e| e.to_string())?;
        let t_aot = Instant::now();
        if prog.has_output_region() {
            let aot_bytes = run_compiled_structured_executable(&exe_path, &stdin_bytes)
                .map_err(|e| e.to_string())?;
            let t0_bytes = tier0.output_bytes.as_deref().unwrap_or(&[]);
            if t0_bytes != aot_bytes.as_slice() {
                return Err(format!(
                    "[RUL RUN ERROR] differential equivalence failed (OutputRegion): Tier0 len={} != Native ELF64 len={}",
                    t0_bytes.len(),
                    aot_bytes.len()
                ));
            }
            io::stdout()
                .write_all(&aot_bytes)
                .map_err(|e| format!("failed to write output region to stdout: {e}"))?;
            return Ok(ExitCode::SUCCESS);
        }
        let aot_bytes = if prog.has_io_regions() {
            run_compiled_structured_executable(&exe_path, &stdin_bytes)
                .map_err(|e| e.to_string())?
        } else {
            run_compiled_scalar_executable(&exe_path)
                .map_err(|e| e.to_string())?
                .to_le_bytes()
                .to_vec()
        };
        let aot_us = t_aot.elapsed().as_secs_f64() * 1e6;
        let aot_bits = u64::from_le_bytes(aot_bytes.as_slice().try_into().map_err(|_e| {
            format!(
                "[RUL RUN ERROR] expected 8-byte scalar output, got {} bytes",
                aot_bytes.len()
            )
        })?);
        let tier0_bits = runtime_value_to_bits(&tier0.output);
        if !scalar_outputs_equivalent(summary.output_elem, tier0_bits, aot_bits) {
            return Err(format!(
                "[RUL RUN ERROR] differential equivalence failed ({:?}): Tier0 Oracle=0x{tier0_bits:016x}, Native ELF64=0x{aot_bits:016x}",
                summary.output_elem,
            ));
        }
        print_scalar_run_ok(summary.output_elem, tier0_bits, aot_us);
        return Ok(ExitCode::SUCCESS);
    }

    let arena_file = prepare_aot_arena_file(&cols, Path::new("data"), is_synthetic)?;
    let tier0 = execute_tier0_interpreter(&prog, &refs).map_err(|e| e.to_string())?;
    let tier2 = execute_tier2_fused(&prog, &refs).map_err(|e| e.to_string())?;

    let t_aot = Instant::now();
    let aot_val = run_compiled_executable(&exe_path, &arena_file).map_err(|e| e.to_string())?;
    let aot_us = t_aot.elapsed().as_secs_f64() * 1e6;

    let tier0_scalar = match tier0.output {
        RuntimeValue::Scalar(v) => v,
        RuntimeValue::TypedScalar(ts) => f64::from_bits(ts.bits),
        RuntimeValue::ColumnF64(ref c) => c.iter().copied().sum(),
        RuntimeValue::ColumnMask(ref m) => m.iter().filter(|&&b| b).count() as f64,
    };
    let tier2_scalar = match tier2.output {
        RuntimeValue::Scalar(v) => v,
        RuntimeValue::TypedScalar(ts) => f64::from_bits(ts.bits),
        RuntimeValue::ColumnF64(ref c) => c.iter().copied().sum(),
        RuntimeValue::ColumnMask(ref m) => m.iter().filter(|&&b| b).count() as f64,
    };

    if !tier2_scalar_matches_tier0(&prog, &refs, tier0_scalar, tier2_scalar)
        || !scalars_equivalent_f64(tier0_scalar, aot_val)
    {
        return Err(format!(
            "[RUL RUN ERROR] differential equivalence failed: Tier0 Oracle={tier0_scalar:.6}, Tier2={tier2_scalar:.6}, Native ELF64={aot_val:.6}"
        ));
    }

    println!(
        "[RUL RUN OK] Output={tier2_scalar:.6} (Tier0 Oracle={tier0_scalar:.6}, Native ELF64={aot_val:.6} in {aot_us:.1} us)"
    );
    println!(
        "[TELEMETRY]  verify_ns={} | tier2_exec_ns={} | bw={:.2} GB/s | interm_alloc={} B | reward={:.2}",
        tier2.telemetry.verify_ns,
        tier2.telemetry.exec_ns,
        tier2.telemetry.effective_bandwidth_gbps,
        tier2.telemetry.intermediate_bytes_allocated,
        tier2.telemetry.reward_score
    );
    Ok(ExitCode::SUCCESS)
}

fn print_scalar_run_ok(output_elem: ElemType, bits: u64, exec_us: f64) {
    match output_elem {
        ElemType::I64 => {
            let out_i64 = i64::from_ne_bytes(bits.to_ne_bytes());
            println!(
                "[RUL RUN OK] Output_i64={out_i64} (bits=0x{bits:016x}, Native ELF64 in {exec_us:.1} us)"
            );
        }
        ElemType::U8 => {
            let out_u8 = (bits & 0xFF) as u8;
            println!(
                "[RUL RUN OK] Output_u8={out_u8} (bits=0x{bits:016x}, Native ELF64 in {exec_us:.1} us)"
            );
        }
        ElemType::BoolMask => {
            let out_bool = bits != 0;
            println!(
                "[RUL RUN OK] Output_bool={out_bool} (bits=0x{bits:016x}, Native ELF64 in {exec_us:.1} us)"
            );
        }
        ElemType::F64 => {
            let scalar = f64::from_bits(bits);
            println!(
                "[RUL RUN OK] Output={scalar:.6} (bits=0x{bits:016x}, Native ELF64 in {exec_us:.1} us)"
            );
        }
    }
}

fn cmd_autotune(arg: Option<&str>) -> Result<(), String> {
    let entry = resolve_entry_path(arg)?;
    let mut prog = load_program(&entry)?;
    let (cols, _is_synthetic) = load_or_synthesize_arenas(&prog)?;
    let refs: Vec<&[f64]> = cols.iter().map(Vec::as_slice).collect();
    let report = autotune_schedule(&mut prog, &refs, None).map_err(|e| e.to_string())?;
    println!(
        "[RUL AUTOTUNE OK] BestPolicy={:?} (group={}) | ExecNs={} | Bandwidth={:.2} GB/s | RewardScore={:.2}",
        report.best_schedule.policy,
        report.best_schedule.fusion_group,
        report.best_telemetry.exec_ns,
        report.best_telemetry.effective_bandwidth_gbps,
        report.best_telemetry.reward_score
    );
    for c in &report.candidates {
        println!(
            "  - Policy={:<12} | ExecNs={:<8} | BW={:>6.2} GB/s | Reward={:.2}",
            format!("{:?}", c.policy),
            c.telemetry.exec_ns,
            c.telemetry.effective_bandwidth_gbps,
            c.telemetry.reward_score
        );
    }
    Ok(())
}

fn cmd_trace(arg: Option<&str>) -> Result<(), String> {
    let entry = resolve_entry_path(arg)?;
    let prog = load_program(&entry)?;
    let (cols, _is_synthetic) = load_or_synthesize_arenas(&prog)?;
    let refs: Vec<&[f64]> = cols.iter().map(Vec::as_slice).collect();
    let report = trace_program(&prog, &refs).map_err(|e| e.to_string())?;
    print!("{}", format_trace_table(&report));
    Ok(())
}

fn print_graph_help() {
    println!(
        "\
USAGE:
    rul graph [--format dot|mermaid|json] [--output <path>] [file]

ARGS:
    [file]              Input .rl binary or .rul symbolic source
                        (defaults to src/main.rul, like `rul inspect`)

OPTIONS:
    --format <fmt>      Output format: json (default, for agent/tool consumers),
                        dot (Graphviz DOT), or mermaid (GitHub-renderable flowchart)
    --output <path>     Write the export to <path> instead of stdout
    -h, --help          Show this help message"
    );
}

fn cmd_graph(args: &[String]) -> Result<ExitCode, String> {
    let mut format = GraphFormat::Json;
    let mut output_path: Option<PathBuf> = None;
    let mut file_arg: Option<&str> = None;

    let mut idx = 0usize;
    while idx < args.len() {
        let raw = args.get(idx).map(String::as_str).unwrap_or("");
        if raw == "-h" || raw == "--help" {
            print_graph_help();
            return Ok(ExitCode::SUCCESS);
        }
        let (flag, inline_val) = match raw.split_once('=') {
            Some((k, v)) if k.starts_with("--") => (k, Some(v)),
            _ => (raw, None),
        };
        match flag {
            "--format" => {
                let v = match inline_val {
                    Some(v) => v,
                    None => {
                        idx += 1;
                        args.get(idx).map(String::as_str).ok_or_else(|| {
                            "missing value for `--format` in `rul graph`".to_owned()
                        })?
                    }
                };
                format = GraphFormat::parse(v).ok_or_else(|| {
                    format!("unknown graph format `{v}` (expected `dot`, `mermaid`, or `json`)")
                })?;
            }
            "--output" => {
                let v = match inline_val {
                    Some(v) => v,
                    None => {
                        idx += 1;
                        args.get(idx).map(String::as_str).ok_or_else(|| {
                            "missing value for `--output` in `rul graph`".to_owned()
                        })?
                    }
                };
                output_path = Some(PathBuf::from(v));
            }
            other if !other.starts_with('-') && inline_val.is_none() => {
                if file_arg.is_some() {
                    return Err(format!(
                        "unexpected extra argument `{other}` for `rul graph` (run `rul graph --help`)"
                    ));
                }
                file_arg = Some(other);
            }
            other => {
                return Err(format!(
                    "unknown argument `{other}` for `rul graph` (run `rul graph --help`)"
                ));
            }
        }
        idx += 1;
    }

    let entry = resolve_entry_path(file_arg)?;
    let prog = load_program_with_diag(&entry)
        .map_err(|(msg, diag)| format_text_err_with_diag(&msg, diag.as_deref()))?;
    let graph = build_program_graph(&prog);
    if format != GraphFormat::Json && graph.exceeds_human_readable() {
        eprintln!(
            "[RUL GRAPH] notice: {} nodes exceeds the human-readable range ({} nodes); the full {} export is still emitted",
            graph.node_count,
            HUMAN_READABLE_NODE_LIMIT,
            format.as_str()
        );
    }
    let rendered = graph.render(format);
    match output_path {
        Some(path) => {
            fs::write(&path, rendered)
                .map_err(|e| format!("failed to write {}: {e}", path.display()))?;
        }
        None => print!("{rendered}"),
    }
    Ok(ExitCode::SUCCESS)
}

fn print_report_issue_help() {
    println!(
        "\
USAGE:
    rul report-issue --category <cat> --title <text> --summary <text> [OPTIONS]

OPTIONS:
    --target <auto|rul|project>  Destination repository routing (default: auto)
    --repo <owner/repo>          Explicit GitHub repository override for project target
    --project-dir <dir>          Git checkout directory for resolving origin (default: .)
    --category <cat>             differential_mismatch | aot_codegen_error | linker_internal_error |
                                 roundtrip_mismatch | stdlib_bug | project_runtime_error |
                                 project_test_failure | project_logic_bug
    --title <text>               Concise issue title (<= 200 chars)
    --summary <text>             Problem summary (<= 8192 bytes)
    --expected <text>            Optional expected behavior (<= 8192 bytes)
    --actual <text>              Optional observed behavior (<= 8192 bytes)
    --log <text>                 Optional diagnostic or log excerpt (<= 8192 bytes)
    --file <path.rul|path.rl>    Optional .rul or .rl reproducer file
    --submit                     Submit to GitHub (defaults to safe preview when omitted)
    --confirm-token <token>      Exact confirm_token from preview (required with --submit)
    --yes                        Confirm explicit user approval (required with --submit)
    --allow-duplicate            Allow submitting even when a matching fingerprint issue exists
    --json                       Emit machine-readable JSON output
    -h, --help                   Show this help message"
    );
}

fn read_bounded_rul_file(path: &Path) -> Result<String, String> {
    let file = File::open(path).map_err(|e| format!("failed to open {}: {e}", path.display()))?;
    let mut buf = Vec::new();
    let max_limit = MAX_ISSUE_RUL_SOURCE_BYTES as u64;
    file.take(max_limit.saturating_add(1))
        .read_to_end(&mut buf)
        .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    if buf.len() > MAX_ISSUE_RUL_SOURCE_BYTES {
        return Err(format!(
            "reproducer file {} exceeds {MAX_ISSUE_RUL_SOURCE_BYTES}-byte limit",
            path.display()
        ));
    }
    String::from_utf8(buf).map_err(|e| format!("invalid UTF-8 in {}: {e}", path.display()))
}

struct ParsedReportIssueArgs {
    show_help: bool,
    json_mode: bool,
    request: Option<IssueReportRequest>,
    project_dir: PathBuf,
}

fn take_flag_value<'a>(
    args: &'a [String],
    idx: &mut usize,
    flag: &str,
    inline_val: Option<&'a str>,
) -> Result<&'a str, String> {
    if let Some(v) = inline_val {
        return Ok(v);
    }
    *idx += 1;
    args.get(*idx)
        .map(String::as_str)
        .ok_or_else(|| format!("missing value for `{flag}` in `rul report-issue`"))
}

fn parse_report_issue_args(args: &[String]) -> Result<ParsedReportIssueArgs, String> {
    let mut target = IssueTarget::Auto;
    let mut repo: Option<String> = None;
    let mut project_dir = PathBuf::from(".");
    let mut category_raw: Option<String> = None;
    let mut title: Option<String> = None;
    let mut summary: Option<String> = None;
    let mut expected: Option<String> = None;
    let mut actual: Option<String> = None;
    let mut diagnostic_or_log: Option<String> = None;
    let mut file_path: Option<String> = None;
    let mut submit = false;
    let mut confirm_token: Option<String> = None;
    let mut yes = false;
    let mut allow_duplicate = false;
    let mut json_mode = false;

    let mut idx = 0usize;
    while idx < args.len() {
        let raw = args.get(idx).map(String::as_str).unwrap_or("");
        if raw == "-h" || raw == "--help" {
            return Ok(ParsedReportIssueArgs {
                show_help: true,
                json_mode: false,
                request: None,
                project_dir,
            });
        }
        let (flag, inline_val) = match raw.split_once('=') {
            Some((k, v)) if k.starts_with("--") => (k, Some(v)),
            _ => (raw, None),
        };
        match flag {
            "--target" => {
                let v = take_flag_value(args, &mut idx, flag, inline_val)?;
                target = IssueTarget::parse_cli(v)?;
            }
            "--repo" => {
                repo = Some(take_flag_value(args, &mut idx, flag, inline_val)?.to_owned());
            }
            "--project-dir" => {
                project_dir = PathBuf::from(take_flag_value(args, &mut idx, flag, inline_val)?);
            }
            "--category" => {
                category_raw = Some(take_flag_value(args, &mut idx, flag, inline_val)?.to_owned());
            }
            "--title" => {
                title = Some(take_flag_value(args, &mut idx, flag, inline_val)?.to_owned());
            }
            "--summary" => {
                summary = Some(take_flag_value(args, &mut idx, flag, inline_val)?.to_owned());
            }
            "--expected" => {
                expected = Some(take_flag_value(args, &mut idx, flag, inline_val)?.to_owned());
            }
            "--actual" => {
                actual = Some(take_flag_value(args, &mut idx, flag, inline_val)?.to_owned());
            }
            "--log" => {
                diagnostic_or_log =
                    Some(take_flag_value(args, &mut idx, flag, inline_val)?.to_owned());
            }
            "--file" => {
                file_path = Some(take_flag_value(args, &mut idx, flag, inline_val)?.to_owned());
            }
            "--confirm-token" => {
                confirm_token = Some(take_flag_value(args, &mut idx, flag, inline_val)?.to_owned());
            }
            "--submit" if inline_val.is_none() => submit = true,
            "--yes" if inline_val.is_none() => yes = true,
            "--allow-duplicate" if inline_val.is_none() => allow_duplicate = true,
            "--json" if inline_val.is_none() => json_mode = true,
            other => {
                return Err(format!(
                    "unknown argument `{other}` for `rul report-issue` (run `rul report-issue --help`)"
                ));
            }
        }
        idx += 1;
    }

    let category_str = category_raw
        .ok_or_else(|| "missing required `--category <cat>` for `rul report-issue`".to_owned())?;
    let category = IssueCategory::parse(&category_str)?;
    let title = title
        .ok_or_else(|| "missing required `--title <text>` for `rul report-issue`".to_owned())?;
    let summary = summary
        .ok_or_else(|| "missing required `--summary <text>` for `rul report-issue`".to_owned())?;

    let (rul_source, rl_path) = match file_path {
        Some(path_str) => {
            let p = Path::new(&path_str);
            if p.extension().is_some_and(|e| e.eq_ignore_ascii_case("rl")) {
                (None, Some(path_str))
            } else {
                (Some(read_bounded_rul_file(p)?), None)
            }
        }
        None => (None, None),
    };

    let action = if submit {
        IssueAction::Submit
    } else {
        IssueAction::Preview
    };

    Ok(ParsedReportIssueArgs {
        show_help: false,
        json_mode,
        request: Some(IssueReportRequest {
            action,
            target,
            repo,
            category,
            title,
            summary,
            expected,
            actual,
            diagnostic_or_log,
            rul_source,
            rl_path,
            rl_hex: None,
            confirm_token,
            user_confirmed: yes,
            allow_duplicate,
        }),
        project_dir,
    })
}

fn cmd_report_issue(args: &[String]) -> Result<ExitCode, String> {
    let json_hint = args.iter().any(|a| a == "--json");
    let parsed = match parse_report_issue_args(args) {
        Ok(p) => p,
        Err(e) => {
            if json_hint {
                println!(
                    "{}",
                    IssueReportError::simple("INVALID_REQUEST", &e).to_json()
                );
                return Ok(ExitCode::FAILURE);
            }
            return Err(e);
        }
    };

    if parsed.show_help {
        print_report_issue_help();
        return Ok(ExitCode::SUCCESS);
    }

    let Some(request) = parsed.request else {
        return Err("internal error: missing parsed report-issue request".to_owned());
    };
    let env = IssueReportEnv::for_project_dir(parsed.project_dir);

    match execute_issue_report(&request, &env) {
        Ok(outcome) => {
            if parsed.json_mode {
                println!("{}", outcome.to_json());
            } else {
                match outcome {
                    IssueReportOutcome::PreviewReady {
                        target_repo,
                        category,
                        fingerprint,
                        confirm_token,
                        gh_ready,
                        gh_warning,
                        duplicate_issues,
                        title,
                        markdown_body,
                        ..
                    } => {
                        println!("[RUL REPORT-ISSUE PREVIEW] (no GitHub issue was created)");
                        println!("Target Repository : {target_repo}");
                        println!("Category          : {}", category.as_str());
                        println!("Title             : {title}");
                        println!("Fingerprint       : {fingerprint}");
                        println!("Confirm Token     : {confirm_token}");
                        println!("GitHub CLI Ready  : {gh_ready}");
                        if let Some(warn) = gh_warning {
                            println!("GitHub CLI Warning: {warn}");
                        }
                        if duplicate_issues.is_empty() {
                            println!("Duplicate Issues  : none");
                        } else {
                            println!("Duplicate Issues  :");
                            for dup in &duplicate_issues {
                                println!(
                                    "  - #{} [{}] {} ({})",
                                    dup.number, dup.state, dup.title, dup.url
                                );
                            }
                        }
                        println!("\n--- MARKDOWN BODY ---\n{markdown_body}--- END BODY ---");
                        println!(
                            "\nTo submit after reviewing, re-run with: --submit --confirm-token {confirm_token} --yes"
                        );
                    }
                    IssueReportOutcome::IssueCreated {
                        target_repo,
                        category,
                        fingerprint,
                        issue_url,
                    } => {
                        println!(
                            "[RUL REPORT-ISSUE CREATED] {issue_url} (repo={target_repo}, category={}, fingerprint={fingerprint})",
                            category.as_str()
                        );
                    }
                }
            }
            Ok(ExitCode::SUCCESS)
        }
        Err(err) => {
            if parsed.json_mode {
                println!("{}", err.to_json());
                return Ok(ExitCode::FAILURE);
            }
            let mut msg = format!("[{}] {}", err.status, err.message);
            if let Some(ref diag) = err.diagnostic {
                msg.push_str(&format!(
                    "\n  [{}] hint: {}\n  fix: {}",
                    diag.code, diag.repair_hint, diag.example_fix
                ));
            }
            for dup in &err.duplicate_issues {
                msg.push_str(&format!(
                    "\n  duplicate: #{} [{}] {} ({})",
                    dup.number, dup.state, dup.title, dup.url
                ));
            }
            Err(msg)
        }
    }
}

fn format_optimize_json_ok(
    in_path: &Path,
    out_path: Option<&Path>,
    report: &OptimizeReport,
    output_bytes: Option<usize>,
) -> String {
    let in_esc = escape_json_string(&in_path.display().to_string());
    let out_json = out_path.map_or_else(
        || "null".to_owned(),
        |p| format!("\"{}\"", escape_json_string(&p.display().to_string())),
    );
    let out_bytes_json = output_bytes.map_or_else(|| "null".to_owned(), |n| n.to_string());
    format!(
        "{{\"status\":\"ok\",\"input\":\"{in_esc}\",\"output\":{out_json},\"original_nodes\":{},\"optimized_nodes\":{},\"original_const_i64\":{},\"optimized_const_i64\":{},\"original_const_f64\":{},\"optimized_const_f64\":{},\"pooled_constants\":{},\"eliminated_dead_nodes\":{},\"sunk_branch_cmps\":{},\"elapsed_ns\":{},\"output_bytes\":{out_bytes_json}}}",
        report.original_nodes,
        report.optimized_nodes,
        report.original_const_i64,
        report.optimized_const_i64,
        report.original_const_f64,
        report.optimized_const_f64,
        report.pooled_constants,
        report.eliminated_dead_nodes,
        report.sunk_branch_cmps,
        report.elapsed_ns,
    )
}

fn cmd_optimize(args: &[String]) -> Result<ExitCode, String> {
    let json_hint = args.iter().any(|a| a == "--json");
    let mut compact = false;
    let mut json_mode = false;
    let mut in_path: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;

    let mut i = 0usize;
    while i < args.len() {
        let Some(tok) = args.get(i).map(String::as_str) else {
            break;
        };
        let parse_err = |msg: String| -> Result<ExitCode, String> {
            if json_hint {
                println!("{}", format_check_json_err("", &msg, None));
                return Ok(ExitCode::FAILURE);
            }
            Err(msg)
        };
        match tok {
            "--compact" | "-c" => {
                compact = true;
            }
            "--json" => {
                json_mode = true;
            }
            "-o" | "--output" => {
                if out_path.is_some() {
                    return parse_err("duplicate `-o` output path for `rul optimize`".to_owned());
                }
                i += 1;
                let Some(val) = args.get(i) else {
                    return parse_err("missing output path after `-o`".to_owned());
                };
                out_path = Some(PathBuf::from(val));
            }
            other if other.starts_with("-o=") || other.starts_with("--output=") => {
                if out_path.is_some() {
                    return parse_err("duplicate `-o` output path for `rul optimize`".to_owned());
                }
                let val = other
                    .strip_prefix("-o=")
                    .or_else(|| other.strip_prefix("--output="))
                    .unwrap_or("");
                if val.is_empty() {
                    return parse_err("missing output path after `-o=`".to_owned());
                }
                out_path = Some(PathBuf::from(val));
            }
            other if other.starts_with('-') => {
                return parse_err(format!(
                    "unknown flag `{other}` for `rul optimize` (usage: rul optimize <in.rul|in.rl> [-o <out.rl|out.rul>] [--compact] [--json])"
                ));
            }
            path_str => {
                if in_path.is_some() {
                    return parse_err(format!(
                        "unexpected extra argument `{path_str}` for `rul optimize`"
                    ));
                }
                in_path = Some(PathBuf::from(path_str));
            }
        }
        i += 1;
    }

    let input = match in_path {
        Some(p) => p,
        None => match resolve_entry_path(None) {
            Ok(p) => p,
            Err(e) => {
                if json_mode {
                    println!("{}", format_check_json_err("", &e, None));
                    return Ok(ExitCode::FAILURE);
                }
                return Err(e);
            }
        },
    };
    let in_label = input.display().to_string();

    let prog = match load_program_with_diag(&input) {
        Ok(p) => p,
        Err((msg, diag)) => {
            if json_mode {
                println!(
                    "{}",
                    format_check_json_err(&in_label, &msg, diag.as_deref())
                );
                return Ok(ExitCode::FAILURE);
            }
            return Err(format_text_err_with_diag(&msg, diag.as_deref()));
        }
    };

    let (opt_prog, report) = match optimize_program(&prog) {
        Ok(pair) => pair,
        Err(opt_err) => {
            let msg = opt_err.to_string();
            let sdiag = match &opt_err {
                OptimizeError::InputVerifyFailed(d) => Some(diagnose_verify_error(&prog, d)),
                OptimizeError::OutputVerifyFailed(_)
                | OptimizeError::OperandIndexOverflow { .. } => None,
            };
            if json_mode {
                println!("{}", format_check_json_err(&in_label, &msg, sdiag.as_ref()));
                return Ok(ExitCode::FAILURE);
            }
            return Err(format_text_err_with_diag(&msg, sdiag.as_ref()));
        }
    };

    if let Some(ref out_file) = out_path {
        let out_label = out_file.display().to_string();
        if let Some(parent) = out_file.parent() {
            if !parent.as_os_str().is_empty() {
                if let Err(e) = fs::create_dir_all(parent) {
                    let msg = format!("failed to create {}: {e}", parent.display());
                    if json_mode {
                        println!("{}", format_check_json_err(&out_label, &msg, None));
                        return Ok(ExitCode::FAILURE);
                    }
                    return Err(msg);
                }
            }
        }
        let is_out_rul = is_rul_source_extension(out_file);
        let out_bytes = if is_out_rul {
            let text = if compact {
                program_to_compact_rul(&opt_prog)
            } else {
                program_to_rul(&opt_prog)
            };
            if let Err(e) = fs::write(out_file, text.as_bytes()) {
                let msg = format!("failed to write {}: {e}", out_file.display());
                if json_mode {
                    println!("{}", format_check_json_err(&out_label, &msg, None));
                    return Ok(ExitCode::FAILURE);
                }
                return Err(msg);
            }
            text.len()
        } else {
            let Some(out_str) = out_file.to_str() else {
                let msg = format!("non-UTF8 output path: {}", out_file.display());
                if json_mode {
                    println!("{}", format_check_json_err(&out_label, &msg, None));
                    return Ok(ExitCode::FAILURE);
                }
                return Err(msg);
            };
            match save_rl_file(out_str, &opt_prog) {
                Ok(n) => n,
                Err(e) => {
                    let msg = e.to_string();
                    if json_mode {
                        println!("{}", format_check_json_err(&out_label, &msg, None));
                        return Ok(ExitCode::FAILURE);
                    }
                    return Err(msg);
                }
            }
        };

        if json_mode {
            println!(
                "{}",
                format_optimize_json_ok(&input, Some(out_file), &report, Some(out_bytes))
            );
        } else {
            let elapsed_us = (report.elapsed_ns as f64) / 1e3;
            println!(
                "[RUL OPTIMIZE OK] {} -> {} ({out_bytes} B) | Nodes: {} -> {} | ConstI64: {} -> {} | Pooled={} | Dead={} | Sunk={} | Time={elapsed_us:.1} us",
                input.display(),
                out_file.display(),
                report.original_nodes,
                report.optimized_nodes,
                report.original_const_i64,
                report.optimized_const_i64,
                report.pooled_constants,
                report.eliminated_dead_nodes,
                report.sunk_branch_cmps,
            );
        }
    } else if json_mode {
        println!("{}", format_optimize_json_ok(&input, None, &report, None));
    } else if compact {
        print!("{}", program_to_compact_rul(&opt_prog));
    } else {
        print!("{}", program_to_rul(&opt_prog));
    }
    Ok(ExitCode::SUCCESS)
}

fn cmd_decompile(args: &[String]) -> Result<ExitCode, String> {
    let mut compact = false;
    let mut file_path: Option<&str> = None;

    for arg in args {
        match arg.as_str() {
            "--compact" | "-c" => {
                compact = true;
            }
            other if other.starts_with('-') => {
                return Err(format!(
                    "unknown flag `{other}` (usage: rul decompile [--compact] <file.rl>)"
                ));
            }
            path_str => {
                if file_path.is_some() {
                    return Err("usage: rul decompile [--compact] <file.rl>".to_owned());
                }
                file_path = Some(path_str);
            }
        }
    }

    let path_str =
        file_path.ok_or_else(|| "usage: rul decompile [--compact] <file.rl>".to_owned())?;
    let prog = load_rl_file(path_str).map_err(|e| e.to_string())?;
    if compact {
        print!("{}", program_to_compact_rul(&prog));
    } else {
        print!("{}", program_to_rul(&prog));
    }
    Ok(ExitCode::SUCCESS)
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    let Some(cmd) = args.get(1).map(String::as_str) else {
        print_help();
        return ExitCode::SUCCESS;
    };

    let result: Result<ExitCode, String> = match cmd {
        "new" | "init" => {
            let dir = args
                .get(2)
                .map(String::as_str)
                .ok_or_else(|| "usage: rul new <project_dir>".to_owned());
            dir.and_then(cmd_new).map(|()| ExitCode::SUCCESS)
        }
        "check" | "verify" => cmd_check(args.get(2..).unwrap_or(&[])),
        "link" => cmd_link(args.get(2..).unwrap_or(&[])),
        "optimize" | "opt" => cmd_optimize(args.get(2..).unwrap_or(&[])),
        "build" | "compile" => cmd_build(args.get(2..).unwrap_or(&[])).map(|_| ExitCode::SUCCESS),
        "run" => cmd_run(args.get(2..).unwrap_or(&[])),
        "autotune" => cmd_autotune(args.get(2).map(String::as_str)).map(|()| ExitCode::SUCCESS),
        "trace" => cmd_trace(args.get(2).map(String::as_str)).map(|()| ExitCode::SUCCESS),
        "inspect" => resolve_entry_path(args.get(2).map(String::as_str))
            .and_then(|path| load_program(&path))
            .map(|prog| {
                print!("{}", disassemble_rl(&prog));
                ExitCode::SUCCESS
            }),
        "decompile" => cmd_decompile(args.get(2..).unwrap_or(&[])),
        "graph" => cmd_graph(args.get(2..).unwrap_or(&[])),
        "report-issue" => cmd_report_issue(args.get(2..).unwrap_or(&[])),
        "version" | "--version" | "-V" => {
            println!("rul {RUL_VERSION} (128-bit schedule- and proof-carrying binary toolchain)");
            Ok(ExitCode::SUCCESS)
        }
        "help" | "--help" | "-h" => {
            print_help();
            Ok(ExitCode::SUCCESS)
        }
        other => Err(format!(
            "unknown subcommand `{other}` (run `rul help` for available commands)"
        )),
    };

    match result {
        Ok(code) => code,
        Err(msg) => {
            eprintln!("Error: {msg}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_multi_arena_loading_partial_rejection_and_zero_copy_aot_path() -> Result<(), String> {
        let rul_two = "\
            arena 0 len=4 lane=f64x8
            arena 1 len=4 lane=f64x8
            node $a = ArenaInput f64x8 a=0
            node $b = ArenaInput f64x8 a=1
            node $p = Mul f64x8 a=$a b=$b
            node $s = ReduceSum f64x1 a=$p
            output $s
        ";
        let prog_two = assemble_rul(rul_two).map_err(|e| e.to_string())?;

        let tmp_dir =
            std::env::temp_dir().join(format!("rul_cli_test_arenas_dir_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp_dir);
        fs::create_dir_all(&tmp_dir).map_err(|e| e.to_string())?;

        // 1. No arena files -> returns synthetic demo columns (`is_synthetic == true`)
        let (cols, is_synth) = load_or_synthesize_arenas_in_dir(&prog_two, &tmp_dir)?;
        assert!(is_synth);
        assert_eq!(cols.len(), 2);

        // 2. Partial arena files (`arena_0.bin` present, `arena_1.bin` missing) -> hard error
        let col0 = [10.0_f64, 20.0, 30.0, 40.0];
        let mut bytes0 = Vec::with_capacity(32);
        for v in col0 {
            bytes0.extend_from_slice(&v.to_le_bytes());
        }
        let f0 = tmp_dir.join("arena_0.bin");
        fs::write(&f0, &bytes0).map_err(|e| e.to_string())?;

        let partial_res = load_or_synthesize_arenas_in_dir(&prog_two, &tmp_dir);
        assert!(partial_res.is_err());
        let Err(msg) = partial_res else {
            return Err("expected partial arena error".to_owned());
        };
        assert!(msg.contains("refusing to mix real and synthetic data"));

        // 3. Single-arena real data -> `prepare_aot_arena_file` returns `arena_0.bin` directly (zero-copy)
        let rul_one = "\
            arena 0 len=4 lane=f64x8
            node $a = ArenaInput f64x8 a=0
            node $s = ReduceSum f64x1 a=$a
            output $s
        ";
        let prog_one = assemble_rul(rul_one).map_err(|e| e.to_string())?;
        let (cols1, is_synth1) = load_or_synthesize_arenas_in_dir(&prog_one, &tmp_dir)?;
        assert!(!is_synth1);
        assert_eq!(cols1, vec![col0.to_vec()]);
        let aot_path = prepare_aot_arena_file(&cols1, &tmp_dir, is_synth1)?;
        assert_eq!(aot_path, f0);

        // 4. All 2 arena files present -> returns exact user columns (`is_synthetic == false`)
        let col1 = [1.0_f64, 2.0, 3.0, 4.0];
        let mut bytes1 = Vec::with_capacity(32);
        for v in col1 {
            bytes1.extend_from_slice(&v.to_le_bytes());
        }
        let f1 = tmp_dir.join("arena_1.bin");
        fs::write(&f1, &bytes1).map_err(|e| e.to_string())?;

        let (cols2, is_synth2) = load_or_synthesize_arenas_in_dir(&prog_two, &tmp_dir)?;
        assert!(!is_synth2);
        assert_eq!(cols2, vec![col0.to_vec(), col1.to_vec()]);

        let _ = fs::remove_dir_all(&tmp_dir);
        Ok(())
    }

    #[test]
    fn test_scalars_equivalent_ieee754_and_tolerance() {
        assert!(scalars_equivalent_f64(f64::NAN, f64::NAN));
        assert!(!scalars_equivalent_f64(f64::NAN, 0.0));
        assert!(!scalars_equivalent_f64(0.0, f64::NAN));
        assert!(scalars_equivalent_f64(f64::INFINITY, f64::INFINITY));
        assert!(scalars_equivalent_f64(f64::NEG_INFINITY, f64::NEG_INFINITY));
        assert!(!scalars_equivalent_f64(f64::INFINITY, f64::NEG_INFINITY));
        assert!(!scalars_equivalent_f64(f64::INFINITY, 1.0));
        assert!(scalars_equivalent_f64(1000.0, 1000.0 + 1e-7));
        assert!(!scalars_equivalent_f64(0.874_586, 20_726_104.0));
    }

    #[test]
    fn test_scalar_outputs_equivalent_strict_i64_and_mask_bits() {
        let neg_one = u64::from_ne_bytes((-1_i64).to_ne_bytes());
        let neg_two = u64::from_ne_bytes((-2_i64).to_ne_bytes());
        assert!(scalar_outputs_equivalent(ElemType::I64, neg_one, neg_one));
        assert!(!scalar_outputs_equivalent(ElemType::I64, neg_one, neg_two));

        assert!(scalar_outputs_equivalent(ElemType::I64, 1_u64, 1_u64));
        assert!(!scalar_outputs_equivalent(ElemType::I64, 1_u64, 2_u64));
        assert!(!scalar_outputs_equivalent(
            ElemType::I64,
            1_u64,
            999_999_999_u64
        ));

        assert!(scalar_outputs_equivalent(ElemType::U8, 255_u64, 255_u64));
        assert!(!scalar_outputs_equivalent(ElemType::U8, 0_u64, 255_u64));

        assert!(scalar_outputs_equivalent(ElemType::BoolMask, 1_u64, 1_u64));
        assert!(!scalar_outputs_equivalent(ElemType::BoolMask, 0_u64, 1_u64));

        assert!(scalar_outputs_equivalent(
            ElemType::F64,
            100.0_f64.to_bits(),
            (100.0_f64 + 1e-11).to_bits()
        ));
        assert!(scalar_outputs_equivalent(
            ElemType::F64,
            f64::NAN.to_bits(),
            f64::NAN.to_bits()
        ));
    }

    #[test]
    fn test_p0_bug4_max_arena_data_bytes_1gib_limit() -> Result<(), String> {
        assert_eq!(MAX_ARENA_DATA_BYTES, 1024 * 1024 * 1024);
        // Verify that an arena data file exceeding the 16 MiB `.rl` bytecode limit
        // (`MAX_RL_FILE_BYTES = 16,777,216` bytes) — here 2,100,000 f64 elements (16,800,000 bytes) —
        // is cleanly accepted and read back by `read_bounded_f64_column`.
        let elem_count = 2_100_000usize;
        let byte_len = elem_count * 8;
        assert!(byte_len > MAX_RL_FILE_BYTES as usize);
        let tmp_path = std::env::temp_dir().join(format!(
            "rul_cli_test_large_arena_{}.bin",
            std::process::id()
        ));
        let mut raw = vec![0u8; byte_len];
        if let Some(first8) = raw.get_mut(0..8) {
            first8.copy_from_slice(&42.5_f64.to_le_bytes());
        }
        if let Some(last8) = raw.get_mut((byte_len - 8)..byte_len) {
            last8.copy_from_slice(&99.25_f64.to_le_bytes());
        }
        fs::write(&tmp_path, &raw).map_err(|e| e.to_string())?;
        let col_res = read_bounded_f64_column(&tmp_path, elem_count);
        let _ = fs::remove_file(&tmp_path);
        let col = col_res?;
        assert_eq!(col.len(), elem_count);
        assert_eq!(col.first().copied(), Some(42.5));
        assert_eq!(col.last().copied(), Some(99.25));
        Ok(())
    }

    #[test]
    fn test_read_bounded_input_bytes_caps_at_max_len_plus_one() -> Result<(), String> {
        let large = vec![0x42_u8; 1024];
        let bounded = read_bounded_input_bytes(large.as_slice(), 16)?;
        assert_eq!(bounded.len(), 17);

        let exact = vec![0x41_u8; 16];
        let ok_exact = read_bounded_input_bytes(exact.as_slice(), 16)?;
        assert_eq!(ok_exact.len(), 16);

        let out_only_rul = "\
cap NONE
proof 1 rule=region_decl target=0 lo=0 hi=16 witness=u8:output
node $c = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=0
output $c
";
        let out_only_prog = assemble_rul(out_only_rul).map_err(|e| e.to_string())?;
        assert_eq!(out_only_prog.input_region_max_len(), None);
        assert!(out_only_prog.has_output_region());
        Ok(())
    }

    #[test]
    fn test_v09_cli_cap_ffi_flag_and_diff_ro_rejection() -> Result<(), String> {
        assert_eq!(parse_cap_flag("FFI")?, CAP_FFI);
        assert_eq!(parse_cap_flag("ffi|TASK")?, CAP_FFI | CAP_TASK);
        assert_eq!(parse_cap_flag("CAP_FFI")?, CAP_FFI);

        let tmp_path = std::env::temp_dir().join(format!(
            "rul_cli_test_diff_ro_ffi_{}.rul",
            std::process::id()
        ));
        let ffi_rul = "\
cap FFI
ffi 0 lib=\"libc.so.6\" sym=\"getpid\" params=none ret=i64
node $z = ConstI64 i64x1 const_i64=0
output $z
";
        fs::write(&tmp_path, ffi_rul).map_err(|e| e.to_string())?;
        let res = cmd_run(&[
            "--diff-ro".to_owned(),
            tmp_path.to_string_lossy().into_owned(),
        ]);
        let _ = fs::remove_file(&tmp_path);
        match res {
            Err(msg) if msg.contains("CAP_FFI") => Ok(()),
            other => Err(format!(
                "expected `--diff-ro` to reject CAP_FFI program, got: {other:?}"
            )),
        }
    }
}
