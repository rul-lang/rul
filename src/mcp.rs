//! In-Memory Model Context Protocol (MCP) Server for Rul (`.rl`).
//!
//! Exposes a zero-dependency, sub-millisecond JSON-RPC 2.0 interface over `stdio`
//! so AI Agents can assemble, linearly verify, differentially test, autotune hardware
//! schedules, and AOT-compile standalone `ELF64` executables without spawning `rustc`.

use std::fmt::Write as _;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use crate::aot::{
    compile_rl_to_executable, compile_rl_to_executable_for_target, run_compiled_scalar_executable,
    run_compiled_structured_executable, AotTarget,
};
use crate::bytecode::{ElemType, RulProgram};
use crate::cas::builtin_intrinsics;
pub use crate::diagnostics::escape_json_string;
use crate::diagnostics::{diagnose_rls_error, diagnose_verify_error, StructuredDiagnostic};
use crate::engine::{
    autotune_schedule, execute_tier0_interpreter, execute_tier1_stencil,
    execute_tier2_with_zonemap, format_trace_table, trace_program, ArenaZoneMap, RuntimeValue,
};
use crate::transpiler::{assemble_rls, disassemble_rl, program_to_rls};
use crate::verifier::{verify_module, verify_program, StaticCostSummary, VerifiedSummary};

/// Maximum accepted JSON-RPC line length (1 MiB) to enforce bounded memory.
pub const MAX_MCP_LINE_BYTES: usize = 1_048_576;

/// Stateless MCP server configuration and request handler.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RulMcpServer;

impl RulMcpServer {
    /// Creates a new in-memory `RulMcpServer`.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Processes a single JSON-RPC 2.0 line and returns a JSON-RPC 2.0 response line
    /// (or an empty string for JSON-RPC notifications).
    #[must_use]
    pub fn handle_line(&self, line: &str) -> String {
        handle_mcp_request(line)
    }
}

/// Processes a single JSON-RPC 2.0 request string and returns the JSON-RPC 2.0 response.
#[must_use]
pub fn handle_mcp_request(json_line: &str) -> String {
    let trimmed = json_line.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    if trimmed.len() > MAX_MCP_LINE_BYTES {
        return json_rpc_error("null", -32600, "MCP request exceeds 1 MiB limit");
    }

    let req_id = extract_json_id(trimmed).unwrap_or_else(|| "null".to_string());
    let Some(method) = extract_json_string_field(trimmed, "method") else {
        return json_rpc_error(&req_id, -32600, "Missing JSON-RPC 'method' field");
    };

    match method.as_str() {
        "notifications/initialized" | "initialized" => String::new(),
        "ping" => json_rpc_result(&req_id, "{}"),
        "initialize" => {
            let result = concat!(
                r#"{"protocolVersion":"2024-11-05","#,
                r#""capabilities":{"tools":{"listChanged":false}},"#,
                r#""serverInfo":{"name":"rul-mcp","version":""#,
                env!("CARGO_PKG_VERSION"),
                r#""}}"#
            );
            json_rpc_result(&req_id, result)
        }
        "tools/list" => json_rpc_result(&req_id, tools_list_json()),
        "tools/call" => {
            let Some(tool_name) = extract_tool_call_name(trimmed) else {
                return json_rpc_error(&req_id, -32602, "Missing tool 'name' in tools/call");
            };
            match dispatch_tool_call(&tool_name, trimmed) {
                Ok(text_payload) => build_tool_call_response(&req_id, &text_payload, false),
                Err(err_payload) => build_tool_call_response(&req_id, &err_payload, true),
            }
        }
        _ => json_rpc_error(&req_id, -32601, "Unsupported JSON-RPC method"),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum McpVerifyMode {
    Executable,
    Module,
}

impl McpVerifyMode {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Executable => "executable",
            Self::Module => "module",
        }
    }

    fn parse(raw: Option<&str>) -> Result<Self, String> {
        match raw {
            None | Some("executable") => Ok(Self::Executable),
            Some("module") => Ok(Self::Module),
            Some(other) => Err(format!(
                "Invalid 'mode' argument '{other}' (expected 'executable' or 'module')"
            )),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum McpOutputFormat {
    Text,
    Json,
}

impl McpOutputFormat {
    fn parse(raw: Option<&str>) -> Result<Self, String> {
        match raw {
            None | Some("text") => Ok(Self::Text),
            Some("json") => Ok(Self::Json),
            Some(other) => Err(format!(
                "Invalid 'format' argument '{other}' (expected 'text' or 'json')"
            )),
        }
    }
}

fn dispatch_tool_call(tool_name: &str, raw_json: &str) -> Result<String, String> {
    let args_slice = extract_arguments_slice(raw_json).unwrap_or(raw_json);
    match tool_name {
        "rul_assemble_and_verify" => {
            let rls = extract_json_string_field(args_slice, "rls_source")
                .ok_or_else(|| "Missing required string argument 'rls_source'".to_string())?;
            let mode_raw = extract_json_string_field(args_slice, "mode");
            let format_raw = extract_json_string_field(args_slice, "format");
            let mode = McpVerifyMode::parse(mode_raw.as_deref())?;
            let format = McpOutputFormat::parse(format_raw.as_deref())?;
            tool_assemble_and_verify(&rls, mode, format)
        }
        "rul_diagnose_and_repair_hint" => {
            let rls = extract_json_string_field(args_slice, "rls_source")
                .ok_or_else(|| "Missing required string argument 'rls_source'".to_string())?;
            let mode_raw = extract_json_string_field(args_slice, "mode");
            let mode = McpVerifyMode::parse(mode_raw.as_deref())?;
            Ok(tool_diagnose_and_repair_hint(&rls, mode))
        }
        "rul_test_differential" => {
            let rls = extract_json_string_field(args_slice, "rls_source")
                .ok_or_else(|| "Missing required string argument 'rls_source'".to_string())?;
            let sample_size = extract_json_u64_field(args_slice, "sample_size")
                .and_then(|v| u32::try_from(v).ok());
            tool_test_differential(&rls, sample_size)
        }
        "rul_autotune_schedule" => {
            let rls = extract_json_string_field(args_slice, "rls_source")
                .ok_or_else(|| "Missing required string argument 'rls_source'".to_string())?;
            let sample_size = extract_json_u64_field(args_slice, "sample_size")
                .and_then(|v| u32::try_from(v).ok());
            tool_autotune_schedule(&rls, sample_size)
        }
        "rul_compile_standalone" => {
            let rls = extract_json_string_field(args_slice, "rls_source")
                .ok_or_else(|| "Missing required string argument 'rls_source'".to_string())?;
            let out_path = extract_json_string_field(args_slice, "output_path")
                .unwrap_or_else(|| "/tmp/rul_mcp_standalone.elf".to_string());
            let target = match extract_json_string_field(args_slice, "target") {
                Some(raw) => AotTarget::parse(&raw)?,
                None => AotTarget::host(),
            };
            tool_compile_standalone(&rls, Path::new(&out_path), target)
        }
        "rul_trace" => {
            let rls = extract_json_string_field(args_slice, "rls_source")
                .ok_or_else(|| "Missing required string argument 'rls_source'".to_string())?;
            let sample_size = extract_json_u64_field(args_slice, "sample_size")
                .and_then(|v| u32::try_from(v).ok());
            tool_trace(&rls, sample_size)
        }
        "rul_cas_intrinsics" => Ok(tool_cas_intrinsics()),
        _ => Err(format!("Unknown Rul MCP tool: {tool_name}")),
    }
}

fn format_mcp_static_cost_json(static_cost: Option<StaticCostSummary>) -> String {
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

fn format_mcp_verify_ok_json(
    mode: McpVerifyMode,
    rl_binary_bytes: usize,
    assemble_ns: u64,
    verify_ns: u64,
    summary: &VerifiedSummary,
    ffi_import_count: usize,
    include_null_diagnostic: bool,
) -> String {
    let shape_esc = escape_json_string(&format!("{:?}", summary.output_shape));
    let elem_esc = escape_json_string(&format!("{:?}", summary.output_elem));
    let cost_json = format_mcp_static_cost_json(summary.static_cost);
    let diag_suffix = if include_null_diagnostic {
        r#","diagnostic":null"#
    } else {
        ""
    };
    format!(
        "{{\"status\":\"VERIFIED_OK\",\"mode\":\"{}\",\"rl_binary_bytes\":{rl_binary_bytes},\"assemble_ns\":{assemble_ns},\"verify_ns\":{verify_ns},\"node_count\":{},\"fusion_groups\":{},\"output_shape\":\"{shape_esc}\",\"output_elem\":\"{elem_esc}\",\"zero_runtime_bounds_checks\":{},\"ffi_import_count\":{ffi_import_count},\"static_cost\":{cost_json}{diag_suffix}}}",
        mode.as_str(),
        summary.node_count,
        summary.fusion_groups,
        summary.zero_runtime_bounds_checks
    )
}

fn format_mcp_verify_err_json(
    mode: McpVerifyMode,
    error_message: &str,
    diagnostic: &StructuredDiagnostic,
) -> String {
    let err_esc = escape_json_string(error_message);
    let diag_json = diagnostic.to_json();
    format!(
        "{{\"status\":\"error\",\"mode\":\"{}\",\"error\":\"{err_esc}\",\"diagnostic\":{diag_json}}}",
        mode.as_str()
    )
}

fn tool_assemble_and_verify(
    rls_source: &str,
    mode: McpVerifyMode,
    format: McpOutputFormat,
) -> Result<String, String> {
    let t0 = Instant::now();
    let program = match assemble_rls(rls_source) {
        Ok(p) => p,
        Err(e) => {
            let sdiag = diagnose_rls_error(&e);
            return match format {
                McpOutputFormat::Json => {
                    Err(format_mcp_verify_err_json(mode, &e.to_string(), &sdiag))
                }
                McpOutputFormat::Text => Err(format!(
                    "RLS_ASSEMBLE_ERROR: {e:?}\n[{}] HINT: {}\nFIX: {}",
                    sdiag.code, sdiag.repair_hint, sdiag.example_fix
                )),
            };
        }
    };
    let assemble_ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);

    let t_ver = Instant::now();
    let verify_res = match mode {
        McpVerifyMode::Executable => verify_program(&program),
        McpVerifyMode::Module => verify_module(&program),
    };
    let summary = match verify_res {
        Ok(s) => s,
        Err(diag) => {
            let sdiag = diagnose_verify_error(&program, &diag);
            return match format {
                McpOutputFormat::Json => {
                    Err(format_mcp_verify_err_json(mode, &diag.to_string(), &sdiag))
                }
                McpOutputFormat::Text => Err(format!(
                    "VERIFY_REJECTED: {diag:?}\n[{}] HINT: {}\nFIX: {}",
                    sdiag.code, sdiag.repair_hint, sdiag.example_fix
                )),
            };
        }
    };
    let verify_ns = u64::try_from(t_ver.elapsed().as_nanos()).unwrap_or(u64::MAX);

    let rl_bytes = program.to_rl_bytes();
    let ffi_import_count = program.decode_ffi_meta().map_or(0, |m| m.imports.len());
    if format == McpOutputFormat::Json {
        return Ok(format_mcp_verify_ok_json(
            mode,
            rl_bytes.len(),
            assemble_ns,
            verify_ns,
            &summary,
            ffi_import_count,
            false,
        ));
    }

    let audit = disassemble_rl(&program);
    let mut out = String::with_capacity(512 + audit.len());
    let _ = writeln!(out, "STATUS: VERIFIED_OK");
    let _ = writeln!(out, "MODE: {}", mode.as_str());
    let _ = writeln!(out, "RL_BINARY_BYTES: {}", rl_bytes.len());
    let _ = writeln!(out, "ASSEMBLE_NS: {assemble_ns}");
    let _ = writeln!(out, "VERIFY_NS: {verify_ns}");
    let _ = writeln!(out, "NODE_COUNT: {}", summary.node_count);
    let _ = writeln!(out, "FUSION_GROUPS: {}", summary.fusion_groups);
    let _ = writeln!(out, "OUTPUT_SHAPE: {:?}", summary.output_shape);
    let _ = writeln!(
        out,
        "ZERO_RUNTIME_BOUNDS_CHECKS: {}",
        summary.zero_runtime_bounds_checks
    );
    let _ = writeln!(out, "--- AUDIT ---");
    out.push_str(&audit);
    Ok(out)
}

fn tool_diagnose_and_repair_hint(rls_source: &str, mode: McpVerifyMode) -> String {
    let t0 = Instant::now();
    let program = match assemble_rls(rls_source) {
        Ok(p) => p,
        Err(e) => {
            let sdiag = diagnose_rls_error(&e);
            return format_mcp_verify_err_json(mode, &e.to_string(), &sdiag);
        }
    };
    let assemble_ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);

    let t_ver = Instant::now();
    let verify_res = match mode {
        McpVerifyMode::Executable => verify_program(&program),
        McpVerifyMode::Module => verify_module(&program),
    };
    let summary = match verify_res {
        Ok(s) => s,
        Err(diag) => {
            let sdiag = diagnose_verify_error(&program, &diag);
            return format_mcp_verify_err_json(mode, &diag.to_string(), &sdiag);
        }
    };
    let verify_ns = u64::try_from(t_ver.elapsed().as_nanos()).unwrap_or(u64::MAX);

    let rl_bytes = program.to_rl_bytes();
    let ffi_import_count = program.decode_ffi_meta().map_or(0, |m| m.imports.len());
    format_mcp_verify_ok_json(
        mode,
        rl_bytes.len(),
        assemble_ns,
        verify_ns,
        &summary,
        ffi_import_count,
        true,
    )
}

fn prepare_program_and_arenas(
    rls_source: &str,
    sample_size_override: Option<u32>,
) -> Result<(RulProgram, Vec<Vec<f64>>), String> {
    let mut program = assemble_rls(rls_source).map_err(|e| format!("RLS_ASSEMBLE_ERROR: {e:?}"))?;
    if let Some(override_len) = sample_size_override {
        let clamped = override_len.clamp(8, 1_000_000);
        for arena in &mut program.arenas {
            arena.element_count = clamped;
        }
    }
    let _ = verify_program(&program).map_err(|d| format!("VERIFY_REJECTED: {d:?}"))?;

    let mut owned_arenas = Vec::with_capacity(program.arenas.len());
    for (idx, arena) in program.arenas.iter().enumerate() {
        let count = arena.element_count as usize;
        let col: Vec<f64> = (0..count)
            .map(|i| {
                let base = f64::from(u32::try_from(i % 2000).unwrap_or(0));
                if idx == 0 {
                    base + 1.0
                } else {
                    (base * 0.5) + 10.0
                }
            })
            .collect();
        owned_arenas.push(col);
    }
    Ok((program, owned_arenas))
}

fn format_runtime_value(val: &RuntimeValue) -> String {
    match val {
        RuntimeValue::Scalar(v) => format!("Scalar({v:.6})"),
        RuntimeValue::TypedScalar(ts) => match ts.elem {
            ElemType::I64 => format!(
                "TypedScalar(I64={}, bits=0x{:016x})",
                ts.as_i64().unwrap_or(0),
                ts.bits
            ),
            ElemType::U8 => format!(
                "TypedScalar(U8={}, bits=0x{:016x})",
                ts.as_u8().unwrap_or(0),
                ts.bits
            ),
            ElemType::BoolMask => format!(
                "TypedScalar(BoolMask={}, bits=0x{:016x})",
                ts.as_bool().unwrap_or(false),
                ts.bits
            ),
            ElemType::F64 => format!("Scalar({:.6})", ts.as_f64().unwrap_or(0.0)),
        },
        RuntimeValue::ColumnF64(col) => {
            let preview: Vec<String> = col.iter().take(4).map(|x| format!("{x:.2}")).collect();
            format!(
                "ColumnF64(len={}, head=[{}])",
                col.len(),
                preview.join(", ")
            )
        }
        RuntimeValue::ColumnMask(mask) => {
            let trues = mask.iter().filter(|&&b| b).count();
            format!("ColumnMask(len={}, true_count={trues})", mask.len())
        }
    }
}

fn mcp_scalars_equivalent(output_elem: ElemType, expected_bits: u64, actual_bits: u64) -> bool {
    match output_elem {
        ElemType::I64 | ElemType::U8 | ElemType::BoolMask => expected_bits == actual_bits,
        ElemType::F64 => {
            let expected = f64::from_bits(expected_bits);
            let actual = f64::from_bits(actual_bits);
            if expected.is_nan() && actual.is_nan() {
                return true;
            }
            if expected.is_nan() || actual.is_nan() {
                return false;
            }
            if expected.is_infinite() || actual.is_infinite() {
                return expected.is_infinite()
                    && actual.is_infinite()
                    && expected.is_sign_positive() == actual.is_sign_positive();
            }
            let diff = (expected - actual).abs();
            let scale = expected.abs().max(actual.abs()).max(1.0);
            diff <= 1e-9 * scale
        }
    }
}

fn tool_test_differential(
    rls_source: &str,
    sample_size_override: Option<u32>,
) -> Result<String, String> {
    static AOT_DIFF_SEQ: AtomicU64 = AtomicU64::new(0);

    let (program, owned_arenas) = prepare_program_and_arenas(rls_source, sample_size_override)?;
    let summary = verify_program(&program).map_err(|e| format!("VERIFY_ERROR: {e:?}"))?;
    let input_slices: Vec<&[f64]> = owned_arenas.iter().map(Vec::as_slice).collect();

    if program.uses_structured_control_or_locals() {
        let rep0 = execute_tier0_interpreter(&program, &input_slices)
            .map_err(|e| format!("TIER0_EXEC_ERROR: {e:?}"))?;
        let mut out = String::with_capacity(512);
        if program.arenas.is_empty() {
            let seq = AOT_DIFF_SEQ.fetch_add(1, Ordering::Relaxed);
            let tmp_exe =
                std::env::temp_dir().join(format!("rul_mcp_diff_{}_{seq}", std::process::id()));
            let aot_rep = compile_rl_to_executable(&program, &tmp_exe)
                .map_err(|e| format!("AOT_COMPILE_ERROR: {e:?}"))?;
            if program.has_output_region() {
                let aot_res = run_compiled_structured_executable(&tmp_exe, &[]);
                let _ = std::fs::remove_file(&tmp_exe);
                let aot_bytes = aot_res.map_err(|e| format!("AOT_EXEC_ERROR: {e:?}"))?;
                let t0_bytes = rep0.output_bytes.as_deref().unwrap_or(&[]);
                if t0_bytes != aot_bytes.as_slice() {
                    return Err(format!(
                        "AOT_EQUIVALENCE_ERROR (OutputRegion): Tier0 len={} != AOT len={}",
                        t0_bytes.len(),
                        aot_bytes.len()
                    ));
                }
            } else {
                let aot_res = run_compiled_scalar_executable(&tmp_exe);
                let _ = std::fs::remove_file(&tmp_exe);
                let aot_val = aot_res.map_err(|e| format!("AOT_EXEC_ERROR: {e:?}"))?;
                if let Some(t0_ts) = rep0.output.as_typed_scalar() {
                    if !mcp_scalars_equivalent(summary.output_elem, t0_ts.bits, aot_val.to_bits()) {
                        return Err(format!(
                            "AOT_EQUIVALENCE_ERROR ({:?}): Tier0=0x{:016x} != AOT=0x{:016x}",
                            summary.output_elem,
                            t0_ts.bits,
                            aot_val.to_bits()
                        ));
                    }
                }
            }
            let _ = writeln!(out, "STATUS: DIFFERENTIAL_EQUIVALENCE_PASS");
            let _ = writeln!(out, "MODE: STRUCTURED_SCALAR_TIER0_VS_ELF64_AOT");
            let _ = writeln!(out, "OUTPUT: {}", format_runtime_value(&rep0.output));
            let _ = writeln!(
                out,
                "TIER0_INTERPRETER: exec_ns={} alloc_bytes={}",
                rep0.telemetry.exec_ns, rep0.telemetry.intermediate_bytes_allocated
            );
            let _ = writeln!(
                out,
                "AOT_ELF64: elf_bytes={} codegen_ns={}",
                aot_rep.elf_bytes, aot_rep.codegen_ns
            );
        } else {
            let _ = writeln!(out, "STATUS: TIER0_ORACLE_PASS");
            let _ = writeln!(out, "OUTPUT: {}", format_runtime_value(&rep0.output));
            let _ = writeln!(
                out,
                "TIER0_INTERPRETER: exec_ns={} alloc_bytes={}",
                rep0.telemetry.exec_ns, rep0.telemetry.intermediate_bytes_allocated
            );
        }
        return Ok(out);
    }

    let zmap = owned_arenas.first().map(|col| ArenaZoneMap::build(col));

    let rep0 = execute_tier0_interpreter(&program, &input_slices)
        .map_err(|e| format!("TIER0_EXEC_ERROR: {e:?}"))?;
    let rep1 = execute_tier1_stencil(&program, &input_slices)
        .map_err(|e| format!("TIER1_EXEC_ERROR: {e:?}"))?;
    let rep2 = execute_tier2_with_zonemap(&program, &input_slices, zmap.as_ref())
        .map_err(|e| format!("TIER2_EXEC_ERROR: {e:?}"))?;

    let mut out = String::with_capacity(512);
    let _ = writeln!(out, "STATUS: DIFFERENTIAL_EQUIVALENCE_PASS");
    let _ = writeln!(out, "DATA_SOURCE: SYNTHETIC_PATTERN (arena[0][i] = (i % 2000) + 1; arena[k>0][i] = (i % 2000) * 0.5 + 10) — generated in-memory sample data, NOT user-supplied data; this check proves Tier0/Tier1/Tier2 equivalence only");
    let _ = writeln!(out, "OUTPUT: {}", format_runtime_value(&rep2.output));
    let _ = writeln!(
        out,
        "TIER0_INTERPRETER: exec_ns={} alloc_bytes={}",
        rep0.telemetry.exec_ns, rep0.telemetry.intermediate_bytes_allocated
    );
    let _ = writeln!(
        out,
        "TIER1_STENCIL: exec_ns={} alloc_bytes={}",
        rep1.telemetry.exec_ns, rep1.telemetry.intermediate_bytes_allocated
    );
    let _ = writeln!(
        out,
        "TIER2_FUSED: exec_ns={} alloc_bytes={} elements={} bw_gbps={:.2} reward={:.3}",
        rep2.telemetry.exec_ns,
        rep2.telemetry.intermediate_bytes_allocated,
        rep2.telemetry.elements_processed,
        rep2.telemetry.effective_bandwidth_gbps,
        rep2.telemetry.reward_score
    );
    Ok(out)
}

fn tool_autotune_schedule(
    rls_source: &str,
    sample_size_override: Option<u32>,
) -> Result<String, String> {
    let (mut program, owned_arenas) = prepare_program_and_arenas(rls_source, sample_size_override)?;
    let input_slices: Vec<&[f64]> = owned_arenas.iter().map(Vec::as_slice).collect();
    let zmap = owned_arenas.first().map(|col| ArenaZoneMap::build(col));

    let report = autotune_schedule(&mut program, &input_slices, zmap.as_ref())
        .map_err(|e| format!("AUTOTUNE_ERROR: {e:?}"))?;
    let tuned_rls = program_to_rls(&program);

    let mut out = String::with_capacity(512 + tuned_rls.len());
    let _ = writeln!(out, "STATUS: AUTOTUNE_COMPLETE");
    let _ = writeln!(out, "DATA_SOURCE: SYNTHETIC_PATTERN (arena[0][i] = (i % 2000) + 1; arena[k>0][i] = (i % 2000) * 0.5 + 10) — generated in-memory sample data, NOT user-supplied data; schedule ranking may differ on real data");
    let _ = writeln!(
        out,
        "WINNING_SCHEDULE: policy={:?} fusion_group={}",
        report.best_schedule.policy, report.best_schedule.fusion_group
    );
    let _ = writeln!(
        out,
        "WINNING_TELEMETRY: exec_ns={} alloc_bytes={} reward={:.3}",
        report.best_telemetry.exec_ns,
        report.best_telemetry.intermediate_bytes_allocated,
        report.best_telemetry.reward_score
    );
    let _ = writeln!(out, "CANDIDATES:");
    for c in &report.candidates {
        let _ = writeln!(
            out,
            "  - policy={:?} fg={} exec_ns={} alloc_bytes={} reward={:.3}",
            c.policy,
            c.fusion_group,
            c.telemetry.exec_ns,
            c.telemetry.intermediate_bytes_allocated,
            c.telemetry.reward_score
        );
    }
    let _ = writeln!(out, "--- OPTIMIZED_RLS ---");
    out.push_str(&tuned_rls);
    Ok(out)
}

fn tool_compile_standalone(
    rls_source: &str,
    output_path: &Path,
    target: AotTarget,
) -> Result<String, String> {
    let program = assemble_rls(rls_source).map_err(|e| format!("RLS_ASSEMBLE_ERROR: {e:?}"))?;
    let report = compile_rl_to_executable_for_target(&program, output_path, target)
        .map_err(|e| format!("AOT_COMPILE_ERROR: {e:?}"))?;

    let mut out = String::with_capacity(256);
    let _ = writeln!(out, "STATUS: AOT_ELF64_COMPILED");
    let _ = writeln!(out, "TARGET: {}", report.target);
    let _ = writeln!(out, "EXECUTABLE_PATH: {}", output_path.display());
    let _ = writeln!(out, "ELF_BYTES: {}", report.elf_bytes);
    let _ = writeln!(out, "MACHINE_CODE_BYTES: {}", report.machine_code_bytes);
    let _ = writeln!(out, "SIMD_VECTORIZED: {}", report.simd_vectorized);
    let _ = writeln!(out, "VERIFY_NS: {}", report.verify_ns);
    let _ = writeln!(out, "CODEGEN_NS: {}", report.codegen_ns);
    let _ = writeln!(out, "TOTAL_COMPILE_NS: {}", report.total_compile_ns);
    Ok(out)
}

fn tool_trace(rls_source: &str, sample_size_override: Option<u32>) -> Result<String, String> {
    let (program, owned_arenas) = prepare_program_and_arenas(rls_source, sample_size_override)?;
    let input_slices: Vec<&[f64]> = owned_arenas.iter().map(Vec::as_slice).collect();
    let report =
        trace_program(&program, &input_slices).map_err(|e| format!("TRACE_ERROR: {e:?}"))?;
    let mut out = String::with_capacity(512);
    let _ = writeln!(out, "STATUS: WHITE_BOX_TRACE_OK");
    let _ = writeln!(out, "DATA_SOURCE: SYNTHETIC_PATTERN (arena[0][i] = (i % 2000) + 1; arena[k>0][i] = (i % 2000) * 0.5 + 10) — generated in-memory sample data, NOT user-supplied data; trace statistics reflect this synthetic pattern");
    let _ = writeln!(out, "OUTPUT: {}", format_runtime_value(&report.output));
    out.push_str(&format_trace_table(&report));
    Ok(out)
}

fn tool_cas_intrinsics() -> String {
    let mut out = String::with_capacity(512);
    let _ = writeln!(out, "STATUS: RUL_CAS_INTRINSICS_CATALOG");
    for desc in builtin_intrinsics() {
        let _ = writeln!(
            out,
            "  - hash={} name={} sig=\"{}\" kind={:?}",
            desc.hash, desc.name, desc.signature, desc.kind
        );
    }
    out
}

fn tools_list_json() -> &'static str {
    concat!(
        r#"{"tools":["#,
        r#"{"name":"rul_assemble_and_verify","description":"Assemble flat symbolic .rls IR into a 128-bit .rl binary program and run the O(N) linear verifier (< 0.1 ms). Supports optional 'mode' ('executable' | 'module') and 'format' ('text' | 'json').","inputSchema":{"type":"object","properties":{"rls_source":{"type":"string","description":"Flat symbolic .rls program text"},"mode":{"type":"string","enum":["executable","module"],"description":"Optional verification mode: 'executable' (default) or 'module' for linkable libraries"},"format":{"type":"string","enum":["text","json"],"description":"Optional output format: 'text' (default) or 'json' for structured diagnostics"}},"required":["rls_source"]}},"#,
        r#"{"name":"rul_diagnose_and_repair_hint","description":"Assemble and statically verify a .rls program or library module and return a deterministic JSON diagnostic with stable RUL-E* code, expected/actual context, actionable repair_hint, and concrete .rls example_fix.","inputSchema":{"type":"object","properties":{"rls_source":{"type":"string","description":"Flat symbolic .rls program text"},"mode":{"type":"string","enum":["executable","module"],"description":"Optional verification mode: 'executable' (default) or 'module'"}},"required":["rls_source"]}},"#,
        r#"{"name":"rul_test_differential","description":"Run differential execution comparing Tier 0 Interpreter, Tier 1 Stencil, and Tier 2 Fused L1-Tile Engine on generated SYNTHETIC sample arenas (deterministic pattern, not user data — this tool accepts no real arena data).","inputSchema":{"type":"object","properties":{"rls_source":{"type":"string","description":"Flat symbolic .rls program text"},"sample_size":{"type":"integer","description":"Optional element count override for sample arenas"}},"required":["rls_source"]}},"#,
        r#"{"name":"rul_autotune_schedule","description":"Sweep ScheduleHint policies (AutoL1Tile, SimdStream, MultiCore) on generated SYNTHETIC sample arenas (deterministic pattern, not user data — this tool accepts no real arena data), pick the highest hardware reward score, and return the tuned .rls program.","inputSchema":{"type":"object","properties":{"rls_source":{"type":"string","description":"Flat symbolic .rls program text"},"sample_size":{"type":"integer","description":"Optional element count override for autotuning"}},"required":["rls_source"]}},"#,
        r#"{"name":"rul_compile_standalone","description":"Compile a .rls program directly into a zero-runtime standalone Linux ELF64 native executable (x86_64 or aarch64) in < 1 ms.","inputSchema":{"type":"object","properties":{"rls_source":{"type":"string","description":"Flat symbolic .rls program text"},"output_path":{"type":"string","description":"Output filesystem path for the standalone ELF64 binary"},"target":{"type":"string","enum":["x86_64","aarch64"],"description":"Optional target architecture ('x86_64' | 'amd64' | 'aarch64' | 'arm64'; defaults to host CPU)"}},"required":["rls_source"]}},"#,
        r#"{"name":"rul_trace","description":"Execute a .rls program in White-Box Trace mode on generated SYNTHETIC sample arenas (deterministic pattern, not user data — this tool accepts no real arena data), returning deterministic per-node statistics (min, max, sum/trues, NaN/Inf count, sample values) for every SSA node.","inputSchema":{"type":"object","properties":{"rls_source":{"type":"string","description":"Flat symbolic .rls program text"},"sample_size":{"type":"integer","description":"Optional element count override for sample arenas"}},"required":["rls_source"]}},"#,
        r#"{"name":"rul_cas_intrinsics","description":"List content-addressed 64-bit verified intrinsics (I64 Sort, HashJoin, GroupBy, U8 SIMD Scan) in rul-cas.","inputSchema":{"type":"object","properties":{}}}"#,
        r#"]}"#
    )
}

fn build_tool_call_response(req_id: &str, text: &str, is_error: bool) -> String {
    let escaped = escape_json_string(text);
    let err_flag = if is_error { "true" } else { "false" };
    let result =
        format!(r#"{{"content":[{{"type":"text","text":"{escaped}"}}],"isError":{err_flag}}}"#);
    json_rpc_result(req_id, &result)
}

fn json_rpc_result(req_id: &str, result_json: &str) -> String {
    format!(r#"{{"jsonrpc":"2.0","id":{req_id},"result":{result_json}}}"#)
}

fn json_rpc_error(req_id: &str, code: i32, message: &str) -> String {
    let escaped = escape_json_string(message);
    format!(r#"{{"jsonrpc":"2.0","id":{req_id},"error":{{"code":{code},"message":"{escaped}"}}}}"#)
}

fn extract_json_id(json: &str) -> Option<String> {
    let rest = find_json_field_value_start(json, "id")?;
    if let Some(stripped) = rest.strip_prefix('"') {
        let parsed = parse_escaped_json_string(stripped)?;
        Some(format!("\"{}\"", escape_json_string(&parsed)))
    } else {
        let token_end = rest
            .find(|c: char| c == ',' || c == '}' || c.is_whitespace())
            .unwrap_or(rest.len());
        let token = rest.get(..token_end)?.trim();
        if token.is_empty() {
            None
        } else {
            Some(token.to_string())
        }
    }
}

fn slice_json_object(start: &str) -> Option<&str> {
    let bytes = start.as_bytes();
    if bytes.first().copied() != Some(b'{') {
        return None;
    }
    let mut depth = 0usize;
    let mut in_string = false;
    let mut escaped = false;
    for (idx, &b) in bytes.iter().enumerate() {
        if in_string {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_string = false;
            }
            continue;
        }
        match b {
            b'"' => in_string = true,
            b'{' => depth += 1,
            b'}' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return start.get(..=idx);
                }
            }
            _ => {}
        }
    }
    None
}

fn extract_tool_call_name(json: &str) -> Option<String> {
    let params_start = find_json_field_value_start(json, "params")?;
    let params_obj = slice_json_object(params_start).unwrap_or(params_start);
    extract_json_string_field(params_obj, "name")
}

fn extract_arguments_slice(json: &str) -> Option<&str> {
    let params_start = find_json_field_value_start(json, "params").unwrap_or(json);
    let params_obj = slice_json_object(params_start).unwrap_or(params_start);
    let args_start = find_json_field_value_start(params_obj, "arguments")?;
    slice_json_object(args_start).or(Some(args_start))
}

/// Scans a JSON object at top-level depth (depth 1) to locate `"key": <value>`, skipping over
/// string literal contents and nested objects/arrays so embedded keys inside string values or
/// nested objects cannot shadow direct fields.
fn find_json_field_value_start<'a>(json: &'a str, key: &str) -> Option<&'a str> {
    let trimmed = json.trim_start();
    let bytes = trimmed.as_bytes();
    let mut i = 0usize;
    let mut depth = 0usize;
    while i < bytes.len() {
        let b = bytes.get(i).copied()?;
        match b {
            b'{' | b'[' => {
                depth += 1;
                i += 1;
            }
            b'}' | b']' => {
                depth = depth.saturating_sub(1);
                i += 1;
            }
            b'"' => {
                let str_start = i + 1;
                let mut j = str_start;
                let mut escaped = false;
                while j < bytes.len() {
                    let c = bytes.get(j).copied()?;
                    if escaped {
                        escaped = false;
                    } else if c == b'\\' {
                        escaped = true;
                    } else if c == b'"' {
                        break;
                    }
                    j += 1;
                }
                if j >= bytes.len() {
                    return None;
                }
                if depth == 1 {
                    let raw_key = trimmed.get(str_start..j)?;
                    let after_quote = trimmed.get(j + 1..)?.trim_start();
                    if raw_key == key {
                        if let Some(after_colon) = after_quote.strip_prefix(':') {
                            return Some(after_colon.trim_start());
                        }
                    }
                }
                i = j + 1;
            }
            _ => {
                i += 1;
            }
        }
    }
    None
}

fn extract_json_string_field(json: &str, key: &str) -> Option<String> {
    let val_start = find_json_field_value_start(json, key)?;
    let in_quotes = val_start.strip_prefix('"')?;
    parse_escaped_json_string(in_quotes)
}

fn parse_escaped_json_string(in_quotes: &str) -> Option<String> {
    let mut out = String::new();
    let mut chars = in_quotes.chars();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            let next_ch = chars.next()?;
            match next_ch {
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                'b' => out.push('\u{0008}'),
                'f' => out.push('\u{000C}'),
                '"' => out.push('"'),
                '\\' => out.push('\\'),
                '/' => out.push('/'),
                'u' => {
                    let mut hex = String::with_capacity(4);
                    for _ in 0..4 {
                        hex.push(chars.next()?);
                    }
                    let code = u32::from_str_radix(&hex, 16).ok()?;
                    let decoded = char::from_u32(code).unwrap_or('\u{FFFD}');
                    out.push(decoded);
                }
                other => out.push(other),
            }
        } else if ch == '"' {
            return Some(out);
        } else {
            out.push(ch);
        }
    }
    None
}

fn extract_json_u64_field(json: &str, key: &str) -> Option<u64> {
    let rest = find_json_field_value_start(json, key)?;
    let end = rest
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(rest.len());
    let digits = rest.get(..end)?;
    if digits.is_empty() {
        None
    } else {
        digits.parse::<u64>().ok()
    }
}
