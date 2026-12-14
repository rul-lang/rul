//! In-Memory Model Context Protocol (MCP) Server for Rul (`.rl`).
//!
//! Exposes a zero-dependency, sub-millisecond JSON-RPC 2.0 interface over `stdio`
//! with embedded cold-start agent onboarding (`initialize` instructions, `resources/*`,
//! `prompts/*`, `rul_isa_reference`), full CLI-to-MCP toolchain parity (`rul_link_modules`,
//! `rul_decompile_and_inspect`), custom `stdin`/`args` differential execution, and uniform
//! `RUL-E001..RUL-E093` structured repair diagnostics.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use crate::aot::{
    compile_rl_to_executable, compile_rl_to_executable_for_target,
    compile_shared_lib_elf64_for_target, generate_c_header, run_compiled_executable_with_io,
    AotError, AotTarget,
};
use crate::bytecode::{
    ElemType, RulFormatError, RulProgram, CAP_CLOCK, CAP_DIVERGE, CAP_FFI, CAP_FS_READ,
    CAP_FS_WRITE, CAP_GPU_DISPATCH, CAP_NET, CAP_NET_RING, CAP_NONE, CAP_STDIO, CAP_STORAGE_DMA,
    CAP_TASK,
};
use crate::cas::builtin_intrinsics;
pub use crate::diagnostics::escape_json_string;
use crate::diagnostics::{
    diagnose_format_error, diagnose_link_error_with_modules, diagnose_rls_error,
    diagnose_verify_error, format_cap_mask_symbolic, StructuredDiagnostic,
};
use crate::engine::{
    autotune_schedule, execute_tier0_interpreter, execute_tier0_with_io, execute_tier1_stencil,
    execute_tier2_with_zonemap, format_trace_table, trace_program, ArenaZoneMap, RuntimeValue,
    Tier0IoEnv,
};
use crate::issue_report::{
    execute_issue_report, IssueAction, IssueCategory, IssueReportEnv, IssueReportError,
    IssueReportRequest, IssueTarget,
};
use crate::linker::{link_modules, link_shared_modules, LinkError, LinkOptions, LinkReport};
use crate::mcp_catalog::{
    get_prompt_json, prompts_list_json, query_isa_reference, read_resource,
    resource_templates_list_json, resources_list_json, stdlib_module_source,
    MCP_INITIALIZE_INSTRUCTIONS,
};
use crate::suite10::{load_rl_file, save_rl_file, SuiteError};
use crate::transpiler::{
    assemble_rls, disassemble_rl, program_to_compact_rls, program_to_rls, RlsError,
};
use crate::verifier::{
    verify_module, verify_program, StaticCostSummary, VerifiedSummary, VerifyDiagnostic,
};

/// Maximum accepted JSON-RPC line length (1 MiB) to enforce bounded memory.
pub const MAX_MCP_LINE_BYTES: usize = 1_048_576;

/// Maximum decoded byte length accepted for `stdin_utf8` or `stdin_hex` (`256 KiB`).
pub const MAX_MCP_STDIN_BYTES: usize = 262_144;

/// Maximum decoded byte length accepted for `rl_hex` (`512 KiB`).
pub const MAX_MCP_RL_HEX_BYTES: usize = 524_288;

/// Maximum number of inline `.rls` modules accepted by `rul_link_modules`.
pub const MAX_MCP_LINK_MODULES: usize = 32;

/// Maximum number of built-in `stdlib` names accepted by `rul_link_modules`.
pub const MAX_MCP_STDLIB_MODULES: usize = 32;

/// Maximum number of user CLI arguments accepted by `rul_test_differential`.
pub const MAX_MCP_ARGS: usize = 64;

/// Maximum combined UTF-8 byte length across all `args` in `rul_test_differential` (`64 KiB`).
pub const MAX_MCP_ARGS_TOTAL_BYTES: usize = 65_536;

/// Default node-count threshold below which `rul_link_modules` includes `linked_rls` inline.
const DEFAULT_INLINE_LINKED_RLS_MAX_NODES: usize = 4096;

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
            let instructions_esc = escape_json_string(MCP_INITIALIZE_INSTRUCTIONS);
            let result = format!(
                concat!(
                    r#"{{"protocolVersion":"2024-11-05","#,
                    r#""capabilities":{{"tools":{{"listChanged":false}},"resources":{{"subscribe":false,"listChanged":false}},"prompts":{{"listChanged":false}}}},"#,
                    r#""serverInfo":{{"name":"rul-mcp","version":""#,
                    env!("CARGO_PKG_VERSION"),
                    r#""}},"instructions":"{}"}}"#
                ),
                instructions_esc
            );
            json_rpc_result(&req_id, &result)
        }
        "resources/list" => json_rpc_result(&req_id, &resources_list_json()),
        "resources/templates/list" => json_rpc_result(&req_id, resource_templates_list_json()),
        "resources/read" => handle_resources_read(&req_id, trimmed),
        "prompts/list" => json_rpc_result(&req_id, prompts_list_json()),
        "prompts/get" => handle_prompts_get(&req_id, trimmed),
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

fn handle_resources_read(req_id: &str, raw_json: &str) -> String {
    let params_slice = extract_params_slice(raw_json).unwrap_or("{}");
    let Some(uri) = extract_json_string_field(params_slice, "uri") else {
        return json_rpc_error(req_id, -32602, "Missing required 'uri' in resources/read");
    };
    let Some((mime_type, content)) = read_resource(&uri) else {
        return json_rpc_error(
            req_id,
            -32002,
            &format!("Unknown Rul MCP resource URI: {uri}"),
        );
    };
    let uri_esc = escape_json_string(&uri);
    let text_esc = escape_json_string(content);
    let result = format!(
        r#"{{"contents":[{{"uri":"{uri_esc}","mimeType":"{mime_type}","text":"{text_esc}"}}]}}"#
    );
    json_rpc_result(req_id, &result)
}

fn handle_prompts_get(req_id: &str, raw_json: &str) -> String {
    let params_slice = extract_params_slice(raw_json).unwrap_or("{}");
    let Some(name) = extract_json_string_field(params_slice, "name") else {
        return json_rpc_error(req_id, -32602, "Missing required 'name' in prompts/get");
    };
    let goal = extract_arguments_slice(raw_json)
        .and_then(|args_slice| extract_json_string_field(args_slice, "goal"));
    match get_prompt_json(&name, goal.as_deref()) {
        Ok(result) => json_rpc_result(req_id, &result),
        Err(msg) => json_rpc_error(req_id, -32602, &msg),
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

    fn parse_named(raw: Option<&str>, field_name: &str) -> Result<Self, String> {
        match raw {
            None | Some("executable") => Ok(Self::Executable),
            Some("module") => Ok(Self::Module),
            Some(other) => Err(format!(
                "Invalid '{field_name}' argument '{other}' (expected 'executable' or 'module')"
            )),
        }
    }

    fn parse(raw: Option<&str>) -> Result<Self, String> {
        Self::parse_named(raw, "mode")
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum McpOutputFormat {
    Text,
    Json,
}

impl McpOutputFormat {
    fn parse(raw: Option<&str>, default: Self) -> Result<Self, String> {
        match raw {
            None => Ok(default),
            Some("text") => Ok(Self::Text),
            Some("json") => Ok(Self::Json),
            Some(other) => Err(format!(
                "Invalid 'format' argument '{other}' (expected 'text' or 'json')"
            )),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum McpInspectMode {
    Decompile,
    Inspect,
}

impl McpInspectMode {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Decompile => "decompile",
            Self::Inspect => "inspect",
        }
    }

    fn parse(raw: Option<&str>) -> Result<Self, String> {
        match raw {
            None | Some("decompile") => Ok(Self::Decompile),
            Some("inspect") => Ok(Self::Inspect),
            Some(other) => Err(format!(
                "Invalid 'mode' argument '{other}' (expected 'decompile' or 'inspect')"
            )),
        }
    }
}

fn dispatch_tool_call(tool_name: &str, raw_json: &str) -> Result<String, String> {
    let args_slice = extract_arguments_slice(raw_json).unwrap_or("{}");
    match tool_name {
        "rul_isa_reference" => {
            let topic = extract_json_string_field(args_slice, "topic");
            let opcode = extract_json_string_field(args_slice, "opcode");
            let stdlib_module = extract_json_string_field(args_slice, "stdlib_module");
            let include_source =
                extract_json_bool_field(args_slice, "include_source")?.unwrap_or(false);
            query_isa_reference(
                topic.as_deref(),
                opcode.as_deref(),
                stdlib_module.as_deref(),
                include_source,
            )
        }
        "rul_assemble_and_verify" => {
            let rls = extract_json_string_field(args_slice, "rls_source")
                .ok_or_else(|| "Missing required string argument 'rls_source'".to_string())?;
            let mode_raw = extract_json_string_field(args_slice, "mode");
            let format_raw = extract_json_string_field(args_slice, "format");
            let mode = McpVerifyMode::parse(mode_raw.as_deref())?;
            let format = McpOutputFormat::parse(format_raw.as_deref(), McpOutputFormat::Text)?;
            tool_assemble_and_verify(&rls, mode, format)
        }
        "rul_diagnose_and_repair_hint" => {
            let rls = extract_json_string_field(args_slice, "rls_source")
                .ok_or_else(|| "Missing required string argument 'rls_source'".to_string())?;
            let mode_raw = extract_json_string_field(args_slice, "mode");
            let mode = McpVerifyMode::parse(mode_raw.as_deref())?;
            Ok(tool_diagnose_and_repair_hint(&rls, mode))
        }
        "rul_link_modules" => {
            let modules =
                extract_json_string_array_field(args_slice, "modules", MAX_MCP_LINK_MODULES)?
                    .ok_or_else(|| {
                        "Missing required string array argument 'modules' (1..=32 .rls sources)"
                            .to_string()
                    })?;
            let stdlib =
                extract_json_string_array_field(args_slice, "stdlib", MAX_MCP_STDLIB_MODULES)?
                    .unwrap_or_default();
            let entry = extract_json_string_field(args_slice, "entry");
            let cap = extract_json_string_field(args_slice, "cap");
            let format_raw = extract_json_string_field(args_slice, "format");
            let format = McpOutputFormat::parse(format_raw.as_deref(), McpOutputFormat::Json)?;
            let include_linked_rls = extract_json_bool_field(args_slice, "include_linked_rls")?;
            let output_rl_path = extract_json_string_field(args_slice, "output_rl_path");
            let shared = extract_json_bool_field(args_slice, "shared")?.unwrap_or(false);
            tool_link_modules(
                &modules,
                &stdlib,
                entry,
                cap.as_deref(),
                format,
                include_linked_rls,
                output_rl_path.as_deref(),
                shared,
            )
        }
        "rul_decompile_and_inspect" => {
            let rl_hex = extract_json_string_field(args_slice, "rl_hex");
            let rl_path = extract_json_string_field(args_slice, "rl_path");
            let rls_source = extract_json_string_field(args_slice, "rls_source");
            let mode_raw = extract_json_string_field(args_slice, "mode");
            let verify_mode_raw = extract_json_string_field(args_slice, "verify_mode");
            let format_raw = extract_json_string_field(args_slice, "format");
            let compact_flag = extract_json_bool_field(args_slice, "compact")?.unwrap_or(false);
            let mode = McpInspectMode::parse(mode_raw.as_deref())?;
            let verify_mode =
                McpVerifyMode::parse_named(verify_mode_raw.as_deref(), "verify_mode")?;
            let (format, compact) = match format_raw.as_deref() {
                Some("compact_rls") => (McpOutputFormat::Text, true),
                other => (
                    McpOutputFormat::parse(other, McpOutputFormat::Text)?,
                    compact_flag,
                ),
            };
            tool_decompile_and_inspect(
                rl_hex.as_deref(),
                rl_path.as_deref(),
                rls_source.as_deref(),
                mode,
                verify_mode,
                format,
                compact,
            )
        }
        "rul_test_differential" => {
            let program = load_mcp_program_input(args_slice)?;
            let sample_size = extract_json_u64_field(args_slice, "sample_size")
                .and_then(|v| u32::try_from(v).ok());
            let stdin_utf8 = extract_json_string_field(args_slice, "stdin_utf8");
            let stdin_hex = extract_json_string_field(args_slice, "stdin_hex");
            let args = extract_json_string_array_field(args_slice, "args", MAX_MCP_ARGS)?
                .unwrap_or_default();
            tool_test_differential(
                program,
                sample_size,
                stdin_utf8.as_deref(),
                stdin_hex.as_deref(),
                &args,
            )
        }
        "rul_autotune_schedule" => {
            let program = load_mcp_program_input(args_slice)?;
            let sample_size = extract_json_u64_field(args_slice, "sample_size")
                .and_then(|v| u32::try_from(v).ok());
            tool_autotune_schedule(program, sample_size)
        }
        "rul_compile_standalone" => {
            let program = load_mcp_program_input(args_slice)?;
            let shared = extract_json_bool_field(args_slice, "shared")?.unwrap_or(false);
            let header_path = extract_json_string_field(args_slice, "header_path");
            let target = match extract_json_string_field(args_slice, "target") {
                Some(raw) if raw.eq_ignore_ascii_case("host") => AotTarget::host(),
                Some(raw) => AotTarget::parse(&raw)?,
                None => AotTarget::host(),
            };
            let out_path =
                extract_json_string_field(args_slice, "output_path").unwrap_or_else(|| {
                    let tmp = std::env::temp_dir();
                    let fname = if shared {
                        format!(
                            "{}rul_mcp_shared.{}",
                            target.shared_lib_prefix(),
                            target.shared_lib_extension()
                        )
                    } else if target.is_pe() {
                        "rul_mcp_standalone.exe".to_string()
                    } else if target.is_macho() {
                        "rul_mcp_standalone.macho".to_string()
                    } else {
                        "rul_mcp_standalone.elf".to_string()
                    };
                    tmp.join(fname).to_string_lossy().into_owned()
                });
            tool_compile_standalone(
                &program,
                Path::new(&out_path),
                target,
                shared,
                header_path.as_deref().map(Path::new),
            )
        }
        "rul_trace" => {
            let program = load_mcp_program_input(args_slice)?;
            let sample_size = extract_json_u64_field(args_slice, "sample_size")
                .and_then(|v| u32::try_from(v).ok());
            tool_trace(program, sample_size)
        }
        "rul_cas_intrinsics" => Ok(tool_cas_intrinsics()),
        "rul_report_issue" => tool_report_issue(args_slice),
        _ => Err(format!("Unknown Rul MCP tool: {tool_name}")),
    }
}

fn format_rls_assemble_error_text(err: &RlsError) -> String {
    let sdiag = diagnose_rls_error(err);
    format!(
        "RLS_ASSEMBLE_ERROR: {err:?}\n[{}] HINT: {}\nFIX: {}",
        sdiag.code, sdiag.repair_hint, sdiag.example_fix
    )
}

fn format_rl_format_error_text(err: &RulFormatError) -> String {
    let sdiag = diagnose_format_error(err);
    format!(
        "RL_FORMAT_ERROR: {err}\n[{}] HINT: {}\nFIX: {}",
        sdiag.code, sdiag.repair_hint, sdiag.example_fix
    )
}

fn load_mcp_program_input(args_slice: &str) -> Result<RulProgram, String> {
    let rls_source = extract_json_string_field(args_slice, "rls_source");
    let rl_path = extract_json_string_field(args_slice, "rl_path");
    let rl_hex = extract_json_string_field(args_slice, "rl_hex");
    let source_count = usize::from(rls_source.is_some())
        + usize::from(rl_path.is_some())
        + usize::from(rl_hex.is_some());
    if source_count != 1 {
        return Err(
            "Provide exactly one input source: 'rls_source', 'rl_path', or 'rl_hex'".to_owned(),
        );
    }
    if let Some(src) = rls_source {
        assemble_rls(&src).map_err(|e| format_rls_assemble_error_text(&e))
    } else if let Some(path_str) = rl_path {
        match load_rl_file(&path_str) {
            Ok(p) => Ok(p),
            Err(SuiteError::Format(fmt_err)) => Err(format_rl_format_error_text(&fmt_err)),
            Err(other_err) => Err(format!("RL_LOAD_ERROR ({path_str}): {other_err}")),
        }
    } else if let Some(hex_str) = rl_hex {
        let bytes = decode_hex_bounded(&hex_str, "rl_hex", MAX_MCP_RL_HEX_BYTES)?;
        RulProgram::from_rl_bytes(&bytes).map_err(|fmt_err| format_rl_format_error_text(&fmt_err))
    } else {
        Err("Provide exactly one input source: 'rls_source', 'rl_path', or 'rl_hex'".to_owned())
    }
}

fn format_verify_error_text(program: &RulProgram, diag: &VerifyDiagnostic) -> String {
    let sdiag = diagnose_verify_error(program, diag);
    format!(
        "VERIFY_REJECTED: {diag:?}\n[{}] HINT: {}\nFIX: {}",
        sdiag.code, sdiag.repair_hint, sdiag.example_fix
    )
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

fn format_mcp_inspect_err_json(
    mode: McpInspectMode,
    verify_mode: McpVerifyMode,
    error_message: &str,
    diagnostic: Option<&StructuredDiagnostic>,
) -> String {
    let err_esc = escape_json_string(error_message);
    let diag_json = diagnostic.map_or_else(|| "null".to_owned(), StructuredDiagnostic::to_json);
    format!(
        "{{\"status\":\"error\",\"mode\":\"{}\",\"verify_mode\":\"{}\",\"error\":\"{err_esc}\",\"diagnostic\":{diag_json}}}",
        mode.as_str(),
        verify_mode.as_str()
    )
}

fn format_mcp_link_err_json(
    module_index: Option<usize>,
    error_message: &str,
    diagnostic: Option<&StructuredDiagnostic>,
) -> String {
    let mod_idx_json = module_index.map_or_else(|| "null".to_owned(), |i| i.to_string());
    let err_esc = escape_json_string(error_message);
    let diag_json = diagnostic.map_or_else(|| "null".to_owned(), StructuredDiagnostic::to_json);
    format!(
        "{{\"status\":\"error\",\"module_index\":{mod_idx_json},\"error\":\"{err_esc}\",\"diagnostic\":{diag_json}}}"
    )
}

fn link_error_module_index(err: &LinkError) -> Option<usize> {
    match err {
        LinkError::ModuleVerifyFailed { module_index, .. }
        | LinkError::InvalidLinkMetadata { module_index, .. }
        | LinkError::InvalidFfiMetadata { module_index, .. }
        | LinkError::UnsupportedColumnarModule { module_index }
        | LinkError::UnsupportedNonFunctionModule { module_index }
        | LinkError::CapabilityEscalation { module_index, .. }
        | LinkError::UnresolvedSymbol { module_index, .. } => Some(*module_index),
        LinkError::DuplicateExport { second_module, .. }
        | LinkError::ConflictingFfiImport { second_module, .. } => Some(*second_module),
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

fn parse_cap_mask(raw: &str) -> Result<u64, String> {
    let mut mask = 0u64;
    for part in raw.split('|') {
        let tok = part.trim();
        if tok.is_empty() {
            return Err(format!("Invalid 'cap' value '{raw}'"));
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
                        return Err(format!("Invalid 'cap' hex value '{raw}'"));
                    }
                    u64::from_str_radix(hex, 16)
                        .map_err(|_e| format!("Invalid 'cap' hex value '{raw}'"))?
                } else {
                    other.parse::<u64>().map_err(|_e| {
                        format!(
                            "Invalid 'cap' value '{raw}' (expected hex like 0x108 or symbolic mask like STDIO|DIVERGE)"
                        )
                    })?
                }
            }
        };
        mask |= bit;
    }
    Ok(mask)
}

fn format_link_ok_json(
    report: &LinkReport,
    stdlib_names: &[String],
    rl_binary_bytes: usize,
    link_ns: u64,
    ffi_import_count: usize,
    output_rl_path: Option<&str>,
    linked_rls: Option<&str>,
) -> String {
    let shape_esc = escape_json_string(&format!("{:?}", report.summary.output_shape));
    let elem_esc = escape_json_string(&format!("{:?}", report.summary.output_elem));
    let cap_sym = escape_json_string(&format_cap_mask_symbolic(report.capability_mask));
    let cost_json = format_mcp_static_cost_json(report.summary.static_cost);
    let graph_hash = report.program.compute_graph_hash();

    let mut stdlib_json = String::from("[");
    for (idx, name) in stdlib_names.iter().enumerate() {
        if idx > 0 {
            stdlib_json.push(',');
        }
        stdlib_json.push('"');
        stdlib_json.push_str(&escape_json_string(name));
        stdlib_json.push('"');
    }
    stdlib_json.push(']');

    let out_path_json = output_rl_path.map_or_else(
        || "null".to_owned(),
        |p| format!("\"{}\"", escape_json_string(p)),
    );
    let linked_rls_included = linked_rls.is_some();
    let linked_rls_json = linked_rls.map_or_else(
        || "null".to_owned(),
        |s| format!("\"{}\"", escape_json_string(s)),
    );

    format!(
        "{{\"status\":\"LINKED_OK\",\"capability_mask\":\"{:#x}\",\"capability_symbolic\":\"{cap_sym}\",\"graph_hash\":\"{graph_hash:#018x}\",\"rl_binary_bytes\":{rl_binary_bytes},\"link_ns\":{link_ns},\"module_count\":{},\"stdlib_modules\":{stdlib_json},\"func_count\":{},\"region_count\":{},\"const_data_bytes\":{},\"node_count\":{},\"fusion_groups\":{},\"output_shape\":\"{shape_esc}\",\"output_elem\":\"{elem_esc}\",\"zero_runtime_bounds_checks\":{},\"ffi_import_count\":{ffi_import_count},\"static_cost\":{cost_json},\"output_rl_path\":{out_path_json},\"linked_rls_included\":{linked_rls_included},\"linked_rls\":{linked_rls_json}}}",
        report.capability_mask,
        report.module_count,
        report.func_count,
        report.region_count,
        report.const_data_bytes,
        report.summary.node_count,
        report.summary.fusion_groups,
        report.summary.zero_runtime_bounds_checks
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "direct MCP tool parameter mapping for rul_link_modules"
)]
fn tool_link_modules(
    user_modules: &[String],
    stdlib_names: &[String],
    entry_export: Option<String>,
    cap_raw: Option<&str>,
    format: McpOutputFormat,
    include_linked_rls: Option<bool>,
    output_rl_path: Option<&str>,
    shared: bool,
) -> Result<String, String> {
    if shared && entry_export.is_some() {
        let msg = "Arguments 'shared: true' and 'entry' are mutually exclusive in rul_link_modules";
        return match format {
            McpOutputFormat::Json => Err(format_mcp_link_err_json(None, msg, None)),
            McpOutputFormat::Text => Err(msg.to_owned()),
        };
    }
    if user_modules.is_empty() {
        let msg = "Argument 'modules' must contain at least 1 .rls module source (1..=32)";
        return match format {
            McpOutputFormat::Json => Err(format_mcp_link_err_json(None, msg, None)),
            McpOutputFormat::Text => Err(msg.to_owned()),
        };
    }

    let capability_mask = match cap_raw {
        Some(raw) => match parse_cap_mask(raw) {
            Ok(mask) => Some(mask),
            Err(e) => {
                return match format {
                    McpOutputFormat::Json => Err(format_mcp_link_err_json(None, &e, None)),
                    McpOutputFormat::Text => Err(e),
                };
            }
        },
        None => None,
    };

    let t0 = Instant::now();
    let mut programs: Vec<RulProgram> = Vec::with_capacity(stdlib_names.len() + user_modules.len());

    for (idx, stdlib_name) in stdlib_names.iter().enumerate() {
        let Some(src) = stdlib_module_source(stdlib_name.trim()) else {
            let msg = format!(
                "Unknown built-in stdlib module '{stdlib_name}' (valid: 'vec', 'string', 'str_buf', 'hashmap', 'io', 'http', 'sqlite', 'sqlite_stmt', 'slab', 'json_tape', 'http_client', 'ws_frame', 'tls', 'hex', 'base64', 'sha256')"
            );
            return match format {
                McpOutputFormat::Json => Err(format_mcp_link_err_json(Some(idx), &msg, None)),
                McpOutputFormat::Text => Err(msg),
            };
        };
        let prog = assemble_rls(src).map_err(|e| {
            let sdiag = diagnose_rls_error(&e);
            match format {
                McpOutputFormat::Json => {
                    format_mcp_link_err_json(Some(idx), &e.to_string(), Some(&sdiag))
                }
                McpOutputFormat::Text => format!(
                    "RLS_ASSEMBLE_ERROR (stdlib '{stdlib_name}', module_index={idx}): {e:?}\n[{}] HINT: {}\nFIX: {}",
                    sdiag.code, sdiag.repair_hint, sdiag.example_fix
                ),
            }
        })?;
        programs.push(prog);
    }

    let stdlib_offset = programs.len();
    for (u_idx, rls_src) in user_modules.iter().enumerate() {
        let mod_idx = stdlib_offset + u_idx;
        let prog = assemble_rls(rls_src).map_err(|e| {
            let sdiag = diagnose_rls_error(&e);
            match format {
                McpOutputFormat::Json => {
                    format_mcp_link_err_json(Some(mod_idx), &e.to_string(), Some(&sdiag))
                }
                McpOutputFormat::Text => format!(
                    "RLS_ASSEMBLE_ERROR (module_index={mod_idx}): {e:?}\n[{}] HINT: {}\nFIX: {}",
                    sdiag.code, sdiag.repair_hint, sdiag.example_fix
                ),
            }
        })?;
        programs.push(prog);
    }

    let link_res = if shared {
        link_shared_modules(&programs, capability_mask)
    } else {
        let options = LinkOptions {
            entry_export,
            capability_mask,
        };
        link_modules(&programs, &options)
    };
    let report = match link_res {
        Ok(r) => r,
        Err(link_err) => {
            let sdiag = diagnose_link_error_with_modules(&programs, &link_err);
            let mod_idx = link_error_module_index(&link_err);
            return match format {
                McpOutputFormat::Json => Err(format_mcp_link_err_json(
                    mod_idx,
                    &link_err.to_string(),
                    Some(&sdiag),
                )),
                McpOutputFormat::Text => Err(format!(
                    "LINK_ERROR: {link_err}\n[{}] HINT: {}\nFIX: {}",
                    sdiag.code, sdiag.repair_hint, sdiag.example_fix
                )),
            };
        }
    };
    let link_ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);

    if let Some(out_path_str) = output_rl_path {
        let out_path = Path::new(out_path_str);
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                if let Err(e) = std::fs::create_dir_all(parent) {
                    let msg = format!("Failed to create parent dir {}: {e}", parent.display());
                    return match format {
                        McpOutputFormat::Json => Err(format_mcp_link_err_json(None, &msg, None)),
                        McpOutputFormat::Text => Err(msg),
                    };
                }
            }
        }
        if let Err(e) = save_rl_file(out_path, &report.program) {
            let msg = format!("Failed to save .rl file {out_path_str}: {e}");
            return match format {
                McpOutputFormat::Json => Err(format_mcp_link_err_json(None, &msg, None)),
                McpOutputFormat::Text => Err(msg),
            };
        }
    }

    let rl_bytes = report.program.to_rl_bytes();
    let ffi_import_count = report
        .program
        .decode_ffi_meta()
        .map_or(0, |m| m.imports.len());
    let emit_rls = include_linked_rls
        .unwrap_or(report.summary.node_count <= DEFAULT_INLINE_LINKED_RLS_MAX_NODES);
    let linked_rls = if emit_rls {
        Some(program_to_rls(&report.program))
    } else {
        None
    };

    if format == McpOutputFormat::Json {
        return Ok(format_link_ok_json(
            &report,
            stdlib_names,
            rl_bytes.len(),
            link_ns,
            ffi_import_count,
            output_rl_path,
            linked_rls.as_deref(),
        ));
    }

    let mut out = String::with_capacity(512 + linked_rls.as_ref().map_or(0, String::len));
    let _ = writeln!(out, "STATUS: LINKED_OK");
    let _ = writeln!(
        out,
        "CAPABILITY_MASK: {:#x} ({})",
        report.capability_mask,
        format_cap_mask_symbolic(report.capability_mask)
    );
    let _ = writeln!(
        out,
        "GRAPH_HASH: {:#018x}",
        report.program.compute_graph_hash()
    );
    let _ = writeln!(out, "RL_BINARY_BYTES: {}", rl_bytes.len());
    let _ = writeln!(out, "LINK_NS: {link_ns}");
    let _ = writeln!(out, "MODULE_COUNT: {}", report.module_count);
    let _ = writeln!(out, "FUNC_COUNT: {}", report.func_count);
    let _ = writeln!(out, "REGION_COUNT: {}", report.region_count);
    let _ = writeln!(out, "NODE_COUNT: {}", report.summary.node_count);
    if let Some(p) = output_rl_path {
        let _ = writeln!(out, "OUTPUT_RL_PATH: {p}");
    }
    if let Some(rls_text) = linked_rls {
        let _ = writeln!(out, "--- LINKED_RLS ---");
        out.push_str(&rls_text);
    }
    Ok(out)
}

fn tool_decompile_and_inspect(
    rl_hex: Option<&str>,
    rl_path: Option<&str>,
    rls_source: Option<&str>,
    mode: McpInspectMode,
    verify_mode: McpVerifyMode,
    format: McpOutputFormat,
    compact: bool,
) -> Result<String, String> {
    let source_count = usize::from(rl_hex.is_some())
        + usize::from(rl_path.is_some())
        + usize::from(rls_source.is_some());
    if source_count != 1 {
        let msg = "Provide exactly one input source: 'rl_hex', 'rl_path', or 'rls_source'";
        return match format {
            McpOutputFormat::Json => Err(format_mcp_inspect_err_json(mode, verify_mode, msg, None)),
            McpOutputFormat::Text => Err(msg.to_owned()),
        };
    }

    let program = if let Some(hex_str) = rl_hex {
        let bytes = match decode_hex_bounded(hex_str, "rl_hex", MAX_MCP_RL_HEX_BYTES) {
            Ok(b) => b,
            Err(hex_err) => {
                return match format {
                    McpOutputFormat::Json => Err(format_mcp_inspect_err_json(
                        mode,
                        verify_mode,
                        &hex_err,
                        None,
                    )),
                    McpOutputFormat::Text => Err(hex_err),
                };
            }
        };
        match RulProgram::from_rl_bytes(&bytes) {
            Ok(p) => p,
            Err(fmt_err) => {
                let sdiag = diagnose_format_error(&fmt_err);
                return match format {
                    McpOutputFormat::Json => Err(format_mcp_inspect_err_json(
                        mode,
                        verify_mode,
                        &fmt_err.to_string(),
                        Some(&sdiag),
                    )),
                    McpOutputFormat::Text => Err(format!(
                        "RL_FORMAT_ERROR: {fmt_err}\n[{}] HINT: {}\nFIX: {}",
                        sdiag.code, sdiag.repair_hint, sdiag.example_fix
                    )),
                };
            }
        }
    } else if let Some(path_str) = rl_path {
        match load_rl_file(path_str) {
            Ok(p) => p,
            Err(SuiteError::Format(fmt_err)) => {
                let sdiag = diagnose_format_error(&fmt_err);
                return match format {
                    McpOutputFormat::Json => Err(format_mcp_inspect_err_json(
                        mode,
                        verify_mode,
                        &fmt_err.to_string(),
                        Some(&sdiag),
                    )),
                    McpOutputFormat::Text => Err(format!(
                        "RL_FORMAT_ERROR: {fmt_err}\n[{}] HINT: {}\nFIX: {}",
                        sdiag.code, sdiag.repair_hint, sdiag.example_fix
                    )),
                };
            }
            Err(other_err) => {
                let msg = format!("RL_LOAD_ERROR ({path_str}): {other_err}");
                return match format {
                    McpOutputFormat::Json => {
                        Err(format_mcp_inspect_err_json(mode, verify_mode, &msg, None))
                    }
                    McpOutputFormat::Text => Err(msg),
                };
            }
        }
    } else if let Some(src) = rls_source {
        match assemble_rls(src) {
            Ok(p) => p,
            Err(rls_err) => {
                let sdiag = diagnose_rls_error(&rls_err);
                return match format {
                    McpOutputFormat::Json => Err(format_mcp_inspect_err_json(
                        mode,
                        verify_mode,
                        &rls_err.to_string(),
                        Some(&sdiag),
                    )),
                    McpOutputFormat::Text => Err(format_rls_assemble_error_text(&rls_err)),
                };
            }
        }
    } else {
        return Err(
            "Provide exactly one input source: 'rl_hex', 'rl_path', or 'rls_source'".to_owned(),
        );
    };

    let verify_res = match verify_mode {
        McpVerifyMode::Executable => verify_program(&program),
        McpVerifyMode::Module => verify_module(&program),
    };
    let (verified, summary_opt, diag_opt) = match verify_res {
        Ok(s) => (true, Some(s), None),
        Err(d) => {
            let sdiag = diagnose_verify_error(&program, &d);
            (false, None, Some(sdiag))
        }
    };

    let rl_bytes = program.to_rl_bytes();
    let graph_hash = program.compute_graph_hash();
    let cap_sym = format_cap_mask_symbolic(program.capability_mask);
    let ffi_import_count = program.decode_ffi_meta().map_or(0, |m| m.imports.len());
    let (rls_out, disasm_out, status_str) = match mode {
        McpInspectMode::Decompile => (
            Some(if compact {
                program_to_compact_rls(&program)
            } else {
                program_to_rls(&program)
            }),
            None,
            "DECOMPILED_OK",
        ),
        McpInspectMode::Inspect => (None, Some(disassemble_rl(&program)), "INSPECTED_OK"),
    };

    if format == McpOutputFormat::Json {
        let shape_json = summary_opt.as_ref().map_or_else(
            || "null".to_owned(),
            |s| {
                format!(
                    "\"{}\"",
                    escape_json_string(&format!("{:?}", s.output_shape))
                )
            },
        );
        let elem_json = summary_opt.as_ref().map_or_else(
            || "null".to_owned(),
            |s| {
                format!(
                    "\"{}\"",
                    escape_json_string(&format!("{:?}", s.output_elem))
                )
            },
        );
        let cost_json = summary_opt.as_ref().map_or_else(
            || "null".to_owned(),
            |s| format_mcp_static_cost_json(s.static_cost),
        );
        let diag_json = diag_opt
            .as_ref()
            .map_or_else(|| "null".to_owned(), StructuredDiagnostic::to_json);
        let rls_json = rls_out.as_deref().map_or_else(
            || "null".to_owned(),
            |s| format!("\"{}\"", escape_json_string(s)),
        );
        let disasm_json = disasm_out.as_deref().map_or_else(
            || "null".to_owned(),
            |s| format!("\"{}\"", escape_json_string(s)),
        );
        return Ok(format!(
            "{{\"status\":\"{status_str}\",\"mode\":\"{}\",\"verify_mode\":\"{}\",\"verified\":{verified},\"graph_hash\":\"{graph_hash:#018x}\",\"rl_binary_bytes\":{},\"capability_mask\":\"{:#x}\",\"capability_symbolic\":\"{}\",\"arena_count\":{},\"proof_count\":{},\"node_count\":{},\"const_data_bytes\":{},\"ffi_import_count\":{ffi_import_count},\"output_shape\":{shape_json},\"output_elem\":{elem_json},\"static_cost\":{cost_json},\"diagnostic\":{diag_json},\"rls_source\":{rls_json},\"disassembly\":{disasm_json}}}",
            mode.as_str(),
            verify_mode.as_str(),
            rl_bytes.len(),
            program.capability_mask,
            escape_json_string(&cap_sym),
            program.arenas.len(),
            program.proofs.len(),
            program.nodes.len(),
            program.const_data.len()
        ));
    }

    let body_len = rls_out
        .as_ref()
        .map_or(0, String::len)
        .max(disasm_out.as_ref().map_or(0, String::len));
    let mut out = String::with_capacity(512 + body_len);
    let _ = writeln!(out, "STATUS: {status_str}");
    if verified {
        let _ = writeln!(
            out,
            "VERIFY_STATUS: VERIFIED_OK (mode={})",
            verify_mode.as_str()
        );
    } else if let Some(ref sd) = diag_opt {
        let _ = writeln!(
            out,
            "VERIFY_STATUS: VERIFY_REJECTED [{}] (mode={}) HINT: {} | FIX: {}",
            sd.code,
            verify_mode.as_str(),
            sd.repair_hint,
            sd.example_fix
        );
    }
    let _ = writeln!(out, "GRAPH_HASH: {graph_hash:#018x}");
    let _ = writeln!(out, "RL_BINARY_BYTES: {}", rl_bytes.len());
    let _ = writeln!(
        out,
        "CAPABILITY_MASK: {:#x} ({cap_sym})",
        program.capability_mask
    );
    let _ = writeln!(
        out,
        "SECTIONS: arenas={} proofs={} nodes={} const_data_bytes={} ffi_imports={ffi_import_count}",
        program.arenas.len(),
        program.proofs.len(),
        program.nodes.len(),
        program.const_data.len()
    );
    if let Some(rls_text) = rls_out {
        let _ = writeln!(out, "--- DECOMPILED_RLS ---");
        out.push_str(&rls_text);
    } else if let Some(disasm_text) = disasm_out {
        let _ = writeln!(out, "--- NODEFRAME_DISASSEMBLY ---");
        out.push_str(&disasm_text);
    }
    Ok(out)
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
                McpOutputFormat::Text => Err(format_rls_assemble_error_text(&e)),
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
                McpOutputFormat::Text => Err(format_verify_error_text(&program, &diag)),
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
    mut program: RulProgram,
    sample_size_override: Option<u32>,
) -> Result<(RulProgram, VerifiedSummary, Vec<Vec<f64>>), String> {
    if let Some(override_len) = sample_size_override {
        let clamped = override_len.clamp(8, 1_000_000);
        for arena in &mut program.arenas {
            arena.element_count = clamped;
        }
    }
    let summary = verify_program(&program).map_err(|d| format_verify_error_text(&program, &d))?;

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
    Ok((program, summary, owned_arenas))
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

fn runtime_value_to_bits(val: &RuntimeValue) -> u64 {
    match val {
        RuntimeValue::Scalar(v) => v.to_bits(),
        RuntimeValue::TypedScalar(ts) => ts.bits,
        RuntimeValue::ColumnF64(_) | RuntimeValue::ColumnMask(_) => 0,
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

fn format_bytes_preview_utf8(bytes: &[u8]) -> String {
    const MAX_PREVIEW: usize = 256;
    let slice = bytes.get(..MAX_PREVIEW).unwrap_or(bytes);
    let lossy = String::from_utf8_lossy(slice);
    let escaped = escape_json_string(&lossy);
    if bytes.len() > MAX_PREVIEW {
        format!("\"{escaped}\"... (truncated, total {} bytes)", bytes.len())
    } else {
        format!("\"{escaped}\"")
    }
}

fn format_bytes_preview_hex(bytes: &[u8]) -> String {
    const MAX_PREVIEW: usize = 64;
    let slice = bytes.get(..MAX_PREVIEW).unwrap_or(bytes);
    let mut out = String::with_capacity(slice.len() * 2 + 32);
    for &b in slice {
        let _ = write!(out, "{b:02x}");
    }
    if bytes.len() > MAX_PREVIEW {
        let _ = write!(out, "... (total {} bytes)", bytes.len());
    }
    out
}

fn append_io_preview_lines(
    out: &mut String,
    exit_code: i32,
    stdin_len: usize,
    stdout_bytes: &[u8],
    stderr_bytes: &[u8],
) {
    let _ = writeln!(out, "EXIT_CODE: {exit_code}");
    let _ = writeln!(out, "STDIN_BYTES: {stdin_len}");
    let _ = writeln!(out, "STDOUT_BYTES: {}", stdout_bytes.len());
    if !stdout_bytes.is_empty() {
        let _ = writeln!(
            out,
            "STDOUT_UTF8_PREVIEW: {}",
            format_bytes_preview_utf8(stdout_bytes)
        );
        let _ = writeln!(
            out,
            "STDOUT_HEX_PREVIEW: {}",
            format_bytes_preview_hex(stdout_bytes)
        );
    }
    if !stderr_bytes.is_empty() {
        let _ = writeln!(out, "STDERR_BYTES: {}", stderr_bytes.len());
        let _ = writeln!(
            out,
            "STDERR_UTF8_PREVIEW: {}",
            format_bytes_preview_utf8(stderr_bytes)
        );
    }
}

fn tool_test_differential(
    program: RulProgram,
    sample_size_override: Option<u32>,
    stdin_utf8: Option<&str>,
    stdin_hex: Option<&str>,
    args: &[String],
) -> Result<String, String> {
    static AOT_DIFF_SEQ: AtomicU64 = AtomicU64::new(0);

    if stdin_utf8.is_some() && stdin_hex.is_some() {
        return Err(
            "Arguments 'stdin_utf8' and 'stdin_hex' are mutually exclusive; provide at most one"
                .to_owned(),
        );
    }
    let stdin_bytes: Vec<u8> = if let Some(s) = stdin_utf8 {
        if s.len() > MAX_MCP_STDIN_BYTES {
            return Err(format!(
                "Argument 'stdin_utf8' exceeds {MAX_MCP_STDIN_BYTES}-byte (256 KiB) limit"
            ));
        }
        s.as_bytes().to_vec()
    } else if let Some(h) = stdin_hex {
        decode_hex_bounded(h, "stdin_hex", MAX_MCP_STDIN_BYTES)?
    } else {
        Vec::new()
    };

    let mut total_arg_bytes = 0usize;
    let mut arg_bytes: Vec<Vec<u8>> = Vec::with_capacity(args.len());
    for arg in args {
        total_arg_bytes = total_arg_bytes.saturating_add(arg.len());
        if total_arg_bytes > MAX_MCP_ARGS_TOTAL_BYTES {
            return Err(format!(
                "Combined byte length of 'args' exceeds {MAX_MCP_ARGS_TOTAL_BYTES}-byte (64 KiB) limit"
            ));
        }
        arg_bytes.push(arg.as_bytes().to_vec());
    }

    let (program, summary, owned_arenas) =
        prepare_program_and_arenas(program, sample_size_override)?;
    let forbidden = program.capability_mask & (CAP_FS_WRITE | CAP_NET | CAP_CLOCK | CAP_FFI);
    if forbidden != 0 {
        return Err(format!(
            "DIFFERENTIAL_FORBIDDEN_CAPABILITY: rul_test_differential forbids mutating or non-deterministic capabilities CAP_FS_WRITE, CAP_NET, CAP_CLOCK, or CAP_FFI (found forbidden bits {forbidden:#x} [{}] in capability_mask {:#x})",
            format_cap_mask_symbolic(forbidden),
            program.capability_mask
        ));
    }
    let input_slices: Vec<&[f64]> = owned_arenas.iter().map(Vec::as_slice).collect();

    if program.uses_structured_control_or_locals() {
        let io_env = Tier0IoEnv {
            args: &arg_bytes,
            stdin: &stdin_bytes,
            cwd: None,
        };
        let t0 = execute_tier0_with_io(&program, &input_slices, &io_env)
            .map_err(|e| format!("TIER0_EXEC_ERROR: {e:?}"))?;
        let mut out = String::with_capacity(512);

        if program.arenas.is_empty() {
            let seq = AOT_DIFF_SEQ.fetch_add(1, Ordering::Relaxed);
            let ext = if AotTarget::host().is_pe() {
                ".exe"
            } else {
                ""
            };
            let tmp_exe = std::env::temp_dir()
                .join(format!("rul_mcp_diff_{}_{seq}{ext}", std::process::id()));
            let aot_rep = compile_rl_to_executable(&program, &tmp_exe).map_err(|e| match e {
                AotError::VerificationFailed(diag) => format_verify_error_text(&program, &diag),
                other => format!("AOT_COMPILE_ERROR: {other:?}"),
            })?;
            let aot_res = run_compiled_executable_with_io(&tmp_exe, &arg_bytes, &stdin_bytes, None);
            let _ = std::fs::remove_file(&tmp_exe);
            let aot = aot_res.map_err(|e| format!("AOT_EXEC_ERROR: {e:?}"))?;

            if t0.exit_code != aot.exit_code {
                return Err(format!(
                    "AOT_EQUIVALENCE_ERROR (exit_code): Tier0={} != AOT={}",
                    t0.exit_code, aot.exit_code
                ));
            }
            if t0.stderr != aot.stderr {
                return Err(format!(
                    "AOT_EQUIVALENCE_ERROR (stderr): Tier0 len={} != AOT len={}",
                    t0.stderr.len(),
                    aot.stderr.len()
                ));
            }

            if let Some(rep0) = t0.report {
                if program.has_output_region() {
                    let mut expected_stdout = t0.stdout;
                    expected_stdout.extend_from_slice(rep0.output_bytes.as_deref().unwrap_or(&[]));
                    if expected_stdout != aot.stdout {
                        return Err(format!(
                            "AOT_EQUIVALENCE_ERROR (OutputRegion): Tier0 len={} != AOT len={}",
                            expected_stdout.len(),
                            aot.stdout.len()
                        ));
                    }
                    let _ = writeln!(out, "STATUS: DIFFERENTIAL_EQUIVALENCE_PASS");
                    let _ = writeln!(out, "MODE: STRUCTURED_IO_TIER0_VS_ELF64_AOT");
                    let _ = writeln!(out, "OUTPUT: {}", format_runtime_value(&rep0.output));
                    append_io_preview_lines(
                        &mut out,
                        aot.exit_code,
                        stdin_bytes.len(),
                        &aot.stdout,
                        &aot.stderr,
                    );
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
                    if aot.stdout.len() < 8 {
                        return Err(format!(
                            "AOT_EQUIVALENCE_ERROR: expected at least 8 trailing scalar bytes on AOT stdout, got {}",
                            aot.stdout.len()
                        ));
                    }
                    let split_at = aot.stdout.len() - 8;
                    let (aot_stream_stdout, aot_scalar_slice) = aot.stdout.split_at(split_at);
                    if t0.stdout.as_slice() != aot_stream_stdout {
                        return Err(format!(
                            "AOT_EQUIVALENCE_ERROR (stdout): Tier0 len={} != AOT len={}",
                            t0.stdout.len(),
                            aot_stream_stdout.len()
                        ));
                    }
                    let aot_bits =
                        u64::from_le_bytes(aot_scalar_slice.try_into().map_err(|_e| {
                            "AOT_EQUIVALENCE_ERROR: failed to decode 8-byte scalar".to_owned()
                        })?);
                    let tier0_bits = runtime_value_to_bits(&rep0.output);
                    if !mcp_scalars_equivalent(summary.output_elem, tier0_bits, aot_bits) {
                        return Err(format!(
                            "AOT_EQUIVALENCE_ERROR ({:?}): Tier0=0x{tier0_bits:016x} != AOT=0x{aot_bits:016x}",
                            summary.output_elem
                        ));
                    }
                    let _ = writeln!(out, "STATUS: DIFFERENTIAL_EQUIVALENCE_PASS");
                    let _ = writeln!(out, "MODE: STRUCTURED_SCALAR_TIER0_VS_ELF64_AOT");
                    let _ = writeln!(out, "OUTPUT: {}", format_runtime_value(&rep0.output));
                    append_io_preview_lines(
                        &mut out,
                        aot.exit_code,
                        stdin_bytes.len(),
                        aot_stream_stdout,
                        &aot.stderr,
                    );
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
                }
            } else {
                // Early exit via SysExit(code): byte-identical stdout, stderr, and exit_code.
                if t0.stdout != aot.stdout {
                    return Err(format!(
                        "AOT_EQUIVALENCE_ERROR (SysExit stdout): Tier0 len={} != AOT len={}",
                        t0.stdout.len(),
                        aot.stdout.len()
                    ));
                }
                let _ = writeln!(out, "STATUS: DIFFERENTIAL_EQUIVALENCE_PASS");
                let _ = writeln!(out, "MODE: STRUCTURED_SYSEXIT_TIER0_VS_ELF64_AOT");
                append_io_preview_lines(
                    &mut out,
                    aot.exit_code,
                    stdin_bytes.len(),
                    &aot.stdout,
                    &aot.stderr,
                );
                let _ = writeln!(
                    out,
                    "AOT_ELF64: elf_bytes={} codegen_ns={}",
                    aot_rep.elf_bytes, aot_rep.codegen_ns
                );
            }
        } else {
            let _ = writeln!(out, "STATUS: TIER0_ORACLE_PASS");
            if let Some(rep0) = t0.report {
                let _ = writeln!(out, "OUTPUT: {}", format_runtime_value(&rep0.output));
                let _ = writeln!(
                    out,
                    "TIER0_INTERPRETER: exec_ns={} alloc_bytes={}",
                    rep0.telemetry.exec_ns, rep0.telemetry.intermediate_bytes_allocated
                );
            }
            append_io_preview_lines(
                &mut out,
                t0.exit_code,
                stdin_bytes.len(),
                &t0.stdout,
                &t0.stderr,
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
    program: RulProgram,
    sample_size_override: Option<u32>,
) -> Result<String, String> {
    let (mut program, _summary, owned_arenas) =
        prepare_program_and_arenas(program, sample_size_override)?;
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
    program: &RulProgram,
    output_path: &Path,
    target: AotTarget,
    shared: bool,
    header_path: Option<&Path>,
) -> Result<String, String> {
    if header_path.is_some() && !shared {
        return Err(
            "Argument 'header_path' requires 'shared: true' in rul_compile_standalone".to_owned(),
        );
    }
    if shared {
        if let Some(parent) = output_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("Failed to create {}: {e}", parent.display()))?;
            }
        }
        let report = compile_shared_lib_elf64_for_target(program, output_path, target).map_err(
            |e| match e {
                AotError::VerificationFailed(diag) => format_verify_error_text(program, &diag),
                other => format!("AOT_COMPILE_ERROR: {other:?}"),
            },
        )?;
        let mut header_bytes = 0usize;
        if let Some(h_path) = header_path {
            if let Some(parent) = h_path.parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent)
                        .map_err(|e| format!("Failed to create {}: {e}", parent.display()))?;
                }
            }
            let header_src = generate_c_header(program).map_err(|e| match e {
                AotError::VerificationFailed(diag) => format_verify_error_text(program, &diag),
                other => format!("HEADER_GEN_ERROR: {other:?}"),
            })?;
            header_bytes = header_src.len();
            std::fs::write(h_path, header_src.as_bytes())
                .map_err(|e| format!("Failed to write C header {}: {e}", h_path.display()))?;
        }
        let export_count = program.decode_export_meta().map_or(0, |m| m.exports.len());
        let mut out = String::with_capacity(320);
        let _ = writeln!(out, "STATUS: AOT_ELF64_SHARED_COMPILED");
        let _ = writeln!(out, "TARGET: {}", report.target);
        let _ = writeln!(out, "LIBRARY_PATH: {}", output_path.display());
        if let Some(h_path) = header_path {
            let _ = writeln!(out, "HEADER_PATH: {}", h_path.display());
            let _ = writeln!(out, "HEADER_BYTES: {header_bytes}");
        }
        let _ = writeln!(out, "EXPORTS: {export_count}");
        let _ = writeln!(out, "ELF_BYTES: {}", report.elf_bytes);
        let _ = writeln!(out, "MACHINE_CODE_BYTES: {}", report.machine_code_bytes);
        let _ = writeln!(out, "SIMD_VECTORIZED: {}", report.simd_vectorized);
        let _ = writeln!(out, "VERIFY_NS: {}", report.verify_ns);
        let _ = writeln!(out, "CODEGEN_NS: {}", report.codegen_ns);
        let _ = writeln!(out, "TOTAL_COMPILE_NS: {}", report.total_compile_ns);
        return Ok(out);
    }

    let report =
        compile_rl_to_executable_for_target(program, output_path, target).map_err(|e| match e {
            AotError::VerificationFailed(diag) => format_verify_error_text(program, &diag),
            other => format!("AOT_COMPILE_ERROR: {other:?}"),
        })?;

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

fn tool_trace(program: RulProgram, sample_size_override: Option<u32>) -> Result<String, String> {
    let (program, _summary, owned_arenas) =
        prepare_program_and_arenas(program, sample_size_override)?;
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

fn tool_report_issue(args_slice: &str) -> Result<String, String> {
    let action_raw = extract_json_string_field(args_slice, "action");
    let action = IssueAction::parse(action_raw.as_deref())
        .map_err(|e| IssueReportError::simple("INVALID_REQUEST", e).to_json())?;

    let target_raw = extract_json_string_field(args_slice, "target");
    let target = IssueTarget::parse(target_raw.as_deref())
        .map_err(|e| IssueReportError::simple("INVALID_REQUEST", e).to_json())?;

    let category_raw = extract_json_string_field(args_slice, "category").ok_or_else(|| {
        IssueReportError::simple(
            "INVALID_REQUEST",
            "Missing required string argument 'category'",
        )
        .to_json()
    })?;
    let category = IssueCategory::parse(&category_raw)
        .map_err(|e| IssueReportError::simple("INVALID_REQUEST", e).to_json())?;

    let title = extract_json_string_field(args_slice, "title").ok_or_else(|| {
        IssueReportError::simple(
            "INVALID_REQUEST",
            "Missing required string argument 'title'",
        )
        .to_json()
    })?;
    let summary = extract_json_string_field(args_slice, "summary").ok_or_else(|| {
        IssueReportError::simple(
            "INVALID_REQUEST",
            "Missing required string argument 'summary'",
        )
        .to_json()
    })?;

    let user_confirmed = extract_json_bool_field(args_slice, "user_confirmed")
        .map_err(|e| IssueReportError::simple("INVALID_REQUEST", e).to_json())?
        .unwrap_or(false);
    let allow_duplicate = extract_json_bool_field(args_slice, "allow_duplicate")
        .map_err(|e| IssueReportError::simple("INVALID_REQUEST", e).to_json())?
        .unwrap_or(false);

    let project_dir = extract_json_string_field(args_slice, "project_dir")
        .map_or_else(|| PathBuf::from("."), PathBuf::from);
    let env = IssueReportEnv::for_project_dir(project_dir);

    let request = IssueReportRequest {
        action,
        target,
        repo: extract_json_string_field(args_slice, "repo"),
        category,
        title,
        summary,
        expected: extract_json_string_field(args_slice, "expected"),
        actual: extract_json_string_field(args_slice, "actual"),
        diagnostic_or_log: extract_json_string_field(args_slice, "diagnostic_or_log"),
        rls_source: extract_json_string_field(args_slice, "rls_source"),
        rl_path: extract_json_string_field(args_slice, "rl_path"),
        rl_hex: extract_json_string_field(args_slice, "rl_hex"),
        confirm_token: extract_json_string_field(args_slice, "confirm_token"),
        user_confirmed,
        allow_duplicate,
    };

    execute_issue_report(&request, &env)
        .map(|outcome| outcome.to_json())
        .map_err(|err| err.to_json())
}

fn tools_list_json() -> &'static str {
    concat!(
        r#"{"tools":["#,
        r#"{"name":"rul_isa_reference","description":"Read the embedded Rul v1.0 105-opcode ISA Reference Card, filter by topic (including aliases overview/quickstart/intro/summary/all -> isa_card) or case-insensitive opcode name, or inspect any built-in stdlib module (vec, string, str_buf, hashmap, io, http, sqlite, sqlite_stmt, slab, json_tape, http_client, ws_frame, tls, hex, base64, sha256) with ready-to-paste caller import templates and optional verbatim .rls source.","inputSchema":{"type":"object","properties":{"topic":{"type":"string","enum":["isa_card","headers","columnar","structured","ownership_dispatch","syscalls_net","tasks_ffi","linking","diagnostics","stdlib_catalog","examples","overview","quickstart","intro","summary","all"],"description":"Optional reference section (defaults to 'isa_card'; aliases 'overview', 'quickstart', 'intro', 'summary', 'all' resolve to 'isa_card')"},"opcode":{"type":"string","description":"Optional case-insensitive Rul opcode filter (e.g. 'ArenaMutate', 'FfiCall', 'ChanBindEventfd')"},"stdlib_module":{"type":"string","enum":["vec","string","str_buf","hashmap","io","http","sqlite","sqlite_stmt","slab","json_tape","http_client","ws_frame","tls","hex","base64","sha256"],"description":"Optional built-in stdlib module to inspect"},"include_source":{"type":"boolean","description":"When true with stdlib_module, includes the full verbatim embedded .rls source (default false)"}}}},"#,
        r#"{"name":"rul_assemble_and_verify","description":"Assemble flat symbolic .rls IR into a 128-bit .rl binary program and run the O(N) linear verifier (< 0.1 ms). Supports optional 'mode' ('executable' | 'module') and 'format' ('text' | 'json').","inputSchema":{"type":"object","properties":{"rls_source":{"type":"string","description":"Flat symbolic .rls program text"},"mode":{"type":"string","enum":["executable","module"],"description":"Optional verification mode: 'executable' (default) or 'module' for linkable libraries"},"format":{"type":"string","enum":["text","json"],"description":"Optional output format: 'text' (default) or 'json' for structured diagnostics"}},"required":["rls_source"]}},"#,
        r#"{"name":"rul_diagnose_and_repair_hint","description":"Assemble and statically verify a .rls program or library module and return a deterministic JSON diagnostic with stable RUL-E* code, expected/actual context, actionable repair_hint, and concrete .rls example_fix.","inputSchema":{"type":"object","properties":{"rls_source":{"type":"string","description":"Flat symbolic .rls program text"},"mode":{"type":"string","enum":["executable","module"],"description":"Optional verification mode: 'executable' (default) or 'module'"}},"required":["rls_source"]}},"#,
        r#"{"name":"rul_link_modules","description":"Verify and deterministically link 1..=32 .rls modules in memory (with optional embedded stdlib modules prepended automatically) under zero-escalation capability enforcement, supporting both standalone executables and Section 5d RLFX shared libraries (shared: true), returning verified JSON/text summaries, optional lossless linked_rls, and optional .rl output file.","inputSchema":{"type":"object","properties":{"modules":{"type":"array","items":{"type":"string"},"description":"Array of 1..=32 .rls module source strings ordered library-first, entry-last"},"stdlib":{"type":"array","items":{"type":"string","enum":["vec","string","str_buf","hashmap","io","http","sqlite","sqlite_stmt","slab","json_tape","http_client","ws_frame","tls","hex","base64","sha256"]},"description":"Optional built-in stdlib module names assembled from embedded sources and prepended before modules"},"entry":{"type":"string","description":"Optional exported 0-arity entry function symbol name (mutually exclusive with shared: true)"},"shared":{"type":"boolean","description":"When true, links a Section 5d RLFX v1 C-ABI shared library via link_shared_modules without requiring a 0-arity entry function"},"cap":{"type":"string","description":"Optional symbolic or hex capability ceiling (e.g. '0x0', 'STDIO|DIVERGE')"},"format":{"type":"string","enum":["json","text"],"description":"Optional output format: 'json' (default) or 'text'"},"include_linked_rls":{"type":"boolean","description":"Include lossless decompiled linked_rls (defaults to true when node_count <= 4096, false above 4096)"},"output_rl_path":{"type":"string","description":"Optional filesystem path to write the verified .rl binary"}},"required":["modules"]}},"#,
        r#"{"name":"rul_decompile_and_inspect","description":"Decode, verify, and losslessly decompile (canonical .rls or Compact .rls shorthand via compact:true / format:'compact_rls') or disassemble (128-bit NodeFrame table) a .rl binary (from rl_hex <= 512 KiB or rl_path) or .rls source, mapping malformed .rl bytes through RUL-E001..RUL-E013 diagnostics.","inputSchema":{"type":"object","properties":{"rl_hex":{"type":"string","description":"Even-length hexadecimal .rl binary image (decoded <= 512 KiB; mutually exclusive with rl_path and rls_source)"},"rl_path":{"type":"string","description":"Filesystem path to a .rl binary file (mutually exclusive with rl_hex and rls_source)"},"rls_source":{"type":"string","description":"Flat symbolic .rls source (mutually exclusive with rl_hex and rl_path)"},"mode":{"type":"string","enum":["decompile","inspect"],"description":"Output mode: 'decompile' (default, lossless .rls) or 'inspect' (128-bit NodeFrame disassembly)"},"verify_mode":{"type":"string","enum":["executable","module"],"description":"Verification mode: 'executable' (default) or 'module'"},"format":{"type":"string","enum":["text","json","compact_rls"],"description":"Output format: 'text' (default), 'json', or 'compact_rls' (text output with Compact .rls shorthand)"},"compact":{"type":"boolean","description":"When true in 'decompile' mode, emits lossless Compact .rls shorthand instead of canonical .rls (default false; also enabled by format='compact_rls')"}}}},"#,
        r#"{"name":"rul_test_differential","description":"Run differential execution comparing Tier 0 Interpreter vs native ELF64 AOT (for structured programs, supporting custom stdin_utf8, stdin_hex <= 256 KiB, and args <= 64 while forbidding CAP_FS_WRITE|CAP_NET|CAP_CLOCK|CAP_FFI) or Tier 0/1/2 on generated SYNTHETIC sample arenas (for columnar pipelines). Accepts exactly one of rls_source, rl_path (e.g. output_rl_path from rul_link_modules), or rl_hex (<= 512 KiB).","inputSchema":{"type":"object","properties":{"rls_source":{"type":"string","description":"Flat symbolic .rls program text (mutually exclusive with rl_path and rl_hex)"},"rl_path":{"type":"string","description":"Filesystem path to a .rl binary file such as output_rl_path from rul_link_modules (mutually exclusive with rls_source and rl_hex)"},"rl_hex":{"type":"string","description":"Even-length hexadecimal .rl binary image (decoded <= 512 KiB; mutually exclusive with rls_source and rl_path)"},"sample_size":{"type":"integer","description":"Optional element count override for synthetic columnar sample arenas"},"stdin_utf8":{"type":"string","description":"Optional UTF-8 stdin payload (<= 256 KiB; mutually exclusive with stdin_hex)"},"stdin_hex":{"type":"string","description":"Optional even-length hex stdin payload (decoded <= 256 KiB; mutually exclusive with stdin_utf8)"},"args":{"type":"array","items":{"type":"string"},"description":"Optional array of <= 64 user CLI arguments (<= 64 KiB total)"}}}},"#,
        r#"{"name":"rul_autotune_schedule","description":"Sweep ScheduleHint policies (AutoL1Tile, SimdStream, MultiCore) on generated SYNTHETIC sample arenas (deterministic pattern, not user data — this tool accepts no real arena data), pick the highest hardware reward score, and return the tuned .rls program. Accepts exactly one of rls_source, rl_path, or rl_hex (<= 512 KiB).","inputSchema":{"type":"object","properties":{"rls_source":{"type":"string","description":"Flat symbolic .rls program text (mutually exclusive with rl_path and rl_hex)"},"rl_path":{"type":"string","description":"Filesystem path to a .rl binary file (mutually exclusive with rls_source and rl_hex)"},"rl_hex":{"type":"string","description":"Even-length hexadecimal .rl binary image (decoded <= 512 KiB; mutually exclusive with rls_source and rl_path)"},"sample_size":{"type":"integer","description":"Optional element count override for autotuning"}}}},"#,
        r#"{"name":"rul_compile_standalone","description":"Compile a .rls source or .rl binary (rl_path / rl_hex <= 512 KiB) directly into a zero-runtime standalone native executable (Linux ELF64, Apple Silicon Mach-O 64, or Windows x64 PE32+ .exe) or position-independent C-ABI shared library (.so / .dylib / .dll with optional C header when shared: true) for x86_64, aarch64, aarch64-macos, or x86_64-windows in < 1 ms.","inputSchema":{"type":"object","properties":{"rls_source":{"type":"string","description":"Flat symbolic .rls program text (mutually exclusive with rl_path and rl_hex)"},"rl_path":{"type":"string","description":"Filesystem path to a .rl binary file such as output_rl_path from rul_link_modules (mutually exclusive with rls_source and rl_hex)"},"rl_hex":{"type":"string","description":"Even-length hexadecimal .rl binary image (decoded <= 512 KiB; mutually exclusive with rls_source and rl_path)"},"output_path":{"type":"string","description":"Output filesystem path for the standalone binary or shared library (.so / .dylib / .dll)"},"shared":{"type":"boolean","description":"When true, emits a position-independent shared library (.so / .dylib / .dll) exporting Section 5d RLFX v1 symbols"},"header_path":{"type":"string","description":"Optional output path for the generated C99/C++ header (.h); requires shared: true"},"target":{"type":"string","enum":["host","x86_64","aarch64","aarch64-macos","x86_64-windows"],"description":"Optional target architecture/OS ('host' | 'x86_64' | 'amd64' | 'aarch64' | 'arm64' | 'aarch64-macos' | 'arm64-macos' | 'aarch64-apple-darwin' | 'macos-arm64' | 'x86_64-windows' | 'win64' | 'windows-x86_64' | 'x86_64-pc-windows-msvc' | 'x86_64-pc-windows-gnu'; defaults to host OS/CPU)"}}}},"#,
        r#"{"name":"rul_trace","description":"Execute a .rls source or .rl binary (rl_path / rl_hex <= 512 KiB) in White-Box Trace mode on generated SYNTHETIC sample arenas (deterministic pattern, not user data — this tool accepts no real arena data), returning deterministic per-node statistics (min, max, sum/trues, NaN/Inf count, sample values) for every SSA node.","inputSchema":{"type":"object","properties":{"rls_source":{"type":"string","description":"Flat symbolic .rls program text (mutually exclusive with rl_path and rl_hex)"},"rl_path":{"type":"string","description":"Filesystem path to a .rl binary file (mutually exclusive with rls_source and rl_hex)"},"rl_hex":{"type":"string","description":"Even-length hexadecimal .rl binary image (decoded <= 512 KiB; mutually exclusive with rls_source and rl_path)"},"sample_size":{"type":"integer","description":"Optional element count override for sample arenas"}}}},"#,
        r#"{"name":"rul_cas_intrinsics","description":"List content-addressed 64-bit verified intrinsics (I64 Sort, HashJoin, GroupBy, U8 SIMD Scan) in rul-cas.","inputSchema":{"type":"object","properties":{}}},"#,
        r#"{"name":"rul_report_issue","description":"Confirmation-gated dual-target GitHub issue reporter routing Rul toolchain/stdlib bugs to 'rul-lang/rul' and application bugs to 'current_project'. Defaults to action='preview' (redacts secrets and home paths, computes deterministic rul-fp:<16-hex> fingerprint, checks duplicates via gh issue list, and returns a payload-bound confirm_token without writing to GitHub); action='submit' fails closed unless user_confirmed=true and confirm_token matches exactly.","inputSchema":{"type":"object","properties":{"action":{"type":"string","enum":["preview","submit"],"description":"Workflow step: 'preview' (default; never writes to GitHub) or 'submit' (requires user_confirmed=true and matching confirm_token from preview)"},"target":{"type":"string","enum":["auto","rul_upstream","current_project"],"description":"Issue destination: 'auto' (default; routes toolchain categories to rul-lang/rul and project categories to current_project), 'rul_upstream', or 'current_project'"},"repo":{"type":"string","description":"Optional explicit GitHub 'owner/name' repository override when targeting current_project"},"project_dir":{"type":"string","description":"Optional path to the active git checkout used to resolve the origin remote for current_project (defaults to '.')"},"category":{"type":"string","enum":["differential_mismatch","aot_codegen_error","linker_internal_error","roundtrip_mismatch","stdlib_bug","project_runtime_error","project_test_failure","project_logic_bug"],"description":"Issue category controlling auto-routing and upstream unverified-program triage"},"title":{"type":"string","description":"Concise issue title (<= 200 characters)"},"summary":{"type":"string","description":"Problem description and context (<= 8192 bytes)"},"expected":{"type":"string","description":"Optional expected behavior (<= 8192 bytes)"},"actual":{"type":"string","description":"Optional observed behavior (<= 8192 bytes)"},"diagnostic_or_log":{"type":"string","description":"Optional diagnostic, stdout/stderr, or log excerpt (<= 8192 bytes)"},"rls_source":{"type":"string","description":"Optional flat symbolic .rls reproducer (<= 32768 bytes; mutually exclusive with rl_path and rl_hex)"},"rl_path":{"type":"string","description":"Optional filesystem path to a .rl binary reproducer (mutually exclusive with rls_source and rl_hex)"},"rl_hex":{"type":"string","description":"Optional even-length hexadecimal .rl binary reproducer (decoded <= 512 KiB; mutually exclusive with rls_source and rl_path)"},"confirm_token":{"type":"string","description":"Payload-bound confirmation token returned by action='preview' (required when action='submit')"},"user_confirmed":{"type":"boolean","description":"Must be true when action='submit' after the user explicitly reviewed and approved the preview"},"allow_duplicate":{"type":"boolean","description":"Optional override allowing action='submit' when an issue with the same fingerprint already exists (default false)"}},"required":["category","title","summary"]}}"#,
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

const fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn decode_hex_bounded(raw: &str, field: &str, max_bytes: usize) -> Result<Vec<u8>, String> {
    let bytes = raw.as_bytes();
    let (pairs, rem) = bytes.as_chunks::<2>();
    if !rem.is_empty() {
        return Err(format!(
            "Argument '{field}' must be an even-length hexadecimal string (got {} chars)",
            bytes.len()
        ));
    }
    let decoded_len = pairs.len();
    if decoded_len > max_bytes {
        return Err(format!(
            "Argument '{field}' exceeds {max_bytes}-byte decoded limit (got {decoded_len} bytes)"
        ));
    }
    let mut out = Vec::with_capacity(decoded_len);
    for &[hi_b, lo_b] in pairs {
        let hi = hex_nibble(hi_b)
            .ok_or_else(|| format!("Argument '{field}' contains invalid hexadecimal character"))?;
        let lo = hex_nibble(lo_b)
            .ok_or_else(|| format!("Argument '{field}' contains invalid hexadecimal character"))?;
        out.push((hi << 4) | lo);
    }
    Ok(out)
}

fn is_valid_json_integer(token: &str) -> bool {
    let digits = token.strip_prefix('-').unwrap_or(token);
    if digits.is_empty() {
        return false;
    }
    if digits == "0" {
        return true;
    }
    let bytes = digits.as_bytes();
    matches!(bytes.first().copied(), Some(b'1'..=b'9')) && bytes.iter().all(u8::is_ascii_digit)
}

fn extract_json_id(json: &str) -> Option<String> {
    let rest = find_json_field_value_start(json, "id")?;
    if let Some(stripped) = rest.strip_prefix('"') {
        let (parsed, _) = parse_escaped_json_string_with_len(stripped)?;
        Some(format!("\"{}\"", escape_json_string(&parsed)))
    } else {
        let token_end = rest
            .find(|c: char| c == ',' || c == '}' || c.is_whitespace())
            .unwrap_or(rest.len());
        let token = rest.get(..token_end)?.trim();
        if token == "null" || is_valid_json_integer(token) {
            Some(token.to_string())
        } else {
            None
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

fn extract_params_slice(json: &str) -> Option<&str> {
    let params_start = find_json_field_value_start(json, "params")?;
    slice_json_object(params_start)
}

fn extract_tool_call_name(json: &str) -> Option<String> {
    let params_obj = extract_params_slice(json)?;
    extract_json_string_field(params_obj, "name")
}

fn extract_arguments_slice(json: &str) -> Option<&str> {
    let params_obj = extract_params_slice(json)?;
    let args_start = find_json_field_value_start(params_obj, "arguments")?;
    slice_json_object(args_start)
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
    parse_escaped_json_string_with_len(in_quotes).map(|(s, _)| s)
}

fn is_json_value_delimiter(ch: Option<char>) -> bool {
    match ch {
        None | Some(',' | '}' | ']') => true,
        Some(c) => c.is_whitespace(),
    }
}

fn extract_json_bool_field(json: &str, key: &str) -> Result<Option<bool>, String> {
    let Some(val_start) = find_json_field_value_start(json, key) else {
        return Ok(None);
    };
    if let Some(rest) = val_start.strip_prefix("null") {
        if is_json_value_delimiter(rest.chars().next()) {
            return Ok(None);
        }
    }
    if let Some(rest) = val_start.strip_prefix("true") {
        if is_json_value_delimiter(rest.chars().next()) {
            return Ok(Some(true));
        }
    }
    if let Some(rest) = val_start.strip_prefix("false") {
        if is_json_value_delimiter(rest.chars().next()) {
            return Ok(Some(false));
        }
    }
    Err(format!(
        "Invalid boolean argument '{key}' (expected true or false)"
    ))
}

fn extract_json_string_array_field(
    json: &str,
    key: &str,
    max_items: usize,
) -> Result<Option<Vec<String>>, String> {
    let Some(val_start) = find_json_field_value_start(json, key) else {
        return Ok(None);
    };
    if let Some(rest) = val_start.strip_prefix("null") {
        if is_json_value_delimiter(rest.chars().next()) {
            return Ok(None);
        }
    }
    let Some(mut rest) = val_start.strip_prefix('[') else {
        return Err(format!("Argument '{key}' must be a JSON array of strings"));
    };
    rest = rest.trim_start();
    let mut items: Vec<String> = Vec::new();
    if rest.starts_with(']') {
        return Ok(Some(items));
    }
    loop {
        let Some(in_quotes) = rest.strip_prefix('"') else {
            return Err(format!(
                "Argument '{key}' must contain only JSON string elements"
            ));
        };
        let Some((decoded, consumed)) = parse_escaped_json_string_with_len(in_quotes) else {
            return Err(format!(
                "Argument '{key}' contains an unterminated or malformed JSON string"
            ));
        };
        if items.len() >= max_items {
            return Err(format!(
                "Argument '{key}' exceeds maximum length of {max_items} items"
            ));
        }
        items.push(decoded);
        rest = in_quotes
            .get(consumed..)
            .ok_or_else(|| format!("Argument '{key}' array parsing overflow"))?
            .trim_start();
        if let Some(after_comma) = rest.strip_prefix(',') {
            rest = after_comma.trim_start();
            continue;
        }
        if rest.starts_with(']') {
            return Ok(Some(items));
        }
        return Err(format!(
            "Argument '{key}' expected ',' or ']' in JSON string array"
        ));
    }
}

/// Parses an escaped JSON string starting immediately after the opening `"`, returning
/// `(decoded_string, bytes_consumed_including_closing_quote)`.
fn parse_escaped_json_string_with_len(in_quotes: &str) -> Option<(String, usize)> {
    let mut out = String::new();
    let mut chars = in_quotes.char_indices();
    while let Some((idx, ch)) = chars.next() {
        if ch == '\\' {
            let (_, next_ch) = chars.next()?;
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
                        let (_, h) = chars.next()?;
                        hex.push(h);
                    }
                    let code = u32::from_str_radix(&hex, 16).ok()?;
                    if (0xD800..=0xDBFF).contains(&code) {
                        let mut lookahead = chars.clone();
                        let combined = if matches!(lookahead.next(), Some((_, '\\')))
                            && matches!(lookahead.next(), Some((_, 'u')))
                        {
                            let mut lo_hex = String::with_capacity(4);
                            let mut lo_ok = true;
                            for _ in 0..4 {
                                if let Some((_, h)) = lookahead.next() {
                                    lo_hex.push(h);
                                } else {
                                    lo_ok = false;
                                    break;
                                }
                            }
                            if lo_ok {
                                if let Ok(lo) = u32::from_str_radix(&lo_hex, 16) {
                                    if (0xDC00..=0xDFFF).contains(&lo) {
                                        chars = lookahead;
                                        let scalar =
                                            0x10000 + ((code - 0xD800) << 10) + (lo - 0xDC00);
                                        char::from_u32(scalar)
                                    } else {
                                        None
                                    }
                                } else {
                                    None
                                }
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        out.push(combined.unwrap_or('\u{FFFD}'));
                    } else {
                        let decoded = char::from_u32(code).unwrap_or('\u{FFFD}');
                        out.push(decoded);
                    }
                }
                other => out.push(other),
            }
        } else if ch == '"' {
            return Some((out, idx + 1));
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
