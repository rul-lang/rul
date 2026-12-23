//! In-Memory Model Context Protocol (MCP) Server for Rul (`.rl`).
//!
//! Exposes a zero-dependency, sub-millisecond JSON-RPC 2.0 interface over `stdio`
//! with embedded cold-start agent onboarding (`initialize` instructions, `resources/*`,
//! `prompts/*`, `rul_isa_reference`), full CLI-to-MCP toolchain parity (`rul_link_modules`,
//! `rul_decompile_and_inspect`), custom `stdin`/`args` differential execution, and uniform
//! `RUL-E001..RUL-E093` structured repair diagnostics.

use std::ffi::{OsStr, OsString};
use std::fmt::Write as _;
use std::fs::File;
use std::io::{ErrorKind, Read as _};
use std::path::{Component, Path, PathBuf};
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
    diagnose_format_error, diagnose_link_error_with_modules, diagnose_rul_error,
    diagnose_verify_error, format_cap_mask_symbolic, StructuredDiagnostic,
};
use crate::engine::{
    autotune_schedule, execute_tier0_interpreter, execute_tier0_with_io, execute_tier1_stencil,
    execute_tier2_with_zonemap, format_trace_table, trace_program, ArenaZoneMap, RuntimeValue,
    Tier0IoEnv,
};
use crate::issue_report::{
    execute_issue_report, redact_rul_reproducer, redact_sensitive_text, IssueAction, IssueCategory,
    IssueReportEnv, IssueReportError, IssueReportRequest, IssueTarget, MAX_ISSUE_RUL_SOURCE_BYTES,
};
use crate::linker::{link_modules, link_shared_modules, LinkError, LinkOptions, LinkReport};
use crate::mcp_catalog::{
    get_prompt_json, prompts_list_json, query_isa_reference, read_resource,
    resource_templates_list_json, resources_list_json, stdlib_module_source,
    MCP_INITIALIZE_INSTRUCTIONS,
};
use crate::optimizer::{
    lint_program, optimize_program_with_mode, LintReport, OptimizeError, OptimizeReport,
};
use crate::suite10::{load_rl_file, SuiteError};
use crate::transpiler::{
    assemble_rul, assemble_rul_with_node_lines, disassemble_rl, program_to_compact_rul,
    program_to_rul, RulError,
};
use crate::verifier::{
    verify_module, verify_program, verify_shared_library, StaticCostSummary, VerifiedSummary,
    VerifyDiagnostic, VerifyMode,
};

/// Maximum accepted JSON-RPC line length (1 MiB) to enforce bounded memory.
pub const MAX_MCP_LINE_BYTES: usize = 1_048_576;

/// Maximum decoded byte length accepted for `stdin_utf8` or `stdin_hex` (`256 KiB`).
pub const MAX_MCP_STDIN_BYTES: usize = 262_144;

/// Maximum decoded byte length accepted for `rl_hex` (`512 KiB`).
pub const MAX_MCP_RL_HEX_BYTES: usize = 524_288;

/// Maximum byte size accepted for a single `.rul` file loaded via `rul_path` or `module_paths` (`16 MiB`).
pub const MAX_MCP_RUL_FILE_BYTES: usize = 16 * 1024 * 1024;

/// Maximum aggregate `.rul` byte size accepted across all inputs in one `rul_link_modules` call (`64 MiB`).
pub const MAX_MCP_LINK_TOTAL_RUL_BYTES: usize = 64 * 1024 * 1024;

/// Maximum number of user `.rul` modules (`module_paths.len() + modules.len()`) accepted by `rul_link_modules`.
pub const MAX_MCP_LINK_MODULES: usize = 256;

/// Maximum number of built-in `stdlib` names accepted by `rul_link_modules`.
pub const MAX_MCP_STDLIB_MODULES: usize = 32;

/// Maximum number of user CLI arguments accepted by `rul_test_differential`.
pub const MAX_MCP_ARGS: usize = 64;

/// Maximum combined UTF-8 byte length across all `args` in `rul_test_differential` (`64 KiB`).
pub const MAX_MCP_ARGS_TOTAL_BYTES: usize = 65_536;

/// Default node-count threshold below which `rul_link_modules` includes `linked_rul` inline.
const DEFAULT_INLINE_LINKED_RUL_MAX_NODES: usize = 4096;

/// Environment variable overriding the default workspace confinement root for `RulMcpServer::new()`.
pub const RUL_MCP_WORKSPACE_ROOT_ENV: &str = "RUL_MCP_WORKSPACE_ROOT";

/// In-memory MCP server configuration and request handler.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RulMcpServer {
    workspace_root: Option<PathBuf>,
}

impl RulMcpServer {
    /// Creates a new in-memory `RulMcpServer` confining `.rul` file operations to
    /// `RUL_MCP_WORKSPACE_ROOT` (when set and non-empty) or `std::env::current_dir()`.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            workspace_root: None,
        }
    }

    /// Creates a new in-memory `RulMcpServer` confining `.rul` file operations to `root`.
    #[must_use]
    pub fn with_workspace_root(root: impl AsRef<Path>) -> Self {
        Self {
            workspace_root: Some(root.as_ref().to_path_buf()),
        }
    }

    /// Returns the explicitly configured workspace root, if any.
    #[must_use]
    pub fn workspace_root(&self) -> Option<&Path> {
        self.workspace_root.as_deref()
    }

    /// Processes a single JSON-RPC 2.0 line and returns a JSON-RPC 2.0 response line
    /// (or an empty string for JSON-RPC notifications).
    #[must_use]
    pub fn handle_line(&self, line: &str) -> String {
        handle_mcp_request_with_root(line, self.workspace_root.as_deref())
    }
}

/// Processes a single JSON-RPC 2.0 request string and returns the JSON-RPC 2.0 response.
#[must_use]
pub fn handle_mcp_request(json_line: &str) -> String {
    handle_mcp_request_with_root(json_line, None)
}

fn handle_mcp_request_with_root(json_line: &str, workspace_root: Option<&Path>) -> String {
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

    let meta_version = request_meta_protocol_version(trimmed);
    if !matches!(
        method.as_str(),
        "notifications/initialized" | "initialized" | "ping" | "initialize"
    ) {
        if let Some(rejected) = reject_unsupported_meta_version(&req_id, meta_version.as_ref()) {
            return rejected;
        }
    }
    let modern = matches!(
        meta_version.as_ref(),
        Some(Some(v)) if v == MODERN_PROTOCOL_VERSION
    );

    match method.as_str() {
        "notifications/initialized" | "initialized" => String::new(),
        "ping" => json_rpc_result(&req_id, "{}"),
        "initialize" => {
            let negotiated = negotiate_legacy_protocol_version(
                extract_params_slice(trimmed)
                    .and_then(|p| extract_json_string_field(p, "protocolVersion"))
                    .as_deref(),
            );
            let result = format!(
                r#"{{"protocolVersion":"{negotiated}","capabilities":{MCP_CAPABILITIES_JSON},"serverInfo":{},"instructions":"{}"}}"#,
                server_info_json(),
                escape_json_string(MCP_INITIALIZE_INSTRUCTIONS)
            );
            json_rpc_result(&req_id, &result)
        }
        "server/discover" => {
            let result = format!(
                r#"{{"supportedVersions":{},"capabilities":{MCP_CAPABILITIES_JSON},"instructions":"{}","_meta":{{"{SERVER_INFO_META_KEY}":{}}}}}"#,
                supported_versions_json(),
                escape_json_string(MCP_INITIALIZE_INSTRUCTIONS),
                server_info_json()
            );
            json_rpc_result(&req_id, &with_cache_fields(&result, true))
        }
        "resources/list" => {
            json_rpc_result(&req_id, &with_cache_fields(&resources_list_json(), modern))
        }
        "resources/templates/list" => json_rpc_result(
            &req_id,
            &with_cache_fields(resource_templates_list_json(), modern),
        ),
        "resources/read" => handle_resources_read(&req_id, trimmed, modern),
        "prompts/list" => json_rpc_result(&req_id, &with_cache_fields(prompts_list_json(), modern)),
        "prompts/get" => handle_prompts_get(&req_id, trimmed),
        "tools/list" => json_rpc_result(&req_id, &with_cache_fields(&tools_list_json(), modern)),
        "tools/call" => {
            let Some(tool_name) = extract_tool_call_name(trimmed) else {
                return json_rpc_error(&req_id, -32602, "Missing tool 'name' in tools/call");
            };
            match dispatch_tool_call(&tool_name, trimmed, workspace_root) {
                Ok(text_payload) => build_tool_call_response(&req_id, &text_payload, false),
                Err(err_payload) => build_tool_call_response(&req_id, &err_payload, true),
            }
        }
        _ => json_rpc_error(&req_id, -32601, "Unsupported JSON-RPC method"),
    }
}

/// Protocol versions negotiable through the legacy `initialize` handshake, oldest first.
const LEGACY_PROTOCOL_VERSIONS: [&str; 4] =
    ["2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25"];

/// Version answered when the client names none (the historical `initialize` behavior).
const DEFAULT_LEGACY_PROTOCOL_VERSION: &str = "2024-11-05";

/// Newest legacy version, answered when the client names an unsupported one.
const LATEST_LEGACY_PROTOCOL_VERSION: &str = "2025-11-25";

/// Stateless protocol version announced by `server/discover`; never returned from `initialize`.
const MODERN_PROTOCOL_VERSION: &str = "2026-07-28";

/// `_meta` key carrying the per-request protocol version in Modern (stateless) mode.
const PROTOCOL_VERSION_META_KEY: &str = "io.modelcontextprotocol/protocolVersion";

/// `_meta` key carrying `serverInfo` in `server/discover` results.
const SERVER_INFO_META_KEY: &str = "io.modelcontextprotocol/serverInfo";

/// Longest client-supplied version string echoed back in a `-32022` error.
const MAX_ECHOED_VERSION_CHARS: usize = 64;

/// Cache lifetime advertised for the compile-time static catalogs (1 hour).
const CATALOG_TTL_MS: u64 = 3_600_000;

/// Capabilities advertised by `initialize` and `server/discover`.
const MCP_CAPABILITIES_JSON: &str = r#"{"tools":{"listChanged":false},"resources":{"subscribe":false,"listChanged":false},"prompts":{"listChanged":false}}"#;

/// Picks the legacy `initialize` version: the client's own when supported, the newest legacy
/// version when it names an unsupported one, and `2024-11-05` (the historical behavior) when
/// it names none. Never yields [`MODERN_PROTOCOL_VERSION`].
fn negotiate_legacy_protocol_version(requested: Option<&str>) -> &'static str {
    let Some(requested) = requested else {
        return DEFAULT_LEGACY_PROTOCOL_VERSION;
    };
    LEGACY_PROTOCOL_VERSIONS
        .iter()
        .copied()
        .find(|v| *v == requested)
        .unwrap_or(LATEST_LEGACY_PROTOCOL_VERSION)
}

fn is_supported_protocol_version(version: &str) -> bool {
    version == MODERN_PROTOCOL_VERSION || LEGACY_PROTOCOL_VERSIONS.contains(&version)
}

fn supported_versions_json() -> String {
    let mut out = String::from("[");
    for version in LEGACY_PROTOCOL_VERSIONS {
        let _ = write!(out, "\"{version}\",");
    }
    let _ = write!(out, "\"{MODERN_PROTOCOL_VERSION}\"]");
    out
}

fn server_info_json() -> String {
    format!(
        r#"{{"name":"rul-mcp","version":"{}"}}"#,
        env!("CARGO_PKG_VERSION")
    )
}

/// Reads `params._meta["io.modelcontextprotocol/protocolVersion"]`.
///
/// Returns `None` when absent, `Some(None)` when present but not a string, and
/// `Some(Some(version))` otherwise.
fn request_meta_protocol_version(raw_json: &str) -> Option<Option<String>> {
    let params = extract_params_slice(raw_json)?;
    let meta_start = find_json_field_value_start(params, "_meta")?;
    let meta = slice_json_object(meta_start)?;
    find_json_field_value_start(meta, PROTOCOL_VERSION_META_KEY)?;
    Some(extract_json_string_field(meta, PROTOCOL_VERSION_META_KEY))
}

/// Builds the JSON-RPC `-32022` error when the request names an unsupported protocol version.
fn reject_unsupported_meta_version(
    req_id: &str,
    meta_version: Option<&Option<String>>,
) -> Option<String> {
    let requested = match meta_version? {
        Some(version) if is_supported_protocol_version(version) => return None,
        Some(version) => version.as_str(),
        None => "",
    };
    let requested: String = requested.chars().take(MAX_ECHOED_VERSION_CHARS).collect();
    let requested_esc = escape_json_string(&requested);
    let message = escape_json_string(&format!("Unsupported protocol version '{requested}'"));
    Some(format!(
        r#"{{"jsonrpc":"2.0","id":{req_id},"error":{{"code":-32022,"message":"{message}","data":{{"supported":{},"requested":"{requested_esc}"}}}}}}"#,
        supported_versions_json()
    ))
}

/// Appends `ttlMs` and `cacheScope` (and `resultType` in Modern mode) to a JSON object result.
fn with_cache_fields(result_json: &str, modern: bool) -> String {
    let body = result_json.strip_suffix('}').unwrap_or(result_json);
    let sep = if body.trim_end().ends_with('{') {
        ""
    } else {
        ","
    };
    let result_type = if modern {
        r#","resultType":"complete""#
    } else {
        ""
    };
    format!(r#"{body}{sep}"ttlMs":{CATALOG_TTL_MS},"cacheScope":"public"{result_type}}}"#)
}

fn handle_resources_read(req_id: &str, raw_json: &str, modern: bool) -> String {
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
    json_rpc_result(req_id, &with_cache_fields(&result, modern))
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
    Shared,
}

impl McpVerifyMode {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Executable => "executable",
            Self::Module => "module",
            Self::Shared => "shared",
        }
    }

    const fn to_verify_mode(self) -> VerifyMode {
        match self {
            Self::Executable => VerifyMode::Executable,
            Self::Module => VerifyMode::Module,
            Self::Shared => VerifyMode::SharedLibrary,
        }
    }

    fn verify(self, program: &RulProgram) -> Result<VerifiedSummary, VerifyDiagnostic> {
        match self {
            Self::Executable => verify_program(program),
            Self::Module => verify_module(program),
            Self::Shared => verify_shared_library(program),
        }
    }

    fn parse_named(raw: Option<&str>, field_name: &str) -> Result<Self, String> {
        match raw {
            None | Some("executable") => Ok(Self::Executable),
            Some("module") => Ok(Self::Module),
            Some("shared") => Ok(Self::Shared),
            Some(other) => Err(format!(
                "Invalid '{field_name}' argument '{other}' (expected 'executable', 'module', or 'shared')"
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

fn dispatch_tool_call(
    tool_name: &str,
    raw_json: &str,
    workspace_root: Option<&Path>,
) -> Result<String, String> {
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
            let mode_raw = extract_json_string_field(args_slice, "mode");
            let format_raw = extract_json_string_field(args_slice, "format");
            let mode = McpVerifyMode::parse(mode_raw.as_deref())?;
            let format = McpOutputFormat::parse(format_raw.as_deref(), McpOutputFormat::Text)?;
            let output_rl_path = extract_json_string_field(args_slice, "output_rl_path");
            let include_rl_hex =
                extract_json_bool_field(args_slice, "include_rl_hex")?.unwrap_or(false);
            let perf_hints = extract_json_bool_field(args_slice, "perf_hints")?.unwrap_or(false);
            let rul = match resolve_rul_text_input(args_slice, workspace_root) {
                Ok(src) => src,
                Err(msg) => {
                    return match format {
                        McpOutputFormat::Json => {
                            Err(format_mcp_verify_err_json(mode, &msg, None, None))
                        }
                        McpOutputFormat::Text => Err(msg),
                    };
                }
            };
            tool_assemble_and_verify(
                &rul,
                mode,
                format,
                output_rl_path.as_deref(),
                include_rl_hex,
                perf_hints,
            )
        }
        "rul_diagnose_and_repair_hint" => {
            let mode_raw = extract_json_string_field(args_slice, "mode");
            let mode = McpVerifyMode::parse(mode_raw.as_deref())?;
            let rul = match resolve_rul_text_input(args_slice, workspace_root) {
                Ok(src) => src,
                Err(msg) => {
                    return Err(format_mcp_verify_err_json(mode, &msg, None, None));
                }
            };
            Ok(tool_diagnose_and_repair_hint(&rul, mode))
        }
        "rul_link_modules" => {
            let format_raw = extract_json_string_field(args_slice, "format");
            let format = McpOutputFormat::parse(format_raw.as_deref(), McpOutputFormat::Json)?;
            let module_paths = match extract_json_string_array_field(
                args_slice,
                "module_paths",
                MAX_MCP_LINK_MODULES,
            ) {
                Ok(v) => v.unwrap_or_default(),
                Err(e) => {
                    return match format {
                        McpOutputFormat::Json => {
                            Err(format_mcp_link_err_json(None, &e, None, None))
                        }
                        McpOutputFormat::Text => Err(e),
                    };
                }
            };
            let modules = match extract_json_string_array_field(
                args_slice,
                "modules",
                MAX_MCP_LINK_MODULES,
            ) {
                Ok(v) => v.unwrap_or_default(),
                Err(e) => {
                    return match format {
                        McpOutputFormat::Json => {
                            Err(format_mcp_link_err_json(None, &e, None, None))
                        }
                        McpOutputFormat::Text => Err(e),
                    };
                }
            };
            let stdlib =
                extract_json_string_array_field(args_slice, "stdlib", MAX_MCP_STDLIB_MODULES)?
                    .unwrap_or_default();
            let entry = extract_json_string_field(args_slice, "entry");
            let cap = extract_json_string_field(args_slice, "cap");
            let include_linked_rul = extract_json_bool_field(args_slice, "include_linked_rul")?;
            let output_rl_path = extract_json_string_field(args_slice, "output_rl_path");
            let shared = extract_json_bool_field(args_slice, "shared")?.unwrap_or(false);
            tool_link_modules(
                &module_paths,
                &modules,
                &stdlib,
                entry,
                cap.as_deref(),
                format,
                include_linked_rul,
                output_rl_path.as_deref(),
                shared,
                workspace_root,
            )
        }
        "rul_decompile_and_inspect" => {
            let mode_raw = extract_json_string_field(args_slice, "mode");
            let verify_mode_raw = extract_json_string_field(args_slice, "verify_mode");
            let format_raw = extract_json_string_field(args_slice, "format");
            let compact_flag = extract_json_bool_field(args_slice, "compact")?.unwrap_or(false);
            let mode = McpInspectMode::parse(mode_raw.as_deref())?;
            let verify_mode =
                McpVerifyMode::parse_named(verify_mode_raw.as_deref(), "verify_mode")?;
            let (format, compact) = match format_raw.as_deref() {
                Some("compact_rul") => (McpOutputFormat::Text, true),
                other => (
                    McpOutputFormat::parse(other, McpOutputFormat::Text)?,
                    compact_flag,
                ),
            };
            tool_decompile_and_inspect(
                args_slice,
                mode,
                verify_mode,
                format,
                compact,
                workspace_root,
            )
        }
        "rul_lint_and_optimize" => {
            let mode_raw = extract_json_string_field(args_slice, "mode");
            let mode = McpVerifyMode::parse(mode_raw.as_deref())?;
            let output_rl_path = extract_json_string_field(args_slice, "output_rl_path");
            let output_rul_path = extract_json_string_field(args_slice, "output_rul_path");
            let emit_compact_rul =
                extract_json_bool_field(args_slice, "emit_compact_rul")?.unwrap_or(true);
            let optimize_flag = extract_json_bool_field(args_slice, "optimize")?.unwrap_or(false);
            tool_lint_and_optimize(
                args_slice,
                mode,
                output_rl_path.as_deref(),
                output_rul_path.as_deref(),
                emit_compact_rul,
                optimize_flag,
                workspace_root,
            )
        }
        "rul_test_differential" => {
            let loaded = load_mcp_program_input(args_slice, workspace_root)?;
            let sample_size = extract_json_u64_field(args_slice, "sample_size")
                .and_then(|v| u32::try_from(v).ok());
            let stdin_utf8 = extract_json_string_field(args_slice, "stdin_utf8");
            let stdin_hex = extract_json_string_field(args_slice, "stdin_hex");
            let args = extract_json_string_array_field(args_slice, "args", MAX_MCP_ARGS)?
                .unwrap_or_default();
            tool_test_differential(
                loaded.program,
                loaded.original_rul.as_deref(),
                sample_size,
                stdin_utf8.as_deref(),
                stdin_hex.as_deref(),
                &args,
            )
        }
        "rul_autotune_schedule" => {
            let loaded = load_mcp_program_input(args_slice, workspace_root)?;
            let sample_size = extract_json_u64_field(args_slice, "sample_size")
                .and_then(|v| u32::try_from(v).ok());
            tool_autotune_schedule(loaded.program, loaded.original_rul.as_deref(), sample_size)
        }
        "rul_compile_standalone" => {
            let loaded = load_mcp_program_input(args_slice, workspace_root)?;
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
                &loaded.program,
                loaded.original_rul.as_deref(),
                Path::new(&out_path),
                target,
                shared,
                header_path.as_deref().map(Path::new),
            )
        }
        "rul_trace" => {
            let loaded = load_mcp_program_input(args_slice, workspace_root)?;
            let sample_size = extract_json_u64_field(args_slice, "sample_size")
                .and_then(|v| u32::try_from(v).ok());
            tool_trace(loaded.program, loaded.original_rul.as_deref(), sample_size)
        }
        "rul_cas_intrinsics" => Ok(tool_cas_intrinsics()),
        "rul_report_issue" => tool_report_issue(args_slice, workspace_root),
        _ => Err(format!("Unknown Rul MCP tool: {tool_name}")),
    }
}

fn has_rul_extension(path: &Path) -> bool {
    path.file_name().is_some()
        && path
            .extension()
            .and_then(OsStr::to_str)
            .is_some_and(|ext| ext.eq_ignore_ascii_case("rul"))
}

fn validate_raw_rul_path_syntax(raw_path: &str, err_prefix: &str) -> Result<(), String> {
    if raw_path.trim().is_empty() {
        return Err(format!("{err_prefix}: file path must not be empty"));
    }
    if raw_path.contains('\0') {
        return Err(format!(
            "{err_prefix}: file path must not contain NUL bytes"
        ));
    }
    let display_path = redact_sensitive_text(raw_path);
    if raw_path.ends_with('/') || raw_path.ends_with('\\') {
        return Err(format!(
            "{err_prefix} ({display_path}): directory paths are not allowed; expected a .rul file"
        ));
    }
    let path = Path::new(raw_path);
    if !has_rul_extension(path) {
        return Err(format!(
            "{err_prefix} ({display_path}): only files with a .rul extension are allowed"
        ));
    }
    Ok(())
}

fn resolve_raw_workspace_root(
    configured: Option<&Path>,
    env_override: Option<&OsStr>,
    err_prefix: &str,
) -> Result<PathBuf, String> {
    if let Some(root) = configured {
        if root.as_os_str().is_empty() {
            return Err(format!(
                "{err_prefix}: configured workspace root must not be empty"
            ));
        }
        return Ok(root.to_path_buf());
    }
    if let Some(env_val) = env_override {
        let non_empty = match env_val.to_str() {
            Some(s) => !s.trim().is_empty(),
            None => !env_val.is_empty(),
        };
        if non_empty {
            return Ok(PathBuf::from(env_val));
        }
    }
    std::env::current_dir()
        .map_err(|e| format!("{err_prefix}: failed to determine current working directory: {e}"))
}

#[cfg(test)]
pub(crate) fn resolve_canonical_workspace_root_with_env(
    configured: Option<&Path>,
    env_override: Option<&OsStr>,
) -> Result<PathBuf, String> {
    let raw_root = resolve_raw_workspace_root(configured, env_override, "RUL_LOAD_ERROR")?;
    let canon_root = std::fs::canonicalize(&raw_root).map_err(|e| {
        format!(
            "RUL_LOAD_ERROR: failed to canonicalize workspace root '{}': {e}",
            redact_sensitive_text(&raw_root.display().to_string())
        )
    })?;
    if !canon_root.is_dir() {
        return Err(format!(
            "RUL_LOAD_ERROR: workspace root '{}' is not a directory",
            redact_sensitive_text(&canon_root.display().to_string())
        ));
    }
    Ok(canon_root)
}

fn resolve_canonical_workspace_root(
    configured: Option<&Path>,
    err_prefix: &str,
) -> Result<PathBuf, String> {
    let env_val = std::env::var_os(RUL_MCP_WORKSPACE_ROOT_ENV);
    let raw_root = resolve_raw_workspace_root(configured, env_val.as_deref(), err_prefix)?;
    let canon_root = std::fs::canonicalize(&raw_root).map_err(|e| {
        format!(
            "{err_prefix}: failed to canonicalize workspace root '{}': {e}",
            redact_sensitive_text(&raw_root.display().to_string())
        )
    })?;
    if !canon_root.is_dir() {
        return Err(format!(
            "{err_prefix}: workspace root '{}' is not a directory",
            redact_sensitive_text(&canon_root.display().to_string())
        ));
    }
    Ok(canon_root)
}

fn resolve_confined_rul_read_path(
    raw_path: &str,
    workspace_root: Option<&Path>,
) -> Result<PathBuf, String> {
    const PREFIX: &str = "RUL_LOAD_ERROR";
    validate_raw_rul_path_syntax(raw_path, PREFIX)?;
    let display_path = redact_sensitive_text(raw_path);
    let canon_root = resolve_canonical_workspace_root(workspace_root, PREFIX)?;

    let requested = Path::new(raw_path);
    let candidate = if requested.is_absolute() {
        requested.to_path_buf()
    } else {
        canon_root.join(requested)
    };

    let canon_target = std::fs::canonicalize(&candidate)
        .map_err(|e| format!("{PREFIX} ({display_path}): failed to resolve path: {e}"))?;

    if !canon_target.starts_with(&canon_root) {
        return Err(format!(
            "{PREFIX} ({display_path}): path escapes workspace root"
        ));
    }
    if canon_target.is_dir() {
        return Err(format!(
            "{PREFIX} ({display_path}): path is a directory, expected a .rul file"
        ));
    }
    if !has_rul_extension(&canon_target) {
        return Err(format!(
            "{PREFIX} ({display_path}): resolved path must have a .rul extension"
        ));
    }
    Ok(canon_target)
}

#[expect(
    clippy::too_many_lines,
    reason = "fail-closed canonical parent-dir and symlink confinement for output_rul_path"
)]
fn resolve_confined_rul_write_path(
    raw_path: &str,
    workspace_root: Option<&Path>,
) -> Result<PathBuf, String> {
    const PREFIX: &str = "RUL_WRITE_ERROR";
    validate_raw_rul_path_syntax(raw_path, PREFIX)?;
    let display_path = redact_sensitive_text(raw_path);
    let canon_root = resolve_canonical_workspace_root(workspace_root, PREFIX)?;

    let requested = Path::new(raw_path);
    let candidate = if requested.is_absolute() {
        requested.to_path_buf()
    } else {
        canon_root.join(requested)
    };

    let Some(file_name) = candidate.file_name().map(OsStr::to_os_string) else {
        return Err(format!("{PREFIX} ({display_path}): invalid .rul file name"));
    };
    let parent = candidate.parent().unwrap_or(canon_root.as_path());
    let effective_parent = if parent.as_os_str().is_empty() {
        canon_root.as_path()
    } else {
        parent
    };

    let resolved_parent = match std::fs::canonicalize(effective_parent) {
        Ok(canon_parent) => {
            if !canon_parent.is_dir() {
                return Err(format!(
                    "{PREFIX} ({display_path}): parent path is not a directory"
                ));
            }
            if !canon_parent.starts_with(&canon_root) {
                return Err(format!(
                    "{PREFIX} ({display_path}): path escapes workspace root"
                ));
            }
            canon_parent
        }
        Err(_) => {
            let mut tail_segments: Vec<OsString> = Vec::new();
            let mut cur = effective_parent;
            let canon_ancestor = loop {
                match std::fs::symlink_metadata(cur) {
                    Ok(meta) => {
                        let canon = std::fs::canonicalize(cur).map_err(|e| {
                            format!(
                                "{PREFIX} ({display_path}): failed to resolve ancestor directory (possible dangling symlink): {e}"
                            )
                        })?;
                        if (!meta.file_type().is_symlink() && !meta.is_dir()) || !canon.is_dir() {
                            return Err(format!(
                                "{PREFIX} ({display_path}): parent component is not a directory"
                            ));
                        }
                        if !canon.starts_with(&canon_root) {
                            return Err(format!(
                                "{PREFIX} ({display_path}): path escapes workspace root"
                            ));
                        }
                        break canon;
                    }
                    Err(err) if err.kind() == ErrorKind::NotFound => {
                        let Some(last_comp) = cur.components().next_back() else {
                            return Err(format!(
                                "{PREFIX} ({display_path}): parent directory cannot be resolved within workspace root"
                            ));
                        };
                        match last_comp {
                            Component::Normal(seg) => {
                                tail_segments.push(seg.to_os_string());
                            }
                            Component::CurDir => {}
                            _ => {
                                return Err(format!(
                                    "{PREFIX} ({display_path}): path escapes workspace root or contains invalid traversal"
                                ));
                            }
                        }
                        let Some(next_parent) = cur.parent() else {
                            return Err(format!(
                                "{PREFIX} ({display_path}): parent directory cannot be resolved within workspace root"
                            ));
                        };
                        cur = next_parent;
                    }
                    Err(err) => {
                        return Err(format!(
                            "{PREFIX} ({display_path}): failed to inspect parent directory: {err}"
                        ));
                    }
                }
            };
            let mut rebuilt = canon_ancestor;
            for seg in tail_segments.into_iter().rev() {
                rebuilt.push(seg);
            }
            if !rebuilt.starts_with(&canon_root) {
                return Err(format!(
                    "{PREFIX} ({display_path}): path escapes workspace root"
                ));
            }
            rebuilt
        }
    };

    let target_path = resolved_parent.join(&file_name);

    match std::fs::symlink_metadata(&target_path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                let canon_dest = std::fs::canonicalize(&target_path).map_err(|_e| {
                    format!("{PREFIX} ({display_path}): refuses to write through dangling symlink")
                })?;
                if !canon_dest.starts_with(&canon_root) {
                    return Err(format!(
                        "{PREFIX} ({display_path}): symlink target escapes workspace root"
                    ));
                }
                if canon_dest.is_dir() {
                    return Err(format!(
                        "{PREFIX} ({display_path}): path is a directory, expected a .rul file"
                    ));
                }
                if !has_rul_extension(&canon_dest) {
                    return Err(format!(
                        "{PREFIX} ({display_path}): symlink target must have a .rul extension"
                    ));
                }
                Ok(canon_dest)
            } else if meta.is_dir() {
                Err(format!(
                    "{PREFIX} ({display_path}): path is a directory, expected a .rul file"
                ))
            } else if !meta.is_file() {
                Err(format!(
                    "{PREFIX} ({display_path}): target must be a regular .rul file"
                ))
            } else {
                Ok(target_path)
            }
        }
        Err(err) if err.kind() == ErrorKind::NotFound => Ok(target_path),
        Err(err) => Err(format!(
            "{PREFIX} ({display_path}): failed to inspect target path: {err}"
        )),
    }
}

/// Reads a UTF-8 `.rul` file confined to the active workspace root with a strict byte ceiling
/// (`max_bytes`) using `Read::take(max + 1)` so oversized, escaping, non-`.rul`, or non-UTF-8
/// files fail closed cleanly without unbounded memory allocation.
fn read_rul_file_bounded(
    path: &str,
    max_bytes: usize,
    workspace_root: Option<&Path>,
) -> Result<String, String> {
    let canon_path = resolve_confined_rul_read_path(path, workspace_root)?;
    let display_path = redact_sensitive_text(path);
    let file = File::open(&canon_path)
        .map_err(|e| format!("RUL_LOAD_ERROR ({display_path}): failed to open: {e}"))?;
    let meta = file
        .metadata()
        .map_err(|e| format!("RUL_LOAD_ERROR ({display_path}): failed to inspect metadata: {e}"))?;
    if meta.is_dir() {
        return Err(format!(
            "RUL_LOAD_ERROR ({display_path}): path is a directory, expected a .rul file"
        ));
    }
    if !meta.is_file() {
        return Err(format!(
            "RUL_LOAD_ERROR ({display_path}): path must be a regular .rul file"
        ));
    }
    let mut buf = Vec::new();
    let cap_u64 = u64::try_from(max_bytes).unwrap_or(u64::MAX);
    file.take(cap_u64.saturating_add(1))
        .read_to_end(&mut buf)
        .map_err(|e| format!("RUL_LOAD_ERROR ({display_path}): failed to read: {e}"))?;
    if buf.len() > max_bytes {
        return Err(format!(
            "RUL_LOAD_ERROR ({display_path}): file exceeds {max_bytes}-byte limit"
        ));
    }
    String::from_utf8(buf)
        .map_err(|e| format!("RUL_LOAD_ERROR ({display_path}): invalid UTF-8 content: {e}"))
}

fn sanitize_rul_diagnostic(mut sdiag: StructuredDiagnostic) -> StructuredDiagnostic {
    sdiag.message = redact_rul_reproducer(&sdiag.message);
    sdiag.repair_hint = redact_rul_reproducer(&sdiag.repair_hint);
    sdiag.expected = sdiag.expected.map(|v| redact_rul_reproducer(&v));
    sdiag.actual = sdiag.actual.map(|v| redact_rul_reproducer(&v));
    sdiag
}

fn is_pem_private_key_begin_line(line: &str) -> bool {
    if let Some(begin_idx) = line.find("-----BEGIN ") {
        let rest = line.get(begin_idx + "-----BEGIN ".len()..).unwrap_or("");
        if let Some(end_idx) = rest.find("-----") {
            let label = rest.get(..end_idx).unwrap_or("");
            return label.to_ascii_uppercase().contains("PRIVATE KEY");
        }
    }
    false
}

fn is_pem_private_key_end_line(line: &str) -> bool {
    if let Some(end_marker_idx) = line.find("-----END ") {
        let rest = line.get(end_marker_idx + "-----END ".len()..).unwrap_or("");
        if let Some(end_idx) = rest.find("-----") {
            let label = rest.get(..end_idx).unwrap_or("");
            return label.to_ascii_uppercase().contains("PRIVATE KEY");
        }
    }
    false
}

/// Extracts a compact, secret-redacted `[line - 2 ..= line + 2]` source snippet around a 1-based
/// `error_line`. Individual lines are sanitized against credential/token/home-path/PEM leakage
/// before clipping to 160 chars so error payloads stay well under 500 tokens even on 10,000-line
/// `.rul` files.
fn extract_line_snippet(source: &str, error_line: usize) -> Option<String> {
    const MAX_LINE_CHARS: usize = 160;
    const MAX_SCAN_CHARS: usize = 1024;
    if error_line == 0 {
        return None;
    }
    let start = error_line.saturating_sub(2).max(1);
    let end = error_line.saturating_add(2);
    let mut out = String::new();
    let mut found = false;
    let mut in_pem_private_key = false;
    for (idx, raw_line) in source.lines().enumerate() {
        let line_no = idx + 1;
        if line_no > end {
            break;
        }
        let pem_begin = !in_pem_private_key
            && raw_line.contains("-----BEGIN ")
            && is_pem_private_key_begin_line(raw_line);
        let pem_end = in_pem_private_key
            && raw_line.contains("-----END ")
            && is_pem_private_key_end_line(raw_line);
        let line_is_pem = pem_begin || in_pem_private_key;
        if pem_begin {
            in_pem_private_key = !is_pem_private_key_end_line(raw_line);
        } else if pem_end {
            in_pem_private_key = false;
        }
        if line_no < start {
            continue;
        }
        if found {
            out.push('\n');
        }
        found = true;
        let marker = if line_no == error_line { "> " } else { "  " };
        let (sanitized_line, pre_truncated) = if line_is_pem {
            ("[REDACTED_PRIVATE_KEY]".to_owned(), false)
        } else {
            let mut scan_end_byte = raw_line.len();
            let mut exceeded_scan = false;
            for (count, (byte_idx, _ch)) in raw_line.char_indices().enumerate() {
                if count >= MAX_SCAN_CHARS {
                    scan_end_byte = byte_idx;
                    exceeded_scan = true;
                    break;
                }
            }
            let scan_slice = raw_line.get(..scan_end_byte).unwrap_or(raw_line);
            (redact_rul_reproducer(scan_slice), exceeded_scan)
        };
        let mut clipped = String::new();
        let mut truncated = pre_truncated;
        for (count, ch) in sanitized_line.chars().enumerate() {
            if count >= MAX_LINE_CHARS {
                truncated = true;
                break;
            }
            clipped.push(ch);
        }
        if truncated {
            clipped.push_str("...");
        }
        let _ = write!(out, "{marker}{line_no:>6} | {clipped}");
    }
    if found {
        Some(out)
    } else {
        None
    }
}

fn extract_rul_error_snippet(source: &str, err: &RulError) -> Option<String> {
    match err {
        RulError::LineParse { line, .. } if *line > 0 => extract_line_snippet(source, *line),
        _ => None,
    }
}

fn extract_verify_error_snippet(source: &str, diag: &VerifyDiagnostic) -> Option<String> {
    let (_prog, node_lines) = assemble_rul_with_node_lines(source).ok()?;
    let line = node_lines.get(diag.node_idx as usize).copied()?;
    extract_line_snippet(source, line)
}

fn encode_hex_lower(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        let _ = write!(out, "{b:02x}");
    }
    out
}

fn write_file_with_parent_dirs(path: &Path, bytes: &[u8], label: &str) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create parent dir {}: {e}", parent.display()))?;
        }
    }
    std::fs::write(path, bytes)
        .map_err(|e| format!("Failed to write {label} {}: {e}", path.display()))
}

fn format_rul_assemble_error_text(err: &RulError, snippet: Option<&str>) -> String {
    let sdiag = sanitize_rul_diagnostic(diagnose_rul_error(err));
    let safe_err = redact_rul_reproducer(&format!("{err:?}"));
    let mut out = format!(
        "RUL_ASSEMBLE_ERROR: {safe_err}\n[{}] HINT: {}\nFIX: {}",
        sdiag.code, sdiag.repair_hint, sdiag.example_fix
    );
    if let Some(snip) = snippet {
        let _ = write!(out, "\nCONTEXT:\n{snip}");
    }
    out
}

fn format_rl_format_error_text(err: &RulFormatError) -> String {
    let sdiag = diagnose_format_error(err);
    format!(
        "RL_FORMAT_ERROR: {err}\n[{}] HINT: {}\nFIX: {}",
        sdiag.code, sdiag.repair_hint, sdiag.example_fix
    )
}

fn format_verify_error_text(
    program: &RulProgram,
    diag: &VerifyDiagnostic,
    original_rul: Option<&str>,
) -> String {
    let sdiag = diagnose_verify_error(program, diag);
    let mut out = format!(
        "VERIFY_REJECTED: {diag:?}\n[{}] HINT: {}\nFIX: {}",
        sdiag.code, sdiag.repair_hint, sdiag.example_fix
    );
    if let Some(snip) = original_rul.and_then(|src| extract_verify_error_snippet(src, diag)) {
        let _ = write!(out, "\nCONTEXT:\n{snip}");
    }
    out
}

fn resolve_rul_text_input(
    args_slice: &str,
    workspace_root: Option<&Path>,
) -> Result<String, String> {
    let rul_source = extract_json_string_field(args_slice, "rul_source");
    let rul_path = extract_json_string_field(args_slice, "rul_path");
    let rl_path = extract_json_string_field(args_slice, "rl_path");
    let rl_hex = extract_json_string_field(args_slice, "rl_hex");
    let total_sources = usize::from(rul_source.is_some())
        + usize::from(rul_path.is_some())
        + usize::from(rl_path.is_some())
        + usize::from(rl_hex.is_some());
    if rl_path.is_some() || rl_hex.is_some() || total_sources != 1 {
        return Err(
            "Provide exactly one .rul input source: 'rul_source' or 'rul_path' (mutually exclusive with 'rl_path' and 'rl_hex')"
                .to_owned(),
        );
    }
    if let Some(src) = rul_source {
        Ok(src)
    } else if let Some(path_str) = rul_path {
        read_rul_file_bounded(&path_str, MAX_MCP_RUL_FILE_BYTES, workspace_root)
    } else {
        Err("Provide exactly one .rul input source: 'rul_source' or 'rul_path'".to_owned())
    }
}

struct LoadedMcpProgram {
    program: RulProgram,
    original_rul: Option<String>,
}

enum ProgramLoadError {
    InvalidInput(String),
    RulAssemble { err: RulError, source: String },
    RlFormat(RulFormatError),
    Io(String),
}

impl ProgramLoadError {
    fn to_text(&self) -> String {
        match self {
            Self::InvalidInput(msg) | Self::Io(msg) => msg.clone(),
            Self::RulAssemble { err, source } => {
                let snip = extract_rul_error_snippet(source, err);
                format_rul_assemble_error_text(err, snip.as_deref())
            }
            Self::RlFormat(fmt_err) => format_rl_format_error_text(fmt_err),
        }
    }

    fn diagnostic_and_snippet(&self) -> (String, Option<StructuredDiagnostic>, Option<String>) {
        match self {
            Self::InvalidInput(msg) | Self::Io(msg) => (msg.clone(), None, None),
            Self::RulAssemble { err, source } => {
                let sdiag = sanitize_rul_diagnostic(diagnose_rul_error(err));
                let snip = extract_rul_error_snippet(source, err);
                (redact_rul_reproducer(&err.to_string()), Some(sdiag), snip)
            }
            Self::RlFormat(fmt_err) => {
                let sdiag = diagnose_format_error(fmt_err);
                (fmt_err.to_string(), Some(sdiag), None)
            }
        }
    }
}

fn resolve_program_input(
    args_slice: &str,
    workspace_root: Option<&Path>,
) -> Result<LoadedMcpProgram, ProgramLoadError> {
    let rul_source = extract_json_string_field(args_slice, "rul_source");
    let rul_path = extract_json_string_field(args_slice, "rul_path");
    let rl_path = extract_json_string_field(args_slice, "rl_path");
    let rl_hex = extract_json_string_field(args_slice, "rl_hex");
    let source_count = usize::from(rul_source.is_some())
        + usize::from(rul_path.is_some())
        + usize::from(rl_path.is_some())
        + usize::from(rl_hex.is_some());
    if source_count != 1 {
        return Err(ProgramLoadError::InvalidInput(
            "Provide exactly one input source: 'rul_source', 'rul_path', 'rl_path', or 'rl_hex'"
                .to_owned(),
        ));
    }
    if let Some(src) = rul_source {
        match assemble_rul(&src) {
            Ok(program) => Ok(LoadedMcpProgram {
                program,
                original_rul: Some(src),
            }),
            Err(err) => Err(ProgramLoadError::RulAssemble { err, source: src }),
        }
    } else if let Some(path_str) = rul_path {
        let src = read_rul_file_bounded(&path_str, MAX_MCP_RUL_FILE_BYTES, workspace_root)
            .map_err(ProgramLoadError::Io)?;
        match assemble_rul(&src) {
            Ok(program) => Ok(LoadedMcpProgram {
                program,
                original_rul: Some(src),
            }),
            Err(err) => Err(ProgramLoadError::RulAssemble { err, source: src }),
        }
    } else if let Some(path_str) = rl_path {
        match load_rl_file(&path_str) {
            Ok(program) => Ok(LoadedMcpProgram {
                program,
                original_rul: None,
            }),
            Err(SuiteError::Format(fmt_err)) => Err(ProgramLoadError::RlFormat(fmt_err)),
            Err(other_err) => Err(ProgramLoadError::Io(format!(
                "RL_LOAD_ERROR ({path_str}): {other_err}"
            ))),
        }
    } else if let Some(hex_str) = rl_hex {
        let bytes = decode_hex_bounded(&hex_str, "rl_hex", MAX_MCP_RL_HEX_BYTES)
            .map_err(ProgramLoadError::InvalidInput)?;
        let program = RulProgram::from_rl_bytes(&bytes).map_err(ProgramLoadError::RlFormat)?;
        Ok(LoadedMcpProgram {
            program,
            original_rul: None,
        })
    } else {
        Err(ProgramLoadError::InvalidInput(
            "Provide exactly one input source: 'rul_source', 'rul_path', 'rl_path', or 'rl_hex'"
                .to_owned(),
        ))
    }
}

fn load_mcp_program_input(
    args_slice: &str,
    workspace_root: Option<&Path>,
) -> Result<LoadedMcpProgram, String> {
    resolve_program_input(args_slice, workspace_root).map_err(|e| e.to_text())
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

#[expect(
    clippy::too_many_arguments,
    reason = "structured JSON response formatter preserving backward-compatible fields plus optional output_rl_path/perf_hints"
)]
fn format_mcp_verify_ok_json(
    mode: McpVerifyMode,
    rl_binary_bytes: usize,
    assemble_ns: u64,
    verify_ns: u64,
    summary: &VerifiedSummary,
    ffi_import_count: usize,
    include_null_diagnostic: bool,
    output_rl_path: Option<&str>,
    rl_hex: Option<&str>,
    perf_hints: Option<&LintReport>,
) -> String {
    let shape_esc = escape_json_string(&format!("{:?}", summary.output_shape));
    let elem_esc = escape_json_string(&format!("{:?}", summary.output_elem));
    let cost_json = format_mcp_static_cost_json(summary.static_cost);
    let mut extra = String::new();
    if include_null_diagnostic {
        extra.push_str(r#","diagnostic":null"#);
    }
    if let Some(path) = output_rl_path {
        let _ = write!(extra, r#","output_rl_path":"{}""#, escape_json_string(path));
        if let Some(hex) = rl_hex {
            let _ = write!(extra, r#","rl_hex_omitted":false,"rl_hex":"{hex}""#);
        } else {
            extra.push_str(r#","rl_hex_omitted":true"#);
        }
    } else if let Some(hex) = rl_hex {
        let _ = write!(extra, r#","rl_hex_omitted":false,"rl_hex":"{hex}""#);
    }
    if let Some(hints) = perf_hints {
        let _ = write!(extra, r#","perf_hints":{}"#, hints.to_json());
    }
    format!(
        "{{\"status\":\"VERIFIED_OK\",\"mode\":\"{}\",\"rl_binary_bytes\":{rl_binary_bytes},\"assemble_ns\":{assemble_ns},\"verify_ns\":{verify_ns},\"node_count\":{},\"fusion_groups\":{},\"output_shape\":\"{shape_esc}\",\"output_elem\":\"{elem_esc}\",\"zero_runtime_bounds_checks\":{},\"ffi_import_count\":{ffi_import_count},\"static_cost\":{cost_json}{extra}}}",
        mode.as_str(),
        summary.node_count,
        summary.fusion_groups,
        summary.zero_runtime_bounds_checks
    )
}

fn format_mcp_verify_err_json(
    mode: McpVerifyMode,
    error_message: &str,
    diagnostic: Option<&StructuredDiagnostic>,
    line_snippet: Option<&str>,
) -> String {
    let err_esc = escape_json_string(error_message);
    let diag_json = diagnostic.map_or_else(|| "null".to_owned(), StructuredDiagnostic::to_json);
    let snippet_json = line_snippet.map_or_else(
        || "null".to_owned(),
        |s| format!("\"{}\"", escape_json_string(s)),
    );
    format!(
        "{{\"status\":\"error\",\"mode\":\"{}\",\"error\":\"{err_esc}\",\"diagnostic\":{diag_json},\"line_snippet\":{snippet_json}}}",
        mode.as_str()
    )
}

fn format_mcp_inspect_err_json(
    mode: McpInspectMode,
    verify_mode: McpVerifyMode,
    error_message: &str,
    diagnostic: Option<&StructuredDiagnostic>,
    line_snippet: Option<&str>,
) -> String {
    let err_esc = escape_json_string(error_message);
    let diag_json = diagnostic.map_or_else(|| "null".to_owned(), StructuredDiagnostic::to_json);
    let snippet_json = line_snippet.map_or_else(
        || "null".to_owned(),
        |s| format!("\"{}\"", escape_json_string(s)),
    );
    format!(
        "{{\"status\":\"error\",\"mode\":\"{}\",\"verify_mode\":\"{}\",\"error\":\"{err_esc}\",\"diagnostic\":{diag_json},\"line_snippet\":{snippet_json}}}",
        mode.as_str(),
        verify_mode.as_str()
    )
}

fn format_mcp_link_err_json(
    module_index: Option<usize>,
    error_message: &str,
    diagnostic: Option<&StructuredDiagnostic>,
    line_snippet: Option<&str>,
) -> String {
    let mod_idx_json = module_index.map_or_else(|| "null".to_owned(), |i| i.to_string());
    let err_esc = escape_json_string(error_message);
    let diag_json = diagnostic.map_or_else(|| "null".to_owned(), StructuredDiagnostic::to_json);
    let snippet_json = line_snippet.map_or_else(
        || "null".to_owned(),
        |s| format!("\"{}\"", escape_json_string(s)),
    );
    format!(
        "{{\"status\":\"error\",\"module_index\":{mod_idx_json},\"error\":\"{err_esc}\",\"diagnostic\":{diag_json},\"line_snippet\":{snippet_json}}}"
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
    linked_rul: Option<&str>,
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
    let linked_rul_included = linked_rul.is_some();
    let linked_rul_json = linked_rul.map_or_else(
        || "null".to_owned(),
        |s| format!("\"{}\"", escape_json_string(s)),
    );

    format!(
        "{{\"status\":\"LINKED_OK\",\"capability_mask\":\"{:#x}\",\"capability_symbolic\":\"{cap_sym}\",\"graph_hash\":\"{graph_hash:#018x}\",\"rl_binary_bytes\":{rl_binary_bytes},\"link_ns\":{link_ns},\"module_count\":{},\"stdlib_modules\":{stdlib_json},\"func_count\":{},\"region_count\":{},\"const_data_bytes\":{},\"node_count\":{},\"fusion_groups\":{},\"output_shape\":\"{shape_esc}\",\"output_elem\":\"{elem_esc}\",\"zero_runtime_bounds_checks\":{},\"ffi_import_count\":{ffi_import_count},\"static_cost\":{cost_json},\"output_rl_path\":{out_path_json},\"linked_rul_included\":{linked_rul_included},\"linked_rul\":{linked_rul_json}}}",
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
#[expect(
    clippy::too_many_lines,
    reason = "bounded multi-source module loading (stdlib -> module_paths -> modules) and linking with structured JSON/text diagnostics"
)]
fn tool_link_modules(
    module_paths: &[String],
    user_modules: &[String],
    stdlib_names: &[String],
    entry_export: Option<String>,
    cap_raw: Option<&str>,
    format: McpOutputFormat,
    include_linked_rul: Option<bool>,
    output_rl_path: Option<&str>,
    shared: bool,
    workspace_root: Option<&Path>,
) -> Result<String, String> {
    if shared && entry_export.is_some() {
        let msg = "Arguments 'shared: true' and 'entry' are mutually exclusive in rul_link_modules";
        return match format {
            McpOutputFormat::Json => Err(format_mcp_link_err_json(None, msg, None, None)),
            McpOutputFormat::Text => Err(msg.to_owned()),
        };
    }
    let total_user_modules = module_paths.len().saturating_add(user_modules.len());
    if total_user_modules == 0 {
        let msg = format!(
            "Provide at least 1 .rul module via 'module_paths' and/or 'modules' (1..={MAX_MCP_LINK_MODULES})"
        );
        return match format {
            McpOutputFormat::Json => Err(format_mcp_link_err_json(None, &msg, None, None)),
            McpOutputFormat::Text => Err(msg),
        };
    }
    if total_user_modules > MAX_MCP_LINK_MODULES {
        let msg = format!(
            "Combined module count (module_paths={} + modules={} = {total_user_modules}) exceeds maximum of {MAX_MCP_LINK_MODULES} modules",
            module_paths.len(),
            user_modules.len()
        );
        return match format {
            McpOutputFormat::Json => Err(format_mcp_link_err_json(None, &msg, None, None)),
            McpOutputFormat::Text => Err(msg),
        };
    }

    let capability_mask = match cap_raw {
        Some(raw) => match parse_cap_mask(raw) {
            Ok(mask) => Some(mask),
            Err(e) => {
                return match format {
                    McpOutputFormat::Json => Err(format_mcp_link_err_json(None, &e, None, None)),
                    McpOutputFormat::Text => Err(e),
                };
            }
        },
        None => None,
    };

    let t0 = Instant::now();
    let mut programs: Vec<RulProgram> =
        Vec::with_capacity(stdlib_names.len().saturating_add(total_user_modules));
    let mut aggregate_rul_bytes: usize = 0;

    // 1. Embedded stdlib modules (prepended first).
    for (idx, stdlib_name) in stdlib_names.iter().enumerate() {
        let Some(src) = stdlib_module_source(stdlib_name.trim()) else {
            let msg = format!(
                "Unknown built-in stdlib module '{stdlib_name}' (valid: 'vec', 'string', 'str_buf', 'hashmap', 'io', 'http', 'sqlite', 'sqlite_stmt', 'group_by', 'slab', 'json_tape', 'http_client', 'ws_frame', 'tls', 'hex', 'base64', 'sha256')"
            );
            return match format {
                McpOutputFormat::Json => Err(format_mcp_link_err_json(Some(idx), &msg, None, None)),
                McpOutputFormat::Text => Err(msg),
            };
        };
        let prog = assemble_rul(src).map_err(|e| {
            let sdiag = diagnose_rul_error(&e);
            let snip = extract_rul_error_snippet(src, &e);
            match format {
                McpOutputFormat::Json => format_mcp_link_err_json(
                    Some(idx),
                    &e.to_string(),
                    Some(&sdiag),
                    snip.as_deref(),
                ),
                McpOutputFormat::Text => format!(
                    "RUL_ASSEMBLE_ERROR (stdlib '{stdlib_name}', module_index={idx}): {e:?}\n[{}] HINT: {}\nFIX: {}",
                    sdiag.code, sdiag.repair_hint, sdiag.example_fix
                ),
            }
        })?;
        programs.push(prog);
    }

    // 2. Bounded filesystem `.rul` modules (`module_paths`, ordered after `stdlib`).
    let path_offset = programs.len();
    for (p_idx, path_str) in module_paths.iter().enumerate() {
        let mod_idx = path_offset + p_idx;
        let remaining_budget = MAX_MCP_LINK_TOTAL_RUL_BYTES.saturating_sub(aggregate_rul_bytes);
        let per_file_cap = MAX_MCP_RUL_FILE_BYTES.min(remaining_budget);
        let display_path = redact_sensitive_text(path_str);
        let rul_src = match read_rul_file_bounded(path_str, per_file_cap, workspace_root) {
            Ok(s) => s,
            Err(io_err) => {
                let msg = if remaining_budget < MAX_MCP_RUL_FILE_BYTES && io_err.contains("exceeds")
                {
                    format!(
                        "Aggregate .rul input across module_paths/modules exceeds {MAX_MCP_LINK_TOTAL_RUL_BYTES}-byte (64 MiB) limit at '{display_path}'"
                    )
                } else {
                    io_err
                };
                return match format {
                    McpOutputFormat::Json => {
                        Err(format_mcp_link_err_json(Some(mod_idx), &msg, None, None))
                    }
                    McpOutputFormat::Text => Err(msg),
                };
            }
        };
        aggregate_rul_bytes = aggregate_rul_bytes.saturating_add(rul_src.len());
        let prog = assemble_rul(&rul_src).map_err(|e| {
            let sdiag = sanitize_rul_diagnostic(diagnose_rul_error(&e));
            let snip = extract_rul_error_snippet(&rul_src, &e);
            let safe_err_disp = redact_rul_reproducer(&e.to_string());
            let safe_err_dbg = redact_rul_reproducer(&format!("{e:?}"));
            match format {
                McpOutputFormat::Json => format_mcp_link_err_json(
                    Some(mod_idx),
                    &format!("{safe_err_disp} ({display_path})"),
                    Some(&sdiag),
                    snip.as_deref(),
                ),
                McpOutputFormat::Text => {
                    let mut txt = format!(
                        "RUL_ASSEMBLE_ERROR (module_index={mod_idx}, path='{display_path}'): {safe_err_dbg}\n[{}] HINT: {}\nFIX: {}",
                        sdiag.code, sdiag.repair_hint, sdiag.example_fix
                    );
                    if let Some(s) = snip {
                        let _ = write!(txt, "\nCONTEXT:\n{s}");
                    }
                    txt
                }
            }
        })?;
        programs.push(prog);
    }

    // 3. Inline `.rul` modules (`modules`, ordered after `module_paths`).
    let inline_offset = programs.len();
    for (u_idx, rul_src) in user_modules.iter().enumerate() {
        let mod_idx = inline_offset + u_idx;
        if rul_src.len() > MAX_MCP_RUL_FILE_BYTES {
            let msg = format!(
                "Inline module at module_index={mod_idx} exceeds {MAX_MCP_RUL_FILE_BYTES}-byte (16 MiB) limit"
            );
            return match format {
                McpOutputFormat::Json => {
                    Err(format_mcp_link_err_json(Some(mod_idx), &msg, None, None))
                }
                McpOutputFormat::Text => Err(msg),
            };
        }
        aggregate_rul_bytes = aggregate_rul_bytes.saturating_add(rul_src.len());
        if aggregate_rul_bytes > MAX_MCP_LINK_TOTAL_RUL_BYTES {
            let msg = format!(
                "Aggregate .rul input across module_paths/modules exceeds {MAX_MCP_LINK_TOTAL_RUL_BYTES}-byte (64 MiB) limit at module_index={mod_idx}"
            );
            return match format {
                McpOutputFormat::Json => {
                    Err(format_mcp_link_err_json(Some(mod_idx), &msg, None, None))
                }
                McpOutputFormat::Text => Err(msg),
            };
        }
        let prog = assemble_rul(rul_src).map_err(|e| {
            let sdiag = sanitize_rul_diagnostic(diagnose_rul_error(&e));
            let snip = extract_rul_error_snippet(rul_src, &e);
            let safe_err_disp = redact_rul_reproducer(&e.to_string());
            let safe_err_dbg = redact_rul_reproducer(&format!("{e:?}"));
            match format {
                McpOutputFormat::Json => format_mcp_link_err_json(
                    Some(mod_idx),
                    &safe_err_disp,
                    Some(&sdiag),
                    snip.as_deref(),
                ),
                McpOutputFormat::Text => {
                    let mut txt = format!(
                        "RUL_ASSEMBLE_ERROR (module_index={mod_idx}): {safe_err_dbg}\n[{}] HINT: {}\nFIX: {}",
                        sdiag.code, sdiag.repair_hint, sdiag.example_fix
                    );
                    if let Some(s) = snip {
                        let _ = write!(txt, "\nCONTEXT:\n{s}");
                    }
                    txt
                }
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
                    None,
                )),
                McpOutputFormat::Text => Err(format!(
                    "LINK_ERROR: {link_err}\n[{}] HINT: {}\nFIX: {}",
                    sdiag.code, sdiag.repair_hint, sdiag.example_fix
                )),
            };
        }
    };
    let link_ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);

    let rl_bytes = report.program.to_rl_bytes();
    if let Some(out_path_str) = output_rl_path {
        if let Err(msg) =
            write_file_with_parent_dirs(Path::new(out_path_str), &rl_bytes, ".rl file")
        {
            return match format {
                McpOutputFormat::Json => Err(format_mcp_link_err_json(None, &msg, None, None)),
                McpOutputFormat::Text => Err(msg),
            };
        }
    }

    let ffi_import_count = report
        .program
        .decode_ffi_meta()
        .map_or(0, |m| m.imports.len());
    let emit_rul = include_linked_rul
        .unwrap_or(report.summary.node_count <= DEFAULT_INLINE_LINKED_RUL_MAX_NODES);
    let linked_rul = if emit_rul {
        Some(program_to_rul(&report.program))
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
            linked_rul.as_deref(),
        ));
    }

    let mut out = String::with_capacity(512 + linked_rul.as_ref().map_or(0, String::len));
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
    if let Some(rul_text) = linked_rul {
        let _ = writeln!(out, "--- LINKED_RUL ---");
        out.push_str(&rul_text);
    }
    Ok(out)
}

fn tool_decompile_and_inspect(
    args_slice: &str,
    mode: McpInspectMode,
    verify_mode: McpVerifyMode,
    format: McpOutputFormat,
    compact: bool,
    workspace_root: Option<&Path>,
) -> Result<String, String> {
    let loaded = match resolve_program_input(args_slice, workspace_root) {
        Ok(l) => l,
        Err(err) => {
            return match format {
                McpOutputFormat::Json => {
                    let (msg, sdiag, snip) = err.diagnostic_and_snippet();
                    Err(format_mcp_inspect_err_json(
                        mode,
                        verify_mode,
                        &msg,
                        sdiag.as_ref(),
                        snip.as_deref(),
                    ))
                }
                McpOutputFormat::Text => Err(err.to_text()),
            };
        }
    };
    let program = loaded.program;

    let verify_res = verify_mode.verify(&program);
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
    let (rul_out, disasm_out, status_str) = match mode {
        McpInspectMode::Decompile => (
            Some(if compact {
                program_to_compact_rul(&program)
            } else {
                program_to_rul(&program)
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
        let rul_json = rul_out.as_deref().map_or_else(
            || "null".to_owned(),
            |s| format!("\"{}\"", escape_json_string(s)),
        );
        let disasm_json = disasm_out.as_deref().map_or_else(
            || "null".to_owned(),
            |s| format!("\"{}\"", escape_json_string(s)),
        );
        return Ok(format!(
            "{{\"status\":\"{status_str}\",\"mode\":\"{}\",\"verify_mode\":\"{}\",\"verified\":{verified},\"graph_hash\":\"{graph_hash:#018x}\",\"rl_binary_bytes\":{},\"capability_mask\":\"{:#x}\",\"capability_symbolic\":\"{}\",\"arena_count\":{},\"proof_count\":{},\"node_count\":{},\"const_data_bytes\":{},\"ffi_import_count\":{ffi_import_count},\"output_shape\":{shape_json},\"output_elem\":{elem_json},\"static_cost\":{cost_json},\"diagnostic\":{diag_json},\"rul_source\":{rul_json},\"disassembly\":{disasm_json}}}",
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

    let body_len = rul_out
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
    if let Some(rul_text) = rul_out {
        let _ = writeln!(out, "--- DECOMPILED_RUL ---");
        out.push_str(&rul_text);
    } else if let Some(disasm_text) = disasm_out {
        let _ = writeln!(out, "--- NODEFRAME_DISASSEMBLY ---");
        out.push_str(&disasm_text);
    }
    Ok(out)
}

fn tool_assemble_and_verify(
    rul_source: &str,
    mode: McpVerifyMode,
    format: McpOutputFormat,
    output_rl_path: Option<&str>,
    include_rl_hex: bool,
    perf_hints: bool,
) -> Result<String, String> {
    let t0 = Instant::now();
    let program = match assemble_rul(rul_source) {
        Ok(p) => p,
        Err(e) => {
            let sdiag = sanitize_rul_diagnostic(diagnose_rul_error(&e));
            let snip = extract_rul_error_snippet(rul_source, &e);
            let safe_err = redact_rul_reproducer(&e.to_string());
            return match format {
                McpOutputFormat::Json => Err(format_mcp_verify_err_json(
                    mode,
                    &safe_err,
                    Some(&sdiag),
                    snip.as_deref(),
                )),
                McpOutputFormat::Text => Err(format_rul_assemble_error_text(&e, snip.as_deref())),
            };
        }
    };
    let assemble_ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);

    let t_ver = Instant::now();
    let summary = match mode.verify(&program) {
        Ok(s) => s,
        Err(diag) => {
            let sdiag = diagnose_verify_error(&program, &diag);
            let snip = extract_verify_error_snippet(rul_source, &diag);
            return match format {
                McpOutputFormat::Json => Err(format_mcp_verify_err_json(
                    mode,
                    &diag.to_string(),
                    Some(&sdiag),
                    snip.as_deref(),
                )),
                McpOutputFormat::Text => {
                    Err(format_verify_error_text(&program, &diag, Some(rul_source)))
                }
            };
        }
    };
    let verify_ns = u64::try_from(t_ver.elapsed().as_nanos()).unwrap_or(u64::MAX);

    let rl_bytes = program.to_rl_bytes();
    if let Some(out_path_str) = output_rl_path {
        if let Err(msg) =
            write_file_with_parent_dirs(Path::new(out_path_str), &rl_bytes, ".rl file")
        {
            return match format {
                McpOutputFormat::Json => Err(format_mcp_verify_err_json(mode, &msg, None, None)),
                McpOutputFormat::Text => Err(msg),
            };
        }
    }

    let rl_hex_opt = if include_rl_hex {
        Some(encode_hex_lower(&rl_bytes))
    } else {
        None
    };
    let hints_opt = if perf_hints {
        Some(lint_program(&program, Some(rul_source)))
    } else {
        None
    };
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
            output_rl_path,
            rl_hex_opt.as_deref(),
            hints_opt.as_ref(),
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
    if let Some(path) = output_rl_path {
        let _ = writeln!(out, "OUTPUT_RL_PATH: {path}");
        let _ = writeln!(out, "RL_HEX_OMITTED: {}", !include_rl_hex);
    }
    if let Some(ref hex) = rl_hex_opt {
        let _ = writeln!(out, "RL_HEX: {hex}");
    }
    if let Some(ref hints) = hints_opt {
        let _ = writeln!(out, "--- PERF_HINTS ---");
        let _ = writeln!(out, "{}", hints.to_json());
    }
    let _ = writeln!(out, "--- AUDIT ---");
    out.push_str(&audit);
    Ok(out)
}

fn tool_diagnose_and_repair_hint(rul_source: &str, mode: McpVerifyMode) -> String {
    let t0 = Instant::now();
    let program = match assemble_rul(rul_source) {
        Ok(p) => p,
        Err(e) => {
            let sdiag = sanitize_rul_diagnostic(diagnose_rul_error(&e));
            let snip = extract_rul_error_snippet(rul_source, &e);
            let safe_err = redact_rul_reproducer(&e.to_string());
            return format_mcp_verify_err_json(mode, &safe_err, Some(&sdiag), snip.as_deref());
        }
    };
    let assemble_ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);

    let t_ver = Instant::now();
    let summary = match mode.verify(&program) {
        Ok(s) => s,
        Err(diag) => {
            let sdiag = diagnose_verify_error(&program, &diag);
            let snip = extract_verify_error_snippet(rul_source, &diag);
            return format_mcp_verify_err_json(
                mode,
                &diag.to_string(),
                Some(&sdiag),
                snip.as_deref(),
            );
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
        None,
        None,
        None,
    )
}

fn format_lint_rewrite_json(
    output_rl_path: Option<&str>,
    output_rul_path: Option<&str>,
    emit_compact_rul: bool,
    rl_binary_bytes: usize,
    output_rul_bytes: Option<usize>,
    opt_report: &OptimizeReport,
) -> String {
    let out_rl_json = output_rl_path.map_or_else(
        || "null".to_owned(),
        |p| format!("\"{}\"", escape_json_string(p)),
    );
    let out_rul_json = output_rul_path.map_or_else(
        || "null".to_owned(),
        |p| format!("\"{}\"", escape_json_string(p)),
    );
    let rul_bytes_json = output_rul_bytes.map_or_else(|| "null".to_owned(), |n| n.to_string());
    format!(
        "{{\"applied\":true,\"output_rl_path\":{out_rl_json},\"output_rul_path\":{out_rul_json},\"emit_compact_rul\":{emit_compact_rul},\"rl_binary_bytes\":{rl_binary_bytes},\"output_rul_bytes\":{rul_bytes_json},\"original_nodes\":{},\"optimized_nodes\":{},\"pooled_constants\":{},\"eliminated_dead_nodes\":{},\"sunk_branch_cmps\":{},\"optimize_ns\":{}}}",
        opt_report.original_nodes,
        opt_report.optimized_nodes,
        opt_report.pooled_constants,
        opt_report.eliminated_dead_nodes,
        opt_report.sunk_branch_cmps,
        opt_report.elapsed_ns
    )
}

fn tool_lint_and_optimize(
    args_slice: &str,
    mode: McpVerifyMode,
    output_rl_path: Option<&str>,
    output_rul_path: Option<&str>,
    emit_compact_rul: bool,
    optimize_flag: bool,
    workspace_root: Option<&Path>,
) -> Result<String, String> {
    let loaded = match resolve_program_input(args_slice, workspace_root) {
        Ok(l) => l,
        Err(err) => {
            let (msg, sdiag, snip) = err.diagnostic_and_snippet();
            return Err(format_mcp_verify_err_json(
                mode,
                &msg,
                sdiag.as_ref(),
                snip.as_deref(),
            ));
        }
    };
    let program = loaded.program;
    let original_rul = loaded.original_rul;

    if let Err(diag) = mode.verify(&program) {
        let sdiag = diagnose_verify_error(&program, &diag);
        let snip = original_rul
            .as_deref()
            .and_then(|src| extract_verify_error_snippet(src, &diag));
        return Err(format_mcp_verify_err_json(
            mode,
            &diag.to_string(),
            Some(&sdiag),
            snip.as_deref(),
        ));
    }

    let report = lint_program(&program, original_rul.as_deref());
    let should_rewrite = output_rl_path.is_some() || output_rul_path.is_some() || optimize_flag;

    let rewrite_json = if should_rewrite {
        let resolved_rul_out = match output_rul_path {
            Some(rul_out) => match resolve_confined_rul_write_path(rul_out, workspace_root) {
                Ok(p) => Some(p),
                Err(msg) => return Err(format_mcp_verify_err_json(mode, &msg, None, None)),
            },
            None => None,
        };

        let (optimized, opt_report, _summary) =
            match optimize_program_with_mode(&program, mode.to_verify_mode()) {
                Ok(res) => res,
                Err(
                    OptimizeError::InputVerifyFailed(diag)
                    | OptimizeError::OutputVerifyFailed(diag),
                ) => {
                    let sdiag = diagnose_verify_error(&program, &diag);
                    let snip = original_rul
                        .as_deref()
                        .and_then(|src| extract_verify_error_snippet(src, &diag));
                    return Err(format_mcp_verify_err_json(
                        mode,
                        &diag.to_string(),
                        Some(&sdiag),
                        snip.as_deref(),
                    ));
                }
                Err(other) => {
                    return Err(format_mcp_verify_err_json(
                        mode,
                        &other.to_string(),
                        None,
                        None,
                    ));
                }
            };

        let rl_bytes = optimized.to_rl_bytes();
        if let Some(rl_out) = output_rl_path {
            if let Err(msg) = write_file_with_parent_dirs(Path::new(rl_out), &rl_bytes, ".rl file")
            {
                return Err(format_mcp_verify_err_json(mode, &msg, None, None));
            }
        }
        let mut out_rul_bytes: Option<usize> = None;
        if let Some(ref resolved_out) = resolved_rul_out {
            let rendered = if emit_compact_rul {
                program_to_compact_rul(&optimized)
            } else {
                program_to_rul(&optimized)
            };
            out_rul_bytes = Some(rendered.len());
            if let Err(msg) =
                write_file_with_parent_dirs(resolved_out, rendered.as_bytes(), ".rul file")
            {
                let display_path = output_rul_path.map_or_else(String::new, redact_sensitive_text);
                let write_err = format!("RUL_WRITE_ERROR ({display_path}): {msg}");
                return Err(format_mcp_verify_err_json(mode, &write_err, None, None));
            }
        }
        let rl_bytes_len = rl_bytes.len();
        format_lint_rewrite_json(
            output_rl_path,
            output_rul_path,
            emit_compact_rul,
            rl_bytes_len,
            out_rul_bytes,
            &opt_report,
        )
    } else {
        "null".to_owned()
    };

    // Embed `LintReport` fields directly at top level alongside `status`, `mode`, and `rewrite`.
    let report_json = report.to_json();
    let inner = report_json
        .strip_prefix('{')
        .and_then(|s| s.strip_suffix('}'))
        .unwrap_or("");
    Ok(format!(
        "{{\"status\":\"LINT_OK\",\"mode\":\"{}\",{inner},\"rewrite\":{rewrite_json}}}",
        mode.as_str()
    ))
}

fn prepare_program_and_arenas(
    mut program: RulProgram,
    original_rul: Option<&str>,
    sample_size_override: Option<u32>,
) -> Result<(RulProgram, VerifiedSummary, Vec<Vec<f64>>), String> {
    if let Some(override_len) = sample_size_override {
        let clamped = override_len.clamp(8, 1_000_000);
        for arena in &mut program.arenas {
            arena.element_count = clamped;
        }
    }
    let summary = verify_program(&program)
        .map_err(|d| format_verify_error_text(&program, &d, original_rul))?;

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
    original_rul: Option<&str>,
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
        prepare_program_and_arenas(program, original_rul, sample_size_override)?;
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
                AotError::VerificationFailed(diag) => {
                    format_verify_error_text(&program, &diag, original_rul)
                }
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
    original_rul: Option<&str>,
    sample_size_override: Option<u32>,
) -> Result<String, String> {
    let (mut program, _summary, owned_arenas) =
        prepare_program_and_arenas(program, original_rul, sample_size_override)?;
    let input_slices: Vec<&[f64]> = owned_arenas.iter().map(Vec::as_slice).collect();
    let zmap = owned_arenas.first().map(|col| ArenaZoneMap::build(col));

    let report = autotune_schedule(&mut program, &input_slices, zmap.as_ref())
        .map_err(|e| format!("AUTOTUNE_ERROR: {e:?}"))?;
    let tuned_rul = program_to_rul(&program);

    let mut out = String::with_capacity(512 + tuned_rul.len());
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
    let _ = writeln!(out, "--- OPTIMIZED_RUL ---");
    out.push_str(&tuned_rul);
    Ok(out)
}

fn tool_compile_standalone(
    program: &RulProgram,
    original_rul: Option<&str>,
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
                AotError::VerificationFailed(diag) => {
                    format_verify_error_text(program, &diag, original_rul)
                }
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
                AotError::VerificationFailed(diag) => {
                    format_verify_error_text(program, &diag, original_rul)
                }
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
            AotError::VerificationFailed(diag) => {
                format_verify_error_text(program, &diag, original_rul)
            }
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

fn tool_trace(
    program: RulProgram,
    original_rul: Option<&str>,
    sample_size_override: Option<u32>,
) -> Result<String, String> {
    let (program, _summary, owned_arenas) =
        prepare_program_and_arenas(program, original_rul, sample_size_override)?;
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

fn tool_report_issue(args_slice: &str, workspace_root: Option<&Path>) -> Result<String, String> {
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

    let rul_source_raw = extract_json_string_field(args_slice, "rul_source");
    let rul_path_raw = extract_json_string_field(args_slice, "rul_path");
    let rl_path = extract_json_string_field(args_slice, "rl_path");
    let rl_hex = extract_json_string_field(args_slice, "rl_hex");
    let repro_count = usize::from(rul_source_raw.is_some())
        + usize::from(rul_path_raw.is_some())
        + usize::from(rl_path.is_some())
        + usize::from(rl_hex.is_some());
    if repro_count > 1 {
        return Err(IssueReportError::simple(
            "INVALID_REQUEST",
            "Provide at most one reproducer source: 'rul_source', 'rul_path', 'rl_path', or 'rl_hex'",
        )
        .to_json());
    }
    let rul_source = if let Some(path_str) = rul_path_raw {
        let raw_rul = read_rul_file_bounded(&path_str, MAX_ISSUE_RUL_SOURCE_BYTES, workspace_root)
            .map_err(|e| IssueReportError::simple("INVALID_REQUEST", e).to_json())?;
        Some(redact_rul_reproducer(&raw_rul))
    } else {
        rul_source_raw
    };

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
        rul_source,
        rl_path,
        rl_hex,
        confirm_token: extract_json_string_field(args_slice, "confirm_token"),
        user_confirmed,
        allow_duplicate,
    };

    execute_issue_report(&request, &env)
        .map(|outcome| outcome.to_json())
        .map_err(|err| err.to_json())
}

/// Static `tools/list` payload before per-tool `annotations` are attached.
const TOOLS_CATALOG_JSON: &str = {
    concat!(
        r#"{"tools":["#,
        r#"{"name":"rul_isa_reference","description":"Read the embedded Rul v1.0 105-opcode ISA Reference Card, filter by topic (including aliases overview/quickstart/intro/summary/all -> isa_card) or case-insensitive opcode name, or inspect any built-in stdlib module (vec, string, str_buf, hashmap, io, http, sqlite, sqlite_stmt, group_by, slab, json_tape, http_client, ws_frame, tls, hex, base64, sha256) with ready-to-paste caller import templates and optional verbatim .rul source.","inputSchema":{"type":"object","properties":{"topic":{"type":"string","enum":["isa_card","headers","columnar","structured","ownership_dispatch","syscalls_net","tasks_ffi","linking","diagnostics","stdlib_catalog","examples","overview","quickstart","intro","summary","all"],"description":"Optional reference section (defaults to 'isa_card'; aliases 'overview', 'quickstart', 'intro', 'summary', 'all' resolve to 'isa_card')"},"opcode":{"type":"string","description":"Optional case-insensitive Rul opcode filter (e.g. 'ArenaMutate', 'FfiCall', 'ChanBindEventfd')"},"stdlib_module":{"type":"string","enum":["vec","string","str_buf","hashmap","io","http","sqlite","sqlite_stmt","group_by","slab","json_tape","http_client","ws_frame","tls","hex","base64","sha256"],"description":"Optional built-in stdlib module to inspect"},"include_source":{"type":"boolean","description":"When true with stdlib_module, includes the full verbatim embedded .rul source (default false)"}}}},"#,
        r#"{"name":"rul_assemble_and_verify","description":"Assemble flat symbolic .rul source (from rul_path <= 16 MiB or inline rul_source, mutually exclusive) into a 128-bit .rl binary program and run the O(N) linear verifier (< 0.1 ms). Supports optional 'mode' ('executable' | 'module' | 'shared'), 'format' ('text' | 'json'), direct 'output_rl_path' writing (omitting rl_hex unless include_rl_hex=true), optional 'perf_hints' static advisor summary, and compact line_snippet context on parse/verify errors.","inputSchema":{"type":"object","properties":{"rul_source":{"type":"string","description":"Flat symbolic .rul program text (mutually exclusive with rul_path)"},"rul_path":{"type":"string","description":"Filesystem path to a .rul source file (bounded <= 16 MiB; mutually exclusive with rul_source)"},"mode":{"type":"string","enum":["executable","module","shared"],"description":"Optional verification mode: 'executable' (default), 'module' for linkable libraries, or 'shared' for RLFX shared libraries"},"format":{"type":"string","enum":["text","json"],"description":"Optional output format: 'text' (default) or 'json' for structured diagnostics"},"output_rl_path":{"type":"string","description":"Optional filesystem path to write the verified .rl binary directly (omits rl_hex echo unless include_rl_hex=true)"},"include_rl_hex":{"type":"boolean","description":"Optional flag to include the hex-encoded .rl payload in the response (default false)"},"perf_hints":{"type":"boolean","description":"When true, runs the O(N) static lint advisor (dup_const_pool, broken_branch_fusion, register_spill_pressure, scalar_byte_loop, compact_rul_format) and attaches 'perf_hints' to the response (default false)"}}}},"#,
        r#"{"name":"rul_diagnose_and_repair_hint","description":"Assemble and statically verify a .rul program or library module (from rul_path <= 16 MiB or inline rul_source, mutually exclusive) and return a deterministic JSON diagnostic with stable RUL-E* code, expected/actual context, compact line_snippet, actionable repair_hint, and concrete .rul example_fix.","inputSchema":{"type":"object","properties":{"rul_source":{"type":"string","description":"Flat symbolic .rul program text (mutually exclusive with rul_path)"},"rul_path":{"type":"string","description":"Filesystem path to a .rul source file (bounded <= 16 MiB; mutually exclusive with rul_source)"},"mode":{"type":"string","enum":["executable","module","shared"],"description":"Optional verification mode: 'executable' (default), 'module', or 'shared'"}}}},"#,
        r#"{"name":"rul_link_modules","description":"Verify and deterministically link 1..=256 .rul modules (via filesystem module_paths and/or inline modules, with optional embedded stdlib modules prepended in deterministic order stdlib -> module_paths -> modules; 16 MiB per-file and 64 MiB aggregate caps) under zero-escalation capability enforcement, supporting both standalone executables and Section 5d RLFX shared libraries (shared: true), returning verified JSON/text summaries, optional lossless linked_rul, and optional .rl output file.","inputSchema":{"type":"object","properties":{"module_paths":{"type":"array","items":{"type":"string"},"description":"Optional array of filesystem paths to .rul module files (ordered library-first, entry-last; module_paths.len() + modules.len() in 1..=256; bounded <= 16 MiB/file, <= 64 MiB aggregate)"},"modules":{"type":"array","items":{"type":"string"},"description":"Optional array of inline .rul module source strings (ordered after module_paths; module_paths.len() + modules.len() in 1..=256)"},"stdlib":{"type":"array","items":{"type":"string","enum":["vec","string","str_buf","hashmap","io","http","sqlite","sqlite_stmt","group_by","slab","json_tape","http_client","ws_frame","tls","hex","base64","sha256"]},"description":"Optional built-in stdlib module names assembled from embedded sources and prepended before module_paths and modules"},"entry":{"type":"string","description":"Optional exported 0-arity entry function symbol name (mutually exclusive with shared: true)"},"shared":{"type":"boolean","description":"When true, links a Section 5d RLFX v1 C-ABI shared library via link_shared_modules without requiring a 0-arity entry function"},"cap":{"type":"string","description":"Optional symbolic or hex capability ceiling (e.g. '0x0', 'STDIO|DIVERGE')"},"format":{"type":"string","enum":["json","text"],"description":"Optional output format: 'json' (default) or 'text'"},"include_linked_rul":{"type":"boolean","description":"Include lossless decompiled linked_rul (defaults to true when node_count <= 4096, false above 4096)"},"output_rl_path":{"type":"string","description":"Optional filesystem path to write the verified .rl binary"}}}},"#,
        r#"{"name":"rul_decompile_and_inspect","description":"Decode, verify, and losslessly decompile (canonical .rul or Compact .rul shorthand via compact:true / format:'compact_rul') or disassemble (128-bit NodeFrame table) a .rl binary (rl_hex <= 512 KiB or rl_path) or .rul input (rul_path <= 16 MiB or rul_source), mapping malformed .rl bytes through RUL-E001..RUL-E013 diagnostics.","inputSchema":{"type":"object","properties":{"rl_hex":{"type":"string","description":"Even-length hexadecimal .rl binary image (decoded <= 512 KiB; mutually exclusive with rl_path, rul_source, and rul_path)"},"rl_path":{"type":"string","description":"Filesystem path to a .rl binary file (mutually exclusive with rl_hex, rul_source, and rul_path)"},"rul_source":{"type":"string","description":"Flat symbolic .rul source (mutually exclusive with rl_hex, rl_path, and rul_path)"},"rul_path":{"type":"string","description":"Filesystem path to a .rul source file (bounded <= 16 MiB; mutually exclusive with rl_hex, rl_path, and rul_source)"},"mode":{"type":"string","enum":["decompile","inspect"],"description":"Output mode: 'decompile' (default, lossless .rul) or 'inspect' (128-bit NodeFrame disassembly)"},"verify_mode":{"type":"string","enum":["executable","module","shared"],"description":"Verification mode: 'executable' (default), 'module', or 'shared'"},"format":{"type":"string","enum":["text","json","compact_rul"],"description":"Output format: 'text' (default), 'json', or 'compact_rul' (text output with Compact .rul shorthand)"},"compact":{"type":"boolean","description":"When true in 'decompile' mode, emits lossless Compact .rul shorthand instead of canonical .rul (default false; also enabled by format='compact_rul')"}}}},"#,
        r#"{"name":"rul_lint_and_optimize","description":"Run the sub-2 ms O(N) static cost & performance advisor over a verified .rul/.rl program (accepting exactly one of rul_path, rul_source, rl_path, or rl_hex) across all 5 categories (dup_const_pool, broken_branch_fusion, register_spill_pressure, scalar_byte_loop, compact_rul_format) and optionally rewrite the peephole-optimized, re-verified .rl binary (output_rl_path) and/or Compact .rul source (output_rul_path, emit_compact_rul=true by default).","inputSchema":{"type":"object","properties":{"rul_path":{"type":"string","description":"Filesystem path to a .rul source file (bounded <= 16 MiB; mutually exclusive with rul_source, rl_path, and rl_hex)"},"rul_source":{"type":"string","description":"Flat symbolic .rul program text (mutually exclusive with rul_path, rl_path, and rl_hex)"},"rl_path":{"type":"string","description":"Filesystem path to a .rl binary file (mutually exclusive with rul_path, rul_source, and rl_hex)"},"rl_hex":{"type":"string","description":"Even-length hexadecimal .rl binary image (decoded <= 512 KiB; mutually exclusive with rul_path, rul_source, and rl_path)"},"mode":{"type":"string","enum":["executable","module","shared"],"description":"Verification mode: 'executable' (default), 'module', or 'shared'"},"output_rl_path":{"type":"string","description":"Optional filesystem path to write the peephole-optimized, re-verified .rl binary"},"output_rul_path":{"type":"string","description":"Optional filesystem path to write the peephole-optimized, re-verified .rul text"},"emit_compact_rul":{"type":"boolean","description":"When writing output_rul_path, emit lossless Compact .rul shorthand (default true; false emits canonical .rul)"},"optimize":{"type":"boolean","description":"Run optimize_program and populate the 'rewrite' summary even without output_rl_path/output_rul_path (default false)"}}}},"#,
        r#"{"name":"rul_test_differential","description":"Run differential execution comparing Tier 0 Interpreter vs native ELF64 AOT (for structured programs, supporting custom stdin_utf8, stdin_hex <= 256 KiB, and args <= 64 while forbidding CAP_FS_WRITE|CAP_NET|CAP_CLOCK|CAP_FFI) or Tier 0/1/2 on generated SYNTHETIC sample arenas (for columnar pipelines). Accepts exactly one of rul_path (<= 16 MiB), rul_source, rl_path (e.g. output_rl_path from rul_link_modules), or rl_hex (<= 512 KiB).","inputSchema":{"type":"object","properties":{"rul_path":{"type":"string","description":"Filesystem path to a .rul source file (bounded <= 16 MiB; mutually exclusive with rul_source, rl_path, and rl_hex)"},"rul_source":{"type":"string","description":"Flat symbolic .rul program text (mutually exclusive with rul_path, rl_path, and rl_hex)"},"rl_path":{"type":"string","description":"Filesystem path to a .rl binary file such as output_rl_path from rul_link_modules (mutually exclusive with rul_path, rul_source, and rl_hex)"},"rl_hex":{"type":"string","description":"Even-length hexadecimal .rl binary image (decoded <= 512 KiB; mutually exclusive with rul_path, rul_source, and rl_path)"},"sample_size":{"type":"integer","description":"Optional element count override for synthetic columnar sample arenas"},"stdin_utf8":{"type":"string","description":"Optional UTF-8 stdin payload (<= 256 KiB; mutually exclusive with stdin_hex)"},"stdin_hex":{"type":"string","description":"Optional even-length hex stdin payload (decoded <= 256 KiB; mutually exclusive with stdin_utf8)"},"args":{"type":"array","items":{"type":"string"},"description":"Optional array of <= 64 user CLI arguments (<= 64 KiB total)"}}}},"#,
        r#"{"name":"rul_autotune_schedule","description":"Sweep ScheduleHint policies (AutoL1Tile, SimdStream, MultiCore) on generated SYNTHETIC sample arenas (deterministic pattern, not user data — this tool accepts no real arena data), pick the highest hardware reward score, and return the tuned .rul program. Accepts exactly one of rul_path (<= 16 MiB), rul_source, rl_path, or rl_hex (<= 512 KiB).","inputSchema":{"type":"object","properties":{"rul_path":{"type":"string","description":"Filesystem path to a .rul source file (bounded <= 16 MiB; mutually exclusive with rul_source, rl_path, and rl_hex)"},"rul_source":{"type":"string","description":"Flat symbolic .rul program text (mutually exclusive with rul_path, rl_path, and rl_hex)"},"rl_path":{"type":"string","description":"Filesystem path to a .rl binary file (mutually exclusive with rul_path, rul_source, and rl_hex)"},"rl_hex":{"type":"string","description":"Even-length hexadecimal .rl binary image (decoded <= 512 KiB; mutually exclusive with rul_path, rul_source, and rl_path)"},"sample_size":{"type":"integer","description":"Optional element count override for autotuning"}}}},"#,
        r#"{"name":"rul_compile_standalone","description":"Compile a .rul source (rul_path <= 16 MiB or rul_source) or .rl binary (rl_path / rl_hex <= 512 KiB) directly into a zero-runtime standalone native executable (Linux ELF64, Apple Silicon Mach-O 64, or Windows x64 PE32+ .exe) or position-independent C-ABI shared library (.so / .dylib / .dll with optional C header when shared: true) for x86_64, aarch64, aarch64-macos, or x86_64-windows in < 1 ms.","inputSchema":{"type":"object","properties":{"rul_path":{"type":"string","description":"Filesystem path to a .rul source file (bounded <= 16 MiB; mutually exclusive with rul_source, rl_path, and rl_hex)"},"rul_source":{"type":"string","description":"Flat symbolic .rul program text (mutually exclusive with rul_path, rl_path, and rl_hex)"},"rl_path":{"type":"string","description":"Filesystem path to a .rl binary file such as output_rl_path from rul_link_modules (mutually exclusive with rul_path, rul_source, and rl_hex)"},"rl_hex":{"type":"string","description":"Even-length hexadecimal .rl binary image (decoded <= 512 KiB; mutually exclusive with rul_path, rul_source, and rl_path)"},"output_path":{"type":"string","description":"Output filesystem path for the standalone binary or shared library (.so / .dylib / .dll)"},"shared":{"type":"boolean","description":"When true, emits a position-independent shared library (.so / .dylib / .dll) exporting Section 5d RLFX v1 symbols"},"header_path":{"type":"string","description":"Optional output path for the generated C99/C++ header (.h); requires shared: true"},"target":{"type":"string","enum":["host","x86_64","aarch64","aarch64-macos","x86_64-windows"],"description":"Optional target architecture/OS ('host' | 'x86_64' | 'amd64' | 'aarch64' | 'arm64' | 'aarch64-macos' | 'arm64-macos' | 'aarch64-apple-darwin' | 'macos-arm64' | 'x86_64-windows' | 'win64' | 'windows-x86_64' | 'x86_64-pc-windows-msvc' | 'x86_64-pc-windows-gnu'; defaults to host OS/CPU)"}}}},"#,
        r#"{"name":"rul_trace","description":"Execute a .rul source (rul_path <= 16 MiB or rul_source) or .rl binary (rl_path / rl_hex <= 512 KiB) in White-Box Trace mode on generated SYNTHETIC sample arenas (deterministic pattern, not user data — this tool accepts no real arena data), returning deterministic per-node statistics (min, max, sum/trues, NaN/Inf count, sample values) for every SSA node.","inputSchema":{"type":"object","properties":{"rul_path":{"type":"string","description":"Filesystem path to a .rul source file (bounded <= 16 MiB; mutually exclusive with rul_source, rl_path, and rl_hex)"},"rul_source":{"type":"string","description":"Flat symbolic .rul program text (mutually exclusive with rul_path, rl_path, and rl_hex)"},"rl_path":{"type":"string","description":"Filesystem path to a .rl binary file (mutually exclusive with rul_path, rul_source, and rl_hex)"},"rl_hex":{"type":"string","description":"Even-length hexadecimal .rl binary image (decoded <= 512 KiB; mutually exclusive with rul_path, rul_source, and rl_path)"},"sample_size":{"type":"integer","description":"Optional element count override for sample arenas"}}}},"#,
        r#"{"name":"rul_cas_intrinsics","description":"List content-addressed 64-bit verified intrinsics (I64 Sort, HashJoin, bucketed GroupBy, I64/F64 segmented GroupBy, U8 SIMD Scan and FNV-1a) in rul-cas.","inputSchema":{"type":"object","properties":{}}},"#,
        r#"{"name":"rul_report_issue","description":"Confirmation-gated dual-target GitHub issue reporter routing Rul toolchain/stdlib bugs to 'rul-lang/rul' and application bugs to 'current_project'. Defaults to action='preview' (redacts secrets and home paths, computes deterministic rul-fp:<16-hex> fingerprint, checks duplicates via gh issue list, and returns a payload-bound confirm_token without writing to GitHub); action='submit' fails closed unless user_confirmed=true and confirm_token matches exactly.","inputSchema":{"type":"object","properties":{"action":{"type":"string","enum":["preview","submit"],"description":"Workflow step: 'preview' (default; never writes to GitHub) or 'submit' (requires user_confirmed=true and matching confirm_token from preview)"},"target":{"type":"string","enum":["auto","rul_upstream","current_project"],"description":"Issue destination: 'auto' (default; routes toolchain categories to rul-lang/rul and project categories to current_project), 'rul_upstream', or 'current_project'"},"repo":{"type":"string","description":"Optional explicit GitHub 'owner/name' repository override when targeting current_project"},"project_dir":{"type":"string","description":"Optional path to the active git checkout used to resolve the origin remote for current_project (defaults to '.')"},"category":{"type":"string","enum":["differential_mismatch","aot_codegen_error","linker_internal_error","roundtrip_mismatch","stdlib_bug","project_runtime_error","project_test_failure","project_logic_bug"],"description":"Issue category controlling auto-routing and upstream unverified-program triage"},"title":{"type":"string","description":"Concise issue title (<= 200 characters)"},"summary":{"type":"string","description":"Problem description and context (<= 8192 bytes)"},"expected":{"type":"string","description":"Optional expected behavior (<= 8192 bytes)"},"actual":{"type":"string","description":"Optional observed behavior (<= 8192 bytes)"},"diagnostic_or_log":{"type":"string","description":"Optional diagnostic, stdout/stderr, or log excerpt (<= 8192 bytes)"},"rul_path":{"type":"string","description":"Optional filesystem path to a .rul reproducer (<= 32768 bytes; mutually exclusive with rul_source, rl_path, and rl_hex)"},"rul_source":{"type":"string","description":"Optional flat symbolic .rul reproducer (<= 32768 bytes; mutually exclusive with rul_path, rl_path, and rl_hex)"},"rl_path":{"type":"string","description":"Optional filesystem path to a .rl binary reproducer (mutually exclusive with rul_path, rul_source, and rl_hex)"},"rl_hex":{"type":"string","description":"Optional even-length hexadecimal .rl binary reproducer (decoded <= 512 KiB; mutually exclusive with rul_path, rul_source, and rl_path)"},"confirm_token":{"type":"string","description":"Payload-bound confirmation token returned by action='preview' (required when action='submit')"},"user_confirmed":{"type":"boolean","description":"Must be true when action='submit' after the user explicitly reviewed and approved the preview"},"allow_duplicate":{"type":"boolean","description":"Optional override allowing action='submit' when an issue with the same fingerprint already exists (default false)"}},"required":["category","title","summary"]}}"#,
        r#"]}"#
    )
};

/// Tools that never write files, spawn processes, or reach the network. Fail-closed: any tool
/// name not listed here is advertised with `readOnlyHint: false`. `rul_trace`,
/// `rul_autotune_schedule`, and `rul_test_differential` are deliberately absent: they run the
/// program (Tier 0 with real file descriptors, temporary ELF files, spawned processes), so a
/// program that holds file-write capabilities can have real side effects.
fn tool_read_only_hint(tool_name: &str) -> bool {
    matches!(
        tool_name,
        "rul_isa_reference"
            | "rul_diagnose_and_repair_hint"
            | "rul_decompile_and_inspect"
            | "rul_cas_intrinsics"
    )
}

/// Builds the `tools/list` result with an `annotations.readOnlyHint` entry on every tool.
fn tools_list_json() -> String {
    let mut out = String::with_capacity(TOOLS_CATALOG_JSON.len() + 1024);
    out.push_str(r#"{"tools":["#);
    let mut rest = TOOLS_CATALOG_JSON
        .strip_prefix(r#"{"tools":["#)
        .unwrap_or_default();
    let mut first = true;
    while let Some(start) = rest.find('{') {
        let Some(tool_obj) = rest.get(start..).and_then(slice_json_object) else {
            break;
        };
        let name = extract_json_string_field(tool_obj, "name").unwrap_or_default();
        let hint = tool_read_only_hint(&name);
        let body = tool_obj.strip_suffix('}').unwrap_or(tool_obj);
        if !first {
            out.push(',');
        }
        first = false;
        let _ = write!(out, r#"{body},"annotations":{{"readOnlyHint":{hint}}}}}"#);
        rest = rest.get(start + tool_obj.len()..).unwrap_or_default();
    }
    out.push_str("]}");
    out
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

#[cfg(test)]
mod protocol_tests {
    use super::*;

    const TOOL_NAMES_READ_ONLY: [&str; 4] = [
        "rul_isa_reference",
        "rul_diagnose_and_repair_hint",
        "rul_decompile_and_inspect",
        "rul_cas_intrinsics",
    ];
    const TOOL_NAMES_SIDE_EFFECT: [&str; 8] = [
        "rul_assemble_and_verify",
        "rul_link_modules",
        "rul_lint_and_optimize",
        "rul_compile_standalone",
        "rul_report_issue",
        "rul_trace",
        "rul_test_differential",
        "rul_autotune_schedule",
    ];

    fn call(line: &str) -> String {
        handle_mcp_request(line)
    }

    fn request(id: u32, method: &str, params: &str) -> String {
        format!(r#"{{"jsonrpc":"2.0","id":{id},"method":"{method}","params":{params}}}"#)
    }

    fn modern_meta() -> String {
        format!(r#"{{"_meta":{{"{PROTOCOL_VERSION_META_KEY}":"{MODERN_PROTOCOL_VERSION}"}}}}"#)
    }

    fn result_of(resp: &str) -> &str {
        find_json_field_value_start(resp, "result")
            .and_then(slice_json_object)
            .unwrap_or_default()
    }

    fn error_of(resp: &str) -> &str {
        find_json_field_value_start(resp, "error")
            .and_then(slice_json_object)
            .unwrap_or_default()
    }

    fn negotiated(version_param: &str) -> String {
        let resp = call(&request(1, "initialize", version_param));
        extract_json_string_field(result_of(&resp), "protocolVersion").unwrap_or_default()
    }

    #[test]
    fn initialize_echoes_every_supported_legacy_version() {
        for version in LEGACY_PROTOCOL_VERSIONS {
            let got = negotiated(&format!(r#"{{"protocolVersion":"{version}"}}"#));
            assert_eq!(got, version);
        }
    }

    #[test]
    fn initialize_falls_back_to_newest_legacy_and_never_returns_modern() {
        for params in [
            r#"{"protocolVersion":"2026-07-28"}"#,
            r#"{"protocolVersion":"1999-01-01"}"#,
            r#"{"protocolVersion":""}"#,
        ] {
            let resp = call(&request(1, "initialize", params));
            assert_eq!(
                extract_json_string_field(result_of(&resp), "protocolVersion").as_deref(),
                Some("2025-11-25"),
                "params {params}"
            );
            assert!(!resp.contains(r#""protocolVersion":"2026-07-28""#));
        }
    }

    #[test]
    fn initialize_without_a_version_keeps_historical_2024_11_05() {
        for params in [r#"{}"#, r#"{"protocolVersion":7}"#] {
            assert_eq!(negotiated(params), "2024-11-05", "params {params}");
        }
        let no_params = call(r#"{"jsonrpc":"2.0","id":2,"method":"initialize"}"#);
        assert!(no_params.contains(r#""protocolVersion":"2024-11-05""#));
    }

    #[test]
    fn initialize_keeps_2024_11_05_payload_shape() {
        let resp = call(&request(
            3,
            "initialize",
            r#"{"protocolVersion":"2024-11-05"}"#,
        ));
        let result = result_of(&resp);
        assert!(result.contains(r#""protocolVersion":"2024-11-05""#));
        assert!(result.contains(r#""capabilities":{"tools":{"listChanged":false}"#));
        assert!(result.contains(r#""serverInfo":{"name":"rul-mcp""#));
        assert!(result.contains(r#""instructions":""#));
        assert!(!result.contains("resultType"));
        assert!(!result.contains("supportedVersions"));
    }

    #[test]
    fn server_discover_returns_modern_shape() {
        for params in ["{}", r#"{"_meta":{}}"#, &modern_meta()] {
            let resp = call(&request(4, "server/discover", params));
            let result = result_of(&resp);
            let versions =
                find_json_field_value_start(result, "supportedVersions").unwrap_or_default();
            assert!(
                versions.starts_with(
                    r#"["2024-11-05","2025-03-26","2025-06-18","2025-11-25","2026-07-28"]"#
                ),
                "params {params}: {versions}"
            );
            assert_eq!(
                extract_json_string_field(result, "resultType").as_deref(),
                Some("complete")
            );
            assert_eq!(
                extract_json_string_field(result, "cacheScope").as_deref(),
                Some("public")
            );
            assert!(result.contains(&format!(r#""ttlMs":{CATALOG_TTL_MS}"#)));
            let meta = find_json_field_value_start(result, "_meta")
                .and_then(slice_json_object)
                .unwrap_or_default();
            let info = find_json_field_value_start(meta, SERVER_INFO_META_KEY)
                .and_then(slice_json_object)
                .unwrap_or_default();
            assert_eq!(
                extract_json_string_field(info, "name").as_deref(),
                Some("rul-mcp")
            );
            assert_eq!(
                extract_json_string_field(info, "version").as_deref(),
                Some(env!("CARGO_PKG_VERSION"))
            );
            assert!(find_json_field_value_start(result, "serverInfo").is_none());
            assert!(find_json_field_value_start(result, "capabilities").is_some());
        }
        let no_params = call(r#"{"jsonrpc":"2.0","id":5,"method":"server/discover"}"#);
        assert!(no_params.contains(r#""resultType":"complete""#));
    }

    #[test]
    fn unsupported_meta_protocol_version_returns_32022() {
        let methods = [
            "server/discover",
            "tools/list",
            "resources/list",
            "resources/templates/list",
            "prompts/list",
            "resources/read",
            "tools/call",
        ];
        for method in methods {
            for bad in [r#""2099-01-01""#, r#""""#, "42", "null"] {
                let params = format!(
                    r#"{{"_meta":{{"{PROTOCOL_VERSION_META_KEY}":{bad}}},"uri":"rul://spec/isa-card","name":"rul_cas_intrinsics"}}"#
                );
                let resp = call(&request(6, method, &params));
                let err = error_of(&resp);
                assert!(err.contains(r#""code":-32022"#), "{method} {bad}: {resp}");
                assert!(resp.contains(r#""id":6"#));
                assert!(!resp.contains(r#""result""#));
                assert!(err.contains(r#""supported":["2024-11-05""#));
            }
        }
        let resp = call(&request(
            7,
            "server/discover",
            &format!(r#"{{"_meta":{{"{PROTOCOL_VERSION_META_KEY}":"2099-01-01"}}}}"#),
        ));
        assert!(resp.contains(r#""requested":"2099-01-01""#));
    }

    #[test]
    fn unsupported_version_echo_is_truncated() {
        let long = "x".repeat(5000);
        let params = format!(r#"{{"_meta":{{"{PROTOCOL_VERSION_META_KEY}":"{long}"}}}}"#);
        let resp = call(&request(18, "server/discover", &params));
        assert!(resp.contains(r#""code":-32022"#));
        assert!(resp.contains(&format!(r#""requested":"{}""#, "x".repeat(64))));
        assert!(!resp.contains(&"x".repeat(65)));
        let multibyte = "é".repeat(100);
        let params = format!(r#"{{"_meta":{{"{PROTOCOL_VERSION_META_KEY}":"{multibyte}"}}}}"#);
        let resp = call(&request(19, "server/discover", &params));
        assert!(resp.contains(&"é".repeat(64)));
        assert!(!resp.contains(&"é".repeat(65)));
    }

    #[test]
    fn meta_protocol_version_ignored_by_handshake_methods() {
        let params = format!(r#"{{"_meta":{{"{PROTOCOL_VERSION_META_KEY}":"2099-01-01"}}}}"#);
        assert!(call(&request(8, "ping", &params)).contains(r#""result":{}"#));
        assert!(call(&request(9, "initialize", &params)).contains(r#""result""#));
        assert!(call(&format!(
            r#"{{"jsonrpc":"2.0","method":"notifications/initialized","params":{params}}}"#
        ))
        .is_empty());
    }

    #[test]
    fn legacy_meta_version_and_modern_meta_version_are_accepted() {
        for version in LEGACY_PROTOCOL_VERSIONS {
            let params = format!(r#"{{"_meta":{{"{PROTOCOL_VERSION_META_KEY}":"{version}"}}}}"#);
            let resp = call(&request(10, "tools/list", &params));
            assert!(resp.contains(r#""tools":["#), "{version}");
            assert!(
                !resp.contains("resultType"),
                "legacy {version} stays legacy"
            );
        }
        let resp = call(&request(11, "tools/list", &modern_meta()));
        assert!(resp.contains(r#""resultType":"complete""#));
    }

    fn tool_objects(tools_json: &str) -> Vec<&str> {
        let mut out = Vec::new();
        let mut rest = tools_json.strip_prefix(r#"{"tools":["#).unwrap_or_default();
        while let Some(start) = rest.find('{') {
            let Some(obj) = rest.get(start..).and_then(slice_json_object) else {
                break;
            };
            out.push(obj);
            rest = rest.get(start + obj.len()..).unwrap_or_default();
        }
        out
    }

    fn annotation_of(tool_obj: &str) -> Option<bool> {
        let annotations =
            find_json_field_value_start(tool_obj, "annotations").and_then(slice_json_object)?;
        extract_json_bool_field(annotations, "readOnlyHint").ok()?
    }

    #[test]
    fn tools_list_annotates_all_twelve_tools_fail_closed() {
        let resp = call(&request(12, "tools/list", "{}"));
        let tools = tool_objects(result_of(&resp));
        assert_eq!(tools.len(), 12);
        let mut seen_true = Vec::new();
        let mut seen_false = Vec::new();
        let mut missing: Vec<String> = Vec::new();
        for tool in &tools {
            let name = extract_json_string_field(tool, "name").unwrap_or_default();
            assert!(find_json_field_value_start(tool, "inputSchema").is_some());
            match annotation_of(tool) {
                Some(true) => seen_true.push(name),
                Some(false) => seen_false.push(name),
                None => missing.push(name),
            }
        }
        assert!(
            missing.is_empty(),
            "tools without readOnlyHint: {missing:?}"
        );
        seen_true.sort();
        seen_false.sort();
        let mut want_true: Vec<String> = TOOL_NAMES_READ_ONLY
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        let mut want_false: Vec<String> = TOOL_NAMES_SIDE_EFFECT
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        want_true.sort();
        want_false.sort();
        assert_eq!(seen_true, want_true);
        assert_eq!(seen_false, want_false);
    }

    #[test]
    fn unknown_tool_defaults_to_not_read_only() {
        assert!(!tool_read_only_hint("rul_future_tool"));
        assert!(!tool_read_only_hint(""));
        assert!(!tool_read_only_hint("RUL_TRACE"));
        for name in TOOL_NAMES_READ_ONLY {
            assert!(tool_read_only_hint(name), "{name}");
        }
        for name in TOOL_NAMES_SIDE_EFFECT {
            assert!(!tool_read_only_hint(name), "{name}");
        }
    }

    #[test]
    fn cacheable_methods_carry_ttl_and_scope_in_both_modes() {
        let cases = [
            ("tools/list", "{}".to_string()),
            ("resources/list", "{}".to_string()),
            ("resources/templates/list", "{}".to_string()),
            ("prompts/list", "{}".to_string()),
            (
                "resources/read",
                r#"{"uri":"rul://spec/isa-card"}"#.to_string(),
            ),
            ("server/discover", "{}".to_string()),
        ];
        for (method, legacy_params) in cases {
            let resp = call(&request(13, method, &legacy_params));
            let result = result_of(&resp);
            assert!(
                result.contains(&format!(r#""ttlMs":{CATALOG_TTL_MS}"#)),
                "{method}"
            );
            let scope = extract_json_string_field(result, "cacheScope");
            assert!(
                matches!(scope.as_deref(), Some("public" | "private")),
                "{method}"
            );
            let has_result_type = find_json_field_value_start(result, "resultType").is_some();
            assert_eq!(
                has_result_type,
                method == "server/discover",
                "legacy {method}"
            );

            let modern_params = if method == "resources/read" {
                format!(
                    r#"{{"uri":"rul://spec/isa-card","_meta":{{"{PROTOCOL_VERSION_META_KEY}":"{MODERN_PROTOCOL_VERSION}"}}}}"#
                )
            } else {
                modern_meta()
            };
            let resp = call(&request(14, method, &modern_params));
            let result = result_of(&resp);
            assert_eq!(
                extract_json_string_field(result, "resultType").as_deref(),
                Some("complete"),
                "modern {method}"
            );
            assert!(
                result.contains(&format!(r#""ttlMs":{CATALOG_TTL_MS}"#)),
                "modern {method}"
            );
            assert!(find_json_field_value_start(result, "cacheScope").is_some());
        }
    }

    #[test]
    fn cache_fields_only_on_successful_results() {
        let missing = call(&request(15, "resources/read", r#"{"uri":"rul://nope"}"#));
        assert!(error_of(&missing).contains("-32002"));
        assert!(!missing.contains("ttlMs"));
        let tool_call = call(&request(
            16,
            "tools/call",
            r#"{"name":"rul_cas_intrinsics","arguments":{}}"#,
        ));
        assert!(!tool_call.contains("ttlMs"));
        let prompt = call(&request(
            17,
            "prompts/get",
            r#"{"name":"write_verified_rul_program"}"#,
        ));
        assert!(!prompt.contains("ttlMs"));
    }

    #[test]
    fn with_cache_fields_handles_empty_and_nonempty_objects() {
        assert_eq!(
            with_cache_fields("{}", false),
            format!(r#"{{"ttlMs":{CATALOG_TTL_MS},"cacheScope":"public"}}"#)
        );
        assert_eq!(
            with_cache_fields(r#"{"a":1}"#, true),
            format!(
                r#"{{"a":1,"ttlMs":{CATALOG_TTL_MS},"cacheScope":"public","resultType":"complete"}}"#
            )
        );
    }

    #[test]
    fn negotiation_helpers_cover_every_version() {
        assert_eq!(negotiate_legacy_protocol_version(None), "2024-11-05");
        assert_eq!(
            negotiate_legacy_protocol_version(Some("2026-07-28")),
            "2025-11-25"
        );
        assert!(is_supported_protocol_version("2026-07-28"));
        assert!(is_supported_protocol_version("2024-11-05"));
        assert!(!is_supported_protocol_version("2024-11-06"));
    }
}
