//! Tests for Release Candidate `v1.0.0-rc.2`: Self-Onboarding `rul-mcp` Server & Full Toolchain Parity.
//!
//! - AC-1: `test_v10_mcp_rc2_cold_start_onboarding_resources_prompts_and_isa_ref`
//! - AC-2: `test_v10_mcp_rc2_link_modules_stdlib_and_decompile_inspect`
//! - AC-3: `test_v10_mcp_rc2_differential_custom_io_and_uniform_diagnostics`

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::bytecode::{Opcode, ProofRuleKind};
use crate::mcp::{escape_json_string, RulMcpServer};
use crate::mcp_catalog::documented_opcode_count;
use crate::suite10::load_rl_file;
use crate::transpiler::assemble_rul;
use crate::verifier::{verify_module, verify_program};

static MCP_RC2_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn tmp_path(tag: &str, ext: &str) -> PathBuf {
    let seq = MCP_RC2_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "rul_v10_mcp_rc2_{tag}_{}_{seq}{ext}",
        std::process::id()
    ))
}

fn to_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        let _ = write!(out, "{b:02x}");
    }
    out
}

// ============================================================================
// Strict Zero-Dependency RFC 8259 JSON Parser for Protocol Verification
// ============================================================================

#[derive(Debug, Clone, PartialEq)]
enum JsonVal {
    Null,
    Bool(bool),
    Num(i64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(BTreeMap<String, JsonVal>),
}

impl JsonVal {
    fn as_obj(&self) -> Result<&BTreeMap<String, JsonVal>, String> {
        match self {
            Self::Obj(m) => Ok(m),
            other => Err(format!("expected JSON object, got {other:?}")),
        }
    }

    fn as_str(&self) -> Result<&str, String> {
        match self {
            Self::Str(s) => Ok(s.as_str()),
            other => Err(format!("expected JSON string, got {other:?}")),
        }
    }

    fn as_bool(&self) -> Result<bool, String> {
        match self {
            Self::Bool(b) => Ok(*b),
            other => Err(format!("expected JSON bool, got {other:?}")),
        }
    }

    fn as_i64(&self) -> Result<i64, String> {
        match self {
            Self::Num(n) => Ok(*n),
            other => Err(format!("expected JSON int, got {other:?}")),
        }
    }

    fn as_arr(&self) -> Result<&[JsonVal], String> {
        match self {
            Self::Arr(a) => Ok(a.as_slice()),
            other => Err(format!("expected JSON array, got {other:?}")),
        }
    }

    fn field(&self, key: &str) -> Result<&JsonVal, String> {
        self.as_obj()?
            .get(key)
            .ok_or_else(|| format!("missing JSON field '{key}'"))
    }
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    const fn new(src: &'a str) -> Self {
        Self {
            bytes: src.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while let Some(&b) = self.bytes.get(self.pos) {
            if matches!(b, b' ' | b'\t' | b'\n' | b'\r') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn next_byte(&mut self) -> Result<u8, String> {
        let b = self
            .bytes
            .get(self.pos)
            .copied()
            .ok_or_else(|| "unexpected EOF in JSON".to_owned())?;
        self.pos += 1;
        Ok(b)
    }

    fn parse_value(&mut self) -> Result<JsonVal, String> {
        self.skip_ws();
        let b = self
            .peek()
            .ok_or_else(|| "unexpected EOF expecting JSON value".to_owned())?;
        match b {
            b'{' => self.parse_object(),
            b'[' => self.parse_array(),
            b'"' => self.parse_string().map(JsonVal::Str),
            b't' => self.parse_lit(b"true", JsonVal::Bool(true)),
            b'f' => self.parse_lit(b"false", JsonVal::Bool(false)),
            b'n' => self.parse_lit(b"null", JsonVal::Null),
            b'-' | b'0'..=b'9' => self.parse_int(),
            other => Err(format!(
                "unexpected byte 0x{other:02x} at JSON offset {}",
                self.pos
            )),
        }
    }

    fn parse_lit(&mut self, lit: &[u8], val: JsonVal) -> Result<JsonVal, String> {
        let end = self.pos.saturating_add(lit.len());
        let slice = self
            .bytes
            .get(self.pos..end)
            .ok_or_else(|| "truncated JSON literal".to_owned())?;
        if slice != lit {
            return Err(format!("invalid JSON literal at offset {}", self.pos));
        }
        self.pos = end;
        Ok(val)
    }

    fn parse_int(&mut self) -> Result<JsonVal, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        while let Some(b) = self.peek() {
            if b.is_ascii_digit() {
                self.pos += 1;
            } else {
                break;
            }
        }
        let s = std::str::from_utf8(
            self.bytes
                .get(start..self.pos)
                .ok_or_else(|| "invalid JSON int slice".to_owned())?,
        )
        .map_err(|e| format!("utf8 error in int: {e}"))?;
        let n = s
            .parse::<i64>()
            .map_err(|e| format!("failed to parse JSON int '{s}': {e}"))?;
        Ok(JsonVal::Num(n))
    }

    fn parse_string(&mut self) -> Result<String, String> {
        if self.next_byte()? != b'"' {
            return Err("expected '\"' starting JSON string".to_owned());
        }
        let mut out = String::new();
        loop {
            let b = self.next_byte()?;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let esc = self.next_byte()?;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000C}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let hex_bytes = self
                                .bytes
                                .get(self.pos..self.pos.saturating_add(4))
                                .ok_or_else(|| "truncated \\uXXXX escape".to_owned())?;
                            self.pos += 4;
                            let hex_str = std::str::from_utf8(hex_bytes)
                                .map_err(|e| format!("bad \\u escape: {e}"))?;
                            let code = u32::from_str_radix(hex_str, 16)
                                .map_err(|e| format!("bad hex in \\u{hex_str}: {e}"))?;
                            let ch = char::from_u32(code).unwrap_or('\u{FFFD}');
                            out.push(ch);
                        }
                        other => return Err(format!("invalid JSON escape \\x{other:02x}")),
                    }
                }
                c if c < 0x20 => {
                    return Err(format!("unescaped control byte 0x{c:02x} in JSON string"));
                }
                first => {
                    if first < 0x80 {
                        out.push(char::from(first));
                    } else {
                        let start = self.pos - 1;
                        let width = if (first & 0xE0) == 0xC0 {
                            2
                        } else if (first & 0xF0) == 0xE0 {
                            3
                        } else if (first & 0xF8) == 0xF0 {
                            4
                        } else {
                            return Err(format!("invalid UTF-8 lead byte 0x{first:02x}"));
                        };
                        let end = start.saturating_add(width);
                        let slice = self
                            .bytes
                            .get(start..end)
                            .ok_or_else(|| "truncated UTF-8 sequence".to_owned())?;
                        let s = std::str::from_utf8(slice)
                            .map_err(|e| format!("invalid UTF-8 in JSON string: {e}"))?;
                        out.push_str(s);
                        self.pos = end;
                    }
                }
            }
        }
    }

    fn parse_array(&mut self) -> Result<JsonVal, String> {
        let _ = self.next_byte()?;
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonVal::Arr(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.next_byte()? {
                b',' => {}
                b']' => return Ok(JsonVal::Arr(items)),
                other => {
                    return Err(format!(
                        "expected ',' or ']' in JSON array, got 0x{other:02x}"
                    ));
                }
            }
        }
    }

    fn parse_object(&mut self) -> Result<JsonVal, String> {
        let _ = self.next_byte()?;
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonVal::Obj(map));
        }
        loop {
            self.skip_ws();
            let k = self.parse_string()?;
            self.skip_ws();
            if self.next_byte()? != b':' {
                return Err(format!("expected ':' after JSON key '{k}'"));
            }
            let v = self.parse_value()?;
            map.insert(k, v);
            self.skip_ws();
            match self.next_byte()? {
                b',' => {}
                b'}' => return Ok(JsonVal::Obj(map)),
                other => {
                    return Err(format!(
                        "expected ',' or '}}' in JSON object, got 0x{other:02x}"
                    ));
                }
            }
        }
    }
}

fn parse_json(src: &str) -> Result<JsonVal, String> {
    let mut p = JsonParser::new(src);
    let v = p.parse_value()?;
    p.skip_ws();
    if p.pos != p.bytes.len() {
        return Err(format!(
            "trailing bytes after JSON root at offset {} / {}",
            p.pos,
            p.bytes.len()
        ));
    }
    Ok(v)
}

fn mcp_call_text(
    server: &RulMcpServer,
    id: u64,
    tool_name: &str,
    arguments_json: &str,
) -> Result<(bool, String), String> {
    let req = format!(
        r#"{{"jsonrpc":"2.0","id":{id},"method":"tools/call","params":{{"name":"{tool_name}","arguments":{arguments_json}}}}}"#
    );
    let raw = server.handle_line(&req);
    let envelope = parse_json(&raw)?;
    let result = envelope.field("result")?;
    let is_error = result.field("isError")?.as_bool()?;
    let text = result
        .field("content")?
        .as_arr()?
        .first()
        .ok_or_else(|| "missing content[0] in tool response".to_owned())?
        .field("text")?
        .as_str()?
        .to_owned();
    Ok((is_error, text))
}

fn mcp_call_json(
    server: &RulMcpServer,
    id: u64,
    tool_name: &str,
    arguments_json: &str,
) -> Result<(bool, JsonVal), String> {
    let (is_error, text) = mcp_call_text(server, id, tool_name, arguments_json)?;
    let payload = parse_json(&text)?;
    Ok((is_error, payload))
}

// ============================================================================
// AC-1: Cold-Start Onboarding (`initialize`, `resources/*`, `prompts/*`, `rul_isa_reference`)
// ============================================================================

#[test]
fn test_v10_mcp_rc2_cold_start_onboarding_resources_prompts_and_isa_ref() -> Result<(), String> {
    let server = RulMcpServer::new();

    // 1. `initialize` advertises tools, resources, prompts, serverInfo, and non-empty instructions.
    let init_raw =
        server.handle_line(r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}"#);
    let init = parse_json(&init_raw)?;
    let res = init.field("result")?;
    assert_eq!(res.field("protocolVersion")?.as_str()?, "2024-11-05");
    assert_eq!(res.field("serverInfo")?.field("name")?.as_str()?, "rul-mcp");
    assert_eq!(
        res.field("serverInfo")?.field("version")?.as_str()?,
        env!("CARGO_PKG_VERSION")
    );
    let caps = res.field("capabilities")?;
    assert!(!caps.field("tools")?.field("listChanged")?.as_bool()?);
    assert!(!caps.field("resources")?.field("subscribe")?.as_bool()?);
    assert!(!caps.field("resources")?.field("listChanged")?.as_bool()?);
    assert!(!caps.field("prompts")?.field("listChanged")?.as_bool()?);
    let instructions = res.field("instructions")?.as_str()?;
    assert!(
        instructions.contains("rul_isa_reference")
            && instructions.contains("rul://spec/isa-card")
            && instructions.contains("rul_diagnose_and_repair_hint")
            && instructions.contains("rul_link_modules")
            && instructions.contains("rul_test_differential")
            && instructions.contains("rul_compile_standalone")
            && instructions.contains("rul_report_issue")
            && instructions.contains("confirm_token")
            && instructions.contains("user_confirmed"),
        "initialize instructions missing core workflow guidance: {instructions}"
    );

    // 2. `tools/list` advertises all 12 tools with valid RFC 8259 JSON schemas.
    let tools_raw = server.handle_line(r#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#);
    let tools_val = parse_json(&tools_raw)?;
    let tools = tools_val.field("result")?.field("tools")?.as_arr()?;
    assert_eq!(tools.len(), 12, "expected 12 MCP tools");
    let tool_names: Vec<&str> = tools
        .iter()
        .map(|t| t.field("name").and_then(JsonVal::as_str))
        .collect::<Result<Vec<_>, _>>()?;
    for expected in [
        "rul_isa_reference",
        "rul_assemble_and_verify",
        "rul_diagnose_and_repair_hint",
        "rul_link_modules",
        "rul_decompile_and_inspect",
        "rul_lint_and_optimize",
        "rul_test_differential",
        "rul_autotune_schedule",
        "rul_compile_standalone",
        "rul_trace",
        "rul_cas_intrinsics",
        "rul_report_issue",
    ] {
        assert!(
            tool_names.contains(&expected),
            "missing tool '{expected}' in tools/list: {tool_names:?}"
        );
    }

    // Verify `rul_report_issue` JSON Schema properties and ensure `gh_bin`/`git_bin` are NOT exposed.
    let report_tool = tools
        .iter()
        .find(|t| t.field("name").and_then(JsonVal::as_str).ok() == Some("rul_report_issue"))
        .ok_or_else(|| "missing rul_report_issue in tools/list".to_owned())?;
    let report_props = report_tool.field("inputSchema")?.field("properties")?;
    for required_prop in [
        "action",
        "target",
        "repo",
        "project_dir",
        "category",
        "title",
        "summary",
        "confirm_token",
        "user_confirmed",
        "allow_duplicate",
    ] {
        let _ = report_props.field(required_prop)?;
    }
    assert!(
        report_props.field("gh_bin").is_err(),
        "public MCP schema must not expose gh_bin"
    );
    assert!(
        report_props.field("git_bin").is_err(),
        "public MCP schema must not expose git_bin"
    );

    // Verify strict JSON Schema `enum`s in `tools/list` advertise all 17 stdlib modules.
    let expected_stdlib_enum = [
        "vec",
        "string",
        "str_buf",
        "hashmap",
        "io",
        "http",
        "sqlite",
        "sqlite_stmt",
        "group_by",
        "slab",
        "json_tape",
        "http_client",
        "ws_frame",
        "tls",
        "hex",
        "base64",
        "sha256",
    ];
    let isa_tool = tools
        .iter()
        .find(|t| t.field("name").and_then(JsonVal::as_str).ok() == Some("rul_isa_reference"))
        .ok_or_else(|| "missing rul_isa_reference in tools/list".to_owned())?;
    let isa_stdlib_enum: Vec<&str> = isa_tool
        .field("inputSchema")?
        .field("properties")?
        .field("stdlib_module")?
        .field("enum")?
        .as_arr()?
        .iter()
        .map(JsonVal::as_str)
        .collect::<Result<Vec<_>, _>>()?;
    assert_eq!(
        isa_stdlib_enum.as_slice(),
        &expected_stdlib_enum,
        "rul_isa_reference stdlib_module.enum must include all 13 stdlib modules"
    );

    let link_tool = tools
        .iter()
        .find(|t| t.field("name").and_then(JsonVal::as_str).ok() == Some("rul_link_modules"))
        .ok_or_else(|| "missing rul_link_modules in tools/list".to_owned())?;
    let link_stdlib_enum: Vec<&str> = link_tool
        .field("inputSchema")?
        .field("properties")?
        .field("stdlib")?
        .field("items")?
        .field("enum")?
        .as_arr()?
        .iter()
        .map(JsonVal::as_str)
        .collect::<Result<Vec<_>, _>>()?;
    assert_eq!(
        link_stdlib_enum.as_slice(),
        &expected_stdlib_enum,
        "rul_link_modules stdlib.items.enum must include all 13 stdlib modules"
    );

    // 3. `resources/list` & `resources/templates/list`.
    let rlist_raw = server.handle_line(r#"{"jsonrpc":"2.0","id":3,"method":"resources/list"}"#);
    let rlist = parse_json(&rlist_raw)?;
    let resources = rlist.field("result")?.field("resources")?.as_arr()?;
    assert_eq!(
        resources.len(),
        20,
        "expected 3 spec/catalog + 17 stdlib resources"
    );

    let rtpl_raw =
        server.handle_line(r#"{"jsonrpc":"2.0","id":4,"method":"resources/templates/list"}"#);
    let rtpl = parse_json(&rtpl_raw)?;
    let templates = rtpl.field("result")?.field("resourceTemplates")?.as_arr()?;
    assert!(!templates.is_empty());
    assert_eq!(
        templates
            .first()
            .ok_or_else(|| "missing template".to_owned())?
            .field("uriTemplate")?
            .as_str()?,
        "rul://stdlib/{module}"
    );

    // 4. `resources/read` `rul://spec/isa-card`: verify ALL 105/105 frozen Opcode mnemonics and ALL 13/13 ProofRuleKinds.
    let card_raw = server.handle_line(
        r#"{"jsonrpc":"2.0","id":5,"method":"resources/read","params":{"uri":"rul://spec/isa-card"}}"#,
    );
    let card_json = parse_json(&card_raw)?;
    let card_entry = card_json
        .field("result")?
        .field("contents")?
        .as_arr()?
        .first()
        .ok_or_else(|| "missing isa-card content".to_owned())?;
    assert_eq!(card_entry.field("mimeType")?.as_str()?, "text/markdown");
    let card_text = card_entry.field("text")?.as_str()?;

    let mut valid_opcodes = Vec::new();
    for byte in 0u8..=255u8 {
        if let Ok(op) = Opcode::from_u8(byte) {
            valid_opcodes.push(op);
        }
    }
    assert_eq!(valid_opcodes.len(), 105, "expected 105 frozen v1.0 opcodes");
    assert_eq!(
        documented_opcode_count(),
        105,
        "mcp_catalog OPCODE_DOCS must document all 105 opcodes"
    );
    for op in &valid_opcodes {
        let name = format!("{op:?}");
        assert!(
            card_text.contains(&name),
            "docs/rul_isa_card_v1.md missing opcode mnemonic '{name}'"
        );
    }

    let proof_rule_kinds = [
        ProofRuleKind::SliceBounds,
        ProofRuleKind::GatherIndexInBounds,
        ProofRuleKind::BlockSig,
        ProofRuleKind::LoopBound,
        ProofRuleKind::FuncSig,
        ProofRuleKind::RegionDecl,
        ProofRuleKind::RegionIndexInBounds,
        ProofRuleKind::FuncRegionEffect,
        ProofRuleKind::ConstDataSeg,
        ProofRuleKind::ConstDataInBounds,
        ProofRuleKind::BrTableSpec,
        ProofRuleKind::CallTable,
        ProofRuleKind::ChanDecl,
        ProofRuleKind::FuncProofBase,
    ];
    assert_eq!(proof_rule_kinds.len(), 14);
    for rule in proof_rule_kinds {
        let rule_name = format!("{rule:?}");
        assert!(
            card_text.contains(&rule_name),
            "docs/rul_isa_card_v1.md missing ProofRuleKind '{rule_name}'"
        );
    }
    for cap_flag in [
        "NONE",
        "NET_RING",
        "STORAGE_DMA",
        "GPU_DISPATCH",
        "DIVERGE",
        "FS_READ",
        "FS_WRITE",
        "NET",
        "CLOCK",
        "STDIO",
        "TASK",
        "FFI",
    ] {
        assert!(
            card_text.contains(cap_flag),
            "docs/rul_isa_card_v1.md missing CapabilityMask flag '{cap_flag}'"
        );
    }

    // 5. `resources/read` `rul://spec/diagnostics` and `rul://stdlib/catalog`.
    for (uri, needle) in [
        ("rul://spec/diagnostics", "RUL-E093"),
        ("rul://stdlib/catalog", "slab::alloc"),
    ] {
        let req = format!(
            r#"{{"jsonrpc":"2.0","id":6,"method":"resources/read","params":{{"uri":"{uri}"}}}}"#
        );
        let val = parse_json(&server.handle_line(&req))?;
        let text = val
            .field("result")?
            .field("contents")?
            .as_arr()?
            .first()
            .ok_or_else(|| format!("missing content for {uri}"))?
            .field("text")?
            .as_str()?;
        assert!(text.contains(needle), "resource {uri} missing '{needle}'");
    }

    // 6. All 17 embedded `rul://stdlib/*` sources assemble & verify_module!
    for name in [
        "vec",
        "string",
        "str_buf",
        "hashmap",
        "io",
        "http",
        "sqlite",
        "sqlite_stmt",
        "group_by",
        "slab",
        "json_tape",
        "http_client",
        "ws_frame",
        "tls",
        "hex",
        "base64",
        "sha256",
    ] {
        let uri = format!("rul://stdlib/{name}");
        let req = format!(
            r#"{{"jsonrpc":"2.0","id":7,"method":"resources/read","params":{{"uri":"{uri}"}}}}"#
        );
        let val = parse_json(&server.handle_line(&req))?;
        let entry = val
            .field("result")?
            .field("contents")?
            .as_arr()?
            .first()
            .ok_or_else(|| format!("missing content for {uri}"))?;
        assert_eq!(entry.field("mimeType")?.as_str()?, "text/plain");
        let src = entry.field("text")?.as_str()?;
        let prog = assemble_rul(src)
            .map_err(|e| format!("embedded stdlib '{name}' failed assemble_rul: {e}"))?;
        let _ = verify_module(&prog)
            .map_err(|d| format!("embedded stdlib '{name}' failed verify_module: {d}"))?;
    }

    // 7. Unknown resource URI returns clean JSON-RPC error.
    let bad_res_raw = server.handle_line(
        r#"{"jsonrpc":"2.0","id":8,"method":"resources/read","params":{"uri":"rul://spec/nope"}}"#,
    );
    let bad_res = parse_json(&bad_res_raw)?;
    assert_eq!(bad_res.field("error")?.field("code")?.as_i64()?, -32002);

    // 8. `prompts/list` and `prompts/get` (`write_verified_rul_program` with/without goal + unknown).
    let plist =
        parse_json(&server.handle_line(r#"{"jsonrpc":"2.0","id":9,"method":"prompts/list"}"#))?;
    let prompts = plist.field("result")?.field("prompts")?.as_arr()?;
    assert_eq!(prompts.len(), 1);
    assert_eq!(
        prompts
            .first()
            .ok_or_else(|| "missing prompt".to_owned())?
            .field("name")?
            .as_str()?,
        "write_verified_rul_program"
    );

    let pget = parse_json(&server.handle_line(
        r#"{"jsonrpc":"2.0","id":10,"method":"prompts/get","params":{"name":"write_verified_rul_program","arguments":{"goal":"Build a UTF-8 validator"}}}"#,
    ))?;
    let msg_text = pget
        .field("result")?
        .field("messages")?
        .as_arr()?
        .first()
        .ok_or_else(|| "missing prompt message".to_owned())?
        .field("content")?
        .field("text")?
        .as_str()?;
    assert!(msg_text.contains("Build a UTF-8 validator"));
    assert!(msg_text.contains("ArenaMutate"));
    assert!(msg_text.contains("rul_test_differential"));
    assert!(msg_text.contains("rul_report_issue"));

    let bad_prompt = parse_json(&server.handle_line(
        r#"{"jsonrpc":"2.0","id":11,"method":"prompts/get","params":{"name":"unknown_prompt"}}"#,
    ))?;
    assert_eq!(bad_prompt.field("error")?.field("code")?.as_i64()?, -32602);

    // 9. `rul_isa_reference` topics, case-insensitive opcodes (including all 6 previously omitted), and stdlib_module.
    let (err_def, text_def) = mcp_call_text(&server, 12, "rul_isa_reference", "{}")?;
    assert!(!err_def);
    assert!(text_def.contains("Rul (`.rul`) v1.0 Complete ISA Reference Card"));

    for (topic, expected_snippet) in [
        ("headers", "ProofRuleKind"),
        ("columnar", "ArenaMutate"),
        ("structured", "RegionNew"),
        ("ownership_dispatch", "CallIndirect"),
        ("syscalls_net", "SysEventfd"),
        ("tasks_ffi", "ChanBindEventfd"),
        ("linking", "rul_link_modules"),
        ("diagnostics", "RUL-E088"),
        ("stdlib_catalog", "vec::new_i64"),
        ("examples", "Example F"),
    ] {
        let (is_err, txt) = mcp_call_text(
            &server,
            13,
            "rul_isa_reference",
            &format!(r#"{{"topic":"{topic}"}}"#),
        )?;
        assert!(!is_err, "topic '{topic}' returned error: {txt}");
        assert!(
            txt.contains(expected_snippet),
            "topic '{topic}' missing '{expected_snippet}'"
        );
    }

    for op_query in [
        "arenamutate",
        "FilterCompact",
        "GATHER",
        "ringEnqueue",
        "syseventfd",
        "ChanBindEventfd",
        "fficall",
    ] {
        let (is_err, txt) = mcp_call_text(
            &server,
            14,
            "rul_isa_reference",
            &format!(r#"{{"opcode":"{op_query}"}}"#),
        )?;
        assert!(!is_err, "opcode '{op_query}' returned error: {txt}");
        assert!(
            txt.contains("Syntax:"),
            "opcode '{op_query}' missing Syntax"
        );
    }

    let (err_bad_op, _) =
        mcp_call_text(&server, 15, "rul_isa_reference", r#"{"opcode":"NoSuchOp"}"#)?;
    assert!(err_bad_op);

    let (err_sm_no_src, txt_sm_no_src) = mcp_call_text(
        &server,
        16,
        "rul_isa_reference",
        r#"{"stdlib_module":"vec","include_source":false}"#,
    )?;
    assert!(!err_sm_no_src);
    assert!(txt_sm_no_src.contains("vec::push_i64"));
    assert!(!txt_sm_no_src.contains("Embedded Source"));

    let (err_sm_src, txt_sm_src) = mcp_call_text(
        &server,
        17,
        "rul_isa_reference",
        r#"{"stdlib_module":"io","include_source":true}"#,
    )?;
    assert!(!err_sm_src);
    assert!(txt_sm_src.contains("Embedded Source (`stdlib/io.rul`)"));
    assert!(txt_sm_src.contains("export func io::write_all_buf"));

    // 10. Regression checks for documented ISA/proof syntax accuracy (`RegionGrow i64x1`,
    // `gather_bounds witness=<index_node_idx>`, f64-only `Min`/`Max`, and Section 2 count).
    assert!(card_text.contains("## 2. Columnar SIMD & Dataflow Opcodes (`v0.4`, 30 Opcodes)"));
    assert!(card_text.contains("RegionGrow i64x1 a=<slot> b=$delta"));
    assert!(card_text.contains("witness=<index_node_idx>"));
    assert!(card_text.contains("`Min` (`0x16`), `Max` (`0x17`): `<Op> <f64x8|f64x4|f64x1>"));

    let (rg_err, rg_txt) = mcp_call_text(
        &server,
        18,
        "rul_isa_reference",
        r#"{"opcode":"RegionGrow"}"#,
    )?;
    assert!(!rg_err && rg_txt.contains("RegionGrow i64x1"));
    for op_name in ["Min", "Max"] {
        let (mm_err, mm_txt) = mcp_call_text(
            &server,
            19,
            "rul_isa_reference",
            &format!(r#"{{"opcode":"{op_name}"}}"#),
        )?;
        assert!(!mm_err && mm_txt.contains("<f64x8|f64x4|f64x1>"));
    }

    // Live verification that the documented RegionGrow i64x1 (on u8 region), Gather with
    // witness=<index_node_idx>, and f64 Min/Max syntax all verify cleanly.
    let region_grow_u8_rul = "\
cap NONE
proof 1 rule=region_decl target=0 lo=0 hi=64 witness=u8:plain
node $n = ConstI64 i64x1 const_i64=4
node $rn = RegionNew u8x1 a=0 b=$n
node $g = RegionGrow i64x1 a=0 b=$n
output $g
";
    let (rgv_err, rgv_json) = mcp_call_json(
        &server,
        191,
        "rul_diagnose_and_repair_hint",
        &format!(
            r#"{{"rul_source":"{}"}}"#,
            escape_json_string(region_grow_u8_rul)
        ),
    )?;
    assert!(!rgv_err && rgv_json.field("status")?.as_str()? == "VERIFIED_OK");

    let gather_witness_rul = "\
cap NONE
arena 0 len=8 lane=f64x8
arena 1 len=8 lane=f64x8
proof 1 rule=gather_bounds target=0 lo=0 hi=8 witness=2
node $t = ArenaInput f64x8 tok=read(0,1) a=0 b=0
node $c = ConstF64 f64x1 const=1.0
node $idx = ArenaInput f64x8 tok=read(1,1) a=1 b=0
node $g = Gather f64x8 proof=1 a=$t b=$idx
node $s = ReduceSum f64x1 a=$g b=0
node $out = Add f64x1 a=$s b=$c
output $out
";
    let (gw_err, gw_json) = mcp_call_json(
        &server,
        192,
        "rul_diagnose_and_repair_hint",
        &format!(
            r#"{{"rul_source":"{}"}}"#,
            escape_json_string(gather_witness_rul)
        ),
    )?;
    assert!(!gw_err && gw_json.field("status")?.as_str()? == "VERIFIED_OK");

    let minmax_f64_rul = "\
cap NONE
node $a = ConstF64 f64x1 const=3.0
node $b = ConstF64 f64x1 const=5.0
node $mn = Min f64x1 a=$a b=$b
node $mx = Max f64x1 a=$mn b=$b
output $mx
";
    let (mmv_err, mmv_json) = mcp_call_json(
        &server,
        193,
        "rul_diagnose_and_repair_hint",
        &format!(
            r#"{{"rul_source":"{}"}}"#,
            escape_json_string(minmax_f64_rul)
        ),
    )?;
    assert!(!mmv_err && mmv_json.field("status")?.as_str()? == "VERIFIED_OK");

    // 11. Regression checks for non-object `"arguments": null` isolation and malformed JSON-RPC IDs.
    let null_args_resp = parse_json(&server.handle_line(
        r#"{"jsonrpc":"2.0","id":194,"method":"tools/call","params":{"name":"rul_isa_reference","arguments":null,"_meta":{"topic":"headers"}}}"#,
    ))?;
    let null_args_res = null_args_resp.field("result")?;
    assert!(!null_args_res.field("isError")?.as_bool()?);
    let null_args_txt = null_args_res
        .field("content")?
        .as_arr()?
        .first()
        .ok_or_else(|| "missing content[0]".to_string())?
        .field("text")?
        .as_str()?;
    assert!(
        null_args_txt.contains("## 2. Columnar SIMD & Dataflow Opcodes"),
        "null arguments must not leak sibling _meta.topic='headers'"
    );

    for malformed_id_req in [
        r#"{"jsonrpc":"2.0","id":bogus,"method":"ping"}"#,
        r#"{"jsonrpc":"2.0","id":[1,2],"method":"ping"}"#,
    ] {
        let resp = parse_json(&server.handle_line(malformed_id_req))?;
        assert_eq!(resp.field("id")?, &JsonVal::Null);
        assert!(resp.field("result").is_ok());
    }

    Ok(())
}

// ============================================================================
// AC-2: `rul_link_modules` (inline + embedded stdlib) & `rul_decompile_and_inspect`
// ============================================================================

#[test]
fn test_v10_mcp_rc2_link_modules_stdlib_and_decompile_inspect() -> Result<(), String> {
    let server = RulMcpServer::new();

    // 1. Link an inline entry module against embedded stdlib `vec` completely in memory.
    let vec_caller = "\
cap NONE
import region vec.meta 0
import region vec.i64_data 1
import func vec::new_i64 0
import func vec::push_i64 1
import func vec::get_i64 2
export func app::vec_demo 3
proof 1 rule=region_decl target=0 lo=4096 hi=4096 witness=i64:plain
proof 2 rule=region_decl target=1 lo=0 hi=4194304 witness=i64:plain
proof 3 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 4 rule=func_sig target=1 lo=2 hi=i64,i64 witness=i64
proof 5 rule=func_sig target=2 lo=2 hi=i64,i64 witness=i64
proof 6 rule=func_sig target=3 lo=0 hi=0 witness=i64
proof 7 rule=func_region_effect func=0 slot=0 pre=owned post=owned
proof 8 rule=func_region_effect func=0 slot=1 pre=owned post=owned
proof 9 rule=func_region_effect func=1 slot=0 pre=owned post=owned
proof 10 rule=func_region_effect func=1 slot=1 pre=owned post=owned
proof 11 rule=func_region_effect func=2 slot=0 pre=owned post=owned
proof 12 rule=func_region_effect func=2 slot=1 pre=owned post=owned
proof 13 rule=func_region_effect func=3 slot=0 pre=owned post=owned
proof 14 rule=func_region_effect func=3 slot=1 pre=owned post=owned
node $f3 = Func i64x1 a=3 b=0
node $cap = ConstI64 i64x1 const_i64=8
node $vid = Call i64x1 a=0 b=$cap c=none
node $v10 = ConstI64 i64x1 const_i64=17
node $v25 = ConstI64 i64x1 const_i64=25
node $p1 = Call i64x1 a=1 b=$vid c=$v10
node $p2 = Call i64x1 a=1 b=$vid c=$v25
node $i0 = ConstI64 i64x1 const_i64=0
node $i1 = ConstI64 i64x1 const_i64=1
node $g0 = Call i64x1 a=2 b=$vid c=$i0
node $g1 = Call i64x1 a=2 b=$vid c=$i1
node $sum = Add i64x1 a=$g0 b=$g1
node $e3 = End i64x1 a=$sum b=1
output $f3
";

    let out_rl = tmp_path("linked_vec", ".rl");
    let link_args = format!(
        r#"{{"stdlib":["vec"],"modules":["{}"],"entry":"app::vec_demo","cap":"NONE","format":"json","output_rl_path":"{}"}}"#,
        escape_json_string(vec_caller),
        escape_json_string(&out_rl.display().to_string())
    );
    let (link_err, link_json) = mcp_call_json(&server, 20, "rul_link_modules", &link_args)?;
    assert!(!link_err, "expected LINKED_OK, got: {link_json:?}");
    assert_eq!(link_json.field("status")?.as_str()?, "LINKED_OK");
    assert_eq!(link_json.field("module_count")?.as_i64()?, 2);
    assert!(link_json.field("linked_rul_included")?.as_bool()?);
    let linked_rul = link_json.field("linked_rul")?.as_str()?;

    // Verify saved .rl file loads & verifies cleanly.
    let loaded_rl = load_rl_file(&out_rl).map_err(|e| format!("load saved .rl: {e}"))?;
    let _ = verify_program(&loaded_rl).map_err(|d| format!("verify saved .rl: {d}"))?;

    // Execute linked_rul end-to-end via rul_test_differential (Tier 0 == ELF64 AOT -> 17 + 25 = 42).
    let diff_args = format!(r#"{{"rul_source":"{}"}}"#, escape_json_string(linked_rul));
    let (diff_err, diff_txt) = mcp_call_text(&server, 21, "rul_test_differential", &diff_args)?;
    assert!(!diff_err, "linked vec differential failed: {diff_txt}");
    assert!(diff_txt.contains("STATUS: DIFFERENTIAL_EQUIVALENCE_PASS"));
    assert!(
        diff_txt.contains("I64=42"),
        "expected I64=42, got: {diff_txt}"
    );

    // Compile linked_rul end-to-end via rul_compile_standalone.
    let out_elf = tmp_path("linked_vec", ".elf");
    let comp_args = format!(
        r#"{{"rul_source":"{}","output_path":"{}"}}"#,
        escape_json_string(linked_rul),
        escape_json_string(&out_elf.display().to_string())
    );
    let (comp_err, comp_txt) = mcp_call_text(&server, 22, "rul_compile_standalone", &comp_args)?;
    assert!(!comp_err, "linked vec compile failed: {comp_txt}");
    assert!(comp_txt.contains("STATUS: AOT_ELF64_COMPILED"));
    let _ = fs::remove_file(&out_elf);

    // 2. Link with embedded stdlib `string` + custom stdin via rul_test_differential (`str::parse_i64`).
    let str_caller = "\
cap NONE
export region std.io.in 0
export region std.io.out 1
import func str::parse_i64 0
export func app::parse_main 1
proof 1 rule=region_decl target=0 lo=0 hi=134217728 witness=u8:input
proof 2 rule=region_decl target=1 lo=0 hi=268435456 witness=u8:output
proof 3 rule=func_sig target=0 lo=2 hi=i64,i64 witness=i64
proof 4 rule=func_sig target=1 lo=0 hi=0 witness=i64
proof 5 rule=func_region_effect func=0 slot=0 pre=leased post=leased
proof 6 rule=func_region_effect func=1 slot=0 pre=owned post=owned
node $f1 = Func i64x1 a=1 b=0
node $z = ConstI64 i64x1 const_i64=0
node $n = RegionLen i64x1 a=0 b=0
node $l0 = RegionLease u8x1 a=0 b=0
node $val = Call i64x1 a=0 b=$z c=$n
node $u0 = RegionEndLease u8x1 a=0 b=0
node $e1 = End i64x1 a=$val b=1
output $f1
";
    let str_link_args = format!(
        r#"{{"stdlib":["string"],"modules":["{}"],"entry":"app::parse_main","format":"json"}}"#,
        escape_json_string(str_caller)
    );
    let (str_link_err, str_link_json) =
        mcp_call_json(&server, 23, "rul_link_modules", &str_link_args)?;
    assert!(
        !str_link_err,
        "stdlib string link failed: {str_link_json:?}"
    );
    let str_linked_rul = str_link_json.field("linked_rul")?.as_str()?;
    let str_diff_args = format!(
        r#"{{"rul_source":"{}","stdin_utf8":"12345"}}"#,
        escape_json_string(str_linked_rul)
    );
    let (str_diff_err, str_diff_txt) =
        mcp_call_text(&server, 24, "rul_test_differential", &str_diff_args)?;
    assert!(!str_diff_err, "stdlib string diff failed: {str_diff_txt}");
    assert!(str_diff_txt.contains("I64=12345"));

    // 3. Structured error diagnostics on `rul_link_modules`:
    // 3a. Unresolved symbol -> RUL-E074 with module_index.
    let unresolved_mod = "\
cap NONE
import func missing::fn 0
export func app::m 1
proof 1 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 2 rule=func_sig target=1 lo=0 hi=0 witness=i64
node $f1 = Func i64x1 a=1 b=0
node $r = Call i64x1 a=0 b=none c=none
node $e1 = End i64x1 a=$r b=1
output $f1
";
    let (unres_err, unres_json) = mcp_call_json(
        &server,
        25,
        "rul_link_modules",
        &format!(
            r#"{{"modules":["{}"]}}"#,
            escape_json_string(unresolved_mod)
        ),
    )?;
    assert!(unres_err);
    assert_eq!(unres_json.field("status")?.as_str()?, "error");
    assert_eq!(unres_json.field("module_index")?.as_i64()?, 0);
    assert_eq!(
        unres_json.field("diagnostic")?.field("code")?.as_str()?,
        "RUL-E074"
    );
    assert!(!unres_json
        .field("diagnostic")?
        .field("repair_hint")?
        .as_str()?
        .is_empty());

    // 3b. Capability escalation -> RUL-E072 (linking `io` which requires STDIO|DIVERGE under cap NONE).
    let cap_esc_entry = "\
cap NONE
export func app::m 0
proof 1 rule=func_sig target=0 lo=0 hi=0 witness=i64
node $f0 = Func i64x1 a=0 b=0
node $z = ConstI64 i64x1 const_i64=0
node $e0 = End i64x1 a=$z b=1
output $f0
";
    let (esc_err, esc_json) = mcp_call_json(
        &server,
        26,
        "rul_link_modules",
        &format!(
            r#"{{"stdlib":["io"],"modules":["{}"],"cap":"0x0"}}"#,
            escape_json_string(cap_esc_entry)
        ),
    )?;
    assert!(esc_err);
    assert_eq!(
        esc_json.field("diagnostic")?.field("code")?.as_str()?,
        "RUL-E072"
    );

    // 3c. Assembly syntax error in module -> RUL-E014 with module_index.
    let (asm_err, asm_json) = mcp_call_json(
        &server,
        27,
        "rul_link_modules",
        r#"{"modules":["cap NONE\nnot_a_valid_directive xyz\n"]}"#,
    )?;
    assert!(asm_err);
    assert_eq!(asm_json.field("module_index")?.as_i64()?, 0);
    assert_eq!(
        asm_json.field("diagnostic")?.field("code")?.as_str()?,
        "RUL-E014"
    );

    // 3d. Include linked_rul false explicitly honored.
    let (no_rul_err, no_rul_json) = mcp_call_json(
        &server,
        28,
        "rul_link_modules",
        &format!(
            r#"{{"modules":["{}"],"include_linked_rul":false}}"#,
            escape_json_string(cap_esc_entry)
        ),
    )?;
    assert!(!no_rul_err);
    assert!(!no_rul_json.field("linked_rul_included")?.as_bool()?);
    assert_eq!(no_rul_json.field("linked_rul")?, &JsonVal::Null);

    // 4. `rul_decompile_and_inspect`: lossless `rl_hex` decompile roundtrip preserving `graph_hash`.
    let raw_rl_bytes = loaded_rl.to_rl_bytes();
    let expected_hash = loaded_rl.compute_graph_hash();
    let rl_hex = to_hex(&raw_rl_bytes);

    let (dec_err, dec_json) = mcp_call_json(
        &server,
        29,
        "rul_decompile_and_inspect",
        &format!(r#"{{"rl_hex":"{rl_hex}","mode":"decompile","format":"json"}}"#),
    )?;
    assert!(!dec_err, "decompile failed: {dec_json:?}");
    assert_eq!(dec_json.field("status")?.as_str()?, "DECOMPILED_OK");
    assert!(dec_json.field("verified")?.as_bool()?);
    assert_eq!(
        dec_json.field("graph_hash")?.as_str()?,
        format!("{expected_hash:#018x}")
    );
    let decompiled_rul = dec_json.field("rul_source")?.as_str()?;
    let roundtrip_prog =
        assemble_rul(decompiled_rul).map_err(|e| format!("re-assemble decompiled .rul: {e}"))?;
    assert_eq!(
        roundtrip_prog.compute_graph_hash(),
        expected_hash,
        "decompile -> assemble_rul roundtrip must preserve graph_hash"
    );

    // 5. `rul_decompile_and_inspect` inspect mode from `rl_path`.
    let (insp_err, insp_txt) = mcp_call_text(
        &server,
        30,
        "rul_decompile_and_inspect",
        &format!(
            r#"{{"rl_path":"{}","mode":"inspect","format":"text"}}"#,
            escape_json_string(&out_rl.display().to_string())
        ),
    )?;
    let _ = fs::remove_file(&out_rl);
    assert!(!insp_err, "inspect failed: {insp_txt}");
    assert!(insp_txt.contains("STATUS: INSPECTED_OK"));
    assert!(insp_txt.contains("NODEFRAME_DISASSEMBLY"));

    // 6. Corrupted `.rl` hex bytes map through `diagnose_format_error` (`RUL-E001..RUL-E013`).
    // 6a. Bad magic -> RUL-E001.
    let bad_magic_hex = to_hex(&[
        0xDE, 0xAD, 0xBE, 0xEF, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0,
    ]);
    let (bm_err, bm_json) = mcp_call_json(
        &server,
        31,
        "rul_decompile_and_inspect",
        &format!(r#"{{"rl_hex":"{bad_magic_hex}","format":"json"}}"#),
    )?;
    assert!(bm_err);
    assert_eq!(bm_json.field("mode")?.as_str()?, "decompile");
    assert_eq!(bm_json.field("verify_mode")?.as_str()?, "executable");
    assert_eq!(
        bm_json.field("diagnostic")?.field("code")?.as_str()?,
        "RUL-E001"
    );

    // 6b. Corrupted graph_hash (header bytes 8..16) -> RUL-E005.
    let mut bad_hash_bytes = raw_rl_bytes.clone();
    if let Some(b) = bad_hash_bytes.get_mut(8) {
        *b ^= 0xFF;
    }
    let bad_hash_hex = to_hex(&bad_hash_bytes);
    let (bh_err, bh_json) = mcp_call_json(
        &server,
        32,
        "rul_decompile_and_inspect",
        &format!(r#"{{"rl_hex":"{bad_hash_hex}","format":"json"}}"#),
    )?;
    assert!(bh_err);
    assert_eq!(bh_json.field("mode")?.as_str()?, "decompile");
    assert_eq!(bh_json.field("verify_mode")?.as_str()?, "executable");
    assert_eq!(
        bh_json.field("diagnostic")?.field("code")?.as_str()?,
        "RUL-E005"
    );

    // 6c. Invalid hex under format="json" returns valid JSON error object; invalid verify_mode names 'verify_mode'.
    let (bad_hex_err, bad_hex_json) = mcp_call_json(
        &server,
        321,
        "rul_decompile_and_inspect",
        r#"{"rl_hex":"abc","mode":"inspect","verify_mode":"module","format":"json"}"#,
    )?;
    assert!(bad_hex_err);
    assert_eq!(bad_hex_json.field("status")?.as_str()?, "error");
    assert_eq!(bad_hex_json.field("mode")?.as_str()?, "inspect");
    assert_eq!(bad_hex_json.field("verify_mode")?.as_str()?, "module");
    assert_eq!(bad_hex_json.field("diagnostic")?, &JsonVal::Null);

    let (bad_vm_err, bad_vm_txt) = mcp_call_text(
        &server,
        322,
        "rul_decompile_and_inspect",
        r#"{"rl_hex":"00","verify_mode":"bogus"}"#,
    )?;
    assert!(
        bad_vm_err && bad_vm_txt.contains("Invalid 'verify_mode'"),
        "expected verify_mode error message, got: {bad_vm_txt}"
    );

    // 6d. Reject 0 or >1 input sources cleanly.
    let (none_err, _) = mcp_call_text(&server, 33, "rul_decompile_and_inspect", "{}")?;
    assert!(none_err);
    let (both_err, _) = mcp_call_text(
        &server,
        34,
        "rul_decompile_and_inspect",
        r#"{"rl_hex":"00","rul_source":"cap 0x0"}"#,
    )?;
    assert!(both_err);

    Ok(())
}

// ============================================================================
// AC-3: Custom `stdin`/`args` Differential Testing & Uniform `RUL-E*` Diagnostics
// ============================================================================

#[test]
fn test_v10_mcp_rc2_differential_custom_io_and_uniform_diagnostics() -> Result<(), String> {
    let server = RulMcpServer::new();

    // 1. Scalar-returning `u8:input` program with custom `stdin_utf8` ("ABC" = 65+66+67 = 198).
    let sum_bytes_rul = "\
cap 0x0
proof 1 rule=loop_bound target=0 lo=0 hi=1024 witness=0
proof 2 rule=region_decl target=0 lo=0 hi=1024 witness=u8:input
node $z = ConstI64 i64x1 const_i64=0
node $one = ConstI64 i64x1 const_i64=1
node $n = RegionLen i64x1 a=0 b=0
node $s0 = LocalSet i64x1 a=0 b=$z
node $s1 = LocalSet i64x1 a=1 b=$z
node $blk = Block i64x1 a=0 b=0
node $lp = Loop i64x1 proof=1 a=0 b=0
node $i = LocalGet i64x1 a=0 b=0
node $lt = CmpLt maskx1 a=$i b=$n
node $done = MaskNot maskx1 a=$lt b=0
node $exit = BrIf i64x1 a=$done b=1
node $b = RegionLoad u8x1 a=0 b=$i
node $bi = Cast i64x1 a=$b b=0
node $acc = LocalGet i64x1 a=1 b=0
node $acc2 = Add i64x1 a=$acc b=$bi
node $sa = LocalSet i64x1 a=1 b=$acc2
node $i2 = Add i64x1 a=$i b=$one
node $si = LocalSet i64x1 a=0 b=$i2
node $cont = Br i64x1 a=0 b=0
node $e1 = End i64x1 a=0 b=0
node $e2 = End i64x1 a=0 b=0
node $res = LocalGet i64x1 a=1 b=0
output $res
";
    let (err1, txt1) = mcp_call_text(
        &server,
        40,
        "rul_test_differential",
        &format!(
            r#"{{"rul_source":"{}","stdin_utf8":"ABC"}}"#,
            escape_json_string(sum_bytes_rul)
        ),
    )?;
    assert!(!err1, "stdin_utf8 scalar diff failed: {txt1}");
    assert!(txt1.contains("STATUS: DIFFERENTIAL_EQUIVALENCE_PASS"));
    assert!(txt1.contains("MODE: STRUCTURED_SCALAR_TIER0_VS_ELF64_AOT"));
    assert!(txt1.contains("I64=198"), "expected I64=198, got: {txt1}");
    assert!(txt1.contains("STDIN_BYTES: 3"));

    // 2. `u8:input` -> `u8:output` binary transform with `stdin_hex` (including 0x00 and 0xFF).
    let copy_io_rul = "\
cap 0x0
proof 1 rule=loop_bound target=0 lo=0 hi=1024 witness=0
proof 2 rule=region_decl target=0 lo=0 hi=1024 witness=u8:input
proof 3 rule=region_decl target=1 lo=0 hi=1024 witness=u8:output
node $z = ConstI64 i64x1 const_i64=0
node $one = ConstI64 i64x1 const_i64=1
node $n = RegionLen i64x1 a=0 b=0
node $rn = RegionNew u8x1 a=1 b=$n
node $s0 = LocalSet i64x1 a=0 b=$z
node $blk = Block i64x1 a=0 b=0
node $lp = Loop i64x1 proof=1 a=0 b=0
node $i = LocalGet i64x1 a=0 b=0
node $lt = CmpLt maskx1 a=$i b=$n
node $done = MaskNot maskx1 a=$lt b=0
node $exit = BrIf i64x1 a=$done b=1
node $b = RegionLoad u8x1 a=0 b=$i
node $st = RegionStore u8x1 a=1 b=$i c=$b
node $i2 = Add i64x1 a=$i b=$one
node $si = LocalSet i64x1 a=0 b=$i2
node $cont = Br i64x1 a=0 b=0
node $e1 = End i64x1 a=0 b=0
node $e2 = End i64x1 a=0 b=0
output $n
";
    let (err2, txt2) = mcp_call_text(
        &server,
        41,
        "rul_test_differential",
        &format!(
            r#"{{"rul_source":"{}","stdin_hex":"004869ff"}}"#,
            escape_json_string(copy_io_rul)
        ),
    )?;
    assert!(!err2, "stdin_hex u8:output diff failed: {txt2}");
    assert!(txt2.contains("STATUS: DIFFERENTIAL_EQUIVALENCE_PASS"));
    assert!(txt2.contains("STDIN_BYTES: 4"));
    assert!(txt2.contains("STDOUT_BYTES: 4"));
    assert!(txt2.contains("STDOUT_HEX_PREVIEW: 004869ff"));

    // 3. `CAP_STDIO` CLI program using `SysArgc`, `SysArgv`, `SysWrite`, and `SysExit`.
    let cli_echo_rul = "\
cap STDIO
proof 1 rule=region_decl target=0 lo=0 hi=64 witness=u8:plain
node $n64 = ConstI64 i64x1 const_i64=64
node $z = ConstI64 i64x1 const_i64=0
node $fd1 = ConstI64 i64x1 const_i64=1
node $argc = SysArgc i64x1 a=0 b=0
node $rn = RegionNew u8x1 a=0 b=$n64
node $len = SysArgv i64x1 a=$z b=0 c=$z d=$n64
node $w = SysWrite i64x1 a=$fd1 b=0 c=$z d=$len
node $ex = SysExit i64x1 a=$argc b=0
output $z
";
    let (err3, txt3) = mcp_call_text(
        &server,
        42,
        "rul_test_differential",
        &format!(
            r#"{{"rul_source":"{}","args":["hello-rul","second"]}}"#,
            escape_json_string(cli_echo_rul)
        ),
    )?;
    assert!(!err3, "CAP_STDIO args diff failed: {txt3}");
    assert!(txt3.contains("STATUS: DIFFERENTIAL_EQUIVALENCE_PASS"));
    assert!(
        txt3.contains("EXIT_CODE: 2"),
        "expected EXIT_CODE: 2, got: {txt3}"
    );
    assert!(txt3.contains("STDOUT_BYTES: 9"));
    assert!(txt3.contains("hello-rul"));

    // 4. Reject mutually exclusive `stdin_utf8` + `stdin_hex`, odd hex, and forbidden capabilities.
    let (err_mut, txt_mut) = mcp_call_text(
        &server,
        43,
        "rul_test_differential",
        &format!(
            r#"{{"rul_source":"{}","stdin_utf8":"a","stdin_hex":"61"}}"#,
            escape_json_string(sum_bytes_rul)
        ),
    )?;
    assert!(err_mut && txt_mut.contains("mutually exclusive"));

    let (err_odd, _) = mcp_call_text(
        &server,
        44,
        "rul_test_differential",
        &format!(
            r#"{{"rul_source":"{}","stdin_hex":"abc"}}"#,
            escape_json_string(sum_bytes_rul)
        ),
    )?;
    assert!(err_odd);

    for cap_name in ["FS_WRITE", "NET", "CLOCK", "FFI"] {
        let forbidden_rul =
            format!("cap {cap_name}\nnode $z = ConstI64 i64x1 const_i64=0\noutput $z\n");
        let (err_f, txt_f) = mcp_call_text(
            &server,
            45,
            "rul_test_differential",
            &format!(
                r#"{{"rul_source":"{}"}}"#,
                escape_json_string(&forbidden_rul)
            ),
        )?;
        assert!(
            err_f && txt_f.contains("DIFFERENTIAL_FORBIDDEN_CAPABILITY"),
            "expected forbidden capability error for {cap_name}, got: {txt_f}"
        );

        // Regression: adding an `arena 0` to a structured program MUST NOT bypass the forbidden capability guard.
        let forbidden_with_arena_rul = format!(
            "cap {cap_name}\narena 0 len=8 lane=f64x8\nnode $z = ConstI64 i64x1 const_i64=0\noutput $z\n"
        );
        let (err_fa, txt_fa) = mcp_call_text(
            &server,
            451,
            "rul_test_differential",
            &format!(
                r#"{{"rul_source":"{}"}}"#,
                escape_json_string(&forbidden_with_arena_rul)
            ),
        )?;
        assert!(
            err_fa && txt_fa.contains("DIFFERENTIAL_FORBIDDEN_CAPABILITY"),
            "expected forbidden capability error with arena for {cap_name}, got: {txt_fa}"
        );

        // Regression: pure columnar programs declaring forbidden capabilities MUST also be rejected.
        let forbidden_columnar_rul = format!(
            "cap {cap_name}\narena 0 len=8 lane=f64x8\nnode $a = ArenaInput f64x8 tok=read(0,1) a=0 b=0\nnode $s = ReduceSum f64x1 a=$a b=0\noutput $s\n"
        );
        let (err_fc, txt_fc) = mcp_call_text(
            &server,
            452,
            "rul_test_differential",
            &format!(
                r#"{{"rul_source":"{}"}}"#,
                escape_json_string(&forbidden_columnar_rul)
            ),
        )?;
        assert!(
            err_fc && txt_fc.contains("DIFFERENTIAL_FORBIDDEN_CAPABILITY"),
            "expected forbidden capability error on columnar program for {cap_name}, got: {txt_fc}"
        );
    }

    // Regression: arena 0 + cap FFI + FfiCall must be rejected before Tier 0 execution.
    let forbidden_ffi_arena = "\
cap FFI
arena 0 len=8 lane=f64x8
ffi 0 lib=\"libm.so.6\" sym=\"sqrt\" params=f64 ret=f64
node $x = ConstF64 f64x1 const=9.0
node $r = FfiCall f64x1 a=0 b=$x c=none d=none
output $r
";
    let (err_ffi, txt_ffi) = mcp_call_text(
        &server,
        453,
        "rul_test_differential",
        &format!(
            r#"{{"rul_source":"{}"}}"#,
            escape_json_string(forbidden_ffi_arena)
        ),
    )?;
    assert!(
        err_ffi && txt_ffi.contains("DIFFERENTIAL_FORBIDDEN_CAPABILITY"),
        "expected forbidden capability error for arena+FFI, got: {txt_ffi}"
    );

    // Regression: UTF-16 surrogate pairs in JSON strings decode to the proper 4-byte UTF-8 scalar.
    // U+1F600 (`\uD83D\uDE00`) encodes in UTF-8 as 0xF0 0x9F 0x98 0x80 (sum = 240+159+152+128 = 679).
    let (err_sur, txt_sur) = mcp_call_text(
        &server,
        454,
        "rul_test_differential",
        &format!(
            r#"{{"rul_source":"{}","stdin_utf8":"\uD83D\uDE00"}}"#,
            escape_json_string(sum_bytes_rul)
        ),
    )?;
    assert!(!err_sur, "surrogate pair stdin_utf8 diff failed: {txt_sur}");
    assert!(
        txt_sur.contains("STDIN_BYTES: 4") && txt_sur.contains("I64=679"),
        "expected 4 UTF-8 bytes summing to 679 for U+1F600, got: {txt_sur}"
    );

    // 5. Uniform structured `[RUL-E0xx] HINT: ... FIX: ...` diagnostics across all tools.
    let bad_syntax = "cap NONE\nnode $x = UnknownOpXYZ i64x1 a=0 b=0\noutput $x\n";
    let bad_verify = "cap NONE\nnode $lp = Loop i64x1 proof=0 a=0 b=0\nnode $e = End i64x1 a=0 b=0\nnode $z = ConstI64 i64x1 const_i64=0\noutput $z\n";

    for tool_name in [
        "rul_test_differential",
        "rul_autotune_schedule",
        "rul_compile_standalone",
        "rul_trace",
    ] {
        let (syn_err, syn_txt) = mcp_call_text(
            &server,
            46,
            tool_name,
            &format!(r#"{{"rul_source":"{}"}}"#, escape_json_string(bad_syntax)),
        )?;
        assert!(
            syn_err
                && syn_txt.contains("[RUL-E0")
                && syn_txt.contains("HINT:")
                && syn_txt.contains("FIX:"),
            "{tool_name} syntax error missing structured RUL-E* hint: {syn_txt}"
        );

        let (ver_err, ver_txt) = mcp_call_text(
            &server,
            47,
            tool_name,
            &format!(r#"{{"rul_source":"{}"}}"#, escape_json_string(bad_verify)),
        )?;
        assert!(
            ver_err
                && ver_txt.contains("[RUL-E033]")
                && ver_txt.contains("HINT:")
                && ver_txt.contains("FIX:"),
            "{tool_name} verify error missing structured RUL-E033 hint: {ver_txt}"
        );
    }

    Ok(())
}

// ============================================================================
// RC-3 AC-1: Zero-Copy `.rl` Binary Handoff (`rl_path`/`rl_hex`), Topic Aliases
//            & Ready-to-Paste Stdlib Caller Import Header Templates
// ============================================================================

fn extract_rul_fenced_template(doc: &str) -> Option<String> {
    let start_marker = "```rul\n";
    let start = doc.find(start_marker)? + start_marker.len();
    let tail = doc.get(start..)?;
    let end = tail.find("\n```")?;
    Some(tail.get(..end)?.to_owned())
}

#[test]
fn test_v10_mcp_rc3_rl_path_handoff_aliases_and_caller_templates() -> Result<(), String> {
    let server = RulMcpServer::new();

    // 1. Natural `topic` aliases resolve directly to the 105-opcode ISA card.
    for alias in [
        "overview",
        "quickstart",
        "intro",
        "summary",
        "all",
        "Overview",
    ] {
        let (is_err, txt) = mcp_call_text(
            &server,
            500,
            "rul_isa_reference",
            &format!(r#"{{"topic":"{alias}"}}"#),
        )?;
        assert!(!is_err, "topic alias '{alias}' returned error: {txt}");
        assert!(
            txt.contains("ArenaMutate")
                && txt.contains("FfiCall")
                && txt.contains("rul_link_modules")
                && txt.contains("rl_path"),
            "topic alias '{alias}' missing expected ISA card content"
        );
    }

    // 2. Stdlib caller import header templates in default (`include_source: false`) summaries
    //    for all caller-template stdlib modules assemble, verify_module, and link cleanly!
    let template_cases: [(&str, u32, &str); 16] = [
        ("vec", 4, "NONE"),
        ("string", 3, "NONE"),
        ("str_buf", 3, "NONE"),
        ("hashmap", 3, "NONE"),
        ("io", 3, "STDIO|DIVERGE"),
        ("sqlite", 6, "FFI|DIVERGE"),
        ("sqlite_stmt", 23, "FFI|DIVERGE"),
        ("group_by", 2, "NONE"),
        ("slab", 9, "NONE"),
        ("json_tape", 7, "NONE"),
        ("http_client", 9, "NONE"),
        ("ws_frame", 7, "NONE"),
        ("tls", 9, "FFI|DIVERGE"),
        ("hex", 4, "NONE"),
        ("base64", 5, "NONE"),
        ("sha256", 5, "NONE"),
    ];
    for (mod_name, entry_fid, cap_str) in template_cases {
        let (is_err, txt) = mcp_call_text(
            &server,
            501,
            "rul_isa_reference",
            &format!(r#"{{"stdlib_module":"{mod_name}","include_source":false}}"#),
        )?;
        assert!(!is_err, "stdlib_module '{mod_name}' failed: {txt}");
        let header = extract_rul_fenced_template(&txt).ok_or_else(|| {
            format!("stdlib_module '{mod_name}' default summary missing ```rul caller template")
        })?;
        assert!(
            header.contains("export func app::entry")
                && header.contains("rule=region_decl")
                && header.contains("rule=func_sig")
                && header.contains("rule=func_region_effect"),
            "stdlib_module '{mod_name}' caller template incomplete:\n{header}"
        );
        // Append a minimal entry Func body and link with that embedded stdlib module!
        let full_caller = format!(
            "{header}\n\
             node $f = Func i64x1 a={entry_fid} b=0\n\
             node $z = ConstI64 i64x1 const_i64=0\n\
             node $e = End i64x1 a=$z b=1\n\
             output $f\n"
        );
        let prog = assemble_rul(&full_caller)
            .map_err(|e| format!("template '{mod_name}' failed assemble_rul: {e}"))?;
        let _ = verify_module(&prog)
            .map_err(|d| format!("template '{mod_name}' failed verify_module: {d}"))?;
        let (link_err, link_val) = mcp_call_json(
            &server,
            502,
            "rul_link_modules",
            &format!(
                r#"{{"stdlib":["{mod_name}"],"modules":["{}"],"entry":"app::entry","cap":"{cap_str}","include_linked_rul":false}}"#,
                escape_json_string(&full_caller)
            ),
        )?;
        assert!(
            !link_err && link_val.field("status")?.as_str()? == "LINKED_OK",
            "template '{mod_name}' failed rul_link_modules: {link_val:?}"
        );
    }

    // 3. Multi-module stdlib link (`vec` + `string`, include_linked_rul=false, output_rl_path) ->
    //    zero-copy `rl_path` and `rl_hex` handoff to `rul_test_differential` & `rul_compile_standalone`.
    let vec_str_app = "\
cap NONE
export region std.io.in 0
export region std.io.out 1
import region vec.meta 2
import region vec.i64_data 3
import func vec::new_i64 0
import func vec::push_i64 1
import func vec::get_i64 2
import func str::parse_i64 3
import func str::fmt_i64 4
export func app::entry 5
proof 1 rule=region_decl target=0 lo=0 hi=134217728 witness=u8:input
proof 2 rule=region_decl target=1 lo=0 hi=268435456 witness=u8:output
proof 3 rule=region_decl target=2 lo=4096 hi=4096 witness=i64:plain
proof 4 rule=region_decl target=3 lo=0 hi=4194304 witness=i64:plain
proof 5 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 6 rule=func_sig target=1 lo=2 hi=i64,i64 witness=i64
proof 7 rule=func_sig target=2 lo=2 hi=i64,i64 witness=i64
proof 8 rule=func_sig target=3 lo=2 hi=i64,i64 witness=i64
proof 9 rule=func_sig target=4 lo=1 hi=i64 witness=i64
proof 10 rule=func_sig target=5 lo=0 hi=0 witness=i64
proof 11 rule=func_region_effect func=0 slot=2 pre=owned post=owned
proof 12 rule=func_region_effect func=0 slot=3 pre=owned post=owned
proof 13 rule=func_region_effect func=1 slot=2 pre=owned post=owned
proof 14 rule=func_region_effect func=1 slot=3 pre=owned post=owned
proof 15 rule=func_region_effect func=2 slot=2 pre=owned post=owned
proof 16 rule=func_region_effect func=2 slot=3 pre=owned post=owned
proof 17 rule=func_region_effect func=3 slot=0 pre=leased post=leased
proof 18 rule=func_region_effect func=4 slot=1 pre=owned post=owned
proof 19 rule=func_region_effect func=5 slot=0 pre=owned post=owned
proof 20 rule=func_region_effect func=5 slot=1 pre=owned post=owned
proof 21 rule=func_region_effect func=5 slot=2 pre=owned post=owned
proof 22 rule=func_region_effect func=5 slot=3 pre=owned post=owned
node $f5 = Func i64x1 a=5 b=0
node $z = ConstI64 i64x1 const_i64=0
node $n = RegionLen i64x1 a=0 b=0
node $l0 = RegionLease u8x1 a=0 b=0
node $parsed = Call i64x1 a=3 b=$z c=$n
node $u0 = RegionEndLease u8x1 a=0 b=0
node $cap = ConstI64 i64x1 const_i64=4
node $vid = Call i64x1 a=0 b=$cap c=none
node $ten = ConstI64 i64x1 const_i64=10
node $val = Add i64x1 a=$parsed b=$ten
node $p = Call i64x1 a=1 b=$vid c=$val
node $g = Call i64x1 a=2 b=$vid c=$z
node $fmt = Call i64x1 a=4 b=$g c=none
node $e5 = End i64x1 a=$fmt b=1
output $f5
";
    let linked_rl = tmp_path("rc3_vec_string", ".rl");
    let (link_err, link_val) = mcp_call_json(
        &server,
        510,
        "rul_link_modules",
        &format!(
            r#"{{"stdlib":["vec","string"],"modules":["{}"],"entry":"app::entry","include_linked_rul":false,"output_rl_path":"{}"}}"#,
            escape_json_string(vec_str_app),
            escape_json_string(&linked_rl.display().to_string())
        ),
    )?;
    assert!(!link_err, "vec+string link failed: {link_val:?}");
    assert_eq!(link_val.field("status")?.as_str()?, "LINKED_OK");
    assert!(!link_val.field("linked_rul_included")?.as_bool()?);
    assert_eq!(link_val.field("linked_rul")?, &JsonVal::Null);
    assert!(linked_rl.exists());

    // 3a. `rul_test_differential` via `rl_path` (with stdin_utf8="32" -> 32 + 10 = "42").
    let (diff_path_err, diff_path_txt) = mcp_call_text(
        &server,
        511,
        "rul_test_differential",
        &format!(
            r#"{{"rl_path":"{}","stdin_utf8":"32"}}"#,
            escape_json_string(&linked_rl.display().to_string())
        ),
    )?;
    assert!(
        !diff_path_err,
        "rul_test_differential(rl_path) failed: {diff_path_txt}"
    );
    assert!(
        diff_path_txt.contains("STATUS: DIFFERENTIAL_EQUIVALENCE_PASS")
            && diff_path_txt.contains(r#"STDOUT_UTF8_PREVIEW: "42""#),
        "unexpected rl_path diff output: {diff_path_txt}"
    );

    // 3b. `rul_test_differential` via `rl_hex`.
    let linked_bytes = fs::read(&linked_rl).map_err(|e| format!("read linked rl: {e}"))?;
    let linked_hex = to_hex(&linked_bytes);
    let (diff_hex_err, diff_hex_txt) = mcp_call_text(
        &server,
        512,
        "rul_test_differential",
        &format!(r#"{{"rl_hex":"{linked_hex}","stdin_utf8":"100"}}"#),
    )?;
    assert!(
        !diff_hex_err,
        "rul_test_differential(rl_hex) failed: {diff_hex_txt}"
    );
    assert!(
        diff_hex_txt.contains("STATUS: DIFFERENTIAL_EQUIVALENCE_PASS")
            && diff_hex_txt.contains(r#"STDOUT_UTF8_PREVIEW: "110""#),
        "unexpected rl_hex diff output: {diff_hex_txt}"
    );

    // 3c. `rul_compile_standalone` via `rl_path` and `rl_hex`.
    let out_elf_path = tmp_path("rc3_vec_str_path", ".elf");
    let (comp_path_err, comp_path_txt) = mcp_call_text(
        &server,
        513,
        "rul_compile_standalone",
        &format!(
            r#"{{"rl_path":"{}","output_path":"{}"}}"#,
            escape_json_string(&linked_rl.display().to_string()),
            escape_json_string(&out_elf_path.display().to_string())
        ),
    )?;
    assert!(
        !comp_path_err && comp_path_txt.contains("STATUS: AOT_ELF64_COMPILED"),
        "rul_compile_standalone(rl_path) failed: {comp_path_txt}"
    );
    assert!(out_elf_path.exists());
    let _ = fs::remove_file(&out_elf_path);

    let out_elf_hex = tmp_path("rc3_vec_str_hex", ".elf");
    let (comp_hex_err, comp_hex_txt) = mcp_call_text(
        &server,
        514,
        "rul_compile_standalone",
        &format!(
            r#"{{"rl_hex":"{linked_hex}","output_path":"{}"}}"#,
            escape_json_string(&out_elf_hex.display().to_string())
        ),
    )?;
    assert!(
        !comp_hex_err && comp_hex_txt.contains("STATUS: AOT_ELF64_COMPILED"),
        "rul_compile_standalone(rl_hex) failed: {comp_hex_txt}"
    );
    assert!(out_elf_hex.exists());
    let _ = fs::remove_file(&out_elf_hex);
    let _ = fs::remove_file(&linked_rl);

    // 4. Columnar `.rl` binary handoff (`rl_path` and `rl_hex`) to `rul_trace` & `rul_autotune_schedule`.
    let col_rul = "\
cap 0x0
arena 0 len=64 lane=f64x8
node $x = ArenaInput f64x8 fg=1 pol=simd tok=read(0,1) a=0 b=0
node $c = ConstF64 f64x1 fg=1 pol=simd const=5.0
node $m = CmpGt maskx8 fg=1 pol=simd a=$x b=$c
node $s = SelectZero f64x8 fg=1 pol=simd a=$m b=$x
node $r = ReduceSum f64x1 fg=1 pol=simd a=$s b=0
node $o = AssertContract f64x1 fg=1 pol=simd a=$r b=0
output $o
";
    let col_prog = assemble_rul(col_rul).map_err(|e| format!("col assemble: {e}"))?;
    let col_bytes = col_prog.to_rl_bytes();
    let col_hex = to_hex(&col_bytes);
    let col_rl = tmp_path("rc3_col", ".rl");
    fs::write(&col_rl, &col_bytes).map_err(|e| format!("write col rl: {e}"))?;

    for (id, args_json) in [
        (
            520,
            format!(
                r#"{{"rl_path":"{}","sample_size":32}}"#,
                escape_json_string(&col_rl.display().to_string())
            ),
        ),
        (521, format!(r#"{{"rl_hex":"{col_hex}","sample_size":32}}"#)),
    ] {
        let (tr_err, tr_txt) = mcp_call_text(&server, id, "rul_trace", &args_json)?;
        assert!(
            !tr_err && tr_txt.contains("STATUS: WHITE_BOX_TRACE_OK"),
            "rul_trace({id}) failed: {tr_txt}"
        );
        let (at_err, at_txt) =
            mcp_call_text(&server, id + 10, "rul_autotune_schedule", &args_json)?;
        assert!(
            !at_err && at_txt.contains("STATUS: AUTOTUNE_COMPLETE"),
            "rul_autotune_schedule({id}) failed: {at_txt}"
        );
    }
    let _ = fs::remove_file(&col_rl);

    // 5. Reject 0 or >= 2 input sources AND surface `RUL-E001..RUL-E013` on malformed `.rl` bytes
    //    across all 4 upgraded tools.
    let mut bad_magic_bytes = [0u8; 64];
    bad_magic_bytes[..8].copy_from_slice(b"BADMAGIC");
    let bad_rl_path = tmp_path("rc3_bad_magic", ".rl");
    fs::write(&bad_rl_path, bad_magic_bytes).map_err(|e| format!("write bad rl: {e}"))?;
    let bad_hex = to_hex(&bad_magic_bytes);

    for tool_name in [
        "rul_test_differential",
        "rul_autotune_schedule",
        "rul_compile_standalone",
        "rul_trace",
    ] {
        // 0 sources
        let (e0, t0) = mcp_call_text(&server, 540, tool_name, "{}")?;
        assert!(
            e0 && t0.contains("exactly one input source"),
            "{tool_name} 0 sources should error cleanly, got: {t0}"
        );
        // 2 sources (rul_source + rl_hex)
        let (e2, t2) = mcp_call_text(
            &server,
            541,
            tool_name,
            &format!(
                r#"{{"rul_source":"cap 0x0\nnode $a = ConstI64 i64x1 const_i64=1\noutput $a\n","rl_hex":"{col_hex}"}}"#
            ),
        )?;
        assert!(
            e2 && t2.contains("exactly one input source"),
            "{tool_name} 2 sources should error cleanly, got: {t2}"
        );
        // Malformed rl_hex -> RUL-E001 BadMagic
        let (ebh, tbh) = mcp_call_text(
            &server,
            542,
            tool_name,
            &format!(r#"{{"rl_hex":"{bad_hex}"}}"#),
        )?;
        assert!(
            ebh && tbh.contains("[RUL-E001]") && tbh.contains("HINT:") && tbh.contains("FIX:"),
            "{tool_name} malformed rl_hex must surface RUL-E001, got: {tbh}"
        );
        // Malformed rl_path -> RUL-E001 BadMagic
        let (ebp, tbp) = mcp_call_text(
            &server,
            543,
            tool_name,
            &format!(
                r#"{{"rl_path":"{}"}}"#,
                escape_json_string(&bad_rl_path.display().to_string())
            ),
        )?;
        assert!(
            ebp && tbp.contains("[RUL-E001]") && tbp.contains("HINT:") && tbp.contains("FIX:"),
            "{tool_name} malformed rl_path must surface RUL-E001, got: {tbp}"
        );
    }
    let _ = fs::remove_file(&bad_rl_path);

    Ok(())
}
