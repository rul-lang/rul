//! Regression tests for Issue #85 (`gh-85-mcp-file-paths-and-lint-optimize`):
//! - AC-1: `mcp_file_path_inputs_40_module_link_and_compact_errors`
//! - AC-2: `mcp_lint_and_optimize_all_five_advisors_and_rewrite`
//! - AC-3: `mcp_tools_list_includes_lint_and_file_paths`

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::aot::{
    detect_bulk_u8_loop, sc_analyze_unit, AotConstSeg, AotDispatchTables, AotRegionDecl,
    BulkU8LoopKind, ScProgramFlags, ScUnitScratch,
};
use crate::bytecode::{
    FfiMetadata, FuncSigInfo, Opcode, ProofEntry, ProofRuleKind, RulProgram, MAX_REGION_SLOTS,
};
use crate::mcp::{
    escape_json_string, resolve_canonical_workspace_root_with_env, RulMcpServer,
    MAX_MCP_RUL_FILE_BYTES,
};
use crate::optimizer::{estimate_bpe_tokens, lint_program};
use crate::suite10::load_rl_file;
use crate::transpiler::assemble_rul;
use crate::verifier::{verify_module, verify_program, verify_shared_library};

static MCP_PATHS_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn tmp_dir(tag: &str) -> Result<PathBuf, String> {
    let seq = MCP_PATHS_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("rul_issue85_{tag}_{}_{seq}", std::process::id()));
    fs::create_dir_all(&dir).map_err(|e| format!("create tmp dir {}: {e}", dir.display()))?;
    Ok(dir)
}

fn to_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        let _ = write!(out, "{b:02x}");
    }
    out
}

// ============================================================================
// Minimal Zero-Dependency RFC 8259 JSON Parser for MCP Test Verification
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
                            out.push(char::from_u32(code).unwrap_or('\u{FFFD}'));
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
// AC-1: File-Path Inputs, Mutual Exclusion, Bounded I/O, 40-Module Link, Compact Errors
// ============================================================================

#[test]
fn mcp_file_path_inputs_40_module_link_and_compact_errors() -> Result<(), String> {
    let dir = tmp_dir("ac1")?;
    let server = RulMcpServer::with_workspace_root(&dir);

    // 1. Simple scalar `.rul` and columnar `.rul` files on disk.
    let scalar_rul = "\
cap NONE
node $a = ConstI64 i64x1 const_i64=19
node $b = ConstI64 i64x1 const_i64=23
node $s = Add i64x1 a=$a b=$b
output $s
";
    let scalar_path = dir.join("scalar.rul");
    fs::write(&scalar_path, scalar_rul).map_err(|e| format!("write scalar.rul: {e}"))?;
    let scalar_path_esc = escape_json_string(&scalar_path.display().to_string());

    let col_rul = "\
cap NONE
arena 0 len=32 lane=f64x8
node $x = ArenaInput f64x8 fg=1 pol=simd tok=read(0,1) a=0 b=0
node $c = ConstF64 f64x1 fg=1 pol=simd const=5.0
node $m = CmpGt maskx8 fg=1 pol=simd a=$x b=$c
node $s = SelectZero f64x8 fg=1 pol=simd a=$m b=$x
node $r = ReduceSum f64x1 fg=1 pol=simd a=$s b=0
node $o = AssertContract f64x1 fg=1 pol=simd a=$r b=0
output $o
";
    let col_path = dir.join("col.rul");
    fs::write(&col_path, col_rul).map_err(|e| format!("write col.rul: {e}"))?;
    let col_path_esc = escape_json_string(&col_path.display().to_string());

    // 1a. `rul_assemble_and_verify` with `rul_path` + `output_rl_path` (omits `rl_hex` by default).
    let out_rl = dir.join("nested").join("scalar.rl");
    let out_rl_esc = escape_json_string(&out_rl.display().to_string());
    let (v_err, v_json) = mcp_call_json(
        &server,
        1,
        "rul_assemble_and_verify",
        &format!(
            r#"{{"rul_path":"{scalar_path_esc}","output_rl_path":"{out_rl_esc}","format":"json","perf_hints":true}}"#
        ),
    )?;
    assert!(!v_err, "rul_path assemble_and_verify failed: {v_json:?}");
    assert_eq!(v_json.field("status")?.as_str()?, "VERIFIED_OK");
    assert_eq!(
        v_json.field("output_rl_path")?.as_str()?,
        out_rl.display().to_string()
    );
    assert!(v_json.field("rl_hex_omitted")?.as_bool()?);
    assert!(
        v_json.field("rl_hex").is_err(),
        "rl_hex must be omitted unless include_rl_hex=true"
    );
    let hints = v_json.field("perf_hints")?;
    let advisors = hints.field("advisors")?;
    for key in [
        "dup_const_pool",
        "broken_branch_fusion",
        "register_spill_pressure",
        "scalar_byte_loop",
        "compact_rul_format",
    ] {
        let _ = advisors.field(key)?;
    }
    let loaded_rl = load_rl_file(&out_rl).map_err(|e| format!("load written .rl: {e}"))?;
    let _ = verify_program(&loaded_rl).map_err(|d| format!("verify written .rl: {d}"))?;

    // 1b. `rul_assemble_and_verify` with `include_rl_hex: true` returns exact `.rl` hex.
    let (vh_err, vh_json) = mcp_call_json(
        &server,
        2,
        "rul_assemble_and_verify",
        &format!(
            r#"{{"rul_path":"{scalar_path_esc}","output_rl_path":"{out_rl_esc}","include_rl_hex":true,"format":"json"}}"#
        ),
    )?;
    assert!(!vh_err);
    assert!(!vh_json.field("rl_hex_omitted")?.as_bool()?);
    assert_eq!(
        vh_json.field("rl_hex")?.as_str()?,
        to_hex(&loaded_rl.to_rl_bytes())
    );

    // 1c. All other single-program tools accept `rul_path`.
    let (diag_err, diag_json) = mcp_call_json(
        &server,
        3,
        "rul_diagnose_and_repair_hint",
        &format!(r#"{{"rul_path":"{scalar_path_esc}"}}"#),
    )?;
    assert!(!diag_err && diag_json.field("status")?.as_str()? == "VERIFIED_OK");

    let (diff_err, diff_txt) = mcp_call_text(
        &server,
        4,
        "rul_test_differential",
        &format!(r#"{{"rul_path":"{scalar_path_esc}"}}"#),
    )?;
    assert!(
        !diff_err
            && diff_txt.contains("STATUS: DIFFERENTIAL_EQUIVALENCE_PASS")
            && diff_txt.contains("I64=42"),
        "rul_test_differential(rul_path) failed: {diff_txt}"
    );

    let out_elf = dir.join("scalar.elf");
    let (comp_err, comp_txt) = mcp_call_text(
        &server,
        5,
        "rul_compile_standalone",
        &format!(
            r#"{{"rul_path":"{scalar_path_esc}","output_path":"{}"}}"#,
            escape_json_string(&out_elf.display().to_string())
        ),
    )?;
    assert!(
        !comp_err && comp_txt.contains("STATUS: AOT_ELF64_COMPILED") && out_elf.exists(),
        "rul_compile_standalone(rul_path) failed: {comp_txt}"
    );

    let (dec_err, dec_json) = mcp_call_json(
        &server,
        6,
        "rul_decompile_and_inspect",
        &format!(
            r#"{{"rul_path":"{scalar_path_esc}","mode":"decompile","format":"json","compact":true}}"#
        ),
    )?;
    assert!(!dec_err && dec_json.field("status")?.as_str()? == "DECOMPILED_OK");

    let (tr_err, tr_txt) = mcp_call_text(
        &server,
        7,
        "rul_trace",
        &format!(r#"{{"rul_path":"{col_path_esc}","sample_size":16}}"#),
    )?;
    assert!(!tr_err && tr_txt.contains("STATUS: WHITE_BOX_TRACE_OK"));

    let (at_err, at_txt) = mcp_call_text(
        &server,
        8,
        "rul_autotune_schedule",
        &format!(r#"{{"rul_path":"{col_path_esc}","sample_size":16}}"#),
    )?;
    assert!(!at_err && at_txt.contains("STATUS: AUTOTUNE_COMPLETE"));

    let (rep_err, rep_json) = mcp_call_json(
        &server,
        9,
        "rul_report_issue",
        &format!(
            r#"{{"action":"preview","target":"current_project","repo":"acme/demo","category":"project_logic_bug","title":"Demo rul_path","summary":"Testing rul_path reproducer","rul_path":"{scalar_path_esc}"}}"#
        ),
    )?;
    assert!(
        !rep_err && rep_json.field("status")?.as_str()? == "PREVIEW_READY",
        "rul_report_issue(rul_path) failed: {rep_json:?}"
    );

    // 2. Strict mutual exclusion across single-program tools.
    let (me1_err, me1_json) = mcp_call_json(
        &server,
        10,
        "rul_assemble_and_verify",
        &format!(
            r#"{{"rul_source":"{}","rul_path":"{scalar_path_esc}","format":"json"}}"#,
            escape_json_string(scalar_rul)
        ),
    )?;
    assert!(me1_err && me1_json.field("status")?.as_str()? == "error");

    let (me2_err, me2_json) = mcp_call_json(
        &server,
        11,
        "rul_diagnose_and_repair_hint",
        &format!(
            r#"{{"rul_source":"{}","rul_path":"{scalar_path_esc}"}}"#,
            escape_json_string(scalar_rul)
        ),
    )?;
    assert!(me2_err && me2_json.field("status")?.as_str()? == "error");

    for tool_name in [
        "rul_decompile_and_inspect",
        "rul_test_differential",
        "rul_autotune_schedule",
        "rul_compile_standalone",
        "rul_trace",
        "rul_lint_and_optimize",
    ] {
        let (me_err, me_txt) = mcp_call_text(
            &server,
            12,
            tool_name,
            &format!(r#"{{"rul_path":"{scalar_path_esc}","rl_path":"{out_rl_esc}"}}"#),
        )?;
        assert!(
            me_err && me_txt.contains("exactly one input source"),
            "{tool_name} failed to reject rul_path+rl_path: {me_txt}"
        );
    }

    let (me_rep_err, me_rep_json) = mcp_call_json(
        &server,
        13,
        "rul_report_issue",
        &format!(
            r#"{{"action":"preview","target":"current_project","repo":"acme/demo","category":"project_logic_bug","title":"Dup","summary":"Dup","rul_path":"{scalar_path_esc}","rl_path":"{out_rl_esc}"}}"#
        ),
    )?;
    assert!(
        me_rep_err && me_rep_json.field("status")?.as_str()? == "INVALID_REQUEST",
        "rul_report_issue must reject rul_path+rl_path: {me_rep_json:?}"
    );

    // 3. Bounded file I/O rejects oversized `.rul` (> 16 MiB) cleanly without OOM/panic.
    let huge_path = dir.join("oversized.rul");
    let huge_buf = vec![b'#'; MAX_MCP_RUL_FILE_BYTES + 32];
    fs::write(&huge_path, &huge_buf).map_err(|e| format!("write oversized.rul: {e}"))?;
    let huge_esc = escape_json_string(&huge_path.display().to_string());
    let (ov_err, ov_json) = mcp_call_json(
        &server,
        14,
        "rul_assemble_and_verify",
        &format!(r#"{{"rul_path":"{huge_esc}","format":"json"}}"#),
    )?;
    let _ = fs::remove_file(&huge_path);
    assert!(
        ov_err && ov_json.field("error")?.as_str()?.contains("exceeds"),
        "oversized .rul must be rejected cleanly: {ov_json:?}"
    );

    // 4. Compact `line_snippet` on a 10,000-line `.rul` file keeps error response < 500 tokens!
    let mut big_rul = String::with_capacity(10_000 * 32);
    big_rul.push_str("cap NONE\n");
    for line_i in 2..=10_000 {
        if line_i == 5000 {
            big_rul.push_str("node $broken = TotallyBogusOpcode i64x1 a=0 b=0\n");
        } else {
            let _ = writeln!(big_rul, "# padding comment line {line_i}");
        }
    }
    big_rul.push_str("node $z = ConstI64 i64x1 const_i64=0\noutput $z\n");
    let big_path = dir.join("ten_thousand_lines.rul");
    fs::write(&big_path, &big_rul).map_err(|e| format!("write 10k .rul: {e}"))?;
    let big_esc = escape_json_string(&big_path.display().to_string());

    let (big_err, big_raw_text) = mcp_call_text(
        &server,
        15,
        "rul_assemble_and_verify",
        &format!(r#"{{"rul_path":"{big_esc}","format":"json"}}"#),
    )?;
    assert!(big_err);
    let big_tokens = estimate_bpe_tokens(&big_raw_text);
    assert!(
        big_tokens < 500,
        "10,000-line error response exceeded 500 tokens (got {big_tokens}): {big_raw_text}"
    );
    let big_json = parse_json(&big_raw_text)?;
    assert_eq!(big_json.field("diagnostic")?.field("line")?.as_i64()?, 5000);
    let snippet = big_json.field("line_snippet")?.as_str()?;
    assert!(
        snippet.contains("5000 | node $broken = TotallyBogusOpcode")
            && snippet.contains("4998 |")
            && snippet.contains("5002 |"),
        "expected compact 5-line snippet around line 5000, got:\n{snippet}"
    );

    // 4b. Verify error via `rul_path` also attaches compact `line_snippet`.
    let bad_verify_rul = "\
cap NONE
node $z = ConstI64 i64x1 const_i64=0
node $lp = Loop i64x1 proof=0 a=0 b=0
node $e = End i64x1 a=0 b=0
output $z
";
    let bad_ver_path = dir.join("bad_verify.rul");
    fs::write(&bad_ver_path, bad_verify_rul).map_err(|e| format!("write bad_verify.rul: {e}"))?;
    let (bv_err, bv_json) = mcp_call_json(
        &server,
        151,
        "rul_diagnose_and_repair_hint",
        &format!(
            r#"{{"rul_path":"{}"}}"#,
            escape_json_string(&bad_ver_path.display().to_string())
        ),
    )?;
    assert!(!bv_err);
    assert_eq!(
        bv_json.field("diagnostic")?.field("code")?.as_str()?,
        "RUL-E033"
    );
    let bv_snip = bv_json.field("line_snippet")?.as_str()?;
    assert!(
        bv_snip.contains("Loop i64x1 proof=0"),
        "expected verify error line_snippet pointing to Loop, got:\n{bv_snip}"
    );

    // 5. Link 40 `.rul` modules (> 32 old cap!) via `module_paths` into a verified `.rl` executable
    //    and confirm Tier 0 == AOT produces the exact chained sum `40`.
    let mut mod_paths_json = String::from("[");
    for idx in 1..=39usize {
        let mod_src = if idx == 1 {
            "\
cap NONE
export func chain::f01 0
proof 1 rule=func_sig target=0 lo=1 hi=i64 witness=i64
node $f = Func i64x1 a=0 b=0
node $x = LocalGet i64x1 a=0 b=0
node $one = ConstI64 i64x1 const_i64=1
node $r = Add i64x1 a=$x b=$one
node $e = End i64x1 a=$r b=1
output $f
"
            .to_owned()
        } else {
            let prev = idx - 1;
            format!(
                "\
cap NONE
import func chain::f{prev:02} 0
export func chain::f{idx:02} 1
proof 1 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 2 rule=func_sig target=1 lo=1 hi=i64 witness=i64
node $f = Func i64x1 a=1 b=0
node $x = LocalGet i64x1 a=0 b=0
node $p = Call i64x1 a=0 b=$x c=none
node $one = ConstI64 i64x1 const_i64=1
node $r = Add i64x1 a=$p b=$one
node $e = End i64x1 a=$r b=1
output $f
"
            )
        };
        let p = dir.join(format!("mod_{idx:02}.rul"));
        fs::write(&p, &mod_src).map_err(|e| format!("write mod_{idx:02}.rul: {e}"))?;
        if idx > 1 {
            mod_paths_json.push(',');
        }
        mod_paths_json.push('"');
        mod_paths_json.push_str(&escape_json_string(&p.display().to_string()));
        mod_paths_json.push('"');
    }
    let entry_src = "\
cap NONE
import func chain::f39 0
export func app::entry 1
proof 1 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 2 rule=func_sig target=1 lo=0 hi=0 witness=i64
node $f = Func i64x1 a=1 b=0
node $one = ConstI64 i64x1 const_i64=1
node $r = Call i64x1 a=0 b=$one c=none
node $e = End i64x1 a=$r b=1
output $f
";
    let entry_path = dir.join("mod_40_entry.rul");
    fs::write(&entry_path, entry_src).map_err(|e| format!("write entry: {e}"))?;
    mod_paths_json.push(',');
    mod_paths_json.push('"');
    mod_paths_json.push_str(&escape_json_string(&entry_path.display().to_string()));
    mod_paths_json.push('"');
    mod_paths_json.push(']');

    let linked40_rl = dir.join("linked_40.rl");
    let linked40_esc = escape_json_string(&linked40_rl.display().to_string());
    let (l40_err, l40_json) = mcp_call_json(
        &server,
        16,
        "rul_link_modules",
        &format!(
            r#"{{"module_paths":{mod_paths_json},"entry":"app::entry","include_linked_rul":false,"output_rl_path":"{linked40_esc}"}}"#
        ),
    )?;
    assert!(!l40_err, "40-module link failed: {l40_json:?}");
    assert_eq!(l40_json.field("status")?.as_str()?, "LINKED_OK");
    assert_eq!(l40_json.field("module_count")?.as_i64()?, 40);
    assert!(linked40_rl.exists());

    let (d40_err, d40_txt) = mcp_call_text(
        &server,
        17,
        "rul_test_differential",
        &format!(r#"{{"rl_path":"{linked40_esc}"}}"#),
    )?;
    assert!(
        !d40_err
            && d40_txt.contains("STATUS: DIFFERENTIAL_EQUIVALENCE_PASS")
            && d40_txt.contains("I64=40"),
        "40-module linked differential failed: {d40_txt}"
    );

    // 6. Verify deterministic `stdlib -> module_paths -> modules` ordering AND `shared: true` via `module_paths`.
    let helper_lib = "\
cap NONE
import region vec.meta 0
import region vec.i64_data 1
import func vec::new_i64 0
import func vec::push_i64 1
import func vec::get_i64 2
export func helper::make_val 3
proof 1 rule=region_decl target=0 lo=4096 hi=4096 witness=i64:plain
proof 2 rule=region_decl target=1 lo=0 hi=4194304 witness=i64:plain
proof 3 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 4 rule=func_sig target=1 lo=2 hi=i64,i64 witness=i64
proof 5 rule=func_sig target=2 lo=2 hi=i64,i64 witness=i64
proof 6 rule=func_sig target=3 lo=1 hi=i64 witness=i64
proof 7 rule=func_region_effect func=0 slot=0 pre=owned post=owned
proof 8 rule=func_region_effect func=0 slot=1 pre=owned post=owned
proof 9 rule=func_region_effect func=1 slot=0 pre=owned post=owned
proof 10 rule=func_region_effect func=1 slot=1 pre=owned post=owned
proof 11 rule=func_region_effect func=2 slot=0 pre=owned post=owned
proof 12 rule=func_region_effect func=2 slot=1 pre=owned post=owned
proof 13 rule=func_region_effect func=3 slot=0 pre=owned post=owned
proof 14 rule=func_region_effect func=3 slot=1 pre=owned post=owned
node $f = Func i64x1 a=3 b=0
node $x = LocalGet i64x1 a=0 b=0
node $cap = ConstI64 i64x1 const_i64=4
node $vid = Call i64x1 a=0 b=$cap c=none
node $p = Call i64x1 a=1 b=$vid c=$x
node $z = ConstI64 i64x1 const_i64=0
node $g = Call i64x1 a=2 b=$vid c=$z
node $e = End i64x1 a=$g b=1
output $f
";
    let helper_path = dir.join("helper_vec.rul");
    fs::write(&helper_path, helper_lib).map_err(|e| format!("write helper: {e}"))?;
    let inline_entry = "\
cap NONE
import region vec.meta 0
import region vec.i64_data 1
import func helper::make_val 0
export func app::run 1
proof 1 rule=region_decl target=0 lo=4096 hi=4096 witness=i64:plain
proof 2 rule=region_decl target=1 lo=0 hi=4194304 witness=i64:plain
proof 3 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 4 rule=func_sig target=1 lo=0 hi=0 witness=i64
proof 5 rule=func_region_effect func=0 slot=0 pre=owned post=owned
proof 6 rule=func_region_effect func=0 slot=1 pre=owned post=owned
proof 7 rule=func_region_effect func=1 slot=0 pre=owned post=owned
proof 8 rule=func_region_effect func=1 slot=1 pre=owned post=owned
node $f = Func i64x1 a=1 b=0
node $v = ConstI64 i64x1 const_i64=77
node $r = Call i64x1 a=0 b=$v c=none
node $e = End i64x1 a=$r b=1
output $f
";
    let combo_rl = dir.join("combo.rl");
    let (cmb_err, cmb_json) = mcp_call_json(
        &server,
        18,
        "rul_link_modules",
        &format!(
            r#"{{"stdlib":["vec"],"module_paths":["{}"],"modules":["{}"],"entry":"app::run","include_linked_rul":false,"output_rl_path":"{}"}}"#,
            escape_json_string(&helper_path.display().to_string()),
            escape_json_string(inline_entry),
            escape_json_string(&combo_rl.display().to_string())
        ),
    )?;
    assert!(
        !cmb_err,
        "combo stdlib+module_paths+modules link failed: {cmb_json:?}"
    );
    assert_eq!(cmb_json.field("module_count")?.as_i64()?, 3);

    let (dcmb_err, dcmb_txt) = mcp_call_text(
        &server,
        19,
        "rul_test_differential",
        &format!(
            r#"{{"rl_path":"{}"}}"#,
            escape_json_string(&combo_rl.display().to_string())
        ),
    )?;
    assert!(!dcmb_err && dcmb_txt.contains("I64=77"));

    // 6b. `rul_link_modules` with `shared: true` via `module_paths`.
    let shared_lib_mod = "\
cap NONE
export func slib::inc 0
proof 1 rule=func_sig target=0 lo=1 hi=i64 witness=i64
node $f = Func i64x1 a=0 b=0
node $x = LocalGet i64x1 a=0 b=0
node $one = ConstI64 i64x1 const_i64=1
node $r = Add i64x1 a=$x b=$one
node $e = End i64x1 a=$r b=1
output $f
";
    let shared_api_mod = "\
cap NONE
import func slib::inc 0
c_export 0 func=1 sym=\"api_inc2\" params=i64 ret=i64
proof 1 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 2 rule=func_sig target=1 lo=1 hi=i64 witness=i64
node $f = Func i64x1 a=1 b=0
node $x = LocalGet i64x1 a=0 b=0
node $a = Call i64x1 a=0 b=$x c=none
node $b = Call i64x1 a=0 b=$a c=none
node $e = End i64x1 a=$b b=1
output $f
";
    let slib_p = dir.join("slib.rul");
    let sapi_p = dir.join("sapi.rul");
    let slink_rl = dir.join("shared_linked.rl");
    fs::write(&slib_p, shared_lib_mod).map_err(|e| format!("write slib: {e}"))?;
    fs::write(&sapi_p, shared_api_mod).map_err(|e| format!("write sapi: {e}"))?;
    let (shl_err, shl_json) = mcp_call_json(
        &server,
        20,
        "rul_link_modules",
        &format!(
            r#"{{"module_paths":["{}","{}"],"shared":true,"include_linked_rul":false,"output_rl_path":"{}"}}"#,
            escape_json_string(&slib_p.display().to_string()),
            escape_json_string(&sapi_p.display().to_string()),
            escape_json_string(&slink_rl.display().to_string())
        ),
    )?;
    assert!(!shl_err, "shared module_paths link failed: {shl_json:?}");
    assert_eq!(shl_json.field("status")?.as_str()?, "LINKED_OK");
    let slink_prog = load_rl_file(&slink_rl).map_err(|e| format!("load shared linked .rl: {e}"))?;
    let _ =
        verify_shared_library(&slink_prog).map_err(|d| format!("verify shared linked .rl: {d}"))?;

    let _ = fs::remove_dir_all(&dir);
    Ok(())
}

// ============================================================================
// AC-2: `rul_lint_and_optimize` — All 5 Advisors, < 5ms (< 2ms single mod), Rewrite + Tier0==AOT
// ============================================================================

#[test]
fn mcp_lint_and_optimize_all_five_advisors_and_rewrite() -> Result<(), String> {
    let dir = tmp_dir("ac2")?;
    let server = RulMcpServer::with_workspace_root(&dir);

    // Verified executable combining ALL 5 lint categories:
    // - Func 0 (`helper::leaf_pressure`): leaf function with 11 live GPR locals (> 10 budget),
    //   duplicate ConstI64/ConstF64, dead pure SSA nodes, and broken branch fusion (CmpLt separated
    //   from If by pure ConstI64).
    // - Func 1 (`app::main`): calls Func 0 (Call barrier) with 8 live GPR locals (> 6 budget,
    //   several loop-carried) and contains BOTH a scalar u8x1 byte-copy loop and a u8x1 byte-compare loop.
    let rich_rul = "\
cap NONE
export func helper::leaf_pressure 0
export func app::main 1
proof 1 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 2 rule=func_sig target=1 lo=0 hi=0 witness=i64
proof 3 rule=region_decl target=0 lo=0 hi=256 witness=u8:plain
proof 4 rule=region_decl target=1 lo=0 hi=256 witness=u8:plain
proof 5 rule=func_region_effect func=1 slot=0 pre=owned post=owned
proof 6 rule=func_region_effect func=1 slot=1 pre=owned post=owned
proof 7 rule=loop_bound target=0 lo=0 hi=64 witness=0
node $f0 = Func i64x1 a=0 b=0
node $p0 = LocalGet i64x1 a=0 b=0
node $c1a = ConstI64 i64x1 const_i64=1
node $c1b = ConstI64 i64x1 const_i64=1
node $c1c = ConstI64 i64x1 const_i64=1
node $cf1 = ConstF64 f64x1 const=2.5
node $cf2 = ConstF64 f64x1 const=2.5
node $dead_f = Add f64x1 a=$cf1 b=$cf2
node $dead_i = Add i64x1 a=$c1a b=$c1b
node $ls1 = LocalSet i64x1 a=1 b=$c1a
node $ls2 = LocalSet i64x1 a=2 b=$c1b
node $ls3 = LocalSet i64x1 a=3 b=$c1c
node $ls4 = LocalSet i64x1 a=4 b=$c1a
node $ls5 = LocalSet i64x1 a=5 b=$c1b
node $ls6 = LocalSet i64x1 a=6 b=$c1c
node $ls7 = LocalSet i64x1 a=7 b=$c1a
node $ls8 = LocalSet i64x1 a=8 b=$c1b
node $ls9 = LocalSet i64x1 a=9 b=$c1c
node $ls10 = LocalSet i64x1 a=10 b=$c1a
node $g1 = LocalGet i64x1 a=1 b=0
node $g2 = LocalGet i64x1 a=2 b=0
node $g3 = LocalGet i64x1 a=3 b=0
node $g4 = LocalGet i64x1 a=4 b=0
node $g5 = LocalGet i64x1 a=5 b=0
node $g6 = LocalGet i64x1 a=6 b=0
node $g7 = LocalGet i64x1 a=7 b=0
node $g8 = LocalGet i64x1 a=8 b=0
node $g9 = LocalGet i64x1 a=9 b=0
node $g10 = LocalGet i64x1 a=10 b=0
node $s1 = Add i64x1 a=$g1 b=$g2
node $s2 = Add i64x1 a=$s1 b=$g3
node $s3 = Add i64x1 a=$s2 b=$g4
node $s4 = Add i64x1 a=$s3 b=$g5
node $s5 = Add i64x1 a=$s4 b=$g6
node $s6 = Add i64x1 a=$s5 b=$g7
node $s7 = Add i64x1 a=$s6 b=$g8
node $s8 = Add i64x1 a=$s7 b=$g9
node $s9 = Add i64x1 a=$s8 b=$g10
node $sum = Add i64x1 a=$s9 b=$p0
node $ten = ConstI64 i64x1 const_i64=10
node $cmp = CmpLt maskx1 a=$p0 b=$ten
node $sep = ConstI64 i64x1 const_i64=5
node $if0 = If i64x1 a=$cmp b=0
node $bump = Add i64x1 a=$sum b=$sep
node $set0 = LocalSet i64x1 a=1 b=$bump
node $eif0 = End i64x1 a=0 b=0
node $ret0 = LocalGet i64x1 a=1 b=0
node $res0 = Add i64x1 a=$ret0 b=$sum
node $ef0 = End i64x1 a=$res0 b=1
node $f1 = Func i64x1 a=1 b=0
node $n16 = ConstI64 i64x1 const_i64=16
node $n16_dup = ConstI64 i64x1 const_i64=16
node $rn0 = RegionNew u8x1 a=0 b=$n16
node $rn1 = RegionNew u8x1 a=1 b=$n16_dup
node $z = ConstI64 i64x1 const_i64=0
node $one = ConstI64 i64x1 const_i64=1
node $c65 = ConstI64 i64x1 const_i64=65
node $b65 = Cast u8x1 a=$c65 b=0
node $st_init = RegionStore u8x1 a=0 b=$z c=$b65
node $m0 = LocalSet i64x1 a=0 b=$z
node $m1 = LocalSet i64x1 a=1 b=$n16
node $m2 = LocalSet i64x1 a=2 b=$z
node $m3 = LocalSet i64x1 a=3 b=$one
node $m4 = LocalSet i64x1 a=4 b=$z
node $m5 = LocalSet i64x1 a=5 b=$one
node $m6 = LocalSet i64x1 a=6 b=$z
node $m7 = LocalSet i64x1 a=7 b=$one
node $blk1 = Block i64x1 a=0 b=0
node $lp1 = Loop i64x1 proof=7 a=0 b=0
node $i1 = LocalGet i64x1 a=0 b=0
node $lim1 = LocalGet i64x1 a=1 b=0
node $lt1 = CmpLt maskx1 a=$i1 b=$lim1
node $not1 = MaskNot maskx1 a=$lt1 b=0
node $t2 = LocalGet i64x1 a=2 b=0
node $br1 = BrIf i64x1 a=$not1 b=1
node $byte1 = RegionLoad u8x1 a=0 b=$i1
node $w1 = RegionStore u8x1 a=1 b=$i1 c=$byte1
node $t3 = LocalGet i64x1 a=3 b=0
node $t4 = LocalGet i64x1 a=4 b=0
node $t5 = LocalGet i64x1 a=5 b=0
node $t6 = LocalGet i64x1 a=6 b=0
node $t7 = LocalGet i64x1 a=7 b=0
node $acc_a = Add i64x1 a=$t2 b=$t3
node $acc_b = Add i64x1 a=$t4 b=$t5
node $acc_c = Add i64x1 a=$t6 b=$t7
node $set2 = LocalSet i64x1 a=2 b=$acc_a
node $set4 = LocalSet i64x1 a=4 b=$acc_b
node $set6 = LocalSet i64x1 a=6 b=$acc_c
node $next1 = Add i64x1 a=$i1 b=$one
node $seti1 = LocalSet i64x1 a=0 b=$next1
node $cont1 = Br i64x1 a=0 b=0
node $elp1 = End i64x1 a=0 b=0
node $eblk1 = End i64x1 a=0 b=0
node $rst_i = LocalSet i64x1 a=0 b=$z
node $blk2 = Block i64x1 a=0 b=0
node $lp2 = Loop i64x1 proof=7 a=0 b=0
node $i2 = LocalGet i64x1 a=0 b=0
node $lim2 = LocalGet i64x1 a=1 b=0
node $lt2 = CmpLt maskx1 a=$i2 b=$lim2
node $not2 = MaskNot maskx1 a=$lt2 b=0
node $br2 = BrIf i64x1 a=$not2 b=1
node $la = RegionLoad u8x1 a=0 b=$i2
node $lb = RegionLoad u8x1 a=1 b=$i2
node $eq = CmpEq maskx1 a=$la b=$lb
node $neq = MaskNot maskx1 a=$eq b=0
node $if_eq = If i64x1 a=$neq b=0
node $exit_eq = Br i64x1 a=2 b=0
node $eif_eq = End i64x1 a=0 b=0
node $next2 = Add i64x1 a=$i2 b=$one
node $seti2 = LocalSet i64x1 a=0 b=$next2
node $cont2 = Br i64x1 a=0 b=0
node $elp2 = End i64x1 a=0 b=0
node $eblk2 = End i64x1 a=0 b=0
node $call_arg = LocalGet i64x1 a=2 b=0
node $called = Call i64x1 a=0 b=$call_arg c=none
node $g4_end = LocalGet i64x1 a=4 b=0
node $g6_end = LocalGet i64x1 a=6 b=0
node $tot1 = Add i64x1 a=$called b=$g4_end
node $tot2 = Add i64x1 a=$tot1 b=$g6_end
node $ef1 = End i64x1 a=$tot2 b=1
output $f1
";

    let rich_path = dir.join("rich_input.rul");
    fs::write(&rich_path, rich_rul).map_err(|e| format!("write rich_input.rul: {e}"))?;
    let rich_esc = escape_json_string(&rich_path.display().to_string());

    // 1. Run unoptimized baseline via `rul_test_differential` to capture expected result.
    let (base_err, base_diff) = mcp_call_text(
        &server,
        100,
        "rul_test_differential",
        &format!(r#"{{"rul_path":"{rich_esc}"}}"#),
    )?;
    assert!(
        !base_err && base_diff.contains("STATUS: DIFFERENTIAL_EQUIVALENCE_PASS"),
        "baseline differential failed: {base_diff}"
    );
    let expected_output_line = base_diff
        .lines()
        .find(|l| l.starts_with("OUTPUT:"))
        .ok_or_else(|| format!("missing OUTPUT line in baseline diff: {base_diff}"))?
        .to_owned();

    // 2. Run `rul_lint_and_optimize` with BOTH `output_rl_path` and `output_rul_path` (default Compact `.rul`).
    let opt_rl_path = dir.join("rich_opt.rl");
    let opt_rul_path = dir.join("rich_opt.compact.rul");
    let (lint_err, lint_json) = mcp_call_json(
        &server,
        101,
        "rul_lint_and_optimize",
        &format!(
            r#"{{"rul_path":"{rich_esc}","mode":"executable","output_rl_path":"{}","output_rul_path":"{}"}}"#,
            escape_json_string(&opt_rl_path.display().to_string()),
            escape_json_string(&opt_rul_path.display().to_string())
        ),
    )?;
    assert!(!lint_err, "rul_lint_and_optimize failed: {lint_json:?}");
    assert_eq!(lint_json.field("status")?.as_str()?, "LINT_OK");
    assert_eq!(lint_json.field("mode")?.as_str()?, "executable");

    // Latency budget: < 5 ms (5,000,000 ns) even on multi-function module.
    let lint_ns = lint_json.field("lint_ns")?.as_i64()?;
    assert!(
        lint_ns < 5_000_000,
        "lint_program exceeded 5 ms budget: {lint_ns} ns"
    );

    let advisors = lint_json.field("advisors")?;

    // Advisor 1: `dup_const_pool`
    let dup = advisors.field("dup_const_pool")?;
    assert!(
        dup.field("total_dup_const_i64")?.as_i64()? >= 3,
        "expected >= 3 dup ConstI64, got: {dup:?}"
    );
    assert!(
        dup.field("total_dead_pure_nodes")?.as_i64()? >= 2,
        "expected >= 2 dead pure nodes, got: {dup:?}"
    );
    assert!(!dup.field("functions")?.as_arr()?.is_empty());

    // Advisor 2: `broken_branch_fusion`
    let bbf = advisors.field("broken_branch_fusion")?;
    assert!(
        bbf.field("finding_count")?.as_i64()? >= 2,
        "expected >= 2 broken branch fusion sites (If + BrIf), got: {bbf:?}"
    );
    assert!(
        bbf.field("auto_fixable_count")?.as_i64()? >= 2,
        "expected >= 2 auto-fixable branch fusion sites, got: {bbf:?}"
    );

    // Advisor 3: `register_spill_pressure`
    let rsp = advisors.field("register_spill_pressure")?;
    assert_eq!(rsp.field("aot_callee_saved_gprs")?.as_i64()?, 6);
    assert_eq!(rsp.field("aot_total_gprs")?.as_i64()?, 10);
    let rsp_funcs = rsp.field("functions")?.as_arr()?;
    assert_eq!(
        rsp_funcs.len(),
        2,
        "expected both leaf (>10) and call-barrier (>6) functions flagged: {rsp_funcs:?}"
    );
    let f0_spill = rsp_funcs
        .iter()
        .find(|f| f.field("func_id").and_then(JsonVal::as_i64).ok() == Some(0))
        .ok_or_else(|| "missing func 0 in register_spill_pressure".to_owned())?;
    assert_eq!(f0_spill.field("gpr_home_budget")?.as_i64()?, 10);
    assert!(!f0_spill.field("has_call_or_syscall")?.as_bool()?);
    let f1_spill = rsp_funcs
        .iter()
        .find(|f| f.field("func_id").and_then(JsonVal::as_i64).ok() == Some(1))
        .ok_or_else(|| "missing func 1 in register_spill_pressure".to_owned())?;
    assert_eq!(f1_spill.field("gpr_home_budget")?.as_i64()?, 6);
    assert!(f1_spill.field("has_call_or_syscall")?.as_bool()?);
    assert!(!f1_spill.field("hot_loop_slots")?.as_arr()?.is_empty());

    // Advisor 4: `scalar_byte_loop`
    let sbl = advisors.field("scalar_byte_loop")?;
    let sbl_loops = sbl.field("loops")?.as_arr()?;
    assert_eq!(
        sbl_loops.len(),
        2,
        "expected both byte_copy and byte_compare loops detected: {sbl_loops:?}"
    );
    let copy_loop = sbl_loops
        .iter()
        .find(|l| l.field("pattern").and_then(JsonVal::as_str).ok() == Some("byte_copy"))
        .ok_or_else(|| format!("missing byte_copy loop in {sbl_loops:?}"))?;
    assert!(
        !copy_loop.field("aot_bulk_fast_path_eligible")?.as_bool()?,
        "rich_rul Loop 1 has 3 extra LocalSet mutations and must NOT be marked AOT bulk-eligible: {copy_loop:?}"
    );
    let eq_loop = sbl_loops
        .iter()
        .find(|l| l.field("pattern").and_then(JsonVal::as_str).ok() == Some("byte_compare"))
        .ok_or_else(|| format!("missing byte_compare loop in {sbl_loops:?}"))?;
    assert!(
        eq_loop.field("aot_bulk_fast_path_eligible")?.as_bool()?,
        "rich_rul Loop 2 is a canonical bulk-eq loop and MUST be marked AOT bulk-eligible: {eq_loop:?}"
    );

    // Advisor 5: `compact_rul_format`
    let crf = advisors.field("compact_rul_format")?;
    assert!(crf.field("char_savings")?.as_i64()? > 0);
    assert!(crf.field("token_savings")?.as_i64()? > 0);
    assert!(crf.field("token_savings_pct")?.as_i64()? > 0);

    // Rewrite verification
    let rw = lint_json.field("rewrite")?;
    assert!(rw.field("applied")?.as_bool()?);
    assert!(rw.field("emit_compact_rul")?.as_bool()?);
    assert!(rw.field("optimized_nodes")?.as_i64()? < rw.field("original_nodes")?.as_i64()?);
    assert!(rw.field("pooled_constants")?.as_i64()? >= 3);
    assert!(rw.field("eliminated_dead_nodes")?.as_i64()? >= 2);
    assert!(rw.field("sunk_branch_cmps")?.as_i64()? >= 2);

    // Verify optimized `.rl` and Compact `.rul` match hashes and preserve exact Tier 0 == AOT output!
    let opt_rl_prog = load_rl_file(&opt_rl_path).map_err(|e| format!("load opt .rl: {e}"))?;
    let _ = verify_program(&opt_rl_prog).map_err(|d| format!("verify opt .rl: {d}"))?;
    let opt_rul_text =
        fs::read_to_string(&opt_rul_path).map_err(|e| format!("read opt compact .rul: {e}"))?;
    assert!(
        opt_rul_text.len() < rich_rul.len(),
        "compact optimized .rul ({} B) should be smaller than original ({} B)",
        opt_rul_text.len(),
        rich_rul.len()
    );
    let reassembled =
        assemble_rul(&opt_rul_text).map_err(|e| format!("reassemble compact .rul: {e}"))?;
    assert_eq!(
        reassembled.compute_graph_hash(),
        opt_rl_prog.compute_graph_hash(),
        "output_rul_path and output_rl_path must match graph_hash identically"
    );

    let (opt_diff_err, opt_diff_txt) = mcp_call_text(
        &server,
        102,
        "rul_test_differential",
        &format!(
            r#"{{"rl_path":"{}"}}"#,
            escape_json_string(&opt_rl_path.display().to_string())
        ),
    )?;
    assert!(
        !opt_diff_err
            && opt_diff_txt.contains("STATUS: DIFFERENTIAL_EQUIVALENCE_PASS")
            && opt_diff_txt.contains(&expected_output_line),
        "optimized .rl must preserve exact Tier0==AOT output ({expected_output_line}), got:\n{opt_diff_txt}"
    );

    // 3. Test `rl_path` and `rl_hex` inputs on `rul_lint_and_optimize` as well as `mode: "module"` and `mode: "shared"`.
    let (rlp_err, rlp_json) = mcp_call_json(
        &server,
        103,
        "rul_lint_and_optimize",
        &format!(
            r#"{{"rl_path":"{}"}}"#,
            escape_json_string(&opt_rl_path.display().to_string())
        ),
    )?;
    assert!(!rlp_err && rlp_json.field("status")?.as_str()? == "LINT_OK");
    // Already-optimized `.rl` should now have 0 duplicate constants, 0 dead nodes, and 0 broken branch fusions!
    assert_eq!(
        rlp_json
            .field("advisors")?
            .field("dup_const_pool")?
            .field("total_removable_nodes")?
            .as_i64()?,
        0
    );
    assert_eq!(
        rlp_json
            .field("advisors")?
            .field("broken_branch_fusion")?
            .field("finding_count")?
            .as_i64()?,
        0
    );

    let opt_hex = to_hex(&opt_rl_prog.to_rl_bytes());
    let (rlh_err, rlh_json) = mcp_call_json(
        &server,
        104,
        "rul_lint_and_optimize",
        &format!(r#"{{"rl_hex":"{opt_hex}"}}"#),
    )?;
    assert!(!rlh_err && rlh_json.field("status")?.as_str()? == "LINT_OK");

    // 4. `mode: "module"` on a linkable library module with unresolved import.
    let mod_rul = "\
cap NONE
import func ext::calc 0
export func mylib::wrap 1
proof 1 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 2 rule=func_sig target=1 lo=1 hi=i64 witness=i64
node $f1 = Func i64x1 a=1 b=0
node $x = LocalGet i64x1 a=0 b=0
node $a = ConstI64 i64x1 const_i64=7
node $b = ConstI64 i64x1 const_i64=7
node $sum = Add i64x1 a=$x b=$a
node $sum2 = Add i64x1 a=$sum b=$b
node $r = Call i64x1 a=0 b=$sum2 c=none
node $e1 = End i64x1 a=$r b=1
output $f1
";
    let mod_opt_rl = dir.join("mod_opt.rl");
    let (m_err, m_json) = mcp_call_json(
        &server,
        105,
        "rul_lint_and_optimize",
        &format!(
            r#"{{"rul_source":"{}","mode":"module","output_rl_path":"{}"}}"#,
            escape_json_string(mod_rul),
            escape_json_string(&mod_opt_rl.display().to_string())
        ),
    )?;
    assert!(!m_err && m_json.field("mode")?.as_str()? == "module");
    assert!(
        m_json.field("lint_ns")?.as_i64()? < 2_000_000,
        "single-module lint exceeded 2 ms budget: {:?}",
        m_json.field("lint_ns")
    );
    let mod_prog = load_rl_file(&mod_opt_rl).map_err(|e| format!("load mod opt .rl: {e}"))?;
    let _ = verify_module(&mod_prog).map_err(|d| format!("verify mod opt .rl: {d}"))?;

    // 5. `mode: "shared"` on an RLFX shared library.
    let shared_rul = "\
cap NONE
c_export 0 func=0 sym=\"add_double\" params=i64 ret=i64
proof 1 rule=func_sig target=0 lo=1 hi=i64 witness=i64
node $f0 = Func i64x1 a=0 b=0
node $x = LocalGet i64x1 a=0 b=0
node $c1 = ConstI64 i64x1 const_i64=5
node $c2 = ConstI64 i64x1 const_i64=5
node $t = Add i64x1 a=$x b=$c1
node $r = Add i64x1 a=$t b=$c2
node $e0 = End i64x1 a=$r b=1
output $f0
";
    let shared_opt_rl = dir.join("shared_opt.rl");
    let (sh_err, sh_json) = mcp_call_json(
        &server,
        106,
        "rul_lint_and_optimize",
        &format!(
            r#"{{"rul_source":"{}","mode":"shared","output_rl_path":"{}"}}"#,
            escape_json_string(shared_rul),
            escape_json_string(&shared_opt_rl.display().to_string())
        ),
    )?;
    assert!(!sh_err && sh_json.field("mode")?.as_str()? == "shared");
    let shared_prog =
        load_rl_file(&shared_opt_rl).map_err(|e| format!("load shared opt .rl: {e}"))?;
    let _ =
        verify_shared_library(&shared_prog).map_err(|d| format!("verify shared opt .rl: {d}"))?;

    let _ = fs::remove_dir_all(&dir);
    Ok(())
}

// ============================================================================
// AC-3: `tools/list` & `rul_isa_reference` Schema and Discovery Verification
// ============================================================================

#[test]
fn mcp_tools_list_includes_lint_and_file_paths() -> Result<(), String> {
    let server = RulMcpServer::new();

    // 1. `tools/list` advertises all 12 tools including `rul_lint_and_optimize` and new file-path fields.
    let list_raw = server.handle_line(r#"{"jsonrpc":"2.0","id":1,"method":"tools/list"}"#);
    let list_val = parse_json(&list_raw)?;
    let tools = list_val.field("result")?.field("tools")?.as_arr()?;
    assert_eq!(tools.len(), 12, "expected 12 MCP tools");

    let find_props = |tool_name: &str| -> Result<&BTreeMap<String, JsonVal>, String> {
        let tool = tools
            .iter()
            .find(|t| t.field("name").and_then(JsonVal::as_str).ok() == Some(tool_name))
            .ok_or_else(|| format!("missing tool '{tool_name}' in tools/list"))?;
        tool.field("inputSchema")?.field("properties")?.as_obj()
    };

    let lint_props = find_props("rul_lint_and_optimize")?;
    for prop in [
        "rul_path",
        "rul_source",
        "rl_path",
        "rl_hex",
        "mode",
        "output_rl_path",
        "output_rul_path",
        "emit_compact_rul",
        "optimize",
    ] {
        assert!(
            lint_props.contains_key(prop),
            "rul_lint_and_optimize missing property '{prop}'"
        );
    }

    let asm_props = find_props("rul_assemble_and_verify")?;
    for prop in [
        "rul_source",
        "rul_path",
        "mode",
        "format",
        "output_rl_path",
        "include_rl_hex",
        "perf_hints",
    ] {
        assert!(
            asm_props.contains_key(prop),
            "rul_assemble_and_verify missing property '{prop}'"
        );
    }

    let diag_props = find_props("rul_diagnose_and_repair_hint")?;
    assert!(diag_props.contains_key("rul_source") && diag_props.contains_key("rul_path"));

    let link_props = find_props("rul_link_modules")?;
    for prop in ["module_paths", "modules", "stdlib", "output_rl_path"] {
        assert!(
            link_props.contains_key(prop),
            "rul_link_modules missing property '{prop}'"
        );
    }

    for tool_name in [
        "rul_decompile_and_inspect",
        "rul_test_differential",
        "rul_autotune_schedule",
        "rul_compile_standalone",
        "rul_trace",
        "rul_report_issue",
    ] {
        let props = find_props(tool_name)?;
        assert!(
            props.contains_key("rul_path"),
            "{tool_name} schema missing 'rul_path'"
        );
    }

    // 2. `rul_isa_reference` and `initialize` advertise `rul_lint_and_optimize` and `.rul` file-path workflow.
    let (isa_err, isa_txt) =
        mcp_call_text(&server, 2, "rul_isa_reference", r#"{"topic":"linking"}"#)?;
    assert!(!isa_err);
    for needle in [
        "rul_lint_and_optimize",
        "rul_path",
        "module_paths",
        "output_rl_path",
        "perf_hints",
    ] {
        assert!(
            isa_txt.contains(needle),
            "rul_isa_reference(topic='linking') missing '{needle}'"
        );
    }

    let init_raw =
        server.handle_line(r#"{"jsonrpc":"2.0","id":3,"method":"initialize","params":{}}"#);
    let init_val = parse_json(&init_raw)?;
    let instructions = init_val.field("result")?.field("instructions")?.as_str()?;
    for needle in [
        "rul_lint_and_optimize",
        "rul_path",
        "module_paths",
        "output_rl_path",
        "perf_hints",
    ] {
        assert!(
            instructions.contains(needle),
            "initialize instructions missing '{needle}'"
        );
    }

    Ok(())
}

// ============================================================================
// Regression: O(N) `broken_branch_fusion` on multi-use Cmp* / MaskNot(Cmp*)
// ============================================================================

#[test]
fn mcp_lint_broken_branch_fusion_linear_on_multi_use_cmp() -> Result<(), String> {
    // 1. Adversarial 20,000+ node input: 1 CmpLt + 1 MaskNot + 10,000 pure ConstI64 + 5,000 If/End
    //    reusing the distant CmpLt / MaskNot. Must run in strictly linear O(N) time.
    let mut rul = String::with_capacity(512 * 1024);
    rul.push_str(
        "cap NONE\n\
         proof 1 rule=func_sig target=0 lo=0 hi=0 witness=i64\n\
         node $f0 = Func i64x1 a=0 b=0\n\
         node $z = ConstI64 i64x1 const_i64=0\n\
         node $o = ConstI64 i64x1 const_i64=1\n\
         node $cmp = CmpLt maskx1 a=$z b=$o\n\
         node $not = MaskNot maskx1 a=$cmp b=0\n",
    );
    for i in 0..10_000usize {
        let _ = writeln!(rul, "node $p{i} = ConstI64 i64x1 const_i64={i}");
    }
    for i in 0..2_500usize {
        let _ = writeln!(rul, "node $if_c{i} = If i64x1 a=$cmp b=0");
        let _ = writeln!(rul, "node $en_c{i} = End i64x1 a=0 b=0");
    }
    for i in 0..2_500usize {
        let _ = writeln!(rul, "node $if_n{i} = If i64x1 a=$not b=0");
        let _ = writeln!(rul, "node $en_n{i} = End i64x1 a=0 b=0");
    }
    rul.push_str(
        "node $ef0 = End i64x1 a=$o b=1\n\
         output $f0\n",
    );

    let program = assemble_rul(&rul).map_err(|e| format!("assemble multi-use cmp rul: {e}"))?;
    let _ = verify_program(&program).map_err(|d| format!("verify multi-use cmp rul: {d}"))?;

    let report = lint_program(&program, Some(&rul));
    assert_eq!(
        report.broken_branch_fusion.sites.len(),
        5_000,
        "expected all 5,000 distant multi-use branches reported"
    );
    assert_eq!(
        report.broken_branch_fusion.auto_fixable_count, 0,
        "multi-use conditions must not be marked auto_fixable"
    );
    assert!(
        report
            .broken_branch_fusion
            .sites
            .iter()
            .all(|s| !s.auto_fixable && s.reason == "multi_use_condition"),
        "all multi-use sites must carry reason=multi_use_condition"
    );
    // An O(N^2) forward scan over 10,000 pure nodes x 5,000 branches took ~1,450 ms in debug
    // (~55 ms in release). With O(1) barrier tracking, debug runs in ~30-60 ms (< 400 ms ceiling).
    assert!(
        report.lint_ns < 400_000_000,
        "lint_program regressed from O(N) on multi-use Cmp*/MaskNot: {} ns",
        report.lint_ns
    );

    // 2. Verify exact auto_fixable / intervening-barrier classification for both direct Cmp* and
    //    MaskNot(Cmp*) with pure vs non-pure intervening frames.
    let barrier_rul = "\
cap NONE
proof 1 rule=func_sig target=0 lo=0 hi=0 witness=i64
node $f0 = Func i64x1 a=0 b=0
node $z0 = ConstI64 i64x1 const_i64=0
node $setx = LocalSet i64x1 a=0 b=$z0
node $x = LocalGet i64x1 a=0 b=0
node $c1 = ConstI64 i64x1 const_i64=1
node $c2 = ConstI64 i64x1 const_i64=2
node $cmp_ok = CmpLt maskx1 a=$x b=$c1
node $pure1 = ConstI64 i64x1 const_i64=10
node $not_ok = MaskNot maskx1 a=$cmp_ok b=0
node $pure2 = LocalGet i64x1 a=0 b=0
node $if_ok = If i64x1 a=$not_ok b=0
node $eif_ok = End i64x1 a=0 b=0
node $cmp_blk1 = CmpLt maskx1 a=$x b=$c2
node $bar1 = Add i64x1 a=$x b=$c1
node $not_blk1 = MaskNot maskx1 a=$cmp_blk1 b=0
node $pure3 = ConstI64 i64x1 const_i64=20
node $if_blk1 = If i64x1 a=$not_blk1 b=0
node $eif_blk1 = End i64x1 a=0 b=0
node $cmp_blk2 = CmpLt maskx1 a=$x b=$c2
node $not_blk2 = MaskNot maskx1 a=$cmp_blk2 b=0
node $bar2 = Add i64x1 a=$bar1 b=$c2
node $if_blk2 = If i64x1 a=$not_blk2 b=0
node $eif_blk2 = End i64x1 a=0 b=0
node $ef0 = End i64x1 a=$bar2 b=1
output $f0
";
    let barrier_prog = assemble_rul(barrier_rul).map_err(|e| format!("assemble barrier: {e}"))?;
    let _ = verify_program(&barrier_prog).map_err(|d| format!("verify barrier: {d}"))?;
    let barrier_rep = lint_program(&barrier_prog, Some(barrier_rul));
    assert_eq!(barrier_rep.broken_branch_fusion.sites.len(), 3);
    assert_eq!(barrier_rep.broken_branch_fusion.auto_fixable_count, 1);
    let s0 = barrier_rep
        .broken_branch_fusion
        .sites
        .first()
        .ok_or_else(|| "missing site 0".to_owned())?;
    let s1 = barrier_rep
        .broken_branch_fusion
        .sites
        .get(1)
        .ok_or_else(|| "missing site 1".to_owned())?;
    let s2 = barrier_rep
        .broken_branch_fusion
        .sites
        .get(2)
        .ok_or_else(|| "missing site 2".to_owned())?;
    assert!(s0.auto_fixable && s0.via_mask_not && s0.reason == "sinkable_by_optimizer");
    assert!(
        !s1.auto_fixable && s1.via_mask_not && s1.reason == "intervening_effect_or_compute_ops"
    );
    assert!(
        !s2.auto_fixable && s2.via_mask_not && s2.reason == "intervening_effect_or_compute_ops"
    );

    Ok(())
}

// ============================================================================
// Regression: `scalar_byte_loop` AOT bulk-u8 eligibility matches `detect_bulk_u8_loop`
// ============================================================================

fn detect_program_bulk_u8_loops(
    program: &RulProgram,
) -> Result<BTreeMap<usize, Option<BulkU8LoopKind>>, String> {
    let mut regions: [Option<AotRegionDecl>; MAX_REGION_SLOTS] = [None; MAX_REGION_SLOTS];
    let mut func_sigs_raw: Vec<FuncSigInfo> = Vec::new();
    let mut raw_const_segs: Vec<(usize, AotConstSeg)> = Vec::new();
    let mut raw_func_proof_windows: Vec<(u16, (u32, u32))> = Vec::new();

    for proof in &program.proofs {
        match proof.rule_kind {
            ProofRuleKind::RegionDecl => {
                if let Some((elem, role)) =
                    ProofEntry::decode_region_decl_witness(proof.witness_node)
                {
                    if let Some(entry) = regions.get_mut(usize::from(proof.target_arena)) {
                        *entry = Some(AotRegionDecl {
                            min_len: u64::from(proof.bound_lo),
                            max_len: u64::from(proof.bound_hi),
                            elem,
                            role,
                        });
                    }
                }
            }
            ProofRuleKind::FuncSig => {
                if let Some(sig) = proof.decode_func_sig() {
                    func_sigs_raw.push(sig);
                }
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
    let proof_count = u32::try_from(program.proofs.len()).unwrap_or(u32::MAX);
    let mut func_proof_windows = vec![(0, proof_count.min(255)); func_count];
    for (fid, window) in raw_func_proof_windows {
        if let Some(slot) = func_proof_windows.get_mut(usize::from(fid)) {
            *slot = window;
        }
    }
    let tables = AotDispatchTables {
        const_segs,
        br_tables: Vec::new(),
        call_tables: Vec::new(),
        chans: [None; 64],
        task_table_offset: 0,
        shared_trap_code_offset: 0,
        has_task_table: false,
        total_chan_bytes: 0,
        ffi_meta: FfiMetadata::default(),
        pthread_create_got_id: None,
        pthread_join_got_id: None,
        shared_lib: false,
        func_proof_windows,
    };

    let scan = ScProgramFlags::scan_program(program).map_err(|e| format!("scan program: {e}"))?;
    let mut scratch = ScUnitScratch::new(scan.flags);
    let mut detected = BTreeMap::new();
    for &(fid, fn_start, fn_end, _) in &scan.func_spans {
        let Some(unit) = program.nodes.get(fn_start..=fn_end) else {
            continue;
        };
        let cur_sig = func_sigs.get(fid).copied().flatten();
        sc_analyze_unit(
            unit,
            &regions,
            &func_sigs,
            &tables,
            cur_sig,
            None,
            &mut scratch,
        )
        .map_err(|e| format!("sc_analyze_unit func {fid}: {e}"))?;
        for (i, frame) in unit.iter().enumerate() {
            if frame.opcode == Opcode::Loop {
                let loop_end = scratch.nodes.get(i).map_or(0, |n| n.aux as usize);
                let kind = detect_bulk_u8_loop(
                    unit, &scratch, &regions, program, &tables, cur_sig, i, loop_end,
                )
                .map(|info| info.kind);
                detected.insert(fn_start + i, kind);
            }
        }
    }
    Ok(detected)
}

#[test]
fn mcp_lint_scalar_byte_loop_matches_aot_bulk_eligibility() -> Result<(), String> {
    let rul = "\
cap NONE
data seg 0 \"0123456789abcdef\"
proof 2 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 3 rule=region_decl target=0 lo=0 hi=256 witness=u8:plain
proof 4 rule=region_decl target=1 lo=0 hi=256 witness=u8:plain
proof 5 rule=func_region_effect func=0 slot=0 pre=owned post=owned
proof 6 rule=func_region_effect func=0 slot=1 pre=owned post=owned
proof 7 rule=loop_bound target=0 lo=0 hi=64 witness=0
node $f0 = Func i64x1 a=0 b=0
node $n16 = ConstI64 i64x1 const_i64=16
node $n8 = ConstI64 i64x1 const_i64=8
node $z = ConstI64 i64x1 const_i64=0
node $one = ConstI64 i64x1 const_i64=1
node $mask = ConstI64 i64x1 const_i64=32
node $r0 = RegionNew u8x1 a=0 b=$n16
node $r1 = RegionNew u8x1 a=1 b=$n16
node $set_lim = LocalSet i64x1 a=1 b=$n8
node $set_base = LocalSet i64x1 a=2 b=$n8
node $set_cnt = LocalSet i64x1 a=3 b=$z

# Loop A: Canonical bulk copy with Add(i, base) destination offset -> ELIGIBLE (true)
node $i_init_a = LocalSet i64x1 a=0 b=$z
node $blk_a = Block i64x1 a=0 b=0
node $lp_a = Loop i64x1 proof=7 a=0 b=0
node $ia = LocalGet i64x1 a=0 b=0
node $lima = LocalGet i64x1 a=1 b=0
node $lta = CmpLt maskx1 a=$ia b=$lima
node $nota = MaskNot maskx1 a=$lta b=0
node $bra = BrIf i64x1 a=$nota b=1
node $ba = LocalGet i64x1 a=2 b=0
node $dst_idx = Add i64x1 a=$ia b=$ba
node $lda = RegionLoad u8x1 a=0 b=$ia
node $sta = RegionStore u8x1 a=1 b=$dst_idx c=$lda
node $nxta = Add i64x1 a=$ia b=$one
node $setia = LocalSet i64x1 a=0 b=$nxta
node $ca = Br i64x1 a=0 b=0
node $elpa = End i64x1 a=0 b=0
node $eblka = End i64x1 a=0 b=0

# Loop B: Byte-XOR transform loop (RegionLoad -> Cast -> BitXor -> Cast -> RegionStore) -> NOT eligible (false)
node $i_init_b = LocalSet i64x1 a=0 b=$z
node $blk_b = Block i64x1 a=0 b=0
node $lp_b = Loop i64x1 proof=7 a=0 b=0
node $ib = LocalGet i64x1 a=0 b=0
node $limb = LocalGet i64x1 a=1 b=0
node $ltb = CmpLt maskx1 a=$ib b=$limb
node $notb = MaskNot maskx1 a=$ltb b=0
node $brb = BrIf i64x1 a=$notb b=1
node $ldb = RegionLoad u8x1 a=0 b=$ib
node $widen = Cast i64x1 a=$ldb b=0
node $xored = BitXor i64x1 a=$widen b=$mask
node $narrow = Cast u8x1 a=$xored b=0
node $stb = RegionStore u8x1 a=1 b=$ib c=$narrow
node $nxtb = Add i64x1 a=$ib b=$one
node $setib = LocalSet i64x1 a=0 b=$nxtb
node $cb = Br i64x1 a=0 b=0
node $elpb = End i64x1 a=0 b=0
node $eblkb = End i64x1 a=0 b=0

# Loop C: Lookup-table byte validator (RegionLoad -> Cast -> ConstDataLoad[byte] -> CmpEq -> If) -> NOT eligible (false)
node $i_init_c = LocalSet i64x1 a=0 b=$z
node $blk_c = Block i64x1 a=0 b=0
node $lp_c = Loop i64x1 proof=7 a=0 b=0
node $ic = LocalGet i64x1 a=0 b=0
node $limc = LocalGet i64x1 a=1 b=0
node $ltc = CmpLt maskx1 a=$ic b=$limc
node $notc = MaskNot maskx1 a=$ltc b=0
node $brc = BrIf i64x1 a=$notc b=1
node $ldc = RegionLoad u8x1 a=0 b=$ic
node $c_idx = Cast i64x1 a=$ldc b=0
node $lut_b = ConstDataLoad u8x1 proof=0 a=0 b=$c_idx
node $eqc = CmpEq maskx1 a=$ldc b=$lut_b
node $neqc = MaskNot maskx1 a=$eqc b=0
node $ifc = If i64x1 a=$neqc b=0
node $ex_c = Br i64x1 a=2 b=0
node $eifc = End i64x1 a=0 b=0
node $nxtc = Add i64x1 a=$ic b=$one
node $setic = LocalSet i64x1 a=0 b=$nxtc
node $cc = Br i64x1 a=0 b=0
node $elpc = End i64x1 a=0 b=0
node $eblkc = End i64x1 a=0 b=0

# Loop D: CmpLt byte-counting loop -> NOT eligible (false)
node $i_init_d = LocalSet i64x1 a=0 b=$z
node $blk_d = Block i64x1 a=0 b=0
node $lp_d = Loop i64x1 proof=7 a=0 b=0
node $id = LocalGet i64x1 a=0 b=0
node $limd = LocalGet i64x1 a=1 b=0
node $ltd = CmpLt maskx1 a=$id b=$limd
node $notd = MaskNot maskx1 a=$ltd b=0
node $brd = BrIf i64x1 a=$notd b=1
node $ldd = RegionLoad u8x1 a=0 b=$id
node $w_d = Cast i64x1 a=$ldd b=0
node $lt_val = CmpLt maskx1 a=$w_d b=$mask
node $ifd = If i64x1 a=$lt_val b=0
node $cur_cnt = LocalGet i64x1 a=3 b=0
node $inc_cnt = Add i64x1 a=$cur_cnt b=$one
node $st_cnt = LocalSet i64x1 a=3 b=$inc_cnt
node $eifd = End i64x1 a=0 b=0
node $nxtd = Add i64x1 a=$id b=$one
node $setid = LocalSet i64x1 a=0 b=$nxtd
node $cd = Br i64x1 a=0 b=0
node $elpd = End i64x1 a=0 b=0
node $eblkd = End i64x1 a=0 b=0

node $out = LocalGet i64x1 a=3 b=0
node $ef0 = End i64x1 a=$out b=1
output $f0
";

    let prog = assemble_rul(rul).map_err(|e| format!("assemble bulk eligibility rul: {e}"))?;
    let _ = verify_program(&prog).map_err(|d| format!("verify bulk eligibility rul: {d}"))?;
    let rep = lint_program(&prog, Some(rul));
    let loops = &rep.scalar_byte_loop.loops;
    assert_eq!(loops.len(), 4, "expected 4 u8x1 loops, got: {loops:?}");

    let a = loops.first().ok_or_else(|| "missing Loop A".to_owned())?;
    let b = loops.get(1).ok_or_else(|| "missing Loop B".to_owned())?;
    let c = loops.get(2).ok_or_else(|| "missing Loop C".to_owned())?;
    let d = loops.get(3).ok_or_else(|| "missing Loop D".to_owned())?;

    assert_eq!(a.pattern, "byte_copy");
    assert!(
        a.aot_bulk_fast_path_eligible,
        "Loop A (canonical bulk copy with Add(i, base)) must be AOT bulk-eligible"
    );
    assert_eq!(b.pattern, "byte_copy");
    assert!(
        !b.aot_bulk_fast_path_eligible,
        "Loop B (byte-XOR transform) must NOT be AOT bulk-eligible"
    );
    assert!(
        !c.aot_bulk_fast_path_eligible,
        "Loop C (lookup-table byte validator) must NOT be AOT bulk-eligible"
    );
    assert!(
        !d.aot_bulk_fast_path_eligible,
        "Loop D (CmpLt byte-counting loop) must NOT be AOT bulk-eligible"
    );

    // Also validate against real `stdlib/http.rul`: `rul_lint_and_optimize`
    // (`aot_bulk_fast_path_eligible`) must match AOT's `detect_bulk_u8_loop` on every
    // `u8x1` loop in the module — in `http::parse_req`, canonical Form S CRLF scan loops
    // are `true` while scalar/lookup-table validator loops stay `false`.
    let http_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("stdlib/http.rul");
    let http_src =
        fs::read_to_string(&http_path).map_err(|e| format!("read {}: {e}", http_path.display()))?;
    let http_prog =
        assemble_rul(&http_src).map_err(|e| format!("assemble stdlib/http.rul: {e}"))?;
    let _ = verify_module(&http_prog).map_err(|d| format!("verify stdlib/http.rul: {d}"))?;
    let http_aot_loops = detect_program_bulk_u8_loops(&http_prog)?;

    let server = RulMcpServer::new();
    let (http_err, http_json) = mcp_call_json(
        &server,
        301,
        "rul_lint_and_optimize",
        &format!(
            r#"{{"rul_path":"{}","mode":"module"}}"#,
            escape_json_string(&http_path.display().to_string())
        ),
    )?;
    assert!(!http_err, "lint stdlib/http.rul failed: {http_json:?}");
    let http_loops = http_json
        .field("advisors")?
        .field("scalar_byte_loop")?
        .field("loops")?
        .as_arr()?;
    assert!(
        !http_loops.is_empty(),
        "expected scalar_byte_loop findings in stdlib/http.rul"
    );
    let mut parse_req_eligible = 0usize;
    let mut parse_req_ineligible = 0usize;
    for lp in http_loops {
        let loop_idx = usize::try_from(lp.field("loop_node_idx")?.as_i64()?)
            .map_err(|e| format!("invalid loop_node_idx: {e}"))?;
        let lint_eligible = lp.field("aot_bulk_fast_path_eligible")?.as_bool()?;
        let pattern = lp.field("pattern")?.as_str()?;
        assert!(
            matches!(
                pattern,
                "byte_copy" | "byte_compare" | "byte_scan_or_transform"
            ),
            "unexpected scalar_byte_loop pattern '{pattern}': {lp:?}"
        );
        let aot_kind = http_aot_loops.get(&loop_idx).copied().ok_or_else(|| {
            format!("missing AOT loop entry for loop_node_idx={loop_idx}: {lp:?}")
        })?;
        assert_eq!(
            lint_eligible,
            aot_kind.is_some(),
            "lint aot_bulk_fast_path_eligible diverged from AOT detect_bulk_u8_loop at loop_node_idx={loop_idx}: lint={lp:?}, aot={aot_kind:?}"
        );
        if lp.field("func_name").and_then(JsonVal::as_str).ok() == Some("http::parse_req") {
            if lint_eligible {
                assert!(
                    matches!(aot_kind, Some(BulkU8LoopKind::Scan { .. })),
                    "expected http::parse_req bulk-eligible loop to be Form S/F Scan, got {aot_kind:?}: {lp:?}"
                );
                parse_req_eligible += 1;
            } else {
                parse_req_ineligible += 1;
            }
        }
    }
    assert!(
        parse_req_eligible > 0,
        "expected at least one canonical Form S CRLF scan loop in http::parse_req"
    );
    assert!(
        parse_req_ineligible > 0,
        "expected scalar/lookup-table loops in http::parse_req to stay ineligible"
    );

    Ok(())
}

// ============================================================================
// Security Regression: Workspace Confinement, `.rul` Extension Enforcement & Secret Redaction
// ============================================================================

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end security regression suite exercising extension checks, traversal, symlinks, output_rul_path, and snippet/issue secret redaction across all MCP tools"
)]
fn mcp_rul_path_workspace_confinement_and_extension_security() -> Result<(), String> {
    // Verify `pub const fn new() -> Self` remains usable in const context without signature changes.
    const DEFAULT_SERVER: RulMcpServer = RulMcpServer::new();
    assert_eq!(DEFAULT_SERVER.workspace_root(), None);

    let root = tmp_dir("sec_root")?;
    let ws = root.join("workspace");
    let outside = root.join("outside");
    let sub = ws.join("sub");
    let fake_dir_rul = ws.join("dir_named.rul");
    fs::create_dir_all(&sub).map_err(|e| format!("create ws/sub: {e}"))?;
    fs::create_dir_all(&outside).map_err(|e| format!("create outside: {e}"))?;
    fs::create_dir_all(&fake_dir_rul).map_err(|e| format!("create dir_named.rul: {e}"))?;

    let valid_rul = "\
cap NONE
node $a = ConstI64 i64x1 const_i64=10
node $b = ConstI64 i64x1 const_i64=32
node $s = Add i64x1 a=$a b=$b
output $s
";
    let in_ws_rul = sub.join("ok.rul");
    let in_ws_upper_rul = sub.join("UPPER.RUL");
    let outside_rul = outside.join("secret_outside.rul");
    fs::write(&in_ws_rul, valid_rul).map_err(|e| format!("write ok.rul: {e}"))?;
    fs::write(&in_ws_upper_rul, valid_rul).map_err(|e| format!("write UPPER.RUL: {e}"))?;
    fs::write(&outside_rul, valid_rul).map_err(|e| format!("write outside.rul: {e}"))?;

    // Create sensitive non-.rul files BOTH inside workspace and outside workspace.
    let ws_env = ws.join(".env");
    let ws_pem = ws.join("cert.pem");
    let ws_key = ws.join("server.key");
    let ws_ssh = ws.join("id_ed25519");
    let ws_noext = ws.join("credentials");
    let outside_env = outside.join(".env");
    let env_secret_body = "OPENAI_API_KEY=sk-proj-DO_NOT_LEAK_999\nDB_PASSWORD=top_secret_pw_42\n";
    let pem_secret_body =
        "-----BEGIN OPENSSH PRIVATE KEY-----\nb3BlbnNzaC1rZXktdjEAAAAABG5vbmUAAAAEbm9uZQ==\n-----END OPENSSH PRIVATE KEY-----\n";
    for (p, content) in [
        (&ws_env, env_secret_body),
        (&ws_pem, pem_secret_body),
        (&ws_key, pem_secret_body),
        (&ws_ssh, pem_secret_body),
        (&ws_noext, env_secret_body),
        (&outside_env, env_secret_body),
    ] {
        fs::write(p, content).map_err(|e| format!("write {}: {e}", p.display()))?;
    }

    let server = RulMcpServer::with_workspace_root(&ws);
    assert_eq!(server.workspace_root(), Some(ws.as_path()));

    // 0. Workspace root precedence: explicit `with_workspace_root` > non-empty env > empty env -> cwd.
    let canon_ws = fs::canonicalize(&ws).map_err(|e| format!("canon ws: {e}"))?;
    let canon_outside = fs::canonicalize(&outside).map_err(|e| format!("canon outside: {e}"))?;
    let canon_cwd =
        fs::canonicalize(std::env::current_dir().map_err(|e| format!("current_dir: {e}"))?)
            .map_err(|e| format!("canon cwd: {e}"))?;
    assert_eq!(
        resolve_canonical_workspace_root_with_env(Some(&ws), Some(outside.as_os_str()))?,
        canon_ws
    );
    assert_eq!(
        resolve_canonical_workspace_root_with_env(None, Some(outside.as_os_str()))?,
        canon_outside
    );
    assert_eq!(
        resolve_canonical_workspace_root_with_env(None, Some(std::ffi::OsStr::new("   ")))?,
        canon_cwd
    );
    assert_eq!(
        resolve_canonical_workspace_root_with_env(None, None)?,
        canon_cwd
    );

    // 1. Legitimate in-workspace `.rul` and `.rul` (absolute, relative, and case-insensitive) succeed.
    for valid_arg in [
        in_ws_rul.display().to_string(),
        "sub/ok.rul".to_owned(),
        in_ws_upper_rul.display().to_string(),
        "sub/UPPER.RUL".to_owned(),
    ] {
        let esc = escape_json_string(&valid_arg);
        let (is_err, json) = mcp_call_json(
            &server,
            1,
            "rul_assemble_and_verify",
            &format!(r#"{{"rul_path":"{esc}","format":"json"}}"#),
        )?;
        assert!(
            !is_err && json.field("status")?.as_str()? == "VERIFIED_OK",
            "expected in-workspace '{valid_arg}' to succeed, got: {json:?}"
        );
    }

    // 2. Reject non-`.rul` extensions (`.env`, `.pem`, `.key`, `id_ed25519`, extensionless) and
    //    directories (including a directory named `dir_named.rul` and trailing slash) across ALL tools.
    let forbidden_read_paths = [
        ws_env.display().to_string(),
        ws_pem.display().to_string(),
        ws_key.display().to_string(),
        ws_ssh.display().to_string(),
        ws_noext.display().to_string(),
        ws.display().to_string(),
        fake_dir_rul.display().to_string(),
        format!("{}/", fake_dir_rul.display()),
        ".env".to_owned(),
        "id_ed25519".to_owned(),
    ];

    for bad_path in &forbidden_read_paths {
        let bad_esc = escape_json_string(bad_path);

        // Single-program tools returning text/JSON
        for (tool, args) in [
            (
                "rul_assemble_and_verify",
                format!(r#"{{"rul_path":"{bad_esc}","format":"json"}}"#),
            ),
            (
                "rul_diagnose_and_repair_hint",
                format!(r#"{{"rul_path":"{bad_esc}"}}"#),
            ),
            (
                "rul_link_modules",
                format!(r#"{{"module_paths":["{bad_esc}"],"format":"json"}}"#),
            ),
            (
                "rul_decompile_and_inspect",
                format!(r#"{{"rul_path":"{bad_esc}","format":"json"}}"#),
            ),
            (
                "rul_lint_and_optimize",
                format!(r#"{{"rul_path":"{bad_esc}"}}"#),
            ),
            (
                "rul_test_differential",
                format!(r#"{{"rul_path":"{bad_esc}"}}"#),
            ),
            (
                "rul_autotune_schedule",
                format!(r#"{{"rul_path":"{bad_esc}"}}"#),
            ),
            (
                "rul_compile_standalone",
                format!(r#"{{"rul_path":"{bad_esc}"}}"#),
            ),
            ("rul_trace", format!(r#"{{"rul_path":"{bad_esc}"}}"#)),
            (
                "rul_report_issue",
                format!(
                    r#"{{"action":"preview","target":"current_project","repo":"acme/demo","category":"project_logic_bug","title":"Probe","summary":"Probe","rul_path":"{bad_esc}"}}"#
                ),
            ),
        ] {
            let (is_err, txt) = mcp_call_text(&server, 2, tool, &args)?;
            assert!(
                is_err && txt.contains("RUL_LOAD_ERROR"),
                "{tool} must reject '{bad_path}' with RUL_LOAD_ERROR, got is_err={is_err}: {txt}"
            );
            for secret in ["DO_NOT_LEAK_999", "top_secret_pw_42", "b3BlbnNzaC1rZXktdjE"] {
                assert!(
                    !txt.contains(secret),
                    "{tool} leaked '{secret}' when rejecting '{bad_path}': {txt}"
                );
            }
        }
    }

    // 3. Reject `../` traversal and absolute paths outside workspace root across tools.
    let escape_read_paths = [
        outside_rul.display().to_string(),
        "../outside/secret_outside.rul".to_owned(),
        "sub/../../outside/secret_outside.rul".to_owned(),
    ];
    for esc_path in &escape_read_paths {
        let p_esc = escape_json_string(esc_path);
        for (tool, args) in [
            (
                "rul_assemble_and_verify",
                format!(r#"{{"rul_path":"{p_esc}","format":"json"}}"#),
            ),
            (
                "rul_link_modules",
                format!(r#"{{"module_paths":["{p_esc}"],"format":"json"}}"#),
            ),
            (
                "rul_lint_and_optimize",
                format!(r#"{{"rul_path":"{p_esc}"}}"#),
            ),
            (
                "rul_report_issue",
                format!(
                    r#"{{"action":"preview","target":"current_project","repo":"acme/demo","category":"project_logic_bug","title":"Escape","summary":"Escape","rul_path":"{p_esc}"}}"#
                ),
            ),
        ] {
            let (is_err, txt) = mcp_call_text(&server, 3, tool, &args)?;
            assert!(
                is_err && txt.contains("RUL_LOAD_ERROR"),
                "{tool} must block workspace escape '{esc_path}', got is_err={is_err}: {txt}"
            );
        }

        // Default `RulMcpServer::new()` (confined to cwd) must also reject temp outside `.rul`.
        let (def_err, def_txt) = mcp_call_text(
            &DEFAULT_SERVER,
            30,
            "rul_assemble_and_verify",
            &format!(r#"{{"rul_path":"{p_esc}","format":"json"}}"#),
        )?;
        assert!(
            def_err && def_txt.contains("RUL_LOAD_ERROR"),
            "default RulMcpServer::new() must reject '{esc_path}': {def_txt}"
        );
    }

    // 4. `output_rul_path` confinement & extension enforcement in `rul_lint_and_optimize`.
    let in_ws_rul_esc = escape_json_string(&in_ws_rul.display().to_string());

    // 4a. Valid nested in-workspace `output_rul_path` (`.rul`) succeeds.
    let nested_out_rul = ws.join("nested_out").join("rewritten.rul");
    let (ok_w_err, ok_w_json) = mcp_call_json(
        &server,
        40,
        "rul_lint_and_optimize",
        &format!(
            r#"{{"rul_path":"{in_ws_rul_esc}","output_rul_path":"{}"}}"#,
            escape_json_string(&nested_out_rul.display().to_string())
        ),
    )?;
    assert!(!ok_w_err && ok_w_json.field("status")?.as_str()? == "LINT_OK");
    assert!(nested_out_rul.exists());

    // 4b. Forbidden extensions, directories, traversal, and outside paths fail with `RUL_WRITE_ERROR`.
    let outside_write = outside.join("pwned.rul");
    let outside_nested_write = outside.join("new_dir").join("pwned.rul");
    let bad_write_paths = [
        ws.join(".env").display().to_string(),
        ws.join("out.pem").display().to_string(),
        ws.join("out.key").display().to_string(),
        ws.join("id_ed25519").display().to_string(),
        ws.join("no_extension").display().to_string(),
        fake_dir_rul.display().to_string(),
        format!("{}/", fake_dir_rul.display()),
        "../outside/pwned.rul".to_owned(),
        "nonexistent/../../outside/pwned.rul".to_owned(),
        outside_write.display().to_string(),
        outside_nested_write.display().to_string(),
    ];
    for bad_out in &bad_write_paths {
        let out_esc = escape_json_string(bad_out);
        let (w_err, w_json) = mcp_call_json(
            &server,
            41,
            "rul_lint_and_optimize",
            &format!(r#"{{"rul_path":"{in_ws_rul_esc}","output_rul_path":"{out_esc}"}}"#),
        )?;
        assert!(
            w_err && w_json.field("error")?.as_str()?.contains("RUL_WRITE_ERROR"),
            "output_rul_path '{bad_out}' must fail with RUL_WRITE_ERROR, got: {w_json:?}"
        );
    }
    assert!(!outside_write.exists(), "must not create outside pwned.rul");
    assert!(
        !outside.join("new_dir").exists(),
        "must not create directories outside workspace"
    );

    // 5. Unix symlink escapes (read + write + intra-workspace symlink to non-`.rul` + dangling symlink).
    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;

        let link_escape_rul = ws.join("escape_file.rul");
        let link_escape_env = ws.join("escape_env.rul");
        let link_local_env = ws.join("local_env.rul");
        let link_escape_dir = ws.join("escape_dir");
        let link_dangling_escape = ws.join("dangling_escape.rul");
        let never_create_outside = outside.join("never_create.rul");

        symlink(&outside_rul, &link_escape_rul).map_err(|e| format!("symlink escape_file: {e}"))?;
        symlink(&outside_env, &link_escape_env).map_err(|e| format!("symlink escape_env: {e}"))?;
        symlink(&ws_env, &link_local_env).map_err(|e| format!("symlink local_env: {e}"))?;
        symlink(&outside, &link_escape_dir).map_err(|e| format!("symlink escape_dir: {e}"))?;
        symlink(&never_create_outside, &link_dangling_escape)
            .map_err(|e| format!("symlink dangling_escape: {e}"))?;

        for sym_read in [
            link_escape_rul.display().to_string(),
            link_escape_env.display().to_string(),
            link_local_env.display().to_string(),
            link_escape_dir
                .join("secret_outside.rul")
                .display()
                .to_string(),
        ] {
            let sym_esc = escape_json_string(&sym_read);
            for (tool, args) in [
                (
                    "rul_assemble_and_verify",
                    format!(r#"{{"rul_path":"{sym_esc}","format":"json"}}"#),
                ),
                (
                    "rul_link_modules",
                    format!(r#"{{"module_paths":["{sym_esc}"],"format":"json"}}"#),
                ),
                (
                    "rul_report_issue",
                    format!(
                        r#"{{"action":"preview","target":"current_project","repo":"acme/demo","category":"project_logic_bug","title":"Sym","summary":"Sym","rul_path":"{sym_esc}"}}"#
                    ),
                ),
            ] {
                let (s_err, s_txt) = mcp_call_text(&server, 50, tool, &args)?;
                assert!(
                    s_err && s_txt.contains("RUL_LOAD_ERROR"),
                    "{tool} must reject symlink '{sym_read}' with RUL_LOAD_ERROR, got: {s_txt}"
                );
            }
        }

        for sym_write in [
            link_escape_rul.display().to_string(),
            link_local_env.display().to_string(),
            link_dangling_escape.display().to_string(),
            link_escape_dir
                .join("new_sub")
                .join("out.rul")
                .display()
                .to_string(),
        ] {
            let sw_esc = escape_json_string(&sym_write);
            let (sw_err, sw_json) = mcp_call_json(
                &server,
                51,
                "rul_lint_and_optimize",
                &format!(r#"{{"rul_path":"{in_ws_rul_esc}","output_rul_path":"{sw_esc}"}}"#),
            )?;
            assert!(
                sw_err && sw_json.field("error")?.as_str()?.contains("RUL_WRITE_ERROR"),
                "output_rul_path symlink '{sym_write}' must fail with RUL_WRITE_ERROR, got: {sw_json:?}"
            );
        }
        assert!(
            !never_create_outside.exists(),
            "dangling symlink output_rul_path must not create outside target"
        );
        assert!(
            !outside.join("new_sub").exists(),
            "symlinked parent dir output_rul_path must not create outside subdirectory"
        );
    }

    // 6. AC-2: Secret sanitization in `extract_line_snippet`, parse diagnostics, and `rul_report_issue`
    //    including raw unparsed non-comment `KEY=VALUE`, tokens, URL credentials, home paths, and PEM keys,
    //    while preserving legitimate `$token = ...` / `$password = ...` Rul SSA bindings.
    let secret_rul = concat!(
        "cap NONE\n",
        "node $token = ConstI64 i64x1 const_i64=40\n",
        "node $password = ConstI64 i64x1 const_i64=2\n",
        "DATABASE_PASSWORD=raw_db_secret_val_888\n",
        "OPENAI_API_KEY=\"quoted_raw_api_secret_777\"\n",
        "AWS_SECRET_ACCESS_KEY=raw_aws_secret_666\n",
        "Authorization: Bearer jwt_raw_bearer_555\n",
        "https://alice:url_pass_444@db.internal.example/prod\n",
        "ghp_RawGitHubToken333333 sk-RawOpenAiKey222222 AKIAIOSFODNN7EXAMPLE\n",
        "# path /home/alice/secrets/prod.rul and /Users/bob/.ssh/id_ed25519\n",
        "-----BEGIN OPENSSH PRIVATE KEY-----\n",
        "b3BlbnNzaC1rZXktdjEAAAAABG5vbmUAAAAEbm9uZQ==\n",
        "-----END OPENSSH PRIVATE KEY-----\n",
    );
    let secret_rul_path = ws.join("leaky_repro.rul");
    fs::write(&secret_rul_path, secret_rul).map_err(|e| format!("write leaky_repro.rul: {e}"))?;
    let secret_rul_esc = escape_json_string(&secret_rul_path.display().to_string());

    let forbidden_secrets = [
        "raw_db_secret_val_888",
        "quoted_raw_api_secret_777",
        "raw_aws_secret_666",
        "jwt_raw_bearer_555",
        "url_pass_444",
        "ghp_RawGitHubToken333333",
        "sk-RawOpenAiKey222222",
        "AKIAIOSFODNN7EXAMPLE",
        "/home/alice/",
        "/Users/bob/",
        "b3BlbnNzaC1rZXktdjE",
    ];

    // 6a. `rul_assemble_and_verify` (JSON + text) & `rul_diagnose_and_repair_hint` & `rul_link_modules`
    let (asm_j_err, asm_j_txt) = mcp_call_text(
        &server,
        60,
        "rul_assemble_and_verify",
        &format!(r#"{{"rul_path":"{secret_rul_esc}","format":"json"}}"#),
    )?;
    assert!(asm_j_err);
    let asm_j = parse_json(&asm_j_txt)?;
    let asm_snip = asm_j.field("line_snippet")?.as_str()?;
    assert!(
        asm_snip.contains("node $token = ConstI64")
            && asm_snip.contains("node $password = ConstI64")
            && asm_snip.contains("DATABASE_PASSWORD=[REDACTED_SECRET]")
            && asm_snip.contains("OPENAI_API_KEY=\"[REDACTED_SECRET]\""),
        "snippet must preserve Rul $token/$password bindings while redacting raw KV secrets:\n{asm_snip}"
    );
    for leaked in forbidden_secrets {
        assert!(
            !asm_j_txt.contains(leaked),
            "rul_assemble_and_verify(json) leaked '{leaked}':\n{asm_j_txt}"
        );
    }

    let (asm_t_err, asm_t_txt) = mcp_call_text(
        &server,
        61,
        "rul_assemble_and_verify",
        &format!(r#"{{"rul_path":"{secret_rul_esc}","format":"text"}}"#),
    )?;
    assert!(asm_t_err);
    for leaked in forbidden_secrets {
        assert!(
            !asm_t_txt.contains(leaked),
            "rul_assemble_and_verify(text) leaked '{leaked}':\n{asm_t_txt}"
        );
    }

    let (_diag_err, diag_txt) = mcp_call_text(
        &server,
        62,
        "rul_diagnose_and_repair_hint",
        &format!(r#"{{"rul_path":"{secret_rul_esc}"}}"#),
    )?;
    for leaked in forbidden_secrets {
        assert!(
            !diag_txt.contains(leaked),
            "rul_diagnose_and_repair_hint leaked '{leaked}':\n{diag_txt}"
        );
    }

    let (lnk_err, lnk_txt) = mcp_call_text(
        &server,
        63,
        "rul_link_modules",
        &format!(r#"{{"module_paths":["{secret_rul_esc}"],"format":"json"}}"#),
    )?;
    assert!(lnk_err);
    for leaked in forbidden_secrets {
        assert!(
            !lnk_txt.contains(leaked),
            "rul_link_modules leaked '{leaked}':\n{lnk_txt}"
        );
    }

    // 6b. Verify PEM body redaction even when error line falls inside a PEM block.
    let pem_err_rul = concat!(
        "cap NONE\n",
        "-----BEGIN OPENSSH PRIVATE KEY-----\n",
        "b3BlbnNzaC1rZXktdjEAAAAABG5vbmUAAAAEbm9uZQ==\n",
        "-----END OPENSSH PRIVATE KEY-----\n",
    );
    let pem_rul_path = ws.join("pem_in_rul.rul");
    fs::write(&pem_rul_path, pem_err_rul).map_err(|e| format!("write pem_in_rul.rul: {e}"))?;
    let (pem_err, pem_txt) = mcp_call_text(
        &server,
        64,
        "rul_assemble_and_verify",
        &format!(
            r#"{{"rul_path":"{}","format":"json"}}"#,
            escape_json_string(&pem_rul_path.display().to_string())
        ),
    )?;
    assert!(pem_err);
    assert!(
        !pem_txt.contains("b3BlbnNzaC1rZXktdjE") && pem_txt.contains("[REDACTED_PRIVATE_KEY]"),
        "PEM block in .rul snippet must be redacted:\n{pem_txt}"
    );

    // 6c. `rul_report_issue` ingesting `rul_path` (current_project preview + rul_upstream rejected triage).
    let (rep_err, rep_txt) = mcp_call_text(
        &server,
        65,
        "rul_report_issue",
        &format!(
            r#"{{"action":"preview","target":"current_project","repo":"acme/demo","category":"project_logic_bug","title":"Secret repro","summary":"Check redaction","rul_path":"{secret_rul_esc}"}}"#
        ),
    )?;
    assert!(!rep_err, "rul_report_issue preview failed: {rep_txt}");
    let rep_json = parse_json(&rep_txt)?;
    let body = rep_json.field("markdown_body")?.as_str()?;
    assert!(
        body.contains("node $token = ConstI64")
            && body.contains("node $password = ConstI64")
            && body.contains("DATABASE_PASSWORD=[REDACTED_SECRET]")
            && body.contains("OPENAI_API_KEY=\"[REDACTED_SECRET]\"")
            && body.contains("AWS_SECRET_ACCESS_KEY=[REDACTED_SECRET]")
            && body.contains("https://[REDACTED_CREDENTIALS]@db.internal.example/prod")
            && body.contains("<HOME>/secrets/prod.rul")
            && body.contains("[REDACTED_PRIVATE_KEY]"),
        "rul_report_issue markdown_body missing expected redactions or preserved bindings:\n{body}"
    );
    for leaked in forbidden_secrets {
        assert!(
            !rep_txt.contains(leaked),
            "rul_report_issue(current_project) leaked '{leaked}':\n{rep_txt}"
        );
    }

    let (up_err, up_txt) = mcp_call_text(
        &server,
        66,
        "rul_report_issue",
        &format!(
            r#"{{"action":"preview","target":"rul_upstream","category":"differential_mismatch","title":"Upstream unverified","summary":"Check upstream redaction","rul_path":"{secret_rul_esc}"}}"#
        ),
    )?;
    assert!(up_err, "unverified upstream reproducer must be rejected");
    for leaked in forbidden_secrets {
        assert!(
            !up_txt.contains(leaked),
            "rul_report_issue(rul_upstream rejected diagnostic) leaked '{leaked}':\n{up_txt}"
        );
    }

    let _ = fs::remove_dir_all(&root);
    Ok(())
}
