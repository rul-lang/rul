//! Unit and closed-loop MCP tests for Milestone 5c (v0.9):
//! - AC-1: `test_v09_structured_diagnostics_exhaustive_codes_and_hints`
//! - AC-3: `test_v09_mcp_json_diagnostics_and_closed_loop_repair`

use std::collections::{BTreeMap, HashSet};

use crate::bytecode::{
    ElemType, LinkSymbolKind, RegionRole, RulFormatError, CAP_DIVERGE, CAP_FFI, CAP_NET,
    CAP_NET_RING, CAP_NONE, CAP_STDIO, CAP_TASK,
};
use crate::diagnostics::{
    diagnose_format_error, diagnose_link_error, diagnose_rls_error, diagnose_transpile_error,
    diagnose_verify_error, diagnose_verify_error_detached, StructuredDiagnostic,
    DIAGNOSTIC_CODE_COUNT,
};
use crate::linker::LinkError;
use crate::mcp::{escape_json_string, RulMcpServer};
use crate::transpiler::{assemble_rls, RlsError, TranspileError};
use crate::verifier::{verify_program, ValueShape, VerifyDiagnostic, VerifyErrorKind};

// ============================================================================
// Strict Zero-Dependency RFC 8259 JSON Parser for Test Verification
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

    fn as_opt_str(&self) -> Result<Option<&str>, String> {
        match self {
            Self::Null => Ok(None),
            Self::Str(s) => Ok(Some(s.as_str())),
            other => Err(format!("expected JSON string or null, got {other:?}")),
        }
    }

    fn as_opt_u64(&self) -> Result<Option<u64>, String> {
        match self {
            Self::Null => Ok(None),
            Self::Num(n) if *n >= 0 => u64::try_from(*n)
                .map(Some)
                .map_err(|e| format!("u64 conversion failed: {e}")),
            other => Err(format!(
                "expected non-negative JSON int or null, got {other:?}"
            )),
        }
    }

    fn as_bool(&self) -> Result<bool, String> {
        match self {
            Self::Bool(b) => Ok(*b),
            other => Err(format!("expected JSON bool, got {other:?}")),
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
    fn new(src: &'a str) -> Self {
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
            .ok_or_else(|| "unexpected end of JSON input".to_owned())?;
        self.pos += 1;
        Ok(b)
    }

    fn parse_value(&mut self) -> Result<JsonVal, String> {
        self.skip_ws();
        match self.peek() {
            Some(b'{') => self.parse_object(),
            Some(b'[') => self.parse_array(),
            Some(b'"') => self.parse_string().map(JsonVal::Str),
            Some(b't') => self.expect_lit(b"true").map(|()| JsonVal::Bool(true)),
            Some(b'f') => self.expect_lit(b"false").map(|()| JsonVal::Bool(false)),
            Some(b'n') => self.expect_lit(b"null").map(|()| JsonVal::Null),
            Some(b'-' | b'0'..=b'9') => self.parse_int().map(JsonVal::Num),
            other => Err(format!(
                "unexpected JSON token {other:?} at byte {}",
                self.pos
            )),
        }
    }

    fn expect_lit(&mut self, lit: &[u8]) -> Result<(), String> {
        let slice = self
            .bytes
            .get(self.pos..self.pos + lit.len())
            .ok_or_else(|| "unexpected EOF in JSON literal".to_owned())?;
        if slice != lit {
            return Err(format!("invalid JSON literal at byte {}", self.pos));
        }
        self.pos += lit.len();
        Ok(())
    }

    fn parse_int(&mut self) -> Result<i64, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        while let Some(b'0'..=b'9') = self.peek() {
            self.pos += 1;
        }
        let s = std::str::from_utf8(
            self.bytes
                .get(start..self.pos)
                .ok_or_else(|| "bad int slice".to_owned())?,
        )
        .map_err(|e| e.to_string())?;
        s.parse::<i64>()
            .map_err(|e| format!("invalid JSON int '{s}': {e}"))
    }

    fn parse_string(&mut self) -> Result<String, String> {
        if self.next_byte()? != b'"' {
            return Err("expected '\"'".to_owned());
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
                                .get(self.pos..self.pos + 4)
                                .ok_or_else(|| "truncated \\u escape".to_owned())?;
                            self.pos += 4;
                            let hex_s =
                                std::str::from_utf8(hex_bytes).map_err(|e| e.to_string())?;
                            let code = u32::from_str_radix(hex_s, 16).map_err(|e| e.to_string())?;
                            let ch = char::from_u32(code)
                                .ok_or_else(|| format!("invalid unicode scalar {code:#x}"))?;
                            out.push(ch);
                        }
                        other => return Err(format!("invalid JSON escape \\{}", other as char)),
                    }
                }
                c if c < 0x20 => {
                    return Err(format!("unescaped control byte {c:#x} in JSON string"));
                }
                _ => {
                    // Decode UTF-8 starting at self.pos - 1.
                    let lead = self.pos - 1;
                    let width = if b < 0x80 {
                        1
                    } else if b < 0xE0 {
                        2
                    } else if b < 0xF0 {
                        3
                    } else {
                        4
                    };
                    let end = lead + width;
                    let slice = self
                        .bytes
                        .get(lead..end)
                        .ok_or_else(|| "truncated UTF-8 sequence in JSON string".to_owned())?;
                    let s = std::str::from_utf8(slice).map_err(|e| e.to_string())?;
                    out.push_str(s);
                    self.pos = end;
                }
            }
        }
    }

    fn parse_array(&mut self) -> Result<JsonVal, String> {
        if self.next_byte()? != b'[' {
            return Err("expected '['".to_owned());
        }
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
                b',' => continue,
                b']' => return Ok(JsonVal::Arr(items)),
                other => {
                    return Err(format!(
                        "expected ',' or ']' in array, got {}",
                        other as char
                    ))
                }
            }
        }
    }

    fn parse_object(&mut self) -> Result<JsonVal, String> {
        if self.next_byte()? != b'{' {
            return Err("expected '{'".to_owned());
        }
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonVal::Obj(map));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            if self.next_byte()? != b':' {
                return Err(format!("expected ':' after key '{key}'"));
            }
            let val = self.parse_value()?;
            map.insert(key, val);
            self.skip_ws();
            match self.next_byte()? {
                b',' => continue,
                b'}' => return Ok(JsonVal::Obj(map)),
                other => {
                    return Err(format!(
                        "expected ',' or '}}' in object, got {}",
                        other as char
                    ))
                }
            }
        }
    }
}

fn parse_json(src: &str) -> Result<JsonVal, String> {
    let mut p = JsonParser::new(src);
    let val = p.parse_value()?;
    p.skip_ws();
    if p.pos != p.bytes.len() {
        return Err(format!(
            "trailing bytes after JSON value at offset {}",
            p.pos
        ));
    }
    Ok(val)
}

fn assert_valid_diagnostic_json(diag: &StructuredDiagnostic) -> Result<JsonVal, String> {
    let raw = diag.to_json();
    if raw.contains('\n') || raw.contains('\r') {
        return Err(format!("diagnostic JSON must be single-line: {raw}"));
    }
    let parsed = parse_json(&raw)?;
    let obj = parsed.as_obj()?;
    for req_key in [
        "stage",
        "code",
        "line",
        "node_idx",
        "func_id",
        "opcode",
        "message",
        "expected",
        "actual",
        "repair_hint",
        "example_fix",
    ] {
        if !obj.contains_key(req_key) {
            return Err(format!("diagnostic JSON missing '{req_key}': {raw}"));
        }
    }
    let stage = parsed.field("stage")?.as_str()?;
    if !matches!(stage, "format" | "assemble" | "verify" | "link") {
        return Err(format!("invalid stage '{stage}'"));
    }
    if parsed.field("message")?.as_str()?.is_empty() {
        return Err(format!("empty message for {}", diag.code));
    }
    if parsed.field("repair_hint")?.as_str()?.is_empty() {
        return Err(format!("empty repair_hint for {}", diag.code));
    }
    if parsed.field("example_fix")?.as_str()?.is_empty() {
        return Err(format!("empty example_fix for {}", diag.code));
    }
    Ok(parsed)
}

// ============================================================================
// AC-1: Exhaustive Dense Codes & Context-Aware Hints
// ============================================================================

#[test]
fn test_v09_structured_diagnostics_exhaustive_codes_and_hints() -> Result<(), String> {
    let mut all_diags: Vec<StructuredDiagnostic> = Vec::with_capacity(DIAGNOSTIC_CODE_COUNT);

    // 1. All 13 RulFormatError variants (RUL-E001..=RUL-E013)
    let format_errors = [
        RulFormatError::BadMagic,
        RulFormatError::TruncatedSection("header"),
        RulFormatError::SectionTooLarge,
        RulFormatError::LengthMismatch {
            expected: 128,
            actual: 64,
        },
        RulFormatError::HashMismatch {
            expected: 0x1111,
            actual: 0x2222,
        },
        RulFormatError::UnknownOpcode(0xFE),
        RulFormatError::InvalidTypeLane(0xFF),
        RulFormatError::InvalidScheduleHint(0xAA),
        RulFormatError::InvalidTokenMode(0xDEAD_BEEF),
        RulFormatError::InvalidProofRule(999),
        RulFormatError::InvalidReservedHeader,
        RulFormatError::InvalidLinkMetadata("bad RLMK magic"),
        RulFormatError::InvalidFfiMetadata("bad RLFF magic"),
    ];
    for e in &format_errors {
        let d = diagnose_format_error(e);
        assert_eq!(d.stage, "format");
        all_diags.push(d);
    }

    // 2. All 5 RlsError / TranspileError leaf variants (RUL-E014..=RUL-E018)
    let rls_line = RlsError::LineParse {
        line: 7,
        message: "unknown opcode 'Ad'".to_owned(),
    };
    let d_line = diagnose_rls_error(&rls_line);
    assert_eq!(d_line.stage, "assemble");
    assert_eq!(d_line.line, Some(7));
    assert!(d_line.repair_hint.contains("Add"));
    all_diags.push(d_line);

    let d_empty = diagnose_rls_error(&RlsError::EmptyProgram);
    assert_eq!(d_empty.stage, "assemble");
    all_diags.push(d_empty);

    for te in [
        TranspileError::UnknownSymbol("$missing".to_owned()),
        TranspileError::DuplicateSymbol("$dup".to_owned()),
        TranspileError::FmaOperandIndexOverflow {
            symbol: "$far".to_owned(),
            node_idx: 70_000,
        },
    ] {
        let d = diagnose_transpile_error(&te);
        assert_eq!(d.stage, "assemble");
        assert_eq!(d, diagnose_rls_error(&RlsError::Symbol(te)));
        all_diags.push(d);
    }

    // 3. All 46 VerifyErrorKind variants (RUL-E019..=RUL-E064)
    let verify_kinds = [
        VerifyErrorKind::InvalidOutputNode(99),
        VerifyErrorKind::NonTopologicalEdge { input_node: 5 },
        VerifyErrorKind::UnknownArena(2),
        VerifyErrorKind::StaleOrConsumedToken {
            arena_id: 0,
            provided_version: 1,
            expected_version: 2,
        },
        VerifyErrorKind::ImmutableArenaMutation(0),
        VerifyErrorKind::TokenVersionOverflow(0),
        VerifyErrorKind::MissingArenaToken(0),
        VerifyErrorKind::ShapeMismatch {
            left: ValueShape::Scalar,
            right: ValueShape::Column(16),
        },
        VerifyErrorKind::ElementTypeMismatch {
            expected: ElemType::I64,
            actual: ElemType::U8,
        },
        VerifyErrorKind::MissingRefinementProof,
        VerifyErrorKind::InvalidRefinementProof {
            proof_idx: 1,
            bound_hi: 2048,
            arena_len: 1024,
        },
        VerifyErrorKind::ProofTargetArenaMismatch {
            proof_target: 1,
            actual_arena: Some(0),
        },
        VerifyErrorKind::ProofWitnessMismatch {
            proof_witness: 1,
            index_node: 2,
        },
        VerifyErrorKind::CapabilityViolation {
            required: CAP_NET_RING,
            granted: CAP_NONE,
        },
        VerifyErrorKind::MissingCapability {
            required: CAP_STDIO,
            actual: CAP_NONE,
        },
        VerifyErrorKind::LocalSlotOutOfRange { slot: 70 },
        VerifyErrorKind::UninitializedLocalRead { slot: 3 },
        VerifyErrorKind::LocalTypeMismatch {
            slot: 1,
            expected: ElemType::I64,
            actual: ElemType::F64,
        },
        VerifyErrorKind::ScopedValueEscaped { input_node: 4 },
        VerifyErrorKind::InvalidControlFlow("Else without matching If"),
        VerifyErrorKind::InvalidRegionDecl {
            slot: 0,
            reason: "lo > hi",
        },
        VerifyErrorKind::UnknownRegion(5),
        VerifyErrorKind::InvalidFuncSig {
            func_id: 1,
            reason: "non-dense func_id",
        },
        VerifyErrorKind::UnknownFunction(9),
        VerifyErrorKind::FunctionTooLarge {
            func_id: 0,
            node_count: 70_000,
        },
        VerifyErrorKind::MutationUnderLiveLease { slot: 0 },
        VerifyErrorKind::UseOfMovedRegion { slot: 0 },
        VerifyErrorKind::RegionOutsideFootprint { slot: 2 },
        VerifyErrorKind::CalleeFootprintExceedsCaller {
            callee_func_id: 0,
            extra_mask: 0b101,
        },
        VerifyErrorKind::RegionTypestateMismatch {
            expected_owned: 0,
            expected_leased: 1,
            actual_owned: 1,
            actual_leased: 0,
        },
        VerifyErrorKind::LoopTypestateInvariantViolation {
            expected_owned: 1,
            expected_leased: 0,
            actual_owned: 0,
            actual_leased: 1,
        },
        VerifyErrorKind::InvalidRegionEffect {
            func_id: 0,
            reason: "duplicate slot in effect",
        },
        VerifyErrorKind::InvalidConstDataTable {
            reason: "overlapping const_data segment",
        },
        VerifyErrorKind::UnknownConstDataSeg(3),
        VerifyErrorKind::UnknownBrTable(2),
        VerifyErrorKind::DuplicateBrTableUse { br_table_id: 0 },
        VerifyErrorKind::UnknownCallTable(4),
        VerifyErrorKind::UnresolvedImport {
            kind: LinkSymbolKind::Func,
            local_id: 0,
            name: "str::parse_i64".to_owned(),
        },
        VerifyErrorKind::InvalidLinkMetadata {
            reason: "duplicate export symbol name in module",
        },
        VerifyErrorKind::InvalidChanDecl {
            slot: 0,
            reason: "zero capacity",
        },
        VerifyErrorKind::UnknownChannel(1),
        VerifyErrorKind::InvalidFfiMetadata {
            reason: "bad ffi table",
        },
        VerifyErrorKind::UnknownFfiImport(2),
        VerifyErrorKind::InvalidFfiUse(
            "FfiBuf mode does not match FfiImport pointer parameter kind",
        ),
        VerifyErrorKind::FfiAliasingViolation { slot: 0 },
        VerifyErrorKind::FfiInTaskWorker { func_id: 1 },
    ];
    for kind in verify_kinds {
        let diag = VerifyDiagnostic { node_idx: 3, kind };
        let sd = diagnose_verify_error_detached(&diag);
        assert_eq!(sd.stage, "verify");
        assert_eq!(sd.node_idx, Some(3));
        all_diags.push(sd);
    }

    // 4. All 24 LinkError variants (RUL-E065..=RUL-E088)
    let link_errors = [
        LinkError::EmptyInput,
        LinkError::ModuleVerifyFailed {
            module_index: 1,
            diagnostic: VerifyDiagnostic {
                node_idx: 2,
                kind: VerifyErrorKind::UnknownRegion(4),
            },
        },
        LinkError::InvalidLinkMetadata {
            module_index: 0,
            error: RulFormatError::InvalidLinkMetadata("bad header"),
        },
        LinkError::InvalidFfiMetadata {
            module_index: 0,
            error: RulFormatError::InvalidFfiMetadata("bad header"),
        },
        LinkError::ConflictingFfiImport {
            lib: "libc.so.6".to_owned(),
            sym: "strlen".to_owned(),
            first_module: 0,
            second_module: 1,
        },
        LinkError::UnsupportedColumnarModule { module_index: 0 },
        LinkError::UnsupportedNonFunctionModule { module_index: 0 },
        LinkError::CapabilityEscalation {
            module_index: 1,
            module_cap: CAP_STDIO | CAP_NET,
            allowed_cap: CAP_STDIO,
        },
        LinkError::DuplicateExport {
            kind: LinkSymbolKind::Func,
            name: "app::run".to_owned(),
            first_module: 0,
            second_module: 1,
        },
        LinkError::UnresolvedSymbol {
            module_index: 1,
            kind: LinkSymbolKind::Func,
            name: "std::helper".to_owned(),
        },
        LinkError::UnknownEntryExport {
            name: "main".to_owned(),
        },
        LinkError::InvalidEntryFunction {
            reason: "entry arity must be 0",
        },
        LinkError::FuncSigMismatch {
            name: "foo".to_owned(),
            importer_module: 1,
            exporter_module: 0,
        },
        LinkError::FuncRegionEffectMismatch {
            name: "foo".to_owned(),
            importer_module: 1,
            exporter_module: 0,
        },
        LinkError::RegionDeclMismatch {
            name: "buf".to_owned(),
            importer_module: 1,
            exporter_module: 0,
        },
        LinkError::ChanDeclMismatch {
            name: "ch".to_owned(),
            importer_module: 1,
            exporter_module: 0,
        },
        LinkError::TooManyRegions {
            needed: 65,
            max: 64,
        },
        LinkError::TooManyChannels {
            needed: 65,
            max: 64,
        },
        LinkError::ConflictingIoRegion {
            role: RegionRole::Input,
        },
        LinkError::TooManyFunctions {
            needed: 70_000,
            max: 65_536,
        },
        LinkError::ProofIndexOverflow {
            needed: 256,
            max: 255,
        },
        LinkError::CycleWithoutDiverge,
        LinkError::ResourceLimitExceeded {
            reason: "const_data overflow",
        },
        LinkError::LinkedVerifyFailed(VerifyDiagnostic {
            node_idx: 0,
            kind: VerifyErrorKind::InvalidOutputNode(0),
        }),
    ];
    for le in &link_errors {
        let sd = diagnose_link_error(le);
        assert_eq!(sd.stage, "link");
        all_diags.push(sd);
    }

    // 5. v1.1 Section 5d RLFX diagnostic codes (RUL-E089..=RUL-E092)
    let d89 = diagnose_format_error(&RulFormatError::InvalidExportMetadata("bad RLFX magic"));
    assert_eq!(d89.stage, "format");
    all_diags.push(d89);

    let d90 = diagnose_verify_error_detached(&VerifyDiagnostic {
        node_idx: 0,
        kind: VerifyErrorKind::InvalidExportMetadata {
            reason: "c_export func_id out of range",
        },
    });
    assert_eq!(d90.stage, "verify");
    all_diags.push(d90);

    let d91 = diagnose_link_error(&LinkError::InvalidExportMetadata {
        module_index: 0,
        error: RulFormatError::InvalidExportMetadata("bad header"),
    });
    assert_eq!(d91.stage, "link");
    all_diags.push(d91);

    let d92 = diagnose_link_error(&LinkError::DuplicateCExport {
        sym: "rul_add".to_owned(),
        first_module: 0,
        second_module: 1,
    });
    assert_eq!(d92.stage, "link");
    all_diags.push(d92);

    // 6. v1.1 Slice 3 FuncProofBase verifier diagnostic code (RUL-E093)
    let d93 = diagnose_verify_error_detached(&VerifyDiagnostic {
        node_idx: 0,
        kind: VerifyErrorKind::InvalidFuncProofBase {
            func_id: 2,
            reason: "FuncProofBase window exceeds proof table length",
        },
    });
    assert_eq!(d93.stage, "verify");
    assert_eq!(d93.func_id, Some(2));
    all_diags.push(d93);

    // Verify exact count (93), uniqueness, dense numbering RUL-E001..=RUL-E093, and strict JSON validity.
    assert_eq!(all_diags.len(), DIAGNOSTIC_CODE_COUNT);
    let mut seen_codes: HashSet<&'static str> = HashSet::with_capacity(DIAGNOSTIC_CODE_COUNT);
    for (i, d) in all_diags.iter().enumerate() {
        let expected_code = format!("RUL-E{:03}", i + 1);
        assert_eq!(d.code, expected_code, "non-dense code at index {i}");
        assert!(seen_codes.insert(d.code), "duplicate code {}", d.code);
        let _parsed = assert_valid_diagnostic_json(d)?;
    }

    // Verify specific context-aware repair hints on real assembled programs:
    // (a) Missing capability flags: DIVERGE, STDIO, NET, TASK, FFI
    for (cap_bit, flag_name) in [
        (CAP_DIVERGE, "DIVERGE"),
        (CAP_STDIO, "STDIO"),
        (CAP_NET, "NET"),
        (CAP_TASK, "TASK"),
        (CAP_FFI, "FFI"),
    ] {
        let d = diagnose_verify_error_detached(&VerifyDiagnostic {
            node_idx: 0,
            kind: VerifyErrorKind::MissingCapability {
                required: cap_bit,
                actual: CAP_NONE,
            },
        });
        assert!(
            d.repair_hint.contains(flag_name) && d.example_fix.contains(flag_name),
            "expected flag {flag_name} in hint='{}' fix='{}'",
            d.repair_hint,
            d.example_fix
        );
    }

    // (b) Multi-function program context enrichment: enclosing func_id + opcode + region slot hint
    let prog_footprint = assemble_rls(
        "\
cap NONE
proof 1 rule=region_decl target=0 lo=1 hi=8 witness=i64:plain
proof 2 rule=region_decl target=1 lo=1 hi=8 witness=i64:plain
proof 3 rule=region_index_in_bounds target=0 lo=0 hi=1 witness=0
proof 4 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 5 rule=func_sig target=1 lo=0 hi=0 witness=i64
proof 6 rule=func_region_effect func=0 slot=none pre=owned post=owned
proof 7 rule=func_region_effect func=1 slot=1 pre=owned post=owned
node $f0 = Func i64x1 a=0 b=0
node $c0 = ConstI64 i64x1 const_i64=1
node $e0 = End i64x1 a=$c0 b=1
node $f1 = Func i64x1 a=1 b=0
node $z = ConstI64 i64x1 const_i64=0
node $ld = RegionLoad i64x1 proof=3 a=0 b=$z
node $e1 = End i64x1 a=$ld b=1
output $f1
",
    )
    .map_err(|e| e.to_string())?;
    let v_err = match verify_program(&prog_footprint) {
        Ok(_) => return Err("expected RegionOutsideFootprint error".to_owned()),
        Err(d) => d,
    };
    let enriched = diagnose_verify_error(&prog_footprint, &v_err);
    assert_eq!(enriched.code, "RUL-E046");
    assert_eq!(enriched.func_id, Some(1));
    assert_eq!(enriched.opcode.as_deref(), Some("RegionLoad"));
    assert!(
        enriched
            .example_fix
            .contains("proof 8 rule=func_region_effect func=1 slot=0 pre=owned post=owned"),
        "unexpected example_fix: {}",
        enriched.example_fix
    );

    // (c) Loop missing LoopBound witness mentions both loop_bound and DIVERGE
    let prog_loop = assemble_rls(
        "\
cap NONE
node $b = Block i64x1 a=0 b=0
node $lp = Loop i64x1 proof=0 a=0 b=0
node $br = Br i64x1 a=1 b=0
node $el = End i64x1 a=0 b=0
node $eb = End i64x1 a=0 b=0
node $c = ConstI64 i64x1 const_i64=0
output $c
",
    )
    .map_err(|e| e.to_string())?;
    let loop_err = match verify_program(&prog_loop) {
        Ok(_) => return Err("expected MissingCapability on Loop".to_owned()),
        Err(d) => d,
    };
    let loop_diag = diagnose_verify_error(&prog_loop, &loop_err);
    assert_eq!(loop_diag.code, "RUL-E033");
    assert_eq!(loop_diag.opcode.as_deref(), Some("Loop"));
    assert!(loop_diag.repair_hint.contains("loop_bound"));
    assert!(loop_diag.repair_hint.contains("DIVERGE"));
    assert!(loop_diag.example_fix.contains("rule=loop_bound"));

    // (d) FfiBuf mode mismatch identifies exact expected mode (ptr_nul) & actual mode (ptr_ro)
    let prog_ffi = assemble_rls(
        "\
cap FFI
ffi 0 lib=\"libc.so.6\" sym=\"strlen\" params=ptr_nul ret=i64
proof 1 rule=region_decl target=0 lo=1 hi=16 witness=u8:plain
node $ls = RegionLease u8x1 a=0 b=0
node $off = ConstI64 i64x1 const_i64=0
node $len = ConstI64 i64x1 const_i64=4
node $buf = FfiBuf i64x1 a=0 b=ptr_ro c=$off d=$len
node $r = FfiCall i64x1 a=0 b=$buf c=none d=none
output $r
",
    )
    .map_err(|e| e.to_string())?;
    let ffi_err = match verify_program(&prog_ffi) {
        Ok(_) => return Err("expected InvalidFfiUse error".to_owned()),
        Err(d) => d,
    };
    let ffi_diag = diagnose_verify_error(&prog_ffi, &ffi_err);
    assert_eq!(ffi_diag.code, "RUL-E062");
    assert_eq!(ffi_diag.opcode.as_deref(), Some("FfiCall"));
    assert!(ffi_diag.repair_hint.contains("ptr_nul"));
    assert!(ffi_diag.example_fix.contains("b=ptr_nul"));

    Ok(())
}

// ============================================================================
// AC-3: `rul-mcp` JSON Diagnostics & Single-Pass Rule-Based Closed-Loop Repair
// ============================================================================

fn mcp_call_tool(
    server: &RulMcpServer,
    id: u32,
    tool: &str,
    args_json: &str,
) -> Result<(bool, JsonVal), String> {
    let req = format!(
        r#"{{"jsonrpc":"2.0","id":{id},"method":"tools/call","params":{{"name":"{tool}","arguments":{args_json}}}}}"#
    );
    let resp_raw = server.handle_line(&req);
    let resp = parse_json(&resp_raw)?;
    let result = resp.field("result")?;
    let is_error = result.field("isError")?.as_bool()?;
    let content = result.field("content")?.as_arr()?;
    let first = content
        .first()
        .ok_or_else(|| "empty MCP content array".to_owned())?;
    let text = first.field("text")?.as_str()?;
    let inner = parse_json(text)?;
    Ok((is_error, inner))
}

/// Inserts `new_lines` immediately before the `node_idx`-th `node ` line in `rls`.
fn insert_before_node(rls: &str, node_idx: usize, new_lines: &str) -> Result<String, String> {
    let mut out = Vec::new();
    let mut seen_nodes = 0usize;
    let mut inserted = false;
    for line in rls.lines() {
        if line.trim_start().starts_with("node ") {
            if seen_nodes == node_idx {
                for ins in new_lines.lines() {
                    out.push(ins.to_owned());
                }
                inserted = true;
            }
            seen_nodes += 1;
        }
        out.push(line.to_owned());
    }
    if !inserted {
        return Err(format!("could not find node #{node_idx} in .rls"));
    }
    Ok(format!("{}\n", out.join("\n")))
}

/// Inserts `after_line` immediately after the `node_idx`-th `node ` line in `rls`.
fn insert_after_node(rls: &str, node_idx: usize, after_line: &str) -> Result<String, String> {
    let mut out = Vec::new();
    let mut seen_nodes = 0usize;
    let mut inserted = false;
    for line in rls.lines() {
        out.push(line.to_owned());
        if line.trim_start().starts_with("node ") {
            if seen_nodes == node_idx {
                out.push(after_line.to_owned());
                inserted = true;
            }
            seen_nodes += 1;
        }
    }
    if !inserted {
        return Err(format!("could not find node #{node_idx} in .rls"));
    }
    Ok(format!("{}\n", out.join("\n")))
}

/// Inserts `proof_line` right before the first `node ` line in `rls`.
fn insert_header_line(rls: &str, header_line: &str) -> String {
    let mut out = Vec::new();
    let mut inserted = false;
    for line in rls.lines() {
        if !inserted && line.trim_start().starts_with("node ") {
            out.push(header_line.to_owned());
            inserted = true;
        }
        out.push(line.to_owned());
    }
    if !inserted {
        out.push(header_line.to_owned());
    }
    format!("{}\n", out.join("\n"))
}

fn find_attr_value<'a>(line: &'a str, prefix: &str) -> Option<&'a str> {
    line.split_whitespace()
        .find_map(|tok| tok.strip_prefix(prefix))
}

fn replace_node_line(
    rls: &str,
    node_idx: usize,
    transform: impl FnOnce(&str) -> String,
) -> Result<String, String> {
    let mut out = Vec::new();
    let mut seen_nodes = 0usize;
    let mut replaced = false;
    let mut tf = Some(transform);
    for line in rls.lines() {
        if line.trim_start().starts_with("node ") {
            if seen_nodes == node_idx {
                if let Some(f) = tf.take() {
                    out.push(f(line));
                    replaced = true;
                }
            } else {
                out.push(line.to_owned());
            }
            seen_nodes += 1;
        } else {
            out.push(line.to_owned());
        }
    }
    if !replaced {
        return Err(format!("could not replace node #{node_idx}"));
    }
    Ok(format!("{}\n", out.join("\n")))
}

/// Deterministic, generic rule-based fixer driven SOLELY by the structured JSON diagnostic
/// (`code`, `line`, `node_idx`, `opcode`, `repair_hint`, `example_fix`) — zero case-specific
/// hardcoding.
fn apply_diagnostic_guided_fix(rls: &str, diag: &JsonVal) -> Result<String, String> {
    let code = diag.field("code")?.as_str()?;
    let line_opt = diag.field("line")?.as_opt_u64()?;
    let node_idx_opt = diag.field("node_idx")?.as_opt_u64()?;
    let opcode_opt = diag.field("opcode")?.as_opt_str()?;
    let example_fix = diag.field("example_fix")?.as_str()?;

    match code {
        // Missing capability OR missing LoopBound witness
        "RUL-E032" | "RUL-E033" => {
            if example_fix.starts_with("proof ") && example_fix.contains("rule=loop_bound") {
                let mut fix_lines = example_fix.lines();
                let proof_line = fix_lines
                    .next()
                    .ok_or_else(|| "missing proof line in example_fix".to_owned())?;
                let proof_id = proof_line
                    .split_whitespace()
                    .nth(1)
                    .ok_or_else(|| "missing proof id in example_fix".to_owned())?;
                let with_proof = insert_header_line(rls, proof_line);
                let idx = usize::try_from(
                    node_idx_opt.ok_or_else(|| "missing node_idx for Loop".to_owned())?,
                )
                .map_err(|e| e.to_string())?;
                replace_node_line(&with_proof, idx, |line| {
                    if line.contains("proof=0") {
                        line.replacen("proof=0", &format!("proof={proof_id}"), 1)
                    } else {
                        format!("{line} proof={proof_id}")
                    }
                })
            } else if example_fix.starts_with("cap ") {
                let mut replaced = false;
                let lines: Vec<String> = rls
                    .lines()
                    .map(|l| {
                        if !replaced && l.trim_start().starts_with("cap ") {
                            replaced = true;
                            example_fix.to_owned()
                        } else {
                            l.to_owned()
                        }
                    })
                    .collect();
                if replaced {
                    Ok(format!("{}\n", lines.join("\n")))
                } else {
                    Ok(format!("{example_fix}\n{rls}"))
                }
            } else {
                Err(format!("unsupported capability example_fix: {example_fix}"))
            }
        }
        // MutationUnderLiveLease -> insert RegionEndLease before offending node
        // UseOfMovedRegion -> insert RegionNew before offending node
        "RUL-E044" | "RUL-E045" => {
            let idx = usize::try_from(
                node_idx_opt.ok_or_else(|| format!("missing node_idx for {code}"))?,
            )
            .map_err(|e| e.to_string())?;
            insert_before_node(rls, idx, example_fix)
        }
        // RegionTypestateMismatch -> insert transition from example_fix before offending node;
        // if wrapping a Call that requires a lease, also release the lease after the Call so
        // the caller's Owned postcondition stays balanced.
        "RUL-E048" => {
            let idx = usize::try_from(
                node_idx_opt.ok_or_else(|| "missing node_idx for RUL-E048".to_owned())?,
            )
            .map_err(|e| e.to_string())?;
            let with_pre = insert_before_node(rls, idx, example_fix)?;
            if opcode_opt == Some("Call") && example_fix.contains("RegionLease") {
                let slot = find_attr_value(example_fix, "a=").unwrap_or("0");
                let end_lease =
                    format!("node $end_lease_auto_{slot} = RegionEndLease i64x1 a={slot} b=0");
                // Original Call shifted down by +1 node after insertion
                insert_after_node(&with_pre, idx + 1, &end_lease)
            } else {
                Ok(with_pre)
            }
        }
        // RegionOutsideFootprint -> insert func_region_effect proof from example_fix
        "RUL-E046" => Ok(insert_header_line(rls, example_fix)),
        // ShapeMismatch -> insert ReduceSum from example_fix and rewire column operand
        "RUL-E026" => {
            let idx = usize::try_from(
                node_idx_opt.ok_or_else(|| "missing node_idx for RUL-E026".to_owned())?,
            )
            .map_err(|e| e.to_string())?;
            let target_line = rls
                .lines()
                .filter(|l| l.trim_start().starts_with("node "))
                .nth(idx)
                .ok_or_else(|| "offending node line not found".to_owned())?;
            let col_sym = find_attr_value(target_line, "b=")
                .or_else(|| find_attr_value(target_line, "a="))
                .ok_or_else(|| "missing operand on shape-mismatched node".to_owned())?
                .to_owned();
            let reduce_line = example_fix.replace("a=$col", &format!("a={col_sym}"));
            let with_reduce = insert_before_node(rls, idx, &reduce_line)?;
            replace_node_line(&with_reduce, idx + 1, |line| {
                line.replacen(&format!("b={col_sym}"), "b=$sum", 1)
            })
        }
        // ElementTypeMismatch -> insert Cast from example_fix on mismatched operand `b=`
        "RUL-E027" => {
            let idx = usize::try_from(
                node_idx_opt.ok_or_else(|| "missing node_idx for RUL-E027".to_owned())?,
            )
            .map_err(|e| e.to_string())?;
            let target_line = rls
                .lines()
                .filter(|l| l.trim_start().starts_with("node "))
                .nth(idx)
                .ok_or_else(|| "offending node line not found".to_owned())?;
            let b_sym = find_attr_value(target_line, "b=")
                .ok_or_else(|| "missing b= operand on type-mismatched node".to_owned())?
                .to_owned();
            let cast_line = example_fix.replace("a=$val", &format!("a={b_sym}"));
            let with_cast = insert_before_node(rls, idx, &cast_line)?;
            replace_node_line(&with_cast, idx + 1, |line| {
                line.replacen(&format!("b={b_sym}"), "b=$casted", 1)
            })
        }
        // Call arity mismatch -> insert CallArg line from example_fix directly before Call
        "RUL-E038" => {
            let idx = usize::try_from(
                node_idx_opt.ok_or_else(|| "missing node_idx for RUL-E038".to_owned())?,
            )
            .map_err(|e| e.to_string())?;
            let call_arg_line = example_fix
                .lines()
                .find(|l| l.contains("CallArg"))
                .ok_or_else(|| format!("expected CallArg in example_fix: {example_fix}"))?;
            insert_before_node(rls, idx, call_arg_line)
        }
        // FfiBuf mode mismatch -> update `b=<mode>` on FfiBuf for the slot in example_fix
        "RUL-E062" => {
            let expected_mode = find_attr_value(example_fix, "b=")
                .ok_or_else(|| format!("missing b= mode in example_fix: {example_fix}"))?;
            let target_slot = find_attr_value(example_fix, "a=").unwrap_or("0");
            let mut fixed_any = false;
            let lines: Vec<String> = rls
                .lines()
                .map(|line| {
                    if !fixed_any
                        && line.contains("= FfiBuf ")
                        && find_attr_value(line, "a=") == Some(target_slot)
                    {
                        if let Some(old_mode) = find_attr_value(line, "b=") {
                            fixed_any = true;
                            return line.replacen(
                                &format!("b={old_mode}"),
                                &format!("b={expected_mode}"),
                                1,
                            );
                        }
                    }
                    line.to_owned()
                })
                .collect();
            if !fixed_any {
                return Err("no matching FfiBuf line found to rewrite".to_owned());
            }
            Ok(format!("{}\n", lines.join("\n")))
        }
        // Duplicate export within module -> replace the duplicate export line with example_fix
        "RUL-E057" => {
            let target_id = example_fix
                .split_whitespace()
                .last()
                .ok_or_else(|| "missing id in export example_fix".to_owned())?;
            let mut replaced = false;
            let lines: Vec<String> = rls
                .lines()
                .map(|line| {
                    let trimmed = line.trim();
                    if !replaced
                        && trimmed.starts_with("export ")
                        && trimmed.split_whitespace().last() == Some(target_id)
                    {
                        replaced = true;
                        example_fix.to_owned()
                    } else {
                        line.to_owned()
                    }
                })
                .collect();
            if !replaced {
                return Err("no matching duplicate export line found".to_owned());
            }
            Ok(format!("{}\n", lines.join("\n")))
        }
        // Malformed .rls opcode on 1-based line -> replace bad opcode token with suggested opcode
        "RUL-E014" => {
            let line_no = usize::try_from(
                line_opt.ok_or_else(|| "missing line number for RUL-E014".to_owned())?,
            )
            .map_err(|e| e.to_string())?;
            let suggested_op = example_fix
                .split_whitespace()
                .nth(3)
                .ok_or_else(|| format!("missing opcode in example_fix: {example_fix}"))?;
            let mut replaced = false;
            let lines: Vec<String> = rls
                .lines()
                .enumerate()
                .map(|(i, line)| {
                    if i + 1 == line_no {
                        let toks: Vec<&str> = line.split_whitespace().collect();
                        if toks.len() >= 4
                            && toks.first() == Some(&"node")
                            && toks.get(2) == Some(&"=")
                        {
                            if let Some(&bad_op) = toks.get(3) {
                                replaced = true;
                                return line.replacen(bad_op, suggested_op, 1);
                            }
                        }
                    }
                    line.to_owned()
                })
                .collect();
            if !replaced {
                return Err(format!("could not repair opcode on line {line_no}"));
            }
            Ok(format!("{}\n", lines.join("\n")))
        }
        other => Err(format!(
            "unexpected diagnostic code in closed-loop test: {other}"
        )),
    }
}

#[test]
fn test_v09_mcp_json_diagnostics_and_closed_loop_repair() -> Result<(), String> {
    let server = RulMcpServer::new();

    // 1. Verify `tools/list` advertises upgraded `rul_assemble_and_verify` and `rul_diagnose_and_repair_hint`.
    let list_raw = server.handle_line(r#"{"jsonrpc":"2.0","id":1,"method":"tools/list"}"#);
    let list_val = parse_json(&list_raw)?;
    let tools = list_val.field("result")?.field("tools")?.as_arr()?;
    let mut found_verify = false;
    let mut found_diagnose = false;
    for tool in tools {
        let name = tool.field("name")?.as_str()?;
        if name == "rul_assemble_and_verify" {
            let props = tool.field("inputSchema")?.field("properties")?.as_obj()?;
            assert!(props.contains_key("mode"), "missing 'mode' in schema");
            assert!(props.contains_key("format"), "missing 'format' in schema");
            found_verify = true;
        }
        if name == "rul_diagnose_and_repair_hint" {
            let props = tool.field("inputSchema")?.field("properties")?.as_obj()?;
            assert!(props.contains_key("rls_source"));
            assert!(props.contains_key("mode"));
            found_diagnose = true;
        }
    }
    assert!(
        found_verify,
        "rul_assemble_and_verify missing from tools/list"
    );
    assert!(
        found_diagnose,
        "rul_diagnose_and_repair_hint missing from tools/list"
    );

    // 2. Verify `mode: "module"` + `format: "json"` accepts linkable library modules with unresolved imports.
    let lib_rls = "\
cap NONE
import func ext::helper 0
export func lib::wrap 1
proof 1 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 2 rule=func_sig target=1 lo=1 hi=i64 witness=i64
node $f1 = Func i64x1 a=1 b=0
node $x = LocalGet i64x1 a=0 b=0
node $r = Call i64x1 a=0 b=$x c=none
node $e1 = End i64x1 a=$r b=1
output $f1
";
    let lib_args = format!(
        r#"{{"rls_source":"{}","mode":"module","format":"json"}}"#,
        escape_json_string(lib_rls)
    );
    let (lib_err, lib_payload) = mcp_call_tool(&server, 2, "rul_assemble_and_verify", &lib_args)?;
    assert!(!lib_err, "module mode should verify linkable library");
    assert_eq!(lib_payload.field("status")?.as_str()?, "VERIFIED_OK");
    assert_eq!(lib_payload.field("mode")?.as_str()?, "module");

    // 3. Closed-loop single-pass repair across all 12 representative error classes (AC-3):
    let cases: [(&str, &str, &str); 12] = [
        (
            "1_missing_cap",
            "RUL-E033",
            "\
cap NONE
ffi 0 lib=\"libc.so.6\" sym=\"getpid\" params=none ret=i64
node $r = FfiCall i64x1 a=0 b=none c=none d=none
output $r
",
        ),
        (
            "2_unleased_region_call",
            "RUL-E048",
            "\
cap NONE
proof 1 rule=region_decl target=0 lo=1 hi=8 witness=i64:plain
proof 2 rule=region_index_in_bounds target=0 lo=0 hi=1 witness=0
proof 3 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 4 rule=func_sig target=1 lo=0 hi=0 witness=i64
proof 5 rule=func_region_effect func=0 slot=0 pre=leased post=leased
proof 6 rule=func_region_effect func=1 slot=0 pre=owned post=owned
node $f0 = Func i64x1 a=0 b=0
node $z0 = ConstI64 i64x1 const_i64=0
node $ld = RegionLoad i64x1 proof=2 a=0 b=$z0
node $e0 = End i64x1 a=$ld b=1
node $f1 = Func i64x1 a=1 b=0
node $c = Call i64x1 a=0 b=none c=none
node $e1 = End i64x1 a=$c b=1
output $f1
",
        ),
        (
            "3_mutation_under_lease",
            "RUL-E044",
            "\
cap NONE
proof 1 rule=region_decl target=0 lo=1 hi=8 witness=i64:plain
proof 2 rule=region_index_in_bounds target=0 lo=0 hi=1 witness=0
node $z = ConstI64 i64x1 const_i64=0
node $v = ConstI64 i64x1 const_i64=7
node $ls = RegionLease i64x1 a=0 b=0
node $st = RegionStore i64x1 proof=2 a=0 b=$z c=$v
output $v
",
        ),
        (
            "4_use_after_move",
            "RUL-E045",
            "\
cap NONE
proof 1 rule=region_decl target=0 lo=0 hi=8 witness=i64:plain
node $z = ConstI64 i64x1 const_i64=0
node $len = ConstI64 i64x1 const_i64=4
node $dr = RegionDrop i64x1 a=0 b=0
node $ld = RegionLoad i64x1 a=0 b=$z
output $ld
",
        ),
        (
            "5_missing_func_region_effect",
            "RUL-E046",
            "\
cap NONE
proof 1 rule=region_decl target=0 lo=1 hi=8 witness=i64:plain
proof 2 rule=region_decl target=1 lo=1 hi=8 witness=i64:plain
proof 3 rule=region_index_in_bounds target=0 lo=0 hi=1 witness=0
proof 4 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 5 rule=func_region_effect func=0 slot=1 pre=owned post=owned
node $f0 = Func i64x1 a=0 b=0
node $z = ConstI64 i64x1 const_i64=0
node $ld = RegionLoad i64x1 proof=3 a=0 b=$z
node $e0 = End i64x1 a=$ld b=1
output $f0
",
        ),
        (
            "6_missing_loop_bound",
            "RUL-E033",
            "\
cap NONE
node $b = Block i64x1 a=0 b=0
node $lp = Loop i64x1 proof=0 a=0 b=0
node $br = Br i64x1 a=1 b=0
node $el = End i64x1 a=0 b=0
node $eb = End i64x1 a=0 b=0
node $c = ConstI64 i64x1 const_i64=1
output $c
",
        ),
        (
            "7_scalar_column_shape_mismatch",
            "RUL-E026",
            "\
cap NONE
arena 0 len=16 lane=f64x8 mut=false align=64 ver=1
node $col = ArenaInput f64x8 tok=read(0,1) a=0 b=0
node $set = LocalSet f64x1 a=0 b=$col
node $out = LocalGet f64x1 a=0 b=0
output $out
",
        ),
        (
            "8_i64_u8_type_mismatch",
            "RUL-E027",
            "\
cap NONE
node $a = ConstI64 i64x1 const_i64=10
node $c5 = ConstI64 i64x1 const_i64=5
node $b = Cast u8x1 a=$c5 b=0
node $sum = Add i64x1 a=$a b=$b
output $sum
",
        ),
        (
            "9_callarg_arity_mismatch",
            "RUL-E038",
            "\
cap NONE
proof 1 rule=func_sig target=0 lo=3 hi=i64,i64,i64 witness=i64
proof 2 rule=func_sig target=1 lo=0 hi=0 witness=i64
node $f0 = Func i64x1 a=0 b=0
node $p0 = LocalGet i64x1 a=0 b=0
node $p1 = LocalGet i64x1 a=1 b=0
node $p2 = LocalGet i64x1 a=2 b=0
node $s1 = Add i64x1 a=$p0 b=$p1
node $s2 = Add i64x1 a=$s1 b=$p2
node $e0 = End i64x1 a=$s2 b=1
node $f1 = Func i64x1 a=1 b=0
node $arg0 = ConstI64 i64x1 const_i64=10
node $arg1 = ConstI64 i64x1 const_i64=20
node $arg2 = ConstI64 i64x1 const_i64=30
node $res = Call i64x1 a=0 b=$arg0 c=$arg1
node $e1 = End i64x1 a=$res b=1
output $f1
",
        ),
        (
            "10_ffibuf_mode_mismatch",
            "RUL-E062",
            "\
cap FFI
ffi 0 lib=\"libc.so.6\" sym=\"strlen\" params=ptr_nul ret=i64
proof 1 rule=region_decl target=0 lo=1 hi=16 witness=u8:plain
node $ls = RegionLease u8x1 a=0 b=0
node $off = ConstI64 i64x1 const_i64=0
node $len = ConstI64 i64x1 const_i64=4
node $buf = FfiBuf i64x1 a=0 b=ptr_ro c=$off d=$len
node $r = FfiCall i64x1 a=0 b=$buf c=none d=none
output $r
",
        ),
        (
            "11_duplicate_export",
            "RUL-E057",
            "\
cap NONE
export func dup.fn 0
export func dup.fn 1
proof 1 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 2 rule=func_sig target=1 lo=0 hi=0 witness=i64
node $f0 = Func i64x1 a=0 b=0
node $c0 = ConstI64 i64x1 const_i64=1
node $e0 = End i64x1 a=$c0 b=1
node $f1 = Func i64x1 a=1 b=0
node $c1 = ConstI64 i64x1 const_i64=2
node $e1 = End i64x1 a=$c1 b=1
output $f1
",
        ),
        (
            "12_malformed_rls_opcode",
            "RUL-E014",
            "\
cap NONE
node $x = ConstI64 i64x1 const_i64=3
node $y = ConstI64 i64x1 const_i64=4
node $z = Ad i64x1 a=$x b=$y
output $z
",
        ),
    ];

    for (idx, (name, expected_code, broken_rls)) in cases.iter().enumerate() {
        let req_id = u32::try_from(100 + idx * 3).unwrap_or(100);
        let escaped_broken = escape_json_string(broken_rls);

        // (a) `rul_assemble_and_verify` with format="json" returns isError=true + structured diagnostic
        let verify_args = format!(r#"{{"rls_source":"{escaped_broken}","format":"json"}}"#);
        let (is_err, err_payload) =
            mcp_call_tool(&server, req_id, "rul_assemble_and_verify", &verify_args)?;
        assert!(is_err, "case {name}: expected isError=true on broken .rls");
        assert_eq!(err_payload.field("status")?.as_str()?, "error");
        let diag = err_payload.field("diagnostic")?;
        assert_eq!(
            diag.field("code")?.as_str()?,
            *expected_code,
            "case {name}: unexpected code"
        );

        // (b) `rul_diagnose_and_repair_hint` returns identical diagnostic with isError=false
        let diag_args = format!(r#"{{"rls_source":"{escaped_broken}"}}"#);
        let (diag_tool_err, diag_payload) = mcp_call_tool(
            &server,
            req_id + 1,
            "rul_diagnose_and_repair_hint",
            &diag_args,
        )?;
        assert!(
            !diag_tool_err,
            "case {name}: rul_diagnose_and_repair_hint should succeed with structured diagnosis"
        );
        assert_eq!(diag_payload.field("diagnostic")?, diag);

        // (c) Apply deterministic single-pass rule-based repair driven solely by JSON diagnostic
        let repaired_rls = apply_diagnostic_guided_fix(broken_rls, diag)
            .map_err(|e| format!("case {name}: fixer failed: {e}"))?;

        // (d) Re-verify via `rul_assemble_and_verify` (format="json") -> must be VERIFIED_OK!
        let repaired_args = format!(
            r#"{{"rls_source":"{}","format":"json"}}"#,
            escape_json_string(&repaired_rls)
        );
        let (fixed_err, fixed_payload) = mcp_call_tool(
            &server,
            req_id + 2,
            "rul_assemble_and_verify",
            &repaired_args,
        )?;
        assert!(
            !fixed_err,
            "case {name}: repaired .rls still failed verification!\nRepaired:\n{repaired_rls}\nResponse:\n{fixed_payload:?}"
        );
        assert_eq!(
            fixed_payload.field("status")?.as_str()?,
            "VERIFIED_OK",
            "case {name}: expected VERIFIED_OK after single-pass repair"
        );
    }

    Ok(())
}
