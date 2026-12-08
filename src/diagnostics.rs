//! Structured, machine-actionable JSON diagnostics and `.rls` repair hints across all Rul static stages.
//!
//! Covers 100% of variants across:
//! - Stage `"format"`   : [`RulFormatError`] (`RUL-E001`..=`RUL-E013`)
//! - Stage `"assemble"` : [`RlsError`] & [`TranspileError`] (`RUL-E014`..=`RUL-E018`)
//! - Stage `"verify"`   : [`VerifyErrorKind`] (`RUL-E019`..=`RUL-E064`)
//! - Stage `"link"`     : [`LinkError`] (`RUL-E065`..=`RUL-E088`)
//!
//! All five compiler error enums are matched exhaustively with zero wildcard (`_ =>`) catch-all arms
//! so any newly introduced compiler error variant is forced at compile time to declare a stable
//! `RUL-E*` error code and actionable `.rls` repair hint.
//!
//! Rich program/symbol context (`func_id`, `opcode`, region/FFI names, exact next `proof` index) is
//! computed lazily on the cold error path so successful $O(N)$ verification pays zero overhead.

use std::collections::HashMap;
use std::fmt::{self, Write as _};

use crate::bytecode::{
    ElemType, FfiBufMode, FfiImport, FfiMetadata, FfiParamKind, FuncSigInfo, LinkDirection,
    LinkMetadata, LinkSymbolKind, NodeFrame, Opcode, ProofEntry, ProofRuleKind, RegionRole,
    RulFormatError, RulProgram, CALL_ARG_SENTINEL, CAP_CLOCK, CAP_DIVERGE, CAP_FFI, CAP_FS_READ,
    CAP_FS_WRITE, CAP_GPU_DISPATCH, CAP_NET, CAP_NET_RING, CAP_STDIO, CAP_STORAGE_DMA, CAP_TASK,
};
use crate::linker::LinkError;
use crate::transpiler::{RlsError, TranspileError};
use crate::verifier::{ValueShape, VerifyDiagnostic, VerifyErrorKind};

/// Total number of dense `RUL-E001`..=`RUL-E093` diagnostic codes across all four static stages.
pub const DIAGNOSTIC_CODE_COUNT: usize = 93;

/// Machine-actionable structured diagnostic emitted on any static format, assembly, verification,
/// or linking failure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StructuredDiagnostic {
    /// Static compiler stage: `"format"`, `"assemble"`, `"verify"`, or `"link"`.
    pub stage: &'static str,
    /// Stable dense error code (`"RUL-E001"`..=`"RUL-E093"`).
    pub code: &'static str,
    /// Optional 1-based `.rls` source line (populated during `"assemble"` stage).
    pub line: Option<usize>,
    /// Optional offending 128-bit [`NodeFrame`] index.
    pub node_idx: Option<u32>,
    /// Optional enclosing function identifier (`Func.in_a`).
    pub func_id: Option<u16>,
    /// Optional offending [`Opcode`] name (e.g. `"Loop"`, `"RegionStore"`, `"FfiCall"`).
    pub opcode: Option<String>,
    /// Human-readable error message.
    pub message: String,
    /// Optional expected type, state, capability, arity, or contract.
    pub expected: Option<String>,
    /// Optional observed type, state, capability, arity, or contract.
    pub actual: Option<String>,
    /// Actionable repair instruction tailored for AI agents and developers.
    pub repair_hint: String,
    /// Concrete `.rls` repair snippet illustrating the fix.
    pub example_fix: String,
}

impl StructuredDiagnostic {
    /// Serializes this diagnostic into a deterministic single-line RFC 8259 JSON object.
    #[must_use]
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(256 + self.message.len() + self.repair_hint.len());
        out.push_str(r#"{"stage":""#);
        out.push_str(self.stage);
        out.push_str(r#"","code":""#);
        out.push_str(self.code);
        out.push_str(r#"","line":"#);
        write_opt_usize(&mut out, self.line);
        out.push_str(r#","node_idx":"#);
        write_opt_u32(&mut out, self.node_idx);
        out.push_str(r#","func_id":"#);
        write_opt_u16(&mut out, self.func_id);
        out.push_str(r#","opcode":"#);
        write_opt_str(&mut out, self.opcode.as_deref());
        out.push_str(r#","message":""#);
        out.push_str(&escape_json_string(&self.message));
        out.push_str(r#"","expected":"#);
        write_opt_str(&mut out, self.expected.as_deref());
        out.push_str(r#","actual":"#);
        write_opt_str(&mut out, self.actual.as_deref());
        out.push_str(r#","repair_hint":""#);
        out.push_str(&escape_json_string(&self.repair_hint));
        out.push_str(r#"","example_fix":""#);
        out.push_str(&escape_json_string(&self.example_fix));
        out.push_str(r#""}"#);
        out
    }
}

impl fmt::Display for StructuredDiagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[{}] ({}) {}", self.code, self.stage, self.message)?;
        if let Some(line) = self.line {
            write!(f, " (line {line})")?;
        }
        if let Some(node) = self.node_idx {
            write!(f, " [node #{node}]")?;
        }
        if let Some(fid) = self.func_id {
            write!(f, " [func #{fid}]")?;
        }
        write!(f, " | hint: {}", self.repair_hint)
    }
}

/// Escapes a string for safe inclusion inside a JSON string literal (RFC 8259).
#[must_use]
pub fn escape_json_string(input: &str) -> String {
    let mut out = String::with_capacity(input.len() + 16);
    for ch in input.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{0008}' => out.push_str("\\b"),
            '\u{000C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

fn write_opt_usize(out: &mut String, val: Option<usize>) {
    match val {
        Some(v) => {
            let _ = write!(out, "{v}");
        }
        None => out.push_str("null"),
    }
}

fn write_opt_u32(out: &mut String, val: Option<u32>) {
    match val {
        Some(v) => {
            let _ = write!(out, "{v}");
        }
        None => out.push_str("null"),
    }
}

fn write_opt_u16(out: &mut String, val: Option<u16>) {
    match val {
        Some(v) => {
            let _ = write!(out, "{v}");
        }
        None => out.push_str("null"),
    }
}

fn write_opt_str(out: &mut String, val: Option<&str>) {
    match val {
        Some(s) => {
            out.push('"');
            out.push_str(&escape_json_string(s));
            out.push('"');
        }
        None => out.push_str("null"),
    }
}

/// Formats a Rul hardware capability bitmask into canonical `.rls` symbolic flag syntax
/// (e.g. `"STDIO|DIVERGE"`, `"FFI"`, `"NET|TASK"`, or `"NONE"`).
#[must_use]
pub fn format_cap_mask_symbolic(mask: u64) -> String {
    if mask == 0 {
        return "NONE".to_owned();
    }
    let known: [(u64, &str); 11] = [
        (CAP_NET_RING, "NET_RING"),
        (CAP_STORAGE_DMA, "STORAGE_DMA"),
        (CAP_GPU_DISPATCH, "GPU_DISPATCH"),
        (CAP_DIVERGE, "DIVERGE"),
        (CAP_FS_READ, "FS_READ"),
        (CAP_FS_WRITE, "FS_WRITE"),
        (CAP_NET, "NET"),
        (CAP_CLOCK, "CLOCK"),
        (CAP_STDIO, "STDIO"),
        (CAP_TASK, "TASK"),
        (CAP_FFI, "FFI"),
    ];
    let mut parts: Vec<String> = Vec::new();
    let mut covered = 0u64;
    for (bit, name) in known {
        if (mask & bit) != 0 {
            parts.push(name.to_owned());
            covered |= bit;
        }
    }
    let rem = mask & !covered;
    if rem != 0 {
        parts.push(format!("{rem:#x}"));
    }
    parts.join("|")
}

const fn elem_rls_name(elem: ElemType) -> &'static str {
    match elem {
        ElemType::F64 => "f64",
        ElemType::I64 => "i64",
        ElemType::U8 => "u8",
        ElemType::BoolMask => "mask",
    }
}

const fn scalar_lane_rls(elem: ElemType) -> &'static str {
    match elem {
        ElemType::F64 => "f64x1",
        ElemType::I64 => "i64x1",
        ElemType::U8 => "u8x1",
        ElemType::BoolMask => "maskx1",
    }
}

const fn link_kind_rls(kind: LinkSymbolKind) -> &'static str {
    match kind {
        LinkSymbolKind::Func => "func",
        LinkSymbolKind::Region => "region",
        LinkSymbolKind::Chan => "chan",
    }
}

const fn region_role_rls(role: RegionRole) -> &'static str {
    match role {
        RegionRole::Plain => "plain",
        RegionRole::Input => "input",
        RegionRole::Output => "output",
    }
}

const fn ffi_param_rls(kind: FfiParamKind) -> &'static str {
    match kind {
        FfiParamKind::I64 => "i64",
        FfiParamKind::F64 => "f64",
        FfiParamKind::PtrRo => "ptr_ro",
        FfiParamKind::PtrNul => "ptr_nul",
        FfiParamKind::PtrMut => "ptr_mut",
    }
}

const fn ffi_buf_mode_rls(mode: FfiBufMode) -> &'static str {
    match mode {
        FfiBufMode::PtrRo => "ptr_ro",
        FfiBufMode::PtrNul => "ptr_nul",
        FfiBufMode::PtrMut => "ptr_mut",
    }
}

const fn describe_slot_state(slot: u16, owned_mask: u64, leased_mask: u64) -> &'static str {
    if slot >= 64 {
        return "OutOfRange";
    }
    let bit = 1u64 << slot;
    match ((owned_mask & bit) != 0, (leased_mask & bit) != 0) {
        (true, false) => "Owned",
        (false, true) => "Leased",
        (false, false) => "Moved",
        (true, true) => "Owned+Leased",
    }
}

fn format_typestate_summary(owned_mask: u64, leased_mask: u64, focus_mask: u64) -> String {
    if focus_mask == 0 {
        return format!("owned={owned_mask:#x}, leased={leased_mask:#x}");
    }
    let mut parts = Vec::new();
    for slot in 0..64u16 {
        if (focus_mask & (1u64 << slot)) != 0 {
            parts.push(format!(
                "slot {slot}={}",
                describe_slot_state(slot, owned_mask, leased_mask)
            ));
        }
    }
    parts.join(", ")
}

fn format_slot_list(mask: u64) -> Vec<u16> {
    let mut slots = Vec::new();
    for slot in 0..64u16 {
        if (mask & (1u64 << slot)) != 0 {
            slots.push(slot);
        }
    }
    slots
}

// ============================================================================
// Stage 1: Binary Format Diagnostics (`RulFormatError`: RUL-E001..=RUL-E013)
// ============================================================================

/// Maps a binary `.rl` [`RulFormatError`] to a [`StructuredDiagnostic`] (`RUL-E001`..=`RUL-E013`).
#[must_use]
pub fn diagnose_format_error(err: &RulFormatError) -> StructuredDiagnostic {
    let (code, expected, actual, repair_hint, example_fix) = match err {
        RulFormatError::BadMagic => (
            "RUL-E001",
            Some("8-byte header magic RUL\\x00\\x01\\x00\\x00\\x00".to_owned()),
            Some("non-Rul binary header".to_owned()),
            "Input file is not a valid .rl binary. If this is symbolic text IR, use the `.rls` extension or re-assemble with `rul build`.".to_owned(),
            "rul check src/main.rls".to_owned(),
        ),
        RulFormatError::TruncatedSection(sec) => (
            "RUL-E002",
            Some(format!("complete .rl section '{sec}'")),
            Some(format!("truncated section '{sec}'")),
            format!(
                "Binary .rl image ended prematurely inside section '{sec}'. Re-assemble from canonical .rls source."
            ),
            "rul build src/main.rls".to_owned(),
        ),
        RulFormatError::SectionTooLarge => (
            "RUL-E003",
            Some("section item count within bounded .rl limits".to_owned()),
            Some("section count exceeds MAX_SECTION_ITEMS / bounded limit".to_owned()),
            "Reduce arena, proof, node, or metadata section size within bounded .rl header limits, or split into linked modules.".to_owned(),
            "rul link mod_a.rls mod_b.rls -o app.rl".to_owned(),
        ),
        RulFormatError::LengthMismatch { expected, actual } => (
            "RUL-E004",
            Some(format!("{expected} bytes")),
            Some(format!("{actual} bytes")),
            format!(
                "Binary .rl byte length ({actual}) does not match header section table ({expected}). Regenerate the .rl file from .rls."
            ),
            "rul build src/main.rls".to_owned(),
        ),
        RulFormatError::HashMismatch { expected, actual } => (
            "RUL-E005",
            Some(format!("{expected:#018x}")),
            Some(format!("{actual:#018x}")),
            "Content-addressed graph hash in the .rl header does not match payload frames. Re-pack the binary via `RulProgram::to_rl_bytes()` or `rul build`.".to_owned(),
            "rul build src/main.rls".to_owned(),
        ),
        RulFormatError::UnknownOpcode(op) => (
            "RUL-E006",
            Some("valid Rul ISA opcode byte".to_owned()),
            Some(format!("{op:#04x}")),
            format!(
                "Byte {op:#04x} is not a recognized Rul ISA opcode. Decompile/rebuild from valid .rls mnemonics."
            ),
            "node $n0 = ConstI64 i64x1 const_i64=0".to_owned(),
        ),
        RulFormatError::InvalidTypeLane(tl) => (
            "RUL-E007",
            Some("valid TypeLane encoding (f64x1/f64x8/i64x1/u8x1/maskx1/maskx8)".to_owned()),
            Some(format!("{tl:#04x}")),
            format!(
                "Invalid TypeLane byte {tl:#04x}. Use a valid symbolic lane annotation in .rls such as `f64x1`, `f64x8`, `i64x1`, `u8x1`, `maskx1`, or `maskx8`."
            ),
            "node $n0 = ConstI64 i64x1 const_i64=0".to_owned(),
        ),
        RulFormatError::InvalidScheduleHint(sh) => (
            "RUL-E008",
            Some("valid ScheduleHint encoding (pol=l1|simd|multicore)".to_owned()),
            Some(format!("{sh:#04x}")),
            format!(
                "Invalid ScheduleHint byte {sh:#04x}. Specify `pol=l1`, `pol=simd`, or `pol=multicore` in .rls."
            ),
            "node $n0 = ConstF64 f64x1 fg=0 pol=l1 const=1.0".to_owned(),
        ),
        RulFormatError::InvalidTokenMode(raw) => (
            "RUL-E009",
            Some("valid TokenOp mode (pure | read(arena,ver) | consume(arena,ver))".to_owned()),
            Some(format!("{raw:#010x}")),
            format!(
                "Invalid TokenOp encoding {raw:#010x}. Use `tok=pure`, `tok=read(<arena>,<ver>)`, or `tok=consume(<arena>,<ver>)`."
            ),
            "node $a = ArenaInput f64x8 tok=read(0,1) a=0 b=0".to_owned(),
        ),
        RulFormatError::InvalidProofRule(rule) => (
            "RUL-E010",
            Some("valid ProofRuleKind discriminant".to_owned()),
            Some(format!("{rule}")),
            format!(
                "Unrecognized ProofRuleKind {rule}. Use a documented proof rule such as `region_decl`, `func_sig`, `func_region_effect`, `loop_bound`, or `slice_in_bounds`."
            ),
            "proof 1 rule=loop_bound target=0 lo=0 hi=1024 witness=0".to_owned(),
        ),
        RulFormatError::InvalidReservedHeader => (
            "RUL-E011",
            Some("all-zero reserved header bytes [52..64]".to_owned()),
            Some("non-zero reserved header bytes".to_owned()),
            "Reserved header bytes [52..64] must be zero. Re-serialize the program via `RulProgram::to_rl_bytes()`.".to_owned(),
            "rul build src/main.rls".to_owned(),
        ),
        RulFormatError::InvalidLinkMetadata(reason) => (
            "RUL-E012",
            Some("valid Section 5b RLMK v1 link metadata".to_owned()),
            Some((*reason).to_owned()),
            format!(
                "Malformed Section 5b link_meta ({reason}). Declare module symbols using `export`/`import` directives instead of raw hex bytes."
            ),
            "export func my_mod::entry 0".to_owned(),
        ),
        RulFormatError::InvalidFfiMetadata(reason) => (
            "RUL-E013",
            Some("valid Section 5c RLFF v1 FFI metadata".to_owned()),
            Some((*reason).to_owned()),
            format!(
                "Malformed Section 5c ffi_meta ({reason}). Declare C imports with canonical `ffi <id> lib=\"...\" sym=\"...\" params=... ret=...` directives."
            ),
            "ffi 0 lib=\"libc.so.6\" sym=\"getpid\" params=none ret=i64".to_owned(),
        ),
        RulFormatError::InvalidExportMetadata(reason) => (
            "RUL-E089",
            Some("valid Section 5d RLFX v1 C-ABI export metadata".to_owned()),
            Some((*reason).to_owned()),
            format!(
                "Malformed Section 5d export_meta ({reason}). Declare C-ABI exports with canonical `c_export <id> func=<func_id> sym=\"<c_ident>\" params=<void|p0,...> ret=<void|i64|f64>` directives."
            ),
            "c_export 0 func=0 sym=\"rul_add\" params=i64,i64 ret=i64".to_owned(),
        ),
    };

    StructuredDiagnostic {
        stage: "format",
        code,
        line: None,
        node_idx: None,
        func_id: None,
        opcode: None,
        message: err.to_string(),
        expected,
        actual,
        repair_hint,
        example_fix,
    }
}

// ============================================================================
// Stage 2: Symbolic Assembly Diagnostics (`RlsError` & `TranspileError`: RUL-E014..=RUL-E018)
// ============================================================================

/// Maps a [`TranspileError`] to a [`StructuredDiagnostic`] (`RUL-E016`..=`RUL-E018`).
#[must_use]
pub fn diagnose_transpile_error(err: &TranspileError) -> StructuredDiagnostic {
    match err {
        TranspileError::UnknownSymbol(sym) => StructuredDiagnostic {
            stage: "assemble",
            code: "RUL-E016",
            line: None,
            node_idx: None,
            func_id: None,
            opcode: None,
            message: err.to_string(),
            expected: Some(format!("previously defined symbolic node '{sym}'")),
            actual: Some(format!("undefined symbol '{sym}'")),
            repair_hint: format!(
                "Define `node {sym} = ...` before referencing it, or fix the typo in the operand reference."
            ),
            example_fix: format!("node {sym} = ConstI64 i64x1 const_i64=0"),
        },
        TranspileError::DuplicateSymbol(sym) => StructuredDiagnostic {
            stage: "assemble",
            code: "RUL-E017",
            line: None,
            node_idx: None,
            func_id: None,
            opcode: None,
            message: err.to_string(),
            expected: Some(format!("unique symbolic node name (not reusing '{sym}')")),
            actual: Some(format!("duplicate symbol '{sym}'")),
            repair_hint: format!(
                "Rename the second `{sym}` binding to a unique SSA name (every `node $name` in `.rls` must be distinct)."
            ),
            example_fix: format!("node {sym}_2 = ConstI64 i64x1 const_i64=0"),
        },
        TranspileError::FmaOperandIndexOverflow { symbol, node_idx } => StructuredDiagnostic {
            stage: "assemble",
            code: "RUL-E018",
            line: None,
            node_idx: Some(*node_idx),
            func_id: None,
            opcode: Some("Fma".to_owned()),
            message: err.to_string(),
            expected: Some("Fma b/c operand index <= 65535 (u16::MAX)".to_owned()),
            actual: Some(format!("operand '{symbol}' at node #{node_idx}")),
            repair_hint: format!(
                "Fma packs operands `b` and `c` as 16-bit indices; place `{symbol}` within the first 65,535 nodes or decompose into separate `Mul` + `Add` instructions."
            ),
            example_fix: "node $prod = Mul f64x8 a=$x b=$y\nnode $sum = Add f64x8 a=$prod b=$z"
                .to_owned(),
        },
    }
}

fn suggest_rls_line_parse_hint(message: &str) -> (Option<String>, Option<String>, String, String) {
    if message.contains("unknown opcode") {
        let actual = extract_single_quoted(message).map(str::to_owned);
        let suggestion = actual
            .as_deref()
            .and_then(suggest_closest_opcode)
            .unwrap_or("Add");
        (
            Some(format!("valid Rul opcode mnemonic (e.g. '{suggestion}')")),
            actual.map(|a| format!("unknown opcode '{a}'")),
            format!(
                "Replace the unrecognized opcode mnemonic with a valid Rul ISA opcode such as `{suggestion}`."
            ),
            format!("node $n = {suggestion} i64x1 a=$x b=$y"),
        )
    } else if message.contains("unknown type lane") || message.contains("lane") {
        (
            Some("valid TypeLane (f64x1, f64x8, i64x1, u8x1, maskx1, maskx8)".to_owned()),
            extract_single_quoted(message).map(|s| format!("invalid lane '{s}'")),
            "Use a valid symbolic lane annotation: `f64x1`, `f64x8`, `i64x1`, `u8x1`, `maskx1`, or `maskx8`.".to_owned(),
            "node $n = Add i64x1 a=$x b=$y".to_owned(),
        )
    } else if message.contains("ffi ") || message.contains("ffi_") {
        (
            Some("ffi <id> lib=\"<soname>\" sym=\"<c_sym>\" params=<none|p0,...> ret=<void|i64|f64>".to_owned()),
            Some(message.to_owned()),
            "Fix the `ffi` directive syntax: IDs must be dense starting at 0, with quoted `lib=\"...\"`, `sym=\"...\"`, `params=...`, and `ret=...`.".to_owned(),
            "ffi 0 lib=\"libc.so.6\" sym=\"strlen\" params=ptr_nul ret=i64".to_owned(),
        )
    } else if message.contains("func_region_effect") {
        (
            Some("proof <id> rule=func_region_effect func=<fid> slot=<slot|none> pre=<owned|leased|moved> post=<owned|leased|moved>".to_owned()),
            Some(message.to_owned()),
            "Specify valid `func`, `slot` (0..63 or `none`), `pre`, and `post` (`owned`, `leased`, or `moved`) attributes on `func_region_effect`.".to_owned(),
            "proof 1 rule=func_region_effect func=0 slot=0 pre=owned post=owned".to_owned(),
        )
    } else if message.contains("unknown symbol") || message.contains("undefined") {
        (
            Some("defined $node label or integer operand".to_owned()),
            Some(message.to_owned()),
            "Ensure every `$label` operand is defined by an earlier `node $label = ...` line."
                .to_owned(),
            "node $x = ConstI64 i64x1 const_i64=0".to_owned(),
        )
    } else if message.contains("output") {
        (
            Some("output $<node_label>".to_owned()),
            Some(message.to_owned()),
            "End the `.rls` program with a valid `output $<node>` directive naming an existing node.".to_owned(),
            "output $n0".to_owned(),
        )
    } else if message.contains("unknown directive") {
        (
            Some("valid .rls directive (cap, arena, proof, data, br_table, call_table, export, import, ffi, node, output)".to_owned()),
            Some(message.to_owned()),
            "Start each non-comment line with a valid `.rls` directive (`cap`, `arena`, `proof`, `data`, `export`, `import`, `ffi`, `node`, `output`).".to_owned(),
            "node $n0 = ConstI64 i64x1 const_i64=0".to_owned(),
        )
    } else {
        (
            Some("valid .rls directive or `node $<name> = <Opcode> <lane> ...`".to_owned()),
            Some(message.to_owned()),
            format!("Fix the `.rls` syntax error on this line: {message}."),
            "node $n0 = ConstI64 i64x1 const_i64=0".to_owned(),
        )
    }
}

fn extract_single_quoted(s: &str) -> Option<&str> {
    let start = s.find('\'')?;
    let rest = s.get(start + 1..)?;
    let end = rest.find('\'')?;
    rest.get(..end)
}

fn suggest_closest_opcode(raw: &str) -> Option<&'static str> {
    const KNOWN: [&str; 48] = [
        "ArenaInput",
        "ConstF64",
        "ConstI64",
        "ConstDataLoad",
        "LocalGet",
        "LocalSet",
        "Add",
        "Sub",
        "Mul",
        "Div",
        "Rem",
        "Cast",
        "CmpGt",
        "CmpLt",
        "CmpEq",
        "MaskAnd",
        "MaskOr",
        "MaskNot",
        "SelectZero",
        "ReduceSum",
        "ReduceMax",
        "ReduceMin",
        "Block",
        "Loop",
        "If",
        "Else",
        "End",
        "Br",
        "BrIf",
        "Func",
        "Call",
        "CallArg",
        "CallIndirect",
        "Return",
        "RegionNew",
        "RegionLen",
        "RegionLoad",
        "RegionStore",
        "RegionLease",
        "RegionEndLease",
        "RegionDrop",
        "RegionMove",
        "SysRead",
        "SysWrite",
        "TaskSpawn",
        "TaskJoin",
        "FfiBuf",
        "FfiCall",
    ];
    let lower = raw.to_ascii_lowercase();
    let mut best: Option<(&'static str, usize)> = None;
    for candidate in KNOWN {
        let dist = edit_distance(&lower, &candidate.to_ascii_lowercase());
        if dist <= 3 && best.is_none_or(|(_, b)| dist < b) {
            best = Some((candidate, dist));
        }
    }
    best.map(|(name, _)| name)
}

fn edit_distance(a: &str, b: &str) -> usize {
    let a_bytes = a.as_bytes();
    let b_bytes = b.as_bytes();
    let n = b_bytes.len();
    let mut prev: Vec<usize> = (0..=n).collect();
    let mut curr: Vec<usize> = vec![0; n + 1];
    for (i, &ac) in a_bytes.iter().enumerate() {
        if let Some(c0) = curr.first_mut() {
            *c0 = i + 1;
        }
        for (j, &bc) in b_bytes.iter().enumerate() {
            let cost = usize::from(ac != bc);
            let del = prev
                .get(j + 1)
                .copied()
                .unwrap_or(usize::MAX)
                .saturating_add(1);
            let ins = curr.get(j).copied().unwrap_or(usize::MAX).saturating_add(1);
            let sub = prev
                .get(j)
                .copied()
                .unwrap_or(usize::MAX)
                .saturating_add(cost);
            if let Some(dst) = curr.get_mut(j + 1) {
                *dst = del.min(ins).min(sub);
            }
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev.get(n).copied().unwrap_or(usize::MAX)
}

/// Maps an [`RlsError`] from [`crate::transpiler::assemble_rls`] to a [`StructuredDiagnostic`]
/// (`RUL-E014`..=`RUL-E018`).
#[must_use]
pub fn diagnose_rls_error(err: &RlsError) -> StructuredDiagnostic {
    match err {
        RlsError::LineParse { line, message } => {
            let (expected, actual, repair_hint, example_fix) = suggest_rls_line_parse_hint(message);
            StructuredDiagnostic {
                stage: "assemble",
                code: "RUL-E014",
                line: Some(*line),
                node_idx: None,
                func_id: None,
                opcode: None,
                message: err.to_string(),
                expected,
                actual,
                repair_hint,
                example_fix,
            }
        }
        RlsError::Symbol(transpile_err) => diagnose_transpile_error(transpile_err),
        RlsError::EmptyProgram => StructuredDiagnostic {
            stage: "assemble",
            code: "RUL-E015",
            line: None,
            node_idx: None,
            func_id: None,
            opcode: None,
            message: err.to_string(),
            expected: Some("at least one `node` frame and an `output` directive".to_owned()),
            actual: Some("0 instruction nodes".to_owned()),
            repair_hint:
                "Add at least one `node $n0 = ...` instruction and an `output $n0` directive."
                    .to_owned(),
            example_fix: "cap NONE\nnode $n0 = ConstI64 i64x1 const_i64=0\noutput $n0".to_owned(),
        },
    }
}

// ============================================================================
// Stage 3: Single-Pass Verifier Diagnostics (`VerifyErrorKind`: RUL-E019..=RUL-E064)
// ============================================================================

struct VerifyContext<'a> {
    program: Option<&'a RulProgram>,
    frame: Option<NodeFrame>,
    enclosing_func_id: Option<u16>,
    enclosing_func_start: Option<usize>,
    opcode: Option<String>,
    link_meta: Option<LinkMetadata>,
    ffi_meta: Option<FfiMetadata>,
}

impl<'a> VerifyContext<'a> {
    fn from_program(program: &'a RulProgram, node_idx: u32) -> Self {
        let frame = program.nodes.get(node_idx as usize).copied();
        let (enclosing_func_id, enclosing_func_start) = find_enclosing_func(program, node_idx);
        let opcode = frame.map(|f| format!("{:?}", f.opcode));
        let link_meta = program.decode_link_meta().ok();
        let ffi_meta = program.decode_ffi_meta().ok();
        Self {
            program: Some(program),
            frame,
            enclosing_func_id,
            enclosing_func_start,
            opcode,
            link_meta,
            ffi_meta,
        }
    }

    const fn detached() -> Self {
        Self {
            program: None,
            frame: None,
            enclosing_func_id: None,
            enclosing_func_start: None,
            opcode: None,
            link_meta: None,
            ffi_meta: None,
        }
    }

    fn next_proof_id(&self) -> usize {
        self.program.map_or(1, |p| p.proofs.len() + 1)
    }

    fn lookup_region_lane(&self, slot: u16) -> &'static str {
        if let Some(prog) = self.program {
            for proof in &prog.proofs {
                if proof.rule_kind == ProofRuleKind::RegionDecl && proof.target_arena == slot {
                    if let Some((elem, _role)) =
                        ProofEntry::decode_region_decl_witness(proof.witness_node)
                    {
                        return scalar_lane_rls(elem);
                    }
                }
            }
        }
        "i64x1"
    }

    fn lookup_func_sig(&self, func_id: u32) -> Option<FuncSigInfo> {
        let prog = self.program?;
        for proof in &prog.proofs {
            if proof.rule_kind == ProofRuleKind::FuncSig {
                if let Some(sig) = proof.decode_func_sig() {
                    if u32::from(sig.func_id) == func_id {
                        return Some(sig);
                    }
                }
            }
        }
        None
    }

    fn lookup_link_name(&self, kind: LinkSymbolKind, local_id: u16) -> Option<&str> {
        let meta = self.link_meta.as_ref()?;
        meta.entries
            .iter()
            .find(|e| e.kind == kind && e.local_id == local_id)
            .map(|e| e.name.as_str())
    }

    fn find_duplicate_export(&self) -> Option<(LinkSymbolKind, &str, u16, u16)> {
        let meta = self.link_meta.as_ref()?;
        let mut seen: HashMap<&str, (LinkSymbolKind, u16)> = HashMap::new();
        for entry in &meta.entries {
            if entry.direction == LinkDirection::Export {
                if let Some(&(_, first_id)) = seen.get(entry.name.as_str()) {
                    return Some((entry.kind, entry.name.as_str(), first_id, entry.local_id));
                }
                seen.insert(entry.name.as_str(), (entry.kind, entry.local_id));
            }
        }
        None
    }

    fn lookup_ffi_import(&self, ffi_id: u32) -> Option<(&str, &FfiImport)> {
        let meta = self.ffi_meta.as_ref()?;
        let imp = meta.imports.get(ffi_id as usize)?;
        let lib = meta.libs.get(usize::from(imp.lib_idx))?.as_str();
        Some((lib, imp))
    }

    fn resolve_operand_frame(&self, operand_idx: u32) -> Option<NodeFrame> {
        let prog = self.program?;
        let abs = match self.enclosing_func_start {
            Some(start) => start.checked_add(operand_idx as usize)?,
            None => operand_idx as usize,
        };
        prog.nodes.get(abs).copied()
    }

    fn find_ffi_mode_mismatch(
        &self,
        node_idx: u32,
        frame: NodeFrame,
    ) -> Option<(u16, FfiBufMode, FfiParamKind, usize, &str)> {
        let (ffi_id, arg0) = frame.decode_in_a_u16_pair();
        let (arg1, arg2) = frame.decode_u16_pair();
        let (_, imp) = self.lookup_ffi_import(ffi_id)?;
        let sentinel = u32::from(CALL_ARG_SENTINEL);
        let mut arg_nodes: [Option<u32>; 6] = [None; 6];
        if arg0 != sentinel {
            arg_nodes[0] = Some(arg0);
        }
        if arg1 != sentinel {
            arg_nodes[1] = Some(arg1);
        }
        if arg2 != sentinel {
            arg_nodes[2] = Some(arg2);
        }
        if let Some(prev_idx) = node_idx.checked_sub(1) {
            if let Some(prev) = self.program.and_then(|p| p.nodes.get(prev_idx as usize)) {
                if prev.opcode == Opcode::CallArg && prev.proof_idx == 1 {
                    let (a3, a4) = prev.decode_in_a_u16_pair();
                    let (a5, _) = prev.decode_u16_pair();
                    if a3 != sentinel {
                        arg_nodes[3] = Some(a3);
                    }
                    if a4 != sentinel {
                        arg_nodes[4] = Some(a4);
                    }
                    if a5 != sentinel {
                        arg_nodes[5] = Some(a5);
                    }
                }
            }
        }
        for i in 0..usize::from(imp.arity) {
            let Some(&expected_param) = imp.params.get(i) else {
                continue;
            };
            let Some(Some(arg_op)) = arg_nodes.get(i).copied() else {
                continue;
            };
            let Some(arg_frame) = self.resolve_operand_frame(arg_op) else {
                continue;
            };
            if arg_frame.opcode == Opcode::FfiBuf {
                let (slot_raw, mode_raw) = arg_frame.decode_in_a_u16_pair();
                if let Some(actual_mode) =
                    u16::try_from(mode_raw).ok().and_then(FfiBufMode::from_u16)
                {
                    if actual_mode.to_param_kind() != expected_param {
                        let slot = u16::try_from(slot_raw).unwrap_or(0);
                        return Some((slot, actual_mode, expected_param, i, imp.sym.as_str()));
                    }
                }
            }
        }
        None
    }
}

fn find_enclosing_func(program: &RulProgram, target_idx: u32) -> (Option<u16>, Option<usize>) {
    let target = target_idx as usize;
    let mut current_func: Option<u16> = None;
    let mut current_start: Option<usize> = None;
    let mut depth: u32 = 0;
    for (idx, frame) in program.nodes.iter().enumerate() {
        match frame.opcode {
            Opcode::Func => {
                if depth == 0 {
                    current_func = u16::try_from(frame.in_a).ok();
                    current_start = Some(idx);
                    depth = 1;
                } else {
                    depth = depth.saturating_add(1);
                }
            }
            Opcode::Block | Opcode::Loop | Opcode::If => {
                if depth > 0 {
                    depth = depth.saturating_add(1);
                }
            }
            Opcode::End => {
                if idx == target {
                    return (current_func, current_start);
                }
                if depth > 0 {
                    depth -= 1;
                    if depth == 0 {
                        current_func = None;
                        current_start = None;
                    }
                }
            }
            _ => {}
        }
        if idx == target {
            return (current_func, current_start);
        }
    }
    (None, None)
}

/// Maps a [`VerifyDiagnostic`] with full [`RulProgram`] context (enclosing `func_id`, `opcode`,
/// region/FFI symbol names, and copy-pasteable `.rls` fixes) to a [`StructuredDiagnostic`]
/// (`RUL-E019`..=`RUL-E064`).
#[must_use]
pub fn diagnose_verify_error(
    program: &RulProgram,
    diag: &VerifyDiagnostic,
) -> StructuredDiagnostic {
    let ctx = VerifyContext::from_program(program, diag.node_idx);
    diagnose_verify_with_ctx(&ctx, diag)
}

/// Maps a [`VerifyDiagnostic`] without a [`RulProgram`] reference (e.g. post-link failure) to a
/// [`StructuredDiagnostic`] (`RUL-E019`..=`RUL-E064`).
#[must_use]
pub fn diagnose_verify_error_detached(diag: &VerifyDiagnostic) -> StructuredDiagnostic {
    let ctx = VerifyContext::detached();
    diagnose_verify_with_ctx(&ctx, diag)
}

fn build_region_typestate_guidance(
    ctx: &VerifyContext<'_>,
    expected_owned: u64,
    expected_leased: u64,
    actual_owned: u64,
    actual_leased: u64,
    is_loop: bool,
) -> (String, String, String, String) {
    let diff = (expected_owned ^ actual_owned) | (expected_leased ^ actual_leased);
    let expected_s = format_typestate_summary(expected_owned, expected_leased, diff);
    let actual_s = format_typestate_summary(actual_owned, actual_leased, diff);
    let first_slot = format_slot_list(diff).first().copied().unwrap_or(0);
    let exp_st = describe_slot_state(first_slot, expected_owned, expected_leased);
    let act_st = describe_slot_state(first_slot, actual_owned, actual_leased);
    let slot_label = ctx
        .lookup_link_name(LinkSymbolKind::Region, first_slot)
        .map_or_else(
            || format!("region slot {first_slot}"),
            |name| format!("region slot {first_slot} ('{name}')"),
        );

    let lane = ctx.lookup_region_lane(first_slot);

    let (transition_hint, example_fix) = match (act_st, exp_st) {
        ("Owned", "Leased") => (
            format!(
                "Acquire a read lease on {slot_label} with `RegionLease` before this instruction (or update `func_region_effect` to `pre=owned`)."
            ),
            format!("node $lease_{first_slot} = RegionLease {lane} a={first_slot} b=0"),
        ),
        ("Leased", "Owned") => (
            format!(
                "Release the active read lease on {slot_label} with `RegionEndLease` before this point."
            ),
            format!("node $end_lease_{first_slot} = RegionEndLease {lane} a={first_slot} b=0"),
        ),
        ("Moved", "Owned") => (
            format!(
                "Re-initialize moved {slot_label} with `RegionNew` before reaching this join/return/call."
            ),
            format!("node $reinit_{first_slot} = RegionNew {lane} a={first_slot} b=$len"),
        ),
        ("Moved", "Leased") => (
            format!(
                "Re-initialize moved {slot_label} with `RegionNew` and acquire `RegionLease` before this point."
            ),
            format!(
                "node $reinit_{first_slot} = RegionNew {lane} a={first_slot} b=$len\nnode $lease_{first_slot} = RegionLease {lane} a={first_slot} b=0"
            ),
        ),
        ("Owned", "Moved") => (
            format!(
                "Drop or move {slot_label} with `RegionDrop` (or update `func_region_effect` to `post=owned`) so typestates match."
            ),
            format!("node $drop_{first_slot} = RegionDrop {lane} a={first_slot} b=0"),
        ),
        ("Leased", "Moved") => (
            format!(
                "End the lease on {slot_label} with `RegionEndLease` and then `RegionDrop` it before this point."
            ),
            format!(
                "node $end_lease_{first_slot} = RegionEndLease {lane} a={first_slot} b=0\nnode $drop_{first_slot} = RegionDrop {lane} a={first_slot} b=0"
            ),
        ),
        _ => (
            format!(
                "Align {slot_label} typestate (expected {exp_st}, observed {act_st}) using `RegionLease`, `RegionEndLease`, or `RegionNew`."
            ),
            format!("node $end_lease_{first_slot} = RegionEndLease {lane} a={first_slot} b=0"),
        ),
    };

    let hint = if is_loop {
        format!(
            "Loop body changed {slot_label} from {exp_st} to {act_st}; restore loop-entry typestate before the loop `End`/`Br`. {transition_hint}"
        )
    } else if ctx.frame.map(|f| f.opcode) == Some(Opcode::Call) {
        format!(
            "Callee precondition mismatch on {slot_label} (callee expects {exp_st}, caller holds {act_st}). {transition_hint}"
        )
    } else if ctx.frame.map(|f| f.opcode) == Some(Opcode::End) {
        let fid = ctx.enclosing_func_id.unwrap_or(0);
        format!(
            "Function #{fid} exit or branch join typestate mismatch on {slot_label} (expected {exp_st}, observed {act_st}). {transition_hint}"
        )
    } else {
        format!(
            "Region typestate mismatch on {slot_label} (expected {exp_st}, observed {act_st}). {transition_hint}"
        )
    };

    (expected_s, actual_s, hint, example_fix)
}

fn build_control_flow_guidance(
    ctx: &VerifyContext<'_>,
    reason: &'static str,
) -> (Option<String>, Option<String>, String, String) {
    if reason.contains("Call argument count does not match") {
        let callee_id = ctx.frame.map_or(0, |f| f.in_a);
        if let Some(sig) = ctx.lookup_func_sig(callee_id) {
            let params_s: Vec<&str> = (0..usize::from(sig.arity))
                .filter_map(|i| sig.params.get(i).copied().map(elem_rls_name))
                .collect();
            let ret_lane = scalar_lane_rls(sig.ret_elem.unwrap_or(ElemType::I64));
            let example_fix = match sig.arity {
                0 => format!("node $res = Call {ret_lane} a={callee_id} b=none c=none"),
                1 => format!("node $res = Call {ret_lane} a={callee_id} b=$arg0 c=none"),
                2 => format!("node $res = Call {ret_lane} a={callee_id} b=$arg0 c=$arg1"),
                3 => format!(
                    "node $ca = CallArg i64x1 a=$arg2 b=none\nnode $res = Call {ret_lane} a={callee_id} b=$arg0 c=$arg1"
                ),
                _ => format!(
                    "node $ca = CallArg i64x1 a=$arg2 b=$arg3\nnode $res = Call {ret_lane} a={callee_id} b=$arg0 c=$arg1"
                ),
            };
            let hint = if sig.arity > 2 {
                format!(
                    "Function #{callee_id} expects {} arguments ({}). Pass args 0..1 on `Call` (`b=$arg0 c=$arg1`) and prepend `CallArg` immediately before `Call` for args 2..{}.",
                    sig.arity,
                    params_s.join(", "),
                    sig.arity - 1
                )
            } else {
                format!(
                    "Function #{callee_id} expects {} argument(s) ({}). Pass exact arguments via `Call` (`b=... c=...`, using `none` for unused slots).",
                    sig.arity,
                    if params_s.is_empty() {
                        "none".to_owned()
                    } else {
                        params_s.join(", ")
                    }
                )
            };
            return (
                Some(format!(
                    "{} argument(s) ({})",
                    sig.arity,
                    params_s.join(", ")
                )),
                Some("mismatched Call / CallArg argument count".to_owned()),
                hint,
                example_fix,
            );
        }
    }

    if reason.contains("CallArg") {
        return (
            Some("CallArg immediately preceding matching Call (3-4 args) or FfiCall (4-6 args with proof=1)".to_owned()),
            Some(reason.to_owned()),
            format!(
                "Fix `CallArg` placement/arity ({reason}). Place `CallArg i64x1 a=$arg2 b=$arg3` directly before a 3-4 arg `Call`, or `CallArg i64x1 proof=1 a=$arg3 b=$arg4 c=$arg5` directly before a 4-6 arg `FfiCall`."
            ),
            "node $ca = CallArg i64x1 a=$arg2 b=none\nnode $res = Call i64x1 a=0 b=$arg0 c=$arg1"
                .to_owned(),
        );
    }

    if reason.contains("End without matching") || reason.contains("unclosed") {
        return (
            Some("balanced Block/Loop/If/Func ... End nesting".to_owned()),
            Some(reason.to_owned()),
            format!(
                "Balance structured control-flow blocks ({reason}): every `Func`, `Block`, `Loop`, and `If` must close with exactly one matching `End`."
            ),
            "node $end = End i64x1 a=0 b=0".to_owned(),
        );
    }

    if reason.contains("Else") {
        return (
            Some("single Else directly inside an open If block".to_owned()),
            Some(reason.to_owned()),
            format!("Ensure `Else` appears at most once inside an open `If` block ({reason})."),
            "node $if = If i64x1 a=$cond b=0\nnode $el = Else i64x1 a=0 b=0\nnode $en = End i64x1 a=0 b=0"
                .to_owned(),
        );
    }

    if reason.contains("entry function") || reason.contains("last function") {
        return (
            Some("0-arity non-void entry Func (or verify as library with --module)".to_owned()),
            Some(reason.to_owned()),
            format!(
                "Executable verification requires a 0-arity entry function ({reason}). If this is a linkable library module, verify with `rul check --module` or MCP `mode=\"module\"`."
            ),
            "rul check --module lib.rls".to_owned(),
        );
    }

    (
        Some("valid structured control-flow frame and operands".to_owned()),
        Some(reason.to_owned()),
        format!("Fix structured control-flow violation: {reason}."),
        "node $end = End i64x1 a=$val b=1".to_owned(),
    )
}

fn build_ffi_use_guidance(
    ctx: &VerifyContext<'_>,
    node_idx: u32,
    reason: &'static str,
) -> (Option<String>, Option<String>, String, String) {
    if reason.contains("FfiBuf mode does not match") {
        if let Some(frame) = ctx.frame {
            if let Some((slot, actual_mode, expected_param, arg_idx, sym)) =
                ctx.find_ffi_mode_mismatch(node_idx, frame)
            {
                let exp_s = ffi_param_rls(expected_param);
                let act_s = ffi_buf_mode_rls(actual_mode);
                return (
                    Some(format!("FfiBuf mode '{exp_s}' for param #{arg_idx} of '{sym}'")),
                    Some(format!("FfiBuf mode '{act_s}' on region slot {slot}")),
                    format!(
                        "Change the `FfiBuf` on region slot {slot} from `b={act_s}` to `b={exp_s}` to match parameter #{arg_idx} of FFI import `{sym}`."
                    ),
                    format!("node $buf = FfiBuf i64x1 a={slot} b={exp_s} c=$off d=$len"),
                );
            }
        }
        return (
            Some("matching FfiBuf mode (ptr_ro, ptr_nul, or ptr_mut)".to_owned()),
            Some(reason.to_owned()),
            "Match the `FfiBuf` `b=` mode (`ptr_ro`, `ptr_nul`, or `ptr_mut`) to the declared `ffi` parameter kind.".to_owned(),
            "node $buf = FfiBuf i64x1 a=0 b=ptr_ro c=$off d=$len".to_owned(),
        );
    }

    if reason.contains("FfiCall argument count") {
        if let Some(frame) = ctx.frame {
            let (ffi_id, _) = frame.decode_in_a_u16_pair();
            if let Some((_, imp)) = ctx.lookup_ffi_import(ffi_id) {
                let params_s: Vec<&str> = (0..usize::from(imp.arity))
                    .filter_map(|i| imp.params.get(i).copied().map(ffi_param_rls))
                    .collect();
                let ret_lane = match imp.ret {
                    crate::bytecode::FfiRetKind::F64 => "f64x1",
                    crate::bytecode::FfiRetKind::Void | crate::bytecode::FfiRetKind::I64 => "i64x1",
                };
                let example = match imp.arity {
                    0 => format!("node $r = FfiCall {ret_lane} a={ffi_id} b=none c=none d=none"),
                    1 => format!("node $r = FfiCall {ret_lane} a={ffi_id} b=$a0 c=none d=none"),
                    2 => format!("node $r = FfiCall {ret_lane} a={ffi_id} b=$a0 c=$a1 d=none"),
                    3 => format!("node $r = FfiCall {ret_lane} a={ffi_id} b=$a0 c=$a1 d=$a2"),
                    _ => format!(
                        "node $ca = CallArg i64x1 proof=1 a=$a3 b=none c=none\nnode $r = FfiCall {ret_lane} a={ffi_id} b=$a0 c=$a1 d=$a2"
                    ),
                };
                return (
                    Some(format!(
                        "{} argument(s) ({}) for FFI '{}'",
                        imp.arity,
                        params_s.join(", "),
                        imp.sym
                    )),
                    Some("mismatched FfiCall argument count".to_owned()),
                    format!(
                        "FFI import #{ffi_id} (`{}`) expects {} argument(s) ({}). Provide args 0..2 on `FfiCall` (`b=... c=... d=...`) and use `CallArg proof=1` for args 3..5.",
                        imp.sym,
                        imp.arity,
                        if params_s.is_empty() {
                            "none".to_owned()
                        } else {
                            params_s.join(", ")
                        }
                    ),
                    example,
                );
            }
        }
    }

    if reason.contains("PtrMut cannot target a read-only Input region") {
        let slot = ctx.frame.map_or(0, |f| f.decode_in_a_u16_pair().0);
        return (
            Some("mutable (plain or output) region for ptr_mut, or ptr_ro/ptr_nul for input region".to_owned()),
            Some(format!("FfiBuf ptr_mut targeting Input region slot {slot}")),
            format!(
                "Region slot {slot} has role `input` (read-only). Use `b=ptr_ro` / `b=ptr_nul`, or target a `plain`/`output` region for `ptr_mut`."
            ),
            format!("node $buf = FfiBuf i64x1 a={slot} b=ptr_ro c=$off d=$len"),
        );
    }

    if reason.contains("scalar value cannot be passed to a pointer FFI parameter") {
        return (
            Some("FfiBuf slice descriptor for pointer FFI parameter".to_owned()),
            Some("scalar operand".to_owned()),
            "Construct a bounded `FfiBuf` slice descriptor from a declared region and pass that node to the pointer parameter of `FfiCall`.".to_owned(),
            "node $buf = FfiBuf i64x1 a=0 b=ptr_ro c=$off d=$len".to_owned(),
        );
    }

    if reason.contains("invalidated") || reason.contains("Loop boundary") {
        return (
            Some("fresh FfiBuf created in the same loop/epoch immediately before FfiCall".to_owned()),
            Some(reason.to_owned()),
            format!(
                "Recreate `FfiBuf` directly before `FfiCall` with no intervening region mutations, typestate transitions, or loop boundaries ({reason})."
            ),
            "node $buf = FfiBuf i64x1 a=0 b=ptr_ro c=$off d=$len\nnode $r = FfiCall i64x1 a=0 b=$buf c=none d=none"
                .to_owned(),
        );
    }

    (
        Some("valid FfiBuf / FfiCall operand and mode".to_owned()),
        Some(reason.to_owned()),
        format!("Fix FFI usage violation: {reason}."),
        "node $buf = FfiBuf i64x1 a=0 b=ptr_ro c=$off d=$len".to_owned(),
    )
}

#[expect(
    clippy::too_many_lines,
    reason = "exhaustive match over all 46 VerifyErrorKind variants with zero wildcard catch-alls"
)]
fn diagnose_verify_with_ctx(
    ctx: &VerifyContext<'_>,
    diag: &VerifyDiagnostic,
) -> StructuredDiagnostic {
    let mut func_id = ctx.enclosing_func_id;
    let opcode = ctx.opcode.clone();
    let next_proof = ctx.next_proof_id();

    let (code, expected, actual, repair_hint, example_fix): (
        &'static str,
        Option<String>,
        Option<String>,
        String,
        String,
    ) = match &diag.kind {
        VerifyErrorKind::InvalidOutputNode(out_idx) => (
            "RUL-E019",
            Some(format!(
                "valid output node index in 0..{}",
                ctx.program.map_or(1, |p| p.nodes.len())
            )),
            Some(format!("output node #{out_idx}")),
            "Set `output $<node>` to an existing value-producing node (or final `Func` node)."
                .to_owned(),
            "output $n0".to_owned(),
        ),
        VerifyErrorKind::NonTopologicalEdge { input_node } => (
            "RUL-E020",
            Some(format!("operand index < current node #{}", diag.node_idx)),
            Some(format!("operand #{input_node}")),
            format!(
                "SSA graphs must be strictly topological: define operand #{input_node} before node #{} (no forward references or cycles).",
                diag.node_idx
            ),
            "node $x = ConstI64 i64x1 const_i64=1\nnode $y = Add i64x1 a=$x b=$x".to_owned(),
        ),
        VerifyErrorKind::UnknownArena(arena_id) => (
            "RUL-E021",
            Some(format!("declared arena id {arena_id}")),
            Some(format!("undeclared arena id {arena_id}")),
            format!(
                "Declare `arena {arena_id}` in the `.rls` header before referencing it with `ArenaInput` or `ArenaMutate`."
            ),
            format!("arena {arena_id} len=1024 lane=f64x8 mut=false align=64 ver=1"),
        ),
        VerifyErrorKind::StaleOrConsumedToken {
            arena_id,
            provided_version,
            expected_version,
        } => (
            "RUL-E022",
            Some(format!("arena {arena_id} token version {expected_version}")),
            Some(format!("arena {arena_id} token version {provided_version}")),
            format!(
                "Update the arena token on this instruction from version {provided_version} to the live version {expected_version} (`tok=read({arena_id},{expected_version})` or `tok=consume({arena_id},{expected_version})`)."
            ),
            format!("node $a = ArenaInput f64x8 tok=read({arena_id},{expected_version}) a={arena_id} b=0"),
        ),
        VerifyErrorKind::ImmutableArenaMutation(arena_id) => (
            "RUL-E023",
            Some(format!("arena {arena_id} declared with mut=true")),
            Some(format!("arena {arena_id} declared with mut=false")),
            format!(
                "Change `arena {arena_id}` header declaration to `mut=true` before applying `ArenaMutate` or `tok=consume({arena_id},...)`."
            ),
            format!("arena {arena_id} len=1024 lane=f64x8 mut=true align=64 ver=1"),
        ),
        VerifyErrorKind::TokenVersionOverflow(arena_id) => (
            "RUL-E024",
            Some("arena token version < 65535 (u16::MAX)".to_owned()),
            Some(format!("arena {arena_id} reached version 65535")),
            format!(
                "Arena {arena_id} cannot increment its affine token version beyond 65535; lower `ver=` in the arena header or fuse intermediate mutations."
            ),
            format!("arena {arena_id} len=1024 lane=f64x8 mut=true align=64 ver=1"),
        ),
        VerifyErrorKind::MissingArenaToken(arena_id) => (
            "RUL-E025",
            Some(format!("tok=read({arena_id},<ver>) or tok=consume({arena_id},<ver>)")),
            Some("tok=pure or mismatched arena token".to_owned()),
            format!(
                "Attach a valid linear arena token (`tok=read({arena_id},1)` for reads or `tok=consume({arena_id},1)` for mutations) to this node."
            ),
            format!("node $a = ArenaInput f64x8 tok=read({arena_id},1) a={arena_id} b=0"),
        ),
        VerifyErrorKind::ShapeMismatch { left, right } => {
            let (hint, fix) = match (left, right) {
                (ValueShape::Scalar, ValueShape::Column(_) | ValueShape::Compacted { .. } | ValueShape::RegionCol { .. } | ValueShape::CompactedRegionCol { .. })
                | (ValueShape::Column(_) | ValueShape::Compacted { .. } | ValueShape::RegionCol { .. } | ValueShape::CompactedRegionCol { .. }, ValueShape::Scalar) => (
                    format!(
                        "Scalar/column shape mismatch ({left:?} vs {right:?}). Reduce the column to a scalar with `ReduceSum f64x1` before scalar ops, or align lane widths (`f64x8` for columnar ops, `f64x1` for scalar ops)."
                    ),
                    "node $sum = ReduceSum f64x1 a=$col b=0".to_owned(),
                ),
                _ => (
                    format!(
                        "Incompatible operand shapes ({left:?} vs {right:?}). Ensure both operands have identical columnar lengths/lanes (`f64x8`) or identical scalar width (`f64x1`/`i64x1`)."
                    ),
                    "node $res = Add f64x8 a=$col_a b=$col_b".to_owned(),
                ),
            };
            (
                "RUL-E026",
                Some(format!("{left:?}")),
                Some(format!("{right:?}")),
                hint,
                fix,
            )
        }
        VerifyErrorKind::ElementTypeMismatch { expected, actual } => {
            let exp_lane = scalar_lane_rls(*expected);
            let exp_name = elem_rls_name(*expected);
            let act_name = elem_rls_name(*actual);
            (
                "RUL-E027",
                Some(format!("{expected:?} ({exp_lane})")),
                Some(format!("{actual:?} ({})", scalar_lane_rls(*actual))),
                format!(
                    "Element type mismatch: expected `{exp_name}` ({exp_lane}) but found `{act_name}`. Insert `Cast {exp_lane}` to convert the operand, or change this node's lane to `{exp_lane}`."
                ),
                format!("node $casted = Cast {exp_lane} a=$val b=0"),
            )
        }
        VerifyErrorKind::MissingRefinementProof => (
            "RUL-E028",
            Some("non-zero proof=<id> bounds certificate".to_owned()),
            Some("proof=0".to_owned()),
            "Attach a 1-based sidecar bounds proof (`proof=<id>`) to prove this indirect access (`Gather` / `ArenaSlice`) bounds-safe at compile time.".to_owned(),
            format!("proof {next_proof} rule=slice_in_bounds target=0 lo=0 hi=1024 witness=0\nnode $s = ArenaSlice f64x8 proof={next_proof} a=$a b=0"),
        ),
        VerifyErrorKind::InvalidRefinementProof {
            proof_idx,
            bound_hi,
            arena_len,
        } => {
            let is_loop = ctx.frame.map(|f| f.opcode) == Some(Opcode::Loop);
            if is_loop {
                (
                    "RUL-E029",
                    Some(format!("valid proof {proof_idx} with rule=loop_bound and 1 <= hi <= {arena_len}")),
                    Some(format!("proof {proof_idx} (hi={bound_hi})")),
                    format!(
                        "Fix `proof {proof_idx}` on `Loop` to use `rule=loop_bound target=0 lo=0 hi=<1..={arena_len}> witness=0`."
                    ),
                    format!("proof {proof_idx} rule=loop_bound target=0 lo=0 hi=1024 witness=0"),
                )
            } else {
                (
                    "RUL-E029",
                    Some(format!("proof {proof_idx} bound_hi <= {arena_len}")),
                    Some(format!("proof {proof_idx} bound_hi={bound_hi}")),
                    format!(
                        "Tighten `proof {proof_idx}` upper bound `hi=` from {bound_hi} to at most {arena_len} (the declared arena/region/segment length)."
                    ),
                    format!("proof {proof_idx} rule=slice_in_bounds target=0 lo=0 hi={arena_len} witness=0"),
                )
            }
        }
        VerifyErrorKind::ProofTargetArenaMismatch {
            proof_target,
            actual_arena,
        } => {
            let target_fix = actual_arena.unwrap_or(0);
            (
                "RUL-E030",
                Some(format!("proof target={target_fix}")),
                Some(format!("proof target={proof_target} (actual origin arena={actual_arena:?})")),
                format!(
                    "Update the proof's `target=` field from {proof_target} to {target_fix} so it binds to the actual origin arena."
                ),
                format!("proof {next_proof} rule=slice_in_bounds target={target_fix} lo=0 hi=1024 witness=0"),
            )
        }
        VerifyErrorKind::ProofWitnessMismatch {
            proof_witness,
            index_node,
        } => (
            "RUL-E031",
            Some(format!("proof witness={index_node}")),
            Some(format!("proof witness={proof_witness}")),
            format!(
                "Set `witness={index_node}` on the Gather proof so it matches the index operand node #{index_node}."
            ),
            format!("proof {next_proof} rule=index_in_bounds target=0 lo=0 hi=1024 witness={index_node}"),
        ),
        VerifyErrorKind::CapabilityViolation { required, granted } => {
            let missing = required & !granted;
            let missing_sym = format_cap_mask_symbolic(missing);
            let combined_sym = format_cap_mask_symbolic(granted | required);
            (
                "RUL-E032",
                Some(format!("cap containing {missing_sym} ({required:#x})")),
                Some(format!("cap {} ({granted:#x})", format_cap_mask_symbolic(*granted))),
                format!(
                    "Missing hardware capability `{missing_sym}`. Add `{missing_sym}` to the header `cap` directive (`cap {combined_sym}`)."
                ),
                format!("cap {combined_sym}"),
            )
        }
        VerifyErrorKind::MissingCapability { required, actual } => {
            let missing = required & !actual;
            let missing_sym = format_cap_mask_symbolic(missing);
            let combined_sym = format_cap_mask_symbolic(actual | required);
            let is_loop_diverge = ctx.frame.map(|f| f.opcode) == Some(Opcode::Loop)
                && (*required == CAP_DIVERGE);
            if is_loop_diverge {
                (
                    "RUL-E033",
                    Some("Loop with `proof=<id>` (`rule=loop_bound`) or `cap` containing `DIVERGE`".to_owned()),
                    Some(format!(
                        "Loop with proof=0 and cap {}",
                        format_cap_mask_symbolic(*actual)
                    )),
                    format!(
                        "Unbounded `Loop` requires either a `loop_bound` proof witness (`proof {next_proof} rule=loop_bound target=0 lo=0 hi=1024 witness=0` attached via `proof={next_proof}` on `Loop`) OR capability `DIVERGE` (`cap {combined_sym}`)."
                    ),
                    format!(
                        "proof {next_proof} rule=loop_bound target=0 lo=0 hi=1024 witness=0\nnode $loop = Loop i64x1 proof={next_proof} a=0 b=0"
                    ),
                )
            } else {
                (
                    "RUL-E033",
                    Some(format!("cap containing {missing_sym} ({required:#x})")),
                    Some(format!("cap {} ({actual:#x})", format_cap_mask_symbolic(*actual))),
                    format!(
                        "Instruction requires capability `{missing_sym}`. Update the header directive to `cap {combined_sym}`."
                    ),
                    format!("cap {combined_sym}"),
                )
            }
        }
        VerifyErrorKind::LocalSlotOutOfRange { slot } => (
            "RUL-E034",
            Some("local slot in 0..64".to_owned()),
            Some(format!("local slot {slot}")),
            format!(
                "Local slot {slot} exceeds the 64-slot register file (`0..64`). Use a slot index in `0..=63`."
            ),
            "node $v = LocalGet i64x1 a=0 b=0".to_owned(),
        ),
        VerifyErrorKind::UninitializedLocalRead { slot } => (
            "RUL-E035",
            Some(format!("local slot {slot} definitely initialized on all incoming paths")),
            Some(format!("uninitialized LocalGet from slot {slot}")),
            format!(
                "Initialize local slot {slot} via `LocalSet` on all control-flow paths before reading it with `LocalGet a={slot}`."
            ),
            format!("node $init = ConstI64 i64x1 const_i64=0\nnode $set = LocalSet i64x1 a={slot} b=$init"),
        ),
        VerifyErrorKind::LocalTypeMismatch {
            slot,
            expected,
            actual,
        } => {
            let exp_lane = scalar_lane_rls(*expected);
            (
                "RUL-E036",
                Some(format!("local slot {slot} type {expected:?} ({exp_lane})")),
                Some(format!("{actual:?}")),
                format!(
                    "Local slot {slot} was established as `{}` ({exp_lane}), not `{}`. Cast the value with `Cast {exp_lane}` or store it in a fresh local slot.",
                    elem_rls_name(*expected),
                    elem_rls_name(*actual)
                ),
                format!("node $c = Cast {exp_lane} a=$val b=0\nnode $s = LocalSet {exp_lane} a={slot} b=$c"),
            )
        }
        VerifyErrorKind::ScopedValueEscaped { input_node } => (
            "RUL-E037",
            Some("SSA operand defined in current or enclosing visible scope".to_owned()),
            Some(format!("sealed inner-scope operand #{input_node}")),
            format!(
                "Operand #{input_node} is sealed inside a closed inner block/branch. Save it into a typed local (`LocalSet`) before `End`, or return it as the block result via `block_sig`."
            ),
            "node $save = LocalSet i64x1 a=0 b=$inner\nnode $end = End i64x1 a=0 b=0\nnode $out = LocalGet i64x1 a=0 b=0".to_owned(),
        ),
        VerifyErrorKind::InvalidControlFlow(reason) => {
            let (exp, act, hint, fix) = build_control_flow_guidance(ctx, reason);
            ("RUL-E038", exp, act, hint, fix)
        }
        VerifyErrorKind::InvalidRegionDecl { slot, reason } => (
            "RUL-E039",
            Some(format!("valid region_decl for slot {slot} (0..64, lo <= hi, witness=<elem>:<role>)")),
            Some(format!("slot {slot}: {reason}")),
            format!("Fix `region_decl` for slot {slot}: {reason}."),
            format!("proof {next_proof} rule=region_decl target={slot} lo=0 hi=1024 witness=u8:plain"),
        ),
        VerifyErrorKind::UnknownRegion(slot) => (
            "RUL-E040",
            Some(format!("declared region slot {slot}")),
            Some(format!("undeclared region slot {slot}")),
            format!(
                "Declare region slot {slot} with a `region_decl` proof entry before accessing it."
            ),
            format!("proof {next_proof} rule=region_decl target={slot} lo=0 hi=1024 witness=u8:plain"),
        ),
        VerifyErrorKind::InvalidFuncSig {
            func_id: fid,
            reason,
        } => {
            if func_id.is_none() {
                func_id = u16::try_from(*fid).ok();
            }
            (
                "RUL-E041",
                Some(format!("valid dense func_sig for func #{fid}")),
                Some(format!("func #{fid}: {reason}")),
                format!("Fix `func_sig` declaration for function #{fid}: {reason}."),
                format!("proof {next_proof} rule=func_sig target={fid} lo=0 hi=0 witness=i64"),
            )
        }
        VerifyErrorKind::UnknownFunction(fid) => (
            "RUL-E042",
            Some(format!("declared func_sig for func #{fid}")),
            Some(format!("undeclared func #{fid}")),
            format!(
                "Declare function #{fid} with a `func_sig` proof entry and define `node $f{fid} = Func ... a={fid} b=0` (or `import func <name> {fid}`)."
            ),
            format!("proof {next_proof} rule=func_sig target={fid} lo=0 hi=0 witness=i64"),
        ),
        VerifyErrorKind::FunctionTooLarge {
            func_id: fid,
            node_count,
        } => {
            if func_id.is_none() {
                func_id = Some(*fid);
            }
            (
                "RUL-E043",
                Some("function node count <= 65535 (MAX_FUNC_NODES)".to_owned()),
                Some(format!("func #{fid} has {node_count} nodes")),
                format!(
                    "Function #{fid} has {node_count} nodes, exceeding MAX_FUNC_NODES (65,535). Split it into helper functions."
                ),
                format!("proof {next_proof} rule=func_sig target={} lo=0 hi=0 witness=i64", fid.saturating_add(1)),
            )
        }
        VerifyErrorKind::MutationUnderLiveLease { slot } => {
            let lane = ctx.lookup_region_lane(*slot);
            let slot_label = ctx
                .lookup_link_name(LinkSymbolKind::Region, *slot)
                .map_or_else(
                    || format!("region slot {slot}"),
                    |name| format!("region slot {slot} ('{name}')"),
                );
            (
                "RUL-E044",
                Some(format!("{slot_label} in Owned state")),
                Some(format!("{slot_label} in Leased state")),
                format!(
                    "Cannot mutate or re-lease {slot_label} while a read lease (`RegionLease`) is live. Insert `RegionEndLease` for slot {slot} before mutating."
                ),
                format!("node $end_lease_{slot} = RegionEndLease {lane} a={slot} b=0"),
            )
        }
        VerifyErrorKind::UseOfMovedRegion { slot } => {
            let lane = ctx.lookup_region_lane(*slot);
            let slot_label = ctx
                .lookup_link_name(LinkSymbolKind::Region, *slot)
                .map_or_else(
                    || format!("region slot {slot}"),
                    |name| format!("region slot {slot} ('{name}')"),
                );
            (
                "RUL-E045",
                Some(format!("{slot_label} in Owned or Leased state")),
                Some(format!("{slot_label} in Moved state")),
                format!(
                    "Cannot access {slot_label} after it was dropped or moved. Re-allocate it with `RegionNew` on slot {slot} before use (or remove the premature `RegionDrop`/`RegionMove`)."
                ),
                format!("node $reinit_{slot} = RegionNew {lane} a={slot} b=$len"),
            )
        }
        VerifyErrorKind::RegionOutsideFootprint { slot } => {
            let fid = func_id.unwrap_or(0);
            (
                "RUL-E046",
                Some(format!("region slot {slot} declared in func #{fid} footprint (func_region_effect)")),
                Some(format!("slot {slot} missing from func #{fid} footprint")),
                format!(
                    "Function #{fid} accesses region slot {slot} outside its declared footprint. Add `proof {next_proof} rule=func_region_effect func={fid} slot={slot} pre=owned post=owned` (or `pre=leased post=leased` for read-only access)."
                ),
                format!(
                    "proof {next_proof} rule=func_region_effect func={fid} slot={slot} pre=owned post=owned"
                ),
            )
        }
        VerifyErrorKind::CalleeFootprintExceedsCaller {
            callee_func_id,
            extra_mask,
        } => {
            let caller_fid = func_id.unwrap_or(0);
            let slots = format_slot_list(*extra_mask);
            let fix_lines: Vec<String> = slots
                .iter()
                .enumerate()
                .map(|(i, s)| {
                    format!(
                        "proof {} rule=func_region_effect func={caller_fid} slot={s} pre=owned post=owned",
                        next_proof + i
                    )
                })
                .collect();
            (
                "RUL-E047",
                Some(format!("caller func #{caller_fid} footprint containing callee #{callee_func_id} slots {slots:?}")),
                Some(format!("missing slots {slots:?} (mask {extra_mask:#x})")),
                format!(
                    "Caller func #{caller_fid} must declare every region slot in callee func #{callee_func_id}'s footprint (`func_region_effect` for slot(s) {slots:?})."
                ),
                if fix_lines.is_empty() {
                    format!("proof {next_proof} rule=func_region_effect func={caller_fid} slot=0 pre=owned post=owned")
                } else {
                    fix_lines.join("\n")
                },
            )
        }
        VerifyErrorKind::RegionTypestateMismatch {
            expected_owned,
            expected_leased,
            actual_owned,
            actual_leased,
        } => {
            let (exp, act, hint, fix) = build_region_typestate_guidance(
                ctx,
                *expected_owned,
                *expected_leased,
                *actual_owned,
                *actual_leased,
                false,
            );
            ("RUL-E048", Some(exp), Some(act), hint, fix)
        }
        VerifyErrorKind::LoopTypestateInvariantViolation {
            expected_owned,
            expected_leased,
            actual_owned,
            actual_leased,
        } => {
            let (exp, act, hint, fix) = build_region_typestate_guidance(
                ctx,
                *expected_owned,
                *expected_leased,
                *actual_owned,
                *actual_leased,
                true,
            );
            ("RUL-E049", Some(exp), Some(act), hint, fix)
        }
        VerifyErrorKind::InvalidRegionEffect {
            func_id: fid,
            reason,
        } => {
            if func_id.is_none() {
                func_id = Some(*fid);
            }
            (
                "RUL-E050",
                Some(format!("valid func_region_effect for func #{fid}")),
                Some(format!("func #{fid}: {reason}")),
                format!(
                    "Fix `proof K rule=func_region_effect` for function #{fid}: {reason}. Use `slot=none` for an empty footprint or declare each accessed slot once with valid `pre`/`post` (`owned|leased|moved`)."
                ),
                format!(
                    "proof {next_proof} rule=func_region_effect func={fid} slot=0 pre=owned post=owned"
                ),
            )
        }
        VerifyErrorKind::InvalidConstDataTable { reason } => (
            "RUL-E051",
            Some("valid data seg / br_table / call_table declaration".to_owned()),
            Some((*reason).to_owned()),
            format!("Fix constant-data or dispatch table metadata: {reason}."),
            "data seg 0 \"hello\"".to_owned(),
        ),
        VerifyErrorKind::UnknownConstDataSeg(seg_id) => (
            "RUL-E052",
            Some(format!("declared data seg {seg_id}")),
            Some(format!("undeclared data seg {seg_id}")),
            format!("Declare `data seg {seg_id} \"...\"` before referencing it in `ConstDataLen`/`ConstDataLoad`."),
            format!("data seg {seg_id} \"data\""),
        ),
        VerifyErrorKind::UnknownBrTable(bt_id) => (
            "RUL-E053",
            Some(format!("declared br_table {bt_id}")),
            Some(format!("undeclared br_table {bt_id}")),
            format!("Declare `br_table {bt_id} default=0 targets=0` before using `BrTable b={bt_id}`."),
            format!("br_table {bt_id} default=0 targets=0"),
        ),
        VerifyErrorKind::DuplicateBrTableUse { br_table_id } => (
            "RUL-E054",
            Some(format!("single BrTable consumer for br_table {br_table_id}")),
            Some(format!("br_table {br_table_id} referenced more than once")),
            "Each `br_table` ID may be used by only one `BrTable` instruction. Declare a new `br_table` ID for the second dispatch.".to_owned(),
            format!("br_table {} default=0 targets=0", br_table_id.saturating_add(1)),
        ),
        VerifyErrorKind::UnknownCallTable(ct_id) => (
            "RUL-E055",
            Some(format!("declared call_table {ct_id}")),
            Some(format!("undeclared call_table {ct_id}")),
            format!("Declare `call_table {ct_id} funcs=0` before using `CallIndirect table={ct_id}`."),
            format!("call_table {ct_id} funcs=0"),
        ),
        VerifyErrorKind::UnresolvedImport {
            kind,
            local_id,
            name,
        } => {
            let kind_s = link_kind_rls(*kind);
            (
                "RUL-E056",
                Some(format!("resolved {kind_s} symbol '{name}' (or module-mode verification)")),
                Some(format!("unresolved import {kind_s} {name} {local_id}")),
                format!(
                    "Symbol `{name}` (`import {kind_s} {name} {local_id}`) is an unresolved module import. Verify as a library with `rul check --module <file>` (or MCP `mode=\"module\"`), or link it against an exporting module with `rul link`."
                ),
                format!("rul check --module <file.rls>  # or link with: export {kind_s} {name} 0"),
            )
        }
        VerifyErrorKind::InvalidLinkMetadata { reason } => {
            if reason.contains("duplicate export") {
                if let Some((kind, dup_name, first_id, second_id)) = ctx.find_duplicate_export() {
                    let kind_s = link_kind_rls(kind);
                    (
                        "RUL-E057",
                        Some("unique export symbol names within module".to_owned()),
                        Some(format!(
                            "duplicate export {kind_s} '{dup_name}' (local IDs {first_id} and {second_id})"
                        )),
                        format!(
                            "Export symbol `{dup_name}` is declared multiple times in this module (IDs {first_id} and {second_id}). Rename or remove the duplicate `export {kind_s} {dup_name} {second_id}` directive."
                        ),
                        format!("export {kind_s} {dup_name}_2 {second_id}"),
                    )
                } else {
                    (
                        "RUL-E057",
                        Some("unique export symbol names within module".to_owned()),
                        Some((*reason).to_owned()),
                        "Rename or remove the duplicate `export` directive so every exported symbol name in the module is unique.".to_owned(),
                        "export func unique_symbol_name 1".to_owned(),
                    )
                }
            } else {
                (
                    "RUL-E057",
                    Some("valid export/import module link metadata".to_owned()),
                    Some((*reason).to_owned()),
                    format!("Fix module `export`/`import` declarations: {reason}."),
                    "export func mod::entry 0".to_owned(),
                )
            }
        }
        VerifyErrorKind::InvalidChanDecl { slot, reason } => (
            "RUL-E058",
            Some(format!("valid chan_decl for channel slot {slot}")),
            Some(format!("channel slot {slot}: {reason}")),
            format!("Fix `chan_decl` for channel slot {slot}: {reason}."),
            format!("proof {next_proof} rule=chan_decl target={slot} lo=8 hi=0 witness=scalar:i64"),
        ),
        VerifyErrorKind::UnknownChannel(slot) => (
            "RUL-E059",
            Some(format!("declared channel slot {slot}")),
            Some(format!("undeclared channel slot {slot}")),
            format!("Declare channel slot {slot} with a `chan_decl` proof entry before channel ops."),
            format!("proof {next_proof} rule=chan_decl target={slot} lo=8 hi=0 witness=scalar:i64"),
        ),
        VerifyErrorKind::InvalidFfiMetadata { reason } => (
            "RUL-E060",
            Some("valid Section 5c FFI import table".to_owned()),
            Some((*reason).to_owned()),
            format!("Fix FFI import declarations: {reason}."),
            "ffi 0 lib=\"libc.so.6\" sym=\"getpid\" params=none ret=i64".to_owned(),
        ),
        VerifyErrorKind::UnknownFfiImport(ffi_id) => (
            "RUL-E061",
            Some(format!("declared ffi import id {ffi_id}")),
            Some(format!("undeclared ffi import id {ffi_id}")),
            format!(
                "Declare `ffi {ffi_id} lib=\"...\" sym=\"...\" params=... ret=...` in the header before invoking `FfiCall a={ffi_id}`."
            ),
            format!("ffi {ffi_id} lib=\"libc.so.6\" sym=\"getpid\" params=none ret=i64"),
        ),
        VerifyErrorKind::InvalidFfiUse(reason) => {
            let (exp, act, hint, fix) = build_ffi_use_guidance(ctx, diag.node_idx, reason);
            ("RUL-E062", exp, act, hint, fix)
        }
        VerifyErrorKind::FfiAliasingViolation { slot } => (
            "RUL-E063",
            Some(format!("no aliasing ptr_mut slice with another pointer arg on region slot {slot}")),
            Some(format!("aliased FFI pointer arguments on region slot {slot}")),
            format!(
                "Region slot {slot} is passed as `ptr_mut` alongside another pointer argument to the same slot in one `FfiCall`. Copy into a separate region slot or use read-only `ptr_ro` slices."
            ),
            format!(
                "proof {next_proof} rule=region_decl target={} lo=0 hi=1024 witness=u8:plain",
                slot.saturating_add(1)
            ),
        ),
        VerifyErrorKind::FfiInTaskWorker { func_id: fid } => {
            if func_id.is_none() {
                func_id = Some(*fid);
            }
            (
                "RUL-E064",
                Some(format!(
                    "TaskSpawn worker func #{fid} reaching only worker_safe=true FfiCall imports"
                )),
                Some(format!("func #{fid} reaches a main-thread-only FfiCall")),
                format!(
                    "Worker function #{fid} spawned via `TaskSpawn` may not directly or transitively execute a main-thread-only `FfiCall`. Either mark the audited thread-safe foreign function `worker_safe=true` on its `ffi` directive (Section 5c `RLFF` v2), or execute the call on the main task over a channel."
                ),
                "ffi 0 lib=\"libsqlite3.so.0\" sym=\"sqlite3_step\" params=i64 ret=i64 worker_safe=true"
                    .to_owned(),
            )
        }
        VerifyErrorKind::InvalidExportMetadata { reason } => (
            "RUL-E090",
            Some("valid Section 5d c_export matching FuncSig, Plain CallerBuf regions, and FuncRegionEffect".to_owned()),
            Some((*reason).to_owned()),
            format!(
                "Invalid Section 5d c_export contract ({reason}). Ensure every `c_export` targets a local `Func`, matches `func_sig` scalar/return types, binds pairwise-distinct `Plain` `u8`/`i64`/`f64` regions with `pre=leased post=leased` for `buf_ro` and `pre=owned post=owned` for `buf_mut`, and touches no `Input`/`Output` regions."
            ),
            "c_export 0 func=0 sym=\"rul_compute\" params=buf_ro(0),buf_mut(1),i64 ret=i64".to_owned(),
        ),
        VerifyErrorKind::InvalidFuncProofBase {
            func_id: fid,
            reason,
        } => {
            if func_id.is_none() {
                func_id = Some(*fid);
            }
            (
                "RUL-E093",
                Some(format!(
                    "unique valid func_proof_base for local func #{fid} with 1 <= window_len <= 255, witness=0, and proof_base + window_len <= proof_count"
                )),
                Some(format!("func #{fid}: {reason}")),
                format!(
                    "Invalid `func_proof_base` entry for func #{fid} ({reason}). Ensure the program uses `FuncSig`, targets a locally defined `func_id` at most once, sets `witness=0`, sets `hi` (`window_len`) in `1..=255`, and keeps `lo + hi <= total_proofs`."
                ),
                format!("proof {next_proof} rule=func_proof_base func={fid} lo=0 hi=1 witness=0"),
            )
        }
    };

    StructuredDiagnostic {
        stage: "verify",
        code,
        line: None,
        node_idx: Some(diag.node_idx),
        func_id,
        opcode,
        message: diag.to_string(),
        expected,
        actual,
        repair_hint,
        example_fix,
    }
}

// ============================================================================
// Stage 4: Verified Module Linker Diagnostics (`LinkError`: RUL-E065..=RUL-E088)
// ============================================================================

/// Maps a [`LinkError`] (without input module array context) to a [`StructuredDiagnostic`]
/// (`RUL-E065`..=`RUL-E088`).
#[must_use]
pub fn diagnose_link_error(err: &LinkError) -> StructuredDiagnostic {
    diagnose_link_error_with_modules(&[], err)
}

/// Maps a [`LinkError`] with access to the input `modules` slice (enabling deep verification
/// enrichment when `LinkError::ModuleVerifyFailed` fires) to a [`StructuredDiagnostic`]
/// (`RUL-E065`..=`RUL-E088`).
#[must_use]
#[expect(
    clippy::too_many_lines,
    reason = "exhaustive match over all 24 LinkError variants with zero wildcard catch-alls"
)]
pub fn diagnose_link_error_with_modules(
    modules: &[RulProgram],
    err: &LinkError,
) -> StructuredDiagnostic {
    let mut node_idx: Option<u32> = None;
    let mut func_id: Option<u16> = None;
    let mut opcode: Option<String> = None;

    let (code, expected, actual, repair_hint, example_fix): (
        &'static str,
        Option<String>,
        Option<String>,
        String,
        String,
    ) = match err {
        LinkError::EmptyInput => (
            "RUL-E065",
            Some("at least one input .rl or .rls module".to_owned()),
            Some("0 input modules".to_owned()),
            "Pass one or more `.rls`/`.rl` modules followed by `-o <out.rl>` to `rul link`.".to_owned(),
            "rul link stdlib/string.rls src/main.rls -o build/app.rl".to_owned(),
        ),
        LinkError::ModuleVerifyFailed {
            module_index,
            diagnostic,
        } => {
            let inner = modules
                .get(*module_index)
                .map_or_else(
                    || diagnose_verify_error_detached(diagnostic),
                    |prog| diagnose_verify_error(prog, diagnostic),
                );
            node_idx = inner.node_idx;
            func_id = inner.func_id;
            opcode = inner.opcode;
            (
                "RUL-E066",
                inner.expected,
                inner.actual,
                format!(
                    "Module #{module_index} failed verification ({}): {}",
                    inner.code, inner.repair_hint
                ),
                inner.example_fix,
            )
        }
        LinkError::InvalidLinkMetadata {
            module_index,
            error,
        } => {
            let inner = diagnose_format_error(error);
            (
                "RUL-E067",
                inner.expected,
                Some(format!("module #{module_index}: {error}")),
                format!("Module #{module_index} has invalid link_meta: {}", inner.repair_hint),
                inner.example_fix,
            )
        }
        LinkError::InvalidFfiMetadata {
            module_index,
            error,
        } => {
            let inner = diagnose_format_error(error);
            (
                "RUL-E068",
                inner.expected,
                Some(format!("module #{module_index}: {error}")),
                format!("Module #{module_index} has invalid ffi_meta: {}", inner.repair_hint),
                inner.example_fix,
            )
        }
        LinkError::ConflictingFfiImport {
            lib,
            sym,
            first_module,
            second_module,
        } => (
            "RUL-E069",
            Some(format!("identical FFI signature for ({lib}, {sym}) across all modules")),
            Some(format!("conflicting signatures in module #{first_module} vs #{second_module}")),
            format!(
                "Modules #{first_module} and #{second_module} declare conflicting signatures for C symbol `{sym}` in `{lib}`. Align `params=` and `ret=` across both modules."
            ),
            format!("ffi 0 lib=\"{lib}\" sym=\"{sym}\" params=none ret=i64"),
        ),
        LinkError::UnsupportedColumnarModule { module_index } => (
            "RUL-E070",
            Some("region/function-based linkable module without legacy ArenaDescriptors".to_owned()),
            Some(format!("module #{module_index} declares columnar ArenaDescriptor(s)")),
            format!(
                "Module #{module_index} declares top-level columnar `arena` descriptors. Convert to `RegionColumn`/`RegionDecl` inside functions to link with `rul link`."
            ),
            "proof 1 rule=region_decl target=0 lo=0 hi=4096 witness=f64:plain".to_owned(),
        ),
        LinkError::UnsupportedNonFunctionModule { module_index } => (
            "RUL-E071",
            Some("function-based module with FuncSig and Func frames".to_owned()),
            Some(format!("module #{module_index} has no Func definitions")),
            format!(
                "Module #{module_index} does not define any functions. Wrap top-level instructions in a `Func` + `func_sig` proof before linking."
            ),
            "proof 1 rule=func_sig target=0 lo=0 hi=0 witness=i64\nnode $f0 = Func i64x1 a=0 b=0".to_owned(),
        ),
        LinkError::CapabilityEscalation {
            module_index,
            module_cap,
            allowed_cap,
        } => {
            let missing = module_cap & !allowed_cap;
            let missing_sym = format_cap_mask_symbolic(missing);
            let combined_sym = format_cap_mask_symbolic(allowed_cap | module_cap);
            (
                "RUL-E072",
                Some(format!(
                    "module #{module_index} cap subset of {} ({allowed_cap:#x})",
                    format_cap_mask_symbolic(*allowed_cap)
                )),
                Some(format!(
                    "module #{module_index} requests extra capability {missing_sym} ({module_cap:#x})"
                )),
                format!(
                    "Module #{module_index} requires `{missing_sym}`, which exceeds the link capability ceiling. Explicitly grant it via `rul link --cap {combined_sym}` or update the entry module's `cap {combined_sym}` directive."
                ),
                format!("cap {combined_sym}"),
            )
        }
        LinkError::DuplicateExport {
            kind,
            name,
            first_module,
            second_module,
        } => {
            let kind_s = link_kind_rls(*kind);
            (
                "RUL-E073",
                Some(format!("unique export {kind_s} '{name}' across linked modules")),
                Some(format!(
                    "duplicate export {kind_s} '{name}' in modules #{first_module} and #{second_module}"
                )),
                format!(
                    "Modules #{first_module} and #{second_module} both export `{kind_s} {name}`. Rename or remove one `export {kind_s} {name} <id>` directive."
                ),
                format!("export {kind_s} {name}_alt 0"),
            )
        }
        LinkError::UnresolvedSymbol {
            module_index,
            kind,
            name,
        } => {
            let kind_s = link_kind_rls(*kind);
            (
                "RUL-E074",
                Some(format!("export {kind_s} '{name}' provided by one of the linked modules")),
                Some(format!("module #{module_index} imports missing {kind_s} '{name}'")),
                format!(
                    "Module #{module_index} imports `{kind_s} {name}`, but no linked module exports it. Pass the exporting module to `rul link` or add `export {kind_s} {name} <id>`."
                ),
                format!("export {kind_s} {name} 0"),
            )
        }
        LinkError::UnknownEntryExport { name } => (
            "RUL-E075",
            Some(format!("exported 0-arity function named '{name}'")),
            Some(format!("no module exports func '{name}'")),
            format!(
                "Export the entry function with `export func {name} <id>` or pass an existing export name to `--entry`."
            ),
            format!("export func {name} 0"),
        ),
        LinkError::InvalidEntryFunction { reason } => (
            "RUL-E076",
            Some("0-arity non-void entry function".to_owned()),
            Some((*reason).to_owned()),
            format!(
                "Entry function is invalid ({reason}). Declare the entry function with `lo=0 hi=0 witness=i64` (0 parameters)."
            ),
            "proof 1 rule=func_sig target=0 lo=0 hi=0 witness=i64".to_owned(),
        ),
        LinkError::FuncSigMismatch {
            name,
            importer_module,
            exporter_module,
        } => (
            "RUL-E077",
            Some(format!("matching func_sig for '{name}' in modules #{importer_module} and #{exporter_module}")),
            Some(format!("func_sig mismatch for '{name}'")),
            format!(
                "Update the imported `func_sig` for `{name}` in module #{importer_module} so its arity, parameter types, and return type match module #{exporter_module}'s export."
            ),
            "proof 1 rule=func_sig target=0 lo=1 hi=i64 witness=i64".to_owned(),
        ),
        LinkError::FuncRegionEffectMismatch {
            name,
            importer_module,
            exporter_module,
        } => (
            "RUL-E078",
            Some(format!("matching remapped func_region_effect contract for '{name}'")),
            Some(format!("func_region_effect mismatch between module #{importer_module} and #{exporter_module}")),
            format!(
                "Align `proof K rule=func_region_effect` for imported function `{name}` in module #{importer_module} with the exporter's `pre`/`post` region states in module #{exporter_module}."
            ),
            "proof 1 rule=func_region_effect func=0 slot=0 pre=owned post=owned".to_owned(),
        ),
        LinkError::RegionDeclMismatch {
            name,
            importer_module,
            exporter_module,
        } => (
            "RUL-E079",
            Some(format!("matching region_decl (elem, role, lo, hi) for '{name}'")),
            Some(format!("region_decl mismatch between module #{importer_module} and #{exporter_module}")),
            format!(
                "Update `proof K rule=region_decl` for imported region `{name}` in module #{importer_module} to match module #{exporter_module}'s `lo`, `hi`, element type, and role."
            ),
            "proof 1 rule=region_decl target=0 lo=0 hi=4096 witness=u8:plain".to_owned(),
        ),
        LinkError::ChanDeclMismatch {
            name,
            importer_module,
            exporter_module,
        } => (
            "RUL-E080",
            Some(format!("matching chan_decl (capacity, kind, elem) for '{name}'")),
            Some(format!("chan_decl mismatch between module #{importer_module} and #{exporter_module}")),
            format!(
                "Update `proof K rule=chan_decl` for imported channel `{name}` in module #{importer_module} to match module #{exporter_module}."
            ),
            "proof 1 rule=chan_decl target=0 lo=8 hi=0 witness=scalar:i64".to_owned(),
        ),
        LinkError::TooManyRegions { needed, max } => (
            "RUL-E081",
            Some(format!("at most {max} unique region slots across linked modules")),
            Some(format!("{needed} unique regions required")),
            format!(
                "Linked modules require {needed} unique regions (limit {max}). Share scratch regions via `export region`/`import region` instead of declaring separate private slots."
            ),
            "export region shared.scratch 0".to_owned(),
        ),
        LinkError::TooManyChannels { needed, max } => (
            "RUL-E082",
            Some(format!("at most {max} unique channel slots across linked modules")),
            Some(format!("{needed} unique channels required")),
            format!(
                "Linked modules require {needed} unique channels (limit {max}). Share channels via `export chan`/`import chan`."
            ),
            "export chan shared.ch 0".to_owned(),
        ),
        LinkError::ConflictingIoRegion { role } => {
            let role_s = region_role_rls(*role);
            (
                "RUL-E083",
                Some(format!("at most one distinct '{role_s}' I/O region across linked modules")),
                Some(format!("multiple distinct '{role_s}' I/O regions")),
                format!(
                    "Only one `{role_s}` I/O region may exist in a linked program. Export it from one module (`export region std.io.{role_s} 0`) and import it in the others."
                ),
                format!("import region std.io.{role_s} 0"),
            )
        }
        LinkError::TooManyFunctions { needed, max } => (
            "RUL-E084",
            Some(format!("at most {max} total functions across linked modules")),
            Some(format!("{needed} functions required")),
            format!("Total linked function count ({needed}) exceeds {max}. Remove unused functions or split binaries."),
            "rul link core.rls entry.rls -o app.rl".to_owned(),
        ),
        LinkError::ProofIndexOverflow { needed, max } => (
            "RUL-E085",
            Some(format!("at most {max} unique node-referenced proofs")),
            Some(format!("{needed} unique node-referenced proofs")),
            format!(
                "Deduplicated node-referenced proofs ({needed}) exceed the 1-based `u8` `proof_idx` limit ({max}). Consolidate identical `loop_bound` / `region_index_in_bounds` proofs."
            ),
            "proof 1 rule=loop_bound target=0 lo=0 hi=1024 witness=0".to_owned(),
        ),
        LinkError::CycleWithoutDiverge => (
            "RUL-E086",
            Some("acyclic call graph or cap containing DIVERGE".to_owned()),
            Some("inter/intra-module call cycle without DIVERGE".to_owned()),
            "A call cycle exists across linked functions while `CAP_DIVERGE` is not granted. Either break the cycle or pass `--cap DIVERGE` / add `DIVERGE` to the entry module's `cap` directive.".to_owned(),
            "cap DIVERGE".to_owned(),
        ),
        LinkError::ResourceLimitExceeded { reason } => (
            "RUL-E087",
            Some("linked image within bounded section limits".to_owned()),
            Some((*reason).to_owned()),
            format!("Linked binary exceeded a bounded resource limit ({reason}). Reduce constant data, nodes, or table sizes."),
            "rul link mod_a.rls mod_b.rls -o app.rl".to_owned(),
        ),
        LinkError::LinkedVerifyFailed(diagnostic) => {
            let inner = diagnose_verify_error_detached(diagnostic);
            node_idx = inner.node_idx;
            func_id = inner.func_id;
            opcode = inner.opcode;
            (
                "RUL-E088",
                inner.expected,
                inner.actual,
                format!(
                    "Post-link verification failed ({}): {}",
                    inner.code, inner.repair_hint
                ),
                inner.example_fix,
            )
        }
        LinkError::InvalidExportMetadata {
            module_index,
            error,
        } => {
            let inner = diagnose_format_error(error);
            (
                "RUL-E091",
                inner.expected,
                Some(format!("module #{module_index}: {error}")),
                format!(
                    "Module #{module_index} has invalid export_meta: {}",
                    inner.repair_hint
                ),
                inner.example_fix,
            )
        }
        LinkError::DuplicateCExport {
            sym,
            first_module,
            second_module,
        } => (
            "RUL-E092",
            Some(format!("unique C-ABI export symbol '{sym}' across linked modules")),
            Some(format!(
                "duplicate c_export '{sym}' in modules #{first_module} and #{second_module}"
            )),
            format!(
                "Modules #{first_module} and #{second_module} both declare `c_export` symbol `{sym}`. Rename or remove one duplicate `c_export` symbol before linking."
            ),
            format!("c_export 0 func=0 sym=\"{sym}_alt\" params=void ret=i64"),
        ),
    };

    StructuredDiagnostic {
        stage: "link",
        code,
        line: None,
        node_idx,
        func_id,
        opcode,
        message: err.to_string(),
        expected,
        actual,
        repair_hint,
        example_fix,
    }
}
