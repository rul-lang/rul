//! End-to-end CLI tests for Milestone 5c (v0.9):
//! - `rul check [--module] --json <file>`
//! - `rul link --json <mods...> -o <out.rl>`
//! - Structured JSON diagnostics with `stage`, `code`, `line`, `node_idx`, `func_id`, `opcode`,
//!   `message`, `expected`, `actual`, `repair_hint`, `example_fix` across format/assemble/verify/link stages.

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used)]
#![deny(clippy::expect_used)]
#![deny(clippy::panic)]
#![deny(clippy::todo)]
#![deny(clippy::unimplemented)]
#![deny(clippy::indexing_slicing)]

use std::collections::BTreeMap;
use std::path::Path;
use std::process::Command;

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

    fn as_i64(&self) -> Result<i64, String> {
        match self {
            Self::Num(n) => Ok(*n),
            other => Err(format!("expected JSON int, got {other:?}")),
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
            other => Err(format!("unexpected token {other:?} at {}", self.pos)),
        }
    }

    fn expect_lit(&mut self, lit: &[u8]) -> Result<(), String> {
        let slice = self
            .bytes
            .get(self.pos..self.pos + lit.len())
            .ok_or_else(|| "unexpected EOF in literal".to_owned())?;
        if slice != lit {
            return Err(format!("bad literal at {}", self.pos));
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
        s.parse::<i64>().map_err(|e| e.to_string())
    }

    fn parse_string(&mut self) -> Result<String, String> {
        if self.next_byte()? != b'"' {
            return Err("expected quote".to_owned());
        }
        let mut out = String::new();
        loop {
            let b = self.next_byte()?;
            match b {
                b'"' => return Ok(out),
                b'\\' => match self.next_byte()? {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let hex = self
                            .bytes
                            .get(self.pos..self.pos + 4)
                            .ok_or_else(|| "truncated unicode escape".to_owned())?;
                        self.pos += 4;
                        let s = std::str::from_utf8(hex).map_err(|e| e.to_string())?;
                        let code = u32::from_str_radix(s, 16).map_err(|e| e.to_string())?;
                        let ch = char::from_u32(code).ok_or_else(|| "bad scalar".to_owned())?;
                        out.push(ch);
                    }
                    other => return Err(format!("bad escape \\{}", other as char)),
                },
                c if c < 0x20 => return Err(format!("unescaped control byte {c:#x}")),
                _ => {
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
                        .ok_or_else(|| "truncated utf8".to_owned())?;
                    out.push_str(std::str::from_utf8(slice).map_err(|e| e.to_string())?);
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
                other => return Err(format!("unexpected {} in array", other as char)),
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
                return Err(format!("expected ':' after {key}"));
            }
            let val = self.parse_value()?;
            map.insert(key, val);
            self.skip_ws();
            match self.next_byte()? {
                b',' => continue,
                b'}' => return Ok(JsonVal::Obj(map)),
                other => return Err(format!("unexpected {} in object", other as char)),
            }
        }
    }
}

fn parse_single_line_json(stdout: &[u8]) -> Result<JsonVal, String> {
    let raw = std::str::from_utf8(stdout).map_err(|e| e.to_string())?;
    let trimmed = raw.trim();
    if trimmed.contains('\n') || trimmed.contains('\r') {
        return Err(format!("expected single-line JSON, got:\n{raw}"));
    }
    let mut p = JsonParser::new(trimmed);
    let val = p.parse_value()?;
    p.skip_ws();
    if p.pos != p.bytes.len() {
        return Err(format!("trailing bytes after JSON in: {trimmed}"));
    }
    Ok(val)
}

fn assert_diagnostic_shape(diag: &JsonVal) -> Result<(), String> {
    let obj = diag.as_obj()?;
    for key in [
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
        if !obj.contains_key(key) {
            return Err(format!("diagnostic missing key '{key}': {diag:?}"));
        }
    }
    assert!(!diag.field("repair_hint")?.as_str()?.is_empty());
    assert!(!diag.field("example_fix")?.as_str()?.is_empty());
    Ok(())
}

#[test]
fn test_v09_cli_check_module_and_json_diagnostics() -> Result<(), String> {
    let rul_bin = env!("CARGO_BIN_EXE_rul");
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let work_dir = std::env::temp_dir().join(format!(
        "rul_cli_diag_v09_check_{}_{nanos}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&work_dir);
    std::fs::create_dir_all(&work_dir).map_err(|e| e.to_string())?;

    // 1. `rul check --module stdlib/string.rls` succeeds in text and `--json` modes,
    //    whereas plain `rul check --json stdlib/string.rls` fails with RUL-E056 (UnresolvedImport).
    let stdlib_string = manifest_dir.join("stdlib/string.rls");
    let mod_text = Command::new(rul_bin)
        .args(["check", "--module"])
        .arg(&stdlib_string)
        .output()
        .map_err(|e| e.to_string())?;
    assert!(
        mod_text.status.success(),
        "rul check --module stdlib/string.rls failed: stderr={}",
        String::from_utf8_lossy(&mod_text.stderr)
    );
    let mod_text_out = String::from_utf8_lossy(&mod_text.stdout);
    assert!(mod_text_out.contains("[RUL CHECK OK]"));
    assert!(mod_text_out.contains("Mode=module"));

    let mod_json = Command::new(rul_bin)
        .args(["check", "--module", "--json"])
        .arg(&stdlib_string)
        .output()
        .map_err(|e| e.to_string())?;
    assert!(mod_json.status.success());
    let mod_val = parse_single_line_json(&mod_json.stdout)?;
    assert_eq!(mod_val.field("status")?.as_str()?, "ok");
    for key in [
        "file",
        "capability_mask",
        "node_count",
        "fusion_groups",
        "output_shape",
        "output_elem",
        "zero_runtime_bounds_checks",
        "verify_ns",
        "static_cost",
        "ffi_import_count",
    ] {
        let _ = mod_val.field(key)?;
    }
    assert_eq!(mod_val.field("ffi_import_count")?.as_i64()?, 0);

    // Without `--module`, stdlib/string.rls triggers RUL-E056 with `--module` repair hint.
    let unlinked_json = Command::new(rul_bin)
        .args(["check", "--json"])
        .arg(&stdlib_string)
        .output()
        .map_err(|e| e.to_string())?;
    assert!(!unlinked_json.status.success());
    let unlinked_val = parse_single_line_json(&unlinked_json.stdout)?;
    assert_eq!(unlinked_val.field("status")?.as_str()?, "error");
    assert!(!unlinked_val.field("error")?.as_str()?.is_empty());
    let diag_unlinked = unlinked_val.field("diagnostic")?;
    assert_diagnostic_shape(diag_unlinked)?;
    assert_eq!(diag_unlinked.field("stage")?.as_str()?, "verify");
    assert_eq!(diag_unlinked.field("code")?.as_str()?, "RUL-E056");
    assert!(diag_unlinked
        .field("repair_hint")?
        .as_str()?
        .contains("--module"));

    // 2. Program with 2 FFI imports reports `ffi_import_count: 2` in `rul check --json`.
    let ffi_rls = "\
cap FFI
ffi 0 lib=\"libc.so.6\" sym=\"getpid\" params=none ret=i64
ffi 1 lib=\"libc.so.6\" sym=\"getppid\" params=none ret=i64
node $p = FfiCall i64x1 a=0 b=none c=none d=none
output $p
";
    let ffi_path = work_dir.join("ffi_ok.rls");
    std::fs::write(&ffi_path, ffi_rls).map_err(|e| e.to_string())?;
    let ffi_json = Command::new(rul_bin)
        .args(["check", "--json"])
        .arg(&ffi_path)
        .output()
        .map_err(|e| e.to_string())?;
    assert!(ffi_json.status.success());
    let ffi_val = parse_single_line_json(&ffi_json.stdout)?;
    assert_eq!(ffi_val.field("status")?.as_str()?, "ok");
    assert_eq!(ffi_val.field("ffi_import_count")?.as_i64()?, 2);

    // 3. Assemble error (`RUL-E014`) includes 1-based `line` number and repair hint.
    let bad_syntax_path = work_dir.join("bad_syntax.rls");
    std::fs::write(
        &bad_syntax_path,
        "cap NONE\nnode $a = ConstI64 i64x1 const_i64=1\nnode $b = Ad i64x1 a=$a b=$a\noutput $b\n",
    )
    .map_err(|e| e.to_string())?;
    let syn_out = Command::new(rul_bin)
        .args(["check", "--json"])
        .arg(&bad_syntax_path)
        .output()
        .map_err(|e| e.to_string())?;
    assert!(!syn_out.status.success());
    let syn_val = parse_single_line_json(&syn_out.stdout)?;
    assert_eq!(syn_val.field("status")?.as_str()?, "error");
    let syn_diag = syn_val.field("diagnostic")?;
    assert_diagnostic_shape(syn_diag)?;
    assert_eq!(syn_diag.field("stage")?.as_str()?, "assemble");
    assert_eq!(syn_diag.field("code")?.as_str()?, "RUL-E014");
    assert_eq!(syn_diag.field("line")?.as_i64()?, 3);
    assert!(syn_diag.field("repair_hint")?.as_str()?.contains("Add"));

    // 4. Corrupt `.rl` binary (>= 64 bytes with bad magic) triggers `"format"` diagnostic (`RUL-E001`).
    let bad_rl_path = work_dir.join("corrupt.rl");
    std::fs::write(&bad_rl_path, [b'X'; 64]).map_err(|e| e.to_string())?;
    let fmt_out = Command::new(rul_bin)
        .args(["check", "--json"])
        .arg(&bad_rl_path)
        .output()
        .map_err(|e| e.to_string())?;
    assert!(!fmt_out.status.success());
    let fmt_val = parse_single_line_json(&fmt_out.stdout)?;
    assert_eq!(fmt_val.field("status")?.as_str()?, "error");
    let fmt_diag = fmt_val.field("diagnostic")?;
    assert_diagnostic_shape(fmt_diag)?;
    assert_eq!(fmt_diag.field("stage")?.as_str()?, "format");
    assert_eq!(fmt_diag.field("code")?.as_str()?, "RUL-E001");

    // 5. Verify error inside a function populates `func_id`, `node_idx`, `opcode`, `expected`, `actual`.
    let bad_verify_path = work_dir.join("bad_verify.rls");
    std::fs::write(
        &bad_verify_path,
        "\
cap NONE
proof 1 rule=region_decl target=0 lo=1 hi=8 witness=i64:plain
proof 2 rule=region_index_in_bounds target=0 lo=0 hi=1 witness=0
proof 3 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 4 rule=func_region_effect func=0 slot=0 pre=owned post=owned
node $f0 = Func i64x1 a=0 b=0
node $z = ConstI64 i64x1 const_i64=0
node $v = ConstI64 i64x1 const_i64=5
node $ls = RegionLease i64x1 a=0 b=0
node $st = RegionStore i64x1 proof=2 a=0 b=$z c=$v
node $e0 = End i64x1 a=$v b=1
output $f0
",
    )
    .map_err(|e| e.to_string())?;
    let ver_out = Command::new(rul_bin)
        .args(["check", "--json"])
        .arg(&bad_verify_path)
        .output()
        .map_err(|e| e.to_string())?;
    assert!(!ver_out.status.success());
    let ver_val = parse_single_line_json(&ver_out.stdout)?;
    assert_eq!(ver_val.field("status")?.as_str()?, "error");
    let ver_diag = ver_val.field("diagnostic")?;
    assert_diagnostic_shape(ver_diag)?;
    assert_eq!(ver_diag.field("stage")?.as_str()?, "verify");
    assert_eq!(ver_diag.field("code")?.as_str()?, "RUL-E044");
    assert_eq!(ver_diag.field("func_id")?.as_i64()?, 0);
    assert_eq!(ver_diag.field("node_idx")?.as_i64()?, 4);
    assert_eq!(ver_diag.field("opcode")?.as_str()?, "RegionStore");
    assert!(ver_diag
        .field("example_fix")?
        .as_str()?
        .contains("RegionEndLease"));

    let _ = std::fs::remove_dir_all(&work_dir);
    Ok(())
}

#[test]
fn test_v09_cli_link_json_ok_and_error_diagnostics() -> Result<(), String> {
    let rul_bin = env!("CARGO_BIN_EXE_rul");
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let work_dir = std::env::temp_dir().join(format!(
        "rul_cli_diag_v09_link_{}_{nanos}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&work_dir);
    std::fs::create_dir_all(&work_dir).map_err(|e| e.to_string())?;

    let lib_a = "\
cap NONE
export func math::inc 0
proof 1 rule=func_sig target=0 lo=1 hi=i64 witness=i64
node $f0 = Func i64x1 a=0 b=0
node $x = LocalGet i64x1 a=0 b=0
node $c1 = ConstI64 i64x1 const_i64=1
node $r = Add i64x1 a=$x b=$c1
node $e0 = End i64x1 a=$r b=1
output $f0
";
    let main_ok = "\
cap NONE
import func math::inc 0
export func app::main 1
proof 1 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 2 rule=func_sig target=1 lo=0 hi=0 witness=i64
node $f1 = Func i64x1 a=1 b=0
node $c41 = ConstI64 i64x1 const_i64=41
node $r = Call i64x1 a=0 b=$c41 c=none
node $e1 = End i64x1 a=$r b=1
output $f1
";
    let lib_a_path = work_dir.join("lib_a.rls");
    let main_ok_path = work_dir.join("main_ok.rls");
    let out_rl = work_dir.join("linked.rl");
    std::fs::write(&lib_a_path, lib_a).map_err(|e| e.to_string())?;
    std::fs::write(&main_ok_path, main_ok).map_err(|e| e.to_string())?;

    // 1. `rul link --json` success case
    let ok_out = Command::new(rul_bin)
        .arg("link")
        .arg("--json")
        .arg(&lib_a_path)
        .arg(&main_ok_path)
        .arg("-o")
        .arg(&out_rl)
        .arg("--entry")
        .arg("app::main")
        .output()
        .map_err(|e| e.to_string())?;
    assert!(
        ok_out.status.success(),
        "rul link --json failed: stderr={}",
        String::from_utf8_lossy(&ok_out.stderr)
    );
    let ok_val = parse_single_line_json(&ok_out.stdout)?;
    assert_eq!(ok_val.field("status")?.as_str()?, "ok");
    assert_eq!(ok_val.field("module_count")?.as_i64()?, 2);
    assert_eq!(ok_val.field("func_count")?.as_i64()?, 2);
    assert_eq!(ok_val.field("ffi_import_count")?.as_i64()?, 0);
    for key in [
        "file",
        "capability_mask",
        "node_count",
        "fusion_groups",
        "output_shape",
        "output_elem",
        "zero_runtime_bounds_checks",
        "verify_ns",
        "static_cost",
    ] {
        let _ = ok_val.field(key)?;
    }

    // 2. `rul link --json` DuplicateExport (`RUL-E073`)
    let dup_out = Command::new(rul_bin)
        .arg("link")
        .arg("--json")
        .arg(&lib_a_path)
        .arg(&lib_a_path)
        .arg("-o")
        .arg(work_dir.join("dup.rl"))
        .output()
        .map_err(|e| e.to_string())?;
    assert!(!dup_out.status.success());
    let dup_val = parse_single_line_json(&dup_out.stdout)?;
    assert_eq!(dup_val.field("status")?.as_str()?, "error");
    let dup_diag = dup_val.field("diagnostic")?;
    assert_diagnostic_shape(dup_diag)?;
    assert_eq!(dup_diag.field("stage")?.as_str()?, "link");
    assert_eq!(dup_diag.field("code")?.as_str()?, "RUL-E073");
    assert!(dup_diag
        .field("repair_hint")?
        .as_str()?
        .contains("math::inc"));

    // 3. `rul link --json` UnresolvedSymbol (`RUL-E074`)
    let unres_out = Command::new(rul_bin)
        .arg("link")
        .arg("--json")
        .arg(&main_ok_path)
        .arg("-o")
        .arg(work_dir.join("unres.rl"))
        .output()
        .map_err(|e| e.to_string())?;
    assert!(!unres_out.status.success());
    let unres_val = parse_single_line_json(&unres_out.stdout)?;
    assert_eq!(unres_val.field("status")?.as_str()?, "error");
    let unres_diag = unres_val.field("diagnostic")?;
    assert_diagnostic_shape(unres_diag)?;
    assert_eq!(unres_diag.field("stage")?.as_str()?, "link");
    assert_eq!(unres_diag.field("code")?.as_str()?, "RUL-E074");
    assert!(unres_diag
        .field("repair_hint")?
        .as_str()?
        .contains("math::inc"));

    // 4. `rul link --json` CapabilityEscalation (`RUL-E072`) names missing symbolic capability
    let lib_stdio_path = work_dir.join("lib_stdio.rls");
    std::fs::write(&lib_stdio_path, lib_a.replace("cap NONE", "cap STDIO"))
        .map_err(|e| e.to_string())?;
    let cap_out = Command::new(rul_bin)
        .arg("link")
        .arg("--json")
        .arg(&lib_stdio_path)
        .arg(&main_ok_path)
        .arg("-o")
        .arg(work_dir.join("cap_err.rl"))
        .output()
        .map_err(|e| e.to_string())?;
    assert!(!cap_out.status.success());
    let cap_val = parse_single_line_json(&cap_out.stdout)?;
    assert_eq!(cap_val.field("status")?.as_str()?, "error");
    let cap_diag = cap_val.field("diagnostic")?;
    assert_diagnostic_shape(cap_diag)?;
    assert_eq!(cap_diag.field("stage")?.as_str()?, "link");
    assert_eq!(cap_diag.field("code")?.as_str()?, "RUL-E072");
    assert!(cap_diag.field("repair_hint")?.as_str()?.contains("STDIO"));
    assert!(cap_diag.field("example_fix")?.as_str()?.contains("STDIO"));

    let _ = std::fs::remove_dir_all(&work_dir);
    Ok(())
}
