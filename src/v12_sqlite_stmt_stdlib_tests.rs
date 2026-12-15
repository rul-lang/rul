//! Issue #73: `stdlib/sqlite_stmt.rul` — generic parameterized SQLite3 statement
//! wrapper (companion to the ledger-specific `stdlib/sqlite.rul`).
//!
//! Coverage:
//! - The module is embedded in the MCP stdlib catalog as `sqlite_stmt`,
//!   assembles + `verify_module`s, keeps `cap FFI|DIVERGE`, and every FFI
//!   import is `worker_safe=true` (RLFF v2) against the canonical
//!   `libsqlite3.so.0` soname (auto-mapped to `.dylib` / `.dll` by the AOT
//!   backends), including the helpers the issue listed as missing
//!   (`sqlite3_column_text`, `sqlite3_bind_double`, `sqlite3_column_double`,
//!   `sqlite3_column_type`, `sqlite3_bind_null`, `sqlite3_exec`).
//!   `sqlite3_create_function_v2` is intentionally absent: it needs C callback
//!   function pointers, which the import-only FFI surface cannot express.
//! - End-to-end: a caller module links `sqlite_stmt`, creates two tables,
//!   enables WAL, inserts a row through prepare/bind_text/bind_int64/
//!   bind_double/bind_null/step (with reset + clear_bindings in between),
//!   reads it back through column_text/column_int64/column_double/
//!   column_type, and checks a packed checksum identically on Tier 0 and the
//!   native ELF64 AOT backend, on an in-memory DB and on a real temp-file DB
//!   (where the WAL header bytes 18/19 must read `2`).

use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::aot::{compile_rl_to_executable, run_compiled_structured_executable};
use crate::bytecode::{FfiParamKind, FfiRetKind, CAP_DIVERGE, CAP_FFI};
use crate::engine::{execute_tier0_with_io, RuntimeValue, Tier0IoEnv};
use crate::linker::{link_modules, LinkOptions};
use crate::mcp_catalog::{stdlib_module_source, STDLIB_SQLITE_STMT_RLS};
use crate::transpiler::assemble_rls;
use crate::verifier::{verify_module, verify_program};

static SQLITE_STMT_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempFileGuard(PathBuf);

impl TempFileGuard {
    fn new(tag: &str, ext: &str) -> Self {
        let seq = SQLITE_STMT_SEQ.fetch_add(1, Ordering::Relaxed);
        Self(std::env::temp_dir().join(format!(
            "rul_sqlite_stmt_{tag}_{}_{seq}.{ext}",
            std::process::id()
        )))
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
        let _ = fs::remove_file(format!("{}-wal", self.0.display()));
        let _ = fs::remove_file(format!("{}-shm", self.0.display()));
    }
}

fn scalar_bits(rv: &RuntimeValue) -> Result<u64, String> {
    match rv {
        RuntimeValue::Scalar(v) => Ok(v.to_bits()),
        RuntimeValue::TypedScalar(ts) => Ok(ts.bits),
        other => Err(format!("expected scalar runtime value, got {other:?}")),
    }
}

/// Emits `.rls` nodes writing `bytes` into region `region` starting at offset 0.
fn rls_write_u8_literal(prefix: &str, region: usize, bytes: &[u8]) -> String {
    let mut out = String::new();
    for (i, &b) in bytes.iter().enumerate() {
        let _ = writeln!(out, "node ${prefix}_i{i} = ConstI64 i64x1 const_i64={i}");
        let _ = writeln!(out, "node ${prefix}_c{i} = ConstI64 i64x1 const_i64={b}");
        let _ = writeln!(out, "node ${prefix}_v{i} = Cast u8x1 a=${prefix}_c{i} b=0");
        let _ = writeln!(
            out,
            "node ${prefix}_s{i} = RegionStore u8x1 a={region} b=${prefix}_i{i} c=${prefix}_v{i}"
        );
    }
    out
}

const DDL1: &str = "CREATE TABLE users(id INTEGER PRIMARY KEY, name TEXT, score REAL, note TEXT)";
const DDL2: &str = "CREATE TABLE orders(id INTEGER PRIMARY KEY, user_id INTEGER, total REAL)";
const INSERT_SQL: &str = "INSERT INTO users(id, name, score, note) VALUES(?, ?, ?, ?)";
const SELECT_SQL: &str = "SELECT name, id, score, note FROM users WHERE id = ?";

/// Builds the caller module source driving `stdlib/sqlite_stmt.rul` against
/// the DB at `db_path` and returning the packed checksum (see test docs).
fn build_caller_rls(db_path: &str) -> String {
    let path = db_path.as_bytes();
    let w_path = rls_write_u8_literal("wp", 1, path);
    let w_ddl1 = rls_write_u8_literal("wd1", 1, DDL1.as_bytes());
    let w_ddl2 = rls_write_u8_literal("wd2", 1, DDL2.as_bytes());
    let w_ins = rls_write_u8_literal("wi", 1, INSERT_SQL.as_bytes());
    let w_sel = rls_write_u8_literal("ws", 1, SELECT_SQL.as_bytes());
    let w_name = rls_write_u8_literal("wn", 2, b"Ada");
    let path_len = path.len();
    let ddl1_len = DDL1.len();
    let ddl2_len = DDL2.len();
    let ins_len = INSERT_SQL.len();
    let sel_len = SELECT_SQL.len();
    format!(
        r#"
cap FFI|DIVERGE
import region sqlitx.handles 0
import region sqlitx.sql 1
import region sqlitx.buf 2
import region sqlitx.null 3
import func sqlitx::init 0
import func sqlitx::open 1
import func sqlitx::close 2
import func sqlitx::exec 3
import func sqlitx::wal_enable 4
import func sqlitx::prepare 5
import func sqlitx::bind_text 6
import func sqlitx::bind_int64 7
import func sqlitx::bind_double 8
import func sqlitx::bind_null 9
import func sqlitx::step 10
import func sqlitx::reset 11
import func sqlitx::clear_bindings 12
import func sqlitx::finalize 13
import func sqlitx::column_text 14
import func sqlitx::column_int64 15
import func sqlitx::column_double 16
import func sqlitx::column_type 17
import func sqlitx::changes 18
export func app::run 19
proof 1 rule=region_decl target=0 lo=0 hi=64 witness=i64:plain
proof 2 rule=region_decl target=1 lo=0 hi=1048576 witness=u8:plain
proof 3 rule=region_decl target=2 lo=0 hi=67108864 witness=u8:plain
proof 4 rule=region_decl target=3 lo=0 hi=16 witness=u8:plain
proof 5 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 6 rule=func_sig target=1 lo=1 hi=i64 witness=i64
proof 7 rule=func_sig target=2 lo=0 hi=0 witness=i64
proof 8 rule=func_sig target=3 lo=1 hi=i64 witness=i64
proof 9 rule=func_sig target=4 lo=0 hi=0 witness=i64
proof 10 rule=func_sig target=5 lo=2 hi=i64,i64 witness=i64
proof 11 rule=func_sig target=6 lo=3 hi=i64,i64,i64 witness=i64
proof 12 rule=func_sig target=7 lo=3 hi=i64,i64,i64 witness=i64
proof 13 rule=func_sig target=8 lo=3 hi=i64,i64,f64 witness=i64
proof 14 rule=func_sig target=9 lo=2 hi=i64,i64 witness=i64
proof 15 rule=func_sig target=10 lo=1 hi=i64 witness=i64
proof 16 rule=func_sig target=11 lo=1 hi=i64 witness=i64
proof 17 rule=func_sig target=12 lo=1 hi=i64 witness=i64
proof 18 rule=func_sig target=13 lo=1 hi=i64 witness=i64
proof 19 rule=func_sig target=14 lo=2 hi=i64,i64 witness=i64
proof 20 rule=func_sig target=15 lo=2 hi=i64,i64 witness=i64
proof 21 rule=func_sig target=16 lo=2 hi=i64,i64 witness=f64
proof 22 rule=func_sig target=17 lo=2 hi=i64,i64 witness=i64
proof 23 rule=func_sig target=18 lo=0 hi=0 witness=i64
proof 24 rule=func_sig target=19 lo=0 hi=0 witness=i64
proof 25 rule=func_region_effect func=0 slot=0 pre=owned post=owned
proof 26 rule=func_region_effect func=0 slot=1 pre=owned post=owned
proof 27 rule=func_region_effect func=0 slot=2 pre=owned post=owned
proof 28 rule=func_region_effect func=0 slot=3 pre=owned post=owned
proof 29 rule=func_region_effect func=1 slot=0 pre=owned post=owned
proof 30 rule=func_region_effect func=1 slot=1 pre=owned post=owned
proof 31 rule=func_region_effect func=1 slot=3 pre=owned post=owned
proof 32 rule=func_region_effect func=2 slot=0 pre=owned post=owned
proof 33 rule=func_region_effect func=3 slot=0 pre=owned post=owned
proof 34 rule=func_region_effect func=3 slot=1 pre=owned post=owned
proof 35 rule=func_region_effect func=3 slot=3 pre=owned post=owned
proof 36 rule=func_region_effect func=4 slot=0 pre=owned post=owned
proof 37 rule=func_region_effect func=4 slot=1 pre=owned post=owned
proof 38 rule=func_region_effect func=4 slot=3 pre=owned post=owned
proof 39 rule=func_region_effect func=5 slot=0 pre=owned post=owned
proof 40 rule=func_region_effect func=5 slot=1 pre=owned post=owned
proof 41 rule=func_region_effect func=5 slot=3 pre=owned post=owned
proof 42 rule=func_region_effect func=6 slot=0 pre=owned post=owned
proof 43 rule=func_region_effect func=6 slot=2 pre=owned post=owned
proof 44 rule=func_region_effect func=7 slot=0 pre=owned post=owned
proof 45 rule=func_region_effect func=8 slot=0 pre=owned post=owned
proof 46 rule=func_region_effect func=9 slot=0 pre=owned post=owned
proof 47 rule=func_region_effect func=10 slot=0 pre=owned post=owned
proof 48 rule=func_region_effect func=11 slot=0 pre=owned post=owned
proof 49 rule=func_region_effect func=12 slot=0 pre=owned post=owned
proof 50 rule=func_region_effect func=13 slot=0 pre=owned post=owned
proof 51 rule=func_region_effect func=14 slot=0 pre=owned post=owned
proof 52 rule=func_region_effect func=14 slot=2 pre=owned post=owned
proof 53 rule=func_region_effect func=15 slot=0 pre=owned post=owned
proof 54 rule=func_region_effect func=16 slot=0 pre=owned post=owned
proof 55 rule=func_region_effect func=17 slot=0 pre=owned post=owned
proof 56 rule=func_region_effect func=18 slot=0 pre=owned post=owned
proof 57 rule=func_region_effect func=19 slot=0 pre=owned post=owned
proof 58 rule=func_region_effect func=19 slot=1 pre=owned post=owned
proof 59 rule=func_region_effect func=19 slot=2 pre=owned post=owned
proof 60 rule=func_region_effect func=19 slot=3 pre=owned post=owned
node $run = Func i64x1 a=19 b=0
node $c0 = ConstI64 i64x1 const_i64=0
node $c1 = ConstI64 i64x1 const_i64=1
node $c2 = ConstI64 i64x1 const_i64=2
node $c3 = ConstI64 i64x1 const_i64=3
node $c4 = ConstI64 i64x1 const_i64=4
node $c7 = ConstI64 i64x1 const_i64=7
node $l_path = ConstI64 i64x1 const_i64={path_len}
node $l_ddl1 = ConstI64 i64x1 const_i64={ddl1_len}
node $l_ddl2 = ConstI64 i64x1 const_i64={ddl2_len}
node $l_ins = ConstI64 i64x1 const_i64={ins_len}
node $l_sel = ConstI64 i64x1 const_i64={sel_len}
node $l_name = ConstI64 i64x1 const_i64=3
node $r_init = Call i64x1 a=0 b=none c=none
{w_path}
node $r_open = Call i64x1 a=1 b=$l_path c=none
{w_ddl1}
node $r_exec1 = Call i64x1 a=3 b=$l_ddl1 c=none
{w_ddl2}
node $r_exec2 = Call i64x1 a=3 b=$l_ddl2 c=none
node $r_wal = Call i64x1 a=4 b=none c=none
{w_ins}
node $r_prep1 = Call i64x1 a=5 b=$l_ins c=$c1
node $ca_bi0 = CallArg i64x1 a=$c7 b=none
node $r_bi0 = Call i64x1 a=7 b=$c1 c=$c1
node $r_reset = Call i64x1 a=11 b=$c1 c=none
node $r_clear = Call i64x1 a=12 b=$c1 c=none
{w_name}
node $ca_bt = CallArg i64x1 a=$l_name b=none
node $r_bt = Call i64x1 a=6 b=$c1 c=$c2
node $ca_bi = CallArg i64x1 a=$c7 b=none
node $r_bi = Call i64x1 a=7 b=$c1 c=$c1
node $f_score = ConstF64 f64x1 const=2.5
node $ca_bd = CallArg i64x1 a=$f_score b=none
node $r_bd = Call i64x1 a=8 b=$c1 c=$c3
node $r_bn = Call i64x1 a=9 b=$c1 c=$c4
node $r_step1 = Call i64x1 a=10 b=$c1 c=none
node $r_chg = Call i64x1 a=18 b=none c=none
{w_sel}
node $r_prep2 = Call i64x1 a=5 b=$l_sel c=$c2
node $ca_bi2 = CallArg i64x1 a=$c7 b=none
node $r_bi2 = Call i64x1 a=7 b=$c2 c=$c1
node $r_step2 = Call i64x1 a=10 b=$c2 c=none
node $r_ct = Call i64x1 a=14 b=$c2 c=$c0
node $rb0 = RegionLoad u8x1 a=2 b=$c0
node $rb1 = RegionLoad u8x1 a=2 b=$c1
node $rb2 = RegionLoad u8x1 a=2 b=$c2
node $cb0 = Cast i64x1 a=$rb0 b=0
node $cb1 = Cast i64x1 a=$rb1 b=0
node $cb2 = Cast i64x1 a=$rb2 b=0
node $r_ci = Call i64x1 a=15 b=$c2 c=$c1
node $r_cd = Call f64x1 a=16 b=$c2 c=$c2
node $f_two = ConstF64 f64x1 const=2.0
node $r_cd2 = Mul f64x1 a=$r_cd b=$f_two
node $r_cdi = Cast i64x1 a=$r_cd2 b=0
node $r_typn = Call i64x1 a=17 b=$c2 c=$c3
node $r_typt = Call i64x1 a=17 b=$c2 c=$c0
node $r_ctn = Call i64x1 a=14 b=$c2 c=$c3
node $r_step3 = Call i64x1 a=10 b=$c2 c=none
node $r_f1 = Call i64x1 a=13 b=$c1 c=none
node $r_f2 = Call i64x1 a=13 b=$c2 c=none
node $r_close = Call i64x1 a=2 b=none c=none
node $s01 = Add i64x1 a=$r_init b=$r_open
node $s02 = Add i64x1 a=$s01 b=$r_exec1
node $s03 = Add i64x1 a=$s02 b=$r_exec2
node $s04 = Add i64x1 a=$s03 b=$r_wal
node $s05 = Add i64x1 a=$s04 b=$r_prep1
node $s06 = Add i64x1 a=$s05 b=$r_bi0
node $s07 = Add i64x1 a=$s06 b=$r_reset
node $s08 = Add i64x1 a=$s07 b=$r_clear
node $s09 = Add i64x1 a=$s08 b=$r_bt
node $s10 = Add i64x1 a=$s09 b=$r_bi
node $s11 = Add i64x1 a=$s10 b=$r_bd
node $s12 = Add i64x1 a=$s11 b=$r_bn
node $s13 = Add i64x1 a=$s12 b=$r_step1
node $s14 = Add i64x1 a=$s13 b=$r_chg
node $s15 = Add i64x1 a=$s14 b=$r_prep2
node $s16 = Add i64x1 a=$s15 b=$r_bi2
node $s17 = Add i64x1 a=$s16 b=$r_step2
node $s18 = Add i64x1 a=$s17 b=$r_ct
node $s19 = Add i64x1 a=$s18 b=$cb0
node $s20 = Add i64x1 a=$s19 b=$cb1
node $s21 = Add i64x1 a=$s20 b=$cb2
node $s22 = Add i64x1 a=$s21 b=$r_ci
node $s23 = Add i64x1 a=$s22 b=$r_cdi
node $s24 = Add i64x1 a=$s23 b=$r_typn
node $s25 = Add i64x1 a=$s24 b=$r_typt
node $s26 = Add i64x1 a=$s25 b=$r_ctn
node $s27 = Add i64x1 a=$s26 b=$r_step3
node $s28 = Add i64x1 a=$s27 b=$r_f1
node $s29 = Add i64x1 a=$s28 b=$r_f2
node $s30 = Add i64x1 a=$s29 b=$r_close
node $ret = Return i64x1 a=$s30 b=0
node $end = End i64x1 a=0 b=0
output $run
"#
    )
}

/// Expected checksum: every rc is 0 except step1=101 (DONE), changes=1,
/// step2=100 (ROW), column_text=3 ("Ada"), buf bytes 65+100+97=262,
/// column_int64=7, column_double*2 cast=5, column_type(note)=5 (NULL),
/// column_type(name)=3 (TEXT), column_text(note)=-1 (NULL), step3=101 (DONE).
const EXPECTED_CHECKSUM: u64 = 587;

fn link_caller(db_path: &str) -> Result<crate::bytecode::RulProgram, String> {
    let stmt_src = stdlib_module_source("sqlite_stmt")
        .ok_or_else(|| "missing embedded stdlib/sqlite_stmt".to_owned())?;
    let stmt_mod = assemble_rls(stmt_src).map_err(|e| format!("assemble sqlite_stmt: {e}"))?;
    let caller =
        assemble_rls(&build_caller_rls(db_path)).map_err(|e| format!("assemble caller: {e}"))?;
    let report = link_modules(&[stmt_mod, caller], &LinkOptions::default())
        .map_err(|e| format!("link sqlite_stmt caller: {e}"))?;
    verify_program(&report.program).map_err(|e| format!("verify linked: {e}"))?;
    Ok(report.program)
}

fn run_tier0(program: &crate::bytecode::RulProgram, tag: &str) -> Result<u64, String> {
    let res = execute_tier0_with_io(
        program,
        &[],
        &Tier0IoEnv {
            args: &[],
            stdin: &[],
            cwd: None,
        },
    )
    .map_err(|e| format!("{tag}: Tier 0 failed: {e}"))?;
    if res.exit_code != 0 {
        return Err(format!("{tag}: Tier 0 exit_code {} != 0", res.exit_code));
    }
    let rep = res.report.ok_or_else(|| format!("{tag}: missing report"))?;
    scalar_bits(&rep.output)
}

fn run_aot(program: &crate::bytecode::RulProgram, tag: &str) -> Result<u64, String> {
    let exe = TempFileGuard::new(tag, "elf");
    compile_rl_to_executable(program, &exe.0)
        .map_err(|e| format!("{tag}: AOT compile failed: {e}"))?;
    let out = run_compiled_structured_executable(&exe.0, &[])
        .map_err(|e| format!("{tag}: AOT exec failed: {e}"))?;
    let bytes: [u8; 8] = out
        .get(..8)
        .and_then(|s| s.try_into().ok())
        .ok_or_else(|| format!("{tag}: AOT stdout too short: {} bytes", out.len()))?;
    Ok(u64::from_le_bytes(bytes))
}

#[test]
fn test_sqlite_stmt_stdlib_module_static_invariants() -> Result<(), String> {
    let src = stdlib_module_source("sqlite_stmt")
        .ok_or_else(|| "missing embedded stdlib/sqlite_stmt".to_owned())?;
    assert_eq!(src, STDLIB_SQLITE_STMT_RLS);
    let module = assemble_rls(src).map_err(|e| format!("assemble sqlite_stmt: {e}"))?;
    assert_eq!(module.capability_mask, CAP_FFI | CAP_DIVERGE);
    let _ = verify_module(&module).map_err(|d| format!("verify_module sqlite_stmt: {d}"))?;

    // Every import is worker_safe (RLFF v2) and the issue's missing helpers
    // are all present with the right signatures; create_function_v2 is not
    // (it needs C callbacks the import-only FFI surface cannot express).
    let meta = module
        .decode_ffi_meta()
        .map_err(|e| format!("decode ffi_meta: {e}"))?;
    assert!(meta.libs.iter().any(|l| l == "libsqlite3.so.0"));
    assert!(
        meta.imports.iter().all(|i| i.is_worker_safe()),
        "all sqlite_stmt imports must be worker_safe=true"
    );
    let syms: Vec<&str> = meta.imports.iter().map(|i| i.sym.as_str()).collect();
    for want in [
        "sqlite3_prepare_v2",
        "sqlite3_bind_text",
        "sqlite3_bind_blob",
        "sqlite3_bind_int64",
        "sqlite3_bind_double",
        "sqlite3_bind_null",
        "sqlite3_step",
        "sqlite3_reset",
        "sqlite3_clear_bindings",
        "sqlite3_column_text",
        "sqlite3_column_blob",
        "sqlite3_column_bytes",
        "sqlite3_column_int64",
        "sqlite3_column_double",
        "sqlite3_column_type",
        "sqlite3_finalize",
        "sqlite3_exec",
        "sqlite3_busy_timeout",
        "sqlite3_changes",
    ] {
        assert!(syms.contains(&want), "missing FFI import {want}");
    }
    assert!(
        !syms.contains(&"sqlite3_create_function_v2"),
        "create_function_v2 must stay unwrapped (C callbacks are not expressible)"
    );
    let bind_double = meta
        .imports
        .iter()
        .find(|i| i.sym == "sqlite3_bind_double")
        .ok_or("bind_double import")?;
    assert_eq!(bind_double.params[2], FfiParamKind::F64);
    let column_double = meta
        .imports
        .iter()
        .find(|i| i.sym == "sqlite3_column_double")
        .ok_or("column_double import")?;
    assert_eq!(column_double.ret, FfiRetKind::F64);

    // The pre-existing ledger module is untouched and still valid.
    let ledger_src = stdlib_module_source("sqlite")
        .ok_or_else(|| "missing embedded stdlib/sqlite".to_owned())?;
    let ledger = assemble_rls(ledger_src).map_err(|e| format!("assemble sqlite: {e}"))?;
    let _ = verify_module(&ledger).map_err(|d| format!("verify_module sqlite: {d}"))?;
    Ok(())
}

#[test]
fn test_sqlite_stmt_end_to_end_memory_tier0_vs_aot() -> Result<(), String> {
    let program = link_caller(":memory:")?;
    let t0 = run_tier0(&program, "sqlite_stmt_mem")?;
    assert_eq!(t0, EXPECTED_CHECKSUM, "Tier 0 in-memory checksum");
    let aot = run_aot(&program, "sqlite_stmt_mem")?;
    assert_eq!(aot, EXPECTED_CHECKSUM, "AOT in-memory checksum");
    Ok(())
}

#[test]
fn test_sqlite_stmt_end_to_end_file_wal_tier0() -> Result<(), String> {
    let db = TempFileGuard::new("wal", "db");
    let db_path = db.0.to_string_lossy().into_owned();
    let program = link_caller(&db_path)?;
    let t0 = run_tier0(&program, "sqlite_stmt_file")?;
    assert_eq!(t0, EXPECTED_CHECKSUM, "Tier 0 file checksum");
    // WAL mode persists in the database header: bytes 18/19 (write/read
    // version) are 2 in WAL mode, 1 in legacy rollback mode.
    let header = fs::read(&db.0).map_err(|e| format!("read db file: {e}"))?;
    assert!(
        header.len() >= 4096,
        "file DB must persist on disk ({} bytes)",
        header.len()
    );
    assert_eq!(
        header.get(18),
        Some(&2),
        "DB header write version must be WAL (2)"
    );
    assert_eq!(
        header.get(19),
        Some(&2),
        "DB header read version must be WAL (2)"
    );
    Ok(())
}

/// Emits an `.rls` assertion returning `fail_code` early if `got != want_const`.
fn rls_assert_eq_i64(tag: &str, got: &str, want: i64, fail_code: i64) -> String {
    format!(
        "node ${tag}_w = ConstI64 i64x1 const_i64={want}\n\
         node ${tag}_fc = ConstI64 i64x1 const_i64={fail_code}\n\
         node ${tag}_eq = CmpEq maskx1 a={got} b=${tag}_w\n\
         node ${tag}_ne = MaskNot maskx1 a=${tag}_eq b=0\n\
         node ${tag}_if = If i64x1 a=${tag}_ne b=0\n\
         node ${tag}_ret = Return i64x1 a=${tag}_fc b=0\n\
         node ${tag}_end = End i64x1 a=0 b=0\n"
    )
}

fn build_blob_and_guards_caller_rls() -> String {
    const MEM_PATH: &[u8] = b":memory:";
    const BLOB_DDL: &[u8] = b"CREATE TABLE blobs(id INTEGER PRIMARY KEY, payload BLOB, label TEXT)";
    const BLOB_INS: &[u8] = b"INSERT INTO blobs(id, payload, label) VALUES(?, ?, ?)";
    const BLOB_SEL: &[u8] = b"SELECT payload, label FROM blobs ORDER BY id ASC";
    const PAYLOAD: &[u8] = &[0xDE, 0xAD, 0xBE, 0xEF];

    let w_path = rls_write_u8_literal("bp", 1, MEM_PATH);
    let w_ddl = rls_write_u8_literal("bd", 1, BLOB_DDL);
    let w_ins = rls_write_u8_literal("bi", 1, BLOB_INS);
    let w_sel = rls_write_u8_literal("bs", 1, BLOB_SEL);
    let w_pay = rls_write_u8_literal("bpay", 2, PAYLOAD);

    let mut checks = String::new();
    // Pre-init / pre-open misuse guards
    let _ = write!(
        checks,
        "node $g_pre_step = Call i64x1 a=11 b=$c0 c=none\n{}\
         node $g_pre_bt = Call i64x1 a=21 b=$c2500 c=none\n{}\
         node $g_pre_chg = Call i64x1 a=20 b=none c=none\n{}\
         node $g_init = Call i64x1 a=0 b=none c=none\n{}\
         node $g_closed_bt = Call i64x1 a=21 b=$c2500 c=none\n{}\
         {w_path}\
         node $g_open1 = Call i64x1 a=1 b=$l_path c=none\n{}\
         node $g_open2 = Call i64x1 a=1 b=$l_path c=none\n{}\
         node $g_bt_ok = Call i64x1 a=21 b=$c2500 c=none\n{}\
         {w_ddl}\
         node $g_prep_slot0 = Call i64x1 a=5 b=$l_ddl c=$c0\n{}\
         node $g_prep_slot64 = Call i64x1 a=5 b=$l_ddl c=$c64\n{}\
         node $g_step_slot0 = Call i64x1 a=11 b=$c0 c=none\n{}\
         node $g_fin_slot0 = Call i64x1 a=14 b=$c0 c=none\n{}\
         node $g_step_unprep = Call i64x1 a=11 b=$c5 c=none\n{}\
         node $g_fin_empty = Call i64x1 a=14 b=$c5 c=none\n{}\
         node $g_ci_slot0 = Call i64x1 a=17 b=$c0 c=$c0\n{}\
         node $g_ct_unprep = Call i64x1 a=19 b=$c5 c=$c0\n{}\
         node $g_cb_unprep = Call i64x1 a=16 b=$c5 c=$c0\n{}\
         node $g_ddl = Call i64x1 a=3 b=$l_ddl c=none\n{}",
        rls_assert_eq_i64("a01", "$g_pre_step", 21, 1001),
        rls_assert_eq_i64("a02", "$g_pre_bt", 21, 1002),
        rls_assert_eq_i64("a03", "$g_pre_chg", 0, 1003),
        rls_assert_eq_i64("a04", "$g_init", 0, 1004),
        rls_assert_eq_i64("a05", "$g_closed_bt", 21, 1005),
        rls_assert_eq_i64("a06", "$g_open1", 0, 1006),
        rls_assert_eq_i64("a07", "$g_open2", 21, 1007),
        rls_assert_eq_i64("a08", "$g_bt_ok", 0, 1008),
        rls_assert_eq_i64("a09", "$g_prep_slot0", 21, 1009),
        rls_assert_eq_i64("a10", "$g_prep_slot64", 21, 1010),
        rls_assert_eq_i64("a11", "$g_step_slot0", 21, 1011),
        rls_assert_eq_i64("a12", "$g_fin_slot0", 21, 1012),
        rls_assert_eq_i64("a13", "$g_step_unprep", 21, 1013),
        rls_assert_eq_i64("a14", "$g_fin_empty", 0, 1014),
        rls_assert_eq_i64("a15", "$g_ci_slot0", 0, 1015),
        rls_assert_eq_i64("a16", "$g_ct_unprep", 0, 1016),
        rls_assert_eq_i64("a17", "$g_cb_unprep", -1, 1017),
        rls_assert_eq_i64("a18", "$g_ddl", 0, 1018),
    );

    // Prepare INSERT into slot 1; insert Row 1 (X'', ""), Row 2 (X'DEADBEEF', NULL), Row 3 (NULL, NULL)
    let _ = write!(
        checks,
        "{w_ins}\
         node $p_ins = Call i64x1 a=5 b=$l_ins c=$c1\n{}\
         node $ca_r1_id = CallArg i64x1 a=$c1 b=none\n\
         node $b_r1_id = Call i64x1 a=8 b=$c1 c=$c1\n{}\
         node $ca_r1_bl = CallArg i64x1 a=$c0 b=none\n\
         node $b_r1_bl = Call i64x1 a=7 b=$c1 c=$c2\n{}\
         node $ca_r1_tx = CallArg i64x1 a=$c0 b=none\n\
         node $b_r1_tx = Call i64x1 a=6 b=$c1 c=$c3\n{}\
         node $st_r1 = Call i64x1 a=11 b=$c1 c=none\n{}\
         node $rs_r1 = Call i64x1 a=12 b=$c1 c=none\n{}\
         node $cl_r1 = Call i64x1 a=13 b=$c1 c=none\n{}\
         {w_pay}\
         node $ca_r2_id = CallArg i64x1 a=$c2 b=none\n\
         node $b_r2_id = Call i64x1 a=8 b=$c1 c=$c1\n{}\
         node $ca_r2_bl = CallArg i64x1 a=$c4 b=none\n\
         node $b_r2_bl = Call i64x1 a=7 b=$c1 c=$c2\n{}\
         node $b_r2_nl = Call i64x1 a=10 b=$c1 c=$c3\n{}\
         node $st_r2 = Call i64x1 a=11 b=$c1 c=none\n{}\
         node $rs_r2 = Call i64x1 a=12 b=$c1 c=none\n{}\
         node $cl_r2 = Call i64x1 a=13 b=$c1 c=none\n{}\
         node $ca_r3_id = CallArg i64x1 a=$c3 b=none\n\
         node $b_r3_id = Call i64x1 a=8 b=$c1 c=$c1\n{}\
         node $b_r3_nl1 = Call i64x1 a=10 b=$c1 c=$c2\n{}\
         node $b_r3_nl2 = Call i64x1 a=10 b=$c1 c=$c3\n{}\
         node $st_r3 = Call i64x1 a=11 b=$c1 c=none\n{}",
        rls_assert_eq_i64("a19", "$p_ins", 0, 1019),
        rls_assert_eq_i64("a20", "$b_r1_id", 0, 1020),
        rls_assert_eq_i64("a21", "$b_r1_bl", 0, 1021),
        rls_assert_eq_i64("a22", "$b_r1_tx", 0, 1022),
        rls_assert_eq_i64("a23", "$st_r1", 101, 1023),
        rls_assert_eq_i64("a24", "$rs_r1", 0, 1024),
        rls_assert_eq_i64("a25", "$cl_r1", 0, 1025),
        rls_assert_eq_i64("a26", "$b_r2_id", 0, 1026),
        rls_assert_eq_i64("a27", "$b_r2_bl", 0, 1027),
        rls_assert_eq_i64("a28", "$b_r2_nl", 0, 1028),
        rls_assert_eq_i64("a29", "$st_r2", 101, 1029),
        rls_assert_eq_i64("a30", "$rs_r2", 0, 1030),
        rls_assert_eq_i64("a31", "$cl_r2", 0, 1031),
        rls_assert_eq_i64("a32", "$b_r3_id", 0, 1032),
        rls_assert_eq_i64("a33", "$b_r3_nl1", 0, 1033),
        rls_assert_eq_i64("a34", "$b_r3_nl2", 0, 1034),
        rls_assert_eq_i64("a35", "$st_r3", 101, 1035),
    );

    // Re-prepare SELECT directly into occupied slot 1 (tests auto-finalize), then read all 3 rows
    let _ = write!(
        checks,
        "{w_sel}\
         node $p_sel = Call i64x1 a=5 b=$l_sel c=$c1\n{}\
         node $s_row1 = Call i64x1 a=11 b=$c1 c=none\n{}\
         node $t_r1_c0 = Call i64x1 a=19 b=$c1 c=$c0\n{}\
         node $n_r1_c0 = Call i64x1 a=18 b=$c1 c=$c0\n{}\
         node $b_r1_c0 = Call i64x1 a=16 b=$c1 c=$c0\n{}\
         node $t_r1_c1 = Call i64x1 a=19 b=$c1 c=$c1\n{}\
         node $x_r1_c1 = Call i64x1 a=15 b=$c1 c=$c1\n{}\
         node $s_row2 = Call i64x1 a=11 b=$c1 c=none\n{}\
         node $t_r2_c0 = Call i64x1 a=19 b=$c1 c=$c0\n{}\
         node $b_r2_c0 = Call i64x1 a=16 b=$c1 c=$c0\n{}\
         node $ld0 = RegionLoad u8x1 a=2 b=$c0\n\
         node $ld1 = RegionLoad u8x1 a=2 b=$c1\n\
         node $ld2 = RegionLoad u8x1 a=2 b=$c2\n\
         node $ld3 = RegionLoad u8x1 a=2 b=$c3\n\
         node $i0 = Cast i64x1 a=$ld0 b=0\n\
         node $i1 = Cast i64x1 a=$ld1 b=0\n\
         node $i2 = Cast i64x1 a=$ld2 b=0\n\
         node $i3 = Cast i64x1 a=$ld3 b=0\n\
         node $sum01 = Add i64x1 a=$i0 b=$i1\n\
         node $sum02 = Add i64x1 a=$sum01 b=$i2\n\
         node $sum03 = Add i64x1 a=$sum02 b=$i3\n{}\
         node $t_r2_c1 = Call i64x1 a=19 b=$c1 c=$c1\n{}\
         node $x_r2_c1 = Call i64x1 a=15 b=$c1 c=$c1\n{}\
         node $s_row3 = Call i64x1 a=11 b=$c1 c=none\n{}\
         node $t_r3_c0 = Call i64x1 a=19 b=$c1 c=$c0\n{}\
         node $b_r3_c0 = Call i64x1 a=16 b=$c1 c=$c0\n{}\
         node $s_eof = Call i64x1 a=11 b=$c1 c=none\n{}\
         node $g_close = Call i64x1 a=2 b=none c=none\n{}",
        rls_assert_eq_i64("a36", "$p_sel", 0, 1036),
        rls_assert_eq_i64("a37", "$s_row1", 100, 1037),
        rls_assert_eq_i64("a38", "$t_r1_c0", 4, 1038),
        rls_assert_eq_i64("a39", "$n_r1_c0", 0, 1039),
        rls_assert_eq_i64("a40", "$b_r1_c0", 0, 1040),
        rls_assert_eq_i64("a41", "$t_r1_c1", 3, 1041),
        rls_assert_eq_i64("a42", "$x_r1_c1", 0, 1042),
        rls_assert_eq_i64("a43", "$s_row2", 100, 1043),
        rls_assert_eq_i64("a44", "$t_r2_c0", 4, 1044),
        rls_assert_eq_i64("a45", "$b_r2_c0", 4, 1045),
        rls_assert_eq_i64("a46", "$sum03", 824, 1046),
        rls_assert_eq_i64("a47", "$t_r2_c1", 5, 1047),
        rls_assert_eq_i64("a48", "$x_r2_c1", -1, 1048),
        rls_assert_eq_i64("a49", "$s_row3", 100, 1049),
        rls_assert_eq_i64("a50", "$t_r3_c0", 5, 1050),
        rls_assert_eq_i64("a51", "$b_r3_c0", -1, 1051),
        rls_assert_eq_i64("a52", "$s_eof", 101, 1052),
        rls_assert_eq_i64("a53", "$g_close", 0, 1053),
    );

    let path_len = MEM_PATH.len();
    let ddl_len = BLOB_DDL.len();
    let ins_len = BLOB_INS.len();
    let sel_len = BLOB_SEL.len();

    format!(
        r#"
cap FFI|DIVERGE
import region sqlitx.handles 0
import region sqlitx.sql 1
import region sqlitx.buf 2
import region sqlitx.null 3
import func sqlitx::init 0
import func sqlitx::open 1
import func sqlitx::close 2
import func sqlitx::exec 3
import func sqlitx::wal_enable 4
import func sqlitx::prepare 5
import func sqlitx::bind_text 6
import func sqlitx::bind_blob 7
import func sqlitx::bind_int64 8
import func sqlitx::bind_double 9
import func sqlitx::bind_null 10
import func sqlitx::step 11
import func sqlitx::reset 12
import func sqlitx::clear_bindings 13
import func sqlitx::finalize 14
import func sqlitx::column_text 15
import func sqlitx::column_blob 16
import func sqlitx::column_int64 17
import func sqlitx::column_bytes 18
import func sqlitx::column_type 19
import func sqlitx::changes 20
import func sqlitx::busy_timeout 21
export func app::run 22
proof 1 rule=region_decl target=0 lo=0 hi=64 witness=i64:plain
proof 2 rule=region_decl target=1 lo=0 hi=1048576 witness=u8:plain
proof 3 rule=region_decl target=2 lo=0 hi=67108864 witness=u8:plain
proof 4 rule=region_decl target=3 lo=0 hi=16 witness=u8:plain
proof 5 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 6 rule=func_sig target=1 lo=1 hi=i64 witness=i64
proof 7 rule=func_sig target=2 lo=0 hi=0 witness=i64
proof 8 rule=func_sig target=3 lo=1 hi=i64 witness=i64
proof 9 rule=func_sig target=4 lo=0 hi=0 witness=i64
proof 10 rule=func_sig target=5 lo=2 hi=i64,i64 witness=i64
proof 11 rule=func_sig target=6 lo=3 hi=i64,i64,i64 witness=i64
proof 12 rule=func_sig target=7 lo=3 hi=i64,i64,i64 witness=i64
proof 13 rule=func_sig target=8 lo=3 hi=i64,i64,i64 witness=i64
proof 14 rule=func_sig target=9 lo=3 hi=i64,i64,f64 witness=i64
proof 15 rule=func_sig target=10 lo=2 hi=i64,i64 witness=i64
proof 16 rule=func_sig target=11 lo=1 hi=i64 witness=i64
proof 17 rule=func_sig target=12 lo=1 hi=i64 witness=i64
proof 18 rule=func_sig target=13 lo=1 hi=i64 witness=i64
proof 19 rule=func_sig target=14 lo=1 hi=i64 witness=i64
proof 20 rule=func_sig target=15 lo=2 hi=i64,i64 witness=i64
proof 21 rule=func_sig target=16 lo=2 hi=i64,i64 witness=i64
proof 22 rule=func_sig target=17 lo=2 hi=i64,i64 witness=i64
proof 23 rule=func_sig target=18 lo=2 hi=i64,i64 witness=i64
proof 24 rule=func_sig target=19 lo=2 hi=i64,i64 witness=i64
proof 25 rule=func_sig target=20 lo=0 hi=0 witness=i64
proof 26 rule=func_sig target=21 lo=1 hi=i64 witness=i64
proof 27 rule=func_sig target=22 lo=0 hi=0 witness=i64
proof 28 rule=func_region_effect func=0 slot=0 pre=owned post=owned
proof 29 rule=func_region_effect func=0 slot=1 pre=owned post=owned
proof 30 rule=func_region_effect func=0 slot=2 pre=owned post=owned
proof 31 rule=func_region_effect func=0 slot=3 pre=owned post=owned
proof 32 rule=func_region_effect func=1 slot=0 pre=owned post=owned
proof 33 rule=func_region_effect func=1 slot=1 pre=owned post=owned
proof 34 rule=func_region_effect func=1 slot=3 pre=owned post=owned
proof 35 rule=func_region_effect func=2 slot=0 pre=owned post=owned
proof 36 rule=func_region_effect func=3 slot=0 pre=owned post=owned
proof 37 rule=func_region_effect func=3 slot=1 pre=owned post=owned
proof 38 rule=func_region_effect func=3 slot=3 pre=owned post=owned
proof 39 rule=func_region_effect func=4 slot=0 pre=owned post=owned
proof 40 rule=func_region_effect func=4 slot=1 pre=owned post=owned
proof 41 rule=func_region_effect func=4 slot=3 pre=owned post=owned
proof 42 rule=func_region_effect func=5 slot=0 pre=owned post=owned
proof 43 rule=func_region_effect func=5 slot=1 pre=owned post=owned
proof 44 rule=func_region_effect func=5 slot=3 pre=owned post=owned
proof 45 rule=func_region_effect func=6 slot=0 pre=owned post=owned
proof 46 rule=func_region_effect func=6 slot=2 pre=owned post=owned
proof 47 rule=func_region_effect func=7 slot=0 pre=owned post=owned
proof 48 rule=func_region_effect func=7 slot=2 pre=owned post=owned
proof 49 rule=func_region_effect func=8 slot=0 pre=owned post=owned
proof 50 rule=func_region_effect func=9 slot=0 pre=owned post=owned
proof 51 rule=func_region_effect func=10 slot=0 pre=owned post=owned
proof 52 rule=func_region_effect func=11 slot=0 pre=owned post=owned
proof 53 rule=func_region_effect func=12 slot=0 pre=owned post=owned
proof 54 rule=func_region_effect func=13 slot=0 pre=owned post=owned
proof 55 rule=func_region_effect func=14 slot=0 pre=owned post=owned
proof 56 rule=func_region_effect func=15 slot=0 pre=owned post=owned
proof 57 rule=func_region_effect func=15 slot=2 pre=owned post=owned
proof 58 rule=func_region_effect func=16 slot=0 pre=owned post=owned
proof 59 rule=func_region_effect func=16 slot=2 pre=owned post=owned
proof 60 rule=func_region_effect func=17 slot=0 pre=owned post=owned
proof 61 rule=func_region_effect func=18 slot=0 pre=owned post=owned
proof 62 rule=func_region_effect func=19 slot=0 pre=owned post=owned
proof 63 rule=func_region_effect func=20 slot=0 pre=owned post=owned
proof 64 rule=func_region_effect func=21 slot=0 pre=owned post=owned
proof 65 rule=func_region_effect func=22 slot=0 pre=owned post=owned
proof 66 rule=func_region_effect func=22 slot=1 pre=owned post=owned
proof 67 rule=func_region_effect func=22 slot=2 pre=owned post=owned
proof 68 rule=func_region_effect func=22 slot=3 pre=owned post=owned
node $run = Func i64x1 a=22 b=0
node $c0 = ConstI64 i64x1 const_i64=0
node $c1 = ConstI64 i64x1 const_i64=1
node $c2 = ConstI64 i64x1 const_i64=2
node $c3 = ConstI64 i64x1 const_i64=3
node $c4 = ConstI64 i64x1 const_i64=4
node $c5 = ConstI64 i64x1 const_i64=5
node $c64 = ConstI64 i64x1 const_i64=64
node $c2500 = ConstI64 i64x1 const_i64=2500
node $l_path = ConstI64 i64x1 const_i64={path_len}
node $l_ddl = ConstI64 i64x1 const_i64={ddl_len}
node $l_ins = ConstI64 i64x1 const_i64={ins_len}
node $l_sel = ConstI64 i64x1 const_i64={sel_len}
{checks}
node $ok = ConstI64 i64x1 const_i64=777
node $ret = Return i64x1 a=$ok b=0
node $end = End i64x1 a=0 b=0
output $run
"#
    )
}

#[test]
fn test_sqlite_stmt_empty_blob_vs_null_and_misuse_guards_tier0_vs_aot() -> Result<(), String> {
    let stmt_src = stdlib_module_source("sqlite_stmt")
        .ok_or_else(|| "missing embedded stdlib/sqlite_stmt".to_owned())?;
    let stmt_mod = assemble_rls(stmt_src).map_err(|e| format!("assemble sqlite_stmt: {e}"))?;
    let caller = assemble_rls(&build_blob_and_guards_caller_rls())
        .map_err(|e| format!("assemble blob/guards caller: {e}"))?;
    let report = link_modules(&[stmt_mod, caller], &LinkOptions::default())
        .map_err(|e| format!("link blob/guards caller: {e}"))?;
    verify_program(&report.program).map_err(|e| format!("verify linked: {e}"))?;

    let t0 = run_tier0(&report.program, "sqlite_stmt_blob_guards")?;
    assert_eq!(t0, 777, "Tier 0 blob + misuse guards failed at check {t0}");
    let aot = run_aot(&report.program, "sqlite_stmt_blob_guards")?;
    assert_eq!(aot, 777, "AOT blob + misuse guards failed at check {aot}");
    Ok(())
}
