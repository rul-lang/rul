//! Milestone 7 Slice 3 (`v1-1-proof-window-record-slab-3`):
//! - Per-function proof window (`ProofRuleKind::FuncProofBase = 14`), verifier `RUL-E093`,
//!   lossless `.rul` roundtrip, auto-relocating linker scaling beyond `> 1,000` distinct
//!   node-referenced proofs (`Tier 0 == Standalone x86_64 ELF64 == dlopen(ET_DYN .so)` + `AArch64` emission).
//! - Deterministic single-pass `.rul` `const` & `record` byte-offset schema lowerer.
//! - Generational slab allocator (`stdlib/slab.rul`) + `record` CRM workload, 10,000+ alloc/free
//!   reuse cycles, ABA/UAF rejection & immediate trap `71`, generation saturation retirement,
//!   `ET_DYN .so` compatibility, and `rul-mcp` integration.

use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use std::time::Instant;

use crate::aot::{
    compile_rl_to_executable, compile_shared_lib_elf64_bytes_for_target,
    compile_structured_to_elf64_bytes, compile_to_elf64_bytes_for_target,
    run_compiled_structured_executable, AotError, AotTarget,
};
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use crate::aot::{compile_shared_lib_elf64_for_target, generate_c_header};
use crate::aot_aarch64::compile_aarch64_to_elf64_bytes;
use crate::bytecode::{
    ElemType, Opcode, ProofEntry, ProofRuleKind, RulFormatError, RulProgram, CAP_NONE, RL_MAGIC,
    RL_MAGIC_V1_1, RUL_ABI_OK,
};
use crate::diagnostics::{diagnose_verify_error, DIAGNOSTIC_CODE_COUNT};
use crate::engine::{
    eval_structured_tier0_unverified_for_test, execute_tier0_export_call,
    execute_tier0_interpreter, ExecError, RuntimeValue,
};
use crate::linker::{link_modules, link_shared_modules, LinkOptions};
use crate::mcp::RulMcpServer;
use crate::mcp_catalog::{stdlib_module_source, STDLIB_SLAB_RUL};
use crate::transpiler::{assemble_rul, disassemble_rl, program_to_rul, RulError};
use crate::verifier::{
    verify_module, verify_program, verify_shared_library, ValueShape, VerifiedSummary,
    VerifyErrorKind,
};

static V11_SLICE3_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn unique_tmp_dir(tag: &str) -> Result<PathBuf, String> {
    let seq = V11_SLICE3_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("rul_v11_s3_{tag}_{}_{seq}", std::process::id()));
    fs::create_dir_all(&dir).map_err(|e| format!("create_dir_all {}: {e}", dir.display()))?;
    Ok(dir)
}

fn scalar_i64_from_report(val: &RuntimeValue) -> Result<i64, String> {
    match val {
        RuntimeValue::TypedScalar(ts) => ts
            .as_i64()
            .ok_or_else(|| format!("expected I64 scalar, got {ts:?}")),
        other => Err(format!("expected I64 scalar, got {other:?}")),
    }
}

fn run_tier0_eq_aot_i64(program: &RulProgram, tag: &str) -> Result<i64, String> {
    let report =
        execute_tier0_interpreter(program, &[]).map_err(|e| format!("tier0 failed: {e}"))?;
    let expected = scalar_i64_from_report(&report.output)?;

    let dir = unique_tmp_dir(tag)?;
    let exe_path = dir.join(format!("{tag}.elf"));
    compile_rl_to_executable(program, &exe_path).map_err(|e| format!("aot compile failed: {e}"))?;
    let stdout_res = run_compiled_structured_executable(&exe_path, &[]);
    let _ = fs::remove_dir_all(&dir);
    let stdout = stdout_res.map_err(|e| format!("aot exec failed: {e}"))?;
    let bytes: [u8; 8] = stdout
        .as_slice()
        .try_into()
        .map_err(|_e| format!("expected 8-byte stdout, got {} bytes", stdout.len()))?;
    let actual = i64::from_le_bytes(bytes);
    if actual != expected {
        return Err(format!(
            "Tier 0 ({expected}) != ELF64 AOT ({actual}) for {tag}"
        ));
    }
    Ok(actual)
}

fn assert_tier0_eq_aot_trap71(program: &RulProgram, tag: &str) -> Result<(), String> {
    let t0_err = execute_tier0_interpreter(program, &[]);
    match t0_err {
        Err(ExecError::RegionBoundsOutOfRange { .. }) => {}
        other => {
            return Err(format!(
                "{tag}: expected Tier 0 RegionBoundsOutOfRange (trap 71), got {other:?}"
            ));
        }
    }
    let dir = unique_tmp_dir(tag)?;
    let exe_path = dir.join(format!("{tag}.elf"));
    compile_rl_to_executable(program, &exe_path).map_err(|e| format!("aot compile failed: {e}"))?;
    let aot_res = run_compiled_structured_executable(&exe_path, &[]);
    let _ = fs::remove_dir_all(&dir);
    match aot_res {
        Err(AotError::GatherOutOfBounds) => Ok(()),
        other => Err(format!(
            "{tag}: expected AOT GatherOutOfBounds (exit 71), got {other:?}"
        )),
    }
}

fn build_worker_proof_module(
    export_name: &str,
    buf_name: &str,
    bound_start: u32,
    loop_count: u32,
    reg_hi_start: u32,
    reg_count: u32,
) -> Result<RulProgram, String> {
    let mut s = String::with_capacity(16 * 1024);
    let _ = writeln!(s, "cap 0x0");
    let _ = writeln!(s, "export region {buf_name} 0");
    let _ = writeln!(s, "export func {export_name} 0");
    let _ = writeln!(s, "proof 1 rule=func_sig target=0 lo=0 hi=0 witness=i64");
    let max_reg_hi = reg_hi_start + reg_count;
    let _ = writeln!(
        s,
        "proof 2 rule=region_decl target=0 lo={max_reg_hi} hi={max_reg_hi} witness=i64:plain"
    );
    let _ = writeln!(
        s,
        "proof 3 rule=func_region_effect func=0 slot=0 pre=owned post=owned"
    );
    let mut p_idx = 4u32;
    let loop_first_p = p_idx;
    for i in 0..loop_count {
        let bound = bound_start + i;
        let _ = writeln!(
            s,
            "proof {p_idx} rule=loop_bound target=0 lo=0 hi={bound} witness=0"
        );
        p_idx += 1;
    }
    let reg_first_p = p_idx;
    for i in 0..reg_count {
        let hi = reg_hi_start + 1 + i;
        let _ = writeln!(
            s,
            "proof {p_idx} rule=region_index_in_bounds target=0 lo=0 hi={hi} witness=0"
        );
        p_idx += 1;
    }

    let _ = writeln!(s, "node $fn = Func i64x1 a=0 b=0");
    let _ = writeln!(s, "node $z = ConstI64 i64x1 const_i64=0");
    let _ = writeln!(s, "node $one = ConstI64 i64x1 const_i64=1");
    let _ = writeln!(s, "node $set_acc = LocalSet i64x1 a=0 b=$z");

    // First loop actually iterates `bound_start` times to prove LoopBound fuel uses the right window!
    let _ = writeln!(s, "node $set_i = LocalSet i64x1 a=1 b=$z");
    let _ = writeln!(s, "node $lim = ConstI64 i64x1 const_i64={bound_start}");
    let _ = writeln!(s, "node $blk0 = Block i64x1 a=0 b=0");
    let _ = writeln!(s, "node $lp0 = Loop i64x1 proof={loop_first_p} a=0 b=0");
    let _ = writeln!(s, "node $iv = LocalGet i64x1 a=1 b=0");
    let _ = writeln!(s, "node $lt = CmpLt maskx1 a=$iv b=$lim");
    let _ = writeln!(s, "node $done = MaskNot maskx1 a=$lt b=0");
    let _ = writeln!(s, "node $ex = BrIf i64x1 a=$done b=1");
    let _ = writeln!(s, "node $acc0 = LocalGet i64x1 a=0 b=0");
    let _ = writeln!(s, "node $acc1 = Add i64x1 a=$acc0 b=$one");
    let _ = writeln!(s, "node $sacc = LocalSet i64x1 a=0 b=$acc1");
    let _ = writeln!(s, "node $iv1 = Add i64x1 a=$iv b=$one");
    let _ = writeln!(s, "node $siv = LocalSet i64x1 a=1 b=$iv1");
    let _ = writeln!(s, "node $cont = Br i64x1 a=0 b=0");
    let _ = writeln!(s, "node $e_lp0 = End i64x1 a=0 b=0");
    let _ = writeln!(s, "node $e_blk0 = End i64x1 a=0 b=0");

    // Remaining `loop_count - 1` distinct LoopBound proofs (each exits immediately after 1 step).
    for i in 1..loop_count {
        let pid = loop_first_p + i;
        let _ = writeln!(s, "node $lp_{i} = Loop i64x1 proof={pid} a=0 b=0");
        let _ = writeln!(s, "node $le_{i} = End i64x1 a=0 b=0");
    }

    // Distinct RegionIndexInBounds proofs storing/loading slot 0.
    for i in 0..reg_count {
        let pid = reg_first_p + i;
        let _ = writeln!(
            s,
            "node $rs_{i} = RegionStore i64x1 proof={pid} a=0 b=$z c=$one"
        );
        let _ = writeln!(s, "node $rl_{i} = RegionLoad i64x1 proof={pid} a=0 b=$z");
        let _ = writeln!(s, "node $ra_{i} = LocalGet i64x1 a=0 b=0");
        let _ = writeln!(s, "node $rb_{i} = Add i64x1 a=$ra_{i} b=$rl_{i}");
        let _ = writeln!(s, "node $rc_{i} = LocalSet i64x1 a=0 b=$rb_{i}");
    }

    let _ = writeln!(s, "node $ret = LocalGet i64x1 a=0 b=0");
    let _ = writeln!(s, "node $end_fn = End i64x1 a=$ret b=1");
    let _ = writeln!(s, "output $fn");

    assemble_rul(&s).map_err(|e| format!("assemble {export_name}: {e}"))
}

#[test]
fn v11_func_proof_base_verifier_and_1000_proof_linker() -> Result<(), String> {
    assert_eq!(DIAGNOSTIC_CODE_COUNT, 93);

    // =========================================================================
    // 1. Negative FuncProofBase verifier checks -> RUL-E093 (`InvalidFuncProofBase`)
    // =========================================================================
    let bad_func_proof_base_cases: [(&str, &str); 8] = [
        (
            "non_func_program",
            "\
cap NONE
proof 1 rule=loop_bound target=0 lo=0 hi=4 witness=0
proof 2 rule=func_proof_base func=0 lo=0 hi=1 witness=0
node $c = ConstI64 i64x1 const_i64=1
output $c
",
        ),
        (
            "unknown_func_id",
            "\
cap NONE
proof 1 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 2 rule=func_proof_base func=1 base=0 len=1
node $f = Func i64x1 a=0 b=0
node $c = ConstI64 i64x1 const_i64=1
node $e = End i64x1 a=$c b=1
output $f
",
        ),
        (
            "imported_func_id",
            "\
cap NONE
import func ext::f 0
export func app::main 1
proof 1 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 2 rule=func_sig target=1 lo=0 hi=0 witness=i64
proof 3 rule=func_proof_base func=0 lo=0 hi=1 witness=0
node $f = Func i64x1 a=1 b=0
node $c = ConstI64 i64x1 const_i64=1
node $e = End i64x1 a=$c b=1
output $f
",
        ),
        (
            "duplicate_func_proof_base",
            "\
cap NONE
proof 1 rule=loop_bound target=0 lo=0 hi=4 witness=0
proof 2 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 3 rule=func_proof_base func=0 lo=0 hi=1 witness=0
proof 4 rule=func_proof_base func=0 lo=0 hi=1 witness=0
node $f = Func i64x1 a=0 b=0
node $c = ConstI64 i64x1 const_i64=1
node $e = End i64x1 a=$c b=1
output $f
",
        ),
        (
            "nonzero_witness",
            "\
cap NONE
proof 1 rule=loop_bound target=0 lo=0 hi=4 witness=0
proof 2 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 3 rule=func_proof_base func=0 lo=0 hi=1 witness=1
node $f = Func i64x1 a=0 b=0
node $c = ConstI64 i64x1 const_i64=1
node $e = End i64x1 a=$c b=1
output $f
",
        ),
        (
            "window_len_zero",
            "\
cap NONE
proof 1 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 2 rule=func_proof_base func=0 lo=0 hi=0 witness=0
node $f = Func i64x1 a=0 b=0
node $c = ConstI64 i64x1 const_i64=1
node $e = End i64x1 a=$c b=1
output $f
",
        ),
        (
            "window_len_256",
            "\
cap NONE
proof 1 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 2 rule=func_proof_base func=0 lo=0 hi=256 witness=0
node $f = Func i64x1 a=0 b=0
node $c = ConstI64 i64x1 const_i64=1
node $e = End i64x1 a=$c b=1
output $f
",
        ),
        (
            "window_exceeds_proof_count",
            "\
cap NONE
proof 1 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 2 rule=func_proof_base func=0 lo=2 hi=2 witness=0
node $f = Func i64x1 a=0 b=0
node $c = ConstI64 i64x1 const_i64=1
node $e = End i64x1 a=$c b=1
output $f
",
        ),
    ];

    for (name, src) in bad_func_proof_base_cases {
        let prog = assemble_rul(src).map_err(|e| format!("{name} assemble failed: {e}"))?;
        assert!(prog.uses_func_proof_base());
        assert!(prog.requires_v1_1_container());
        let res = if name == "imported_func_id" {
            verify_module(&prog)
        } else {
            verify_program(&prog)
        };
        let Err(diag) = res else {
            return Err(format!("{name}: expected InvalidFuncProofBase, got Ok"));
        };
        assert!(
            matches!(diag.kind, VerifyErrorKind::InvalidFuncProofBase { .. }),
            "{name}: expected InvalidFuncProofBase, got {:?}",
            diag.kind
        );
        let sd = diagnose_verify_error(&prog, &diag);
        assert_eq!(sd.code, "RUL-E093", "{name}: expected RUL-E093");
    }

    // u32 overflow in proof_base + window_len -> RUL-E093
    let mut ovf_prog = assemble_rul(
        "\
cap NONE
proof 1 rule=func_sig target=0 lo=0 hi=0 witness=i64
node $f = Func i64x1 a=0 b=0
node $c = ConstI64 i64x1 const_i64=1
node $e = End i64x1 a=$c b=1
output $f
",
    )
    .map_err(|e| e.to_string())?;
    ovf_prog
        .proofs
        .push(ProofEntry::func_proof_base(0, u32::MAX, 1));
    let ovf_diag = verify_program(&ovf_prog)
        .err()
        .ok_or_else(|| "expected overflow FuncProofBase error".to_owned())?;
    assert!(matches!(
        ovf_diag.kind,
        VerifyErrorKind::InvalidFuncProofBase { .. }
    ));
    assert_eq!(diagnose_verify_error(&ovf_prog, &ovf_diag).code, "RUL-E093");

    // Out-of-window node proof_idx > window_len fails closed!
    let oow_loop = assemble_rul(
        "\
cap NONE
proof 1 rule=loop_bound target=0 lo=0 hi=4 witness=0
proof 2 rule=loop_bound target=0 lo=0 hi=8 witness=0
proof 3 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 4 rule=func_proof_base func=0 lo=0 hi=1 witness=0
node $f = Func i64x1 a=0 b=0
node $lp = Loop i64x1 proof=2 a=0 b=0
node $le = End i64x1 a=0 b=0
node $c = ConstI64 i64x1 const_i64=1
node $e = End i64x1 a=$c b=1
output $f
",
    )
    .map_err(|e| e.to_string())?;
    assert!(matches!(
        verify_program(&oow_loop),
        Err(d) if matches!(d.kind, VerifyErrorKind::InvalidRefinementProof { proof_idx: 2, .. })
    ));

    // Binary minor = 0 with FuncProofBase MUST fail closed with BadMagic; minor = 1 roundtrips!
    let valid_window_prog = assemble_rul(
        "\
cap NONE
proof 1 rule=loop_bound target=0 lo=0 hi=5 witness=0
proof 2 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 3 rule=func_proof_base func=0 base=0 len=1
node $f = Func i64x1 a=0 b=0
node $lp = Loop i64x1 proof=1 a=0 b=0
node $le = End i64x1 a=0 b=0
node $c = ConstI64 i64x1 const_i64=42
node $e = End i64x1 a=$c b=1
output $f
",
    )
    .map_err(|e| e.to_string())?;
    let _ = verify_program(&valid_window_prog).map_err(|d| d.to_string())?;
    let valid_bytes = valid_window_prog.to_rl_bytes();
    assert_eq!(valid_bytes.get(0..8), Some(&RL_MAGIC_V1_1[..]));
    let decoded = RulProgram::from_rl_bytes(&valid_bytes).map_err(|e| e.to_string())?;
    assert_eq!(decoded, valid_window_prog);
    let mut forged_v10 = valid_bytes.clone();
    if let Some(m) = forged_v10.get_mut(0..8) {
        m.copy_from_slice(&RL_MAGIC);
    }
    assert_eq!(
        RulProgram::from_rl_bytes(&forged_v10),
        Err(RulFormatError::BadMagic)
    );

    // =========================================================================
    // 2. > 1,000 distinct node-referenced proofs (6 modules x 200 = 1,200 proofs!)
    //    Linked -> Roundtrip -> Tier 0 == Standalone x86_64 ELF64 == dlopen(ET_DYN .so)
    //    + AArch64 ELF64 emission
    // =========================================================================
    let mut mods: Vec<RulProgram> = Vec::with_capacity(7);
    let mut expected_total: i64 = 0;
    for m in 0..6u32 {
        let bound_start = 10 + m * 120; // 10, 130, 250, 370, 490, 610 (disjoint across all 6 mods)
        let reg_hi_start = 10 + m * 120;
        let mod_prog = build_worker_proof_module(
            &format!("w{m}::run"),
            &format!("w{m}.buf"),
            bound_start,
            100, // 100 distinct LoopBounds
            reg_hi_start,
            100, // 100 distinct RegionIndexInBounds -> 200 distinct proofs/module -> 1,200 total!
        )?;
        mods.push(mod_prog);
        expected_total += i64::from(bound_start) + 100;
    }

    // Entry executable module calling all 6 worker modules + 50 own proofs = 1,250 total unique proofs!
    let mut entry_rul = String::from("cap 0x0\n");
    for m in 0..6u32 {
        let _ = writeln!(entry_rul, "import region w{m}.buf {m}");
        let _ = writeln!(entry_rul, "import func w{m}::run {m}");
    }
    entry_rul.push_str("export func app::main 6\n");
    let mut ep = 1u32;
    let entry_loop_first = ep;
    for i in 0..50u32 {
        let bound = 5000 + i;
        let _ = writeln!(
            entry_rul,
            "proof {ep} rule=loop_bound target=0 lo=0 hi={bound} witness=0"
        );
        ep += 1;
    }
    for m in 0..6u32 {
        let max_reg_hi = (10 + m * 120) + 100;
        let _ = writeln!(
            entry_rul,
            "proof {ep} rule=region_decl target={m} lo={max_reg_hi} hi={max_reg_hi} witness=i64:plain"
        );
        ep += 1;
    }
    for m in 0..6u32 {
        let _ = writeln!(
            entry_rul,
            "proof {ep} rule=func_sig target={m} lo=0 hi=0 witness=i64"
        );
        ep += 1;
    }
    let _ = writeln!(
        entry_rul,
        "proof {ep} rule=func_sig target=6 lo=0 hi=0 witness=i64"
    );
    ep += 1;
    for m in 0..6u32 {
        let _ = writeln!(
            entry_rul,
            "proof {ep} rule=func_region_effect func={m} slot={m} pre=owned post=owned"
        );
        ep += 1;
        let _ = writeln!(
            entry_rul,
            "proof {ep} rule=func_region_effect func=6 slot={m} pre=owned post=owned"
        );
        ep += 1;
    }
    entry_rul.push_str("node $fn = Func i64x1 a=6 b=0\n");
    for i in 0..50u32 {
        let pid = entry_loop_first + i;
        let _ = writeln!(entry_rul, "node $lp_{i} = Loop i64x1 proof={pid} a=0 b=0");
        let _ = writeln!(entry_rul, "node $le_{i} = End i64x1 a=0 b=0");
    }
    entry_rul.push_str("node $c0 = Call i64x1 a=0 b=none c=none\n");
    entry_rul.push_str("node $c1 = Call i64x1 a=1 b=none c=none\n");
    entry_rul.push_str("node $s1 = Add i64x1 a=$c0 b=$c1\n");
    entry_rul.push_str("node $c2 = Call i64x1 a=2 b=none c=none\n");
    entry_rul.push_str("node $s2 = Add i64x1 a=$s1 b=$c2\n");
    entry_rul.push_str("node $c3 = Call i64x1 a=3 b=none c=none\n");
    entry_rul.push_str("node $s3 = Add i64x1 a=$s2 b=$c3\n");
    entry_rul.push_str("node $c4 = Call i64x1 a=4 b=none c=none\n");
    entry_rul.push_str("node $s4 = Add i64x1 a=$s3 b=$c4\n");
    entry_rul.push_str("node $c5 = Call i64x1 a=5 b=none c=none\n");
    entry_rul.push_str("node $s5 = Add i64x1 a=$s4 b=$c5\n");
    entry_rul.push_str("node $end = End i64x1 a=$s5 b=1\n");
    entry_rul.push_str("output $fn\n");
    let entry_mod = assemble_rul(&entry_rul).map_err(|e| format!("assemble entry: {e}"))?;

    let mut exec_mods = mods.clone();
    exec_mods.push(entry_mod);

    let linked = link_modules(
        &exec_mods,
        &LinkOptions {
            entry_export: Some("app::main".to_owned()),
            ..LinkOptions::default()
        },
    )
    .map_err(|e| format!("link 1250-proof program failed: {e}"))?;

    let node_proof_count = linked
        .program
        .proofs
        .iter()
        .filter(|p| {
            matches!(
                p.rule_kind,
                ProofRuleKind::LoopBound | ProofRuleKind::RegionIndexInBounds
            )
        })
        .count();
    let fpb_count = linked
        .program
        .proofs
        .iter()
        .filter(|p| p.rule_kind == ProofRuleKind::FuncProofBase)
        .count();
    assert!(
        node_proof_count >= 1_250,
        "expected >= 1,250 distinct node proofs, got {node_proof_count}"
    );
    assert_eq!(
        fpb_count, 7,
        "expected 7 per-function FuncProofBase windows"
    );
    assert!(linked.program.uses_func_proof_base());
    assert!(linked.program.requires_v1_1_container());
    assert_eq!(
        linked.program.to_rl_bytes().get(0..8),
        Some(&RL_MAGIC_V1_1[..])
    );

    // Lossless `program_to_rul -> assemble_rul` roundtrip and clean `disassemble_rl`.
    let rul_roundtrip = program_to_rul(&linked.program);
    assert!(rul_roundtrip.contains("rule=func_proof_base"));
    let reassembled =
        assemble_rul(&rul_roundtrip).map_err(|e| format!("roundtrip assemble failed: {e}"))?;
    assert_eq!(
        reassembled.to_rl_bytes(),
        linked.program.to_rl_bytes(),
        "program_to_rul -> assemble_rul must be bit-identical for FuncProofBase binaries"
    );
    let disasm = disassemble_rl(&linked.program);
    assert!(disasm.contains("Rule=FuncProofBase"));

    // Verify `Tier 0 == Standalone x86_64 ELF64` bit-for-bit!
    let actual_exec = run_tier0_eq_aot_i64(&linked.program, "func_proof_base_1250")?;
    assert_eq!(actual_exec, expected_total);

    // Verify AArch64 standalone ELF64 emission succeeds cleanly!
    let (a64_exe, _a64_exe_rep) =
        compile_to_elf64_bytes_for_target(&linked.program, AotTarget::AArch64Linux)
            .map_err(|e| format!("AArch64 standalone ELF64 emission failed: {e}"))?;
    assert_eq!(a64_exe.get(0..4), Some(b"\x7fELF".as_slice()));

    // Verify shared library (`ET_DYN .so`) with > 1,250 proofs across `Tier 0 == dlopen(ET_DYN .so)` + AArch64 `.so`!
    let mut shared_entry_rul = String::from("cap 0x0\n");
    for m in 0..6u32 {
        let _ = writeln!(shared_entry_rul, "import region w{m}.buf {m}");
        let _ = writeln!(shared_entry_rul, "import func w{m}::run {m}");
    }
    shared_entry_rul
        .push_str("c_export 0 func=6 sym=\"rul_run_1250_proofs\" params=none ret=i64\n");
    let mut sp = 1u32;
    let shared_loop_first = sp;
    for i in 0..50u32 {
        let bound = 7000 + i;
        let _ = writeln!(
            shared_entry_rul,
            "proof {sp} rule=loop_bound target=0 lo=0 hi={bound} witness=0"
        );
        sp += 1;
    }
    for m in 0..6u32 {
        let max_reg_hi = (10 + m * 120) + 100;
        let _ = writeln!(
            shared_entry_rul,
            "proof {sp} rule=region_decl target={m} lo={max_reg_hi} hi={max_reg_hi} witness=i64:plain"
        );
        sp += 1;
    }
    for m in 0..6u32 {
        let _ = writeln!(
            shared_entry_rul,
            "proof {sp} rule=func_sig target={m} lo=0 hi=0 witness=i64"
        );
        sp += 1;
    }
    let _ = writeln!(
        shared_entry_rul,
        "proof {sp} rule=func_sig target=6 lo=0 hi=0 witness=i64"
    );
    sp += 1;
    for m in 0..6u32 {
        let _ = writeln!(
            shared_entry_rul,
            "proof {sp} rule=func_region_effect func={m} slot={m} pre=owned post=owned"
        );
        sp += 1;
        let _ = writeln!(
            shared_entry_rul,
            "proof {sp} rule=func_region_effect func=6 slot={m} pre=owned post=owned"
        );
        sp += 1;
    }
    shared_entry_rul.push_str("node $fn = Func i64x1 a=6 b=0\n");
    for i in 0..50u32 {
        let pid = shared_loop_first + i;
        let _ = writeln!(
            shared_entry_rul,
            "node $lp_{i} = Loop i64x1 proof={pid} a=0 b=0"
        );
        let _ = writeln!(shared_entry_rul, "node $le_{i} = End i64x1 a=0 b=0");
    }
    shared_entry_rul.push_str("node $c0 = Call i64x1 a=0 b=none c=none\n");
    shared_entry_rul.push_str("node $c1 = Call i64x1 a=1 b=none c=none\n");
    shared_entry_rul.push_str("node $s1 = Add i64x1 a=$c0 b=$c1\n");
    shared_entry_rul.push_str("node $c2 = Call i64x1 a=2 b=none c=none\n");
    shared_entry_rul.push_str("node $s2 = Add i64x1 a=$s1 b=$c2\n");
    shared_entry_rul.push_str("node $c3 = Call i64x1 a=3 b=none c=none\n");
    shared_entry_rul.push_str("node $s3 = Add i64x1 a=$s2 b=$c3\n");
    shared_entry_rul.push_str("node $c4 = Call i64x1 a=4 b=none c=none\n");
    shared_entry_rul.push_str("node $s4 = Add i64x1 a=$s3 b=$c4\n");
    shared_entry_rul.push_str("node $c5 = Call i64x1 a=5 b=none c=none\n");
    shared_entry_rul.push_str("node $s5 = Add i64x1 a=$s4 b=$c5\n");
    shared_entry_rul.push_str("node $end = End i64x1 a=$s5 b=1\n");
    shared_entry_rul.push_str("output $fn\n");
    let shared_entry_mod =
        assemble_rul(&shared_entry_rul).map_err(|e| format!("assemble shared entry: {e}"))?;

    let mut shared_mods = mods;
    shared_mods.push(shared_entry_mod);
    let shared_linked = link_shared_modules(&shared_mods, None)
        .map_err(|e| format!("link_shared_modules 1250-proof failed: {e}"))?;
    let _ = verify_shared_library(&shared_linked.program).map_err(|d| d.to_string())?;
    assert!(shared_linked.program.uses_func_proof_base());

    let t0_shared =
        execute_tier0_export_call(&shared_linked.program, "rul_run_1250_proofs", &mut [])
            .map_err(|e| format!("tier0 shared export failed: {e}"))?;
    assert_eq!(t0_shared.status, RUL_ABI_OK);
    assert_eq!(t0_shared.bits, expected_total.cast_unsigned());

    // Emit AArch64 ET_DYN `.so`
    let (a64_so, _a64_so_rep) =
        compile_shared_lib_elf64_bytes_for_target(&shared_linked.program, AotTarget::AArch64Linux)
            .map_err(|e| format!("AArch64 ET_DYN emission failed: {e}"))?;
    assert_eq!(a64_so.get(0..4), Some(b"\x7fELF".as_slice()));

    // Emit native Linux x86_64 ET_DYN `.so` and invoke via real `dlopen`/`dlsym` C host!
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        let dir = unique_tmp_dir("dlopen_1250")?;
        let so_path = dir.join("libproof1250.so");
        let h_path = dir.join("proof1250.h");
        let c_path = dir.join("host.c");
        let host_bin = dir.join("host");
        compile_shared_lib_elf64_for_target(
            &shared_linked.program,
            &so_path,
            AotTarget::X86_64Linux,
        )
        .map_err(|e| format!("compile x86_64 .so failed: {e}"))?;
        let header = generate_c_header(&shared_linked.program)
            .map_err(|e| format!("generate_c_header failed: {e}"))?;
        fs::write(&h_path, header).map_err(|e| format!("write header: {e}"))?;
        let c_src = r#"
#include <dlfcn.h>
#include <stdio.h>
#include <stdint.h>
#include "proof1250.h"

typedef rul_abi_result_t (*fn_run_t)(void);

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    void *h = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!h) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 3; }
    fn_run_t fn = (fn_run_t)dlsym(h, "rul_run_1250_proofs");
    if (!fn) { fprintf(stderr, "dlsym: %s\n", dlerror()); return 4; }
    rul_abi_result_t r = fn();
    dlclose(h);
    printf("%d %llu\n", r.status, (unsigned long long)r.bits);
    return 0;
}
"#;
        fs::write(&c_path, c_src).map_err(|e| format!("write host.c: {e}"))?;
        let cc_out = Command::new("cc")
            .arg("-O2")
            .arg(&c_path)
            .arg("-I")
            .arg(&dir)
            .arg("-ldl")
            .arg("-o")
            .arg(&host_bin)
            .output()
            .map_err(|e| format!("cc spawn failed: {e}"))?;
        if !cc_out.status.success() {
            let _ = fs::remove_dir_all(&dir);
            return Err(format!(
                "cc failed: {}",
                String::from_utf8_lossy(&cc_out.stderr)
            ));
        }
        let run_out = Command::new(&host_bin)
            .arg(&so_path)
            .output()
            .map_err(|e| format!("run host failed: {e}"))?;
        let _ = fs::remove_dir_all(&dir);
        if !run_out.status.success() {
            return Err(format!(
                "dlopen host failed: {}",
                String::from_utf8_lossy(&run_out.stderr)
            ));
        }
        let stdout_s = String::from_utf8_lossy(&run_out.stdout);
        let expected_line = format!("0 {expected_total}");
        assert_eq!(
            stdout_s.trim(),
            expected_line,
            "dlopen(ET_DYN .so) result must match Tier 0 and standalone ELF64"
        );
    }

    // Re-linking a module that ALREADY carries FuncProofBase entries must succeed cleanly!
    let relink_mod = assemble_rul(
        "\
cap NONE
export func prewin::f 0
proof 1 rule=loop_bound target=0 lo=0 hi=7 witness=0
proof 2 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 3 rule=func_proof_base func=0 lo=0 hi=1 witness=0
node $f = Func i64x1 a=0 b=0
node $lp = Loop i64x1 proof=1 a=0 b=0
node $le = End i64x1 a=0 b=0
node $c = ConstI64 i64x1 const_i64=77
node $e = End i64x1 a=$c b=1
output $f
",
    )
    .map_err(|e| e.to_string())?;
    let relinked = link_modules(&[relink_mod], &LinkOptions::default())
        .map_err(|e| format!("relink pre-windowed module failed: {e}"))?;
    assert!(!relinked.program.uses_func_proof_base());
    assert_eq!(
        run_tier0_eq_aot_i64(&relinked.program, "relink_prewin")?,
        77
    );

    Ok(())
}

#[test]
fn v11_rul_const_and_record_schema_lowerer() -> Result<(), String> {
    // =========================================================================
    // 1. Positive single-pass `const` + `record` lowering (canonical alignment,
    //    operator precedence, hex, unary minus, i64::MIN, proof/chan/ConstI64)
    // =========================================================================
    let schema_rul = "\
cap NONE
const MAX_LEADS = 16
const HEX_MASK = 0x10
const PRECEDENCE = 2 + 3 * 4 # 14
const PARENS = (2 + 3) * 4   # 20
const NEG_VAL = -10 + 3      # -7
const MIN_CHECK = -9223372036854775808

record Lead { # CRM lead record (RFC §2.6 canonical example)
    id: i64
    stage: u8
    flags: u8
    amount_cents: i64
}

record Tag { id: i64, kind: u8; active: bool } # tail-padded to 16
record Byte3 { a: u8, b: mask, c: u8 }         # align 1, size 3
record FloatPair { x: f64, y: f64 }            # align 8, size 16

const LEAD_BUF_BYTES = MAX_LEADS * Lead.SIZE # 16 * 24 = 384

proof 1 rule=region_decl target=0 lo=Lead.SIZE hi=LEAD_BUF_BYTES witness=u8:plain
proof 2 rule=region_index_in_bounds target=0 lo=0 hi=Lead.SIZE witness=0
chan 0 cap=MAX_LEADS kind=region:u8 max=Lead.SIZE*2

node $a = ConstI64 i64x1 const_i64=Lead.id
node $b = ConstI64 i64x1 const_i64=Lead.stage
node $c = ConstI64 i64x1 const_i64=Lead.flags
node $d = ConstI64 i64x1 const_i64=Lead.amount_cents
node $e = ConstI64 i64x1 const_i64=Lead.ALIGN
node $f = ConstI64 i64x1 const_i64=Lead.SIZE
node $g = ConstI64 i64x1 const_i64=Tag.SIZE
node $h = ConstI64 i64x1 const_i64=Byte3.SIZE
node $i = ConstI64 i64x1 const_i64=FloatPair.y
node $j = ConstI64 i64x1 const=PRECEDENCE+PARENS+HEX_MASK+NEG_VAL
node $k = ConstI64 i64x1 const_i64=MIN_CHECK
node $s1 = Add i64x1 a=$a b=$b
node $s2 = Add i64x1 a=$s1 b=$c
node $s3 = Add i64x1 a=$s2 b=$d
node $s4 = Add i64x1 a=$s3 b=$e
node $s5 = Add i64x1 a=$s4 b=$f
node $s6 = Add i64x1 a=$s5 b=$g
node $s7 = Add i64x1 a=$s6 b=$h
node $s8 = Add i64x1 a=$s7 b=$i
node $s9 = Add i64x1 a=$s8 b=$j
output $s9
";
    let prog = assemble_rul(schema_rul).map_err(|e| format!("assemble schema_rul failed: {e}"))?;
    // Pure `.rul` lowering MUST produce a pure v1.0 container (minor = 0)!
    assert!(!prog.requires_v1_1_container());
    assert_eq!(prog.to_rl_bytes().get(0..8), Some(&RL_MAGIC[..]));
    let _ = verify_program(&prog).map_err(|d| d.to_string())?;

    // Check proof/chan folded bounds directly:
    assert_eq!(
        prog.proofs.first().map(|p| (p.bound_lo, p.bound_hi)),
        Some((24, 384))
    );
    assert_eq!(prog.proofs.get(1).map(|p| p.bound_hi), Some(24));
    assert_eq!(
        prog.proofs.get(2).map(|p| (p.bound_lo, p.bound_hi)),
        Some((16, 48))
    );
    // Check i64::MIN node decoded cleanly:
    assert_eq!(
        prog.nodes.get(10).map(|n| n.decode_const_i64()),
        Some(i64::MIN)
    );

    // Expected sum:
    // Lead.id(0) + Lead.stage(8) + Lead.flags(9) + Lead.amount_cents(16) + Lead.ALIGN(8) + Lead.SIZE(24)
    // + Tag.SIZE(16) + Byte3.SIZE(3) + FloatPair.y(8) + (14 + 20 + 16 - 7 = 43) = 135
    let actual = run_tier0_eq_aot_i64(&prog, "rul_const_record_lower")?;
    assert_eq!(actual, 135);

    // Verify `rul-mcp` tools (`rul_assemble_and_verify` & `rul_test_differential`) accept `const` + `record`!
    let server = RulMcpServer::new();
    let escaped = crate::mcp::escape_json_string(schema_rul);
    let resp_verify = server.handle_line(&format!(
        r#"{{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{{"name":"rul_assemble_and_verify","arguments":{{"rul_source":"{escaped}"}}}}}}"#
    ));
    assert!(
        resp_verify.contains("VERIFIED_OK"),
        "MCP rul_assemble_and_verify failed: {resp_verify}"
    );
    let resp_diff = server.handle_line(&format!(
        r#"{{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{{"name":"rul_test_differential","arguments":{{"rul_source":"{escaped}"}}}}}}"#
    ));
    assert!(
        resp_diff.contains("MATCH") || resp_diff.contains("135"),
        "MCP rul_test_differential failed: {resp_diff}"
    );

    // =========================================================================
    // 2. Negative single-pass `const` & `record` parser diagnostics -> LineParse
    // =========================================================================
    let bad_cases: [(&str, &str); 14] = [
        (
            "forward_ref_const",
            "cap NONE\nconst A = B + 1\nconst B = 2\nnode $x = ConstI64 i64x1 const_i64=A\noutput $x\n",
        ),
        (
            "duplicate_const",
            "cap NONE\nconst X = 1\nconst X = 2\nnode $x = ConstI64 i64x1 const_i64=X\noutput $x\n",
        ),
        (
            "duplicate_record",
            "cap NONE\nrecord R { a: i64 }\nrecord R { b: i64 }\nnode $x = ConstI64 i64x1 const_i64=R.SIZE\noutput $x\n",
        ),
        (
            "duplicate_field",
            "cap NONE\nrecord R { a: i64, a: u8 }\nnode $x = ConstI64 i64x1 const_i64=R.SIZE\noutput $x\n",
        ),
        (
            "reserved_const_name",
            "cap NONE\nconst true = 1\nnode $x = ConstI64 i64x1 const_i64=1\noutput $x\n",
        ),
        (
            "reserved_field_SIZE",
            "cap NONE\nrecord R { SIZE: i64 }\nnode $x = ConstI64 i64x1 const_i64=1\noutput $x\n",
        ),
        (
            "empty_record",
            "cap NONE\nrecord Empty { }\nnode $x = ConstI64 i64x1 const_i64=1\noutput $x\n",
        ),
        (
            "unknown_field_type",
            "cap NONE\nrecord Bad { x: u32 }\nnode $x = ConstI64 i64x1 const_i64=1\noutput $x\n",
        ),
        (
            "unclosed_record_brace",
            "cap NONE\nrecord Open {\n    a: i64\nnode $x = ConstI64 i64x1 const_i64=1\noutput $x\n",
        ),
        (
            "division_forbidden",
            "cap NONE\nconst D = 10 / 2\nnode $x = ConstI64 i64x1 const_i64=D\noutput $x\n",
        ),
        (
            "modulo_forbidden",
            "cap NONE\nconst M = 10 % 3\nnode $x = ConstI64 i64x1 const_i64=M\noutput $x\n",
        ),
        (
            "i64_add_overflow",
            "cap NONE\nconst OVF = 9223372036854775807 + 1\nnode $x = ConstI64 i64x1 const_i64=OVF\noutput $x\n",
        ),
        (
            "i64_mul_overflow",
            "cap NONE\nconst OVF = 3037000500 * 3037000500\nnode $x = ConstI64 i64x1 const_i64=OVF\noutput $x\n",
        ),
        (
            "proof_bound_negative",
            "cap NONE\nconst NEG = -5\nproof 1 rule=region_decl target=0 lo=NEG hi=16 witness=u8:plain\nnode $x = ConstI64 i64x1 const_i64=1\noutput $x\n",
        ),
    ];

    for (name, src) in bad_cases {
        let res = assemble_rul(src);
        assert!(
            matches!(res, Err(RulError::LineParse { .. })),
            "{name}: expected RulError::LineParse, got {res:?}"
        );
    }

    Ok(())
}

#[test]
fn v11_stdlib_slab_generational_aba_and_record_crm() -> Result<(), String> {
    // =========================================================================
    // 1. Direct stdlib/slab.rul static invariants: CAP_NONE, zero loops, lo=0 Plain regions
    // =========================================================================
    let slab_src =
        stdlib_module_source("slab").ok_or_else(|| "missing embedded stdlib/slab".to_owned())?;
    assert_eq!(slab_src, STDLIB_SLAB_RUL);
    let slab_mod = assemble_rul(slab_src).map_err(|e| format!("assemble stdlib/slab: {e}"))?;
    assert_eq!(slab_mod.capability_mask, CAP_NONE);
    assert!(
        !slab_mod.nodes.iter().any(|n| n.opcode == Opcode::Loop),
        "stdlib/slab.rul must contain zero Loop opcodes for total termination"
    );
    let _ = verify_module(&slab_mod).map_err(|d| format!("verify_module slab: {d}"))?;

    // =========================================================================
    // 2. CRM `record Lead` + `stdlib/slab.rul` workload:
    //    - 10,240 alloc/free reuse cycles
    //    - GenHandle generation monotonicity, null/double-free/stale rejection (-1)
    //    - Generation saturation retirement at 0x7FFF_FFFF (Decision D-2)
    //    - StaticCostSummary present (CAP_NONE + bounded loop)
    //    - Tier 0 == Native ELF64 AOT parity!
    // =========================================================================
    let crm_rul = "\
cap NONE
record Lead {
    id: i64
    stage: u8
    flags: u8
    amount_cents: i64
}

const CHURN_ITERS = 10240
const MAX_GEN = 0x7fffffff

import region slab.meta 0
import region slab.data 1
import func slab::init 0
import func slab::alloc 1
import func slab::free 2
import func slab::offset 3
import func slab::live_count 4
import func slab::get_u8 5
import func slab::set_u8 6
import func slab::get_i64 7
import func slab::set_i64 8
export func crm::run 9

proof 1 rule=loop_bound target=0 lo=0 hi=CHURN_ITERS witness=0
proof 2 rule=region_decl target=0 lo=0 hi=4194304 witness=i64:plain
proof 3 rule=region_decl target=1 lo=0 hi=268435456 witness=u8:plain
proof 4 rule=func_sig target=0 lo=2 hi=i64,i64 witness=i64
proof 5 rule=func_sig target=1 lo=0 hi=0 witness=i64
proof 6 rule=func_sig target=2 lo=1 hi=i64 witness=i64
proof 7 rule=func_sig target=3 lo=1 hi=i64 witness=i64
proof 8 rule=func_sig target=4 lo=0 hi=0 witness=i64
proof 9 rule=func_sig target=5 lo=2 hi=i64,i64 witness=u8
proof 10 rule=func_sig target=6 lo=3 hi=i64,i64,u8 witness=i64
proof 11 rule=func_sig target=7 lo=2 hi=i64,i64 witness=i64
proof 12 rule=func_sig target=8 lo=3 hi=i64,i64,i64 witness=i64
proof 13 rule=func_sig target=9 lo=0 hi=0 witness=i64
proof 14 rule=func_region_effect func=0 slot=0 pre=owned post=owned
proof 15 rule=func_region_effect func=0 slot=1 pre=owned post=owned
proof 16 rule=func_region_effect func=1 slot=0 pre=owned post=owned
proof 17 rule=func_region_effect func=1 slot=1 pre=owned post=owned
proof 18 rule=func_region_effect func=2 slot=0 pre=owned post=owned
proof 19 rule=func_region_effect func=3 slot=0 pre=owned post=owned
proof 20 rule=func_region_effect func=4 slot=0 pre=owned post=owned
proof 21 rule=func_region_effect func=5 slot=0 pre=owned post=owned
proof 22 rule=func_region_effect func=5 slot=1 pre=owned post=owned
proof 23 rule=func_region_effect func=6 slot=0 pre=owned post=owned
proof 24 rule=func_region_effect func=6 slot=1 pre=owned post=owned
proof 25 rule=func_region_effect func=7 slot=0 pre=owned post=owned
proof 26 rule=func_region_effect func=7 slot=1 pre=owned post=owned
proof 27 rule=func_region_effect func=8 slot=0 pre=owned post=owned
proof 28 rule=func_region_effect func=8 slot=1 pre=owned post=owned
proof 29 rule=func_region_effect func=9 slot=0 pre=owned post=owned
proof 30 rule=func_region_effect func=9 slot=1 pre=owned post=owned

node $fn = Func i64x1 a=9 b=0
node $z = ConstI64 i64x1 const_i64=0
node $one = ConstI64 i64x1 const_i64=1
node $neg1 = ConstI64 i64x1 const_i64=-1
node $stride = ConstI64 i64x1 const_i64=Lead.SIZE
node $init_slots = ConstI64 i64x1 const_i64=4
node $off_id = ConstI64 i64x1 const_i64=Lead.id
node $off_stage = ConstI64 i64x1 const_i64=Lead.stage
node $off_flags = ConstI64 i64x1 const_i64=Lead.flags
node $off_amt = ConstI64 i64x1 const_i64=Lead.amount_cents

# Init slab with Lead.SIZE (24 bytes), 4 pre-allocated slots
node $rc_init = Call i64x1 a=0 b=$stride c=$init_slots
node $init_bad = CmpEq maskx1 a=$rc_init b=$z
node $init_nb = MaskNot maskx1 a=$init_bad b=0
node $if_init = If i64x1 a=$init_nb b=0
node $e_init = Return i64x1 a=$neg1 b=0
node $end_init = End i64x1 a=0 b=0

# Null handle checks: free(0) == -1 and offset(0) == -1
node $fnull = Call i64x1 a=2 b=$z c=none
node $onull = Call i64x1 a=3 b=$z c=none
node $chk_null = Add i64x1 a=$fnull b=$onull
node $c_neg2 = ConstI64 i64x1 const_i64=-2
node $null_ok = CmpEq maskx1 a=$chk_null b=$c_neg2
node $null_bad = MaskNot maskx1 a=$null_ok b=0
node $if_null = If i64x1 a=$null_bad b=0
node $ret_null = Return i64x1 a=$neg1 b=0
node $end_null = End i64x1 a=0 b=0

# Allocate h1, populate Lead fields (including negative i64), verify reads
node $h1 = Call i64x1 a=1 b=none c=none
node $s_h1 = LocalSet i64x1 a=0 b=$h1
node $v_id1 = ConstI64 i64x1 const_i64=-987654321012345
node $v_amt1 = ConstI64 i64x1 const_i64=1234567890123
node $v_st1_i = ConstI64 i64x1 const_i64=7
node $v_st1 = Cast u8x1 a=$v_st1_i b=0
node $v_fl1_i = ConstI64 i64x1 const_i64=205
node $v_fl1 = Cast u8x1 a=$v_fl1_i b=0
node $ca1 = CallArg i64x1 a=$v_id1 b=none
node $w1 = Call i64x1 a=8 b=$h1 c=$off_id
node $ca2 = CallArg i64x1 a=$v_st1 b=none
node $w2 = Call i64x1 a=6 b=$h1 c=$off_stage
node $ca3 = CallArg i64x1 a=$v_fl1 b=none
node $w3 = Call i64x1 a=6 b=$h1 c=$off_flags
node $ca4 = CallArg i64x1 a=$v_amt1 b=none
node $w4 = Call i64x1 a=8 b=$h1 c=$off_amt

node $r_id1 = Call i64x1 a=7 b=$h1 c=$off_id
node $r_amt1 = Call i64x1 a=7 b=$h1 c=$off_amt
node $r_st1 = Call u8x1 a=5 b=$h1 c=$off_stage
node $r_fl1 = Call u8x1 a=5 b=$h1 c=$off_flags
node $r_st1_i = Cast i64x1 a=$r_st1 b=0
node $r_fl1_i = Cast i64x1 a=$r_fl1 b=0

# Free h1, confirm double-free returns -1, confirm offset(h1) == -1
node $fr1 = Call i64x1 a=2 b=$h1 c=none
node $fr1_dbl = Call i64x1 a=2 b=$h1 c=none
node $off1_stale = Call i64x1 a=3 b=$h1 c=none

# Re-allocate into the SAME slot (gen must advance from 1 to 2 -> ABA prevented!)
node $h2 = Call i64x1 a=1 b=none c=none
node $c32 = ConstI64 i64x1 const_i64=32
node $g1 = ShrU i64x1 a=$h1 b=$c32
node $g2 = ShrU i64x1 a=$h2 b=$c32
node $off1_aba = Call i64x1 a=3 b=$h1 c=none
node $fr1_aba = Call i64x1 a=2 b=$h1 c=none
node $off2_live = Call i64x1 a=3 b=$h2 c=none
node $fr2 = Call i64x1 a=2 b=$h2 c=none

# 10,240 alloc -> write -> read -> free reuse cycles!
node $s_iter = LocalSet i64x1 a=1 b=$z
node $s_sum = LocalSet i64x1 a=2 b=$z
node $lim = ConstI64 i64x1 const_i64=CHURN_ITERS
node $blk = Block i64x1 a=0 b=0
node $lp = Loop i64x1 proof=1 a=0 b=0
node $i = LocalGet i64x1 a=1 b=0
node $lt = CmpLt maskx1 a=$i b=$lim
node $done = MaskNot maskx1 a=$lt b=0
node $ex = BrIf i64x1 a=$done b=1
node $ch = Call i64x1 a=1 b=none c=none
node $ca_c = CallArg i64x1 a=$i b=none
node $wc = Call i64x1 a=8 b=$ch c=$off_amt
node $rc = Call i64x1 a=7 b=$ch c=$off_amt
node $sum0 = LocalGet i64x1 a=2 b=0
node $sum1 = Add i64x1 a=$sum0 b=$rc
node $ssum = LocalSet i64x1 a=2 b=$sum1
node $fc = Call i64x1 a=2 b=$ch c=none
node $i1 = Add i64x1 a=$i b=$one
node $si = LocalSet i64x1 a=1 b=$i1
node $br = Br i64x1 a=0 b=0
node $e_lp = End i64x1 a=0 b=0
node $e_blk = End i64x1 a=0 b=0

# Verify live_count == 0 after 10,240 cycles
node $lc0 = Call i64x1 a=4 b=none c=none

# Test Decision D-2: generation saturation retirement at MAX_GEN (0x7FFF_FFFF)
# Allocate slot 0, patch slab.meta[8] = (MAX_GEN << 1) | 1, free saturated handle, then alloc() MUST bump slot 1!
node $hsat_base = Call i64x1 a=1 b=none c=none
node $w8 = ConstI64 i64x1 const_i64=8
node $mgen = ConstI64 i64x1 const_i64=MAX_GEN
node $mgen_sh = Shl i64x1 a=$mgen b=$one
node $mgen_live = BitOr i64x1 a=$mgen_sh b=$one
node $patch_sat = RegionStore i64x1 a=0 b=$w8 c=$mgen_live
node $hsat = Shl i64x1 a=$mgen b=$c32
node $fr_sat = Call i64x1 a=2 b=$hsat c=none
node $off_sat_after = Call i64x1 a=3 b=$hsat c=none
node $h_after_retire = Call i64x1 a=1 b=none c=none
node $slot_mask = ConstI64 i64x1 const_i64=0xffffffff
node $slot_after_retire = BitAnd i64x1 a=$h_after_retire b=$slot_mask
node $lc1 = Call i64x1 a=4 b=none c=none

# Pack checksum verifying EVERY intermediate check:
# Expect:
#   r_id1 == -987654321012345 (diff 0)
#   r_amt1 == 1234567890123 (diff 0)
#   r_st1_i == 7, r_fl1_i == 205
#   fr1 == 0, fr1_dbl == -1, off1_stale == -1, off1_aba == -1, fr1_aba == -1, off2_live == 0, fr2 == 0
#   g1 == 1, g2 == 2
#   churn_sum == 10240 * 10239 / 2 = 52423680
#   lc0 == 0, fr_sat == 0, off_sat_after == -1, slot_after_retire == 1, lc1 == 1
node $d_id = Sub i64x1 a=$r_id1 b=$v_id1
node $d_amt = Sub i64x1 a=$r_amt1 b=$v_amt1
node $churn_sum = LocalGet i64x1 a=2 b=0
node $t0 = Add i64x1 a=$d_id b=$d_amt
node $t1 = Add i64x1 a=$t0 b=$r_st1_i
node $t2 = Add i64x1 a=$t1 b=$r_fl1_i
node $t3 = Add i64x1 a=$t2 b=$fr1
node $t4 = Add i64x1 a=$t3 b=$fr1_dbl
node $t5 = Add i64x1 a=$t4 b=$off1_stale
node $t6 = Add i64x1 a=$t5 b=$off1_aba
node $t7 = Add i64x1 a=$t6 b=$fr1_aba
node $t8 = Add i64x1 a=$t7 b=$off2_live
node $t9 = Add i64x1 a=$t8 b=$fr2
node $t10 = Add i64x1 a=$t9 b=$g1
node $t11 = Add i64x1 a=$t10 b=$g2
node $t12 = Add i64x1 a=$t11 b=$churn_sum
node $t13 = Add i64x1 a=$t12 b=$lc0
node $t14 = Add i64x1 a=$t13 b=$fr_sat
node $t15 = Add i64x1 a=$t14 b=$off_sat_after
node $t16 = Add i64x1 a=$t15 b=$slot_after_retire
node $t17 = Add i64x1 a=$t16 b=$lc1
node $end_fn = End i64x1 a=$t17 b=1
output $fn
";
    let crm_mod = assemble_rul(crm_rul).map_err(|e| format!("assemble crm_rul: {e}"))?;
    let linked_crm = link_modules(
        &[slab_mod.clone(), crm_mod],
        &LinkOptions {
            entry_export: Some("crm::run".to_owned()),
            ..LinkOptions::default()
        },
    )
    .map_err(|e| format!("link slab + crm failed: {e}"))?;

    let summary = verify_program(&linked_crm.program).map_err(|d| d.to_string())?;
    assert!(
        summary.static_cost.is_some(),
        "CAP_NONE slab + bounded CRM program must yield StaticCostSummary"
    );

    // Expected checksum:
    // 0 + 0 + 7 + 205 + 0 + (-1) + (-1) + (-1) + (-1) + 0 + 0 + 1 + 2 + 52423680 + 0 + 0 + (-1) + 1 + 1 = 52423892
    let expected_crm = 7 + 205 - 4 + 1 + 2 + (10_240 * 10_239 / 2) - 1 + 1 + 1;
    let actual_crm = run_tier0_eq_aot_i64(&linked_crm.program, "slab_crm_10240")?;
    assert_eq!(actual_crm, expected_crm);

    // =========================================================================
    // 3. Immediate trap 71 checks across `Tier 0 == Native AOT`:
    //    (a) stale GenHandle on slab::get_i64
    //    (b) stale GenHandle on slab::set_i64
    //    (c) null GenHandle on slab::get_u8
    //    (d) cross-slot field_off overflow on slab::get_i64 (20 + 8 > 24)
    //    (e) out-of-stride field_off on slab::set_u8 (24 >= 24)
    // =========================================================================
    let trap_cases: [(&str, &str); 5] = [
        (
            "slab_trap71_stale_get_i64",
            "\
node $h1 = Call i64x1 a=1 b=none c=none
node $fr = Call i64x1 a=2 b=$h1 c=none
node $h2 = Call i64x1 a=1 b=none c=none
node $bad = Call i64x1 a=7 b=$h1 c=$off0
node $end = End i64x1 a=$bad b=1
",
        ),
        (
            "slab_trap71_stale_set_i64",
            "\
node $h1 = Call i64x1 a=1 b=none c=none
node $fr = Call i64x1 a=2 b=$h1 c=none
node $ca = CallArg i64x1 a=$v42 b=none
node $bad = Call i64x1 a=8 b=$h1 c=$off0
node $end = End i64x1 a=$bad b=1
",
        ),
        (
            "slab_trap71_null_get_u8",
            "\
node $bad = Call u8x1 a=5 b=$z c=$off0
node $bi = Cast i64x1 a=$bad b=0
node $end = End i64x1 a=$bi b=1
",
        ),
        (
            "slab_trap71_cross_slot_i64",
            "\
node $h1 = Call i64x1 a=1 b=none c=none
node $oob_off = ConstI64 i64x1 const_i64=Lead.SIZE-4
node $bad = Call i64x1 a=7 b=$h1 c=$oob_off
node $end = End i64x1 a=$bad b=1
",
        ),
        (
            "slab_trap71_cross_slot_set_u8",
            "\
node $h1 = Call i64x1 a=1 b=none c=none
node $bval = Cast u8x1 a=$v42 b=0
node $ca = CallArg i64x1 a=$bval b=none
node $bad = Call i64x1 a=6 b=$h1 c=$stride
node $end = End i64x1 a=$bad b=1
",
        ),
    ];

    for (tag, body_snippet) in trap_cases {
        let caller = format!(
            "\
cap NONE
record Lead {{ id: i64, stage: u8, flags: u8, amount_cents: i64 }}
import region slab.meta 0
import region slab.data 1
import func slab::init 0
import func slab::alloc 1
import func slab::free 2
import func slab::offset 3
import func slab::live_count 4
import func slab::get_u8 5
import func slab::set_u8 6
import func slab::get_i64 7
import func slab::set_i64 8
export func app::trap 9
proof 1 rule=region_decl target=0 lo=0 hi=4194304 witness=i64:plain
proof 2 rule=region_decl target=1 lo=0 hi=268435456 witness=u8:plain
proof 3 rule=func_sig target=0 lo=2 hi=i64,i64 witness=i64
proof 4 rule=func_sig target=1 lo=0 hi=0 witness=i64
proof 5 rule=func_sig target=2 lo=1 hi=i64 witness=i64
proof 6 rule=func_sig target=3 lo=1 hi=i64 witness=i64
proof 7 rule=func_sig target=4 lo=0 hi=0 witness=i64
proof 8 rule=func_sig target=5 lo=2 hi=i64,i64 witness=u8
proof 9 rule=func_sig target=6 lo=3 hi=i64,i64,u8 witness=i64
proof 10 rule=func_sig target=7 lo=2 hi=i64,i64 witness=i64
proof 11 rule=func_sig target=8 lo=3 hi=i64,i64,i64 witness=i64
proof 12 rule=func_sig target=9 lo=0 hi=0 witness=i64
proof 13 rule=func_region_effect func=0 slot=0 pre=owned post=owned
proof 14 rule=func_region_effect func=0 slot=1 pre=owned post=owned
proof 15 rule=func_region_effect func=1 slot=0 pre=owned post=owned
proof 16 rule=func_region_effect func=1 slot=1 pre=owned post=owned
proof 17 rule=func_region_effect func=2 slot=0 pre=owned post=owned
proof 18 rule=func_region_effect func=3 slot=0 pre=owned post=owned
proof 19 rule=func_region_effect func=4 slot=0 pre=owned post=owned
proof 20 rule=func_region_effect func=5 slot=0 pre=owned post=owned
proof 21 rule=func_region_effect func=5 slot=1 pre=owned post=owned
proof 22 rule=func_region_effect func=6 slot=0 pre=owned post=owned
proof 23 rule=func_region_effect func=6 slot=1 pre=owned post=owned
proof 24 rule=func_region_effect func=7 slot=0 pre=owned post=owned
proof 25 rule=func_region_effect func=7 slot=1 pre=owned post=owned
proof 26 rule=func_region_effect func=8 slot=0 pre=owned post=owned
proof 27 rule=func_region_effect func=8 slot=1 pre=owned post=owned
proof 28 rule=func_region_effect func=9 slot=0 pre=owned post=owned
proof 29 rule=func_region_effect func=9 slot=1 pre=owned post=owned
node $fn = Func i64x1 a=9 b=0
node $z = ConstI64 i64x1 const_i64=0
node $off0 = ConstI64 i64x1 const_i64=Lead.id
node $stride = ConstI64 i64x1 const_i64=Lead.SIZE
node $slots = ConstI64 i64x1 const_i64=2
node $v42 = ConstI64 i64x1 const_i64=42
node $init = Call i64x1 a=0 b=$stride c=$slots
{body_snippet}
output $fn
"
        );
        let cmod = assemble_rul(&caller).map_err(|e| format!("{tag} assemble: {e}"))?;
        let linked = link_modules(
            &[slab_mod.clone(), cmod],
            &LinkOptions {
                entry_export: Some("app::trap".to_owned()),
                ..LinkOptions::default()
            },
        )
        .map_err(|e| format!("{tag} link: {e}"))?;
        assert_tier0_eq_aot_trap71(&linked.program, tag)?;
    }

    // =========================================================================
    // 4. ET_DYN `.so` shared-library compatibility with `stdlib/slab.rul`
    // =========================================================================
    let shared_slab_caller = "\
cap NONE
record Item { key: i64, val: i64 }
import region slab.meta 0
import region slab.data 1
import func slab::init 0
import func slab::alloc 1
import func slab::set_i64 2
import func slab::get_i64 3
c_export 0 func=4 sym=\"rul_slab_demo\" params=i64 ret=i64
proof 1 rule=region_decl target=0 lo=0 hi=4194304 witness=i64:plain
proof 2 rule=region_decl target=1 lo=0 hi=268435456 witness=u8:plain
proof 3 rule=func_sig target=0 lo=2 hi=i64,i64 witness=i64
proof 4 rule=func_sig target=1 lo=0 hi=0 witness=i64
proof 5 rule=func_sig target=2 lo=3 hi=i64,i64,i64 witness=i64
proof 6 rule=func_sig target=3 lo=2 hi=i64,i64 witness=i64
proof 7 rule=func_sig target=4 lo=1 hi=i64 witness=i64
proof 8 rule=func_region_effect func=0 slot=0 pre=owned post=owned
proof 9 rule=func_region_effect func=0 slot=1 pre=owned post=owned
proof 10 rule=func_region_effect func=1 slot=0 pre=owned post=owned
proof 11 rule=func_region_effect func=1 slot=1 pre=owned post=owned
proof 12 rule=func_region_effect func=2 slot=0 pre=owned post=owned
proof 13 rule=func_region_effect func=2 slot=1 pre=owned post=owned
proof 14 rule=func_region_effect func=3 slot=0 pre=owned post=owned
proof 15 rule=func_region_effect func=3 slot=1 pre=owned post=owned
proof 16 rule=func_region_effect func=4 slot=0 pre=owned post=owned
proof 17 rule=func_region_effect func=4 slot=1 pre=owned post=owned
node $fn = Func i64x1 a=4 b=0
node $x = LocalGet i64x1 a=0 b=0
node $sz = ConstI64 i64x1 const_i64=Item.SIZE
node $one = ConstI64 i64x1 const_i64=1
node $off_v = ConstI64 i64x1 const_i64=Item.val
node $ri = Call i64x1 a=0 b=$sz c=$one
node $h = Call i64x1 a=1 b=none c=none
node $ca = CallArg i64x1 a=$x b=none
node $ws = Call i64x1 a=2 b=$h c=$off_v
node $rv = Call i64x1 a=3 b=$h c=$off_v
node $end = End i64x1 a=$rv b=1
output $fn
";
    let shared_slab_mod =
        assemble_rul(shared_slab_caller).map_err(|e| format!("assemble shared slab: {e}"))?;
    let shared_slab_linked = link_shared_modules(&[slab_mod, shared_slab_mod], None)
        .map_err(|e| format!("link_shared_modules slab: {e}"))?;
    let shared_summary =
        verify_shared_library(&shared_slab_linked.program).map_err(|d| d.to_string())?;
    assert!(shared_summary.static_cost.is_some());
    let (x64_so, _x64_so_rep) = compile_shared_lib_elf64_bytes_for_target(
        &shared_slab_linked.program,
        AotTarget::X86_64Linux,
    )
    .map_err(|e| format!("x86_64 slab .so compile failed: {e}"))?;
    assert_eq!(x64_so.get(0..4), Some(b"\x7fELF".as_slice()));

    // =========================================================================
    // 5. End-to-end `rul-mcp` `rul_link_modules` (`stdlib: ["slab"]`) + `record`
    // =========================================================================
    let server = RulMcpServer::new();
    let mcp_caller = "\
cap NONE
record Deal { id: i64, amount_cents: i64 }
import region slab.meta 0
import region slab.data 1
import func slab::init 0
import func slab::alloc 1
import func slab::set_i64 2
import func slab::get_i64 3
export func app::entry 4
proof 1 rule=region_decl target=0 lo=0 hi=4194304 witness=i64:plain
proof 2 rule=region_decl target=1 lo=0 hi=268435456 witness=u8:plain
proof 3 rule=func_sig target=0 lo=2 hi=i64,i64 witness=i64
proof 4 rule=func_sig target=1 lo=0 hi=0 witness=i64
proof 5 rule=func_sig target=2 lo=3 hi=i64,i64,i64 witness=i64
proof 6 rule=func_sig target=3 lo=2 hi=i64,i64 witness=i64
proof 7 rule=func_sig target=4 lo=0 hi=0 witness=i64
proof 8 rule=func_region_effect func=0 slot=0 pre=owned post=owned
proof 9 rule=func_region_effect func=0 slot=1 pre=owned post=owned
proof 10 rule=func_region_effect func=1 slot=0 pre=owned post=owned
proof 11 rule=func_region_effect func=1 slot=1 pre=owned post=owned
proof 12 rule=func_region_effect func=2 slot=0 pre=owned post=owned
proof 13 rule=func_region_effect func=2 slot=1 pre=owned post=owned
proof 14 rule=func_region_effect func=3 slot=0 pre=owned post=owned
proof 15 rule=func_region_effect func=3 slot=1 pre=owned post=owned
proof 16 rule=func_region_effect func=4 slot=0 pre=owned post=owned
proof 17 rule=func_region_effect func=4 slot=1 pre=owned post=owned
node $fn = Func i64x1 a=4 b=0
node $sz = ConstI64 i64x1 const_i64=Deal.SIZE
node $two = ConstI64 i64x1 const_i64=2
node $off = ConstI64 i64x1 const_i64=Deal.amount_cents
node $val = ConstI64 i64x1 const_i64=99950
node $r0 = Call i64x1 a=0 b=$sz c=$two
node $h = Call i64x1 a=1 b=none c=none
node $ca = CallArg i64x1 a=$val b=none
node $w = Call i64x1 a=2 b=$h c=$off
node $r = Call i64x1 a=3 b=$h c=$off
node $e = End i64x1 a=$r b=1
output $fn
";
    let dir = unique_tmp_dir("mcp_slab")?;
    let out_rl = dir.join("slab_deal.rl");
    let escaped_caller = crate::mcp::escape_json_string(mcp_caller);
    let escaped_rl_path = crate::mcp::escape_json_string(&out_rl.to_string_lossy());
    let link_resp = server.handle_line(&format!(
        r#"{{"jsonrpc":"2.0","id":10,"method":"tools/call","params":{{"name":"rul_link_modules","arguments":{{"stdlib":["slab"],"modules":["{escaped_caller}"],"entry":"app::entry","include_linked_rul":false,"output_rl_path":"{escaped_rl_path}"}}}}}}"#
    ));
    assert!(
        link_resp.contains("LINKED_OK"),
        "MCP rul_link_modules(stdlib: [slab]) failed: {link_resp}"
    );
    let diff_resp = server.handle_line(&format!(
        r#"{{"jsonrpc":"2.0","id":11,"method":"tools/call","params":{{"name":"rul_test_differential","arguments":{{"rl_path":"{escaped_rl_path}"}}}}}}"#
    ));
    let _ = fs::remove_dir_all(&dir);
    assert!(
        diff_resp.contains("99950"),
        "MCP rul_test_differential on slab_deal.rl failed: {diff_resp}"
    );

    Ok(())
}

#[test]
fn v11_func_proof_base_arena_slice_gather_and_aot_window() -> Result<(), String> {
    let data = [10.0_f64, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0];
    let idx_hi = [0.0_f64, 2.0, 3.0];
    let idx_lo = [0.0_f64, 1.0, 1.0];
    let idx_oob = [0.0_f64, 4.0, 0.0];

    // =========================================================================
    // 1. Single-module `Func`-mode program with explicit non-zero `FuncProofBase`
    //    where global `proof 1..=2` have decoy bounds (`[0..2)`, `hi=2`) while
    //    the function's window `[2..+2)` certifies `[4..8)` and `hi=4`.
    //    Note: `verify_program` independently blocks `ArenaInput` in `Func` mode
    //    (pure token rejected by `MissingArenaToken`; non-pure token forbidden in
    //    `Func` mode), so we verify both that verifier fail-closed invariant AND
    //    the defense-in-depth `run_tier0_func_thread` -> `eval_node_tier0` path.
    // =========================================================================
    let single_src = "\
cap NONE
arena 0 len=8 lane=f64x8 mut=false align=64 ver=0
arena 1 len=3 lane=f64x8 mut=false align=64 ver=0
proof 1 rule=slice_bounds target=0 lo=0 hi=2 witness=0
proof 2 rule=gather_bounds target=0 lo=0 hi=2 witness=2
proof 3 rule=slice_bounds target=0 lo=4 hi=8 witness=0
proof 4 rule=gather_bounds target=0 lo=0 hi=4 witness=2
proof 5 rule=func_sig target=0 lo=0 hi=0 witness=f64
proof 6 rule=func_proof_base func=0 base=2 len=2
node $fn = Func f64x1 a=0 b=0
node $data = ArenaInput f64x8 tok=pure a=0 b=0
node $idx = ArenaInput f64x8 tok=pure a=1 b=0
node $sl = ArenaSlice f64x8 proof=1 a=$data b=0
node $g = Gather f64x8 proof=2 a=$sl b=$idx
node $sum = ReduceSum f64x1 a=$g b=0
node $end = End f64x1 a=$sum b=1
output $fn
";
    let single_prog =
        assemble_rul(single_src).map_err(|e| format!("assemble single_src failed: {e}"))?;
    assert!(matches!(
        verify_program(&single_prog),
        Err(d) if matches!(d.kind, VerifyErrorKind::MissingArenaToken(0))
    ));

    // Indices `[0, 2, 3]` into `[50, 60, 70, 80]` => `50 + 70 + 80 = 200.0`
    // (decoy `proof 2` with `bound_hi = 2` would falsely trap on index `2.0`).
    let out_hi = eval_structured_tier0_unverified_for_test(&single_prog, &[&data, &idx_hi])
        .map_err(|e| format!("tier0 single_prog idx_hi failed: {e}"))?;
    assert_eq!(out_hi, RuntimeValue::Scalar(200.0));

    // Indices `[0, 1, 1]` into `[50, 60, 70, 80]` => `50 + 60 + 60 = 170.0`
    // (decoy `proof 1` with `[0..2)` would silently return `10 + 20 + 20 = 50.0`).
    let out_lo = eval_structured_tier0_unverified_for_test(&single_prog, &[&data, &idx_lo])
        .map_err(|e| format!("tier0 single_prog idx_lo failed: {e}"))?;
    assert_eq!(out_lo, RuntimeValue::Scalar(170.0));

    // Index `4.0` violates the windowed `bound_hi = 4` (not decoy `bound_hi = 2`).
    let err_oob = eval_structured_tier0_unverified_for_test(&single_prog, &[&data, &idx_oob]);
    assert!(
        matches!(
            err_oob,
            Err(ExecError::GatherIndexOutOfBounds { bound_hi: 4, .. })
        ),
        "expected GatherIndexOutOfBounds with windowed bound_hi=4, got {err_oob:?}"
    );

    // Out-of-window `proof_idx = 3` (> `window_len = 2`) on `ArenaSlice` and `Gather`
    // must fail closed with `InvalidOperandState`.
    let mut oow_slice = single_prog.clone();
    if let Some(frame) = oow_slice.nodes.get_mut(3) {
        assert_eq!(frame.opcode, Opcode::ArenaSlice);
        frame.proof_idx = 3;
    }
    assert!(matches!(
        eval_structured_tier0_unverified_for_test(&oow_slice, &[&data, &idx_hi]),
        Err(ExecError::InvalidOperandState(3))
    ));

    let mut oow_gather = single_prog.clone();
    if let Some(frame) = oow_gather.nodes.get_mut(4) {
        assert_eq!(frame.opcode, Opcode::Gather);
        frame.proof_idx = 3;
    }
    assert!(matches!(
        eval_structured_tier0_unverified_for_test(&oow_gather, &[&data, &idx_hi]),
        Err(ExecError::InvalidOperandState(4))
    ));

    // `proof_idx = 0` on `ArenaSlice` / `Gather` must also fail closed in `eval_node_tier0`.
    let mut zero_slice = single_prog.clone();
    if let Some(frame) = zero_slice.nodes.get_mut(3) {
        frame.proof_idx = 0;
    }
    assert!(matches!(
        eval_structured_tier0_unverified_for_test(&zero_slice, &[&data, &idx_hi]),
        Err(ExecError::InvalidOperandState(3))
    ));
    let mut zero_gather = single_prog;
    if let Some(frame) = zero_gather.nodes.get_mut(4) {
        frame.proof_idx = 0;
    }
    assert!(matches!(
        eval_structured_tier0_unverified_for_test(&zero_gather, &[&data, &idx_hi]),
        Err(ExecError::InvalidOperandState(4))
    ));

    // Top-level non-`Func` verified `ArenaSlice` + `Gather` + `ReduceSum` via `default_proof_window`.
    let top_col_src = "\
cap NONE
arena 0 len=8 lane=f64x8 mut=false align=64 ver=0
arena 1 len=3 lane=f64x8 mut=false align=64 ver=0
proof 1 rule=slice_bounds target=0 lo=4 hi=8 witness=0
proof 2 rule=gather_bounds target=0 lo=0 hi=4 witness=1
node $data = ArenaInput f64x8 tok=read(0,0) a=0 b=0
node $idx = ArenaInput f64x8 tok=read(1,0) a=1 b=0
node $sl = ArenaSlice f64x8 proof=1 a=$data b=0
node $g = Gather f64x8 proof=2 a=$sl b=$idx
node $sum = ReduceSum f64x1 a=$g b=0
output $sum
";
    let top_col_prog =
        assemble_rul(top_col_src).map_err(|e| format!("assemble top_col_src failed: {e}"))?;
    let _ =
        verify_program(&top_col_prog).map_err(|d| format!("verify top_col_prog failed: {d}"))?;
    let rep_top = execute_tier0_interpreter(&top_col_prog, &[&data, &idx_hi])
        .map_err(|e| format!("tier0 top_col_prog failed: {e}"))?;
    assert_eq!(rep_top.output, RuntimeValue::Scalar(200.0));

    // =========================================================================
    // 2. `> 255`-proof `Func`-mode program (`proof_base = 300 > 255`, `window_len = 2`)
    //    executing `ArenaInput(tok=pure)` + `ArenaSlice` + `Gather` + `ReduceSum`.
    // =========================================================================
    let mut wide_src = String::with_capacity(16 * 1024);
    wide_src.push_str("cap NONE\n");
    wide_src.push_str("arena 0 len=8 lane=f64x8 mut=false align=64 ver=0\n");
    wide_src.push_str("arena 1 len=3 lane=f64x8 mut=false align=64 ver=0\n");
    wide_src.push_str("proof 1 rule=slice_bounds target=0 lo=0 hi=2 witness=0\n");
    wide_src.push_str("proof 2 rule=gather_bounds target=0 lo=0 hi=2 witness=2\n");
    for p in 3..=300u32 {
        let _ = writeln!(
            wide_src,
            "proof {p} rule=loop_bound target=0 lo=0 hi={p} witness=0"
        );
    }
    wide_src.push_str("proof 301 rule=slice_bounds target=0 lo=4 hi=8 witness=0\n");
    wide_src.push_str("proof 302 rule=gather_bounds target=0 lo=0 hi=4 witness=2\n");
    wide_src.push_str("proof 303 rule=func_sig target=0 lo=0 hi=0 witness=f64\n");
    wide_src.push_str("proof 304 rule=func_proof_base func=0 base=300 len=2\n");
    wide_src.push_str("node $fn = Func f64x1 a=0 b=0\n");
    wide_src.push_str("node $data = ArenaInput f64x8 tok=pure a=0 b=0\n");
    wide_src.push_str("node $idx = ArenaInput f64x8 tok=pure a=1 b=0\n");
    wide_src.push_str("node $sl = ArenaSlice f64x8 proof=1 a=$data b=0\n");
    wide_src.push_str("node $g = Gather f64x8 proof=2 a=$sl b=$idx\n");
    wide_src.push_str("node $sum = ReduceSum f64x1 a=$g b=0\n");
    wide_src.push_str("node $end = End f64x1 a=$sum b=1\n");
    wide_src.push_str("output $fn\n");
    let wide_prog =
        assemble_rul(&wide_src).map_err(|e| format!("assemble wide_src failed: {e}"))?;
    assert!(wide_prog.proofs.len() > 255);
    let out_wide = eval_structured_tier0_unverified_for_test(&wide_prog, &[&data, &idx_hi])
        .map_err(|e| format!("tier0 wide_prog failed: {e}"))?;
    assert_eq!(out_wide, RuntimeValue::Scalar(200.0));

    let mut oow_wide = wide_prog;
    if let Some(frame) = oow_wide.nodes.get_mut(3) {
        frame.proof_idx = 3;
    }
    assert!(matches!(
        eval_structured_tier0_unverified_for_test(&oow_wide, &[&data, &idx_hi]),
        Err(ExecError::InvalidOperandState(3))
    ));

    // =========================================================================
    // 3. `> 255`-proof multi-module `link_modules` binary with non-zero
    //    `FuncProofBase` `Loop` windows (decoy small bound in module 0, larger
    //    bound in module 1 at `proof_base > 0`) + direct `Tier 0` / `x86_64` AOT
    //    / `AArch64` AOT fail-closed checks on out-of-window `Loop` `proof_idx`.
    // =========================================================================
    let mod_a = build_worker_proof_module("wa::run", "wa.buf", 1, 90, 1, 90)?;
    let mod_b = build_worker_proof_module("wb::run", "wb.buf", 25, 90, 200, 90)?;
    let entry_src = "\
cap 0x0
import region wa.buf 0
import region wb.buf 1
import func wa::run 0
import func wb::run 1
export func app::main 2
proof 1 rule=region_decl target=0 lo=91 hi=91 witness=i64:plain
proof 2 rule=region_decl target=1 lo=290 hi=290 witness=i64:plain
proof 3 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 4 rule=func_sig target=1 lo=0 hi=0 witness=i64
proof 5 rule=func_sig target=2 lo=0 hi=0 witness=i64
proof 6 rule=func_region_effect func=0 slot=0 pre=owned post=owned
proof 7 rule=func_region_effect func=1 slot=1 pre=owned post=owned
proof 8 rule=func_region_effect func=2 slot=0 pre=owned post=owned
proof 9 rule=func_region_effect func=2 slot=1 pre=owned post=owned
node $fn = Func i64x1 a=2 b=0
node $a = Call i64x1 a=0 b=none c=none
node $b = Call i64x1 a=1 b=none c=none
node $sum = Add i64x1 a=$a b=$b
node $end = End i64x1 a=$sum b=1
output $fn
";
    let entry_mod = assemble_rul(entry_src).map_err(|e| format!("assemble entry_src: {e}"))?;
    let linked = link_modules(
        &[mod_a, mod_b, entry_mod],
        &LinkOptions {
            entry_export: Some("app::main".to_owned()),
            ..LinkOptions::default()
        },
    )
    .map_err(|e| format!("link >255-proof binary failed: {e}"))?;
    assert!(linked.program.proofs.len() > 255);
    assert!(linked.program.uses_func_proof_base());
    let expected_linked = (1_i64 + 90) + (25 + 90);
    let actual_linked = run_tier0_eq_aot_i64(&linked.program, "func_proof_base_window_2mod")?;
    assert_eq!(actual_linked, expected_linked);
    let (a64_bytes, _) =
        compile_to_elf64_bytes_for_target(&linked.program, AotTarget::AArch64Linux)
            .map_err(|e| format!("AArch64 emission for 2-mod linked binary failed: {e}"))?;
    assert_eq!(a64_bytes.get(0..4), Some(b"\x7fELF".as_slice()));

    // Windowed `Loop` back-edge in `step_func_branch_target` enforces windowed `bound_hi = 3`
    // (not decoy global `proof 1` `bound_hi = 100`).
    let windowed_loop_exceed = assemble_rul(
        "\
cap NONE
proof 1 rule=loop_bound target=0 lo=0 hi=100 witness=0
proof 2 rule=loop_bound target=0 lo=0 hi=3 witness=0
proof 3 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 4 rule=func_proof_base func=0 base=1 len=1
node $f = Func i64x1 a=0 b=0
node $lp = Loop i64x1 proof=1 a=0 b=0
node $br = Br i64x1 a=0 b=0
node $le = End i64x1 a=0 b=0
node $c = ConstI64 i64x1 const_i64=1
node $e = End i64x1 a=$c b=1
output $f
",
    )
    .map_err(|e| e.to_string())?;
    let _ = verify_program(&windowed_loop_exceed).map_err(|d| d.to_string())?;
    assert!(matches!(
        execute_tier0_interpreter(&windowed_loop_exceed, &[]),
        Err(ExecError::LoopBoundExceeded { limit: 3, .. })
    ));

    // Direct defense-in-depth fail-closed check (without calling `verify_program`):
    // `Loop` has `proof=2` while `FuncProofBase` restricts func 0 to `window_len = 1`
    // even though `program.proofs[1]` exists as a valid `LoopBound`.
    let oow_loop = assemble_rul(
        "\
cap NONE
proof 1 rule=loop_bound target=0 lo=0 hi=4 witness=0
proof 2 rule=loop_bound target=0 lo=0 hi=8 witness=0
proof 3 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 4 rule=func_proof_base func=0 base=0 len=1
node $f = Func i64x1 a=0 b=0
node $lp = Loop i64x1 proof=2 a=0 b=0
node $le = End i64x1 a=0 b=0
node $c = ConstI64 i64x1 const_i64=1
node $e = End i64x1 a=$c b=1
output $f
",
    )
    .map_err(|e| e.to_string())?;
    assert!(verify_program(&oow_loop).is_err());
    assert!(matches!(
        eval_structured_tier0_unverified_for_test(&oow_loop, &[]),
        Err(ExecError::InvalidOperandState(1))
    ));
    let dummy_summary = VerifiedSummary {
        node_count: oow_loop.nodes.len(),
        fusion_groups: 0,
        output_shape: ValueShape::Scalar,
        output_elem: ElemType::I64,
        zero_runtime_bounds_checks: true,
        static_cost: None,
    };
    assert!(matches!(
        compile_structured_to_elf64_bytes(
            &oow_loop,
            &dummy_summary,
            0,
            Instant::now(),
            crate::aot::TargetCpu::Baseline,
            crate::aot::AotCpuFeatures::baseline(),
            [0u8; 32],
        ),
        Err(AotError::UnsupportedGraph("missing LoopBound proof"))
    ));
    assert!(matches!(
        compile_aarch64_to_elf64_bytes(
            &oow_loop,
            &dummy_summary,
            0,
            Instant::now(),
            crate::aot::AotTarget::AArch64Linux,
            crate::aot::TargetCpu::Baseline,
            crate::aot::AotCpuFeatures::baseline(),
            [0u8; 32],
        ),
        Err(AotError::UnsupportedGraph("missing LoopBound proof"))
    ));

    Ok(())
}
