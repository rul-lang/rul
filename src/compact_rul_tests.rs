//! Regression & performance-gate tests for Issue #82: Compact `.rul` Shorthand Syntax
//! and Lossless `program_to_compact_rul` Decompiler.

use std::fs;
use std::time::Instant;

use crate::aot::{compile_rl_to_executable, run_compiled_structured_executable};
use crate::bytecode::{
    ExecPolicy, Opcode, ProofRuleKind, ScheduleHint, TypeLane, CALL_ARG_SENTINEL,
};
use crate::engine::{execute_tier0_interpreter_with_input, RuntimeValue, TypedScalar};
use crate::mcp_catalog::STDLIB_MODULES;
use crate::transpiler::{assemble_rul, program_to_compact_rul, program_to_rul};
use crate::verifier::{verify_module, verify_program};

/// Deterministic BPE-like lexical token estimator (models GPT/Claude cl100k/o200k splitting:
/// contiguous ASCII word/identifier runs, 1..=3-digit numeric chunks, individual punctuation/operator
/// symbols, and newlines).
fn estimate_bpe_tokens(text: &str) -> usize {
    let bytes = text.as_bytes();
    let mut i = 0usize;
    let mut tokens = 0usize;
    while i < bytes.len() {
        let Some(&b) = bytes.get(i) else {
            break;
        };
        if b == b'\n' {
            tokens += 1;
            i += 1;
        } else if b.is_ascii_whitespace() {
            i += 1;
        } else if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            while bytes
                .get(i)
                .is_some_and(|&c| c.is_ascii_alphanumeric() || c == b'_')
            {
                i += 1;
            }
            // Long snake_case identifiers split roughly every ~6 chars in BPE vocabularies.
            let len = i - start;
            tokens += len.div_ceil(6);
        } else if b.is_ascii_digit() {
            let start = i;
            while bytes.get(i).is_some_and(u8::is_ascii_digit) {
                i += 1;
            }
            let len = i - start;
            tokens += len.div_ceil(3);
        } else {
            tokens += 1;
            i += 1;
        }
    }
    tokens
}

#[test]
fn compact_rul_shorthand_desugaring_and_tier0_aot_equivalence() -> Result<(), String> {
    // 1. Canonical vs Compact bit-for-bit binary equivalence covering all 5 shorthand extensions:
    //    (1) default fg/pol (pol=scalar alias), optional `node`, omitted lane (`CmpLt` -> maskx1,
    //        `MaskNot` -> maskx1, `Add` -> i64x1), positional operands, anonymous `_ =` and bare statements
    //    (2) `local %name = slot` (reset per Func), inline decimal/negative/hex/const/K.off/K.len immediates,
    //        inline `%slot`/`%name` reads, `%slot = val|op` writes
    //    (3) 0/1/2/3/4-arg `Call` parens + symbolic function resolution in Func/Call/func_sig/func_region_effect
    //    (4) multi-line & single-line named `data seg <id> { ... }` with UTF-8/\0/\xHH/braces + `hex "..."`
    //    (5) batched `proof auto rule=func_region_effect ... slots=...` and bare `func_region_effect ... slots=0..=2,3`
    let canonical = "\
cap NONE
export func app::helper 0
export func app::sum4 1
export func app::main 2
proof 1 rule=loop_bound target=0 lo=0 hi=32 witness=0
proof 2 rule=region_decl target=0 lo=0 hi=64 witness=u8:plain
proof 3 rule=region_decl target=1 lo=0 hi=64 witness=u8:plain
proof 4 rule=region_decl target=2 lo=0 hi=64 witness=u8:plain
proof 5 rule=region_decl target=3 lo=0 hi=64 witness=u8:plain
proof 6 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 7 rule=func_sig target=1 lo=4 hi=i64,i64,i64,i64 witness=i64
proof 8 rule=func_sig target=2 lo=0 hi=0 witness=i64
proof 9 rule=func_region_effect func=0 slot=none pre=owned post=owned
proof 10 rule=func_region_effect func=1 slot=0 pre=owned post=owned
proof 11 rule=func_region_effect func=1 slot=1 pre=owned post=owned
proof 12 rule=func_region_effect func=1 slot=2 pre=owned post=owned
proof 13 rule=func_region_effect func=1 slot=3 pre=owned post=owned
proof 14 rule=func_region_effect func=2 slot=0 pre=owned post=owned
proof 15 rule=func_region_effect func=2 slot=1 pre=owned post=owned
proof 16 rule=func_region_effect func=2 slot=2 pre=owned post=owned
proof 17 rule=func_region_effect func=2 slot=3 pre=owned post=owned
data seg 0 \"method{\\\"ok\\\"}\\r\\n\"
data seg 1 \"\\x01\\x02\\0\"

node $f0 = Func i64x1 fg=2 pol=simd proof=0 tok=pure a=0 b=0
node $f0_c0 = ConstI64 i64x1 fg=2 pol=simd proof=0 tok=pure const_i64=7
node $f0_ret = Return i64x1 fg=2 pol=simd proof=0 tok=pure a=$f0_c0 b=0
node $f0_c1 = ConstI64 i64x1 fg=2 pol=simd proof=0 tok=pure const_i64=0
node $f0_end = End i64x1 fg=2 pol=simd proof=0 tok=pure a=$f0_c1 b=1

node $f1 = Func i64x1 fg=2 pol=simd proof=0 tok=pure a=1 b=0
node $f1_a = LocalGet i64x1 fg=2 pol=simd proof=0 tok=pure a=0 b=0
node $f1_b = LocalGet i64x1 fg=2 pol=simd proof=0 tok=pure a=1 b=0
node $f1_ab = Add i64x1 fg=2 pol=simd proof=0 tok=pure a=$f1_a b=$f1_b
node $f1_c = LocalGet i64x1 fg=2 pol=simd proof=0 tok=pure a=2 b=0
node $f1_abc = Add i64x1 fg=2 pol=simd proof=0 tok=pure a=$f1_ab b=$f1_c
node $f1_d = LocalGet i64x1 fg=2 pol=simd proof=0 tok=pure a=3 b=0
node $f1_sum = Add i64x1 fg=2 pol=simd proof=0 tok=pure a=$f1_abc b=$f1_d
node $f1_s4 = LocalSet i64x1 fg=2 pol=simd proof=0 tok=pure a=4 b=$f1_sum
node $f1_out = LocalGet i64x1 fg=2 pol=simd proof=0 tok=pure a=4 b=0
node $f1_end = End i64x1 fg=2 pol=simd proof=0 tok=pure a=$f1_out b=1

node $f2 = Func i64x1 fg=2 pol=simd proof=0 tok=pure a=2 b=0
node $c16 = ConstI64 i64x1 fg=2 pol=simd proof=0 tok=pure const_i64=16
node $rn = RegionNew u8x1 fg=2 pol=simd proof=0 tok=pure a=0 b=$c16
node $h = Call i64x1 fg=2 pol=simd proof=0 tok=pure a=0 b=none c=none
node $ci0 = ConstI64 i64x1 fg=2 pol=simd proof=0 tok=pure const_i64=0
node $sl0 = LocalSet i64x1 fg=2 pol=simd proof=0 tok=pure a=0 b=$ci0
node $sl1 = LocalSet i64x1 fg=2 pol=simd proof=0 tok=pure a=1 b=$h
node $blk = Block i64x1 fg=2 pol=simd proof=0 tok=pure a=0 b=0
node $lp = Loop i64x1 fg=2 pol=simd proof=1 tok=pure a=0 b=0
node $li = LocalGet i64x1 fg=2 pol=simd proof=0 tok=pure a=0 b=0
node $clim = ConstI64 i64x1 fg=2 pol=simd proof=0 tok=pure const_i64=6
node $lt = CmpLt maskx1 fg=2 pol=simd proof=0 tok=pure a=$li b=$clim
node $done = MaskNot maskx1 fg=2 pol=simd proof=0 tok=pure a=$lt b=0
node $brk = BrIf i64x1 fg=2 pol=simd proof=0 tok=pure a=$done b=1
node $li2 = LocalGet i64x1 fg=2 pol=simd proof=0 tok=pure a=0 b=0
node $cd = ConstDataLoad u8x1 fg=2 pol=simd proof=0 tok=pure a=0 b=$li2
node $li3 = LocalGet i64x1 fg=2 pol=simd proof=0 tok=pure a=0 b=0
node $rs = RegionStore u8x1 fg=2 pol=simd proof=0 tok=pure a=0 b=$li3 c=$cd
node $li4 = LocalGet i64x1 fg=2 pol=simd proof=0 tok=pure a=0 b=0
node $c1 = ConstI64 i64x1 fg=2 pol=simd proof=0 tok=pure const_i64=1
node $i_next = Add i64x1 fg=2 pol=simd proof=0 tok=pure a=$li4 b=$c1
node $si = LocalSet i64x1 fg=2 pol=simd proof=0 tok=pure a=0 b=$i_next
node $br = Br i64x1 fg=2 pol=simd proof=0 tok=pure a=0 b=0
node $el = End i64x1 fg=2 pol=simd proof=0 tok=pure a=0 b=0
node $eb = End i64x1 fg=2 pol=simd proof=0 tok=pure a=0 b=0
node $lease = RegionLease u8x1 fg=2 pol=simd proof=0 tok=pure a=0 b=0
node $idx0 = ConstI64 i64x1 fg=2 pol=simd proof=0 tok=pure const_i64=0
node $b0 = RegionLoad u8x1 fg=2 pol=simd proof=0 tok=pure a=0 b=$idx0
node $b0i = Cast i64x1 fg=2 pol=simd proof=0 tok=pure a=$b0 b=0
node $unlease = RegionEndLease u8x1 fg=2 pol=simd proof=0 tok=pure a=0 b=0
node $a0 = LocalGet i64x1 fg=2 pol=simd proof=0 tok=pure a=1 b=0
node $a1 = ConstI64 i64x1 fg=2 pol=simd proof=0 tok=pure const_i64=-3
node $a2 = ConstI64 i64x1 fg=2 pol=simd proof=0 tok=pure const_i64=12
node $a3 = ConstI64 i64x1 fg=2 pol=simd proof=0 tok=pure const_i64=3
node $ca = CallArg i64x1 fg=2 pol=simd proof=0 tok=pure a=$a2 b=$a3
node $s4 = Call i64x1 fg=2 pol=simd proof=0 tok=pure a=1 b=$a0 c=$a1
node $tot = Add i64x1 fg=2 pol=simd proof=0 tok=pure a=$b0i b=$s4
node $f2_end = End i64x1 fg=2 pol=simd proof=0 tok=pure a=$tot b=1
output $f2
";

    let compact = "\
cap NONE
default fg=2 pol=scalar
const BUF_CAP = 0x10
export func app::helper 0
export func app::sum4 1
export func app::main 2
proof 1 rule=loop_bound target=0 lo=0 hi=32 witness=0
proof 2 rule=region_decl target=0 lo=0 hi=64 witness=u8:plain
proof 3 rule=region_decl target=1 lo=0 hi=64 witness=u8:plain
proof 4 rule=region_decl target=2 lo=0 hi=64 witness=u8:plain
proof 5 rule=region_decl target=3 lo=0 hi=64 witness=u8:plain
proof 6 rule=func_sig target=app::helper lo=0 hi=0 witness=i64
proof 7 rule=func_sig target=app::sum4 lo=4 hi=i64,i64,i64,i64 witness=i64
proof 8 rule=func_sig target=app::main lo=0 hi=0 witness=i64
proof auto rule=func_region_effect func=app::helper slot=none pre=owned post=owned
proof auto rule=func_region_effect func=app::sum4 slots=0,1,2,3 pre=owned post=owned
func_region_effect func=app::main slots=0..=2,3 pre=owned post=owned
data seg 0 {
  K_METHOD = \"method\"
  K_JSON = \"{\\\"ok\\\"}\"
  K_CRLF = hex \"0d0a\"
}
data seg 1 { K_BIN = \"\\x01\\x02\"; K_NUL = \"\\0\" }

Func app::helper
Return 7
End 0

Func app::sum4
local %x = 0
local %y = 1
local %z = 2
local %w = 3
local %acc = 4
$ab = Add %x %y
$abc = Add $ab %z
%acc = Add $abc %w
End %acc

$entry = Func app::main
local %i = 0
local %h = 1
RegionNew u8x1 0 BUF_CAP
$hv = Call app::helper()
%i = 0
%h = $hv
Block
Loop proof=1
$lt = CmpLt %i K_METHOD.len
$done = MaskNot $lt
BrIf $done 1
$cd = ConstDataLoad u8x1 0 %i
_ = RegionStore u8x1 0 %i $cd
%i = Add %i 1
Br 0
End
End
RegionLease u8x1 0
$b0 = RegionLoad u8x1 0 0
$b0i = Cast $b0
RegionEndLease u8x1 0
$s4 = Call app::sum4(%h, -3, K_CRLF.off, K_BIN.len+K_NUL.len)
$tot = Add $b0i $s4
End $tot
output $entry
";

    let prog_canon = assemble_rul(canonical).map_err(|e| format!("canonical assemble: {e}"))?;
    let prog_compact = assemble_rul(compact).map_err(|e| format!("compact assemble: {e}"))?;

    assert_eq!(prog_compact.proofs, prog_canon.proofs, "proofs mismatch");
    assert_eq!(
        prog_compact.const_data, prog_canon.const_data,
        "const_data mismatch"
    );
    assert_eq!(
        prog_compact.nodes.len(),
        prog_canon.nodes.len(),
        "node count mismatch"
    );
    for (idx, (a, b)) in prog_compact
        .nodes
        .iter()
        .zip(prog_canon.nodes.iter())
        .enumerate()
    {
        assert_eq!(a, b, "NodeFrame mismatch at index {idx}");
    }
    assert_eq!(
        prog_compact.to_rl_bytes(),
        prog_canon.to_rl_bytes(),
        "Compact .rul must assemble to bit-identical .rl binary"
    );
    assert_eq!(
        prog_compact.compute_graph_hash(),
        prog_canon.compute_graph_hash()
    );

    verify_program(&prog_compact).map_err(|e| format!("verify compact: {e}"))?;

    // Expected result: 'm' (109) + (7 + (-3) + 12 + 3) = 109 + 19 = 128.
    let t0 = execute_tier0_interpreter_with_input(&prog_compact, &[], &[])
        .map_err(|e| format!("tier0 exec: {e:?}"))?;
    assert_eq!(t0.output, RuntimeValue::TypedScalar(TypedScalar::i64(128)));

    let elf_path = std::env::temp_dir().join(format!(
        "rul_compact_shorthand_aot_{}.elf",
        std::process::id()
    ));
    let _ = compile_rl_to_executable(&prog_compact, &elf_path)
        .map_err(|e| format!("aot compile: {e:?}"))?;
    let aot_out = run_compiled_structured_executable(&elf_path, &[])
        .map_err(|e| format!("aot run: {e:?}"))?;
    let _ = fs::remove_file(&elf_path);
    let aot_bytes: [u8; 8] = aot_out
        .get(..8)
        .and_then(|s| s.try_into().ok())
        .ok_or_else(|| format!("aot stdout too short ({} B)", aot_out.len()))?;
    assert_eq!(
        i64::from_le_bytes(aot_bytes),
        128,
        "Tier 0 == native AOT equivalence failed"
    );

    // 2. Verify 3-arg Call auto-emits CallArg(arg2, CALL_ARG_SENTINEL), plus numeric `Call 0($a)`,
    //    default `ConstF64` -> `f64x1`, `CmpGt`/`CmpLtU`/`CmpEq`/`MaskAnd`/`MaskOr` -> `maskx1`,
    //    and `local` alias reuse across Func boundaries.
    let call3_and_lanes = "\
cap NONE
export func m::f3 0
export func m::entry 1
proof 1 rule=func_sig target=m::f3 lo=3 hi=i64,i64,i64 witness=i64
proof 2 rule=func_sig target=m::entry lo=0 hi=0 witness=i64
func_region_effect func=m::f3 slot=none pre=owned post=owned
func_region_effect func=m::entry slot=none pre=owned post=owned

Func m::f3
local %tmp = 2
$s = Add %0 %1
$r = Add $s %tmp
End $r

$entry = Func m::entry
local %tmp = 5
%tmp = 10
$f = ConstF64 1.5
$g = CmpGt %tmp 5
$lu = CmpLtU %tmp 20
$eq = CmpEq %tmp 10
$ma = MaskAnd $g $lu
$mo = MaskOr $ma $eq
$r = Call 0(%tmp, 20, 12)
If $mo
  Return $r
End
$fi = Cast $f
End $fi
output $entry
";
    let p2 = assemble_rul(call3_and_lanes).map_err(|e| format!("call3 assemble: {e}"))?;
    verify_program(&p2).map_err(|e| format!("call3 verify: {e}"))?;
    assert!(
        p2.nodes.iter().any(|f| f.opcode == Opcode::CallArg
            && f.in_b == u32::from(CALL_ARG_SENTINEL)
            && f.proof_idx == 0),
        "3-arg Call must emit CallArg with CALL_ARG_SENTINEL for arg3"
    );
    assert!(p2
        .nodes
        .iter()
        .any(|f| f.opcode == Opcode::ConstF64 && f.type_lane == TypeLane::F64_SCALAR));
    assert!(p2
        .nodes
        .iter()
        .any(|f| f.opcode == Opcode::CmpLtU
            && f.type_lane.elem == crate::bytecode::ElemType::BoolMask));
    let t0_2 = execute_tier0_interpreter_with_input(&p2, &[], &[])
        .map_err(|e| format!("call3 tier0: {e:?}"))?;
    assert_eq!(t0_2.output, RuntimeValue::TypedScalar(TypedScalar::i64(42)));

    // 3. Verify `default fg=0 pol=l1` applies to subsequent nodes and synthetic inline frames.
    let sched_prog = assemble_rul(
        "\
cap NONE
default fg=0 pol=l1
$x = Add 10 32
output $x
",
    )
    .map_err(|e| format!("default sched assemble: {e}"))?;
    verify_program(&sched_prog).map_err(|e| format!("default sched verify: {e}"))?;
    let expected_sched = ScheduleHint {
        fusion_group: 0,
        policy: ExecPolicy::AutoL1Tile,
    };
    assert_eq!(sched_prog.nodes.len(), 3);
    for f in &sched_prog.nodes {
        assert_eq!(f.schedule, expected_sched);
    }

    // 4. Verify negative error diagnostics fail cleanly (no panics).
    for bad in [
        "cap NONE\nlocal %x = 0\nlocal %x = 1\n$a = ConstI64 1\noutput $a\n",
        "cap NONE\nlocal %x = 64\n$a = ConstI64 1\noutput $a\n",
        "cap NONE\ndata seg 0 {\n  K = \"abc\"\n",
        "cap NONE\nfunc_region_effect func=0 slot=0 slots=1,2 pre=owned post=owned\n$a = ConstI64 1\noutput $a\n",
        "cap NONE\nfunc_region_effect func=0 slots=0..=99 pre=owned post=owned\n$a = ConstI64 1\noutput $a\n",
        "cap NONE\n$r = Call 0(1, 2, 3, 4, 5)\noutput $r\n",
        "cap NONE\n$x = Add %missing 1\noutput $x\n",
    ] {
        assert!(
            assemble_rul(bad).is_err(),
            "expected parse error for invalid compact .rul:\n{bad}"
        );
    }

    // 5. Verify Example H from `docs/rul_isa_card_v1.md` assembles, verifies, and executes identically!
    let isa_card = crate::mcp_catalog::RUL_ISA_CARD_V1.replace("\r\n", "\n");
    let ex_h_start = isa_card
        .find("### Example H")
        .ok_or_else(|| "missing Example H in docs/rul_isa_card_v1.md".to_owned())?;
    let ex_h_tail = isa_card
        .get(ex_h_start..)
        .ok_or_else(|| "invalid Example H slice".to_owned())?;
    let fence_start = ex_h_tail
        .find("```rul\n")
        .ok_or_else(|| "missing ```rul fence in Example H".to_owned())?;
    let code_start = fence_start + "```rul\n".len();
    let after_fence = ex_h_tail
        .get(code_start..)
        .ok_or_else(|| "missing code body in Example H".to_owned())?;
    let fence_end = after_fence
        .find("\n```")
        .ok_or_else(|| "unclosed ```rul fence in Example H".to_owned())?;
    let ex_h_src = after_fence
        .get(..fence_end)
        .ok_or_else(|| "invalid Example H body".to_owned())?;
    let ex_h_prog =
        assemble_rul(ex_h_src).map_err(|e| format!("Example H assemble failed: {e}"))?;
    verify_program(&ex_h_prog).map_err(|e| format!("Example H verify failed: {e}"))?;
    assert_eq!(
        ex_h_prog
            .proofs
            .iter()
            .filter(|p| p.rule_kind == ProofRuleKind::FuncRegionEffect)
            .count(),
        4
    );
    let ex_h_t0 = execute_tier0_interpreter_with_input(&ex_h_prog, &[], &[])
        .map_err(|e| format!("Example H tier0 failed: {e:?}"))?;
    // 10 + K_TAG.len (3) + K_CRLF.off (3) = 16.
    assert_eq!(
        ex_h_t0.output,
        RuntimeValue::TypedScalar(TypedScalar::i64(16))
    );

    Ok(())
}

#[test]
fn compact_rul_lossless_roundtrip_and_token_reduction_gate() -> Result<(), String> {
    // 1. Round-trip all embedded stdlib modules byte-for-byte via `program_to_compact_rul` -> `assemble_rul`,
    //    and enforce >= 55% character & estimated BPE token reduction on ws_frame, http_client, json_tape,
    //    and sqlite_stmt while confirming canonical `program_to_rul` remains untouched.
    let gated_modules = ["ws_frame", "http_client", "json_tape", "sqlite_stmt"];

    for info in STDLIB_MODULES {
        let prog = assemble_rul(info.source)
            .map_err(|e| format!("assemble stdlib/{}.rul: {e}", info.name))?;
        verify_module(&prog).map_err(|e| format!("verify_module stdlib/{}: {e}", info.name))?;

        let orig_bytes = prog.to_rl_bytes();
        let orig_hash = prog.compute_graph_hash();

        let canon = program_to_rul(&prog);
        assert!(
            canon.starts_with("# Rul Flat Symbolic IR (.rul)\n"),
            "canonical program_to_rul header must remain unchanged"
        );
        let re_canon = assemble_rul(&canon)
            .map_err(|e| format!("re-assemble canonical stdlib/{}: {e}", info.name))?;
        assert_eq!(re_canon.to_rl_bytes(), orig_bytes);

        let compact = program_to_compact_rul(&prog);
        let re_compact = assemble_rul(&compact)
            .map_err(|e| format!("re-assemble compact stdlib/{}: {e}", info.name))?;

        assert_eq!(
            re_compact.proofs, prog.proofs,
            "stdlib/{}: proof table mismatch after compact round-trip",
            info.name
        );
        assert_eq!(
            re_compact.nodes, prog.nodes,
            "stdlib/{}: NodeFrame table mismatch after compact round-trip",
            info.name
        );
        assert_eq!(
            re_compact.to_rl_bytes(),
            orig_bytes,
            "stdlib/{}: .rl bytes mismatch after compact round-trip",
            info.name
        );
        assert_eq!(
            re_compact.compute_graph_hash(),
            orig_hash,
            "stdlib/{}: graph hash mismatch after compact round-trip",
            info.name
        );

        let canon_chars = canon.chars().count();
        let compact_chars = compact.chars().count();
        let canon_toks = estimate_bpe_tokens(&canon);
        let compact_toks = estimate_bpe_tokens(&compact);
        #[expect(
            clippy::cast_precision_loss,
            reason = "percentage reduction metric on document sizes well below 2^52"
        )]
        let char_red_pct = (1.0 - (compact_chars as f64 / canon_chars as f64)) * 100.0;
        #[expect(
            clippy::cast_precision_loss,
            reason = "percentage reduction metric on token counts well below 2^52"
        )]
        let tok_red_pct = (1.0 - (compact_toks as f64 / canon_toks as f64)) * 100.0;

        if gated_modules.contains(&info.name) {
            println!(
                "stdlib/{}: chars {canon_chars} -> {compact_chars} (-{char_red_pct:.1}%), est_bpe_tokens {canon_toks} -> {compact_toks} (-{tok_red_pct:.1}%)",
                info.name
            );
            assert!(
                char_red_pct >= 55.0,
                "stdlib/{}: expected >= 55% char reduction, got {char_red_pct:.1}% ({canon_chars} -> {compact_chars})",
                info.name
            );
            assert!(
                tok_red_pct >= 55.0,
                "stdlib/{}: expected >= 55% estimated BPE token reduction, got {tok_red_pct:.1}% ({canon_toks} -> {compact_toks})",
                info.name
            );
        }
    }

    // 2. Round-trip diverse feature programs: columnar SIMD + Fma + ArenaMutate + Gather + non-default fg/pol,
    //    BrTable + CallIndirect + CallTable, Chan scalar & region, and RLFX c_export.
    let extra_programs: &[(&str, bool, &str)] = &[
        (
            "columnar_simd_fma_gather",
            true,
            "\
cap NONE
arena 0 len=8 lane=f64x8 mut=true align=64 ver=1
arena 1 len=8 lane=f64x8 mut=false align=64 ver=1
proof 1 rule=gather_bounds target=1 lo=0 hi=7 witness=0
node $a0 = ArenaInput f64x8 fg=0 pol=l1 proof=0 tok=read(0,1) a=0 b=0
node $a1 = ArenaInput f64x8 fg=0 pol=l1 proof=0 tok=read(1,1) a=1 b=0
node $c = ConstF64 f64x1 fg=0 pol=l1 proof=0 tok=pure const=2.5
node $fma = Fma f64x8 fg=0 pol=l1 proof=0 tok=pure a=$a0 b=$c c=$a1
node $mut = ArenaMutate f64x8 fg=0 pol=l1 proof=0 tok=consume(0,1) a=0 b=$fma
node $a0v2 = ArenaInput f64x8 fg=0 pol=l1 proof=0 tok=read(0,2) a=0 b=0
node $sum = ReduceSum f64x1 fg=0 pol=l1 proof=0 tok=pure a=$a0v2 b=0
node $ok = AssertContract f64x1 fg=0 pol=l1 proof=0 tok=pure a=$sum b=0
output $ok
",
        ),
        (
            "br_table_and_call_indirect",
            true,
            "\
cap NONE
proof 1 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 2 rule=func_sig target=1 lo=1 hi=i64 witness=i64
proof 3 rule=func_sig target=2 lo=0 hi=0 witness=i64
proof 4 rule=func_region_effect func=0 slot=none pre=owned post=owned
proof 5 rule=func_region_effect func=1 slot=none pre=owned post=owned
proof 6 rule=func_region_effect func=2 slot=none pre=owned post=owned
br_table 0 default=1 targets=0
call_table 0 funcs=0,1
node $f0 = Func i64x1 a=0 b=0
node $x0 = LocalGet i64x1 a=0 b=0
node $c1 = ConstI64 i64x1 const_i64=1
node $y0 = Add i64x1 a=$x0 b=$c1
node $e0 = End i64x1 a=$y0 b=1
node $f1 = Func i64x1 a=1 b=0
node $x1 = LocalGet i64x1 a=0 b=0
node $c2 = ConstI64 i64x1 const_i64=2
node $y1 = Add i64x1 a=$x1 b=$c2
node $e1 = End i64x1 a=$y1 b=1
node $f2 = Func i64x1 a=2 b=0
node $sel = ConstI64 i64x1 const_i64=0
node $arg = ConstI64 i64x1 const_i64=40
node $ci = CallIndirect i64x1 table=0 idx=$sel b=$arg c=none
node $b0 = Block i64x1 a=0 b=0
node $b1 = Block i64x1 a=0 b=0
node $bt = BrTable i64x1 a=$sel b=0
node $eb1 = End i64x1 a=0 b=0
node $eb0 = End i64x1 a=0 b=0
node $e2 = End i64x1 a=$ci b=1
output $f2
",
        ),
        (
            "chan_scalar_and_region_roundtrip",
            true,
            "\
cap TASK|DIVERGE
proof 1 rule=region_decl target=0 lo=0 hi=32 witness=u8:plain
chan 0 cap=4 kind=i64
chan 1 cap=4 kind=region:u8 max=32
node $c42 = ConstI64 i64x1 const_i64=42
node $s0 = ChanTrySend i64x1 a=0 b=$c42
node $r0 = ChanTryRecv i64x1 a=0 b=0
node $v0 = ChanRecvVal i64x1 a=0 b=0
node $s1 = ChanSend i64x1 a=1 b=0
node $r1 = ChanRecv i64x1 a=1 b=0
node $cl0 = ChanClose i64x1 a=0 b=0
node $cl1 = ChanClose i64x1 a=1 b=0
output $v0
",
        ),
        (
            "c_export_shared_lib_roundtrip",
            false,
            "\
cap NONE
c_export 0 func=0 sym=\"rul_inc_demo\" params=i64 ret=i64
proof 1 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 2 rule=func_region_effect func=0 slot=none pre=owned post=owned
node $f0 = Func i64x1 a=0 b=0
node $x = LocalGet i64x1 a=0 b=0
node $one = ConstI64 i64x1 const_i64=1
node $y = Add i64x1 a=$x b=$one
node $e0 = End i64x1 a=$y b=1
output $f0
",
        ),
    ];

    for &(name, is_exec, src) in extra_programs {
        let prog = assemble_rul(src).map_err(|e| format!("assemble {name}: {e}"))?;
        if is_exec {
            verify_program(&prog).map_err(|e| format!("verify {name}: {e}"))?;
        }
        let compact = program_to_compact_rul(&prog);
        let re = assemble_rul(&compact)
            .map_err(|e| format!("re-assemble compact {name}: {e}\n{compact}"))?;
        assert_eq!(re.to_rl_bytes(), prog.to_rl_bytes(), "{name}: rl bytes");
        assert_eq!(
            re.compute_graph_hash(),
            prog.compute_graph_hash(),
            "{name}: graph hash"
        );
    }

    Ok(())
}

/// Release assemble-latency gate comparing Compact `.rul` vs. canonical `.rul` assembly across
/// gated stdlib modules (split out of the default suite to avoid shared-host wall-clock flakes).
#[test]
#[ignore = "release assemble-latency benchmark gate (run with --release -- --ignored --nocapture --test-threads=1)"]
fn compact_rul_assemble_overhead_gate() -> Result<(), String> {
    const RUNS: usize = 5;
    let gated_modules = ["ws_frame", "http_client", "json_tape", "sqlite_stmt"];
    let mut checked = 0usize;
    let mut max_extra_ns: u128 = 0;
    let mut max_canon_med_ns: u128 = 0;
    let mut max_compact_med_ns: u128 = 0;

    for info in STDLIB_MODULES {
        if !gated_modules.contains(&info.name) {
            continue;
        }
        let prog = assemble_rul(info.source)
            .map_err(|e| format!("assemble stdlib/{}.rul: {e}", info.name))?;
        verify_module(&prog).map_err(|e| format!("verify_module stdlib/{}: {e}", info.name))?;
        let orig_bytes = prog.to_rl_bytes();

        let canon = program_to_rul(&prog);
        let compact = program_to_compact_rul(&prog);

        // Warm up both paths once before timing.
        let warm_canon = assemble_rul(&canon)
            .map_err(|e| format!("warmup canonical stdlib/{}: {e}", info.name))?;
        let warm_compact = assemble_rul(&compact)
            .map_err(|e| format!("warmup compact stdlib/{}: {e}", info.name))?;
        assert_eq!(warm_canon.to_rl_bytes(), orig_bytes);
        assert_eq!(warm_compact.to_rl_bytes(), orig_bytes);

        let mut canon_ns = [0u128; RUNS];
        let mut compact_ns = [0u128; RUNS];
        for i in 0..RUNS {
            let t_canon = Instant::now();
            let re_canon = assemble_rul(&canon)
                .map_err(|e| format!("re-assemble canonical stdlib/{}: {e}", info.name))?;
            if let Some(slot) = canon_ns.get_mut(i) {
                *slot = t_canon.elapsed().as_nanos();
            }
            assert_eq!(re_canon.to_rl_bytes(), orig_bytes);

            let t_compact = Instant::now();
            let re_compact = assemble_rul(&compact)
                .map_err(|e| format!("re-assemble compact stdlib/{}: {e}", info.name))?;
            if let Some(slot) = compact_ns.get_mut(i) {
                *slot = t_compact.elapsed().as_nanos();
            }
            assert_eq!(re_compact.to_rl_bytes(), orig_bytes);
        }

        canon_ns.sort_unstable();
        compact_ns.sort_unstable();
        let med_canon = canon_ns.get(RUNS / 2).copied().unwrap_or(u128::MAX);
        let med_compact = compact_ns.get(RUNS / 2).copied().unwrap_or(u128::MAX);
        let extra_ns = med_compact.saturating_sub(med_canon);

        println!(
            "[compact_rul Assemble Overhead Gate] stdlib/{}: canon_med={med_canon} ns, compact_med={med_compact} ns, extra={extra_ns} ns",
            info.name
        );
        assert!(
            extra_ns < 2_000_000,
            "stdlib/{}: extra assemble time {extra_ns} ns exceeded 2 ms budget (canon_med={med_canon} ns, compact_med={med_compact} ns)",
            info.name
        );
        max_extra_ns = max_extra_ns.max(extra_ns);
        max_canon_med_ns = max_canon_med_ns.max(med_canon);
        max_compact_med_ns = max_compact_med_ns.max(med_compact);
        checked += 1;
    }

    assert_eq!(
        checked,
        gated_modules.len(),
        "all gated stdlib modules must be present"
    );
    println!(
        "[compact_rul Assemble Overhead Gate] modules={checked}, max_extra_ns={max_extra_ns}, max_canon_med_ns={max_canon_med_ns}, max_compact_med_ns={max_compact_med_ns} (budget=2000000 ns)"
    );
    Ok(())
}

#[test]
fn compact_rul_zero_operand_local_set_unary_in_b_and_repo_roundtrip() -> Result<(), String> {
    // 1. All 4 zero-operand value opcodes (`SysArgc`, `SysCpuCount`, `TaskSelf`, `ChanRecvVal`)
    //    folded into `%slot = <Opcode>` must decompile and re-assemble losslessly.
    let zero_op_local_set_src = "\
cap STDIO|TASK|DIVERGE
chan 0 cap=4 kind=i64
node $argc = SysArgc i64x1 fg=1 pol=simd proof=0 tok=pure a=0 b=0
node $s0 = LocalSet i64x1 fg=1 pol=simd proof=0 tok=pure a=0 b=$argc
node $cpus = SysCpuCount i64x1 fg=1 pol=simd proof=0 tok=pure a=0 b=0
node $s1 = LocalSet i64x1 fg=1 pol=simd proof=0 tok=pure a=1 b=$cpus
node $tid = TaskSelf i64x1 fg=1 pol=simd proof=0 tok=pure a=0 b=0
node $s2 = LocalSet i64x1 fg=1 pol=simd proof=0 tok=pure a=2 b=$tid
node $c7 = ConstI64 i64x1 fg=1 pol=simd proof=0 tok=pure const_i64=7
node $cs = ChanTrySend i64x1 fg=1 pol=simd proof=0 tok=pure a=0 b=$c7
node $cr = ChanTryRecv i64x1 fg=1 pol=simd proof=0 tok=pure a=0 b=0
node $rv = ChanRecvVal i64x1 fg=1 pol=simd proof=0 tok=pure a=0 b=0
node $s3 = LocalSet i64x1 fg=1 pol=simd proof=0 tok=pure a=3 b=$rv
node $g0 = LocalGet i64x1 fg=1 pol=simd proof=0 tok=pure a=0 b=0
node $g1 = LocalGet i64x1 fg=1 pol=simd proof=0 tok=pure a=1 b=0
node $g2 = LocalGet i64x1 fg=1 pol=simd proof=0 tok=pure a=2 b=0
node $g3 = LocalGet i64x1 fg=1 pol=simd proof=0 tok=pure a=3 b=0
node $a01 = Add i64x1 fg=1 pol=simd proof=0 tok=pure a=$g0 b=$g1
node $a23 = Add i64x1 fg=1 pol=simd proof=0 tok=pure a=$g2 b=$g3
node $sum = Add i64x1 fg=1 pol=simd proof=0 tok=pure a=$a01 b=$a23
output $sum
";
    let zero_op_prog =
        assemble_rul(zero_op_local_set_src).map_err(|e| format!("zero_op assemble: {e}"))?;
    verify_program(&zero_op_prog).map_err(|e| format!("zero_op verify: {e}"))?;
    let zero_op_compact = program_to_compact_rul(&zero_op_prog);
    for expected_line in [
        "%0 = SysArgc",
        "%1 = SysCpuCount",
        "%2 = TaskSelf",
        "%3 = ChanRecvVal",
    ] {
        assert!(
            zero_op_compact.lines().any(|l| l == expected_line),
            "expected compact line '{expected_line}' in:\n{zero_op_compact}"
        );
    }
    let zero_op_re = assemble_rul(&zero_op_compact)
        .map_err(|e| format!("zero_op compact re-assemble: {e}\n{zero_op_compact}"))?;
    assert_eq!(zero_op_re.to_rl_bytes(), zero_op_prog.to_rl_bytes());
    assert_eq!(
        zero_op_re.compute_graph_hash(),
        zero_op_prog.compute_graph_hash()
    );

    // 2. Linked `perf/v0_7_exit/cat.rul` + `stdlib/io.rul` verified executable + all 5 repo exit
    //    programs that exercise `SysArgc -> LocalSet` round-trip losslessly.
    let io_src =
        fs::read_to_string("stdlib/io.rul").map_err(|e| format!("read stdlib/io.rul: {e}"))?;
    let cat_src = fs::read_to_string("perf/v0_7_exit/cat.rul")
        .map_err(|e| format!("read perf/v0_7_exit/cat.rul: {e}"))?;
    let io_mod = assemble_rul(&io_src).map_err(|e| format!("assemble io.rul: {e}"))?;
    let cat_mod = assemble_rul(&cat_src).map_err(|e| format!("assemble cat.rul: {e}"))?;
    let linked = crate::linker::link_modules(
        &[io_mod, cat_mod],
        &crate::linker::LinkOptions {
            entry_export: Some("cat::main".to_owned()),
            capability_mask: Some(0x118),
        },
    )
    .map_err(|e| format!("link io + cat: {e}"))?;
    verify_program(&linked.program).map_err(|e| format!("verify linked cat: {e}"))?;
    let linked_compact = program_to_compact_rul(&linked.program);
    let linked_re = assemble_rul(&linked_compact)
        .map_err(|e| format!("re-assemble linked cat compact: {e}"))?;
    assert_eq!(linked_re.to_rl_bytes(), linked.program.to_rl_bytes());
    assert_eq!(
        linked_re.compute_graph_hash(),
        linked.program.compute_graph_hash()
    );

    for rel_path in [
        "perf/v0_7_exit/cat.rul",
        "perf/v0_7_exit/csv_agg.rul",
        "perf/v0_7_exit/grep.rul",
        "perf/v0_7_exit/wc.rul",
        "perf/v0_8_exit/http_kv_server.rul",
    ] {
        let src = fs::read_to_string(rel_path).map_err(|e| format!("read {rel_path}: {e}"))?;
        let prog = assemble_rul(&src).map_err(|e| format!("assemble {rel_path}: {e}"))?;
        let compact = program_to_compact_rul(&prog);
        let re =
            assemble_rul(&compact).map_err(|e| format!("re-assemble compact {rel_path}: {e}"))?;
        assert_eq!(re.to_rl_bytes(), prog.to_rl_bytes(), "{rel_path}: rl bytes");
        assert_eq!(
            re.compute_graph_hash(),
            prog.compute_graph_hash(),
            "{rel_path}: graph hash"
        );
    }

    // 3. Unary opcodes (`AssertContract`, `Abs`) and `ArenaInput` with non-zero `in_b` / symbolic
    //    `b=$sym` must preserve 100% canonical backward compatibility and lossless round-trip in
    //    both canonical `program_to_rul` and compact `program_to_compact_rul`.
    let unary_in_b_cases: &[(&str, bool, bool, &str)] = &[
        (
            "verified_assert_contract_nonzero_in_b",
            true,
            true,
            "\
cap NONE
arena 0 len=8 lane=f64x8 mut=false align=64 ver=1
node $a0 = ArenaInput f64x8 fg=1 pol=simd proof=0 tok=read(0,1) a=0 b=0
node $s = ReduceSum f64x1 fg=1 pol=simd proof=0 tok=pure a=$a0 b=0
node $ok = AssertContract f64x1 fg=1 pol=simd proof=0 tok=pure a=$s b=1
output $ok
",
        ),
        (
            "verified_abs_nonzero_in_b_prior",
            true,
            true,
            "\
cap NONE
arena 0 len=8 lane=f64x8 mut=false align=64 ver=1
node $a0 = ArenaInput f64x8 fg=1 pol=simd proof=0 tok=read(0,1) a=0 b=0
node $c1 = ConstF64 f64x1 fg=1 pol=simd proof=0 tok=pure const=1.0
node $ab = Abs f64x8 fg=1 pol=simd proof=0 tok=pure a=$a0 b=1
node $s = ReduceSum f64x1 fg=1 pol=simd proof=0 tok=pure a=$ab b=0
output $s
",
        ),
        (
            "verified_abs_nonzero_in_b_self",
            true,
            false,
            "\
cap NONE
arena 0 len=8 lane=f64x8 mut=false align=64 ver=1
node $a0 = ArenaInput f64x8 fg=1 pol=simd proof=0 tok=read(0,1) a=0 b=0
node $ab = Abs f64x8 fg=1 pol=simd proof=0 tok=pure a=$a0 b=1
node $s = ReduceSum f64x1 fg=1 pol=simd proof=0 tok=pure a=$ab b=0
output $s
",
        ),
        (
            "canonical_abs_symbolic_in_b",
            true,
            true,
            "\
cap NONE
node $c = ConstF64 f64x1 fg=1 pol=simd proof=0 tok=pure const=3.25
node $y = Abs f64x1 fg=1 pol=simd proof=0 tok=pure a=$c b=$c
output $y
",
        ),
        (
            "arena_input_nonzero_in_b",
            false,
            true,
            "\
cap NONE
arena 0 len=8 lane=f64x8 mut=false align=64 ver=1
node $c0 = ConstF64 f64x1 fg=1 pol=simd proof=0 tok=pure const=1.0
node $c1 = ConstF64 f64x1 fg=1 pol=simd proof=0 tok=pure const=2.0
node $a0 = ArenaInput f64x8 fg=1 pol=simd proof=0 tok=read(0,1) a=0 b=1
output $a0
",
        ),
    ];
    for &(name, should_verify, check_canonical, src) in unary_in_b_cases {
        let prog = assemble_rul(src).map_err(|e| format!("assemble {name}: {e}"))?;
        if should_verify {
            verify_program(&prog).map_err(|e| format!("verify {name}: {e}"))?;
        }
        if check_canonical {
            let canon = program_to_rul(&prog);
            let re_canon = assemble_rul(&canon)
                .map_err(|e| format!("re-assemble canonical {name}: {e}\n{canon}"))?;
            assert_eq!(
                re_canon.to_rl_bytes(),
                prog.to_rl_bytes(),
                "{name} canonical"
            );
        }

        let compact = program_to_compact_rul(&prog);
        let re_compact = assemble_rul(&compact)
            .map_err(|e| format!("re-assemble compact {name}: {e}\n{compact}"))?;
        assert_eq!(
            re_compact.to_rl_bytes(),
            prog.to_rl_bytes(),
            "{name} compact"
        );
        assert_eq!(
            re_compact.compute_graph_hash(),
            prog.compute_graph_hash(),
            "{name} compact hash"
        );
    }

    // 4. Top-level Block/End followed by LocalSet/LocalGet across types keeps Pass 1 and
    //    `push_node_and_register` local slot lane tracking identical.
    let top_level_ctrl_local_src = "\
cap NONE
node $f = ConstF64 f64x1 fg=1 pol=simd proof=0 tok=pure const=2.5
node $s0 = LocalSet f64x1 fg=1 pol=simd proof=0 tok=pure a=0 b=$f
node $blk = Block i64x1 fg=1 pol=simd proof=0 tok=pure a=0 b=0
node $end = End i64x1 fg=1 pol=simd proof=0 tok=pure a=0 b=0
node $g0 = LocalGet f64x1 fg=1 pol=simd proof=0 tok=pure a=0 b=0
node $g1 = LocalGet i64x1 fg=1 pol=simd proof=0 tok=pure a=0 b=0
node $out = Add f64x1 fg=1 pol=simd proof=0 tok=pure a=$g0 b=$f
output $out
";
    let top_ctrl_prog =
        assemble_rul(top_level_ctrl_local_src).map_err(|e| format!("top_ctrl assemble: {e}"))?;
    let top_ctrl_compact = program_to_compact_rul(&top_ctrl_prog);
    let top_ctrl_re = assemble_rul(&top_ctrl_compact)
        .map_err(|e| format!("top_ctrl compact re-assemble: {e}\n{top_ctrl_compact}"))?;
    assert_eq!(top_ctrl_re.to_rl_bytes(), top_ctrl_prog.to_rl_bytes());
    assert_eq!(
        top_ctrl_re.compute_graph_hash(),
        top_ctrl_prog.compute_graph_hash()
    );

    Ok(())
}

#[test]
fn compact_rul_symbol_namespace_and_type_lane_collision_regressions() -> Result<(), String> {
    // 1. Numeric `export func 1 0` must not hijack `region_decl target=1`.
    let numeric_export_region_src = "\
cap NONE
export func 1 0
proof 1 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 2 rule=region_decl target=1 lo=0 hi=16 witness=u8:plain
proof 3 rule=func_region_effect func=0 slot=1 pre=owned post=owned
node $f0 = Func i64x1 fg=1 pol=simd proof=0 tok=pure a=0 b=0
node $cap = ConstI64 i64x1 fg=1 pol=simd proof=0 tok=pure const_i64=8
node $r = RegionNew u8x1 fg=1 pol=simd proof=0 tok=pure a=1 b=$cap
node $c = ConstI64 i64x1 fg=1 pol=simd proof=0 tok=pure const_i64=7
node $e = End i64x1 fg=1 pol=simd proof=0 tok=pure a=$c b=1
output $f0
";
    let numeric_export_region_prog = assemble_rul(numeric_export_region_src)
        .map_err(|e| format!("numeric_export_region assemble: {e}"))?;
    verify_program(&numeric_export_region_prog)
        .map_err(|e| format!("numeric_export_region verify: {e}"))?;
    for (mode, emitted) in [
        ("canonical", program_to_rul(&numeric_export_region_prog)),
        (
            "compact",
            program_to_compact_rul(&numeric_export_region_prog),
        ),
    ] {
        let re = assemble_rul(&emitted)
            .map_err(|e| format!("numeric_export_region {mode} re-assemble: {e}\n{emitted}"))?;
        verify_program(&re)
            .map_err(|e| format!("numeric_export_region {mode} verify: {e}\n{emitted}"))?;
        assert_eq!(
            re.to_rl_bytes(),
            numeric_export_region_prog.to_rl_bytes(),
            "numeric_export_region {mode} rl bytes"
        );
        assert_eq!(
            re.compute_graph_hash(),
            numeric_export_region_prog.compute_graph_hash(),
            "numeric_export_region {mode} graph hash"
        );
    }

    // 2. Swapped numeric export names (`export func 0 1`, `export func 1 0`) must not swap
    //    numeric IDs in `Func`, `Call`, `func_sig`, `func_region_effect`, `call_table`, or `c_export`.
    let swapped_numeric_exports_src = "\
cap NONE
export func 0 1
export func 1 0
call_table 0 funcs=0,1
proof 1 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 2 rule=func_sig target=1 lo=0 hi=0 witness=i64
proof 3 rule=func_region_effect func=0 slot=none pre=owned post=owned
proof 4 rule=func_region_effect func=1 slot=none pre=owned post=owned
node $f0 = Func i64x1 fg=1 pol=simd proof=0 tok=pure a=0 b=0
node $c10 = ConstI64 i64x1 fg=1 pol=simd proof=0 tok=pure const_i64=10
node $e0 = End i64x1 fg=1 pol=simd proof=0 tok=pure a=$c10 b=1
node $f1 = Func i64x1 fg=1 pol=simd proof=0 tok=pure a=1 b=0
node $call0 = Call i64x1 fg=1 pol=simd proof=0 tok=pure a=0 b=none c=none
node $e1 = End i64x1 fg=1 pol=simd proof=0 tok=pure a=$call0 b=1
output $f1
";
    let swapped_prog = assemble_rul(swapped_numeric_exports_src)
        .map_err(|e| format!("swapped_numeric_exports assemble: {e}"))?;
    verify_program(&swapped_prog).map_err(|e| format!("swapped_numeric_exports verify: {e}"))?;
    for (mode, emitted) in [
        ("canonical", program_to_rul(&swapped_prog)),
        ("compact", program_to_compact_rul(&swapped_prog)),
    ] {
        let re = assemble_rul(&emitted)
            .map_err(|e| format!("swapped_numeric_exports {mode} re-assemble: {e}\n{emitted}"))?;
        verify_program(&re)
            .map_err(|e| format!("swapped_numeric_exports {mode} verify: {e}\n{emitted}"))?;
        assert_eq!(
            re.to_rl_bytes(),
            swapped_prog.to_rl_bytes(),
            "swapped_numeric_exports {mode} rl bytes"
        );
        assert_eq!(
            re.compute_graph_hash(),
            swapped_prog.compute_graph_hash(),
            "swapped_numeric_exports {mode} graph hash"
        );
    }

    let swapped_c_export_src = "\
cap NONE
export func 0 1
export func 1 0
c_export 0 func=1 sym=\"rul_f1\" params=void ret=i64
proof 1 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 2 rule=func_sig target=1 lo=0 hi=0 witness=i64
proof 3 rule=func_region_effect func=0 slot=none pre=owned post=owned
proof 4 rule=func_region_effect func=1 slot=none pre=owned post=owned
node $f0 = Func i64x1 a=0 b=0
node $c0 = ConstI64 i64x1 const_i64=1
node $e0 = End i64x1 a=$c0 b=1
node $f1 = Func i64x1 a=1 b=0
node $c1 = ConstI64 i64x1 const_i64=2
node $e1 = End i64x1 a=$c1 b=1
output $f1
";
    let swapped_c_export_prog = assemble_rul(swapped_c_export_src)
        .map_err(|e| format!("swapped_c_export assemble: {e}"))?;
    let swapped_c_export_compact = program_to_compact_rul(&swapped_c_export_prog);
    let swapped_c_export_re = assemble_rul(&swapped_c_export_compact)
        .map_err(|e| format!("swapped_c_export compact re-assemble: {e}"))?;
    assert_eq!(
        swapped_c_export_re.to_rl_bytes(),
        swapped_c_export_prog.to_rl_bytes()
    );

    // 3. `export func foo 1` colliding with `data seg foo "hi"` (seg 0) must resolve
    //    `func_sig` / `func_region_effect` / `func_proof_base` to func 1 and
    //    `const_data_in_bounds` to seg 0 (regardless of attribute ordering), and must reject
    //    `region_decl target=foo`.
    let seg_func_collision_src = "\
cap NONE
data seg foo \"hi\"
export func bar 0
export func foo 1
proof auto target=bar rule=func_sig lo=0 hi=0 witness=i64
proof auto target=foo rule=func_sig lo=0 hi=0 witness=i64
proof auto func=bar rule=func_region_effect slot=none pre=owned post=owned
proof auto func=foo rule=func_region_effect slot=none pre=owned post=owned
proof auto target=foo rule=const_data_in_bounds lo=0 hi=2 witness=0
$f_bar = Func bar
  $len = ConstDataLen foo
  End $len 1
$f_foo = Func foo
  $b = ConstDataLoad u8x1 foo 0 proof=6
  $i = Cast $b
  $l = Call bar()
  $s = Add $i $l
  End $s 1
output $f_foo
";
    let seg_func_prog = assemble_rul(seg_func_collision_src)
        .map_err(|e| format!("seg_func_collision assemble: {e}"))?;
    verify_program(&seg_func_prog).map_err(|e| format!("seg_func_collision verify: {e}"))?;
    assert_eq!(
        seg_func_prog
            .proofs
            .get(1)
            .map(|p| (p.rule_kind, p.target_arena)),
        Some((crate::bytecode::ProofRuleKind::FuncSig, 0))
    );
    assert_eq!(
        seg_func_prog
            .proofs
            .get(2)
            .map(|p| (p.rule_kind, p.target_arena)),
        Some((crate::bytecode::ProofRuleKind::FuncSig, 1))
    );
    assert_eq!(
        seg_func_prog
            .proofs
            .get(4)
            .map(|p| (p.rule_kind, p.target_arena)),
        Some((crate::bytecode::ProofRuleKind::FuncRegionEffect, 1))
    );
    assert_eq!(
        seg_func_prog
            .proofs
            .get(5)
            .map(|p| (p.rule_kind, p.target_arena)),
        Some((crate::bytecode::ProofRuleKind::ConstDataInBounds, 0))
    );
    let seg_func_compact = program_to_compact_rul(&seg_func_prog);
    let seg_func_re = assemble_rul(&seg_func_compact)
        .map_err(|e| format!("seg_func_collision compact re-assemble: {e}\n{seg_func_compact}"))?;
    assert_eq!(seg_func_re.to_rl_bytes(), seg_func_prog.to_rl_bytes());

    let bad_region_target_src = "\
cap NONE
export func foo 1
proof 1 rule=region_decl target=foo lo=0 hi=16 witness=u8:plain
node $c = ConstI64 i64x1 const_i64=0
output $c
";
    assert!(
        assemble_rul(bad_region_target_src).is_err(),
        "region_decl target=foo must not resolve func symbol 'foo'"
    );

    // 4. `export func` names matching type-lane tokens (`i64x1`, `u8x1`, `scalar`) must never
    //    suppress explicit type-lane parsing in canonical or compact syntax, while bare
    //    symbolic `Func scalar` / `Call scalar()` still resolve the function symbol.
    let lane_named_exports_src = "\
cap NONE
export func i64x1 0
export func u8x1 1
export func scalar 2
proof 1 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 2 rule=func_sig target=1 lo=0 hi=0 witness=i64
proof 3 rule=func_sig target=2 lo=0 hi=0 witness=i64
proof 4 rule=region_decl target=0 lo=0 hi=16 witness=u8:plain
proof 5 rule=func_region_effect func=0 slot=none pre=owned post=owned
proof 6 rule=func_region_effect func=1 slot=0 pre=owned post=owned
proof 7 rule=func_region_effect func=2 slot=0 pre=owned post=owned
node $f0 = Func i64x1 fg=1 pol=simd proof=0 tok=pure a=0 b=0
node $c0 = ConstI64 i64x1 fg=1 pol=simd proof=0 tok=pure const_i64=5
node $e0 = End i64x1 fg=1 pol=simd proof=0 tok=pure a=$c0 b=1
$f1 = Func u8x1
  _ = RegionNew u8x1 0 8
  $r = Call i64x1()
  End $r 1
$f2 = Func scalar
  $r2 = Call u8x1()
  End $r2 1
output $f2
";
    let lane_named_prog = assemble_rul(lane_named_exports_src)
        .map_err(|e| format!("lane_named_exports assemble: {e}"))?;
    verify_program(&lane_named_prog).map_err(|e| format!("lane_named_exports verify: {e}"))?;
    for (mode, emitted) in [
        ("canonical", program_to_rul(&lane_named_prog)),
        ("compact", program_to_compact_rul(&lane_named_prog)),
    ] {
        let re = assemble_rul(&emitted)
            .map_err(|e| format!("lane_named_exports {mode} re-assemble: {e}\n{emitted}"))?;
        verify_program(&re)
            .map_err(|e| format!("lane_named_exports {mode} verify: {e}\n{emitted}"))?;
        assert_eq!(
            re.to_rl_bytes(),
            lane_named_prog.to_rl_bytes(),
            "lane_named_exports {mode} rl bytes"
        );
        assert_eq!(
            re.compute_graph_hash(),
            lane_named_prog.compute_graph_hash(),
            "lane_named_exports {mode} graph hash"
        );
    }

    // 5. `const f64x1 = 42` does not suppress `ConstF64 f64x1 const=1.5`, while `ConstI64 f64x1`
    //    resolves the const, and `const` slot expressions work on region `ChanSend`.
    let const_lane_and_slot_src = "\
cap TASK|DIVERGE
const f64x1 = 42
const RSLOT = 0
proof 1 rule=region_decl target=0 lo=0 hi=16 witness=u8:plain
chan 0 cap=2 kind=region:u8 max=16
node $f = ConstF64 f64x1 fg=1 pol=simd proof=0 tok=pure const=1.5
$k = ConstI64 f64x1
_ = RegionNew u8x1 RSLOT 8
_ = ChanSend 0 RSLOT
_ = ChanRecv 0 0
_ = ChanClose 0
output $k
";
    let const_lane_prog = assemble_rul(const_lane_and_slot_src)
        .map_err(|e| format!("const_lane_and_slot assemble: {e}"))?;
    verify_program(&const_lane_prog).map_err(|e| format!("const_lane_and_slot verify: {e}"))?;
    assert_eq!(
        const_lane_prog
            .nodes
            .first()
            .map(|n| (n.opcode, n.type_lane)),
        Some((
            crate::bytecode::Opcode::ConstF64,
            crate::bytecode::TypeLane::F64_SCALAR
        ))
    );
    assert_eq!(
        const_lane_prog.nodes.get(1).map(|n| n.decode_const_i64()),
        Some(42)
    );

    Ok(())
}

#[test]
fn compact_rul_positional_arity_and_lane_named_const_regressions() -> Result<(), String> {
    // 1. Extra positional operands and malformed attribute typos must be rejected instead of
    //    silently dropped across all opcode arity classes (0..=4).
    let invalid_arity_cases = [
        // 3-arg positional Call without parens (4 positional tokens > max 3)
        "\
cap NONE
proof 1 rule=func_sig target=0 lo=3 hi=i64,i64,i64 witness=i64
proof 2 rule=func_sig target=1 lo=0 hi=0 witness=i64
func_region_effect func=0 slot=none pre=owned post=owned
func_region_effect func=1 slot=none pre=owned post=owned
Func 0
  $s = Add %0 %1
  $t = Add $s %2
  End $t
$e = Func 1
  $r = Call 0 10 20 30
  End $r
output $e
",
        // Missing '=' in proof attribute (3 positional tokens > max 2 for RegionLoad)
        "\
cap NONE
proof 1 rule=region_decl target=0 lo=8 hi=8 witness=i64:plain
proof 2 rule=region_index_in_bounds target=0 lo=0 hi=7 witness=0
RegionNew i64x1 0 8
$v = RegionLoad i64x1 0 3 proof_2
output $v
",
        // Extra operand on binary Add (3 > max 2)
        "cap NONE\n$x = Add 10 20 30\noutput $x\n",
        // Extra operand on LocalSet (3 > max 2)
        "cap NONE\n_ = LocalSet 0 42 999\n$r = LocalGet 0\noutput $r\n",
        // Extra operand on ternary RegionStore (4 > max 3)
        "\
cap NONE
proof 1 rule=region_decl target=0 lo=8 hi=8 witness=i64:plain
RegionNew i64x1 0 8
RegionStore i64x1 0 0 42 garbage_tok
$v = RegionLoad i64x1 0 0
output $v
",
        // Extra operand on 0-operand Block / SysArgc (1 > max 0)
        "cap NONE\nBlock 0\nEnd\n$c = ConstI64 1\noutput $c\n",
        "cap STDIO\n$a = SysArgc 0\noutput $a\n",
        // Extra operand on 1-operand Return / Cast (2 > max 1)
        "\
cap NONE
proof 1 rule=func_sig target=0 lo=0 hi=0 witness=i64
func_region_effect func=0 slot=none pre=owned post=owned
$e = Func 0
  Return 1 2
  End 0
output $e
",
        "cap NONE\n$x = Cast i64x1 1 2\noutput $x\n",
        // Extra operand on 4-operand SysRead (5 > max 4)
        "\
cap STDIO
proof 1 rule=region_decl target=0 lo=0 hi=16 witness=u8:plain
RegionNew u8x1 0 16
$n = SysRead 0 0 0 4 extra_tok
output $n
",
    ];
    for case in invalid_arity_cases {
        assert!(
            assemble_rul(case).is_err(),
            "expected extra positional operand to fail assembly:\n{case}"
        );
    }

    // 2. Lane-named `const` declarations must not hijack explicit `type_lane` on positional
    //    instructions (`Add`, `RegionNew`, `RegionStore`, `RegionLoad`, `LocalSet`, `ConstI64`,
    //    `Call`, `End`) or `%slot = <lane> <val>`, while still evaluating as `const` operands
    //    where unambiguous (`Add i64x1 2`, `ConstI64 i64x1`, `%2 = u8x1 + 1`, `End i64x1 1`).
    let lane_const_add_region_src = "\
cap NONE
const i64x1 = 100
proof 1 rule=region_decl target=0 lo=0 hi=16 witness=i64:plain
$a = Add i64x1 1 2
$b = Add i64x1 2
$c7 = ConstI64 i64x1 7
$c100 = ConstI64 i64x1
RegionNew i64x1 0 8
RegionStore i64x1 0 5 555
$v = RegionLoad i64x1 0 5
_ = LocalSet i64x1 0 99
$lg = LocalGet i64x1 0
$s1 = Add $a $b
$s2 = Add $c7 $c100
$s3 = Add $v $lg
$s12 = Add $s1 $s2
$tot = Add $s12 $s3
output $tot
";
    let lane_const_prog = assemble_rul(lane_const_add_region_src)
        .map_err(|e| format!("lane_const_add_region assemble: {e}"))?;
    verify_program(&lane_const_prog).map_err(|e| format!("lane_const_add_region verify: {e}"))?;
    let t0 = execute_tier0_interpreter_with_input(&lane_const_prog, &[], &[])
        .map_err(|e| format!("lane_const_add_region tier0: {e:?}"))?;
    // (1+2) + (100+2) + 7 + 100 + 555 + 99 = 3 + 102 + 107 + 654 = 866
    assert_eq!(t0.output, RuntimeValue::TypedScalar(TypedScalar::i64(866)));

    // 3. `const f64x1 = 42` with `Add f64x1 $a $b` and `Call f64x1 0()` + `End i64x1 $v`/`%0`/`1`.
    let f64_and_end_src = "\
cap NONE
const f64x1 = 42
const i64x1 = 100
proof 1 rule=func_sig target=0 lo=0 hi=0 witness=f64
proof 2 rule=func_sig target=1 lo=0 hi=0 witness=i64
proof 3 rule=func_sig target=2 lo=0 hi=0 witness=i64
proof 4 rule=func_sig target=3 lo=0 hi=0 witness=i64
func_region_effect func=0 slot=none pre=owned post=owned
func_region_effect func=1 slot=none pre=owned post=owned
func_region_effect func=2 slot=none pre=owned post=owned
func_region_effect func=3 slot=none pre=owned post=owned
Func f64x1 0
  $a = ConstF64 1.5
  $b = ConstF64 2.5
  $sum = Add f64x1 $a $b
  End f64x1 $sum
Func 1
  %0 = 7
  End i64x1 %0
Func 2
  End i64x1 1
$main = Func 3
  $fv = Call f64x1 0()
  $fi = Cast $fv
  $v1 = Call 1()
  $v2 = Call 2()
  $s1 = Add $fi $v1
  $s2 = Add $s1 $v2
  End i64x1 $s2 1
output $main
";
    let f64_end_prog =
        assemble_rul(f64_and_end_src).map_err(|e| format!("f64_and_end assemble: {e}"))?;
    verify_program(&f64_end_prog).map_err(|e| format!("f64_and_end verify: {e}"))?;
    let t0_fe = execute_tier0_interpreter_with_input(&f64_end_prog, &[], &[])
        .map_err(|e| format!("f64_and_end tier0: {e:?}"))?;
    // 4 + 7 + 100 = 111
    assert_eq!(
        t0_fe.output,
        RuntimeValue::TypedScalar(TypedScalar::i64(111))
    );

    // 4. `const u8x1 = 5` with `%0 = u8x1 $b`, `%1 = u8x1 %0`, and `%2 = u8x1 + 1`.
    let local_set_lane_const_src = "\
cap NONE
const u8x1 = 5
proof 1 rule=region_decl target=0 lo=0 hi=4 witness=u8:plain
RegionNew u8x1 0 4
$b = RegionLoad u8x1 0 0
%0 = u8x1 $b
%1 = u8x1 %0
%2 = u8x1 + 1
$b1 = Cast i64x1 %1
$res = Add $b1 %2
output $res
";
    let ls_prog = assemble_rul(local_set_lane_const_src)
        .map_err(|e| format!("local_set_lane_const assemble: {e}"))?;
    verify_program(&ls_prog).map_err(|e| format!("local_set_lane_const verify: {e}"))?;
    let t0_ls = execute_tier0_interpreter_with_input(&ls_prog, &[], &[])
        .map_err(|e| format!("local_set_lane_const tier0: {e:?}"))?;
    // 0 + (5 + 1) = 6
    assert_eq!(t0_ls.output, RuntimeValue::TypedScalar(TypedScalar::i64(6)));

    // 5. Namespace collision between `data seg` entry names and `record` / `const` names must
    //    be rejected in both directions without silently overwriting `const_symbols`.
    let seg_then_record = "\
cap NONE
data seg 0 { K_PRE = \"xxx\"; K_A = \"hello\" }
record K_A { off: i64 }
$c = ConstI64 K_A.off
output $c
";
    assert!(
        assemble_rul(seg_then_record).is_err(),
        "record K_A must not overwrite data seg entry K_A.off"
    );
    let const_then_seg = "\
cap NONE
const K_A = 1
data seg 0 { K_A = \"hello\" }
$c = ConstI64 K_A
output $c
";
    assert!(
        assemble_rul(const_then_seg).is_err(),
        "data seg entry K_A must not collide with const K_A"
    );
    let seg_then_const = "\
cap NONE
data seg 0 { K_A = \"hello\" }
const K_A = 1
$c = ConstI64 K_A
output $c
";
    assert!(
        assemble_rul(seg_then_const).is_err(),
        "const K_A must not collide with data seg entry K_A"
    );

    // 6. `CallIndirect` table ID and `FfiCall` import ID accept `const` expressions.
    let const_ids_src = "\
cap FFI
const TBL_ID = 0
const FFI_ID = 0
ffi 0 lib=\"libc.so.6\" sym=\"abs\" params=i64 ret=i64
call_table 0 funcs=0
proof 1 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 2 rule=func_sig target=1 lo=0 hi=0 witness=i64
func_region_effect func=0 slot=none pre=owned post=owned
func_region_effect func=1 slot=none pre=owned post=owned
Func 0
  $r = FfiCall FFI_ID %0
  End $r
$entry = Func 1
  $v = CallIndirect TBL_ID 0 -9
  End $v
output $entry
";
    let const_ids_prog =
        assemble_rul(const_ids_src).map_err(|e| format!("const_ids assemble: {e}"))?;
    verify_program(&const_ids_prog).map_err(|e| format!("const_ids verify: {e}"))?;

    Ok(())
}

/// Issue #109: decompilers print symbolic function names from `link_meta` and still round-trip
/// byte-for-byte; unnamed functions keep their numbers.
#[test]
fn test_issue_109_decompile_prints_func_names_and_round_trips() -> Result<(), String> {
    let src = "\
cap NONE
export func app::helper 0
export func app::main 2
proof 1 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 2 rule=func_sig target=1 lo=0 hi=0 witness=i64
proof 3 rule=func_sig target=2 lo=0 hi=0 witness=i64
func_region_effect func=app::helper slot=none pre=owned post=owned
func_region_effect func=1 slot=none pre=owned post=owned
func_region_effect func=app::main slot=none pre=owned post=owned
call_table 0 funcs=app::helper,1
$f0 = Func app::helper
$c = ConstI64 7
Return $c
$z = ConstI64 0
End $z

$f1 = Func 1
$d = ConstI64 9
End $d

$f2 = Func app::main
$r = Call app::helper()
$q = Call 1()
End $r
output $f2
";
    let program = assemble_rul(src).map_err(|e| format!("assemble: {e}"))?;
    let original = program.to_rl_bytes();

    let canonical = program_to_rul(&program);
    let compact = program_to_compact_rul(&program);

    for (label, text) in [("canonical", &canonical), ("compact", &compact)] {
        assert!(
            text.contains("Call app::helper(") || text.contains("a=app::helper"),
            "{label}: Call must print the symbolic name:\n{text}"
        );
        assert!(
            text.contains("app::main"),
            "{label}: Func must print the symbolic name:\n{text}"
        );
        assert!(
            text.contains("target=app::helper"),
            "{label}: func_sig target must print the name:\n{text}"
        );
        assert!(
            text.contains("func=app::helper"),
            "{label}: func_region_effect must print the name:\n{text}"
        );
        assert!(
            text.contains("funcs=app::helper,1"),
            "{label}: call_table must print names and keep unnamed numbers:\n{text}"
        );
        assert!(
            text.contains("func=1 "),
            "{label}: an unnamed function keeps its number:\n{text}"
        );
        let reassembled =
            assemble_rul(text).map_err(|e| format!("{label} reassemble: {e}\n{text}"))?;
        assert_eq!(
            reassembled.to_rl_bytes(),
            original,
            "{label}: `.rl` must be byte-identical after decompile -> assemble"
        );
    }
    Ok(())
}

/// Issue #109: names that could not parse back as a function operand stay numeric.
#[test]
fn test_issue_109_unsafe_func_names_stay_numeric() -> Result<(), String> {
    for name in ["w/x-y", "i64x1", "none", "9lives"] {
        let src = format!(
            "\
cap NONE
export func {name} 0
export func app::main 1
proof 1 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 2 rule=func_sig target=1 lo=0 hi=0 witness=i64
$f0 = Func 0
$c = ConstI64 7
Return $c
$z = ConstI64 0
End $z

$f1 = Func app::main
$r = Call 0()
End $r
output $f1
"
        );
        let program = assemble_rul(&src).map_err(|e| format!("{name}: assemble: {e}"))?;
        let original = program.to_rl_bytes();
        for (label, text) in [
            ("canonical", program_to_rul(&program)),
            ("compact", program_to_compact_rul(&program)),
        ] {
            assert!(
                text.contains(&format!("export func {name} 0")),
                "{name} {label}: link_meta line must be kept:\n{text}"
            );
            assert!(
                !text.contains(&format!("Call {name}("))
                    && !text.contains(&format!("a={name} "))
                    && !text.contains(&format!("Func {name}\n")),
                "{name} {label}: unsafe name must not be used as an operand:\n{text}"
            );
            let reassembled = assemble_rul(&text)
                .map_err(|e| format!("{name} {label} reassemble: {e}\n{text}"))?;
            assert_eq!(reassembled.to_rl_bytes(), original, "{name} {label}");
        }
    }
    Ok(())
}

/// Issue #109: one func name bound to two different ids by an export and an import is rejected
/// instead of silently keeping the last binding.
#[test]
fn test_issue_109_conflicting_func_symbol_ids_are_rejected() -> Result<(), String> {
    let conflicting = "\
cap NONE
export func dup 0
import func dup 1
$f0 = Func 0
$z = ConstI64 0
End $z
output $f0
";
    match assemble_rul(conflicting) {
        Err(crate::transpiler::RulError::LineParse { line, message }) => {
            assert_eq!(line, 3, "error must point at the second declaration");
            assert!(
                message.contains("duplicate func symbol 'dup'"),
                "unexpected message: {message}"
            );
        }
        other => return Err(format!("expected LineParse, got {other:?}")),
    }

    let same_id = "\
cap NONE
export func dup 0
import func dup 0
$f0 = Func 0
$z = ConstI64 0
End $z
output $f0
";
    assemble_rul(same_id).map_err(|e| format!("same-id declarations must assemble: {e}"))?;
    Ok(())
}
