//! Dead-function elimination in `optimize_executable_program` (`rul link --optimize`).
//!
//! `optimize_program` runs the same passes but keeps every function, so it serves as the
//! reference: each function that survives pruning must be identical to its reference twin once
//! function ids and proof references are resolved. The set of survivors is checked against an
//! independent fixpoint over the reference call graph.
//!
//! Covers dense renumbering, `TaskSpawn` and `CallTable` targets, `CallTable` payload rewriting,
//! interleaved proofs in the default 255-entry window, linked programs with `FuncProofBase`
//! windows (stdlib and more than 255 proofs), programs whose functions are named from outside,
//! and 400 random call graphs.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use crate::aot::{compile_to_elf64_bytes_for_target, AotTarget};
use crate::bytecode::{ElemType, NodeFrame, Opcode, ProofEntry, ProofRuleKind, RulProgram};
use crate::engine::{execute_tier0_interpreter, RuntimeValue};
use crate::linker::{link_modules, LinkOptions};
use crate::optimizer::{
    optimize_executable_program, optimize_program, optimize_shared_library_program,
};
use crate::transpiler::assemble_rul;

fn tier0_i64(prog: &RulProgram, tag: &str) -> Result<i64, String> {
    let report = execute_tier0_interpreter(prog, &[]).map_err(|e| format!("{tag}: tier 0: {e}"))?;
    match report.output {
        RuntimeValue::TypedScalar(ts) if ts.elem == ElemType::I64 => Ok(ts.bits.cast_signed()),
        other => Err(format!("{tag}: expected an i64 result, got {other:?}")),
    }
}

/// Runs `prog` as a native executable and returns the 8-byte result it prints.
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
fn native_i64(prog: &RulProgram, tag: &str) -> Result<i64, String> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let exe = std::env::temp_dir().join(format!(
        "rul_v13_dead_func_{}_{}.bin",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let _report = crate::aot::compile_rl_to_executable_for_target(prog, &exe, AotTarget::host())
        .map_err(|e| format!("{tag}: native build: {e}"))?;
    let output = crate::aot::run_compiled_structured_executable(&exe, &[]);
    let _ = std::fs::remove_file(&exe);
    let bytes = output.map_err(|e| format!("{tag}: native run: {e}"))?;
    let bytes: [u8; 8] = bytes
        .as_slice()
        .try_into()
        .map_err(|e| format!("{tag}: expected 8 output bytes, got {}: {e}", bytes.len()))?;
    Ok(i64::from_le_bytes(bytes))
}

#[cfg(not(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
)))]
fn native_i64(prog: &RulProgram, tag: &str) -> Result<i64, String> {
    tier0_i64(prog, tag)
}

/// Function bodies by id, `Func` node included.
fn func_bodies(prog: &RulProgram) -> BTreeMap<u32, &[NodeFrame]> {
    let starts: Vec<usize> = (0..prog.nodes.len())
        .filter(|&i| prog.nodes.get(i).is_some_and(|n| n.opcode == Opcode::Func))
        .collect();
    let mut bodies = BTreeMap::new();
    for (k, &start) in starts.iter().enumerate() {
        let end = starts.get(k + 1).copied().unwrap_or(prog.nodes.len());
        if let Some(body @ [func, ..]) = prog.nodes.get(start..end) {
            bodies.insert(func.in_a, body);
        }
    }
    bodies
}

fn call_table_targets(prog: &RulProgram) -> Result<Vec<u32>, String> {
    let mut targets = Vec::new();
    for p in &prog.proofs {
        if p.rule_kind == ProofRuleKind::CallTable {
            let lo = p.bound_lo as usize;
            let payload = prog
                .const_data
                .get(lo..lo + p.bound_hi as usize * 4)
                .ok_or("call table outside const_data")?;
            targets.extend(
                payload
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|raw| u32::from_le_bytes(*raw)),
            );
        }
    }
    Ok(targets)
}

fn entry_id(prog: &RulProgram) -> Result<u32, String> {
    match prog.nodes.get(prog.output_node as usize) {
        Some(n) if n.opcode == Opcode::Func => Ok(n.in_a),
        other => Err(format!("output node is not a function: {other:?}")),
    }
}

/// Ids that execution can reach, by repeated sweeps over all bodies until nothing changes.
fn reachable_ids(prog: &RulProgram) -> Result<BTreeSet<u32>, String> {
    let bodies = func_bodies(prog);
    let mut live: BTreeSet<u32> = call_table_targets(prog)?.into_iter().collect();
    live.insert(entry_id(prog)?);
    loop {
        let before = live.len();
        for (id, body) in &bodies {
            if live.contains(id) {
                live.extend(
                    body.iter()
                        .filter(|n| matches!(n.opcode, Opcode::Call | Opcode::TaskSpawn))
                        .map(|n| n.in_a),
                );
            }
        }
        if live.len() == before {
            return Ok(live);
        }
    }
}

/// Resolves the proof a node cites through the window of its function.
fn cited_proof(
    prog: &RulProgram,
    func: u32,
    node: NodeFrame,
) -> Result<Option<ProofEntry>, String> {
    // `CallArg` stores an operand-layout flag in `proof_idx`.
    if node.proof_idx == 0 || node.opcode == Opcode::CallArg {
        return Ok(None);
    }
    let base = prog
        .proofs
        .iter()
        .find(|p| p.rule_kind == ProofRuleKind::FuncProofBase && u32::from(p.target_arena) == func)
        .map_or(0, |p| p.bound_lo as usize);
    prog.proofs
        .get(base + usize::from(node.proof_idx) - 1)
        .copied()
        .map(Some)
        .ok_or_else(|| format!("func {func}: proof {} is out of range", node.proof_idx))
}

fn is_func_level(kind: ProofRuleKind) -> bool {
    matches!(
        kind,
        ProofRuleKind::FuncSig | ProofRuleKind::FuncRegionEffect | ProofRuleKind::FuncProofBase
    )
}

fn is_program_level(kind: ProofRuleKind) -> bool {
    matches!(
        kind,
        ProofRuleKind::RegionDecl
            | ProofRuleKind::ChanDecl
            | ProofRuleKind::ConstDataSeg
            | ProofRuleKind::BrTableSpec
            | ProofRuleKind::CallTable
    )
}

/// Checks the pruned form of `plain` against the reference that keeps every function.
///
/// Returns the pruned program and the number of functions it dropped.
fn check_pruned(plain: &RulProgram, tag: &str) -> Result<(RulProgram, usize), String> {
    let (kept, kept_report) =
        optimize_program(plain).map_err(|e| format!("{tag}: reference: {e}"))?;
    let (pruned, report, _summary) =
        optimize_executable_program(plain).map_err(|e| format!("{tag}: prune: {e}"))?;
    if kept_report.eliminated_dead_funcs != 0
        || func_bodies(&kept).len() != func_bodies(plain).len()
    {
        return Err(format!("{tag}: optimize_program dropped functions"));
    }

    let live = reachable_ids(&kept)?;
    let new_id: BTreeMap<u32, u32> = live.iter().copied().zip(0u32..).collect();
    let map = |old: u32| -> Result<u32, String> {
        new_id
            .get(&old)
            .copied()
            .ok_or_else(|| format!("{tag}: live code calls dropped function {old}"))
    };

    // Same functions, same order, same bodies.
    let kept_bodies = func_bodies(&kept);
    let pruned_bodies = func_bodies(&pruned);
    let dropped = kept_bodies.len() - live.len();
    if pruned_bodies.len() != live.len() || report.eliminated_dead_funcs != dropped {
        return Err(format!(
            "{tag}: {} functions left and {} reported dropped, expected {} and {dropped}",
            pruned_bodies.len(),
            report.eliminated_dead_funcs,
            live.len()
        ));
    }
    for (&old, &new) in &new_id {
        let (Some(want), Some(got)) = (kept_bodies.get(&old), pruned_bodies.get(&new)) else {
            return Err(format!("{tag}: function {old} -> {new} is missing"));
        };
        if want.len() != got.len() {
            return Err(format!("{tag}: function {old} changed length"));
        }
        for (&want_node, &got_node) in want.iter().zip(got.iter()) {
            let want_proof = cited_proof(&kept, old, want_node)?;
            let got_proof = cited_proof(&pruned, new, got_node)?;
            let mut expected = want_node;
            if matches!(
                expected.opcode,
                Opcode::Func | Opcode::Call | Opcode::TaskSpawn
            ) {
                expected.in_a = map(expected.in_a)?;
            }
            if want_proof.is_some() {
                expected.proof_idx = got_node.proof_idx;
            }
            if expected != got_node || want_proof != got_proof {
                return Err(format!(
                    "{tag}: function {old} -> {new}: {want_node:?} ({want_proof:?}) became \
                     {got_node:?} ({got_proof:?})"
                ));
            }
        }
    }
    if entry_id(&pruned)? != map(entry_id(&kept)?)? {
        return Err(format!("{tag}: the entry function changed"));
    }

    // Signatures and region effects of the survivors, and every program-level declaration.
    let declarations = |prog: &RulProgram, renumber: bool| -> Result<Vec<ProofEntry>, String> {
        let mut out = Vec::new();
        for &p in &prog.proofs {
            if is_program_level(p.rule_kind) {
                out.push(p);
            } else if is_func_level(p.rule_kind) && p.rule_kind != ProofRuleKind::FuncProofBase {
                let id = u32::from(p.target_arena);
                if !renumber {
                    out.push(p);
                } else if live.contains(&id) {
                    let target_arena = u16::try_from(map(id)?).map_err(|e| e.to_string())?;
                    out.push(ProofEntry { target_arena, ..p });
                }
            }
        }
        Ok(out)
    };
    if declarations(&kept, true)? != declarations(&pruned, false)? {
        return Err(format!("{tag}: declarations differ"));
    }
    let want_targets: Vec<u32> = call_table_targets(&kept)?
        .into_iter()
        .map(map)
        .collect::<Result<_, _>>()?;
    if want_targets != call_table_targets(&pruned)? {
        return Err(format!("{tag}: call tables point at the wrong functions"));
    }
    if pruned.proofs.len() > kept.proofs.len() {
        return Err(format!("{tag}: pruning added proofs"));
    }

    // Same result everywhere, both backends accept it, and a second pass changes nothing.
    let want = tier0_i64(plain, tag)?;
    let got = (tier0_i64(&pruned, tag)?, native_i64(&pruned, tag)?);
    if got != (want, want) {
        return Err(format!("{tag}: expected {want}, got {got:?}"));
    }
    for target in [AotTarget::X86_64Linux, AotTarget::AArch64Linux] {
        let _elf = compile_to_elf64_bytes_for_target(&pruned, target)
            .map_err(|e| format!("{tag}: {target:?}: {e}"))?;
    }
    let (again, again_report, _) =
        optimize_executable_program(&pruned).map_err(|e| format!("{tag}: second pass: {e}"))?;
    if again_report.eliminated_dead_funcs != 0 || again.to_rl_bytes() != pruned.to_rl_bytes() {
        return Err(format!("{tag}: the second pass was not a no-op"));
    }
    Ok((pruned, dropped))
}

fn assemble(tag: &str, rul: &str) -> Result<RulProgram, String> {
    assemble_rul(rul).map_err(|e| format!("{tag}: assemble: {e}\n{rul}"))
}

/// Writes a function `(i64) -> i64` that loops exactly `bound` times, which is also its
/// `loop_bound`, then calls `callees`. Citing a proof with a smaller bound would trap.
fn push_looping_func(s: &mut String, id: u32, proof: u32, bound: u32, callees: &[u32]) {
    let _ = write!(
        s,
        "node $f{id} = Func i64x1 a={id} b=0
node $x{id} = LocalGet i64x1 a=0 b=0
node $z{id} = ConstI64 i64x1 const_i64=0
node $one{id} = ConstI64 i64x1 const_i64=1
node $lim{id} = ConstI64 i64x1 const_i64={bound}
node $ia{id} = LocalSet i64x1 a=1 b=$x{id}
node $ii{id} = LocalSet i64x1 a=2 b=$z{id}
node $blk{id} = Block i64x1 a=0 b=0
node $lp{id} = Loop i64x1 proof={proof} a=0 b=0
node $iv{id} = LocalGet i64x1 a=2 b=0
node $lt{id} = CmpLt maskx1 a=$iv{id} b=$lim{id}
node $dn{id} = MaskNot maskx1 a=$lt{id} b=0
node $ex{id} = BrIf i64x1 a=$dn{id} b=1
node $a{id} = LocalGet i64x1 a=1 b=0
node $m{id} = Mul i64x1 a=$a{id} b=$lim{id}
node $n{id} = Add i64x1 a=$m{id} b=$iv{id}
node $sa{id} = LocalSet i64x1 a=1 b=$n{id}
node $nx{id} = Add i64x1 a=$iv{id} b=$one{id}
node $si{id} = LocalSet i64x1 a=2 b=$nx{id}
node $ct{id} = Br i64x1 a=0 b=0
node $el{id} = End i64x1 a=0 b=0
node $eb{id} = End i64x1 a=0 b=0
"
    );
    for (k, callee) in callees.iter().enumerate() {
        let _ = write!(
            s,
            "node $ca{id}_{k} = LocalGet i64x1 a=1 b=0
node $cr{id}_{k} = Call i64x1 a={callee} b=$ca{id}_{k} c=none
node $cs{id}_{k} = LocalSet i64x1 a=1 b=$cr{id}_{k}
"
        );
    }
    let _ = write!(
        s,
        "node $r{id} = LocalGet i64x1 a=1 b=0
node $e{id} = End i64x1 a=$r{id} b=1
"
    );
}

/// Writes a small call-free function `(i64) -> i64`, which the optimizer inlines.
fn push_leaf_func(s: &mut String, id: u32) {
    let k = id * 7 + 3;
    let _ = write!(
        s,
        "node $f{id} = Func i64x1 a={id} b=0
node $x{id} = LocalGet i64x1 a=0 b=0
node $k{id} = ConstI64 i64x1 const_i64={k}
node $m{id} = Mul i64x1 a=$x{id} b=$k{id}
node $r{id} = Add i64x1 a=$m{id} b=$k{id}
node $e{id} = End i64x1 a=$r{id} b=1
"
    );
}

#[test]
fn dead_funcs_are_dropped_and_interleaved_proofs_follow_the_survivors() -> Result<(), String> {
    // Functions 0, 2 and 5 are dead (5 calls live function 1); 3 is inlined into the entry and
    // then dead too. Dead proofs sit before, between and after live ones, with smaller bounds.
    let mut s = String::from(
        "\
cap 0x0
proof 1 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 2 rule=loop_bound target=0 lo=0 hi=1 witness=0
proof 3 rule=func_sig target=1 lo=1 hi=i64 witness=i64
proof 4 rule=loop_bound target=0 lo=0 hi=6 witness=0
proof 5 rule=func_sig target=2 lo=1 hi=i64 witness=i64
proof 6 rule=loop_bound target=0 lo=0 hi=2 witness=0
proof 7 rule=func_sig target=3 lo=1 hi=i64 witness=i64
proof 8 rule=func_sig target=4 lo=1 hi=i64 witness=i64
proof 9 rule=loop_bound target=0 lo=0 hi=5 witness=0
proof 10 rule=func_sig target=5 lo=1 hi=i64 witness=i64
proof 11 rule=loop_bound target=0 lo=0 hi=3 witness=0
proof 12 rule=func_sig target=6 lo=0 hi=0 witness=i64
",
    );
    push_looping_func(&mut s, 0, 2, 1, &[]);
    push_looping_func(&mut s, 1, 4, 6, &[]);
    push_looping_func(&mut s, 2, 6, 2, &[0]);
    push_leaf_func(&mut s, 3);
    push_looping_func(&mut s, 4, 9, 5, &[1]);
    push_looping_func(&mut s, 5, 11, 3, &[2, 1]);
    s.push_str(
        "\
node $f6 = Func i64x1 a=6 b=0
node $c = ConstI64 i64x1 const_i64=9
node $v = Call i64x1 a=4 b=$c c=none
node $w = Call i64x1 a=3 b=$v c=none
node $e6 = End i64x1 a=$w b=1
output $f6
",
    );
    let plain = assemble("interleaved", &s)?;
    let (pruned, dropped) = check_pruned(&plain, "interleaved")?;
    assert_eq!(dropped, 4, "0, 2, 5 and the inlined 3");
    // 3 signatures are left, plus all 5 loop bounds: the survivors share one proof window.
    assert_eq!(pruned.proofs.len(), 8);
    assert!(pruned.to_rl_bytes().len() < plain.to_rl_bytes().len() * 2 / 3);
    Ok(())
}

#[test]
fn task_and_call_table_targets_stay_alive_under_new_ids() -> Result<(), String> {
    // 0, 3 and 6 are dead. 1 is only spawned, 2 and 4 are only reachable through table 0, and 5
    // only through table 1, which no live code uses but the verifier still checks.
    let mut s = String::from(
        "\
cap TASK|DIVERGE
call_table 0 funcs=4,2,4
call_table 1 funcs=5
",
    );
    for id in 0..7 {
        let _ = writeln!(
            s,
            "proof {} rule=func_sig target={id} lo=1 hi=i64 witness=i64",
            id + 3
        );
    }
    s.push_str("proof 10 rule=func_sig target=7 lo=0 hi=0 witness=i64\n");
    for id in 0..7u32 {
        let _ = writeln!(
            s,
            "proof {} rule=loop_bound target=0 lo=0 hi={} witness=0",
            id + 11,
            id + 2
        );
    }
    for id in 0..6 {
        push_looping_func(&mut s, id, id + 11, id + 2, &[]);
    }
    s.push_str(
        "\
node $f6 = Func i64x1 a=6 b=0
node $x6 = LocalGet i64x1 a=0 b=0
node $z6 = ConstI64 i64x1 const_i64=0
node $r6 = CallIndirect i64x1 table=1 idx=$z6 b=$x6 c=none
node $q6 = Call i64x1 a=0 b=$r6 c=none
node $e6 = End i64x1 a=$q6 b=1
node $f7 = Func i64x1 a=7 b=0
node $c = ConstI64 i64x1 const_i64=5
node $i0 = ConstI64 i64x1 const_i64=0
node $i1 = ConstI64 i64x1 const_i64=1
node $h = TaskSpawn i64x1 a=1 b=$c c=none
node $j = TaskJoin i64x1 a=$h b=0
node $t0 = CallIndirect i64x1 table=0 idx=$i0 b=$j c=none
node $t1 = CallIndirect i64x1 table=0 idx=$i1 b=$t0 c=none
node $e7 = End i64x1 a=$t1 b=1
output $f7
",
    );
    let plain = assemble("tables", &s)?;
    let (pruned, dropped) = check_pruned(&plain, "tables")?;
    assert_eq!(dropped, 3, "0, 3 and 6");
    assert_eq!(call_table_targets(&pruned)?, [2, 1, 2, 3]);
    Ok(())
}

#[test]
fn linked_stdlib_keeps_only_the_functions_the_entry_uses() -> Result<(), String> {
    let entry = assemble(
        "entry",
        "\
cap 0x0
import region vec.meta 0
import region vec.i64_data 1
import func vec::new_i64 0
import func vec::push_i64 1
import func vec::get_i64 2
export func app::main 3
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
node $f = Func i64x1 a=3 b=0
node $z = ConstI64 i64x1 const_i64=0
node $one = ConstI64 i64x1 const_i64=1
node $cap = ConstI64 i64x1 const_i64=1
node $v = Call i64x1 a=0 b=$cap c=none
node $k0 = ConstI64 i64x1 const_i64=4100
node $k1 = ConstI64 i64x1 const_i64=42
node $p0 = Call i64x1 a=1 b=$v c=$k0
node $p1 = Call i64x1 a=1 b=$v c=$k1
node $g0 = Call i64x1 a=2 b=$v c=$z
node $g1 = Call i64x1 a=2 b=$v c=$one
node $sum = Add i64x1 a=$g0 b=$g1
node $e = End i64x1 a=$sum b=1
output $f
",
    )?;
    let mut modules = Vec::new();
    for (name, src) in [
        ("json_tape", include_str!("../stdlib/json_tape.rul")),
        ("http", include_str!("../stdlib/http.rul")),
        ("vec", include_str!("../stdlib/vec.rul")),
        ("str_buf", include_str!("../stdlib/str_buf.rul")),
        ("hex", include_str!("../stdlib/hex.rul")),
        ("base64", include_str!("../stdlib/base64.rul")),
        ("slab", include_str!("../stdlib/slab.rul")),
    ] {
        modules.push(assemble(name, src)?);
    }
    modules.push(entry);
    let linked = link_modules(&modules, &LinkOptions::default())
        .map_err(|e| format!("link: {e}"))?
        .program;
    assert_eq!(tier0_i64(&linked, "stdlib")?, 4142);

    let (pruned, dropped) = check_pruned(&linked, "stdlib")?;
    let left = func_bodies(&pruned).len();
    assert!(left <= 8 && dropped >= 40, "{left} left, {dropped} dropped");
    let elf_len = |prog| {
        compile_to_elf64_bytes_for_target(prog, AotTarget::X86_64Linux)
            .map(|(elf, _report)| elf.len())
            .map_err(|e| e.to_string())
    };
    let (full, small) = (elf_len(&linked)?, elf_len(&pruned)?);
    assert!(
        small * 4 < full,
        "ELF only went from {full} to {small} bytes"
    );
    Ok(())
}

#[test]
fn proof_windows_move_when_dead_neighbours_disappear() -> Result<(), String> {
    // 12 modules with 60 distinct loop bounds each. Module `m` loops `600 + m` times under a
    // bound of exactly that size, so a window that is off by one entry traps or changes proofs.
    let mut modules = Vec::new();
    for m in 0..12u32 {
        let mut s = format!(
            "cap 0x0\nexport func w{m} 0\nproof 1 rule=func_sig target=0 lo=1 hi=i64 witness=i64\n"
        );
        for k in 0..60 {
            let _ = writeln!(
                s,
                "proof {} rule=loop_bound target=0 lo=0 hi={} witness=0",
                k + 2,
                600 + m + k * 100
            );
        }
        push_looping_func(&mut s, 0, 2, 600 + m, &[]);
        // Keep the other bounds referenced: loops that leave after one step.
        let tail = "node $r0 = LocalGet i64x1 a=1 b=0\nnode $e0 = End i64x1 a=$r0 b=1\n";
        s.truncate(s.len() - tail.len());
        for k in 1..60 {
            let _ = writeln!(s, "node $q{k} = Loop i64x1 proof={} a=0 b=0", k + 2);
            let _ = writeln!(s, "node $qe{k} = End i64x1 a=0 b=0");
        }
        s.push_str(tail);
        s.push_str("output $f0\n");
        modules.push(assemble("worker", &s)?);
    }
    for (tag, used) in [
        ("first", vec![0u32]),
        ("last", vec![11]),
        ("middle", vec![3, 7, 8]),
        ("all", (0..12).collect()),
    ] {
        let mut s = String::from("cap 0x0\n");
        for (i, m) in used.iter().enumerate() {
            let _ = writeln!(s, "import func w{m} {i}");
        }
        let main = used.len();
        for i in 0..main {
            let _ = writeln!(
                s,
                "proof {} rule=func_sig target={i} lo=1 hi=i64 witness=i64",
                i + 1
            );
        }
        let _ = writeln!(
            s,
            "proof {} rule=func_sig target={main} lo=0 hi=0 witness=i64",
            main + 1
        );
        let _ = writeln!(s, "node $f = Func i64x1 a={main} b=0");
        let _ = writeln!(s, "node $v0 = ConstI64 i64x1 const_i64=1");
        for i in 0..main {
            let _ = writeln!(s, "node $v{} = Call i64x1 a={i} b=$v{i} c=none", i + 1);
        }
        let _ = writeln!(s, "node $e = End i64x1 a=$v{main} b=1\noutput $f");
        let mut linked_from = modules.clone();
        linked_from.push(assemble(tag, &s)?);
        let linked = link_modules(&linked_from, &LinkOptions::default())
            .map_err(|e| format!("{tag}: link: {e}"))?
            .program;
        let windows = |prog: &RulProgram| {
            prog.proofs
                .iter()
                .filter(|p| p.rule_kind == ProofRuleKind::FuncProofBase)
                .count()
        };
        // The linker gives a window to every function that cites a node proof: not to the entry.
        assert_eq!(windows(&linked), 12, "{tag}");
        let (pruned, dropped) = check_pruned(&linked, tag)?;
        assert_eq!(dropped, 12 - used.len(), "{tag}");
        assert_eq!(windows(&pruned), used.len(), "{tag}");
        // Without a dead function the program keeps every section as it was.
        if dropped == 0 {
            assert_eq!(pruned.proofs, linked.proofs, "{tag}");
        }
    }
    Ok(())
}

#[test]
fn proof_indexes_follow_entries_dropped_inside_a_window() -> Result<(), String> {
    // Function 1 is live and its hand-written window starts with the signatures of the dead
    // functions 0 and 2, so its loop bound moves from place 3 to place 1 in the window.
    let mut s = String::from(
        "\
cap 0x0
proof 1 rule=loop_bound target=0 lo=0 hi=2 witness=0
proof 2 rule=func_sig target=1 lo=1 hi=i64 witness=i64
proof 3 rule=loop_bound target=0 lo=0 hi=4 witness=0
proof 4 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 5 rule=func_sig target=2 lo=1 hi=i64 witness=i64
proof 6 rule=loop_bound target=0 lo=0 hi=7 witness=0
proof 7 rule=func_sig target=3 lo=0 hi=0 witness=i64
proof 8 rule=func_proof_base target=0 lo=0 hi=1 witness=0
proof 9 rule=func_proof_base target=1 lo=3 hi=3 witness=0
proof 10 rule=func_proof_base target=2 lo=2 hi=1 witness=0
",
    );
    push_looping_func(&mut s, 0, 1, 2, &[]);
    push_looping_func(&mut s, 1, 3, 7, &[]);
    push_looping_func(&mut s, 2, 1, 4, &[1]);
    s.push_str(
        "\
node $f3 = Func i64x1 a=3 b=0
node $c = ConstI64 i64x1 const_i64=5
node $v = Call i64x1 a=1 b=$c c=none
node $e3 = End i64x1 a=$v b=1
output $f3
",
    );
    let plain = assemble("window", &s)?;
    let (pruned, dropped) = check_pruned(&plain, "window")?;
    assert_eq!(dropped, 2);
    let cited: Vec<u8> = pruned
        .nodes
        .iter()
        .filter(|n| n.opcode == Opcode::Loop)
        .map(|n| n.proof_idx)
        .collect();
    assert_eq!(cited, [1]);
    Ok(())
}

#[test]
fn foreign_call_argument_flags_are_not_taken_for_proofs() -> Result<(), String> {
    // `CallArg proof=1` marks extra arguments of a foreign call. Entry 1 of the proof table is
    // the signature of a dropped function, so treating the flag as a reference would fail.
    let mut s = String::from(
        "\
cap FFI
ffi 0 lib=\"libc.so.6\" sym=\"prctl\" params=i64,i64,i64,i64 ret=i64
proof 1 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 2 rule=func_sig target=1 lo=0 hi=0 witness=i64
",
    );
    push_leaf_func(&mut s, 0);
    s.push_str(
        "\
node $f1 = Func i64x1 a=1 b=0
node $z = ConstI64 i64x1 const_i64=0
node $opt = ConstI64 i64x1 const_i64=3
node $ca = CallArg i64x1 proof=1 a=$z b=none
node $r = FfiCall i64x1 a=0 b=$opt c=$z d=$z
node $e1 = End i64x1 a=$r b=1
output $f1
",
    );
    let plain = assemble("foreign", &s)?;
    let (pruned, report, _) =
        optimize_executable_program(&plain).map_err(|e| format!("foreign: {e}"))?;
    assert_eq!(report.eliminated_dead_funcs, 1);
    assert_eq!(pruned.ffi_meta, plain.ffi_meta);
    let flags: Vec<u8> = pruned
        .nodes
        .iter()
        .filter(|n| n.opcode == Opcode::CallArg)
        .map(|n| n.proof_idx)
        .collect();
    assert_eq!(flags, [1]);
    Ok(())
}

#[test]
fn functions_with_outside_names_are_never_dropped() -> Result<(), String> {
    let body = "\
proof 1 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 2 rule=func_sig target=1 lo=1 hi=i64 witness=i64
proof 3 rule=func_sig target=2 lo=0 hi=0 witness=i64
";
    let mut funcs = String::new();
    push_leaf_func(&mut funcs, 0);
    push_leaf_func(&mut funcs, 1);
    funcs.push_str(
        "\
node $f2 = Func i64x1 a=2 b=0
node $c = ConstI64 i64x1 const_i64=3
node $e2 = End i64x1 a=$c b=1
output $f2
",
    );
    let count = |prog: &RulProgram| func_bodies(prog).len();

    // No names: both helpers go. The same program as a C library or a module keeps them.
    let anonymous = assemble("anonymous", &format!("cap 0x0\n{body}{funcs}"))?;
    let (_, dropped) = check_pruned(&anonymous, "anonymous")?;
    assert_eq!(dropped, 2);

    let library = assemble(
        "library",
        &format!("cap 0x0\nc_export 0 func=1 sym=\"helper\" params=i64 ret=i64\n{body}{funcs}"),
    )?;
    let (kept, report, _) =
        optimize_shared_library_program(&library).map_err(|e| format!("library: {e}"))?;
    assert_eq!((count(&kept), report.eliminated_dead_funcs), (3, 0));
    let (kept, report, _) =
        optimize_executable_program(&library).map_err(|e| format!("library as program: {e}"))?;
    assert_eq!((count(&kept), report.eliminated_dead_funcs), (3, 0));

    let module = assemble(
        "module",
        &format!("cap 0x0\nexport func helper 1\n{body}{funcs}"),
    )?;
    let (kept, report) = optimize_program(&module).map_err(|e| format!("module: {e}"))?;
    assert_eq!((count(&kept), report.eliminated_dead_funcs), (3, 0));
    let (kept, report, _) =
        optimize_executable_program(&module).map_err(|e| format!("module as program: {e}"))?;
    assert_eq!((count(&kept), report.eliminated_dead_funcs), (3, 0));
    Ok(())
}

#[test]
fn random_call_graphs_match_the_reference() -> Result<(), String> {
    // xorshift64: fixed seed, so a failure names a program that can be rebuilt.
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut below = move |n: u32| -> u32 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        u32::try_from(state % u64::from(n.max(1))).unwrap_or(0)
    };
    let mut total_dropped = 0usize;
    let mut unchanged = 0usize;
    for round in 0..400 {
        let entry = 2 + below(10);
        let looping: Vec<bool> = (0..entry).map(|_| below(3) != 0).collect();
        // Table entries must come before their callers to keep the call graph acyclic.
        let table: Vec<u32> = if below(3) == 0 {
            (0..=below(3)).map(|_| below(entry)).collect()
        } else {
            Vec::new()
        };

        // Declarations in random order, so live and dead proofs interleave.
        let mut decls: Vec<(u32, String)> = Vec::new();
        for id in 0..entry {
            decls.push((
                u32::MAX,
                format!("rule=func_sig target={id} lo=1 hi=i64 witness=i64"),
            ));
            let bound = 1 + id * 2;
            decls.push((
                id,
                format!("rule=loop_bound target=0 lo=0 hi={bound} witness=0"),
            ));
        }
        decls.push((
            u32::MAX,
            format!("rule=func_sig target={entry} lo=0 hi=0 witness=i64"),
        ));
        for i in (1..decls.len()).rev() {
            let j = below(u32::try_from(i + 1).unwrap_or(1)) as usize;
            decls.swap(i, j);
        }
        // `optimize_program` tells executables from modules by the last signature, which the
        // linker always gives to the entry.
        let entry_sig = format!("rule=func_sig target={entry} ");
        let own = decls.iter().position(|(_, d)| d.starts_with(&entry_sig));
        let last = decls
            .iter()
            .rposition(|(_, d)| d.starts_with("rule=func_sig "));
        if let (Some(own), Some(last)) = (own, last) {
            decls.swap(own, last);
        }
        let mut s = String::from("cap 0x0\n");
        let mut next_proof = 1u32;
        if !table.is_empty() {
            let ids: Vec<String> = table.iter().map(u32::to_string).collect();
            let _ = writeln!(s, "call_table 0 funcs={}", ids.join(","));
            next_proof += 1;
        }
        let mut loop_proof = BTreeMap::new();
        for (owner, text) in &decls {
            let _ = writeln!(s, "proof {next_proof} {text}");
            loop_proof.insert(*owner, next_proof);
            next_proof += 1;
        }

        for id in 0..entry {
            if looping.get(id as usize) == Some(&true) {
                let callees: Vec<u32> = if id == 0 {
                    Vec::new()
                } else {
                    (0..below(3)).map(|_| below(id)).collect()
                };
                let proof = loop_proof.get(&id).copied().unwrap_or(0);
                push_looping_func(&mut s, id, proof, 1 + id * 2, &callees);
            } else {
                push_leaf_func(&mut s, id);
            }
        }
        let _ = writeln!(s, "node $f = Func i64x1 a={entry} b=0");
        let _ = writeln!(s, "node $v0 = ConstI64 i64x1 const_i64={}", below(1000));
        let calls = below(3);
        for i in 0..calls {
            let _ = writeln!(
                s,
                "node $v{} = Call i64x1 a={} b=$v{i} c=none",
                i + 1,
                below(entry)
            );
        }
        let mut last = format!("$v{calls}");
        if !table.is_empty() && below(2) == 0 {
            let idx = below(u32::try_from(table.len()).unwrap_or(1));
            let _ = writeln!(s, "node $ti = ConstI64 i64x1 const_i64={idx}");
            let _ = writeln!(
                s,
                "node $tv = CallIndirect i64x1 table=0 idx=$ti b={last} c=none"
            );
            last = String::from("$tv");
        }
        let _ = writeln!(s, "node $e = End i64x1 a={last} b=1\noutput $f");

        let tag = format!("random {round}");
        let plain = assemble(&tag, &s)?;
        let (_, dropped) = check_pruned(&plain, &tag).map_err(|e| format!("{e}\n{s}"))?;
        total_dropped += dropped;
        unchanged += usize::from(dropped == 0);
    }
    assert!(
        total_dropped > 800,
        "only {total_dropped} functions were dropped"
    );
    assert!(
        unchanged > 5,
        "only {unchanged} programs had no dead function"
    );
    Ok(())
}
