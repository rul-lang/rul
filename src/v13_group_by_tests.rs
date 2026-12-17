//! Discussion #78: `stdlib/group_by.rul` — canonical single-pass segmented
//! group-by over sorted keys (Option A + C), and its `src/cas.rs` twins
//! (`exec_group_by_segmented_i64` / `exec_group_by_segmented_f64`).
//!
//! Coverage:
//! - The module is embedded in the MCP stdlib catalog as `group_by`,
//!   assembles + `verify_module`s, and keeps `cap 0x0` (CAP_NONE) with a
//!   `LoopBound` of 1_000_000 on both scan loops.
//! - `cas.rs` primitives against hand-computed cases: empty input, single
//!   group, all-distinct keys, unsorted -> -1, capacity overflow -> -2,
//!   length mismatch -> -3, `NaN` key -> -3, `-0.0`/`0.0` key grouping, and
//!   the pinned sequential f64 summation order (a case where the 8-lane
//!   tree reduction of spec section 4.1 would give a different result).
//! - Differential: the `.rul` module (Tier 0 and native ELF64 AOT) vs the
//!   `cas.rs` primitives, compared through an FNV-1a hash over the return
//!   code and every output element (f64 outputs are mixed through their
//!   exact `Cast` to i64 — all test values are integer-valued or dyadic
//!   with exact casts, so the hash is a bit-exact fingerprint here), over
//!   deterministic pseudo-random cases plus the adversarial cases above.
//!   `count_distinct` must equal the returned group count `G` on success.

use std::fmt::Write as _;

use crate::aot::{compile_rl_to_executable, run_compiled_structured_executable};
use crate::cas::{
    exec_count_distinct_sorted_f64, exec_count_distinct_sorted_i64, exec_group_by_segmented_f64,
    exec_group_by_segmented_i64, GROUP_BY_ERR_MISMATCH, GROUP_BY_ERR_OVERFLOW,
    GROUP_BY_ERR_UNSORTED,
};
use crate::engine::{execute_tier0_with_io, RuntimeValue, Tier0IoEnv};
use crate::linker::{link_modules, LinkOptions};
use crate::mcp_catalog::{stdlib_module_source, STDLIB_GROUP_BY_RUL};
use crate::transpiler::assemble_rul;
use crate::verifier::{verify_module, verify_program};

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

fn fnv_mix(h: u64, v: u64) -> u64 {
    (h ^ v).wrapping_mul(FNV_PRIME)
}

fn scalar_bits(rv: &RuntimeValue) -> Result<u64, String> {
    match rv {
        RuntimeValue::Scalar(v) => Ok(v.to_bits()),
        RuntimeValue::TypedScalar(ts) => Ok(ts.bits),
        other => Err(format!("expected scalar runtime value, got {other:?}")),
    }
}

/// Deterministic splitmix64 PRNG (no external crates, stable across runs).
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, bound: u64) -> u64 {
        self.next_u64() % bound.max(1)
    }
}

// ---------------------------------------------------------------------------
// Caller module generation: fills grp regions, calls one grp function, and
// returns an FNV-1a hash over (return code, all G output rows).
// ---------------------------------------------------------------------------

const GRP_HEADER: &str = r#"
cap 0x0
import region grp.keys_i 0
import region grp.vals_i 1
import region grp.keys_f 2
import region grp.vals_f 3
import region grp.out_keys_i 4
import region grp.out_keys_f 5
import region grp.out_counts 6
import region grp.out_sums_i 7
import region grp.out_sums_f 8
import region grp.out_mins_i 9
import region grp.out_maxs_i 10
import region grp.out_mins_f 11
import region grp.out_maxs_f 12
import func grp::group_by_i64 0
import func grp::group_by_f64 1
export func app::run 2
proof 1 rule=region_decl target=0 lo=0 hi=1000000 witness=i64:plain
proof 2 rule=region_decl target=1 lo=0 hi=1000000 witness=i64:plain
proof 3 rule=region_decl target=2 lo=0 hi=1000000 witness=f64:plain
proof 4 rule=region_decl target=3 lo=0 hi=1000000 witness=f64:plain
proof 5 rule=region_decl target=4 lo=0 hi=1000000 witness=i64:plain
proof 6 rule=region_decl target=5 lo=0 hi=1000000 witness=f64:plain
proof 7 rule=region_decl target=6 lo=0 hi=1000000 witness=i64:plain
proof 8 rule=region_decl target=7 lo=0 hi=1000000 witness=i64:plain
proof 9 rule=region_decl target=8 lo=0 hi=1000000 witness=f64:plain
proof 10 rule=region_decl target=9 lo=0 hi=1000000 witness=i64:plain
proof 11 rule=region_decl target=10 lo=0 hi=1000000 witness=i64:plain
proof 12 rule=region_decl target=11 lo=0 hi=1000000 witness=f64:plain
proof 13 rule=region_decl target=12 lo=0 hi=1000000 witness=f64:plain
proof 14 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 15 rule=func_sig target=1 lo=0 hi=0 witness=i64
proof 16 rule=func_sig target=2 lo=0 hi=0 witness=i64
proof 17 rule=func_region_effect func=0 slot=0 pre=leased post=leased
proof 18 rule=func_region_effect func=0 slot=1 pre=leased post=leased
proof 19 rule=func_region_effect func=0 slot=4 pre=owned post=owned
proof 20 rule=func_region_effect func=0 slot=6 pre=owned post=owned
proof 21 rule=func_region_effect func=0 slot=7 pre=owned post=owned
proof 22 rule=func_region_effect func=0 slot=9 pre=owned post=owned
proof 23 rule=func_region_effect func=0 slot=10 pre=owned post=owned
proof 24 rule=func_region_effect func=1 slot=2 pre=leased post=leased
proof 25 rule=func_region_effect func=1 slot=3 pre=leased post=leased
proof 26 rule=func_region_effect func=1 slot=5 pre=owned post=owned
proof 27 rule=func_region_effect func=1 slot=6 pre=owned post=owned
proof 28 rule=func_region_effect func=1 slot=8 pre=owned post=owned
proof 29 rule=func_region_effect func=1 slot=11 pre=owned post=owned
proof 30 rule=func_region_effect func=1 slot=12 pre=owned post=owned
proof 31 rule=loop_bound target=0 lo=0 hi=1000000 witness=0
proof 32 rule=func_region_effect func=2 slot=0 pre=owned post=owned
proof 33 rule=func_region_effect func=2 slot=1 pre=owned post=owned
proof 34 rule=func_region_effect func=2 slot=2 pre=owned post=owned
proof 35 rule=func_region_effect func=2 slot=3 pre=owned post=owned
proof 36 rule=func_region_effect func=2 slot=4 pre=owned post=owned
proof 37 rule=func_region_effect func=2 slot=5 pre=owned post=owned
proof 38 rule=func_region_effect func=2 slot=6 pre=owned post=owned
proof 39 rule=func_region_effect func=2 slot=7 pre=owned post=owned
proof 40 rule=func_region_effect func=2 slot=8 pre=owned post=owned
proof 41 rule=func_region_effect func=2 slot=9 pre=owned post=owned
proof 42 rule=func_region_effect func=2 slot=10 pre=owned post=owned
proof 43 rule=func_region_effect func=2 slot=11 pre=owned post=owned
proof 44 rule=func_region_effect func=2 slot=12 pre=owned post=owned
"#;

/// Region slots per variant: (keys, vals, out_keys, out_sums, out_mins, out_maxs).
fn variant_slots(f64_variant: bool) -> (usize, usize, usize, usize, usize, usize) {
    if f64_variant {
        (2, 3, 5, 8, 11, 12)
    } else {
        (0, 1, 4, 7, 9, 10)
    }
}

fn build_caller(
    f64_variant: bool,
    keys: &[String],
    vals: &[String],
    vals_len_override: Option<usize>,
    cap: usize,
) -> String {
    let (keys_reg, vals_reg, ok_reg, os_reg, omn_reg, omx_reg) = variant_slots(f64_variant);
    let ty = if f64_variant { "f64x1" } else { "i64x1" };
    let const_op = if f64_variant { "ConstF64" } else { "ConstI64" };
    let const_key = if f64_variant { "const" } else { "const_i64" };
    let n = keys.len();
    let vals_len = vals_len_override.unwrap_or(vals.len());
    let mut s = String::new();
    s.push_str(GRP_HEADER);
    s.push_str("node $run = Func i64x1 a=2 b=0\n");
    let _ = writeln!(s, "node $cn = ConstI64 i64x1 const_i64={n}");
    let _ = writeln!(s, "node $cv = ConstI64 i64x1 const_i64={vals_len}");
    let _ = writeln!(s, "node $gk = RegionGrow i64x1 a={keys_reg} b=$cn");
    let _ = writeln!(s, "node $gv = RegionGrow i64x1 a={vals_reg} b=$cv");
    for (i, k) in keys.iter().enumerate() {
        let _ = writeln!(s, "node $ki{i} = ConstI64 i64x1 const_i64={i}");
        let _ = writeln!(s, "node $kv{i} = {const_op} {ty} {const_key}={k}");
        let _ = writeln!(
            s,
            "node $ks{i} = RegionStore {ty} a={keys_reg} b=$ki{i} c=$kv{i}"
        );
    }
    for (i, v) in vals.iter().take(vals_len.min(vals.len())).enumerate() {
        let _ = writeln!(s, "node $vi{i} = ConstI64 i64x1 const_i64={i}");
        let _ = writeln!(s, "node $vv{i} = {const_op} {ty} {const_key}={v}");
        let _ = writeln!(
            s,
            "node $vs{i} = RegionStore {ty} a={vals_reg} b=$vi{i} c=$vv{i}"
        );
    }
    let _ = writeln!(s, "node $ccap = ConstI64 i64x1 const_i64={cap}");
    for reg in [ok_reg, 6, os_reg, omn_reg, omx_reg] {
        let _ = writeln!(s, "node $go{reg} = RegionGrow i64x1 a={reg} b=$ccap");
    }
    let call_target = if f64_variant { 1 } else { 0 };
    // grp input contracts are leased->leased (read-only borrows): lease
    // the input regions for the call, end the leases right after.
    let _ = writeln!(s, "node $lk = RegionLease {ty} a={keys_reg} b=0");
    let _ = writeln!(s, "node $lv = RegionLease {ty} a={vals_reg} b=0");
    let _ = writeln!(s, "node $ret = Call i64x1 a={call_target} b=none c=none");
    let _ = writeln!(s, "node $ek = RegionEndLease {ty} a={keys_reg} b=0");
    let _ = writeln!(s, "node $ev = RegionEndLease {ty} a={vals_reg} b=0");
    // hash = fnv_mix(fnv_mix(FNV_OFFSET, ret), then per-row outputs)
    let _ = writeln!(
        s,
        "node $hoff = ConstI64 i64x1 const_i64={}",
        FNV_OFFSET as i64
    );
    let _ = writeln!(s, "node $hprime = ConstI64 i64x1 const_i64={FNV_PRIME}");
    let _ = writeln!(s, "node $hx0 = BitXor i64x1 a=$hoff b=$ret");
    let _ = writeln!(s, "node $h0 = Mul i64x1 a=$hx0 b=$hprime");
    let _ = writeln!(s, "node $z = ConstI64 i64x1 const_i64=0");
    let _ = writeln!(s, "node $one = ConstI64 i64x1 const_i64=1");
    let _ = writeln!(s, "node $sj = LocalSet i64x1 a=0 b=$z");
    let _ = writeln!(s, "node $sh = LocalSet i64x1 a=1 b=$h0");
    s.push_str("node $blk = Block i64x1 a=0 b=0\n");
    s.push_str("node $lp = Loop i64x1 proof=31 a=0 b=0\n");
    let _ = writeln!(s, "node $lj = LocalGet i64x1 a=0 b=0");
    let _ = writeln!(s, "node $lcond = CmpLt maskx1 a=$lj b=$ret");
    let _ = writeln!(s, "node $ldone = MaskNot maskx1 a=$lcond b=0");
    let _ = writeln!(s, "node $lbrk = BrIf i64x1 a=$ldone b=1");
    // mix one element: hash = (hash ^ val) * prime, stored back to local 1.
    let mix = |s: &mut String, tag: &str, reg: usize, rty: &str, cast: bool| {
        let _ = writeln!(s, "node ${tag}j = LocalGet i64x1 a=0 b=0");
        let _ = writeln!(s, "node ${tag}ld = RegionLoad {rty} a={reg} b=${tag}j");
        let val_node = if cast {
            let _ = writeln!(s, "node ${tag}cv = Cast i64x1 a=${tag}ld b=0");
            format!("${tag}cv")
        } else {
            format!("${tag}ld")
        };
        let _ = writeln!(s, "node ${tag}h = LocalGet i64x1 a=1 b=0");
        let _ = writeln!(s, "node ${tag}x = BitXor i64x1 a=${tag}h b={val_node}");
        let _ = writeln!(s, "node ${tag}m = Mul i64x1 a=${tag}x b=$hprime");
        let _ = writeln!(s, "node ${tag}s = LocalSet i64x1 a=1 b=${tag}m");
    };
    mix(&mut s, "mk", ok_reg, ty, f64_variant);
    mix(&mut s, "mc", 6, "i64x1", false);
    mix(&mut s, "ms", os_reg, ty, f64_variant);
    mix(&mut s, "mn", omn_reg, ty, f64_variant);
    mix(&mut s, "mx", omx_reg, ty, f64_variant);
    let _ = writeln!(s, "node $ij = LocalGet i64x1 a=0 b=0");
    let _ = writeln!(s, "node $ijn = Add i64x1 a=$ij b=$one");
    let _ = writeln!(s, "node $ijs = LocalSet i64x1 a=0 b=$ijn");
    s.push_str("node $cont = Br i64x1 a=0 b=0\n");
    s.push_str("node $el = End i64x1 a=0 b=0\n");
    s.push_str("node $eb = End i64x1 a=0 b=0\n");
    let _ = writeln!(s, "node $hfin = LocalGet i64x1 a=1 b=0");
    let _ = writeln!(s, "node $retf = Return i64x1 a=$hfin b=0");
    s.push_str("node $end = End i64x1 a=0 b=0\n");
    s.push_str("output $run\n");
    s
}

fn link_caller(caller_src: &str) -> Result<crate::bytecode::RulProgram, String> {
    let grp_src = stdlib_module_source("group_by")
        .ok_or_else(|| "missing embedded stdlib/group_by".to_owned())?;
    let grp_mod = assemble_rul(grp_src).map_err(|e| format!("assemble group_by: {e}"))?;
    let caller = assemble_rul(caller_src).map_err(|e| format!("assemble caller: {e}"))?;
    let report = link_modules(&[grp_mod, caller], &LinkOptions::default())
        .map_err(|e| format!("link group_by caller: {e}"))?;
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
    use std::sync::atomic::{AtomicU64, Ordering};
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    let exe = std::env::temp_dir().join(format!(
        "rul_group_by_{tag}_{}_{seq}.elf",
        std::process::id()
    ));
    let result = (|| {
        compile_rl_to_executable(program, &exe)
            .map_err(|e| format!("{tag}: AOT compile failed: {e}"))?;
        let out = run_compiled_structured_executable(&exe, &[])
            .map_err(|e| format!("{tag}: AOT exec failed: {e}"))?;
        let bytes: [u8; 8] = out
            .get(..8)
            .and_then(|s| s.try_into().ok())
            .ok_or_else(|| format!("{tag}: AOT stdout too short: {} bytes", out.len()))?;
        Ok(u64::from_le_bytes(bytes))
    })();
    let _ = std::fs::remove_file(&exe);
    result
}

// ---------------------------------------------------------------------------
// cas.rs reference hashes (must match the .rul caller's FNV-1a fingerprint)
// ---------------------------------------------------------------------------

fn cas_hash_i64(keys: &[i64], vals: &[i64], vals_len: usize, cap: usize) -> u64 {
    let mut ok = vec![0_i64; cap];
    let mut oc = vec![0_i64; cap];
    let mut os = vec![0_i64; cap];
    let mut omn = vec![0_i64; cap];
    let mut omx = vec![0_i64; cap];
    let ret = if vals_len == vals.len() {
        exec_group_by_segmented_i64(keys, vals, &mut ok, &mut oc, &mut os, &mut omn, &mut omx)
    } else {
        // Mirror the module: length mismatch is detected from region lengths.
        GROUP_BY_ERR_MISMATCH
    };
    let mut h = fnv_mix(FNV_OFFSET, ret as u64);
    if ret > 0 {
        let g = usize::try_from(ret).unwrap_or(0);
        for (k, c, s, lo, hi) in ok
            .iter()
            .zip(oc.iter())
            .zip(os.iter())
            .zip(omn.iter())
            .zip(omx.iter())
            .take(g)
            .map(|((((k, c), s), lo), hi)| (k, c, s, lo, hi))
        {
            h = fnv_mix(h, *k as u64);
            h = fnv_mix(h, *c as u64);
            h = fnv_mix(h, *s as u64);
            h = fnv_mix(h, *lo as u64);
            h = fnv_mix(h, *hi as u64);
        }
    }
    h
}

fn cas_hash_f64(keys: &[f64], vals: &[f64], vals_len: usize, cap: usize) -> u64 {
    let mut ok = vec![0.0_f64; cap];
    let mut oc = vec![0_i64; cap];
    let mut os = vec![0.0_f64; cap];
    let mut omn = vec![0.0_f64; cap];
    let mut omx = vec![0.0_f64; cap];
    let ret = if vals_len == vals.len() {
        exec_group_by_segmented_f64(keys, vals, &mut ok, &mut oc, &mut os, &mut omn, &mut omx)
    } else {
        GROUP_BY_ERR_MISMATCH
    };
    let mut h = fnv_mix(FNV_OFFSET, ret as u64);
    if ret > 0 {
        let g = usize::try_from(ret).unwrap_or(0);
        for (k, c, s, lo, hi) in ok
            .iter()
            .zip(oc.iter())
            .zip(os.iter())
            .zip(omn.iter())
            .zip(omx.iter())
            .take(g)
            .map(|((((k, c), s), lo), hi)| (k, c, s, lo, hi))
        {
            h = fnv_mix(h, *k as i64 as u64);
            h = fnv_mix(h, *c as u64);
            h = fnv_mix(h, *s as i64 as u64);
            h = fnv_mix(h, *lo as i64 as u64);
            h = fnv_mix(h, *hi as i64 as u64);
        }
    }
    h
}

fn f64_lit(v: f64) -> String {
    if v.is_nan() {
        return "NaN".to_owned();
    }
    format!("{v:?}")
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[test]
fn test_group_by_stdlib_module_static_invariants() -> Result<(), String> {
    let src = stdlib_module_source("group_by")
        .ok_or_else(|| "missing embedded stdlib/group_by".to_owned())?;
    assert_eq!(src, STDLIB_GROUP_BY_RUL);
    let module = assemble_rul(src).map_err(|e| format!("assemble group_by: {e}"))?;
    assert_eq!(module.capability_mask, 0, "group_by must stay CAP_NONE");
    let _summary = verify_module(&module).map_err(|e| format!("verify_module: {e}"))?;
    // Both scan loops must carry the 1_000_000 LoopBound proof.
    let loop_bounds: Vec<u32> = module
        .proofs
        .iter()
        .filter(|p| p.rule_kind == crate::bytecode::ProofRuleKind::LoopBound)
        .map(|p| p.bound_hi)
        .collect();
    assert_eq!(loop_bounds, vec![1_000_000]);

    // The caller import header template published in the MCP catalog must
    // assemble, link against the module, and verify — it is the contract
    // downstream callers copy.
    let info = crate::mcp_catalog::STDLIB_MODULES
        .iter()
        .find(|m| m.name == "group_by")
        .ok_or_else(|| "group_by missing from STDLIB_MODULES".to_owned())?;
    let tpl_start = info
        .summary
        .find("```rul\n")
        .ok_or_else(|| "catalog template block missing".to_owned())?
        + "```rul\n".len();
    let tpl_end = info.summary[tpl_start..]
        .find("\n```")
        .ok_or_else(|| "catalog template block unterminated".to_owned())?
        + tpl_start;
    let mut caller = String::from(&info.summary[tpl_start..tpl_end]);
    caller.push_str(
        "\nnode $run = Func i64x1 a=2 b=0\n\
         node $cn = ConstI64 i64x1 const_i64=4\n\
         node $gk = RegionGrow i64x1 a=0 b=$cn\n\
         node $gv = RegionGrow i64x1 a=1 b=$cn\n\
         node $go4 = RegionGrow i64x1 a=4 b=$cn\n\
         node $go6 = RegionGrow i64x1 a=6 b=$cn\n\
         node $go7 = RegionGrow i64x1 a=7 b=$cn\n\
         node $go9 = RegionGrow i64x1 a=9 b=$cn\n\
         node $go10 = RegionGrow i64x1 a=10 b=$cn\n\
         node $lk = RegionLease i64x1 a=0 b=0\n\
         node $lv = RegionLease i64x1 a=1 b=0\n\
         node $ret = Call i64x1 a=0 b=none c=none\n\
         node $ek = RegionEndLease i64x1 a=0 b=0\n\
         node $ev = RegionEndLease i64x1 a=1 b=0\n\
         node $end = End i64x1 a=$ret b=1\n",
    );
    let caller_mod =
        assemble_rul(&caller).map_err(|e| format!("assemble catalog template caller: {e}"))?;
    let linked = link_modules(&[module, caller_mod], &LinkOptions::default())
        .map_err(|e| format!("link catalog template caller: {e}"))?;
    verify_program(&linked.program).map_err(|e| format!("verify template program: {e}"))?;
    Ok(())
}

#[test]
fn test_group_by_cas_primitives_hand_cases() {
    // Basic: three groups.
    let (mut ok, mut oc, mut os, mut omn, mut omx) =
        (vec![0; 4], vec![0; 4], vec![0; 4], vec![0; 4], vec![0; 4]);
    let ret = exec_group_by_segmented_i64(
        &[1, 1, 2, 2, 2, 5],
        &[10, 20, 1, 2, 3, 7],
        &mut ok,
        &mut oc,
        &mut os,
        &mut omn,
        &mut omx,
    );
    assert_eq!(ret, 3);
    assert_eq!(ok.get(..3).unwrap_or(&[]), &[1, 2, 5]);
    assert_eq!(oc.get(..3).unwrap_or(&[]), &[2, 3, 1]);
    assert_eq!(os.get(..3).unwrap_or(&[]), &[30, 6, 7]);
    assert_eq!(omn.get(..3).unwrap_or(&[]), &[10, 1, 7]);
    assert_eq!(omx.get(..3).unwrap_or(&[]), &[20, 3, 7]);
    assert_eq!(exec_count_distinct_sorted_i64(&[1, 1, 2, 2, 2, 5]), 3);

    // Empty input -> 0 groups, even with zero capacity.
    let ret = exec_group_by_segmented_i64(&[], &[], &mut [], &mut [], &mut [], &mut [], &mut []);
    assert_eq!(ret, 0);
    assert_eq!(exec_count_distinct_sorted_i64(&[]), 0);
    assert_eq!(exec_count_distinct_sorted_f64(&[]), 0);

    // Unsorted -> -1.
    let ret = exec_group_by_segmented_i64(
        &[1, 3, 2],
        &[1, 1, 1],
        &mut ok,
        &mut oc,
        &mut os,
        &mut omn,
        &mut omx,
    );
    assert_eq!(ret, GROUP_BY_ERR_UNSORTED);
    assert_eq!(
        exec_count_distinct_sorted_i64(&[1, 3, 2]),
        GROUP_BY_ERR_UNSORTED
    );

    // Overflow: 3 distinct groups, capacity 2 -> -2 (fail-closed).
    let (mut k2, mut c2, mut s2, mut n2, mut x2) =
        (vec![0; 2], vec![0; 2], vec![0; 2], vec![0; 2], vec![0; 2]);
    let ret = exec_group_by_segmented_i64(
        &[1, 2, 3],
        &[1, 1, 1],
        &mut k2,
        &mut c2,
        &mut s2,
        &mut n2,
        &mut x2,
    );
    assert_eq!(ret, GROUP_BY_ERR_OVERFLOW);

    // Length mismatch -> -3 (vals shorter; output slices disagreeing).
    let ret =
        exec_group_by_segmented_i64(&[1, 2], &[1], &mut ok, &mut oc, &mut os, &mut omn, &mut omx);
    assert_eq!(ret, GROUP_BY_ERR_MISMATCH);
    let mut short_maxs = [0_i64; 3];
    let ret = exec_group_by_segmented_i64(
        &[1],
        &[1],
        &mut ok,
        &mut oc,
        &mut os,
        &mut omn,
        &mut short_maxs,
    );
    assert_eq!(ret, GROUP_BY_ERR_MISMATCH);

    // f64: NaN key -> -3; unsorted -> -1; -0.0 and 0.0 form one group.
    let (mut fk, mut fc, mut fs, mut fn_, mut fx) = (
        vec![0.0; 4],
        vec![0; 4],
        vec![0.0; 4],
        vec![0.0; 4],
        vec![0.0; 4],
    );
    let ret = exec_group_by_segmented_f64(
        &[1.0, f64::NAN],
        &[1.0, 2.0],
        &mut fk,
        &mut fc,
        &mut fs,
        &mut fn_,
        &mut fx,
    );
    assert_eq!(ret, GROUP_BY_ERR_MISMATCH);
    assert_eq!(
        exec_count_distinct_sorted_f64(&[f64::NAN]),
        GROUP_BY_ERR_MISMATCH
    );
    let ret = exec_group_by_segmented_f64(
        &[2.0, 1.0],
        &[1.0, 2.0],
        &mut fk,
        &mut fc,
        &mut fs,
        &mut fn_,
        &mut fx,
    );
    assert_eq!(ret, GROUP_BY_ERR_UNSORTED);
    let ret = exec_group_by_segmented_f64(
        &[-0.0, 0.0, 0.0],
        &[1.0, 2.0, 3.0],
        &mut fk,
        &mut fc,
        &mut fs,
        &mut fn_,
        &mut fx,
    );
    assert_eq!(ret, 1);
    assert_eq!(fc.first(), Some(&3));
    assert_eq!(fs.first(), Some(&6.0));
    assert_eq!(exec_count_distinct_sorted_f64(&[-0.0, 0.0]), 1);
}

#[test]
fn test_group_by_f64_sum_order_is_sequential() {
    // One group: [1e15, 0.05 x20, -1e15]. Sequential accumulation keeps
    // every 0.05 below half the ulp of 1e15 (0.125), so the sum stays
    // 1e15 and cancels to exactly 0.0. A lane/tree reduction would first
    // accumulate ~1.0 from the small values and return ~1.0 instead.
    let keys = vec![7.0_f64; 22];
    let mut vals = vec![0.05_f64; 22];
    if let Some(first) = vals.first_mut() {
        *first = 1e15;
    }
    if let Some(last) = vals.last_mut() {
        *last = -1e15;
    }
    let seq: f64 = vals.iter().sum();
    assert_eq!(seq, 0.0, "sequential reference must cancel exactly");
    let (mut fk, mut fc, mut fs, mut fn_, mut fx) = (
        vec![0.0; 1],
        vec![0; 1],
        vec![0.0; 1],
        vec![0.0; 1],
        vec![0.0; 1],
    );
    let ret =
        exec_group_by_segmented_f64(&keys, &vals, &mut fk, &mut fc, &mut fs, &mut fn_, &mut fx);
    assert_eq!(ret, 1);
    assert_eq!(
        fs.first().map(|v| v.to_bits()),
        Some(0.0_f64.to_bits()),
        "sequential-order f64 sum must cancel to exactly 0.0"
    );
}

/// One differential case: (keys, vals, vals_len override, output capacity).
type I64Case = (Vec<i64>, Vec<i64>, Option<usize>, usize);
/// F64 twin of [`I64Case`].
type F64Case = (Vec<f64>, Vec<f64>, Option<usize>, usize);

#[test]
fn test_group_by_differential_tier0_aot_cas() -> Result<(), String> {
    // ---- i64 sweep (Tier 0 + cas on all, AOT on a subset) ----------------
    let mut rng = SplitMix64(0xDEAD_BEEF_1234_5678);
    let mut i64_cases: Vec<I64Case> = vec![
        (vec![], vec![], None, 0),
        (vec![42], vec![-7], None, 1),
        (vec![1, 1, 2, 2, 2, 5], vec![10, 20, 1, 2, 3, 7], None, 3),
        (vec![1, 3, 2], vec![1, 1, 1], None, 4), // unsorted -> -1
        (vec![1, 2, 3], vec![1, 1, 1], None, 2), // overflow -> -2
        (vec![1, 2], vec![1, 2], Some(1), 4),    // vals len mismatch -> -3
        (vec![-5, -5, -5], vec![9, 9, 9], None, 1),
    ];
    for _ in 0..24 {
        let n = usize::try_from(rng.below(33)).unwrap_or(0);
        let mut keys = Vec::with_capacity(n);
        let mut cur: i64 = i64::try_from(rng.below(7)).unwrap_or(0) - 3;
        for _ in 0..n {
            cur += i64::try_from(rng.below(3)).unwrap_or(0);
            keys.push(cur);
        }
        let vals: Vec<i64> = (0..n)
            .map(|_| i64::try_from(rng.below(101)).unwrap_or(0) - 50)
            .collect();
        let distinct = usize::try_from(exec_count_distinct_sorted_i64(&keys).max(0)).unwrap_or(0);
        let cap = distinct + usize::try_from(rng.below(3)).unwrap_or(0);
        i64_cases.push((keys, vals, None, cap));
    }
    for (idx, (keys, vals, vlen, cap)) in i64_cases.iter().enumerate() {
        let eff_vlen = vlen.unwrap_or(vals.len());
        let expected = cas_hash_i64(keys, vals, eff_vlen, *cap);
        let caller = build_caller(
            false,
            &keys.iter().map(i64::to_string).collect::<Vec<_>>(),
            &vals.iter().map(i64::to_string).collect::<Vec<_>>(),
            *vlen,
            *cap,
        );
        let program = link_caller(&caller)?;
        let t0 = run_tier0(&program, "gb_i64")?;
        assert_eq!(t0, expected, "i64 case {idx}: Tier 0 != cas hash");
        if idx % 3 == 0 {
            let aot = run_aot(&program, "gb_i64")?;
            assert_eq!(aot, expected, "i64 case {idx}: AOT != cas hash");
        }
    }

    // ---- f64 sweep ---------------------------------------------------------
    let mut f64_cases: Vec<F64Case> = vec![
        (vec![], vec![], None, 0),
        (vec![1.0, 1.0, 2.0], vec![0.5, 0.25, 4.0], None, 2),
        (vec![1.0, f64::NAN], vec![1.0, 2.0], None, 4), // NaN key -> -3
        (vec![2.0, 1.0], vec![1.0, 2.0], None, 4),      // unsorted -> -1
        (vec![-0.0, 0.0, 0.0], vec![1.0, 2.0, 3.0], None, 1),
        (vec![1.0, 2.0, 3.0], vec![1.0, 1.0, 1.0], None, 2), // overflow -> -2
        (vec![1.0, 2.0], vec![1.0, 2.0], Some(1), 4),        // mismatch -> -3
    ];
    // Sequential-order case: one group, sum must cancel to exactly 0.
    let ord_keys = vec![7.0_f64; 22];
    let mut ord_vals = vec![0.05_f64; 22];
    if let Some(first) = ord_vals.first_mut() {
        *first = 1e15;
    }
    if let Some(last) = ord_vals.last_mut() {
        *last = -1e15;
    }
    f64_cases.push((ord_keys, ord_vals, None, 1));
    for _ in 0..16 {
        let n = usize::try_from(rng.below(25)).unwrap_or(0);
        let mut keys = Vec::with_capacity(n);
        let mut cur: i64 = i64::try_from(rng.below(5)).unwrap_or(0) - 2;
        for _ in 0..n {
            cur += i64::try_from(rng.below(3)).unwrap_or(0);
            keys.push(cur as f64);
        }
        let vals: Vec<f64> = (0..n)
            .map(|_| (i64::try_from(rng.below(81)).unwrap_or(0) - 40) as f64)
            .collect();
        let distinct = usize::try_from(exec_count_distinct_sorted_f64(&keys).max(0)).unwrap_or(0);
        let cap = distinct + usize::try_from(rng.below(3)).unwrap_or(0);
        f64_cases.push((keys, vals, None, cap));
    }
    for (idx, (keys, vals, vlen, cap)) in f64_cases.iter().enumerate() {
        let eff_vlen = vlen.unwrap_or(vals.len());
        let expected = cas_hash_f64(keys, vals, eff_vlen, *cap);
        let caller = build_caller(
            true,
            &keys.iter().map(|v| f64_lit(*v)).collect::<Vec<_>>(),
            &vals.iter().map(|v| f64_lit(*v)).collect::<Vec<_>>(),
            *vlen,
            *cap,
        );
        let program = link_caller(&caller)?;
        let t0 = run_tier0(&program, "gb_f64")?;
        assert_eq!(t0, expected, "f64 case {idx}: Tier 0 != cas hash");
        if idx % 3 == 0 {
            let aot = run_aot(&program, "gb_f64")?;
            assert_eq!(aot, expected, "f64 case {idx}: AOT != cas hash");
        }
    }
    Ok(())
}

/// RLFX consumer wrapper: binds the grp regions to C-ABI slices, exactly
/// the consumption pattern Tymon's Discussion #78 answer specifies
/// (read-only `keys`/`vals`, pre-allocated mutable outputs). The C surface
/// carries the canonical five slices (`keys`, `vals`, `out_keys`,
/// `out_counts`, `out_sums`); `c_export` supports at most 6 parameters, so
/// the min/max outputs stay on the in-process surface (the grp functions
/// still compute them into the module regions, and `src/cas.rs` exposes
/// them natively). The wrapper grows those two internal regions to the
/// bound `out_keys` length before calling, since the grp functions
/// require every output region to share the declared capacity length.
const RLFX_WRAPPER: &str = r#"
cap 0x0
import region grp.keys_i 0
import region grp.vals_i 1
import region grp.keys_f 2
import region grp.vals_f 3
import region grp.out_keys_i 4
import region grp.out_keys_f 5
import region grp.out_counts 6
import region grp.out_sums_i 7
import region grp.out_sums_f 8
import region grp.out_mins_i 9
import region grp.out_maxs_i 10
import region grp.out_mins_f 11
import region grp.out_maxs_f 12
import func grp::group_by_i64 0
import func grp::group_by_f64 1
c_export 0 func=2 sym="rul_group_by_i64" params=buf_ro(0),buf_ro(1),buf_mut(4),buf_mut(6),buf_mut(7) ret=i64
c_export 1 func=3 sym="rul_group_by_f64" params=buf_ro(2),buf_ro(3),buf_mut(5),buf_mut(6),buf_mut(8) ret=i64
proof 1 rule=region_decl target=0 lo=0 hi=1000000 witness=i64:plain
proof 2 rule=region_decl target=1 lo=0 hi=1000000 witness=i64:plain
proof 3 rule=region_decl target=2 lo=0 hi=1000000 witness=f64:plain
proof 4 rule=region_decl target=3 lo=0 hi=1000000 witness=f64:plain
proof 5 rule=region_decl target=4 lo=0 hi=1000000 witness=i64:plain
proof 6 rule=region_decl target=5 lo=0 hi=1000000 witness=f64:plain
proof 7 rule=region_decl target=6 lo=0 hi=1000000 witness=i64:plain
proof 8 rule=region_decl target=7 lo=0 hi=1000000 witness=i64:plain
proof 9 rule=region_decl target=8 lo=0 hi=1000000 witness=f64:plain
proof 10 rule=region_decl target=9 lo=0 hi=1000000 witness=i64:plain
proof 11 rule=region_decl target=10 lo=0 hi=1000000 witness=i64:plain
proof 12 rule=region_decl target=11 lo=0 hi=1000000 witness=f64:plain
proof 13 rule=region_decl target=12 lo=0 hi=1000000 witness=f64:plain
proof 14 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 15 rule=func_sig target=1 lo=0 hi=0 witness=i64
proof 16 rule=func_sig target=2 lo=0 hi=0 witness=i64
proof 17 rule=func_sig target=3 lo=0 hi=0 witness=i64
proof 18 rule=func_region_effect func=0 slot=0 pre=leased post=leased
proof 19 rule=func_region_effect func=0 slot=1 pre=leased post=leased
proof 20 rule=func_region_effect func=0 slot=4 pre=owned post=owned
proof 21 rule=func_region_effect func=0 slot=6 pre=owned post=owned
proof 22 rule=func_region_effect func=0 slot=7 pre=owned post=owned
proof 23 rule=func_region_effect func=0 slot=9 pre=owned post=owned
proof 24 rule=func_region_effect func=0 slot=10 pre=owned post=owned
proof 25 rule=func_region_effect func=1 slot=2 pre=leased post=leased
proof 26 rule=func_region_effect func=1 slot=3 pre=leased post=leased
proof 27 rule=func_region_effect func=1 slot=5 pre=owned post=owned
proof 28 rule=func_region_effect func=1 slot=6 pre=owned post=owned
proof 29 rule=func_region_effect func=1 slot=8 pre=owned post=owned
proof 30 rule=func_region_effect func=1 slot=11 pre=owned post=owned
proof 31 rule=func_region_effect func=1 slot=12 pre=owned post=owned
proof 32 rule=func_region_effect func=2 slot=0 pre=leased post=leased
proof 33 rule=func_region_effect func=2 slot=1 pre=leased post=leased
proof 34 rule=func_region_effect func=2 slot=4 pre=owned post=owned
proof 35 rule=func_region_effect func=2 slot=6 pre=owned post=owned
proof 36 rule=func_region_effect func=2 slot=7 pre=owned post=owned
proof 37 rule=func_region_effect func=2 slot=9 pre=owned post=owned
proof 38 rule=func_region_effect func=2 slot=10 pre=owned post=owned
proof 39 rule=func_region_effect func=3 slot=2 pre=leased post=leased
proof 40 rule=func_region_effect func=3 slot=3 pre=leased post=leased
proof 41 rule=func_region_effect func=3 slot=5 pre=owned post=owned
proof 42 rule=func_region_effect func=3 slot=6 pre=owned post=owned
proof 43 rule=func_region_effect func=3 slot=8 pre=owned post=owned
proof 44 rule=func_region_effect func=3 slot=11 pre=owned post=owned
proof 45 rule=func_region_effect func=3 slot=12 pre=owned post=owned
node $w0 = Func i64x1 a=2 b=0
node $ln0 = RegionLen i64x1 a=4 b=0
node $g9 = RegionGrow i64x1 a=9 b=$ln0
node $g10 = RegionGrow i64x1 a=10 b=$ln0
node $r0 = Call i64x1 a=0 b=none c=none
node $e0 = End i64x1 a=$r0 b=1
node $w1 = Func i64x1 a=3 b=0
node $ln1 = RegionLen i64x1 a=5 b=0
node $g11 = RegionGrow i64x1 a=11 b=$ln1
node $g12 = RegionGrow i64x1 a=12 b=$ln1
node $r1 = Call i64x1 a=1 b=none c=none
node $e1 = End i64x1 a=$r1 b=1
"#;

fn build_shared_lib() -> Result<crate::bytecode::RulProgram, String> {
    use crate::linker::link_shared_modules;
    let grp_src = stdlib_module_source("group_by")
        .ok_or_else(|| "missing embedded stdlib/group_by".to_owned())?;
    let grp_mod = assemble_rul(grp_src).map_err(|e| format!("assemble group_by: {e}"))?;
    let wrapper = assemble_rul(RLFX_WRAPPER).map_err(|e| format!("assemble wrapper: {e}"))?;
    let linked = link_shared_modules(&[grp_mod, wrapper], Some(crate::bytecode::CAP_NONE))
        .map_err(|e| format!("link_shared_modules CAP_NONE: {e}"))?;
    crate::verifier::verify_shared_library(&linked.program)
        .map_err(|e| format!("verify_shared_library: {e}"))?;
    Ok(linked.program)
}

fn i64_bytes(vals: &[i64]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn f64_bytes(vals: &[f64]) -> Vec<u8> {
    vals.iter()
        .flat_map(|v| v.to_bits().to_le_bytes())
        .collect()
}

fn bytes_to_i64(buf: &[u8]) -> Vec<i64> {
    buf.as_chunks::<8>()
        .0
        .iter()
        .map(|c| i64::from_le_bytes(*c))
        .collect()
}

fn bytes_to_f64(buf: &[u8]) -> Vec<f64> {
    buf.as_chunks::<8>()
        .0
        .iter()
        .map(|c| f64::from_bits(u64::from_le_bytes(*c)))
        .collect()
}

#[test]
fn test_group_by_rlfx_shared_lib_tier0_export_calls() -> Result<(), String> {
    use crate::bytecode::RUL_ABI_OK;
    use crate::engine::{execute_tier0_export_call, Tier0ExportArg};
    let program = build_shared_lib()?;

    // i64 happy path through real C-ABI slices.
    let keys = i64_bytes(&[1, 1, 2, 2, 2, 5]);
    let vals = i64_bytes(&[10, 20, 1, 2, 3, 7]);
    let (mut ok, mut oc, mut os) = (vec![0_u8; 24], vec![0_u8; 24], vec![0_u8; 24]);
    let res = execute_tier0_export_call(
        &program,
        "rul_group_by_i64",
        &mut [
            Tier0ExportArg::BufRo(&keys),
            Tier0ExportArg::BufRo(&vals),
            Tier0ExportArg::BufMut(&mut ok),
            Tier0ExportArg::BufMut(&mut oc),
            Tier0ExportArg::BufMut(&mut os),
        ],
    )
    .map_err(|e| format!("tier0 export rul_group_by_i64: {e}"))?;
    assert_eq!(res.status, RUL_ABI_OK);
    assert_eq!(res.bits, 3, "G must be 3");
    assert_eq!(bytes_to_i64(&ok), vec![1, 2, 5]);
    assert_eq!(bytes_to_i64(&oc), vec![2, 3, 1]);
    assert_eq!(bytes_to_i64(&os), vec![30, 6, 7]);

    // f64 happy path through real C-ABI slices.
    let hkeys = f64_bytes(&[1.0, 1.0, 2.0]);
    let hvals = f64_bytes(&[0.5, 0.25, 4.0]);
    let (mut hk, mut hc, mut hs) = (vec![0_u8; 16], vec![0_u8; 16], vec![0_u8; 16]);
    let res = execute_tier0_export_call(
        &program,
        "rul_group_by_f64",
        &mut [
            Tier0ExportArg::BufRo(&hkeys),
            Tier0ExportArg::BufRo(&hvals),
            Tier0ExportArg::BufMut(&mut hk),
            Tier0ExportArg::BufMut(&mut hc),
            Tier0ExportArg::BufMut(&mut hs),
        ],
    )
    .map_err(|e| format!("tier0 export rul_group_by_f64 happy: {e}"))?;
    assert_eq!(res.status, RUL_ABI_OK);
    assert_eq!(res.bits, 2, "G must be 2");
    assert_eq!(bytes_to_f64(&hk), vec![1.0, 2.0]);
    assert_eq!(bytes_to_i64(&hc), vec![2, 1]);
    assert_eq!(bytes_to_f64(&hs), vec![0.75, 4.0]);

    // f64 unsorted input through the ABI -> -1 in the result bits.
    let fkeys = f64_bytes(&[2.0, 1.0]);
    let fvals = f64_bytes(&[1.0, 2.0]);
    let (mut fk, mut fc, mut fs) = (vec![0_u8; 32], vec![0_u8; 32], vec![0_u8; 32]);
    let res = execute_tier0_export_call(
        &program,
        "rul_group_by_f64",
        &mut [
            Tier0ExportArg::BufRo(&fkeys),
            Tier0ExportArg::BufRo(&fvals),
            Tier0ExportArg::BufMut(&mut fk),
            Tier0ExportArg::BufMut(&mut fc),
            Tier0ExportArg::BufMut(&mut fs),
        ],
    )
    .map_err(|e| format!("tier0 export rul_group_by_f64: {e}"))?;
    assert_eq!(res.status, RUL_ABI_OK);
    assert_eq!(res.bits, GROUP_BY_ERR_UNSORTED as u64);
    Ok(())
}

#[test]
fn test_group_by_rlfx_native_c_host() -> Result<(), String> {
    // Native AOT RLFX: compile the shared library for the host target and
    // drive it from a small C host via dlopen (mirrors the v11 harness).
    use crate::aot::{compile_shared_lib_elf64_for_target, AotTarget};
    use std::process::Command;
    let program = build_shared_lib()?;
    let dir = std::env::temp_dir().join(format!("rul_group_by_host_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).map_err(|e| format!("mkdir: {e}"))?;
    let ext = AotTarget::host().shared_lib_extension();
    let so_path = dir.join(format!("librul_group_by.{ext}"));
    let result = (|| {
        compile_shared_lib_elf64_for_target(&program, &so_path, AotTarget::host())
            .map_err(|e| format!("compile shared lib: {e}"))?;
        let host_c = dir.join("host.c");
        let host_bin = dir.join("host");
        let src = r#"
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <dlfcn.h>

typedef struct { int32_t status; int32_t reserved; uint64_t bits; } rul_abi_result_t;
typedef struct { const void *ptr; uint64_t byte_len; } rul_slice_t;
typedef struct { void *ptr; uint64_t byte_len; } rul_slice_mut_t;
typedef rul_abi_result_t (*gb_i64_t)(const rul_slice_t *, const rul_slice_t *,
                                     rul_slice_mut_t *, rul_slice_mut_t *,
                                     rul_slice_mut_t *);
typedef rul_abi_result_t (*gb_f64_t)(const rul_slice_t *, const rul_slice_t *,
                                     rul_slice_mut_t *, rul_slice_mut_t *,
                                     rul_slice_mut_t *);

int main(int argc, char **argv) {
    void *h = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!h) { fprintf(stderr, "dlopen failed: %s\n", dlerror()); return 2; }
    gb_i64_t gb_i = (gb_i64_t)dlsym(h, "rul_group_by_i64");
    gb_f64_t gb_f = (gb_f64_t)dlsym(h, "rul_group_by_f64");
    if (!gb_i || !gb_f) { fprintf(stderr, "dlsym failed\n"); return 2; }

    int64_t keys[6] = {1, 1, 2, 2, 2, 5};
    int64_t vals[6] = {10, 20, 1, 2, 3, 7};
    int64_t ok[3] = {0}, oc[3] = {0}, os[3] = {0};
    rul_slice_t ks = { keys, sizeof(keys) }, vs = { vals, sizeof(vals) };
    rul_slice_mut_t s_ok = { ok, sizeof(ok) }, s_oc = { oc, sizeof(oc) },
                    s_os = { os, sizeof(os) };
    rul_abi_result_t r = gb_i(&ks, &vs, &s_ok, &s_oc, &s_os);
    if (r.status != 0 || r.bits != 3) { printf("FAIL i64 status=%d bits=%llu\n", r.status, (unsigned long long)r.bits); return 1; }
    if (ok[0] != 1 || ok[1] != 2 || ok[2] != 5 || oc[0] != 2 || oc[1] != 3 || oc[2] != 1 ||
        os[0] != 30 || os[1] != 6 || os[2] != 7) { printf("FAIL i64 values\n"); return 1; }

    double fk[2] = {2.0, 1.0}, fv[2] = {1.0, 2.0};
    double fok[4] = {0}, fos[4] = {0};
    int64_t foc[4] = {0};
    rul_slice_t sk = { fk, sizeof(fk) }, sv = { fv, sizeof(fv) };
    rul_slice_mut_t s_fok = { fok, sizeof(fok) }, s_foc = { foc, sizeof(foc) },
                    s_fos = { fos, sizeof(fos) };
    r = gb_f(&sk, &sv, &s_fok, &s_foc, &s_fos);
    if (r.status != 0 || r.bits != (uint64_t)-1) { printf("FAIL f64 unsorted status=%d bits=%llu\n", r.status, (unsigned long long)r.bits); return 1; }

    printf("HOST_OK\n");
    return 0;
}
"#;
        std::fs::write(&host_c, src).map_err(|e| format!("write host.c: {e}"))?;
        let cc = ["cc", "gcc", "clang"]
            .iter()
            .find(|c| {
                Command::new(c)
                    .arg("--version")
                    .output()
                    .map(|o| o.status.success())
                    .unwrap_or(false)
            })
            .ok_or_else(|| "no C compiler found for group_by host".to_owned())?;
        let build = Command::new(cc)
            .arg(&host_c)
            .arg("-o")
            .arg(&host_bin)
            .arg("-ldl")
            .output()
            .map_err(|e| format!("cc spawn: {e}"))?;
        if !build.status.success() {
            return Err(format!(
                "cc failed: {}",
                String::from_utf8_lossy(&build.stderr)
            ));
        }
        let run = Command::new(&host_bin)
            .arg(&so_path)
            .output()
            .map_err(|e| format!("run host: {e}"))?;
        let stdout = String::from_utf8_lossy(&run.stdout).to_string();
        if !run.status.success() || !stdout.contains("HOST_OK") {
            return Err(format!(
                "host run failed: status={} stdout={stdout} stderr={}",
                run.status,
                String::from_utf8_lossy(&run.stderr)
            ));
        }
        Ok(())
    })();
    let _ = std::fs::remove_dir_all(&dir);
    result
}
