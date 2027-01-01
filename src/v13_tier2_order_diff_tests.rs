//! Differential check in Tier 2's addition order (#134).
//!
//! Tier 2 adds tile by tile, so on a balanced ledger (true sum zero) it differs from the
//! whole-column Tier 0 sum by more than the `1e-9` tolerance without being wrong.

use crate::engine::{
    autotune_schedule, execute_tier0_interpreter, execute_tier2_fused, scalars_equivalent_f64,
    tier0_in_tier2_order, tier2_scalar_matches_tier0, RuntimeValue,
};
use crate::transpiler::assemble_rul;

/// Vouchers of one debit (net + 10% VAT) and two credits, as `(amounts, days)`.
fn ledger(vouchers: usize, seed: u64) -> (Vec<f64>, Vec<f64>) {
    let mut state = seed;
    let mut next = move |bound: u64| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state % bound
    };
    let (mut amounts, mut days) = (Vec::new(), Vec::new());
    for _ in 0..vouchers {
        let net = 100 + next(4_999_901) as i64;
        let vat = (net + 5) / 10;
        let day = (1 + next(365)) as f64;
        for cents in [net + vat, -net, -vat] {
            amounts.push(cents as f64 / 100.0);
            days.push(day);
        }
    }
    (amounts, days)
}

const CASES: [&str; 6] = ["one", "two", "deb", "net", "sli", "fil"];

fn program(case: &str, len: usize, policy: &str) -> String {
    let node = |name: &str, op: &str, lane: &str, args: &str| {
        format!("node ${name} = {op} {lane} fg=1 pol={policy} {args}\n")
    };
    let x = node("x", "ArenaInput", "f64x8", "tok=read(0,1) a=0 b=0");
    let select = |src: &str, limit: f64| {
        node("t", "ConstF64", "f64x1", &format!("const={limit}"))
            + &node("m", "CmpGt", "maskx8", &format!("a=${src} b=$t"))
            + &node("z", "SelectZero", "f64x8", "a=$m b=$x")
    };
    let end = node("s", "ReduceSum", "f64x1", "a=$z b=0") + "output $s\n";
    let head = format!("cap 0x0\narena 0 len={len} lane=f64x8\n");
    let body = match case {
        "one" => x + &select("x", -1e9) + &end,
        "two" => {
            format!("arena 1 len={len} lane=f64x8\n")
                + &x
                + &node("d", "ArenaInput", "f64x8", "tok=read(1,1) a=1 b=0")
                + &select("d", 100.5)
                + &end
        }
        "deb" => x + &select("x", 0.0) + &end,
        "net" => {
            x + &node("c", "ConstF64", "f64x1", "const=0.0")
                + &node("mp", "CmpGt", "maskx8", "a=$x b=$c")
                + &node("p", "SelectZero", "f64x8", "a=$mp b=$x")
                + &node("sp", "ReduceSum", "f64x1", "a=$p b=0")
                + &node("mn", "CmpLt", "maskx8", "a=$x b=$c")
                + &node("q", "SelectZero", "f64x8", "a=$mn b=$x")
                + &node("sn", "ReduceSum", "f64x1", "a=$q b=0")
                + &node("o", "Add", "f64x1", "a=$sp b=$sn")
                + "output $o\n"
        }
        "sli" => {
            format!("proof 1 rule=slice_bounds target=0 lo=3 hi={len} witness=0\n")
                + &node("a", "ArenaInput", "f64x8", "tok=read(0,1) a=0 b=0")
                + &node("x", "ArenaSlice", "f64x8", "proof=1 a=$a b=0")
                + &select("x", -1e9)
                + &end
        }
        _ => {
            x + &node("t", "ConstF64", "f64x1", "const=-1000000000.0")
                + &node("m", "CmpGt", "maskx8", "a=$x b=$t")
                + &node("z", "FilterCompact", "f64x8", "a=$m b=$x")
                + &end
        }
    };
    head + &body
}

fn scalar(value: &RuntimeValue) -> Result<f64, String> {
    match value {
        RuntimeValue::Scalar(v) => Ok(*v),
        other => Err(format!("expected a scalar, got {other:?}")),
    }
}

#[test]
fn balanced_ledger_passes_the_check_and_wrong_sums_do_not() -> Result<(), String> {
    let mut reordered_cases = 0usize;
    for vouchers in [1_000, 10_000] {
        for seed in 7..10u64 {
            let (amounts, days) = ledger(vouchers, seed);
            for case in CASES {
                for policy in ["simd", "multicore"] {
                    let ctx = format!("{case} {policy} vouchers={vouchers} seed={seed}");
                    let text = program(case, amounts.len(), policy);
                    let prog = assemble_rul(&text).map_err(|e| format!("{ctx}: {e}"))?;
                    let inputs: Vec<&[f64]> = if case == "two" {
                        vec![&amounts, &days]
                    } else {
                        vec![&amounts]
                    };
                    let tier0 = scalar(
                        &execute_tier0_interpreter(&prog, &inputs)
                            .map_err(|e| format!("{ctx}: {e}"))?
                            .output,
                    )?;
                    let tier2 = scalar(
                        &execute_tier2_fused(&prog, &inputs)
                            .map_err(|e| format!("{ctx}: {e}"))?
                            .output,
                    )?;
                    assert!(
                        tier2_scalar_matches_tier0(&prog, &inputs, tier0, tier2),
                        "{ctx}: tier0={tier0:e} tier2={tier2:e}"
                    );
                    match tier0_in_tier2_order(&prog, &inputs) {
                        Some(reference) => assert_eq!(
                            scalar(&reference)?.to_bits(),
                            tier2.to_bits(),
                            "{ctx}: reference order differs from Tier 2"
                        ),
                        None => assert_eq!(case, "fil", "{ctx}: only `fil` has no tile plan"),
                    }
                    if !scalars_equivalent_f64(tier0, tier2) {
                        reordered_cases += 1;
                    }
                    // Offsets outside the 1e-9 tolerance must still fail, both near zero
                    // and on large positive sums (`deb`).
                    let scale = tier2.abs().max(1.0);
                    for delta in [1e-8 * scale, -1e-8 * scale, 1e-5 * scale] {
                        let wrong = tier2 + delta;
                        assert!(
                            !tier2_scalar_matches_tier0(&prog, &inputs, tier0, wrong),
                            "{ctx}: accepted {wrong:e}, Tier 2 is {tier2:e}"
                        );
                    }
                }
            }
        }
    }
    assert!(reordered_cases > 0, "data never needs the reordered check");
    Ok(())
}

#[test]
fn autotune_accepts_a_balanced_ledger() -> Result<(), String> {
    let (amounts, days) = ledger(10_000, 7);
    for case in CASES {
        let mut prog = assemble_rul(&program(case, amounts.len(), "simd"))
            .map_err(|e| format!("{case}: {e}"))?;
        let inputs: Vec<&[f64]> = if case == "two" {
            vec![&amounts, &days]
        } else {
            vec![&amounts]
        };
        autotune_schedule(&mut prog, &inputs, None).map_err(|e| format!("{case}: {e}"))?;
    }
    Ok(())
}
