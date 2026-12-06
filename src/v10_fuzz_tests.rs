//! Milestone 6c (`v1.0`): Adversarial Byte/Text/Metadata Fuzzing & Multi-Tier Differential
//! Fuzzing Test Suite (`AC-1` & `AC-2`).

use crate::bytecode::{RL_FRAME_SIZE, RL_HEADER_SIZE, RL_MAGIC};
use crate::fuzz_harness::{
    diagnose_rl_bytes, diagnose_rls_source, run_adversarial_fuzz, run_differential_fuzz,
    AdversarialFuzzConfig, DifferentialFuzzConfig, DEFAULT_FUZZ_SEED,
};

#[test]
fn test_v10_adversarial_byte_and_rls_fuzzer() {
    // 1. Targeted boundary & DoS payloads must fail closed cleanly with structured JSON diagnostics.
    // (a) Header with u32::MAX section counts must reject in O(1) without allocating.
    let mut overflow_hdr = vec![0u8; RL_HEADER_SIZE];
    if let Some(m) = overflow_hdr.get_mut(0..8) {
        m.copy_from_slice(&RL_MAGIC);
    }
    for off in [24usize, 28, 32, 40, 44, 48] {
        if let Some(slot) = overflow_hdr.get_mut(off..off + 4) {
            slot.copy_from_slice(&u32::MAX.to_le_bytes());
        }
    }
    let diag_overflow = diagnose_rl_bytes(&overflow_hdr);
    assert!(diag_overflow.is_err());
    if let Err(sd) = diag_overflow {
        assert_eq!(sd.code, "RUL-E003");
        assert!(sd.to_json().contains("\"stage\":\"format\""));
    }

    // (b) Non-zero reserved bytes in header[52..64] must fail closed.
    let mut reserved_hdr = vec![0u8; RL_HEADER_SIZE];
    if let Some(m) = reserved_hdr.get_mut(0..8) {
        m.copy_from_slice(&RL_MAGIC);
    }
    if let Some(b) = reserved_hdr.get_mut(63) {
        *b = 0x80;
    }
    let diag_res = diagnose_rl_bytes(&reserved_hdr);
    assert!(diag_res.is_err());

    // (c) Deeply nested `.rls` with embedded NUL must reject cleanly without panic.
    let mut deep_rls = String::from("cap NONE\nnode $c = ConstI64 i64x1 const_i64=1\n");
    for i in 0..256usize {
        deep_rls.push_str(&format!("node $b{i} = Block i64x1 a=0 b=0\n"));
    }
    deep_rls.push_str("node $bad = ConstI64 i64x1 const_i64=1\0junk\noutput $c\n");
    let diag_deep = diagnose_rls_source(&deep_rls);
    assert!(diag_deep.is_err());
    if let Err(sd) = diag_deep {
        assert!(!sd.to_json().is_empty());
    }

    // (d) Short truncated frame slice must fail cleanly.
    let truncated = vec![0u8; RL_HEADER_SIZE + RL_FRAME_SIZE / 2];
    assert!(diagnose_rl_bytes(&truncated).is_err());

    // 2. Full 25,000-iteration adversarial mutation campaign across .rl, .rls, RLMK, and RLFF.
    let rep = run_adversarial_fuzz(AdversarialFuzzConfig {
        iterations: 25_000,
        seed: DEFAULT_FUZZ_SEED,
    });
    assert_eq!(rep.iterations, 25_000);
    assert_eq!(rep.rl_mutations, 6_250);
    assert_eq!(rep.rls_mutations, 6_250);
    assert_eq!(rep.rlmk_mutations, 6_250);
    assert_eq!(rep.rlff_mutations, 6_250);
    assert!(rep.decoded_ok > 0, "expected some mutated inputs to decode");
    assert!(
        rep.verified_ok > 0,
        "expected some mutated inputs to pass verify_program and exercise AOT"
    );
    assert!(
        rep.aot_x86_64_ok > 0 && rep.aot_aarch64_ok > 0,
        "expected cross-target x86_64 and AArch64 AOT compilation coverage"
    );
    assert!(
        rep.diagnostics_checked > 10_000,
        "expected broad structured diagnostic JSON coverage"
    );

    // 3. 100% deterministic reproducibility from seed.
    let det_a = run_adversarial_fuzz(AdversarialFuzzConfig {
        iterations: 1_000,
        seed: 0x1234_5678_9ABC_DEF0,
    });
    let det_b = run_adversarial_fuzz(AdversarialFuzzConfig {
        iterations: 1_000,
        seed: 0x1234_5678_9ABC_DEF0,
    });
    let det_c = run_adversarial_fuzz(AdversarialFuzzConfig {
        iterations: 1_000,
        seed: 0x0FED_CBA9_8765_4321,
    });
    assert_eq!(
        det_a, det_b,
        "adversarial fuzzer must be 100% deterministic from seed"
    );
    assert_ne!(
        det_a.digest, det_c.digest,
        "distinct seeds should explore distinct mutation trajectories"
    );
}

#[test]
fn test_v10_differential_structured_and_columnar_fuzzer() -> Result<(), String> {
    let rep = run_differential_fuzz(DifferentialFuzzConfig {
        columnar_cases: 250,
        structured_cases: 250,
        seed: DEFAULT_FUZZ_SEED ^ 0xA5A5_5A5A_1234_5678,
        check_aarch64_objdump: true,
    })?;

    assert_eq!(rep.columnar_passed, 250);
    assert_eq!(rep.structured_passed, 250);

    // Confirm deterministic repeatability on a small sample.
    let r1 = run_differential_fuzz(DifferentialFuzzConfig {
        columnar_cases: 12,
        structured_cases: 12,
        seed: 0xCAFE_BABE_0000_0001,
        check_aarch64_objdump: false,
    })?;
    let r2 = run_differential_fuzz(DifferentialFuzzConfig {
        columnar_cases: 12,
        structured_cases: 12,
        seed: 0xCAFE_BABE_0000_0001,
        check_aarch64_objdump: false,
    });
    assert_eq!(Ok(r1), r2);
    Ok(())
}
