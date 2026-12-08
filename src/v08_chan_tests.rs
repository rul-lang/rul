//! Milestone 4a (`v0.8`): Capability-gated (`CAP_TASK = 0x200`) bounded MPMC channels
//! (`ProofRuleKind::ChanDecl = 13`, `LinkSymbolKind::Chan = 2`, opcodes `ChanSend = 0x85`..`ChanClose = 0x8A`)
//! across `.rls` round-trip, single-pass $O(N)$ verifier, Stage 8 module linker relocation,
//! `Tier 0` shared runtime, standalone `ELF64` AOT, and `rul run --diff-ro`.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::aot::{
    compile_rl_to_executable, compile_to_elf64_bytes, run_compiled_executable_with_io, AotError,
};
use crate::bytecode::{
    chan_block_bytes, ChanKind, ElemType, LinkSymbolKind, NodeFrame, Opcode, ProofEntry,
    ProofRuleKind, RulProgram, CAP_DIVERGE, CAP_NONE, CAP_OS_IO_MASK, CAP_TASK, MAX_CHAN_CAPACITY,
    RL_FRAME_SIZE, RL_HEADER_SIZE,
};
use crate::engine::{
    execute_tier0_interpreter, execute_tier0_with_io, execute_tier1_stencil, execute_tier2_fused,
    ExecError, RuntimeValue, Tier0IoEnv,
};
use crate::linker::{link_modules, LinkError, LinkOptions};
use crate::transpiler::{assemble_rls, disassemble_rl, program_to_rls};
use crate::verifier::{verify_module, verify_program, VerifyErrorKind};

static CHAN_TEST_SEQ: AtomicU64 = AtomicU64::new(0);

fn test_exe_path(tag: &str) -> PathBuf {
    let seq = CHAN_TEST_SEQ.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "rul_v08_chan_exe_{tag}_{}_{seq}",
        std::process::id()
    ))
}

fn scalar_i64_of(rv: &RuntimeValue) -> Result<i64, String> {
    let Some(ts) = rv.as_typed_scalar() else {
        return Err(format!("expected typed scalar, got {rv:?}"));
    };
    Ok(i64::from_ne_bytes(ts.bits.to_ne_bytes()))
}

fn assert_tier0_eq_aot_scalar(prog: &RulProgram, tag: &str) -> Result<i64, String> {
    let t0 = execute_tier0_interpreter(prog, &[])
        .map_err(|e| format!("{tag}: Tier 0 interpreter failed: {e}"))?;
    let t0_val = scalar_i64_of(&t0.output)?;

    let t0_io = execute_tier0_with_io(
        prog,
        &[],
        &Tier0IoEnv {
            args: &[],
            stdin: &[],
            cwd: None,
        },
    )
    .map_err(|e| format!("{tag}: Tier 0 IO failed: {e}"))?;
    if t0_io.exit_code != 0 {
        return Err(format!(
            "{tag}: Tier 0 IO exited with non-zero code {}",
            t0_io.exit_code
        ));
    }
    let t0_io_val = t0_io
        .report
        .as_ref()
        .ok_or_else(|| format!("{tag}: Tier 0 IO missing report"))
        .and_then(|r| scalar_i64_of(&r.output))?;
    if t0_io_val != t0_val {
        return Err(format!(
            "{tag}: Tier 0 interp ({t0_val}) != Tier 0 IO ({t0_io_val})"
        ));
    }

    let exe_path = test_exe_path(tag);
    compile_rl_to_executable(prog, &exe_path)
        .map_err(|e| format!("{tag}: AOT compile failed: {e}"))?;
    let aot_res = run_compiled_executable_with_io(&exe_path, &[], &[], None);
    let _ = std::fs::remove_file(&exe_path);
    let aot = aot_res.map_err(|e| format!("{tag}: AOT exec failed: {e}"))?;
    if aot.exit_code != 0 {
        return Err(format!(
            "{tag}: AOT exited with non-zero code {}",
            aot.exit_code
        ));
    }
    let bytes: [u8; 8] = aot
        .stdout
        .as_slice()
        .try_into()
        .map_err(|_e| format!("{tag}: expected 8-byte scalar stdout, got {:?}", aot.stdout))?;
    let aot_val = i64::from_le_bytes(bytes);
    if aot_val != t0_val {
        return Err(format!("{tag}: Tier 0 ({t0_val}) != ELF64 AOT ({aot_val})"));
    }
    Ok(t0_val)
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "comprehensive AC-1 coverage of ChanDecl, capabilities, typestate, StaticCostSummary, .rls roundtrip, and linker relocation"
)]
fn test_v08_chan_verifier_linker_and_rls_roundtrip() -> Result<(), String> {
    // 1. Binary layout, capability bit, proof rule, link kind, and opcode invariants.
    assert_eq!(RL_HEADER_SIZE, 64);
    assert_eq!(RL_FRAME_SIZE, 16);
    assert_eq!(
        NodeFrame::const_i64(0, crate::bytecode::ScheduleHint::fused_simd(0))
            .to_bytes()
            .len(),
        16
    );
    assert_eq!(CAP_TASK, 0x200);
    assert_eq!(CAP_OS_IO_MASK & CAP_TASK, 0);
    assert_eq!(ProofRuleKind::ChanDecl as u16, 13);
    assert_eq!(LinkSymbolKind::Chan as u8, 2);
    assert_eq!(Opcode::ChanSend as u8, 0x85);
    assert_eq!(Opcode::ChanTrySend as u8, 0x86);
    assert_eq!(Opcode::ChanRecv as u8, 0x87);
    assert_eq!(Opcode::ChanTryRecv as u8, 0x88);
    assert_eq!(Opcode::ChanRecvVal as u8, 0x89);
    assert_eq!(Opcode::ChanClose as u8, 0x8A);
    let sample_proof = ProofEntry::chan_decl(7, 64, ChanKind::Region, ElemType::F64, 128);
    assert_eq!(sample_proof.to_bytes().len(), 16);
    assert_eq!(
        ProofEntry::from_bytes(&sample_proof.to_bytes()).map_err(|e| e.to_string())?,
        sample_proof
    );

    // 2. Lossless `.rls` <-> `.rl` round-trip covering `cap TASK|DIVERGE`, scalar & all 4 region channel kinds,
    //    `export chan` / `import chan`, and both top-level and `Func`-scoped channel opcodes.
    let roundtrip_src = r#"
cap TASK|DIVERGE
export chan work.q 0
import chan ext.r 1
chan 0 cap=16 kind=i64
chan 1 cap=1 kind=region:f64 max=32
chan 2 cap=65536 kind=region:i64 max=16
chan 3 cap=4 kind=region:mask max=64
chan 4 cap=8 kind=region:u8 max=128
proof 6 rule=region_decl target=0 lo=0 hi=16 witness=f64:plain
proof 7 rule=region_decl target=1 lo=0 hi=64 witness=f64:plain
proof 8 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 9 rule=func_region_effect func=0 slot=0 pre=owned post=moved
proof 10 rule=func_region_effect func=0 slot=1 pre=owned post=owned
node $f = Func i64x1 a=0 b=0
node $v = ConstI64 i64x1 const_i64=42
node $s0 = ChanSend i64x1 a=0 b=$v
node $s1 = ChanTrySend i64x1 a=0 b=$v
node $r0 = ChanRecv i64x1 a=0 b=0
node $rv = ChanRecvVal i64x1 a=0 b=0
node $r1 = ChanTryRecv i64x1 a=0 b=0
node $sr = ChanSend i64x1 a=1 b=0
node $dr = RegionDrop f64x1 a=1 b=0
node $rr = ChanRecv i64x1 a=1 b=1
node $cl = ChanClose i64x1 a=0 b=0
node $sum = Add i64x1 a=$rv b=$rr
node $ret = Return i64x1 a=$sum b=0
node $end = End i64x1 a=0 b=0
output $f
"#;
    let prog1 = assemble_rls(roundtrip_src).map_err(|e| format!("assemble roundtrip: {e}"))?;
    assert_eq!(prog1.capability_mask, CAP_TASK | CAP_DIVERGE);
    verify_module(&prog1).map_err(|e| format!("verify_module roundtrip: {e}"))?;

    // Must fail `verify_program` with `UnresolvedImport { kind: LinkSymbolKind::Chan, ... }`.
    let unres_err = verify_program(&prog1)
        .err()
        .ok_or_else(|| "expected UnresolvedImport for import chan".to_owned())?;
    assert_eq!(
        unres_err.kind,
        VerifyErrorKind::UnresolvedImport {
            kind: LinkSymbolKind::Chan,
            local_id: 1,
            name: "ext.r".to_owned(),
        }
    );

    let bin1 = prog1.to_rl_bytes();
    let prog_from_bin = RulProgram::from_rl_bytes(&bin1).map_err(|e| e.to_string())?;
    assert_eq!(prog1, prog_from_bin);
    let rls_out = program_to_rls(&prog_from_bin);
    assert!(rls_out.contains("chan 0 cap=16 kind=i64"), "{rls_out}");
    assert!(
        rls_out.contains("chan 1 cap=1 kind=region:f64 max=32"),
        "{rls_out}"
    );
    assert!(
        rls_out.contains("chan 3 cap=4 kind=region:mask max=64"),
        "{rls_out}"
    );
    assert!(rls_out.contains("export chan work.q 0"), "{rls_out}");
    assert!(rls_out.contains("import chan ext.r 1"), "{rls_out}");
    let prog2 = assemble_rls(&rls_out).map_err(|e| format!("re-assemble roundtrip: {e}"))?;
    assert_eq!(prog1, prog2);
    let bin2 = prog2.to_rl_bytes();
    assert_eq!(bin1, bin2);
    let dis = disassemble_rl(&prog1);
    assert!(dis.contains("ChanSend") && dis.contains("ChanRecvVal") && dis.contains("ChanClose"));

    // 3. Invalid `ChanDecl` pre-scan rejections & `UnknownChannel`.
    let invalid_decl_cases: &[(&str, &str)] = &[
        (
            "slot_oob",
            "cap TASK\nchan 64 cap=4 kind=i64\nnode $z = ConstI64 i64x1 const_i64=0\noutput $z\n",
        ),
        (
            "duplicate_slot",
            "cap TASK\nchan 0 cap=4 kind=i64\nchan 0 cap=8 kind=i64\nnode $z = ConstI64 i64x1 const_i64=0\noutput $z\n",
        ),
        (
            "cap_zero",
            "cap TASK\nchan 0 cap=0 kind=i64\nnode $z = ConstI64 i64x1 const_i64=0\noutput $z\n",
        ),
        (
            "cap_too_big",
            "cap TASK\nchan 0 cap=65537 kind=i64\nnode $z = ConstI64 i64x1 const_i64=0\noutput $z\n",
        ),
        (
            "scalar_nonzero_max",
            "cap TASK\nchan 0 cap=4 kind=i64 max=8\nnode $z = ConstI64 i64x1 const_i64=0\noutput $z\n",
        ),
        (
            "scalar_bad_elem",
            "cap TASK\nproof 1 rule=chan_decl target=0 lo=4 hi=0 witness=256\nnode $z = ConstI64 i64x1 const_i64=0\noutput $z\n",
        ),
        (
            "region_zero_max",
            "cap TASK\nchan 0 cap=4 kind=region:u8 max=0\nnode $z = ConstI64 i64x1 const_i64=0\noutput $z\n",
        ),
        (
            "region_exceeds_256mib",
            "cap TASK\nchan 0 cap=4 kind=region:f64 max=33554433\nnode $z = ConstI64 i64x1 const_i64=0\noutput $z\n",
        ),
    ];
    for &(name, src) in invalid_decl_cases {
        let p = assemble_rls(src).map_err(|e| format!("{name}: assemble: {e}"))?;
        let err = verify_program(&p)
            .err()
            .ok_or_else(|| format!("{name}: expected InvalidChanDecl"))?;
        assert!(
            matches!(err.kind, VerifyErrorKind::InvalidChanDecl { .. }),
            "{name}: expected InvalidChanDecl, got {:?}",
            err.kind
        );
    }

    let unknown_chan_prog =
        assemble_rls("cap TASK\nnode $c = ChanClose i64x1 a=5 b=0\noutput $c\n")
            .map_err(|e| e.to_string())?;
    let err = verify_program(&unknown_chan_prog)
        .err()
        .ok_or_else(|| "expected UnknownChannel".to_owned())?;
    assert_eq!(err.kind, VerifyErrorKind::UnknownChannel(5));

    // 4. Capability gating: CAP_NONE rejected for all 6; CAP_TASK suffices for non-blocking;
    //    CAP_TASK|CAP_DIVERGE required for ChanSend and ChanRecv.
    let cap_cases: &[(&str, &str, u64, u64)] = &[
        (
            "ChanTrySend_none",
            "cap NONE\nchan 0 cap=2 kind=i64\nnode $v = ConstI64 i64x1 const_i64=1\nnode $r = ChanTrySend i64x1 a=0 b=$v\noutput $r\n",
            CAP_TASK,
            CAP_NONE,
        ),
        (
            "ChanTryRecv_none",
            "cap NONE\nchan 0 cap=2 kind=i64\nnode $r = ChanTryRecv i64x1 a=0 b=0\noutput $r\n",
            CAP_TASK,
            CAP_NONE,
        ),
        (
            "ChanRecvVal_none",
            "cap NONE\nnode $r = ChanRecvVal i64x1 a=0 b=0\noutput $r\n",
            CAP_TASK,
            CAP_NONE,
        ),
        (
            "ChanClose_none",
            "cap NONE\nchan 0 cap=2 kind=i64\nnode $r = ChanClose i64x1 a=0 b=0\noutput $r\n",
            CAP_TASK,
            CAP_NONE,
        ),
        (
            "ChanSend_task_only",
            "cap TASK\nchan 0 cap=2 kind=i64\nnode $v = ConstI64 i64x1 const_i64=1\nnode $r = ChanSend i64x1 a=0 b=$v\noutput $r\n",
            CAP_TASK | CAP_DIVERGE,
            CAP_TASK,
        ),
        (
            "ChanRecv_task_only",
            "cap TASK\nchan 0 cap=2 kind=i64\nnode $r = ChanRecv i64x1 a=0 b=0\noutput $r\n",
            CAP_TASK | CAP_DIVERGE,
            CAP_TASK,
        ),
    ];
    for &(name, src, req, act) in cap_cases {
        let p = assemble_rls(src).map_err(|e| format!("{name}: {e}"))?;
        let err = verify_program(&p)
            .err()
            .ok_or_else(|| format!("{name}: expected MissingCapability"))?;
        assert_eq!(
            err.kind,
            VerifyErrorKind::MissingCapability {
                required: req,
                actual: act,
            },
            "{name}"
        );
    }

    // 5. Columnar Kernel Func rejection & Tier 1 / Tier 2 rejection.
    let columnar_chan_src = r#"
cap TASK
chan 0 cap=4 kind=i64
proof 2 rule=region_decl target=0 lo=8 hi=8 witness=f64:plain
proof 3 rule=func_sig target=0 lo=0 hi=0 witness=f64
proof 4 rule=func_region_effect func=0 slot=0 pre=owned post=owned
node $f = Func f64x1 a=0 b=0
node $c = RegionColumn f64x4 a=0 b=none
node $v = ChanRecvVal i64x1 a=0 b=0
node $s = ReduceSum f64x1 a=$c b=0
node $ret = Return f64x1 a=$s b=0
node $end = End f64x1 a=0 b=0
output $f
"#;
    let col_p = assemble_rls(columnar_chan_src).map_err(|e| e.to_string())?;
    let col_err = verify_program(&col_p)
        .err()
        .ok_or_else(|| "expected Columnar Kernel Func rejection".to_owned())?;
    assert!(matches!(
        col_err.kind,
        VerifyErrorKind::InvalidControlFlow(_)
    ));

    let nonblocking_prog = assemble_rls(
        r#"
cap TASK
chan 0 cap=4 kind=i64
chan 1 cap=65536 kind=region:u8 max=64
node $v = ConstI64 i64x1 const_i64=9
node $s = ChanTrySend i64x1 a=0 b=$v
node $r = ChanTryRecv i64x1 a=0 b=0
node $val = ChanRecvVal i64x1 a=0 b=0
node $cl = ChanClose i64x1 a=0 b=0
output $val
"#,
    )
    .map_err(|e| e.to_string())?;
    let nb_summary = verify_program(&nonblocking_prog).map_err(|e| e.to_string())?;
    let cost = nb_summary
        .static_cost
        .ok_or_else(|| "expected StaticCostSummary when CAP_DIVERGE == 0".to_owned())?;
    let expected_shared =
        (chan_block_bytes(4) + chan_block_bytes(MAX_CHAN_CAPACITY)).div_ceil(4096) * 4096;
    assert_eq!(cost.max_region_bytes, 4096 + expected_shared);

    assert_eq!(
        execute_tier1_stencil(&nonblocking_prog, &[]),
        Err(ExecError::UnsupportedInColumnarTier)
    );
    assert_eq!(
        execute_tier2_fused(&nonblocking_prog, &[]),
        Err(ExecError::UnsupportedInColumnarTier)
    );

    // 6. Linear region typestate & operand checks.
    // 6a. ChanSend transitions Owned -> Moved; second use fails with UseOfMovedRegion.
    let moved_after_send = assemble_rls(
        r#"
cap TASK|DIVERGE
chan 0 cap=2 kind=region:i64 max=16
proof 2 rule=region_decl target=0 lo=0 hi=16 witness=i64:plain
node $s = ChanSend i64x1 a=0 b=0
node $l = RegionLen i64x1 a=0 b=0
output $l
"#,
    )
    .map_err(|e| e.to_string())?;
    assert_eq!(
        verify_program(&moved_after_send).err().map(|e| e.kind),
        Some(VerifyErrorKind::UseOfMovedRegion { slot: 0 })
    );

    // 6b. ChanSend on Leased region fails with MutationUnderLiveLease.
    let leased_send = assemble_rls(
        r#"
cap TASK|DIVERGE
chan 0 cap=2 kind=region:i64 max=16
proof 2 rule=region_decl target=0 lo=0 hi=16 witness=i64:plain
node $ls = RegionLease i64x1 a=0 b=0
node $s = ChanSend i64x1 a=0 b=0
output $s
"#,
    )
    .map_err(|e| e.to_string())?;
    assert_eq!(
        verify_program(&leased_send).err().map(|e| e.kind),
        Some(VerifyErrorKind::MutationUnderLiveLease { slot: 0 })
    );

    // 6c. ChanTrySend preserves Owned -> Owned; subsequent RegionLen passes.
    let trysend_owned = assemble_rls(
        r#"
cap TASK
chan 0 cap=2 kind=region:i64 max=16
proof 2 rule=region_decl target=0 lo=0 hi=16 witness=i64:plain
node $s = ChanTrySend i64x1 a=0 b=0
node $l = RegionLen i64x1 a=0 b=0
output $l
"#,
    )
    .map_err(|e| e.to_string())?;
    verify_program(&trysend_owned).map_err(|e| e.to_string())?;

    // 6d. ChanRecv/ChanTryRecv rejects already-Owned OR Leased dst_slot with RegionTypestateMismatch.
    let recv_into_owned = assemble_rls(
        r#"
cap TASK
chan 0 cap=2 kind=region:i64 max=16
proof 2 rule=region_decl target=0 lo=0 hi=16 witness=i64:plain
node $r = ChanTryRecv i64x1 a=0 b=0
output $r
"#,
    )
    .map_err(|e| e.to_string())?;
    assert!(matches!(
        verify_program(&recv_into_owned).err().map(|e| e.kind),
        Some(VerifyErrorKind::RegionTypestateMismatch { .. })
    ));

    let recv_into_leased = assemble_rls(
        r#"
cap TASK
chan 0 cap=2 kind=region:i64 max=16
proof 2 rule=region_decl target=0 lo=0 hi=16 witness=i64:plain
node $ls = RegionLease i64x1 a=0 b=0
node $r = ChanTryRecv i64x1 a=0 b=0
output $r
"#,
    )
    .map_err(|e| e.to_string())?;
    assert!(matches!(
        verify_program(&recv_into_leased).err().map(|e| e.kind),
        Some(VerifyErrorKind::RegionTypestateMismatch { .. })
    ));

    // 6e. Region max_len / elem / min_len / role / scalar operand validation.
    let bad_region_src_too_big = assemble_rls(
        r#"
cap TASK
chan 0 cap=2 kind=region:u8 max=16
proof 2 rule=region_decl target=0 lo=0 hi=32 witness=u8:plain
node $s = ChanTrySend i64x1 a=0 b=0
output $s
"#,
    )
    .map_err(|e| e.to_string())?;
    assert!(matches!(
        verify_program(&bad_region_src_too_big)
            .err()
            .map(|e| e.kind),
        Some(VerifyErrorKind::InvalidRegionDecl { slot: 0, .. })
    ));

    let bad_region_dst_too_small = assemble_rls(
        r#"
cap TASK
chan 0 cap=2 kind=region:u8 max=32
proof 2 rule=region_decl target=0 lo=0 hi=16 witness=u8:plain
node $d = RegionDrop u8x1 a=0 b=0
node $r = ChanTryRecv i64x1 a=0 b=0
output $r
"#,
    )
    .map_err(|e| e.to_string())?;
    assert!(matches!(
        verify_program(&bad_region_dst_too_small)
            .err()
            .map(|e| e.kind),
        Some(VerifyErrorKind::InvalidRegionDecl { slot: 0, .. })
    ));

    let bad_region_elem = assemble_rls(
        r#"
cap TASK
chan 0 cap=2 kind=region:f64 max=16
proof 2 rule=region_decl target=0 lo=0 hi=16 witness=i64:plain
node $s = ChanTrySend i64x1 a=0 b=0
output $s
"#,
    )
    .map_err(|e| e.to_string())?;
    assert_eq!(
        verify_program(&bad_region_elem).err().map(|e| e.kind),
        Some(VerifyErrorKind::ElementTypeMismatch {
            expected: ElemType::F64,
            actual: ElemType::I64,
        })
    );

    let bad_region_min_len = assemble_rls(
        r#"
cap TASK
chan 0 cap=2 kind=region:i64 max=16
proof 2 rule=region_decl target=0 lo=4 hi=16 witness=i64:plain
node $s = ChanTrySend i64x1 a=0 b=0
output $s
"#,
    )
    .map_err(|e| e.to_string())?;
    assert!(matches!(
        verify_program(&bad_region_min_len).err().map(|e| e.kind),
        Some(VerifyErrorKind::InvalidRegionDecl { slot: 0, .. })
    ));

    let bad_region_role = assemble_rls(
        r#"
cap TASK
chan 0 cap=2 kind=region:u8 max=16
proof 2 rule=region_decl target=0 lo=0 hi=16 witness=u8:input
node $s = ChanTrySend i64x1 a=0 b=0
output $s
"#,
    )
    .map_err(|e| e.to_string())?;
    assert!(matches!(
        verify_program(&bad_region_role).err().map(|e| e.kind),
        Some(VerifyErrorKind::InvalidRegionDecl { slot: 0, .. })
    ));

    let bad_region_footprint = assemble_rls(
        r#"
cap TASK
chan 0 cap=2 kind=region:i64 max=16
proof 2 rule=region_decl target=0 lo=0 hi=16 witness=i64:plain
proof 3 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 4 rule=func_region_effect func=0 slot=none pre=owned post=owned
node $f = Func i64x1 a=0 b=0
node $s = ChanTrySend i64x1 a=0 b=0
node $ret = Return i64x1 a=$s b=0
node $end = End i64x1 a=0 b=0
output $f
"#,
    )
    .map_err(|e| e.to_string())?;
    assert_eq!(
        verify_program(&bad_region_footprint).err().map(|e| e.kind),
        Some(VerifyErrorKind::RegionOutsideFootprint { slot: 0 })
    );

    let bad_scalar_recv_in_b = assemble_rls(
        "cap TASK\nchan 0 cap=2 kind=i64\nnode $r = ChanTryRecv i64x1 a=0 b=1\noutput $r\n",
    )
    .map_err(|e| e.to_string())?;
    assert!(matches!(
        verify_program(&bad_scalar_recv_in_b).err().map(|e| e.kind),
        Some(VerifyErrorKind::InvalidControlFlow(_))
    ));

    let bad_recv_val_nonzero =
        assemble_rls("cap TASK\nnode $r = ChanRecvVal i64x1 a=1 b=0\noutput $r\n")
            .map_err(|e| e.to_string())?;
    assert!(matches!(
        verify_program(&bad_recv_val_nonzero).err().map(|e| e.kind),
        Some(VerifyErrorKind::InvalidControlFlow(_))
    ));

    // 7. Module linker Stage 8 relocation after `stdlib/vec.rls` + a channel-exporting module
    //    so BOTH `cmap` and `rmap` shift by `> 0`, while scalar `in_b` stays function-relative.
    let vec_src = std::fs::read_to_string("stdlib/vec.rls")
        .map_err(|e| format!("failed reading stdlib/vec.rls: {e}"))?;
    let vec_mod = assemble_rls(&vec_src).map_err(|e| format!("assemble vec.rls: {e}"))?;

    // Exporter module has a private channel at slot 0, exported scalar chan at slot 1,
    // and exported region chan at slot 2, plus a helper function that pushes onto scalar chan.
    let chan_provider_src = r#"
cap TASK
export chan bus.scalar 1
export chan bus.buf 2
export func bus::push_magic 0
chan 0 cap=2 kind=i64
chan 1 cap=8 kind=i64
chan 2 cap=4 kind=region:i64 max=16
proof 4 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 5 rule=func_region_effect func=0 slot=none pre=owned post=owned
node $f = Func i64x1 a=0 b=0
node $p0 = LocalGet i64x1 a=0 b=0
node $st = ChanTrySend i64x1 a=1 b=$p0
node $ret = Return i64x1 a=$st b=0
node $end = End i64x1 a=0 b=0
output $f
"#;
    let chan_provider =
        assemble_rls(chan_provider_src).map_err(|e| format!("assemble provider: {e}"))?;

    // App module imports bus.scalar at local chan slot 0, bus.buf at local chan slot 1,
    // and declares local region slots 0 and 1 (which shift past vec.rls's 3 regions to >= 3!).
    // Also uses a local private channel at local slot 2 (which shifts to >= 3!).
    let app_src = r#"
cap TASK|DIVERGE
import chan bus.scalar 0
import chan bus.buf 1
import func bus::push_magic 0
chan 0 cap=8 kind=i64
chan 1 cap=4 kind=region:i64 max=16
chan 2 cap=4 kind=i64
proof 4 rule=region_decl target=0 lo=0 hi=16 witness=i64:plain
proof 5 rule=region_decl target=1 lo=0 hi=16 witness=i64:plain
proof 6 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 7 rule=func_sig target=1 lo=0 hi=0 witness=i64
proof 8 rule=func_region_effect func=0 slot=none pre=owned post=owned
proof 9 rule=func_region_effect func=1 slot=0 pre=owned post=moved
proof 10 rule=func_region_effect func=1 slot=1 pre=owned post=owned
node $main = Func i64x1 a=1 b=0
node $magic = ConstI64 i64x1 const_i64=700
node $c_push = Call i64x1 a=0 b=$magic c=none
node $r_sc = ChanRecv i64x1 a=0 b=0
node $v_sc = ChanRecvVal i64x1 a=0 b=0
node $two = ConstI64 i64x1 const_i64=2
node $zero = ConstI64 i64x1 const_i64=0
node $one = ConstI64 i64x1 const_i64=1
node $rn = RegionNew i64x1 a=0 b=$two
node $st0 = RegionStore i64x1 a=0 b=$zero c=$v_sc
node $st1 = RegionStore i64x1 a=0 b=$one c=$two
node $s_reg = ChanSend i64x1 a=1 b=0
node $drop1 = RegionDrop i64x1 a=1 b=0
node $r_reg = ChanRecv i64x1 a=1 b=1
node $ld0 = RegionLoad i64x1 a=1 b=$zero
node $ld1 = RegionLoad i64x1 a=1 b=$one
node $loc_s = ChanTrySend i64x1 a=2 b=$ld0
node $loc_r = ChanTryRecv i64x1 a=2 b=0
node $loc_v = ChanRecvVal i64x1 a=0 b=0
node $cl = ChanClose i64x1 a=2 b=0
node $ans = Add i64x1 a=$loc_v b=$ld1
node $ret = Return i64x1 a=$ans b=0
node $end = End i64x1 a=0 b=0
output $main
"#;
    let app_mod = assemble_rls(app_src).map_err(|e| format!("assemble app: {e}"))?;

    let linked = link_modules(
        &[vec_mod, chan_provider.clone(), app_mod],
        &LinkOptions::default(),
    )
    .map_err(|e| format!("link_modules failed: {e}"))?;

    // Verify shifted channel slots (cmap > 0) and shifted region slots (rmap >= 3) in linked nodes.
    let has_relocated_region_send = linked
        .program
        .nodes
        .iter()
        .any(|f| f.opcode == Opcode::ChanSend && f.in_a == 2 && f.in_b == 3);
    assert!(
        has_relocated_region_send,
        "expected ChanSend relocated to chan=2, src_region=3"
    );
    let has_relocated_region_recv = linked
        .program
        .nodes
        .iter()
        .any(|f| f.opcode == Opcode::ChanRecv && f.in_a == 2 && f.in_b == 4);
    assert!(
        has_relocated_region_recv,
        "expected ChanRecv relocated to chan=2, dst_region=4"
    );
    let has_relocated_local_close = linked
        .program
        .nodes
        .iter()
        .any(|f| f.opcode == Opcode::ChanClose && f.in_a == 3);
    assert!(
        has_relocated_local_close,
        "expected local ChanClose relocated to chan=3"
    );

    // Execute linked executable on Tier 0 == ELF64 AOT -> expected 700 + 2 = 702.
    let linked_val = assert_tier0_eq_aot_scalar(&linked.program, "linked_chan_reloc")?;
    assert_eq!(linked_val, 702);

    // Negative linker check: ChanDeclMismatch.
    let bad_imp_src = r#"
cap TASK
import chan bus.scalar 0
chan 0 cap=16 kind=i64
proof 2 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 3 rule=func_region_effect func=0 slot=none pre=owned post=owned
node $f = Func i64x1 a=0 b=0
node $r = ChanTryRecv i64x1 a=0 b=0
node $ret = Return i64x1 a=$r b=0
node $end = End i64x1 a=0 b=0
output $f
"#;
    let bad_imp = assemble_rls(bad_imp_src).map_err(|e| e.to_string())?;
    let mismatch = link_modules(&[chan_provider, bad_imp], &LinkOptions::default())
        .err()
        .ok_or_else(|| "expected ChanDeclMismatch".to_owned())?;
    assert!(matches!(mismatch, LinkError::ChanDeclMismatch { .. }));

    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "comprehensive AC-2 scalar channel differential suite across Tier 0, ELF64 AOT, and rul run --diff-ro"
)]
fn test_v08_scalar_channels_tier0_vs_aot() -> Result<(), String> {
    // 1. Region-less `!func_mode` program (proves `r15` + shared channel arena mapped safely without SIGSEGV):
    //    tests initial ChanRecvVal == 0, arbitrary 64-bit i64 payloads (i64::MIN, -32, -11, -1, 0, 1, i64::MAX),
    //    FIFO order, full (-11), closed (-32), draining buffered items after close (status == 1),
    //    closed+empty (0) resetting last_chan_val to 0, and idempotent repeated ChanClose (0).
    let top_level_src = r#"
cap TASK|DIVERGE
chan 0 cap=8 kind=i64
chan 1 cap=1 kind=i64
chan 2 cap=65536 kind=i64
# Initial ChanRecvVal must be 0
node $init_rv = ChanRecvVal i64x1 a=0 b=0
# Open empty ChanTryRecv -> -11, last_chan_val -> 0
node $empty_tr = ChanTryRecv i64x1 a=0 b=0
node $empty_rv = ChanRecvVal i64x1 a=0 b=0
# Send extreme sentinel-colliding 64-bit i64 values into chan 0
node $c_min = ConstI64 i64x1 const_i64=-9223372036854775808
node $c_epipe = ConstI64 i64x1 const_i64=-32
node $c_eagain = ConstI64 i64x1 const_i64=-11
node $c_neg1 = ConstI64 i64x1 const_i64=-1
node $c_zero = ConstI64 i64x1 const_i64=0
node $c_one = ConstI64 i64x1 const_i64=1
node $c_max = ConstI64 i64x1 const_i64=9223372036854775807
node $c_pat = ConstI64 i64x1 const_i64=1311768467463790320
node $s0 = ChanSend i64x1 a=0 b=$c_min
node $s1 = ChanTrySend i64x1 a=0 b=$c_epipe
node $s2 = ChanSend i64x1 a=0 b=$c_eagain
node $s3 = ChanTrySend i64x1 a=0 b=$c_neg1
node $s4 = ChanSend i64x1 a=0 b=$c_zero
node $s5 = ChanTrySend i64x1 a=0 b=$c_one
node $s6 = ChanSend i64x1 a=0 b=$c_max
node $s7 = ChanTrySend i64x1 a=0 b=$c_pat
# Channel 0 is now full (8/8): ChanTrySend must return -11
node $s_full = ChanTrySend i64x1 a=0 b=$c_one
# Close chan 0 while 8 items are buffered; repeated close is idempotent (0)
node $cl1 = ChanClose i64x1 a=0 b=0
node $cl2 = ChanClose i64x1 a=0 b=0
# Sends on closed chan return -32
node $s_cl_blk = ChanSend i64x1 a=0 b=$c_one
node $s_cl_try = ChanTrySend i64x1 a=0 b=$c_one
# Drain all 8 items in strict FIFO order (status == 1)
node $r0 = ChanRecv i64x1 a=0 b=0
node $v0 = ChanRecvVal i64x1 a=0 b=0
node $r1 = ChanTryRecv i64x1 a=0 b=0
node $v1 = ChanRecvVal i64x1 a=0 b=0
node $r2 = ChanRecv i64x1 a=0 b=0
node $v2 = ChanRecvVal i64x1 a=0 b=0
node $r3 = ChanTryRecv i64x1 a=0 b=0
node $v3 = ChanRecvVal i64x1 a=0 b=0
node $r4 = ChanRecv i64x1 a=0 b=0
node $v4 = ChanRecvVal i64x1 a=0 b=0
node $r5 = ChanTryRecv i64x1 a=0 b=0
node $v5 = ChanRecvVal i64x1 a=0 b=0
node $r6 = ChanRecv i64x1 a=0 b=0
node $v6 = ChanRecvVal i64x1 a=0 b=0
node $r7 = ChanTryRecv i64x1 a=0 b=0
node $v7 = ChanRecvVal i64x1 a=0 b=0
# Now closed & empty: ChanRecv and ChanTryRecv both return 0 and reset last_chan_val to 0
node $r_eof1 = ChanRecv i64x1 a=0 b=0
node $v_eof1 = ChanRecvVal i64x1 a=0 b=0
node $r_eof2 = ChanTryRecv i64x1 a=0 b=0
node $v_eof2 = ChanRecvVal i64x1 a=0 b=0
# Capacity-1 wrap-around + capacity-65536 channel test
node $c1_s1 = ChanTrySend i64x1 a=1 b=$c_max
node $c1_full = ChanTrySend i64x1 a=1 b=$c_min
node $c1_r1 = ChanTryRecv i64x1 a=1 b=0
node $c1_v1 = ChanRecvVal i64x1 a=0 b=0
node $c1_s2 = ChanTrySend i64x1 a=1 b=$c_min
node $c1_r2 = ChanTryRecv i64x1 a=1 b=0
node $c1_v2 = ChanRecvVal i64x1 a=0 b=0
node $c2_s = ChanTrySend i64x1 a=2 b=$c_pat
node $c2_r = ChanTryRecv i64x1 a=2 b=0
node $c2_v = ChanRecvVal i64x1 a=0 b=0
# Verify every single value & status by folding into a deterministic checksum:
# Expected: if every assertion matches, checksum == 123456789
node $ok0 = CmpEq maskx1 a=$init_rv b=$c_zero
node $ok1 = CmpEq maskx1 a=$empty_tr b=$c_eagain
node $ok2 = CmpEq maskx1 a=$empty_rv b=$c_zero
node $ok3 = CmpEq maskx1 a=$s_full b=$c_eagain
node $ok4 = CmpEq maskx1 a=$cl1 b=$c_zero
node $ok5 = CmpEq maskx1 a=$cl2 b=$c_zero
node $ok6 = CmpEq maskx1 a=$s_cl_blk b=$c_epipe
node $ok7 = CmpEq maskx1 a=$s_cl_try b=$c_epipe
node $ok8 = CmpEq maskx1 a=$v0 b=$c_min
node $ok9 = CmpEq maskx1 a=$v1 b=$c_epipe
node $ok10 = CmpEq maskx1 a=$v2 b=$c_eagain
node $ok11 = CmpEq maskx1 a=$v3 b=$c_neg1
node $ok12 = CmpEq maskx1 a=$v4 b=$c_zero
node $ok13 = CmpEq maskx1 a=$v5 b=$c_one
node $ok14 = CmpEq maskx1 a=$v6 b=$c_max
node $ok15 = CmpEq maskx1 a=$v7 b=$c_pat
node $ok16 = CmpEq maskx1 a=$r_eof1 b=$c_zero
node $ok17 = CmpEq maskx1 a=$v_eof1 b=$c_zero
node $ok18 = CmpEq maskx1 a=$r_eof2 b=$c_zero
node $ok19 = CmpEq maskx1 a=$v_eof2 b=$c_zero
node $ok20 = CmpEq maskx1 a=$c1_full b=$c_eagain
node $ok21 = CmpEq maskx1 a=$c1_v1 b=$c_max
node $ok22 = CmpEq maskx1 a=$c1_v2 b=$c_min
node $ok23 = CmpEq maskx1 a=$c2_v b=$c_pat
node $rsum0 = Add i64x1 a=$r0 b=$r1
node $rsum1 = Add i64x1 a=$r2 b=$r3
node $rsum2 = Add i64x1 a=$r4 b=$r5
node $rsum3 = Add i64x1 a=$r6 b=$r7
node $rsum4 = Add i64x1 a=$rsum0 b=$rsum1
node $rsum5 = Add i64x1 a=$rsum2 b=$rsum3
node $rsum6 = Add i64x1 a=$rsum4 b=$rsum5
node $c8 = ConstI64 i64x1 const_i64=8
node $ok24 = CmpEq maskx1 a=$rsum6 b=$c8
node $m0 = MaskAnd maskx1 a=$ok0 b=$ok1
node $m1 = MaskAnd maskx1 a=$ok2 b=$ok3
node $m2 = MaskAnd maskx1 a=$ok4 b=$ok5
node $m3 = MaskAnd maskx1 a=$ok6 b=$ok7
node $m4 = MaskAnd maskx1 a=$ok8 b=$ok9
node $m5 = MaskAnd maskx1 a=$ok10 b=$ok11
node $m6 = MaskAnd maskx1 a=$ok12 b=$ok13
node $m7 = MaskAnd maskx1 a=$ok14 b=$ok15
node $m8 = MaskAnd maskx1 a=$ok16 b=$ok17
node $m9 = MaskAnd maskx1 a=$ok18 b=$ok19
node $m10 = MaskAnd maskx1 a=$ok20 b=$ok21
node $m11 = MaskAnd maskx1 a=$ok22 b=$ok23
node $a0 = MaskAnd maskx1 a=$m0 b=$m1
node $a1 = MaskAnd maskx1 a=$m2 b=$m3
node $a2 = MaskAnd maskx1 a=$m4 b=$m5
node $a3 = MaskAnd maskx1 a=$m6 b=$m7
node $a4 = MaskAnd maskx1 a=$m8 b=$m9
node $a5 = MaskAnd maskx1 a=$m10 b=$m11
node $b0 = MaskAnd maskx1 a=$a0 b=$a1
node $b1 = MaskAnd maskx1 a=$a2 b=$a3
node $b2 = MaskAnd maskx1 a=$a4 b=$a5
node $c0 = MaskAnd maskx1 a=$b0 b=$b1
node $c1 = MaskAnd maskx1 a=$b2 b=$ok24
node $all_ok = MaskAnd maskx1 a=$c0 b=$c1
node $res = Cast i64x1 a=$all_ok b=0
output $res
"#;
    let prog_top = assemble_rls(top_level_src).map_err(|e| format!("assemble top: {e}"))?;
    let val_top = assert_tier0_eq_aot_scalar(&prog_top, "scalar_top_level")?;
    assert_eq!(val_top, 1, "all scalar channel assertions must pass");

    // 2. Live callee-saved GPRs (6+ live i64 values/locals) AND live F64 (xmm2..15) preservation
    //    across ChanSend, ChanTrySend, ChanRecv, ChanTryRecv, ChanRecvVal, ChanClose, plus ring wrap-around.
    let reg_preserve_src = r#"
cap TASK|DIVERGE
chan 0 cap=3 kind=i64
proof 2 rule=loop_bound target=0 lo=0 hi=100 witness=0
proof 3 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 4 rule=func_region_effect func=0 slot=none pre=owned post=owned
node $f = Func i64x1 a=0 b=0
node $k0 = ConstI64 i64x1 const_i64=11
node $k1 = ConstI64 i64x1 const_i64=22
node $k2 = ConstI64 i64x1 const_i64=33
node $k3 = ConstI64 i64x1 const_i64=44
node $k4 = ConstI64 i64x1 const_i64=55
node $k5 = ConstI64 i64x1 const_i64=66
node $k6 = ConstI64 i64x1 const_i64=77
node $f0 = ConstF64 f64x1 const=1.5
node $f1 = ConstF64 f64x1 const=2.5
node $f2 = ConstF64 f64x1 const=3.5
node $f3 = ConstF64 f64x1 const=4.5
node $l0 = LocalSet i64x1 a=0 b=$k0
node $l1 = LocalSet i64x1 a=1 b=$k1
node $l2 = LocalSet i64x1 a=2 b=$k2
node $l3 = LocalSet i64x1 a=3 b=$k3
node $l4 = LocalSet i64x1 a=4 b=$k4
node $l5 = LocalSet i64x1 a=5 b=$k5
node $l6 = LocalSet f64x1 a=6 b=$f0
node $l7 = LocalSet f64x1 a=7 b=$f1
node $z = ConstI64 i64x1 const_i64=0
node $li = LocalSet i64x1 a=8 b=$z
node $lacc = LocalSet i64x1 a=9 b=$z
node $limit = ConstI64 i64x1 const_i64=20
node $one = ConstI64 i64x1 const_i64=1
node $blk = Block i64x1 a=0 b=0
node $lp = Loop i64x1 proof=2 a=0 b=0
node $i = LocalGet i64x1 a=8 b=0
node $done = CmpEq maskx1 a=$i b=$limit
node $brk = BrIf i64x1 a=$done b=1
node $ts = ChanTrySend i64x1 a=0 b=$i
node $s2 = ChanSend i64x1 a=0 b=$k6
node $tr = ChanTryRecv i64x1 a=0 b=0
node $v1 = ChanRecvVal i64x1 a=0 b=0
node $r2 = ChanRecv i64x1 a=0 b=0
node $v2 = ChanRecvVal i64x1 a=0 b=0
node $acc0 = LocalGet i64x1 a=9 b=0
node $acc1 = Add i64x1 a=$acc0 b=$v1
node $acc2 = Add i64x1 a=$acc1 b=$v2
node $sacc = LocalSet i64x1 a=9 b=$acc2
node $inext = Add i64x1 a=$i b=$one
node $si = LocalSet i64x1 a=8 b=$inext
node $cont = Br i64x1 a=0 b=0
node $el = End i64x1 a=0 b=0
node $eb = End i64x1 a=0 b=0
node $cl = ChanClose i64x1 a=0 b=0
# Read back all live GPRs, pinned locals, and live F64s after all channel barriers
node $g0 = LocalGet i64x1 a=0 b=0
node $g1 = LocalGet i64x1 a=1 b=0
node $g2 = LocalGet i64x1 a=2 b=0
node $g3 = LocalGet i64x1 a=3 b=0
node $g4 = LocalGet i64x1 a=4 b=0
node $g5 = LocalGet i64x1 a=5 b=0
node $gf0 = LocalGet f64x1 a=6 b=0
node $gf1 = LocalGet f64x1 a=7 b=0
node $fsum0 = Add f64x1 a=$gf0 b=$gf1
node $fsum1 = Add f64x1 a=$f2 b=$f3
node $fsum = Add f64x1 a=$fsum0 b=$fsum1
node $fint = Cast i64x1 a=$fsum b=0
node $gsum0 = Add i64x1 a=$g0 b=$g1
node $gsum1 = Add i64x1 a=$g2 b=$g3
node $gsum2 = Add i64x1 a=$g4 b=$g5
node $gsum3 = Add i64x1 a=$gsum0 b=$gsum1
node $gsum4 = Add i64x1 a=$gsum2 b=$gsum3
node $accf = LocalGet i64x1 a=9 b=0
node $tot0 = Add i64x1 a=$gsum4 b=$accf
node $tot1 = Add i64x1 a=$tot0 b=$fint
node $tot2 = Add i64x1 a=$tot1 b=$k6
node $ret = Return i64x1 a=$tot2 b=0
node $end = End i64x1 a=0 b=0
output $f
"#;
    let prog_reg = assemble_rls(reg_preserve_src).map_err(|e| format!("assemble reg: {e}"))?;
    let val_reg = assert_tier0_eq_aot_scalar(&prog_reg, "scalar_reg_preserve")?;
    // Expected:
    // locals 0..5 = 11+22+33+44+55+66 = 231
    // loop 0..20: sum(0..20)=190 + 20*77=1540 => 1730
    // floats: 1.5+2.5+3.5+4.5 = 12.0 => 12
    // k6 = 77
    // Total = 231 + 1730 + 12 + 77 = 2050
    assert_eq!(val_reg, 2050);

    // 3. Verify `CAP_TASK` non-blocking channel program matches across Tier 0 + IO + ELF64 AOT.
    let nonblocking_src = r#"
cap TASK
chan 0 cap=4 kind=i64
node $a = ConstI64 i64x1 const_i64=100
node $b = ConstI64 i64x1 const_i64=-32
node $s0 = ChanTrySend i64x1 a=0 b=$a
node $s1 = ChanTrySend i64x1 a=0 b=$b
node $r0 = ChanTryRecv i64x1 a=0 b=0
node $v0 = ChanRecvVal i64x1 a=0 b=0
node $r1 = ChanTryRecv i64x1 a=0 b=0
node $v1 = ChanRecvVal i64x1 a=0 b=0
node $sum = Add i64x1 a=$v0 b=$v1
output $sum
"#;
    let prog_nb = assemble_rls(nonblocking_src).map_err(|e| format!("assemble nb: {e}"))?;
    let val_nb = assert_tier0_eq_aot_scalar(&prog_nb, "scalar_nonblocking")?;
    assert_eq!(val_nb, 68);

    // 4. Verify `emit_sys_exit` uses `SYS_exit_group` (`231 = 0xE7` on x86_64, `94 = 0x5E` on AArch64)
    //    across both explicit targets and host-default `compile_to_elf64_bytes`.
    let (elf_x64, _rep_x64) = crate::aot::compile_to_elf64_bytes_for_target(
        &prog_top,
        crate::aot::AotTarget::X86_64Linux,
    )
    .map_err(|e| format!("elf64 x86_64 bytes: {e}"))?;
    assert!(
        elf_x64
            .windows(7)
            .any(|w| w == [0xB8, 0xE7, 0x00, 0x00, 0x00, 0x0F, 0x05]),
        "expected x86_64 SYS_exit_group (231 / 0xE7) in compiled ELF64 binary"
    );
    let (elf_a64, _rep_a64) = crate::aot::compile_to_elf64_bytes_for_target(
        &prog_top,
        crate::aot::AotTarget::AArch64Linux,
    )
    .map_err(|e| format!("elf64 aarch64 bytes: {e}"))?;
    assert!(
        elf_a64
            .windows(8)
            .any(|w| w == [0xC8, 0x0B, 0x80, 0xD2, 0x01, 0x00, 0x00, 0xD4]),
        "expected AArch64 SYS_exit_group (movz x8, #94; svc #0) in compiled ELF64 binary"
    );
    let (elf_bytes, host_report) =
        compile_to_elf64_bytes(&prog_top).map_err(|e| format!("elf64 host bytes: {e}"))?;
    assert_eq!(host_report.target, crate::aot::AotTarget::host());
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    let has_exit_group = elf_bytes.starts_with(&0xFEED_FACF_u32.to_le_bytes());
    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    let has_exit_group = elf_bytes.starts_with(b"MZ");
    #[cfg(all(not(target_os = "macos"), target_arch = "aarch64"))]
    let has_exit_group = elf_bytes
        .windows(8)
        .any(|w| w == [0xC8, 0x0B, 0x80, 0xD2, 0x01, 0x00, 0x00, 0xD4]);
    #[cfg(all(not(target_os = "windows"), not(target_arch = "aarch64")))]
    let has_exit_group = elf_bytes
        .windows(7)
        .any(|w| w == [0xB8, 0xE7, 0x00, 0x00, 0x00, 0x0F, 0x05]);
    assert!(
        has_exit_group,
        "expected host executable exit sequence / Mach-O header in compiled binary"
    );

    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "comprehensive AC-3 linear Region channel transfer suite across U8, I64, F64, BoolMask, AVX2 columnar kernel, lossless ChanTrySend backpressure, closed-channel unmap loop, and fail-closed empty recv trap"
)]
fn test_v08_region_channel_linear_transfer_tier0_vs_aot() -> Result<(), String> {
    // 1. All 4 element types (U8, I64, F64, BoolMask): ChanSend (Owned -> Moved), ChanRecv (Moved -> Owned),
    //    subsequent RegionLoad, RegionStore, RegionGrow up to dst.max_len, RegionDrop, AND AVX2
    //    RegionColumn/RegionColumnStore columnar kernel Func on the received F64 region!
    let all_types_src = r#"
cap TASK|DIVERGE
chan 0 cap=4 kind=region:u8 max=32
chan 1 cap=4 kind=region:i64 max=32
chan 2 cap=4 kind=region:f64 max=32
chan 3 cap=4 kind=region:mask max=32
proof 5 rule=region_decl target=0 lo=0 hi=16 witness=u8:plain
proof 6 rule=region_decl target=1 lo=0 hi=64 witness=u8:plain
proof 7 rule=region_decl target=2 lo=0 hi=16 witness=i64:plain
proof 8 rule=region_decl target=3 lo=0 hi=64 witness=i64:plain
proof 9 rule=region_decl target=4 lo=0 hi=16 witness=f64:plain
proof 10 rule=region_decl target=5 lo=0 hi=64 witness=f64:plain
proof 11 rule=region_decl target=6 lo=0 hi=16 witness=bool:plain
proof 12 rule=region_decl target=7 lo=0 hi=64 witness=bool:plain
proof 13 rule=func_sig target=0 lo=0 hi=0 witness=f64
proof 14 rule=func_sig target=1 lo=0 hi=0 witness=i64
proof 15 rule=func_region_effect func=0 slot=5 pre=owned post=owned
proof 16 rule=func_region_effect func=1 slot=0 pre=owned post=moved
proof 17 rule=func_region_effect func=1 slot=1 pre=owned post=moved
proof 18 rule=func_region_effect func=1 slot=2 pre=owned post=moved
proof 19 rule=func_region_effect func=1 slot=3 pre=owned post=owned
proof 20 rule=func_region_effect func=1 slot=4 pre=owned post=moved
proof 21 rule=func_region_effect func=1 slot=5 pre=owned post=owned
proof 22 rule=func_region_effect func=1 slot=6 pre=owned post=moved
proof 23 rule=func_region_effect func=1 slot=7 pre=owned post=owned
# Func 0: AVX2 Columnar Kernel doubling every f64 in received region 5 and returning ReduceSum
node $kern = Func f64x1 a=0 b=0
node $col = RegionColumn f64x4 a=5 b=none
node $two_f = ConstF64 f64x1 const=2.0
node $dbl = Mul f64x4 a=$col b=$two_f
node $wst = RegionColumnStore f64x4 a=5 b=none c=$dbl
node $sum = ReduceSum f64x1 a=$dbl b=0
node $kret = Return f64x1 a=$sum b=0
node $kend = End f64x1 a=0 b=0
# Func 1: entry function transferring U8, I64, F64, BoolMask regions through channels
node $main = Func i64x1 a=1 b=0
node $i0 = ConstI64 i64x1 const_i64=0
node $i1 = ConstI64 i64x1 const_i64=1
node $i2 = ConstI64 i64x1 const_i64=2
node $i3 = ConstI64 i64x1 const_i64=3
node $i4 = ConstI64 i64x1 const_i64=4
node $i8 = ConstI64 i64x1 const_i64=8
# U8 region 0 -> chan 0 -> region 1, grow +4, load, drop
node $u8_new = RegionNew u8x1 a=0 b=$i2
node $u8_v0 = Cast u8x1 a=$i4 b=0
node $u8_v1 = Cast u8x1 a=$i8 b=0
node $u8_s0 = RegionStore u8x1 a=0 b=$i0 c=$u8_v0
node $u8_s1 = RegionStore u8x1 a=0 b=$i1 c=$u8_v1
node $u8_send = ChanSend i64x1 a=0 b=0
node $u8_drop_dst = RegionDrop u8x1 a=1 b=0
node $u8_recv = ChanRecv i64x1 a=0 b=1
node $u8_grow = RegionGrow i64x1 a=1 b=$i4
node $u8_l0 = RegionLoad u8x1 a=1 b=$i0
node $u8_l1 = RegionLoad u8x1 a=1 b=$i1
node $u8_l0i = Cast i64x1 a=$u8_l0 b=0
node $u8_l1i = Cast i64x1 a=$u8_l1 b=0
node $u8_drop_fin = RegionDrop u8x1 a=1 b=0
# I64 region 2 -> chan 1 -> region 3, grow +30 (beyond src max_len=16 up to dst max_len=64!)
node $i64_new = RegionNew i64x1 a=2 b=$i2
node $i64_val = ConstI64 i64x1 const_i64=1000
node $i64_s0 = RegionStore i64x1 a=2 b=$i0 c=$i64_val
node $i64_send = ChanSend i64x1 a=1 b=2
node $i64_drop_dst = RegionDrop i64x1 a=3 b=0
node $i64_recv = ChanTryRecv i64x1 a=1 b=3
node $add30 = ConstI64 i64x1 const_i64=30
node $i64_grow = RegionGrow i64x1 a=3 b=$add30
node $idx31 = ConstI64 i64x1 const_i64=31
node $val77 = ConstI64 i64x1 const_i64=77
node $i64_s31 = RegionStore i64x1 a=3 b=$idx31 c=$val77
node $i64_l0 = RegionLoad i64x1 a=3 b=$i0
node $i64_l31 = RegionLoad i64x1 a=3 b=$idx31
# F64 region 4 (len=8) -> chan 2 -> region 5, run AVX2 columnar kernel Func 0!
node $f64_new = RegionNew f64x1 a=4 b=$i8
node $fv0 = ConstF64 f64x1 const=3.0
node $fv1 = ConstF64 f64x1 const=7.0
node $f64_s0 = RegionStore f64x1 a=4 b=$i0 c=$fv0
node $f64_s1 = RegionStore f64x1 a=4 b=$i1 c=$fv1
node $f64_send = ChanSend i64x1 a=2 b=4
node $f64_drop_dst = RegionDrop f64x1 a=5 b=0
node $f64_recv = ChanRecv i64x1 a=2 b=5
node $ksum = Call f64x1 a=0 b=none c=none
node $ksum_i = Cast i64x1 a=$ksum b=0
node $f64_after0 = RegionLoad f64x1 a=5 b=$i0
node $f64_after0_i = Cast i64x1 a=$f64_after0 b=0
# BoolMask region 6 -> chan 3 -> region 7
node $m_new = RegionNew maskx1 a=6 b=$i2
node $tmask = CmpEq maskx1 a=$i1 b=$i1
node $m_s1 = RegionStore maskx1 a=6 b=$i1 c=$tmask
node $m_send = ChanSend i64x1 a=3 b=6
node $m_drop_dst = RegionDrop maskx1 a=7 b=0
node $m_recv = ChanRecv i64x1 a=3 b=7
node $m_l0 = RegionLoad maskx1 a=7 b=$i0
node $m_l1 = RegionLoad maskx1 a=7 b=$i1
node $m_l0i = Cast i64x1 a=$m_l0 b=0
node $m_l1i = Cast i64x1 a=$m_l1 b=0
# Sum everything:
# u8: 4 + 8 + grow_len(6) = 18
# i64: 1000 + 77 + grow_len(32) = 1109
# f64: ksum((3+7)*2 = 20) + after0(6) = 26
# mask: 0 + 1 = 1
# Total = 18 + 1109 + 26 + 1 = 1154
node $t0 = Add i64x1 a=$u8_l0i b=$u8_l1i
node $t1 = Add i64x1 a=$t0 b=$u8_grow
node $t2 = Add i64x1 a=$i64_l0 b=$i64_l31
node $t3 = Add i64x1 a=$t2 b=$i64_grow
node $t4 = Add i64x1 a=$ksum_i b=$f64_after0_i
node $t5 = Add i64x1 a=$m_l0i b=$m_l1i
node $s01 = Add i64x1 a=$t1 b=$t3
node $s23 = Add i64x1 a=$t4 b=$t5
node $tot = Add i64x1 a=$s01 b=$s23
node $ret = Return i64x1 a=$tot b=0
node $end = End i64x1 a=0 b=0
output $main
"#;
    let prog_all = assemble_rls(all_types_src).map_err(|e| format!("assemble all_types: {e}"))?;
    let val_all = assert_tier0_eq_aot_scalar(&prog_all, "region_all_types_avx2")?;
    assert_eq!(val_all, 1154);

    // 2. ChanTrySend lossless backpressure on Region:
    //    - status == 0 (enqueued): src_slot reset to empty Owned (len == 0)
    //    - status == -11 (full): src_slot retains exact (ptr, len, cap) and element contents
    //    - status == -32 (closed): src_slot retains exact (ptr, len, cap) and element contents
    let backpressure_src = r#"
cap TASK
chan 0 cap=1 kind=region:i64 max=16
proof 2 rule=region_decl target=0 lo=0 hi=16 witness=i64:plain
proof 3 rule=region_decl target=1 lo=0 hi=16 witness=i64:plain
node $i0 = ConstI64 i64x1 const_i64=0
node $i2 = ConstI64 i64x1 const_i64=2
node $v100 = ConstI64 i64x1 const_i64=100
node $v200 = ConstI64 i64x1 const_i64=200
# Fill slot 0 with [100, 0] and ChanTrySend -> 0; slot 0 resets to empty (len == 0)
node $n0 = RegionNew i64x1 a=0 b=$i2
node $w0 = RegionStore i64x1 a=0 b=$i0 c=$v100
node $ts_ok = ChanTrySend i64x1 a=0 b=0
node $len_after_ok = RegionLen i64x1 a=0 b=0
# Refill slot 0 with [200, 0]; chan 0 is full (1/1) -> ChanTrySend returns -11 and preserves slot 0!
node $n1 = RegionNew i64x1 a=0 b=$i2
node $w1 = RegionStore i64x1 a=0 b=$i0 c=$v200
node $ts_full = ChanTrySend i64x1 a=0 b=0
node $len_after_full = RegionLen i64x1 a=0 b=0
node $val_after_full = RegionLoad i64x1 a=0 b=$i0
# Close chan 0; ChanTrySend returns -32 and STILL preserves slot 0!
node $cl = ChanClose i64x1 a=0 b=0
node $ts_closed = ChanTrySend i64x1 a=0 b=0
node $len_after_closed = RegionLen i64x1 a=0 b=0
node $val_after_closed = RegionLoad i64x1 a=0 b=$i0
# Drain the earlier buffered region [100, 0] into slot 1 -> status 1, val 100
node $d1 = RegionDrop i64x1 a=1 b=0
node $r1 = ChanTryRecv i64x1 a=0 b=1
node $val_drained = RegionLoad i64x1 a=1 b=$i0
# Combine results:
# ts_ok(0) + len_after_ok(0) + ts_full(-11) + len_after_full(2) + val_after_full(200)
# + ts_closed(-32) + len_after_closed(2) + val_after_closed(200) + r1(1) + val_drained(100)
# = -11 + 2 + 200 - 32 + 2 + 200 + 1 + 100 = 462
node $a0 = Add i64x1 a=$ts_ok b=$len_after_ok
node $a1 = Add i64x1 a=$ts_full b=$len_after_full
node $a2 = Add i64x1 a=$val_after_full b=$ts_closed
node $a3 = Add i64x1 a=$len_after_closed b=$val_after_closed
node $a4 = Add i64x1 a=$r1 b=$val_drained
node $b0 = Add i64x1 a=$a0 b=$a1
node $b1 = Add i64x1 a=$a2 b=$a3
node $c0 = Add i64x1 a=$b0 b=$b1
node $tot = Add i64x1 a=$c0 b=$a4
output $tot
"#;
    let prog_bp = assemble_rls(backpressure_src).map_err(|e| format!("assemble bp: {e}"))?;
    let val_bp = assert_tier0_eq_aot_scalar(&prog_bp, "region_trysend_backpressure")?;
    assert_eq!(val_bp, 462);

    // 3. Closed-channel Region ChanSend immediate unmap stress test:
    //    10,000 iterations of RegionNew(4096 u8) + ChanSend to closed channel (-32) with zero VMA leak!
    let closed_unmap_src = r#"
cap TASK|DIVERGE
chan 0 cap=2 kind=region:u8 max=4096
proof 2 rule=region_decl target=0 lo=0 hi=4096 witness=u8:plain
node $cl = ChanClose i64x1 a=0 b=0
node $z = ConstI64 i64x1 const_i64=0
node $one = ConstI64 i64x1 const_i64=1
node $sz = ConstI64 i64x1 const_i64=4096
node $lim = ConstI64 i64x1 const_i64=10000
node $si = LocalSet i64x1 a=0 b=$z
node $sacc = LocalSet i64x1 a=1 b=$z
# Start loop with region 0 Moved; each iteration restores Owned via RegionNew and moves via ChanSend!
node $d0 = RegionDrop u8x1 a=0 b=0
node $blk = Block i64x1 a=0 b=0
node $lp = Loop i64x1 a=0 b=0
node $i = LocalGet i64x1 a=0 b=0
node $done = CmpEq maskx1 a=$i b=$lim
node $brk = BrIf i64x1 a=$done b=1
node $rn = RegionNew u8x1 a=0 b=$sz
node $st = ChanSend i64x1 a=0 b=0
node $acc0 = LocalGet i64x1 a=1 b=0
node $acc1 = Add i64x1 a=$acc0 b=$st
node $sacc2 = LocalSet i64x1 a=1 b=$acc1
node $inext = Add i64x1 a=$i b=$one
node $si2 = LocalSet i64x1 a=0 b=$inext
node $cont = Br i64x1 a=0 b=0
node $el = End i64x1 a=0 b=0
node $eb = End i64x1 a=0 b=0
node $out = LocalGet i64x1 a=1 b=0
output $out
"#;
    let prog_unmap = assemble_rls(closed_unmap_src).map_err(|e| format!("assemble unmap: {e}"))?;
    let val_unmap = assert_tier0_eq_aot_scalar(&prog_unmap, "region_closed_unmap_10k")?;
    assert_eq!(val_unmap, -320_000);

    // 4. Empty / closed Region ChanRecv & ChanTryRecv initializes dst_slot to (0, 0, 0):
    //    RegionLen(dst_slot) == 0, and OOB RegionLoad(dst_slot, 0) traps fail-closed with exit 71!
    let empty_len_src = r#"
cap TASK|DIVERGE
chan 0 cap=2 kind=region:i64 max=16
proof 2 rule=region_decl target=0 lo=0 hi=16 witness=i64:plain
node $d0 = RegionDrop i64x1 a=0 b=0
node $tr = ChanTryRecv i64x1 a=0 b=0
node $len1 = RegionLen i64x1 a=0 b=0
node $d1 = RegionDrop i64x1 a=0 b=0
node $cl = ChanClose i64x1 a=0 b=0
node $rb = ChanRecv i64x1 a=0 b=0
node $len2 = RegionLen i64x1 a=0 b=0
node $sum0 = Add i64x1 a=$tr b=$len1
node $sum1 = Add i64x1 a=$rb b=$len2
node $tot = Add i64x1 a=$sum0 b=$sum1
output $tot
"#;
    let prog_empty_len = assemble_rls(empty_len_src).map_err(|e| e.to_string())?;
    let val_empty_len = assert_tier0_eq_aot_scalar(&prog_empty_len, "region_empty_recv_len")?;
    assert_eq!(val_empty_len, -11);

    let oob_trap_cases: &[(&str, &str)] = &[
        (
            "tryrecv_empty_oob_trap",
            r#"
cap TASK
chan 0 cap=2 kind=region:i64 max=16
proof 2 rule=region_decl target=0 lo=0 hi=16 witness=i64:plain
node $d0 = RegionDrop i64x1 a=0 b=0
node $tr = ChanTryRecv i64x1 a=0 b=0
node $z = ConstI64 i64x1 const_i64=0
node $oob = RegionLoad i64x1 a=0 b=$z
output $oob
"#,
        ),
        (
            "recv_closed_oob_trap",
            r#"
cap TASK|DIVERGE
chan 0 cap=2 kind=region:i64 max=16
proof 2 rule=region_decl target=0 lo=0 hi=16 witness=i64:plain
node $cl = ChanClose i64x1 a=0 b=0
node $d0 = RegionDrop i64x1 a=0 b=0
node $rb = ChanRecv i64x1 a=0 b=0
node $z = ConstI64 i64x1 const_i64=0
node $oob = RegionLoad i64x1 a=0 b=$z
output $oob
"#,
        ),
    ];
    for &(tag, src) in oob_trap_cases {
        let p = assemble_rls(src).map_err(|e| format!("{tag}: {e}"))?;
        let t0_err = execute_tier0_interpreter(&p, &[])
            .err()
            .ok_or_else(|| format!("{tag}: expected Tier 0 OOB trap"))?;
        assert!(
            matches!(t0_err, ExecError::RegionBoundsOutOfRange { .. }),
            "{tag}: expected RegionBoundsOutOfRange, got {t0_err:?}"
        );
        let exe_path = test_exe_path(tag);
        compile_rl_to_executable(&p, &exe_path)
            .map_err(|e| format!("{tag}: compile failed: {e}"))?;
        let aot_err = run_compiled_executable_with_io(&exe_path, &[], &[], None)
            .err()
            .ok_or_else(|| format!("{tag}: expected AOT exit 71 trap"))?;
        let _ = std::fs::remove_file(&exe_path);
        assert!(
            matches!(aot_err, AotError::GatherOutOfBounds),
            "{tag}: expected AotError::GatherOutOfBounds (exit 71), got {aot_err:?}"
        );
    }

    Ok(())
}
