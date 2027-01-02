//! # Rul (`.rl`) — AI-Native Binary Programming Language & Execution Engine
//!
//! Rul replaces human-centric textual source code with a flat, memory-mapped
//! 128-bit instruction graph (`.rl`) governed by the core architecture equation:
//!
//! $$\text{Artifact (}\mathtt{.rl}\text{)} = \text{Algorithm} + \text{Schedule} + \text{Proof}$$
//! $$\text{Compiler} = \text{Linear Verifier } O(N) + \text{Tiered Stencil/Tile Engine } O(N)$$

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used)]
#![deny(clippy::expect_used)]
#![deny(clippy::panic)]
#![deny(clippy::todo)]
#![deny(clippy::unimplemented)]
#![deny(clippy::indexing_slicing)]

pub mod aot;
mod aot_aarch64;
pub mod aot_cpu;
mod aot_fma;
mod aot_io_uring;
mod aot_macos;
mod aot_windows;
mod aot_windows_rt;
pub mod bytecode;
pub mod cas;
pub mod diagnostics;
pub mod engine;
pub mod ffi;
pub mod fuzz_harness;
pub mod graph;
pub mod issue_report;
#[cfg(any(test, kani))]
mod kani_proofs;
pub mod linker;
pub mod mcp;
pub mod mcp_catalog;
pub mod optimizer;
pub mod suite10;
pub mod transpiler;
pub mod verifier;

pub use crate::aot::{AotCompileOptions, AotCpuFeatures, AotTarget, TargetCpu};

#[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
mod columnar_baseline_tests;
#[cfg(test)]
mod compact_rul_tests;
#[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
mod fma_baseline_tests;
#[cfg(test)]
mod tc_core3_tests;
#[cfg(test)]
mod tc_core4_tests;
#[cfg(test)]
pub(crate) mod test_exec_retry;
#[cfg(test)]
mod v06_data_dispatch_tests;
#[cfg(test)]
mod v06_linker_tests;
#[cfg(test)]
mod v06_ownership_tests;
#[cfg(test)]
mod v06_stdlib_tests;
#[cfg(test)]
mod v07_columnar_bridge_tests;
#[cfg(test)]
mod v07_exit_tests;
#[cfg(test)]
mod v07_fs_clock_args_tests;
#[cfg(test)]
mod v07_net_epoll_tests;
#[cfg(test)]
mod v08_chan_tests;
#[cfg(test)]
mod v08_exit_tests;
#[cfg(test)]
mod v08_stdlib_http_tests;
#[cfg(test)]
mod v08_task_epoll_tests;
#[cfg(test)]
mod v09_diagnostics_tests;
#[cfg(test)]
mod v09_exit_tests;
#[cfg(test)]
mod v09_ffi_aot_tier0_tests;
#[cfg(test)]
mod v09_ffi_format_tests;
#[cfg(test)]
mod v09_rul50_tests;
#[cfg(test)]
mod v10_aarch64_tests;
#[cfg(test)]
mod v10_conformance_tests;
#[cfg(test)]
mod v10_fuzz_tests;
#[cfg(test)]
mod v10_mcp_rc2_tests;
#[cfg(test)]
mod v11_proof_window_record_slab_tests;
#[cfg(test)]
mod v11_rlfx_shared_lib_tests;
#[cfg(test)]
mod v11_worker_ffi_pthread_tests;
#[cfg(test)]
mod v12_client_protocols_tls_tests;
#[cfg(test)]
mod v12_macos_macho_kqueue_tests;
#[cfg(test)]
mod v12_mcp_paths_lint_tests;
#[cfg(test)]
mod v12_optimizer_bulk_tests;
#[cfg(test)]
mod v12_sqlite_stmt_stdlib_tests;
#[cfg(test)]
mod v12_stdlib_codecs_and_caps_tests;
#[cfg(test)]
mod v12_windows_pe64_wsapoll_tests;
#[cfg(test)]
mod v13_bulk_copy_trap_parity_tests;
#[cfg(test)]
mod v13_bulk_scan_and_cast_copy_tests;
#[cfg(test)]
mod v13_cas_join_membership_tests;
#[cfg(test)]
mod v13_comparison_fusion_tests;
#[cfg(test)]
mod v13_dead_func_tests;
#[cfg(test)]
mod v13_group_by_tests;
#[cfg(test)]
mod v13_inherited_lease_tests;
#[cfg(test)]
mod v13_io_uring_tests;
#[cfg(test)]
mod v13_leaf_inline_tests;
#[cfg(test)]
mod v13_loop_reg_cache_tests;
#[cfg(test)]
mod v13_multicolumn_zonemap_tests;
#[cfg(test)]
mod v13_nohugepage_tests;
#[cfg(test)]
mod v13_rotate_lowering_tests;
#[cfg(test)]
mod v13_sha256_hw_tests;
#[cfg(test)]
mod v13_swar_peephole_tests;
#[cfg(test)]
mod v13_target_cpu_native_tests;
#[cfg(test)]
mod v13_tier2_order_diff_tests;
#[cfg(test)]
mod v13_tile_decode_provider_tests;
#[cfg(test)]
mod v13_uring_acked_bytes_tests;
#[cfg(all(
    test,
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod v13_uring_multishot_tests;
#[cfg(test)]
mod v13_vdso_clock_tests;
#[cfg(test)]
mod v13_verified_program_tests;

#[cfg(test)]
mod tests {
    use crate::bytecode::{
        ArenaDescriptor, ExecPolicy, NodeFrame, Opcode, ProofEntry, ProofRuleKind, RulProgram,
        ScheduleHint, TokenOp, TypeLane, CAP_NET_RING, CAP_NONE,
    };
    use crate::engine::{
        execute_tier0_interpreter, execute_tier1_stencil, execute_tier2_fused,
        execute_tier2_with_zonemap, ArenaZoneMap, ExecError, RuntimeValue,
    };
    use crate::transpiler::{disassemble_rl, SymbolicGraphBuilder};
    use crate::verifier::{verify_program, ValueShape, VerifyErrorKind};

    fn build_canonical_risk_pipeline(elem_count: u32, threshold: f64) -> RulProgram {
        let mut b = SymbolicGraphBuilder::new(CAP_NONE);
        let arena0 = b.add_arena(elem_count, TypeLane::F64X8, false);
        let sched = ScheduleHint::fused_simd(1);

        let _ = b.emit_arena_input("$amounts", arena0, 1, sched);
        let _ = b.emit_const_f64("$threshold", threshold, sched);
        let _ = b.emit_binary_op(
            "$mask",
            Opcode::CmpGt,
            TypeLane::MASKX8,
            "$amounts",
            "$threshold",
            sched,
        );
        let _ = b.emit_binary_op(
            "$squared",
            Opcode::Mul,
            TypeLane::F64X8,
            "$amounts",
            "$amounts",
            sched,
        );
        let _ = b.emit_binary_op(
            "$selected",
            Opcode::SelectZero,
            TypeLane::F64X8,
            "$mask",
            "$squared",
            sched,
        );
        let _ = b.emit_unary_op(
            "$sum",
            Opcode::ReduceSum,
            TypeLane::F64_SCALAR,
            "$selected",
            sched,
        );
        let _ = b.emit_unary_op(
            "$verified_out",
            Opcode::AssertContract,
            TypeLane::F64_SCALAR,
            "$sum",
            sched,
        );
        b.finish("$verified_out").unwrap_or_else(|_| RulProgram {
            capability_mask: CAP_NONE,
            arenas: Vec::new(),
            proofs: Vec::new(),
            nodes: Vec::new(),
            output_node: 0,
            const_data: Vec::new(),
            link_meta: Vec::new(),
            ffi_meta: Vec::new(),
            export_meta: Vec::new(),
        })
    }

    #[test]
    fn test_rl_binary_roundtrip_and_compact_size() {
        let prog = build_canonical_risk_pipeline(1024, 1000.0);
        let bytes = prog.to_rl_bytes();
        // 64B header + 1*16B arena + 0*16B proof + 7*16B nodes = 192 bytes total!
        assert_eq!(bytes.len(), 64 + 16 + 7 * 16);

        let decoded = RulProgram::from_rl_bytes(&bytes);
        assert_eq!(decoded, Ok(prog.clone()));

        let audit_text = disassemble_rl(&prog);
        assert!(audit_text.contains("RUL (.rl) BINARY GRAPH AUDIT"));
        assert!(audit_text.contains("ReduceSum"));
    }

    #[test]
    fn test_linear_verifier_accepts_valid_pipeline() {
        let prog = build_canonical_risk_pipeline(1024, 1000.0);
        let summary = verify_program(&prog);
        assert!(summary.is_ok());
        if let Ok(s) = summary {
            assert_eq!(s.node_count, 7);
            assert_eq!(s.fusion_groups, 1);
            assert_eq!(s.output_shape, ValueShape::Scalar);
            assert!(s.zero_runtime_bounds_checks);
        }
    }

    #[test]
    fn test_verifier_rejects_use_after_consume_affine_token() {
        let sched = ScheduleHint::UNFUSED;
        let prog = RulProgram {
            capability_mask: CAP_NONE,
            arenas: vec![ArenaDescriptor {
                arena_id: 0,
                element_count: 64,
                type_lane: TypeLane::F64X8,
                mutable: true,
                alignment: 64,
                initial_version: 1,
            }],
            proofs: Vec::new(),
            nodes: vec![
                // Node 0: ReadLease Arena 0 at v1 (OK)
                NodeFrame {
                    opcode: Opcode::ArenaInput,
                    type_lane: TypeLane::F64X8,
                    schedule: sched,
                    proof_idx: 0,
                    token_op: TokenOp::read_lease(0, 1),
                    in_a: 0,
                    in_b: 0,
                },
                // Node 1: AffineConsume Arena 0 at v1 -> advances Arena 0 to v2 (OK)
                NodeFrame {
                    opcode: Opcode::ArenaMutate,
                    type_lane: TypeLane::F64X8,
                    schedule: sched,
                    proof_idx: 0,
                    token_op: TokenOp::affine_consume(0, 1),
                    in_a: 0,
                    in_b: 0,
                },
                // Node 2: Attempt to reuse stale Token v1 after consumption -> MUST FAIL!
                NodeFrame {
                    opcode: Opcode::ArenaInput,
                    type_lane: TypeLane::F64X8,
                    schedule: sched,
                    proof_idx: 0,
                    token_op: TokenOp::read_lease(0, 1),
                    in_a: 0,
                    in_b: 0,
                },
            ],
            output_node: 2,
            const_data: Vec::new(),
            link_meta: Vec::new(),
            ffi_meta: Vec::new(),
            export_meta: Vec::new(),
        };

        let res = verify_program(&prog);
        assert!(res.is_err());
        if let Err(diag) = res {
            assert_eq!(diag.node_idx, 2);
            assert_eq!(
                diag.kind,
                VerifyErrorKind::StaleOrConsumedToken {
                    arena_id: 0,
                    provided_version: 1,
                    expected_version: 2,
                }
            );
        }
    }

    #[test]
    fn test_verifier_rejects_shape_mismatch_and_out_of_bounds_proof() {
        let sched = ScheduleHint::UNFUSED;
        // 1. Shape mismatch between Arena(0) len=64 and Arena(1) len=128
        let prog_mismatch = RulProgram {
            capability_mask: CAP_NONE,
            arenas: vec![
                ArenaDescriptor {
                    arena_id: 0,
                    element_count: 64,
                    type_lane: TypeLane::F64X8,
                    mutable: false,
                    alignment: 64,
                    initial_version: 1,
                },
                ArenaDescriptor {
                    arena_id: 1,
                    element_count: 128,
                    type_lane: TypeLane::F64X8,
                    mutable: false,
                    alignment: 64,
                    initial_version: 1,
                },
            ],
            proofs: Vec::new(),
            nodes: vec![
                NodeFrame {
                    opcode: Opcode::ArenaInput,
                    type_lane: TypeLane::F64X8,
                    schedule: sched,
                    proof_idx: 0,
                    token_op: TokenOp::read_lease(0, 1),
                    in_a: 0,
                    in_b: 0,
                },
                NodeFrame {
                    opcode: Opcode::ArenaInput,
                    type_lane: TypeLane::F64X8,
                    schedule: sched,
                    proof_idx: 0,
                    token_op: TokenOp::read_lease(1, 1),
                    in_a: 1,
                    in_b: 0,
                },
                NodeFrame {
                    opcode: Opcode::Add,
                    type_lane: TypeLane::F64X8,
                    schedule: sched,
                    proof_idx: 0,
                    token_op: TokenOp::PURE,
                    in_a: 0,
                    in_b: 1,
                },
            ],
            output_node: 2,
            const_data: Vec::new(),
            link_meta: Vec::new(),
            ffi_meta: Vec::new(),
            export_meta: Vec::new(),
        };
        let res = verify_program(&prog_mismatch);
        assert!(matches!(
            res,
            Err(d) if d.node_idx == 2 && matches!(d.kind, VerifyErrorKind::ShapeMismatch { .. })
        ));

        // 2. Out-of-bounds ArenaSlice proof (bound_hi = 100 > arena_len = 64)
        let prog_bad_proof = RulProgram {
            capability_mask: CAP_NONE,
            arenas: vec![ArenaDescriptor {
                arena_id: 0,
                element_count: 64,
                type_lane: TypeLane::F64X8,
                mutable: false,
                alignment: 64,
                initial_version: 1,
            }],
            proofs: vec![ProofEntry {
                rule_kind: ProofRuleKind::SliceBounds,
                target_arena: 0,
                bound_lo: 0,
                bound_hi: 100,
                witness_node: 0,
            }],
            nodes: vec![
                NodeFrame {
                    opcode: Opcode::ArenaInput,
                    type_lane: TypeLane::F64X8,
                    schedule: sched,
                    proof_idx: 0,
                    token_op: TokenOp::read_lease(0, 1),
                    in_a: 0,
                    in_b: 0,
                },
                NodeFrame {
                    opcode: Opcode::ArenaSlice,
                    type_lane: TypeLane::F64X8,
                    schedule: sched,
                    proof_idx: 1,
                    token_op: TokenOp::PURE,
                    in_a: 0,
                    in_b: 0,
                },
            ],
            output_node: 1,
            const_data: Vec::new(),
            link_meta: Vec::new(),
            ffi_meta: Vec::new(),
            export_meta: Vec::new(),
        };
        let res_proof = verify_program(&prog_bad_proof);
        assert!(matches!(
            res_proof,
            Err(d) if d.node_idx == 1 && matches!(d.kind, VerifyErrorKind::InvalidRefinementProof { .. })
        ));
    }

    #[test]
    fn test_verifier_rejects_unauthorized_capability() {
        let sched = ScheduleHint::UNFUSED;
        let prog = RulProgram {
            capability_mask: CAP_NONE, // Network capability NOT granted!
            arenas: Vec::new(),
            proofs: Vec::new(),
            nodes: vec![
                NodeFrame::const_f64(42.0, sched),
                NodeFrame {
                    opcode: Opcode::RingEnqueue,
                    type_lane: TypeLane::F64_SCALAR,
                    schedule: sched,
                    proof_idx: 0,
                    token_op: TokenOp::PURE,
                    in_a: 0,
                    in_b: 0,
                },
            ],
            output_node: 1,
            const_data: Vec::new(),
            link_meta: Vec::new(),
            ffi_meta: Vec::new(),
            export_meta: Vec::new(),
        };
        let res = verify_program(&prog);
        assert_eq!(
            res.err().map(|d| d.kind),
            Some(VerifyErrorKind::CapabilityViolation {
                required: CAP_NET_RING,
                granted: CAP_NONE,
            })
        );
    }

    #[test]
    fn test_differential_equivalence_tier0_vs_tier2_fused() {
        let data: Vec<f64> = (0..1024).map(|i| f64::from(i) * 2.5).collect();
        let prog = build_canonical_risk_pipeline(1024, 1000.0);

        let rep0 = execute_tier0_interpreter(&prog, &[&data]);
        let rep1 = execute_tier1_stencil(&prog, &[&data]);
        let rep2 = execute_tier2_fused(&prog, &[&data]);
        assert!(rep0.is_ok());
        assert!(rep1.is_ok());
        assert!(rep2.is_ok());

        if let (Ok(r0), Ok(r1), Ok(r2)) = (rep0, rep1, rep2) {
            assert_eq!(r0.output, r1.output);
            assert_eq!(r0.output, r2.output);
            // Tier 2 Fused Kernel must allocate ZERO intermediate heap bytes!
            assert_eq!(r2.telemetry.intermediate_bytes_allocated, 0);
            assert!(r0.telemetry.intermediate_bytes_allocated > 0);
        }

        // Verify AssertContract catches NaN values in input.
        let mut bad_data = data;
        if let Some(first) = bad_data.first_mut() {
            *first = f64::INFINITY;
        }
        let err_rep = execute_tier2_fused(&prog, &[&bad_data]);
        assert!(matches!(
            err_rep,
            Err(ExecError::ContractAssertionFailed { .. })
        ));
    }

    #[test]
    fn test_adversarial_cases_a_b_c_d() {
        let elem_count = 100_000_u32;
        let col_a: Vec<f64> = (0..elem_count).map(|i| f64::from(i % 2000) + 1.0).collect();

        // =========================================================================
        // CASE A: P02 with `$rate` (0.15) declared BEFORE `$thr` (500.0)
        // Verifies that Tier 2 traces exact `(in_a, in_b)` SSA operand edges rather
        // than guessing the first `ConstF64` in the node array.
        // =========================================================================
        {
            let mut b = SymbolicGraphBuilder::new(CAP_NONE);
            let a0 = b.add_arena(elem_count, TypeLane::F64X8, false);
            let s = ScheduleHint::fused_simd(1);
            assert!(b.emit_arena_input("$a", a0, 1, s).is_ok());
            // Declare $rate BEFORE $thr!
            assert!(b.emit_const_f64("$rate", 0.15, s).is_ok());
            assert!(b.emit_const_f64("$thr", 500.0, s).is_ok());
            assert!(b
                .emit_binary_op("$m", Opcode::CmpGt, TypeLane::MASKX8, "$a", "$thr", s)
                .is_ok());
            assert!(b
                .emit_binary_op("$tax", Opcode::Mul, TypeLane::F64X8, "$a", "$rate", s)
                .is_ok());
            assert!(b
                .emit_binary_op("$sel", Opcode::SelectZero, TypeLane::F64X8, "$m", "$tax", s)
                .is_ok());
            assert!(b
                .emit_unary_op("$sum", Opcode::ReduceSum, TypeLane::F64_SCALAR, "$sel", s)
                .is_ok());
            let prog = b.finish("$sum");
            assert!(prog.is_ok());
            if let Ok(p) = prog {
                let r0 = execute_tier0_interpreter(&p, &[&col_a]);
                let r2 = execute_tier2_fused(&p, &[&col_a]);
                assert!(r0.is_ok() && r2.is_ok());
                if let (Ok(rep0), Ok(rep2)) = (r0, r2) {
                    let (RuntimeValue::Scalar(v0), RuntimeValue::Scalar(v2)) =
                        (rep0.output, rep2.output)
                    else {
                        return;
                    };
                    assert!((v0 - v2).abs() < 1e-5);
                    assert!(
                        (v2 - 14_068_125.0).abs() < 1e-5,
                        "Case A: Tier 2 must match 14,068,125.0 even when $rate precedes $thr"
                    );
                }
            }
        }

        // =========================================================================
        // CASE B: Dead `Mul($a, $a)` node in the graph while `SelectZero` selects `$a`
        // Verifies backward liveness reachability from `output_node`.
        // =========================================================================
        {
            let mut b = SymbolicGraphBuilder::new(CAP_NONE);
            let a0 = b.add_arena(elem_count, TypeLane::F64X8, false);
            let s = ScheduleHint::fused_simd(1);
            assert!(b.emit_arena_input("$a", a0, 1, s).is_ok());
            assert!(b.emit_const_f64("$thr", 1000.0, s).is_ok());
            assert!(b
                .emit_binary_op("$m", Opcode::CmpGt, TypeLane::MASKX8, "$a", "$thr", s)
                .is_ok());
            // Dead node: $dead_sq = $a * $a (never referenced by $sel!)
            assert!(b
                .emit_binary_op("$dead_sq", Opcode::Mul, TypeLane::F64X8, "$a", "$a", s)
                .is_ok());
            assert!(b
                .emit_binary_op("$sel", Opcode::SelectZero, TypeLane::F64X8, "$m", "$a", s)
                .is_ok());
            assert!(b
                .emit_unary_op("$sum", Opcode::ReduceSum, TypeLane::F64_SCALAR, "$sel", s)
                .is_ok());
            let prog = b.finish("$sum");
            assert!(prog.is_ok());
            if let Ok(p) = prog {
                let r0 = execute_tier0_interpreter(&p, &[&col_a]);
                let r2 = execute_tier2_fused(&p, &[&col_a]);
                assert!(r0.is_ok() && r2.is_ok());
                if let (Ok(rep0), Ok(rep2)) = (r0, r2) {
                    assert_eq!(rep0.output, rep2.output);
                    assert_eq!(
                        rep2.output,
                        RuntimeValue::Scalar(75_025_000.0),
                        "Case B: Dead Mul($a, $a) node must not corrupt Identity SelectZero"
                    );
                }
            }
        }

        // =========================================================================
        // CASE C: Real `Gather` semantics (idx = 0.0 -> 1.0e5; idx = 1e9 -> Error)
        // + Static Verifier check on `ProofEntry.witness_node == frame.in_b`
        // =========================================================================
        {
            let mut b = SymbolicGraphBuilder::new(CAP_NONE);
            let a0 = b.add_arena(elem_count, TypeLane::F64X8, false);
            let a1 = b.add_arena(elem_count, TypeLane::F64X8, false);
            let p_gather = b.add_proof(ProofEntry {
                rule_kind: ProofRuleKind::GatherIndexInBounds,
                target_arena: 0,
                bound_lo: 0,
                bound_hi: elem_count,
                witness_node: 1,
            });
            let s = ScheduleHint::UNFUSED;
            assert!(b.emit_arena_input("$target", a0, 1, s).is_ok());
            assert!(b.emit_arena_input("$idx", a1, 1, s).is_ok());
            assert!(b
                .emit_gather("$gathered", "$target", "$idx", p_gather, s)
                .is_ok());
            assert!(b
                .emit_unary_op(
                    "$sum",
                    Opcode::ReduceSum,
                    TypeLane::F64_SCALAR,
                    "$gathered",
                    s
                )
                .is_ok());
            let prog = b.finish("$sum");
            assert!(prog.is_ok());
            if let Ok(p) = prog {
                // 1) All indices = 0.0 -> col_a[0] == 1.0 -> sum across 100,000 elements == 100,000.0
                let zeros = vec![0.0_f64; elem_count as usize];
                let r_ok = execute_tier2_fused(&p, &[&col_a, &zeros]);
                assert!(r_ok.is_ok());
                if let Ok(rep) = r_ok {
                    assert_eq!(rep.output, RuntimeValue::Scalar(100_000.0));
                }

                // 2) Out-of-bounds index = 1e9 -> MUST fail with GatherIndexOutOfBounds!
                let oob_indices = vec![1.0e9_f64; elem_count as usize];
                let r_oob = execute_tier2_fused(&p, &[&col_a, &oob_indices]);
                assert!(matches!(
                    r_oob,
                    Err(ExecError::GatherIndexOutOfBounds { .. })
                ));
            }
        }

        // =========================================================================
        // CASE D: ProofEntry targeting Arena(0) (len 100k) used to slice Arena(1) (len 10)
        // Verifies that `verify_program` rejects forged cross-arena proofs in O(N).
        // =========================================================================
        {
            let s = ScheduleHint::UNFUSED;
            let prog_forged = RulProgram {
                capability_mask: CAP_NONE,
                arenas: vec![
                    ArenaDescriptor {
                        arena_id: 0,
                        element_count: 100_000,
                        type_lane: TypeLane::F64X8,
                        mutable: false,
                        alignment: 64,
                        initial_version: 1,
                    },
                    ArenaDescriptor {
                        arena_id: 1,
                        element_count: 10,
                        type_lane: TypeLane::F64X8,
                        mutable: false,
                        alignment: 64,
                        initial_version: 1,
                    },
                ],
                proofs: vec![ProofEntry {
                    rule_kind: ProofRuleKind::SliceBounds,
                    target_arena: 0, // Proof claims Arena 0 (len 100,000)
                    bound_lo: 0,
                    bound_hi: 50_000,
                    witness_node: 0,
                }],
                nodes: vec![
                    // Node 0: Read Arena 1 (len 10)
                    NodeFrame {
                        opcode: Opcode::ArenaInput,
                        type_lane: TypeLane::F64X8,
                        schedule: s,
                        proof_idx: 0,
                        token_op: TokenOp::read_lease(1, 1),
                        in_a: 1,
                        in_b: 0,
                    },
                    // Node 1: Slice Node 0 (Arena 1) using Proof 1 (which targets Arena 0!)
                    NodeFrame {
                        opcode: Opcode::ArenaSlice,
                        type_lane: TypeLane::F64X8,
                        schedule: s,
                        proof_idx: 1,
                        token_op: TokenOp::PURE,
                        in_a: 0,
                        in_b: 0,
                    },
                ],
                output_node: 1,
                const_data: Vec::new(),
                link_meta: Vec::new(),
                ffi_meta: Vec::new(),
                export_meta: Vec::new(),
            };

            let res = verify_program(&prog_forged);
            assert!(matches!(
                res,
                Err(diag) if diag.node_idx == 1 && diag.kind == VerifyErrorKind::ProofTargetArenaMismatch {
                    proof_target: 0,
                    actual_arena: Some(1),
                }
            ));
        }
    }

    #[test]
    fn test_multicore_and_zonemap_acceleration() {
        let elem_count = 65_536_u32;
        // Partitioned dataset: only the final 4,096 elements exceed threshold 1000.0
        let col_a: Vec<f64> = (0..elem_count)
            .map(|i| if i >= 61_440 { 1500.0 } else { 250.0 })
            .collect();

        let mut b = SymbolicGraphBuilder::new(CAP_NONE);
        let a0 = b.add_arena(elem_count, TypeLane::F64X8, false);
        let s = ScheduleHint {
            fusion_group: 1,
            policy: ExecPolicy::MultiCore,
        };
        assert!(b.emit_arena_input("$a", a0, 1, s).is_ok());
        assert!(b.emit_const_f64("$thr", 1000.0, s).is_ok());
        assert!(b
            .emit_binary_op("$m", Opcode::CmpGt, TypeLane::MASKX8, "$a", "$thr", s)
            .is_ok());
        assert!(b
            .emit_binary_op("$sq", Opcode::Mul, TypeLane::F64X8, "$a", "$a", s)
            .is_ok());
        assert!(b
            .emit_binary_op("$sel", Opcode::SelectZero, TypeLane::F64X8, "$m", "$sq", s)
            .is_ok());
        assert!(b
            .emit_unary_op("$sum", Opcode::ReduceSum, TypeLane::F64_SCALAR, "$sel", s)
            .is_ok());
        let prog = b.finish("$sum");
        assert!(prog.is_ok());

        if let Ok(p) = prog {
            let zmap = ArenaZoneMap::build(&col_a);
            let r0 = execute_tier0_interpreter(&p, &[&col_a]);
            let r_mc = execute_tier2_fused(&p, &[&col_a]);
            let r_zm = execute_tier2_with_zonemap(&p, &[&col_a], Some(&zmap));

            assert!(r0.is_ok() && r_mc.is_ok() && r_zm.is_ok());
            if let (Ok(rep0), Ok(rep_mc), Ok(rep_zm)) = (r0, r_mc, r_zm) {
                assert_eq!(rep0.output, rep_mc.output);
                assert_eq!(rep0.output, rep_zm.output);
                assert_eq!(rep_zm.telemetry.intermediate_bytes_allocated, 0);
            }
        }
    }

    #[test]
    fn test_10_pipeline_suite_and_rl_file_roundtrip() {
        let reports = crate::suite10::run_10_pipeline_suite(2048);
        assert!(reports.is_ok());
        if let Ok(list) = reports {
            assert_eq!(list.len(), 10);
            for r in &list {
                assert!(r.tiers_matched);
            }
        }

        let prog = build_canonical_risk_pipeline(1024, 1000.0);
        let tmp_path = std::env::temp_dir().join("rul_test_pipeline.rl");
        let written = crate::suite10::save_rl_file(&tmp_path, &prog);
        assert_eq!(written.ok(), Some(192));

        let loaded = crate::suite10::load_rl_file(&tmp_path);
        assert_eq!(loaded.ok(), Some(prog));
        let _ = std::fs::remove_file(&tmp_path);
    }

    #[test]
    fn test_rul_symbolic_roundtrip_and_shorthand_assembly() {
        let prog = build_canonical_risk_pipeline(1024, 1000.0);
        let rul_text = crate::transpiler::program_to_rul(&prog);
        assert!(rul_text.contains("ArenaInput"));
        assert!(rul_text.contains("ReduceSum"));

        let reassembled = crate::transpiler::assemble_rul(&rul_text);
        assert_eq!(reassembled, Ok(prog.clone()));

        // Verify concise AI shorthand syntax (.rul without verbose defaults) produces the exact same binary!
        let shorthand = "\
            # Concise AI Agent .rul program
            arena 0 len=1024 lane=f64x8
            node $amounts = ArenaInput f64x8 a=0
            node $threshold = ConstF64 f64x1 const=1000.0
            node $mask = CmpGt maskx8 a=$amounts b=$threshold
            node $squared = Mul f64x8 a=$amounts b=$amounts
            node $selected = SelectZero f64x8 a=$mask b=$squared
            node $sum = ReduceSum f64x1 a=$selected
            node $out = AssertContract f64x1 a=$sum
            output $out
        ";
        let short_prog = crate::transpiler::assemble_rul(shorthand);
        assert_eq!(short_prog, Ok(prog));
    }

    #[test]
    fn test_aot_standalone_elf64_zero_runtime_execution() {
        let data: Vec<f64> = (0..1024).map(|i| f64::from(i) * 2.5).collect();
        let prog = build_canonical_risk_pipeline(1024, 1000.0);

        let exe_path = std::env::temp_dir().join("rul_test_aot_risk_bin");
        let data_path = std::env::temp_dir().join("rul_test_aot_risk_data.bin");

        let report = crate::aot::compile_rl_to_executable(&prog, &exe_path);
        assert!(report.is_ok());
        if let Ok(rep) = report {
            assert!(rep.simd_vectorized);
            if cfg!(target_arch = "x86_64") {
                assert!(rep.avx2_vectorized);
            }
            if crate::aot::AotTarget::host().is_macho() {
                assert!(rep.elf_bytes > 16_384 && rep.elf_bytes < 65_536);
            } else if crate::aot::AotTarget::host().is_pe() {
                assert!(rep.elf_bytes >= 2048 && rep.elf_bytes < 65_536);
            } else {
                assert!(rep.elf_bytes > 120 && rep.elf_bytes < 2048);
            }
        }

        assert!(crate::aot::write_arena_data_file(&data_path, &[&data]).is_ok());
        let aot_val = crate::aot::run_compiled_executable(&exe_path, &data_path);
        let tier2_rep = execute_tier2_fused(&prog, &[&data]);
        assert!(
            aot_val.is_ok(),
            "AOT execution failed with: {:?}",
            aot_val.as_ref().err()
        );
        assert!(tier2_rep.is_ok());
        if let (Ok(aot_out), Ok(t2)) = (aot_val, tier2_rep) {
            assert_eq!(RuntimeValue::Scalar(aot_out), t2.output);
        }

        // Verify standalone ELF binary enforces AssertContract on NaN/Infinity without a runtime!
        let mut bad_data = data;
        if let Some(first) = bad_data.first_mut() {
            *first = f64::INFINITY;
        }
        assert!(crate::aot::write_arena_data_file(&data_path, &[&bad_data]).is_ok());
        let bad_res = crate::aot::run_compiled_executable(&exe_path, &data_path);
        assert!(matches!(
            bad_res,
            Err(crate::aot::AotError::ContractAssertionFailed)
        ));

        let _ = std::fs::remove_file(&exe_path);
        let _ = std::fs::remove_file(&data_path);
    }

    /// Release compile-latency gate for the standalone columnar ELF64 pipeline (split out of the
    /// default suite so shared-host load spikes never cause wall-clock flakes in `cargo test`).
    #[test]
    #[ignore = "release compile-latency benchmark gate (run with --release -- --ignored --nocapture --test-threads=1)"]
    fn test_aot_standalone_elf64_compile_latency_gate() -> Result<(), String> {
        const RUNS: usize = 5;
        let prog = build_canonical_risk_pipeline(1024, 1000.0);
        let exe_path = std::env::temp_dir().join(format!(
            "rul_test_aot_risk_bin_latency_gate_{}",
            std::process::id()
        ));

        // Warm up once before timing.
        let warm_res = crate::aot::compile_rl_to_executable(&prog, &exe_path);
        let _ = std::fs::remove_file(&exe_path);
        warm_res.map_err(|e| format!("warmup compile failed: {e}"))?;

        let mut samples_ns = [0u64; RUNS];
        let mut elf_bytes = 0usize;
        for slot in &mut samples_ns {
            let res = crate::aot::compile_rl_to_executable(&prog, &exe_path);
            let _ = std::fs::remove_file(&exe_path);
            let rep = res.map_err(|e| format!("compile failed: {e}"))?;
            *slot = rep.total_compile_ns;
            elf_bytes = rep.elf_bytes;
        }
        samples_ns.sort_unstable();
        let min_ns = samples_ns.first().copied().unwrap_or(u64::MAX);
        let med_ns = samples_ns.get(RUNS / 2).copied().unwrap_or(u64::MAX);

        println!(
            "[AOT Standalone ELF64 Compile Latency Gate] runs={RUNS}: median={med_ns} ns ({:.2} us), min={min_ns} ns, elf_bytes={elf_bytes}",
            (med_ns as f64) / 1000.0
        );
        assert!(
            med_ns < 5_000_000,
            "standalone ELF64 median compile latency {med_ns} ns (min={min_ns} ns) exceeded 5 ms ceiling"
        );
        Ok(())
    }

    #[test]
    fn test_aot_avx2_256bit_ymm_and_multi_arena_execution() {
        // Odd element count (1,027 = 256 * 4 + 3) exercises BOTH the 256-bit AVX2 YMM vector loop
        // AND the 3-element scalar tail cleanup across 2 simultaneous columnar Arenas!
        let elem_count = 1027_u32;
        let col_a: Vec<f64> = (0..elem_count)
            .map(|i| f64::from(i) * 1.25 + 10.0)
            .collect();
        let col_b: Vec<f64> = (0..elem_count).map(|i| f64::from(i % 50) * 0.5).collect();

        let mut b = SymbolicGraphBuilder::new(CAP_NONE);
        let a0 = b.add_arena(elem_count, TypeLane::F64X8, false);
        let a1 = b.add_arena(elem_count, TypeLane::F64X8, false);
        let s = ScheduleHint::fused_simd(1);
        assert!(b.emit_arena_input("$a", a0, 1, s).is_ok());
        assert!(b.emit_arena_input("$b", a1, 1, s).is_ok());
        assert!(b.emit_const_f64("$thr", 400.0, s).is_ok());
        assert!(b
            .emit_binary_op("$diff", Opcode::Sub, TypeLane::F64X8, "$a", "$b", s)
            .is_ok());
        assert!(b
            .emit_binary_op("$mask", Opcode::CmpGt, TypeLane::MASKX8, "$diff", "$thr", s)
            .is_ok());
        assert!(b
            .emit_binary_op("$prod", Opcode::Mul, TypeLane::F64X8, "$diff", "$b", s)
            .is_ok());
        assert!(b
            .emit_binary_op(
                "$sel",
                Opcode::SelectZero,
                TypeLane::F64X8,
                "$mask",
                "$prod",
                s
            )
            .is_ok());
        assert!(b
            .emit_unary_op("$sum", Opcode::ReduceSum, TypeLane::F64_SCALAR, "$sel", s)
            .is_ok());
        let prog = b.finish("$sum");
        assert!(prog.is_ok());

        if let Ok(p) = prog {
            let exe_path = std::env::temp_dir().join("rul_test_aot_avx2_multi_arena_bin");
            let data_path = std::env::temp_dir().join("rul_test_aot_avx2_multi_arena.bin");

            let rep = crate::aot::compile_rl_to_executable(&p, &exe_path);
            assert!(rep.is_ok());
            if let Ok(r) = rep {
                assert!(r.simd_vectorized);
                if cfg!(target_arch = "x86_64") {
                    assert!(r.avx2_vectorized);
                }
            }

            assert!(crate::aot::write_arena_data_file(&data_path, &[&col_a, &col_b]).is_ok());
            let aot_out = crate::aot::run_compiled_executable(&exe_path, &data_path);
            let tier0_out = execute_tier0_interpreter(&p, &[&col_a, &col_b]);
            assert!(aot_out.is_ok() && tier0_out.is_ok());
            if let (Ok(v_aot), Ok(r0)) = (aot_out, tier0_out) {
                let RuntimeValue::Scalar(v0) = r0.output else {
                    return;
                };
                assert!(
                    (v_aot - v0).abs() < 1e-6,
                    "AVX2 Multi-Arena AOT mismatch: aot={v_aot}, tier0={v0}"
                );
            }

            let _ = std::fs::remove_file(&exe_path);
            let _ = std::fs::remove_file(&data_path);
        }
    }

    #[test]
    fn test_autotune_schedule_and_in_memory_mcp_server() {
        let data: Vec<f64> = (0..4096).map(|i| f64::from(i) * 1.5).collect();
        let mut prog = build_canonical_risk_pipeline(4096, 1000.0);
        let zmap = ArenaZoneMap::build(&data);

        let tune_res = crate::engine::autotune_schedule(&mut prog, &[&data], Some(&zmap));
        assert!(tune_res.is_ok());
        if let Ok(rep) = tune_res {
            assert_eq!(rep.candidates.len(), 4);
            assert_eq!(rep.best_telemetry.intermediate_bytes_allocated, 0);
            for node in &prog.nodes {
                assert_eq!(node.schedule, rep.best_schedule);
            }
        }

        // Verify MCP JSON-RPC 2.0 protocol & all 4 tools in-memory
        let server = crate::mcp::RulMcpServer::new();
        let init_resp =
            server.handle_line(r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}"#);
        assert!(init_resp.contains(r#""name":"rul-mcp""#));

        let list_resp = server.handle_line(r#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#);
        assert!(list_resp.contains("rul_assemble_and_verify"));
        assert!(list_resp.contains("rul_test_differential"));
        assert!(list_resp.contains("rul_autotune_schedule"));
        assert!(list_resp.contains("rul_compile_standalone"));

        let verify_req = r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"rul_assemble_and_verify","arguments":{"rul_source":"arena 0 len=1024 lane=f64x8\nnode $a = ArenaInput f64x8 a=0\nnode $s = ReduceSum f64x1 a=$a\noutput $s"}}}"#;
        let verify_resp = server.handle_line(verify_req);
        assert!(verify_resp.contains("STATUS: VERIFIED_OK"));
        assert!(verify_resp.contains(r#""isError":false"#));

        let diff_req = r#"{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"rul_test_differential","arguments":{"rul_source":"arena 0 len=512 lane=f64x8\nnode $a = ArenaInput f64x8 a=0\nnode $s = ReduceSum f64x1 a=$a\noutput $s","sample_size":512}}}"#;
        let diff_resp = server.handle_line(diff_req);
        assert!(diff_resp.contains("STATUS: DIFFERENTIAL_EQUIVALENCE_PASS"));
        assert!(diff_resp.contains("DATA_SOURCE: SYNTHETIC_PATTERN"));

        let tune_req = r#"{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"rul_autotune_schedule","arguments":{"rul_source":"arena 0 len=1024 lane=f64x8\nnode $a = ArenaInput f64x8 a=0\nnode $s = ReduceSum f64x1 a=$a\noutput $s","sample_size":1024}}}"#;
        let tune_resp = server.handle_line(tune_req);
        assert!(tune_resp.contains("STATUS: AUTOTUNE_COMPLETE"));
        assert!(tune_resp.contains("DATA_SOURCE: SYNTHETIC_PATTERN"));
        assert!(tune_resp.contains("OPTIMIZED_RUL"));

        let tmp_elf = std::env::temp_dir().join("rul_mcp_test_out.elf");
        let tmp_elf_json = tmp_elf.display().to_string().replace('\\', "\\\\");
        let compile_req = format!(
            r#"{{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{{"name":"rul_compile_standalone","arguments":{{"rul_source":"arena 0 len=1024 lane=f64x8\nnode $a = ArenaInput f64x8 a=0\nnode $s = ReduceSum f64x1 a=$a\noutput $s","output_path":"{tmp_elf_json}"}}}}}}"#,
        );
        let compile_resp = server.handle_line(&compile_req);
        assert!(compile_resp.contains("STATUS: AOT_ELF64_COMPILED"));
        let _ = std::fs::remove_file(&tmp_elf);

        let cas_req = r#"{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"rul_cas_intrinsics","arguments":{}}}"#;
        let cas_resp = server.handle_line(cas_req);
        assert!(cas_resp.contains("STATUS: RUL_CAS_INTRINSICS_CATALOG"));
        assert!(cas_resp.contains("std::hash_join_sum_i64"));
    }

    #[test]
    fn test_cas_content_addressed_intrinsics_and_multi_type_ops() {
        use crate::cas::{
            builtin_intrinsics, exec_group_by_bucket_sum_i64, exec_hash_join_sum_i64,
            exec_simd_scan_count_byte_u8, exec_sort_i64_asc, lookup_intrinsic_by_hash,
            lookup_intrinsic_by_name, CasHash, IntrinsicKind, RulCasStore,
        };

        assert_eq!(builtin_intrinsics().len(), 11);
        let join_desc = lookup_intrinsic_by_name("std::hash_join_sum_i64");
        assert!(join_desc.is_some());
        if let Some(d) = join_desc {
            assert_eq!(d.kind, IntrinsicKind::HashJoinSumI64);
            assert_eq!(lookup_intrinsic_by_hash(d.hash), Some(d));
        }

        // 1. I64 Sort
        let unsorted = [42_i64, -7, 100, 0, 19];
        assert_eq!(exec_sort_i64_asc(&unsorted), vec![-7, 0, 19, 42, 100]);

        // 2. I64 HashJoinSum
        let keys_l = [101_i64, 202, 303, 101];
        let vals_l = [50_i64, 75, 120, 25]; // key 101 -> 75, key 202 -> 75, key 303 -> 120
        let keys_r = [101_i64, 303, 999]; // matches 101 (75) + 303 (120) = 195
        assert_eq!(exec_hash_join_sum_i64(&keys_l, &vals_l, &keys_r), 195);

        // 3. I64 GroupByBucketSum
        let g_keys = [0_i64, 1, 2, 3, 4, 5];
        let g_vals = [10_i64, 20, 30, 40, 50, 60];
        // Bucket 0 (keys 0, 3) = 50; Bucket 1 (keys 1, 4) = 70; Bucket 2 (keys 2, 5) = 90
        assert_eq!(
            exec_group_by_bucket_sum_i64(&g_keys, &g_vals, 3),
            vec![50, 70, 90]
        );

        // 4. U8 Byte-Stream SIMD Scan & FNV-1a Hash
        let json_payload = br#"{"id":1,"amt":100},{"id":2,"amt":250},{"id":3,"amt":500}"#;
        assert_eq!(exec_simd_scan_count_byte_u8(json_payload, b':'), 6);
        let h1 = CasHash::from_bytes(json_payload);
        let h2 = CasHash::from_bytes(json_payload);
        assert_eq!(h1, h2);

        // 5. Verified .rl Content-Addressed Store admission
        let mut store = RulCasStore::new();
        let prog = build_canonical_risk_pipeline(1024, 1000.0);
        let inserted = store.insert_verified(prog.clone());
        assert!(inserted.is_ok());
        if let Ok(hash) = inserted {
            assert_eq!(store.len(), 1);
            assert_eq!(store.get(hash).map(|e| &e.program), Some(&prog));
        }
    }

    #[test]
    fn test_ffi_embed_bridge_zero_panic_execution() {
        use crate::ffi::{
            rul_embed_autotune_1col, rul_embed_compile_elf64_to_buffer, rul_embed_exec_tier2_1col,
            rul_embed_verify_bytes, RUL_ERR_FORMAT, RUL_OK,
        };

        let prog = build_canonical_risk_pipeline(1024, 1000.0);
        let rl_bytes = prog.to_rl_bytes();
        let data: Vec<f64> = (0..1024).map(|i| f64::from(i) * 2.5).collect();

        let ver = rul_embed_verify_bytes(&rl_bytes);
        assert_eq!(ver.status, RUL_OK);
        assert_eq!(ver.node_count_or_err_idx, 7);
        assert_eq!(ver.zero_runtime_bounds_checks, 1);

        let bad_ver = rul_embed_verify_bytes(&[0x00, 0x01, 0x02]);
        assert_eq!(bad_ver.status, RUL_ERR_FORMAT);

        let exec_res = rul_embed_exec_tier2_1col(&rl_bytes, &data);
        assert_eq!(exec_res.status, RUL_OK);
        assert_eq!(exec_res.intermediate_bytes, 0);
        assert!(exec_res.scalar_output > 0.0);

        let mut tuned_buf = vec![0u8; rl_bytes.len()];
        let tune_res = rul_embed_autotune_1col(&rl_bytes, &data, &mut tuned_buf);
        assert_eq!(tune_res.status, RUL_OK);
        assert!((tune_res.scalar_output - exec_res.scalar_output).abs() < 1e-6);

        let mut elf_buf = vec![0u8; 65536];
        let aot_res = rul_embed_compile_elf64_to_buffer(&rl_bytes, &mut elf_buf);
        assert_eq!(aot_res.status, RUL_OK);
        assert!(aot_res.elf_bytes > 120);
        let expected_magic: &[u8] = if crate::aot::AotTarget::host().is_macho() {
            &0xFEED_FACF_u32.to_le_bytes()
        } else if crate::aot::AotTarget::host().is_pe() {
            b"MZ"
        } else {
            &[0x7F, b'E', b'L', b'F']
        };
        assert!(elf_buf.starts_with(expected_magic));
    }

    #[test]
    fn test_new_opcodes_div_min_max_cmplt_cmpeq_all_tiers_and_aot() -> Result<(), String> {
        // Odd length (1,027 = 256 * 4 + 3) exercises both AVX2 256-bit YMM vectors and SSE2 scalar tail
        let rul_src = "\
            arena 0 len=1027 lane=f64x8
            arena 1 len=1027 lane=f64x8
            node $a = ArenaInput f64x8 a=0
            node $b = ArenaInput f64x8 a=1
            node $c2 = ConstF64 f64x1 const=2.0
            node $c50 = ConstF64 f64x1 const=50.0
            node $quot = Div f64x8 a=$a b=$c2
            node $mn = Min f64x8 a=$quot b=$b
            node $mx = Max f64x8 a=$mn b=$c2
            node $lt = CmpLt maskx8 a=$mx b=$c50
            node $sel1 = SelectZero f64x8 a=$lt b=$mx
            node $eq = CmpEq maskx8 a=$b b=$c2
            node $bonus = SelectZero f64x8 a=$eq b=$c50
            node $comb = Add f64x8 a=$sel1 b=$bonus
            node $sum = ReduceSum f64x1 a=$comb
            output $sum
        ";
        let p = crate::transpiler::assemble_rul(rul_src).map_err(|e| e.to_string())?;

        // Verify lossless .rul roundtrip for all 5 new opcodes
        let decompiled = crate::transpiler::program_to_rul(&p);
        assert!(decompiled.contains("Div"));
        assert!(decompiled.contains("Min"));
        assert!(decompiled.contains("Max"));
        assert!(decompiled.contains("CmpLt"));
        assert!(decompiled.contains("CmpEq"));
        assert_eq!(crate::transpiler::assemble_rul(&decompiled), Ok(p.clone()));

        let col_a: Vec<f64> = (0..1027_u32).map(|i| f64::from(i % 120) + 1.0).collect();
        let col_b: Vec<f64> = (0..1027_u32).map(|i| f64::from(i % 40) + 0.5).collect();

        let rep0 = execute_tier0_interpreter(&p, &[&col_a, &col_b]).map_err(|e| e.to_string())?;
        let rep1 = execute_tier1_stencil(&p, &[&col_a, &col_b]).map_err(|e| e.to_string())?;
        let rep2 = execute_tier2_fused(&p, &[&col_a, &col_b]).map_err(|e| e.to_string())?;
        assert_eq!(rep0.output, rep1.output);
        assert_eq!(rep0.output, rep2.output);
        assert_eq!(rep2.telemetry.intermediate_bytes_allocated, 0);

        // Verify standalone Linux x86_64 AVX2 ELF64 AOT binary matches Tier 0
        let exe_path = std::env::temp_dir().join("rul_test_new_opcodes_aot_bin");
        let data_path = std::env::temp_dir().join("rul_test_new_opcodes_aot_data.bin");
        crate::aot::compile_rl_to_executable(&p, &exe_path).map_err(|e| e.to_string())?;
        crate::aot::write_arena_data_file(&data_path, &[&col_a, &col_b])
            .map_err(|e| e.to_string())?;
        let v_aot = crate::aot::run_compiled_executable(&exe_path, &data_path)
            .map_err(|e| e.to_string())?;
        let RuntimeValue::Scalar(v0) = rep0.output else {
            return Err("expected scalar output from Tier 0".to_owned());
        };
        assert!(
            (v_aot - v0).abs() < 1e-6,
            "New opcodes AOT mismatch: aot={v_aot}, tier0={v0}"
        );
        let _ = std::fs::remove_file(&exe_path);
        let _ = std::fs::remove_file(&data_path);
        Ok(())
    }

    #[test]
    fn test_community_ieee754_challenge_suite_and_edge_cases() -> Result<(), String> {
        use crate::engine::{format_trace_table, trace_program};

        // 1. Community Challenge Test 1: Column * Scalar (0.1)
        {
            let rul_t1 = "\
                cap 0x0
                arena 0 len=5 lane=f64x8 mut=false align=64 ver=1
                node $n0 = ArenaInput f64x8 fg=1 pol=simd proof=0 tok=read(0,1) a=0 b=0
                node $n1 = ConstF64 f64x1 fg=1 pol=simd proof=0 tok=pure const=0.1
                node $n2 = Mul f64x8 fg=1 pol=simd proof=0 tok=pure a=$n0 b=$n1
                output $n2
            ";
            let p1 = crate::transpiler::assemble_rul(rul_t1).map_err(|e| e.to_string())?;
            let in1 = [100.0_f64, 250.5, 99.9, 1000.0, 0.0];
            let rep1 = execute_tier2_fused(&p1, &[&in1]).map_err(|e| e.to_string())?;
            let RuntimeValue::ColumnF64(out1) = rep1.output else {
                return Err("expected ColumnF64 output".to_owned());
            };
            let expected1 = [10.0_f64, 25.05, 9.99, 100.0, 0.0];
            for (got, exp) in out1.iter().zip(expected1.iter()) {
                assert!((got - exp).abs() < 1e-12);
            }
        }

        // 2. Community Challenge Test 2: Multi-Arena Mul + ReduceMax (-3.0 * -2.0 = 6.0)
        {
            let rul_t2 = "\
                cap 0x0
                arena 0 len=4 lane=f64x8 mut=false align=64 ver=1
                arena 1 len=4 lane=f64x8 mut=false align=64 ver=1
                node $n0 = ArenaInput f64x8 fg=1 pol=simd proof=0 tok=read(0,1) a=0 b=0
                node $n1 = ArenaInput f64x8 fg=1 pol=simd proof=0 tok=read(1,1) a=1 b=0
                node $n2 = Mul f64x8 fg=1 pol=simd proof=0 tok=pure a=$n0 b=$n1
                node $n3 = ReduceMax f64x1 fg=1 pol=simd proof=0 tok=pure a=$n2 b=0
                output $n3
            ";
            let p2 = crate::transpiler::assemble_rul(rul_t2).map_err(|e| e.to_string())?;
            let a0 = [1.5_f64, 2.0, -3.0, 4.0];
            let a1 = [2.0_f64, 0.5, -2.0, 0.25];
            let rep2 = execute_tier2_fused(&p2, &[&a0, &a1]).map_err(|e| e.to_string())?;
            assert_eq!(rep2.output, RuntimeValue::Scalar(6.0));
        }

        // 3. Community Challenge Test 3: IEEE-754 Edge Cases (0*Inf=NaN, -0.0*1.0=-0.0, Overflow, Subnormal, 0.1*0.2)
        {
            let rul_t3 = "\
                cap 0x0
                arena 0 len=8 lane=f64x8 mut=false align=64 ver=1
                arena 1 len=8 lane=f64x8 mut=false align=64 ver=1
                node $n0 = ArenaInput f64x8 fg=1 pol=simd proof=0 tok=read(0,1) a=0 b=0
                node $n1 = ArenaInput f64x8 fg=1 pol=simd proof=0 tok=read(1,1) a=1 b=0
                node $n2 = Mul f64x8 fg=1 pol=simd proof=0 tok=pure a=$n0 b=$n1
                output $n2
            ";
            let p3 = crate::transpiler::assemble_rul(rul_t3).map_err(|e| e.to_string())?;
            let a0 = [
                0.0_f64,
                -0.0_f64,
                1.0e308,
                1.0e-308,
                5.0e-324,
                f64::NAN,
                0.1,
                1.0,
            ];
            let a1 = [f64::INFINITY, 1.0, 10.0, 1.0e-308, 0.5, 1.0, 0.2, 1.0];
            let rep3 = execute_tier2_fused(&p3, &[&a0, &a1]).map_err(|e| e.to_string())?;
            let RuntimeValue::ColumnF64(ref out3) = rep3.output else {
                return Err("expected ColumnF64 output".to_owned());
            };
            assert_eq!(out3.len(), 8);
            assert!(out3.first().is_some_and(|v| v.is_nan())); // 0.0 * Inf == NaN
            assert!(out3
                .get(1)
                .is_some_and(|v| *v == 0.0 && v.is_sign_negative())); // -0.0 * 1.0 == -0.0
            assert_eq!(out3.get(2).copied(), Some(f64::INFINITY)); // 1e308 * 10.0 == +Inf
            assert!(out3
                .get(3)
                .is_some_and(|v| *v == 0.0 && v.is_sign_positive())); // 1e-308 * 1e-308 == +0.0
            assert!(out3
                .get(4)
                .is_some_and(|v| *v == 0.0 && v.is_sign_positive())); // 5e-324 * 0.5 == +0.0
            assert!(out3.get(5).is_some_and(|v| v.is_nan())); // NaN * 1.0 == NaN
            assert_eq!(
                out3.get(6).map(|v| v.to_bits()),
                Some((0.1_f64 * 0.2_f64).to_bits())
            );
            assert_eq!(out3.get(7).copied(), Some(1.0));

            // Verify White-Box Execution Tracer (`trace_program`) detects the 3 non-finite values (`NaN`, `Inf`, `NaN`)
            let trace_rep = trace_program(&p3, &[&a0, &a1]).map_err(|e| e.to_string())?;
            assert_eq!(trace_rep.entries.len(), 3);
            assert_eq!(
                trace_rep.entries.get(2).map(|e| e.nan_or_inf_count),
                Some(3)
            );
            let table_str = format_trace_table(&trace_rep);
            assert!(table_str.contains("WHITE-BOX EXECUTION TRACE"));
            assert!(table_str.contains("Mul"));
        }

        // 4. Verifier Hardening: u16::MAX TokenVersionOverflow & Gather zero_runtime_bounds_checks == false
        {
            let sched = ScheduleHint::UNFUSED;
            let prog_overflow = RulProgram {
                capability_mask: CAP_NONE,
                arenas: vec![ArenaDescriptor {
                    arena_id: 0,
                    element_count: 8,
                    type_lane: TypeLane::F64X8,
                    mutable: true,
                    alignment: 64,
                    initial_version: u16::MAX,
                }],
                proofs: Vec::new(),
                nodes: vec![
                    NodeFrame::const_f64(1.0, sched),
                    NodeFrame {
                        opcode: Opcode::ArenaMutate,
                        type_lane: TypeLane::F64X8,
                        schedule: sched,
                        proof_idx: 0,
                        token_op: TokenOp::affine_consume(0, u16::MAX),
                        in_a: 0,
                        in_b: 0,
                    },
                ],
                output_node: 1,
                const_data: Vec::new(),
                link_meta: Vec::new(),
                ffi_meta: Vec::new(),
                export_meta: Vec::new(),
            };
            assert_eq!(
                verify_program(&prog_overflow).err().map(|d| d.kind),
                Some(VerifyErrorKind::TokenVersionOverflow(0))
            );

            // Fractional Gather index (2.7) must be rejected with GatherIndexOutOfBounds
            let rul_gather = "\
                arena 0 len=8 lane=f64x8
                arena 1 len=8 lane=f64x8
                proof 1 rule=gather_bounds target=0 lo=0 hi=8 witness=1
                node $t = ArenaInput f64x8 a=0
                node $idx = ArenaInput f64x8 a=1
                node $g = Gather f64x8 proof=1 a=$t b=$idx
                output $g
            ";
            let pg = crate::transpiler::assemble_rul(rul_gather).map_err(|e| e.to_string())?;
            let summary = verify_program(&pg).map_err(|e| e.to_string())?;
            assert!(!summary.zero_runtime_bounds_checks);
            let target = [10.0_f64; 8];
            let frac_idx = [0.0_f64, 1.0, 2.7, 3.0, 0.0, 0.0, 0.0, 0.0];
            assert!(matches!(
                execute_tier0_interpreter(&pg, &[&target, &frac_idx]),
                Err(ExecError::GatherIndexOutOfBounds { .. })
            ));
        }

        // 5. MCP `rul_trace` tool test
        let server = crate::mcp::RulMcpServer::new();
        let trace_req = r#"{"jsonrpc":"2.0","id":99,"method":"tools/call","params":{"name":"rul_trace","arguments":{"rul_source":"arena 0 len=16 lane=f64x8\nnode $a = ArenaInput f64x8 a=0\nnode $s = ReduceSum f64x1 a=$a\noutput $s","sample_size":16}}}"#;
        let trace_resp = server.handle_line(trace_req);
        assert!(trace_resp.contains("STATUS: WHITE_BOX_TRACE_OK"));
        assert!(trace_resp.contains("DATA_SOURCE: SYNTHETIC_PATTERN"));
        Ok(())
    }

    #[test]
    fn test_v040_math_and_logic_isa_all_tiers_and_aot() -> Result<(), String> {
        // Odd length (1,027 = 256 * 4 + 3) exercises both AVX2 256-bit YMM vectors and scalar tail
        // across all 9 v0.4.0 opcodes: Abs, Sqrt, Floor, Ceil, Ln, Exp, MaskAnd, MaskOr, ReduceMin
        let rul_src = "\
            arena 0 len=1027 lane=f64x8
            arena 1 len=1027 lane=f64x8
            node $a = ArenaInput f64x8 a=0
            node $b = ArenaInput f64x8 a=1
            node $c_neg = ConstF64 f64x1 const=-3.25
            node $c_pos = ConstF64 f64x1 const=1.0
            node $c_scale = ConstF64 f64x1 const=0.05
            node $c_hi = ConstF64 f64x1 const=90.0
            node $c_lo = ConstF64 f64x1 const=10.0
            node $shifted = Add f64x8 a=$a b=$c_neg
            node $abs_a = Abs f64x8 a=$shifted
            node $fl = Floor f64x8 a=$abs_a
            node $cl = Ceil f64x8 a=$abs_a
            node $avg_round = Add f64x8 a=$fl b=$cl
            node $plus1 = Add f64x8 a=$avg_round b=$c_pos
            node $rt = Sqrt f64x8 a=$plus1
            node $log_v = Ln f64x8 a=$plus1
            node $scaled = Mul f64x8 a=$b b=$c_scale
            node $exp_v = Exp f64x8 a=$scaled
            node $math_sum = Add f64x8 a=$rt b=$log_v
            node $math_tot = Mul f64x8 a=$math_sum b=$exp_v
            node $m_gt = CmpGt maskx8 a=$a b=$c_lo
            node $m_lt = CmpLt maskx8 a=$a b=$c_hi
            node $m_and = MaskAnd maskx8 a=$m_gt b=$m_lt
            node $m_eq = CmpEq maskx8 a=$b b=$c_pos
            node $m_or = MaskOr maskx8 a=$m_and b=$m_eq
            node $sel = SelectZero f64x8 a=$m_or b=$math_tot
            node $sum = ReduceSum f64x1 a=$sel
            output $sum
        ";
        let p = crate::transpiler::assemble_rul(rul_src).map_err(|e| e.to_string())?;

        let decompiled = crate::transpiler::program_to_rul(&p);
        for op_name in [
            "Abs", "Sqrt", "Floor", "Ceil", "Ln", "Exp", "MaskAnd", "MaskOr",
        ] {
            assert!(decompiled.contains(op_name), "missing {op_name} in .rul");
        }
        assert_eq!(crate::transpiler::assemble_rul(&decompiled), Ok(p.clone()));

        let col_a: Vec<f64> = (0..1027_u32)
            .map(|i| f64::from(i % 100) * 1.15 - 15.0)
            .collect();
        let col_b: Vec<f64> = (0..1027_u32).map(|i| f64::from(i % 25) * 0.5).collect();

        let rep0 = execute_tier0_interpreter(&p, &[&col_a, &col_b]).map_err(|e| e.to_string())?;
        let rep1 = execute_tier1_stencil(&p, &[&col_a, &col_b]).map_err(|e| e.to_string())?;
        let rep2 = execute_tier2_fused(&p, &[&col_a, &col_b]).map_err(|e| e.to_string())?;
        assert_eq!(rep0.output, rep1.output);
        let RuntimeValue::Scalar(v0) = rep0.output else {
            return Err("expected Scalar from Tier 0".to_owned());
        };
        let RuntimeValue::Scalar(v2) = rep2.output else {
            return Err("expected Scalar from Tier 2".to_owned());
        };
        assert!((v0 - v2).abs() < 1e-9, "tier0={v0} vs tier2={v2}");
        assert_eq!(rep2.telemetry.intermediate_bytes_allocated, 0);

        // Verify standalone Linux x86_64 AVX2 ELF64 AOT binary matches Tier 0
        let exe_path = std::env::temp_dir().join("rul_test_v040_math_aot_bin");
        let data_path = std::env::temp_dir().join("rul_test_v040_math_aot_data.bin");
        crate::aot::compile_rl_to_executable(&p, &exe_path).map_err(|e| e.to_string())?;
        crate::aot::write_arena_data_file(&data_path, &[&col_a, &col_b])
            .map_err(|e| e.to_string())?;
        let v_aot = crate::aot::run_compiled_executable(&exe_path, &data_path)
            .map_err(|e| e.to_string())?;
        let rel_err = (v_aot - v0).abs() / v0.abs().max(1.0);
        assert!(
            rel_err < 1e-9,
            "v0.4.0 Math AOT mismatch: aot={v_aot}, tier0={v0}, rel_err={rel_err}"
        );
        let _ = std::fs::remove_file(&exe_path);
        let _ = std::fs::remove_file(&data_path);

        // Also test ReduceMin across Tier 0, Tier 1, Tier 2, and standalone AOT
        let rul_min = "\
            arena 0 len=1027 lane=f64x8
            node $a = ArenaInput f64x8 a=0
            node $abs = Abs f64x8 a=$a
            node $rt = Sqrt f64x8 a=$abs
            node $min = ReduceMin f64x1 a=$rt
            output $min
        ";
        let p_min = crate::transpiler::assemble_rul(rul_min).map_err(|e| e.to_string())?;
        let decomp_min = crate::transpiler::program_to_rul(&p_min);
        assert!(decomp_min.contains("ReduceMin"));
        assert_eq!(
            crate::transpiler::assemble_rul(&decomp_min),
            Ok(p_min.clone())
        );

        let m0 = execute_tier0_interpreter(&p_min, &[&col_a]).map_err(|e| e.to_string())?;
        let m1 = execute_tier1_stencil(&p_min, &[&col_a]).map_err(|e| e.to_string())?;
        let m2 = execute_tier2_fused(&p_min, &[&col_a]).map_err(|e| e.to_string())?;
        assert_eq!(m0.output, m1.output);
        assert_eq!(m0.output, m2.output);
        assert_eq!(m2.telemetry.intermediate_bytes_allocated, 0);

        let exe_min = std::env::temp_dir().join("rul_test_v040_reducemin_aot_bin");
        let data_min = std::env::temp_dir().join("rul_test_v040_reducemin_aot_data.bin");
        crate::aot::compile_rl_to_executable(&p_min, &exe_min).map_err(|e| e.to_string())?;
        crate::aot::write_arena_data_file(&data_min, &[&col_a]).map_err(|e| e.to_string())?;
        let vm_aot =
            crate::aot::run_compiled_executable(&exe_min, &data_min).map_err(|e| e.to_string())?;
        let RuntimeValue::Scalar(vm0) = m0.output else {
            return Err("expected Scalar from ReduceMin Tier 0".to_owned());
        };
        assert!((vm_aot - vm0).abs() < 1e-12);
        let _ = std::fs::remove_file(&exe_min);
        let _ = std::fs::remove_file(&data_min);

        // Verify post-reduction scalar operations (`Sqrt(ReduceSum)`) and multi-reduction scalar DAGs
        // (`(ReduceSum + ReduceMin) / ReduceMax`) execute in Tier 2 (`0 bytes` intermediate allocation)
        // and compile to standalone `ELF64` AOT binaries matching Tier 0!
        let rul_post_reduce = "\
            arena 0 len=1027 lane=f64x8
            node $a = ArenaInput f64x8 a=0
            node $abs = Abs f64x8 a=$a
            node $s = ReduceSum f64x1 a=$abs
            node $rt = Sqrt f64x1 a=$s
            output $rt
        ";
        let p_post = crate::transpiler::assemble_rul(rul_post_reduce).map_err(|e| e.to_string())?;
        let pr0 = execute_tier0_interpreter(&p_post, &[&col_a]).map_err(|e| e.to_string())?;
        let pr2 = execute_tier2_fused(&p_post, &[&col_a]).map_err(|e| e.to_string())?;
        assert_eq!(pr2.telemetry.intermediate_bytes_allocated, 0);
        let RuntimeValue::Scalar(v_pr0) = pr0.output else {
            return Err("expected Scalar from Sqrt(ReduceSum)".to_owned());
        };
        let RuntimeValue::Scalar(v_pr2) = pr2.output else {
            return Err("expected Scalar from Tier 2 Sqrt(ReduceSum)".to_owned());
        };
        assert!((v_pr0 - v_pr2).abs() < 1e-12);
        let exe_pr = std::env::temp_dir().join("rul_test_post_reduce_aot_bin");
        let data_pr = std::env::temp_dir().join("rul_test_post_reduce_aot_data.bin");
        crate::aot::compile_rl_to_executable(&p_post, &exe_pr).map_err(|e| e.to_string())?;
        crate::aot::write_arena_data_file(&data_pr, &[&col_a]).map_err(|e| e.to_string())?;
        let v_pr_aot =
            crate::aot::run_compiled_executable(&exe_pr, &data_pr).map_err(|e| e.to_string())?;
        assert!((v_pr_aot - v_pr0).abs() < 1e-12);
        let _ = std::fs::remove_file(&exe_pr);
        let _ = std::fs::remove_file(&data_pr);

        let rul_multi_reduce = "\
            arena 0 len=1027 lane=f64x8
            node $a = ArenaInput f64x8 a=0
            node $abs = Abs f64x8 a=$a
            node $s1 = ReduceSum f64x1 a=$abs
            node $s2 = ReduceMax f64x1 a=$abs
            node $s3 = ReduceMin f64x1 a=$abs
            node $num = Add f64x1 a=$s1 b=$s3
            node $q = Div f64x1 a=$num b=$s2
            output $q
        ";
        let p_multi =
            crate::transpiler::assemble_rul(rul_multi_reduce).map_err(|e| e.to_string())?;
        let mr0 = execute_tier0_interpreter(&p_multi, &[&col_a]).map_err(|e| e.to_string())?;
        let mr2 = execute_tier2_fused(&p_multi, &[&col_a]).map_err(|e| e.to_string())?;
        assert_eq!(mr2.telemetry.intermediate_bytes_allocated, 0);
        let RuntimeValue::Scalar(v_mr0) = mr0.output else {
            return Err("expected Scalar from multi-reduce Tier 0".to_owned());
        };
        let RuntimeValue::Scalar(v_mr2) = mr2.output else {
            return Err("expected Scalar from multi-reduce Tier 2".to_owned());
        };
        assert!((v_mr0 - v_mr2).abs() < 1e-12);
        let exe_mr = std::env::temp_dir().join("rul_test_multi_reduce_aot_bin");
        let data_mr = std::env::temp_dir().join("rul_test_multi_reduce_aot_data.bin");
        crate::aot::compile_rl_to_executable(&p_multi, &exe_mr).map_err(|e| e.to_string())?;
        crate::aot::write_arena_data_file(&data_mr, &[&col_a]).map_err(|e| e.to_string())?;
        let v_mr_aot =
            crate::aot::run_compiled_executable(&exe_mr, &data_mr).map_err(|e| e.to_string())?;
        assert!((v_mr_aot - v_mr0).abs() < 1e-12);
        let _ = std::fs::remove_file(&exe_mr);
        let _ = std::fs::remove_file(&data_mr);

        // Verify `ReduceMin(Ln(a))` and `ReduceMax(Ln(a))` ignore `NaN` across both AVX2 vector
        // lanes and scalar cleanup tail (matching `f64::min` / `f64::max` in Tier 0/1/2).
        let nan_col: Vec<f64> = vec![
            -3.5, 2.043, -1.0, 5.5, // AVX2 vector 0 (contains NaNs after Ln)
            10.0, -9.2, 3.1, -0.5, // AVX2 vector 1 (contains NaNs after Ln)
            -2.0, 4.2, -7.0, // Scalar tail (contains NaNs after Ln)
        ];
        let rul_nan_minmax = "\
            arena 0 len=11 lane=f64x8
            node $a = ArenaInput f64x8 a=0
            node $ln = Ln f64x8 a=$a
            node $min = ReduceMin f64x1 a=$ln
            node $max = ReduceMax f64x1 a=$ln
            node $sum = Add f64x1 a=$min b=$max
            output $sum
        ";
        let p_nan_mm =
            crate::transpiler::assemble_rul(rul_nan_minmax).map_err(|e| e.to_string())?;
        let nm0 = execute_tier0_interpreter(&p_nan_mm, &[&nan_col]).map_err(|e| e.to_string())?;
        let nm1 = execute_tier1_stencil(&p_nan_mm, &[&nan_col]).map_err(|e| e.to_string())?;
        let nm2 = execute_tier2_fused(&p_nan_mm, &[&nan_col]).map_err(|e| e.to_string())?;
        let RuntimeValue::Scalar(v_nm0) = nm0.output else {
            return Err("expected Scalar from NaN ReduceMin/ReduceMax Tier 0".to_owned());
        };
        let RuntimeValue::Scalar(v_nm1) = nm1.output else {
            return Err("expected Scalar from NaN ReduceMin/ReduceMax Tier 1".to_owned());
        };
        let RuntimeValue::Scalar(v_nm2) = nm2.output else {
            return Err("expected Scalar from NaN ReduceMin/ReduceMax Tier 2".to_owned());
        };
        assert!(v_nm0.is_finite());
        assert!((v_nm0 - v_nm1).abs() < 1e-12);
        assert!((v_nm0 - v_nm2).abs() < 1e-12);
        let exe_nm = std::env::temp_dir().join("rul_test_nan_minmax_aot_bin");
        let data_nm = std::env::temp_dir().join("rul_test_nan_minmax_aot_data.bin");
        crate::aot::compile_rl_to_executable(&p_nan_mm, &exe_nm).map_err(|e| e.to_string())?;
        crate::aot::write_arena_data_file(&data_nm, &[&nan_col]).map_err(|e| e.to_string())?;
        let v_nm_aot =
            crate::aot::run_compiled_executable(&exe_nm, &data_nm).map_err(|e| e.to_string())?;
        assert!(
            v_nm_aot.is_finite() && (v_nm_aot - v_nm0).abs() < 1e-12,
            "NaN ReduceMin/ReduceMax AOT mismatch: aot={v_nm_aot}, tier0={v_nm0}"
        );
        let _ = std::fs::remove_file(&exe_nm);
        let _ = std::fs::remove_file(&data_nm);

        // Verify AOT fails closed (`UnsupportedGraph`) when a Column node depends on a Reduce result
        // (2-pass graph such as `x - sum(x)`) or when FilterCompact is combined with multiple reductions.
        let rul_two_pass = "\
            arena 0 len=16 lane=f64x8
            node $a = ArenaInput f64x8 a=0
            node $s = ReduceSum f64x1 a=$a
            node $centered = Sub f64x8 a=$a b=$s
            node $out = ReduceSum f64x1 a=$centered
            output $out
        ";
        let p_two_pass =
            crate::transpiler::assemble_rul(rul_two_pass).map_err(|e| e.to_string())?;
        assert!(matches!(
            crate::aot::compile_to_elf64_bytes(&p_two_pass),
            Err(crate::aot::AotError::UnsupportedGraph(_))
        ));

        let rul_filter_multi = "\
            arena 0 len=16 lane=f64x8
            node $a = ArenaInput f64x8 a=0
            node $zero = ConstF64 f64x1 const=0.0
            node $m = CmpGt maskx8 a=$a b=$zero
            node $fc = FilterCompact f64x8 a=$m b=$a
            node $s1 = ReduceSum f64x1 a=$fc
            node $s2 = ReduceMax f64x1 a=$fc
            node $out = Add f64x1 a=$s1 b=$s2
            output $out
        ";
        let p_filter_multi =
            crate::transpiler::assemble_rul(rul_filter_multi).map_err(|e| e.to_string())?;
        assert!(matches!(
            crate::aot::compile_to_elf64_bytes(&p_filter_multi),
            Err(crate::aot::AotError::UnsupportedGraph(_))
        ));

        // Verify static type-checker rejects invalid operand element types on MaskAnd and Sqrt
        let bad_mask_rul = "\
            arena 0 len=8 lane=f64x8
            node $a = ArenaInput f64x8 a=0
            node $bad = MaskAnd maskx8 a=$a b=$a
            output $bad
        ";
        let p_bad_mask =
            crate::transpiler::assemble_rul(bad_mask_rul).map_err(|e| e.to_string())?;
        assert_eq!(
            verify_program(&p_bad_mask).err().map(|d| d.kind),
            Some(VerifyErrorKind::ElementTypeMismatch {
                expected: crate::bytecode::ElemType::BoolMask,
                actual: crate::bytecode::ElemType::F64,
            })
        );

        let bad_sqrt_rul = "\
            arena 0 len=8 lane=f64x8
            node $a = ArenaInput f64x8 a=0
            node $c = ConstF64 f64x1 const=1.0
            node $m = CmpGt maskx8 a=$a b=$c
            node $bad = Sqrt f64x8 a=$m
            output $bad
        ";
        let p_bad_sqrt =
            crate::transpiler::assemble_rul(bad_sqrt_rul).map_err(|e| e.to_string())?;
        assert_eq!(
            verify_program(&p_bad_sqrt).err().map(|d| d.kind),
            Some(VerifyErrorKind::ElementTypeMismatch {
                expected: crate::bytecode::ElemType::F64,
                actual: crate::bytecode::ElemType::BoolMask,
            })
        );
        Ok(())
    }

    #[test]
    fn test_memory_engine_4factor_hybrid_scoring_and_cosine_similarity() -> Result<(), String> {
        // Part 1: 4-Factor Hybrid Scoring Pipeline across all 4 Memory Tiers from MEMORY_ENGINE_DESIGN.md:
        //   - core:       lambda = 0.0   (infinite half-life)
        //   - semantic:   lambda = 0.005 (~139 days half-life)
        //   - procedural: lambda = 0.02  (~35 days half-life)
        //   - episodic:   lambda = 0.15  (~4.6 days half-life)
        // Formula:
        //   final_score[i] = rrf[i] * (1.0 + 0.15 * ln(1.0 + access[i])) * (0.5 + feedback[i]) * exp(-lambda * age_days[i])
        let rrf: Vec<f64> = (0..1024_u32)
            .map(|i| 1.0 / (60.0 + f64::from(i % 50)))
            .collect();
        let access: Vec<f64> = (0..1024_u32).map(|i| f64::from(i % 30)).collect();
        let feedback: Vec<f64> = (0..1024_u32)
            .map(|i| (f64::from(i % 10) * 0.1).clamp(0.05, 0.95))
            .collect();
        let age: Vec<f64> = (0..1024_u32).map(|i| f64::from(i % 90)).collect();

        for lambda in [0.0_f64, 0.005, 0.02, 0.15] {
            let neg_lambda = -lambda;
            let rul_scorer = format!(
                "\
                arena 0 len=1024 lane=f64x8
                arena 1 len=1024 lane=f64x8
                arena 2 len=1024 lane=f64x8
                arena 3 len=1024 lane=f64x8
                node $rrf = ArenaInput f64x8 a=0
                node $access = ArenaInput f64x8 a=1
                node $feedback = ArenaInput f64x8 a=2
                node $age = ArenaInput f64x8 a=3
                node $c1 = ConstF64 f64x1 const=1.0
                node $c015 = ConstF64 f64x1 const=0.15
                node $c05 = ConstF64 f64x1 const=0.5
                node $neg_lambda = ConstF64 f64x1 const={neg_lambda:.6}
                node $acc_p1 = Add f64x8 a=$access b=$c1
                node $ln_acc = Ln f64x8 a=$acc_p1
                node $heb_scaled = Mul f64x8 a=$ln_acc b=$c015
                node $hebbian = Add f64x8 a=$heb_scaled b=$c1
                node $fb_boost = Add f64x8 a=$feedback b=$c05
                node $exp_arg = Mul f64x8 a=$age b=$neg_lambda
                node $decay = Exp f64x8 a=$exp_arg
                node $s1 = Mul f64x8 a=$rrf b=$hebbian
                node $s2 = Mul f64x8 a=$s1 b=$fb_boost
                node $final_scores = Mul f64x8 a=$s2 b=$decay
                node $best_score = ReduceMax f64x1 a=$final_scores
                output $best_score
            "
            );
            let prog = crate::transpiler::assemble_rul(&rul_scorer).map_err(|e| e.to_string())?;
            let rep0 = execute_tier0_interpreter(&prog, &[&rrf, &access, &feedback, &age])
                .map_err(|e| e.to_string())?;
            let rep1 = execute_tier1_stencil(&prog, &[&rrf, &access, &feedback, &age])
                .map_err(|e| e.to_string())?;
            let rep2 = execute_tier2_fused(&prog, &[&rrf, &access, &feedback, &age])
                .map_err(|e| e.to_string())?;
            assert_eq!(rep0.output, rep1.output);
            assert_eq!(rep2.telemetry.intermediate_bytes_allocated, 0);

            let RuntimeValue::Scalar(v0) = rep0.output else {
                return Err("expected Scalar from Tier 0 scorer".to_owned());
            };
            let RuntimeValue::Scalar(v2) = rep2.output else {
                return Err("expected Scalar from Tier 2 scorer".to_owned());
            };
            assert!((v0 - v2).abs() < 1e-12);

            let exe_scorer = std::env::temp_dir().join("rul_test_memory_scorer_aot_bin");
            let data_scorer = std::env::temp_dir().join("rul_test_memory_scorer_aot_data.bin");
            let compile_rep = crate::aot::compile_rl_to_executable(&prog, &exe_scorer)
                .map_err(|e| e.to_string())?;
            assert!(compile_rep.simd_vectorized);
            if cfg!(target_arch = "x86_64") {
                assert!(compile_rep.avx2_vectorized);
            }
            crate::aot::write_arena_data_file(&data_scorer, &[&rrf, &access, &feedback, &age])
                .map_err(|e| e.to_string())?;
            let v_aot = crate::aot::run_compiled_executable(&exe_scorer, &data_scorer)
                .map_err(|e| e.to_string())?;
            assert!((v_aot - v0).abs() < 1e-12);
            let _ = std::fs::remove_file(&exe_scorer);
            let _ = std::fs::remove_file(&data_scorer);
        }

        // Part 2: L2-Normalized Cosine Similarity: sum(q_i * d_i) / (sqrt(sum(q_i^2)) * sqrt(sum(d_i^2)))
        let rul_cosine = "\
            arena 0 len=384 lane=f64x8
            arena 1 len=384 lane=f64x8
            node $q = ArenaInput f64x8 a=0
            node $d = ArenaInput f64x8 a=1
            node $qd = Mul f64x8 a=$q b=$d
            node $qq = Mul f64x8 a=$q b=$q
            node $dd = Mul f64x8 a=$d b=$d
            node $dot = ReduceSum f64x1 a=$qd
            node $sum_qq = ReduceSum f64x1 a=$qq
            node $sum_dd = ReduceSum f64x1 a=$dd
            node $norm_q = Sqrt f64x1 a=$sum_qq
            node $norm_d = Sqrt f64x1 a=$sum_dd
            node $denom = Mul f64x1 a=$norm_q b=$norm_d
            node $cos = Div f64x1 a=$dot b=$denom
            output $cos
        ";
        let prog_cos = crate::transpiler::assemble_rul(rul_cosine).map_err(|e| e.to_string())?;
        let vec_q: Vec<f64> = (0..384_u32)
            .map(|i| (f64::from(i % 19) - 9.0) * 0.15)
            .collect();
        let vec_d: Vec<f64> = (0..384_u32)
            .map(|i| (f64::from((i * 3) % 23) - 10.0) * 0.12)
            .collect();

        let expected_dot: f64 = vec_q.iter().zip(vec_d.iter()).map(|(a, b)| a * b).sum();
        let expected_nq: f64 = vec_q.iter().map(|a| a * a).sum::<f64>().sqrt();
        let expected_nd: f64 = vec_d.iter().map(|b| b * b).sum::<f64>().sqrt();
        let expected_cos = expected_dot / (expected_nq * expected_nd);

        let cos0 =
            execute_tier0_interpreter(&prog_cos, &[&vec_q, &vec_d]).map_err(|e| e.to_string())?;
        let cos1 =
            execute_tier1_stencil(&prog_cos, &[&vec_q, &vec_d]).map_err(|e| e.to_string())?;
        let cos2 = execute_tier2_fused(&prog_cos, &[&vec_q, &vec_d]).map_err(|e| e.to_string())?;
        assert_eq!(cos0.output, cos1.output);
        assert_eq!(cos2.telemetry.intermediate_bytes_allocated, 0);
        let RuntimeValue::Scalar(v_cos0) = cos0.output else {
            return Err("expected Scalar from Cosine Similarity Tier 0".to_owned());
        };
        let RuntimeValue::Scalar(v_cos2) = cos2.output else {
            return Err("expected Scalar from Cosine Similarity Tier 2".to_owned());
        };
        assert!((v_cos0 - expected_cos).abs() < 1e-12);
        assert!((v_cos2 - expected_cos).abs() < 1e-12);

        let exe_cos = std::env::temp_dir().join("rul_test_cosine_aot_bin");
        let data_cos = std::env::temp_dir().join("rul_test_cosine_aot_data.bin");
        let cos_rep =
            crate::aot::compile_rl_to_executable(&prog_cos, &exe_cos).map_err(|e| e.to_string())?;
        assert!(cos_rep.simd_vectorized);
        if cfg!(target_arch = "x86_64") {
            assert!(cos_rep.avx2_vectorized);
        }
        crate::aot::write_arena_data_file(&data_cos, &[&vec_q, &vec_d])
            .map_err(|e| e.to_string())?;
        let v_cos_aot =
            crate::aot::run_compiled_executable(&exe_cos, &data_cos).map_err(|e| e.to_string())?;
        assert!((v_cos_aot - expected_cos).abs() < 1e-12);
        let _ = std::fs::remove_file(&exe_cos);
        let _ = std::fs::remove_file(&data_cos);

        // Part 3: Interleaved Reduce + Post-Reduce Scalar order (`Sqrt($sum_qq)` placed before `$sum_dd`)
        let rul_cosine_interleaved = "\
            arena 0 len=384 lane=f64x8
            arena 1 len=384 lane=f64x8
            node $q = ArenaInput f64x8 a=0
            node $d = ArenaInput f64x8 a=1
            node $qq = Mul f64x8 a=$q b=$q
            node $sum_qq = ReduceSum f64x1 a=$qq
            node $norm_q = Sqrt f64x1 a=$sum_qq
            node $dd = Mul f64x8 a=$d b=$d
            node $sum_dd = ReduceSum f64x1 a=$dd
            node $norm_d = Sqrt f64x1 a=$sum_dd
            node $qd = Mul f64x8 a=$q b=$d
            node $dot = ReduceSum f64x1 a=$qd
            node $denom = Mul f64x1 a=$norm_q b=$norm_d
            node $cos = Div f64x1 a=$dot b=$denom
            output $cos
        ";
        let prog_interleaved =
            crate::transpiler::assemble_rul(rul_cosine_interleaved).map_err(|e| e.to_string())?;
        let ic2 =
            execute_tier2_fused(&prog_interleaved, &[&vec_q, &vec_d]).map_err(|e| e.to_string())?;
        assert_eq!(ic2.telemetry.intermediate_bytes_allocated, 0);
        let RuntimeValue::Scalar(v_ic2) = ic2.output else {
            return Err("expected Scalar from interleaved Cosine Tier 2".to_owned());
        };
        assert!((v_ic2 - expected_cos).abs() < 1e-12);

        let exe_ic = std::env::temp_dir().join("rul_test_cosine_interleaved_aot_bin");
        let data_ic = std::env::temp_dir().join("rul_test_cosine_interleaved_aot_data.bin");
        crate::aot::compile_rl_to_executable(&prog_interleaved, &exe_ic)
            .map_err(|e| e.to_string())?;
        crate::aot::write_arena_data_file(&data_ic, &[&vec_q, &vec_d])
            .map_err(|e| e.to_string())?;
        let v_ic_aot =
            crate::aot::run_compiled_executable(&exe_ic, &data_ic).map_err(|e| e.to_string())?;
        assert!((v_ic_aot - expected_cos).abs() < 1e-12);
        let _ = std::fs::remove_file(&exe_ic);
        let _ = std::fs::remove_file(&data_ic);
        Ok(())
    }

    #[test]
    fn test_p0_bug1_aot_gather_on_arena_slice_multi_arena_no_oob() -> Result<(), String> {
        let rul = "\
            arena 0 len=16 lane=f64x8
            arena 1 len=4 lane=f64x4
            arena 2 len=4 lane=f64x4
            arena 3 len=16 lane=f64x8
            proof 1 rule=slice_bounds target=0 lo=8 hi=16 witness=0
            proof 2 rule=gather_bounds target=0 lo=0 hi=8 witness=1
            node $a0 = ArenaInput f64x8 a=0
            node $idx = ArenaInput f64x4 a=1
            node $w = ArenaInput f64x4 a=2
            node $slice = ArenaSlice f64x8 proof=1 a=$a0
            node $gat = Gather f64x4 proof=2 a=$slice b=$idx
            node $comb = Add f64x4 a=$gat b=$w
            node $sum = ReduceSum f64x1 a=$comb
            output $sum
        ";
        let prog = crate::transpiler::assemble_rul(rul).map_err(|e| e.to_string())?;
        let a0: Vec<f64> = vec![
            10.0, 20.0, 30.0, 40.0, 50.0, 100.0, 70.0, 80.0, // 0..8
            100.0, 101.0, 102.0, 103.0, 104.0, 105.0, 106.0, 131.0, // 8..16
        ];
        let a1: Vec<f64> = vec![0.0, 2.0, 5.0, 7.0];
        let a2: Vec<f64> = vec![1.0, 2.0, 3.0, 4.0];
        // Canary arena 3 directly adjacent to arena 2 in the flat mmap file:
        let a3: Vec<f64> = vec![999_999.0; 16];

        let rep0 =
            execute_tier0_interpreter(&prog, &[&a0, &a1, &a2, &a3]).map_err(|e| e.to_string())?;
        let rep1 =
            execute_tier1_stencil(&prog, &[&a0, &a1, &a2, &a3]).map_err(|e| e.to_string())?;
        let rep2 = execute_tier2_fused(&prog, &[&a0, &a1, &a2, &a3]).map_err(|e| e.to_string())?;
        assert_eq!(rep0.output, RuntimeValue::Scalar(448.0));
        assert_eq!(rep1.output, RuntimeValue::Scalar(448.0));
        assert_eq!(rep2.output, RuntimeValue::Scalar(448.0));

        let pid = std::process::id();
        let exe_path = std::env::temp_dir().join(format!("rul_test_p0_bug1_bin_{pid}"));
        let data_path = std::env::temp_dir().join(format!("rul_test_p0_bug1_data_{pid}.bin"));
        crate::aot::compile_rl_to_executable(&prog, &exe_path).map_err(|e| e.to_string())?;
        crate::aot::write_arena_data_file(&data_path, &[&a0, &a1, &a2, &a3])
            .map_err(|e| e.to_string())?;
        let v_aot = crate::aot::run_compiled_executable(&exe_path, &data_path)
            .map_err(|e| e.to_string())?;
        let _ = std::fs::remove_file(&exe_path);
        let _ = std::fs::remove_file(&data_path);
        assert!(
            (v_aot - 448.0).abs() < 1e-12,
            "expected AOT output 448.0 matching Tier 0 without cross-arena OOB read, got {v_aot}"
        );
        Ok(())
    }

    #[test]
    fn test_p0_verifier_rejects_gather_or_slice_exceeding_sliced_target_len() -> Result<(), String>
    {
        let rul_bad_gather = "\
            arena 0 len=16 lane=f64x8
            arena 1 len=4 lane=f64x4
            proof 1 rule=slice_bounds target=0 lo=8 hi=12 witness=0
            proof 2 rule=gather_bounds target=0 lo=0 hi=8 witness=1
            node $a0 = ArenaInput f64x8 a=0
            node $idx = ArenaInput f64x4 a=1
            node $slice = ArenaSlice f64x4 proof=1 a=$a0
            node $gat = Gather f64x4 proof=2 a=$slice b=$idx
            node $sum = ReduceSum f64x1 a=$gat
            output $sum
        ";
        let prog = crate::transpiler::assemble_rul(rul_bad_gather).map_err(|e| e.to_string())?;
        let ver = verify_program(&prog);
        assert!(
            matches!(
                &ver,
                Err(diag) if diag.kind == VerifyErrorKind::InvalidRefinementProof {
                    proof_idx: 2,
                    bound_hi: 8,
                    arena_len: 4,
                }
            ),
            "expected verifier to reject Gather bound_hi=8 > sliced target len=4, got {ver:?}"
        );
        Ok(())
    }

    #[test]
    fn test_p0_bug2_aot_short_file_exits_cleanly_without_sigbus() -> Result<(), String> {
        let rul = "\
            arena 0 len=4096 lane=f64x8
            node $x = ArenaInput f64x8 a=0
            node $s = ReduceSum f64x1 a=$x
            output $s
        ";
        let prog = crate::transpiler::assemble_rul(rul).map_err(|e| e.to_string())?;
        let pid = std::process::id();
        let exe_path = std::env::temp_dir().join(format!("rul_test_p0_bug2_short_bin_{pid}"));
        let data_path = std::env::temp_dir().join(format!("rul_test_p0_bug2_short_data_{pid}.bin"));
        crate::aot::compile_rl_to_executable(&prog, &exe_path).map_err(|e| e.to_string())?;
        // Write only 2 elements (16 bytes) instead of 4096 elements (32,768 bytes)
        crate::aot::write_arena_data_file(&data_path, &[&[1.0_f64, 2.0_f64]])
            .map_err(|e| e.to_string())?;
        let res = crate::aot::run_compiled_executable(&exe_path, &data_path);
        let _ = std::fs::remove_file(&exe_path);
        let _ = std::fs::remove_file(&data_path);
        match res {
            Err(crate::aot::AotError::ExecutionFailed(msg)) => {
                assert!(
                    msg.contains("Some(66)"),
                    "expected clean exit code Some(66) on short arena file, got: {msg}"
                );
                Ok(())
            }
            other => Err(format!(
                "expected ExecutionFailed(Some(66)) on short file, got: {other:?}"
            )),
        }
    }

    #[test]
    fn test_p0_bug3_aot_gather_fractional_and_neg_half_rejected() -> Result<(), String> {
        let rul = "\
            arena 0 len=8 lane=f64x8
            arena 1 len=4 lane=f64x4
            proof 1 rule=gather_bounds target=0 lo=0 hi=8 witness=1
            node $a0 = ArenaInput f64x8 a=0
            node $idx = ArenaInput f64x4 a=1
            node $gat = Gather f64x4 proof=1 a=$a0 b=$idx
            node $sum = ReduceSum f64x1 a=$gat
            output $sum
        ";
        let prog = crate::transpiler::assemble_rul(rul).map_err(|e| e.to_string())?;
        let a0: Vec<f64> = vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0];
        let pid = std::process::id();
        let exe_path = std::env::temp_dir().join(format!("rul_test_p0_bug3_frac_bin_{pid}"));
        let data_path = std::env::temp_dir().join(format!("rul_test_p0_bug3_frac_data_{pid}.bin"));
        crate::aot::compile_rl_to_executable(&prog, &exe_path).map_err(|e| e.to_string())?;

        for bad_indices in [[0.0, 1.5, 2.0, 3.0], [0.0, -0.5, 2.0, 3.0]] {
            let t0 = execute_tier0_interpreter(&prog, &[&a0, &bad_indices]);
            assert!(
                matches!(
                    t0,
                    Err(crate::engine::ExecError::GatherIndexOutOfBounds { .. })
                ),
                "Tier 0 must reject non-integer/negative index {bad_indices:?}, got {t0:?}"
            );
            crate::aot::write_arena_data_file(&data_path, &[&a0, &bad_indices])
                .map_err(|e| e.to_string())?;
            let aot_res = crate::aot::run_compiled_executable(&exe_path, &data_path);
            assert!(
                matches!(aot_res, Err(crate::aot::AotError::GatherOutOfBounds)),
                "AOT must reject non-integer/negative index {bad_indices:?} with GatherOutOfBounds, got {aot_res:?}"
            );
        }
        let _ = std::fs::remove_file(&exe_path);
        let _ = std::fs::remove_file(&data_path);
        Ok(())
    }

    #[test]
    fn test_p0_differential_fuzz_random_verified_graphs_all_tiers_and_aot() -> Result<(), String> {
        let mut seed: u64 = 0x5EED_CAFE_2026_0401;
        let mut next_u64 = || -> u64 {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            seed
        };

        let elem_count = 36usize; // 36 = 8*4 + 4 (exercises both AVX2 8-lane loop and scalar tail)
        let col0: Vec<f64> = (0..elem_count).map(|i| (i as f64) * 0.25 + 1.5).collect();
        let col1: Vec<f64> = (0..elem_count).map(|i| ((i % 7) as f64) + 0.75).collect();
        let col2: Vec<f64> = (0..elem_count)
            .map(|i| ((elem_count - i) as f64) * 0.1 + 0.5)
            .collect();

        let pid = std::process::id();
        let exe_path = std::env::temp_dir().join(format!("rul_test_p0_fuzz_bin_{pid}"));
        let data_path = std::env::temp_dir().join(format!("rul_test_p0_fuzz_data_{pid}.bin"));
        crate::aot::write_arena_data_file(&data_path, &[&col0, &col1, &col2])
            .map_err(|e| e.to_string())?;

        for case_idx in 0..50usize {
            let mut b = SymbolicGraphBuilder::new(CAP_NONE);
            let a0 = b.add_arena(elem_count as u32, TypeLane::F64X8, false);
            let a1 = b.add_arena(elem_count as u32, TypeLane::F64X8, false);
            let a2 = b.add_arena(elem_count as u32, TypeLane::F64X8, false);
            let s = ScheduleHint::UNFUSED;

            b.emit_arena_input("$c0", a0, 1, s)
                .map_err(|e| e.to_string())?;
            b.emit_arena_input("$c1", a1, 1, s)
                .map_err(|e| e.to_string())?;
            b.emit_arena_input("$c2", a2, 1, s)
                .map_err(|e| e.to_string())?;
            b.emit_const_f64("$k0", 1.25, s)
                .map_err(|e| e.to_string())?;
            b.emit_const_f64("$k1", 0.5, s).map_err(|e| e.to_string())?;

            let mut col_vars = vec!["$c0".to_owned(), "$c1".to_owned(), "$c2".to_owned()];
            let const_vars = ["$k0", "$k1"];
            let step_count = 4 + ((next_u64() as usize) % 12);

            for step in 0..step_count {
                let name = format!("$v{step}");
                let r = next_u64() % 12;
                let lhs_idx = (next_u64() as usize) % col_vars.len();
                let lhs = col_vars.get(lhs_idx).cloned().unwrap_or_default();
                match r {
                    0..=4 => {
                        let op = match r {
                            0 => Opcode::Add,
                            1 => Opcode::Sub,
                            2 => Opcode::Mul,
                            3 => Opcode::Min,
                            _ => Opcode::Max,
                        };
                        let use_const = (next_u64() % 3) == 0;
                        let rhs = if use_const {
                            const_vars
                                .get((next_u64() as usize) % const_vars.len())
                                .copied()
                                .unwrap_or("$k0")
                                .to_owned()
                        } else {
                            let rhs_idx = (next_u64() as usize) % col_vars.len();
                            col_vars.get(rhs_idx).cloned().unwrap_or_default()
                        };
                        b.emit_binary_op(&name, op, TypeLane::F64X8, &lhs, &rhs, s)
                            .map_err(|e| e.to_string())?;
                    }
                    5 => {
                        // Safe non-zero denominator via `Abs(rhs) + 1.25`
                        let rhs_idx = (next_u64() as usize) % col_vars.len();
                        let rhs = col_vars.get(rhs_idx).cloned().unwrap_or_default();
                        let abs_rhs = format!("$absd{step}");
                        let den = format!("$den{step}");
                        b.emit_unary_op(&abs_rhs, Opcode::Abs, TypeLane::F64X8, &rhs, s)
                            .map_err(|e| e.to_string())?;
                        b.emit_binary_op(&den, Opcode::Add, TypeLane::F64X8, &abs_rhs, "$k0", s)
                            .map_err(|e| e.to_string())?;
                        b.emit_binary_op(&name, Opcode::Div, TypeLane::F64X8, &lhs, &den, s)
                            .map_err(|e| e.to_string())?;
                    }
                    6 => {
                        b.emit_unary_op(&name, Opcode::Abs, TypeLane::F64X8, &lhs, s)
                            .map_err(|e| e.to_string())?;
                    }
                    7 => {
                        let abs_name = format!("$abs{step}");
                        b.emit_unary_op(&abs_name, Opcode::Abs, TypeLane::F64X8, &lhs, s)
                            .map_err(|e| e.to_string())?;
                        b.emit_unary_op(&name, Opcode::Sqrt, TypeLane::F64X8, &abs_name, s)
                            .map_err(|e| e.to_string())?;
                    }
                    8 => {
                        let op = if (next_u64() & 1) == 0 {
                            Opcode::Floor
                        } else {
                            Opcode::Ceil
                        };
                        b.emit_unary_op(&name, op, TypeLane::F64X8, &lhs, s)
                            .map_err(|e| e.to_string())?;
                    }
                    9 => {
                        // Positive domain `Abs(lhs) + 0.5` for `Ln`
                        let abs_l = format!("$absl{step}");
                        let pos_l = format!("$posl{step}");
                        b.emit_unary_op(&abs_l, Opcode::Abs, TypeLane::F64X8, &lhs, s)
                            .map_err(|e| e.to_string())?;
                        b.emit_binary_op(&pos_l, Opcode::Add, TypeLane::F64X8, &abs_l, "$k1", s)
                            .map_err(|e| e.to_string())?;
                        b.emit_unary_op(&name, Opcode::Ln, TypeLane::F64X8, &pos_l, s)
                            .map_err(|e| e.to_string())?;
                    }
                    10 => {
                        // Bounded domain `Min(Max(lhs, 0.5), 1.25)` for `Exp`
                        let lo_b = format!("$lob{step}");
                        let cl_b = format!("$clb{step}");
                        b.emit_binary_op(&lo_b, Opcode::Max, TypeLane::F64X8, &lhs, "$k1", s)
                            .map_err(|e| e.to_string())?;
                        b.emit_binary_op(&cl_b, Opcode::Min, TypeLane::F64X8, &lo_b, "$k0", s)
                            .map_err(|e| e.to_string())?;
                        b.emit_unary_op(&name, Opcode::Exp, TypeLane::F64X8, &cl_b, s)
                            .map_err(|e| e.to_string())?;
                    }
                    _ => {
                        let m_name = format!("$m{step}");
                        let cmp_op = match next_u64() % 3 {
                            0 => Opcode::CmpGt,
                            1 => Opcode::CmpLt,
                            _ => Opcode::CmpEq,
                        };
                        b.emit_binary_op(&m_name, cmp_op, TypeLane::MASKX8, &lhs, "$k0", s)
                            .map_err(|e| e.to_string())?;
                        b.emit_binary_op(
                            &name,
                            Opcode::SelectZero,
                            TypeLane::F64X8,
                            &m_name,
                            &lhs,
                            s,
                        )
                        .map_err(|e| e.to_string())?;
                    }
                }
                col_vars.push(name);
            }

            let last_col = col_vars.last().cloned().unwrap_or_default();
            let red_op = match case_idx % 3 {
                0 => Opcode::ReduceSum,
                1 => Opcode::ReduceMax,
                _ => Opcode::ReduceMin,
            };
            b.emit_unary_op("$out", red_op, TypeLane::F64_SCALAR, &last_col, s)
                .map_err(|e| e.to_string())?;
            let prog = b.finish("$out").map_err(|e| e.to_string())?;

            let rep0 = execute_tier0_interpreter(&prog, &[&col0, &col1, &col2])
                .map_err(|e| e.to_string())?;
            let rep1 =
                execute_tier1_stencil(&prog, &[&col0, &col1, &col2]).map_err(|e| e.to_string())?;
            let rep2 =
                execute_tier2_fused(&prog, &[&col0, &col1, &col2]).map_err(|e| e.to_string())?;
            let RuntimeValue::Scalar(v0) = rep0.output else {
                return Err("expected scalar output".to_owned());
            };
            let RuntimeValue::Scalar(v1) = rep1.output else {
                return Err("expected scalar output".to_owned());
            };
            let RuntimeValue::Scalar(v2) = rep2.output else {
                return Err("expected scalar output".to_owned());
            };

            crate::aot::compile_rl_to_executable(&prog, &exe_path).map_err(|e| e.to_string())?;
            let vaot = crate::aot::run_compiled_executable(&exe_path, &data_path)
                .map_err(|e| e.to_string())?;

            let tol = v0.abs().max(1.0) * 1e-11;
            assert!(
                (v0 - v1).abs() <= tol && (v0 - v2).abs() <= tol && (v0 - vaot).abs() <= tol,
                "fuzz case {case_idx} mismatch: Tier0={v0}, Tier1={v1}, Tier2={v2}, AOT={vaot}"
            );
        }

        let _ = std::fs::remove_file(&exe_path);
        let _ = std::fs::remove_file(&data_path);
        Ok(())
    }

    #[test]
    fn test_p1_horner50_register_allocated_aot_equivalence() -> Result<(), String> {
        let elem_count = 1024usize;
        let col_x: Vec<f64> = (0..elem_count)
            .map(|i| 0.5 + ((i % 16) as f64) * 0.025)
            .collect();

        let mut b = SymbolicGraphBuilder::new(CAP_NONE);
        let a0 = b.add_arena(elem_count as u32, TypeLane::F64X8, false);
        let s = ScheduleHint {
            fusion_group: 1,
            policy: ExecPolicy::SimdStream,
        };
        b.emit_arena_input("$x", a0, 1, s)
            .map_err(|e| e.to_string())?;
        b.emit_const_f64("$c0", 1.000_001, s)
            .map_err(|e| e.to_string())?;
        b.emit_const_f64("$c1", 0.999_999, s)
            .map_err(|e| e.to_string())?;

        let mut acc_var = "$c0".to_owned();
        for step in 0..50usize {
            let mul_name = format!("$m{step}");
            let add_name = format!("$a{step}");
            let c_ref = if (step & 1) == 0 { "$c1" } else { "$c0" };
            b.emit_binary_op(&mul_name, Opcode::Mul, TypeLane::F64X8, &acc_var, "$x", s)
                .map_err(|e| e.to_string())?;
            b.emit_binary_op(&add_name, Opcode::Add, TypeLane::F64X8, &mul_name, c_ref, s)
                .map_err(|e| e.to_string())?;
            acc_var = add_name;
        }
        b.emit_unary_op("$sum", Opcode::ReduceSum, TypeLane::F64_SCALAR, &acc_var, s)
            .map_err(|e| e.to_string())?;
        let prog = b.finish("$sum").map_err(|e| e.to_string())?;
        assert_eq!(prog.nodes.len(), 104);

        let rep0 = execute_tier0_interpreter(&prog, &[&col_x]).map_err(|e| e.to_string())?;
        let rep2 = execute_tier2_fused(&prog, &[&col_x]).map_err(|e| e.to_string())?;
        let RuntimeValue::Scalar(v0) = rep0.output else {
            return Err("expected scalar output".to_owned());
        };
        let RuntimeValue::Scalar(v2) = rep2.output else {
            return Err("expected scalar output".to_owned());
        };

        let pid = std::process::id();
        let exe_path = std::env::temp_dir().join(format!("rul_test_p1_horner50_bin_{pid}"));
        let data_path = std::env::temp_dir().join(format!("rul_test_p1_horner50_data_{pid}.bin"));
        let report =
            crate::aot::compile_rl_to_executable(&prog, &exe_path).map_err(|e| e.to_string())?;
        assert!(report.simd_vectorized);
        if cfg!(target_arch = "x86_64") {
            assert!(report.avx2_vectorized);
        }
        crate::aot::write_arena_data_file(&data_path, &[&col_x]).map_err(|e| e.to_string())?;
        let vaot = crate::aot::run_compiled_executable(&exe_path, &data_path)
            .map_err(|e| e.to_string())?;
        let _ = std::fs::remove_file(&exe_path);
        let _ = std::fs::remove_file(&data_path);

        let tol = v0.abs().max(1.0) * 1e-11;
        assert!(
            (v0 - v2).abs() <= tol && (v0 - vaot).abs() <= tol,
            "Horner-50 mismatch: Tier0={v0}, Tier2={v2}, AOT={vaot}"
        );
        Ok(())
    }

    #[test]
    fn test_p1_register_allocator_spill_and_edge_cases_torture_suite() -> Result<(), String> {
        let pid = std::process::id();
        let exe_path = std::env::temp_dir().join(format!("rul_test_p1_torture_bin_{pid}"));
        let data_path = std::env::temp_dir().join(format!("rul_test_p1_torture_data_{pid}.bin"));
        let s = ScheduleHint::UNFUSED;

        let check_all_tiers =
            |label: &str, prog: &RulProgram, cols: &[&[f64]]| -> Result<(), String> {
                let rep0 = execute_tier0_interpreter(prog, cols).map_err(|e| e.to_string())?;
                let rep1 = execute_tier1_stencil(prog, cols).map_err(|e| e.to_string())?;
                let rep2 = execute_tier2_fused(prog, cols).map_err(|e| e.to_string())?;
                let RuntimeValue::Scalar(v0) = rep0.output else {
                    return Err(format!("{label}: expected scalar in Tier 0"));
                };
                let RuntimeValue::Scalar(v1) = rep1.output else {
                    return Err(format!("{label}: expected scalar in Tier 1"));
                };
                let RuntimeValue::Scalar(v2) = rep2.output else {
                    return Err(format!("{label}: expected scalar in Tier 2"));
                };
                crate::aot::compile_rl_to_executable(prog, &exe_path).map_err(|e| e.to_string())?;
                crate::aot::write_arena_data_file(&data_path, cols).map_err(|e| e.to_string())?;
                let vaot = crate::aot::run_compiled_executable(&exe_path, &data_path)
                    .map_err(|e| e.to_string())?;
                let tol = v0.abs().max(1.0) * 1e-11;
                if (v0 - v1).abs() > tol || (v0 - v2).abs() > tol || (v0 - vaot).abs() > tol {
                    return Err(format!(
                        "{label} mismatch: Tier0={v0}, Tier1={v1}, Tier2={v2}, AOT={vaot}"
                    ));
                }
                Ok(())
            };

        // 1. Spill torture (> 12 live columns): 16 live `Sub` columns consumed in reverse order via `Div`/`Add`
        {
            let elem_count = 20usize; // 2*8 + 4 scalar tail
            let col_x: Vec<f64> = (0..elem_count).map(|i| 10.0 + (i as f64) * 0.5).collect();
            let mut b = SymbolicGraphBuilder::new(CAP_NONE);
            let a0 = b.add_arena(elem_count as u32, TypeLane::F64X8, false);
            b.emit_arena_input("$x", a0, 1, s)
                .map_err(|e| e.to_string())?;
            let mut live_cols = Vec::with_capacity(16);
            for k in 0..16usize {
                let cname = format!("$c{k}");
                let sname = format!("$sub{k}");
                b.emit_const_f64(&cname, (k as f64) * 0.25 + 1.0, s)
                    .map_err(|e| e.to_string())?;
                b.emit_binary_op(&sname, Opcode::Sub, TypeLane::F64X8, "$x", &cname, s)
                    .map_err(|e| e.to_string())?;
                live_cols.push(sname);
            }
            let mut acc = live_cols.get(15).cloned().unwrap_or_default();
            for k in (0..15usize).rev() {
                let rhs = live_cols.get(k).cloned().unwrap_or_default();
                let dname = format!("$div{k}");
                let aname = format!("$acc{k}");
                b.emit_binary_op(&dname, Opcode::Div, TypeLane::F64X8, &acc, &rhs, s)
                    .map_err(|e| e.to_string())?;
                b.emit_binary_op(&aname, Opcode::Add, TypeLane::F64X8, &dname, &rhs, s)
                    .map_err(|e| e.to_string())?;
                acc = aname;
            }
            b.emit_unary_op("$out", Opcode::ReduceSum, TypeLane::F64_SCALAR, &acc, s)
                .map_err(|e| e.to_string())?;
            let prog = b.finish("$out").map_err(|e| e.to_string())?;
            check_all_tiers("case1_spill_16_live_reverse_div", &prog, &[&col_x])?;
        }

        // 2. Unary (`Ln`, `Exp`, `Abs`, `Sqrt`, `Floor`, `Ceil`) with register operand reused later
        {
            let elem_count = 20usize;
            let col_x: Vec<f64> = (0..elem_count).map(|i| -1.75 + (i as f64) * 0.2).collect();
            let mut b = SymbolicGraphBuilder::new(CAP_NONE);
            let a0 = b.add_arena(elem_count as u32, TypeLane::F64X8, false);
            b.emit_arena_input("$x", a0, 1, s)
                .map_err(|e| e.to_string())?;
            b.emit_const_f64("$two", 2.0, s)
                .map_err(|e| e.to_string())?;
            b.emit_unary_op("$abs", Opcode::Abs, TypeLane::F64X8, "$x", s)
                .map_err(|e| e.to_string())?;
            b.emit_binary_op("$pos", Opcode::Add, TypeLane::F64X8, "$abs", "$two", s)
                .map_err(|e| e.to_string())?;
            // `$pos` stays in a YMM register and is used by `Ln`, `Exp`, `Sqrt`, `Floor`, `Ceil`, AND a trailing `Add`!
            b.emit_unary_op("$ln", Opcode::Ln, TypeLane::F64X8, "$pos", s)
                .map_err(|e| e.to_string())?;
            b.emit_unary_op("$exp", Opcode::Exp, TypeLane::F64X8, "$ln", s)
                .map_err(|e| e.to_string())?;
            b.emit_unary_op("$sq", Opcode::Sqrt, TypeLane::F64X8, "$pos", s)
                .map_err(|e| e.to_string())?;
            b.emit_unary_op("$fl", Opcode::Floor, TypeLane::F64X8, "$pos", s)
                .map_err(|e| e.to_string())?;
            b.emit_unary_op("$cl", Opcode::Ceil, TypeLane::F64X8, "$x", s)
                .map_err(|e| e.to_string())?;
            b.emit_binary_op("$s1", Opcode::Add, TypeLane::F64X8, "$exp", "$sq", s)
                .map_err(|e| e.to_string())?;
            b.emit_binary_op("$s2", Opcode::Add, TypeLane::F64X8, "$fl", "$cl", s)
                .map_err(|e| e.to_string())?;
            b.emit_binary_op("$s3", Opcode::Add, TypeLane::F64X8, "$s1", "$s2", s)
                .map_err(|e| e.to_string())?;
            b.emit_binary_op("$s4", Opcode::Add, TypeLane::F64X8, "$s3", "$pos", s)
                .map_err(|e| e.to_string())?;
            b.emit_unary_op("$out", Opcode::ReduceSum, TypeLane::F64_SCALAR, "$s4", s)
                .map_err(|e| e.to_string())?;
            let prog = b.finish("$out").map_err(|e| e.to_string())?;
            check_all_tiers("case2_unary_x87_and_abs_with_reuse", &prog, &[&col_x])?;
        }

        // 3. Dual `ArenaSlice` with distinct `bound_lo` offsets (`lo=2..14` and `lo=4..16`, both len 12)
        {
            let col_a: Vec<f64> = (0..16).map(|i| (i as f64) * 1.5 + 1.0).collect();
            let col_b: Vec<f64> = (0..16).map(|i| 100.0 - (i as f64) * 2.0).collect();
            let rul = "\
                arena 0 len=16 lane=f64x8
                arena 1 len=16 lane=f64x8
                proof 1 rule=slice_bounds target=0 lo=2 hi=14 witness=0
                proof 2 rule=slice_bounds target=1 lo=4 hi=16 witness=0
                node $a = ArenaInput f64x8 a=0
                node $b = ArenaInput f64x8 a=1
                node $sa = ArenaSlice f64x8 proof=1 a=$a
                node $sb = ArenaSlice f64x8 proof=2 a=$b
                node $m = Mul f64x8 a=$sa b=$sb
                node $out = ReduceSum f64x1 a=$m
                output $out
            ";
            let prog = crate::transpiler::assemble_rul(rul).map_err(|e| e.to_string())?;
            check_all_tiers(
                "case3_dual_arena_slice_distinct_offsets",
                &prog,
                &[&col_a, &col_b],
            )?;
        }

        // 4. Nested `ArenaSlice(ArenaSlice)`: base len 16 -> slice1 lo=2..14 (len 12) -> slice2 lo=3..11 (len 8)
        {
            let col_a: Vec<f64> = (0..16).map(|i| ((i + 1) as f64) * 3.25).collect();
            let rul = "\
                arena 0 len=16 lane=f64x8
                proof 1 rule=slice_bounds target=0 lo=2 hi=14 witness=0
                proof 2 rule=slice_bounds target=0 lo=3 hi=11 witness=0
                node $a = ArenaInput f64x8 a=0
                node $s1 = ArenaSlice f64x8 proof=1 a=$a
                node $s2 = ArenaSlice f64x8 proof=2 a=$s1
                node $out = ReduceSum f64x1 a=$s2
                output $out
            ";
            let prog = crate::transpiler::assemble_rul(rul).map_err(|e| e.to_string())?;
            check_all_tiers("case4_nested_arena_slice", &prog, &[&col_a])?;
        }

        // 5. `Gather(ArenaSlice)` valid + runtime OOB when index >= slice_len (even if < base_arena_len)
        {
            let col_a: Vec<f64> = (0..16).map(|i| (i as f64) * 10.0).collect();
            let idx_ok: Vec<f64> = vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 0.0, 2.0];
            let idx_oob: Vec<f64> = vec![0.0, 1.0, 8.0, 3.0, 4.0, 5.0, 6.0, 7.0, 0.0, 2.0]; // 8.0 >= slice len 8!
            let rul = "\
                arena 0 len=16 lane=f64x8
                arena 1 len=10 lane=f64x8
                proof 1 rule=slice_bounds target=0 lo=4 hi=12 witness=0
                proof 2 rule=gather_bounds target=0 lo=0 hi=8 witness=1
                node $a = ArenaInput f64x8 a=0
                node $idx = ArenaInput f64x8 a=1
                node $slice = ArenaSlice f64x8 proof=1 a=$a
                node $gat = Gather f64x8 proof=2 a=$slice b=$idx
                node $out = ReduceSum f64x1 a=$gat
                output $out
            ";
            let prog = crate::transpiler::assemble_rul(rul).map_err(|e| e.to_string())?;
            check_all_tiers(
                "case5_gather_on_arena_slice_valid",
                &prog,
                &[&col_a, &idx_ok],
            )?;

            assert!(matches!(
                execute_tier0_interpreter(&prog, &[&col_a, &idx_oob]),
                Err(crate::engine::ExecError::GatherIndexOutOfBounds { .. })
            ));
            assert!(matches!(
                execute_tier2_fused(&prog, &[&col_a, &idx_oob]),
                Err(crate::engine::ExecError::GatherIndexOutOfBounds { .. })
            ));
            crate::aot::write_arena_data_file(&data_path, &[&col_a, &idx_oob])
                .map_err(|e| e.to_string())?;
            assert!(matches!(
                crate::aot::run_compiled_executable(&exe_path, &data_path),
                Err(crate::aot::AotError::GatherOutOfBounds)
            ));
        }

        // 6. Multi-reduction (`ReduceSum` + `ReduceMax` + `ReduceMin`) + post-reduction scalar DAG
        {
            let col_a: Vec<f64> = (0..20).map(|i| (i as f64) * 1.25 + 2.0).collect();
            let rul = "\
                arena 0 len=20 lane=f64x8
                node $a = ArenaInput f64x8 a=0
                node $sum = ReduceSum f64x1 a=$a
                node $max = ReduceMax f64x1 a=$a
                node $min = ReduceMin f64x1 a=$a
                node $diff = Sub f64x1 a=$max b=$min
                node $num = Add f64x1 a=$sum b=$diff
                node $out = Div f64x1 a=$num b=$min
                output $out
            ";
            let prog = crate::transpiler::assemble_rul(rul).map_err(|e| e.to_string())?;
            check_all_tiers("case6_multi_reduction_post_scalar", &prog, &[&col_a])?;
        }

        // 7. `a == b` at `last_use` (`Mul($v, $v)`) + `CmpGt`/`CmpLt`/`CmpEq`/`MaskAnd`/`MaskOr`/`SelectZero`
        {
            let col_a: Vec<f64> = (0..20).map(|i| (i as f64) - 8.0).collect();
            let rul = "\
                arena 0 len=20 lane=f64x8
                node $a = ArenaInput f64x8 a=0
                node $c1 = ConstF64 f64x1 const=2.0
                node $c2 = ConstF64 f64x1 const=25.0
                node $v = Add f64x8 a=$a b=$c1
                node $sq = Mul f64x8 a=$v b=$v
                node $mgt = CmpGt maskx8 a=$sq b=$c1
                node $mlt = CmpLt maskx8 a=$sq b=$c2
                node $meq = CmpEq maskx8 a=$sq b=$c2
                node $mand = MaskAnd maskx8 a=$mgt b=$mlt
                node $mor = MaskOr maskx8 a=$mand b=$meq
                node $sel = SelectZero f64x8 a=$mor b=$sq
                node $out = ReduceSum f64x1 a=$sel
                output $out
            ";
            let prog = crate::transpiler::assemble_rul(rul).map_err(|e| e.to_string())?;
            check_all_tiers("case7_self_mul_last_use_and_masks", &prog, &[&col_a])?;
        }

        // 8. `Gather` float edge cases: `-0.0` (accepted as index 0), `1e20` (rejected), `NaN` (rejected)
        {
            let col_a: Vec<f64> = vec![42.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0];
            let idx_neg_zero: Vec<f64> = vec![-0.0, 1.0, -0.0, 2.0];
            let rul = "\
                arena 0 len=8 lane=f64x8
                arena 1 len=4 lane=f64x4
                proof 1 rule=gather_bounds target=0 lo=0 hi=8 witness=1
                node $a = ArenaInput f64x8 a=0
                node $idx = ArenaInput f64x4 a=1
                node $gat = Gather f64x4 proof=1 a=$a b=$idx
                node $out = ReduceSum f64x1 a=$gat
                output $out
            ";
            let prog = crate::transpiler::assemble_rul(rul).map_err(|e| e.to_string())?;
            check_all_tiers(
                "case8_gather_neg_zero_valid",
                &prog,
                &[&col_a, &idx_neg_zero],
            )?;

            for bad_idx in [[0.0, 1e20, 1.0, 2.0], [0.0, f64::NAN, 1.0, 2.0]] {
                assert!(matches!(
                    execute_tier0_interpreter(&prog, &[&col_a, &bad_idx]),
                    Err(crate::engine::ExecError::GatherIndexOutOfBounds { .. })
                ));
                crate::aot::write_arena_data_file(&data_path, &[&col_a, &bad_idx])
                    .map_err(|e| e.to_string())?;
                assert!(matches!(
                    crate::aot::run_compiled_executable(&exe_path, &data_path),
                    Err(crate::aot::AotError::GatherOutOfBounds)
                ));
            }
        }

        let _ = std::fs::remove_file(&exe_path);
        let _ = std::fs::remove_file(&data_path);
        Ok(())
    }

    #[test]
    fn test_p1b_explicit_fma_opcode_all_tiers_and_aot_horner50() -> Result<(), String> {
        let pid = std::process::id();
        let exe_path = std::env::temp_dir().join(format!("rul_test_p1b_fma_{pid}"));
        let data_path = std::env::temp_dir().join(format!("rul_test_p1b_fma_{pid}.bin"));

        // 1. Verify `.rul` <-> `.rl` round-trip and single-rounded IEEE-754 FMA precision
        //    on `(1 + 2^-27) * (1 + 2^-27) - 1`, where un-fused `Mul + Add` loses the `2^-54` term!
        let eps = f64::from_bits(0x3E40_0000_0000_0000); // 2^-27
        let a_val = 1.0_f64 + eps;
        let col_x: Vec<f64> = vec![a_val; 11]; // 2 AVX2 vectors (8) + 3 scalar tail
        let rul_single_round = "\
            arena 0 len=11 lane=f64x8
            node $x = ArenaInput f64x8 a=0
            node $neg1 = ConstF64 f64x1 const=-1.0
            node $fma = Fma f64x8 a=$x b=$x c=$neg1
            node $sum = ReduceSum f64x1 a=$fma
            node $scale = ConstF64 f64x1 const=2.0
            node $bias = ConstF64 f64x1 const=0.25
            node $out = Fma f64x1 a=$sum b=$scale c=$bias
            output $out
        ";
        let prog_sr =
            crate::transpiler::assemble_rul(rul_single_round).map_err(|e| e.to_string())?;
        let rul_decompiled = crate::transpiler::program_to_rul(&prog_sr);
        assert!(rul_decompiled.contains("Fma"));
        let prog_re =
            crate::transpiler::assemble_rul(&rul_decompiled).map_err(|e| e.to_string())?;
        assert_eq!(prog_sr, prog_re);
        let disasm = crate::transpiler::disassemble_rl(&prog_sr);
        assert!(disasm.contains("Fma"));

        let expected_elem = a_val.mul_add(a_val, -1.0);
        let unfused_elem = (a_val * a_val) - 1.0;
        assert_ne!(
            expected_elem.to_bits(),
            unfused_elem.to_bits(),
            "test input must distinguish single-rounded FMA from two-rounding Mul+Add"
        );
        let expected_out = (expected_elem * 11.0).mul_add(2.0, 0.25);

        let RuntimeValue::Scalar(s0) = execute_tier0_interpreter(&prog_sr, &[&col_x])
            .map_err(|e| e.to_string())?
            .output
        else {
            return Err("Tier 0 did not return Scalar".to_owned());
        };
        let RuntimeValue::Scalar(s1) = execute_tier1_stencil(&prog_sr, &[&col_x])
            .map_err(|e| e.to_string())?
            .output
        else {
            return Err("Tier 1 did not return Scalar".to_owned());
        };
        let RuntimeValue::Scalar(s2) = execute_tier2_fused(&prog_sr, &[&col_x])
            .map_err(|e| e.to_string())?
            .output
        else {
            return Err("Tier 2 did not return Scalar".to_owned());
        };
        let _rep =
            crate::aot::compile_rl_to_executable(&prog_sr, &exe_path).map_err(|e| e.to_string())?;
        crate::aot::write_arena_data_file(&data_path, &[&col_x]).map_err(|e| e.to_string())?;
        let s_aot = crate::aot::run_compiled_executable(&exe_path, &data_path)
            .map_err(|e| e.to_string())?;

        assert_eq!(s0.to_bits(), expected_out.to_bits());
        assert_eq!(s1.to_bits(), expected_out.to_bits());
        assert_eq!(s2.to_bits(), expected_out.to_bits());
        assert_eq!(s_aot.to_bits(), expected_out.to_bits());

        // 2. Verify all register allocation operand-placement branches in `Opcode::Fma`:
        //    - `dst_reg == reg_a` (`acc` in `a`)
        //    - `dst_reg == reg_b` (`acc` in `b`)
        //    - `Some(dst_reg) == opt_rc` (`acc` in `c`, emitting `vfmadd231pd`)
        //    - `else` (`a`, `b`, `c` all live after `Fma`, emitting `vmovapd` + `vfmadd213pd`)
        let rul_branches = "\
            arena 0 len=11 lane=f64x8
            node $x = ArenaInput f64x8 a=0
            node $c1 = ConstF64 f64x1 const=1.25
            node $c2 = ConstF64 f64x1 const=-0.75
            node $u = Add f64x8 a=$x b=$c1
            node $v = Sub f64x8 a=$x b=$c2
            node $w = Mul f64x8 a=$x b=$c1
            node $f_else = Fma f64x8 a=$u b=$v c=$w
            node $keep_uvw = Add f64x8 a=$u b=$v
            node $keep_all = Add f64x8 a=$keep_uvw b=$w
            node $f_in_a = Fma f64x8 a=$f_else b=$x c=$c1
            node $f_in_b = Fma f64x8 a=$x b=$f_in_a c=$c2
            node $f_in_c = Fma f64x8 a=$x b=$keep_all c=$f_in_b
            node $out = ReduceSum f64x1 a=$f_in_c
            output $out
        ";
        let prog_br = crate::transpiler::assemble_rul(rul_branches).map_err(|e| e.to_string())?;
        let RuntimeValue::Scalar(br_t0) = execute_tier0_interpreter(&prog_br, &[&col_x])
            .map_err(|e| e.to_string())?
            .output
        else {
            return Err("Tier 0 did not return Scalar".to_owned());
        };
        let RuntimeValue::Scalar(br_t2) = execute_tier2_fused(&prog_br, &[&col_x])
            .map_err(|e| e.to_string())?
            .output
        else {
            return Err("Tier 2 did not return Scalar".to_owned());
        };
        crate::aot::compile_rl_to_executable(&prog_br, &exe_path).map_err(|e| e.to_string())?;
        let br_aot = crate::aot::run_compiled_executable(&exe_path, &data_path)
            .map_err(|e| e.to_string())?;
        assert!((br_t2 - br_t0).abs() <= 1e-12 * br_t0.abs().max(1.0));
        assert!((br_aot - br_t0).abs() <= 1e-12 * br_t0.abs().max(1.0));

        // 3. Verify 50-Step Horner Polynomial using explicit `Opcode::Fma` (`54` nodes vs `104` nodes)
        let elem_count: u32 = 1_027;
        let sched = ScheduleHint {
            fusion_group: 1,
            policy: ExecPolicy::SimdStream,
        };
        let mut b_fma = SymbolicGraphBuilder::new(CAP_NONE);
        let a0 = b_fma.add_arena(elem_count, TypeLane::F64X8, false);
        b_fma
            .emit_arena_input("$x", a0, 1, sched)
            .map_err(|e| e.to_string())?;
        b_fma
            .emit_const_f64("$c0", 1.000_001, sched)
            .map_err(|e| e.to_string())?;
        b_fma
            .emit_const_f64("$c1", 0.999_999, sched)
            .map_err(|e| e.to_string())?;
        let mut acc = "$c0".to_owned();
        for step in 0..50usize {
            let f = format!("$f{step}");
            let c = if (step & 1) == 0 { "$c1" } else { "$c0" };
            b_fma
                .emit_fma_op(&f, TypeLane::F64X8, &acc, "$x", c, sched)
                .map_err(|e| e.to_string())?;
            acc = f;
        }
        b_fma
            .emit_unary_op("$sum", Opcode::ReduceSum, TypeLane::F64_SCALAR, &acc, sched)
            .map_err(|e| e.to_string())?;
        let prog_h50_fma = b_fma.finish("$sum").map_err(|e| e.to_string())?;
        assert_eq!(prog_h50_fma.nodes.len(), 54);

        let xs: Vec<f64> = (0..elem_count)
            .map(|i| 0.5 + (f64::from(i % 16) * 0.025))
            .collect();
        let RuntimeValue::Scalar(h_t0) = execute_tier0_interpreter(&prog_h50_fma, &[&xs])
            .map_err(|e| e.to_string())?
            .output
        else {
            return Err("Tier 0 did not return Scalar".to_owned());
        };
        let RuntimeValue::Scalar(h_t2) = execute_tier2_fused(&prog_h50_fma, &[&xs])
            .map_err(|e| e.to_string())?
            .output
        else {
            return Err("Tier 2 did not return Scalar".to_owned());
        };
        // `Native` emits the bare FMA3 instruction on this host; profiles that do
        // not guarantee FMA3 add a CPU check and a software path to each binary.
        let rep_h50_fma = crate::aot::compile_rl_to_executable_with_options(
            &prog_h50_fma,
            &exe_path,
            crate::aot::AotCompileOptions {
                target_cpu: crate::aot::TargetCpu::Native,
                ..Default::default()
            },
        )
        .map_err(|e| e.to_string())?;
        crate::aot::write_arena_data_file(&data_path, &[&xs]).map_err(|e| e.to_string())?;
        let h_aot = crate::aot::run_compiled_executable(&exe_path, &data_path)
            .map_err(|e| e.to_string())?;

        assert!(rep_h50_fma.simd_vectorized);
        if cfg!(target_arch = "x86_64") {
            assert!(rep_h50_fma.avx2_vectorized);
        }
        // 50 single-instruction `vfmadd213pd` steps must produce a much smaller binary
        // (< 3,000B ELF64/Mach-O, < 3,600B PE32+ with appended Win32 loader/stdout helpers)
        // than the 104-node `Mul+Add` Horner-50 (`3,713B` ELF64 / `4,261B` PE32+).
        let max_fma_bytes: usize = if crate::aot::AotTarget::host().is_pe() {
            3_600
        } else {
            3_000
        };
        assert!(
            rep_h50_fma.machine_code_bytes < max_fma_bytes,
            "expected compact FMA machine code < {max_fma_bytes}B, got {}B",
            rep_h50_fma.machine_code_bytes
        );
        assert!((h_t2 - h_t0).abs() / h_t0.abs().max(1.0) < 1e-12);
        assert!((h_aot - h_t0).abs() / h_t0.abs().max(1.0) < 1e-12);

        // 4. Verify `Opcode::Fma` 16-bit operand `b`/`c` index boundary (`u16::MAX = 65,535` succeeds; `> 65,535` errors)
        let mut b_large = SymbolicGraphBuilder::new(CAP_NONE);
        let a_large = b_large.add_arena(4, TypeLane::F64X8, false);
        b_large
            .emit_arena_input("$x", a_large, 1, sched)
            .map_err(|e| e.to_string())?;
        for idx in 1..=65_536usize {
            b_large
                .emit_const_f64(&format!("$c{idx}"), 1.0, sched)
                .map_err(|e| e.to_string())?;
        }
        // Node `#65535` (`$c65535`) fits in `u16::MAX` and must succeed for both `b` and `c`:
        b_large
            .emit_fma_op(
                "$ok_65535",
                TypeLane::F64X8,
                "$x",
                "$c65535",
                "$c65535",
                sched,
            )
            .map_err(|e| e.to_string())?;
        // Node `#65536` (`$c65536`) exceeds `u16::MAX` and must be rejected for `b` and `c`:
        let err_b = b_large.emit_fma_op("$bad_b", TypeLane::F64X8, "$x", "$c65536", "$c1", sched);
        assert_eq!(
            err_b,
            Err(crate::transpiler::TranspileError::FmaOperandIndexOverflow {
                symbol: "$c65536".to_owned(),
                node_idx: 65_536,
            })
        );
        let err_c = b_large.emit_fma_op("$bad_c", TypeLane::F64X8, "$x", "$c1", "$c65536", sched);
        assert_eq!(
            err_c,
            Err(crate::transpiler::TranspileError::FmaOperandIndexOverflow {
                symbol: "$c65536".to_owned(),
                node_idx: 65_536,
            })
        );
        // Numeric index `> 65,535` in `.rul` text assembly must also return `FmaOperandIndexOverflow`:
        let rul_overflow = "\
            arena 0 len=4 lane=f64x4
            node $x = ArenaInput f64x4 a=0
            node $c = ConstF64 f64x1 const=1.0
            node $fma = Fma f64x4 a=$x b=$c c=69999
            output $fma
        ";
        assert_eq!(
            crate::transpiler::assemble_rul(rul_overflow),
            Err(crate::transpiler::RulError::Symbol(
                crate::transpiler::TranspileError::FmaOperandIndexOverflow {
                    symbol: "69999".to_owned(),
                    node_idx: 69_999,
                }
            ))
        );
        // Missing `c=` operand in `.rul` text assembly must be rejected rather than defaulting to node `#0`:
        let rul_missing_c = "\
            arena 0 len=4 lane=f64x4
            node $x = ArenaInput f64x4 a=0
            node $c = ConstF64 f64x1 const=1.0
            node $fma = Fma f64x4 a=$x b=$c
            output $fma
        ";
        assert!(matches!(
            crate::transpiler::assemble_rul(rul_missing_c),
            Err(crate::transpiler::RulError::LineParse { line: 4, .. })
        ));

        let _ = std::fs::remove_file(&exe_path);
        let _ = std::fs::remove_file(&data_path);
        Ok(())
    }

    #[test]
    fn test_p1b_vectorized_avx2_ln_and_exp_precision_and_ieee754_edge_cases() -> Result<(), String>
    {
        let pid = std::process::id();
        let exe_path = std::env::temp_dir().join(format!("rul_test_p1b_math_{pid}"));
        let data_path = std::env::temp_dir().join(format!("rul_test_p1b_math_{pid}.bin"));

        // 1. Precision across wide dynamic range (1,027 elements = 256 AVX2 vectors + 3 scalar tail)
        //    with live `ymm2`/`ymm3` columns across `Ln` and `Exp` to verify scratch save/restore.
        let n = 1_027usize;
        let col_ln_in: Vec<f64> = (0..n)
            .map(|i| {
                let frac = (i as f64 + 0.5) / (n as f64);
                // Span exponents from 2^-400 (~3.8e-121) to 2^+400 (~2.58e+120) including near-1.0 values
                let exp2 = (frac - 0.5) * 800.0;
                2.0_f64.powf(exp2) * (0.7 + 0.6 * ((i % 17) as f64 / 16.0))
            })
            .collect();
        let col_exp_in: Vec<f64> = (0..n)
            .map(|i| {
                let frac = (i as f64 + 0.5) / (n as f64);
                // Span [-700.0, +700.0]
                (frac - 0.5) * 1400.0
            })
            .collect();

        let rul_ln = format!(
            "\
            arena 0 len={n} lane=f64x8
            node $x = ArenaInput f64x8 a=0
            node $c1 = ConstF64 f64x1 const=1.5
            node $c2 = ConstF64 f64x1 const=0.25
            node $keep2 = Add f64x8 a=$x b=$c1
            node $keep3 = Sub f64x8 a=$x b=$c2
            node $lnx = Ln f64x8 a=$x
            node $comb = Add f64x8 a=$keep2 b=$keep3
            node $ratio = Div f64x8 a=$keep2 b=$comb
            node $tot = Add f64x8 a=$lnx b=$ratio
            node $out = ReduceSum f64x1 a=$tot
            output $out
            "
        );
        let prog_ln = crate::transpiler::assemble_rul(&rul_ln).map_err(|e| e.to_string())?;
        let RuntimeValue::Scalar(ln_t0) = execute_tier0_interpreter(&prog_ln, &[&col_ln_in])
            .map_err(|e| e.to_string())?
            .output
        else {
            return Err("Tier 0 did not return Scalar".to_owned());
        };
        let rep_ln =
            crate::aot::compile_rl_to_executable(&prog_ln, &exe_path).map_err(|e| e.to_string())?;
        assert!(rep_ln.simd_vectorized);
        if cfg!(target_arch = "x86_64") {
            assert!(rep_ln.avx2_vectorized);
        }
        crate::aot::write_arena_data_file(&data_path, &[&col_ln_in]).map_err(|e| e.to_string())?;
        let ln_aot = crate::aot::run_compiled_executable(&exe_path, &data_path)
            .map_err(|e| e.to_string())?;
        let ln_rel_err = (ln_aot - ln_t0).abs() / ln_t0.abs().max(1.0);
        assert!(
            ln_rel_err < 1e-13,
            "AVX2 Ln relative error too large: t0={ln_t0}, aot={ln_aot}, rel_err={ln_rel_err:e}"
        );

        let rul_exp = format!(
            "\
            arena 0 len={n} lane=f64x8
            node $x = ArenaInput f64x8 a=0
            node $c1 = ConstF64 f64x1 const=1.5
            node $c2 = ConstF64 f64x1 const=0.25
            node $keep2 = Add f64x8 a=$x b=$c1
            node $keep3 = Sub f64x8 a=$x b=$c2
            node $expx = Exp f64x8 a=$x
            node $comb = Add f64x8 a=$keep2 b=$keep3
            node $prod = Mul f64x8 a=$expx b=$comb
            node $out = ReduceMax f64x1 a=$expx
            node $s2 = ReduceMin f64x1 a=$comb
            node $final = Add f64x1 a=$out b=$s2
            output $final
            "
        );
        let prog_exp = crate::transpiler::assemble_rul(&rul_exp).map_err(|e| e.to_string())?;
        let RuntimeValue::Scalar(exp_t0) = execute_tier0_interpreter(&prog_exp, &[&col_exp_in])
            .map_err(|e| e.to_string())?
            .output
        else {
            return Err("Tier 0 did not return Scalar".to_owned());
        };
        crate::aot::compile_rl_to_executable(&prog_exp, &exe_path).map_err(|e| e.to_string())?;
        crate::aot::write_arena_data_file(&data_path, &[&col_exp_in]).map_err(|e| e.to_string())?;
        let exp_aot = crate::aot::run_compiled_executable(&exe_path, &data_path)
            .map_err(|e| e.to_string())?;
        let exp_rel_err = (exp_aot - exp_t0).abs() / exp_t0.abs().max(1.0);
        assert!(
            exp_rel_err < 1e-13,
            "AVX2 Exp relative error too large: t0={exp_t0}, aot={exp_aot}, rel_err={exp_rel_err:e}"
        );

        // Also test ReduceSum of Exp on [-10.0, +10.0] across 1,027 elements
        let col_exp_mid: Vec<f64> = (0..n)
            .map(|i| -10.0 + 20.0 * ((i as f64) / (n as f64)))
            .collect();
        let rul_exp_sum = format!(
            "\
            arena 0 len={n} lane=f64x8
            node $x = ArenaInput f64x8 a=0
            node $ex = Exp f64x8 a=$x
            node $out = ReduceSum f64x1 a=$ex
            output $out
            "
        );
        let prog_exp_sum =
            crate::transpiler::assemble_rul(&rul_exp_sum).map_err(|e| e.to_string())?;
        let RuntimeValue::Scalar(es_t0) = execute_tier0_interpreter(&prog_exp_sum, &[&col_exp_mid])
            .map_err(|e| e.to_string())?
            .output
        else {
            return Err("Tier 0 did not return Scalar".to_owned());
        };
        crate::aot::compile_rl_to_executable(&prog_exp_sum, &exe_path)
            .map_err(|e| e.to_string())?;
        crate::aot::write_arena_data_file(&data_path, &[&col_exp_mid])
            .map_err(|e| e.to_string())?;
        let es_aot = crate::aot::run_compiled_executable(&exe_path, &data_path)
            .map_err(|e| e.to_string())?;
        assert!(
            (es_aot - es_t0).abs() / es_t0.abs().max(1.0) < 1e-13,
            "AVX2 Exp sum mismatch: t0={es_t0}, aot={es_aot}"
        );

        // 2. IEEE-754 special cases inside the 4-element 256-bit AVX2 loop (`len = 4`)
        let rul_ln_4 = "\
            arena 0 len=4 lane=f64x4
            node $x = ArenaInput f64x4 a=0
            node $y = Ln f64x4 a=$x
            node $out = ReduceSum f64x1 a=$y
            output $out
        ";
        let prog_ln_4 = crate::transpiler::assemble_rul(rul_ln_4).map_err(|e| e.to_string())?;
        crate::aot::compile_rl_to_executable(&prog_ln_4, &exe_path).map_err(|e| e.to_string())?;

        for (label, vec4, check_fn) in [
            (
                "ln_pos_zero",
                [0.0, 1.0, 1.0, 1.0],
                (|v: f64| v == f64::NEG_INFINITY) as fn(f64) -> bool,
            ),
            (
                "ln_neg_zero",
                [1.0, -0.0, 1.0, 1.0],
                (|v: f64| v == f64::NEG_INFINITY) as fn(f64) -> bool,
            ),
            (
                "ln_pos_inf",
                [1.0, 1.0, f64::INFINITY, 1.0],
                (|v: f64| v == f64::INFINITY) as fn(f64) -> bool,
            ),
            (
                "ln_negative",
                [1.0, 1.0, 1.0, -2.5],
                f64::is_nan as fn(f64) -> bool,
            ),
            (
                "ln_neg_inf",
                [f64::NEG_INFINITY, 1.0, 1.0, 1.0],
                f64::is_nan as fn(f64) -> bool,
            ),
            (
                "ln_nan",
                [1.0, f64::NAN, 1.0, 1.0],
                f64::is_nan as fn(f64) -> bool,
            ),
        ] {
            crate::aot::write_arena_data_file(&data_path, &[&vec4]).map_err(|e| e.to_string())?;
            let obs = crate::aot::run_compiled_executable(&exe_path, &data_path)
                .map_err(|e| e.to_string())?;
            assert!(
                check_fn(obs),
                "AVX2 Ln special case `{label}` failed: observed={obs}"
            );
        }

        let rul_exp_4 = "\
            arena 0 len=4 lane=f64x4
            node $x = ArenaInput f64x4 a=0
            node $y = Exp f64x4 a=$x
            node $out = ReduceSum f64x1 a=$y
            output $out
        ";
        let prog_exp_4 = crate::transpiler::assemble_rul(rul_exp_4).map_err(|e| e.to_string())?;
        crate::aot::compile_rl_to_executable(&prog_exp_4, &exe_path).map_err(|e| e.to_string())?;

        for (label, vec4, check_fn) in [
            (
                "exp_underflow_zero",
                [-800.0, -900.0, f64::NEG_INFINITY, -750.0],
                (|v: f64| v == 0.0 && !v.is_sign_negative()) as fn(f64) -> bool,
            ),
            (
                "exp_overflow_inf",
                [0.0, 800.0, 0.0, 0.0],
                (|v: f64| v == f64::INFINITY) as fn(f64) -> bool,
            ),
            (
                "exp_overflow_first_inf_boundary",
                [0.0, f64::from_bits(0x4086_2E42_FEFA_39F0), 0.0, 0.0],
                (|v: f64| v == f64::INFINITY) as fn(f64) -> bool,
            ),
            (
                "exp_pos_inf",
                [0.0, 0.0, f64::INFINITY, 0.0],
                (|v: f64| v == f64::INFINITY) as fn(f64) -> bool,
            ),
            (
                "exp_nan",
                [0.0, 0.0, 0.0, f64::NAN],
                f64::is_nan as fn(f64) -> bool,
            ),
        ] {
            crate::aot::write_arena_data_file(&data_path, &[&vec4]).map_err(|e| e.to_string())?;
            let obs = crate::aot::run_compiled_executable(&exe_path, &data_path)
                .map_err(|e| e.to_string())?;
            assert!(
                check_fn(obs),
                "AVX2 Exp special case `{label}` failed: observed={obs}"
            );
        }

        // 3. Subnormal `Ln`, near-overflow `Exp` (`k = 1024`), and gradual-underflow subnormal `Exp`
        //    inside the 4-lane AVX2 loop (`len = 4`) compared against Tier 0 (`libm`)
        crate::aot::compile_rl_to_executable(&prog_ln_4, &exe_path).map_err(|e| e.to_string())?;
        for ln_sub_vec in [
            [
                1e-310_f64,
                f64::from_bits(1), // 5e-324 (min positive subnormal)
                f64::from_bits(0x000F_FFFF_FFFF_FFFF), // max subnormal
                f64::MIN_POSITIVE, // min normal (`2^-1022`)
            ],
            [1e-320_f64, 1e-315_f64, 1e-309_f64, 1.0_f64],
        ] {
            let RuntimeValue::Scalar(t0_sub) =
                execute_tier0_interpreter(&prog_ln_4, &[&ln_sub_vec])
                    .map_err(|e| e.to_string())?
                    .output
            else {
                return Err("Tier 0 did not return Scalar".to_owned());
            };
            crate::aot::write_arena_data_file(&data_path, &[&ln_sub_vec])
                .map_err(|e| e.to_string())?;
            let aot_sub = crate::aot::run_compiled_executable(&exe_path, &data_path)
                .map_err(|e| e.to_string())?;
            let rel = (aot_sub - t0_sub).abs() / t0_sub.abs().max(1.0);
            assert!(
                rel < 1e-13,
                "AVX2 Ln subnormal mismatch for {ln_sub_vec:?}: t0={t0_sub}, aot={aot_sub}, rel={rel:e}"
            );
        }

        crate::aot::compile_rl_to_executable(&prog_exp_4, &exe_path).map_err(|e| e.to_string())?;
        for exp_edge_vec in [
            // `k = 1024` finite near-overflow range `(709.436, 709.78271289338397]`
            [709.5_f64, 0.0, 0.0, 0.0],
            [f64::from_bits(0x4086_2E42_FEFA_39EF), 0.0, 0.0, 0.0],
            // Gradual-underflow subnormal outputs `[-745.1332191019411, -708.3964185322641)`
            [-708.5_f64, 0.0, 0.0, 0.0],
            [-710.0_f64, -720.0_f64, -730.0_f64, -740.0_f64],
            [
                -744.440_071_921_381_2_f64,
                f64::from_bits(0xC087_4910_D52D_3051), // last non-zero subnormal `5e-324`
                f64::from_bits(0xC087_4910_D52D_3052), // first exact `+0.0`
                -800.0,
            ],
        ] {
            let RuntimeValue::Scalar(t0_edge) =
                execute_tier0_interpreter(&prog_exp_4, &[&exp_edge_vec])
                    .map_err(|e| e.to_string())?
                    .output
            else {
                return Err("Tier 0 did not return Scalar".to_owned());
            };
            crate::aot::write_arena_data_file(&data_path, &[&exp_edge_vec])
                .map_err(|e| e.to_string())?;
            let aot_edge = crate::aot::run_compiled_executable(&exe_path, &data_path)
                .map_err(|e| e.to_string())?;
            assert!(
                aot_edge.is_finite() && t0_edge.is_finite(),
                "expected finite Exp for {exp_edge_vec:?}: t0={t0_edge}, aot={aot_edge}"
            );
            let rel = (aot_edge - t0_edge).abs() / t0_edge.abs().max(f64::MIN_POSITIVE);
            assert!(
                rel < 1e-13,
                "AVX2 Exp boundary mismatch for {exp_edge_vec:?}: t0={t0_edge:e}, aot={aot_edge:e}, rel={rel:e}"
            );
        }

        // Also check single-lane subnormal `exp(-744.4400719213812) == 5e-324` without `0.0` lanes masking it:
        let tiny_vec = [
            f64::from_bits(0xC087_4910_D52D_3051),
            -745.133_219_101_941_2_f64,
            -800.0,
            -900.0,
        ];
        crate::aot::write_arena_data_file(&data_path, &[&tiny_vec]).map_err(|e| e.to_string())?;
        let aot_tiny = crate::aot::run_compiled_executable(&exe_path, &data_path)
            .map_err(|e| e.to_string())?;
        assert_eq!(
            aot_tiny.to_bits(),
            1,
            "expected smallest subnormal 5e-324 (bits=1), got {aot_tiny:e} (bits={})",
            aot_tiny.to_bits()
        );

        let _ = std::fs::remove_file(&exe_path);
        let _ = std::fs::remove_file(&data_path);
        Ok(())
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "comprehensive AC-1 verification and execution test for ConstI64, LocalGet/LocalSet, and scalar I64/F64/BoolMask"
    )]
    fn test_tc_core1_typed_locals_and_i64_scalar() -> Result<(), String> {
        use crate::bytecode::{ElemType, RL_FRAME_SIZE, RL_HEADER_SIZE};
        use crate::transpiler::assemble_rul;

        // 1. Binary wire frame size (16B) and ConstI64 round-trip across boundary values.
        assert_eq!(RL_FRAME_SIZE, 16);
        assert_eq!(RL_HEADER_SIZE, 64);

        let sched = ScheduleHint {
            policy: ExecPolicy::AutoL1Tile,
            fusion_group: 0,
        };
        assert_eq!(
            ArenaDescriptor {
                arena_id: 0,
                element_count: 8,
                type_lane: TypeLane::F64X8,
                mutable: false,
                alignment: 64,
                initial_version: 1,
            }
            .to_bytes()
            .len(),
            RL_FRAME_SIZE
        );
        assert_eq!(
            ProofEntry {
                rule_kind: ProofRuleKind::LoopBound,
                target_arena: 0,
                bound_lo: 0,
                bound_hi: 100,
                witness_node: 0,
            }
            .to_bytes()
            .len(),
            RL_FRAME_SIZE
        );
        for val in [
            0_i64,
            1,
            -1,
            42,
            -42,
            i64::MAX,
            i64::MIN,
            0x1234_5678_9ABC_DEF0_i64,
            -0x1234_5678_9ABC_DEF0_i64,
        ] {
            let nf = NodeFrame::const_i64(val, sched);
            assert_eq!(nf.to_bytes().len(), RL_FRAME_SIZE);
            assert_eq!(nf.opcode, Opcode::ConstI64);
            assert_eq!(nf.decode_const_i64(), val);
            let decoded = NodeFrame::from_bytes(&nf.to_bytes()).map_err(|e| format!("{e:?}"))?;
            assert_eq!(decoded.decode_const_i64(), val);
        }

        // 2. Valid program exercising slots 0 and 63 across I64, F64, and BoolMask,
        //    plus I64 wrapping Add/Sub/Mul, signed CmpGt/CmpLt/CmpEq, and MaskAnd/MaskOr.
        let full_valid_rul = "\
cap NONE
node $max = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=9223372036854775807
node $one = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=1
node $two = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=2
node $neg5 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=-5
node $pos3 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=3
node $zero = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=0
node $wrap_min = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$max b=$one
node $wrap_back = Sub i64x1 fg=0 pol=l1 proof=0 tok=pure a=$wrap_min b=$one
node $wrap_mul = Mul i64x1 fg=0 pol=l1 proof=0 tok=pure a=$max b=$two
node $s0 = LocalSet i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$wrap_mul
node $f_val = ConstF64 f64x1 fg=0 pol=l1 proof=0 tok=pure const=3.5
node $s1 = LocalSet f64x1 fg=0 pol=l1 proof=0 tok=pure a=1 b=$f_val
node $g1 = LocalGet f64x1 fg=0 pol=l1 proof=0 tok=pure a=1 b=0
node $f_gt = CmpGt maskx1 fg=0 pol=l1 proof=0 tok=pure a=$g1 b=$f_val
node $lt1 = CmpLt maskx1 fg=0 pol=l1 proof=0 tok=pure a=$neg5 b=$pos3
node $eq1 = CmpEq maskx1 fg=0 pol=l1 proof=0 tok=pure a=$wrap_back b=$max
node $gt_false = CmpGt maskx1 fg=0 pol=l1 proof=0 tok=pure a=$wrap_min b=$zero
node $m_and = MaskAnd maskx1 fg=0 pol=l1 proof=0 tok=pure a=$lt1 b=$eq1
node $m_or = MaskOr maskx1 fg=0 pol=l1 proof=0 tok=pure a=$gt_false b=$f_gt
node $s63 = LocalSet maskx1 fg=0 pol=l1 proof=0 tok=pure a=63 b=$m_and
node $g63 = LocalGet maskx1 fg=0 pol=l1 proof=0 tok=pure a=63 b=0
node $if0 = If i64x1 fg=0 pol=l1 proof=0 tok=pure a=$g63 b=0
node $g0_in = LocalGet i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $c44 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=44
node $sum42 = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$g0_in b=$c44
node $s0_upd = LocalSet i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$sum42
node $el0 = Else i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $s0_else = LocalSet i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$zero
node $end0 = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $if1 = If i64x1 fg=0 pol=l1 proof=0 tok=pure a=$m_or b=0
node $s0_bad = LocalSet i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$neg5
node $end1 = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $out = LocalGet i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
output $out
";
        let prog = assemble_rul(full_valid_rul).map_err(|e| format!("{e:?}"))?;
        let summary = verify_program(&prog).map_err(|e| format!("{e:?}"))?;
        assert_eq!(summary.output_shape, ValueShape::Scalar);

        // `i64::MAX.wrapping_mul(2) == -2`, `-2 + 44 == 42`
        let rep0 = execute_tier0_interpreter(&prog, &[]).map_err(|e| format!("{e:?}"))?;
        let RuntimeValue::TypedScalar(t0_out) = rep0.output else {
            return Err("expected TypedScalar output from Tier 0".to_owned());
        };
        assert_eq!(t0_out.elem, crate::bytecode::ElemType::I64);
        assert_eq!(t0_out.bits, 42_u64);

        let exe_path = std::env::temp_dir().join("rul_tc_core1_ac1_bin");
        crate::aot::compile_rl_to_executable(&prog, &exe_path).map_err(|e| format!("{e:?}"))?;
        let aot_res = crate::aot::run_compiled_scalar_executable(&exe_path);
        let _ = std::fs::remove_file(&exe_path);
        let aot_out = aot_res.map_err(|e| format!("{e:?}"))?;
        assert_eq!(aot_out.to_bits(), t0_out.bits);

        // 3. Both branches initializing a previously uninitialized local slot makes it definitely initialized after End.
        let both_init_rul = "\
cap NONE
node $a = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=10
node $b = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=20
node $cond = CmpLt maskx1 fg=0 pol=l1 proof=0 tok=pure a=$a b=$b
node $if0 = If i64x1 fg=0 pol=l1 proof=0 tok=pure a=$cond b=0
node $s_then = LocalSet i64x1 fg=0 pol=l1 proof=0 tok=pure a=7 b=$a
node $el0 = Else i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $s_else = LocalSet i64x1 fg=0 pol=l1 proof=0 tok=pure a=7 b=$b
node $end0 = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $out = LocalGet i64x1 fg=0 pol=l1 proof=0 tok=pure a=7 b=0
output $out
";
        let both_prog = assemble_rul(both_init_rul).map_err(|e| format!("{e:?}"))?;
        verify_program(&both_prog).map_err(|e| format!("{e:?}"))?;

        // 4. Reject out-of-range slots (`slot >= 64`) on LocalSet and LocalGet.
        let slot64_set_rul = "\
cap NONE
node $c = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=5
node $s = LocalSet i64x1 fg=0 pol=l1 proof=0 tok=pure a=64 b=$c
output $s
";
        let slot64_set_prog = assemble_rul(slot64_set_rul).map_err(|e| format!("{e:?}"))?;
        assert!(matches!(
            verify_program(&slot64_set_prog),
            Err(d) if d.kind == VerifyErrorKind::LocalSlotOutOfRange { slot: 64 }
        ));

        let slot64_get_rul = "\
cap NONE
node $g = LocalGet i64x1 fg=0 pol=l1 proof=0 tok=pure a=64 b=0
output $g
";
        let slot64_get_prog = assemble_rul(slot64_get_rul).map_err(|e| format!("{e:?}"))?;
        assert!(matches!(
            verify_program(&slot64_get_prog),
            Err(d) if d.kind == VerifyErrorKind::LocalSlotOutOfRange { slot: 64 }
        ));

        // 5. Reject uninitialized reads: direct, after If-without-Else, after one-sided If/Else, and after BrIf skip.
        let uninit_direct = assemble_rul(
            "cap NONE\nnode $g = LocalGet i64x1 fg=0 pol=l1 proof=0 tok=pure a=3 b=0\noutput $g\n",
        )
        .map_err(|e| format!("{e:?}"))?;
        assert!(matches!(
            verify_program(&uninit_direct),
            Err(d) if d.kind == VerifyErrorKind::UninitializedLocalRead { slot: 3 }
        ));

        let uninit_if_no_else = assemble_rul(
            "\
cap NONE
node $a = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=1
node $cond = CmpEq maskx1 fg=0 pol=l1 proof=0 tok=pure a=$a b=$a
node $if0 = If i64x1 fg=0 pol=l1 proof=0 tok=pure a=$cond b=0
node $s = LocalSet i64x1 fg=0 pol=l1 proof=0 tok=pure a=4 b=$a
node $end0 = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $g = LocalGet i64x1 fg=0 pol=l1 proof=0 tok=pure a=4 b=0
output $g
",
        )
        .map_err(|e| format!("{e:?}"))?;
        assert!(matches!(
            verify_program(&uninit_if_no_else),
            Err(d) if d.kind == VerifyErrorKind::UninitializedLocalRead { slot: 4 }
        ));

        let uninit_one_branch = assemble_rul(
            "\
cap NONE
node $a = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=1
node $cond = CmpEq maskx1 fg=0 pol=l1 proof=0 tok=pure a=$a b=$a
node $if0 = If i64x1 fg=0 pol=l1 proof=0 tok=pure a=$cond b=0
node $s = LocalSet i64x1 fg=0 pol=l1 proof=0 tok=pure a=5 b=$a
node $el0 = Else i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $end0 = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $g = LocalGet i64x1 fg=0 pol=l1 proof=0 tok=pure a=5 b=0
output $g
",
        )
        .map_err(|e| format!("{e:?}"))?;
        assert!(matches!(
            verify_program(&uninit_one_branch),
            Err(d) if d.kind == VerifyErrorKind::UninitializedLocalRead { slot: 5 }
        ));

        let uninit_brif_skip = assemble_rul(
            "\
cap NONE
node $a = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=1
node $cond = CmpEq maskx1 fg=0 pol=l1 proof=0 tok=pure a=$a b=$a
node $blk = Block i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $br = BrIf maskx1 fg=0 pol=l1 proof=0 tok=pure a=$cond b=0
node $s = LocalSet i64x1 fg=0 pol=l1 proof=0 tok=pure a=6 b=$a
node $end0 = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $g = LocalGet i64x1 fg=0 pol=l1 proof=0 tok=pure a=6 b=0
output $g
",
        )
        .map_err(|e| format!("{e:?}"))?;
        assert!(matches!(
            verify_program(&uninit_brif_skip),
            Err(d) if d.kind == VerifyErrorKind::UninitializedLocalRead { slot: 6 }
        ));

        // 6. Reject changing a local slot's ElemType across scopes or sequentially.
        let type_change_prog = assemble_rul(
            "\
cap NONE
node $i = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=7
node $f = ConstF64 f64x1 fg=0 pol=l1 proof=0 tok=pure const=7.0
node $cond = CmpEq maskx1 fg=0 pol=l1 proof=0 tok=pure a=$i b=$i
node $if0 = If i64x1 fg=0 pol=l1 proof=0 tok=pure a=$cond b=0
node $s1 = LocalSet i64x1 fg=0 pol=l1 proof=0 tok=pure a=2 b=$i
node $el0 = Else i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $s2 = LocalSet f64x1 fg=0 pol=l1 proof=0 tok=pure a=2 b=$f
node $end0 = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
output $i
",
        )
        .map_err(|e| format!("{e:?}"))?;
        assert!(matches!(
            verify_program(&type_change_prog),
            Err(d) if d.kind == VerifyErrorKind::LocalTypeMismatch {
                slot: 2,
                expected: ElemType::I64,
                actual: ElemType::F64,
            }
        ));

        // 7. Reject non-scalar (columnar) values in LocalSet.
        let non_scalar_prog = assemble_rul(
            "\
cap NONE
arena 0 len=16 lane=f64x4 mut=false ver=1
node $col = ArenaInput f64x4 fg=0 pol=l1 proof=0 tok=read(0,1) a=0 b=0
node $s = LocalSet f64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$col
output $s
",
        )
        .map_err(|e| format!("{e:?}"))?;
        assert!(matches!(
            verify_program(&non_scalar_prog),
            Err(d) if matches!(d.kind, VerifyErrorKind::ShapeMismatch { .. })
        ));

        Ok(())
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "comprehensive AC-2 verification test for control stack, BlockSig, AffineToken conservation, and SSA scope sealing"
    )]
    fn test_tc_core1_control_stack_verifier() -> Result<(), String> {
        use crate::transpiler::assemble_rul;

        // 1. Deeply nested structured control flow (depth 6) + BlockSig value-returning If/Else
        //    where node #0 (`$c0`) is returned on the `then` branch (`a=$c0 b=1`).
        let deep_and_node0_rul = "\
cap NONE
proof 1 rule=block_sig target=0 lo=0 hi=0 witness=33
proof 2 rule=loop_bound target=0 lo=0 hi=4 witness=0
node $c0 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=777
node $c1 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=111
node $cond_t = CmpGt maskx1 fg=0 pol=l1 proof=0 tok=pure a=$c0 b=$c1
node $if_val = If i64x1 fg=0 pol=l1 proof=1 tok=pure a=$cond_t b=0
node $el_val = Else i64x1 fg=0 pol=l1 proof=0 tok=pure a=$c0 b=1
node $end_val = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=$c1 b=1
node $s0 = LocalSet i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$end_val
node $b1 = Block i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $lp1 = Loop i64x1 fg=0 pol=l1 proof=2 tok=pure a=0 b=0
node $if1 = If i64x1 fg=0 pol=l1 proof=0 tok=pure a=$cond_t b=0
node $b2 = Block i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $if2 = If i64x1 fg=0 pol=l1 proof=0 tok=pure a=$cond_t b=0
node $lp2 = Loop i64x1 fg=0 pol=l1 proof=2 tok=pure a=0 b=0
node $g0 = LocalGet i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $one = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=1
node $inc = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$g0 b=$one
node $su = LocalSet i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$inc
node $br_out = Br i64x1 fg=0 pol=l1 proof=0 tok=pure a=5 b=0
node $e_lp2 = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $e_if2 = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $e_b2 = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $e_if1 = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $e_lp1 = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $e_b1 = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $out = LocalGet i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
output $out
";
        let deep_prog = assemble_rul(deep_and_node0_rul).map_err(|e| format!("{e:?}"))?;
        verify_program(&deep_prog).map_err(|e| format!("{e:?}"))?;
        let rep0 = execute_tier0_interpreter(&deep_prog, &[]).map_err(|e| format!("{e:?}"))?;
        let RuntimeValue::TypedScalar(v0) = rep0.output else {
            return Err("expected TypedScalar".to_owned());
        };
        assert_eq!(v0.elem, crate::bytecode::ElemType::I64);
        assert_eq!(v0.bits, 778_u64);

        let exe_path = std::env::temp_dir().join("rul_tc_core1_ac2_bin");
        crate::aot::compile_rl_to_executable(&deep_prog, &exe_path)
            .map_err(|e| format!("{e:?}"))?;
        let aot_res = crate::aot::run_compiled_scalar_executable(&exe_path);
        let _ = std::fs::remove_file(&exe_path);
        let aot_v = aot_res.map_err(|e| format!("{e:?}"))?;
        assert_eq!(aot_v.to_bits(), 778_u64);

        // 2. BlockSig AffineToken conservation across If/Else/End (`v1 -> v2` on both branches).
        let affine_join_rul = "\
cap NONE
arena 0 len=4 lane=f64x4 mut=true ver=1
proof 1 rule=block_sig target=0 lo=1 hi=2 witness=0
node $c1 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=1
node $cond = CmpEq maskx1 fg=0 pol=l1 proof=0 tok=pure a=$c1 b=$c1
node $if0 = If i64x1 fg=0 pol=l1 proof=1 tok=pure a=$cond b=0
node $in_t = ArenaInput f64x4 fg=0 pol=l1 proof=0 tok=read(0,1) a=0 b=0
node $k2 = ConstF64 f64x1 fg=0 pol=l1 proof=0 tok=pure const=2.0
node $mul_t = Mul f64x4 fg=0 pol=l1 proof=0 tok=pure a=$in_t b=$k2
node $mut_t = ArenaMutate f64x4 fg=0 pol=l1 proof=0 tok=consume(0,1) a=0 b=$mul_t
node $el0 = Else i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $in_e = ArenaInput f64x4 fg=0 pol=l1 proof=0 tok=read(0,1) a=0 b=0
node $k3 = ConstF64 f64x1 fg=0 pol=l1 proof=0 tok=pure const=3.0
node $mul_e = Mul f64x4 fg=0 pol=l1 proof=0 tok=pure a=$in_e b=$k3
node $mut_e = ArenaMutate f64x4 fg=0 pol=l1 proof=0 tok=consume(0,1) a=0 b=$mul_e
node $end0 = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $in_post = ArenaInput f64x4 fg=0 pol=l1 proof=0 tok=read(0,2) a=0 b=0
node $sum = ReduceSum f64x1 fg=0 pol=l1 proof=0 tok=pure a=$in_post b=0
output $sum
";
        let affine_prog = assemble_rul(affine_join_rul).map_err(|e| format!("{e:?}"))?;
        verify_program(&affine_prog).map_err(|e| format!("{e:?}"))?;
        let col = [1.0_f64, 2.0, 3.0, 4.0];
        let rep_aff =
            execute_tier0_interpreter(&affine_prog, &[&col]).map_err(|e| format!("{e:?}"))?;
        assert_eq!(rep_aff.output, RuntimeValue::Scalar(20.0));

        // 3. Reject unmatched Else, Else in Block/Loop, duplicate Else, unmatched End, and unclosed blocks at EOF.
        for bad_ctrl_rul in [
            "cap NONE\nnode $c = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=1\nnode $e = Else i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0\noutput $c\n",
            "cap NONE\nnode $c = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=1\nnode $b = Block i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0\nnode $e = Else i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0\nnode $end = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0\noutput $c\n",
            "cap NONE\nnode $c = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=1\nnode $m = CmpEq maskx1 fg=0 pol=l1 proof=0 tok=pure a=$c b=$c\nnode $i = If i64x1 fg=0 pol=l1 proof=0 tok=pure a=$m b=0\nnode $e1 = Else i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0\nnode $e2 = Else i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0\nnode $end = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0\noutput $c\n",
            "cap NONE\nnode $c = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=1\nnode $end = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0\noutput $c\n",
            "cap NONE\nnode $c = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=1\nnode $b = Block i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0\noutput $c\n",
            "cap NONE\nnode $c = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=1\nnode $b = Block i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0\nnode $br = Br i64x1 fg=0 pol=l1 proof=0 tok=pure a=1 b=0\nnode $end = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0\noutput $c\n",
            "cap NONE\nnode $c = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=1\nnode $m = CmpEq maskx1 fg=0 pol=l1 proof=0 tok=pure a=$c b=$c\nnode $b = Block i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0\nnode $br = BrIf maskx1 fg=0 pol=l1 proof=0 tok=pure a=$m b=1\nnode $end = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0\noutput $c\n",
        ] {
            let p = assemble_rul(bad_ctrl_rul).map_err(|e| format!("{e:?}"))?;
            assert!(
                matches!(
                    verify_program(&p),
                    Err(d) if matches!(d.kind, VerifyErrorKind::InvalidControlFlow(_))
                ),
                "expected InvalidControlFlow for:\n{bad_ctrl_rul}"
            );
        }

        // 4. Reject non-BoolMask or columnar conditions on If / BrIf.
        let non_bool_if = assemble_rul(
            "\
cap NONE
node $c = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=1
node $i = If i64x1 fg=0 pol=l1 proof=0 tok=pure a=$c b=0
node $end = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
output $c
",
        )
        .map_err(|e| format!("{e:?}"))?;
        assert!(matches!(
            verify_program(&non_bool_if),
            Err(d) if matches!(d.kind, VerifyErrorKind::ElementTypeMismatch { .. })
        ));

        let col_cond_if = assemble_rul(
            "\
cap NONE
arena 0 len=4 lane=f64x4 mut=false ver=1
node $in = ArenaInput f64x4 fg=0 pol=l1 proof=0 tok=read(0,1) a=0 b=0
node $z = ConstF64 f64x1 fg=0 pol=l1 proof=0 tok=pure const=0.0
node $cm = CmpGt maskx4 fg=0 pol=l1 proof=0 tok=pure a=$in b=$z
node $i = If i64x1 fg=0 pol=l1 proof=0 tok=pure a=$cm b=0
node $end = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $sum = ReduceSum f64x1 fg=0 pol=l1 proof=0 tok=pure a=$in b=0
output $sum
",
        )
        .map_err(|e| format!("{e:?}"))?;
        assert!(matches!(
            verify_program(&col_cond_if),
            Err(d) if matches!(d.kind, VerifyErrorKind::ShapeMismatch { .. })
        ));

        // 5. Reject cross-branch SSA reference (`else` using `then` temporary) and escaped inner SSA reference after `End`.
        let cross_branch_ssa = assemble_rul(
            "\
cap NONE
node $c = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=10
node $m = CmpEq maskx1 fg=0 pol=l1 proof=0 tok=pure a=$c b=$c
node $if0 = If i64x1 fg=0 pol=l1 proof=0 tok=pure a=$m b=0
node $inner = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$c b=$c
node $el0 = Else i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $bad = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$inner b=$c
node $end0 = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
output $c
",
        )
        .map_err(|e| format!("{e:?}"))?;
        assert!(matches!(
            verify_program(&cross_branch_ssa),
            Err(d) if matches!(d.kind, VerifyErrorKind::ScopedValueEscaped { .. })
        ));

        let escaped_post_end_ssa = assemble_rul(
            "\
cap NONE
node $c = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=10
node $b0 = Block i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $inner = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$c b=$c
node $end0 = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $bad = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$inner b=$c
output $bad
",
        )
        .map_err(|e| format!("{e:?}"))?;
        assert!(matches!(
            verify_program(&escaped_post_end_ssa),
            Err(d) if matches!(d.kind, VerifyErrorKind::ScopedValueEscaped { .. })
        ));

        // 6. Reject AffineToken version mismatches across If-without-Else, asymmetric If/Else, and Loop back-edge.
        for bad_affine_rul in [
            "\
cap NONE
arena 0 len=4 lane=f64x4 mut=true ver=1
node $c = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=1
node $m = CmpEq maskx1 fg=0 pol=l1 proof=0 tok=pure a=$c b=$c
node $if0 = If i64x1 fg=0 pol=l1 proof=0 tok=pure a=$m b=0
node $in = ArenaInput f64x4 fg=0 pol=l1 proof=0 tok=read(0,1) a=0 b=0
node $mut = ArenaMutate f64x4 fg=0 pol=l1 proof=0 tok=consume(0,1) a=0 b=$in
node $end0 = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
output $c
",
            "\
cap NONE
arena 0 len=4 lane=f64x4 mut=true ver=1
proof 1 rule=block_sig target=0 lo=1 hi=2 witness=0
node $c = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=1
node $m = CmpEq maskx1 fg=0 pol=l1 proof=0 tok=pure a=$c b=$c
node $if0 = If i64x1 fg=0 pol=l1 proof=1 tok=pure a=$m b=0
node $in = ArenaInput f64x4 fg=0 pol=l1 proof=0 tok=read(0,1) a=0 b=0
node $mut = ArenaMutate f64x4 fg=0 pol=l1 proof=0 tok=consume(0,1) a=0 b=$in
node $el0 = Else i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $end0 = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
output $c
",
            "\
cap NONE
arena 0 len=4 lane=f64x4 mut=true ver=1
proof 1 rule=loop_bound target=0 lo=0 hi=4 witness=0
node $c = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=1
node $lp = Loop i64x1 fg=0 pol=l1 proof=1 tok=pure a=0 b=0
node $in = ArenaInput f64x4 fg=0 pol=l1 proof=0 tok=read(0,1) a=0 b=0
node $mut = ArenaMutate f64x4 fg=0 pol=l1 proof=0 tok=consume(0,1) a=0 b=$in
node $end0 = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
output $c
",
        ] {
            let p = assemble_rul(bad_affine_rul).map_err(|e| format!("{e:?}"))?;
            assert!(
                matches!(
                    verify_program(&p),
                    Err(d) if matches!(d.kind, VerifyErrorKind::StaleOrConsumedToken { .. })
                ),
                "expected StaleOrConsumedToken for:\n{bad_affine_rul}"
            );
        }

        // 7. Strict O(A + N) structural correctness check on 20,000 arenas x 40,000+ control nodes
        //    (the < 100 ms wall-clock timing gate runs in `test_tc_core1_control_stack_verifier_linear_latency_gate`).
        let large_prog = build_20k_arena_40k_control_program();
        let expected_nodes = large_prog.nodes.len();
        let large_sum = verify_program(&large_prog).map_err(|e| format!("{e:?}"))?;
        assert_eq!(large_sum.node_count, expected_nodes);
        assert_eq!(large_sum.output_elem, crate::bytecode::ElemType::I64);

        Ok(())
    }

    /// Builds a 20,000-arena, 40,000+ control-node program with nested `Block..End` frames, an
    /// inner `If/Else` mutating arena 0, and sequential `Block..End` pairs to exercise `O(A + N)`
    /// verifier behavior without `O(A * N)` arena-state cloning.
    fn build_20k_arena_40k_control_program() -> RulProgram {
        let arena_count = 20_000_u32;
        let arenas: Vec<crate::bytecode::ArenaDescriptor> = (0..arena_count)
            .map(|arena_id| crate::bytecode::ArenaDescriptor {
                arena_id,
                element_count: 8,
                type_lane: TypeLane::F64X8,
                mutable: true,
                alignment: 64,
                initial_version: 1,
            })
            .collect();
        let proofs = vec![crate::bytecode::ProofEntry {
            rule_kind: crate::bytecode::ProofRuleKind::BlockSig,
            target_arena: 0,
            bound_lo: 1,
            bound_hi: 2,
            witness_node: 0,
        }];
        let sched = ScheduleHint::UNFUSED;
        let pure_tok = crate::bytecode::TokenOp::PURE;
        let mut nodes = Vec::with_capacity(40_010);
        // Node 0: ConstI64(42)
        nodes.push(NodeFrame::const_i64(42, sched));
        // Node 1: CmpEq(0, 0) -> scalar BoolMask true
        nodes.push(NodeFrame {
            opcode: Opcode::CmpEq,
            type_lane: TypeLane::MASK_SCALAR,
            schedule: sched,
            proof_idx: 0,
            token_op: pure_tok,
            in_a: 0,
            in_b: 0,
        });
        for _ in 0..10_000_usize {
            nodes.push(NodeFrame {
                opcode: Opcode::Block,
                type_lane: TypeLane::I64_SCALAR,
                schedule: sched,
                proof_idx: 0,
                token_op: pure_tok,
                in_a: 0,
                in_b: 0,
            });
        }
        // Inner If/Else mutating arena 0 (1 -> 2) with BlockSig proof=1 across 20,000 arenas.
        nodes.push(NodeFrame {
            opcode: Opcode::If,
            type_lane: TypeLane::I64_SCALAR,
            schedule: sched,
            proof_idx: 1,
            token_op: pure_tok,
            in_a: 1,
            in_b: 0,
        });
        let a_t_idx = u32::try_from(nodes.len()).unwrap_or(0);
        nodes.push(NodeFrame {
            opcode: Opcode::ArenaInput,
            type_lane: TypeLane::F64X8,
            schedule: sched,
            proof_idx: 0,
            token_op: crate::bytecode::TokenOp {
                mode: crate::bytecode::TokenMode::ReadLease,
                arena_id: 0,
                version: 1,
            },
            in_a: 0,
            in_b: 0,
        });
        nodes.push(NodeFrame {
            opcode: Opcode::ArenaMutate,
            type_lane: TypeLane::F64X8,
            schedule: sched,
            proof_idx: 0,
            token_op: crate::bytecode::TokenOp {
                mode: crate::bytecode::TokenMode::AffineConsume,
                arena_id: 0,
                version: 1,
            },
            in_a: 0,
            in_b: a_t_idx,
        });
        nodes.push(NodeFrame {
            opcode: Opcode::Else,
            type_lane: TypeLane::I64_SCALAR,
            schedule: sched,
            proof_idx: 0,
            token_op: pure_tok,
            in_a: 0,
            in_b: 0,
        });
        let a_e_idx = u32::try_from(nodes.len()).unwrap_or(0);
        nodes.push(NodeFrame {
            opcode: Opcode::ArenaInput,
            type_lane: TypeLane::F64X8,
            schedule: sched,
            proof_idx: 0,
            token_op: crate::bytecode::TokenOp {
                mode: crate::bytecode::TokenMode::ReadLease,
                arena_id: 0,
                version: 1,
            },
            in_a: 0,
            in_b: 0,
        });
        nodes.push(NodeFrame {
            opcode: Opcode::ArenaMutate,
            type_lane: TypeLane::F64X8,
            schedule: sched,
            proof_idx: 0,
            token_op: crate::bytecode::TokenOp {
                mode: crate::bytecode::TokenMode::AffineConsume,
                arena_id: 0,
                version: 1,
            },
            in_a: 0,
            in_b: a_e_idx,
        });
        nodes.push(NodeFrame {
            opcode: Opcode::End,
            type_lane: TypeLane::I64_SCALAR,
            schedule: sched,
            proof_idx: 0,
            token_op: pure_tok,
            in_a: 0,
            in_b: 0,
        });
        for _ in 0..10_000_usize {
            nodes.push(NodeFrame {
                opcode: Opcode::End,
                type_lane: TypeLane::I64_SCALAR,
                schedule: sched,
                proof_idx: 0,
                token_op: pure_tok,
                in_a: 0,
                in_b: 0,
            });
        }
        for _ in 0..10_000_usize {
            nodes.push(NodeFrame {
                opcode: Opcode::Block,
                type_lane: TypeLane::I64_SCALAR,
                schedule: sched,
                proof_idx: 0,
                token_op: pure_tok,
                in_a: 0,
                in_b: 0,
            });
            nodes.push(NodeFrame {
                opcode: Opcode::End,
                type_lane: TypeLane::I64_SCALAR,
                schedule: sched,
                proof_idx: 0,
                token_op: pure_tok,
                in_a: 0,
                in_b: 0,
            });
        }
        RulProgram {
            capability_mask: CAP_NONE,
            arenas,
            proofs,
            nodes,
            output_node: 0,
            const_data: Vec::new(),
            link_meta: Vec::new(),
            ffi_meta: Vec::new(),
            export_meta: Vec::new(),
        }
    }

    /// Release latency gate enforcing `verify_program < 100 ms` on 20,000 arenas x 40,000+ control
    /// nodes (split out of the default suite to avoid shared-host wall-clock flakes in `cargo test`).
    #[test]
    #[ignore = "release verifier linearity benchmark gate (run with --release -- --ignored --nocapture --test-threads=1)"]
    fn test_tc_core1_control_stack_verifier_linear_latency_gate() -> Result<(), String> {
        const RUNS: usize = 5;
        let large_prog = build_20k_arena_40k_control_program();
        let expected_nodes = large_prog.nodes.len();

        // Warm up once before timing.
        let warm_sum = verify_program(&large_prog).map_err(|e| format!("{e:?}"))?;
        assert_eq!(warm_sum.node_count, expected_nodes);
        assert_eq!(warm_sum.output_elem, crate::bytecode::ElemType::I64);

        let mut samples_ns = [0u128; RUNS];
        for slot in &mut samples_ns {
            let t0 = std::time::Instant::now();
            let sum = verify_program(&large_prog).map_err(|e| format!("{e:?}"))?;
            *slot = t0.elapsed().as_nanos();
            assert_eq!(sum.node_count, expected_nodes);
            assert_eq!(sum.output_elem, crate::bytecode::ElemType::I64);
        }
        samples_ns.sort_unstable();
        let min_ns = samples_ns.first().copied().unwrap_or(u128::MAX);
        let med_ns = samples_ns.get(RUNS / 2).copied().unwrap_or(u128::MAX);
        let min_ms = (min_ns as f64) / 1e6;
        let med_ms = (med_ns as f64) / 1e6;

        println!(
            "[tc_core1 Verifier 20k-Arena x 40k-Control Latency Gate] arenas={}, nodes={expected_nodes}, runs={RUNS}: median={med_ms:.3} ms, min={min_ms:.3} ms (budget=<100 ms)",
            large_prog.arenas.len()
        );
        assert!(
            med_ns < 100_000_000,
            "verify_program median took {med_ms:.3} ms (min={min_ms:.3} ms) on 20k arenas x 40k control nodes (expected < 100 ms)"
        );
        Ok(())
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "comprehensive AC-3 verification and Tier 0 == ELF64 AOT equivalence test for CAP_DIVERGE and LoopBound"
    )]
    fn test_tc_core1_cap_diverge_and_aot_equivalence() -> Result<(), String> {
        use crate::bytecode::CAP_DIVERGE;
        use crate::transpiler::assemble_rul;

        // 1. Without CAP_DIVERGE: unbounded Loop (`proof=0`) must fail with MissingCapability.
        let unbounded_no_cap = assemble_rul(
            "\
cap NONE
node $c = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=1
node $lp = Loop i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $end = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
output $c
",
        )
        .map_err(|e| format!("{e:?}"))?;
        assert!(matches!(
            verify_program(&unbounded_no_cap),
            Err(d) if d.kind == VerifyErrorKind::MissingCapability {
                required: CAP_DIVERGE,
                actual: CAP_NONE,
            }
        ));

        // 2. Without CAP_DIVERGE: malformed LoopBound proofs must fail with InvalidRefinementProof.
        for bad_proof_line in [
            "proof 1 rule=loop_bound target=0 lo=0 hi=0 witness=0",
            "proof 1 rule=loop_bound target=0 lo=0 hi=1000001 witness=0",
            "proof 1 rule=loop_bound target=1 lo=0 hi=10 witness=0",
            "proof 1 rule=loop_bound target=0 lo=1 hi=10 witness=0",
            "proof 1 rule=loop_bound target=0 lo=0 hi=10 witness=1",
            "proof 1 rule=block_sig target=0 lo=0 hi=0 witness=0",
        ] {
            let src = format!(
                "cap NONE\n{bad_proof_line}\nnode $c = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=1\nnode $lp = Loop i64x1 fg=0 pol=l1 proof=1 tok=pure a=0 b=0\nnode $end = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0\noutput $c\n"
            );
            let p = assemble_rul(&src).map_err(|e| format!("{e:?}"))?;
            assert!(
                matches!(
                    verify_program(&p),
                    Err(d) if matches!(d.kind, VerifyErrorKind::InvalidRefinementProof { .. })
                ),
                "expected InvalidRefinementProof for {bad_proof_line}"
            );
        }

        // 3. Without CAP_DIVERGE: bounded Loop (`hi=20`) summing 1..=10 = 55 succeeds in Tier 0 & AOT,
        //    while Tier 1 and Tier 2 fail closed with UnsupportedInColumnarTier.
        let bounded_sum_rul = "\
cap NONE
proof 1 rule=loop_bound target=0 lo=0 hi=20 witness=0
node $zero = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=0
node $one = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=1
node $ten = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=10
node $s_acc = LocalSet i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$zero
node $s_i = LocalSet i64x1 fg=0 pol=l1 proof=0 tok=pure a=1 b=$one
node $lp = Loop i64x1 fg=0 pol=l1 proof=1 tok=pure a=0 b=0
node $acc = LocalGet i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $i = LocalGet i64x1 fg=0 pol=l1 proof=0 tok=pure a=1 b=0
node $acc2 = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$acc b=$i
node $u_acc = LocalSet i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$acc2
node $i2 = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$i b=$one
node $u_i = LocalSet i64x1 fg=0 pol=l1 proof=0 tok=pure a=1 b=$i2
node $cont = CmpLt maskx1 fg=0 pol=l1 proof=0 tok=pure a=$i2 b=$ten
node $eq10 = CmpEq maskx1 fg=0 pol=l1 proof=0 tok=pure a=$i2 b=$ten
node $keep = MaskOr maskx1 fg=0 pol=l1 proof=0 tok=pure a=$cont b=$eq10
node $br = BrIf maskx1 fg=0 pol=l1 proof=0 tok=pure a=$keep b=0
node $end = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $out = LocalGet i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
output $out
";
        let bounded_prog = assemble_rul(bounded_sum_rul).map_err(|e| format!("{e:?}"))?;
        verify_program(&bounded_prog).map_err(|e| format!("{e:?}"))?;
        assert_eq!(
            execute_tier1_stencil(&bounded_prog, &[]),
            Err(ExecError::UnsupportedInColumnarTier)
        );
        assert_eq!(
            execute_tier2_fused(&bounded_prog, &[]),
            Err(ExecError::UnsupportedInColumnarTier)
        );

        let rep_sum =
            execute_tier0_interpreter(&bounded_prog, &[]).map_err(|e| format!("{e:?}"))?;
        let RuntimeValue::TypedScalar(t0_sum) = rep_sum.output else {
            return Err("expected TypedScalar".to_owned());
        };
        assert_eq!(t0_sum.elem, crate::bytecode::ElemType::I64);
        assert_eq!(t0_sum.bits, 55_u64);

        let exe_sum = std::env::temp_dir().join("rul_tc_core1_ac3_bounded_ok");
        crate::aot::compile_rl_to_executable(&bounded_prog, &exe_sum)
            .map_err(|e| format!("{e:?}"))?;
        let aot_sum_res = crate::aot::run_compiled_scalar_executable(&exe_sum);
        let _ = std::fs::remove_file(&exe_sum);
        assert_eq!(aot_sum_res.map_err(|e| format!("{e:?}"))?.to_bits(), 55_u64);

        // 4. Runtime LoopBound enforcement when back-edges exceed `bound_hi` (`hi=5` on 9 back-edges):
        //    both without CAP_DIVERGE and with CAP_DIVERGE!
        for cap_hdr in ["cap NONE", "cap DIVERGE"] {
            let exceed_rul = bounded_sum_rul
                .replacen("cap NONE", cap_hdr, 1)
                .replacen("hi=20", "hi=5", 1);
            let exceed_prog = assemble_rul(&exceed_rul).map_err(|e| format!("{e:?}"))?;
            assert_eq!(
                execute_tier0_interpreter(&exceed_prog, &[]),
                Err(ExecError::LoopBoundExceeded {
                    loop_node: 5,
                    limit: 5,
                })
            );
            let exe_exc = std::env::temp_dir().join("rul_tc_core1_ac3_bounded_exceed");
            crate::aot::compile_rl_to_executable(&exceed_prog, &exe_exc)
                .map_err(|e| format!("{e:?}"))?;
            let aot_exc = crate::aot::run_compiled_scalar_executable(&exe_exc);
            let _ = std::fs::remove_file(&exe_exc);
            assert!(matches!(
                aot_exc,
                Err(crate::aot::AotError::ContractAssertionFailed)
            ));
        }

        // 5. With CAP_DIVERGE: unbounded iterative `fib(50) == 12_586_269_025` (`Tier 0 == ELF64 AOT`).
        let fib50_rul = "\
cap DIVERGE
node $zero = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=0
node $one = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=1
node $n50 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=50
node $sa = LocalSet i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$zero
node $sb = LocalSet i64x1 fg=0 pol=l1 proof=0 tok=pure a=1 b=$one
node $sk = LocalSet i64x1 fg=0 pol=l1 proof=0 tok=pure a=2 b=$zero
node $blk = Block i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $lp = Loop i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $k = LocalGet i64x1 fg=0 pol=l1 proof=0 tok=pure a=2 b=0
node $done = CmpEq maskx1 fg=0 pol=l1 proof=0 tok=pure a=$k b=$n50
node $exit = BrIf maskx1 fg=0 pol=l1 proof=0 tok=pure a=$done b=1
node $a = LocalGet i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $b = LocalGet i64x1 fg=0 pol=l1 proof=0 tok=pure a=1 b=0
node $next = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$a b=$b
node $ua = LocalSet i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$b
node $ub = LocalSet i64x1 fg=0 pol=l1 proof=0 tok=pure a=1 b=$next
node $k1 = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$k b=$one
node $uk = LocalSet i64x1 fg=0 pol=l1 proof=0 tok=pure a=2 b=$k1
node $back = Br i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $end_lp = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $end_blk = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $out = LocalGet i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
output $out
";
        let fib_prog = assemble_rul(fib50_rul).map_err(|e| format!("{e:?}"))?;
        let rep_fib = execute_tier0_interpreter(&fib_prog, &[]).map_err(|e| format!("{e:?}"))?;
        let RuntimeValue::TypedScalar(t0_fib) = rep_fib.output else {
            return Err("expected TypedScalar".to_owned());
        };
        assert_eq!(t0_fib.elem, crate::bytecode::ElemType::I64);
        assert_eq!(t0_fib.bits, 12_586_269_025_u64);

        let exe_fib = std::env::temp_dir().join("rul_tc_core1_ac3_fib50");
        crate::aot::compile_rl_to_executable(&fib_prog, &exe_fib).map_err(|e| format!("{e:?}"))?;
        let aot_fib_res = crate::aot::run_compiled_scalar_executable(&exe_fib);
        let _ = std::fs::remove_file(&exe_fib);
        assert_eq!(
            aot_fib_res.map_err(|e| format!("{e:?}"))?.to_bits(),
            12_586_269_025_u64
        );

        // 6. Arbitrarily nested unbounded loops & branches: sum_{i=1}^{30} gcd(i * 37, 1260) via Euclidean subtraction.
        let mut rust_gcd_sum = 0_i64;
        for i in 1_i64..=30 {
            let mut x = i * 37;
            let mut y = 1260_i64;
            while x != y {
                if x > y {
                    x -= y;
                } else {
                    y -= x;
                }
            }
            rust_gcd_sum += x;
        }

        let nested_gcd_rul = "\
cap DIVERGE
node $zero = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=0
node $one = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=1
node $lim = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=30
node $c37 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=37
node $c1260 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=1260
node $s_total = LocalSet i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$zero
node $s_i = LocalSet i64x1 fg=0 pol=l1 proof=0 tok=pure a=1 b=$one
node $outer_blk = Block i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $outer_lp = Loop i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $i = LocalGet i64x1 fg=0 pol=l1 proof=0 tok=pure a=1 b=0
node $past = CmpGt maskx1 fg=0 pol=l1 proof=0 tok=pure a=$i b=$lim
node $br_done = BrIf maskx1 fg=0 pol=l1 proof=0 tok=pure a=$past b=1
node $x0 = Mul i64x1 fg=0 pol=l1 proof=0 tok=pure a=$i b=$c37
node $sx = LocalSet i64x1 fg=0 pol=l1 proof=0 tok=pure a=2 b=$x0
node $sy = LocalSet i64x1 fg=0 pol=l1 proof=0 tok=pure a=3 b=$c1260
node $inner_blk = Block i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $inner_lp = Loop i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $x = LocalGet i64x1 fg=0 pol=l1 proof=0 tok=pure a=2 b=0
node $y = LocalGet i64x1 fg=0 pol=l1 proof=0 tok=pure a=3 b=0
node $eq_xy = CmpEq maskx1 fg=0 pol=l1 proof=0 tok=pure a=$x b=$y
node $br_inner_done = BrIf maskx1 fg=0 pol=l1 proof=0 tok=pure a=$eq_xy b=1
node $gt_xy = CmpGt maskx1 fg=0 pol=l1 proof=0 tok=pure a=$x b=$y
node $if_xy = If i64x1 fg=0 pol=l1 proof=0 tok=pure a=$gt_xy b=0
node $x_dec = Sub i64x1 fg=0 pol=l1 proof=0 tok=pure a=$x b=$y
node $ux = LocalSet i64x1 fg=0 pol=l1 proof=0 tok=pure a=2 b=$x_dec
node $el_xy = Else i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $y_dec = Sub i64x1 fg=0 pol=l1 proof=0 tok=pure a=$y b=$x
node $uy = LocalSet i64x1 fg=0 pol=l1 proof=0 tok=pure a=3 b=$y_dec
node $end_xy = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $back_inner = Br i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $end_inner_lp = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $end_inner_blk = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $g = LocalGet i64x1 fg=0 pol=l1 proof=0 tok=pure a=2 b=0
node $tot = LocalGet i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $tot2 = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$tot b=$g
node $utot = LocalSet i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$tot2
node $i_next = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$i b=$one
node $ui = LocalSet i64x1 fg=0 pol=l1 proof=0 tok=pure a=1 b=$i_next
node $back_outer = Br i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $end_outer_lp = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $end_outer_blk = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $out = LocalGet i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
output $out
";
        let gcd_prog = assemble_rul(nested_gcd_rul).map_err(|e| format!("{e:?}"))?;
        let rep_gcd = execute_tier0_interpreter(&gcd_prog, &[]).map_err(|e| format!("{e:?}"))?;
        let RuntimeValue::TypedScalar(t0_gcd) = rep_gcd.output else {
            return Err("expected TypedScalar".to_owned());
        };
        #[expect(
            clippy::cast_sign_loss,
            reason = "positive GCD sum compared via exact 64-bit integer bit pattern"
        )]
        let expected_gcd_bits = rust_gcd_sum as u64;
        assert_eq!(t0_gcd.elem, crate::bytecode::ElemType::I64);
        assert_eq!(t0_gcd.bits, expected_gcd_bits);

        let exe_gcd = std::env::temp_dir().join("rul_tc_core1_ac3_nested_gcd");
        crate::aot::compile_rl_to_executable(&gcd_prog, &exe_gcd).map_err(|e| format!("{e:?}"))?;
        let aot_gcd_res = crate::aot::run_compiled_scalar_executable(&exe_gcd);
        let _ = std::fs::remove_file(&exe_gcd);
        assert_eq!(
            aot_gcd_res.map_err(|e| format!("{e:?}"))?.to_bits(),
            expected_gcd_bits
        );

        // 7. Scalar F64 Newton-Raphson sqrt(2.0) loop (`Tier 0 == ELF64 AOT` bit-exact).
        let newton_f64_rul = "\
cap DIVERGE
node $two = ConstF64 f64x1 fg=0 pol=l1 proof=0 tok=pure const=2.0
node $half = ConstF64 f64x1 fg=0 pol=l1 proof=0 tok=pure const=0.5
node $eps = ConstF64 f64x1 fg=0 pol=l1 proof=0 tok=pure const=0.000000000001
node $init = LocalSet f64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$two
node $lp = Loop f64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $x = LocalGet f64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $q = Div f64x1 fg=0 pol=l1 proof=0 tok=pure a=$two b=$x
node $s = Add f64x1 fg=0 pol=l1 proof=0 tok=pure a=$x b=$q
node $nx = Mul f64x1 fg=0 pol=l1 proof=0 tok=pure a=$half b=$s
node $diff = Sub f64x1 fg=0 pol=l1 proof=0 tok=pure a=$nx b=$x
node $err = Abs f64x1 fg=0 pol=l1 proof=0 tok=pure a=$diff b=0
node $ux = LocalSet f64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$nx
node $more = CmpGt maskx1 fg=0 pol=l1 proof=0 tok=pure a=$err b=$eps
node $again = BrIf maskx1 fg=0 pol=l1 proof=0 tok=pure a=$more b=0
node $end = End f64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $res = LocalGet f64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $checked = AssertContract f64x1 fg=0 pol=l1 proof=0 tok=pure a=$res b=0
output $checked
";
        let newton_prog = assemble_rul(newton_f64_rul).map_err(|e| format!("{e:?}"))?;
        let rep_nr = execute_tier0_interpreter(&newton_prog, &[]).map_err(|e| format!("{e:?}"))?;
        let RuntimeValue::Scalar(t0_nr) = rep_nr.output else {
            return Err("expected Scalar".to_owned());
        };
        let exe_nr = std::env::temp_dir().join("rul_tc_core1_ac3_newton");
        crate::aot::compile_rl_to_executable(&newton_prog, &exe_nr)
            .map_err(|e| format!("{e:?}"))?;
        let aot_nr_res = crate::aot::run_compiled_scalar_executable(&exe_nr);
        let _ = std::fs::remove_file(&exe_nr);
        let aot_nr = aot_nr_res.map_err(|e| format!("{e:?}"))?;
        assert_eq!(t0_nr.to_bits(), aot_nr.to_bits());
        assert!((aot_nr - std::f64::consts::SQRT_2).abs() < 1e-15);

        // 8. Nested bounded Loops without CAP_DIVERGE: outer `hi=3` (4 runs) x inner `hi=2` (3 runs) = 12 increments.
        //    Verifies inner Loop resets its `bound_hi` fuel on each entry rather than exhausting globally.
        let nested_bounded_rul = "\
cap NONE
proof 1 rule=loop_bound target=0 lo=0 hi=3 witness=0
proof 2 rule=loop_bound target=0 lo=0 hi=2 witness=0
node $zero = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=0
node $one = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=1
node $four = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=4
node $three = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=3
node $s_cnt = LocalSet i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$zero
node $s_out = LocalSet i64x1 fg=0 pol=l1 proof=0 tok=pure a=1 b=$zero
node $lp_out = Loop i64x1 fg=0 pol=l1 proof=1 tok=pure a=0 b=0
node $s_in = LocalSet i64x1 fg=0 pol=l1 proof=0 tok=pure a=2 b=$zero
node $lp_in = Loop i64x1 fg=0 pol=l1 proof=2 tok=pure a=0 b=0
node $cnt = LocalGet i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $cnt1 = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$cnt b=$one
node $u_cnt = LocalSet i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$cnt1
node $in_k = LocalGet i64x1 fg=0 pol=l1 proof=0 tok=pure a=2 b=0
node $in_k1 = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$in_k b=$one
node $u_in = LocalSet i64x1 fg=0 pol=l1 proof=0 tok=pure a=2 b=$in_k1
node $in_lt = CmpLt maskx1 fg=0 pol=l1 proof=0 tok=pure a=$in_k1 b=$three
node $br_in = BrIf maskx1 fg=0 pol=l1 proof=0 tok=pure a=$in_lt b=0
node $end_in = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $out_k = LocalGet i64x1 fg=0 pol=l1 proof=0 tok=pure a=1 b=0
node $out_k1 = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$out_k b=$one
node $u_out = LocalSet i64x1 fg=0 pol=l1 proof=0 tok=pure a=1 b=$out_k1
node $out_lt = CmpLt maskx1 fg=0 pol=l1 proof=0 tok=pure a=$out_k1 b=$four
node $br_out = BrIf maskx1 fg=0 pol=l1 proof=0 tok=pure a=$out_lt b=0
node $end_out = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $res_cnt = LocalGet i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
output $res_cnt
";
        let nb_prog = assemble_rul(nested_bounded_rul).map_err(|e| format!("{e:?}"))?;
        let rep_nb = execute_tier0_interpreter(&nb_prog, &[]).map_err(|e| format!("{e:?}"))?;
        let RuntimeValue::TypedScalar(t0_nb) = rep_nb.output else {
            return Err("expected TypedScalar".to_owned());
        };
        assert_eq!(t0_nb.elem, crate::bytecode::ElemType::I64);
        assert_eq!(t0_nb.bits, 12_u64);
        let exe_nb = std::env::temp_dir().join("rul_tc_core1_ac3_nested_bounded");
        crate::aot::compile_rl_to_executable(&nb_prog, &exe_nb).map_err(|e| format!("{e:?}"))?;
        let aot_nb_res = crate::aot::run_compiled_scalar_executable(&exe_nb);
        let _ = std::fs::remove_file(&exe_nb);
        assert_eq!(aot_nb_res.map_err(|e| format!("{e:?}"))?.to_bits(), 12_u64);

        // Verify white-box tracer and MCP differential harness on structured control-flow program.
        let trace_rep =
            crate::engine::trace_program(&nb_prog, &[]).map_err(|e| format!("{e:?}"))?;
        assert_eq!(
            trace_rep.output,
            RuntimeValue::TypedScalar(crate::engine::TypedScalar::i64(12))
        );

        // 9. Scalar F64 loop with `Ln`/`Exp` and `f64x8` lane hints on scalar nodes (including `output_node`),
        //    verifying `Tier 0 == ELF64 AOT` via `summary.output_shape == ValueShape::Scalar` AND MCP `rul_test_differential`.
        let f64_hint_rul = "\
cap NONE
proof 1 rule=loop_bound target=0 lo=0 hi=10 witness=0
node $init_c = ConstF64 f64x8 fg=0 pol=simd proof=0 tok=pure const=0.5
node $one_c = ConstF64 f64x8 fg=0 pol=simd proof=0 tok=pure const=1.0
node $zero_i = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=0
node $one_i = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=1
node $four_i = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=4
node $sx = LocalSet f64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$init_c
node $sk = LocalSet i64x1 fg=0 pol=l1 proof=0 tok=pure a=1 b=$zero_i
node $lp = Loop f64x1 fg=0 pol=l1 proof=1 tok=pure a=0 b=0
node $xv = LocalGet f64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $ex = Exp f64x8 fg=0 pol=simd proof=0 tok=pure a=$xv b=0
node $ep1 = Add f64x8 fg=0 pol=simd proof=0 tok=pure a=$ex b=$one_c
node $nx = Ln f64x8 fg=0 pol=simd proof=0 tok=pure a=$ep1 b=0
node $ux = LocalSet f64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$nx
node $kv = LocalGet i64x1 fg=0 pol=l1 proof=0 tok=pure a=1 b=0
node $kv1 = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$kv b=$one_i
node $uk = LocalSet i64x1 fg=0 pol=l1 proof=0 tok=pure a=1 b=$kv1
node $cont = CmpLt maskx1 fg=0 pol=l1 proof=0 tok=pure a=$kv1 b=$four_i
node $br = BrIf maskx1 fg=0 pol=l1 proof=0 tok=pure a=$cont b=0
node $end = End f64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $res = LocalGet f64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $out = Add f64x8 fg=0 pol=simd proof=0 tok=pure a=$res b=$one_c
output $out
";
        let f64_hint_prog = assemble_rul(f64_hint_rul).map_err(|e| format!("{e:?}"))?;
        let f64_sum = verify_program(&f64_hint_prog).map_err(|e| format!("{e:?}"))?;
        assert_eq!(f64_sum.output_shape, crate::verifier::ValueShape::Scalar);
        assert_eq!(f64_sum.output_elem, crate::bytecode::ElemType::F64);

        let rep_hint =
            execute_tier0_interpreter(&f64_hint_prog, &[]).map_err(|e| format!("{e:?}"))?;
        let RuntimeValue::Scalar(t0_hint) = rep_hint.output else {
            return Err("expected Scalar".to_owned());
        };
        let exe_hint = std::env::temp_dir().join("rul_tc_core1_ac3_f64_hint_ln_exp");
        crate::aot::compile_rl_to_executable(&f64_hint_prog, &exe_hint)
            .map_err(|e| format!("{e:?}"))?;
        let aot_hint_res = crate::aot::run_compiled_scalar_executable(&exe_hint);
        let _ = std::fs::remove_file(&exe_hint);
        let aot_hint = aot_hint_res.map_err(|e| format!("{e:?}"))?;
        let expected_hint = (0.5_f64.exp() + 4.0).ln() + 1.0;
        assert!((t0_hint - expected_hint).abs() < 1e-12);
        assert!((aot_hint - t0_hint).abs() < 1e-12);

        let mcp = crate::mcp::RulMcpServer::new();
        for rul_case in [nested_bounded_rul, f64_hint_rul] {
            let escaped = rul_case.replace('\n', "\\n");
            let req = format!(
                r#"{{"jsonrpc":"2.0","id":77,"method":"tools/call","params":{{"name":"rul_test_differential","arguments":{{"rul_source":"{escaped}"}}}}}}"#
            );
            let resp = mcp.handle_line(&req);
            assert!(
                resp.contains("DIFFERENTIAL_EQUIVALENCE_PASS"),
                "expected DIFFERENTIAL_EQUIVALENCE_PASS in MCP response, got: {resp}"
            );
        }

        Ok(())
    }

    #[test]
    fn test_tc_core1_rul_roundtrip() -> Result<(), String> {
        use crate::bytecode::CAP_DIVERGE;
        use crate::transpiler::{assemble_rul, program_to_rul};

        // Program 1: CAP_DIVERGE | CAP_NET_RING, ConstI64 extremes, LocalGet/LocalSet,
        // Block/Loop/If/Else/End/Br/BrIf, BlockSig (value-returning including node #0), and LoopBound.
        let rul_1 = "\
cap NET_RING|DIVERGE
proof 1 rule=block_sig target=0 lo=0 hi=0 witness=33
proof 2 rule=loop_bound target=0 lo=0 hi=1000 witness=0
node $n0 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=-9223372036854775808
node $n1 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=9223372036854775807
node $n2 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=0
node $n3 = CmpLt maskx1 fg=0 pol=l1 proof=0 tok=pure a=$n0 b=$n1
node $n4 = If i64x1 fg=0 pol=l1 proof=1 tok=pure a=$n3 b=0
node $n5 = Else i64x1 fg=0 pol=l1 proof=0 tok=pure a=$n0 b=1
node $n6 = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=$n1 b=1
node $n7 = LocalSet i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$n6
node $n8 = Block i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $n9 = Loop i64x1 fg=0 pol=l1 proof=2 tok=pure a=0 b=0
node $n10 = Loop i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $n11 = LocalGet i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $n12 = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$n11 b=$n2
node $n13 = LocalSet i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$n12
node $n14 = BrIf maskx1 fg=0 pol=l1 proof=0 tok=pure a=$n3 b=2
node $n15 = Br i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $n16 = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $n17 = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $n18 = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $n19 = Block i64x1 fg=0 pol=l1 proof=1 tok=pure a=0 b=0
node $n20 = LocalGet i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $n21 = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=$n20 b=1
output $n21
";
        let prog_1 = assemble_rul(rul_1).map_err(|e| format!("{e:?}"))?;
        assert_eq!(prog_1.capability_mask, CAP_NET_RING | CAP_DIVERGE);
        verify_program(&prog_1).map_err(|e| format!("{e:?}"))?;

        let rl_bytes_1 = prog_1.to_rl_bytes();
        let from_bin_1 = RulProgram::from_rl_bytes(&rl_bytes_1).map_err(|e| format!("{e:?}"))?;
        assert_eq!(from_bin_1.to_rl_bytes(), rl_bytes_1);

        let decompiled_1 = program_to_rul(&from_bin_1);
        let reassembled_1 = assemble_rul(&decompiled_1).map_err(|e| format!("{e:?}"))?;
        assert_eq!(reassembled_1.to_rl_bytes(), rl_bytes_1);

        let disasm_1 = disassemble_rl(&prog_1);
        assert!(disasm_1.contains("ConstI64"));
        assert!(disasm_1.contains("BlockSig"));
        assert!(disasm_1.contains("LoopBound"));

        // Program 2: Arena-tracking BlockSig (`target=0 lo=1 hi=2 witness=0`) + void If/Else/End.
        let rul_2 = "\
cap NONE
arena 0 len=8 lane=f64x4 mut=true ver=1
proof 1 rule=block_sig target=0 lo=1 hi=2 witness=0
node $c = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=42
node $m = CmpEq maskx1 fg=0 pol=l1 proof=0 tok=pure a=$c b=$c
node $if0 = If i64x1 fg=0 pol=l1 proof=1 tok=pure a=$m b=0
node $a_t = ArenaInput f64x4 fg=0 pol=l1 proof=0 tok=read(0,1) a=0 b=0
node $w_t = ArenaMutate f64x4 fg=0 pol=l1 proof=0 tok=consume(0,1) a=0 b=$a_t
node $el0 = Else i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $a_e = ArenaInput f64x4 fg=0 pol=l1 proof=0 tok=read(0,1) a=0 b=0
node $w_e = ArenaMutate f64x4 fg=0 pol=l1 proof=0 tok=consume(0,1) a=0 b=$a_e
node $end0 = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $a_post = ArenaInput f64x4 fg=0 pol=l1 proof=0 tok=read(0,2) a=0 b=0
node $out = ReduceSum f64x1 fg=0 pol=l1 proof=0 tok=pure a=$a_post b=0
output $out
";
        let prog_2 = assemble_rul(rul_2).map_err(|e| format!("{e:?}"))?;
        verify_program(&prog_2).map_err(|e| format!("{e:?}"))?;
        let rl_bytes_2 = prog_2.to_rl_bytes();
        let decompiled_2 = program_to_rul(&prog_2);
        let reassembled_2 = assemble_rul(&decompiled_2).map_err(|e| format!("{e:?}"))?;
        assert_eq!(reassembled_2.to_rl_bytes(), rl_bytes_2);

        Ok(())
    }

    fn run_tc_core2_scalar_diff(
        tag: &str,
        rul: &str,
        expected_elem: crate::bytecode::ElemType,
        expected_bits: u64,
    ) -> Result<(), String> {
        use crate::aot::{compile_rl_to_executable, run_compiled_structured_executable};
        use crate::transpiler::assemble_rul;

        let prog = assemble_rul(rul).map_err(|e| format!("{tag} assemble: {e:?}"))?;
        let summary = verify_program(&prog).map_err(|e| format!("{tag} verify: {e:?}"))?;
        assert_eq!(summary.output_elem, expected_elem, "{tag} output_elem");
        assert_eq!(summary.output_shape, ValueShape::Scalar, "{tag} shape");

        let rep0 = execute_tier0_interpreter(&prog, &[]).map_err(|e| format!("{tag} t0: {e:?}"))?;
        assert!(rep0.output_bytes.is_none(), "{tag} no output region");
        let ts = rep0
            .output
            .as_typed_scalar()
            .ok_or_else(|| format!("{tag} expected scalar output"))?;
        assert_eq!(ts.elem, expected_elem, "{tag} tier0 typed elem");
        assert_eq!(ts.bits, expected_bits, "{tag} tier0 bits");

        let exe_path =
            std::env::temp_dir().join(format!("rul_tc_core2_{}_{tag}", std::process::id()));
        compile_rl_to_executable(&prog, &exe_path)
            .map_err(|e| format!("{tag} aot compile: {e:?}"))?;
        let aot_res = run_compiled_structured_executable(&exe_path, &[]);
        let _ = std::fs::remove_file(&exe_path);
        let stdout = aot_res.map_err(|e| format!("{tag} aot exec: {e:?}"))?;
        let bytes: [u8; 8] = stdout
            .as_slice()
            .try_into()
            .map_err(|_e| format!("{tag} expected 8-byte stdout, got {}", stdout.len()))?;
        let aot_bits = u64::from_le_bytes(bytes);
        assert_eq!(aot_bits, expected_bits, "{tag} AOT != Tier0 bits");
        Ok(())
    }

    #[test]
    fn test_tc_core2_i64_u8_ops_and_cast() -> Result<(), String> {
        use crate::aot::{compile_rl_to_executable, run_compiled_structured_executable, AotError};
        use crate::bytecode::ElemType;
        use crate::engine::TypedScalar;
        use crate::transpiler::assemble_rul;

        // 1. Verifier rejects mixed-type operands, disallowed Cast pairs (including identity),
        //    ShrS/CmpLtU on non-I64, and MaskNot on non-BoolMask.
        let invalid_cases = [
            // Mixed I64 + U8
            "\
cap NONE
node $a = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=10
node $b = Cast u8x1 fg=0 pol=l1 proof=0 tok=pure a=$a b=0
node $bad = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$a b=$b
output $bad
",
            // Mixed U8 + F64
            "\
cap NONE
node $a = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=10
node $u = Cast u8x1 fg=0 pol=l1 proof=0 tok=pure a=$a b=0
node $f = ConstF64 f64x1 fg=0 pol=l1 proof=0 tok=pure const=1.0
node $bad = Add u8x1 fg=0 pol=l1 proof=0 tok=pure a=$u b=$f
output $bad
",
            // Identity Cast I64 -> I64
            "\
cap NONE
node $a = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=1
node $bad = Cast i64x1 fg=0 pol=l1 proof=0 tok=pure a=$a b=0
output $bad
",
            // Identity Cast U8 -> U8
            "\
cap NONE
node $a = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=1
node $u = Cast u8x1 fg=0 pol=l1 proof=0 tok=pure a=$a b=0
node $bad = Cast u8x1 fg=0 pol=l1 proof=0 tok=pure a=$u b=0
output $bad
",
            // Disallowed Cast BoolMask -> U8
            "\
cap NONE
node $a = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=1
node $m = CmpEq maskx1 fg=0 pol=l1 proof=0 tok=pure a=$a b=$a
node $bad = Cast u8x1 fg=0 pol=l1 proof=0 tok=pure a=$m b=0
output $bad
",
            // Disallowed Cast I64 -> BoolMask
            "\
cap NONE
node $a = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=1
node $bad = Cast maskx1 fg=0 pol=l1 proof=0 tok=pure a=$a b=0
output $bad
",
            // Disallowed Cast BoolMask -> F64
            "\
cap NONE
node $a = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=1
node $m = CmpEq maskx1 fg=0 pol=l1 proof=0 tok=pure a=$a b=$a
node $bad = Cast f64x1 fg=0 pol=l1 proof=0 tok=pure a=$m b=0
output $bad
",
            // ShrS on U8
            "\
cap NONE
node $a = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=200
node $b = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=2
node $ua = Cast u8x1 fg=0 pol=l1 proof=0 tok=pure a=$a b=0
node $ub = Cast u8x1 fg=0 pol=l1 proof=0 tok=pure a=$b b=0
node $bad = ShrS u8x1 fg=0 pol=l1 proof=0 tok=pure a=$ua b=$ub
output $bad
",
            // CmpLtU on U8
            "\
cap NONE
node $a = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=1
node $b = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=2
node $ua = Cast u8x1 fg=0 pol=l1 proof=0 tok=pure a=$a b=0
node $ub = Cast u8x1 fg=0 pol=l1 proof=0 tok=pure a=$b b=0
node $bad = CmpLtU maskx1 fg=0 pol=l1 proof=0 tok=pure a=$ua b=$ub
output $bad
",
            // MaskNot on I64
            "\
cap NONE
node $a = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=1
node $bad = MaskNot maskx1 fg=0 pol=l1 proof=0 tok=pure a=$a b=0
output $bad
",
            // MaskNot on U8
            "\
cap NONE
node $a = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=1
node $u = Cast u8x1 fg=0 pol=l1 proof=0 tok=pure a=$a b=0
node $bad = MaskNot maskx1 fg=0 pol=l1 proof=0 tok=pure a=$u b=0
output $bad
",
        ];
        for (i, src) in invalid_cases.iter().enumerate() {
            let p = assemble_rul(src).map_err(|e| format!("invalid_case[{i}] assemble: {e:?}"))?;
            let err = verify_program(&p);
            assert!(
                matches!(
                    err,
                    Err(crate::verifier::VerifyDiagnostic {
                        kind: VerifyErrorKind::ElementTypeMismatch { .. },
                        ..
                    })
                ),
                "invalid_case[{i}] expected ElementTypeMismatch, got {err:?}"
            );
        }

        // 2. Comprehensive I64 bitwise, shifts (& 63), signed Div/Rem, CmpLtU, MaskNot, BoolMask->I64.
        let i64_ops_rul = "\
cap NONE
node $neg100 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=-100
node $c7 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=7
node $c66 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=66
node $c1 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=1
node $neg1 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=-1
node $q = Div i64x1 fg=0 pol=l1 proof=0 tok=pure a=$neg100 b=$c7
node $r = Rem i64x1 fg=0 pol=l1 proof=0 tok=pure a=$neg100 b=$c7
node $qr = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$q b=$r
node $shl = Shl i64x1 fg=0 pol=l1 proof=0 tok=pure a=$c7 b=$c66
node $shrs = ShrS i64x1 fg=0 pol=l1 proof=0 tok=pure a=$neg100 b=$c66
node $shru = ShrU i64x1 fg=0 pol=l1 proof=0 tok=pure a=$neg1 b=$c66
node $band = BitAnd i64x1 fg=0 pol=l1 proof=0 tok=pure a=$shru b=$c7
node $bor = BitOr i64x1 fg=0 pol=l1 proof=0 tok=pure a=$shl b=$band
node $bxor = BitXor i64x1 fg=0 pol=l1 proof=0 tok=pure a=$bor b=$shrs
node $ult1 = CmpLtU maskx1 fg=0 pol=l1 proof=0 tok=pure a=$c1 b=$neg1
node $ult2 = CmpLtU maskx1 fg=0 pol=l1 proof=0 tok=pure a=$neg1 b=$c1
node $not2 = MaskNot maskx1 fg=0 pol=l1 proof=0 tok=pure a=$ult2 b=0
node $both = MaskAnd maskx1 fg=0 pol=l1 proof=0 tok=pure a=$ult1 b=$not2
node $b2i = Cast i64x1 fg=0 pol=l1 proof=0 tok=pure a=$both b=0
node $s1 = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$qr b=$bxor
node $out = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$s1 b=$b2i
output $out
";
        let q = -100_i64 / 7;
        let r = -100_i64 % 7;
        let shl = 7_i64.wrapping_shl(66 & 63);
        let shrs = (-100_i64).wrapping_shr(66 & 63);
        #[expect(
            clippy::cast_possible_wrap,
            reason = "reference logical right shift of u64::MAX by 2"
        )]
        let shru = (u64::MAX >> (66 & 63)) as i64;
        let expected_i64 = q
            .wrapping_add(r)
            .wrapping_add((shl | (shru & 7)) ^ shrs)
            .wrapping_add(1);
        run_tc_core2_scalar_diff(
            "ac1_i64_ops",
            i64_ops_rul,
            ElemType::I64,
            TypedScalar::i64(expected_i64).bits,
        )?;

        // 3. Comprehensive U8 wrapping Add/Sub/Mul, unsigned Div/Rem, BitAnd/Or/Xor, Shl (including 8-bit overflow)/ShrU (& 7),
        //    CmpGt/CmpLt/CmpEq, SelectZero, I64->U8 out-of-range truncation (-1 -> 255, 300 -> 44), and U8 typed scalar output.
        let u8_ops_rul = "\
cap NONE
node $c250 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=250
node $c10 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=10
node $c7 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=7
node $c9 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=9
node $cneg1 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=-1
node $c300 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=300
node $u250 = Cast u8x1 fg=0 pol=l1 proof=0 tok=pure a=$c250 b=0
node $u10 = Cast u8x1 fg=0 pol=l1 proof=0 tok=pure a=$c10 b=0
node $u7 = Cast u8x1 fg=0 pol=l1 proof=0 tok=pure a=$c7 b=0
node $u9 = Cast u8x1 fg=0 pol=l1 proof=0 tok=pure a=$c9 b=0
node $u255 = Cast u8x1 fg=0 pol=l1 proof=0 tok=pure a=$cneg1 b=0
node $u44 = Cast u8x1 fg=0 pol=l1 proof=0 tok=pure a=$c300 b=0
node $add = Add u8x1 fg=0 pol=l1 proof=0 tok=pure a=$u250 b=$u10
node $sub = Sub u8x1 fg=0 pol=l1 proof=0 tok=pure a=$add b=$u10
node $mul = Mul u8x1 fg=0 pol=l1 proof=0 tok=pure a=$sub b=$u7
node $div = Div u8x1 fg=0 pol=l1 proof=0 tok=pure a=$u250 b=$u7
node $rem = Rem u8x1 fg=0 pol=l1 proof=0 tok=pure a=$u250 b=$u7
node $shl = Shl u8x1 fg=0 pol=l1 proof=0 tok=pure a=$u250 b=$u9
node $shru = ShrU u8x1 fg=0 pol=l1 proof=0 tok=pure a=$u250 b=$u9
node $bx = BitXor u8x1 fg=0 pol=l1 proof=0 tok=pure a=$mul b=$div
node $bo = BitOr u8x1 fg=0 pol=l1 proof=0 tok=pure a=$bx b=$rem
node $ba = BitAnd u8x1 fg=0 pol=l1 proof=0 tok=pure a=$shl b=$shru
node $gt = CmpGt maskx1 fg=0 pol=l1 proof=0 tok=pure a=$u255 b=$u44
node $lt = CmpLt maskx1 fg=0 pol=l1 proof=0 tok=pure a=$u44 b=$u255
node $eq = CmpEq maskx1 fg=0 pol=l1 proof=0 tok=pure a=$u44 b=$u44
node $m1 = MaskAnd maskx1 fg=0 pol=l1 proof=0 tok=pure a=$gt b=$lt
node $m2 = MaskAnd maskx1 fg=0 pol=l1 proof=0 tok=pure a=$m1 b=$eq
node $sel = SelectZero u8x1 fg=0 pol=l1 proof=0 tok=pure a=$m2 b=$bo
node $t1 = Add u8x1 fg=0 pol=l1 proof=0 tok=pure a=$sel b=$ba
node $t2 = Add u8x1 fg=0 pol=l1 proof=0 tok=pure a=$t1 b=$u255
node $out = Add u8x1 fg=0 pol=l1 proof=0 tok=pure a=$t2 b=$u44
output $out
";
        let u_add = 250_u8.wrapping_add(10);
        let u_sub = u_add.wrapping_sub(10);
        let u_mul = u_sub.wrapping_mul(7);
        let u_div = 250_u8 / 7;
        let u_rem = 250_u8 % 7;
        let u_shl = 250_u8.wrapping_shl(9 & 7); // 250 << 1 == 244 (tests 8-bit overflow masking!)
        let u_shru = 250_u8.wrapping_shr(9 & 7);
        let expected_u8 = ((u_mul ^ u_div) | u_rem)
            .wrapping_add(u_shl & u_shru)
            .wrapping_add(255)
            .wrapping_add(44);
        run_tc_core2_scalar_diff(
            "ac1_u8_ops",
            u8_ops_rul,
            ElemType::U8,
            u64::from(expected_u8),
        )?;

        // 4. All 7 Cast directions including boundary values (-2^63 -> i64::MIN, -0.5 -> 0u8, 255.9 -> 255u8).
        let cast_f64_min_rul = "\
cap NONE
node $f = ConstF64 f64x1 fg=0 pol=l1 proof=0 tok=pure const=-9223372036854775808.0
node $out = Cast i64x1 fg=0 pol=l1 proof=0 tok=pure a=$f b=0
output $out
";
        run_tc_core2_scalar_diff(
            "ac1_cast_f64_i64_min",
            cast_f64_min_rul,
            ElemType::I64,
            TypedScalar::i64(i64::MIN).bits,
        )?;

        let cast_f64_u8_neg_half_rul = "\
cap NONE
node $f = ConstF64 f64x1 fg=0 pol=l1 proof=0 tok=pure const=-0.99
node $u = Cast u8x1 fg=0 pol=l1 proof=0 tok=pure a=$f b=0
node $f2 = ConstF64 f64x1 fg=0 pol=l1 proof=0 tok=pure const=255.9
node $u2 = Cast u8x1 fg=0 pol=l1 proof=0 tok=pure a=$f2 b=0
node $out = Add u8x1 fg=0 pol=l1 proof=0 tok=pure a=$u b=$u2
output $out
";
        run_tc_core2_scalar_diff(
            "ac1_cast_f64_u8_trunc",
            cast_f64_u8_neg_half_rul,
            ElemType::U8,
            255_u64,
        )?;

        let cast_int_to_f64_rul = "\
cap NONE
node $i = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=-42
node $fi = Cast f64x1 fg=0 pol=l1 proof=0 tok=pure a=$i b=0
node $c200 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=200
node $u = Cast u8x1 fg=0 pol=l1 proof=0 tok=pure a=$c200 b=0
node $fu = Cast f64x1 fg=0 pol=l1 proof=0 tok=pure a=$u b=0
node $out = Add f64x1 fg=0 pol=l1 proof=0 tok=pure a=$fi b=$fu
output $out
";
        run_tc_core2_scalar_diff(
            "ac1_cast_int_to_f64",
            cast_int_to_f64_rul,
            ElemType::F64,
            (158.0_f64).to_bits(),
        )?;

        // 5. Fail-closed equivalence on integer division/rem faults (exit 72) and Cast faults (exit 73).
        let div_fault_cases = [
            (
                "i64_div_zero",
                "\
cap NONE
node $a = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=42
node $z = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=0
node $out = Div i64x1 fg=0 pol=l1 proof=0 tok=pure a=$a b=$z
output $out
",
            ),
            (
                "i64_rem_zero",
                "\
cap NONE
node $a = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=42
node $z = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=0
node $out = Rem i64x1 fg=0 pol=l1 proof=0 tok=pure a=$a b=$z
output $out
",
            ),
            (
                "i64_min_div_neg1",
                "\
cap NONE
node $a = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=-9223372036854775808
node $b = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=-1
node $out = Div i64x1 fg=0 pol=l1 proof=0 tok=pure a=$a b=$b
output $out
",
            ),
            (
                "i64_min_rem_neg1",
                "\
cap NONE
node $a = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=-9223372036854775808
node $b = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=-1
node $out = Rem i64x1 fg=0 pol=l1 proof=0 tok=pure a=$a b=$b
output $out
",
            ),
            (
                "u8_div_zero",
                "\
cap NONE
node $a = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=10
node $z = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=0
node $ua = Cast u8x1 fg=0 pol=l1 proof=0 tok=pure a=$a b=0
node $uz = Cast u8x1 fg=0 pol=l1 proof=0 tok=pure a=$z b=0
node $out = Div u8x1 fg=0 pol=l1 proof=0 tok=pure a=$ua b=$uz
output $out
",
            ),
            (
                "u8_rem_zero",
                "\
cap NONE
node $a = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=10
node $z = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=0
node $ua = Cast u8x1 fg=0 pol=l1 proof=0 tok=pure a=$a b=0
node $uz = Cast u8x1 fg=0 pol=l1 proof=0 tok=pure a=$z b=0
node $out = Rem u8x1 fg=0 pol=l1 proof=0 tok=pure a=$ua b=$uz
output $out
",
            ),
        ];
        for (tag, src) in div_fault_cases {
            let p = assemble_rul(src).map_err(|e| format!("{tag}: {e:?}"))?;
            assert!(
                matches!(
                    execute_tier0_interpreter(&p, &[]),
                    Err(ExecError::IntegerDivisionError { .. })
                ),
                "{tag} Tier 0 expected IntegerDivisionError"
            );
            let exe =
                std::env::temp_dir().join(format!("rul_tc_core2_{}_{tag}", std::process::id()));
            compile_rl_to_executable(&p, &exe).map_err(|e| format!("{tag} compile: {e:?}"))?;
            let aot_res = run_compiled_structured_executable(&exe, &[]);
            let _ = std::fs::remove_file(&exe);
            assert!(
                matches!(aot_res, Err(AotError::IntegerDivisionError)),
                "{tag} AOT expected IntegerDivisionError (exit 72), got {aot_res:?}"
            );
        }

        // Cast fault cases (exit 73): NaN, +Inf, -Inf, +2^63 -> I64, -1.0 -> U8, 256.0 -> U8.
        let cast_fault_programs: Vec<(&str, RulProgram)> = vec![
            (
                "f64_nan_to_i64",
                RulProgram {
                    capability_mask: CAP_NONE,
                    arenas: Vec::new(),
                    proofs: Vec::new(),
                    nodes: vec![
                        NodeFrame::const_f64(f64::NAN, ScheduleHint::UNFUSED),
                        NodeFrame {
                            opcode: Opcode::Cast,
                            type_lane: TypeLane::I64_SCALAR,
                            schedule: ScheduleHint::UNFUSED,
                            proof_idx: 0,
                            token_op: TokenOp::PURE,
                            in_a: 0,
                            in_b: 0,
                        },
                    ],
                    output_node: 1,
                    const_data: Vec::new(),
                    link_meta: Vec::new(),
                    ffi_meta: Vec::new(),
                    export_meta: Vec::new(),
                },
            ),
            (
                "f64_2p63_to_i64",
                RulProgram {
                    capability_mask: CAP_NONE,
                    arenas: Vec::new(),
                    proofs: Vec::new(),
                    nodes: vec![
                        NodeFrame::const_f64(9_223_372_036_854_775_808.0, ScheduleHint::UNFUSED),
                        NodeFrame {
                            opcode: Opcode::Cast,
                            type_lane: TypeLane::I64_SCALAR,
                            schedule: ScheduleHint::UNFUSED,
                            proof_idx: 0,
                            token_op: TokenOp::PURE,
                            in_a: 0,
                            in_b: 0,
                        },
                    ],
                    output_node: 1,
                    const_data: Vec::new(),
                    link_meta: Vec::new(),
                    ffi_meta: Vec::new(),
                    export_meta: Vec::new(),
                },
            ),
            (
                "f64_neg_inf_to_i64",
                RulProgram {
                    capability_mask: CAP_NONE,
                    arenas: Vec::new(),
                    proofs: Vec::new(),
                    nodes: vec![
                        NodeFrame::const_f64(f64::NEG_INFINITY, ScheduleHint::UNFUSED),
                        NodeFrame {
                            opcode: Opcode::Cast,
                            type_lane: TypeLane::I64_SCALAR,
                            schedule: ScheduleHint::UNFUSED,
                            proof_idx: 0,
                            token_op: TokenOp::PURE,
                            in_a: 0,
                            in_b: 0,
                        },
                    ],
                    output_node: 1,
                    const_data: Vec::new(),
                    link_meta: Vec::new(),
                    ffi_meta: Vec::new(),
                    export_meta: Vec::new(),
                },
            ),
            (
                "f64_neg1_to_u8",
                RulProgram {
                    capability_mask: CAP_NONE,
                    arenas: Vec::new(),
                    proofs: Vec::new(),
                    nodes: vec![
                        NodeFrame::const_f64(-1.0, ScheduleHint::UNFUSED),
                        NodeFrame {
                            opcode: Opcode::Cast,
                            type_lane: TypeLane::U8_SCALAR,
                            schedule: ScheduleHint::UNFUSED,
                            proof_idx: 0,
                            token_op: TokenOp::PURE,
                            in_a: 0,
                            in_b: 0,
                        },
                    ],
                    output_node: 1,
                    const_data: Vec::new(),
                    link_meta: Vec::new(),
                    ffi_meta: Vec::new(),
                    export_meta: Vec::new(),
                },
            ),
            (
                "f64_256_to_u8",
                RulProgram {
                    capability_mask: CAP_NONE,
                    arenas: Vec::new(),
                    proofs: Vec::new(),
                    nodes: vec![
                        NodeFrame::const_f64(256.0, ScheduleHint::UNFUSED),
                        NodeFrame {
                            opcode: Opcode::Cast,
                            type_lane: TypeLane::U8_SCALAR,
                            schedule: ScheduleHint::UNFUSED,
                            proof_idx: 0,
                            token_op: TokenOp::PURE,
                            in_a: 0,
                            in_b: 0,
                        },
                    ],
                    output_node: 1,
                    const_data: Vec::new(),
                    link_meta: Vec::new(),
                    ffi_meta: Vec::new(),
                    export_meta: Vec::new(),
                },
            ),
            (
                "f64_pos_inf_to_i64",
                RulProgram {
                    capability_mask: CAP_NONE,
                    arenas: Vec::new(),
                    proofs: Vec::new(),
                    nodes: vec![
                        NodeFrame::const_f64(f64::INFINITY, ScheduleHint::UNFUSED),
                        NodeFrame {
                            opcode: Opcode::Cast,
                            type_lane: TypeLane::I64_SCALAR,
                            schedule: ScheduleHint::UNFUSED,
                            proof_idx: 0,
                            token_op: TokenOp::PURE,
                            in_a: 0,
                            in_b: 0,
                        },
                    ],
                    output_node: 1,
                    const_data: Vec::new(),
                    link_meta: Vec::new(),
                    ffi_meta: Vec::new(),
                    export_meta: Vec::new(),
                },
            ),
            (
                "f64_pos_inf_to_u8",
                RulProgram {
                    capability_mask: CAP_NONE,
                    arenas: Vec::new(),
                    proofs: Vec::new(),
                    nodes: vec![
                        NodeFrame::const_f64(f64::INFINITY, ScheduleHint::UNFUSED),
                        NodeFrame {
                            opcode: Opcode::Cast,
                            type_lane: TypeLane::U8_SCALAR,
                            schedule: ScheduleHint::UNFUSED,
                            proof_idx: 0,
                            token_op: TokenOp::PURE,
                            in_a: 0,
                            in_b: 0,
                        },
                    ],
                    output_node: 1,
                    const_data: Vec::new(),
                    link_meta: Vec::new(),
                    ffi_meta: Vec::new(),
                    export_meta: Vec::new(),
                },
            ),
            (
                "f64_neg_inf_to_u8",
                RulProgram {
                    capability_mask: CAP_NONE,
                    arenas: Vec::new(),
                    proofs: Vec::new(),
                    nodes: vec![
                        NodeFrame::const_f64(f64::NEG_INFINITY, ScheduleHint::UNFUSED),
                        NodeFrame {
                            opcode: Opcode::Cast,
                            type_lane: TypeLane::U8_SCALAR,
                            schedule: ScheduleHint::UNFUSED,
                            proof_idx: 0,
                            token_op: TokenOp::PURE,
                            in_a: 0,
                            in_b: 0,
                        },
                    ],
                    output_node: 1,
                    const_data: Vec::new(),
                    link_meta: Vec::new(),
                    ffi_meta: Vec::new(),
                    export_meta: Vec::new(),
                },
            ),
            (
                "f64_nan_to_u8",
                RulProgram {
                    capability_mask: CAP_NONE,
                    arenas: Vec::new(),
                    proofs: Vec::new(),
                    nodes: vec![
                        NodeFrame::const_f64(f64::NAN, ScheduleHint::UNFUSED),
                        NodeFrame {
                            opcode: Opcode::Cast,
                            type_lane: TypeLane::U8_SCALAR,
                            schedule: ScheduleHint::UNFUSED,
                            proof_idx: 0,
                            token_op: TokenOp::PURE,
                            in_a: 0,
                            in_b: 0,
                        },
                    ],
                    output_node: 1,
                    const_data: Vec::new(),
                    link_meta: Vec::new(),
                    ffi_meta: Vec::new(),
                    export_meta: Vec::new(),
                },
            ),
        ];
        for (tag, p) in cast_fault_programs {
            assert!(
                matches!(
                    execute_tier0_interpreter(&p, &[]),
                    Err(ExecError::CastOutOfRange { .. })
                ),
                "{tag} Tier 0 expected CastOutOfRange"
            );
            let exe =
                std::env::temp_dir().join(format!("rul_tc_core2_{}_{tag}", std::process::id()));
            compile_rl_to_executable(&p, &exe).map_err(|e| format!("{tag} compile: {e:?}"))?;
            let aot_res = run_compiled_structured_executable(&exe, &[]);
            let _ = std::fs::remove_file(&exe);
            assert!(
                matches!(aot_res, Err(AotError::CastOutOfRange)),
                "{tag} AOT expected CastOutOfRange (exit 73), got {aot_res:?}"
            );
        }

        Ok(())
    }

    #[test]
    fn test_tc_core2_growable_regions_and_bounds() -> Result<(), String> {
        use crate::aot::{compile_rl_to_executable, run_compiled_structured_executable, AotError};
        use crate::bytecode::ElemType;
        use crate::transpiler::assemble_rul;

        // 1. Verifier rejects invalid RegionDecl entries and malformed region opcodes.
        let invalid_decl_cases = [
            // slot >= 64
            "\
cap NONE
proof 1 rule=region_decl target=64 lo=0 hi=16 witness=u8:plain
node $out = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=0
output $out
",
            // duplicate slot
            "\
cap NONE
proof 1 rule=region_decl target=2 lo=0 hi=16 witness=u8:plain
proof 2 rule=region_decl target=2 lo=0 hi=32 witness=i64:plain
node $out = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=0
output $out
",
            // min_len > max_len
            "\
cap NONE
proof 1 rule=region_decl target=0 lo=20 hi=10 witness=i64:plain
node $out = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=0
output $out
",
            // max_len bytes > MAX_REGION_BYTES (33_554_433 * 8 > 256 MiB)
            "\
cap NONE
proof 1 rule=region_decl target=0 lo=0 hi=33554433 witness=i64:plain
node $out = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=0
output $out
",
            // unsupported element type (tag 4 is not a valid ElemType)
            "\
cap NONE
proof 1 rule=region_decl target=0 lo=0 hi=16 witness=4
node $out = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=0
output $out
",
            // RegionFree when min_len > 0
            "\
cap NONE
proof 1 rule=region_decl target=0 lo=4 hi=16 witness=u8:plain
node $fr = RegionFree u8x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $out = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=0
output $out
",
            // Undeclared slot
            "\
cap NONE
node $out = RegionLen i64x1 fg=0 pol=l1 proof=0 tok=pure a=5 b=0
output $out
",
            // Element type mismatch on RegionLoad
            "\
cap NONE
proof 1 rule=region_decl target=0 lo=4 hi=16 witness=u8:plain
node $z = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=0
node $out = RegionLoad i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$z
output $out
",
            // Non-pure token on region opcode
            "\
cap NONE
arena 0 len=4 lane=f64x4 mut=false ver=1
proof 1 rule=region_decl target=0 lo=0 hi=16 witness=u8:plain
node $out = RegionLen i64x1 fg=0 pol=l1 proof=0 tok=read(0,1) a=0 b=0
output $out
",
        ];
        for (i, src) in invalid_decl_cases.iter().enumerate() {
            let p = assemble_rul(src).map_err(|e| format!("invalid_decl[{i}] assemble: {e:?}"))?;
            assert!(
                verify_program(&p).is_err(),
                "invalid_decl[{i}] must be rejected by verifier"
            );
        }

        // 2. Full lifecycle across U8, I64, F64 regions (slots 0, 7, 63), growth across 4096B page boundaries
        //    (triggering SYS_mremap), zero-initialization after RegionNew shrink + RegionGrow, and RegionFree.
        let lifecycle_rul = "\
cap NONE
proof 1 rule=region_decl target=0 lo=0 hi=10000 witness=u8:plain
proof 2 rule=region_decl target=7 lo=4 hi=1000 witness=i64:plain
proof 3 rule=region_decl target=63 lo=2 hi=8 witness=f64:plain
node $c0 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=0
node $c1 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=1
node $c3 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=3
node $c10 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=10
node $c5000 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=5000
node $c4999 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=4999
node $c77 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=77
node $u77 = Cast u8x1 fg=0 pol=l1 proof=0 tok=pure a=$c77 b=0
node $g1 = RegionGrow i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$c10
node $st1 = RegionStore u8x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$c3 c=$u77
node $g2 = RegionGrow i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$c5000
node $ld_old = RegionLoad u8x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$c3
node $ld_new_zero = RegionLoad u8x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$c4999
node $rn = RegionNew u8x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$c0
node $g3 = RegionGrow i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$c10
node $ld_rezero = RegionLoad u8x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$c3
node $fr = RegionFree u8x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $len_after_free = RegionLen i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $i_init_zero = RegionLoad i64x1 fg=0 pol=l1 proof=0 tok=pure a=7 b=$c3
node $st_i = RegionStore i64x1 fg=0 pol=l1 proof=0 tok=pure a=7 b=$c3 c=$c5000
node $ld_i = RegionLoad i64x1 fg=0 pol=l1 proof=0 tok=pure a=7 b=$c3
node $f_val = ConstF64 f64x1 fg=0 pol=l1 proof=0 tok=pure const=12.5
node $st_f = RegionStore f64x1 fg=0 pol=l1 proof=0 tok=pure a=63 b=$c1 c=$f_val
node $ld_f0 = RegionLoad f64x1 fg=0 pol=l1 proof=0 tok=pure a=63 b=$c0
node $ld_f1 = RegionLoad f64x1 fg=0 pol=l1 proof=0 tok=pure a=63 b=$c1
node $fsum = Add f64x1 fg=0 pol=l1 proof=0 tok=pure a=$ld_f0 b=$ld_f1
node $fsum_i = Cast i64x1 fg=0 pol=l1 proof=0 tok=pure a=$fsum b=0
node $u_old_i = Cast i64x1 fg=0 pol=l1 proof=0 tok=pure a=$ld_old b=0
node $u_zero_i = Cast i64x1 fg=0 pol=l1 proof=0 tok=pure a=$ld_new_zero b=0
node $u_rezero_i = Cast i64x1 fg=0 pol=l1 proof=0 tok=pure a=$ld_rezero b=0
node $a1 = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$g1 b=$g2
node $a2 = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$a1 b=$g3
node $a3 = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$a2 b=$len_after_free
node $a4 = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$a3 b=$i_init_zero
node $a5 = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$a4 b=$ld_i
node $a6 = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$a5 b=$fsum_i
node $a7 = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$a6 b=$u_old_i
node $a8 = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$a7 b=$u_zero_i
node $out = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$a8 b=$u_rezero_i
output $out
";
        let lifecycle_prog = assemble_rul(lifecycle_rul).map_err(|e| format!("{e:?}"))?;
        let summary = verify_program(&lifecycle_prog).map_err(|e| format!("{e:?}"))?;
        assert!(
            !summary.zero_runtime_bounds_checks,
            "unproven region accesses must set zero_runtime_bounds_checks = false"
        );
        assert_eq!(
            execute_tier1_stencil(&lifecycle_prog, &[]),
            Err(ExecError::UnsupportedInColumnarTier)
        );
        assert_eq!(
            execute_tier2_fused(&lifecycle_prog, &[]),
            Err(ExecError::UnsupportedInColumnarTier)
        );
        // Expected: g1(10) + g2(5010) + g3(10) + len_after_free(0) + i_init_zero(0) + ld_i(5000) + fsum_i(12) + u_old_i(77) + 0 + 0 = 10119
        run_tc_core2_scalar_diff("ac2_lifecycle", lifecycle_rul, ElemType::I64, 10_119_u64)?;

        // 2b. Exercise 8-byte (I64) RegionGrow across page boundaries, non-zero RegionNew exceeding capacity
        //     (munmap + mmap), non-zero RegionNew within existing capacity (rep stosb zeroing), and
        //     RegionFree followed by re-allocation via RegionGrow from cap_bytes == 0.
        let i64_reset_realloc_rul = "\
cap NONE
proof 1 rule=region_decl target=0 lo=0 hi=4000 witness=i64:plain
node $c0 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=0
node $c3 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=3
node $c4 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=4
node $c5 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=5
node $c10 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=10
node $c599 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=599
node $c600 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=600
node $c1500 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=1500
node $s1 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=1111
node $s2 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=2222
node $s3 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=3333
node $g600 = RegionGrow i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$c600
node $st_a = RegionStore i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$c3 c=$s1
node $st_b = RegionStore i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$c599 c=$s2
node $ld_599 = RegionLoad i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$c599
node $rn_big = RegionNew i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$c1500
node $len_big = RegionLen i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $ld_big_zero = RegionLoad i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$c3
node $st_c = RegionStore i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$c3 c=$s1
node $rn_small = RegionNew i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$c10
node $len_small = RegionLen i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $ld_small_zero = RegionLoad i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$c3
node $fr = RegionFree i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $g5 = RegionGrow i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$c5
node $st_d = RegionStore i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$c4 c=$s3
node $ld_d = RegionLoad i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$c4
node $ld_d0 = RegionLoad i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$c0
node $t1 = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$g600 b=$ld_599
node $t2 = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$t1 b=$len_big
node $t3 = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$t2 b=$ld_big_zero
node $t4 = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$t3 b=$len_small
node $t5 = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$t4 b=$ld_small_zero
node $t6 = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$t5 b=$g5
node $t7 = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$t6 b=$ld_d
node $out = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$t7 b=$ld_d0
output $out
";
        // Expected: 600 + 2222 + 1500 + 0 + 10 + 0 + 5 + 3333 + 0 = 7670
        run_tc_core2_scalar_diff(
            "ac2_i64_reset_realloc",
            i64_reset_realloc_rul,
            ElemType::I64,
            7_670_u64,
        )?;

        // 3. Runtime bounds checks (exit 71) and allocation/range checks (exit 74) match across Tier 0 & AOT.
        let oob_cases = [
            (
                "oob_eq_len",
                "\
cap NONE
proof 1 rule=region_decl target=0 lo=4 hi=16 witness=i64:plain
node $idx = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=4
node $out = RegionLoad i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$idx
output $out
",
            ),
            (
                "oob_neg_idx",
                "\
cap NONE
proof 1 rule=region_decl target=0 lo=4 hi=16 witness=i64:plain
node $idx = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=-1
node $out = RegionLoad i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$idx
output $out
",
            ),
            (
                "oob_store_after_free",
                "\
cap NONE
proof 1 rule=region_decl target=0 lo=0 hi=16 witness=i64:plain
node $c2 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=2
node $g = RegionGrow i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$c2
node $fr = RegionFree i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $c0 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=0
node $st = RegionStore i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$c0 c=$g
output $g
",
            ),
        ];
        for (tag, src) in oob_cases {
            let p = assemble_rul(src).map_err(|e| format!("{tag}: {e:?}"))?;
            assert!(
                matches!(
                    execute_tier0_interpreter(&p, &[]),
                    Err(ExecError::RegionBoundsOutOfRange { .. })
                ),
                "{tag} Tier 0 expected RegionBoundsOutOfRange"
            );
            let exe =
                std::env::temp_dir().join(format!("rul_tc_core2_{}_{tag}", std::process::id()));
            compile_rl_to_executable(&p, &exe).map_err(|e| format!("{tag} compile: {e:?}"))?;
            let aot_res = run_compiled_structured_executable(&exe, &[]);
            let _ = std::fs::remove_file(&exe);
            assert!(
                matches!(aot_res, Err(AotError::GatherOutOfBounds)),
                "{tag} AOT expected GatherOutOfBounds (exit 71), got {aot_res:?}"
            );
        }

        let oom_cases = [
            (
                "new_below_min",
                "\
cap NONE
proof 1 rule=region_decl target=0 lo=4 hi=16 witness=i64:plain
node $c3 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=3
node $rn = RegionNew i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$c3
output $c3
",
            ),
            (
                "new_above_max",
                "\
cap NONE
proof 1 rule=region_decl target=0 lo=4 hi=16 witness=i64:plain
node $c17 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=17
node $rn = RegionNew i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$c17
output $c17
",
            ),
            (
                "new_negative",
                "\
cap NONE
proof 1 rule=region_decl target=0 lo=0 hi=16 witness=i64:plain
node $cn = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=-5
node $rn = RegionNew i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$cn
output $cn
",
            ),
            (
                "grow_negative",
                "\
cap NONE
proof 1 rule=region_decl target=0 lo=0 hi=16 witness=i64:plain
node $cn = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=-1
node $out = RegionGrow i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$cn
output $out
",
            ),
            (
                "grow_above_max",
                "\
cap NONE
proof 1 rule=region_decl target=0 lo=4 hi=16 witness=i64:plain
node $c13 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=13
node $out = RegionGrow i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$c13
output $out
",
            ),
        ];
        for (tag, src) in oom_cases {
            let p = assemble_rul(src).map_err(|e| format!("{tag}: {e:?}"))?;
            assert!(
                matches!(
                    execute_tier0_interpreter(&p, &[]),
                    Err(ExecError::RegionAllocationFailed { .. })
                ),
                "{tag} Tier 0 expected RegionAllocationFailed"
            );
            let exe =
                std::env::temp_dir().join(format!("rul_tc_core2_{}_{tag}", std::process::id()));
            compile_rl_to_executable(&p, &exe).map_err(|e| format!("{tag} compile: {e:?}"))?;
            let aot_res = run_compiled_structured_executable(&exe, &[]);
            let _ = std::fs::remove_file(&exe);
            assert!(
                matches!(aot_res, Err(AotError::RegionAllocationFailed)),
                "{tag} AOT expected RegionAllocationFailed (exit 74), got {aot_res:?}"
            );
        }

        Ok(())
    }

    #[test]
    fn test_tc_core2_rul_roundtrip() -> Result<(), String> {
        use crate::transpiler::{assemble_rul, program_to_rul};

        let rul = "\
cap NONE
proof 1 rule=region_decl target=0 lo=0 hi=1024 witness=u8:input
proof 2 rule=region_decl target=1 lo=0 hi=1024 witness=u8:output
proof 3 rule=region_decl target=2 lo=8 hi=64 witness=i64:plain
proof 4 rule=region_decl target=3 lo=0 hi=32 witness=f64:plain
proof 5 rule=region_index_in_bounds target=2 lo=0 hi=8 witness=0
node $c0 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=0
node $c1 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=1
node $c7 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=7
node $c3 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=3
node $rem = Rem i64x1 fg=0 pol=l1 proof=0 tok=pure a=$c7 b=$c3
node $band = BitAnd i64x1 fg=0 pol=l1 proof=0 tok=pure a=$rem b=$c7
node $bor = BitOr i64x1 fg=0 pol=l1 proof=0 tok=pure a=$band b=$c1
node $bxor = BitXor i64x1 fg=0 pol=l1 proof=0 tok=pure a=$bor b=$c3
node $shl = Shl i64x1 fg=0 pol=l1 proof=0 tok=pure a=$bxor b=$c1
node $shru = ShrU i64x1 fg=0 pol=l1 proof=0 tok=pure a=$shl b=$c1
node $shrs = ShrS i64x1 fg=0 pol=l1 proof=0 tok=pure a=$shru b=$c1
node $ult = CmpLtU maskx1 fg=0 pol=l1 proof=0 tok=pure a=$c0 b=$c7
node $nult = MaskNot maskx1 fg=0 pol=l1 proof=0 tok=pure a=$ult b=0
node $u = Cast u8x1 fg=0 pol=l1 proof=0 tok=pure a=$shrs b=0
node $i_from_u = Cast i64x1 fg=0 pol=l1 proof=0 tok=pure a=$u b=0
node $i_from_m = Cast i64x1 fg=0 pol=l1 proof=0 tok=pure a=$nult b=0
node $st2 = RegionStore i64x1 fg=0 pol=l1 proof=5 tok=pure a=2 b=$band c=$i_from_u
node $ld2 = RegionLoad i64x1 fg=0 pol=l1 proof=5 tok=pure a=2 b=$c0
node $len0 = RegionLen i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $g1 = RegionGrow i64x1 fg=0 pol=l1 proof=0 tok=pure a=1 b=$c1
node $st1 = RegionStore u8x1 fg=0 pol=l1 proof=0 tok=pure a=1 b=$c0 c=$u
node $rn3 = RegionNew f64x1 fg=0 pol=l1 proof=0 tok=pure a=3 b=$c1
node $fr3 = RegionFree f64x1 fg=0 pol=l1 proof=0 tok=pure a=3 b=0
node $s1 = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$ld2 b=$len0
node $s2 = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$s1 b=$g1
node $out = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$s2 b=$i_from_m
output $out
";
        let prog = assemble_rul(rul).map_err(|e| format!("{e:?}"))?;
        verify_program(&prog).map_err(|e| format!("{e:?}"))?;

        let rl_bytes = prog.to_rl_bytes();
        let decoded = RulProgram::from_rl_bytes(&rl_bytes).map_err(|e| format!("{e:?}"))?;
        assert_eq!(decoded.to_rl_bytes(), rl_bytes);

        let decompiled = program_to_rul(&decoded);
        assert!(decompiled.contains("rule=region_decl"));
        assert!(decompiled.contains("witness=u8:input"));
        assert!(decompiled.contains("witness=u8:output"));
        assert!(decompiled.contains("rule=region_index_in_bounds"));

        let reassembled = assemble_rul(&decompiled).map_err(|e| format!("{e:?}"))?;
        assert_eq!(reassembled.to_rl_bytes(), rl_bytes);

        let disasm = disassemble_rl(&prog);
        assert!(disasm.contains("RegionStore"));
        assert!(disasm.contains("RegionDecl"));
        assert!(disasm.contains("RegionIndexInBounds"));
        Ok(())
    }

    #[test]
    fn test_tc_core2_io_regions() -> Result<(), String> {
        use crate::aot::{compile_rl_to_executable, run_compiled_structured_executable, AotError};
        use crate::engine::execute_tier0_interpreter_with_input;
        use crate::transpiler::assemble_rul;

        // 1. Verifier rejects invalid input/output region declarations.
        let bad_io_decls = [
            // Input region not U8
            "\
cap NONE
proof 1 rule=region_decl target=0 lo=0 hi=64 witness=i64:input
node $out = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=0
output $out
",
            // Output region not U8
            "\
cap NONE
proof 1 rule=region_decl target=0 lo=0 hi=64 witness=f64:output
node $out = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=0
output $out
",
            // Input region with min_len != 0
            "\
cap NONE
proof 1 rule=region_decl target=0 lo=1 hi=64 witness=u8:input
node $out = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=0
output $out
",
            // Duplicate input region
            "\
cap NONE
proof 1 rule=region_decl target=0 lo=0 hi=64 witness=u8:input
proof 2 rule=region_decl target=1 lo=0 hi=64 witness=u8:input
node $out = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=0
output $out
",
            // Duplicate output region
            "\
cap NONE
proof 1 rule=region_decl target=0 lo=0 hi=64 witness=u8:output
proof 2 rule=region_decl target=1 lo=0 hi=64 witness=u8:output
node $out = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=0
output $out
",
        ];
        for (i, src) in bad_io_decls.iter().enumerate() {
            let p = assemble_rul(src).map_err(|e| format!("bad_io[{i}]: {e:?}"))?;
            assert!(
                verify_program(&p).is_err(),
                "bad_io[{i}] must fail verification"
            );
        }

        // 2. Transform stdin -> reversed XOR 0x5A into output region (max_len = 16384), testing empty,
        //    small, multi-page (> 4096B mremap), exact max_len, and overflow (> max_len -> exit 74, empty stdout).
        let xform_rul = "\
cap DIVERGE
proof 1 rule=region_decl target=0 lo=0 hi=16384 witness=u8:input
proof 2 rule=region_decl target=1 lo=0 hi=16384 witness=u8:output
node $c0 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=0
node $c1 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=1
node $k5a = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=90
node $uk = Cast u8x1 fg=0 pol=l1 proof=0 tok=pure a=$k5a b=0
node $n = RegionLen i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $g = RegionGrow i64x1 fg=0 pol=l1 proof=0 tok=pure a=1 b=$n
node $si = LocalSet i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$c0
node $blk = Block i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $lp = Loop i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $i = LocalGet i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $done = CmpEq maskx1 fg=0 pol=l1 proof=0 tok=pure a=$i b=$n
node $br_done = BrIf maskx1 fg=0 pol=l1 proof=0 tok=pure a=$done b=1
node $b = RegionLoad u8x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$i
node $xb = BitXor u8x1 fg=0 pol=l1 proof=0 tok=pure a=$b b=$uk
node $n_sub1 = Sub i64x1 fg=0 pol=l1 proof=0 tok=pure a=$n b=$c1
node $dst = Sub i64x1 fg=0 pol=l1 proof=0 tok=pure a=$n_sub1 b=$i
node $st = RegionStore u8x1 fg=0 pol=l1 proof=0 tok=pure a=1 b=$dst c=$xb
node $i1 = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$i b=$c1
node $ui = LocalSet i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$i1
node $back = Br i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $end_lp = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $end_blk = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
output $g
";
        let xform_prog = assemble_rul(xform_rul).map_err(|e| format!("{e:?}"))?;
        verify_program(&xform_prog).map_err(|e| format!("{e:?}"))?;
        let exe_xform =
            std::env::temp_dir().join(format!("rul_tc_core2_io_xform_{}", std::process::id()));
        compile_rl_to_executable(&xform_prog, &exe_xform).map_err(|e| format!("{e:?}"))?;

        let multipage_input: Vec<u8> = (0..10_000usize)
            .map(|i| ((i * 31 + 7) & 0xFF) as u8)
            .collect();
        let exact_max_input: Vec<u8> = (0..16_384usize)
            .map(|i| ((i * 13 + 3) & 0xFF) as u8)
            .collect();
        for payload in [
            &b""[..],
            &b"Hello, Rul v0.5!"[..],
            &multipage_input,
            &exact_max_input,
        ] {
            let expected: Vec<u8> = payload.iter().rev().map(|&b| b ^ 0x5A).collect();
            let rep0 = execute_tier0_interpreter_with_input(&xform_prog, &[], payload)
                .map_err(|e| format!("t0 len={}: {e:?}", payload.len()))?;
            assert_eq!(rep0.output_bytes.as_deref(), Some(expected.as_slice()));
            let ts = rep0
                .output
                .as_typed_scalar()
                .ok_or_else(|| "expected typed scalar alongside output_bytes".to_owned())?;
            assert_eq!(ts.bits, payload.len() as u64);

            let aot_out = run_compiled_structured_executable(&exe_xform, payload)
                .map_err(|e| format!("aot len={}: {e:?}", payload.len()))?;
            assert_eq!(aot_out, expected);
        }

        // Input exceeding max_len (16385 > 16384) -> fail closed with exit 74 & 0 stdout bytes.
        let overflow_input = vec![0xAB_u8; 16_385];
        assert!(matches!(
            execute_tier0_interpreter_with_input(&xform_prog, &[], &overflow_input),
            Err(ExecError::RegionAllocationFailed { slot: 0 })
        ));
        let aot_over = run_compiled_structured_executable(&exe_xform, &overflow_input);
        let _ = std::fs::remove_file(&exe_xform);
        assert!(
            matches!(aot_over, Err(AotError::RegionAllocationFailed)),
            "expected RegionAllocationFailed (exit 74, empty stdout), got {aot_over:?}"
        );

        // 3. Input region with max_len == 0: empty input ok, 1-byte input fails with exit 74 (Tier 0 == AOT).
        let zero_max_rul = "\
cap NONE
proof 1 rule=region_decl target=0 lo=0 hi=0 witness=u8:input
node $out = RegionLen i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
output $out
";
        let zero_prog = assemble_rul(zero_max_rul).map_err(|e| format!("{e:?}"))?;
        let t0_zero_ok = execute_tier0_interpreter_with_input(&zero_prog, &[], &[])
            .map_err(|e| format!("t0 zero ok: {e:?}"))?;
        assert_eq!(t0_zero_ok.output.as_typed_scalar().map(|s| s.bits), Some(0));
        assert!(matches!(
            execute_tier0_interpreter_with_input(&zero_prog, &[], b"x"),
            Err(ExecError::RegionAllocationFailed { slot: 0 })
        ));
        let exe_zero =
            std::env::temp_dir().join(format!("rul_tc_core2_io_zero_{}", std::process::id()));
        compile_rl_to_executable(&zero_prog, &exe_zero).map_err(|e| format!("{e:?}"))?;
        let ok_zero =
            run_compiled_structured_executable(&exe_zero, &[]).map_err(|e| format!("{e:?}"))?;
        assert_eq!(ok_zero, 0_u64.to_le_bytes());
        let fail_zero = run_compiled_structured_executable(&exe_zero, b"x");
        let _ = std::fs::remove_file(&exe_zero);
        assert!(matches!(fail_zero, Err(AotError::RegionAllocationFailed)));

        // 4. Mid-execution trap after writing to output region must fail in Tier 0 and emit ZERO stdout bytes in AOT.
        let trap_after_write_rul = "\
cap NONE
proof 1 rule=region_decl target=0 lo=4 hi=16 witness=u8:output
node $c0 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=0
node $c65 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=65
node $u65 = Cast u8x1 fg=0 pol=l1 proof=0 tok=pure a=$c65 b=0
node $st = RegionStore u8x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$c0 c=$u65
node $trap = Div i64x1 fg=0 pol=l1 proof=0 tok=pure a=$c65 b=$c0
output $trap
";
        let trap_prog = assemble_rul(trap_after_write_rul).map_err(|e| format!("{e:?}"))?;
        assert!(matches!(
            execute_tier0_interpreter_with_input(&trap_prog, &[], &[]),
            Err(ExecError::IntegerDivisionError { .. })
        ));
        let exe_trap =
            std::env::temp_dir().join(format!("rul_tc_core2_io_trap_{}", std::process::id()));
        compile_rl_to_executable(&trap_prog, &exe_trap).map_err(|e| format!("{e:?}"))?;
        // `run_compiled_structured_executable` explicitly fails if any stdout bytes are written on fail-closed exit.
        let trap_res = run_compiled_structured_executable(&exe_trap, &[]);
        let _ = std::fs::remove_file(&exe_trap);
        assert!(matches!(trap_res, Err(AotError::IntegerDivisionError)));

        // 5. Pipe-deadlock regression: output-only program emitting 100 KiB fed 100 KiB of unread stdin
        //    must finish cleanly without blocking.
        let big_out_only_rul = "\
cap NONE
proof 1 rule=region_decl target=0 lo=102400 hi=102400 witness=u8:output
node $c0 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=0
node $c99 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=99
node $u99 = Cast u8x1 fg=0 pol=l1 proof=0 tok=pure a=$c99 b=0
node $st = RegionStore u8x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$c0 c=$u99
output $c0
";
        let big_out_prog = assemble_rul(big_out_only_rul).map_err(|e| format!("{e:?}"))?;
        let exe_big_out =
            std::env::temp_dir().join(format!("rul_tc_core2_io_big_out_{}", std::process::id()));
        compile_rl_to_executable(&big_out_prog, &exe_big_out).map_err(|e| format!("{e:?}"))?;
        let large_unread_stdin = vec![0x55_u8; 102_400];
        let big_out_bytes = run_compiled_structured_executable(&exe_big_out, &large_unread_stdin)
            .map_err(|e| format!("big_out_only: {e:?}"))?;
        let _ = std::fs::remove_file(&exe_big_out);
        assert_eq!(big_out_bytes.len(), 102_400);
        assert_eq!(big_out_bytes.first().copied(), Some(99));
        assert_eq!(big_out_bytes.last().copied(), Some(0));

        Ok(())
    }

    #[test]
    fn test_tc_core2_region_index_proof_elision() -> Result<(), String> {
        use crate::aot::compile_to_elf64_bytes;
        use crate::bytecode::ElemType;
        use crate::transpiler::assemble_rul;

        // 1. Valid proven accesses: ConstI64 c (0 <= c < bound_hi <= min_len) AND BitAnd with ConstI64 m
        //    (both operand orders, even with negative runtime LHS), keeping zero_runtime_bounds_checks == true!
        let proven_rul = "\
cap NONE
proof 1 rule=region_decl target=1 lo=16 hi=32 witness=i64:plain
proof 2 rule=region_index_in_bounds target=1 lo=0 hi=16 witness=0
node $c5 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=5
node $c15 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=15
node $neg = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=-1
node $v1 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=111
node $v2 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=222
node $idx_rhs = BitAnd i64x1 fg=0 pol=l1 proof=0 tok=pure a=$neg b=$c15
node $idx_lhs = BitAnd i64x1 fg=0 pol=l1 proof=0 tok=pure a=$c15 b=$neg
node $st1 = RegionStore i64x1 fg=0 pol=l1 proof=2 tok=pure a=1 b=$c5 c=$v1
node $st2 = RegionStore i64x1 fg=0 pol=l1 proof=2 tok=pure a=1 b=$idx_rhs c=$v2
node $ld1 = RegionLoad i64x1 fg=0 pol=l1 proof=2 tok=pure a=1 b=$c5
node $ld2 = RegionLoad i64x1 fg=0 pol=l1 proof=2 tok=pure a=1 b=$idx_lhs
node $out = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$ld1 b=$ld2
output $out
";
        let proven_prog = assemble_rul(proven_rul).map_err(|e| format!("{e:?}"))?;
        let proven_summary = verify_program(&proven_prog).map_err(|e| format!("{e:?}"))?;
        assert!(
            proven_summary.zero_runtime_bounds_checks,
            "all region accesses proven -> zero_runtime_bounds_checks must be true"
        );
        run_tc_core2_scalar_diff("ac6_proven", proven_rul, ElemType::I64, 333_u64)?;

        // Compare emitted code size vs identical unproven program: elided bounds checks emit strictly fewer bytes.
        let unproven_rul = proven_rul.replace("proof=2", "proof=0");
        let unproven_prog = assemble_rul(&unproven_rul).map_err(|e| format!("{e:?}"))?;
        let unproven_summary = verify_program(&unproven_prog).map_err(|e| format!("{e:?}"))?;
        assert!(!unproven_summary.zero_runtime_bounds_checks);
        let (_elf_p, rep_p) = compile_to_elf64_bytes(&proven_prog).map_err(|e| format!("{e:?}"))?;
        let (_elf_u, rep_u) =
            compile_to_elf64_bytes(&unproven_prog).map_err(|e| format!("{e:?}"))?;
        assert!(
            rep_p.machine_code_bytes < rep_u.machine_code_bytes,
            "proven accesses must elide runtime bounds check instructions ({} vs {})",
            rep_p.machine_code_bytes,
            rep_u.machine_code_bytes
        );

        // 2. Every invalid RegionIndexInBounds use must fail with VerifyErrorKind::InvalidRefinementProof.
        let invalid_proof_cases = [
            // Wrong rule kind (points to RegionDecl at proof 1)
            "\
cap NONE
proof 1 rule=region_decl target=0 lo=16 hi=16 witness=i64:plain
node $c0 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=0
node $out = RegionLoad i64x1 fg=0 pol=l1 proof=1 tok=pure a=0 b=$c0
output $out
",
            // Other slot (proof targets slot 1, access targets slot 0)
            "\
cap NONE
proof 1 rule=region_decl target=0 lo=16 hi=16 witness=i64:plain
proof 2 rule=region_decl target=1 lo=16 hi=16 witness=i64:plain
proof 3 rule=region_index_in_bounds target=1 lo=0 hi=16 witness=0
node $c0 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=0
node $out = RegionLoad i64x1 fg=0 pol=l1 proof=3 tok=pure a=0 b=$c0
output $out
",
            // bound_hi > min_len
            "\
cap NONE
proof 1 rule=region_decl target=0 lo=8 hi=16 witness=i64:plain
proof 2 rule=region_index_in_bounds target=0 lo=0 hi=16 witness=0
node $c0 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=0
node $out = RegionLoad i64x1 fg=0 pol=l1 proof=2 tok=pure a=0 b=$c0
output $out
",
            // bound_hi == 0
            "\
cap NONE
proof 1 rule=region_decl target=0 lo=8 hi=16 witness=i64:plain
proof 2 rule=region_index_in_bounds target=0 lo=0 hi=0 witness=0
node $c0 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=0
node $out = RegionLoad i64x1 fg=0 pol=l1 proof=2 tok=pure a=0 b=$c0
output $out
",
            // ConstI64 c == bound_hi (out of range)
            "\
cap NONE
proof 1 rule=region_decl target=0 lo=8 hi=16 witness=i64:plain
proof 2 rule=region_index_in_bounds target=0 lo=0 hi=8 witness=0
node $c8 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=8
node $out = RegionLoad i64x1 fg=0 pol=l1 proof=2 tok=pure a=0 b=$c8
output $out
",
            // ConstI64 c < 0
            "\
cap NONE
proof 1 rule=region_decl target=0 lo=8 hi=16 witness=i64:plain
proof 2 rule=region_index_in_bounds target=0 lo=0 hi=8 witness=0
node $cn = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=-1
node $out = RegionLoad i64x1 fg=0 pol=l1 proof=2 tok=pure a=0 b=$cn
output $out
",
            // BitAnd with mask m == bound_hi
            "\
cap NONE
proof 1 rule=region_decl target=0 lo=8 hi=16 witness=i64:plain
proof 2 rule=region_index_in_bounds target=0 lo=0 hi=8 witness=0
node $c8 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=8
node $s = LocalSet i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$c8
node $x = LocalGet i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $idx = BitAnd i64x1 fg=0 pol=l1 proof=0 tok=pure a=$x b=$c8
node $out = RegionLoad i64x1 fg=0 pol=l1 proof=2 tok=pure a=0 b=$idx
output $out
",
            // BitAnd with negative mask m = -1
            "\
cap NONE
proof 1 rule=region_decl target=0 lo=8 hi=16 witness=i64:plain
proof 2 rule=region_index_in_bounds target=0 lo=0 hi=8 witness=0
node $cm = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=-1
node $s = LocalSet i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$cm
node $x = LocalGet i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $idx = BitAnd i64x1 fg=0 pol=l1 proof=0 tok=pure a=$x b=$cm
node $out = RegionLoad i64x1 fg=0 pol=l1 proof=2 tok=pure a=0 b=$idx
output $out
",
            // Non-const / non-BitAnd index (LocalGet)
            "\
cap NONE
proof 1 rule=region_decl target=0 lo=8 hi=16 witness=i64:plain
proof 2 rule=region_index_in_bounds target=0 lo=0 hi=8 witness=0
node $c0 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=0
node $s = LocalSet i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$c0
node $x = LocalGet i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $out = RegionLoad i64x1 fg=0 pol=l1 proof=2 tok=pure a=0 b=$x
output $out
",
            // Chained BitAnd without a direct ConstI64 operand
            "\
cap NONE
proof 1 rule=region_decl target=0 lo=8 hi=16 witness=i64:plain
proof 2 rule=region_index_in_bounds target=0 lo=0 hi=8 witness=0
node $c7 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=7
node $s = LocalSet i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$c7
node $x = LocalGet i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $m1 = BitAnd i64x1 fg=0 pol=l1 proof=0 tok=pure a=$x b=$c7
node $m2 = BitAnd i64x1 fg=0 pol=l1 proof=0 tok=pure a=$m1 b=$x
node $out = RegionLoad i64x1 fg=0 pol=l1 proof=2 tok=pure a=0 b=$m2
output $out
",
            // RegionStore with invalid proof index out of table bounds
            "\
cap NONE
proof 1 rule=region_decl target=0 lo=8 hi=16 witness=i64:plain
node $c0 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=0
node $st = RegionStore i64x1 fg=0 pol=l1 proof=9 tok=pure a=0 b=$c0 c=$c0
output $c0
",
        ];
        for (i, src) in invalid_proof_cases.iter().enumerate() {
            let p = assemble_rul(src).map_err(|e| format!("invalid_proof[{i}]: {e:?}"))?;
            let err = verify_program(&p);
            assert!(
                matches!(
                    err,
                    Err(crate::verifier::VerifyDiagnostic {
                        kind: VerifyErrorKind::InvalidRefinementProof { .. },
                        ..
                    })
                ),
                "invalid_proof[{i}] expected InvalidRefinementProof, got {err:?}"
            );
        }

        Ok(())
    }
}
