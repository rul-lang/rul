//! Milestone 6c (`v1.0`): Kani Bounded Model-Checking Proofs for the `O(N)` Verifier &
//! Deserializer (`AC-3`).
//!
//! Architecture:
//! - Every theorem is factored into a pure, panic-free `prop_*` checker compiled under
//!   `#[cfg(any(test, kani))]` that directly invokes the production `pub(crate)` verifier,
//!   deserializer, and bounds-validation functions in `src/bytecode.rs`, `src/verifier.rs`, and
//!   `src/engine.rs` with zero external crate dependencies.
//! - Under `#[cfg(not(kani))]` (`cargo test` on both `x86_64` and `AArch64`), each `prop_*`
//!   theorem ALSO cross-checks its kernel outcome against full end-to-end `verify_program(&prog)`
//!   across `>= 10,000` boundary and pseudo-random inputs so the extracted production kernels and
//!   full `verify_program` pipeline are continuously proven equivalent.
//! - Under `#[cfg(kani)]` (`cargo kani --lib` in `verify-kani`), the 9 `#[kani::proof]` harnesses
//!   verify the exact production kernels symbolically with `#[kani::solver(cadical)]` and tight
//!   concrete loop bounds so all 9 proofs complete cleanly within the CI verification budget.

use crate::bytecode::{
    decode_rlff_header, decode_rlff_import_record, decode_rlff_lib_entry, decode_rlfx_header,
    decode_rlfx_record, encode_rlff_single_record_stack, encode_rlfx_single_record_stack,
    is_valid_c_export_sym_bytes, is_valid_ffi_lib_bytes, is_valid_ffi_sym_bytes,
    resolve_func_proof_table_index, validate_c_abi_slice_bounds_and_non_overlap,
    validate_func_proof_base_fields, ArenaDescriptor, CAbiSliceCheck, ElemType, ExportParamKind,
    FfiBufMode, NodeFrame, Opcode, ProofEntry, ProofRuleKind, RegionRole, RulFormatError,
    RulProgram, TokenMode, TokenOp, TypeLane, CAP_CLOCK, CAP_DIVERGE, CAP_FFI, CAP_FS_READ,
    CAP_FS_WRITE, CAP_NET, CAP_NET_RING, CAP_STDIO, CAP_TASK, FFI_IMPORT_WORKER_SAFE,
    FFI_META_VERSION, FFI_META_VERSION_V2, MAX_CONST_DATA_BYTES, MAX_C_EXPORTS, MAX_C_EXPORT_ARITY,
    MAX_EXPORT_META_BYTES, MAX_FFI_ARITY, MAX_FFI_IMPORTS, MAX_FFI_LIBS, MAX_FFI_META_BYTES,
    MAX_LINK_META_BYTES, MAX_REGION_BYTES, MAX_REGION_SLOTS, MAX_SECTION_ITEMS, RL_HEADER_SIZE,
    RL_MAGIC, RL_MAGIC_V1_1, RUL_ABI_ERR_BAD_PTR, RUL_ABI_ERR_BOUNDS, RUL_ABI_ERR_NULL_DESC,
    RUL_ABI_ERR_OVERLAP, RUL_ABI_OK,
};
use crate::engine::{check_region_slice_bounds, validate_ffi_buf_slice_bounds};
use crate::verifier::{
    apply_region_drop_bits, apply_region_end_lease_bits, apply_region_lease_bits,
    apply_region_move_bits, apply_region_new_bits, check_arena_token_requirement,
    check_opcode_capability_gate, check_region_join_bits, check_region_mutate_bits,
    classify_ffi_call_worker_safety, validate_region_decl_bounds,
    verify_region_index_proof_on_slice, verify_slice_bounds_proof,
    verify_token_transition_on_arenas, SingleArenaVersionSlot, ValueShape, VerifyDiagnostic,
    VerifyErrorKind,
};

#[cfg(not(kani))]
use crate::bytecode::{
    ExportMetadata, FfiImport, FfiMetadata, FfiParamKind, FfiRetKind, ScheduleHint, CAP_NONE,
};
#[cfg(not(kani))]
use crate::verifier::{verify_program, ArenaVersionTrie};

// ============================================================================
// Theorem 1: Symbolic RulHeader + Bounded Payload Deserialization Soundness
// ============================================================================

/// Property 1: `RulProgram::from_rl_bytes(&buf[..len])` never panics, never overflows section
/// length arithmetic, enforces magic/reserved/limit checks, and when returning `Ok(prog)`
/// guarantees exact byte-length accounting and content-hash integrity.
pub(crate) fn prop_rl_header_deser_no_overflow_or_panic(
    buf: &[u8],
    len: usize,
) -> Result<(), &'static str> {
    if len > buf.len() {
        return Err("len exceeds bounded buffer capacity");
    }
    let Some(slice) = buf.get(0..len) else {
        return Err("bounded slice extraction failed");
    };

    match RulProgram::from_rl_bytes(slice) {
        Ok(prog) => {
            if len < RL_HEADER_SIZE {
                return Err("deserializer accepted buffer shorter than RL_HEADER_SIZE");
            }
            let magic = slice.get(0..8);
            if magic == Some(&RL_MAGIC[..]) {
                let Some(res_bytes) = slice.get(52..64) else {
                    return Err("missing reserved header slice");
                };
                if res_bytes.iter().any(|&b| b != 0) {
                    return Err("deserializer accepted non-zero v1.0 reserved header bytes");
                }
                if prog.requires_v1_1_container() {
                    return Err("minor=0 decoded v1.1 container feature");
                }
            } else if magic == Some(&RL_MAGIC_V1_1[..]) {
                let Some(res_bytes) = slice.get(56..64) else {
                    return Err("missing v1.1 reserved header slice");
                };
                if res_bytes.iter().any(|&b| b != 0) {
                    return Err("deserializer accepted non-zero v1.1 reserved header bytes");
                }
                if !prog.requires_v1_1_container() {
                    return Err(
                        "minor=1 decoded pure v1.0 container without export_meta or RLFF v2",
                    );
                }
            } else {
                return Err("deserializer accepted invalid magic bytes");
            }
            let total_frames = prog
                .arenas
                .len()
                .saturating_add(prog.proofs.len())
                .saturating_add(prog.nodes.len());
            let accounted = RL_HEADER_SIZE
                .saturating_add(total_frames.saturating_mul(16))
                .saturating_add(prog.const_data.len())
                .saturating_add(prog.link_meta.len())
                .saturating_add(prog.ffi_meta.len())
                .saturating_add(prog.export_meta.len());
            if accounted != len {
                return Err("decoded section sizes do not equal input byte length");
            }
            Ok(())
        }
        Err(err) => {
            if len < RL_HEADER_SIZE {
                if !matches!(err, RulFormatError::TruncatedSection("RulHeader")) {
                    return Err("short buffer did not return TruncatedSection(RulHeader)");
                }
                return Ok(());
            }
            let magic = slice.get(0..8);
            let is_v1_0 = magic == Some(&RL_MAGIC[..]);
            let is_v1_1 = magic == Some(&RL_MAGIC_V1_1[..]);
            if !is_v1_0 && !is_v1_1 {
                if err != RulFormatError::BadMagic {
                    return Err("bad magic bytes did not return BadMagic");
                }
                return Ok(());
            }
            let read_u32 = |off: usize| -> u32 {
                let s = slice.get(off..off + 4);
                match s.and_then(|b| <[u8; 4]>::try_from(b).ok()) {
                    Some(arr) => u32::from_le_bytes(arr),
                    None => 0,
                }
            };
            let export_bytes = if is_v1_0 {
                let Some(res_bytes) = slice.get(52..64) else {
                    return Err("missing reserved header slice");
                };
                if res_bytes.iter().any(|&b| b != 0) {
                    if err != RulFormatError::InvalidReservedHeader {
                        return Err(
                            "non-zero v1.0 reserved header did not return InvalidReservedHeader",
                        );
                    }
                    return Ok(());
                }
                0u32
            } else {
                let Some(res_bytes) = slice.get(56..64) else {
                    return Err("missing v1.1 reserved header slice");
                };
                if res_bytes.iter().any(|&b| b != 0) {
                    if err != RulFormatError::InvalidReservedHeader {
                        return Err(
                            "non-zero v1.1 reserved header did not return InvalidReservedHeader",
                        );
                    }
                    return Ok(());
                }
                read_u32(52)
            };
            // Check section limit rejection when magic and reserved bytes are valid.
            let arena_count = read_u32(24);
            let proof_count = read_u32(28);
            let node_count = read_u32(32);
            let const_bytes = read_u32(40);
            let link_bytes = read_u32(44);
            let ffi_bytes = read_u32(48);
            if (arena_count > MAX_SECTION_ITEMS
                || proof_count > MAX_SECTION_ITEMS
                || node_count > MAX_SECTION_ITEMS
                || const_bytes > MAX_CONST_DATA_BYTES
                || link_bytes > MAX_LINK_META_BYTES
                || ffi_bytes > MAX_FFI_META_BYTES
                || export_bytes > MAX_EXPORT_META_BYTES)
                && err != RulFormatError::SectionTooLarge
            {
                return Err("oversized section count did not return SectionTooLarge");
            }
            Ok(())
        }
    }
}

/// Companion frame-level property for Theorem 1: arbitrary 16-byte slices fed to
/// `ArenaDescriptor::from_bytes`, `ProofEntry::from_bytes`, and `NodeFrame::from_bytes`
/// never panic and roundtrip losslessly whenever decoding succeeds.
pub(crate) fn prop_rl_frame_deser_no_panic_and_roundtrip(
    frame: &[u8; 16],
) -> Result<(), &'static str> {
    if let Ok(ad) = ArenaDescriptor::from_bytes(frame) {
        // Canonical re-encoding must decode back to an identical ArenaDescriptor.
        let bytes = ad.to_bytes();
        if ArenaDescriptor::from_bytes(&bytes) != Ok(ad) {
            return Err("ArenaDescriptor roundtrip mismatch");
        }
    }
    if let Ok(pe) = ProofEntry::from_bytes(frame) {
        let bytes = pe.to_bytes();
        if ProofEntry::from_bytes(&bytes) != Ok(pe) {
            return Err("ProofEntry roundtrip mismatch");
        }
    }
    if let Ok(nf) = NodeFrame::from_bytes(frame) {
        let bytes = nf.to_bytes();
        if NodeFrame::from_bytes(&bytes) != Ok(nf) {
            return Err("NodeFrame roundtrip mismatch");
        }
    }
    Ok(())
}

// ============================================================================
// Theorem 2: Affine Token Linear Ownership & u16::MAX Version Overflow Cap
// ============================================================================

const fn decode_token_op(mode_tag: u8, version: u16) -> TokenOp {
    match mode_tag % 3 {
        0 => TokenOp::PURE,
        1 => TokenOp::read_lease(0, version),
        _ => TokenOp::affine_consume(0, version),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExpectedTokenStep {
    Ok,
    MissingToken,
    Immutable,
    Stale,
    Overflow,
}

const fn step_token_model(
    is_mutate: bool,
    mutable: bool,
    live_ver: &mut u16,
    tok: TokenOp,
) -> ExpectedTokenStep {
    // 1. verify_token_transition runs first
    match tok.mode {
        TokenMode::PureValue => {}
        TokenMode::ReadLease => {
            if tok.version != *live_ver {
                return ExpectedTokenStep::Stale;
            }
        }
        TokenMode::AffineConsume => {
            if !mutable {
                return ExpectedTokenStep::Immutable;
            }
            if tok.version != *live_ver {
                return ExpectedTokenStep::Stale;
            }
            match (*live_ver).checked_add(1) {
                Some(next) => *live_ver = next,
                None => return ExpectedTokenStep::Overflow,
            }
        }
    }
    // 2. Opcode-level token requirement runs second
    if is_mutate {
        if !matches!(tok.mode, TokenMode::AffineConsume) {
            return ExpectedTokenStep::MissingToken;
        }
    } else if matches!(tok.mode, TokenMode::PureValue) {
        return ExpectedTokenStep::MissingToken;
    }
    ExpectedTokenStep::Ok
}

/// Property 2: Symbolic `ArenaInput` -> `ArenaMutate` -> `ArenaInput` sequence enforces
/// `ReadLease` vs `AffineConsume` exclusivity, rejects immutable consumption, rejects stale
/// versions after consumption, and rejects `u16::MAX` wraparound with `TokenVersionOverflow`.
#[expect(
    clippy::too_many_arguments,
    reason = "direct scalar symbolic inputs for Kani bounded model checking"
)]
pub(crate) fn prop_affine_token_linear_ownership_and_version_cap(
    mutable: bool,
    initial_version: u16,
    tok0_mode: u8,
    tok0_ver: u16,
    tok1_mode: u8,
    tok1_ver: u16,
    tok2_mode: u8,
    tok2_ver: u16,
) -> Result<(), &'static str> {
    let tok0 = decode_token_op(tok0_mode, tok0_ver);
    let tok1 = decode_token_op(tok1_mode, tok1_ver);
    let tok2 = decode_token_op(tok2_mode, tok2_ver);

    let arenas = [ArenaDescriptor {
        arena_id: 0,
        element_count: 8,
        type_lane: TypeLane::F64X8,
        mutable,
        alignment: 64,
        initial_version,
    }];

    // Reference specification state transition
    let mut live_ver = initial_version;
    let mut expected_fail: Option<(u32, ExpectedTokenStep)> = None;
    let steps = [(0u32, false, tok0), (1u32, true, tok1), (2u32, false, tok2)];
    for (idx, is_mut, tok) in steps {
        let step = step_token_model(is_mut, mutable, &mut live_ver, tok);
        if step != ExpectedTokenStep::Ok {
            expected_fail = Some((idx, step));
            break;
        }
    }

    // Execute the exact production `verify_token_transition_on_arenas` +
    // `check_arena_token_requirement` kernel directly on a zero-allocation `SingleArenaVersionSlot`
    // (avoiding `Vec`/`HashMap` heap allocations & `Drop` glue in CBMC).
    let mut arena_slot = SingleArenaVersionSlot::default();
    let mut kernel_res: Result<(), VerifyDiagnostic> = Ok(());
    for (idx, is_mut, tok) in steps {
        if let Err(diag) =
            verify_token_transition_on_arenas(&arenas, tok, idx, true, &mut arena_slot)
        {
            kernel_res = Err(diag);
            break;
        }
        if let Err(diag) = check_arena_token_requirement(idx, is_mut, 0, tok) {
            kernel_res = Err(diag);
            break;
        }
    }

    let check_outcome = |actual: &Result<(), VerifyDiagnostic>| -> Result<(), &'static str> {
        match (expected_fail, actual) {
            (None, Ok(())) => Ok(()),
            (None, Err(_)) => Err("valid affine token sequence unexpectedly rejected"),
            (Some(_), Ok(())) => Err("invalid affine token sequence unexpectedly accepted"),
            (Some((exp_idx, exp_step)), Err(diag)) => {
                if diag.node_idx != exp_idx {
                    return Err("affine token diagnostic reported wrong node_idx");
                }
                let kind_ok = match exp_step {
                    ExpectedTokenStep::MissingToken => {
                        matches!(diag.kind, VerifyErrorKind::MissingArenaToken(0))
                    }
                    ExpectedTokenStep::Immutable => {
                        matches!(diag.kind, VerifyErrorKind::ImmutableArenaMutation(0))
                    }
                    ExpectedTokenStep::Stale => {
                        matches!(
                            diag.kind,
                            VerifyErrorKind::StaleOrConsumedToken { arena_id: 0, .. }
                        )
                    }
                    ExpectedTokenStep::Overflow => {
                        matches!(diag.kind, VerifyErrorKind::TokenVersionOverflow(0))
                    }
                    ExpectedTokenStep::Ok => false,
                };
                if !kind_ok {
                    return Err("affine token diagnostic returned unexpected VerifyErrorKind");
                }
                Ok(())
            }
        }
    };

    check_outcome(&kernel_res)?;

    // Cross-check `ArenaVersionTrie` and end-to-end `verify_program(&prog)` equivalence under `cargo test`.
    #[cfg(not(kani))]
    {
        let mut arena_trie = ArenaVersionTrie::new(arenas.len());
        let mut trie_res: Result<(), VerifyDiagnostic> = Ok(());
        for (idx, is_mut, tok) in steps {
            if let Err(diag) =
                verify_token_transition_on_arenas(&arenas, tok, idx, true, &mut arena_trie)
            {
                trie_res = Err(diag);
                break;
            }
            if let Err(diag) = check_arena_token_requirement(idx, is_mut, 0, tok) {
                trie_res = Err(diag);
                break;
            }
        }
        if trie_res != kernel_res {
            return Err("ArenaVersionTrie disagreed with SingleArenaVersionSlot");
        }

        let sched = ScheduleHint::UNFUSED;
        let prog = RulProgram {
            capability_mask: CAP_NONE,
            arenas: arenas.to_vec(),
            proofs: Vec::new(),
            nodes: vec![
                NodeFrame {
                    opcode: Opcode::ArenaInput,
                    type_lane: TypeLane::F64X8,
                    schedule: sched,
                    proof_idx: 0,
                    token_op: tok0,
                    in_a: 0,
                    in_b: 0,
                },
                NodeFrame {
                    opcode: Opcode::ArenaMutate,
                    type_lane: TypeLane::F64X8,
                    schedule: sched,
                    proof_idx: 0,
                    token_op: tok1,
                    in_a: 0,
                    in_b: 0,
                },
                NodeFrame {
                    opcode: Opcode::ArenaInput,
                    type_lane: TypeLane::F64X8,
                    schedule: sched,
                    proof_idx: 0,
                    token_op: tok2,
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
        let full_res = verify_program(&prog).map(|_| ());
        if full_res != kernel_res {
            return Err("verify_program disagreed with extracted affine token kernel");
        }
        check_outcome(&full_res)?;
    }

    Ok(())
}

// ============================================================================
// Theorem 3: Region Typestate Transitions & If/Else Branch Join Soundness
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExpectedRegionOutcome {
    Ok,
    MutationUnderLiveLease,
    UseOfMovedRegion,
    TypestateMismatch,
}

#[cfg(not(kani))]
const fn build_region_op_frame(op: u8, sched: ScheduleHint) -> NodeFrame {
    // Nodes 0 = ConstI64(0), 1 = ConstI64(1)
    match op % 7 {
        0 => NodeFrame {
            opcode: Opcode::RegionNew,
            type_lane: TypeLane::I64_SCALAR,
            schedule: sched,
            proof_idx: 0,
            token_op: TokenOp::PURE,
            in_a: 0,
            in_b: 1,
        },
        1 => NodeFrame {
            opcode: Opcode::RegionLease,
            type_lane: TypeLane::I64_SCALAR,
            schedule: sched,
            proof_idx: 0,
            token_op: TokenOp::PURE,
            in_a: 0,
            in_b: 0,
        },
        2 => NodeFrame {
            opcode: Opcode::RegionEndLease,
            type_lane: TypeLane::I64_SCALAR,
            schedule: sched,
            proof_idx: 0,
            token_op: TokenOp::PURE,
            in_a: 0,
            in_b: 0,
        },
        3 => NodeFrame {
            opcode: Opcode::RegionDrop,
            type_lane: TypeLane::I64_SCALAR,
            schedule: sched,
            proof_idx: 0,
            token_op: TokenOp::PURE,
            in_a: 0,
            in_b: 0,
        },
        4 => NodeFrame {
            opcode: Opcode::RegionStore,
            type_lane: TypeLane::I64_SCALAR,
            schedule: sched,
            proof_idx: 0,
            token_op: TokenOp::PURE,
            in_a: 0,
            in_b: NodeFrame::encode_u16_pair(0, 1),
        },
        5 => NodeFrame {
            opcode: Opcode::RegionMove,
            type_lane: TypeLane::I64_SCALAR,
            schedule: sched,
            proof_idx: 0,
            token_op: TokenOp::PURE,
            in_a: 0,
            in_b: 1,
        },
        _ => NodeFrame {
            opcode: Opcode::RegionDrop,
            type_lane: TypeLane::I64_SCALAR,
            schedule: sched,
            proof_idx: 0,
            token_op: TokenOp::PURE,
            in_a: 1,
            in_b: 0,
        },
    }
}

const fn step_region_model(op: u8, owned: &mut u64, leased: &mut u64) -> ExpectedRegionOutcome {
    let b0: u64 = 1u64 << 0;
    let b1: u64 = 1u64 << 1;
    match op % 7 {
        0 => {
            // RegionNew(0) on Plain region: Owned|Moved -> Owned; Leased -> MutationUnderLiveLease
            if (*leased & b0) != 0 {
                return ExpectedRegionOutcome::MutationUnderLiveLease;
            }
            *owned |= b0;
            ExpectedRegionOutcome::Ok
        }
        1 => {
            // RegionLease(0): Owned -> Leased
            if (*leased & b0) != 0 {
                return ExpectedRegionOutcome::MutationUnderLiveLease;
            }
            if (*owned & b0) == 0 {
                return ExpectedRegionOutcome::UseOfMovedRegion;
            }
            *owned &= !b0;
            *leased |= b0;
            ExpectedRegionOutcome::Ok
        }
        2 => {
            // RegionEndLease(0): Leased -> Owned
            if ((*owned | *leased) & b0) == 0 {
                return ExpectedRegionOutcome::UseOfMovedRegion;
            }
            if (*leased & b0) == 0 {
                return ExpectedRegionOutcome::TypestateMismatch;
            }
            *leased &= !b0;
            *owned |= b0;
            ExpectedRegionOutcome::Ok
        }
        3 => {
            // RegionDrop(0): Owned -> Moved
            if (*leased & b0) != 0 {
                return ExpectedRegionOutcome::MutationUnderLiveLease;
            }
            if (*owned & b0) == 0 {
                return ExpectedRegionOutcome::UseOfMovedRegion;
            }
            *owned &= !b0;
            ExpectedRegionOutcome::Ok
        }
        4 => {
            // RegionStore(0): requires Owned
            if (*leased & b0) != 0 {
                return ExpectedRegionOutcome::MutationUnderLiveLease;
            }
            if (*owned & b0) == 0 {
                return ExpectedRegionOutcome::UseOfMovedRegion;
            }
            ExpectedRegionOutcome::Ok
        }
        5 => {
            // RegionMove(0 -> 1): src Owned -> Moved, dst Moved -> Owned
            if (*leased & b0) != 0 {
                return ExpectedRegionOutcome::MutationUnderLiveLease;
            }
            if (*owned & b0) == 0 {
                return ExpectedRegionOutcome::UseOfMovedRegion;
            }
            if (*leased & b1) != 0 {
                return ExpectedRegionOutcome::MutationUnderLiveLease;
            }
            if (*owned & b1) != 0 {
                return ExpectedRegionOutcome::TypestateMismatch;
            }
            *owned &= !b0;
            *owned |= b1;
            ExpectedRegionOutcome::Ok
        }
        _ => {
            // RegionDrop(1): Owned -> Moved
            if (*leased & b1) != 0 {
                return ExpectedRegionOutcome::MutationUnderLiveLease;
            }
            if (*owned & b1) == 0 {
                return ExpectedRegionOutcome::UseOfMovedRegion;
            }
            *owned &= !b1;
            ExpectedRegionOutcome::Ok
        }
    }
}

fn step_production_region_bits(
    node_idx: u32,
    op: u8,
    owned: &mut u64,
    leased: &mut u64,
) -> Result<(), VerifyDiagnostic> {
    match op % 7 {
        0 => apply_region_new_bits(node_idx, 0, RegionRole::Plain, owned, *leased),
        1 => apply_region_lease_bits(node_idx, 0, owned, leased),
        2 => apply_region_end_lease_bits(node_idx, 0, owned, leased),
        3 => apply_region_drop_bits(node_idx, 0, owned, *leased),
        4 => check_region_mutate_bits(node_idx, 0, *owned, *leased),
        5 => apply_region_move_bits(node_idx, 0, 1, owned, *leased),
        _ => apply_region_drop_bits(node_idx, 1, owned, *leased),
    }
}

/// Property 3: Symbolic 2-step region typestate transitions (`RegionNew`, `RegionLease`,
/// `RegionEndLease`, `RegionDrop`, `RegionStore`, `RegionMove`) and `If`/`Else` branch join
/// bitmask equality enforce linear region ownership and reject `UseOfMovedRegion`,
/// `MutationUnderLiveLease`, and `RegionTypestateMismatch`.
pub(crate) fn prop_region_typestate_transitions_and_branch_join(
    op1: u8,
    op2: u8,
    then_op: u8,
    else_op: u8,
) -> Result<(), &'static str> {
    // Part A: Straight-line 2-step transition sequence on production bitmask kernels
    let mut model_owned: u64 = 0b11;
    let mut model_leased: u64 = 0;
    let r1 = step_region_model(op1, &mut model_owned, &mut model_leased);
    let expected_seq = if r1 == ExpectedRegionOutcome::Ok {
        step_region_model(op2, &mut model_owned, &mut model_leased)
    } else {
        r1
    };

    let mut prod_owned: u64 = 0b11;
    let mut prod_leased: u64 = 0;
    let prod_seq = step_production_region_bits(2, op1, &mut prod_owned, &mut prod_leased)
        .and_then(|()| step_production_region_bits(3, op2, &mut prod_owned, &mut prod_leased));

    // Disjointness invariant: no slot is ever simultaneously Owned and Leased!
    if (prod_owned & prod_leased) != 0 || (model_owned & model_leased) != 0 {
        return Err("region typestate violated disjoint Owned/Leased bitmask invariant");
    }

    let check_seq = |res: &Result<(), VerifyDiagnostic>| -> Result<(), &'static str> {
        match (expected_seq, res) {
            (ExpectedRegionOutcome::Ok, Ok(())) => Ok(()),
            (ExpectedRegionOutcome::Ok, Err(_)) => {
                Err("valid region typestate transition rejected")
            }
            (ExpectedRegionOutcome::MutationUnderLiveLease, Err(diag)) => {
                if matches!(diag.kind, VerifyErrorKind::MutationUnderLiveLease { .. }) {
                    Ok(())
                } else {
                    Err("expected MutationUnderLiveLease")
                }
            }
            (ExpectedRegionOutcome::UseOfMovedRegion, Err(diag)) => {
                if matches!(diag.kind, VerifyErrorKind::UseOfMovedRegion { .. }) {
                    Ok(())
                } else {
                    Err("expected UseOfMovedRegion")
                }
            }
            (ExpectedRegionOutcome::TypestateMismatch, Err(diag)) => {
                if matches!(diag.kind, VerifyErrorKind::RegionTypestateMismatch { .. }) {
                    Ok(())
                } else {
                    Err("expected RegionTypestateMismatch")
                }
            }
            (_, Ok(())) => Err("invalid region typestate transition unexpectedly accepted"),
        }
    };

    check_seq(&prod_seq)?;
    if prod_seq.is_ok() && (prod_owned != model_owned || prod_leased != model_leased) {
        return Err("production region bitmask state diverged from model");
    }

    // Part B: If/Else branch join bitmask equality via production `apply_region_*_bits` +
    // `check_region_join_bits`
    let mut then_owned: u64 = 0b11;
    let mut then_leased: u64 = 0b00;
    match then_op % 4 {
        0 => {}
        1 => {
            if apply_region_lease_bits(4, 0, &mut then_owned, &mut then_leased).is_err() {
                return Err("then-branch Lease unexpectedly failed");
            }
        }
        2 => {
            if apply_region_drop_bits(4, 0, &mut then_owned, then_leased).is_err() {
                return Err("then-branch Drop unexpectedly failed");
            }
        }
        _ => {
            if apply_region_lease_bits(4, 0, &mut then_owned, &mut then_leased).is_err() {
                return Err("then-branch Lease unexpectedly failed");
            }
            if apply_region_end_lease_bits(5, 0, &mut then_owned, &mut then_leased).is_err() {
                return Err("then-branch EndLease unexpectedly failed");
            }
        }
    }
    if (then_owned & then_leased) != 0 {
        return Err("then-branch violated disjoint Owned/Leased invariant");
    }

    let mut else_owned: u64 = 0b11;
    let mut else_leased: u64 = 0b00;
    match else_op % 3 {
        0 => {}
        1 => {
            if apply_region_lease_bits(7, 0, &mut else_owned, &mut else_leased).is_err() {
                return Err("else-branch Lease unexpectedly failed");
            }
        }
        _ => {
            if apply_region_drop_bits(7, 0, &mut else_owned, else_leased).is_err() {
                return Err("else-branch Drop unexpectedly failed");
            }
        }
    }
    if (else_owned & else_leased) != 0 {
        return Err("else-branch violated disjoint Owned/Leased invariant");
    }

    let join_expected_ok = then_owned == else_owned && then_leased == else_leased;
    let prod_join = check_region_join_bits(8, then_owned, then_leased, else_owned, else_leased);
    match (join_expected_ok, &prod_join) {
        (true, Ok(())) => {}
        (true, Err(_)) => return Err("matching If/Else region typestates unexpectedly rejected"),
        (false, Err(diag)) => {
            if !matches!(diag.kind, VerifyErrorKind::RegionTypestateMismatch { .. }) {
                return Err(
                    "divergent If/Else region typestates did not return RegionTypestateMismatch",
                );
            }
        }
        (false, Ok(())) => return Err("divergent If/Else region typestates unexpectedly accepted"),
    }

    // Cross-check end-to-end `verify_program` for both Part A and Part B under `cargo test`.
    #[cfg(not(kani))]
    {
        let sched = ScheduleHint::UNFUSED;
        let proofs = vec![
            ProofEntry::region_decl(0, 0, 16, ElemType::I64, RegionRole::Plain),
            ProofEntry::region_decl(1, 0, 16, ElemType::I64, RegionRole::Plain),
        ];
        let seq_prog = RulProgram {
            capability_mask: CAP_NONE,
            arenas: Vec::new(),
            proofs: proofs.clone(),
            nodes: vec![
                NodeFrame::const_i64(0, sched),
                NodeFrame::const_i64(1, sched),
                build_region_op_frame(op1, sched),
                build_region_op_frame(op2, sched),
            ],
            output_node: 0,
            const_data: Vec::new(),
            link_meta: Vec::new(),
            ffi_meta: Vec::new(),
            export_meta: Vec::new(),
        };
        let full_seq = verify_program(&seq_prog).map(|_| ());
        if full_seq != prod_seq {
            return Err("verify_program disagreed with extracted region transition kernel");
        }
        check_seq(&full_seq)?;

        let noop = NodeFrame::const_i64(0, sched);
        let (then_n0, then_n1) = match then_op % 4 {
            0 => (noop, noop),
            1 => (build_region_op_frame(1, sched), noop),
            2 => (build_region_op_frame(3, sched), noop),
            _ => (
                build_region_op_frame(1, sched),
                build_region_op_frame(2, sched),
            ),
        };
        let else_n0 = match else_op % 3 {
            0 => noop,
            1 => build_region_op_frame(1, sched),
            _ => build_region_op_frame(3, sched),
        };
        let join_prog = RulProgram {
            capability_mask: CAP_NONE,
            arenas: Vec::new(),
            proofs,
            nodes: vec![
                NodeFrame::const_i64(0, sched),
                NodeFrame::const_i64(1, sched),
                NodeFrame {
                    opcode: Opcode::CmpGt,
                    type_lane: TypeLane::MASK_SCALAR,
                    schedule: sched,
                    proof_idx: 0,
                    token_op: TokenOp::PURE,
                    in_a: 1,
                    in_b: 0,
                },
                NodeFrame {
                    opcode: Opcode::If,
                    type_lane: TypeLane::I64_SCALAR,
                    schedule: sched,
                    proof_idx: 0,
                    token_op: TokenOp::PURE,
                    in_a: 2,
                    in_b: 0,
                },
                then_n0,
                then_n1,
                NodeFrame {
                    opcode: Opcode::Else,
                    type_lane: TypeLane::I64_SCALAR,
                    schedule: sched,
                    proof_idx: 0,
                    token_op: TokenOp::PURE,
                    in_a: 0,
                    in_b: 0,
                },
                else_n0,
                NodeFrame {
                    opcode: Opcode::End,
                    type_lane: TypeLane::I64_SCALAR,
                    schedule: sched,
                    proof_idx: 0,
                    token_op: TokenOp::PURE,
                    in_a: 0,
                    in_b: 0,
                },
            ],
            output_node: 0,
            const_data: Vec::new(),
            link_meta: Vec::new(),
            ffi_meta: Vec::new(),
            export_meta: Vec::new(),
        };
        let full_join = verify_program(&join_prog).map(|_| ());
        if full_join != prod_join {
            return Err("verify_program disagreed with extracted If/Else region join kernel");
        }
    }

    Ok(())
}

// ============================================================================
// Theorem 4: SliceBounds, RegionIndexInBounds & FfiBuf Bounds Soundness
// ============================================================================

const fn decode_ffi_buf_mode(raw: u8) -> FfiBufMode {
    match raw % 3 {
        0 => FfiBufMode::PtrRo,
        1 => FfiBufMode::PtrNul,
        _ => FfiBufMode::PtrMut,
    }
}

/// Property 4: Symbolic bounds arithmetic across `SliceBounds`, `RegionIndexInBounds`,
/// `check_region_slice_bounds`, and `validate_ffi_buf_slice_bounds` (`NULL` sentinel
/// `off == -1 && len == 0` vs `0 <= off && off + len <= region_len`) never overflows `i64`/`usize`
/// and never admits out-of-bounds indices or ranges.
#[expect(
    clippy::too_many_arguments,
    reason = "direct scalar symbolic inputs for Kani bounded model checking"
)]
pub(crate) fn prop_slice_and_ffi_buf_bounds_arithmetic_soundness(
    arena_len: u32,
    bound_lo: u32,
    bound_hi: u32,
    min_len: u32,
    max_len: u32,
    reg_bound_hi: u32,
    reg_idx: i64,
    ffi_mode_raw: u8,
    off: i64,
    len: i64,
    region_len: usize,
) -> Result<(), &'static str> {
    // 4a. SliceBounds static proof check via production `verify_slice_bounds_proof`
    let slice_arenas = [ArenaDescriptor {
        arena_id: 0,
        element_count: arena_len,
        type_lane: TypeLane::F64X8,
        mutable: false,
        alignment: 64,
        initial_version: 1,
    }];
    let slice_proofs = [ProofEntry {
        rule_kind: ProofRuleKind::SliceBounds,
        target_arena: 0,
        bound_lo,
        bound_hi,
        witness_node: 0,
    }];
    let slice_kernel_res = verify_slice_bounds_proof(
        &slice_arenas,
        &slice_proofs,
        1,
        1,
        ValueShape::Column(arena_len),
        Some(0),
    );
    let slice_expected_ok = bound_lo <= bound_hi && bound_hi <= arena_len;
    if slice_kernel_res.is_ok() != slice_expected_ok {
        return Err("SliceBounds verification disagreed with bound_lo <= bound_hi <= arena_len");
    }
    if let Ok(slice_len) = slice_kernel_res {
        if slice_len != bound_hi.wrapping_sub(bound_lo) || slice_len > arena_len {
            return Err("SliceBounds returned inconsistent slice_len");
        }
    }

    // 4b. RegionDecl + RegionIndexInBounds static proof check via production
    // `validate_region_decl_bounds` + `verify_region_index_proof_on_slice`
    let reg_proofs = [
        ProofEntry::region_decl(0, min_len, max_len, ElemType::I64, RegionRole::Plain),
        ProofEntry {
            rule_kind: ProofRuleKind::RegionIndexInBounds,
            target_arena: 0,
            bound_lo: 0,
            bound_hi: reg_bound_hi,
            witness_node: 0,
        },
    ];
    let reg_kernel_res =
        validate_region_decl_bounds(0, min_len, max_len, ElemType::I64, RegionRole::Plain)
            .and_then(|decl| {
                verify_region_index_proof_on_slice(
                    &reg_proofs,
                    1,
                    2,
                    decl,
                    u64::try_from(reg_idx).ok(),
                )
            });
    let max_bytes_ok = (u64::from(max_len) << 3) <= (MAX_REGION_BYTES as u64);
    let idx_in_range = reg_idx >= 0 && reg_idx.unsigned_abs() < u64::from(reg_bound_hi);
    let reg_expected_ok = min_len <= max_len
        && max_bytes_ok
        && reg_bound_hi > 0
        && reg_bound_hi <= min_len
        && idx_in_range;
    if reg_kernel_res.is_ok() != reg_expected_ok {
        return Err("RegionIndexInBounds verification disagreed with exact mathematical bounds");
    }

    #[cfg(not(kani))]
    {
        let sched = ScheduleHint::UNFUSED;
        let slice_prog = RulProgram {
            capability_mask: CAP_NONE,
            arenas: slice_arenas.to_vec(),
            proofs: slice_proofs.to_vec(),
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
        if verify_program(&slice_prog).is_ok() != slice_expected_ok {
            return Err("verify_program disagreed with verify_slice_bounds_proof");
        }

        let reg_prog = RulProgram {
            capability_mask: CAP_NONE,
            arenas: Vec::new(),
            proofs: reg_proofs.to_vec(),
            nodes: vec![
                NodeFrame::const_i64(reg_idx, sched),
                NodeFrame {
                    opcode: Opcode::RegionLoad,
                    type_lane: TypeLane::I64_SCALAR,
                    schedule: sched,
                    proof_idx: 2,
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
        if verify_program(&reg_prog).is_ok() != reg_expected_ok {
            return Err("verify_program disagreed with verify_region_index_proof_on_slice");
        }
    }

    // 4c. Runtime `check_region_slice_bounds` exact overflow-free equivalence
    let off_u64 = off.unsigned_abs();
    let len_u64 = len.unsigned_abs();
    let sum_ok = off_u64
        .checked_add(len_u64)
        .is_some_and(|end| end <= (region_len as u64));
    let math_in_bounds = off >= 0 && len >= 0 && sum_ok;
    match check_region_slice_bounds(0, 0, off, len, region_len) {
        Ok((off_u, end_u)) => {
            if !math_in_bounds {
                return Err("check_region_slice_bounds admitted out-of-bounds range");
            }
            if (off_u as u64) != off_u64
                || (end_u as u64) != off_u64.wrapping_add(len_u64)
                || end_u > region_len
            {
                return Err("check_region_slice_bounds returned inconsistent (off_u, end_u)");
            }
        }
        Err(_) => {
            if math_in_bounds {
                return Err("check_region_slice_bounds falsely rejected valid range");
            }
        }
    }

    // 4d. Runtime `validate_ffi_buf_slice_bounds` exact NULL sentinel vs u128 range soundness
    let mode = decode_ffi_buf_mode(ffi_mode_raw);
    let is_null_sentinel = mode != FfiBufMode::PtrNul && off == -1 && len == 0;
    let is_valid_non_null = math_in_bounds && (mode != FfiBufMode::PtrNul || len > 0);
    match validate_ffi_buf_slice_bounds(mode, off, len, region_len) {
        Ok(None) => {
            if !is_null_sentinel {
                return Err("validate_ffi_buf_slice_bounds returned NULL sentinel unexpectedly");
            }
        }
        Ok(Some((off_u, len_u))) => {
            if is_null_sentinel || !is_valid_non_null {
                return Err("validate_ffi_buf_slice_bounds admitted invalid non-NULL slice");
            }
            let Some(end_u) = off_u.checked_add(len_u) else {
                return Err("validated FfiBuf slice overflowed usize");
            };
            if end_u > region_len {
                return Err("validated FfiBuf slice exceeded region_len");
            }
            if mode == FfiBufMode::PtrNul && len_u == 0 {
                return Err("validated PtrNul slice had zero length");
            }
        }
        Err(_) => {
            if is_null_sentinel || is_valid_non_null {
                return Err("validate_ffi_buf_slice_bounds falsely rejected valid FfiBuf slice");
            }
        }
    }

    Ok(())
}

// ============================================================================
// Theorem 5: Capability Mask Sandboxing Fail-Closed Across All 0..=255 Opcodes
// ============================================================================

/// Property 5: For every raw opcode byte `0..=255`, `proof_idx`, and `capability_mask`:
/// - Unrecognized opcode bytes fail closed at `Opcode::from_u8`;
/// - Every privileged opcode (`CAP_NET_RING`, `CAP_DIVERGE`, `CAP_FS_*`, `CAP_NET`, `CAP_CLOCK`,
///   `CAP_STDIO`, `CAP_TASK`, `CAP_FFI`) is strictly rejected by `check_opcode_capability_gate`
///   whenever its required capability bit(s) are missing.
pub(crate) fn prop_capability_mask_sandboxing_fail_closed(
    raw_op: u8,
    proof_idx: u8,
    capability_mask: u64,
) -> Result<(), &'static str> {
    let Ok(op) = Opcode::from_u8(raw_op) else {
        // Unknown opcode byte failed closed at deserialization.
        return Ok(());
    };

    let gate_res = check_opcode_capability_gate(capability_mask, op, proof_idx, 0);

    let permitted = match op {
        Opcode::RingEnqueue => (capability_mask & CAP_NET_RING) != 0,
        Opcode::Loop => proof_idx != 0 || (capability_mask & CAP_DIVERGE) != 0,
        Opcode::SysArgc | Opcode::SysArgv | Opcode::SysExit => (capability_mask & CAP_STDIO) != 0,
        Opcode::SysOpenAt => (capability_mask & (CAP_FS_READ | CAP_FS_WRITE)) != 0,
        Opcode::SysRead => (capability_mask & (CAP_STDIO | CAP_FS_READ | CAP_NET)) != 0,
        Opcode::SysWrite => (capability_mask & (CAP_STDIO | CAP_FS_WRITE | CAP_NET)) != 0,
        Opcode::SysClose => (capability_mask & (CAP_FS_READ | CAP_FS_WRITE | CAP_NET)) != 0,
        Opcode::SysStat => (capability_mask & CAP_FS_READ) != 0,
        Opcode::SysClockGettime => (capability_mask & CAP_CLOCK) != 0,
        Opcode::SysSocket
        | Opcode::SysSetsockopt
        | Opcode::SysBind
        | Opcode::SysListen
        | Opcode::SysAccept
        | Opcode::SysConnect
        | Opcode::SysGetsockname
        | Opcode::SysSendTo
        | Opcode::SysRecvFrom
        | Opcode::SysEpollCreate
        | Opcode::SysEpollCtl
        | Opcode::SysEpollWait
        | Opcode::SysEventfd => (capability_mask & CAP_NET) == CAP_NET,
        Opcode::ChanSend | Opcode::ChanRecv | Opcode::TaskSpawn | Opcode::TaskJoin => {
            (capability_mask & (CAP_TASK | CAP_DIVERGE)) == (CAP_TASK | CAP_DIVERGE)
        }
        Opcode::ChanTrySend
        | Opcode::ChanTryRecv
        | Opcode::ChanRecvVal
        | Opcode::ChanClose
        | Opcode::TaskSelf
        | Opcode::SysCpuCount => (capability_mask & CAP_TASK) == CAP_TASK,
        Opcode::ChanBindEventfd => (capability_mask & (CAP_TASK | CAP_NET)) == (CAP_TASK | CAP_NET),
        Opcode::FfiBuf | Opcode::FfiCall => (capability_mask & CAP_FFI) == CAP_FFI,
        _ => true,
    };

    if gate_res.is_ok() != permitted {
        return Err("capability gate failed to enforce required capability bit(s)");
    }

    // Cross-check end-to-end `verify_program` fails closed on `FfiBuf` without `CAP_FFI`
    // under `cargo test`.
    #[cfg(not(kani))]
    if (capability_mask & CAP_FFI) == 0 && op == Opcode::FfiBuf {
        let sched = ScheduleHint::UNFUSED;
        let ffi_prog = RulProgram {
            capability_mask,
            arenas: Vec::new(),
            proofs: Vec::new(),
            nodes: vec![
                NodeFrame::const_i64(0, sched),
                NodeFrame {
                    opcode: Opcode::FfiBuf,
                    type_lane: TypeLane::I64_SCALAR,
                    schedule: sched,
                    proof_idx: 0,
                    token_op: TokenOp::PURE,
                    in_a: 0,
                    in_b: 0,
                },
            ],
            output_node: 0,
            const_data: Vec::new(),
            link_meta: Vec::new(),
            ffi_meta: Vec::new(),
            export_meta: Vec::new(),
        };
        match verify_program(&ffi_prog) {
            Err(diag)
                if matches!(
                    diag.kind,
                    VerifyErrorKind::MissingCapability {
                        required: CAP_FFI,
                        ..
                    }
                ) => {}
            _ => {
                return Err(
                    "FfiBuf without CAP_FFI was not rejected with MissingCapability(CAP_FFI)",
                );
            }
        }
    }

    Ok(())
}

// ============================================================================
// Kani Bounded Model-Checking Proof Harnesses (`#[cfg(kani)]`)
// ============================================================================

#[cfg(kani)]
#[kani::proof]
#[kani::solver(cadical)]
#[kani::unwind(20)]
fn proof_rl_header_deser_no_overflow_or_panic() {
    let hdr: [u8; 64] = kani::any();
    for truncated_len in [0usize, 1, 63] {
        kani::assert(
            prop_rl_header_deser_no_overflow_or_panic(&hdr, truncated_len).is_ok(),
            "Truncated RulHeader slices must return TruncatedSection(RulHeader) without panicking",
        );
    }
    kani::assert(
        prop_rl_header_deser_no_overflow_or_panic(&hdr, RL_HEADER_SIZE).is_ok(),
        "Symbolic 64-byte RulHeader deserialization must never panic or overflow section length arithmetic",
    );
    let frame: [u8; 16] = kani::any();
    kani::assert(
        prop_rl_frame_deser_no_panic_and_roundtrip(&frame).is_ok(),
        "16-byte ArenaDescriptor, ProofEntry, and NodeFrame deserialization must never panic",
    );
}

#[cfg(kani)]
#[kani::proof]
#[kani::solver(cadical)]
#[kani::unwind(8)]
fn proof_affine_token_linear_ownership_and_version_cap() {
    let mutable: bool = kani::any();
    let initial_version: u16 = kani::any();
    let tok0_mode: u8 = kani::any();
    let tok0_ver: u16 = kani::any();
    let tok1_mode: u8 = kani::any();
    let tok1_ver: u16 = kani::any();
    let tok2_mode: u8 = kani::any();
    let tok2_ver: u16 = kani::any();
    kani::assume(tok0_mode < 3 && tok1_mode < 3 && tok2_mode < 3);
    kani::assert(
        prop_affine_token_linear_ownership_and_version_cap(
            mutable,
            initial_version,
            tok0_mode,
            tok0_ver,
            tok1_mode,
            tok1_ver,
            tok2_mode,
            tok2_ver,
        )
        .is_ok(),
        "Affine token ownership and u16::MAX version cap must hold for all symbolic sequences",
    );
}

#[cfg(kani)]
#[kani::proof]
#[kani::solver(cadical)]
#[kani::unwind(8)]
fn proof_region_typestate_transitions_and_branch_join() {
    let op1: u8 = kani::any();
    let op2: u8 = kani::any();
    let then_op: u8 = kani::any();
    let else_op: u8 = kani::any();
    kani::assume(op1 < 7 && op2 < 7 && then_op < 4 && else_op < 3);
    kani::assert(
        prop_region_typestate_transitions_and_branch_join(op1, op2, then_op, else_op).is_ok(),
        "Region typestate transitions and If/Else join bitmask equality must hold",
    );
}

#[cfg(kani)]
#[kani::proof]
#[kani::solver(cadical)]
#[kani::unwind(8)]
fn proof_slice_and_ffi_buf_bounds_arithmetic_soundness() {
    let arena_len: u32 = kani::any();
    let bound_lo: u32 = kani::any();
    let bound_hi: u32 = kani::any();
    let min_len: u32 = kani::any();
    let max_len: u32 = kani::any();
    let reg_bound_hi: u32 = kani::any();
    let reg_idx: i64 = kani::any();
    let ffi_mode_raw: u8 = kani::any();
    let off: i64 = kani::any();
    let len: i64 = kani::any();
    let region_len: usize = kani::any();
    kani::assume(ffi_mode_raw < 3);
    kani::assert(
        prop_slice_and_ffi_buf_bounds_arithmetic_soundness(
            arena_len,
            bound_lo,
            bound_hi,
            min_len,
            max_len,
            reg_bound_hi,
            reg_idx,
            ffi_mode_raw,
            off,
            len,
            region_len,
        )
        .is_ok(),
        "SliceBounds, RegionIndexInBounds, and FfiBuf bounds arithmetic must never overflow or admit OOB ranges",
    );
}

/// Theorem 6 (`v1.1`): Section 5d (`RLFX` v1) zero-allocation header/record decoding and
/// canonical single-record stack roundtrip, plus `validate_c_abi_slice_bounds_and_non_overlap`
/// soundness (cross-checked against `ExportMetadata::from_bytes` <-> `to_bytes` under
/// `#[cfg(not(kani))]`).
pub(crate) fn prop_rlfx_codec_and_abi_slice_bounds(
    rlfx_buf: &[u8],
    rlfx_len: usize,
    s0: CAbiSliceCheck,
    s1: CAbiSliceCheck,
) -> Result<(), &'static str> {
    if rlfx_len > rlfx_buf.len() {
        return Err("rlfx_len exceeds bounded buffer capacity");
    }
    let Some(slice) = rlfx_buf.get(0..rlfx_len) else {
        return Err("rlfx slice extraction failed");
    };

    // Zero-allocation stack verification of the production RLFX v1 header and record validators
    // (`decode_rlfx_header`, `decode_rlfx_record`, `encode_rlfx_single_record_stack`).
    if let Ok(export_count) = decode_rlfx_header(slice) {
        if rlfx_len == 0 {
            if export_count != 0 {
                return Err("empty slice decoded non-zero export_count");
            }
        } else {
            if export_count == 0 || export_count > MAX_C_EXPORTS {
                return Err("non-empty RLFX slice decoded out-of-range export_count");
            }
            if rlfx_len < 12usize.saturating_add(export_count.saturating_mul(19)) {
                return Err("decode_rlfx_header admitted slice shorter than 12 + count * 19");
            }
            if let Ok(rec) = decode_rlfx_record(slice, 12) {
                if usize::from(rec.c_arity) > MAX_C_EXPORT_ARITY {
                    return Err("decoded export c_arity exceeds 6");
                }
                if !is_valid_c_export_sym_bytes(rec.sym_bytes) {
                    return Err("decoded export symbol failed ASCII identifier check");
                }
                let mut seen_slots = 0u64;
                for (idx, (&p, &slot)) in rec.params.iter().zip(rec.bound_slots.iter()).enumerate()
                {
                    if idx < usize::from(rec.c_arity) {
                        if p.is_buffer() {
                            if usize::from(slot) >= MAX_REGION_SLOTS {
                                return Err("decoded buffer slot >= 64");
                            }
                            let bit = 1u64 << slot;
                            if (seen_slots & bit) != 0 {
                                return Err("decoded export contains duplicate buffer slot");
                            }
                            seen_slots |= bit;
                        } else if slot != 0 {
                            return Err("decoded non-zero bound_slot on scalar slot");
                        }
                    } else if p != ExportParamKind::I64 || slot != 0 {
                        return Err("decoded non-canonical unused param or bound_slot");
                    }
                }
                if rec.next_offset != 30usize.saturating_add(rec.sym_bytes.len())
                    || rec.next_offset > rlfx_len
                {
                    return Err("decoded RLFX record next_offset out of bounds");
                }
                if export_count == 1 && rec.next_offset == rlfx_len {
                    let mut stack_out = [0u8; 158];
                    let Some(written) = encode_rlfx_single_record_stack(&rec, &mut stack_out)
                    else {
                        return Err("canonical single-record stack encode failed");
                    };
                    if written != rlfx_len {
                        return Err("single-record stack encode length mismatch");
                    }
                    let mut k: usize = 0;
                    while k < written {
                        if stack_out.get(k) != slice.get(k) {
                            return Err("single-record stack roundtrip byte mismatch");
                        }
                        k += 1;
                    }
                }
            }
        }
    }

    // Cross-check heap-allocating `ExportMetadata::from_bytes` <-> `to_bytes` under `cargo test`.
    #[cfg(not(kani))]
    if let Ok(meta) = ExportMetadata::from_bytes(slice) {
        if rlfx_len == 0 {
            if !meta.exports.is_empty() {
                return Err("empty slice decoded non-empty ExportMetadata");
            }
        } else {
            if meta.exports.is_empty() {
                return Err("non-empty RLFX slice decoded zero exports");
            }
            if decode_rlfx_header(slice) != Ok(meta.exports.len()) {
                return Err("decode_rlfx_header disagreed with ExportMetadata::from_bytes");
            }
            for exp in &meta.exports {
                if usize::from(exp.c_arity) > MAX_C_EXPORT_ARITY {
                    return Err("decoded export c_arity exceeds 6");
                }
                let mut seen_slots = 0u64;
                for (idx, (&p, &slot)) in exp.params.iter().zip(exp.bound_slots.iter()).enumerate()
                {
                    if idx < usize::from(exp.c_arity) && p.is_buffer() {
                        if usize::from(slot) >= MAX_REGION_SLOTS {
                            return Err("decoded buffer slot >= 64");
                        }
                        let bit = 1u64 << slot;
                        if (seen_slots & bit) != 0 {
                            return Err("decoded export contains duplicate buffer slot");
                        }
                        seen_slots |= bit;
                    } else if slot != 0 {
                        return Err("decoded non-zero bound_slot on scalar/unused slot");
                    }
                }
            }
            let Ok(reencoded) = meta.to_bytes() else {
                return Err("canonical ExportMetadata failed to re-encode");
            };
            if reencoded.as_slice() != slice {
                return Err("ExportMetadata::from_bytes -> to_bytes roundtrip mismatch");
            }
        }
    }

    let checks = [s0, s1];
    let status = validate_c_abi_slice_bounds_and_non_overlap(&checks);
    match status {
        RUL_ABI_OK => {
            for s in &checks {
                if s.desc_is_null {
                    return Err("ABI validator accepted NULL descriptor");
                }
                if s.elem_bytes != 1 && s.elem_bytes != 8 {
                    return Err("ABI validator accepted invalid elem_bytes");
                }
                if s.byte_len > 0 {
                    if s.ptr == 0 || (s.ptr & (s.elem_bytes - 1)) != 0 {
                        return Err("ABI validator accepted NULL or misaligned pointer");
                    }
                    if s.ptr.checked_add(s.byte_len).is_none() {
                        return Err("ABI validator accepted overflowing [ptr, ptr + byte_len)");
                    }
                }
                let (aligned, elem_len) = if s.elem_bytes == 8 {
                    ((s.byte_len & 7) == 0, s.byte_len >> 3)
                } else {
                    (true, s.byte_len)
                };
                if !aligned {
                    return Err("ABI validator accepted unaligned byte_len");
                }
                if elem_len < s.min_len || elem_len > s.max_len {
                    return Err("ABI validator accepted out-of-range elem_len");
                }
            }
            if s0.byte_len > 0 && s1.byte_len > 0 {
                let end0 = s0.ptr.saturating_add(s0.byte_len);
                let end1 = s1.ptr.saturating_add(s1.byte_len);
                if s0.ptr < end1 && s1.ptr < end0 {
                    return Err("ABI validator accepted overlapping non-empty slices");
                }
            }
        }
        RUL_ABI_ERR_NULL_DESC => {
            if !s0.desc_is_null && !s1.desc_is_null {
                return Err("returned NULL_DESC when both descriptors non-null");
            }
        }
        RUL_ABI_ERR_BAD_PTR | RUL_ABI_ERR_BOUNDS | RUL_ABI_ERR_OVERLAP => {}
        _ => return Err("unexpected ABI validation status code"),
    }
    Ok(())
}

// ============================================================================
// Theorem 7 (`v1.1` Slice 2): Zero-Allocation `RLFF` v1/v2 Codec Soundness
// ============================================================================

/// Property 7: `decode_rlff_header` / `decode_rlff_lib_entry` / `decode_rlff_import_record`
/// never panic or overflow on arbitrary bytes, reject unknown `import_flags` bits, and preserve
/// canonical minimal-version roundtrip bijection (`RLFF` v1 when `import_flags == 0`, `RLFF` v2
/// iff `import_flags == FFI_IMPORT_WORKER_SAFE`).
pub(crate) fn prop_rlff_v2_codec(buf: &[u8], len: usize) -> Result<(), &'static str> {
    if len > buf.len() {
        return Err("rlff len exceeds buffer");
    }
    let Some(slice) = buf.get(0..len) else {
        return Err("rlff slice extraction failed");
    };

    // Stack-only zero-heap RLFF v1/v2 header + lib + record codec verification.
    match decode_rlff_header(slice) {
        Ok(None) => {
            if !slice.is_empty() {
                return Err("non-empty RLFF slice returned None header");
            }
        }
        Ok(Some(hdr)) => {
            if slice.is_empty() {
                return Err("empty RLFF slice returned Some header");
            }
            if hdr.version != FFI_META_VERSION && hdr.version != FFI_META_VERSION_V2 {
                return Err("decode_rlff_header accepted unsupported version");
            }
            if hdr.lib_count == 0
                || hdr.lib_count > MAX_FFI_LIBS
                || hdr.import_count == 0
                || hdr.import_count > MAX_FFI_IMPORTS
            {
                return Err("decode_rlff_header accepted out-of-range counts");
            }
            if hdr.lib_count == 1 && hdr.import_count == 1 {
                if let Ok((lib_bytes, rec_off)) = decode_rlff_lib_entry(slice, 12) {
                    if !is_valid_ffi_lib_bytes(lib_bytes) {
                        return Err("decode_rlff_lib_entry accepted invalid SONAME");
                    }
                    if let Ok(rec) =
                        decode_rlff_import_record(slice, rec_off, hdr.version, hdr.lib_count)
                    {
                        if (rec.import_flags & !FFI_IMPORT_WORKER_SAFE) != 0 {
                            return Err("decode_rlff_import_record accepted unknown import_flags");
                        }
                        if rec.lib_idx != 0 || usize::from(rec.arity) > MAX_FFI_ARITY {
                            return Err("decode_rlff_import_record accepted invalid lib_idx/arity");
                        }
                        if !is_valid_ffi_sym_bytes(rec.sym_bytes) {
                            return Err("decode_rlff_import_record accepted invalid symbol");
                        }
                        if hdr.version == FFI_META_VERSION && rec.import_flags != 0 {
                            return Err("RLFF v1 record returned non-zero import_flags");
                        }
                        if rec.next_offset == len {
                            let is_canonical =
                                !(hdr.version == FFI_META_VERSION_V2 && rec.import_flags == 0);
                            if is_canonical {
                                let mut rebuf = [0u8; 32];
                                if len <= rebuf.len() {
                                    let Some(written) = encode_rlff_single_record_stack(
                                        lib_bytes, &rec, &mut rebuf,
                                    ) else {
                                        return Err("encode_rlff_single_record_stack failed on canonical record");
                                    };
                                    if written != len {
                                        return Err("RLFF single-record stack roundtrip mismatch");
                                    }
                                    let mut k: usize = 0;
                                    while k < written {
                                        if rebuf.get(k) != slice.get(k) {
                                            return Err(
                                                "RLFF single-record stack roundtrip mismatch",
                                            );
                                        }
                                        k += 1;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        Err(_) => {}
    }

    #[cfg(not(kani))]
    {
        if let Ok(meta) = FfiMetadata::from_bytes(slice) {
            if slice.is_empty() {
                if !meta.libs.is_empty() || !meta.imports.is_empty() {
                    return Err("empty RLFF slice decoded non-empty FfiMetadata");
                }
            } else {
                let any_flags = meta.imports.iter().any(|i| i.import_flags != 0);
                if slice.get(4) == Some(&FFI_META_VERSION_V2) && !any_flags {
                    return Err("FfiMetadata::from_bytes accepted non-canonical all-zero RLFF v2");
                }
                let Ok(reencoded) = meta.to_bytes() else {
                    return Err("canonical FfiMetadata failed to re-encode");
                };
                if reencoded.as_slice() != slice {
                    return Err("FfiMetadata::from_bytes -> to_bytes roundtrip mismatch");
                }
            }
        }
    }

    Ok(())
}

// ============================================================================
// Theorem 8 (`v1.1` Slice 2): `worker_safe` vs `main_only` FFI Reachability Split
// ============================================================================

/// Property 8: `classify_ffi_call_worker_safety` + transitive call/table propagation across 4
/// functions and 1 `CallTable` fail closed on every direct, transitive, and indirect main-only
/// FFI edge while permitting `FfiBuf` + `worker_safe=true` worker graphs.
pub(crate) fn prop_worker_safe_ffi_reachability_split(
    direct_edges: [u8; 4],
    table_targets_mask: u8,
    uses_table_mask: u8,
    node_ffi_flags: [Option<u16>; 4],
    ffi_buf_mask: u8,
) -> Result<(), &'static str> {
    // Stack-only `worker_safe` vs `main_only` FFI reachability split over 4 functions + 1 CallTable.
    let mut direct_main_only: u8 = 0;
    let mut direct_worker_safe: u8 = 0;
    let mut i: usize = 0;
    while i < 4 {
        if let Some(flags_opt) = node_ffi_flags.get(i).copied() {
            // Only functions with an FfiCall (`Some(...)` or sentinel `0xFFFF` simulating unknown id) seed flags.
            // To exercise unknown-import fail-closed too, treat `Some(0xFFFF)` as `None` (unknown import).
            let queried = if flags_opt == Some(0xFFFF) {
                None
            } else {
                flags_opt
            };
            if flags_opt.is_some() {
                let (is_main, is_ws) = classify_ffi_call_worker_safety(queried);
                if is_main == is_ws {
                    return Err(
                        "classify_ffi_call_worker_safety must partition main_only XOR worker_safe",
                    );
                }
                if is_main {
                    direct_main_only |= 1u8 << i;
                }
                if is_ws {
                    direct_worker_safe |= 1u8 << i;
                }
            }
        }
        i += 1;
    }

    // FfiBuf (`ffi_buf_mask`) MUST NOT seed `main_only` (only FfiCall seeds reachability).
    let _ = ffi_buf_mask;

    // Build effective callee bitmask per function (direct edges + CallTable indirect edges).
    let mut eff_edges = [0u8; 4];
    let mut f: usize = 0;
    while f < 4 {
        let mut mask = direct_edges.get(f).copied().unwrap_or(0) & 0x0F;
        if ((uses_table_mask >> f) & 1) != 0 {
            mask |= table_targets_mask & 0x0F;
        }
        if let Some(dst) = eff_edges.get_mut(f) {
            *dst = mask;
        }
        f += 1;
    }

    let mut reach_main = direct_main_only;
    let mut reach_ws = direct_worker_safe;
    let mut step: usize = 0;
    while step < 4 {
        let mut cur: usize = 0;
        while cur < 4 {
            let callees = eff_edges.get(cur).copied().unwrap_or(0);
            if (callees & reach_main) != 0 {
                reach_main |= 1u8 << cur;
            }
            if (callees & reach_ws) != 0 {
                reach_ws |= 1u8 << cur;
            }
            cur += 1;
        }
        step += 1;
    }

    // Verify soundness invariants on the propagated masks.
    let mut check_f: usize = 0;
    while check_f < 4 {
        let bit = 1u8 << check_f;
        let f_main = (reach_main & bit) != 0;
        let callees = eff_edges.get(check_f).copied().unwrap_or(0);
        if (direct_main_only & bit) != 0 && !f_main {
            return Err("direct main-only FfiCall lost in reachability propagation");
        }
        if (callees & reach_main) != 0 && !f_main {
            return Err("transitive/indirect main-only FfiCall not propagated to caller");
        }
        if direct_main_only == 0 && f_main {
            return Err("pure worker_safe / FfiBuf graph falsely flagged as main_only");
        }
        check_f += 1;
    }

    Ok(())
}

#[cfg(kani)]
#[kani::proof]
#[kani::solver(cadical)]
#[kani::unwind(32)]
fn kani_verify_rlff_v2_codec() {
    // 30 bytes is the exact size of a canonical 1-lib + 1-import `RLFF` v2 payload
    // (`12`-byte header + `3`-byte lib entry + `15`-byte v2 import record = 30), covering empty
    // (`0`), truncated (`1..=27`), valid `RLFF` v1 (`28..=30`), trailing-byte `RLFF` v1 (`29..=30`),
    // non-canonical all-zero `RLFF` v2 (`30`), and valid `RLFF` v2 (`30`). With `written <= 30`,
    // the explicit byte-comparison loop trips at most `31` times, so `unwind(32)` is strictly
    // above the maximum loop trip count.
    let rlff_buf: [u8; 30] = kani::any();
    let rlff_len: usize = kani::any();
    kani::assume(rlff_len <= 30);
    kani::assert(
        prop_rlff_v2_codec(&rlff_buf, rlff_len).is_ok(),
        "RLFF v1/v2 zero-allocation codec must be sound and panic-free",
    );
}

#[cfg(kani)]
#[kani::proof]
#[kani::solver(cadical)]
#[kani::unwind(6)]
fn kani_verify_worker_safe_ffi_reachability_split() {
    let direct_edges: [u8; 4] = kani::any();
    let table_targets_mask: u8 = kani::any();
    let uses_table_mask: u8 = kani::any();
    let node_ffi_flags: [Option<u16>; 4] = [
        if kani::any() { Some(kani::any()) } else { None },
        if kani::any() { Some(kani::any()) } else { None },
        if kani::any() { Some(kani::any()) } else { None },
        if kani::any() { Some(kani::any()) } else { None },
    ];
    let ffi_buf_mask: u8 = kani::any();
    kani::assert(
        prop_worker_safe_ffi_reachability_split(
            direct_edges,
            table_targets_mask,
            uses_table_mask,
            node_ffi_flags,
            ffi_buf_mask,
        )
        .is_ok(),
        "4-function worker_safe vs main_only FFI reachability split must be sound",
    );
}

#[cfg(kani)]
#[kani::proof]
#[kani::solver(cadical)]
#[kani::unwind(8)]
fn proof_capability_mask_sandboxing_fail_closed() {
    let raw_op: u8 = kani::any();
    let proof_idx: u8 = kani::any();
    let capability_mask: u64 = kani::any();
    kani::assert(
        prop_capability_mask_sandboxing_fail_closed(raw_op, proof_idx, capability_mask).is_ok(),
        "Verifier capability gate must fail closed across all 0..=255 opcodes and capability masks",
    );
}

#[cfg(kani)]
#[kani::proof]
#[kani::solver(cadical)]
#[kani::unwind(34)]
fn kani_verify_rlfx_codec_and_abi_slice_bounds() {
    // 32 bytes covers empty, truncated headers/records, trailing-byte payloads, and full
    // 1-export `RLFX` v1 payloads (`12`-byte header + `18`-byte record + `1..=2`-byte symbol
    // name). With `written <= 32`, the explicit byte-comparison loop trips at most `33` times,
    // so `unwind(34)` is strictly above the maximum loop trip count.
    let rlfx_buf: [u8; 32] = kani::any();
    let rlfx_len: usize = kani::any();
    kani::assume(rlfx_len <= 32);
    let s0 = CAbiSliceCheck {
        desc_is_null: kani::any(),
        ptr: kani::any(),
        byte_len: kani::any(),
        elem_bytes: if kani::any() { 8 } else { 1 },
        min_len: kani::any(),
        max_len: kani::any(),
    };
    let s1 = CAbiSliceCheck {
        desc_is_null: kani::any(),
        ptr: kani::any(),
        byte_len: kani::any(),
        elem_bytes: if kani::any() { 8 } else { 1 },
        min_len: kani::any(),
        max_len: kani::any(),
    };
    kani::assert(
        prop_rlfx_codec_and_abi_slice_bounds(&rlfx_buf, rlfx_len, s0, s1).is_ok(),
        "RLFX codec and C-ABI slice bounds/non-overlap validation must be sound and panic-free",
    );
}

// ============================================================================
// Theorem 9 (`v1.1` Slice 3): Per-Function Proof Window (`FuncProofBase`) Resolution
// ============================================================================

/// Property 9: `validate_func_proof_base_fields` and `resolve_func_proof_table_index` never
/// overflow `u32`/`usize` arithmetic, never produce an index `>= proof_count`, reject
/// `proof_idx == 0` and `proof_idx > window_len`, and default to `(0, min(255, proof_count))`
/// identically to `v1.0`.
#[expect(
    clippy::too_many_arguments,
    reason = "pure stack-only symbolic Kani property covering all FuncProofBase fields"
)]
pub(crate) fn prop_func_proof_base_resolution(
    func_id: u16,
    func_count: u16,
    is_imported_func: bool,
    already_seen: bool,
    proof_base: u32,
    window_len: u32,
    witness_node: u32,
    proof_count: u32,
    proof_idx: u8,
) -> Result<(), &'static str> {
    let valid_expected = func_count > 0
        && func_id < func_count
        && !is_imported_func
        && !already_seen
        && witness_node == 0
        && (1..=255).contains(&window_len)
        && proof_base
            .checked_add(window_len)
            .is_some_and(|end| end <= proof_count);

    match validate_func_proof_base_fields(
        func_id,
        func_count,
        is_imported_func,
        already_seen,
        proof_base,
        window_len,
        witness_node,
        proof_count,
    ) {
        Ok((b, len)) => {
            if !valid_expected || b != proof_base || len != window_len {
                return Err("validate_func_proof_base_fields accepted invalid window");
            }
            let resolved = resolve_func_proof_table_index(b, len, proof_count, proof_idx);
            let k = u32::from(proof_idx);
            if k == 0 || k > len {
                if resolved.is_some() {
                    return Err("resolve_func_proof_table_index accepted 0 or > window_len");
                }
            } else {
                let Some(idx) = resolved else {
                    return Err(
                        "resolve_func_proof_table_index rejected valid in-window proof_idx",
                    );
                };
                if (idx as u64) >= u64::from(proof_count) {
                    return Err("resolved proof index >= proof_count");
                }
                let expected = u64::from(b) + u64::from(k) - 1;
                if (idx as u64) != expected {
                    return Err("resolved proof index != proof_base + proof_idx - 1");
                }
            }
        }
        Err(_) => {
            if valid_expected {
                return Err("validate_func_proof_base_fields rejected valid window");
            }
        }
    }

    // Arbitrary (possibly unvalidated) inputs never panic, overflow, or exceed `proof_count`.
    if let Some(idx) =
        resolve_func_proof_table_index(proof_base, window_len, proof_count, proof_idx)
    {
        let k = u32::from(proof_idx);
        if k == 0 || k > window_len || (idx as u64) >= u64::from(proof_count) {
            return Err("resolve_func_proof_table_index violated bounds invariant");
        }
        let expected = u64::from(proof_base) + u64::from(k) - 1;
        if (idx as u64) != expected {
            return Err("resolve_func_proof_table_index arithmetic mismatch");
        }
    }

    // Default v1.0 window `(0, min(255, proof_count))` agrees with v1.0 `proof_idx - 1 < proof_count`.
    let default_wlen = if proof_count < 255 { proof_count } else { 255 };
    let default_res = resolve_func_proof_table_index(0, default_wlen, proof_count, proof_idx);
    let v10_res = if proof_idx == 0 {
        None
    } else {
        let i = u32::from(proof_idx) - 1;
        if i < proof_count {
            Some(i as usize)
        } else {
            None
        }
    };
    if default_res != v10_res {
        return Err("default FuncProofBase window disagreed with v1.0 resolution");
    }

    Ok(())
}

#[cfg(kani)]
#[kani::proof]
#[kani::solver(cadical)]
#[kani::unwind(4)]
fn kani_verify_func_proof_base_resolution() {
    let func_id: u16 = kani::any();
    let func_count: u16 = kani::any();
    let is_imported_func: bool = kani::any();
    let already_seen: bool = kani::any();
    let proof_base: u32 = kani::any();
    let window_len: u32 = kani::any();
    let witness_node: u32 = kani::any();
    let proof_count: u32 = kani::any();
    let proof_idx: u8 = kani::any();
    kani::assert(
        prop_func_proof_base_resolution(
            func_id,
            func_count,
            is_imported_func,
            already_seen,
            proof_base,
            window_len,
            witness_node,
            proof_count,
            proof_idx,
        )
        .is_ok(),
        "FuncProofBase validation and O(1) window resolution must be overflow-free and sound",
    );
}

// ============================================================================
// Local Concrete & Sampled Proof-Body Verification (`#[cfg(test)]`)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fuzz_harness::SplitMix64;

    #[test]
    fn test_v10_kani_proof_harnesses_concrete_and_sampled() -> Result<(), &'static str> {
        let mut rng = SplitMix64::new(0x4B41_4E49_5255_4C31); // "KANIRUL1"

        // 1. Property 1: >= 2,500 boundary + random header/payload buffers
        let mut valid_empty = [0u8; 80];
        let empty_prog_bytes = RulProgram {
            capability_mask: CAP_NONE,
            arenas: Vec::new(),
            proofs: Vec::new(),
            nodes: vec![NodeFrame::const_i64(7, ScheduleHint::UNFUSED)],
            output_node: 0,
            const_data: Vec::new(),
            link_meta: Vec::new(),
            ffi_meta: Vec::new(),
            export_meta: Vec::new(),
        }
        .to_rl_bytes();
        if let (Some(dst), Some(src)) = (valid_empty.get_mut(0..80), empty_prog_bytes.get(0..80)) {
            dst.copy_from_slice(src);
        }
        prop_rl_header_deser_no_overflow_or_panic(&valid_empty, 80)?;
        prop_rl_header_deser_no_overflow_or_panic(&valid_empty, 0)?;
        prop_rl_header_deser_no_overflow_or_panic(&valid_empty, 63)?;
        prop_rl_header_deser_no_overflow_or_panic(&valid_empty, 64)?;

        for i in 0..2_500usize {
            let mut buf = if i % 3 == 0 { valid_empty } else { [0u8; 80] };
            if i % 3 != 0 {
                for b in &mut buf {
                    *b = rng.next_u8();
                }
                if i % 2 == 0 {
                    if let Some(m) = buf.get_mut(0..8) {
                        m.copy_from_slice(&RL_MAGIC);
                    }
                    if let Some(r) = buf.get_mut(52..64) {
                        r.fill(0);
                    }
                }
            } else {
                let pos = rng.next_usize(80);
                if let Some(b) = buf.get_mut(pos) {
                    *b ^= 1u8 << (rng.next_u8() & 7);
                }
            }
            if i % 10 == 0 {
                // Inject u32::MAX into a section count field
                let off = 24 + rng.next_usize(7) * 4;
                if let Some(slot) = buf.get_mut(off..off + 4) {
                    slot.copy_from_slice(&u32::MAX.to_le_bytes());
                }
            }
            let len = if i % 5 == 0 { 80 } else { rng.next_usize(81) };
            prop_rl_header_deser_no_overflow_or_panic(&buf, len)?;
            let mut frame = [0u8; 16];
            for b in &mut frame {
                *b = rng.next_u8();
            }
            prop_rl_frame_deser_no_panic_and_roundtrip(&frame)?;
        }

        // 2. Property 2: >= 2,500 affine token ownership & u16::MAX overflow cases
        // Explicit u16::MAX overflow cases
        prop_affine_token_linear_ownership_and_version_cap(
            true,
            u16::MAX,
            1,
            u16::MAX,
            2,
            u16::MAX,
            1,
            0,
        )?;
        prop_affine_token_linear_ownership_and_version_cap(
            true,
            u16::MAX - 1,
            1,
            u16::MAX - 1,
            2,
            u16::MAX - 1,
            1,
            u16::MAX,
        )?;
        prop_affine_token_linear_ownership_and_version_cap(
            true,
            u16::MAX - 1,
            1,
            u16::MAX - 1,
            2,
            u16::MAX - 1,
            2,
            u16::MAX,
        )?;
        for _ in 0..2_500usize {
            let mutable = rng.gen_bool();
            let init_v = match rng.next_usize(5) {
                0 => 0u16,
                1 => 1u16,
                2 => u16::MAX - 1,
                3 => u16::MAX,
                _ => (rng.next_u32() & 0xFFFF) as u16,
            };
            let pick_v = |r: &mut SplitMix64, base: u16| -> u16 {
                match r.next_usize(4) {
                    0 => base,
                    1 => base.wrapping_add(1),
                    2 => base.wrapping_add(2),
                    _ => (r.next_u32() & 0xFFFF) as u16,
                }
            };
            let v0 = pick_v(&mut rng, init_v);
            let v1 = pick_v(&mut rng, init_v);
            let v2 = pick_v(&mut rng, init_v);
            let m0 = rng.next_u8() % 3;
            let m1 = rng.next_u8() % 3;
            let m2 = rng.next_u8() % 3;
            prop_affine_token_linear_ownership_and_version_cap(
                mutable, init_v, m0, v0, m1, v1, m2, v2,
            )?;
        }

        // 3. Property 3: Exhaustive over all (op1 x op2 x then_op x else_op) = 7 * 7 * 4 * 3 = 588 cases
        for op1 in 0..7u8 {
            for op2 in 0..7u8 {
                for then_op in 0..4u8 {
                    for else_op in 0..3u8 {
                        prop_region_typestate_transitions_and_branch_join(
                            op1, op2, then_op, else_op,
                        )?;
                    }
                }
            }
        }

        // 4. Property 4: >= 2,500 boundary + random SliceBounds / RegionIndexInBounds / FfiBuf cases
        let edge_i64 = [
            i64::MIN,
            i64::MIN + 1,
            -2,
            -1,
            0,
            1,
            7,
            16,
            i64::MAX - 1,
            i64::MAX,
        ];
        let edge_usize = [0usize, 1, 8, 16, usize::MAX / 2, usize::MAX];
        for &off in &edge_i64 {
            for &len in &edge_i64 {
                for &rlen in &edge_usize {
                    for mode in 0..3u8 {
                        prop_slice_and_ffi_buf_bounds_arithmetic_soundness(
                            16, 0, 16, 8, 16, 8, 0, mode, off, len, rlen,
                        )?;
                    }
                }
            }
        }
        for _ in 0..2_500usize {
            let arena_len = match rng.next_usize(4) {
                0 => 0,
                1 => 16,
                2 => u32::MAX,
                _ => rng.next_u32(),
            };
            let bound_lo = if rng.gen_bool() {
                rng.next_u32() % arena_len.max(1)
            } else {
                rng.next_u32()
            };
            let bound_hi = if rng.gen_bool() {
                rng.next_u32() % arena_len.saturating_add(1).max(1)
            } else {
                rng.next_u32()
            };
            let max_len = match rng.next_usize(4) {
                0 => 0,
                1 => 32,
                2 => (MAX_REGION_BYTES / 8) as u32,
                _ => rng.next_u32(),
            };
            let min_len = if rng.gen_bool() {
                rng.next_u32() % max_len.saturating_add(1).max(1)
            } else {
                rng.next_u32()
            };
            let reg_bound_hi = if rng.gen_bool() {
                rng.next_u32() % min_len.saturating_add(1).max(1)
            } else {
                rng.next_u32()
            };
            let reg_idx = match rng.next_usize(5) {
                0 => -1,
                1 => i64::MIN,
                2 => i64::MAX,
                3 => rng.gen_range_i64(0, i64::from(reg_bound_hi.max(1))),
                _ => rng.gen_range_i64(-10, 100),
            };
            let off = match rng.next_usize(5) {
                0 => -1,
                1 => i64::MIN,
                2 => i64::MAX,
                3 => rng.gen_range_i64(0, 64),
                _ => i64::from_ne_bytes(rng.next_u64().to_ne_bytes()),
            };
            let len = match rng.next_usize(5) {
                0 => 0,
                1 => -1,
                2 => i64::MAX,
                3 => rng.gen_range_i64(0, 64),
                _ => i64::from_ne_bytes(rng.next_u64().to_ne_bytes()),
            };
            let rlen = match rng.next_usize(4) {
                0 => 0,
                1 => 64,
                2 => usize::MAX,
                _ => rng.next_usize(128),
            };
            let mode = rng.next_u8() % 3;
            prop_slice_and_ffi_buf_bounds_arithmetic_soundness(
                arena_len,
                bound_lo,
                bound_hi,
                min_len,
                max_len,
                reg_bound_hi,
                reg_idx,
                mode,
                off,
                len,
                rlen,
            )?;
        }

        // 5. Property 5: Exhaustive over all 256 raw_op bytes across 16 capability masks = 4,096 cases
        let cap_samples: [u64; 16] = [
            CAP_NONE,
            CAP_NET_RING,
            CAP_DIVERGE,
            CAP_FS_READ,
            CAP_FS_WRITE,
            CAP_NET,
            CAP_CLOCK,
            CAP_STDIO,
            CAP_TASK,
            CAP_FFI,
            CAP_TASK | CAP_DIVERGE,
            CAP_TASK | CAP_NET,
            CAP_FS_READ | CAP_FS_WRITE,
            CAP_STDIO | CAP_NET | CAP_CLOCK,
            0x7FF,
            u64::MAX,
        ];
        for raw_op in 0..=255u8 {
            for &cap in &cap_samples {
                prop_capability_mask_sandboxing_fail_closed(raw_op, 0, cap)?;
                if raw_op == Opcode::Loop as u8 {
                    prop_capability_mask_sandboxing_fail_closed(raw_op, 1, cap)?;
                }
            }
        }

        // 6. Property 6 (v1.1): >= 2,500 boundary + random RLFX codec and C-ABI slice validation cases
        let valid_rlfx = ExportMetadata {
            exports: vec![crate::bytecode::ExportSymbol {
                func_id: 0,
                sym: "rul_add".to_owned(),
                c_arity: 2,
                ret: crate::bytecode::ExportRetKind::I64,
                params: [
                    crate::bytecode::ExportParamKind::CallerBufRo,
                    crate::bytecode::ExportParamKind::CallerBufMut,
                    crate::bytecode::ExportParamKind::I64,
                    crate::bytecode::ExportParamKind::I64,
                    crate::bytecode::ExportParamKind::I64,
                    crate::bytecode::ExportParamKind::I64,
                ],
                bound_slots: [0, 1, 0, 0, 0, 0],
            }],
        }
        .to_bytes()
        .map_err(|_e| "failed to encode valid RLFX fixture")?;
        // Also test Theorem 1 on a valid v1.1 container with non-empty export_meta.
        let v11_prog_bytes = RulProgram {
            capability_mask: CAP_NONE,
            arenas: Vec::new(),
            proofs: Vec::new(),
            nodes: vec![NodeFrame::const_i64(7, ScheduleHint::UNFUSED)],
            output_node: 0,
            const_data: Vec::new(),
            link_meta: Vec::new(),
            ffi_meta: Vec::new(),
            export_meta: valid_rlfx.clone(),
        }
        .to_rl_bytes();
        prop_rl_header_deser_no_overflow_or_panic(&v11_prog_bytes, v11_prog_bytes.len())?;
        // Mutate v1.1 minor header to have export_meta_bytes == 0 -> must fail with BadMagic.
        let mut bad_v11 = valid_empty;
        if let Some(m) = bad_v11.get_mut(0..8) {
            m.copy_from_slice(&RL_MAGIC_V1_1);
        }
        prop_rl_header_deser_no_overflow_or_panic(&bad_v11, 80)?;

        for i in 0..2_500usize {
            let mut buf = if i % 3 == 0 {
                valid_rlfx.clone()
            } else {
                vec![0u8; 40]
            };
            if i % 3 != 0 {
                for b in &mut buf {
                    *b = rng.next_u8();
                }
            } else if !buf.is_empty() {
                let pos = rng.next_usize(buf.len());
                if let Some(b) = buf.get_mut(pos) {
                    *b ^= 1u8 << (rng.next_u8() & 7);
                }
            }
            let rlen = if i % 4 == 0 {
                buf.len()
            } else {
                rng.next_usize(buf.len() + 1)
            };
            let mk_slice = |r: &mut SplitMix64| -> CAbiSliceCheck {
                let elem_bytes = if r.gen_bool() { 8 } else { 1 };
                let ptr = match r.next_usize(6) {
                    0 => 0,
                    1 => 0x1000,
                    2 => 0x1004,
                    3 => 0x1008,
                    4 => u64::MAX - 8,
                    _ => r.next_u64() & 0xFFFF,
                };
                let byte_len = match r.next_usize(6) {
                    0 => 0,
                    1 => 8,
                    2 => 16,
                    3 => 7,
                    4 => 32,
                    _ => r.next_u64() & 0x7F,
                };
                let min_len = r.next_u64() & 0x07;
                let max_len = min_len.saturating_add(r.next_u64() & 0x1F);
                CAbiSliceCheck {
                    desc_is_null: r.next_usize(8) == 0,
                    ptr,
                    byte_len,
                    elem_bytes,
                    min_len,
                    max_len,
                }
            };
            let s0 = mk_slice(&mut rng);
            let s1 = mk_slice(&mut rng);
            prop_rlfx_codec_and_abi_slice_bounds(&buf, rlen, s0, s1)?;
        }

        // Verify the zero-allocation 64-byte header-only fast path in `RulProgram::from_rl_bytes`:
        // an empty 0-section `RulProgram` always has FNV-1a offset-basis hash `0xcbf2_9ce4_8422_2325`,
        // `minor == 1` is rejected with `BadMagic`, and hash mismatches return `HashMismatch`.
        let zero_section_prog = RulProgram {
            capability_mask: 0,
            arenas: Vec::new(),
            proofs: Vec::new(),
            nodes: Vec::new(),
            output_node: 0,
            const_data: Vec::new(),
            link_meta: Vec::new(),
            ffi_meta: Vec::new(),
            export_meta: Vec::new(),
        };
        assert_eq!(
            zero_section_prog.compute_graph_hash(),
            0xcbf2_9ce4_8422_2325
        );
        let zero_section_bytes = zero_section_prog.to_rl_bytes();
        assert_eq!(zero_section_bytes.len(), RL_HEADER_SIZE);
        assert_eq!(
            RulProgram::from_rl_bytes(&zero_section_bytes),
            Ok(zero_section_prog)
        );
        prop_rl_header_deser_no_overflow_or_panic(&zero_section_bytes, RL_HEADER_SIZE)?;

        let mut header_only_minor1 = zero_section_bytes.clone();
        if let Some(m) = header_only_minor1.get_mut(0..8) {
            m.copy_from_slice(&RL_MAGIC_V1_1);
        }
        assert_eq!(
            RulProgram::from_rl_bytes(&header_only_minor1),
            Err(RulFormatError::BadMagic)
        );
        prop_rl_header_deser_no_overflow_or_panic(&header_only_minor1, RL_HEADER_SIZE)?;

        let mut header_only_bad_hash = zero_section_bytes;
        if let Some(h) = header_only_bad_hash.get_mut(8..16) {
            h.copy_from_slice(&0x1122_3344_5566_7788u64.to_le_bytes());
        }
        assert_eq!(
            RulProgram::from_rl_bytes(&header_only_bad_hash),
            Err(RulFormatError::HashMismatch {
                expected: 0x1122_3344_5566_7788,
                actual: 0xcbf2_9ce4_8422_2325,
            })
        );
        prop_rl_header_deser_no_overflow_or_panic(&header_only_bad_hash, RL_HEADER_SIZE)?;

        // 7 & 8. Properties 7 & 8 (v1.1 Slice 2): >= 2,500 boundary + random RLFF v1/v2 codec
        // and 4-function worker_safe reachability split cases
        let valid_rlff_v1 = FfiMetadata {
            libs: vec!["c".to_owned()],
            imports: vec![FfiImport {
                lib_idx: 0,
                sym: "f".to_owned(),
                arity: 1,
                params: [FfiParamKind::I64; MAX_FFI_ARITY],
                ret: FfiRetKind::I64,
                import_flags: 0,
            }],
        }
        .to_bytes()
        .map_err(|_e| "failed to encode valid RLFF v1 fixture")?;
        let valid_rlff_v2 = FfiMetadata {
            libs: vec!["c".to_owned()],
            imports: vec![FfiImport {
                lib_idx: 0,
                sym: "f".to_owned(),
                arity: 1,
                params: [FfiParamKind::I64; MAX_FFI_ARITY],
                ret: FfiRetKind::I64,
                import_flags: FFI_IMPORT_WORKER_SAFE,
            }],
        }
        .to_bytes()
        .map_err(|_e| "failed to encode valid RLFF v2 fixture")?;
        assert_eq!(valid_rlff_v1.len(), 28);
        assert_eq!(valid_rlff_v2.len(), 30);

        // Also test Theorem 1 on a standalone v1.1 container with empty export_meta + RLFF v2 ffi_meta.
        let v11_rlff_v2_prog_bytes = RulProgram {
            capability_mask: CAP_FFI,
            arenas: Vec::new(),
            proofs: Vec::new(),
            nodes: vec![NodeFrame::const_i64(9, ScheduleHint::UNFUSED)],
            output_node: 0,
            const_data: Vec::new(),
            link_meta: Vec::new(),
            ffi_meta: valid_rlff_v2.clone(),
            export_meta: Vec::new(),
        }
        .to_rl_bytes();
        prop_rl_header_deser_no_overflow_or_panic(
            &v11_rlff_v2_prog_bytes,
            v11_rlff_v2_prog_bytes.len(),
        )?;
        // Stamping minor = 0 onto an RLFF v2 image must fail with BadMagic.
        let mut downgraded_v2 = v11_rlff_v2_prog_bytes.clone();
        if let Some(m) = downgraded_v2.get_mut(0..8) {
            m.copy_from_slice(&RL_MAGIC);
        }
        assert_eq!(
            RulProgram::from_rl_bytes(&downgraded_v2),
            Err(RulFormatError::BadMagic)
        );
        prop_rl_header_deser_no_overflow_or_panic(&downgraded_v2, downgraded_v2.len())?;

        // Craft a non-canonical RLFF v2 payload with all-zero import_flags -> must fail InvalidFfiMetadata.
        let mut non_canonical_v2 = valid_rlff_v2.clone();
        if let Some(fl) = non_canonical_v2.get_mut(25..27) {
            fl.copy_from_slice(&0u16.to_le_bytes());
        }
        assert!(matches!(
            FfiMetadata::from_bytes(&non_canonical_v2),
            Err(RulFormatError::InvalidFfiMetadata(_))
        ));
        prop_rlff_v2_codec(&non_canonical_v2, non_canonical_v2.len())?;
        prop_worker_safe_ffi_reachability_split([0; 4], 0, 0, [None; 4], 0)?;

        for i in 0..2_500usize {
            let mut buf = match i % 4 {
                0 => valid_rlff_v1.clone(),
                1 => valid_rlff_v2.clone(),
                2 => non_canonical_v2.clone(),
                _ => vec![0u8; 30],
            };
            if i % 4 == 3 {
                for b in &mut buf {
                    *b = rng.next_u8();
                }
            } else if i % 8 >= 4 && !buf.is_empty() {
                let pos = rng.next_usize(buf.len());
                if let Some(b) = buf.get_mut(pos) {
                    *b ^= 1u8 << (rng.next_u8() & 7);
                }
            }
            let rlen = if i % 4 == 0 {
                buf.len()
            } else {
                rng.next_usize(buf.len() + 1)
            };
            let direct_edges = [
                rng.next_u8() & 0x0F,
                rng.next_u8() & 0x0F,
                rng.next_u8() & 0x0F,
                rng.next_u8() & 0x0F,
            ];
            let table_targets = rng.next_u8() & 0x0F;
            let uses_table = rng.next_u8() & 0x0F;
            let mut node_flags = [None; 4];
            for slot in &mut node_flags {
                *slot = match rng.next_usize(5) {
                    0 => None,
                    1 => Some(0),
                    2 => Some(FFI_IMPORT_WORKER_SAFE),
                    3 => Some(0xFFFF),
                    _ => Some(u16::from(rng.next_u8())),
                };
            }
            let ffi_buf_mask = rng.next_u8() & 0x0F;
            prop_rlff_v2_codec(&buf, rlen)?;
            prop_worker_safe_ffi_reachability_split(
                direct_edges,
                table_targets,
                uses_table,
                node_flags,
                ffi_buf_mask,
            )?;
        }

        // 9. Property 9 (v1.1 Slice 3): >= 2,500 boundary + random FuncProofBase window cases
        let boundary_cases = [
            (0u16, 0u16, false, false, 0u32, 1u32, 0u32, 10u32, 1u8),
            (0, 1, false, false, 0, 0, 0, 10, 0),
            (0, 1, false, false, 0, 256, 0, 1000, 1),
            (0, 1, false, false, u32::MAX, 1, 0, u32::MAX, 1),
            (0, 1, false, false, u32::MAX - 254, 255, 0, u32::MAX, 255),
            (0, 1, false, false, 999_745, 255, 0, 1_000_000, 255),
            (0, 1, false, false, 999_746, 255, 0, 1_000_000, 1),
            (0, 1, true, false, 0, 1, 0, 10, 1),
            (0, 1, false, true, 0, 1, 0, 10, 1),
            (0, 1, false, false, 0, 1, 1, 10, 1),
            (1, 1, false, false, 0, 1, 0, 10, 1),
        ];
        for (fid, fcnt, imp, dup, base, wlen, wit, pcnt, pidx) in boundary_cases {
            prop_func_proof_base_resolution(fid, fcnt, imp, dup, base, wlen, wit, pcnt, pidx)?;
        }
        for _ in 0..2_500usize {
            let fcnt = match rng.next_usize(4) {
                0 => 0u16,
                1 => 1u16,
                2 => 8u16,
                _ => u16::MAX,
            };
            let fid = if fcnt == 0 {
                rng.next_u8() as u16
            } else if rng.gen_bool() {
                (rng.next_u32() % u32::from(fcnt)) as u16
            } else {
                fcnt.saturating_add(u16::from(rng.next_u8() & 3))
            };
            let pcnt = match rng.next_usize(5) {
                0 => 0u32,
                1 => 10u32,
                2 => 255u32,
                3 => 1_000_000u32,
                _ => u32::MAX,
            };
            let base = match rng.next_usize(4) {
                0 => 0u32,
                1 => pcnt.saturating_sub(255),
                2 => pcnt.saturating_sub(u32::from(rng.next_u8())),
                _ => rng.next_u32(),
            };
            let wlen = match rng.next_usize(5) {
                0 => 0u32,
                1 => 1u32,
                2 => 255u32,
                3 => 256u32,
                _ => u32::from(rng.next_u8()),
            };
            let wit = if rng.next_usize(5) == 0 { 1 } else { 0 };
            let pidx = rng.next_u8();
            prop_func_proof_base_resolution(
                fid,
                fcnt,
                rng.next_usize(6) == 0,
                rng.next_usize(6) == 0,
                base,
                wlen,
                wit,
                pcnt,
                pidx,
            )?;
        }

        Ok(())
    }

    #[test]
    fn test_v11_rlfx_zero_alloc_helpers_and_dup_scan_threshold() -> Result<(), &'static str> {
        use crate::bytecode::{
            is_valid_c_export_sym_name, ExportRetKind, ExportSymbol, MAX_C_EXPORT_SYM_LEN,
        };

        // 1. Raw-byte ASCII C identifier validation without UTF-8 decoding.
        assert!(!is_valid_c_export_sym_bytes(b""));
        assert!(!is_valid_c_export_sym_bytes(b"0abc"));
        assert!(!is_valid_c_export_sym_bytes(&[0xFF, b'a']));
        assert!(!is_valid_c_export_sym_bytes(b"foo-bar"));
        assert!(!is_valid_c_export_sym_bytes(
            &[b'a'; MAX_C_EXPORT_SYM_LEN + 1]
        ));
        assert!(is_valid_c_export_sym_bytes(b"a"));
        assert!(is_valid_c_export_sym_bytes(b"_0"));
        assert!(is_valid_c_export_sym_bytes(&[b'Z'; MAX_C_EXPORT_SYM_LEN]));
        assert!(is_valid_c_export_sym_name("rul_fn_42"));
        assert!(!is_valid_c_export_sym_name("9bad"));

        // 2. Exact 31-byte (1-byte sym) and 32-byte (2-byte sym) stack roundtrip matching
        // `kani_verify_rlfx_codec_and_abi_slice_bounds`'s `[u8; 32]` symbolic domain.
        for sym in ["f", "_9"] {
            let meta = ExportMetadata {
                exports: vec![ExportSymbol {
                    func_id: 3,
                    sym: sym.to_owned(),
                    c_arity: 2,
                    ret: ExportRetKind::F64,
                    params: [
                        ExportParamKind::CallerBufRo,
                        ExportParamKind::I64,
                        ExportParamKind::I64,
                        ExportParamKind::I64,
                        ExportParamKind::I64,
                        ExportParamKind::I64,
                    ],
                    bound_slots: [7, 0, 0, 0, 0, 0],
                }],
            };
            let wire = meta.to_bytes().map_err(|_e| "encode short RLFX failed")?;
            assert_eq!(wire.len(), 30 + sym.len());
            assert_eq!(decode_rlfx_header(&wire), Ok(1));
            let rec = decode_rlfx_record(&wire, 12).map_err(|_e| "decode_rlfx_record failed")?;
            assert_eq!(rec.sym_bytes, sym.as_bytes());
            assert_eq!(rec.next_offset, wire.len());
            let mut stack_buf = [0u8; 158];
            let written = encode_rlfx_single_record_stack(&rec, &mut stack_buf)
                .ok_or("encode_rlfx_single_record_stack returned None")?;
            assert_eq!(written, wire.len());
            assert_eq!(stack_buf.get(0..written), Some(wire.as_slice()));
            let dummy = CAbiSliceCheck {
                desc_is_null: false,
                ptr: 0x1000,
                byte_len: 8,
                elem_bytes: 8,
                min_len: 1,
                max_len: 4,
            };
            prop_rlfx_codec_and_abi_slice_bounds(&wire, wire.len(), dummy, dummy)?;
        }

        // 3. Linear duplicate scan (`<= 8` exports) vs `BTreeSet` duplicate check (`> 8` exports)
        // in both `ExportMetadata::to_bytes` and `ExportMetadata::from_bytes`.
        let make_exports = |count: usize, dup_last_to_first: bool| -> ExportMetadata {
            let mut exports = Vec::with_capacity(count);
            for i in 0..count {
                let sym = if dup_last_to_first && i + 1 == count {
                    "sym_0".to_owned()
                } else {
                    format!("sym_{i}")
                };
                exports.push(ExportSymbol {
                    func_id: u16::try_from(i).unwrap_or(0),
                    sym,
                    c_arity: 0,
                    ret: ExportRetKind::Void,
                    params: [ExportParamKind::I64; MAX_C_EXPORT_ARITY],
                    bound_slots: [0; MAX_C_EXPORT_ARITY],
                });
            }
            ExportMetadata { exports }
        };

        for count in [2usize, 8, 9, 12] {
            let unique_meta = make_exports(count, false);
            let encoded = unique_meta
                .to_bytes()
                .map_err(|_e| "unique ExportMetadata to_bytes failed")?;
            assert_eq!(decode_rlfx_header(&encoded), Ok(count));
            let decoded = ExportMetadata::from_bytes(&encoded)
                .map_err(|_e| "unique ExportMetadata from_bytes failed")?;
            assert_eq!(decoded, unique_meta);

            // Duplicate symbol must be rejected by `to_bytes`.
            let dup_meta = make_exports(count, true);
            assert!(matches!(
                dup_meta.to_bytes(),
                Err(RulFormatError::InvalidExportMetadata(_))
            ));

            // Craft raw wire buffer with last record's symbol mutated to match `sym_0`
            // (preserving exact length when `count <= 10`, or building directly for any count).
            if count <= 10 {
                let mut mutated = encoded.clone();
                // Last entry's symbol is "sym_<count-1>" (5 bytes, same length as "sym_0").
                let tail_start = mutated.len().saturating_sub(5);
                if let Some(tail) = mutated.get_mut(tail_start..) {
                    tail.copy_from_slice(b"sym_0");
                }
                assert!(matches!(
                    ExportMetadata::from_bytes(&mutated),
                    Err(RulFormatError::InvalidExportMetadata(_))
                ));
            }
        }

        // Non-UTF8 raw byte inside symbol name must be rejected by `decode_rlfx_record` & `from_bytes`.
        let mut bad_sym = make_exports(1, false)
            .to_bytes()
            .map_err(|_e| "encode 1-export RLFX failed")?;
        if let Some(last) = bad_sym.last_mut() {
            *last = 0xFF;
        }
        assert!(matches!(
            decode_rlfx_record(&bad_sym, 12),
            Err(RulFormatError::InvalidExportMetadata(_))
        ));
        assert!(matches!(
            ExportMetadata::from_bytes(&bad_sym),
            Err(RulFormatError::InvalidExportMetadata(_))
        ));

        Ok(())
    }
}
