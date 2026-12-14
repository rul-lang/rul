//! Single-pass $O(N)$ SSA peephole optimizer for Rul (`.rl`) programs.
//!
//! Performs deterministic, zero-new-opcode optimizations while preserving 100% of the frozen
//! 105-opcode `.rl` v1.0/v1.1 binary ISA and exact trap semantics:
//! 1. **Backward bitset dead-code elimination (DCE)**: eliminates unreferenced `tok=pure`,
//!    non-trapping SSA definitions while preserving all control-flow markers, calls,
//!    `LocalSet`, region/arena mutations & leases, syscalls, channel/task ops,
//!    `AssertContract`, and `FfiBuf`/`FfiCall`.
//! 2. **Intra-function constant pooling**: deduplicates `ConstI64` and bit-identical
//!    `ConstF64` (`to_bits()`, preserving `-0.0` vs `+0.0` and NaN payloads) into dominating
//!    function-entry (or depth-0) constant definitions.
//! 3. **Basic-block branch comparison sinking**: sinks single-use `Cmp*` or `MaskNot(Cmp*)`
//!    nodes adjacent to their consuming `If`/`BrIf` within the same basic block when separated
//!    only by pure `ConstI64`/`ConstF64`/`LocalGet` nodes.
//! 4. **Built-in postcondition verification**: re-verifies the optimized [`RulProgram`] via
//!    [`verify_program`], [`verify_module`], or [`verify_shared_library`] matching the input
//!    verification mode.

use std::collections::HashMap;
use std::fmt;
use std::hash::{BuildHasherDefault, Hasher};
use std::time::Instant;

use crate::bytecode::{
    ArenaDescriptor, ChanKind, ElemType, LinkDirection, LinkMetadata, NodeFrame, Opcode,
    ProofRuleKind, RulProgram, TokenOp, CALL_ARG_SENTINEL, MAX_CHAN_SLOTS,
};
use crate::verifier::{
    verify_module, verify_program, verify_shared_library, VerifiedSummary, VerifyDiagnostic,
    VerifyMode,
};

/// Summary metrics returned by [`optimize_program`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OptimizeReport {
    /// Total `NodeFrame` count before optimization.
    pub original_nodes: usize,
    /// Total `NodeFrame` count after optimization.
    pub optimized_nodes: usize,
    /// Total `ConstI64` frame count before optimization.
    pub original_const_i64: usize,
    /// Total `ConstI64` frame count after optimization.
    pub optimized_const_i64: usize,
    /// Total `ConstF64` frame count before optimization.
    pub original_const_f64: usize,
    /// Total `ConstF64` frame count after optimization.
    pub optimized_const_f64: usize,
    /// Number of duplicate constant definitions eliminated via pooling.
    pub pooled_constants: usize,
    /// Number of unreferenced pure SSA definitions eliminated by backward liveness DCE.
    pub eliminated_dead_nodes: usize,
    /// Number of `Cmp*` / `MaskNot(Cmp*)` branch conditions sunk adjacent to `If`/`BrIf`.
    pub sunk_branch_cmps: usize,
    /// Wall-clock optimization duration in nanoseconds (including postcondition verification).
    pub elapsed_ns: u64,
}

/// Fail-closed error returned by [`optimize_program`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OptimizeError {
    /// Input program failed verification before optimization.
    InputVerifyFailed(VerifyDiagnostic),
    /// Defense-in-depth failure if the optimized program fails postcondition verification.
    OutputVerifyFailed(VerifyDiagnostic),
    /// A remapped SSA operand exceeded the 16-bit packed operand or `u32` node-index ceiling.
    OperandIndexOverflow {
        /// Node index where overflow was detected.
        node_idx: usize,
        /// Human-readable reason.
        reason: &'static str,
    },
}

impl fmt::Display for OptimizeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InputVerifyFailed(diag) => {
                write!(f, "input program failed verification: {diag}")
            }
            Self::OutputVerifyFailed(diag) => {
                write!(
                    f,
                    "optimized program failed postcondition verification: {diag}"
                )
            }
            Self::OperandIndexOverflow { node_idx, reason } => {
                write!(f, "operand index overflow at node {node_idx}: {reason}")
            }
        }
    }
}

impl std::error::Error for OptimizeError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct ConstPoolKey {
    opcode_tag: u8,
    type_lane_byte: u8,
    schedule_byte: u8,
    raw_bits: u64,
}

impl ConstPoolKey {
    #[inline]
    fn from_frame(frame: NodeFrame) -> Option<Self> {
        if !matches!(frame.opcode, Opcode::ConstI64 | Opcode::ConstF64)
            || frame.proof_idx != 0
            || frame.token_op != TokenOp::PURE
        {
            return None;
        }
        let raw_bits = u64::from(frame.in_a) | (u64::from(frame.in_b) << 32);
        Some(Self {
            opcode_tag: frame.opcode as u8,
            type_lane_byte: frame.type_lane.to_u8(),
            schedule_byte: frame.schedule.to_u8(),
            raw_bits,
        })
    }
}

fn scan_chan_is_scalar(program: &RulProgram) -> [bool; MAX_CHAN_SLOTS] {
    let mut out = [false; MAX_CHAN_SLOTS];
    for proof in &program.proofs {
        if let Some(decl) = proof.decode_chan_decl() {
            if let Some(slot) = out.get_mut(usize::from(decl.slot)) {
                *slot = decl.kind == ChanKind::Scalar;
            }
        }
    }
    out
}

/// Fast, deterministic, zero-`unsafe` FNV/Fx-style hasher for intra-function constant pooling.
#[derive(Default)]
struct FastConstHasher {
    state: u64,
}

impl Hasher for FastConstHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.state
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.state;
        for &b in bytes {
            h = (h.rotate_left(5) ^ u64::from(b)).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
        self.state = h;
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.state = (self.state.rotate_left(5) ^ u64::from(i)).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.state = (self.state.rotate_left(5) ^ i).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

type FastConstMap = HashMap<ConstPoolKey, usize, BuildHasherDefault<FastConstHasher>>;

struct ConstPoolEntry {
    count: u32,
    frame: NodeFrame,
    first_depth: usize,
    canonical_idx: u32,
    seen_first: bool,
}

/// Reusable scratch buffers shared across all functions in one [`optimize_program`] call.
#[derive(Default)]
struct UnitOptScratch {
    node_elems: Vec<ElemType>,
    live: Vec<bool>,
    const_map: FastConstMap,
    const_entries: Vec<ConstPoolEntry>,
    stage2_nodes: Vec<NodeFrame>,
    map1: Vec<u32>,
    use_count: Vec<u32>,
    order: Vec<usize>,
    map2: Vec<u32>,
    stage3_nodes: Vec<NodeFrame>,
    composed: Vec<u32>,
}

fn has_executable_entry_sig(program: &RulProgram) -> bool {
    let mut last_sig = None;
    for proof in &program.proofs {
        if let Some(sig) = proof.decode_func_sig() {
            last_sig = Some(sig);
        }
    }
    match last_sig {
        Some(sig) => sig.arity == 0 && sig.ret_elem.is_some(),
        // Non-Func columnar/top-level programs are standalone executables.
        None => true,
    }
}

fn infer_verify_mode(program: &RulProgram) -> VerifyMode {
    if !program.link_meta.is_empty() {
        let has_imports = LinkMetadata::from_bytes(&program.link_meta).is_ok_and(|meta| {
            meta.entries
                .iter()
                .any(|e| e.direction == LinkDirection::Import)
        });
        if has_imports {
            return VerifyMode::Module;
        }
        if program.export_meta.is_empty() && !has_executable_entry_sig(program) {
            return VerifyMode::Module;
        }
    }
    if !program.export_meta.is_empty() {
        return VerifyMode::SharedLibrary;
    }
    if !has_executable_entry_sig(program) {
        return VerifyMode::Module;
    }
    VerifyMode::Executable
}

fn verify_with_mode(
    program: &RulProgram,
    mode: VerifyMode,
) -> Result<VerifiedSummary, VerifyDiagnostic> {
    match mode {
        VerifyMode::Executable => verify_program(program),
        VerifyMode::Module => verify_module(program),
        VerifyMode::SharedLibrary => verify_shared_library(program),
    }
}

/// Verifies `program` BEFORE any optimization pass runs so dead invalid nodes can never be
/// stripped by DCE to bypass static verification. Returns the exact [`VerifyMode`] under which
/// `program` verified.
fn verify_input_program(program: &RulProgram) -> Result<VerifyMode, OptimizeError> {
    let inferred = infer_verify_mode(program);
    match verify_with_mode(program, inferred) {
        Ok(_summary) => Ok(inferred),
        Err(in_err) => {
            // If inferred `Executable` failed on an exportless module (e.g., library with
            // non-Owned entry region precondition), check `Module` mode.
            if inferred == VerifyMode::Executable && verify_module(program).is_ok() {
                return Ok(VerifyMode::Module);
            }
            if inferred == VerifyMode::SharedLibrary && verify_program(program).is_ok() {
                return Ok(VerifyMode::Executable);
            }
            Err(OptimizeError::InputVerifyFailed(in_err))
        }
    }
}

/// Computes each node's semantic [`ElemType`] in a single $O(N)$ forward pass matching
/// [`crate::verifier`], even when float-producing opcodes carry a non-`F64` `type_lane.elem` tag.
///
/// Exhaustive over all 105 [`Opcode`] variants (zero wildcards).
fn infer_unit_elems(unit: &[NodeFrame], arenas: &[ArenaDescriptor], out: &mut Vec<ElemType>) {
    out.clear();
    out.reserve(unit.len());
    for &frame in unit {
        let elem = match frame.opcode {
            Opcode::ConstF64
            | Opcode::Min
            | Opcode::Max
            | Opcode::Fma
            | Opcode::Abs
            | Opcode::Sqrt
            | Opcode::Floor
            | Opcode::Ceil
            | Opcode::Ln
            | Opcode::Exp
            | Opcode::ReduceSum
            | Opcode::ReduceMax
            | Opcode::ReduceMin => ElemType::F64,
            Opcode::ConstI64
            | Opcode::ConstDataLen
            | Opcode::RegionGrow
            | Opcode::RegionLen
            | Opcode::SysArgc
            | Opcode::SysArgv
            | Opcode::SysOpenAt
            | Opcode::SysRead
            | Opcode::SysWrite
            | Opcode::SysClose
            | Opcode::SysStat
            | Opcode::SysClockGettime
            | Opcode::SysSocket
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
            | Opcode::ChanSend
            | Opcode::ChanTrySend
            | Opcode::ChanRecv
            | Opcode::ChanTryRecv
            | Opcode::ChanRecvVal
            | Opcode::ChanClose
            | Opcode::SysEventfd
            | Opcode::ChanBindEventfd
            | Opcode::TaskSpawn
            | Opcode::TaskJoin
            | Opcode::TaskSelf
            | Opcode::SysCpuCount => ElemType::I64,
            Opcode::CmpGt
            | Opcode::CmpLt
            | Opcode::CmpEq
            | Opcode::CmpLtU
            | Opcode::MaskAnd
            | Opcode::MaskOr
            | Opcode::MaskNot => ElemType::BoolMask,
            Opcode::ArenaInput => arenas
                .get(frame.in_a as usize)
                .map_or(ElemType::F64, |a| a.type_lane.elem),
            Opcode::Add
            | Opcode::Sub
            | Opcode::Mul
            | Opcode::Div
            | Opcode::Rem
            | Opcode::BitAnd
            | Opcode::BitOr
            | Opcode::BitXor
            | Opcode::Shl
            | Opcode::ShrU
            | Opcode::ShrS
            | Opcode::ArenaSlice
            | Opcode::Gather
            | Opcode::RingEnqueue
            | Opcode::AssertContract => out
                .get(frame.in_a as usize)
                .copied()
                .unwrap_or(frame.type_lane.elem),
            Opcode::SelectZero | Opcode::FilterCompact | Opcode::LocalSet | Opcode::ArenaMutate => {
                out.get(frame.in_b as usize)
                    .copied()
                    .unwrap_or(frame.type_lane.elem)
            }
            Opcode::End => {
                if frame.in_b != 0 {
                    out.get(frame.in_a as usize)
                        .copied()
                        .unwrap_or(frame.type_lane.elem)
                } else {
                    frame.type_lane.elem
                }
            }
            Opcode::LocalGet
            | Opcode::Cast
            | Opcode::Call
            | Opcode::CallIndirect
            | Opcode::RegionLoad
            | Opcode::ConstDataLoad
            | Opcode::RegionColumn
            | Opcode::FfiCall
            | Opcode::Block
            | Opcode::Loop
            | Opcode::If
            | Opcode::Else
            | Opcode::Br
            | Opcode::BrIf
            | Opcode::Func
            | Opcode::Return
            | Opcode::CallArg
            | Opcode::BrTable
            | Opcode::RegionNew
            | Opcode::RegionStore
            | Opcode::RegionFree
            | Opcode::RegionLease
            | Opcode::RegionEndLease
            | Opcode::RegionMove
            | Opcode::RegionDrop
            | Opcode::RegionColumnStore
            | Opcode::SysExit
            | Opcode::FfiBuf => frame.type_lane.elem,
        };
        out.push(elem);
    }
}

/// Exhaustive predicate identifying pure, side-effect-free, non-trapping SSA nodes eligible for DCE.
///
/// Zero wildcard arms ensure any future opcode must explicitly declare its purity.
fn is_dce_eligible(frame: NodeFrame, idx: usize, node_elems: &[ElemType]) -> bool {
    if frame.token_op != TokenOp::PURE || frame.proof_idx != 0 {
        return false;
    }
    match frame.opcode {
        Opcode::ConstF64
        | Opcode::ConstI64
        | Opcode::LocalGet
        | Opcode::Add
        | Opcode::Sub
        | Opcode::Mul
        | Opcode::CmpGt
        | Opcode::SelectZero
        | Opcode::Min
        | Opcode::Max
        | Opcode::CmpLt
        | Opcode::CmpEq
        | Opcode::Abs
        | Opcode::Sqrt
        | Opcode::Floor
        | Opcode::Ceil
        | Opcode::Ln
        | Opcode::Exp
        | Opcode::FilterCompact
        | Opcode::ReduceSum
        | Opcode::ReduceMax
        | Opcode::ReduceMin
        | Opcode::MaskAnd
        | Opcode::MaskOr
        | Opcode::Fma
        | Opcode::MaskNot
        | Opcode::BitAnd
        | Opcode::BitOr
        | Opcode::BitXor
        | Opcode::Shl
        | Opcode::ShrU
        | Opcode::ShrS
        | Opcode::CmpLtU => true,
        // IEEE-754 float division never traps; integer division traps on div-by-zero / MIN / -1.
        Opcode::Div => node_elems.get(idx).copied() == Some(ElemType::F64),
        // Float-to-integer `Cast` can trap with exit 73 on NaN/Inf/out-of-range;
        // casts targeting F64 or originating from a semantically non-F64 scalar never trap.
        Opcode::Cast => {
            frame.type_lane.elem == ElemType::F64
                || node_elems
                    .get(frame.in_a as usize)
                    .copied()
                    .is_some_and(|src_elem| src_elem != ElemType::F64)
        }
        Opcode::Rem
        | Opcode::ArenaInput
        | Opcode::ArenaSlice
        | Opcode::ArenaMutate
        | Opcode::LocalSet
        | Opcode::ConstDataLen
        | Opcode::ConstDataLoad
        | Opcode::Gather
        | Opcode::RingEnqueue
        | Opcode::AssertContract
        | Opcode::Block
        | Opcode::Loop
        | Opcode::If
        | Opcode::Else
        | Opcode::End
        | Opcode::Br
        | Opcode::BrIf
        | Opcode::Func
        | Opcode::Return
        | Opcode::Call
        | Opcode::CallArg
        | Opcode::BrTable
        | Opcode::CallIndirect
        | Opcode::RegionNew
        | Opcode::RegionGrow
        | Opcode::RegionLen
        | Opcode::RegionLoad
        | Opcode::RegionStore
        | Opcode::RegionFree
        | Opcode::RegionLease
        | Opcode::RegionEndLease
        | Opcode::RegionMove
        | Opcode::RegionDrop
        | Opcode::RegionColumn
        | Opcode::RegionColumnStore
        | Opcode::SysArgc
        | Opcode::SysArgv
        | Opcode::SysOpenAt
        | Opcode::SysRead
        | Opcode::SysWrite
        | Opcode::SysClose
        | Opcode::SysStat
        | Opcode::SysClockGettime
        | Opcode::SysExit
        | Opcode::SysSocket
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
        | Opcode::ChanSend
        | Opcode::ChanTrySend
        | Opcode::ChanRecv
        | Opcode::ChanTryRecv
        | Opcode::ChanRecvVal
        | Opcode::ChanClose
        | Opcode::SysEventfd
        | Opcode::ChanBindEventfd
        | Opcode::TaskSpawn
        | Opcode::TaskJoin
        | Opcode::TaskSelf
        | Opcode::SysCpuCount
        | Opcode::FfiBuf
        | Opcode::FfiCall => false,
    }
}

/// Invokes `visit(operand_node_idx)` for every SSA node operand referenced by `unit_nodes[idx]`.
///
/// Exhaustive over all 105 [`Opcode`] variants so packed `u16` pairs, sentinels (`0xFFFF`),
/// `CallArg` next-opcode dispatch, and scalar-vs-region channel sends are handled identically
/// to [`crate::verifier`].
fn for_each_ssa_operand(
    unit_nodes: &[NodeFrame],
    idx: usize,
    chan_is_scalar: &[bool; MAX_CHAN_SLOTS],
    mut visit: impl FnMut(u32),
) {
    let Some(&frame) = unit_nodes.get(idx) else {
        return;
    };
    let sentinel = u32::from(CALL_ARG_SENTINEL);
    match frame.opcode {
        Opcode::ConstF64
        | Opcode::ConstI64
        | Opcode::ArenaInput
        | Opcode::LocalGet
        | Opcode::ConstDataLen
        | Opcode::Block
        | Opcode::Loop
        | Opcode::Br
        | Opcode::RegionLen
        | Opcode::RegionFree
        | Opcode::RegionLease
        | Opcode::RegionEndLease
        | Opcode::RegionMove
        | Opcode::RegionDrop
        | Opcode::Func
        | Opcode::SysArgc
        | Opcode::ChanRecv
        | Opcode::ChanTryRecv
        | Opcode::ChanRecvVal
        | Opcode::ChanClose
        | Opcode::TaskSelf
        | Opcode::SysCpuCount => {}
        Opcode::Fma => {
            let (b, c) = frame.decode_fma_bc();
            visit(frame.in_a);
            visit(b);
            visit(c);
        }
        Opcode::RegionStore => {
            let (idx_node, val_node) = frame.decode_u16_pair();
            visit(idx_node);
            visit(val_node);
        }
        Opcode::RegionColumn => {
            if frame.in_b != sentinel {
                visit(frame.in_b);
            }
        }
        Opcode::RegionColumnStore => {
            let (_slot, len_raw) = frame.decode_in_a_u16_pair();
            if len_raw != sentinel {
                visit(len_raw);
            }
            visit(frame.in_b);
        }
        Opcode::Call | Opcode::TaskSpawn => {
            let (arg0, arg1) = frame.decode_u16_pair();
            if arg0 != sentinel {
                visit(arg0);
            }
            if arg1 != sentinel {
                visit(arg1);
            }
        }
        Opcode::CallIndirect => {
            let (_table, idx_node) = frame.decode_in_a_u16_pair();
            let (arg0, arg1) = frame.decode_u16_pair();
            visit(idx_node);
            if arg0 != sentinel {
                visit(arg0);
            }
            if arg1 != sentinel {
                visit(arg1);
            }
        }
        Opcode::CallArg => {
            if frame.proof_idx == 1 {
                let (a3, a4) = frame.decode_in_a_u16_pair();
                let (a5, a6) = frame.decode_u16_pair();
                for r in [a3, a4, a5, a6] {
                    if r != sentinel {
                        visit(r);
                    }
                }
            } else {
                match unit_nodes.get(idx + 1).map(|f| f.opcode) {
                    Some(Opcode::SysOpenAt) => {
                        let (a, b) = frame.decode_in_a_u16_pair();
                        let (c, d) = frame.decode_u16_pair();
                        for r in [a, b, c, d] {
                            visit(r);
                        }
                    }
                    Some(Opcode::SysStat) => {
                        let (a, b) = frame.decode_in_a_u16_pair();
                        for r in [a, b, frame.in_b] {
                            if r != sentinel {
                                visit(r);
                            }
                        }
                    }
                    Some(Opcode::SysSendTo | Opcode::SysRecvFrom) => {
                        let (_addr_slot, addr_off) = frame.decode_in_a_u16_pair();
                        if addr_off != sentinel {
                            visit(addr_off);
                        }
                        if frame.in_b != sentinel {
                            visit(frame.in_b);
                        }
                    }
                    _ => {
                        if frame.in_a != sentinel {
                            visit(frame.in_a);
                        }
                        if frame.in_b != sentinel {
                            visit(frame.in_b);
                        }
                    }
                }
            }
        }
        Opcode::FfiBuf => {
            let (off_node, len_node) = frame.decode_u16_pair();
            visit(off_node);
            visit(len_node);
        }
        Opcode::FfiCall => {
            let (_ffi_id, arg0) = frame.decode_in_a_u16_pair();
            let (arg1, arg2) = frame.decode_u16_pair();
            for r in [arg0, arg1, arg2] {
                if r != sentinel {
                    visit(r);
                }
            }
        }
        Opcode::SysArgv
        | Opcode::SysRead
        | Opcode::SysWrite
        | Opcode::SysBind
        | Opcode::SysConnect
        | Opcode::SysGetsockname
        | Opcode::SysSendTo
        | Opcode::SysRecvFrom => {
            let (n_a, _slot) = frame.decode_in_a_u16_pair();
            let (n_c, n_d) = frame.decode_u16_pair();
            visit(n_a);
            visit(n_c);
            visit(n_d);
        }
        Opcode::SysSocket | Opcode::SysSetsockopt | Opcode::SysEpollCtl => {
            let (n_a, n_b) = frame.decode_in_a_u16_pair();
            visit(n_a);
            visit(n_b);
            visit(frame.in_b);
        }
        Opcode::SysAccept => {
            let (fd_node, _addr_slot) = frame.decode_in_a_u16_pair();
            let (addr_off, flags_node) = frame.decode_u16_pair();
            visit(fd_node);
            if addr_off != sentinel {
                visit(addr_off);
            }
            visit(flags_node);
        }
        Opcode::SysEpollWait => {
            let (epfd_node, _out_slot) = frame.decode_in_a_u16_pair();
            visit(epfd_node);
            visit(frame.in_b);
        }
        Opcode::SysStat => {
            let (fd_node, _path_slot) = frame.decode_in_a_u16_pair();
            let (_out_slot, out_off) = frame.decode_u16_pair();
            visit(fd_node);
            visit(out_off);
        }
        Opcode::Return => {
            if frame.in_a != 0 {
                visit(frame.in_a);
            }
        }
        Opcode::ArenaMutate
        | Opcode::LocalSet
        | Opcode::ConstDataLoad
        | Opcode::RegionNew
        | Opcode::RegionGrow
        | Opcode::RegionLoad
        | Opcode::ChanBindEventfd => {
            visit(frame.in_b);
        }
        Opcode::ChanSend | Opcode::ChanTrySend => {
            let is_scalar = chan_is_scalar
                .get(frame.in_a as usize)
                .copied()
                .unwrap_or(false);
            if is_scalar {
                visit(frame.in_b);
            }
        }
        Opcode::ArenaSlice
        | Opcode::Abs
        | Opcode::Sqrt
        | Opcode::Floor
        | Opcode::Ceil
        | Opcode::Ln
        | Opcode::Exp
        | Opcode::ReduceSum
        | Opcode::ReduceMax
        | Opcode::ReduceMin
        | Opcode::MaskNot
        | Opcode::Cast
        | Opcode::RingEnqueue
        | Opcode::AssertContract
        | Opcode::If
        | Opcode::BrIf
        | Opcode::BrTable
        | Opcode::SysOpenAt
        | Opcode::SysClose
        | Opcode::SysClockGettime
        | Opcode::SysExit
        | Opcode::SysEpollCreate
        | Opcode::TaskJoin => {
            visit(frame.in_a);
        }
        Opcode::Else | Opcode::End => {
            if frame.in_b != 0 {
                visit(frame.in_a);
            }
        }
        Opcode::Add
        | Opcode::Sub
        | Opcode::Mul
        | Opcode::Div
        | Opcode::CmpGt
        | Opcode::SelectZero
        | Opcode::Min
        | Opcode::Max
        | Opcode::CmpLt
        | Opcode::CmpEq
        | Opcode::FilterCompact
        | Opcode::Gather
        | Opcode::MaskAnd
        | Opcode::MaskOr
        | Opcode::BitAnd
        | Opcode::BitOr
        | Opcode::BitXor
        | Opcode::Shl
        | Opcode::ShrU
        | Opcode::Rem
        | Opcode::ShrS
        | Opcode::CmpLtU
        | Opcode::SysListen
        | Opcode::SysEventfd => {
            visit(frame.in_a);
            visit(frame.in_b);
        }
    }
}

#[inline]
fn map_u32(old_to_new: &[u32], old_idx: u32, node_idx: usize) -> Result<u32, OptimizeError> {
    let new_idx = old_to_new
        .get(old_idx as usize)
        .copied()
        .unwrap_or(u32::MAX);
    if new_idx == u32::MAX {
        return Err(OptimizeError::OperandIndexOverflow {
            node_idx,
            reason: "remapped SSA operand points to eliminated node",
        });
    }
    Ok(new_idx)
}

#[inline]
fn map_u16(old_to_new: &[u32], old_idx: u32, node_idx: usize) -> Result<u16, OptimizeError> {
    let mapped = map_u32(old_to_new, old_idx, node_idx)?;
    if mapped >= u32::from(CALL_ARG_SENTINEL) {
        return Err(OptimizeError::OperandIndexOverflow {
            node_idx,
            reason: "remapped packed 16-bit SSA operand reached 0xFFFF sentinel",
        });
    }
    u16::try_from(mapped).map_err(|_e| OptimizeError::OperandIndexOverflow {
        node_idx,
        reason: "remapped packed 16-bit SSA operand exceeds u16::MAX",
    })
}

#[inline]
fn map_u16_or_sentinel(
    old_to_new: &[u32],
    raw: u32,
    node_idx: usize,
) -> Result<u16, OptimizeError> {
    if raw == u32::from(CALL_ARG_SENTINEL) {
        Ok(CALL_ARG_SENTINEL)
    } else {
        map_u16(old_to_new, raw, node_idx)
    }
}

#[inline]
fn map_u32_or_sentinel(
    old_to_new: &[u32],
    raw: u32,
    node_idx: usize,
) -> Result<u32, OptimizeError> {
    if raw == u32::from(CALL_ARG_SENTINEL) {
        Ok(u32::from(CALL_ARG_SENTINEL))
    } else {
        map_u32(old_to_new, raw, node_idx)
    }
}

/// Remaps every SSA node operand in `frame` through `old_to_new`.
///
/// `next_opcode` is the opcode of the immediately following instruction in the stream (used to
/// disambiguate `Opcode::CallArg` operand packing).
fn remap_frame_operands(
    mut frame: NodeFrame,
    next_opcode: Option<Opcode>,
    old_to_new: &[u32],
    chan_is_scalar: &[bool; MAX_CHAN_SLOTS],
    node_idx: usize,
) -> Result<NodeFrame, OptimizeError> {
    let sentinel = u32::from(CALL_ARG_SENTINEL);
    match frame.opcode {
        Opcode::ConstF64
        | Opcode::ConstI64
        | Opcode::ArenaInput
        | Opcode::LocalGet
        | Opcode::ConstDataLen
        | Opcode::Block
        | Opcode::Loop
        | Opcode::Br
        | Opcode::RegionLen
        | Opcode::RegionFree
        | Opcode::RegionLease
        | Opcode::RegionEndLease
        | Opcode::RegionMove
        | Opcode::RegionDrop
        | Opcode::Func
        | Opcode::SysArgc
        | Opcode::ChanRecv
        | Opcode::ChanTryRecv
        | Opcode::ChanRecvVal
        | Opcode::ChanClose
        | Opcode::TaskSelf
        | Opcode::SysCpuCount => {}
        Opcode::Fma => {
            let (b, c) = frame.decode_fma_bc();
            frame.in_a = map_u32(old_to_new, frame.in_a, node_idx)?;
            let nb = map_u16(old_to_new, b, node_idx)?;
            let nc = map_u16(old_to_new, c, node_idx)?;
            frame.in_b = NodeFrame::encode_fma_bc(nb, nc);
        }
        Opcode::RegionStore => {
            let (idx_node, val_node) = frame.decode_u16_pair();
            let ni = map_u16(old_to_new, idx_node, node_idx)?;
            let nv = map_u16(old_to_new, val_node, node_idx)?;
            frame.in_b = NodeFrame::encode_u16_pair(ni, nv);
        }
        Opcode::RegionColumn => {
            if frame.in_b != sentinel {
                frame.in_b = map_u32(old_to_new, frame.in_b, node_idx)?;
            }
        }
        Opcode::RegionColumnStore => {
            let (slot, len_raw) = frame.decode_in_a_u16_pair();
            let slot_u16 =
                u16::try_from(slot).map_err(|_e| OptimizeError::OperandIndexOverflow {
                    node_idx,
                    reason: "RegionColumnStore slot exceeds u16::MAX",
                })?;
            let nlen = map_u16_or_sentinel(old_to_new, len_raw, node_idx)?;
            frame.in_a = NodeFrame::encode_u16_pair(slot_u16, nlen);
            frame.in_b = map_u32(old_to_new, frame.in_b, node_idx)?;
        }
        Opcode::Call | Opcode::TaskSpawn => {
            let (arg0, arg1) = frame.decode_u16_pair();
            let na0 = map_u16_or_sentinel(old_to_new, arg0, node_idx)?;
            let na1 = map_u16_or_sentinel(old_to_new, arg1, node_idx)?;
            frame.in_b = NodeFrame::encode_u16_pair(na0, na1);
        }
        Opcode::CallIndirect => {
            let (table_id, idx_node) = frame.decode_in_a_u16_pair();
            let tid_u16 =
                u16::try_from(table_id).map_err(|_e| OptimizeError::OperandIndexOverflow {
                    node_idx,
                    reason: "CallIndirect table_id exceeds u16::MAX",
                })?;
            let nidx = map_u16(old_to_new, idx_node, node_idx)?;
            frame.in_a = NodeFrame::encode_u16_pair(tid_u16, nidx);
            let (arg0, arg1) = frame.decode_u16_pair();
            let na0 = map_u16_or_sentinel(old_to_new, arg0, node_idx)?;
            let na1 = map_u16_or_sentinel(old_to_new, arg1, node_idx)?;
            frame.in_b = NodeFrame::encode_u16_pair(na0, na1);
        }
        Opcode::CallArg => {
            if frame.proof_idx == 1 {
                let (a3, a4) = frame.decode_in_a_u16_pair();
                let (a5, a6) = frame.decode_u16_pair();
                let na3 = map_u16_or_sentinel(old_to_new, a3, node_idx)?;
                let na4 = map_u16_or_sentinel(old_to_new, a4, node_idx)?;
                let na5 = map_u16_or_sentinel(old_to_new, a5, node_idx)?;
                let na6 = map_u16_or_sentinel(old_to_new, a6, node_idx)?;
                frame.in_a = NodeFrame::encode_u16_pair(na3, na4);
                frame.in_b = NodeFrame::encode_u16_pair(na5, na6);
            } else {
                match next_opcode {
                    Some(Opcode::SysOpenAt) => {
                        let (a, b) = frame.decode_in_a_u16_pair();
                        let (c, d) = frame.decode_u16_pair();
                        let na = map_u16(old_to_new, a, node_idx)?;
                        let nb = map_u16(old_to_new, b, node_idx)?;
                        let nc = map_u16(old_to_new, c, node_idx)?;
                        let nd = map_u16(old_to_new, d, node_idx)?;
                        frame.in_a = NodeFrame::encode_u16_pair(na, nb);
                        frame.in_b = NodeFrame::encode_u16_pair(nc, nd);
                    }
                    Some(Opcode::SysStat) => {
                        let (a, b) = frame.decode_in_a_u16_pair();
                        let na = map_u16_or_sentinel(old_to_new, a, node_idx)?;
                        let nb = map_u16_or_sentinel(old_to_new, b, node_idx)?;
                        frame.in_a = NodeFrame::encode_u16_pair(na, nb);
                        frame.in_b = map_u32_or_sentinel(old_to_new, frame.in_b, node_idx)?;
                    }
                    Some(Opcode::SysSendTo | Opcode::SysRecvFrom) => {
                        let (addr_slot, addr_off) = frame.decode_in_a_u16_pair();
                        let slot_u16 = u16::try_from(addr_slot).map_err(|_e| {
                            OptimizeError::OperandIndexOverflow {
                                node_idx,
                                reason: "CallArg addr_slot exceeds u16::MAX",
                            }
                        })?;
                        let noff = map_u16_or_sentinel(old_to_new, addr_off, node_idx)?;
                        frame.in_a = NodeFrame::encode_u16_pair(slot_u16, noff);
                        frame.in_b = map_u32_or_sentinel(old_to_new, frame.in_b, node_idx)?;
                    }
                    _ => {
                        frame.in_a = map_u32_or_sentinel(old_to_new, frame.in_a, node_idx)?;
                        frame.in_b = map_u32_or_sentinel(old_to_new, frame.in_b, node_idx)?;
                    }
                }
            }
        }
        Opcode::FfiBuf => {
            let (off_node, len_node) = frame.decode_u16_pair();
            let no = map_u16(old_to_new, off_node, node_idx)?;
            let nl = map_u16(old_to_new, len_node, node_idx)?;
            frame.in_b = NodeFrame::encode_u16_pair(no, nl);
        }
        Opcode::FfiCall => {
            let (ffi_id, arg0) = frame.decode_in_a_u16_pair();
            let fid_u16 =
                u16::try_from(ffi_id).map_err(|_e| OptimizeError::OperandIndexOverflow {
                    node_idx,
                    reason: "FfiCall ffi_id exceeds u16::MAX",
                })?;
            let na0 = map_u16_or_sentinel(old_to_new, arg0, node_idx)?;
            frame.in_a = NodeFrame::encode_u16_pair(fid_u16, na0);
            let (arg1, arg2) = frame.decode_u16_pair();
            let na1 = map_u16_or_sentinel(old_to_new, arg1, node_idx)?;
            let na2 = map_u16_or_sentinel(old_to_new, arg2, node_idx)?;
            frame.in_b = NodeFrame::encode_u16_pair(na1, na2);
        }
        Opcode::SysArgv
        | Opcode::SysRead
        | Opcode::SysWrite
        | Opcode::SysBind
        | Opcode::SysConnect
        | Opcode::SysGetsockname
        | Opcode::SysSendTo
        | Opcode::SysRecvFrom => {
            let (n_a, slot) = frame.decode_in_a_u16_pair();
            let slot_u16 =
                u16::try_from(slot).map_err(|_e| OptimizeError::OperandIndexOverflow {
                    node_idx,
                    reason: "Sys opcode slot exceeds u16::MAX",
                })?;
            let na = map_u16(old_to_new, n_a, node_idx)?;
            frame.in_a = NodeFrame::encode_u16_pair(na, slot_u16);
            let (n_c, n_d) = frame.decode_u16_pair();
            let nc = map_u16(old_to_new, n_c, node_idx)?;
            let nd = map_u16(old_to_new, n_d, node_idx)?;
            frame.in_b = NodeFrame::encode_u16_pair(nc, nd);
        }
        Opcode::SysSocket | Opcode::SysSetsockopt | Opcode::SysEpollCtl => {
            let (n_a, n_b) = frame.decode_in_a_u16_pair();
            let na = map_u16(old_to_new, n_a, node_idx)?;
            let nb = map_u16(old_to_new, n_b, node_idx)?;
            frame.in_a = NodeFrame::encode_u16_pair(na, nb);
            frame.in_b = map_u32(old_to_new, frame.in_b, node_idx)?;
        }
        Opcode::SysAccept => {
            let (fd_node, addr_slot) = frame.decode_in_a_u16_pair();
            let slot_u16 =
                u16::try_from(addr_slot).map_err(|_e| OptimizeError::OperandIndexOverflow {
                    node_idx,
                    reason: "SysAccept addr_slot exceeds u16::MAX",
                })?;
            let nfd = map_u16(old_to_new, fd_node, node_idx)?;
            frame.in_a = NodeFrame::encode_u16_pair(nfd, slot_u16);
            let (addr_off, flags_node) = frame.decode_u16_pair();
            let noff = map_u16_or_sentinel(old_to_new, addr_off, node_idx)?;
            let nflags = map_u16(old_to_new, flags_node, node_idx)?;
            frame.in_b = NodeFrame::encode_u16_pair(noff, nflags);
        }
        Opcode::SysEpollWait => {
            let (epfd_node, out_slot) = frame.decode_in_a_u16_pair();
            let slot_u16 =
                u16::try_from(out_slot).map_err(|_e| OptimizeError::OperandIndexOverflow {
                    node_idx,
                    reason: "SysEpollWait out_slot exceeds u16::MAX",
                })?;
            let nep = map_u16(old_to_new, epfd_node, node_idx)?;
            frame.in_a = NodeFrame::encode_u16_pair(nep, slot_u16);
            frame.in_b = map_u32(old_to_new, frame.in_b, node_idx)?;
        }
        Opcode::SysStat => {
            let (fd_node, path_slot) = frame.decode_in_a_u16_pair();
            let pslot_u16 =
                u16::try_from(path_slot).map_err(|_e| OptimizeError::OperandIndexOverflow {
                    node_idx,
                    reason: "SysStat path_slot exceeds u16::MAX",
                })?;
            let nfd = map_u16(old_to_new, fd_node, node_idx)?;
            frame.in_a = NodeFrame::encode_u16_pair(nfd, pslot_u16);
            let (out_slot, out_off) = frame.decode_u16_pair();
            let oslot_u16 =
                u16::try_from(out_slot).map_err(|_e| OptimizeError::OperandIndexOverflow {
                    node_idx,
                    reason: "SysStat out_slot exceeds u16::MAX",
                })?;
            let noff = map_u16(old_to_new, out_off, node_idx)?;
            frame.in_b = NodeFrame::encode_u16_pair(oslot_u16, noff);
        }
        Opcode::Return => {
            if frame.in_a != 0 {
                frame.in_a = map_u32(old_to_new, frame.in_a, node_idx)?;
            }
        }
        Opcode::ArenaMutate
        | Opcode::LocalSet
        | Opcode::ConstDataLoad
        | Opcode::RegionNew
        | Opcode::RegionGrow
        | Opcode::RegionLoad
        | Opcode::ChanBindEventfd => {
            frame.in_b = map_u32(old_to_new, frame.in_b, node_idx)?;
        }
        Opcode::ChanSend | Opcode::ChanTrySend => {
            let is_scalar = chan_is_scalar
                .get(frame.in_a as usize)
                .copied()
                .unwrap_or(false);
            if is_scalar {
                frame.in_b = map_u32(old_to_new, frame.in_b, node_idx)?;
            }
        }
        Opcode::ArenaSlice
        | Opcode::Abs
        | Opcode::Sqrt
        | Opcode::Floor
        | Opcode::Ceil
        | Opcode::Ln
        | Opcode::Exp
        | Opcode::ReduceSum
        | Opcode::ReduceMax
        | Opcode::ReduceMin
        | Opcode::MaskNot
        | Opcode::Cast
        | Opcode::RingEnqueue
        | Opcode::AssertContract
        | Opcode::If
        | Opcode::BrIf
        | Opcode::BrTable
        | Opcode::SysOpenAt
        | Opcode::SysClose
        | Opcode::SysClockGettime
        | Opcode::SysExit
        | Opcode::SysEpollCreate
        | Opcode::TaskJoin => {
            frame.in_a = map_u32(old_to_new, frame.in_a, node_idx)?;
        }
        Opcode::Else | Opcode::End => {
            if frame.in_b != 0 {
                frame.in_a = map_u32(old_to_new, frame.in_a, node_idx)?;
            }
        }
        Opcode::Add
        | Opcode::Sub
        | Opcode::Mul
        | Opcode::Div
        | Opcode::CmpGt
        | Opcode::SelectZero
        | Opcode::Min
        | Opcode::Max
        | Opcode::CmpLt
        | Opcode::CmpEq
        | Opcode::FilterCompact
        | Opcode::Gather
        | Opcode::MaskAnd
        | Opcode::MaskOr
        | Opcode::BitAnd
        | Opcode::BitOr
        | Opcode::BitXor
        | Opcode::Shl
        | Opcode::ShrU
        | Opcode::Rem
        | Opcode::ShrS
        | Opcode::CmpLtU
        | Opcode::SysListen
        | Opcode::SysEventfd => {
            frame.in_a = map_u32(old_to_new, frame.in_a, node_idx)?;
            frame.in_b = map_u32(old_to_new, frame.in_b, node_idx)?;
        }
    }
    Ok(frame)
}

#[derive(Debug, Default)]
struct UnitOptStats {
    pooled_constants: usize,
    eliminated_dead_nodes: usize,
    sunk_branch_cmps: usize,
}

struct UnitOptCtx<'a> {
    arenas: &'a [ArenaDescriptor],
    chan_is_scalar: &'a [bool; MAX_CHAN_SLOTS],
}

/// Runs backward bitset liveness DCE + constant pooling + basic-block `Cmp*` sinking on a single
/// SSA unit (`Func .. End` when `is_func_unit == true`, or top-level program when `false`).
///
/// Writes optimized frames into `out_nodes` (starting at `out_nodes.len()`), populates
/// `unit_old_to_new` with global new node indices, and returns [`UnitOptStats`].
#[expect(
    clippy::too_many_lines,
    reason = "single-pass O(N) DCE + constant pooling + branch-cmp sinking pipeline over one SSA unit"
)]
fn optimize_ssa_unit(
    unit: &[NodeFrame],
    ctx: &UnitOptCtx<'_>,
    is_func_unit: bool,
    root_output_node: Option<usize>,
    scratch: &mut UnitOptScratch,
    out_nodes: &mut Vec<NodeFrame>,
    unit_old_to_new: &mut [u32],
) -> Result<UnitOptStats, OptimizeError> {
    let arenas = ctx.arenas;
    let chan_is_scalar = ctx.chan_is_scalar;
    let n = unit.len();
    if n == 0 {
        return Ok(UnitOptStats::default());
    }

    let new_base =
        u32::try_from(out_nodes.len()).map_err(|_e| OptimizeError::OperandIndexOverflow {
            node_idx: out_nodes.len(),
            reason: "optimized program node count exceeds u32::MAX",
        })?;

    // =========================================================================
    // Pass 0: O(N) Semantic Element-Type Inference (for exact trap-preserving DCE)
    // =========================================================================
    infer_unit_elems(unit, arenas, &mut scratch.node_elems);

    // =========================================================================
    // Pass 1: O(N) Backward Bitset Liveness (Dead-Code Elimination)
    // =========================================================================
    scratch.live.clear();
    scratch.live.resize(n, false);
    if let Some(root) = root_output_node {
        if let Some(slot) = scratch.live.get_mut(root) {
            *slot = true;
        }
    }
    for (idx, &frame) in unit.iter().enumerate() {
        if !is_dce_eligible(frame, idx, &scratch.node_elems) {
            if let Some(slot) = scratch.live.get_mut(idx) {
                *slot = true;
            }
        }
    }
    for idx in (0..n).rev() {
        if !scratch.live.get(idx).copied().unwrap_or(false) {
            continue;
        }
        for_each_ssa_operand(unit, idx, chan_is_scalar, |op| {
            if let Some(slot) = scratch.live.get_mut(op as usize) {
                *slot = true;
            }
        });
    }

    let mut eliminated_dead_nodes = 0usize;
    for &is_live in &scratch.live {
        if !is_live {
            eliminated_dead_nodes = eliminated_dead_nodes.saturating_add(1);
        }
    }

    // =========================================================================
    // Pass 2: O(N) Constant Pooling (`ConstI64` + bit-identical `ConstF64`)
    // =========================================================================
    scratch.const_map.clear();
    scratch.const_entries.clear();
    let mut ctrl_depth: usize = 0;

    for (idx, &frame) in unit.iter().enumerate() {
        let is_live = scratch.live.get(idx).copied().unwrap_or(false);
        if is_live {
            if let Some(key) = ConstPoolKey::from_frame(frame) {
                if let Some(&entry_idx) = scratch.const_map.get(&key) {
                    if let Some(entry) = scratch.const_entries.get_mut(entry_idx) {
                        entry.count = entry.count.saturating_add(1);
                    }
                } else {
                    let entry_idx = scratch.const_entries.len();
                    scratch.const_entries.push(ConstPoolEntry {
                        count: 1,
                        frame,
                        first_depth: ctrl_depth,
                        canonical_idx: u32::MAX,
                        seen_first: false,
                    });
                    scratch.const_map.insert(key, entry_idx);
                }
            }
        }
        match frame.opcode {
            Opcode::Block | Opcode::Loop | Opcode::If => {
                ctrl_depth = ctrl_depth.saturating_add(1);
            }
            Opcode::End => {
                ctrl_depth = ctrl_depth.saturating_sub(1);
            }
            _ => {}
        }
    }

    scratch.stage2_nodes.clear();
    scratch
        .stage2_nodes
        .reserve(n.saturating_sub(eliminated_dead_nodes));
    scratch.map1.clear();
    scratch.map1.resize(n, u32::MAX);
    let mut pooled_constants: usize = 0;

    if is_func_unit {
        // Node 0 is `Func` header.
        if let Some(&func_hdr) = unit.first() {
            scratch.stage2_nodes.push(func_hdr);
            if let Some(slot) = scratch.map1.first_mut() {
                *slot = 0;
            }
        }
    }
    // Guard against shifting packed 16-bit SSA operands across `0xFFFF` in huge functions
    // approaching the 65,535-node ceiling: only hoist duplicate constants to unit entry when
    // `n + hoist_count <= 65_000`. Otherwise pool only depth-0 duplicates in place (which never
    // increases any node index).
    let hoist_count = scratch
        .const_entries
        .iter()
        .filter(|e| e.count >= 2 && (is_func_unit || e.first_depth > 0))
        .count();
    let allow_hoist = n.saturating_add(hoist_count) <= 65_000;
    if allow_hoist {
        // Emit hoisted duplicate constants immediately after `Func` (or at index `0..P` for non-Func).
        for entry in &mut scratch.const_entries {
            if entry.count >= 2 && (is_func_unit || entry.first_depth > 0) {
                let new_idx = u32::try_from(scratch.stage2_nodes.len()).map_err(|_e| {
                    OptimizeError::OperandIndexOverflow {
                        node_idx: out_nodes.len(),
                        reason: "optimized function node count exceeds u32::MAX",
                    }
                })?;
                scratch.stage2_nodes.push(entry.frame);
                entry.canonical_idx = new_idx;
            }
        }
    }

    let start_i = usize::from(is_func_unit);
    for idx in start_i..n {
        if !scratch.live.get(idx).copied().unwrap_or(false) {
            continue;
        }
        let Some(&frame) = unit.get(idx) else {
            continue;
        };
        if let Some(key) = ConstPoolKey::from_frame(frame) {
            if let Some(&entry_idx) = scratch.const_map.get(&key) {
                if let Some(entry) = scratch.const_entries.get_mut(entry_idx) {
                    if entry.count >= 2 {
                        if entry.canonical_idx != u32::MAX {
                            if let Some(slot) = scratch.map1.get_mut(idx) {
                                *slot = entry.canonical_idx;
                            }
                            if entry.seen_first {
                                pooled_constants = pooled_constants.saturating_add(1);
                            } else {
                                entry.seen_first = true;
                            }
                            continue;
                        }
                        if entry.first_depth == 0 {
                            // Depth-0 duplicate: keep canonical copy at its first occurrence.
                            let new_idx =
                                u32::try_from(scratch.stage2_nodes.len()).map_err(|_e| {
                                    OptimizeError::OperandIndexOverflow {
                                        node_idx: idx,
                                        reason: "optimized node count exceeds u32::MAX",
                                    }
                                })?;
                            entry.canonical_idx = new_idx;
                            entry.seen_first = true;
                            scratch.stage2_nodes.push(frame);
                            if let Some(slot) = scratch.map1.get_mut(idx) {
                                *slot = new_idx;
                            }
                            continue;
                        }
                    }
                }
            }
        }
        let new_idx = u32::try_from(scratch.stage2_nodes.len()).map_err(|_e| {
            OptimizeError::OperandIndexOverflow {
                node_idx: idx,
                reason: "optimized node count exceeds u32::MAX",
            }
        })?;
        scratch.stage2_nodes.push(frame);
        if let Some(slot) = scratch.map1.get_mut(idx) {
            *slot = new_idx;
        }
    }

    // Remap SSA operands in `stage2_nodes` using `map1` (note: CallArg next-opcode is preserved
    // in `stage2_nodes` because CallArg and its consumer are never dead or hoisted).
    let s2_len = scratch.stage2_nodes.len();
    for i in 0..s2_len {
        let next_op = scratch.stage2_nodes.get(i + 1).map(|f| f.opcode);
        if let Some(&frame) = scratch.stage2_nodes.get(i) {
            let remapped = remap_frame_operands(frame, next_op, &scratch.map1, chan_is_scalar, i)?;
            if let Some(slot) = scratch.stage2_nodes.get_mut(i) {
                *slot = remapped;
            }
        }
    }

    // =========================================================================
    // Pass 3: O(N) Basic-Block `Cmp*` / `MaskNot(Cmp*)` Sinking to `If`/`BrIf`
    // =========================================================================
    scratch.use_count.clear();
    scratch.use_count.resize(s2_len, 0);
    if let Some(orig_root) = root_output_node {
        if let Some(&mapped_root) = scratch.map1.get(orig_root) {
            if let Some(cnt) = scratch.use_count.get_mut(mapped_root as usize) {
                *cnt = cnt.saturating_add(1);
            }
        }
    }
    for i in 0..s2_len {
        for_each_ssa_operand(&scratch.stage2_nodes, i, chan_is_scalar, |op| {
            if let Some(cnt) = scratch.use_count.get_mut(op as usize) {
                *cnt = cnt.saturating_add(1);
            }
        });
    }

    // Identify disjoint basic-block sink windows `[start..branch_idx)`.
    scratch.order.clear();
    scratch.order.extend(0..s2_len);
    let mut sunk_branch_cmps: usize = 0;

    let is_pure_sink_intervening = |f: NodeFrame| -> bool {
        f.token_op == TokenOp::PURE
            && f.proof_idx == 0
            && matches!(
                f.opcode,
                Opcode::ConstI64 | Opcode::ConstF64 | Opcode::LocalGet
            )
    };
    let is_cmp_op = |op: Opcode| -> bool {
        matches!(
            op,
            Opcode::CmpGt | Opcode::CmpLt | Opcode::CmpEq | Opcode::CmpLtU
        )
    };

    for idx in 0..s2_len {
        let Some(&bf) = scratch.stage2_nodes.get(idx) else {
            continue;
        };
        if !matches!(bf.opcode, Opcode::If | Opcode::BrIf) {
            continue;
        }
        let cond_idx = bf.in_a as usize;
        if cond_idx >= idx || scratch.use_count.get(cond_idx).copied().unwrap_or(0) != 1 {
            continue;
        }
        let Some(&cf) = scratch.stage2_nodes.get(cond_idx) else {
            continue;
        };

        if is_cmp_op(cf.opcode) && cf.token_op == TokenOp::PURE && cf.proof_idx == 0 {
            if cond_idx + 1 == idx {
                continue; // Already adjacent.
            }
            let all_pure = ((cond_idx + 1)..idx).all(|m| {
                scratch
                    .stage2_nodes
                    .get(m)
                    .copied()
                    .is_some_and(is_pure_sink_intervening)
            });
            if all_pure {
                // Move `cond_idx` to `idx - 1`, shifting `(cond_idx + 1)..idx` down by 1.
                if let Some(slice) = scratch.order.get_mut(cond_idx..idx) {
                    slice.rotate_left(1);
                    sunk_branch_cmps = sunk_branch_cmps.saturating_add(1);
                }
            }
        } else if cf.opcode == Opcode::MaskNot && cf.token_op == TokenOp::PURE && cf.proof_idx == 0
        {
            let cmp_idx = cf.in_a as usize;
            if cmp_idx >= cond_idx || scratch.use_count.get(cmp_idx).copied().unwrap_or(0) != 1 {
                continue;
            }
            let Some(&cmp_f) = scratch.stage2_nodes.get(cmp_idx) else {
                continue;
            };
            if !is_cmp_op(cmp_f.opcode) || cmp_f.token_op != TokenOp::PURE || cmp_f.proof_idx != 0 {
                continue;
            }
            if cmp_idx + 1 == cond_idx && cond_idx + 1 == idx {
                continue; // Already adjacent.
            }
            let all_pure = ((cmp_idx + 1)..idx).all(|m| {
                m == cond_idx
                    || scratch
                        .stage2_nodes
                        .get(m)
                        .copied()
                        .is_some_and(is_pure_sink_intervening)
            });
            if all_pure {
                // Reorder `[cmp_idx..idx)` to: pure intervening nodes, then `cmp_idx`, then `cond_idx`.
                let mut write_pos = cmp_idx;
                for m in (cmp_idx + 1)..idx {
                    if m != cond_idx {
                        if let Some(slot) = scratch.order.get_mut(write_pos) {
                            *slot = m;
                        }
                        write_pos += 1;
                    }
                }
                if let Some(slot) = scratch.order.get_mut(write_pos) {
                    *slot = cmp_idx;
                }
                if let Some(slot) = scratch.order.get_mut(write_pos + 1) {
                    *slot = cond_idx;
                }
                sunk_branch_cmps = sunk_branch_cmps.saturating_add(1);
            }
        }
    }

    if sunk_branch_cmps == 0 {
        for (rel_old, &rel_new) in scratch.map1.iter().enumerate() {
            if rel_new != u32::MAX {
                if let Some(slot) = unit_old_to_new.get_mut(rel_old) {
                    *slot = new_base.saturating_add(rel_new);
                }
            }
        }
        out_nodes.extend_from_slice(&scratch.stage2_nodes);
        return Ok(UnitOptStats {
            pooled_constants,
            eliminated_dead_nodes,
            sunk_branch_cmps: 0,
        });
    }

    // Apply sink permutation and remap operands in O(N).
    scratch.map2.clear();
    scratch.map2.resize(s2_len, u32::MAX);
    scratch.stage3_nodes.clear();
    scratch.stage3_nodes.reserve(s2_len);
    for (new_pos, &s2_idx) in scratch.order.iter().enumerate() {
        let new_u32 = u32::try_from(new_pos).map_err(|_e| OptimizeError::OperandIndexOverflow {
            node_idx: s2_idx,
            reason: "reordered node index exceeds u32::MAX",
        })?;
        if let Some(slot) = scratch.map2.get_mut(s2_idx) {
            *slot = new_u32;
        }
        if let Some(&frame) = scratch.stage2_nodes.get(s2_idx) {
            scratch.stage3_nodes.push(frame);
        }
    }

    for i in 0..scratch.stage3_nodes.len() {
        let next_op = scratch.stage3_nodes.get(i + 1).map(|f| f.opcode);
        if let Some(&frame) = scratch.stage3_nodes.get(i) {
            let remapped = remap_frame_operands(frame, next_op, &scratch.map2, chan_is_scalar, i)?;
            if let Some(slot) = scratch.stage3_nodes.get_mut(i) {
                *slot = remapped;
            }
        }
    }

    // Compose `map1` -> `map2` into `global_old_to_new`.
    scratch.composed.clear();
    scratch.composed.resize(n, u32::MAX);
    for (orig_idx, &s2_idx) in scratch.map1.iter().enumerate() {
        if s2_idx != u32::MAX {
            if let Some(&s3_idx) = scratch.map2.get(s2_idx as usize) {
                if let Some(slot) = scratch.composed.get_mut(orig_idx) {
                    *slot = s3_idx;
                }
            }
        }
    }
    for (rel_old, &rel_new) in scratch.composed.iter().enumerate() {
        if rel_new != u32::MAX {
            if let Some(slot) = unit_old_to_new.get_mut(rel_old) {
                *slot = new_base.saturating_add(rel_new);
            }
        }
    }
    out_nodes.extend_from_slice(&scratch.stage3_nodes);

    Ok(UnitOptStats {
        pooled_constants,
        eliminated_dead_nodes,
        sunk_branch_cmps,
    })
}

fn count_consts(nodes: &[NodeFrame]) -> (usize, usize) {
    let mut ci64 = 0usize;
    let mut cf64 = 0usize;
    for f in nodes {
        match f.opcode {
            Opcode::ConstI64 => ci64 = ci64.saturating_add(1),
            Opcode::ConstF64 => cf64 = cf64.saturating_add(1),
            _ => {}
        }
    }
    (ci64, cf64)
}

/// Optimizes a verified executable, module, or `RLFX` shared-library [`RulProgram`] in $O(N)$ time
/// without introducing any new opcodes.
///
/// # Errors
/// Returns [`OptimizeError::InputVerifyFailed`] if `program` is invalid,
/// [`OptimizeError::OperandIndexOverflow`] if a packed operand cannot be represented, or
/// [`OptimizeError::OutputVerifyFailed`] if the postcondition verification check fails.
pub fn optimize_program(
    program: &RulProgram,
) -> Result<(RulProgram, OptimizeReport), OptimizeError> {
    let t0 = Instant::now();
    // Fail-closed upfront verification BEFORE DCE so dead invalid nodes are never silently stripped.
    let verified_mode = verify_input_program(program)?;
    let (optimized, report, _summary) = optimize_verified_impl(program, verified_mode, t0)?;
    Ok((optimized, report))
}

/// Verifies `program` strictly as an executable ([`verify_program`]), optimizes it in $O(N)$ time,
/// and re-verifies the optimized output as an executable, returning the final [`VerifiedSummary`].
///
/// # Errors
/// Returns [`OptimizeError::InputVerifyFailed`] if `program` fails [`verify_program`],
/// [`OptimizeError::OperandIndexOverflow`] if a packed operand cannot be represented, or
/// [`OptimizeError::OutputVerifyFailed`] if the optimized program fails [`verify_program`].
pub fn optimize_executable_program(
    program: &RulProgram,
) -> Result<(RulProgram, OptimizeReport, VerifiedSummary), OptimizeError> {
    let t0 = Instant::now();
    let _ = verify_program(program).map_err(OptimizeError::InputVerifyFailed)?;
    optimize_verified_impl(program, VerifyMode::Executable, t0)
}

/// Verifies `program` strictly as an `RLFX` shared library ([`verify_shared_library`]), optimizes
/// it in $O(N)$ time, and re-verifies the optimized output as a shared library, returning the
/// final [`VerifiedSummary`].
///
/// # Errors
/// Returns [`OptimizeError::InputVerifyFailed`] if `program` fails [`verify_shared_library`],
/// [`OptimizeError::OperandIndexOverflow`] if a packed operand cannot be represented, or
/// [`OptimizeError::OutputVerifyFailed`] if the optimized program fails [`verify_shared_library`].
pub fn optimize_shared_library_program(
    program: &RulProgram,
) -> Result<(RulProgram, OptimizeReport, VerifiedSummary), OptimizeError> {
    let t0 = Instant::now();
    let _ = verify_shared_library(program).map_err(OptimizeError::InputVerifyFailed)?;
    optimize_verified_impl(program, VerifyMode::SharedLibrary, t0)
}

fn optimize_verified_impl(
    program: &RulProgram,
    verified_mode: VerifyMode,
    t0: Instant,
) -> Result<(RulProgram, OptimizeReport, VerifiedSummary), OptimizeError> {
    let original_nodes = program.nodes.len();
    let (original_const_i64, original_const_f64) = count_consts(&program.nodes);
    let chan_is_scalar = scan_chan_is_scalar(program);
    let unit_ctx = UnitOptCtx {
        arenas: &program.arenas,
        chan_is_scalar: &chan_is_scalar,
    };

    let has_func_nodes = program.nodes.iter().any(|f| f.opcode == Opcode::Func);

    let mut total_pooled = 0usize;
    let mut total_dead = 0usize;
    let mut total_sunk = 0usize;
    let mut scratch = UnitOptScratch::default();

    let (optimized_nodes, optimized_proofs, optimized_output_node) = if has_func_nodes {
        // Partition into top-level `Func ..= End` units and optimize each function independently.
        let mut out_nodes: Vec<NodeFrame> = Vec::with_capacity(original_nodes);
        let mut global_old_to_new: Vec<u32> = vec![u32::MAX; original_nodes];

        let mut i = 0usize;
        while i < original_nodes {
            let Some(&hdr) = program.nodes.get(i) else {
                break;
            };
            if hdr.opcode == Opcode::Func {
                let start = i;
                let mut depth = 1usize;
                i += 1;
                while i < original_nodes && depth > 0 {
                    if let Some(&f) = program.nodes.get(i) {
                        match f.opcode {
                            Opcode::Block | Opcode::Loop | Opcode::If | Opcode::Func => {
                                depth = depth.saturating_add(1);
                            }
                            Opcode::End => {
                                depth = depth.saturating_sub(1);
                            }
                            _ => {}
                        }
                    }
                    i += 1;
                }
                let end_excl = i;
                let unit_slice = program.nodes.get(start..end_excl).unwrap_or(&[]);
                let map_slice = global_old_to_new
                    .get_mut(start..end_excl)
                    .unwrap_or(&mut []);
                let stats = optimize_ssa_unit(
                    unit_slice,
                    &unit_ctx,
                    true,
                    None,
                    &mut scratch,
                    &mut out_nodes,
                    map_slice,
                )?;
                total_pooled = total_pooled.saturating_add(stats.pooled_constants);
                total_dead = total_dead.saturating_add(stats.eliminated_dead_nodes);
                total_sunk = total_sunk.saturating_add(stats.sunk_branch_cmps);
            } else {
                // Defensive pass-through for any unexpected non-Func node.
                let new_idx = u32::try_from(out_nodes.len()).map_err(|_e| {
                    OptimizeError::OperandIndexOverflow {
                        node_idx: i,
                        reason: "optimized program node count exceeds u32::MAX",
                    }
                })?;
                if let Some(slot) = global_old_to_new.get_mut(i) {
                    *slot = new_idx;
                }
                out_nodes.push(hdr);
                i += 1;
            }
        }

        let new_output_node = if original_nodes == 0 {
            program.output_node
        } else {
            global_old_to_new
                .get(program.output_node as usize)
                .copied()
                .filter(|&v| v != u32::MAX)
                .unwrap_or(program.output_node)
        };
        (out_nodes, program.proofs.clone(), new_output_node)
    } else {
        // Non-Func program (columnar arena DAG or top-level scalar structured graph).
        let root_opt = if original_nodes > 0 {
            Some(program.output_node as usize)
        } else {
            None
        };
        let mut opt_nodes: Vec<NodeFrame> = Vec::with_capacity(original_nodes);
        let mut old_to_new: Vec<u32> = vec![u32::MAX; original_nodes];
        let stats = optimize_ssa_unit(
            &program.nodes,
            &unit_ctx,
            false,
            root_opt,
            &mut scratch,
            &mut opt_nodes,
            &mut old_to_new,
        )?;
        total_pooled = stats.pooled_constants;
        total_dead = stats.eliminated_dead_nodes;
        total_sunk = stats.sunk_branch_cmps;

        let new_output_node = if original_nodes == 0 {
            program.output_node
        } else {
            map_u32(
                &old_to_new,
                program.output_node,
                program.output_node as usize,
            )?
        };

        // Remap node-index `witness_node` fields on `GatherIndexInBounds` proofs (and never
        // corrupt non-node metadata in `RegionDecl`, `FuncSig`, `FuncRegionEffect`, `ChanDecl`,
        // `BrTableSpec`, `BlockSig`, `LoopBound`, `RegionIndexInBounds`, `ConstDataInBounds`,
        // `ConstDataSeg`, `CallTable`, or `FuncProofBase`).
        let mut new_proofs = program.proofs.clone();
        for proof in &mut new_proofs {
            if proof.rule_kind == ProofRuleKind::GatherIndexInBounds {
                if let Some(&mapped) = old_to_new.get(proof.witness_node as usize) {
                    if mapped != u32::MAX {
                        proof.witness_node = mapped;
                    }
                }
            }
        }
        (opt_nodes, new_proofs, new_output_node)
    };

    let optimized = RulProgram {
        capability_mask: program.capability_mask,
        arenas: program.arenas.clone(),
        proofs: optimized_proofs,
        nodes: optimized_nodes,
        output_node: optimized_output_node,
        const_data: program.const_data.clone(),
        link_meta: program.link_meta.clone(),
        ffi_meta: program.ffi_meta.clone(),
        export_meta: program.export_meta.clone(),
    };

    // Fail-closed postcondition verification under the exact same mode that verified the input.
    let summary =
        verify_with_mode(&optimized, verified_mode).map_err(OptimizeError::OutputVerifyFailed)?;

    let (optimized_const_i64, optimized_const_f64) = count_consts(&optimized.nodes);
    let elapsed_ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);

    let report = OptimizeReport {
        original_nodes,
        optimized_nodes: optimized.nodes.len(),
        original_const_i64,
        optimized_const_i64,
        original_const_f64,
        optimized_const_f64,
        pooled_constants: total_pooled,
        eliminated_dead_nodes: total_dead,
        sunk_branch_cmps: total_sunk,
        elapsed_ns,
    };

    Ok((optimized, report, summary))
}
