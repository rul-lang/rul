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
use std::fmt::{self, Write as _};
use std::hash::{BuildHasherDefault, Hasher};
use std::time::Instant;

use crate::aot::{
    peel_u8_cast_pair, BulkScanTest, ConstScanTest, BULK_LOOP_MAX_NODES, BULK_SCAN_MAX_TESTS,
};
use crate::bytecode::{
    ArenaDescriptor, ChanKind, ElemType, ExportMetadata, FuncSigInfo, LinkDirection, LinkMetadata,
    LinkSymbolKind, NodeFrame, Opcode, ProofEntry, ProofRuleKind, RulProgram, TokenOp,
    CALL_ARG_SENTINEL, MAX_CHAN_SLOTS, MAX_REGION_SLOTS,
};
use crate::diagnostics::escape_json_string;
use crate::transpiler::{program_to_compact_rul, program_to_rul};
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

/// Verifies `program` strictly under `mode` ([`VerifyMode::Executable`], [`VerifyMode::Module`],
/// or [`VerifyMode::SharedLibrary`]), optimizes it in $O(N)$ time, and re-verifies the optimized
/// output under the exact same `mode`, returning the final [`VerifiedSummary`].
///
/// # Errors
/// Returns [`OptimizeError::InputVerifyFailed`] if `program` fails verification under `mode`,
/// [`OptimizeError::OperandIndexOverflow`] if a packed operand cannot be represented, or
/// [`OptimizeError::OutputVerifyFailed`] if the optimized program fails verification under `mode`.
pub(crate) fn optimize_program_with_mode(
    program: &RulProgram,
    mode: VerifyMode,
) -> Result<(RulProgram, OptimizeReport, VerifiedSummary), OptimizeError> {
    let t0 = Instant::now();
    let _ = verify_with_mode(program, mode).map_err(OptimizeError::InputVerifyFailed)?;
    optimize_verified_impl(program, mode, t0)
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

// ============================================================================
// Single-Pass O(N) Static Cost & Performance Lint Advisor (`lint_program`)
// ============================================================================

/// Number of callee-saved GPR homes preserved across calls/syscalls in AOT codegen
/// (`RBX`, `R12`, `R13`, `R8`, `R9`, `R10`).
pub const AOT_CALLEE_SAVED_GPR_HOMES: usize = 6;

/// Total allocatable GPR homes in leaf functions without call/syscall barriers in AOT codegen
/// (4 caller-saved + 6 callee-saved).
pub const AOT_TOTAL_GPR_HOMES: usize = 10;

/// Maximum local scalar slots defined by the Rul ISA (`0..64`).
pub const RUL_MAX_LOCAL_SLOTS: usize = 64;

/// Per-function breakdown for the `dup_const_pool` advisor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DupConstPoolFuncFinding {
    /// Function identifier (`None` for non-`Func` top-level programs).
    pub func_id: Option<u16>,
    /// Optional exported symbol name if declared in `link_meta` / `export_meta`.
    pub func_name: Option<String>,
    /// Removable duplicate `ConstI64` frames in this unit.
    pub dup_const_i64: usize,
    /// Removable duplicate `ConstF64` frames in this unit.
    pub dup_const_f64: usize,
    /// Total removable duplicate constant frames (`dup_const_i64 + dup_const_f64`).
    pub duplicate_constants: usize,
    /// Unreferenced pure non-trapping SSA frames removable by DCE.
    pub dead_pure_nodes: usize,
    /// Total nodes removable by [`optimize_program`] in this unit.
    pub removable_nodes: usize,
}

/// Summary findings for Advisor 1: `dup_const_pool`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DupConstPoolReport {
    /// Total removable duplicate `ConstI64` frames across all units.
    pub total_dup_const_i64: usize,
    /// Total removable duplicate `ConstF64` frames across all units.
    pub total_dup_const_f64: usize,
    /// Total removable duplicate constant frames across all units.
    pub total_duplicate_constants: usize,
    /// Total removable dead `tok=pure` SSA nodes across all units.
    pub total_dead_pure_nodes: usize,
    /// Total removable nodes (`total_duplicate_constants + total_dead_pure_nodes`).
    pub total_removable_nodes: usize,
    /// Estimated `.rul` BPE tokens saved by eliminating these redundant nodes.
    pub estimated_token_savings: usize,
    /// Per-function breakdown (only units with `removable_nodes > 0`).
    pub functions: Vec<DupConstPoolFuncFinding>,
    /// Actionable recommendation.
    pub recommendation: String,
}

/// Single `If`/`BrIf` site where `Cmp*` or `MaskNot(Cmp*)` is separated from its consuming branch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BrokenBranchFusionSite {
    /// Enclosing function identifier (`None` for non-`Func` top-level programs).
    pub func_id: Option<u16>,
    /// Optional exported symbol name if declared.
    pub func_name: Option<String>,
    /// Global node index of the `If` or `BrIf` instruction.
    pub branch_node_idx: usize,
    /// Branch opcode name (`"If"` or `"BrIf"`).
    pub branch_opcode: &'static str,
    /// Global node index of the branch condition (`Cmp*` or `MaskNot`).
    pub cond_node_idx: usize,
    /// Global node index of the underlying `Cmp*` node.
    pub cmp_node_idx: usize,
    /// Comparison opcode name (`"CmpGt"`, `"CmpLt"`, `"CmpEq"`, `"CmpLtU"`).
    pub cmp_opcode: &'static str,
    /// Whether the condition negates `Cmp*` through `MaskNot`.
    pub via_mask_not: bool,
    /// Total intervening instructions separating `Cmp*` (and optional `MaskNot`) from the branch.
    pub distance: usize,
    /// Whether [`optimize_program`] Pass 3 can automatically sink this condition adjacent to the branch.
    pub auto_fixable: bool,
    /// Machine-readable reason (`"sinkable_by_optimizer"`, `"multi_use_condition"`, or `"intervening_effect_or_compute_ops"`).
    pub reason: &'static str,
}

/// Summary findings for Advisor 2: `broken_branch_fusion`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BrokenBranchFusionReport {
    /// Number of sites that [`optimize_program`] can automatically sink.
    pub auto_fixable_count: usize,
    /// All detected non-adjacent branch-comparison sites.
    pub sites: Vec<BrokenBranchFusionSite>,
    /// Actionable recommendation.
    pub recommendation: String,
}

/// Traffic and spill-risk summary for a single local slot inside a pressured function.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalSlotPressure {
    /// Local slot index (`0..64`).
    pub slot: usize,
    /// Loop-weighted access score matching AOT's `1 << loop_depth.min(20)` priority allocator.
    pub score: u64,
    /// Number of `LocalGet`/`LocalSet` occurrences inside loops.
    pub loop_refs: u32,
    /// Total `LocalGet`/`LocalSet` occurrences in the unit.
    pub total_refs: u32,
    /// `true` when this slot ranks past the unit's GPR home budget and risks spilling to `[rbp - disp]`.
    pub likely_spilled: bool,
}

/// Per-function finding for Advisor 3: `register_spill_pressure`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegisterSpillFuncFinding {
    /// Function identifier (`None` for non-`Func` top-level programs).
    pub func_id: Option<u16>,
    /// Optional exported symbol name if declared.
    pub func_name: Option<String>,
    /// Number of live GPR-homed local slots (`I64`/`U8`/`BoolMask`) in this unit.
    pub live_local_slots: usize,
    /// Available AOT GPR homes (`6` with call/syscall barriers, `10` for leaf functions).
    pub gpr_home_budget: usize,
    /// `true` if the unit contains `Call`/`CallIndirect`/`FfiCall`/`Sys*`/`Task*` barriers.
    pub has_call_or_syscall: bool,
    /// Number of live local slots exceeding `gpr_home_budget`.
    pub estimated_spilled_slots: usize,
    /// Highest-traffic loop-carried and spill-risk local slots ranked by AOT allocation priority.
    pub hot_loop_slots: Vec<LocalSlotPressure>,
    /// Actionable recommendation for this function.
    pub recommendation: String,
}

/// Summary findings for Advisor 3: `register_spill_pressure`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegisterSpillPressureReport {
    /// Functions exceeding AOT GPR home capacity.
    pub functions: Vec<RegisterSpillFuncFinding>,
    /// Actionable recommendation.
    pub recommendation: String,
}

/// Single `Loop` finding for Advisor 4: `scalar_byte_loop`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScalarByteLoopFinding {
    /// Enclosing function identifier (`None` for non-`Func` top-level programs).
    pub func_id: Option<u16>,
    /// Optional exported symbol name if declared.
    pub func_name: Option<String>,
    /// Global node index of the `Loop` header.
    pub loop_node_idx: usize,
    /// Global node index of the matching `End` instruction.
    pub end_node_idx: usize,
    /// Number of nodes in `Loop ..= End`.
    pub body_nodes: usize,
    /// Classified byte loop pattern (`"byte_copy"`, `"byte_compare"`, or `"byte_scan_or_transform"`).
    pub pattern: &'static str,
    /// Number of `u8x1` `RegionLoad` instructions in the loop body.
    pub u8_region_loads: usize,
    /// Number of `u8x1` `ConstDataLoad` instructions in the loop body.
    pub u8_const_loads: usize,
    /// Number of `u8x1` `RegionStore` instructions in the loop body.
    pub u8_region_stores: usize,
    /// Number of `u8`-derived comparison instructions in the loop body.
    pub u8_compares: usize,
    /// `true` when the loop matches AOT's canonical bulk-u8 copy/compare fast-path structure.
    pub aot_bulk_fast_path_eligible: bool,
    /// Actionable guidance for this loop.
    pub recommendation: String,
}

/// Summary findings for Advisor 4: `scalar_byte_loop`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScalarByteLoopReport {
    /// Detected `u8x1` scalar byte-at-a-time loops.
    pub loops: Vec<ScalarByteLoopFinding>,
    /// Actionable recommendation.
    pub recommendation: String,
}

/// Summary findings for Advisor 5: `compact_rul_format`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompactRulFormatReport {
    /// Character count of the current `.rul` representation (input source or canonical decompilation).
    pub current_chars: usize,
    /// Character count of lossless Compact `.rul` shorthand (`program_to_compact_rul`).
    pub compact_chars: usize,
    /// Characters saved by switching to Compact `.rul`.
    pub char_savings: usize,
    /// Rounded percentage of characters saved (`0..=100`).
    pub char_savings_pct: u32,
    /// Estimated BPE token count of current `.rul`.
    pub current_est_tokens: usize,
    /// Estimated BPE token count of Compact `.rul`.
    pub compact_est_tokens: usize,
    /// Estimated BPE tokens saved by switching to Compact `.rul`.
    pub token_savings: usize,
    /// Rounded percentage of BPE tokens saved (`0..=100`).
    pub token_savings_pct: u32,
    /// Actionable recommendation.
    pub recommendation: String,
}

/// Complete static cost and performance advisor report returned by [`lint_program`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LintReport {
    /// Total 128-bit `NodeFrame` count in the analyzed program.
    pub node_count: usize,
    /// Total `Func` units analyzed (`0` for non-`Func` top-level programs).
    pub func_count: usize,
    /// Wall-clock analysis duration in nanoseconds.
    pub lint_ns: u64,
    /// Total count of actionable findings across all five advisors.
    pub total_findings: usize,
    /// Estimated total SSA nodes removable by [`optimize_program`].
    pub estimated_node_savings: usize,
    /// Estimated total BPE tokens saved by combining Compact `.rul` and peephole optimization.
    pub estimated_token_savings: usize,
    /// Advisor 1: duplicate constants and dead pure SSA nodes.
    pub dup_const_pool: DupConstPoolReport,
    /// Advisor 2: non-adjacent `Cmp*`/`MaskNot(Cmp*)` -> `If`/`BrIf` branch fusion sites.
    pub broken_branch_fusion: BrokenBranchFusionReport,
    /// Advisor 3: local slot spill pressure beyond AOT's 6/10 GPR homes.
    pub register_spill_pressure: RegisterSpillPressureReport,
    /// Advisor 4: `u8x1` scalar byte-at-a-time loops.
    pub scalar_byte_loop: ScalarByteLoopReport,
    /// Advisor 5: current vs Compact `.rul` character and BPE token savings.
    pub compact_rul_format: CompactRulFormatReport,
    /// High-level ordered list of actionable recommendations.
    pub recommendations: Vec<String>,
}

/// Estimates BPE token count using a deterministic `chars / 4` + token-delimiter heuristic.
#[must_use]
pub fn estimate_bpe_tokens(text: &str) -> usize {
    if text.is_empty() {
        return 0;
    }
    let char_est = text.chars().count().div_ceil(4);
    let mut delim_tokens = 0usize;
    let mut in_word = false;
    for b in text.bytes() {
        if b.is_ascii_alphanumeric() || b == b'_' {
            if !in_word {
                delim_tokens = delim_tokens.saturating_add(1);
                in_word = true;
            }
        } else {
            in_word = false;
            if !b.is_ascii_whitespace() {
                delim_tokens = delim_tokens.saturating_add(1);
            }
        }
    }
    usize::midpoint(char_est, delim_tokens).max(1)
}

fn rounded_pct(saved: usize, total: usize) -> u32 {
    if total == 0 || saved == 0 {
        return 0;
    }
    let num = saved.saturating_mul(100).saturating_add(total / 2);
    let pct = (num / total).min(100);
    u32::try_from(pct).unwrap_or(100)
}

fn collect_func_names(program: &RulProgram) -> HashMap<u16, String> {
    let mut names = HashMap::new();
    if !program.link_meta.is_empty() {
        if let Ok(meta) = LinkMetadata::from_bytes(&program.link_meta) {
            for entry in meta.entries {
                if entry.kind == LinkSymbolKind::Func && entry.direction == LinkDirection::Export {
                    names.insert(entry.local_id, entry.name);
                }
            }
        }
    }
    if !program.export_meta.is_empty() {
        if let Ok(meta) = ExportMetadata::from_bytes(&program.export_meta) {
            for exp in meta.exports {
                names.entry(exp.func_id).or_insert(exp.sym);
            }
        }
    }
    names
}

fn collect_func_sigs(program: &RulProgram) -> HashMap<u16, FuncSigInfo> {
    let mut sigs = HashMap::new();
    for proof in &program.proofs {
        if let Some(sig) = proof.decode_func_sig() {
            sigs.insert(sig.func_id, sig);
        }
    }
    sigs
}

fn collect_region_elems(program: &RulProgram) -> [Option<ElemType>; MAX_REGION_SLOTS] {
    let mut elems = [None; MAX_REGION_SLOTS];
    for proof in &program.proofs {
        if proof.rule_kind == ProofRuleKind::RegionDecl {
            if let Some((elem, _role)) = ProofEntry::decode_region_decl_witness(proof.witness_node)
            {
                if let Some(slot) = elems.get_mut(proof.target_arena as usize) {
                    *slot = Some(elem);
                }
            }
        }
    }
    elems
}

const fn is_cmp_opcode(op: Opcode) -> bool {
    matches!(
        op,
        Opcode::CmpGt | Opcode::CmpLt | Opcode::CmpEq | Opcode::CmpLtU
    )
}

const fn cmp_opcode_name(op: Opcode) -> &'static str {
    match op {
        Opcode::CmpGt => "CmpGt",
        Opcode::CmpLt => "CmpLt",
        Opcode::CmpEq => "CmpEq",
        Opcode::CmpLtU => "CmpLtU",
        _ => "UnknownCmp",
    }
}

fn is_pure_sink_intervening_frame(f: NodeFrame) -> bool {
    f.token_op == TokenOp::PURE
        && f.proof_idx == 0
        && matches!(
            f.opcode,
            Opcode::ConstI64 | Opcode::ConstF64 | Opcode::LocalGet
        )
}

const fn is_call_or_syscall_barrier(op: Opcode) -> bool {
    matches!(
        op,
        Opcode::Call
            | Opcode::CallIndirect
            | Opcode::FfiCall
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
            | Opcode::SysEventfd
            | Opcode::SysCpuCount
            | Opcode::TaskSpawn
            | Opcode::TaskJoin
            | Opcode::TaskSelf
    )
}

#[derive(Default)]
struct UnitLintScratch {
    node_elems: Vec<ElemType>,
    live: Vec<bool>,
    use_count: Vec<u32>,
    const_map: FastConstMap,
    const_entries: Vec<(Opcode, u32, usize)>,
}

struct LoopByteFrame {
    loop_idx: usize,
    u8_region_loads: usize,
    u8_const_loads: usize,
    u8_region_stores: usize,
    u8_compares: usize,
}

#[expect(
    clippy::too_many_lines,
    reason = "exact structural mirror of AOT detect_bulk_u8_loop for canonical u8x1 copy/eq/scan idioms"
)]
fn is_canonical_bulk_u8_loop_shape(
    unit: &[NodeFrame],
    node_elems: &[ElemType],
    region_elems: &[Option<ElemType>; MAX_REGION_SLOTS],
    loop_idx: usize,
    end_idx: usize,
) -> bool {
    // Strictly O(1) per loop: canonical loops are tiny (<= BULK_LOOP_MAX_NODES after `Loop`).
    if end_idx <= loop_idx.saturating_add(5)
        || end_idx.saturating_sub(loop_idx) > BULK_LOOP_MAX_NODES
    {
        return false;
    }
    let Some(br_frame) = unit.get(end_idx - 1) else {
        return false;
    };
    if br_frame.opcode != Opcode::Br || br_frame.in_a != 0 {
        return false;
    }
    let lset_idx = end_idx - 2;
    let Some(lset_frame) = unit.get(lset_idx) else {
        return false;
    };
    if lset_frame.opcode != Opcode::LocalSet {
        return false;
    }
    let i_slot = lset_frame.in_a as usize;
    if i_slot >= RUL_MAX_LOCAL_SLOTS {
        return false;
    }
    let next_idx = lset_frame.in_b as usize;
    let is_loop_var = |nid: usize| -> bool {
        nid > loop_idx
            && nid < lset_idx
            && unit.get(nid).is_some_and(|f| {
                f.opcode == Opcode::LocalGet
                    && (f.in_a as usize) == i_slot
                    && node_elems.get(nid).copied() == Some(ElemType::I64)
            })
    };
    let is_bulk_val = |nid: usize| -> bool {
        let Some(f) = unit.get(nid) else {
            return false;
        };
        if node_elems.get(nid).copied() != Some(ElemType::I64) {
            return false;
        }
        if f.opcode == Opcode::ConstI64 {
            return true;
        }
        if nid < loop_idx {
            return true;
        }
        if nid < lset_idx && f.opcode == Opcode::LocalGet {
            let slot = f.in_a as usize;
            if slot < RUL_MAX_LOCAL_SLOTS && slot != i_slot {
                return true;
            }
        }
        false
    };
    let is_idx_base = |idx_node: usize| -> bool {
        if is_loop_var(idx_node) {
            return true;
        }
        if idx_node > loop_idx && idx_node < lset_idx {
            if let Some(f) = unit.get(idx_node) {
                if f.opcode == Opcode::Add
                    && node_elems.get(idx_node).copied() == Some(ElemType::I64)
                {
                    let a = f.in_a as usize;
                    let b = f.in_b as usize;
                    if is_loop_var(a) {
                        return is_bulk_val(b);
                    }
                    if is_loop_var(b) {
                        return is_bulk_val(a);
                    }
                }
            }
        }
        false
    };
    let is_const_one = |nid: usize| -> bool {
        unit.get(nid)
            .is_some_and(|f| f.opcode == Opcode::ConstI64 && f.decode_const_i64() == 1)
    };

    // Header: `CmpLt(i, limit) -> MaskNot -> BrIf(not, 1)` (allowing pure `LocalGet`/`ConstI64` before each).
    let mut p = loop_idx + 1;
    while p < lset_idx
        && unit
            .get(p)
            .is_some_and(|f| matches!(f.opcode, Opcode::LocalGet | Opcode::ConstI64))
    {
        p += 1;
    }
    let cmp_idx = p;
    let Some(cmp_f) = unit.get(cmp_idx) else {
        return false;
    };
    if cmp_f.opcode != Opcode::CmpLt
        || !is_loop_var(cmp_f.in_a as usize)
        || !is_bulk_val(cmp_f.in_b as usize)
    {
        return false;
    }
    p = cmp_idx + 1;
    while p < lset_idx
        && unit
            .get(p)
            .is_some_and(|f| matches!(f.opcode, Opcode::LocalGet | Opcode::ConstI64))
    {
        p += 1;
    }
    let not_idx = p;
    let Some(not_f) = unit.get(not_idx) else {
        return false;
    };
    if not_f.opcode != Opcode::MaskNot || (not_f.in_a as usize) != cmp_idx {
        return false;
    }
    p = not_idx + 1;
    while p < lset_idx
        && unit
            .get(p)
            .is_some_and(|f| matches!(f.opcode, Opcode::LocalGet | Opcode::ConstI64))
    {
        p += 1;
    }
    let brif_idx = p;
    let Some(brif_f) = unit.get(brif_idx) else {
        return false;
    };
    if brif_f.opcode != Opcode::BrIf || (brif_f.in_a as usize) != not_idx || brif_f.in_b != 1 {
        return false;
    }
    if next_idx <= brif_idx || next_idx >= lset_idx {
        return false;
    }
    let Some(next_f) = unit.get(next_idx) else {
        return false;
    };
    if next_f.opcode != Opcode::Add || node_elems.get(next_idx).copied() != Some(ElemType::I64) {
        return false;
    }
    let inc_ok = (is_loop_var(next_f.in_a as usize) && is_const_one(next_f.in_b as usize))
        || (is_loop_var(next_f.in_b as usize) && is_const_one(next_f.in_a as usize));
    if !inc_ok {
        return false;
    }

    // Body `(brif_idx + 1)..lset_idx`: enforce the same whitelist and idiom structure as
    // `crate::aot::detect_bulk_u8_loop`.
    let mut load1: Option<usize> = None;
    let mut load2: Option<usize> = None;
    let mut store_val: Option<usize> = None;
    let mut cmps = [None::<(usize, Opcode, usize, usize)>; BULK_SCAN_MAX_TESTS];
    let mut cmp_count = 0usize;
    let mut mask_not_eq: Option<(usize, usize)> = None;
    let mut if_conds = [None::<usize>; BULK_SCAN_MAX_TESTS];
    let mut if_count = 0usize;
    let mut casts = 0usize;
    let mut widen: Option<(usize, usize)> = None;

    let mut cur = brif_idx + 1;
    while cur < lset_idx {
        let Some(f) = unit.get(cur) else {
            return false;
        };
        match f.opcode {
            Opcode::LocalGet | Opcode::ConstI64 | Opcode::Add => {
                cur += 1;
            }
            Opcode::ConstDataLoad => {
                if f.type_lane.elem != ElemType::U8 || !is_idx_base(f.in_b as usize) {
                    return false;
                }
                if load1.is_none() {
                    load1 = Some(cur);
                } else if load2.is_none() {
                    load2 = Some(cur);
                } else {
                    return false;
                }
                cur += 1;
            }
            Opcode::RegionLoad => {
                let slot = f.in_a as usize;
                if region_elems.get(slot).copied().flatten() != Some(ElemType::U8)
                    || !is_idx_base(f.in_b as usize)
                {
                    return false;
                }
                if load1.is_none() {
                    load1 = Some(cur);
                } else if load2.is_none() {
                    load2 = Some(cur);
                } else {
                    return false;
                }
                cur += 1;
            }
            Opcode::RegionStore => {
                if store_val.is_some() {
                    return false;
                }
                let slot = f.in_a as usize;
                if region_elems.get(slot).copied().flatten() != Some(ElemType::U8) {
                    return false;
                }
                let (idx_node, val_node) = f.decode_u16_pair();
                if !is_idx_base(idx_node as usize) {
                    return false;
                }
                store_val = Some(val_node as usize);
                cur += 1;
            }
            Opcode::Cast => {
                if !matches!(
                    node_elems.get(f.in_a as usize),
                    Some(ElemType::U8 | ElemType::I64)
                ) {
                    return false;
                }
                if f.type_lane.elem == ElemType::I64 {
                    widen = Some((cur, f.in_a as usize));
                } else if f.type_lane.elem != ElemType::U8 {
                    return false;
                }
                casts += 1;
                cur += 1;
            }
            Opcode::CmpEq | Opcode::CmpLt | Opcode::CmpGt => {
                let Some(entry) = cmps.get_mut(cmp_count) else {
                    return false;
                };
                *entry = Some((cur, f.opcode, f.in_a as usize, f.in_b as usize));
                cmp_count += 1;
                cur += 1;
            }
            Opcode::MaskNot => {
                if mask_not_eq.is_some() {
                    return false;
                }
                mask_not_eq = Some((cur, f.in_a as usize));
                cur += 1;
            }
            Opcode::If => {
                let mut inner_depth = 1usize;
                let mut k = cur + 1;
                let mut found_end: Option<usize> = None;
                while k < lset_idx {
                    let Some(kf) = unit.get(k) else {
                        return false;
                    };
                    match kf.opcode {
                        Opcode::Block | Opcode::Loop | Opcode::If => {
                            inner_depth = inner_depth.saturating_add(1);
                        }
                        Opcode::End => {
                            inner_depth = inner_depth.saturating_sub(1);
                            if inner_depth == 0 {
                                found_end = Some(k);
                                break;
                            }
                        }
                        Opcode::Else if inner_depth == 1 => return false,
                        Opcode::Br => {
                            let d = kf.in_a as usize;
                            if d == inner_depth.saturating_sub(1) || d == inner_depth {
                                return false;
                            }
                        }
                        Opcode::BrIf => {
                            let d = kf.in_b as usize;
                            if d == inner_depth.saturating_sub(1) || d == inner_depth {
                                return false;
                            }
                        }
                        Opcode::BrTable => return false,
                        _ => {}
                    }
                    k += 1;
                }
                let Some(if_end) = found_end else {
                    return false;
                };
                let Some(if_end_frame) = unit.get(if_end) else {
                    return false;
                };
                if if_end_frame.in_b != 0 || if_end <= cur + 1 {
                    return false;
                }
                let Some(last_if_body) = unit.get(if_end - 1) else {
                    return false;
                };
                let unconditionally_exits_loop = match last_if_body.opcode {
                    Opcode::Return | Opcode::SysExit => true,
                    Opcode::Br => last_if_body.in_a >= 2,
                    _ => false,
                };
                if !unconditionally_exits_loop {
                    return false;
                }
                let Some(entry) = if_conds.get_mut(if_count) else {
                    return false;
                };
                *entry = Some(f.in_a as usize);
                if_count += 1;
                cur = if_end + 1;
            }
            _ => return false,
        }
    }

    // Pattern A: Copy (`load1 -> [Cast i64 -> Cast u8] -> RegionStore`).
    if let (Some(ld_idx), None, Some(val_node)) = (load1, load2, store_val) {
        let used_once = |mid: usize| {
            let mut uses = 0usize;
            for n in (loop_idx + 1)..lset_idx {
                for_each_ssa_operand(unit, n, &[false; MAX_CHAN_SLOTS], |op| {
                    uses += usize::from(op as usize == mid);
                });
            }
            uses == 1
        };
        let peeled = peel_u8_cast_pair(
            unit,
            loop_idx,
            val_node,
            |n| node_elems.get(n).copied(),
            used_once,
        );
        let casts_ok = (peeled == val_node && casts == 0) || (peeled != val_node && casts == 2);
        return cmp_count == 0
            && mask_not_eq.is_none()
            && if_count == 0
            && casts_ok
            && peeled == ld_idx;
    }

    // Pattern B: Byte equality (`load1`, `load2`, `CmpEq`, `MaskNot`, `If(!eq) { exit }`).
    if let (
        Some(ld_a),
        Some(ld_b),
        None,
        Some((eq_idx, Opcode::CmpEq, eq_a, eq_b)),
        Some((neq_idx, neq_in)),
        Some(if_cond),
    ) = (
        load1,
        load2,
        store_val,
        cmps.first().copied().flatten(),
        mask_not_eq,
        if_conds.first().copied().flatten(),
    ) {
        let operands_match = (eq_a == ld_a && eq_b == ld_b) || (eq_a == ld_b && eq_b == ld_a);
        let single = cmp_count == 1 && if_count == 1 && casts == 0;
        return single && operands_match && neq_in == eq_idx && if_cond == neq_idx;
    }

    // Pattern C: Byte scan (`load`, `Cast i64`, then 1..=4 x { `Cmp*`, `If(cmp) { exit }` }).
    let (Some(ld_idx), None, None, None, Some((cast_idx, cast_src))) =
        (load1, load2, store_val, mask_not_eq, widen)
    else {
        return false;
    };
    if casts != 1 || cast_src != ld_idx || cmp_count == 0 || cmp_count != if_count {
        return false;
    }
    let mut live_tests = 0usize;
    for (cmp, if_cond) in cmps.iter().zip(if_conds.iter()).take(cmp_count) {
        let Some((cmp_at, op, a, b)) = *cmp else {
            return false;
        };
        if *if_cond != Some(cmp_at) {
            return false;
        }
        let (other, byte_on_left) = if a == cast_idx {
            (b, true)
        } else if b == cast_idx {
            (a, false)
        } else {
            return false;
        };
        if !is_bulk_val(other) {
            return false;
        }
        match unit.get(other) {
            Some(k) if k.opcode == Opcode::ConstI64 => {
                match BulkScanTest::from_const(op, k.decode_const_i64(), byte_on_left) {
                    Some(ConstScanTest::Range(_)) => live_tests += 1,
                    Some(ConstScanTest::Never) => {}
                    Some(ConstScanTest::Always) | None => return false,
                }
            }
            _ if op == Opcode::CmpEq => live_tests += 1,
            _ => return false,
        }
    }
    live_tests > 0
}

struct LintUnitCtx<'a> {
    arenas: &'a [ArenaDescriptor],
    chan_is_scalar: &'a [bool; MAX_CHAN_SLOTS],
    region_elems: &'a [Option<ElemType>; MAX_REGION_SLOTS],
}

struct LintUnitResult {
    dup_const_finding: Option<DupConstPoolFuncFinding>,
    branch_sites: Vec<BrokenBranchFusionSite>,
    spill_finding: Option<RegisterSpillFuncFinding>,
    byte_loops: Vec<ScalarByteLoopFinding>,
}

#[expect(
    clippy::too_many_lines,
    reason = "single-pass O(N) static lint analysis across 4 IR advisors for one SSA unit"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "internal helper threading shared program context and reusable scratch buffers"
)]
fn lint_ssa_unit(
    unit: &[NodeFrame],
    unit_base_idx: usize,
    ctx: &LintUnitCtx<'_>,
    func_id: Option<u16>,
    func_name: Option<&str>,
    func_sig: Option<FuncSigInfo>,
    root_output_node: Option<usize>,
    scratch: &mut UnitLintScratch,
) -> LintUnitResult {
    let n = unit.len();
    let is_func_unit = func_id.is_some();
    if n == 0 {
        return LintUnitResult {
            dup_const_finding: None,
            branch_sites: Vec::new(),
            spill_finding: None,
            byte_loops: Vec::new(),
        };
    }

    // Pass 0: Semantic element-type inference.
    infer_unit_elems(unit, ctx.arenas, &mut scratch.node_elems);

    // Pass 1: Backward bitset liveness (matching `optimize_ssa_unit`) + SSA use counts.
    scratch.live.clear();
    scratch.live.resize(n, false);
    scratch.use_count.clear();
    scratch.use_count.resize(n, 0);

    if let Some(root) = root_output_node {
        if let Some(slot) = scratch.live.get_mut(root) {
            *slot = true;
        }
        if let Some(cnt) = scratch.use_count.get_mut(root) {
            *cnt = cnt.saturating_add(1);
        }
    }
    for (idx, &frame) in unit.iter().enumerate() {
        if !is_dce_eligible(frame, idx, &scratch.node_elems) {
            if let Some(slot) = scratch.live.get_mut(idx) {
                *slot = true;
            }
        }
        for_each_ssa_operand(unit, idx, ctx.chan_is_scalar, |op| {
            if let Some(cnt) = scratch.use_count.get_mut(op as usize) {
                *cnt = cnt.saturating_add(1);
            }
        });
    }
    for idx in (0..n).rev() {
        if !scratch.live.get(idx).copied().unwrap_or(false) {
            continue;
        }
        for_each_ssa_operand(unit, idx, ctx.chan_is_scalar, |op| {
            if let Some(slot) = scratch.live.get_mut(op as usize) {
                *slot = true;
            }
        });
    }

    let mut dead_pure_nodes = 0usize;
    for &is_live in &scratch.live {
        if !is_live {
            dead_pure_nodes = dead_pure_nodes.saturating_add(1);
        }
    }

    // Pass 2: Single forward O(N) scan collecting Advisors 1..=4 simultaneously.
    scratch.const_map.clear();
    scratch.const_entries.clear();
    let mut ctrl_depth: usize = 0;

    let mut local_used = [false; RUL_MAX_LOCAL_SLOTS];
    let mut local_elem = [ElemType::I64; RUL_MAX_LOCAL_SLOTS];
    let mut local_score = [0u64; RUL_MAX_LOCAL_SLOTS];
    let mut local_loop_refs = [0u32; RUL_MAX_LOCAL_SLOTS];
    let mut local_total_refs = [0u32; RUL_MAX_LOCAL_SLOTS];
    let mut has_call_or_syscall = false;

    if let Some(sig) = func_sig {
        for i in 0..usize::from(sig.arity) {
            if let (Some(&pe), Some(lu), Some(le), Some(ls)) = (
                sig.params.get(i),
                local_used.get_mut(i),
                local_elem.get_mut(i),
                local_score.get_mut(i),
            ) {
                *lu = true;
                *le = pe;
                *ls = 1;
            }
        }
    }

    let mut ctrl_stack: Vec<Opcode> = Vec::new();
    let mut loop_stack: Vec<LoopByteFrame> = Vec::new();
    let mut branch_sites: Vec<BrokenBranchFusionSite> = Vec::new();
    let mut byte_loops: Vec<ScalarByteLoopFinding> = Vec::new();
    let mut prev2_non_pure: Option<usize> = None;
    let mut prev1_non_pure: Option<usize> = None;

    for (idx, &frame) in unit.iter().enumerate() {
        let is_live = scratch.live.get(idx).copied().unwrap_or(false);
        if is_live {
            if let Some(key) = ConstPoolKey::from_frame(frame) {
                if let Some(&entry_idx) = scratch.const_map.get(&key) {
                    if let Some(entry) = scratch.const_entries.get_mut(entry_idx) {
                        entry.1 = entry.1.saturating_add(1);
                    }
                } else {
                    let entry_idx = scratch.const_entries.len();
                    scratch.const_entries.push((frame.opcode, 1, ctrl_depth));
                    scratch.const_map.insert(key, entry_idx);
                }
            }
        }

        // Advisor 3: Local slot traffic + call/syscall barrier detection.
        let loop_depth = loop_stack.len();
        if is_call_or_syscall_barrier(frame.opcode) {
            has_call_or_syscall = true;
        }
        match frame.opcode {
            Opcode::LocalGet | Opcode::LocalSet => {
                let slot = frame.in_a as usize;
                let weight = 1u64 << u32::try_from(loop_depth.min(20)).unwrap_or(20);
                let el = scratch
                    .node_elems
                    .get(idx)
                    .copied()
                    .unwrap_or(frame.type_lane.elem);
                if let (Some(lu), Some(le), Some(ls), Some(tr), Some(lr)) = (
                    local_used.get_mut(slot),
                    local_elem.get_mut(slot),
                    local_score.get_mut(slot),
                    local_total_refs.get_mut(slot),
                    local_loop_refs.get_mut(slot),
                ) {
                    *lu = true;
                    *le = el;
                    *ls = ls.saturating_add(weight);
                    *tr = tr.saturating_add(1);
                    if loop_depth > 0 {
                        *lr = lr.saturating_add(1);
                    }
                }
            }
            _ => {}
        }

        // Advisor 2: Broken branch fusion (`If` / `BrIf`) in O(1) via tracked non-pure barriers.
        if matches!(frame.opcode, Opcode::If | Opcode::BrIf) {
            let branch_opcode = if frame.opcode == Opcode::If {
                "If"
            } else {
                "BrIf"
            };
            let cond_idx = frame.in_a as usize;
            if cond_idx < idx {
                if let Some(&cf) = unit.get(cond_idx) {
                    if is_cmp_opcode(cf.opcode) {
                        if cond_idx + 1 != idx {
                            let cond_uc = scratch.use_count.get(cond_idx).copied().unwrap_or(0);
                            let all_pure = prev1_non_pure.is_none_or(|b| b <= cond_idx);
                            let auto_fixable = cond_uc == 1
                                && cf.token_op == TokenOp::PURE
                                && cf.proof_idx == 0
                                && all_pure;
                            let reason = if auto_fixable {
                                "sinkable_by_optimizer"
                            } else if cond_uc != 1 {
                                "multi_use_condition"
                            } else {
                                "intervening_effect_or_compute_ops"
                            };
                            branch_sites.push(BrokenBranchFusionSite {
                                func_id,
                                func_name: func_name.map(str::to_owned),
                                branch_node_idx: unit_base_idx + idx,
                                branch_opcode,
                                cond_node_idx: unit_base_idx + cond_idx,
                                cmp_node_idx: unit_base_idx + cond_idx,
                                cmp_opcode: cmp_opcode_name(cf.opcode),
                                via_mask_not: false,
                                distance: idx.saturating_sub(cond_idx + 1),
                                auto_fixable,
                                reason,
                            });
                        }
                    } else if cf.opcode == Opcode::MaskNot {
                        let cmp_idx = cf.in_a as usize;
                        if cmp_idx < cond_idx {
                            if let Some(&cmp_f) = unit.get(cmp_idx) {
                                if is_cmp_opcode(cmp_f.opcode)
                                    && (cmp_idx + 1 != cond_idx || cond_idx + 1 != idx)
                                {
                                    let cond_uc =
                                        scratch.use_count.get(cond_idx).copied().unwrap_or(0);
                                    let cmp_uc =
                                        scratch.use_count.get(cmp_idx).copied().unwrap_or(0);
                                    let all_pure = prev1_non_pure == Some(cond_idx)
                                        && prev2_non_pure.is_none_or(|b| b <= cmp_idx);
                                    let auto_fixable = cond_uc == 1
                                        && cmp_uc == 1
                                        && cf.token_op == TokenOp::PURE
                                        && cf.proof_idx == 0
                                        && cmp_f.token_op == TokenOp::PURE
                                        && cmp_f.proof_idx == 0
                                        && all_pure;
                                    let reason = if auto_fixable {
                                        "sinkable_by_optimizer"
                                    } else if cond_uc != 1 || cmp_uc != 1 {
                                        "multi_use_condition"
                                    } else {
                                        "intervening_effect_or_compute_ops"
                                    };
                                    let gap_a = cond_idx.saturating_sub(cmp_idx + 1);
                                    let gap_b = idx.saturating_sub(cond_idx + 1);
                                    branch_sites.push(BrokenBranchFusionSite {
                                        func_id,
                                        func_name: func_name.map(str::to_owned),
                                        branch_node_idx: unit_base_idx + idx,
                                        branch_opcode,
                                        cond_node_idx: unit_base_idx + cond_idx,
                                        cmp_node_idx: unit_base_idx + cmp_idx,
                                        cmp_opcode: cmp_opcode_name(cmp_f.opcode),
                                        via_mask_not: true,
                                        distance: gap_a.saturating_add(gap_b),
                                        auto_fixable,
                                        reason,
                                    });
                                }
                            }
                        }
                    }
                }
            }
        }

        // Advisor 4: Track u8x1 byte operations inside the innermost active `Loop`.
        if let Some(top_loop) = loop_stack.last_mut() {
            match frame.opcode {
                Opcode::RegionLoad => {
                    let is_u8 = frame.type_lane.elem == ElemType::U8
                        || ctx.region_elems.get(frame.in_a as usize).copied().flatten()
                            == Some(ElemType::U8);
                    if is_u8 {
                        top_loop.u8_region_loads = top_loop.u8_region_loads.saturating_add(1);
                    }
                }
                Opcode::ConstDataLoad => {
                    if frame.type_lane.elem == ElemType::U8 {
                        top_loop.u8_const_loads = top_loop.u8_const_loads.saturating_add(1);
                    }
                }
                Opcode::RegionStore => {
                    let is_u8 = frame.type_lane.elem == ElemType::U8
                        || ctx.region_elems.get(frame.in_a as usize).copied().flatten()
                            == Some(ElemType::U8);
                    if is_u8 {
                        top_loop.u8_region_stores = top_loop.u8_region_stores.saturating_add(1);
                    }
                }
                Opcode::CmpEq | Opcode::CmpLt | Opcode::CmpGt | Opcode::CmpLtU => {
                    let is_u8_val = |nid: usize| -> bool {
                        if scratch.node_elems.get(nid).copied() == Some(ElemType::U8) {
                            return true;
                        }
                        unit.get(nid).is_some_and(|f| {
                            f.opcode == Opcode::Cast
                                && scratch.node_elems.get(f.in_a as usize).copied()
                                    == Some(ElemType::U8)
                        })
                    };
                    if is_u8_val(frame.in_a as usize) || is_u8_val(frame.in_b as usize) {
                        top_loop.u8_compares = top_loop.u8_compares.saturating_add(1);
                    }
                }
                _ => {}
            }
        }

        // Maintain control stack & loop stack.
        match frame.opcode {
            Opcode::Func => {
                ctrl_stack.push(Opcode::Func);
            }
            Opcode::Block | Opcode::If => {
                ctrl_depth = ctrl_depth.saturating_add(1);
                ctrl_stack.push(frame.opcode);
            }
            Opcode::Loop => {
                ctrl_depth = ctrl_depth.saturating_add(1);
                ctrl_stack.push(Opcode::Loop);
                loop_stack.push(LoopByteFrame {
                    loop_idx: idx,
                    u8_region_loads: 0,
                    u8_const_loads: 0,
                    u8_region_stores: 0,
                    u8_compares: 0,
                });
            }
            Opcode::End => {
                if let Some(opened) = ctrl_stack.pop() {
                    if opened != Opcode::Func {
                        ctrl_depth = ctrl_depth.saturating_sub(1);
                    }
                    if opened == Opcode::Loop {
                        if let Some(stats) = loop_stack.pop() {
                            let total_byte_mem = stats.u8_region_loads
                                + stats.u8_const_loads
                                + stats.u8_region_stores;
                            if total_byte_mem > 0 {
                                let pattern = if (stats.u8_region_loads + stats.u8_const_loads) >= 1
                                    && stats.u8_region_stores >= 1
                                {
                                    "byte_copy"
                                } else if (stats.u8_region_loads + stats.u8_const_loads) >= 1
                                    && stats.u8_compares >= 1
                                    && stats.u8_region_stores == 0
                                {
                                    "byte_compare"
                                } else {
                                    "byte_scan_or_transform"
                                };
                                let eligible = is_canonical_bulk_u8_loop_shape(
                                    unit,
                                    &scratch.node_elems,
                                    ctx.region_elems,
                                    stats.loop_idx,
                                    idx,
                                );
                                let recommendation = if eligible {
                                    "Loop matches AOT's canonical bulk-u8 copy, compare or scan fast path (8-byte/SIMD lowering); for higher-level string/span operations consider reusing `stdlib/str_buf` helpers (`str::eq_span`, `str::find_substr`, `str::append_input_span`).".to_owned()
                                } else if pattern == "byte_copy" {
                                    "Restructure byte copy into canonical bulk-copy shape (<= 40 nodes: `CmpLt(i, limit) -> MaskNot -> BrIf 1 -> RegionLoad/ConstDataLoad u8x1 -> RegionStore u8x1 -> Add(i, 1) -> LocalSet(i) -> Br 0`) so AOT lowers to the 8-byte/SIMD bulk-copy fast path, or delegate to `stdlib/str_buf` (`str::append_input_span`).".to_owned()
                                } else if pattern == "byte_compare" {
                                    "Restructure byte compare into canonical bulk-eq shape or call `stdlib/str_buf` (`str::eq_span`, `str::find_substr`) to leverage AOT bulk-compare lowering.".to_owned()
                                } else {
                                    "1-byte-per-iteration `u8x1` loop detected; consider a canonical bulk-copy, bulk-eq or byte-scan loop (`RegionLoad u8x1 -> Cast -> 1..=4 x { CmpEq/CmpLt/CmpGt -> If .. End }` with each `If` leaving the loop), 8-byte `i64x1` chunk loads where alignment/bounds allow, or `stdlib/str_buf` span helpers.".to_owned()
                                };
                                byte_loops.push(ScalarByteLoopFinding {
                                    func_id,
                                    func_name: func_name.map(str::to_owned),
                                    loop_node_idx: unit_base_idx + stats.loop_idx,
                                    end_node_idx: unit_base_idx + idx,
                                    body_nodes: idx
                                        .saturating_sub(stats.loop_idx)
                                        .saturating_add(1),
                                    pattern,
                                    u8_region_loads: stats.u8_region_loads,
                                    u8_const_loads: stats.u8_const_loads,
                                    u8_region_stores: stats.u8_region_stores,
                                    u8_compares: stats.u8_compares,
                                    aot_bulk_fast_path_eligible: eligible,
                                    recommendation,
                                });
                            }
                        }
                    }
                }
            }
            _ => {}
        }

        if !is_pure_sink_intervening_frame(frame) {
            prev2_non_pure = prev1_non_pure;
            prev1_non_pure = Some(idx);
        }
    }

    // Finalize Advisor 1 (`dup_const_pool`) for this unit.
    let hoist_count = scratch
        .const_entries
        .iter()
        .filter(|&&(_, count, first_depth)| count >= 2 && (is_func_unit || first_depth > 0))
        .count();
    let allow_hoist = n.saturating_add(hoist_count) <= 65_000;
    let mut dup_const_i64 = 0usize;
    let mut dup_const_f64 = 0usize;
    for &(op, count, first_depth) in &scratch.const_entries {
        if count >= 2 && (allow_hoist && (is_func_unit || first_depth > 0) || first_depth == 0) {
            let extra = usize::try_from(count - 1).unwrap_or(0);
            match op {
                Opcode::ConstI64 => dup_const_i64 = dup_const_i64.saturating_add(extra),
                Opcode::ConstF64 => dup_const_f64 = dup_const_f64.saturating_add(extra),
                _ => {}
            }
        }
    }
    let duplicate_constants = dup_const_i64.saturating_add(dup_const_f64);
    let removable_nodes = duplicate_constants.saturating_add(dead_pure_nodes);
    let dup_const_finding = if removable_nodes > 0 {
        Some(DupConstPoolFuncFinding {
            func_id,
            func_name: func_name.map(str::to_owned),
            dup_const_i64,
            dup_const_f64,
            duplicate_constants,
            dead_pure_nodes,
            removable_nodes,
        })
    } else {
        None
    };

    // Finalize Advisor 3 (`register_spill_pressure`) for this unit.
    let mut gpr_slots: Vec<(usize, u64, u32, u32)> = Vec::new();
    for slot in 0..RUL_MAX_LOCAL_SLOTS {
        if local_used.get(slot).copied().unwrap_or(false)
            && local_elem.get(slot).copied() != Some(ElemType::F64)
        {
            gpr_slots.push((
                slot,
                local_score.get(slot).copied().unwrap_or(0),
                local_loop_refs.get(slot).copied().unwrap_or(0),
                local_total_refs.get(slot).copied().unwrap_or(0),
            ));
        }
    }
    let live_local_slots = gpr_slots.len();
    let gpr_home_budget = if has_call_or_syscall {
        AOT_CALLEE_SAVED_GPR_HOMES
    } else {
        AOT_TOTAL_GPR_HOMES
    };
    let spill_finding = if live_local_slots > gpr_home_budget {
        // Rank matching AOT priority: highest loop-weighted score gets GPR homes first;
        // remaining slots spill to `[rbp - disp]`.
        gpr_slots.sort_by(|a, b| {
            b.1.cmp(&a.1)
                .then_with(|| b.2.cmp(&a.2))
                .then_with(|| a.0.cmp(&b.0))
        });
        let estimated_spilled_slots = live_local_slots.saturating_sub(gpr_home_budget);
        let mut hot_loop_slots: Vec<LocalSlotPressure> = Vec::new();
        for (rank, &(slot, score, loop_refs, total_refs)) in gpr_slots.iter().enumerate() {
            let likely_spilled = rank >= gpr_home_budget;
            if likely_spilled || loop_refs > 0 || rank < 4 {
                hot_loop_slots.push(LocalSlotPressure {
                    slot,
                    score,
                    loop_refs,
                    total_refs,
                    likely_spilled,
                });
            }
            if hot_loop_slots.len() >= 16 {
                break;
            }
        }
        let spilled_names: Vec<String> = gpr_slots
            .iter()
            .skip(gpr_home_budget)
            .take(6)
            .map(|(s, _, _, _)| format!("local {s}"))
            .collect();
        let recommendation = if has_call_or_syscall {
            format!(
                "Function uses {live_local_slots} live GPR locals across Call/FfiCall/Sys* barriers (AOT preserves {AOT_CALLEE_SAVED_GPR_HOMES} callee-saved GPR homes); ~{estimated_spilled_slots} slot(s) ({}) risk spilling to [rbp - disp]. Factor cold/setup code into helper functions or reuse dead local slots.",
                spilled_names.join(", ")
            )
        } else {
            format!(
                "Leaf function uses {live_local_slots} live GPR locals (AOT provides {AOT_TOTAL_GPR_HOMES} total GPR homes); ~{estimated_spilled_slots} slot(s) ({}) risk spilling to [rbp - disp]. Reuse dead local slots or split cold branches into helpers.",
                spilled_names.join(", ")
            )
        };
        Some(RegisterSpillFuncFinding {
            func_id,
            func_name: func_name.map(str::to_owned),
            live_local_slots,
            gpr_home_budget,
            has_call_or_syscall,
            estimated_spilled_slots,
            hot_loop_slots,
            recommendation,
        })
    } else {
        None
    };

    LintUnitResult {
        dup_const_finding,
        branch_sites,
        spill_finding,
        byte_loops,
    }
}

/// Runs all 5 static cost & performance advisors over a verified [`RulProgram`] in $O(N)$ time
/// (`< 2 ms` on single modules).
///
/// When `original_rul` is provided (loaded from `rul_source` or `rul_path`), the
/// `compact_rul_format` advisor compares `original_rul` directly against
/// [`program_to_compact_rul`]; otherwise it compares canonical [`program_to_rul`] against
/// [`program_to_compact_rul`].
#[must_use]
pub fn lint_program(program: &RulProgram, original_rul: Option<&str>) -> LintReport {
    let t0 = Instant::now();
    let chan_is_scalar = scan_chan_is_scalar(program);
    let region_elems = collect_region_elems(program);
    let func_names = collect_func_names(program);
    let func_sigs = collect_func_sigs(program);
    let unit_ctx = LintUnitCtx {
        arenas: &program.arenas,
        chan_is_scalar: &chan_is_scalar,
        region_elems: &region_elems,
    };

    let has_func_nodes = program.nodes.iter().any(|f| f.opcode == Opcode::Func);
    let mut scratch = UnitLintScratch::default();

    let mut dup_funcs: Vec<DupConstPoolFuncFinding> = Vec::new();
    let mut branch_sites: Vec<BrokenBranchFusionSite> = Vec::new();
    let mut spill_funcs: Vec<RegisterSpillFuncFinding> = Vec::new();
    let mut byte_loops: Vec<ScalarByteLoopFinding> = Vec::new();
    let mut func_count = 0usize;

    if has_func_nodes {
        let mut i = 0usize;
        let total = program.nodes.len();
        while i < total {
            let Some(&hdr) = program.nodes.get(i) else {
                break;
            };
            if hdr.opcode == Opcode::Func {
                let start = i;
                let fid = u16::try_from(hdr.in_a).unwrap_or(u16::MAX);
                func_count = func_count.saturating_add(1);
                let mut depth = 1usize;
                i += 1;
                while i < total && depth > 0 {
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
                let unit_slice = program.nodes.get(start..i).unwrap_or(&[]);
                let res = lint_ssa_unit(
                    unit_slice,
                    start,
                    &unit_ctx,
                    Some(fid),
                    func_names.get(&fid).map(String::as_str),
                    func_sigs.get(&fid).copied(),
                    None,
                    &mut scratch,
                );
                if let Some(df) = res.dup_const_finding {
                    dup_funcs.push(df);
                }
                branch_sites.extend(res.branch_sites);
                if let Some(sf) = res.spill_finding {
                    spill_funcs.push(sf);
                }
                byte_loops.extend(res.byte_loops);
            } else {
                i += 1;
            }
        }
    } else {
        let root_opt = if program.nodes.is_empty() {
            None
        } else {
            Some(program.output_node as usize)
        };
        let res = lint_ssa_unit(
            &program.nodes,
            0,
            &unit_ctx,
            None,
            None,
            None,
            root_opt,
            &mut scratch,
        );
        if let Some(df) = res.dup_const_finding {
            dup_funcs.push(df);
        }
        branch_sites.extend(res.branch_sites);
        if let Some(sf) = res.spill_finding {
            spill_funcs.push(sf);
        }
        byte_loops.extend(res.byte_loops);
    }

    // Aggregate Advisor 1 (`dup_const_pool`).
    let mut total_dup_const_i64 = 0usize;
    let mut total_dup_const_f64 = 0usize;
    let mut total_dead_pure_nodes = 0usize;
    for df in &dup_funcs {
        total_dup_const_i64 = total_dup_const_i64.saturating_add(df.dup_const_i64);
        total_dup_const_f64 = total_dup_const_f64.saturating_add(df.dup_const_f64);
        total_dead_pure_nodes = total_dead_pure_nodes.saturating_add(df.dead_pure_nodes);
    }
    let total_duplicate_constants = total_dup_const_i64.saturating_add(total_dup_const_f64);
    let total_removable_nodes = total_duplicate_constants.saturating_add(total_dead_pure_nodes);
    let dup_est_token_savings = total_removable_nodes.saturating_mul(10);
    let dup_rec = if total_removable_nodes > 0 {
        format!(
            "Run `rul_lint_and_optimize` with `output_rl_path`/`output_rul_path` (or `rul opt`) to eliminate {total_duplicate_constants} duplicate constant(s) and {total_dead_pure_nodes} dead pure SSA node(s) ({total_removable_nodes} nodes total)."
        )
    } else {
        "No duplicate constants or dead pure SSA nodes detected.".to_owned()
    };
    let dup_const_pool = DupConstPoolReport {
        total_dup_const_i64,
        total_dup_const_f64,
        total_duplicate_constants,
        total_dead_pure_nodes,
        total_removable_nodes,
        estimated_token_savings: dup_est_token_savings,
        functions: dup_funcs,
        recommendation: dup_rec,
    };

    // Aggregate Advisor 2 (`broken_branch_fusion`).
    let auto_fixable_count = branch_sites.iter().filter(|s| s.auto_fixable).count();
    let branch_rec = if branch_sites.is_empty() {
        "All Cmp*/MaskNot(Cmp*) branch conditions are immediately adjacent to their If/BrIf consumers.".to_owned()
    } else if auto_fixable_count == branch_sites.len() {
        format!(
            "Found {} separated Cmp*/MaskNot(Cmp*) branch site(s); all {} are auto-fixable by `rul_lint_and_optimize` (Pass 3 sinking) to restore AOT cmp+jcc fusion.",
            branch_sites.len(),
            auto_fixable_count
        )
    } else {
        format!(
            "Found {} separated Cmp*/MaskNot(Cmp*) branch site(s) ({auto_fixable_count} auto-fixable by optimizer); move Cmp* immediately before its consuming If/BrIf (avoiding intervening LocalSet/Call/side effects) for zero-materialization AOT branch fusion.",
            branch_sites.len()
        )
    };
    let broken_branch_fusion = BrokenBranchFusionReport {
        auto_fixable_count,
        sites: branch_sites,
        recommendation: branch_rec,
    };

    // Aggregate Advisor 3 (`register_spill_pressure`).
    let spill_rec = if spill_funcs.is_empty() {
        "All functions fit within AOT's GPR home budget (6 callee-saved across calls/syscalls, 10 in leaf functions).".to_owned()
    } else {
        format!(
            "{} function(s) exceed AOT's GPR home budget (6 with Call/FfiCall/Sys*, 10 leaf) and risk spilling loop-carried locals to [rbp - disp]; reuse dead local slots or split cold paths into helper functions.",
            spill_funcs.len()
        )
    };
    let register_spill_pressure = RegisterSpillPressureReport {
        functions: spill_funcs,
        recommendation: spill_rec,
    };

    // Aggregate Advisor 4 (`scalar_byte_loop`).
    let non_bulk_loops = byte_loops
        .iter()
        .filter(|l| !l.aot_bulk_fast_path_eligible)
        .count();
    let byte_loop_rec = if byte_loops.is_empty() {
        "No 1-byte-per-iteration u8x1 scalar loops detected.".to_owned()
    } else if non_bulk_loops > 0 {
        format!(
            "Detected {} u8x1 scalar byte loop(s) ({non_bulk_loops} outside AOT's canonical bulk-u8 fast path); restructure hot byte copy/compare loops into canonical bulk shape or use `stdlib/str_buf` span helpers (`str::eq_span`, `str::find_substr`, `str::append_input_span`).",
            byte_loops.len()
        )
    } else {
        format!(
            "Detected {} u8x1 byte loop(s) matching AOT's canonical bulk-u8 fast path; consider `stdlib/str_buf` span helpers for higher-level string ops.",
            byte_loops.len()
        )
    };
    let scalar_byte_loop = ScalarByteLoopReport {
        loops: byte_loops,
        recommendation: byte_loop_rec,
    };

    // Advisor 5 (`compact_rul_format`).
    let owned_canonical;
    let current_rul = match original_rul {
        Some(src) => src,
        None => {
            owned_canonical = program_to_rul(program);
            &owned_canonical
        }
    };
    let compact_rul = program_to_compact_rul(program);
    let current_chars = current_rul.chars().count();
    let compact_chars = compact_rul.chars().count();
    let char_savings = current_chars.saturating_sub(compact_chars);
    let char_savings_pct = rounded_pct(char_savings, current_chars);
    let current_est_tokens = estimate_bpe_tokens(current_rul);
    let compact_est_tokens = estimate_bpe_tokens(&compact_rul);
    let token_savings = current_est_tokens.saturating_sub(compact_est_tokens);
    let token_savings_pct = rounded_pct(token_savings, current_est_tokens);
    let compact_rec = if token_savings > 0 || char_savings > 0 {
        format!(
            "Emit lossless Compact .rul (`output_rul_path` with `emit_compact_rul: true` or `rul decompile --compact`) to save ~{token_savings} BPE tokens ({token_savings_pct}%) and {char_savings} chars ({char_savings_pct}%)."
        )
    } else {
        "Source is already at or below Compact .rul token density.".to_owned()
    };
    let compact_rul_format = CompactRulFormatReport {
        current_chars,
        compact_chars,
        char_savings,
        char_savings_pct,
        current_est_tokens,
        compact_est_tokens,
        token_savings,
        token_savings_pct,
        recommendation: compact_rec,
    };

    let compact_findings = usize::from(token_savings > 0 || char_savings > 0);
    let total_findings = dup_const_pool
        .functions
        .len()
        .saturating_add(broken_branch_fusion.sites.len())
        .saturating_add(register_spill_pressure.functions.len())
        .saturating_add(scalar_byte_loop.loops.len())
        .saturating_add(compact_findings);

    let estimated_node_savings = dup_const_pool.total_removable_nodes;
    let estimated_token_savings = compact_rul_format
        .token_savings
        .saturating_add(estimated_node_savings.saturating_mul(6));

    let mut recommendations: Vec<String> = Vec::new();
    if !dup_const_pool.functions.is_empty() {
        recommendations.push(dup_const_pool.recommendation.clone());
    }
    if !broken_branch_fusion.sites.is_empty() {
        recommendations.push(broken_branch_fusion.recommendation.clone());
    }
    if !register_spill_pressure.functions.is_empty() {
        recommendations.push(register_spill_pressure.recommendation.clone());
    }
    if !scalar_byte_loop.loops.is_empty() {
        recommendations.push(scalar_byte_loop.recommendation.clone());
    }
    if compact_findings > 0 {
        recommendations.push(compact_rul_format.recommendation.clone());
    }

    let lint_ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);

    LintReport {
        node_count: program.nodes.len(),
        func_count,
        lint_ns,
        total_findings,
        estimated_node_savings,
        estimated_token_savings,
        dup_const_pool,
        broken_branch_fusion,
        register_spill_pressure,
        scalar_byte_loop,
        compact_rul_format,
        recommendations,
    }
}

fn write_opt_u16_json(out: &mut String, val: Option<u16>) {
    match val {
        Some(v) => {
            let _ = write!(out, "{v}");
        }
        None => out.push_str("null"),
    }
}

fn write_opt_str_json(out: &mut String, val: Option<&str>) {
    match val {
        Some(s) => {
            out.push('"');
            out.push_str(&escape_json_string(s));
            out.push('"');
        }
        None => out.push_str("null"),
    }
}

impl LintReport {
    /// Serializes this [`LintReport`] into a deterministic single-line RFC 8259 JSON object.
    #[must_use]
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(1024);
        let _ = write!(
            out,
            "{{\"node_count\":{},\"func_count\":{},\"lint_ns\":{},\"total_findings\":{},\"estimated_node_savings\":{},\"estimated_token_savings\":{},\"advisors\":{{",
            self.node_count,
            self.func_count,
            self.lint_ns,
            self.total_findings,
            self.estimated_node_savings,
            self.estimated_token_savings
        );

        // 1. dup_const_pool
        let d = &self.dup_const_pool;
        let _ = write!(
            out,
            "\"dup_const_pool\":{{\"finding_count\":{},\"total_dup_const_i64\":{},\"total_dup_const_f64\":{},\"total_duplicate_constants\":{},\"total_dead_pure_nodes\":{},\"total_removable_nodes\":{},\"estimated_token_savings\":{},\"functions\":[",
            d.functions.len(),
            d.total_dup_const_i64,
            d.total_dup_const_f64,
            d.total_duplicate_constants,
            d.total_dead_pure_nodes,
            d.total_removable_nodes,
            d.estimated_token_savings
        );
        for (i, f) in d.functions.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str("{\"func_id\":");
            write_opt_u16_json(&mut out, f.func_id);
            out.push_str(",\"func_name\":");
            write_opt_str_json(&mut out, f.func_name.as_deref());
            let _ = write!(
                out,
                ",\"dup_const_i64\":{},\"dup_const_f64\":{},\"duplicate_constants\":{},\"dead_pure_nodes\":{},\"removable_nodes\":{}}}",
                f.dup_const_i64,
                f.dup_const_f64,
                f.duplicate_constants,
                f.dead_pure_nodes,
                f.removable_nodes
            );
        }
        let _ = write!(
            out,
            "],\"recommendation\":\"{}\"}},",
            escape_json_string(&d.recommendation)
        );

        // 2. broken_branch_fusion
        let b = &self.broken_branch_fusion;
        let _ = write!(
            out,
            "\"broken_branch_fusion\":{{\"finding_count\":{},\"auto_fixable_count\":{},\"sites\":[",
            b.sites.len(),
            b.auto_fixable_count
        );
        for (i, s) in b.sites.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str("{\"func_id\":");
            write_opt_u16_json(&mut out, s.func_id);
            out.push_str(",\"func_name\":");
            write_opt_str_json(&mut out, s.func_name.as_deref());
            let _ = write!(
                out,
                ",\"branch_node_idx\":{},\"branch_opcode\":\"{}\",\"cond_node_idx\":{},\"cmp_node_idx\":{},\"cmp_opcode\":\"{}\",\"via_mask_not\":{},\"distance\":{},\"auto_fixable\":{},\"reason\":\"{}\"}}",
                s.branch_node_idx,
                s.branch_opcode,
                s.cond_node_idx,
                s.cmp_node_idx,
                s.cmp_opcode,
                s.via_mask_not,
                s.distance,
                s.auto_fixable,
                s.reason
            );
        }
        let _ = write!(
            out,
            "],\"recommendation\":\"{}\"}},",
            escape_json_string(&b.recommendation)
        );

        // 3. register_spill_pressure
        let r = &self.register_spill_pressure;
        let _ = write!(
            out,
            "\"register_spill_pressure\":{{\"finding_count\":{},\"aot_callee_saved_gprs\":{AOT_CALLEE_SAVED_GPR_HOMES},\"aot_total_gprs\":{AOT_TOTAL_GPR_HOMES},\"max_local_slots\":{RUL_MAX_LOCAL_SLOTS},\"functions\":[",
            r.functions.len()
        );
        for (i, f) in r.functions.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str("{\"func_id\":");
            write_opt_u16_json(&mut out, f.func_id);
            out.push_str(",\"func_name\":");
            write_opt_str_json(&mut out, f.func_name.as_deref());
            let _ = write!(
                out,
                ",\"live_local_slots\":{},\"gpr_home_budget\":{},\"has_call_or_syscall\":{},\"estimated_spilled_slots\":{},\"hot_loop_slots\":[",
                f.live_local_slots,
                f.gpr_home_budget,
                f.has_call_or_syscall,
                f.estimated_spilled_slots
            );
            for (j, hs) in f.hot_loop_slots.iter().enumerate() {
                if j > 0 {
                    out.push(',');
                }
                let _ = write!(
                    out,
                    "{{\"slot\":{},\"score\":{},\"loop_refs\":{},\"total_refs\":{},\"likely_spilled\":{}}}",
                    hs.slot, hs.score, hs.loop_refs, hs.total_refs, hs.likely_spilled
                );
            }
            let _ = write!(
                out,
                "],\"recommendation\":\"{}\"}}",
                escape_json_string(&f.recommendation)
            );
        }
        let _ = write!(
            out,
            "],\"recommendation\":\"{}\"}},",
            escape_json_string(&r.recommendation)
        );

        // 4. scalar_byte_loop
        let sbl = &self.scalar_byte_loop;
        let _ = write!(
            out,
            "\"scalar_byte_loop\":{{\"finding_count\":{},\"loops\":[",
            sbl.loops.len()
        );
        for (i, l) in sbl.loops.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str("{\"func_id\":");
            write_opt_u16_json(&mut out, l.func_id);
            out.push_str(",\"func_name\":");
            write_opt_str_json(&mut out, l.func_name.as_deref());
            let _ = write!(
                out,
                ",\"loop_node_idx\":{},\"end_node_idx\":{},\"body_nodes\":{},\"pattern\":\"{}\",\"u8_region_loads\":{},\"u8_const_loads\":{},\"u8_region_stores\":{},\"u8_compares\":{},\"aot_bulk_fast_path_eligible\":{},\"recommendation\":\"{}\"}}",
                l.loop_node_idx,
                l.end_node_idx,
                l.body_nodes,
                l.pattern,
                l.u8_region_loads,
                l.u8_const_loads,
                l.u8_region_stores,
                l.u8_compares,
                l.aot_bulk_fast_path_eligible,
                escape_json_string(&l.recommendation)
            );
        }
        let _ = write!(
            out,
            "],\"recommendation\":\"{}\"}},",
            escape_json_string(&sbl.recommendation)
        );

        // 5. compact_rul_format
        let c = &self.compact_rul_format;
        let compact_fc = usize::from(c.token_savings > 0 || c.char_savings > 0);
        let _ = write!(
            out,
            "\"compact_rul_format\":{{\"finding_count\":{compact_fc},\"current_chars\":{},\"compact_chars\":{},\"char_savings\":{},\"char_savings_pct\":{},\"current_est_tokens\":{},\"compact_est_tokens\":{},\"token_savings\":{},\"token_savings_pct\":{},\"recommendation\":\"{}\"}}",
            c.current_chars,
            c.compact_chars,
            c.char_savings,
            c.char_savings_pct,
            c.current_est_tokens,
            c.compact_est_tokens,
            c.token_savings,
            c.token_savings_pct,
            escape_json_string(&c.recommendation)
        );

        out.push_str("},\"recommendations\":[");
        for (i, rec) in self.recommendations.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push('"');
            out.push_str(&escape_json_string(rec));
            out.push('"');
        }
        out.push_str("]}");
        out
    }
}
