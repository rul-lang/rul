//! Bridge transpiler, symbolic emitter, and human-auditable disassembler for `.rl` binaries.
//!
//! While the Rul Core Engine operates exclusively on flat 128-bit `.rl` binaries,
//! current text-trained LLMs benefit from semantic attention anchors (`"$prices"`, `"$mask"`)
//! during emission. [`SymbolicGraphBuilder`] lets an AI Agent emit symbolic node names that
//! are stripped into pure `u32` flat indices when packed into `.rl`.

use std::collections::{HashMap, HashSet};
use std::fmt::{self, Write as _};

use crate::bytecode::{
    is_valid_c_export_sym_name, is_valid_ffi_lib_name, is_valid_ffi_sym_name,
    is_valid_link_symbol_name, ArenaDescriptor, ChanKind, ElemType, ExecPolicy, ExportMetadata,
    ExportParamKind, ExportRetKind, ExportSymbol, FfiBufMode, FfiImport, FfiMetadata, FfiParamKind,
    FfiRetKind, LinkDirection, LinkMetadata, LinkSymbol, LinkSymbolKind, NodeFrame, Opcode,
    ProofEntry, ProofRuleKind, RegionRole, RegionState, RulProgram, ScheduleHint, SimdWidth,
    TokenMode, TokenOp, TypeLane, CALL_ARG_SENTINEL, CAP_CLOCK, CAP_DIVERGE, CAP_FFI, CAP_FS_READ,
    CAP_FS_WRITE, CAP_GPU_DISPATCH, CAP_NET, CAP_NET_RING, CAP_NONE, CAP_STDIO, CAP_STORAGE_DMA,
    CAP_TASK, FFI_IMPORT_WORKER_SAFE, MAX_CHAN_SLOTS, MAX_C_EXPORT_ARITY, MAX_FFI_ARITY,
    MAX_REGION_SLOTS, REGION_FOOTPRINT_NONE,
};

/// Error returned when resolving symbolic labels in [`SymbolicGraphBuilder`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TranspileError {
    /// Referenced symbolic node label was never defined.
    UnknownSymbol(String),
    /// Duplicate symbolic label definition.
    DuplicateSymbol(String),
    /// `Opcode::Fma` operand `b` or `c` node index exceeds the 16-bit packed limit (`65,535`).
    FmaOperandIndexOverflow {
        /// Symbolic label or operand token.
        symbol: String,
        /// Resolved 32-bit node index (`> 65,535`).
        node_idx: u32,
    },
}

impl fmt::Display for TranspileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownSymbol(sym) => write!(f, "unknown symbolic label: {sym}"),
            Self::DuplicateSymbol(sym) => write!(f, "duplicate symbolic label: {sym}"),
            Self::FmaOperandIndexOverflow { symbol, node_idx } => write!(
                f,
                "Fma operand '{symbol}' resolved to node index {node_idx}, exceeding u16::MAX (65535)"
            ),
        }
    }
}

impl std::error::Error for TranspileError {}

/// Symbolic builder that allows an AI Agent to use short semantic anchors (`"$tx"`, `"$mask"`)
/// while emitting a pure binary `.rl` program with zero ASCII strings in the final image.
#[derive(Debug, Default)]
pub struct SymbolicGraphBuilder {
    capability_mask: u64,
    arenas: Vec<ArenaDescriptor>,
    proofs: Vec<ProofEntry>,
    nodes: Vec<NodeFrame>,
    symbols: HashMap<String, u32>,
}

impl SymbolicGraphBuilder {
    /// Creates a new symbolic builder with the given hardware `capability_mask`.
    #[must_use]
    pub fn new(capability_mask: u64) -> Self {
        Self {
            capability_mask,
            arenas: Vec::new(),
            proofs: Vec::new(),
            nodes: Vec::new(),
            symbols: HashMap::new(),
        }
    }

    /// Declares a columnar `Arena` and returns its `arena_id`.
    pub fn add_arena(&mut self, element_count: u32, type_lane: TypeLane, mutable: bool) -> u32 {
        let arena_id = u32::try_from(self.arenas.len()).unwrap_or(0);
        self.arenas.push(ArenaDescriptor {
            arena_id,
            element_count,
            type_lane,
            mutable,
            alignment: 64,
            initial_version: 1,
        });
        arena_id
    }

    /// Adds a sidecar [`ProofEntry`] and returns its 1-based `proof_idx`.
    pub fn add_proof(&mut self, entry: ProofEntry) -> u8 {
        self.proofs.push(entry);
        u8::try_from(self.proofs.len()).unwrap_or(0)
    }

    fn register_symbol(&mut self, label: &str, frame: NodeFrame) -> Result<u32, TranspileError> {
        if self.symbols.contains_key(label) {
            return Err(TranspileError::DuplicateSymbol(label.to_owned()));
        }
        let idx = u32::try_from(self.nodes.len()).unwrap_or(0);
        self.nodes.push(frame);
        self.symbols.insert(label.to_owned(), idx);
        Ok(idx)
    }

    /// Resolves a symbolic label to its flat `u32` node index.
    ///
    /// # Errors
    /// Returns [`TranspileError::UnknownSymbol`] if `label` has not been emitted.
    pub fn resolve(&self, label: &str) -> Result<u32, TranspileError> {
        self.symbols
            .get(label)
            .copied()
            .ok_or_else(|| TranspileError::UnknownSymbol(label.to_owned()))
    }

    /// Emits an [`Opcode::ArenaInput`] node with a read lease and binds it to `label`.
    ///
    /// # Errors
    /// Returns [`TranspileError`] if `label` is duplicated.
    pub fn emit_arena_input(
        &mut self,
        label: &str,
        arena_id: u32,
        version: u16,
        schedule: ScheduleHint,
    ) -> Result<u32, TranspileError> {
        let arena_u16 = u16::try_from(arena_id).unwrap_or(0);
        self.register_symbol(
            label,
            NodeFrame {
                opcode: Opcode::ArenaInput,
                type_lane: TypeLane::F64X8,
                schedule,
                proof_idx: 0,
                token_op: TokenOp::read_lease(arena_u16, version),
                in_a: arena_id,
                in_b: 0,
            },
        )
    }

    /// Emits an [`Opcode::ConstF64`] scalar node and binds it to `label`.
    ///
    /// # Errors
    /// Returns [`TranspileError`] if `label` is duplicated.
    pub fn emit_const_f64(
        &mut self,
        label: &str,
        value: f64,
        schedule: ScheduleHint,
    ) -> Result<u32, TranspileError> {
        self.register_symbol(label, NodeFrame::const_f64(value, schedule))
    }

    /// Emits a binary operation node referencing two prior symbolic labels (`in_a_sym`, `in_b_sym`).
    ///
    /// # Errors
    /// Returns [`TranspileError`] if either input symbol is unknown or `label` is duplicated.
    pub fn emit_binary_op(
        &mut self,
        label: &str,
        opcode: Opcode,
        type_lane: TypeLane,
        in_a_sym: &str,
        in_b_sym: &str,
        schedule: ScheduleHint,
    ) -> Result<u32, TranspileError> {
        let in_a = self.resolve(in_a_sym)?;
        let in_b = self.resolve(in_b_sym)?;
        self.register_symbol(
            label,
            NodeFrame {
                opcode,
                type_lane,
                schedule,
                proof_idx: 0,
                token_op: TokenOp::PURE,
                in_a,
                in_b,
            },
        )
    }

    /// Emits a ternary [`Opcode::Fma`] node (`in_a_sym * in_b_sym + in_c_sym`).
    ///
    /// # Errors
    /// Returns [`TranspileError`] if any input symbol is unknown or `label` is duplicated.
    pub fn emit_fma_op(
        &mut self,
        label: &str,
        type_lane: TypeLane,
        in_a_sym: &str,
        in_b_sym: &str,
        in_c_sym: &str,
        schedule: ScheduleHint,
    ) -> Result<u32, TranspileError> {
        let in_a = self.resolve(in_a_sym)?;
        let in_b = self.resolve(in_b_sym)?;
        let in_c = self.resolve(in_c_sym)?;
        let b16 = u16::try_from(in_b).map_err(|_e| TranspileError::FmaOperandIndexOverflow {
            symbol: in_b_sym.to_owned(),
            node_idx: in_b,
        })?;
        let c16 = u16::try_from(in_c).map_err(|_e| TranspileError::FmaOperandIndexOverflow {
            symbol: in_c_sym.to_owned(),
            node_idx: in_c,
        })?;
        self.register_symbol(label, NodeFrame::fma(type_lane, in_a, b16, c16, schedule))
    }

    /// Emits a unary reduction or assertion node referencing `in_a_sym`.
    ///
    /// # Errors
    /// Returns [`TranspileError`] if `in_a_sym` is unknown or `label` is duplicated.
    pub fn emit_unary_op(
        &mut self,
        label: &str,
        opcode: Opcode,
        type_lane: TypeLane,
        in_a_sym: &str,
        schedule: ScheduleHint,
    ) -> Result<u32, TranspileError> {
        let in_a = self.resolve(in_a_sym)?;
        self.register_symbol(
            label,
            NodeFrame {
                opcode,
                type_lane,
                schedule,
                proof_idx: 0,
                token_op: TokenOp::PURE,
                in_a,
                in_b: 0,
            },
        )
    }

    /// Emits a bounds-proven [`Opcode::ArenaSlice`] node referencing `in_a_sym` and `proof_idx`.
    ///
    /// # Errors
    /// Returns [`TranspileError`] if `in_a_sym` is unknown or `label` is duplicated.
    pub fn emit_slice(
        &mut self,
        label: &str,
        in_a_sym: &str,
        proof_idx: u8,
        schedule: ScheduleHint,
    ) -> Result<u32, TranspileError> {
        let in_a = self.resolve(in_a_sym)?;
        self.register_symbol(
            label,
            NodeFrame {
                opcode: Opcode::ArenaSlice,
                type_lane: TypeLane::F64X8,
                schedule,
                proof_idx,
                token_op: TokenOp::PURE,
                in_a,
                in_b: 0,
            },
        )
    }

    /// Emits an indirect [`Opcode::Gather`] node (`target_sym[indices_sym]`) proven by `proof_idx`.
    ///
    /// # Errors
    /// Returns [`TranspileError`] if either symbol is unknown or `label` is duplicated.
    pub fn emit_gather(
        &mut self,
        label: &str,
        target_sym: &str,
        indices_sym: &str,
        proof_idx: u8,
        schedule: ScheduleHint,
    ) -> Result<u32, TranspileError> {
        let in_a = self.resolve(target_sym)?;
        let in_b = self.resolve(indices_sym)?;
        self.register_symbol(
            label,
            NodeFrame {
                opcode: Opcode::Gather,
                type_lane: TypeLane::F64X8,
                schedule,
                proof_idx,
                token_op: TokenOp::PURE,
                in_a,
                in_b,
            },
        )
    }

    /// Emits an in-place [`Opcode::ArenaMutate`] node that consumes `AffineToken(arena_id, version)`.
    ///
    /// # Errors
    /// Returns [`TranspileError`] if `val_sym` is unknown or `label` is duplicated.
    pub fn emit_mutate(
        &mut self,
        label: &str,
        arena_id: u32,
        version: u16,
        val_sym: &str,
        schedule: ScheduleHint,
    ) -> Result<u32, TranspileError> {
        let in_b = self.resolve(val_sym)?;
        let arena_u16 = u16::try_from(arena_id).unwrap_or(0);
        self.register_symbol(
            label,
            NodeFrame {
                opcode: Opcode::ArenaMutate,
                type_lane: TypeLane::F64X8,
                schedule,
                proof_idx: 0,
                token_op: TokenOp::affine_consume(arena_u16, version),
                in_a: arena_id,
                in_b,
            },
        )
    }

    /// Finalizes the builder into a pure binary [`RulProgram`] with `output_sym` as primary output.
    ///
    /// # Errors
    /// Returns [`TranspileError`] if `output_sym` is unknown.
    pub fn finish(self, output_sym: &str) -> Result<RulProgram, TranspileError> {
        let output_node = self.resolve(output_sym)?;
        Ok(RulProgram {
            capability_mask: self.capability_mask,
            arenas: self.arenas,
            proofs: self.proofs,
            nodes: self.nodes,
            output_node,
            const_data: Vec::new(),
            link_meta: Vec::new(),
            ffi_meta: Vec::new(),
            export_meta: Vec::new(),
        })
    }
}

/// Disassembles a binary [`RulProgram`] into a human-auditable table (`rul inspect`).
#[must_use]
pub fn disassemble_rl(program: &RulProgram) -> String {
    let mut out = String::new();
    let total_bytes = program.to_rl_bytes().len();
    let hash = program.compute_graph_hash();
    let magic_label = if program.requires_v1_1_container() {
        "RUL\\x00\\x01\\x01\\x00\\x00"
    } else {
        "RUL\\x00\\x01\\x00\\x00\\x00"
    };

    let _ = writeln!(
        out,
        "=== RUL (.rl) BINARY GRAPH AUDIT ({total_bytes} bytes total) ==="
    );
    let _ = writeln!(
        out,
        "HEADER : Magic=\"{magic_label}\" | Hash={hash:#018x} | CapMask={:#06x} | Output=Node({}) | ConstData={}B | LinkMeta={}B | FfiMeta={}B | ExportMeta={}B",
        program.capability_mask,
        program.output_node,
        program.const_data.len(),
        program.link_meta.len(),
        program.ffi_meta.len(),
        program.export_meta.len()
    );

    if let Ok(ffi_meta) = program.decode_ffi_meta() {
        for (idx, imp) in ffi_meta.imports.iter().enumerate() {
            let lib = ffi_meta
                .libs
                .get(usize::from(imp.lib_idx))
                .map_or("<invalid>", String::as_str);
            let params_s = format_ffi_params(imp.arity, &imp.params);
            let ret_s = format_ffi_ret(imp.ret);
            let ws_tag = if imp.is_worker_safe() {
                " [worker_safe]"
            } else {
                ""
            };
            let _ = writeln!(
                out,
                "FFI[{idx}]: Lib=\"{lib}\" | Sym=\"{}\" | Params={params_s} | Ret={ret_s}{ws_tag}",
                imp.sym
            );
        }
    }

    if let Ok(export_meta) = program.decode_export_meta() {
        for (idx, exp) in export_meta.exports.iter().enumerate() {
            let params_s = format_c_export_params(exp.c_arity, &exp.params, &exp.bound_slots);
            let ret_s = format_c_export_ret(exp.ret);
            let _ = writeln!(
                out,
                "C_EXPORT[{idx}]: Func={} | Sym=\"{}\" | Params={params_s} | Ret={ret_s}",
                exp.func_id, exp.sym
            );
        }
    }

    for arena in &program.arenas {
        let _ = writeln!(
            out,
            "ARENA[{}]: Len={} | Type={:?}/{:?} | Mutable={} | Align={}B | InitToken=v{}",
            arena.arena_id,
            arena.element_count,
            arena.type_lane.elem,
            arena.type_lane.width,
            arena.mutable,
            arena.alignment,
            arena.initial_version
        );
    }

    for (idx, proof) in program.proofs.iter().enumerate() {
        if proof.rule_kind == ProofRuleKind::FuncProofBase {
            let _ = writeln!(
                out,
                "PROOF[{}]: Rule=FuncProofBase | Func={} | Window=[{}..+{}) | Witness={}",
                idx + 1,
                proof.target_arena,
                proof.bound_lo,
                proof.bound_hi,
                proof.witness_node
            );
        } else {
            let _ = writeln!(
                out,
                "PROOF[{}]: Rule={:?} | Target=Arena({}) | Bounds=[{}..{}]",
                idx + 1,
                proof.rule_kind,
                proof.target_arena,
                proof.bound_lo,
                proof.bound_hi
            );
        }
    }

    let _ = writeln!(
        out,
        "--------------------------------------------------------------------------------"
    );
    let _ = writeln!(
        out,
        "NODE | OPCODE         | TYPE/LANE   | SCHEDULE (GRP/POL) | PROOF | TOKEN          | INPUTS"
    );
    let _ = writeln!(
        out,
        "--------------------------------------------------------------------------------"
    );

    for (idx, frame) in program.nodes.iter().enumerate() {
        let inputs = if frame.opcode == Opcode::ConstF64 {
            format!("const={:.4}", frame.decode_const_f64())
        } else if frame.opcode == Opcode::ConstI64 {
            format!("const_i64={}", frame.decode_const_i64())
        } else if frame.opcode == Opcode::Fma {
            let (b, c) = frame.decode_fma_bc();
            format!("in_a={}, in_b={b}, in_c={c}", frame.in_a)
        } else if frame.opcode == Opcode::RegionStore {
            let (idx_node, val_node) = frame.decode_u16_pair();
            format!("slot={}, idx={idx_node}, val={val_node}", frame.in_a)
        } else if frame.opcode == Opcode::RegionColumn {
            if frame.in_b == u32::from(CALL_ARG_SENTINEL) {
                format!("slot={}, len=region_len", frame.in_a)
            } else {
                format!("slot={}, len={}", frame.in_a, frame.in_b)
            }
        } else if frame.opcode == Opcode::RegionColumnStore {
            let (slot, len_raw) = frame.decode_in_a_u16_pair();
            if len_raw == u32::from(CALL_ARG_SENTINEL) {
                format!("slot={slot}, len=region_len, val={}", frame.in_b)
            } else {
                format!("slot={slot}, len={len_raw}, val={}", frame.in_b)
            }
        } else if frame.opcode == Opcode::RegionMove {
            format!("src={}, dst={}", frame.in_a, frame.in_b)
        } else if matches!(
            frame.opcode,
            Opcode::RegionLease | Opcode::RegionEndLease | Opcode::RegionDrop
        ) {
            format!("slot={}", frame.in_a)
        } else if frame.opcode == Opcode::Func {
            format!("func_id={}", frame.in_a)
        } else if frame.opcode == Opcode::Return {
            format!("ret_val={}", frame.in_a)
        } else if matches!(frame.opcode, Opcode::Call | Opcode::TaskSpawn) {
            let (arg0, arg1) = frame.decode_u16_pair();
            format!("func_id={}, arg0={arg0}, arg1={arg1}", frame.in_a)
        } else if frame.opcode == Opcode::CallArg {
            if frame.proof_idx == 1 {
                let (arg3, arg4) = frame.decode_in_a_u16_pair();
                let (arg5, _extra) = frame.decode_u16_pair();
                format!("arg3={arg3}, arg4={arg4}, arg5={arg5}")
            } else {
                match program.nodes.get(idx + 1).map(|f| f.opcode) {
                    Some(Opcode::SysOpenAt) => {
                        let (p_off, p_len) = frame.decode_in_a_u16_pair();
                        let (flags, mode) = frame.decode_u16_pair();
                        format!("path_off={p_off}, path_len={p_len}, flags={flags}, mode={mode}")
                    }
                    Some(Opcode::SysStat) => {
                        let (p_off, p_len) = frame.decode_in_a_u16_pair();
                        format!("path_off={p_off}, path_len={p_len}, flags={}", frame.in_b)
                    }
                    Some(Opcode::SysSendTo) => {
                        let (addr_slot, addr_off) = frame.decode_in_a_u16_pair();
                        format!(
                            "addr_slot={addr_slot}, addr_off={addr_off}, addr_len={}",
                            frame.in_b
                        )
                    }
                    Some(Opcode::SysRecvFrom) => {
                        let (addr_slot, addr_off) = frame.decode_in_a_u16_pair();
                        format!(
                            "addr_slot={addr_slot}, addr_off={addr_off}, addr_max_len={}",
                            frame.in_b
                        )
                    }
                    Some(Opcode::SysEpollCtl) => {
                        format!("events={}, token={}", frame.in_a, frame.in_b)
                    }
                    Some(Opcode::SysEpollWait) => {
                        format!("max_events={}, timeout_ms={}", frame.in_a, frame.in_b)
                    }
                    _ => format!("arg2={}, arg3={}", frame.in_a, frame.in_b),
                }
            }
        } else if frame.opcode == Opcode::SysArgc {
            "argc".to_owned()
        } else if frame.opcode == Opcode::SysArgv {
            let (arg_idx, dst_slot) = frame.decode_in_a_u16_pair();
            let (dst_off, max_len) = frame.decode_u16_pair();
            format!("idx={arg_idx}, slot={dst_slot}, off={dst_off}, max_len={max_len}")
        } else if frame.opcode == Opcode::SysOpenAt {
            format!("dirfd={}, path_slot={}", frame.in_a, frame.in_b)
        } else if frame.opcode == Opcode::SysRead {
            let (fd, dst_slot) = frame.decode_in_a_u16_pair();
            let (dst_off, len) = frame.decode_u16_pair();
            format!("fd={fd}, slot={dst_slot}, off={dst_off}, len={len}")
        } else if frame.opcode == Opcode::SysWrite {
            let (fd, src_slot) = frame.decode_in_a_u16_pair();
            let (src_off, len) = frame.decode_u16_pair();
            format!("fd={fd}, slot={src_slot}, off={src_off}, len={len}")
        } else if frame.opcode == Opcode::SysClose {
            format!("fd={}", frame.in_a)
        } else if frame.opcode == Opcode::SysStat {
            let (fd_or_dirfd, path_slot) = frame.decode_in_a_u16_pair();
            let (out_slot, out_off) = frame.decode_u16_pair();
            if path_slot == u32::from(CALL_ARG_SENTINEL) {
                format!("fd={fd_or_dirfd}, path=none, out_slot={out_slot}, out_off={out_off}")
            } else {
                format!("dirfd={fd_or_dirfd}, path_slot={path_slot}, out_slot={out_slot}, out_off={out_off}")
            }
        } else if frame.opcode == Opcode::SysClockGettime {
            format!("clock_id={}", frame.in_a)
        } else if frame.opcode == Opcode::SysExit {
            format!("code={}", frame.in_a)
        } else if frame.opcode == Opcode::SysSocket {
            let (domain, sock_type) = frame.decode_in_a_u16_pair();
            format!("domain={domain}, type={sock_type}, flags={}", frame.in_b)
        } else if frame.opcode == Opcode::SysSetsockopt {
            let (fd, opt_kind) = frame.decode_in_a_u16_pair();
            format!("fd={fd}, opt_kind={opt_kind}, val={}", frame.in_b)
        } else if frame.opcode == Opcode::SysBind {
            let (fd, addr_slot) = frame.decode_in_a_u16_pair();
            let (addr_off, addr_len) = frame.decode_u16_pair();
            format!("fd={fd}, addr_slot={addr_slot}, addr_off={addr_off}, addr_len={addr_len}")
        } else if frame.opcode == Opcode::SysListen {
            format!("fd={}, backlog={}", frame.in_a, frame.in_b)
        } else if frame.opcode == Opcode::SysAccept {
            let (fd, addr_slot) = frame.decode_in_a_u16_pair();
            let (addr_off, flags) = frame.decode_u16_pair();
            if addr_slot == u32::from(CALL_ARG_SENTINEL) {
                format!("fd={fd}, addr=none, flags={flags}")
            } else {
                format!("fd={fd}, addr_slot={addr_slot}, addr_off={addr_off}, flags={flags}")
            }
        } else if frame.opcode == Opcode::SysConnect {
            let (fd, addr_slot) = frame.decode_in_a_u16_pair();
            let (addr_off, addr_len) = frame.decode_u16_pair();
            format!("fd={fd}, addr_slot={addr_slot}, addr_off={addr_off}, addr_len={addr_len}")
        } else if frame.opcode == Opcode::SysGetsockname {
            let (fd, addr_slot) = frame.decode_in_a_u16_pair();
            let (addr_off, max_len) = frame.decode_u16_pair();
            format!("fd={fd}, addr_slot={addr_slot}, addr_off={addr_off}, max_len={max_len}")
        } else if matches!(frame.opcode, Opcode::SysSendTo | Opcode::SysRecvFrom) {
            let (fd, buf_slot) = frame.decode_in_a_u16_pair();
            let (buf_off, buf_len) = frame.decode_u16_pair();
            format!("fd={fd}, buf_slot={buf_slot}, buf_off={buf_off}, buf_len={buf_len}")
        } else if frame.opcode == Opcode::SysEpollCreate {
            format!("flags={}", frame.in_a)
        } else if frame.opcode == Opcode::SysEpollCtl {
            let (epfd, op) = frame.decode_in_a_u16_pair();
            format!("epfd={epfd}, op={op}, fd={}", frame.in_b)
        } else if frame.opcode == Opcode::SysEpollWait {
            let (epfd, out_slot) = frame.decode_in_a_u16_pair();
            format!("epfd={epfd}, out_slot={out_slot}, out_off={}", frame.in_b)
        } else if matches!(frame.opcode, Opcode::ChanSend | Opcode::ChanTrySend) {
            format!("chan={}, val_or_slot={}", frame.in_a, frame.in_b)
        } else if matches!(frame.opcode, Opcode::ChanRecv | Opcode::ChanTryRecv) {
            format!("chan={}, dst_slot={}", frame.in_a, frame.in_b)
        } else if frame.opcode == Opcode::ChanRecvVal {
            "last_val".to_owned()
        } else if frame.opcode == Opcode::ChanClose {
            format!("chan={}", frame.in_a)
        } else if frame.opcode == Opcode::SysEventfd {
            format!("initval={}, flags={}", frame.in_a, frame.in_b)
        } else if frame.opcode == Opcode::ChanBindEventfd {
            format!("chan={}, evfd={}", frame.in_a, frame.in_b)
        } else if frame.opcode == Opcode::TaskSpawn {
            let (arg0, arg1) = frame.decode_u16_pair();
            format!("func={}, arg0={arg0}, arg1={arg1}", frame.in_a)
        } else if frame.opcode == Opcode::TaskJoin {
            format!("handle={}", frame.in_a)
        } else if frame.opcode == Opcode::TaskSelf {
            "self".to_owned()
        } else if frame.opcode == Opcode::SysCpuCount {
            "cpu_count".to_owned()
        } else if frame.opcode == Opcode::FfiBuf {
            let (slot, mode_raw) = frame.decode_in_a_u16_pair();
            let (off_node, len_node) = frame.decode_u16_pair();
            let mode_s = u16::try_from(mode_raw)
                .ok()
                .and_then(FfiBufMode::from_u16)
                .map_or_else(
                    || mode_raw.to_string(),
                    |m| format_ffi_buf_mode(m).to_owned(),
                );
            format!("slot={slot}, mode={mode_s}, off={off_node}, len={len_node}")
        } else if frame.opcode == Opcode::FfiCall {
            let (ffi_id, arg0) = frame.decode_in_a_u16_pair();
            let (arg1, arg2) = frame.decode_u16_pair();
            format!("ffi_id={ffi_id}, arg0={arg0}, arg1={arg1}, arg2={arg2}")
        } else if frame.opcode == Opcode::ConstDataLen {
            format!("seg={}", frame.in_a)
        } else if frame.opcode == Opcode::ConstDataLoad {
            format!("seg={}, idx={}", frame.in_a, frame.in_b)
        } else if frame.opcode == Opcode::BrTable {
            format!("sel={}, table={}", frame.in_a, frame.in_b)
        } else if frame.opcode == Opcode::CallIndirect {
            let (table_id, idx_node) = frame.decode_in_a_u16_pair();
            let (arg0, arg1) = frame.decode_u16_pair();
            format!("table={table_id}, idx={idx_node}, arg0={arg0}, arg1={arg1}")
        } else {
            format!("in_a={}, in_b={}", frame.in_a, frame.in_b)
        };
        let _ = writeln!(
            out,
            "#{idx:<3} | {:<14} | {:<4?}/{:<6?} | Grp={} / {:<10?} | #{:<4} | {:<14} | {inputs}",
            format!("{:?}", frame.opcode),
            frame.type_lane.elem,
            frame.type_lane.width,
            frame.schedule.fusion_group,
            frame.schedule.policy,
            frame.proof_idx,
            format!(
                "{:?}(A{},v{})",
                frame.token_op.mode, frame.token_op.arena_id, frame.token_op.version
            ),
        );
    }

    out
}

/// Error returned when parsing or assembling a flat `.rls` symbolic text program.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RlsError {
    /// Syntax or token error on a specific 1-based line number.
    LineParse {
        /// 1-based line index.
        line: usize,
        /// Diagnostic description.
        message: String,
    },
    /// Symbol resolution error.
    Symbol(TranspileError),
    /// Program contains zero instruction nodes.
    EmptyProgram,
}

impl fmt::Display for RlsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LineParse { line, message } => {
                write!(f, ".rls parse error at line {line}: {message}")
            }
            Self::Symbol(e) => write!(f, ".rls symbol error: {e}"),
            Self::EmptyProgram => write!(f, ".rls program contains no instruction nodes"),
        }
    }
}

impl std::error::Error for RlsError {}

/// Decompiles a binary [`RulProgram`] into the canonical flat `.rls` text representation.
///
/// The emitted `.rls` text is 100% lossless and round-trips through [`assemble_rls`].
#[must_use]
pub fn program_to_rls(program: &RulProgram) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "# Rul Flat Symbolic IR (.rls)");
    let _ = writeln!(out, "cap {:#x}", program.capability_mask);

    for arena in &program.arenas {
        let _ = writeln!(
            out,
            "arena {} len={} lane={} mut={} align={} ver={}",
            arena.arena_id,
            arena.element_count,
            format_type_lane(arena.type_lane),
            arena.mutable,
            arena.alignment,
            arena.initial_version
        );
    }

    let contiguous_const = const_data_is_contiguous_partition(program);
    if !program.const_data.is_empty() && !contiguous_const {
        let _ = writeln!(
            out,
            "const_data hex \"{}\"",
            encode_hex(&program.const_data)
        );
    }
    if !program.link_meta.is_empty() {
        let emitted_structured = LinkMetadata::from_bytes(&program.link_meta)
            .ok()
            .filter(|meta| {
                !meta.entries.is_empty()
                    && meta.to_bytes().ok().as_deref() == Some(program.link_meta.as_slice())
            })
            .map(|meta| {
                for sym in &meta.entries {
                    let dir_s = match sym.direction {
                        LinkDirection::Export => "export",
                        LinkDirection::Import => "import",
                    };
                    let kind_s = match sym.kind {
                        LinkSymbolKind::Func => "func",
                        LinkSymbolKind::Region => "region",
                        LinkSymbolKind::Chan => "chan",
                    };
                    let _ = writeln!(out, "{dir_s} {kind_s} {} {}", sym.name, sym.local_id);
                }
            })
            .is_some();
        if !emitted_structured {
            let _ = writeln!(out, "link_meta hex \"{}\"", encode_hex(&program.link_meta));
        }
    }
    if !program.ffi_meta.is_empty() {
        let emitted_structured = FfiMetadata::from_bytes(&program.ffi_meta)
            .ok()
            .filter(|meta| {
                !meta.imports.is_empty()
                    && ffi_libs_in_first_seen_order(meta)
                    && meta.to_bytes().ok().as_deref() == Some(program.ffi_meta.as_slice())
            })
            .map(|meta| {
                for (id, imp) in meta.imports.iter().enumerate() {
                    if let Some(lib) = meta.libs.get(usize::from(imp.lib_idx)) {
                        let params_s = format_ffi_params(imp.arity, &imp.params);
                        let ret_s = format_ffi_ret(imp.ret);
                        let ws_s = if imp.is_worker_safe() {
                            " worker_safe=true"
                        } else {
                            ""
                        };
                        let _ = writeln!(
                            out,
                            "ffi {id} lib=\"{lib}\" sym=\"{}\" params={params_s} ret={ret_s}{ws_s}",
                            imp.sym
                        );
                    }
                }
            })
            .is_some();
        if !emitted_structured {
            let _ = writeln!(out, "ffi_meta hex \"{}\"", encode_hex(&program.ffi_meta));
        }
    }
    if !program.export_meta.is_empty() {
        let emitted_structured = ExportMetadata::from_bytes(&program.export_meta)
            .ok()
            .filter(|meta| {
                !meta.exports.is_empty()
                    && meta.to_bytes().ok().as_deref() == Some(program.export_meta.as_slice())
            })
            .map(|meta| {
                for (id, exp) in meta.exports.iter().enumerate() {
                    let params_s =
                        format_c_export_params(exp.c_arity, &exp.params, &exp.bound_slots);
                    let ret_s = format_c_export_ret(exp.ret);
                    let _ = writeln!(
                        out,
                        "c_export {id} func={} sym=\"{}\" params={params_s} ret={ret_s}",
                        exp.func_id, exp.sym
                    );
                }
            })
            .is_some();
        if !emitted_structured {
            let _ = writeln!(
                out,
                "export_meta hex \"{}\"",
                encode_hex(&program.export_meta)
            );
        }
    }

    for (idx, proof) in program.proofs.iter().enumerate() {
        if contiguous_const {
            match proof.rule_kind {
                ProofRuleKind::ConstDataSeg => {
                    let lo = proof.bound_lo as usize;
                    let hi = lo.saturating_add(proof.bound_hi as usize);
                    if let Some(slice) = program.const_data.get(lo..hi) {
                        if is_printable_rls_string(slice) {
                            let _ = writeln!(
                                out,
                                "data seg {} \"{}\"",
                                proof.target_arena,
                                escape_rls_string(slice)
                            );
                        } else {
                            let _ = writeln!(
                                out,
                                "data seg {} hex \"{}\"",
                                proof.target_arena,
                                encode_hex(slice)
                            );
                        }
                        continue;
                    }
                }
                ProofRuleKind::BrTableSpec => {
                    let lo = proof.bound_lo as usize;
                    let byte_len = (proof.bound_hi as usize).saturating_mul(4);
                    if let Some(slice) = program.const_data.get(lo..lo.saturating_add(byte_len)) {
                        let mut targets = String::new();
                        for (i, chunk) in slice.as_chunks::<4>().0.iter().enumerate() {
                            if i > 0 {
                                targets.push(',');
                            }
                            let d = u32::from_le_bytes(*chunk);
                            let _ = write!(targets, "{d}");
                        }
                        let _ = writeln!(
                            out,
                            "br_table {} default={} targets={targets}",
                            proof.witness_node, proof.target_arena
                        );
                        continue;
                    }
                }
                ProofRuleKind::CallTable => {
                    let lo = proof.bound_lo as usize;
                    let byte_len = (proof.bound_hi as usize).saturating_mul(4);
                    if let Some(slice) = program.const_data.get(lo..lo.saturating_add(byte_len)) {
                        let mut funcs = String::new();
                        for (i, chunk) in slice.as_chunks::<4>().0.iter().enumerate() {
                            if i > 0 {
                                funcs.push(',');
                            }
                            let fid = u32::from_le_bytes(*chunk);
                            let _ = write!(funcs, "{fid}");
                        }
                        let _ = writeln!(out, "call_table {} funcs={funcs}", proof.target_arena);
                        continue;
                    }
                }
                _ => {}
            }
        }
        if proof.rule_kind == ProofRuleKind::FuncRegionEffect {
            if let Some(eff) = proof.decode_func_region_effect() {
                let slot_s = eff
                    .slot
                    .map_or_else(|| "none".to_owned(), |s| s.to_string());
                let pre_s = format_region_state(eff.pre);
                let post_s = format_region_state(eff.post);
                let _ = writeln!(
                    out,
                    "proof {} rule=func_region_effect func={} slot={slot_s} pre={pre_s} post={post_s}",
                    idx + 1,
                    eff.func_id,
                );
            } else {
                let _ = writeln!(
                    out,
                    "proof {} rule=func_region_effect target={} lo={} hi={} witness={}",
                    idx + 1,
                    proof.target_arena,
                    proof.bound_lo,
                    proof.bound_hi,
                    proof.witness_node,
                );
            }
            continue;
        }
        if proof.rule_kind == ProofRuleKind::ChanDecl {
            if let Some(info) = proof.decode_chan_decl() {
                if info.kind == ChanKind::Scalar
                    && info.elem == ElemType::I64
                    && info.region_max_len == 0
                {
                    let _ = writeln!(out, "chan {} cap={} kind=i64", info.slot, info.capacity);
                    continue;
                }
                if info.kind == ChanKind::Region {
                    let elem_s = match info.elem {
                        ElemType::F64 => "f64",
                        ElemType::I64 => "i64",
                        ElemType::BoolMask => "mask",
                        ElemType::U8 => "u8",
                    };
                    let _ = writeln!(
                        out,
                        "chan {} cap={} kind=region:{elem_s} max={}",
                        info.slot, info.capacity, info.region_max_len
                    );
                    continue;
                }
            }
            let _ = writeln!(
                out,
                "proof {} rule=chan_decl target={} lo={} hi={} witness={}",
                idx + 1,
                proof.target_arena,
                proof.bound_lo,
                proof.bound_hi,
                proof.witness_node,
            );
            continue;
        }
        let rule_str = match proof.rule_kind {
            ProofRuleKind::SliceBounds => "slice_bounds",
            ProofRuleKind::GatherIndexInBounds => "gather_bounds",
            ProofRuleKind::BlockSig => "block_sig",
            ProofRuleKind::LoopBound => "loop_bound",
            ProofRuleKind::FuncSig => "func_sig",
            ProofRuleKind::RegionDecl => "region_decl",
            ProofRuleKind::RegionIndexInBounds => "region_index_in_bounds",
            ProofRuleKind::FuncRegionEffect => "func_region_effect",
            ProofRuleKind::ConstDataSeg => "const_data_seg",
            ProofRuleKind::ConstDataInBounds => "const_data_in_bounds",
            ProofRuleKind::BrTableSpec => "br_table_spec",
            ProofRuleKind::CallTable => "call_table",
            ProofRuleKind::ChanDecl => "chan_decl",
            ProofRuleKind::FuncProofBase => "func_proof_base",
        };
        let (hi_str, witness_str) = if proof.rule_kind == ProofRuleKind::FuncSig {
            if let Some(sig) = proof.decode_func_sig() {
                let hi = if sig.arity == 0 {
                    "0".to_owned()
                } else {
                    let mut s = String::new();
                    for i in 0..usize::from(sig.arity) {
                        if i > 0 {
                            s.push(',');
                        }
                        if let Some(&el) = sig.params.get(i) {
                            s.push_str(format_elem_short(el));
                        }
                    }
                    s
                };
                let wit = sig
                    .ret_elem
                    .map_or_else(|| "void".to_owned(), |el| format_elem_short(el).to_owned());
                (hi, wit)
            } else {
                (proof.bound_hi.to_string(), proof.witness_node.to_string())
            }
        } else if proof.rule_kind == ProofRuleKind::RegionDecl {
            let wit = if let Some((elem, role)) =
                ProofEntry::decode_region_decl_witness(proof.witness_node)
            {
                let elem_s = format_elem_short(elem);
                let role_s = match role {
                    RegionRole::Plain => "plain",
                    RegionRole::Input => "input",
                    RegionRole::Output => "output",
                };
                format!("{elem_s}:{role_s}")
            } else {
                proof.witness_node.to_string()
            };
            (proof.bound_hi.to_string(), wit)
        } else {
            (proof.bound_hi.to_string(), proof.witness_node.to_string())
        };
        let _ = writeln!(
            out,
            "proof {} rule={} target={} lo={} hi={hi_str} witness={witness_str}",
            idx + 1,
            rule_str,
            proof.target_arena,
            proof.bound_lo,
        );
    }

    let mut chan_is_scalar = [false; MAX_CHAN_SLOTS];
    for proof in &program.proofs {
        if let Some(info) = proof.decode_chan_decl() {
            if let Some(slot_flag) = chan_is_scalar.get_mut(usize::from(info.slot)) {
                *slot_flag = info.kind == ChanKind::Scalar;
            }
        }
    }

    let total_nodes = program.nodes.len();
    let mut current_func_start: Option<u32> = None;
    let mut ctrl_depth: usize = 0;

    for (idx, frame) in program.nodes.iter().enumerate() {
        let op_str = format_opcode(frame.opcode);
        let lane_str = format_type_lane(frame.type_lane);
        let pol_str = format_policy(frame.schedule.policy);
        let tok_str = format_token_op(frame.token_op);

        if frame.opcode == Opcode::Func && ctrl_depth == 0 {
            current_func_start = Some(u32::try_from(idx).unwrap_or(0));
            ctrl_depth = 1;
        } else if matches!(frame.opcode, Opcode::Block | Opcode::Loop | Opcode::If) {
            ctrl_depth = ctrl_depth.saturating_add(1);
        }

        if frame.opcode == Opcode::ConstF64 {
            let val = frame.decode_const_f64();
            let _ = writeln!(
                out,
                "node $n{idx} = {op_str} {lane_str} fg={} pol={pol_str} proof={} tok={tok_str} const={val:?}",
                frame.schedule.fusion_group, frame.proof_idx
            );
        } else if frame.opcode == Opcode::ConstI64 {
            let val = frame.decode_const_i64();
            let _ = writeln!(
                out,
                "node $n{idx} = {op_str} {lane_str} fg={} pol={pol_str} proof={} tok={tok_str} const_i64={val}",
                frame.schedule.fusion_group, frame.proof_idx
            );
        } else if frame.opcode == Opcode::Fma {
            let (b, c) = frame.decode_fma_bc();
            let a_ref = format_node_ref(
                current_func_start,
                total_nodes,
                frame.opcode,
                true,
                frame.in_a,
            );
            let b_ref = format_node_ref(current_func_start, total_nodes, frame.opcode, false, b);
            let c_ref = format_node_ref(current_func_start, total_nodes, frame.opcode, false, c);
            let _ = writeln!(
                out,
                "node $n{idx} = {op_str} {lane_str} fg={} pol={pol_str} proof={} tok={tok_str} a={a_ref} b={b_ref} c={c_ref}",
                frame.schedule.fusion_group, frame.proof_idx
            );
        } else if frame.opcode == Opcode::RegionStore {
            let (idx_node, val_node) = frame.decode_u16_pair();
            let b_ref = format_node_ref(
                current_func_start,
                total_nodes,
                frame.opcode,
                false,
                idx_node,
            );
            let c_ref = format_node_ref(
                current_func_start,
                total_nodes,
                frame.opcode,
                false,
                val_node,
            );
            let _ = writeln!(
                out,
                "node $n{idx} = {op_str} {lane_str} fg={} pol={pol_str} proof={} tok={tok_str} a={} b={b_ref} c={c_ref}",
                frame.schedule.fusion_group, frame.proof_idx, frame.in_a
            );
        } else if frame.opcode == Opcode::RegionColumn {
            let b_ref = if frame.in_b == u32::from(CALL_ARG_SENTINEL) {
                "none".to_owned()
            } else {
                format_node_ref(
                    current_func_start,
                    total_nodes,
                    frame.opcode,
                    false,
                    frame.in_b,
                )
            };
            let _ = writeln!(
                out,
                "node $n{idx} = {op_str} {lane_str} fg={} pol={pol_str} proof={} tok={tok_str} a={} b={b_ref}",
                frame.schedule.fusion_group, frame.proof_idx, frame.in_a
            );
        } else if frame.opcode == Opcode::RegionColumnStore {
            let (slot, len_raw) = frame.decode_in_a_u16_pair();
            let b_ref = if len_raw == u32::from(CALL_ARG_SENTINEL) {
                "none".to_owned()
            } else {
                format_node_ref(
                    current_func_start,
                    total_nodes,
                    frame.opcode,
                    false,
                    len_raw,
                )
            };
            let c_ref = format_node_ref(
                current_func_start,
                total_nodes,
                frame.opcode,
                false,
                frame.in_b,
            );
            let _ = writeln!(
                out,
                "node $n{idx} = {op_str} {lane_str} fg={} pol={pol_str} proof={} tok={tok_str} a={slot} b={b_ref} c={c_ref}",
                frame.schedule.fusion_group, frame.proof_idx
            );
        } else if matches!(frame.opcode, Opcode::Call | Opcode::TaskSpawn) {
            let (arg0, arg1) = frame.decode_u16_pair();
            let sentinel = u32::from(CALL_ARG_SENTINEL);
            let b_ref = if arg0 == sentinel {
                "none".to_owned()
            } else {
                format_node_ref(current_func_start, total_nodes, frame.opcode, false, arg0)
            };
            let c_ref = if arg1 == sentinel {
                "none".to_owned()
            } else {
                format_node_ref(current_func_start, total_nodes, frame.opcode, false, arg1)
            };
            let _ = writeln!(
                out,
                "node $n{idx} = {op_str} {lane_str} fg={} pol={pol_str} proof={} tok={tok_str} a={} b={b_ref} c={c_ref}",
                frame.schedule.fusion_group, frame.proof_idx, frame.in_a
            );
        } else if frame.opcode == Opcode::CallIndirect {
            let (table_id, idx_node) = frame.decode_in_a_u16_pair();
            let (arg0, arg1) = frame.decode_u16_pair();
            let sentinel = u32::from(CALL_ARG_SENTINEL);
            let idx_ref = format_node_ref(
                current_func_start,
                total_nodes,
                frame.opcode,
                true,
                idx_node,
            );
            let b_ref = if arg0 == sentinel {
                "none".to_owned()
            } else {
                format_node_ref(current_func_start, total_nodes, frame.opcode, false, arg0)
            };
            let c_ref = if arg1 == sentinel {
                "none".to_owned()
            } else {
                format_node_ref(current_func_start, total_nodes, frame.opcode, false, arg1)
            };
            let _ = writeln!(
                out,
                "node $n{idx} = {op_str} {lane_str} fg={} pol={pol_str} proof={} tok={tok_str} table={table_id} idx={idx_ref} b={b_ref} c={c_ref}",
                frame.schedule.fusion_group, frame.proof_idx
            );
        } else if frame.opcode == Opcode::CallArg {
            let sentinel = u32::from(CALL_ARG_SENTINEL);
            if frame.proof_idx == 1 {
                let (arg3, arg4) = frame.decode_in_a_u16_pair();
                let (arg5, extra) = frame.decode_u16_pair();
                let a_ref = if arg3 == sentinel {
                    "none".to_owned()
                } else {
                    format_node_ref(current_func_start, total_nodes, frame.opcode, true, arg3)
                };
                let b_ref = if arg4 == sentinel {
                    "none".to_owned()
                } else {
                    format_node_ref(current_func_start, total_nodes, frame.opcode, false, arg4)
                };
                let c_ref = if arg5 == sentinel {
                    "none".to_owned()
                } else {
                    format_node_ref(current_func_start, total_nodes, frame.opcode, false, arg5)
                };
                if extra == sentinel {
                    let _ = writeln!(
                        out,
                        "node $n{idx} = {op_str} {lane_str} fg={} pol={pol_str} proof={} tok={tok_str} a={a_ref} b={b_ref} c={c_ref}",
                        frame.schedule.fusion_group, frame.proof_idx
                    );
                } else {
                    let d_ref = format_node_ref(
                        current_func_start,
                        total_nodes,
                        frame.opcode,
                        false,
                        extra,
                    );
                    let _ = writeln!(
                        out,
                        "node $n{idx} = {op_str} {lane_str} fg={} pol={pol_str} proof={} tok={tok_str} a={a_ref} b={b_ref} c={c_ref} d={d_ref}",
                        frame.schedule.fusion_group, frame.proof_idx
                    );
                }
            } else {
                match program.nodes.get(idx + 1).map(|f| f.opcode) {
                    Some(Opcode::SysOpenAt) => {
                        let (p_off, p_len) = frame.decode_in_a_u16_pair();
                        let (flags, mode) = frame.decode_u16_pair();
                        let a_ref = format_node_ref(
                            current_func_start,
                            total_nodes,
                            frame.opcode,
                            true,
                            p_off,
                        );
                        let b_ref = format_node_ref(
                            current_func_start,
                            total_nodes,
                            frame.opcode,
                            false,
                            p_len,
                        );
                        let c_ref = format_node_ref(
                            current_func_start,
                            total_nodes,
                            frame.opcode,
                            true,
                            flags,
                        );
                        let d_ref = format_node_ref(
                            current_func_start,
                            total_nodes,
                            frame.opcode,
                            false,
                            mode,
                        );
                        let _ = writeln!(
                            out,
                            "node $n{idx} = {op_str} {lane_str} fg={} pol={pol_str} proof={} tok={tok_str} a={a_ref} b={b_ref} c={c_ref} d={d_ref}",
                            frame.schedule.fusion_group, frame.proof_idx
                        );
                    }
                    Some(Opcode::SysStat) => {
                        let (p_off, p_len) = frame.decode_in_a_u16_pair();
                        let a_ref = if p_off == sentinel {
                            "none".to_owned()
                        } else {
                            format_node_ref(
                                current_func_start,
                                total_nodes,
                                frame.opcode,
                                true,
                                p_off,
                            )
                        };
                        let b_ref = if p_len == sentinel {
                            "none".to_owned()
                        } else {
                            format_node_ref(
                                current_func_start,
                                total_nodes,
                                frame.opcode,
                                false,
                                p_len,
                            )
                        };
                        let c_ref = if frame.in_b == sentinel {
                            "none".to_owned()
                        } else {
                            format_node_ref(
                                current_func_start,
                                total_nodes,
                                frame.opcode,
                                false,
                                frame.in_b,
                            )
                        };
                        let _ = writeln!(
                            out,
                            "node $n{idx} = {op_str} {lane_str} fg={} pol={pol_str} proof={} tok={tok_str} a={a_ref} b={b_ref} c={c_ref}",
                            frame.schedule.fusion_group, frame.proof_idx
                        );
                    }
                    Some(Opcode::SysSendTo | Opcode::SysRecvFrom) => {
                        let (addr_slot, addr_off) = frame.decode_in_a_u16_pair();
                        let a_str = if addr_slot == sentinel {
                            "none".to_owned()
                        } else {
                            addr_slot.to_string()
                        };
                        let b_ref = if addr_off == sentinel {
                            "none".to_owned()
                        } else {
                            format_node_ref(
                                current_func_start,
                                total_nodes,
                                frame.opcode,
                                false,
                                addr_off,
                            )
                        };
                        let c_ref = if frame.in_b == sentinel {
                            "none".to_owned()
                        } else {
                            format_node_ref(
                                current_func_start,
                                total_nodes,
                                frame.opcode,
                                false,
                                frame.in_b,
                            )
                        };
                        let _ = writeln!(
                            out,
                            "node $n{idx} = {op_str} {lane_str} fg={} pol={pol_str} proof={} tok={tok_str} a={a_str} b={b_ref} c={c_ref}",
                            frame.schedule.fusion_group, frame.proof_idx
                        );
                    }
                    _ => {
                        let a_ref = if frame.in_a == sentinel {
                            "none".to_owned()
                        } else {
                            format_node_ref(
                                current_func_start,
                                total_nodes,
                                frame.opcode,
                                true,
                                frame.in_a,
                            )
                        };
                        let b_ref = if frame.in_b == sentinel {
                            "none".to_owned()
                        } else {
                            format_node_ref(
                                current_func_start,
                                total_nodes,
                                frame.opcode,
                                false,
                                frame.in_b,
                            )
                        };
                        let _ = writeln!(
                            out,
                            "node $n{idx} = {op_str} {lane_str} fg={} pol={pol_str} proof={} tok={tok_str} a={a_ref} b={b_ref}",
                            frame.schedule.fusion_group, frame.proof_idx
                        );
                    }
                }
            }
        } else if frame.opcode == Opcode::FfiBuf {
            let (slot, mode_raw) = frame.decode_in_a_u16_pair();
            let (off_node, len_node) = frame.decode_u16_pair();
            let mode_s = u16::try_from(mode_raw)
                .ok()
                .and_then(FfiBufMode::from_u16)
                .map_or_else(
                    || mode_raw.to_string(),
                    |m| format_ffi_buf_mode(m).to_owned(),
                );
            let c_ref = format_node_ref(
                current_func_start,
                total_nodes,
                frame.opcode,
                false,
                off_node,
            );
            let d_ref = format_node_ref(
                current_func_start,
                total_nodes,
                frame.opcode,
                false,
                len_node,
            );
            let _ = writeln!(
                out,
                "node $n{idx} = {op_str} {lane_str} fg={} pol={pol_str} proof={} tok={tok_str} a={slot} b={mode_s} c={c_ref} d={d_ref}",
                frame.schedule.fusion_group, frame.proof_idx
            );
        } else if frame.opcode == Opcode::FfiCall {
            let sentinel = u32::from(CALL_ARG_SENTINEL);
            let (ffi_id, arg0) = frame.decode_in_a_u16_pair();
            let (arg1, arg2) = frame.decode_u16_pair();
            let b_ref = if arg0 == sentinel {
                "none".to_owned()
            } else {
                format_node_ref(current_func_start, total_nodes, frame.opcode, false, arg0)
            };
            let c_ref = if arg1 == sentinel {
                "none".to_owned()
            } else {
                format_node_ref(current_func_start, total_nodes, frame.opcode, false, arg1)
            };
            let d_ref = if arg2 == sentinel {
                "none".to_owned()
            } else {
                format_node_ref(current_func_start, total_nodes, frame.opcode, false, arg2)
            };
            let _ = writeln!(
                out,
                "node $n{idx} = {op_str} {lane_str} fg={} pol={pol_str} proof={} tok={tok_str} a={ffi_id} b={b_ref} c={c_ref} d={d_ref}",
                frame.schedule.fusion_group, frame.proof_idx
            );
        } else if matches!(
            frame.opcode,
            Opcode::SysArgv
                | Opcode::SysRead
                | Opcode::SysWrite
                | Opcode::SysBind
                | Opcode::SysConnect
                | Opcode::SysGetsockname
                | Opcode::SysSendTo
                | Opcode::SysRecvFrom
        ) {
            let (n_a, slot) = frame.decode_in_a_u16_pair();
            let (n_c, n_d) = frame.decode_u16_pair();
            let a_ref = format_node_ref(current_func_start, total_nodes, frame.opcode, true, n_a);
            let c_ref = format_node_ref(current_func_start, total_nodes, frame.opcode, false, n_c);
            let d_ref = format_node_ref(current_func_start, total_nodes, frame.opcode, false, n_d);
            let _ = writeln!(
                out,
                "node $n{idx} = {op_str} {lane_str} fg={} pol={pol_str} proof={} tok={tok_str} a={a_ref} b={slot} c={c_ref} d={d_ref}",
                frame.schedule.fusion_group, frame.proof_idx
            );
        } else if matches!(
            frame.opcode,
            Opcode::SysSocket | Opcode::SysSetsockopt | Opcode::SysEpollCtl
        ) {
            let (n_a, n_b) = frame.decode_in_a_u16_pair();
            let a_ref = format_node_ref(current_func_start, total_nodes, frame.opcode, true, n_a);
            let b_ref = format_node_ref(current_func_start, total_nodes, frame.opcode, false, n_b);
            let c_ref = format_node_ref(
                current_func_start,
                total_nodes,
                frame.opcode,
                false,
                frame.in_b,
            );
            let _ = writeln!(
                out,
                "node $n{idx} = {op_str} {lane_str} fg={} pol={pol_str} proof={} tok={tok_str} a={a_ref} b={b_ref} c={c_ref}",
                frame.schedule.fusion_group, frame.proof_idx
            );
        } else if frame.opcode == Opcode::SysAccept {
            let sentinel = u32::from(CALL_ARG_SENTINEL);
            let (fd_node, addr_slot) = frame.decode_in_a_u16_pair();
            let (addr_off, flags_node) = frame.decode_u16_pair();
            let a_ref =
                format_node_ref(current_func_start, total_nodes, frame.opcode, true, fd_node);
            let b_str = if addr_slot == sentinel {
                "none".to_owned()
            } else {
                addr_slot.to_string()
            };
            let c_ref = if addr_off == sentinel {
                "none".to_owned()
            } else {
                format_node_ref(
                    current_func_start,
                    total_nodes,
                    frame.opcode,
                    false,
                    addr_off,
                )
            };
            let d_ref = format_node_ref(
                current_func_start,
                total_nodes,
                frame.opcode,
                false,
                flags_node,
            );
            let _ = writeln!(
                out,
                "node $n{idx} = {op_str} {lane_str} fg={} pol={pol_str} proof={} tok={tok_str} a={a_ref} b={b_str} c={c_ref} d={d_ref}",
                frame.schedule.fusion_group, frame.proof_idx
            );
        } else if frame.opcode == Opcode::SysEpollWait {
            let (epfd_node, out_slot) = frame.decode_in_a_u16_pair();
            let a_ref = format_node_ref(
                current_func_start,
                total_nodes,
                frame.opcode,
                true,
                epfd_node,
            );
            let c_ref = format_node_ref(
                current_func_start,
                total_nodes,
                frame.opcode,
                false,
                frame.in_b,
            );
            let _ = writeln!(
                out,
                "node $n{idx} = {op_str} {lane_str} fg={} pol={pol_str} proof={} tok={tok_str} a={a_ref} b={out_slot} c={c_ref}",
                frame.schedule.fusion_group, frame.proof_idx
            );
        } else if frame.opcode == Opcode::SysStat {
            let (fd_node, path_slot) = frame.decode_in_a_u16_pair();
            let (out_slot, out_off) = frame.decode_u16_pair();
            let a_ref =
                format_node_ref(current_func_start, total_nodes, frame.opcode, true, fd_node);
            let b_str = if path_slot == u32::from(CALL_ARG_SENTINEL) {
                "none".to_owned()
            } else {
                path_slot.to_string()
            };
            let d_ref = format_node_ref(
                current_func_start,
                total_nodes,
                frame.opcode,
                false,
                out_off,
            );
            let _ = writeln!(
                out,
                "node $n{idx} = {op_str} {lane_str} fg={} pol={pol_str} proof={} tok={tok_str} a={a_ref} b={b_str} c={out_slot} d={d_ref}",
                frame.schedule.fusion_group, frame.proof_idx
            );
        } else if frame.opcode == Opcode::Return {
            let a_ref = if frame.in_a == 0 {
                "0".to_owned()
            } else {
                format_node_ref(
                    current_func_start,
                    total_nodes,
                    frame.opcode,
                    true,
                    frame.in_a,
                )
            };
            let _ = writeln!(
                out,
                "node $n{idx} = {op_str} {lane_str} fg={} pol={pol_str} proof={} tok={tok_str} a={a_ref} b={}",
                frame.schedule.fusion_group, frame.proof_idx, frame.in_b
            );
        } else if matches!(
            frame.opcode,
            Opcode::ArenaInput
                | Opcode::ArenaMutate
                | Opcode::LocalSet
                | Opcode::ConstDataLoad
                | Opcode::RegionNew
                | Opcode::RegionGrow
                | Opcode::RegionLoad
                | Opcode::ChanBindEventfd
        ) {
            let b_ref = format_node_ref(
                current_func_start,
                total_nodes,
                frame.opcode,
                false,
                frame.in_b,
            );
            let _ = writeln!(
                out,
                "node $n{idx} = {op_str} {lane_str} fg={} pol={pol_str} proof={} tok={tok_str} a={} b={b_ref}",
                frame.schedule.fusion_group, frame.proof_idx, frame.in_a
            );
        } else if matches!(frame.opcode, Opcode::ChanSend | Opcode::ChanTrySend) {
            let is_scalar = chan_is_scalar
                .get(frame.in_a as usize)
                .copied()
                .unwrap_or(false);
            if is_scalar {
                let b_ref = format_node_ref(
                    current_func_start,
                    total_nodes,
                    frame.opcode,
                    false,
                    frame.in_b,
                );
                let _ = writeln!(
                    out,
                    "node $n{idx} = {op_str} {lane_str} fg={} pol={pol_str} proof={} tok={tok_str} a={} b={b_ref}",
                    frame.schedule.fusion_group, frame.proof_idx, frame.in_a
                );
            } else {
                let _ = writeln!(
                    out,
                    "node $n{idx} = {op_str} {lane_str} fg={} pol={pol_str} proof={} tok={tok_str} a={} b={}",
                    frame.schedule.fusion_group, frame.proof_idx, frame.in_a, frame.in_b
                );
            }
        } else if matches!(
            frame.opcode,
            Opcode::LocalGet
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
                | Opcode::SysCpuCount
        ) {
            let _ = writeln!(
                out,
                "node $n{idx} = {op_str} {lane_str} fg={} pol={pol_str} proof={} tok={tok_str} a={} b={}",
                frame.schedule.fusion_group, frame.proof_idx, frame.in_a, frame.in_b
            );
        } else if matches!(
            frame.opcode,
            Opcode::If
                | Opcode::BrIf
                | Opcode::BrTable
                | Opcode::SysOpenAt
                | Opcode::SysClose
                | Opcode::SysClockGettime
                | Opcode::SysExit
                | Opcode::SysEpollCreate
                | Opcode::TaskJoin
        ) {
            let a_ref = format_node_ref(
                current_func_start,
                total_nodes,
                frame.opcode,
                true,
                frame.in_a,
            );
            let _ = writeln!(
                out,
                "node $n{idx} = {op_str} {lane_str} fg={} pol={pol_str} proof={} tok={tok_str} a={a_ref} b={}",
                frame.schedule.fusion_group, frame.proof_idx, frame.in_b
            );
        } else if matches!(frame.opcode, Opcode::Else | Opcode::End) {
            let a_ref = if frame.in_b == 0 {
                frame.in_a.to_string()
            } else {
                format_node_ref(
                    current_func_start,
                    total_nodes,
                    frame.opcode,
                    true,
                    frame.in_a,
                )
            };
            let _ = writeln!(
                out,
                "node $n{idx} = {op_str} {lane_str} fg={} pol={pol_str} proof={} tok={tok_str} a={a_ref} b={}",
                frame.schedule.fusion_group, frame.proof_idx, frame.in_b
            );
        } else {
            let a_ref = format_node_ref(
                current_func_start,
                total_nodes,
                frame.opcode,
                true,
                frame.in_a,
            );
            let b_ref = format_node_ref(
                current_func_start,
                total_nodes,
                frame.opcode,
                false,
                frame.in_b,
            );
            let _ = writeln!(
                out,
                "node $n{idx} = {op_str} {lane_str} fg={} pol={pol_str} proof={} tok={tok_str} a={a_ref} b={b_ref}",
                frame.schedule.fusion_group, frame.proof_idx
            );
        }

        if frame.opcode == Opcode::End {
            ctrl_depth = ctrl_depth.saturating_sub(1);
            if ctrl_depth == 0 {
                current_func_start = None;
            }
        }
    }

    let _ = writeln!(out, "output $n{}", program.output_node);
    out
}

/// Assembles a flat `.rls` symbolic text source directly into a binary [`RulProgram`]
/// in a single $O(N)$ pass without invoking `rustc`.
///
/// # Errors
/// Returns [`RlsError`] if any directive, opcode, type lane, or symbol reference is invalid.
pub fn assemble_rls(source: &str) -> Result<RulProgram, RlsError> {
    let mut capability_mask: u64 = 0;
    let mut arenas: Vec<ArenaDescriptor> = Vec::new();
    let mut proofs: Vec<ProofEntry> = Vec::new();
    let mut nodes: Vec<NodeFrame> = Vec::new();
    let mut const_data: Vec<u8> = Vec::new();
    let mut link_meta: Vec<u8> = Vec::new();
    let mut link_entries: Vec<LinkSymbol> = Vec::new();
    let mut has_raw_link_meta = false;
    let mut ffi_meta: Vec<u8> = Vec::new();
    let mut ffi_libs: Vec<String> = Vec::new();
    let mut ffi_lib_indices: HashMap<String, u16> = HashMap::new();
    let mut ffi_imports: Vec<FfiImport> = Vec::new();
    let mut has_raw_ffi_meta = false;
    let mut export_meta: Vec<u8> = Vec::new();
    let mut c_exports: Vec<ExportSymbol> = Vec::new();
    let mut has_raw_export_meta = false;
    let mut seg_symbols: HashMap<String, u16> = HashMap::new();
    let mut next_seg_id: u16 = 0;
    let mut const_symbols: HashMap<String, i64> = HashMap::new();
    let mut declared_records: HashSet<String> = HashSet::new();
    let mut active_record: Option<ActiveRecordBuilder> = None;
    let mut global_symbols: HashMap<String, u32> = HashMap::new();
    let mut func_symbols: HashMap<String, u32> = HashMap::new();
    let mut current_func_start: Option<u32> = None;
    let mut ctrl_depth: usize = 0;
    let mut explicit_output: Option<String> = None;

    for (line_idx, raw_line) in source.lines().enumerate() {
        let line_no = line_idx + 1;
        let line = strip_rls_comment(raw_line).trim();
        if line.is_empty() {
            continue;
        }

        if let Some(mut rec) = active_record.take() {
            if let Some((before_close, after_close)) = line.split_once('}') {
                if !after_close.trim().is_empty() {
                    return Err(RlsError::LineParse {
                        line: line_no,
                        message: format!(
                            "unexpected tokens after '}}' closing record '{}': '{}'",
                            rec.name,
                            after_close.trim()
                        ),
                    });
                }
                parse_record_fields_chunk(line_no, before_close, &mut rec, &mut const_symbols)?;
                finalize_record_builder(line_no, rec, &mut const_symbols, &mut declared_records)?;
            } else {
                parse_record_fields_chunk(line_no, line, &mut rec, &mut const_symbols)?;
                active_record = Some(rec);
            }
            continue;
        }

        let mut parts = line.split_whitespace();
        let Some(directive) = parts.next() else {
            continue;
        };

        match directive {
            "const" => {
                parse_const_line(line_no, line, &mut const_symbols, &declared_records)?;
            }
            "record" => {
                if let Some(rec) = parse_record_start_line(
                    line_no,
                    line,
                    &mut const_symbols,
                    &mut declared_records,
                )? {
                    active_record = Some(rec);
                }
            }
            "cap" => {
                let raw_val = parts.next().ok_or_else(|| RlsError::LineParse {
                    line: line_no,
                    message: "missing capability mask value".to_owned(),
                })?;
                capability_mask = parse_cap_mask(raw_val).ok_or_else(|| RlsError::LineParse {
                    line: line_no,
                    message: format!("invalid capability mask: {raw_val}"),
                })?;
            }
            "arena" => {
                let arena = parse_arena_line(line_no, parts, arenas.len())?;
                arenas.push(arena);
            }
            "data" => {
                let proof = parse_data_seg_line(
                    line_no,
                    line,
                    &mut const_data,
                    &mut seg_symbols,
                    &mut next_seg_id,
                )?;
                proofs.push(proof);
            }
            "const_data" => {
                let bytes = parse_hex_section_line(line_no, line, "const_data")?;
                const_data.extend_from_slice(&bytes);
            }
            "link_meta" => {
                if !link_entries.is_empty() {
                    return Err(RlsError::LineParse {
                        line: line_no,
                        message: "cannot mix raw link_meta directive with export/import directives"
                            .to_owned(),
                    });
                }
                has_raw_link_meta = true;
                let bytes = parse_hex_section_line(line_no, line, "link_meta")?;
                link_meta.extend_from_slice(&bytes);
            }
            "export" | "import" => {
                if has_raw_link_meta {
                    return Err(RlsError::LineParse {
                        line: line_no,
                        message: "cannot mix export/import directives with raw link_meta directive"
                            .to_owned(),
                    });
                }
                let direction = if directive == "export" {
                    LinkDirection::Export
                } else {
                    LinkDirection::Import
                };
                let sym = parse_link_symbol_line(line_no, direction, parts)?;
                link_entries.push(sym);
            }
            "ffi_meta" => {
                if !ffi_imports.is_empty() {
                    return Err(RlsError::LineParse {
                        line: line_no,
                        message: "cannot mix raw ffi_meta directive with ffi directives".to_owned(),
                    });
                }
                has_raw_ffi_meta = true;
                let bytes = parse_hex_section_line(line_no, line, "ffi_meta")?;
                ffi_meta.extend_from_slice(&bytes);
            }
            "ffi" => {
                if has_raw_ffi_meta {
                    return Err(RlsError::LineParse {
                        line: line_no,
                        message: "cannot mix ffi directives with raw ffi_meta directive".to_owned(),
                    });
                }
                parse_ffi_line(
                    line_no,
                    line,
                    &mut ffi_libs,
                    &mut ffi_lib_indices,
                    &mut ffi_imports,
                )?;
            }
            "export_meta" => {
                if !c_exports.is_empty() {
                    return Err(RlsError::LineParse {
                        line: line_no,
                        message: "cannot mix raw export_meta directive with c_export directives"
                            .to_owned(),
                    });
                }
                has_raw_export_meta = true;
                let bytes = parse_hex_section_line(line_no, line, "export_meta")?;
                export_meta.extend_from_slice(&bytes);
            }
            "c_export" => {
                if has_raw_export_meta {
                    return Err(RlsError::LineParse {
                        line: line_no,
                        message: "cannot mix c_export directives with raw export_meta directive"
                            .to_owned(),
                    });
                }
                parse_c_export_line(line_no, line, &mut c_exports)?;
            }
            "br_table" => {
                let proof = parse_br_table_line(line_no, parts, &mut const_data)?;
                proofs.push(proof);
            }
            "call_table" => {
                let proof = parse_call_table_line(line_no, parts, &mut const_data)?;
                proofs.push(proof);
            }
            "chan" => {
                let proof = parse_chan_line(line_no, parts, &const_symbols)?;
                proofs.push(proof);
            }
            "proof" => {
                let proof = parse_proof_line(line_no, parts, &seg_symbols, &const_symbols)?;
                proofs.push(proof);
            }
            "node" => {
                parse_node_line(
                    line_no,
                    parts,
                    &mut nodes,
                    &mut global_symbols,
                    &mut func_symbols,
                    &seg_symbols,
                    &const_symbols,
                    &mut current_func_start,
                    &mut ctrl_depth,
                )?;
            }
            "output" => {
                let sym = parts.next().ok_or_else(|| RlsError::LineParse {
                    line: line_no,
                    message: "missing output node symbol or index".to_owned(),
                })?;
                explicit_output = Some(sym.to_owned());
            }
            other => {
                return Err(RlsError::LineParse {
                    line: line_no,
                    message: format!("unknown directive '{other}'"),
                });
            }
        }
    }

    if let Some(unclosed) = active_record {
        return Err(RlsError::LineParse {
            line: unclosed.start_line,
            message: format!("unclosed record '{}' block (missing '}}')", unclosed.name),
        });
    }

    if nodes.is_empty() {
        return Err(RlsError::EmptyProgram);
    }

    if !link_entries.is_empty() {
        link_meta = LinkMetadata {
            entries: link_entries,
        }
        .to_bytes()
        .map_err(|e| RlsError::LineParse {
            line: 0,
            message: e.to_string(),
        })?;
    }

    if !ffi_imports.is_empty() {
        ffi_meta = FfiMetadata {
            libs: ffi_libs,
            imports: ffi_imports,
        }
        .to_bytes()
        .map_err(|e| RlsError::LineParse {
            line: 0,
            message: e.to_string(),
        })?;
    }

    if !c_exports.is_empty() {
        export_meta = ExportMetadata { exports: c_exports }
            .to_bytes()
            .map_err(|e| RlsError::LineParse {
                line: 0,
                message: e.to_string(),
            })?;
    }

    let output_node = if let Some(sym) = explicit_output {
        resolve_sym_or_u32(0, &sym, &global_symbols)?
    } else {
        u32::try_from(nodes.len().saturating_sub(1)).unwrap_or(0)
    };

    Ok(RulProgram {
        capability_mask,
        arenas,
        proofs,
        nodes,
        output_node,
        const_data,
        link_meta,
        ffi_meta,
        export_meta,
    })
}

fn parse_arena_line<'a>(
    line_no: usize,
    mut parts: impl Iterator<Item = &'a str>,
    default_id: usize,
) -> Result<ArenaDescriptor, RlsError> {
    let id_token = parts.next().ok_or_else(|| RlsError::LineParse {
        line: line_no,
        message: "missing arena id".to_owned(),
    })?;
    let arena_id = id_token
        .parse::<u32>()
        .unwrap_or_else(|_| u32::try_from(default_id).unwrap_or(0));

    let mut element_count: Option<u32> = None;
    let mut type_lane = TypeLane::F64X8;
    let mut mutable = false;
    let mut alignment: u16 = 64;
    let mut initial_version: u16 = 1;

    for kv in parts {
        let Some((k, v)) = kv.split_once('=') else {
            return Err(RlsError::LineParse {
                line: line_no,
                message: format!("expected key=value in arena directive, got '{kv}'"),
            });
        };
        match k {
            "len" => {
                element_count = Some(v.parse::<u32>().map_err(|_e| RlsError::LineParse {
                    line: line_no,
                    message: format!("invalid arena len '{v}'"),
                })?);
            }
            "lane" => {
                type_lane = parse_type_lane(line_no, v)?;
            }
            "mut" => {
                mutable = match v {
                    "true" | "1" => true,
                    "false" | "0" => false,
                    _ => {
                        return Err(RlsError::LineParse {
                            line: line_no,
                            message: format!("invalid arena mutability '{v}'"),
                        })
                    }
                };
            }
            "align" => {
                alignment = v.parse::<u16>().map_err(|_e| RlsError::LineParse {
                    line: line_no,
                    message: format!("invalid arena alignment '{v}'"),
                })?;
            }
            "ver" => {
                initial_version = v.parse::<u16>().map_err(|_e| RlsError::LineParse {
                    line: line_no,
                    message: format!("invalid arena initial version '{v}'"),
                })?;
            }
            _ => {
                return Err(RlsError::LineParse {
                    line: line_no,
                    message: format!("unknown arena attribute '{k}'"),
                });
            }
        }
    }

    let len = element_count.ok_or_else(|| RlsError::LineParse {
        line: line_no,
        message: "arena directive requires len=<u32>".to_owned(),
    })?;

    Ok(ArenaDescriptor {
        arena_id,
        element_count: len,
        type_lane,
        mutable,
        alignment,
        initial_version,
    })
}

fn format_region_state(state: RegionState) -> &'static str {
    match state {
        RegionState::Owned => "owned",
        RegionState::Leased => "leased",
        RegionState::Moved => "moved",
    }
}

fn parse_region_state(line_no: usize, raw: &str) -> Result<u32, RlsError> {
    if let Some(num) = parse_u64_auto(raw) {
        return u32::try_from(num).map_err(|_e| RlsError::LineParse {
            line: line_no,
            message: format!("invalid region state '{raw}'"),
        });
    }
    match raw {
        "owned" | "Owned" => Ok(RegionState::Owned as u32),
        "leased" | "Leased" => Ok(RegionState::Leased as u32),
        "moved" | "Moved" => Ok(RegionState::Moved as u32),
        _ => Err(RlsError::LineParse {
            line: line_no,
            message: format!("unknown region state '{raw}'"),
        }),
    }
}

fn parse_proof_line<'a>(
    line_no: usize,
    mut parts: impl Iterator<Item = &'a str>,
    seg_symbols: &HashMap<String, u16>,
    const_symbols: &HashMap<String, i64>,
) -> Result<ProofEntry, RlsError> {
    let first_tok = parts.next().ok_or_else(|| RlsError::LineParse {
        line: line_no,
        message: "missing proof index".to_owned(),
    })?;

    let mut rule_kind = match first_tok {
        "func_region_effect" | "FuncRegionEffect" => ProofRuleKind::FuncRegionEffect,
        "func_proof_base" | "FuncProofBase" => ProofRuleKind::FuncProofBase,
        _ => ProofRuleKind::SliceBounds,
    };
    let mut target_arena: u16 = 0;
    let mut bound_lo: u32 = 0;
    let mut raw_hi: Option<&str> = None;
    let mut raw_witness: Option<&str> = None;

    for kv in parts {
        let Some((k, v)) = kv.split_once('=') else {
            return Err(RlsError::LineParse {
                line: line_no,
                message: format!("expected key=value in proof directive, got '{kv}'"),
            });
        };
        match k {
            "rule" => {
                rule_kind = match v {
                    "slice_bounds" | "SliceBounds" | "1" => ProofRuleKind::SliceBounds,
                    "gather_bounds" | "GatherIndexInBounds" | "2" => {
                        ProofRuleKind::GatherIndexInBounds
                    }
                    "block_sig" | "BlockSig" | "3" => ProofRuleKind::BlockSig,
                    "loop_bound" | "LoopBound" | "4" => ProofRuleKind::LoopBound,
                    "func_sig" | "FuncSig" | "5" => ProofRuleKind::FuncSig,
                    "region_decl" | "RegionDecl" | "6" => ProofRuleKind::RegionDecl,
                    "region_index_in_bounds" | "RegionIndexInBounds" | "7" => {
                        ProofRuleKind::RegionIndexInBounds
                    }
                    "func_region_effect" | "FuncRegionEffect" | "8" => {
                        ProofRuleKind::FuncRegionEffect
                    }
                    "const_data_seg" | "ConstDataSeg" | "9" => ProofRuleKind::ConstDataSeg,
                    "const_data_in_bounds" | "ConstDataInBounds" | "10" => {
                        ProofRuleKind::ConstDataInBounds
                    }
                    "br_table_spec" | "BrTableSpec" | "11" => ProofRuleKind::BrTableSpec,
                    "call_table" | "CallTable" | "12" => ProofRuleKind::CallTable,
                    "chan_decl" | "ChanDecl" | "13" => ProofRuleKind::ChanDecl,
                    "func_proof_base" | "FuncProofBase" | "14" => ProofRuleKind::FuncProofBase,
                    _ => {
                        return Err(RlsError::LineParse {
                            line: line_no,
                            message: format!("unknown proof rule '{v}'"),
                        })
                    }
                };
            }
            "target" | "func" => {
                target_arena = if let Some(&seg_id) = seg_symbols.get(v) {
                    seg_id
                } else {
                    v.parse::<u16>().map_err(|_e| RlsError::LineParse {
                        line: line_no,
                        message: format!("invalid target arena '{v}'"),
                    })?
                };
            }
            "lo" | "slot" | "base" => {
                bound_lo = if v == "none" || v == "None" {
                    REGION_FOOTPRINT_NONE
                } else if let Some(num) = parse_u64_auto(v) {
                    u32::try_from(num).map_err(|_e| RlsError::LineParse {
                        line: line_no,
                        message: format!("invalid bound_lo '{v}'"),
                    })?
                } else {
                    eval_const_expr_u32(line_no, v, const_symbols, "bound_lo")?
                };
            }
            "hi" | "pre" | "len" => {
                raw_hi = Some(v);
            }
            "witness" | "post" => {
                raw_witness = Some(v);
            }
            _ => {
                return Err(RlsError::LineParse {
                    line: line_no,
                    message: format!("unknown proof attribute '{k}'"),
                });
            }
        }
    }

    if rule_kind == ProofRuleKind::FuncRegionEffect {
        let bound_hi = match raw_hi {
            Some(hi_str) => parse_region_state(line_no, hi_str)?,
            None if bound_lo == REGION_FOOTPRINT_NONE => 0,
            None => {
                return Err(RlsError::LineParse {
                    line: line_no,
                    message: "func_region_effect requires pre=<owned|leased|moved>".to_owned(),
                });
            }
        };
        let witness_node = match raw_witness {
            Some(w_str) => parse_region_state(line_no, w_str)?,
            None if bound_lo == REGION_FOOTPRINT_NONE => 0,
            None => {
                return Err(RlsError::LineParse {
                    line: line_no,
                    message: "func_region_effect requires post=<owned|leased|moved>".to_owned(),
                });
            }
        };
        return Ok(ProofEntry {
            rule_kind,
            target_arena,
            bound_lo,
            bound_hi,
            witness_node,
        });
    }

    let hi_str = raw_hi.ok_or_else(|| RlsError::LineParse {
        line: line_no,
        message: "proof directive requires hi=<u32>".to_owned(),
    })?;
    let bound_hi = if let Some(num) = parse_u64_auto(hi_str) {
        u32::try_from(num).map_err(|_e| RlsError::LineParse {
            line: line_no,
            message: format!("invalid bound_hi '{hi_str}'"),
        })?
    } else if rule_kind == ProofRuleKind::FuncSig {
        if hi_str == "none" {
            0
        } else {
            let mut packed: u32 = 0;
            for (idx, tok) in hi_str.split(',').enumerate() {
                if idx >= 4 {
                    return Err(RlsError::LineParse {
                        line: line_no,
                        message: format!("FuncSig supports at most 4 parameters, got '{hi_str}'"),
                    });
                }
                let el = parse_elem_short(line_no, tok)?;
                packed |= (el as u32) << (idx * 4);
            }
            packed
        }
    } else {
        eval_const_expr_u32(line_no, hi_str, const_symbols, "bound_hi")?
    };

    let witness_node = if let Some(v) = raw_witness {
        if let Some(num) = parse_u64_auto(v) {
            u32::try_from(num).map_err(|_e| RlsError::LineParse {
                line: line_no,
                message: format!("invalid witness_node '{v}'"),
            })?
        } else if v == "void" {
            0
        } else if rule_kind == ProofRuleKind::FuncSig {
            parse_elem_short(line_no, v)? as u32
        } else if let Some((elem_str, role_str)) = v.split_once(':') {
            let elem = match elem_str {
                "f64" | "F64" => ElemType::F64,
                "i64" | "I64" => ElemType::I64,
                "bool" | "BoolMask" | "mask" => ElemType::BoolMask,
                "u8" | "U8" => ElemType::U8,
                _ => {
                    return Err(RlsError::LineParse {
                        line: line_no,
                        message: format!("unknown region element type '{elem_str}'"),
                    })
                }
            };
            let role = match role_str {
                "plain" | "Plain" => RegionRole::Plain,
                "input" | "Input" => RegionRole::Input,
                "output" | "Output" => RegionRole::Output,
                _ => {
                    return Err(RlsError::LineParse {
                        line: line_no,
                        message: format!("unknown region role '{role_str}'"),
                    })
                }
            };
            (elem as u32) | ((role as u32) << 8)
        } else {
            let tl = parse_type_lane(line_no, v)?;
            u32::from(tl.to_u8())
        }
    } else {
        0
    };

    Ok(ProofEntry {
        rule_kind,
        target_arena,
        bound_lo,
        bound_hi,
        witness_node,
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "single-pass .rls node line parser tracking symbol tables and control depth"
)]
fn parse_node_line<'a>(
    line_no: usize,
    mut parts: impl Iterator<Item = &'a str>,
    nodes: &mut Vec<NodeFrame>,
    global_symbols: &mut HashMap<String, u32>,
    func_symbols: &mut HashMap<String, u32>,
    seg_symbols: &HashMap<String, u16>,
    const_symbols: &HashMap<String, i64>,
    current_func_start: &mut Option<u32>,
    ctrl_depth: &mut usize,
) -> Result<(), RlsError> {
    let label = parts.next().ok_or_else(|| RlsError::LineParse {
        line: line_no,
        message: "missing node label".to_owned(),
    })?;
    let eq = parts.next().ok_or_else(|| RlsError::LineParse {
        line: line_no,
        message: "expected '=' after node label".to_owned(),
    })?;
    if eq != "=" {
        return Err(RlsError::LineParse {
            line: line_no,
            message: format!("expected '=' after '{label}', got '{eq}'"),
        });
    }

    let op_tok = parts.next().ok_or_else(|| RlsError::LineParse {
        line: line_no,
        message: "missing opcode".to_owned(),
    })?;
    let opcode = parse_opcode(line_no, op_tok)?;

    let lane_tok = parts.next().ok_or_else(|| RlsError::LineParse {
        line: line_no,
        message: "missing type lane".to_owned(),
    })?;
    let type_lane = parse_type_lane(line_no, lane_tok)?;

    let mut fusion_group: u8 = 1;
    let mut policy = ExecPolicy::SimdStream;
    let mut proof_idx: u8 = 0;
    let mut explicit_token: Option<TokenOp> = None;
    let mut const_val: Option<f64> = None;
    let mut const_i64_val: Option<i64> = None;
    let mut raw_a: Option<&str> = None;
    let mut raw_b: Option<&str> = None;
    let mut raw_c: Option<&str> = None;
    let mut raw_d: Option<&str> = None;
    let mut raw_table: Option<&str> = None;
    let mut raw_idx: Option<&str> = None;

    for kv in parts {
        let Some((k, v)) = kv.split_once('=') else {
            return Err(RlsError::LineParse {
                line: line_no,
                message: format!("expected key=value in node directive, got '{kv}'"),
            });
        };
        match k {
            "fg" => {
                fusion_group = v.parse::<u8>().map_err(|_e| RlsError::LineParse {
                    line: line_no,
                    message: format!("invalid fusion_group '{v}'"),
                })?;
            }
            "pol" => {
                policy = parse_policy(line_no, v)?;
            }
            "proof" => {
                proof_idx = v.parse::<u8>().map_err(|_e| RlsError::LineParse {
                    line: line_no,
                    message: format!("invalid proof_idx '{v}'"),
                })?;
            }
            "tok" => {
                explicit_token = Some(parse_token_op(line_no, v)?);
            }
            "const" => {
                if opcode == Opcode::ConstI64 {
                    const_i64_val = Some(if let Some(lit) = parse_i64_auto(v) {
                        lit
                    } else {
                        eval_const_expr(line_no, v, const_symbols)?
                    });
                } else {
                    const_val = Some(v.parse::<f64>().map_err(|_e| RlsError::LineParse {
                        line: line_no,
                        message: format!("invalid f64 constant '{v}'"),
                    })?);
                }
            }
            "const_i64" => {
                const_i64_val = Some(if let Some(lit) = parse_i64_auto(v) {
                    lit
                } else {
                    eval_const_expr(line_no, v, const_symbols)?
                });
            }
            "a" => {
                raw_a = Some(v);
            }
            "b" => {
                raw_b = Some(v);
            }
            "c" => {
                raw_c = Some(v);
            }
            "d" => {
                raw_d = Some(v);
            }
            "table" => {
                raw_table = Some(v);
            }
            "idx" => {
                raw_idx = Some(v);
            }
            _ => {
                return Err(RlsError::LineParse {
                    line: line_no,
                    message: format!("unknown node attribute '{k}'"),
                });
            }
        }
    }

    let schedule = ScheduleHint {
        fusion_group: fusion_group & 0x0F,
        policy,
    };

    let active_symbols: &HashMap<String, u32> = if current_func_start.is_some() {
        func_symbols
    } else {
        global_symbols
    };

    let frame = if opcode == Opcode::ConstF64 {
        let c = const_val.ok_or_else(|| RlsError::LineParse {
            line: line_no,
            message: "ConstF64 requires const=<f64>".to_owned(),
        })?;
        let mut f = NodeFrame::const_f64(c, schedule);
        f.type_lane = type_lane;
        f.proof_idx = proof_idx;
        if let Some(tok) = explicit_token {
            f.token_op = tok;
        }
        f
    } else if opcode == Opcode::ConstI64 {
        let c = const_i64_val.ok_or_else(|| RlsError::LineParse {
            line: line_no,
            message: "ConstI64 requires const_i64=<i64>".to_owned(),
        })?;
        let mut f = NodeFrame::const_i64(c, schedule);
        f.type_lane = type_lane;
        f.proof_idx = proof_idx;
        if let Some(tok) = explicit_token {
            f.token_op = tok;
        }
        f
    } else {
        let in_a = if opcode == Opcode::CallIndirect {
            let table_str = raw_table.or(raw_a).ok_or_else(|| RlsError::LineParse {
                line: line_no,
                message: "CallIndirect requires table=<u16> and idx=<node>".to_owned(),
            })?;
            let idx_str = raw_idx.ok_or_else(|| RlsError::LineParse {
                line: line_no,
                message: "CallIndirect requires table=<u16> and idx=<node>".to_owned(),
            })?;
            let table_id = table_str.parse::<u16>().map_err(|_e| RlsError::LineParse {
                line: line_no,
                message: format!("invalid CallIndirect table id '{table_str}'"),
            })?;
            let idx_node = resolve_sym_or_u32(line_no, idx_str, active_symbols)?;
            let idx16 = u16::try_from(idx_node).map_err(|_e| {
                RlsError::Symbol(TranspileError::FmaOperandIndexOverflow {
                    symbol: idx_str.to_owned(),
                    node_idx: idx_node,
                })
            })?;
            NodeFrame::encode_u16_pair(table_id, idx16)
        } else if opcode == Opcode::CallArg && proof_idx == 1 {
            let a16 = match raw_a {
                None | Some("none") => CALL_ARG_SENTINEL,
                Some(a_str) => {
                    let idx_val = resolve_sym_or_u32(line_no, a_str, active_symbols)?;
                    u16::try_from(idx_val).map_err(|_e| {
                        RlsError::Symbol(TranspileError::FmaOperandIndexOverflow {
                            symbol: a_str.to_owned(),
                            node_idx: idx_val,
                        })
                    })?
                }
            };
            let b16 = match raw_b {
                None | Some("none") => CALL_ARG_SENTINEL,
                Some(b_str) => {
                    let idx_val = resolve_sym_or_u32(line_no, b_str, active_symbols)?;
                    u16::try_from(idx_val).map_err(|_e| {
                        RlsError::Symbol(TranspileError::FmaOperandIndexOverflow {
                            symbol: b_str.to_owned(),
                            node_idx: idx_val,
                        })
                    })?
                }
            };
            NodeFrame::encode_u16_pair(a16, b16)
        } else if opcode == Opcode::CallArg && (raw_c.is_some() || raw_d.is_some()) {
            let a_str = raw_a.ok_or_else(|| RlsError::LineParse {
                line: line_no,
                message: "packed CallArg requires a=, b=, and c=".to_owned(),
            })?;
            let b_str = raw_b.ok_or_else(|| RlsError::LineParse {
                line: line_no,
                message: "packed CallArg requires a=, b=, and c=".to_owned(),
            })?;
            let a16 = if a_str == "none" {
                CALL_ARG_SENTINEL
            } else {
                let idx_val = resolve_sym_or_u32(line_no, a_str, active_symbols)?;
                u16::try_from(idx_val).map_err(|_e| {
                    RlsError::Symbol(TranspileError::FmaOperandIndexOverflow {
                        symbol: a_str.to_owned(),
                        node_idx: idx_val,
                    })
                })?
            };
            let b16 = if b_str == "none" {
                CALL_ARG_SENTINEL
            } else {
                let idx_val = resolve_sym_or_u32(line_no, b_str, active_symbols)?;
                u16::try_from(idx_val).map_err(|_e| {
                    RlsError::Symbol(TranspileError::FmaOperandIndexOverflow {
                        symbol: b_str.to_owned(),
                        node_idx: idx_val,
                    })
                })?
            };
            NodeFrame::encode_u16_pair(a16, b16)
        } else if matches!(
            opcode,
            Opcode::SysArgv
                | Opcode::SysRead
                | Opcode::SysWrite
                | Opcode::SysBind
                | Opcode::SysConnect
                | Opcode::SysGetsockname
                | Opcode::SysSendTo
                | Opcode::SysRecvFrom
                | Opcode::SysEpollWait
        ) {
            let a_str = raw_a.ok_or_else(|| RlsError::LineParse {
                line: line_no,
                message: format!("{opcode:?} requires a=, b=, and c="),
            })?;
            let b_str = raw_b.ok_or_else(|| RlsError::LineParse {
                line: line_no,
                message: format!("{opcode:?} requires a=, b=, and c="),
            })?;
            let a_idx = resolve_sym_or_u32(line_no, a_str, active_symbols)?;
            let a16 = u16::try_from(a_idx).map_err(|_e| {
                RlsError::Symbol(TranspileError::FmaOperandIndexOverflow {
                    symbol: a_str.to_owned(),
                    node_idx: a_idx,
                })
            })?;
            let slot16 = b_str.parse::<u16>().map_err(|_e| RlsError::LineParse {
                line: line_no,
                message: format!("expected numeric region slot for b=, got '{b_str}'"),
            })?;
            NodeFrame::encode_u16_pair(a16, slot16)
        } else if matches!(
            opcode,
            Opcode::SysSocket | Opcode::SysSetsockopt | Opcode::SysEpollCtl
        ) {
            let a_str = raw_a.ok_or_else(|| RlsError::LineParse {
                line: line_no,
                message: format!("{opcode:?} requires a=, b=, and c="),
            })?;
            let b_str = raw_b.ok_or_else(|| RlsError::LineParse {
                line: line_no,
                message: format!("{opcode:?} requires a=, b=, and c="),
            })?;
            let a_idx = resolve_sym_or_u32(line_no, a_str, active_symbols)?;
            let b_idx = resolve_sym_or_u32(line_no, b_str, active_symbols)?;
            let a16 = u16::try_from(a_idx).map_err(|_e| {
                RlsError::Symbol(TranspileError::FmaOperandIndexOverflow {
                    symbol: a_str.to_owned(),
                    node_idx: a_idx,
                })
            })?;
            let b16 = u16::try_from(b_idx).map_err(|_e| {
                RlsError::Symbol(TranspileError::FmaOperandIndexOverflow {
                    symbol: b_str.to_owned(),
                    node_idx: b_idx,
                })
            })?;
            NodeFrame::encode_u16_pair(a16, b16)
        } else if matches!(opcode, Opcode::SysStat | Opcode::SysAccept) {
            let a_str = raw_a.ok_or_else(|| RlsError::LineParse {
                line: line_no,
                message: format!("{opcode:?} requires a=, b=, c=, and d="),
            })?;
            let b_str = raw_b.ok_or_else(|| RlsError::LineParse {
                line: line_no,
                message: format!("{opcode:?} requires a=, b=, c=, and d="),
            })?;
            let a_idx = resolve_sym_or_u32(line_no, a_str, active_symbols)?;
            let a16 = u16::try_from(a_idx).map_err(|_e| {
                RlsError::Symbol(TranspileError::FmaOperandIndexOverflow {
                    symbol: a_str.to_owned(),
                    node_idx: a_idx,
                })
            })?;
            let opt_slot16 = if b_str == "none" {
                CALL_ARG_SENTINEL
            } else {
                b_str.parse::<u16>().map_err(|_e| RlsError::LineParse {
                    line: line_no,
                    message: format!(
                        "expected numeric region slot or 'none' for b=, got '{b_str}'"
                    ),
                })?
            };
            NodeFrame::encode_u16_pair(a16, opt_slot16)
        } else if opcode == Opcode::FfiBuf {
            let a_str = raw_a.ok_or_else(|| RlsError::LineParse {
                line: line_no,
                message: "FfiBuf requires a=<slot>, b=<mode>, c=<off>, and d=<len>".to_owned(),
            })?;
            let b_str = raw_b.ok_or_else(|| RlsError::LineParse {
                line: line_no,
                message: "FfiBuf requires a=<slot>, b=<mode>, c=<off>, and d=<len>".to_owned(),
            })?;
            let slot16 = a_str.parse::<u16>().map_err(|_e| RlsError::LineParse {
                line: line_no,
                message: format!("expected numeric region slot for FfiBuf a=, got '{a_str}'"),
            })?;
            let mode16 = parse_ffi_buf_mode(line_no, b_str)?;
            NodeFrame::encode_u16_pair(slot16, mode16)
        } else if opcode == Opcode::FfiCall {
            let a_str = raw_a.ok_or_else(|| RlsError::LineParse {
                line: line_no,
                message: "FfiCall requires a=<ffi_id>".to_owned(),
            })?;
            let ffi_id = a_str.parse::<u16>().map_err(|_e| RlsError::LineParse {
                line: line_no,
                message: format!("expected numeric FFI import id for FfiCall a=, got '{a_str}'"),
            })?;
            let arg0 = match raw_b {
                None | Some("none") => CALL_ARG_SENTINEL,
                Some(b_str) => {
                    let b_idx = resolve_sym_or_u32(line_no, b_str, active_symbols)?;
                    u16::try_from(b_idx).map_err(|_e| {
                        RlsError::Symbol(TranspileError::FmaOperandIndexOverflow {
                            symbol: b_str.to_owned(),
                            node_idx: b_idx,
                        })
                    })?
                }
            };
            NodeFrame::encode_u16_pair(ffi_id, arg0)
        } else if opcode == Opcode::RegionColumnStore {
            let a_str = raw_a.ok_or_else(|| RlsError::LineParse {
                line: line_no,
                message: "RegionColumnStore requires a=, b=, and c=".to_owned(),
            })?;
            let slot16 = a_str.parse::<u16>().map_err(|_e| RlsError::LineParse {
                line: line_no,
                message: format!("expected numeric region slot for a=, got '{a_str}'"),
            })?;
            let len16 = match raw_b {
                None | Some("none") => CALL_ARG_SENTINEL,
                Some(b_str) => {
                    let b_idx = resolve_sym_or_u32(line_no, b_str, active_symbols)?;
                    u16::try_from(b_idx).map_err(|_e| {
                        RlsError::Symbol(TranspileError::FmaOperandIndexOverflow {
                            symbol: b_str.to_owned(),
                            node_idx: b_idx,
                        })
                    })?
                }
            };
            NodeFrame::encode_u16_pair(slot16, len16)
        } else if let Some(a_str) = raw_a {
            if matches!(opcode, Opcode::ConstDataLen | Opcode::ConstDataLoad) {
                if let Some(&seg_id) = seg_symbols.get(a_str) {
                    u32::from(seg_id)
                } else {
                    a_str.parse::<u32>().map_err(|_e| RlsError::LineParse {
                        line: line_no,
                        message: format!(
                            "expected numeric or named const data segment for a=, got '{a_str}'"
                        ),
                    })?
                }
            } else if matches!(
                opcode,
                Opcode::ArenaInput
                    | Opcode::ArenaMutate
                    | Opcode::LocalGet
                    | Opcode::LocalSet
                    | Opcode::Block
                    | Opcode::Loop
                    | Opcode::Br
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
                    | Opcode::Func
                    | Opcode::Call
                    | Opcode::TaskSpawn
                    | Opcode::SysArgc
                    | Opcode::ChanSend
                    | Opcode::ChanTrySend
                    | Opcode::ChanRecv
                    | Opcode::ChanTryRecv
                    | Opcode::ChanRecvVal
                    | Opcode::ChanClose
                    | Opcode::ChanBindEventfd
                    | Opcode::TaskSelf
                    | Opcode::SysCpuCount
            ) {
                a_str.parse::<u32>().map_err(|_e| RlsError::LineParse {
                    line: line_no,
                    message: format!("expected numeric operand for a=, got '{a_str}'"),
                })?
            } else if opcode == Opcode::CallArg && a_str == "none" {
                u32::from(CALL_ARG_SENTINEL)
            } else {
                resolve_sym_or_u32(line_no, a_str, active_symbols)?
            }
        } else {
            0
        };

        let in_b = if matches!(opcode, Opcode::Fma | Opcode::RegionStore) {
            if raw_a.is_none() {
                return Err(RlsError::LineParse {
                    line: line_no,
                    message: format!("{opcode:?} requires a=, b=, and c="),
                });
            }
            let b_str = raw_b.ok_or_else(|| RlsError::LineParse {
                line: line_no,
                message: format!("{opcode:?} requires a=, b=, and c="),
            })?;
            let c_str = raw_c.ok_or_else(|| RlsError::LineParse {
                line: line_no,
                message: format!("{opcode:?} requires a=, b=, and c="),
            })?;
            let b_idx = resolve_sym_or_u32(line_no, b_str, active_symbols)?;
            let c_idx = resolve_sym_or_u32(line_no, c_str, active_symbols)?;
            let b16 = u16::try_from(b_idx).map_err(|_e| {
                RlsError::Symbol(TranspileError::FmaOperandIndexOverflow {
                    symbol: b_str.to_owned(),
                    node_idx: b_idx,
                })
            })?;
            let c16 = u16::try_from(c_idx).map_err(|_e| {
                RlsError::Symbol(TranspileError::FmaOperandIndexOverflow {
                    symbol: c_str.to_owned(),
                    node_idx: c_idx,
                })
            })?;
            NodeFrame::encode_u16_pair(b16, c16)
        } else if opcode == Opcode::RegionColumn {
            match raw_b {
                None | Some("none") => u32::from(CALL_ARG_SENTINEL),
                Some(b_str) => resolve_sym_or_u32(line_no, b_str, active_symbols)?,
            }
        } else if opcode == Opcode::RegionColumnStore {
            let c_str = raw_c.ok_or_else(|| RlsError::LineParse {
                line: line_no,
                message: "RegionColumnStore requires a=, b=, and c=".to_owned(),
            })?;
            resolve_sym_or_u32(line_no, c_str, active_symbols)?
        } else if matches!(
            opcode,
            Opcode::Call | Opcode::CallIndirect | Opcode::TaskSpawn
        ) {
            let arg0 = match raw_b {
                None | Some("none") => CALL_ARG_SENTINEL,
                Some(b_str) => {
                    let b_idx = resolve_sym_or_u32(line_no, b_str, active_symbols)?;
                    u16::try_from(b_idx).map_err(|_e| {
                        RlsError::Symbol(TranspileError::FmaOperandIndexOverflow {
                            symbol: b_str.to_owned(),
                            node_idx: b_idx,
                        })
                    })?
                }
            };
            let arg1 = match raw_c {
                None | Some("none") => CALL_ARG_SENTINEL,
                Some(c_str) => {
                    let c_idx = resolve_sym_or_u32(line_no, c_str, active_symbols)?;
                    u16::try_from(c_idx).map_err(|_e| {
                        RlsError::Symbol(TranspileError::FmaOperandIndexOverflow {
                            symbol: c_str.to_owned(),
                            node_idx: c_idx,
                        })
                    })?
                }
            };
            NodeFrame::encode_u16_pair(arg0, arg1)
        } else if opcode == Opcode::CallArg && proof_idx == 1 {
            let c16 = match raw_c {
                None | Some("none") => CALL_ARG_SENTINEL,
                Some(c_str) => {
                    let c_idx = resolve_sym_or_u32(line_no, c_str, active_symbols)?;
                    u16::try_from(c_idx).map_err(|_e| {
                        RlsError::Symbol(TranspileError::FmaOperandIndexOverflow {
                            symbol: c_str.to_owned(),
                            node_idx: c_idx,
                        })
                    })?
                }
            };
            let d16 = match raw_d {
                None | Some("none") => CALL_ARG_SENTINEL,
                Some(d_str) => {
                    let d_idx = resolve_sym_or_u32(line_no, d_str, active_symbols)?;
                    u16::try_from(d_idx).map_err(|_e| {
                        RlsError::Symbol(TranspileError::FmaOperandIndexOverflow {
                            symbol: d_str.to_owned(),
                            node_idx: d_idx,
                        })
                    })?
                }
            };
            NodeFrame::encode_u16_pair(c16, d16)
        } else if opcode == Opcode::FfiCall {
            let arg1 = match raw_c {
                None | Some("none") => CALL_ARG_SENTINEL,
                Some(c_str) => {
                    let c_idx = resolve_sym_or_u32(line_no, c_str, active_symbols)?;
                    u16::try_from(c_idx).map_err(|_e| {
                        RlsError::Symbol(TranspileError::FmaOperandIndexOverflow {
                            symbol: c_str.to_owned(),
                            node_idx: c_idx,
                        })
                    })?
                }
            };
            let arg2 = match raw_d {
                None | Some("none") => CALL_ARG_SENTINEL,
                Some(d_str) => {
                    let d_idx = resolve_sym_or_u32(line_no, d_str, active_symbols)?;
                    u16::try_from(d_idx).map_err(|_e| {
                        RlsError::Symbol(TranspileError::FmaOperandIndexOverflow {
                            symbol: d_str.to_owned(),
                            node_idx: d_idx,
                        })
                    })?
                }
            };
            NodeFrame::encode_u16_pair(arg1, arg2)
        } else if opcode == Opcode::CallArg {
            if let Some(d_str) = raw_d {
                let c_str = raw_c.ok_or_else(|| RlsError::LineParse {
                    line: line_no,
                    message: "CallArg with d= also requires c=".to_owned(),
                })?;
                let c_idx = resolve_sym_or_u32(line_no, c_str, active_symbols)?;
                let d_idx = resolve_sym_or_u32(line_no, d_str, active_symbols)?;
                let c16 = u16::try_from(c_idx).map_err(|_e| {
                    RlsError::Symbol(TranspileError::FmaOperandIndexOverflow {
                        symbol: c_str.to_owned(),
                        node_idx: c_idx,
                    })
                })?;
                let d16 = u16::try_from(d_idx).map_err(|_e| {
                    RlsError::Symbol(TranspileError::FmaOperandIndexOverflow {
                        symbol: d_str.to_owned(),
                        node_idx: d_idx,
                    })
                })?;
                NodeFrame::encode_u16_pair(c16, d16)
            } else if let Some(c_str) = raw_c {
                if c_str == "none" {
                    u32::from(CALL_ARG_SENTINEL)
                } else {
                    resolve_sym_or_u32(line_no, c_str, active_symbols)?
                }
            } else {
                match raw_b {
                    None | Some("none") => u32::from(CALL_ARG_SENTINEL),
                    Some(b_str) => resolve_sym_or_u32(line_no, b_str, active_symbols)?,
                }
            }
        } else if matches!(
            opcode,
            Opcode::SysArgv
                | Opcode::SysRead
                | Opcode::SysWrite
                | Opcode::SysBind
                | Opcode::SysConnect
                | Opcode::SysGetsockname
                | Opcode::SysSendTo
                | Opcode::SysRecvFrom
                | Opcode::FfiBuf
        ) {
            let c_str = raw_c.ok_or_else(|| RlsError::LineParse {
                line: line_no,
                message: format!("{opcode:?} requires a=, b=, c=, and d="),
            })?;
            let d_str = raw_d.ok_or_else(|| RlsError::LineParse {
                line: line_no,
                message: format!("{opcode:?} requires a=, b=, c=, and d="),
            })?;
            let c_idx = resolve_sym_or_u32(line_no, c_str, active_symbols)?;
            let d_idx = resolve_sym_or_u32(line_no, d_str, active_symbols)?;
            let c16 = u16::try_from(c_idx).map_err(|_e| {
                RlsError::Symbol(TranspileError::FmaOperandIndexOverflow {
                    symbol: c_str.to_owned(),
                    node_idx: c_idx,
                })
            })?;
            let d16 = u16::try_from(d_idx).map_err(|_e| {
                RlsError::Symbol(TranspileError::FmaOperandIndexOverflow {
                    symbol: d_str.to_owned(),
                    node_idx: d_idx,
                })
            })?;
            NodeFrame::encode_u16_pair(c16, d16)
        } else if matches!(
            opcode,
            Opcode::SysSocket | Opcode::SysSetsockopt | Opcode::SysEpollCtl | Opcode::SysEpollWait
        ) {
            let c_str = raw_c.ok_or_else(|| RlsError::LineParse {
                line: line_no,
                message: format!("{opcode:?} requires a=, b=, and c="),
            })?;
            resolve_sym_or_u32(line_no, c_str, active_symbols)?
        } else if opcode == Opcode::SysAccept {
            let c_str = raw_c.ok_or_else(|| RlsError::LineParse {
                line: line_no,
                message: "SysAccept requires a=, b=, c=, and d=".to_owned(),
            })?;
            let d_str = raw_d.ok_or_else(|| RlsError::LineParse {
                line: line_no,
                message: "SysAccept requires a=, b=, c=, and d=".to_owned(),
            })?;
            let c16 = if c_str == "none" {
                CALL_ARG_SENTINEL
            } else {
                let c_idx = resolve_sym_or_u32(line_no, c_str, active_symbols)?;
                u16::try_from(c_idx).map_err(|_e| {
                    RlsError::Symbol(TranspileError::FmaOperandIndexOverflow {
                        symbol: c_str.to_owned(),
                        node_idx: c_idx,
                    })
                })?
            };
            let d_idx = resolve_sym_or_u32(line_no, d_str, active_symbols)?;
            let d16 = u16::try_from(d_idx).map_err(|_e| {
                RlsError::Symbol(TranspileError::FmaOperandIndexOverflow {
                    symbol: d_str.to_owned(),
                    node_idx: d_idx,
                })
            })?;
            NodeFrame::encode_u16_pair(c16, d16)
        } else if opcode == Opcode::SysStat {
            let c_str = raw_c.ok_or_else(|| RlsError::LineParse {
                line: line_no,
                message: "SysStat requires a=, b=, c=, and d=".to_owned(),
            })?;
            let d_str = raw_d.ok_or_else(|| RlsError::LineParse {
                line: line_no,
                message: "SysStat requires a=, b=, c=, and d=".to_owned(),
            })?;
            let out_slot16 = c_str.parse::<u16>().map_err(|_e| RlsError::LineParse {
                line: line_no,
                message: format!("expected numeric output region slot for c=, got '{c_str}'"),
            })?;
            let d_idx = resolve_sym_or_u32(line_no, d_str, active_symbols)?;
            let d16 = u16::try_from(d_idx).map_err(|_e| {
                RlsError::Symbol(TranspileError::FmaOperandIndexOverflow {
                    symbol: d_str.to_owned(),
                    node_idx: d_idx,
                })
            })?;
            NodeFrame::encode_u16_pair(out_slot16, d16)
        } else if let Some(b_str) = raw_b {
            if matches!(
                opcode,
                Opcode::LocalGet
                    | Opcode::ConstDataLen
                    | Opcode::Block
                    | Opcode::Loop
                    | Opcode::If
                    | Opcode::Else
                    | Opcode::End
                    | Opcode::Br
                    | Opcode::BrIf
                    | Opcode::BrTable
                    | Opcode::RegionLen
                    | Opcode::RegionFree
                    | Opcode::RegionLease
                    | Opcode::RegionEndLease
                    | Opcode::RegionMove
                    | Opcode::RegionDrop
                    | Opcode::RegionColumn
                    | Opcode::Func
                    | Opcode::Return
                    | Opcode::SysArgc
                    | Opcode::SysOpenAt
                    | Opcode::SysClose
                    | Opcode::SysClockGettime
                    | Opcode::SysExit
                    | Opcode::SysEpollCreate
                    | Opcode::ChanRecv
                    | Opcode::ChanTryRecv
                    | Opcode::ChanRecvVal
                    | Opcode::ChanClose
                    | Opcode::TaskJoin
                    | Opcode::TaskSelf
                    | Opcode::SysCpuCount
            ) {
                b_str.parse::<u32>().map_err(|_e| RlsError::LineParse {
                    line: line_no,
                    message: format!("expected numeric operand for b=, got '{b_str}'"),
                })?
            } else {
                resolve_sym_or_u32(line_no, b_str, active_symbols)?
            }
        } else if matches!(opcode, Opcode::Else | Opcode::End) && raw_a.is_some_and(|s| s != "0") {
            1
        } else {
            0
        };

        let token_op = if let Some(tok) = explicit_token {
            tok
        } else {
            let arena_u16 = u16::try_from(in_a).unwrap_or(0);
            match opcode {
                Opcode::ArenaInput => TokenOp::read_lease(arena_u16, 1),
                Opcode::ArenaMutate => TokenOp::affine_consume(arena_u16, 1),
                _ => TokenOp::PURE,
            }
        };

        NodeFrame {
            opcode,
            type_lane,
            schedule,
            proof_idx,
            token_op,
            in_a,
            in_b,
        }
    };

    let idx = u32::try_from(nodes.len()).unwrap_or(0);
    if opcode == Opcode::Func {
        if *ctrl_depth == 0 {
            if global_symbols.contains_key(label) {
                return Err(RlsError::Symbol(TranspileError::DuplicateSymbol(
                    label.to_owned(),
                )));
            }
            global_symbols.insert(label.to_owned(), idx);
            func_symbols.clear();
            *current_func_start = Some(idx);
            *ctrl_depth = 1;
        } else {
            *ctrl_depth = ctrl_depth.saturating_add(1);
            if func_symbols.contains_key(label) {
                return Err(RlsError::Symbol(TranspileError::DuplicateSymbol(
                    label.to_owned(),
                )));
            }
            let rel = idx.saturating_sub(current_func_start.unwrap_or(0));
            func_symbols.insert(label.to_owned(), rel);
        }
    } else if let Some(fn_start) = *current_func_start {
        if func_symbols.contains_key(label) {
            return Err(RlsError::Symbol(TranspileError::DuplicateSymbol(
                label.to_owned(),
            )));
        }
        let rel = idx.saturating_sub(fn_start);
        func_symbols.insert(label.to_owned(), rel);
        if matches!(opcode, Opcode::Block | Opcode::Loop | Opcode::If) {
            *ctrl_depth = ctrl_depth.saturating_add(1);
        } else if opcode == Opcode::End {
            *ctrl_depth = ctrl_depth.saturating_sub(1);
            if *ctrl_depth == 0 {
                *current_func_start = None;
                func_symbols.clear();
            }
        }
    } else {
        if global_symbols.contains_key(label) {
            return Err(RlsError::Symbol(TranspileError::DuplicateSymbol(
                label.to_owned(),
            )));
        }
        global_symbols.insert(label.to_owned(), idx);
    }
    nodes.push(frame);
    Ok(())
}

fn resolve_sym_or_u32(
    line_no: usize,
    raw: &str,
    symbols: &HashMap<String, u32>,
) -> Result<u32, RlsError> {
    if let Some(idx) = symbols.get(raw).copied() {
        return Ok(idx);
    }
    if let Ok(num) = raw.parse::<u32>() {
        return Ok(num);
    }
    if line_no == 0 {
        Err(RlsError::Symbol(TranspileError::UnknownSymbol(
            raw.to_owned(),
        )))
    } else {
        Err(RlsError::LineParse {
            line: line_no,
            message: format!("unknown node symbol or index '{raw}'"),
        })
    }
}

fn parse_u64_auto(raw: &str) -> Option<u64> {
    if let Some(hex) = raw.strip_prefix("0x").or_else(|| raw.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16).ok()
    } else {
        raw.parse::<u64>().ok()
    }
}

fn parse_i64_auto(raw: &str) -> Option<i64> {
    if let Some(neg_hex) = raw.strip_prefix("-0x").or_else(|| raw.strip_prefix("-0X")) {
        let mag = u64::from_str_radix(neg_hex, 16).ok()?;
        if mag == (1_u64 << 63) {
            Some(i64::MIN)
        } else {
            i64::try_from(mag).ok()?.checked_neg()
        }
    } else if let Some(hex) = raw.strip_prefix("0x").or_else(|| raw.strip_prefix("0X")) {
        let bits = u64::from_str_radix(hex, 16).ok()?;
        #[expect(
            clippy::cast_possible_wrap,
            reason = "hex literal in const_i64 encodes exact 64-bit two's-complement bit pattern"
        )]
        Some(bits as i64)
    } else {
        raw.parse::<i64>().ok()
    }
}

const MAX_CONST_EXPR_DEPTH: usize = 64;

struct ActiveRecordBuilder {
    name: String,
    start_line: usize,
    cursor: i64,
    max_align: i64,
    field_count: usize,
    seen_fields: HashSet<String>,
}

fn is_valid_rls_ident(s: &str) -> bool {
    let bytes = s.as_bytes();
    let Some(&first) = bytes.first() else {
        return false;
    };
    if !(first.is_ascii_alphabetic() || first == b'_') {
        return false;
    }
    bytes
        .iter()
        .all(|&b| b.is_ascii_alphanumeric() || b == b'_')
}

fn is_reserved_rls_const_or_record_name(name: &str) -> bool {
    matches!(
        name,
        "none"
            | "None"
            | "true"
            | "false"
            | "void"
            | "owned"
            | "Owned"
            | "leased"
            | "Leased"
            | "moved"
            | "Moved"
            | "cap"
            | "arena"
            | "data"
            | "const"
            | "record"
            | "proof"
            | "node"
            | "output"
            | "export"
            | "import"
            | "ffi"
            | "c_export"
            | "chan"
            | "br_table"
            | "call_table"
            | "const_data"
            | "link_meta"
            | "ffi_meta"
            | "export_meta"
            | "i64"
            | "I64"
            | "f64"
            | "F64"
            | "u8"
            | "U8"
            | "mask"
            | "Mask"
            | "bool"
            | "Bool"
            | "BoolMask"
            | "plain"
            | "Plain"
            | "input"
            | "Input"
            | "Output"
            | "scalar"
            | "region"
            | "ptr_ro"
            | "ptr_nul"
            | "ptr_mut"
    )
}

fn align_up_i64(offset: i64, align: i64) -> Option<i64> {
    if align <= 1 {
        return Some(offset);
    }
    let rem = offset.checked_rem(align)?;
    if rem == 0 {
        Some(offset)
    } else {
        offset.checked_add(align - rem)
    }
}

fn parse_record_field_layout(line_no: usize, ty: &str) -> Result<(i64, i64), RlsError> {
    match ty {
        "u8" | "U8" | "mask" | "Mask" | "bool" | "Bool" | "BoolMask" => Ok((1, 1)),
        "i64" | "I64" | "f64" | "F64" => Ok((8, 8)),
        _ => Err(RlsError::LineParse {
            line: line_no,
            message: format!(
                "unknown record field type '{ty}' (expected u8, mask, bool, i64, or f64)"
            ),
        }),
    }
}

fn parse_const_line(
    line_no: usize,
    line: &str,
    const_symbols: &mut HashMap<String, i64>,
    declared_records: &HashSet<String>,
) -> Result<(), RlsError> {
    let Some(rest) = line.strip_prefix("const") else {
        return Err(RlsError::LineParse {
            line: line_no,
            message: "expected 'const <NAME> = <expr>'".to_owned(),
        });
    };
    let rest = rest.trim();
    let Some((lhs, rhs)) = rest.split_once('=') else {
        return Err(RlsError::LineParse {
            line: line_no,
            message: "const directive requires '=' (expected 'const <NAME> = <expr>')".to_owned(),
        });
    };
    let name = lhs.trim();
    if !is_valid_rls_ident(name) {
        return Err(RlsError::LineParse {
            line: line_no,
            message: format!("invalid const identifier '{name}'"),
        });
    }
    if is_reserved_rls_const_or_record_name(name) {
        return Err(RlsError::LineParse {
            line: line_no,
            message: format!("const name '{name}' is a reserved keyword or literal"),
        });
    }
    if const_symbols.contains_key(name) || declared_records.contains(name) {
        return Err(RlsError::LineParse {
            line: line_no,
            message: format!("duplicate const symbol '{name}'"),
        });
    }
    let expr = rhs.trim();
    if expr.is_empty() {
        return Err(RlsError::LineParse {
            line: line_no,
            message: format!("const '{name}' requires a constant expression"),
        });
    }
    let val = eval_const_expr(line_no, expr, const_symbols)?;
    const_symbols.insert(name.to_owned(), val);
    Ok(())
}

fn parse_record_start_line(
    line_no: usize,
    line: &str,
    const_symbols: &mut HashMap<String, i64>,
    declared_records: &mut HashSet<String>,
) -> Result<Option<ActiveRecordBuilder>, RlsError> {
    let Some(rest) = line.strip_prefix("record") else {
        return Err(RlsError::LineParse {
            line: line_no,
            message: "expected 'record <Name> { ... }'".to_owned(),
        });
    };
    let rest = rest.trim();
    let Some((raw_name, after_open)) = rest.split_once('{') else {
        return Err(RlsError::LineParse {
            line: line_no,
            message: "record directive requires '{' (expected 'record <Name> { ... }')".to_owned(),
        });
    };
    let name = raw_name.trim();
    if !is_valid_rls_ident(name) {
        return Err(RlsError::LineParse {
            line: line_no,
            message: format!("invalid record identifier '{name}'"),
        });
    }
    if is_reserved_rls_const_or_record_name(name) {
        return Err(RlsError::LineParse {
            line: line_no,
            message: format!("record name '{name}' is a reserved keyword or literal"),
        });
    }
    if declared_records.contains(name) || const_symbols.contains_key(name) {
        return Err(RlsError::LineParse {
            line: line_no,
            message: format!("duplicate record symbol '{name}'"),
        });
    }

    let mut builder = ActiveRecordBuilder {
        name: name.to_owned(),
        start_line: line_no,
        cursor: 0,
        max_align: 1,
        field_count: 0,
        seen_fields: HashSet::new(),
    };

    if let Some((before_close, after_close)) = after_open.split_once('}') {
        if !after_close.trim().is_empty() {
            return Err(RlsError::LineParse {
                line: line_no,
                message: format!(
                    "unexpected tokens after '}}' closing record '{}': '{}'",
                    builder.name,
                    after_close.trim()
                ),
            });
        }
        parse_record_fields_chunk(line_no, before_close, &mut builder, const_symbols)?;
        finalize_record_builder(line_no, builder, const_symbols, declared_records)?;
        Ok(None)
    } else {
        parse_record_fields_chunk(line_no, after_open, &mut builder, const_symbols)?;
        Ok(Some(builder))
    }
}

fn parse_record_fields_chunk(
    line_no: usize,
    chunk: &str,
    builder: &mut ActiveRecordBuilder,
    const_symbols: &mut HashMap<String, i64>,
) -> Result<(), RlsError> {
    if chunk.contains('{') || chunk.contains('}') {
        return Err(RlsError::LineParse {
            line: line_no,
            message: format!("unexpected brace inside record '{}' body", builder.name),
        });
    }
    for raw_item in chunk.split([',', ';']) {
        let item = raw_item.trim();
        if item.is_empty() {
            continue;
        }
        let Some((raw_field, raw_ty)) = item.split_once(':') else {
            return Err(RlsError::LineParse {
                line: line_no,
                message: format!(
                    "invalid field declaration '{item}' in record '{}' (expected '<field>: <type>')",
                    builder.name
                ),
            });
        };
        if raw_ty.contains(':') {
            return Err(RlsError::LineParse {
                line: line_no,
                message: format!(
                    "invalid field declaration '{item}' in record '{}' (unexpected extra ':')",
                    builder.name
                ),
            });
        }
        let field_name = raw_field.trim();
        let field_ty = raw_ty.trim();
        if !is_valid_rls_ident(field_name) {
            return Err(RlsError::LineParse {
                line: line_no,
                message: format!(
                    "invalid field identifier '{field_name}' in record '{}'",
                    builder.name
                ),
            });
        }
        if matches!(field_name, "SIZE" | "ALIGN") {
            return Err(RlsError::LineParse {
                line: line_no,
                message: format!(
                    "field name '{field_name}' is reserved in record '{}'",
                    builder.name
                ),
            });
        }
        if !builder.seen_fields.insert(field_name.to_owned()) {
            return Err(RlsError::LineParse {
                line: line_no,
                message: format!(
                    "duplicate field '{field_name}' in record '{}'",
                    builder.name
                ),
            });
        }
        let (size, align) = parse_record_field_layout(line_no, field_ty)?;
        let aligned_off =
            align_up_i64(builder.cursor, align).ok_or_else(|| RlsError::LineParse {
                line: line_no,
                message: format!(
                    "byte offset overflow laying out field '{}.{}'",
                    builder.name, field_name
                ),
            })?;
        let next_cursor = aligned_off
            .checked_add(size)
            .ok_or_else(|| RlsError::LineParse {
                line: line_no,
                message: format!(
                    "byte size overflow laying out field '{}.{}'",
                    builder.name, field_name
                ),
            })?;
        const_symbols.insert(format!("{}.{field_name}", builder.name), aligned_off);
        builder.cursor = next_cursor;
        if align > builder.max_align {
            builder.max_align = align;
        }
        builder.field_count += 1;
    }
    Ok(())
}

fn finalize_record_builder(
    line_no: usize,
    builder: ActiveRecordBuilder,
    const_symbols: &mut HashMap<String, i64>,
    declared_records: &mut HashSet<String>,
) -> Result<(), RlsError> {
    if builder.field_count == 0 {
        return Err(RlsError::LineParse {
            line: line_no,
            message: format!("record '{}' must declare at least one field", builder.name),
        });
    }
    let total_size =
        align_up_i64(builder.cursor, builder.max_align).ok_or_else(|| RlsError::LineParse {
            line: line_no,
            message: format!("byte size overflow finalizing record '{}'", builder.name),
        })?;
    const_symbols.insert(format!("{}.ALIGN", builder.name), builder.max_align);
    const_symbols.insert(format!("{}.SIZE", builder.name), total_size);
    declared_records.insert(builder.name);
    Ok(())
}

struct ConstExprParser<'a> {
    line_no: usize,
    bytes: &'a [u8],
    src: &'a str,
    pos: usize,
    symbols: &'a HashMap<String, i64>,
}

impl<'a> ConstExprParser<'a> {
    fn new(line_no: usize, src: &'a str, symbols: &'a HashMap<String, i64>) -> Self {
        Self {
            line_no,
            bytes: src.as_bytes(),
            src,
            pos: 0,
            symbols,
        }
    }

    fn err(&self, msg: impl Into<String>) -> RlsError {
        RlsError::LineParse {
            line: self.line_no,
            message: msg.into(),
        }
    }

    fn skip_ws(&mut self) {
        while let Some(&b) = self.bytes.get(self.pos) {
            if b.is_ascii_whitespace() {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_expr(&mut self, depth: usize) -> Result<i64, RlsError> {
        if depth > MAX_CONST_EXPR_DEPTH {
            return Err(self.err("const expression nesting exceeds maximum depth (64)"));
        }
        let mut lhs = self.parse_term(depth)?;
        loop {
            self.skip_ws();
            match self.peek() {
                Some(b'+') => {
                    self.pos += 1;
                    let rhs = self.parse_term(depth)?;
                    lhs = lhs
                        .checked_add(rhs)
                        .ok_or_else(|| self.err("i64 arithmetic overflow in const '+'"))?;
                }
                Some(b'-') => {
                    self.pos += 1;
                    let rhs = self.parse_term(depth)?;
                    lhs = lhs
                        .checked_sub(rhs)
                        .ok_or_else(|| self.err("i64 arithmetic overflow in const '-'"))?;
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_term(&mut self, depth: usize) -> Result<i64, RlsError> {
        let mut lhs = self.parse_unary(depth)?;
        loop {
            self.skip_ws();
            match self.peek() {
                Some(b'*') => {
                    self.pos += 1;
                    let rhs = self.parse_unary(depth)?;
                    lhs = lhs
                        .checked_mul(rhs)
                        .ok_or_else(|| self.err("i64 arithmetic overflow in const '*'"))?;
                }
                Some(b'/' | b'%') => {
                    return Err(
                        self.err("division '/' and modulo '%' are forbidden in const expressions")
                    );
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self, depth: usize) -> Result<i64, RlsError> {
        if depth > MAX_CONST_EXPR_DEPTH {
            return Err(self.err("const expression nesting exceeds maximum depth (64)"));
        }
        self.skip_ws();
        if self.peek() == Some(b'-') {
            self.pos += 1;
            // Handle `-9223372036854775808` and `-0x8000000000000000` (`i64::MIN`) directly.
            if self.peek().is_some_and(|b| b.is_ascii_digit()) {
                let mag = self.parse_unsigned_literal()?;
                if mag == (1_u64 << 63) {
                    return Ok(i64::MIN);
                }
                let pos_i64 = i64::try_from(mag)
                    .map_err(|_e| self.err("i64 literal overflow in const expression"))?;
                return pos_i64
                    .checked_neg()
                    .ok_or_else(|| self.err("i64 arithmetic overflow in unary '-'"));
            }
            let inner = self.parse_unary(depth + 1)?;
            return inner
                .checked_neg()
                .ok_or_else(|| self.err("i64 arithmetic overflow in unary '-'"));
        }
        self.parse_primary(depth)
    }

    fn parse_primary(&mut self, depth: usize) -> Result<i64, RlsError> {
        self.skip_ws();
        match self.peek() {
            Some(b'(') => {
                self.pos += 1;
                let val = self.parse_expr(depth + 1)?;
                self.skip_ws();
                if self.peek() != Some(b')') {
                    return Err(self.err("expected closing ')' in const expression"));
                }
                self.pos += 1;
                Ok(val)
            }
            Some(b) if b.is_ascii_digit() => {
                let mag = self.parse_unsigned_literal()?;
                i64::try_from(mag)
                    .map_err(|_e| self.err("i64 literal overflow in const expression"))
            }
            Some(b) if b.is_ascii_alphabetic() || b == b'_' => {
                let start = self.pos;
                while let Some(&c) = self.bytes.get(self.pos) {
                    if c.is_ascii_alphanumeric() || c == b'_' {
                        self.pos += 1;
                    } else {
                        break;
                    }
                }
                if self.peek() == Some(b'.') {
                    self.pos += 1;
                    let field_start = self.pos;
                    while let Some(&c) = self.bytes.get(self.pos) {
                        if c.is_ascii_alphanumeric() || c == b'_' {
                            self.pos += 1;
                        } else {
                            break;
                        }
                    }
                    if self.pos == field_start {
                        return Err(self.err("expected field name after '.' in const expression"));
                    }
                }
                let sym = self
                    .src
                    .get(start..self.pos)
                    .ok_or_else(|| self.err("invalid symbol slice in const expression"))?;
                self.symbols.get(sym).copied().ok_or_else(|| {
                    self.err(format!(
                        "unknown or forward-referenced const symbol '{sym}'"
                    ))
                })
            }
            Some(b) => Err(self.err(format!(
                "unexpected character '{}' in const expression",
                char::from(b)
            ))),
            None => Err(self.err("unexpected end of const expression")),
        }
    }

    fn parse_unsigned_literal(&mut self) -> Result<u64, RlsError> {
        let start = self.pos;
        if self.bytes.get(self.pos) == Some(&b'0')
            && matches!(self.bytes.get(self.pos + 1), Some(b'x' | b'X'))
        {
            self.pos += 2;
            let hex_start = self.pos;
            while let Some(&b) = self.bytes.get(self.pos) {
                if b.is_ascii_hexdigit() {
                    self.pos += 1;
                } else {
                    break;
                }
            }
            if self.pos == hex_start {
                return Err(self.err("expected hex digits after '0x' in const expression"));
            }
            let hex = self
                .src
                .get(hex_start..self.pos)
                .ok_or_else(|| self.err("invalid hex literal slice"))?;
            u64::from_str_radix(hex, 16)
                .map_err(|_e| self.err(format!("integer overflow in hex literal '0x{hex}'")))
        } else {
            while let Some(&b) = self.bytes.get(self.pos) {
                if b.is_ascii_digit() {
                    self.pos += 1;
                } else {
                    break;
                }
            }
            let dec = self
                .src
                .get(start..self.pos)
                .ok_or_else(|| self.err("invalid integer literal slice"))?;
            dec.parse::<u64>()
                .map_err(|_e| self.err(format!("integer overflow in literal '{dec}'")))
        }
    }
}

fn eval_const_expr(
    line_no: usize,
    expr: &str,
    const_symbols: &HashMap<String, i64>,
) -> Result<i64, RlsError> {
    let mut parser = ConstExprParser::new(line_no, expr, const_symbols);
    let val = parser.parse_expr(0)?;
    parser.skip_ws();
    if parser.peek().is_some() {
        let tail = expr.get(parser.pos..).unwrap_or("");
        return Err(RlsError::LineParse {
            line: line_no,
            message: format!("unexpected trailing token '{tail}' in const expression '{expr}'"),
        });
    }
    Ok(val)
}

fn eval_const_expr_u32(
    line_no: usize,
    expr: &str,
    const_symbols: &HashMap<String, i64>,
    attr_name: &str,
) -> Result<u32, RlsError> {
    let val = eval_const_expr(line_no, expr, const_symbols)?;
    u32::try_from(val).map_err(|_e| RlsError::LineParse {
        line: line_no,
        message: format!("{attr_name} '{expr}' evaluated to {val}, outside 0..=u32::MAX"),
    })
}

fn parse_cap_mask(raw: &str) -> Option<u64> {
    if let Some(num) = parse_u64_auto(raw) {
        return Some(num);
    }
    let mut mask: u64 = 0;
    for part in raw.split(['|', '+', ',']) {
        let tok = part.trim();
        let bit = match tok {
            "none" | "NONE" | "CAP_NONE" => CAP_NONE,
            "net_ring" | "NET_RING" | "CAP_NET_RING" => CAP_NET_RING,
            "storage_dma" | "STORAGE_DMA" | "CAP_STORAGE_DMA" => CAP_STORAGE_DMA,
            "gpu_dispatch" | "GPU_DISPATCH" | "CAP_GPU_DISPATCH" => CAP_GPU_DISPATCH,
            "diverge" | "DIVERGE" | "CAP_DIVERGE" => CAP_DIVERGE,
            "fs_read" | "FS_READ" | "CAP_FS_READ" => CAP_FS_READ,
            "fs_write" | "FS_WRITE" | "CAP_FS_WRITE" => CAP_FS_WRITE,
            "net" | "NET" | "CAP_NET" => CAP_NET,
            "clock" | "CLOCK" | "CAP_CLOCK" => CAP_CLOCK,
            "stdio" | "STDIO" | "CAP_STDIO" => CAP_STDIO,
            "task" | "TASK" | "CAP_TASK" => CAP_TASK,
            "ffi" | "FFI" | "CAP_FFI" => CAP_FFI,
            other => parse_u64_auto(other)?,
        };
        mask |= bit;
    }
    Some(mask)
}

fn format_type_lane(lane: TypeLane) -> &'static str {
    match (lane.elem, lane.width) {
        (ElemType::F64, SimdWidth::Scalar) => "f64x1",
        (ElemType::F64, SimdWidth::Lane4) => "f64x4",
        (ElemType::F64, SimdWidth::Lane8) => "f64x8",
        (ElemType::I64, SimdWidth::Scalar) => "i64x1",
        (ElemType::I64, SimdWidth::Lane4) => "i64x4",
        (ElemType::I64, SimdWidth::Lane8) => "i64x8",
        (ElemType::BoolMask, SimdWidth::Scalar) => "maskx1",
        (ElemType::BoolMask, SimdWidth::Lane4) => "maskx4",
        (ElemType::BoolMask, SimdWidth::Lane8) => "maskx8",
        (ElemType::U8, SimdWidth::Scalar) => "u8x1",
        (ElemType::U8, SimdWidth::Lane4) => "u8x4",
        (ElemType::U8, SimdWidth::Lane8) => "u8x8",
    }
}

fn parse_type_lane(line_no: usize, raw: &str) -> Result<TypeLane, RlsError> {
    let lane = match raw {
        "f64x1" | "f64" | "scalar" => TypeLane::F64_SCALAR,
        "f64x4" => TypeLane {
            elem: ElemType::F64,
            width: SimdWidth::Lane4,
        },
        "f64x8" => TypeLane::F64X8,
        "i64x1" | "i64" => TypeLane {
            elem: ElemType::I64,
            width: SimdWidth::Scalar,
        },
        "i64x4" => TypeLane {
            elem: ElemType::I64,
            width: SimdWidth::Lane4,
        },
        "i64x8" => TypeLane::I64X8,
        "maskx1" | "bool" => TypeLane {
            elem: ElemType::BoolMask,
            width: SimdWidth::Scalar,
        },
        "maskx4" => TypeLane {
            elem: ElemType::BoolMask,
            width: SimdWidth::Lane4,
        },
        "maskx8" => TypeLane::MASKX8,
        "u8x1" | "u8" => TypeLane::U8_SCALAR,
        "u8x4" => TypeLane {
            elem: ElemType::U8,
            width: SimdWidth::Lane4,
        },
        "u8x8" => TypeLane {
            elem: ElemType::U8,
            width: SimdWidth::Lane8,
        },
        _ => {
            return Err(RlsError::LineParse {
                line: line_no,
                message: format!("unknown type lane '{raw}'"),
            })
        }
    };
    Ok(lane)
}

fn format_opcode(op: Opcode) -> &'static str {
    match op {
        Opcode::ArenaInput => "ArenaInput",
        Opcode::ConstF64 => "ConstF64",
        Opcode::ArenaSlice => "ArenaSlice",
        Opcode::ArenaMutate => "ArenaMutate",
        Opcode::ConstI64 => "ConstI64",
        Opcode::LocalGet => "LocalGet",
        Opcode::LocalSet => "LocalSet",
        Opcode::ConstDataLen => "ConstDataLen",
        Opcode::ConstDataLoad => "ConstDataLoad",
        Opcode::Add => "Add",
        Opcode::Sub => "Sub",
        Opcode::Mul => "Mul",
        Opcode::Div => "Div",
        Opcode::CmpGt => "CmpGt",
        Opcode::SelectZero => "SelectZero",
        Opcode::Min => "Min",
        Opcode::Max => "Max",
        Opcode::CmpLt => "CmpLt",
        Opcode::CmpEq => "CmpEq",
        Opcode::Abs => "Abs",
        Opcode::Sqrt => "Sqrt",
        Opcode::Floor => "Floor",
        Opcode::Ceil => "Ceil",
        Opcode::Ln => "Ln",
        Opcode::Exp => "Exp",
        Opcode::FilterCompact => "FilterCompact",
        Opcode::ReduceSum => "ReduceSum",
        Opcode::ReduceMax => "ReduceMax",
        Opcode::Gather => "Gather",
        Opcode::ReduceMin => "ReduceMin",
        Opcode::MaskAnd => "MaskAnd",
        Opcode::MaskOr => "MaskOr",
        Opcode::Fma => "Fma",
        Opcode::MaskNot => "MaskNot",
        Opcode::Cast => "Cast",
        Opcode::BitAnd => "BitAnd",
        Opcode::BitOr => "BitOr",
        Opcode::BitXor => "BitXor",
        Opcode::Shl => "Shl",
        Opcode::ShrU => "ShrU",
        Opcode::Rem => "Rem",
        Opcode::RingEnqueue => "RingEnqueue",
        Opcode::ShrS => "ShrS",
        Opcode::CmpLtU => "CmpLtU",
        Opcode::AssertContract => "AssertContract",
        Opcode::Block => "Block",
        Opcode::Loop => "Loop",
        Opcode::If => "If",
        Opcode::Else => "Else",
        Opcode::End => "End",
        Opcode::Br => "Br",
        Opcode::BrIf => "BrIf",
        Opcode::RegionNew => "RegionNew",
        Opcode::RegionGrow => "RegionGrow",
        Opcode::RegionLen => "RegionLen",
        Opcode::RegionLoad => "RegionLoad",
        Opcode::RegionStore => "RegionStore",
        Opcode::RegionFree => "RegionFree",
        Opcode::RegionLease => "RegionLease",
        Opcode::RegionEndLease => "RegionEndLease",
        Opcode::RegionMove => "RegionMove",
        Opcode::RegionDrop => "RegionDrop",
        Opcode::RegionColumn => "RegionColumn",
        Opcode::RegionColumnStore => "RegionColumnStore",
        Opcode::Func => "Func",
        Opcode::Return => "Return",
        Opcode::Call => "Call",
        Opcode::CallArg => "CallArg",
        Opcode::BrTable => "BrTable",
        Opcode::CallIndirect => "CallIndirect",
        Opcode::SysArgc => "SysArgc",
        Opcode::SysArgv => "SysArgv",
        Opcode::SysOpenAt => "SysOpenAt",
        Opcode::SysRead => "SysRead",
        Opcode::SysWrite => "SysWrite",
        Opcode::SysClose => "SysClose",
        Opcode::SysStat => "SysStat",
        Opcode::SysClockGettime => "SysClockGettime",
        Opcode::SysExit => "SysExit",
        Opcode::SysSocket => "SysSocket",
        Opcode::SysSetsockopt => "SysSetsockopt",
        Opcode::SysBind => "SysBind",
        Opcode::SysListen => "SysListen",
        Opcode::SysAccept => "SysAccept",
        Opcode::SysConnect => "SysConnect",
        Opcode::SysGetsockname => "SysGetsockname",
        Opcode::SysSendTo => "SysSendTo",
        Opcode::SysRecvFrom => "SysRecvFrom",
        Opcode::SysEpollCreate => "SysEpollCreate",
        Opcode::SysEpollCtl => "SysEpollCtl",
        Opcode::SysEpollWait => "SysEpollWait",
        Opcode::ChanSend => "ChanSend",
        Opcode::ChanTrySend => "ChanTrySend",
        Opcode::ChanRecv => "ChanRecv",
        Opcode::ChanTryRecv => "ChanTryRecv",
        Opcode::ChanRecvVal => "ChanRecvVal",
        Opcode::ChanClose => "ChanClose",
        Opcode::SysEventfd => "SysEventfd",
        Opcode::ChanBindEventfd => "ChanBindEventfd",
        Opcode::TaskSpawn => "TaskSpawn",
        Opcode::TaskJoin => "TaskJoin",
        Opcode::TaskSelf => "TaskSelf",
        Opcode::SysCpuCount => "SysCpuCount",
        Opcode::FfiBuf => "FfiBuf",
        Opcode::FfiCall => "FfiCall",
    }
}

fn format_elem_short(elem: ElemType) -> &'static str {
    match elem {
        ElemType::F64 => "f64",
        ElemType::I64 => "i64",
        ElemType::BoolMask => "bool",
        ElemType::U8 => "u8",
    }
}

fn parse_elem_short(line_no: usize, raw: &str) -> Result<ElemType, RlsError> {
    match raw.trim() {
        "f64" | "F64" => Ok(ElemType::F64),
        "i64" | "I64" => Ok(ElemType::I64),
        "bool" | "BoolMask" | "mask" => Ok(ElemType::BoolMask),
        "u8" | "U8" => Ok(ElemType::U8),
        other => Err(RlsError::LineParse {
            line: line_no,
            message: format!("unknown element type '{other}'"),
        }),
    }
}

fn parse_opcode(line_no: usize, raw: &str) -> Result<Opcode, RlsError> {
    let op = match raw {
        "ArenaInput" => Opcode::ArenaInput,
        "ConstF64" => Opcode::ConstF64,
        "ArenaSlice" => Opcode::ArenaSlice,
        "ArenaMutate" => Opcode::ArenaMutate,
        "ConstI64" => Opcode::ConstI64,
        "LocalGet" => Opcode::LocalGet,
        "LocalSet" => Opcode::LocalSet,
        "ConstDataLen" => Opcode::ConstDataLen,
        "ConstDataLoad" => Opcode::ConstDataLoad,
        "Add" => Opcode::Add,
        "Sub" => Opcode::Sub,
        "Mul" => Opcode::Mul,
        "Div" => Opcode::Div,
        "CmpGt" => Opcode::CmpGt,
        "SelectZero" => Opcode::SelectZero,
        "Min" => Opcode::Min,
        "Max" => Opcode::Max,
        "CmpLt" => Opcode::CmpLt,
        "CmpEq" => Opcode::CmpEq,
        "Abs" => Opcode::Abs,
        "Sqrt" => Opcode::Sqrt,
        "Floor" => Opcode::Floor,
        "Ceil" => Opcode::Ceil,
        "Ln" => Opcode::Ln,
        "Exp" => Opcode::Exp,
        "FilterCompact" => Opcode::FilterCompact,
        "ReduceSum" => Opcode::ReduceSum,
        "ReduceMax" => Opcode::ReduceMax,
        "Gather" => Opcode::Gather,
        "ReduceMin" => Opcode::ReduceMin,
        "MaskAnd" => Opcode::MaskAnd,
        "MaskOr" => Opcode::MaskOr,
        "Fma" => Opcode::Fma,
        "MaskNot" => Opcode::MaskNot,
        "Cast" => Opcode::Cast,
        "BitAnd" => Opcode::BitAnd,
        "BitOr" => Opcode::BitOr,
        "BitXor" => Opcode::BitXor,
        "Shl" => Opcode::Shl,
        "ShrU" => Opcode::ShrU,
        "Rem" => Opcode::Rem,
        "RingEnqueue" => Opcode::RingEnqueue,
        "ShrS" => Opcode::ShrS,
        "CmpLtU" => Opcode::CmpLtU,
        "AssertContract" => Opcode::AssertContract,
        "Block" => Opcode::Block,
        "Loop" => Opcode::Loop,
        "If" => Opcode::If,
        "Else" => Opcode::Else,
        "End" => Opcode::End,
        "Br" => Opcode::Br,
        "BrIf" => Opcode::BrIf,
        "RegionNew" => Opcode::RegionNew,
        "RegionGrow" => Opcode::RegionGrow,
        "RegionLen" => Opcode::RegionLen,
        "RegionLoad" => Opcode::RegionLoad,
        "RegionStore" => Opcode::RegionStore,
        "RegionFree" => Opcode::RegionFree,
        "RegionLease" => Opcode::RegionLease,
        "RegionEndLease" => Opcode::RegionEndLease,
        "RegionMove" => Opcode::RegionMove,
        "RegionDrop" => Opcode::RegionDrop,
        "RegionColumn" => Opcode::RegionColumn,
        "RegionColumnStore" => Opcode::RegionColumnStore,
        "Func" => Opcode::Func,
        "Return" => Opcode::Return,
        "Call" => Opcode::Call,
        "CallArg" => Opcode::CallArg,
        "BrTable" => Opcode::BrTable,
        "CallIndirect" => Opcode::CallIndirect,
        "SysArgc" => Opcode::SysArgc,
        "SysArgv" => Opcode::SysArgv,
        "SysOpenAt" => Opcode::SysOpenAt,
        "SysRead" => Opcode::SysRead,
        "SysWrite" => Opcode::SysWrite,
        "SysClose" => Opcode::SysClose,
        "SysStat" => Opcode::SysStat,
        "SysClockGettime" => Opcode::SysClockGettime,
        "SysExit" => Opcode::SysExit,
        "SysSocket" => Opcode::SysSocket,
        "SysSetsockopt" => Opcode::SysSetsockopt,
        "SysBind" => Opcode::SysBind,
        "SysListen" => Opcode::SysListen,
        "SysAccept" => Opcode::SysAccept,
        "SysConnect" => Opcode::SysConnect,
        "SysGetsockname" => Opcode::SysGetsockname,
        "SysSendTo" => Opcode::SysSendTo,
        "SysRecvFrom" => Opcode::SysRecvFrom,
        "SysEpollCreate" => Opcode::SysEpollCreate,
        "SysEpollCtl" => Opcode::SysEpollCtl,
        "SysEpollWait" => Opcode::SysEpollWait,
        "ChanSend" => Opcode::ChanSend,
        "ChanTrySend" => Opcode::ChanTrySend,
        "ChanRecv" => Opcode::ChanRecv,
        "ChanTryRecv" => Opcode::ChanTryRecv,
        "ChanRecvVal" => Opcode::ChanRecvVal,
        "ChanClose" => Opcode::ChanClose,
        "SysEventfd" => Opcode::SysEventfd,
        "ChanBindEventfd" => Opcode::ChanBindEventfd,
        "TaskSpawn" => Opcode::TaskSpawn,
        "TaskJoin" => Opcode::TaskJoin,
        "TaskSelf" => Opcode::TaskSelf,
        "SysCpuCount" => Opcode::SysCpuCount,
        "FfiBuf" => Opcode::FfiBuf,
        "FfiCall" => Opcode::FfiCall,
        _ => {
            return Err(RlsError::LineParse {
                line: line_no,
                message: format!("unknown opcode '{raw}'"),
            })
        }
    };
    Ok(op)
}

fn format_policy(policy: ExecPolicy) -> &'static str {
    match policy {
        ExecPolicy::AutoL1Tile => "l1",
        ExecPolicy::SimdStream => "simd",
        ExecPolicy::MultiCore => "multicore",
        ExecPolicy::GpuDma => "gpudma",
    }
}

fn parse_policy(line_no: usize, raw: &str) -> Result<ExecPolicy, RlsError> {
    match raw {
        "l1" | "AutoL1Tile" => Ok(ExecPolicy::AutoL1Tile),
        "simd" | "SimdStream" => Ok(ExecPolicy::SimdStream),
        "multicore" | "MultiCore" => Ok(ExecPolicy::MultiCore),
        "gpudma" | "GpuDma" => Ok(ExecPolicy::GpuDma),
        _ => Err(RlsError::LineParse {
            line: line_no,
            message: format!("unknown execution policy '{raw}'"),
        }),
    }
}

fn format_token_op(tok: TokenOp) -> String {
    match tok.mode {
        TokenMode::PureValue => "pure".to_owned(),
        TokenMode::ReadLease => format!("read({},{})", tok.arena_id, tok.version),
        TokenMode::AffineConsume => format!("consume({},{})", tok.arena_id, tok.version),
    }
}

fn parse_token_op(line_no: usize, raw: &str) -> Result<TokenOp, RlsError> {
    if raw == "pure" {
        return Ok(TokenOp::PURE);
    }
    if let Some(inner) = raw.strip_prefix("read(").and_then(|s| s.strip_suffix(')')) {
        let (a_str, v_str) = inner.split_once(',').ok_or_else(|| RlsError::LineParse {
            line: line_no,
            message: format!("invalid read token '{raw}'"),
        })?;
        let arena_id = a_str.parse::<u16>().map_err(|_e| RlsError::LineParse {
            line: line_no,
            message: format!("invalid arena_id in '{raw}'"),
        })?;
        let version = v_str.parse::<u16>().map_err(|_e| RlsError::LineParse {
            line: line_no,
            message: format!("invalid version in '{raw}'"),
        })?;
        return Ok(TokenOp::read_lease(arena_id, version));
    }
    if let Some(inner) = raw
        .strip_prefix("consume(")
        .and_then(|s| s.strip_suffix(')'))
    {
        let (a_str, v_str) = inner.split_once(',').ok_or_else(|| RlsError::LineParse {
            line: line_no,
            message: format!("invalid consume token '{raw}'"),
        })?;
        let arena_id = a_str.parse::<u16>().map_err(|_e| RlsError::LineParse {
            line: line_no,
            message: format!("invalid arena_id in '{raw}'"),
        })?;
        let version = v_str.parse::<u16>().map_err(|_e| RlsError::LineParse {
            line: line_no,
            message: format!("invalid version in '{raw}'"),
        })?;
        return Ok(TokenOp::affine_consume(arena_id, version));
    }
    Err(RlsError::LineParse {
        line: line_no,
        message: format!("unknown token op '{raw}'"),
    })
}

fn format_node_ref(
    current_func_start: Option<u32>,
    total_nodes: usize,
    opcode: Opcode,
    is_a: bool,
    idx: u32,
) -> String {
    if !is_a
        && matches!(
            opcode,
            Opcode::ArenaInput
                | Opcode::ArenaSlice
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
        )
        && idx == 0
    {
        "0".to_owned()
    } else if let Some(fn_start) = current_func_start {
        if idx == 0 {
            "0".to_owned()
        } else if let Some(abs) = fn_start.checked_add(idx) {
            if (abs as usize) < total_nodes {
                format!("$n{abs}")
            } else {
                idx.to_string()
            }
        } else {
            idx.to_string()
        }
    } else if (idx as usize) < total_nodes {
        format!("$n{idx}")
    } else {
        idx.to_string()
    }
}

fn strip_rls_comment(raw_line: &str) -> &str {
    let bytes = raw_line.as_bytes();
    let mut in_quotes = false;
    let mut escaped = false;
    for (i, &b) in bytes.iter().enumerate() {
        if in_quotes {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_quotes = false;
            }
        } else if b == b'"' {
            in_quotes = true;
        } else if b == b'#' {
            return raw_line.get(..i).unwrap_or(raw_line);
        }
    }
    raw_line
}

fn const_data_is_contiguous_partition(program: &RulProgram) -> bool {
    let mut cursor: usize = 0;
    for proof in &program.proofs {
        match proof.rule_kind {
            ProofRuleKind::ConstDataSeg => {
                if proof.witness_node != 0 {
                    return false;
                }
                let lo = proof.bound_lo as usize;
                let len = proof.bound_hi as usize;
                if lo != cursor {
                    return false;
                }
                let Some(next) = cursor.checked_add(len) else {
                    return false;
                };
                if next > program.const_data.len() {
                    return false;
                }
                cursor = next;
            }
            ProofRuleKind::BrTableSpec => {
                let lo = proof.bound_lo as usize;
                let count = proof.bound_hi as usize;
                if count == 0 || lo != cursor {
                    return false;
                }
                let Some(byte_len) = count.checked_mul(4) else {
                    return false;
                };
                let Some(next) = cursor.checked_add(byte_len) else {
                    return false;
                };
                if next > program.const_data.len() {
                    return false;
                }
                cursor = next;
            }
            ProofRuleKind::CallTable => {
                if proof.witness_node != 0 {
                    return false;
                }
                let lo = proof.bound_lo as usize;
                let count = proof.bound_hi as usize;
                if count == 0 || lo != cursor {
                    return false;
                }
                let Some(byte_len) = count.checked_mul(4) else {
                    return false;
                };
                let Some(next) = cursor.checked_add(byte_len) else {
                    return false;
                };
                if next > program.const_data.len() {
                    return false;
                }
                cursor = next;
            }
            _ => {}
        }
    }
    cursor == program.const_data.len()
}

fn is_printable_rls_string(bytes: &[u8]) -> bool {
    let Ok(text) = std::str::from_utf8(bytes) else {
        return false;
    };
    text.chars()
        .all(|c| matches!(c, '\n' | '\r' | '\t' | '\0') || !c.is_control())
}

fn escape_rls_string(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len());
    if let Ok(text) = std::str::from_utf8(bytes) {
        for c in text.chars() {
            match c {
                '\\' => out.push_str("\\\\"),
                '"' => out.push_str("\\\""),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                '\0' => out.push_str("\\0"),
                c if c.is_control() => {
                    let mut utf8_buf = [0u8; 4];
                    for &b in c.encode_utf8(&mut utf8_buf).as_bytes() {
                        let _ = write!(out, "\\x{b:02x}");
                    }
                }
                c => out.push(c),
            }
        }
        return out;
    }

    for &b in bytes {
        match b {
            b'\\' => out.push_str("\\\\"),
            b'"' => out.push_str("\\\""),
            b'\n' => out.push_str("\\n"),
            b'\r' => out.push_str("\\r"),
            b'\t' => out.push_str("\\t"),
            0x00 => out.push_str("\\0"),
            0x20..=0x7E => out.push(char::from(b)),
            other => {
                let _ = write!(out, "\\x{other:02x}");
            }
        }
    }
    out
}

fn encode_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len().saturating_mul(2));
    for &b in bytes {
        let _ = write!(out, "{b:02x}");
    }
    out
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn decode_hex(line_no: usize, raw: &str) -> Result<Vec<u8>, RlsError> {
    let mut nibbles: Vec<u8> = Vec::with_capacity(raw.len());
    for b in raw.bytes() {
        if b.is_ascii_whitespace() || b == b'_' {
            continue;
        }
        let n = hex_nibble(b).ok_or_else(|| RlsError::LineParse {
            line: line_no,
            message: format!("invalid hex byte in '{raw}'"),
        })?;
        nibbles.push(n);
    }
    if (nibbles.len() & 1) != 0 {
        return Err(RlsError::LineParse {
            line: line_no,
            message: "hex literal must have an even number of hex digits".to_owned(),
        });
    }
    let mut out = Vec::with_capacity(nibbles.len() / 2);
    for &[hi, lo] in nibbles.as_chunks::<2>().0 {
        out.push((hi << 4) | lo);
    }
    Ok(out)
}

fn parse_quoted_rls_string(line_no: usize, raw: &str) -> Result<Vec<u8>, RlsError> {
    let trimmed = raw.trim();
    let Some(inner) = trimmed.strip_prefix('"').and_then(|s| s.strip_suffix('"')) else {
        return Err(RlsError::LineParse {
            line: line_no,
            message: format!("expected double-quoted string literal, got '{trimmed}'"),
        });
    };
    let bytes = inner.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        let Some(&b) = bytes.get(i) else {
            break;
        };
        if b == b'"' {
            return Err(RlsError::LineParse {
                line: line_no,
                message: "unescaped '\"' inside string literal".to_owned(),
            });
        }
        if b == b'\\' {
            let Some(&esc) = bytes.get(i + 1) else {
                return Err(RlsError::LineParse {
                    line: line_no,
                    message: "unterminated escape sequence in string literal".to_owned(),
                });
            };
            match esc {
                b'\\' => {
                    out.push(b'\\');
                    i += 2;
                }
                b'"' => {
                    out.push(b'"');
                    i += 2;
                }
                b'n' => {
                    out.push(b'\n');
                    i += 2;
                }
                b'r' => {
                    out.push(b'\r');
                    i += 2;
                }
                b't' => {
                    out.push(b'\t');
                    i += 2;
                }
                b'0' => {
                    out.push(0);
                    i += 2;
                }
                b'x' => {
                    let (Some(&h1), Some(&h2)) = (bytes.get(i + 2), bytes.get(i + 3)) else {
                        return Err(RlsError::LineParse {
                            line: line_no,
                            message: "truncated \\xHH escape in string literal".to_owned(),
                        });
                    };
                    let (Some(n1), Some(n2)) = (hex_nibble(h1), hex_nibble(h2)) else {
                        return Err(RlsError::LineParse {
                            line: line_no,
                            message: "invalid hex digit in \\xHH escape".to_owned(),
                        });
                    };
                    out.push((n1 << 4) | n2);
                    i += 4;
                }
                other => {
                    return Err(RlsError::LineParse {
                        line: line_no,
                        message: format!("unknown string escape '\\{}'", char::from(other)),
                    });
                }
            }
        } else {
            out.push(b);
            i += 1;
        }
    }
    Ok(out)
}

fn split_first_token(s: &str) -> Option<(&str, &str)> {
    let trimmed = s.trim_start();
    if trimmed.is_empty() {
        return None;
    }
    if let Some(pos) = trimmed.find(char::is_whitespace) {
        Some((
            trimmed.get(..pos).unwrap_or(""),
            trimmed.get(pos..).unwrap_or("").trim_start(),
        ))
    } else {
        Some((trimmed, ""))
    }
}

fn parse_data_seg_line(
    line_no: usize,
    line: &str,
    const_data: &mut Vec<u8>,
    seg_symbols: &mut HashMap<String, u16>,
    next_seg_id: &mut u16,
) -> Result<ProofEntry, RlsError> {
    let (_, rest) = split_first_token(line).ok_or_else(|| RlsError::LineParse {
        line: line_no,
        message: "malformed data directive".to_owned(),
    })?;
    let (kw, rest) = split_first_token(rest).ok_or_else(|| RlsError::LineParse {
        line: line_no,
        message: "expected 'seg' after 'data'".to_owned(),
    })?;
    if kw != "seg" {
        return Err(RlsError::LineParse {
            line: line_no,
            message: format!("expected 'data seg <id> ...', got 'data {kw}'"),
        });
    }
    let (id_tok, rest) = split_first_token(rest).ok_or_else(|| RlsError::LineParse {
        line: line_no,
        message: "missing segment id after 'data seg'".to_owned(),
    })?;
    let seg_id = if let Ok(num) = id_tok.parse::<u16>() {
        *next_seg_id = (*next_seg_id).max(num.saturating_add(1));
        num
    } else {
        if seg_symbols.contains_key(id_tok) {
            return Err(RlsError::Symbol(TranspileError::DuplicateSymbol(
                id_tok.to_owned(),
            )));
        }
        let assigned = *next_seg_id;
        *next_seg_id = assigned.saturating_add(1);
        seg_symbols.insert(id_tok.to_owned(), assigned);
        assigned
    };

    let bytes = if let Some(after_hex) = rest.strip_prefix("hex") {
        if after_hex.is_empty()
            || !after_hex
                .bytes()
                .next()
                .is_some_and(|b| b.is_ascii_whitespace())
        {
            return Err(RlsError::LineParse {
                line: line_no,
                message: "expected whitespace and quoted hex string after 'hex'".to_owned(),
            });
        }
        let trimmed = after_hex.trim();
        let Some(inner) = trimmed.strip_prefix('"').and_then(|s| s.strip_suffix('"')) else {
            return Err(RlsError::LineParse {
                line: line_no,
                message: format!("expected quoted hex string, got '{trimmed}'"),
            });
        };
        decode_hex(line_no, inner)?
    } else {
        parse_quoted_rls_string(line_no, rest)?
    };

    let offset = u32::try_from(const_data.len()).map_err(|_e| RlsError::LineParse {
        line: line_no,
        message: "const_data section offset exceeds u32::MAX".to_owned(),
    })?;
    let len = u32::try_from(bytes.len()).map_err(|_e| RlsError::LineParse {
        line: line_no,
        message: "const_data segment length exceeds u32::MAX".to_owned(),
    })?;
    const_data.extend_from_slice(&bytes);
    Ok(ProofEntry::const_data_seg(seg_id, offset, len))
}

fn parse_hex_section_line(
    line_no: usize,
    line: &str,
    directive: &str,
) -> Result<Vec<u8>, RlsError> {
    let (_, rest) = split_first_token(line).ok_or_else(|| RlsError::LineParse {
        line: line_no,
        message: format!("malformed {directive} directive"),
    })?;
    let (kw, rest) = split_first_token(rest).ok_or_else(|| RlsError::LineParse {
        line: line_no,
        message: format!("expected 'hex' after '{directive}'"),
    })?;
    if kw != "hex" {
        return Err(RlsError::LineParse {
            line: line_no,
            message: format!("expected '{directive} hex \"...\"', got '{kw}'"),
        });
    }
    let trimmed = rest.trim();
    let Some(inner) = trimmed.strip_prefix('"').and_then(|s| s.strip_suffix('"')) else {
        return Err(RlsError::LineParse {
            line: line_no,
            message: format!("expected quoted hex string in {directive}"),
        });
    };
    decode_hex(line_no, inner)
}

fn parse_br_table_line<'a>(
    line_no: usize,
    mut parts: impl Iterator<Item = &'a str>,
    const_data: &mut Vec<u8>,
) -> Result<ProofEntry, RlsError> {
    let id_tok = parts.next().ok_or_else(|| RlsError::LineParse {
        line: line_no,
        message: "missing br_table id".to_owned(),
    })?;
    let br_table_id = id_tok.parse::<u32>().map_err(|_e| RlsError::LineParse {
        line: line_no,
        message: format!("invalid br_table id '{id_tok}'"),
    })?;
    let mut default_depth: Option<u16> = None;
    let mut targets_raw: Option<&str> = None;
    for kv in parts {
        let Some((k, v)) = kv.split_once('=') else {
            return Err(RlsError::LineParse {
                line: line_no,
                message: format!("expected key=value in br_table directive, got '{kv}'"),
            });
        };
        match k {
            "default" => {
                default_depth = Some(v.parse::<u16>().map_err(|_e| RlsError::LineParse {
                    line: line_no,
                    message: format!("invalid br_table default depth '{v}'"),
                })?);
            }
            "targets" => {
                targets_raw = Some(v);
            }
            _ => {
                return Err(RlsError::LineParse {
                    line: line_no,
                    message: format!("unknown br_table attribute '{k}'"),
                });
            }
        }
    }
    let def = default_depth.ok_or_else(|| RlsError::LineParse {
        line: line_no,
        message: "br_table requires default=<u16>".to_owned(),
    })?;
    let targets_str = targets_raw.ok_or_else(|| RlsError::LineParse {
        line: line_no,
        message: "br_table requires targets=<d0,d1,...>".to_owned(),
    })?;
    let offset = u32::try_from(const_data.len()).map_err(|_e| RlsError::LineParse {
        line: line_no,
        message: "const_data section offset exceeds u32::MAX".to_owned(),
    })?;
    let mut count: u32 = 0;
    for tok in targets_str.split(',') {
        let d = tok
            .trim()
            .parse::<u32>()
            .map_err(|_e| RlsError::LineParse {
                line: line_no,
                message: format!("invalid br_table target depth '{tok}'"),
            })?;
        const_data.extend_from_slice(&d.to_le_bytes());
        count = count.saturating_add(1);
    }
    Ok(ProofEntry::br_table_spec(br_table_id, def, offset, count))
}

fn parse_call_table_line<'a>(
    line_no: usize,
    mut parts: impl Iterator<Item = &'a str>,
    const_data: &mut Vec<u8>,
) -> Result<ProofEntry, RlsError> {
    let id_tok = parts.next().ok_or_else(|| RlsError::LineParse {
        line: line_no,
        message: "missing call_table id".to_owned(),
    })?;
    let table_id = id_tok.parse::<u16>().map_err(|_e| RlsError::LineParse {
        line: line_no,
        message: format!("invalid call_table id '{id_tok}'"),
    })?;
    let mut funcs_raw: Option<&str> = None;
    for kv in parts {
        let Some((k, v)) = kv.split_once('=') else {
            return Err(RlsError::LineParse {
                line: line_no,
                message: format!("expected key=value in call_table directive, got '{kv}'"),
            });
        };
        if k == "funcs" {
            funcs_raw = Some(v);
        } else {
            return Err(RlsError::LineParse {
                line: line_no,
                message: format!("unknown call_table attribute '{k}'"),
            });
        }
    }
    let funcs_str = funcs_raw.ok_or_else(|| RlsError::LineParse {
        line: line_no,
        message: "call_table requires funcs=<f0,f1,...>".to_owned(),
    })?;
    let offset = u32::try_from(const_data.len()).map_err(|_e| RlsError::LineParse {
        line: line_no,
        message: "const_data section offset exceeds u32::MAX".to_owned(),
    })?;
    let mut count: u32 = 0;
    for tok in funcs_str.split(',') {
        let fid = tok
            .trim()
            .parse::<u32>()
            .map_err(|_e| RlsError::LineParse {
                line: line_no,
                message: format!("invalid call_table func_id '{tok}'"),
            })?;
        const_data.extend_from_slice(&fid.to_le_bytes());
        count = count.saturating_add(1);
    }
    Ok(ProofEntry::call_table(table_id, offset, count))
}

fn parse_link_symbol_line<'a>(
    line_no: usize,
    direction: LinkDirection,
    mut parts: impl Iterator<Item = &'a str>,
) -> Result<LinkSymbol, RlsError> {
    let dir_label = match direction {
        LinkDirection::Export => "export",
        LinkDirection::Import => "import",
    };
    let kind_tok = parts.next().ok_or_else(|| RlsError::LineParse {
        line: line_no,
        message: format!("{dir_label} requires kind ('func', 'region', or 'chan')"),
    })?;
    let kind = match kind_tok {
        "func" => LinkSymbolKind::Func,
        "region" => LinkSymbolKind::Region,
        "chan" => LinkSymbolKind::Chan,
        other => {
            return Err(RlsError::LineParse {
                line: line_no,
                message: format!(
                    "invalid {dir_label} kind '{other}' (expected 'func', 'region', or 'chan')"
                ),
            });
        }
    };
    let name = parts.next().ok_or_else(|| RlsError::LineParse {
        line: line_no,
        message: format!("{dir_label} {kind_tok} requires symbol name"),
    })?;
    if !is_valid_link_symbol_name(name) {
        return Err(RlsError::LineParse {
            line: line_no,
            message: format!(
                "invalid {dir_label} symbol name '{name}' (expected 1..=128 ASCII chars in [A-Za-z0-9_.:/-])"
            ),
        });
    }
    let id_tok = parts.next().ok_or_else(|| RlsError::LineParse {
        line: line_no,
        message: format!("{dir_label} {kind_tok} '{name}' requires local id"),
    })?;
    let local_id = id_tok.parse::<u16>().map_err(|_e| RlsError::LineParse {
        line: line_no,
        message: format!("invalid {dir_label} local id '{id_tok}'"),
    })?;
    if let Some(extra) = parts.next() {
        return Err(RlsError::LineParse {
            line: line_no,
            message: format!("unexpected trailing token '{extra}' in {dir_label} directive"),
        });
    }
    Ok(LinkSymbol {
        direction,
        kind,
        local_id,
        name: name.to_owned(),
    })
}

fn parse_chan_line<'a>(
    line_no: usize,
    mut parts: impl Iterator<Item = &'a str>,
    const_symbols: &HashMap<String, i64>,
) -> Result<ProofEntry, RlsError> {
    let slot_tok = parts.next().ok_or_else(|| RlsError::LineParse {
        line: line_no,
        message: "chan directive requires <slot>".to_owned(),
    })?;
    let slot = slot_tok.parse::<u16>().map_err(|_e| RlsError::LineParse {
        line: line_no,
        message: format!("invalid chan slot '{slot_tok}'"),
    })?;

    let mut capacity: Option<u32> = None;
    let mut kind_elem: Option<(ChanKind, ElemType)> = None;
    let mut max_len: Option<u32> = None;

    for kv in parts {
        let Some((k, v)) = kv.split_once('=') else {
            return Err(RlsError::LineParse {
                line: line_no,
                message: format!("expected key=value in chan directive, got '{kv}'"),
            });
        };
        match k {
            "cap" => {
                let parsed = if let Some(n) = parse_u64_auto(v) {
                    u32::try_from(n).map_err(|_e| RlsError::LineParse {
                        line: line_no,
                        message: format!("invalid chan capacity '{v}'"),
                    })?
                } else {
                    eval_const_expr_u32(line_no, v, const_symbols, "chan capacity")?
                };
                capacity = Some(parsed);
            }
            "kind" => {
                if matches!(v, "i64" | "I64" | "scalar" | "scalar:i64") {
                    kind_elem = Some((ChanKind::Scalar, ElemType::I64));
                } else if let Some(elem_raw) = v
                    .strip_prefix("region:")
                    .or_else(|| v.strip_prefix("Region:"))
                {
                    let elem = parse_elem_short(line_no, elem_raw)?;
                    kind_elem = Some((ChanKind::Region, elem));
                } else {
                    return Err(RlsError::LineParse {
                        line: line_no,
                        message: format!(
                            "invalid chan kind '{v}' (expected 'i64' or 'region:<f64|i64|mask|u8>')"
                        ),
                    });
                }
            }
            "max" => {
                let parsed = if let Some(n) = parse_u64_auto(v) {
                    u32::try_from(n).map_err(|_e| RlsError::LineParse {
                        line: line_no,
                        message: format!("invalid chan max_len '{v}'"),
                    })?
                } else {
                    eval_const_expr_u32(line_no, v, const_symbols, "chan max_len")?
                };
                max_len = Some(parsed);
            }
            _ => {
                return Err(RlsError::LineParse {
                    line: line_no,
                    message: format!("unknown chan attribute '{k}'"),
                });
            }
        }
    }

    let cap = capacity.ok_or_else(|| RlsError::LineParse {
        line: line_no,
        message: "chan directive requires cap=<1..65536>".to_owned(),
    })?;
    let (kind, elem) = kind_elem.ok_or_else(|| RlsError::LineParse {
        line: line_no,
        message: "chan directive requires kind=<i64|region:<f64|i64|mask|u8>>".to_owned(),
    })?;
    let region_max_len = match kind {
        ChanKind::Scalar => max_len.unwrap_or(0),
        ChanKind::Region => max_len.ok_or_else(|| RlsError::LineParse {
            line: line_no,
            message: "region chan directive requires max=<bound_hi>".to_owned(),
        })?,
    };
    Ok(ProofEntry::chan_decl(slot, cap, kind, elem, region_max_len))
}

fn format_ffi_buf_mode(mode: FfiBufMode) -> &'static str {
    match mode {
        FfiBufMode::PtrRo => "ptr_ro",
        FfiBufMode::PtrNul => "ptr_nul",
        FfiBufMode::PtrMut => "ptr_mut",
    }
}

fn parse_ffi_buf_mode(line_no: usize, raw: &str) -> Result<u16, RlsError> {
    match raw {
        "ptr_ro" | "PtrRo" | "ptrro" => Ok(FfiBufMode::PtrRo as u16),
        "ptr_nul" | "PtrNul" | "ptrnul" => Ok(FfiBufMode::PtrNul as u16),
        "ptr_mut" | "PtrMut" | "ptrmut" => Ok(FfiBufMode::PtrMut as u16),
        other => other.parse::<u16>().map_err(|_e| RlsError::LineParse {
            line: line_no,
            message: format!(
                "invalid FfiBuf mode '{other}' (expected ptr_ro, ptr_nul, ptr_mut, or u16)"
            ),
        }),
    }
}

fn format_ffi_param(kind: FfiParamKind) -> &'static str {
    match kind {
        FfiParamKind::I64 => "i64",
        FfiParamKind::F64 => "f64",
        FfiParamKind::PtrRo => "ptr_ro",
        FfiParamKind::PtrNul => "ptr_nul",
        FfiParamKind::PtrMut => "ptr_mut",
    }
}

fn parse_ffi_param(line_no: usize, raw: &str) -> Result<FfiParamKind, RlsError> {
    match raw.trim() {
        "i64" | "I64" => Ok(FfiParamKind::I64),
        "f64" | "F64" => Ok(FfiParamKind::F64),
        "ptr_ro" | "PtrRo" | "ptrro" => Ok(FfiParamKind::PtrRo),
        "ptr_nul" | "PtrNul" | "ptrnul" => Ok(FfiParamKind::PtrNul),
        "ptr_mut" | "PtrMut" | "ptrmut" => Ok(FfiParamKind::PtrMut),
        other => Err(RlsError::LineParse {
            line: line_no,
            message: format!(
                "invalid ffi parameter kind '{other}' (expected i64, f64, ptr_ro, ptr_nul, or ptr_mut)"
            ),
        }),
    }
}

fn format_ffi_params(arity: u8, params: &[FfiParamKind; MAX_FFI_ARITY]) -> String {
    if arity == 0 {
        return "none".to_owned();
    }
    let mut s = String::new();
    for i in 0..usize::from(arity) {
        if i > 0 {
            s.push(',');
        }
        if let Some(&p) = params.get(i) {
            s.push_str(format_ffi_param(p));
        }
    }
    s
}

fn format_ffi_ret(kind: FfiRetKind) -> &'static str {
    match kind {
        FfiRetKind::Void => "void",
        FfiRetKind::I64 => "i64",
        FfiRetKind::F64 => "f64",
    }
}

fn parse_ffi_ret(line_no: usize, raw: &str) -> Result<FfiRetKind, RlsError> {
    match raw.trim() {
        "void" | "Void" => Ok(FfiRetKind::Void),
        "i64" | "I64" => Ok(FfiRetKind::I64),
        "f64" | "F64" => Ok(FfiRetKind::F64),
        other => Err(RlsError::LineParse {
            line: line_no,
            message: format!("invalid ffi return kind '{other}' (expected void, i64, or f64)"),
        }),
    }
}

fn ffi_libs_in_first_seen_order(meta: &FfiMetadata) -> bool {
    let mut expected_next: usize = 0;
    let mut seen = vec![false; meta.libs.len()];
    for imp in &meta.imports {
        let idx = usize::from(imp.lib_idx);
        let Some(flag) = seen.get_mut(idx) else {
            return false;
        };
        if !*flag {
            if idx != expected_next {
                return false;
            }
            *flag = true;
            expected_next = expected_next.saturating_add(1);
        }
    }
    expected_next == meta.libs.len()
}

fn split_quote_aware_tokens(line_no: usize, s: &str) -> Result<Vec<&str>, RlsError> {
    let bytes = s.as_bytes();
    let mut tokens = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        while i < bytes.len() && bytes.get(i).is_some_and(u8::is_ascii_whitespace) {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let start = i;
        let mut in_quotes = false;
        while i < bytes.len() {
            let Some(&b) = bytes.get(i) else {
                break;
            };
            if b == b'"' {
                in_quotes = !in_quotes;
                i += 1;
            } else if !in_quotes && b.is_ascii_whitespace() {
                break;
            } else {
                i += 1;
            }
        }
        if in_quotes {
            return Err(RlsError::LineParse {
                line: line_no,
                message: "unterminated double-quoted string in ffi directive".to_owned(),
            });
        }
        if let Some(tok) = s.get(start..i) {
            tokens.push(tok);
        }
    }
    Ok(tokens)
}

fn parse_ffi_line(
    line_no: usize,
    line: &str,
    ffi_libs: &mut Vec<String>,
    ffi_lib_indices: &mut HashMap<String, u16>,
    ffi_imports: &mut Vec<FfiImport>,
) -> Result<(), RlsError> {
    let tokens = split_quote_aware_tokens(line_no, line)?;
    let mut iter = tokens.into_iter();
    let _directive = iter.next();
    let id_tok = iter.next().ok_or_else(|| RlsError::LineParse {
        line: line_no,
        message: "ffi directive requires dense <id>".to_owned(),
    })?;
    let id = id_tok.parse::<u16>().map_err(|_e| RlsError::LineParse {
        line: line_no,
        message: format!("invalid ffi import id '{id_tok}'"),
    })?;
    if usize::from(id) != ffi_imports.len() {
        return Err(RlsError::LineParse {
            line: line_no,
            message: format!(
                "ffi import id {id} must be dense and sequential (expected {})",
                ffi_imports.len()
            ),
        });
    }

    let mut lib_val: Option<String> = None;
    let mut sym_val: Option<String> = None;
    let mut params_val: Option<(u8, [FfiParamKind; MAX_FFI_ARITY])> = None;
    let mut ret_val: Option<FfiRetKind> = None;
    let mut worker_safe_val: Option<bool> = None;

    for kv in iter {
        let Some((k, v)) = kv.split_once('=') else {
            return Err(RlsError::LineParse {
                line: line_no,
                message: format!("expected key=value in ffi directive, got '{kv}'"),
            });
        };
        match k {
            "lib" => {
                let raw_bytes = parse_quoted_rls_string(line_no, v)?;
                let lib_str = String::from_utf8(raw_bytes).map_err(|_e| RlsError::LineParse {
                    line: line_no,
                    message: "ffi lib SONAME must be valid ASCII/UTF-8".to_owned(),
                })?;
                if !is_valid_ffi_lib_name(&lib_str) {
                    return Err(RlsError::LineParse {
                        line: line_no,
                        message: format!("invalid ffi library SONAME '{lib_str}'"),
                    });
                }
                lib_val = Some(lib_str);
            }
            "sym" => {
                let raw_bytes = parse_quoted_rls_string(line_no, v)?;
                let sym_str = String::from_utf8(raw_bytes).map_err(|_e| RlsError::LineParse {
                    line: line_no,
                    message: "ffi C symbol name must be valid ASCII/UTF-8".to_owned(),
                })?;
                if !is_valid_ffi_sym_name(&sym_str) {
                    return Err(RlsError::LineParse {
                        line: line_no,
                        message: format!("invalid ffi C symbol identifier '{sym_str}'"),
                    });
                }
                sym_val = Some(sym_str);
            }
            "params" => {
                let mut arr = [FfiParamKind::I64; MAX_FFI_ARITY];
                if matches!(v, "none" | "void" | "0" | "") {
                    params_val = Some((0, arr));
                } else {
                    let mut count = 0usize;
                    for tok in v.split(',') {
                        if count >= MAX_FFI_ARITY {
                            return Err(RlsError::LineParse {
                                line: line_no,
                                message: "ffi directive supports at most 6 parameters".to_owned(),
                            });
                        }
                        if let Some(dst) = arr.get_mut(count) {
                            *dst = parse_ffi_param(line_no, tok)?;
                        }
                        count += 1;
                    }
                    let arity = u8::try_from(count).unwrap_or(0);
                    params_val = Some((arity, arr));
                }
            }
            "ret" => {
                ret_val = Some(parse_ffi_ret(line_no, v)?);
            }
            "worker_safe" => {
                if worker_safe_val.is_some() {
                    return Err(RlsError::LineParse {
                        line: line_no,
                        message: "duplicate worker_safe attribute in ffi directive".to_owned(),
                    });
                }
                let parsed_bool = match v {
                    "true" => true,
                    "false" => false,
                    _ => {
                        return Err(RlsError::LineParse {
                            line: line_no,
                            message: format!(
                                "invalid ffi worker_safe value '{v}' (expected true or false)"
                            ),
                        });
                    }
                };
                worker_safe_val = Some(parsed_bool);
            }
            _ => {
                return Err(RlsError::LineParse {
                    line: line_no,
                    message: format!("unknown ffi attribute '{k}'"),
                });
            }
        }
    }

    let lib = lib_val.ok_or_else(|| RlsError::LineParse {
        line: line_no,
        message: "ffi directive requires lib=\"<soname>\"".to_owned(),
    })?;
    let sym = sym_val.ok_or_else(|| RlsError::LineParse {
        line: line_no,
        message: "ffi directive requires sym=\"<c_symbol>\"".to_owned(),
    })?;
    let (arity, params) = params_val.ok_or_else(|| RlsError::LineParse {
        line: line_no,
        message: "ffi directive requires params=<none|p0,p1,...>".to_owned(),
    })?;
    let ret = ret_val.ok_or_else(|| RlsError::LineParse {
        line: line_no,
        message: "ffi directive requires ret=<void|i64|f64>".to_owned(),
    })?;

    let lib_idx = if let Some(&existing) = ffi_lib_indices.get(&lib) {
        existing
    } else {
        let next_idx = u16::try_from(ffi_libs.len()).map_err(|_e| RlsError::LineParse {
            line: line_no,
            message: "ffi library table exceeds u16::MAX".to_owned(),
        })?;
        ffi_libs.push(lib.clone());
        ffi_lib_indices.insert(lib, next_idx);
        next_idx
    };

    if ffi_imports
        .iter()
        .any(|existing| existing.lib_idx == lib_idx && existing.sym == sym)
    {
        return Err(RlsError::LineParse {
            line: line_no,
            message: format!(
                "duplicate ffi import ({}, {sym})",
                ffi_libs
                    .get(usize::from(lib_idx))
                    .map_or("", String::as_str)
            ),
        });
    }

    ffi_imports.push(FfiImport {
        lib_idx,
        sym,
        arity,
        params,
        ret,
        import_flags: if worker_safe_val.unwrap_or(false) {
            FFI_IMPORT_WORKER_SAFE
        } else {
            0
        },
    });
    Ok(())
}

fn format_c_export_ret(ret: ExportRetKind) -> &'static str {
    match ret {
        ExportRetKind::Void => "void",
        ExportRetKind::I64 => "i64",
        ExportRetKind::F64 => "f64",
    }
}

fn format_c_export_params(
    c_arity: u8,
    params: &[ExportParamKind; MAX_C_EXPORT_ARITY],
    bound_slots: &[u8; MAX_C_EXPORT_ARITY],
) -> String {
    let n = usize::from(c_arity);
    if n == 0 {
        return "void".to_owned();
    }
    let mut out = String::new();
    for (idx, (&p, &slot)) in params.iter().zip(bound_slots.iter()).take(n).enumerate() {
        if idx > 0 {
            out.push(',');
        }
        match p {
            ExportParamKind::I64 => out.push_str("i64"),
            ExportParamKind::F64 => out.push_str("f64"),
            ExportParamKind::CallerBufRo => {
                let _ = write!(out, "buf_ro({slot})");
            }
            ExportParamKind::CallerBufMut => {
                let _ = write!(out, "buf_mut({slot})");
            }
        }
    }
    out
}

fn parse_c_export_param(line_no: usize, tok: &str) -> Result<(ExportParamKind, u8), RlsError> {
    if tok == "i64" {
        return Ok((ExportParamKind::I64, 0));
    }
    if tok == "f64" {
        return Ok((ExportParamKind::F64, 0));
    }
    if let Some(inner) = tok
        .strip_prefix("buf_ro(")
        .and_then(|s| s.strip_suffix(')'))
    {
        let slot = inner.parse::<u8>().map_err(|_e| RlsError::LineParse {
            line: line_no,
            message: format!("invalid buf_ro slot '{inner}' in c_export params"),
        })?;
        if usize::from(slot) >= MAX_REGION_SLOTS {
            return Err(RlsError::LineParse {
                line: line_no,
                message: format!("c_export buf_ro slot {slot} out of bounds (must be 0..64)"),
            });
        }
        return Ok((ExportParamKind::CallerBufRo, slot));
    }
    if let Some(inner) = tok
        .strip_prefix("buf_mut(")
        .and_then(|s| s.strip_suffix(')'))
    {
        let slot = inner.parse::<u8>().map_err(|_e| RlsError::LineParse {
            line: line_no,
            message: format!("invalid buf_mut slot '{inner}' in c_export params"),
        })?;
        if usize::from(slot) >= MAX_REGION_SLOTS {
            return Err(RlsError::LineParse {
                line: line_no,
                message: format!("c_export buf_mut slot {slot} out of bounds (must be 0..64)"),
            });
        }
        return Ok((ExportParamKind::CallerBufMut, slot));
    }
    Err(RlsError::LineParse {
        line: line_no,
        message: format!(
            "invalid c_export param '{tok}' (expected i64, f64, buf_ro(<slot>), or buf_mut(<slot>))"
        ),
    })
}

fn parse_c_export_ret(line_no: usize, tok: &str) -> Result<ExportRetKind, RlsError> {
    match tok {
        "void" => Ok(ExportRetKind::Void),
        "i64" => Ok(ExportRetKind::I64),
        "f64" => Ok(ExportRetKind::F64),
        _ => Err(RlsError::LineParse {
            line: line_no,
            message: format!("invalid c_export ret '{tok}' (expected void, i64, or f64)"),
        }),
    }
}

fn parse_c_export_line(
    line_no: usize,
    line: &str,
    c_exports: &mut Vec<ExportSymbol>,
) -> Result<(), RlsError> {
    let tokens = split_quote_aware_tokens(line_no, line)?;
    let mut iter = tokens.into_iter();
    let _directive = iter.next();
    let id_tok = iter.next().ok_or_else(|| RlsError::LineParse {
        line: line_no,
        message: "c_export directive requires dense <id>".to_owned(),
    })?;
    let id = id_tok.parse::<u16>().map_err(|_e| RlsError::LineParse {
        line: line_no,
        message: format!("invalid c_export id '{id_tok}'"),
    })?;
    if usize::from(id) != c_exports.len() {
        return Err(RlsError::LineParse {
            line: line_no,
            message: format!(
                "c_export id {id} must be dense and sequential (expected {})",
                c_exports.len()
            ),
        });
    }

    let mut func_val: Option<u16> = None;
    let mut sym_val: Option<String> = None;
    let mut params_val: Option<(
        u8,
        [ExportParamKind; MAX_C_EXPORT_ARITY],
        [u8; MAX_C_EXPORT_ARITY],
    )> = None;
    let mut ret_val: Option<ExportRetKind> = None;

    for kv in iter {
        let Some((k, v)) = kv.split_once('=') else {
            return Err(RlsError::LineParse {
                line: line_no,
                message: format!("expected key=value in c_export directive, got '{kv}'"),
            });
        };
        match k {
            "func" => {
                let fid = v.parse::<u16>().map_err(|_e| RlsError::LineParse {
                    line: line_no,
                    message: format!("invalid c_export func id '{v}'"),
                })?;
                func_val = Some(fid);
            }
            "sym" => {
                let raw_bytes = parse_quoted_rls_string(line_no, v)?;
                let sym_str = String::from_utf8(raw_bytes).map_err(|_e| RlsError::LineParse {
                    line: line_no,
                    message: "c_export C symbol name must be valid ASCII/UTF-8".to_owned(),
                })?;
                if !is_valid_c_export_sym_name(&sym_str) {
                    return Err(RlsError::LineParse {
                        line: line_no,
                        message: format!("invalid c_export C symbol identifier '{sym_str}'"),
                    });
                }
                sym_val = Some(sym_str);
            }
            "params" => {
                let mut p_arr = [ExportParamKind::I64; MAX_C_EXPORT_ARITY];
                let mut s_arr = [0u8; MAX_C_EXPORT_ARITY];
                if matches!(v, "void" | "none" | "0" | "") {
                    params_val = Some((0, p_arr, s_arr));
                } else {
                    let mut count = 0usize;
                    let mut used_slots: u64 = 0;
                    for tok in v.split(',') {
                        if count >= MAX_C_EXPORT_ARITY {
                            return Err(RlsError::LineParse {
                                line: line_no,
                                message: "c_export directive supports at most 6 parameters"
                                    .to_owned(),
                            });
                        }
                        let (kind, slot) = parse_c_export_param(line_no, tok)?;
                        if kind.is_buffer() {
                            let bit = 1u64 << slot;
                            if (used_slots & bit) != 0 {
                                return Err(RlsError::LineParse {
                                    line: line_no,
                                    message: format!(
                                        "duplicate buffer slot {slot} in c_export params"
                                    ),
                                });
                            }
                            used_slots |= bit;
                        }
                        if let Some(dst_p) = p_arr.get_mut(count) {
                            *dst_p = kind;
                        }
                        if let Some(dst_s) = s_arr.get_mut(count) {
                            *dst_s = slot;
                        }
                        count += 1;
                    }
                    let c_arity = u8::try_from(count).unwrap_or(0);
                    params_val = Some((c_arity, p_arr, s_arr));
                }
            }
            "ret" => {
                ret_val = Some(parse_c_export_ret(line_no, v)?);
            }
            _ => {
                return Err(RlsError::LineParse {
                    line: line_no,
                    message: format!("unknown c_export attribute '{k}'"),
                });
            }
        }
    }

    let func_id = func_val.ok_or_else(|| RlsError::LineParse {
        line: line_no,
        message: "c_export directive requires func=<func_id>".to_owned(),
    })?;
    let sym = sym_val.ok_or_else(|| RlsError::LineParse {
        line: line_no,
        message: "c_export directive requires sym=\"<c_symbol>\"".to_owned(),
    })?;
    let (c_arity, params, bound_slots) = params_val.ok_or_else(|| RlsError::LineParse {
        line: line_no,
        message: "c_export directive requires params=<void|p0,p1,...>".to_owned(),
    })?;
    let ret = ret_val.ok_or_else(|| RlsError::LineParse {
        line: line_no,
        message: "c_export directive requires ret=<void|i64|f64>".to_owned(),
    })?;

    if c_exports.iter().any(|existing| existing.sym == sym) {
        return Err(RlsError::LineParse {
            line: line_no,
            message: format!("duplicate c_export symbol '{sym}'"),
        });
    }

    c_exports.push(ExportSymbol {
        func_id,
        sym,
        c_arity,
        ret,
        params,
        bound_slots,
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::verifier::verify_program;

    fn build_const_data_program(segments: &[&[u8]]) -> Result<RulProgram, String> {
        let mut const_data = Vec::new();
        let mut proofs = Vec::with_capacity(segments.len());
        for (idx, seg) in segments.iter().enumerate() {
            let seg_id = u16::try_from(idx).map_err(|e| format!("seg id overflow: {e}"))?;
            let offset =
                u32::try_from(const_data.len()).map_err(|e| format!("offset overflow: {e}"))?;
            let len = u32::try_from(seg.len()).map_err(|e| format!("len overflow: {e}"))?;
            const_data.extend_from_slice(seg);
            proofs.push(ProofEntry::const_data_seg(seg_id, offset, len));
        }

        let mut prog = assemble_rls(
            "cap 0x0\nnode $c0 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=0\noutput $c0\n",
        )
        .map_err(|e| format!("assemble base program: {e}"))?;
        prog.proofs = proofs;
        prog.const_data = const_data;
        verify_program(&prog).map_err(|e| format!("verify built program: {e}"))?;
        Ok(prog)
    }

    #[test]
    fn transpiler_utf8_and_nul_cstring_data_seg_roundtrip() -> Result<(), String> {
        let sql_cstring = b"SELECT id, name FROM users WHERE note != \"#raw\\path\";\0";
        let nul_before_digits = b"col\x001\x00123\x00";
        let accented_latin = "caf\u{00e9} na\u{00ef}ve #1 \"\\\"\n\r\t\0";
        let vietnamese = "Xin ch\u{00e0}o Vi\u{1ec7}t Nam #2\0";
        let cjk = "\u{65e5}\u{672c}\u{8a9e}\u{4e2d}\u{6587} #3\0";
        let emoji = "\u{1f680}\u{1f9ea} #4\0";

        let segments: [&[u8]; 8] = [
            b"",
            b"\0",
            sql_cstring,
            nul_before_digits,
            accented_latin.as_bytes(),
            vietnamese.as_bytes(),
            cjk.as_bytes(),
            emoji.as_bytes(),
        ];

        let prog = build_const_data_program(&segments)?;
        let decompiled = program_to_rls(&prog);

        assert!(
            !decompiled.contains(" hex \""),
            "expected all valid UTF-8 and NUL C-string segments to emit quoted literals:\n{decompiled}"
        );
        assert!(decompiled.contains("data seg 0 \"\"\n"));
        assert!(decompiled.contains("data seg 1 \"\\0\"\n"));
        assert!(decompiled.contains(
            "data seg 2 \"SELECT id, name FROM users WHERE note != \\\"#raw\\\\path\\\";\\0\"\n"
        ));
        assert!(decompiled.contains("data seg 3 \"col\\01\\0123\\0\"\n"));
        assert!(decompiled
            .contains("data seg 4 \"caf\u{00e9} na\u{00ef}ve #1 \\\"\\\\\\\"\\n\\r\\t\\0\"\n"));
        assert!(decompiled.contains("data seg 5 \"Xin ch\u{00e0}o Vi\u{1ec7}t Nam #2\\0\"\n"));
        assert!(
            decompiled.contains("data seg 6 \"\u{65e5}\u{672c}\u{8a9e}\u{4e2d}\u{6587} #3\\0\"\n")
        );
        assert!(decompiled.contains("data seg 7 \"\u{1f680}\u{1f9ea} #4\\0\"\n"));

        let reassembled = assemble_rls(&decompiled)
            .map_err(|e| format!("reassemble utf8/nul rls failed: {e}\n{decompiled}"))?;
        verify_program(&reassembled).map_err(|e| format!("verify reassembled: {e}"))?;
        assert_eq!(reassembled, prog);
        assert_eq!(reassembled.to_rl_bytes(), prog.to_rl_bytes());
        assert_eq!(reassembled.compute_graph_hash(), prog.compute_graph_hash());

        // Verify quoted UTF-8 + NUL output achieves >2x character-count reduction vs hex literals.
        let mut quoted_literal_chars: usize = 0;
        let mut hex_literal_chars: usize = 0;
        for seg in segments {
            let quoted_lit = format!("\"{}\"", escape_rls_string(seg));
            let hex_lit = format!("hex \"{}\"", encode_hex(seg));
            quoted_literal_chars = quoted_literal_chars.saturating_add(quoted_lit.chars().count());
            hex_literal_chars = hex_literal_chars.saturating_add(hex_lit.chars().count());
        }
        assert!(
            quoted_literal_chars.saturating_mul(2) < hex_literal_chars,
            "expected >2x character-count reduction (quoted={quoted_literal_chars}, hex={hex_literal_chars})"
        );

        let cjk_quoted_line = format!("data seg 6 \"{}\"", escape_rls_string(cjk.as_bytes()));
        let cjk_hex_line = format!("data seg 6 hex \"{}\"", encode_hex(cjk.as_bytes()));
        assert!(
            cjk_quoted_line.chars().count().saturating_mul(2) < cjk_hex_line.chars().count(),
            "expected >2x full-line character-count reduction for UTF-8 CJK segment (quoted={}, hex={})",
            cjk_quoted_line.chars().count(),
            cjk_hex_line.chars().count()
        );

        Ok(())
    }

    #[test]
    fn transpiler_binary_and_control_bytes_keep_hex_data_seg() -> Result<(), String> {
        let mixed_blob: &[u8] = &[0x01, 0x02, 0xFF, 0x00, 0x10, 0x20, 0x30, 0x40];
        let invalid_ff: &[u8] = &[0xFF];
        let invalid_cont: &[u8] = &[0x80];
        let truncated_utf8: &[u8] = &[0xE2, 0x82];
        let c0_soh: &[u8] = &[b'a', 0x01, b'b'];
        let c0_misc: &[u8] = &[b'a', 0x0B, 0x0C, 0x1F];
        let ascii_del: &[u8] = &[b'a', 0x7F, b'b'];
        let c1_controls: &[u8] = &[0xC2, 0x80, 0xC2, 0x85, 0xC2, 0x9F];

        let segments: [&[u8]; 8] = [
            mixed_blob,
            invalid_ff,
            invalid_cont,
            truncated_utf8,
            c0_soh,
            c0_misc,
            ascii_del,
            c1_controls,
        ];

        let prog = build_const_data_program(&segments)?;
        let decompiled = program_to_rls(&prog);

        for (idx, seg) in segments.iter().enumerate() {
            let expected = format!("data seg {idx} hex \"{}\"\n", encode_hex(seg));
            assert!(
                decompiled.contains(&expected),
                "expected segment {idx} to remain hex:\nexpected: {expected}\nactual:\n{decompiled}"
            );
        }

        let reassembled = assemble_rls(&decompiled)
            .map_err(|e| format!("reassemble binary/control rls failed: {e}\n{decompiled}"))?;
        verify_program(&reassembled).map_err(|e| format!("verify reassembled: {e}"))?;
        assert_eq!(reassembled, prog);
        assert_eq!(reassembled.to_rl_bytes(), prog.to_rl_bytes());
        assert_eq!(reassembled.compute_graph_hash(), prog.compute_graph_hash());

        // Exhaustively check all C0, DEL, and C1 control codepoints against is_printable_rls_string.
        for b in 0u8..=0x1Fu8 {
            let expected = matches!(b, b'\0' | b'\t' | b'\n' | b'\r');
            assert_eq!(is_printable_rls_string(&[b]), expected, "byte 0x{b:02x}");
        }
        assert!(!is_printable_rls_string(&[0x7F]));
        for cp in 0x80u32..=0x9Fu32 {
            let ch = char::from_u32(cp).ok_or_else(|| format!("invalid char U+{cp:04X}"))?;
            let mut buf = [0u8; 4];
            let encoded = ch.encode_utf8(&mut buf);
            assert!(
                !is_printable_rls_string(encoded.as_bytes()),
                "C1 control U+{cp:04X} must not be treated as printable"
            );
        }

        // Verify defensive fallback paths in escape_rls_string still round-trip via parse_quoted_rls_string.
        for raw in [c0_soh, ascii_del, c1_controls, mixed_blob, truncated_utf8] {
            let quoted = format!("\"{}\"", escape_rls_string(raw));
            let parsed = parse_quoted_rls_string(1, &quoted)
                .map_err(|e| format!("parse escaped fallback failed for {raw:?}: {e}"))?;
            assert_eq!(parsed, raw);
        }

        Ok(())
    }
}
