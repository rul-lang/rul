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

/// Error returned when parsing or assembling a flat `.rul` symbolic text program.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RulError {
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

impl fmt::Display for RulError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LineParse { line, message } => {
                write!(f, ".rul parse error at line {line}: {message}")
            }
            Self::Symbol(e) => write!(f, ".rul symbol error: {e}"),
            Self::EmptyProgram => write!(f, ".rul program contains no instruction nodes"),
        }
    }
}

impl std::error::Error for RulError {}

/// Parses `link_meta` bytes into structured entries when the decompiler can print them as
/// `export` / `import` lines and reassemble the exact original bytes.
fn structured_link_meta(link_meta: &[u8]) -> Option<LinkMetadata> {
    LinkMetadata::from_bytes(link_meta).ok().filter(|meta| {
        !meta.entries.is_empty() && meta.to_bytes().ok().as_deref() == Some(link_meta)
    })
}

/// `local_id -> symbolic name` table for function references in decompiled `.rul` text.
///
/// Built once per decompile from structured `link_meta`. Only names that the assembler parses
/// back to the same `func_id` are kept; every other function stays numeric.
struct FuncNames {
    by_id: HashMap<u32, String>,
}

impl FuncNames {
    fn from_program(program: &RulProgram) -> Self {
        let mut by_id: HashMap<u32, String> = HashMap::new();
        let Some(meta) = structured_link_meta(&program.link_meta) else {
            return Self { by_id };
        };
        let funcs: Vec<&LinkSymbol> = meta
            .entries
            .iter()
            .filter(|sym| sym.kind == LinkSymbolKind::Func)
            .collect();
        for sym in &funcs {
            if !is_decompile_safe_func_name(&sym.name) {
                continue;
            }
            // Two ids sharing one name would be rejected by the assembler: keep numbers.
            let ambiguous = funcs
                .iter()
                .any(|other| other.name == sym.name && other.local_id != sym.local_id);
            if ambiguous {
                continue;
            }
            by_id
                .entry(u32::from(sym.local_id))
                .or_insert_with(|| sym.name.clone());
        }
        Self { by_id }
    }

    /// Returns a value that displays as the symbolic name, or the number when none is known.
    fn show(&self, func_id: u32) -> FuncRef<'_> {
        FuncRef {
            name: self.by_id.get(&func_id).map(String::as_str),
            id: func_id,
        }
    }
}

/// Display adapter for [`FuncNames::show`].
struct FuncRef<'a> {
    name: Option<&'a str>,
    id: u32,
}

impl fmt::Display for FuncRef<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.name {
            Some(name) => f.write_str(name),
            None => write!(f, "{}", self.id),
        }
    }
}

/// Renders a proof `target=` value; function-keyed rules print the symbolic name when known.
fn proof_target_text(proof: &ProofEntry, func_names: &FuncNames) -> String {
    match proof.rule_kind {
        ProofRuleKind::FuncSig | ProofRuleKind::FuncRegionEffect | ProofRuleKind::FuncProofBase => {
            func_names.show(u32::from(proof.target_arena)).to_string()
        }
        _ => proof.target_arena.to_string(),
    }
}

/// Whether `name` is guaranteed to parse back as a function reference in every operand position.
fn is_decompile_safe_func_name(name: &str) -> bool {
    let mut chars = name.chars();
    let starts_ok = chars
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic() || c == '_');
    starts_ok
        && is_valid_link_symbol_name(name)
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | ':'))
        && name != "none"
        && try_parse_type_lane(name).is_none()
}

/// Decompiles a binary [`RulProgram`] into the canonical flat `.rul` text representation.
///
/// The emitted `.rul` text is 100% lossless and round-trips through [`assemble_rul`].
#[must_use]
pub fn program_to_rul(program: &RulProgram) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "# Rul Flat Symbolic IR (.rul)");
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
    let func_names = FuncNames::from_program(program);
    if !program.link_meta.is_empty() {
        let emitted_structured = structured_link_meta(&program.link_meta)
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
                        func_names.show(u32::from(exp.func_id)),
                        exp.sym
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
                        if is_printable_rul_string(slice) {
                            let _ = writeln!(
                                out,
                                "data seg {} \"{}\"",
                                proof.target_arena,
                                escape_rul_string(slice)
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
                            let _ = write!(funcs, "{}", func_names.show(fid));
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
                    func_names.show(u32::from(eff.func_id)),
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
        let target_s = proof_target_text(proof, &func_names);
        let _ = writeln!(
            out,
            "proof {} rule={} target={target_s} lo={} hi={hi_str} witness={witness_str}",
            idx + 1,
            rule_str,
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
    let mut output_in_global_symbols = false;

    for (idx, frame) in program.nodes.iter().enumerate() {
        let op_str = format_opcode(frame.opcode);
        let lane_str = format_type_lane(frame.type_lane);
        let pol_str = format_policy(frame.schedule.policy);
        let tok_str = format_token_op(frame.token_op);

        // Mirror `push_node_and_register`: only top-level nodes and top-level `Func`
        // headers (when `current_func_start` is `None` prior to registering the node)
        // are inserted into `global_symbols` and thus resolvable by `output $n<idx>`.
        if u32::try_from(idx).ok() == Some(program.output_node) && current_func_start.is_none() {
            output_in_global_symbols = true;
        }

        if frame.opcode == Opcode::Func && ctrl_depth == 0 {
            current_func_start = Some(u32::try_from(idx).unwrap_or(0));
            ctrl_depth = 1;
        } else if current_func_start.is_some()
            && matches!(
                frame.opcode,
                Opcode::Func | Opcode::Block | Opcode::Loop | Opcode::If
            )
        {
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
                frame.schedule.fusion_group,
                frame.proof_idx,
                func_names.show(frame.in_a)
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
            let a_s = if frame.opcode == Opcode::Func {
                func_names.show(frame.in_a).to_string()
            } else {
                frame.in_a.to_string()
            };
            let _ = writeln!(
                out,
                "node $n{idx} = {op_str} {lane_str} fg={} pol={pol_str} proof={} tok={tok_str} a={a_s} b={}",
                frame.schedule.fusion_group, frame.proof_idx, frame.in_b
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

        if frame.opcode == Opcode::End && current_func_start.is_some() {
            ctrl_depth = ctrl_depth.saturating_sub(1);
            if ctrl_depth == 0 {
                current_func_start = None;
            }
        }
    }

    if output_in_global_symbols {
        let _ = writeln!(out, "output $n{}", program.output_node);
    } else {
        let _ = writeln!(out, "output {}", program.output_node);
    }
    out
}

#[derive(Clone, Copy)]
enum CompactArg {
    Ref(usize),
    Imm(i64),
    Local(u32),
}

enum CompactExprPlan {
    Canonical,
    ConstF64(f64),
    ConstI64(i64),
    NoOperands,
    OneImm(u32),
    TwoImm(u32, u32),
    CallParens {
        func_id: u32,
        args: Vec<CompactArg>,
    },
    Positional {
        prefix_imms: Vec<String>,
        args: Vec<Option<CompactArg>>,
        suffix_imms: Vec<String>,
        // For ops where imm sits between args (e.g. SysRead: a, slot, c, d; SysStat: a, b_slot, c_slot, d)
        interleaved: Option<CompactInterleaved>,
    },
}

enum CompactInterleaved {
    /// `<a> <slot> <c> <d>` (SysArgv, SysRead, SysWrite, SysBind, SysConnect, SysGetsockname, SysSendTo, SysRecvFrom)
    ValSlotValVal(CompactArg, u32, CompactArg, CompactArg),
    /// `<a> <slot> <c>` (SysEpollWait)
    ValSlotVal(CompactArg, u32, CompactArg),
    /// `<fd> <slot|none> <off|none> <flags>` (SysAccept)
    Accept(CompactArg, Option<u32>, Option<CompactArg>, CompactArg),
    /// `<fd> <path_slot|none> <out_slot> <out_off>` (SysStat)
    Stat(CompactArg, Option<u32>, u32, CompactArg),
}

enum CompactStmtPlan {
    Normal(CompactExprPlan),
    LocalSetImm { slot: u32, val: i64 },
    LocalSetLocal { slot: u32, src_slot: u32 },
    LocalSetRef { slot: u32, val_abs: usize },
    LocalSetExpr { slot: u32, expr_idx: usize },
}

fn pick_default_schedule(nodes: &[NodeFrame]) -> ScheduleHint {
    let default_hint = ScheduleHint {
        fusion_group: 1,
        policy: ExecPolicy::SimdStream,
    };
    if nodes.is_empty() {
        return default_hint;
    }
    let mut counts: Vec<(ScheduleHint, usize)> = Vec::new();
    for f in nodes {
        let key = ScheduleHint {
            fusion_group: f.schedule.fusion_group & 0x0F,
            policy: f.schedule.policy,
        };
        if let Some((_, c)) = counts.iter_mut().find(|(k, _)| *k == key) {
            *c += 1;
        } else {
            counts.push((key, 1));
        }
    }
    let mut best = default_hint;
    let mut best_count = 0usize;
    for (hint, count) in counts {
        if count > best_count || (count == best_count && hint == default_hint) {
            best = hint;
            best_count = count;
        }
    }
    best
}

fn format_compact_slot_list(slots: &[u32]) -> String {
    let mut out = String::new();
    let mut i = 0usize;
    while i < slots.len() {
        if !out.is_empty() {
            out.push(',');
        }
        let Some(&start) = slots.get(i) else {
            break;
        };
        let mut end = start;
        let mut j = i + 1;
        while let Some(&next) = slots.get(j) {
            if next == end.saturating_add(1) {
                end = next;
                j += 1;
            } else {
                break;
            }
        }
        let run_len = j - i;
        if run_len >= 3 {
            let _ = write!(out, "{start}..={end}");
            i = j;
        } else {
            let _ = write!(out, "{start}");
            i += 1;
        }
    }
    out
}

fn resolve_abs_node_ref(fn_start: Option<u32>, raw: u32, cur_idx: usize) -> Option<usize> {
    let abs = if let Some(start) = fn_start {
        if raw == 0 {
            return None;
        }
        start.checked_add(raw)? as usize
    } else {
        raw as usize
    };
    if abs < cur_idx {
        Some(abs)
    } else {
        None
    }
}

fn record_ssa_use(
    fn_start: Option<u32>,
    raw: u32,
    cur_idx: usize,
    use_count: &mut [u32],
    pinned: &mut [bool],
) {
    let abs_opt = if let Some(start) = fn_start {
        if raw == 0 {
            None
        } else {
            start.checked_add(raw).map(|v| v as usize)
        }
    } else {
        Some(raw as usize)
    };
    if let Some(abs) = abs_opt {
        if let Some(cnt) = use_count.get_mut(abs) {
            *cnt = cnt.saturating_add(1);
        }
        if abs >= cur_idx {
            if let Some(p) = pinned.get_mut(abs) {
                *p = true;
            }
        }
    }
}

fn count_frame_ssa_uses(
    program: &RulProgram,
    idx: usize,
    fn_start: Option<u32>,
    chan_is_scalar: &[bool; MAX_CHAN_SLOTS],
    use_count: &mut [u32],
    pinned: &mut [bool],
) {
    let Some(frame) = program.nodes.get(idx) else {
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
            record_ssa_use(fn_start, frame.in_a, idx, use_count, pinned);
            record_ssa_use(fn_start, b, idx, use_count, pinned);
            record_ssa_use(fn_start, c, idx, use_count, pinned);
        }
        Opcode::RegionStore => {
            let (b, c) = frame.decode_u16_pair();
            record_ssa_use(fn_start, b, idx, use_count, pinned);
            record_ssa_use(fn_start, c, idx, use_count, pinned);
        }
        Opcode::RegionColumn => {
            if frame.in_b != sentinel {
                record_ssa_use(fn_start, frame.in_b, idx, use_count, pinned);
            }
        }
        Opcode::RegionColumnStore => {
            let (_slot, len_raw) = frame.decode_in_a_u16_pair();
            if len_raw != sentinel {
                record_ssa_use(fn_start, len_raw, idx, use_count, pinned);
            }
            record_ssa_use(fn_start, frame.in_b, idx, use_count, pinned);
        }
        Opcode::Call | Opcode::TaskSpawn => {
            let (arg0, arg1) = frame.decode_u16_pair();
            if arg0 != sentinel {
                record_ssa_use(fn_start, arg0, idx, use_count, pinned);
            }
            if arg1 != sentinel {
                record_ssa_use(fn_start, arg1, idx, use_count, pinned);
            }
        }
        Opcode::CallIndirect => {
            let (_table, idx_node) = frame.decode_in_a_u16_pair();
            let (arg0, arg1) = frame.decode_u16_pair();
            record_ssa_use(fn_start, idx_node, idx, use_count, pinned);
            if arg0 != sentinel {
                record_ssa_use(fn_start, arg0, idx, use_count, pinned);
            }
            if arg1 != sentinel {
                record_ssa_use(fn_start, arg1, idx, use_count, pinned);
            }
        }
        Opcode::CallArg => {
            if frame.proof_idx == 1 {
                let (a3, a4) = frame.decode_in_a_u16_pair();
                let (a5, a6) = frame.decode_u16_pair();
                for r in [a3, a4, a5, a6] {
                    if r != sentinel {
                        record_ssa_use(fn_start, r, idx, use_count, pinned);
                    }
                }
            } else {
                match program.nodes.get(idx + 1).map(|f| f.opcode) {
                    Some(Opcode::SysOpenAt) => {
                        let (a, b) = frame.decode_in_a_u16_pair();
                        let (c, d) = frame.decode_u16_pair();
                        for r in [a, b, c, d] {
                            record_ssa_use(fn_start, r, idx, use_count, pinned);
                        }
                    }
                    Some(Opcode::SysStat) => {
                        let (a, b) = frame.decode_in_a_u16_pair();
                        for r in [a, b, frame.in_b] {
                            if r != sentinel {
                                record_ssa_use(fn_start, r, idx, use_count, pinned);
                            }
                        }
                    }
                    Some(Opcode::SysSendTo | Opcode::SysRecvFrom) => {
                        let (_addr_slot, addr_off) = frame.decode_in_a_u16_pair();
                        if addr_off != sentinel {
                            record_ssa_use(fn_start, addr_off, idx, use_count, pinned);
                        }
                        if frame.in_b != sentinel {
                            record_ssa_use(fn_start, frame.in_b, idx, use_count, pinned);
                        }
                    }
                    _ => {
                        if frame.in_a != sentinel {
                            record_ssa_use(fn_start, frame.in_a, idx, use_count, pinned);
                        }
                        if frame.in_b != sentinel {
                            record_ssa_use(fn_start, frame.in_b, idx, use_count, pinned);
                        }
                    }
                }
            }
        }
        Opcode::FfiBuf => {
            let (off_node, len_node) = frame.decode_u16_pair();
            record_ssa_use(fn_start, off_node, idx, use_count, pinned);
            record_ssa_use(fn_start, len_node, idx, use_count, pinned);
        }
        Opcode::FfiCall => {
            let (_ffi_id, arg0) = frame.decode_in_a_u16_pair();
            let (arg1, arg2) = frame.decode_u16_pair();
            for r in [arg0, arg1, arg2] {
                if r != sentinel {
                    record_ssa_use(fn_start, r, idx, use_count, pinned);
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
            record_ssa_use(fn_start, n_a, idx, use_count, pinned);
            record_ssa_use(fn_start, n_c, idx, use_count, pinned);
            record_ssa_use(fn_start, n_d, idx, use_count, pinned);
        }
        Opcode::SysSocket | Opcode::SysSetsockopt | Opcode::SysEpollCtl => {
            let (n_a, n_b) = frame.decode_in_a_u16_pair();
            record_ssa_use(fn_start, n_a, idx, use_count, pinned);
            record_ssa_use(fn_start, n_b, idx, use_count, pinned);
            record_ssa_use(fn_start, frame.in_b, idx, use_count, pinned);
        }
        Opcode::SysAccept => {
            let (fd_node, _addr_slot) = frame.decode_in_a_u16_pair();
            let (addr_off, flags_node) = frame.decode_u16_pair();
            record_ssa_use(fn_start, fd_node, idx, use_count, pinned);
            if addr_off != sentinel {
                record_ssa_use(fn_start, addr_off, idx, use_count, pinned);
            }
            record_ssa_use(fn_start, flags_node, idx, use_count, pinned);
        }
        Opcode::SysEpollWait => {
            let (epfd_node, _out_slot) = frame.decode_in_a_u16_pair();
            record_ssa_use(fn_start, epfd_node, idx, use_count, pinned);
            record_ssa_use(fn_start, frame.in_b, idx, use_count, pinned);
        }
        Opcode::SysStat => {
            let (fd_node, _path_slot) = frame.decode_in_a_u16_pair();
            let (_out_slot, out_off) = frame.decode_u16_pair();
            record_ssa_use(fn_start, fd_node, idx, use_count, pinned);
            record_ssa_use(fn_start, out_off, idx, use_count, pinned);
        }
        Opcode::Return => {
            if frame.in_a != 0 {
                record_ssa_use(fn_start, frame.in_a, idx, use_count, pinned);
            }
        }
        Opcode::ArenaMutate
        | Opcode::LocalSet
        | Opcode::ConstDataLoad
        | Opcode::RegionNew
        | Opcode::RegionGrow
        | Opcode::RegionLoad
        | Opcode::ChanBindEventfd => {
            record_ssa_use(fn_start, frame.in_b, idx, use_count, pinned);
        }
        Opcode::ChanSend | Opcode::ChanTrySend => {
            let is_scalar = chan_is_scalar
                .get(frame.in_a as usize)
                .copied()
                .unwrap_or(false);
            if is_scalar {
                record_ssa_use(fn_start, frame.in_b, idx, use_count, pinned);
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
            record_ssa_use(fn_start, frame.in_a, idx, use_count, pinned);
        }
        Opcode::Else | Opcode::End => {
            if frame.in_b != 0 {
                record_ssa_use(fn_start, frame.in_a, idx, use_count, pinned);
            }
        }
        _ => {
            record_ssa_use(fn_start, frame.in_a, idx, use_count, pinned);
            record_ssa_use(fn_start, frame.in_b, idx, use_count, pinned);
        }
    }
}

struct CompactDecompileCtx<'a> {
    program: &'a RulProgram,
    default_schedule: ScheduleHint,
    node_func_start: &'a [Option<u32>],
    expected_local_lane_at: &'a [Option<TypeLane>],
    chan_is_scalar: &'a [bool; MAX_CHAN_SLOTS],
    use_count: &'a [u32],
    pinned: &'a [bool],
    func_names: &'a FuncNames,
}

fn check_inlineable_operand(
    ctx: &CompactDecompileCtx<'_>,
    c_idx: usize,
    parent_idx: usize,
    consumed: &[bool],
) -> Option<CompactArg> {
    if c_idx >= parent_idx {
        return None;
    }
    if consumed.get(c_idx).copied().unwrap_or(true)
        || ctx.pinned.get(c_idx).copied().unwrap_or(true)
        || ctx.use_count.get(c_idx).copied().unwrap_or(0) != 1
    {
        return None;
    }
    if ctx.node_func_start.get(c_idx).copied().flatten()
        != ctx.node_func_start.get(parent_idx).copied().flatten()
    {
        return None;
    }
    let frame = ctx.program.nodes.get(c_idx)?;
    let norm_sched = ScheduleHint {
        fusion_group: frame.schedule.fusion_group & 0x0F,
        policy: frame.schedule.policy,
    };
    if norm_sched != ctx.default_schedule || frame.proof_idx != 0 || frame.token_op != TokenOp::PURE
    {
        return None;
    }
    if frame.opcode == Opcode::ConstI64 && frame.type_lane == I64_SCALAR_LANE {
        return Some(CompactArg::Imm(frame.decode_const_i64()));
    }
    if frame.opcode == Opcode::LocalGet
        && (frame.in_a as usize) < MAX_LOCAL_SLOTS
        && frame.in_b == 0
        && ctx.expected_local_lane_at.get(c_idx).copied().flatten() == Some(frame.type_lane)
    {
        return Some(CompactArg::Local(frame.in_a));
    }
    None
}

fn inline_args_backward(
    ctx: &CompactDecompileCtx<'_>,
    parent_idx: usize,
    start_cursor: Option<usize>,
    raw_refs: &[usize],
    consumed: &mut [bool],
) -> Vec<CompactArg> {
    let mut out: Vec<CompactArg> = raw_refs.iter().map(|&r| CompactArg::Ref(r)).collect();
    let mut cursor = start_cursor;
    for pos in (0..raw_refs.len()).rev() {
        let Some(&target_abs) = raw_refs.get(pos) else {
            continue;
        };
        if cursor == Some(target_abs) {
            if let Some(inlined) = check_inlineable_operand(ctx, target_abs, parent_idx, consumed) {
                if let Some(dst) = out.get_mut(pos) {
                    *dst = inlined;
                }
                if let Some(flag) = consumed.get_mut(target_abs) {
                    *flag = true;
                }
                cursor = target_abs.checked_sub(1);
            }
        }
    }
    out
}

fn plan_compact_expr_node(
    ctx: &CompactDecompileCtx<'_>,
    idx: usize,
    consumed: &mut [bool],
) -> CompactExprPlan {
    let program = ctx.program;
    let default_schedule = ctx.default_schedule;
    let node_func_start = ctx.node_func_start;
    let chan_is_scalar = ctx.chan_is_scalar;
    let use_count = ctx.use_count;
    let pinned = ctx.pinned;
    let Some(frame) = program.nodes.get(idx) else {
        return CompactExprPlan::Canonical;
    };
    let fn_start = node_func_start.get(idx).copied().flatten();
    let sentinel = u32::from(CALL_ARG_SENTINEL);
    let start_cursor = idx.checked_sub(1);

    match frame.opcode {
        Opcode::ConstF64 => CompactExprPlan::ConstF64(frame.decode_const_f64()),
        Opcode::ConstI64 => CompactExprPlan::ConstI64(frame.decode_const_i64()),
        Opcode::Block
        | Opcode::Loop
        | Opcode::SysArgc
        | Opcode::ChanRecvVal
        | Opcode::TaskSelf
        | Opcode::SysCpuCount => {
            if frame.in_a == 0 && frame.in_b == 0 {
                CompactExprPlan::NoOperands
            } else {
                CompactExprPlan::Canonical
            }
        }
        Opcode::ArenaInput
        | Opcode::LocalGet
        | Opcode::ConstDataLen
        | Opcode::Br
        | Opcode::RegionLen
        | Opcode::RegionFree
        | Opcode::RegionLease
        | Opcode::RegionEndLease
        | Opcode::RegionDrop
        | Opcode::Func
        | Opcode::ChanClose => {
            if frame.in_b == 0 {
                CompactExprPlan::OneImm(frame.in_a)
            } else {
                CompactExprPlan::Canonical
            }
        }
        Opcode::RegionMove => CompactExprPlan::TwoImm(frame.in_a, frame.in_b),
        Opcode::ChanRecv | Opcode::ChanTryRecv => {
            if frame.in_b == 0 {
                CompactExprPlan::OneImm(frame.in_a)
            } else {
                CompactExprPlan::TwoImm(frame.in_a, frame.in_b)
            }
        }
        Opcode::Return => {
            if frame.in_b != 0 {
                CompactExprPlan::Canonical
            } else if frame.in_a == 0 {
                CompactExprPlan::NoOperands
            } else if let Some(a_abs) = resolve_abs_node_ref(fn_start, frame.in_a, idx) {
                let args = inline_args_backward(ctx, idx, start_cursor, &[a_abs], consumed);
                CompactExprPlan::Positional {
                    prefix_imms: Vec::new(),
                    args: args.into_iter().map(Some).collect(),
                    suffix_imms: Vec::new(),
                    interleaved: None,
                }
            } else {
                CompactExprPlan::Canonical
            }
        }
        Opcode::Else | Opcode::End => {
            if frame.in_b == 0 && frame.in_a == 0 {
                CompactExprPlan::NoOperands
            } else if frame.in_b == 1 {
                if let Some(a_abs) = resolve_abs_node_ref(fn_start, frame.in_a, idx) {
                    let args = inline_args_backward(ctx, idx, start_cursor, &[a_abs], consumed);
                    CompactExprPlan::Positional {
                        prefix_imms: Vec::new(),
                        args: args.into_iter().map(Some).collect(),
                        suffix_imms: Vec::new(),
                        interleaved: None,
                    }
                } else {
                    CompactExprPlan::Canonical
                }
            } else {
                CompactExprPlan::Canonical
            }
        }
        Opcode::Call | Opcode::TaskSpawn => {
            let (arg0, arg1) = frame.decode_u16_pair();
            if arg0 == sentinel && arg1 != sentinel {
                return CompactExprPlan::Canonical;
            }
            let mut raw_refs: Vec<usize> = Vec::with_capacity(4);
            if arg0 != sentinel {
                let Some(a0) = resolve_abs_node_ref(fn_start, arg0, idx) else {
                    return CompactExprPlan::Canonical;
                };
                raw_refs.push(a0);
                if arg1 != sentinel {
                    let Some(a1) = resolve_abs_node_ref(fn_start, arg1, idx) else {
                        return CompactExprPlan::Canonical;
                    };
                    raw_refs.push(a1);
                }
            }
            let mut arg_cursor = start_cursor;
            if raw_refs.len() == 2 {
                if let Some(prev_idx) = idx.checked_sub(1) {
                    if let Some(prev) = program.nodes.get(prev_idx) {
                        let prev_sched = ScheduleHint {
                            fusion_group: prev.schedule.fusion_group & 0x0F,
                            policy: prev.schedule.policy,
                        };
                        if prev.opcode == Opcode::CallArg
                            && prev.type_lane == I64_SCALAR_LANE
                            && prev_sched == default_schedule
                            && prev.proof_idx == 0
                            && prev.token_op == TokenOp::PURE
                            && !consumed.get(prev_idx).copied().unwrap_or(true)
                            && !pinned.get(prev_idx).copied().unwrap_or(true)
                            && use_count.get(prev_idx).copied().unwrap_or(0) == 0
                            && node_func_start.get(prev_idx).copied().flatten() == fn_start
                            && prev.in_a != sentinel
                        {
                            let a2_opt = resolve_abs_node_ref(fn_start, prev.in_a, prev_idx);
                            let a3_ok = if prev.in_b == sentinel {
                                Some(None)
                            } else {
                                resolve_abs_node_ref(fn_start, prev.in_b, prev_idx).map(Some)
                            };
                            if let (Some(a2), Some(a3_opt)) = (a2_opt, a3_ok) {
                                if let Some(flag) = consumed.get_mut(prev_idx) {
                                    *flag = true;
                                }
                                raw_refs.push(a2);
                                if let Some(a3) = a3_opt {
                                    raw_refs.push(a3);
                                }
                                arg_cursor = prev_idx.checked_sub(1);
                            }
                        }
                    }
                }
            }
            let args = inline_args_backward(ctx, idx, arg_cursor, &raw_refs, consumed);
            CompactExprPlan::CallParens {
                func_id: frame.in_a,
                args,
            }
        }
        Opcode::Fma => {
            let (b, c) = frame.decode_fma_bc();
            let (Some(a_abs), Some(b_abs), Some(c_abs)) = (
                resolve_abs_node_ref(fn_start, frame.in_a, idx),
                resolve_abs_node_ref(fn_start, b, idx),
                resolve_abs_node_ref(fn_start, c, idx),
            ) else {
                return CompactExprPlan::Canonical;
            };
            let args =
                inline_args_backward(ctx, idx, start_cursor, &[a_abs, b_abs, c_abs], consumed);
            CompactExprPlan::Positional {
                prefix_imms: Vec::new(),
                args: args.into_iter().map(Some).collect(),
                suffix_imms: Vec::new(),
                interleaved: None,
            }
        }
        Opcode::RegionStore => {
            let (b, c) = frame.decode_u16_pair();
            let (Some(b_abs), Some(c_abs)) = (
                resolve_abs_node_ref(fn_start, b, idx),
                resolve_abs_node_ref(fn_start, c, idx),
            ) else {
                return CompactExprPlan::Canonical;
            };
            let args = inline_args_backward(ctx, idx, start_cursor, &[b_abs, c_abs], consumed);
            CompactExprPlan::Positional {
                prefix_imms: vec![frame.in_a.to_string()],
                args: args.into_iter().map(Some).collect(),
                suffix_imms: Vec::new(),
                interleaved: None,
            }
        }
        Opcode::RegionColumn => {
            if frame.in_b == sentinel {
                CompactExprPlan::OneImm(frame.in_a)
            } else if let Some(b_abs) = resolve_abs_node_ref(fn_start, frame.in_b, idx) {
                let args = inline_args_backward(ctx, idx, start_cursor, &[b_abs], consumed);
                CompactExprPlan::Positional {
                    prefix_imms: vec![frame.in_a.to_string()],
                    args: args.into_iter().map(Some).collect(),
                    suffix_imms: Vec::new(),
                    interleaved: None,
                }
            } else {
                CompactExprPlan::Canonical
            }
        }
        Opcode::RegionColumnStore => {
            let (slot, len_raw) = frame.decode_in_a_u16_pair();
            let Some(c_abs) = resolve_abs_node_ref(fn_start, frame.in_b, idx) else {
                return CompactExprPlan::Canonical;
            };
            if len_raw == sentinel {
                let args = inline_args_backward(ctx, idx, start_cursor, &[c_abs], consumed);
                CompactExprPlan::Positional {
                    prefix_imms: vec![slot.to_string()],
                    args: vec![None, args.first().copied()],
                    suffix_imms: Vec::new(),
                    interleaved: None,
                }
            } else if let Some(b_abs) = resolve_abs_node_ref(fn_start, len_raw, idx) {
                let args = inline_args_backward(ctx, idx, start_cursor, &[b_abs, c_abs], consumed);
                CompactExprPlan::Positional {
                    prefix_imms: vec![slot.to_string()],
                    args: args.into_iter().map(Some).collect(),
                    suffix_imms: Vec::new(),
                    interleaved: None,
                }
            } else {
                CompactExprPlan::Canonical
            }
        }
        Opcode::CallIndirect => {
            let (table_id, idx_node) = frame.decode_in_a_u16_pair();
            let (arg0, arg1) = frame.decode_u16_pair();
            let Some(i_abs) = resolve_abs_node_ref(fn_start, idx_node, idx) else {
                return CompactExprPlan::Canonical;
            };
            let mut raw_refs = vec![i_abs];
            let mut has_arg0 = false;
            let mut has_arg1 = false;
            if arg0 != sentinel {
                let Some(a0) = resolve_abs_node_ref(fn_start, arg0, idx) else {
                    return CompactExprPlan::Canonical;
                };
                raw_refs.push(a0);
                has_arg0 = true;
            }
            if arg1 != sentinel {
                let Some(a1) = resolve_abs_node_ref(fn_start, arg1, idx) else {
                    return CompactExprPlan::Canonical;
                };
                raw_refs.push(a1);
                has_arg1 = true;
            }
            let inlined = inline_args_backward(ctx, idx, start_cursor, &raw_refs, consumed);
            let mut out_args = vec![inlined.first().copied()];
            let mut pos = 1usize;
            if has_arg0 {
                out_args.push(inlined.get(pos).copied());
                pos += 1;
            } else if has_arg1 {
                out_args.push(None);
            }
            if has_arg1 {
                out_args.push(inlined.get(pos).copied());
            }
            CompactExprPlan::Positional {
                prefix_imms: vec![table_id.to_string()],
                args: out_args,
                suffix_imms: Vec::new(),
                interleaved: None,
            }
        }
        Opcode::FfiBuf => {
            let (slot, mode_raw) = frame.decode_in_a_u16_pair();
            let (off_node, len_node) = frame.decode_u16_pair();
            let (Some(o_abs), Some(l_abs)) = (
                resolve_abs_node_ref(fn_start, off_node, idx),
                resolve_abs_node_ref(fn_start, len_node, idx),
            ) else {
                return CompactExprPlan::Canonical;
            };
            let mode_s = u16::try_from(mode_raw)
                .ok()
                .and_then(FfiBufMode::from_u16)
                .map_or_else(
                    || mode_raw.to_string(),
                    |m| format_ffi_buf_mode(m).to_owned(),
                );
            let args = inline_args_backward(ctx, idx, start_cursor, &[o_abs, l_abs], consumed);
            CompactExprPlan::Positional {
                prefix_imms: vec![slot.to_string(), mode_s],
                args: args.into_iter().map(Some).collect(),
                suffix_imms: Vec::new(),
                interleaved: None,
            }
        }
        Opcode::FfiCall => {
            let (ffi_id, arg0) = frame.decode_in_a_u16_pair();
            let (arg1, arg2) = frame.decode_u16_pair();
            let mut raw_refs = Vec::with_capacity(3);
            let mut present = [false; 3];
            for (slot_i, raw) in [arg0, arg1, arg2].into_iter().enumerate() {
                if raw != sentinel {
                    let Some(abs) = resolve_abs_node_ref(fn_start, raw, idx) else {
                        return CompactExprPlan::Canonical;
                    };
                    raw_refs.push(abs);
                    if let Some(p) = present.get_mut(slot_i) {
                        *p = true;
                    }
                }
            }
            let inlined = inline_args_backward(ctx, idx, start_cursor, &raw_refs, consumed);
            let last_present = if present[2] {
                3
            } else if present[1] {
                2
            } else if present[0] {
                1
            } else {
                0
            };
            let mut out_args = Vec::with_capacity(last_present);
            let mut pos = 0usize;
            for &is_p in present.iter().take(last_present) {
                if is_p {
                    out_args.push(inlined.get(pos).copied());
                    pos += 1;
                } else {
                    out_args.push(None);
                }
            }
            CompactExprPlan::Positional {
                prefix_imms: vec![ffi_id.to_string()],
                args: out_args,
                suffix_imms: Vec::new(),
                interleaved: None,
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
            let (n_a, slot) = frame.decode_in_a_u16_pair();
            let (n_c, n_d) = frame.decode_u16_pair();
            let (Some(a_abs), Some(c_abs), Some(d_abs)) = (
                resolve_abs_node_ref(fn_start, n_a, idx),
                resolve_abs_node_ref(fn_start, n_c, idx),
                resolve_abs_node_ref(fn_start, n_d, idx),
            ) else {
                return CompactExprPlan::Canonical;
            };
            let inlined =
                inline_args_backward(ctx, idx, start_cursor, &[a_abs, c_abs, d_abs], consumed);
            let (Some(&ia), Some(&ic), Some(&id)) =
                (inlined.first(), inlined.get(1), inlined.get(2))
            else {
                return CompactExprPlan::Canonical;
            };
            CompactExprPlan::Positional {
                prefix_imms: Vec::new(),
                args: Vec::new(),
                suffix_imms: Vec::new(),
                interleaved: Some(CompactInterleaved::ValSlotValVal(ia, slot, ic, id)),
            }
        }
        Opcode::SysSocket | Opcode::SysSetsockopt | Opcode::SysEpollCtl => {
            let (n_a, n_b) = frame.decode_in_a_u16_pair();
            let (Some(a_abs), Some(b_abs), Some(c_abs)) = (
                resolve_abs_node_ref(fn_start, n_a, idx),
                resolve_abs_node_ref(fn_start, n_b, idx),
                resolve_abs_node_ref(fn_start, frame.in_b, idx),
            ) else {
                return CompactExprPlan::Canonical;
            };
            let args =
                inline_args_backward(ctx, idx, start_cursor, &[a_abs, b_abs, c_abs], consumed);
            CompactExprPlan::Positional {
                prefix_imms: Vec::new(),
                args: args.into_iter().map(Some).collect(),
                suffix_imms: Vec::new(),
                interleaved: None,
            }
        }
        Opcode::SysEpollWait => {
            let (epfd_node, out_slot) = frame.decode_in_a_u16_pair();
            let (Some(a_abs), Some(c_abs)) = (
                resolve_abs_node_ref(fn_start, epfd_node, idx),
                resolve_abs_node_ref(fn_start, frame.in_b, idx),
            ) else {
                return CompactExprPlan::Canonical;
            };
            let inlined = inline_args_backward(ctx, idx, start_cursor, &[a_abs, c_abs], consumed);
            let (Some(&ia), Some(&ic)) = (inlined.first(), inlined.get(1)) else {
                return CompactExprPlan::Canonical;
            };
            CompactExprPlan::Positional {
                prefix_imms: Vec::new(),
                args: Vec::new(),
                suffix_imms: Vec::new(),
                interleaved: Some(CompactInterleaved::ValSlotVal(ia, out_slot, ic)),
            }
        }
        Opcode::SysAccept => {
            let (fd_node, addr_slot) = frame.decode_in_a_u16_pair();
            let (addr_off, flags_node) = frame.decode_u16_pair();
            let (Some(fd_abs), Some(fl_abs)) = (
                resolve_abs_node_ref(fn_start, fd_node, idx),
                resolve_abs_node_ref(fn_start, flags_node, idx),
            ) else {
                return CompactExprPlan::Canonical;
            };
            let opt_slot = (addr_slot != sentinel).then_some(addr_slot);
            if addr_off == sentinel {
                let inlined =
                    inline_args_backward(ctx, idx, start_cursor, &[fd_abs, fl_abs], consumed);
                let (Some(&ifd), Some(&ifl)) = (inlined.first(), inlined.get(1)) else {
                    return CompactExprPlan::Canonical;
                };
                CompactExprPlan::Positional {
                    prefix_imms: Vec::new(),
                    args: Vec::new(),
                    suffix_imms: Vec::new(),
                    interleaved: Some(CompactInterleaved::Accept(ifd, opt_slot, None, ifl)),
                }
            } else if let Some(off_abs) = resolve_abs_node_ref(fn_start, addr_off, idx) {
                let inlined = inline_args_backward(
                    ctx,
                    idx,
                    start_cursor,
                    &[fd_abs, off_abs, fl_abs],
                    consumed,
                );
                let (Some(&ifd), Some(&ioff), Some(&ifl)) =
                    (inlined.first(), inlined.get(1), inlined.get(2))
                else {
                    return CompactExprPlan::Canonical;
                };
                CompactExprPlan::Positional {
                    prefix_imms: Vec::new(),
                    args: Vec::new(),
                    suffix_imms: Vec::new(),
                    interleaved: Some(CompactInterleaved::Accept(ifd, opt_slot, Some(ioff), ifl)),
                }
            } else {
                CompactExprPlan::Canonical
            }
        }
        Opcode::SysStat => {
            let (fd_node, path_slot) = frame.decode_in_a_u16_pair();
            let (out_slot, out_off) = frame.decode_u16_pair();
            let (Some(fd_abs), Some(off_abs)) = (
                resolve_abs_node_ref(fn_start, fd_node, idx),
                resolve_abs_node_ref(fn_start, out_off, idx),
            ) else {
                return CompactExprPlan::Canonical;
            };
            let opt_path = (path_slot != sentinel).then_some(path_slot);
            let inlined =
                inline_args_backward(ctx, idx, start_cursor, &[fd_abs, off_abs], consumed);
            let (Some(&ifd), Some(&ioff)) = (inlined.first(), inlined.get(1)) else {
                return CompactExprPlan::Canonical;
            };
            CompactExprPlan::Positional {
                prefix_imms: Vec::new(),
                args: Vec::new(),
                suffix_imms: Vec::new(),
                interleaved: Some(CompactInterleaved::Stat(ifd, opt_path, out_slot, ioff)),
            }
        }
        Opcode::CallArg => CompactExprPlan::Canonical,
        Opcode::ArenaMutate
        | Opcode::LocalSet
        | Opcode::ConstDataLoad
        | Opcode::RegionNew
        | Opcode::RegionGrow
        | Opcode::RegionLoad
        | Opcode::ChanBindEventfd => {
            let Some(b_abs) = resolve_abs_node_ref(fn_start, frame.in_b, idx) else {
                return CompactExprPlan::Canonical;
            };
            let args = inline_args_backward(ctx, idx, start_cursor, &[b_abs], consumed);
            CompactExprPlan::Positional {
                prefix_imms: vec![frame.in_a.to_string()],
                args: args.into_iter().map(Some).collect(),
                suffix_imms: Vec::new(),
                interleaved: None,
            }
        }
        Opcode::ChanSend | Opcode::ChanTrySend => {
            let is_scalar = chan_is_scalar
                .get(frame.in_a as usize)
                .copied()
                .unwrap_or(false);
            if is_scalar {
                let Some(b_abs) = resolve_abs_node_ref(fn_start, frame.in_b, idx) else {
                    return CompactExprPlan::Canonical;
                };
                let args = inline_args_backward(ctx, idx, start_cursor, &[b_abs], consumed);
                CompactExprPlan::Positional {
                    prefix_imms: vec![frame.in_a.to_string()],
                    args: args.into_iter().map(Some).collect(),
                    suffix_imms: Vec::new(),
                    interleaved: None,
                }
            } else {
                CompactExprPlan::TwoImm(frame.in_a, frame.in_b)
            }
        }
        Opcode::BrIf | Opcode::BrTable | Opcode::SysOpenAt => {
            let Some(a_abs) = resolve_abs_node_ref(fn_start, frame.in_a, idx) else {
                return CompactExprPlan::Canonical;
            };
            let args = inline_args_backward(ctx, idx, start_cursor, &[a_abs], consumed);
            CompactExprPlan::Positional {
                prefix_imms: Vec::new(),
                args: args.into_iter().map(Some).collect(),
                suffix_imms: vec![frame.in_b.to_string()],
                interleaved: None,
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
        | Opcode::SysClose
        | Opcode::SysClockGettime
        | Opcode::SysExit
        | Opcode::SysEpollCreate
        | Opcode::TaskJoin => {
            if frame.in_b != 0 {
                return CompactExprPlan::Canonical;
            }
            let Some(a_abs) = resolve_abs_node_ref(fn_start, frame.in_a, idx) else {
                return CompactExprPlan::Canonical;
            };
            let args = inline_args_backward(ctx, idx, start_cursor, &[a_abs], consumed);
            CompactExprPlan::Positional {
                prefix_imms: Vec::new(),
                args: args.into_iter().map(Some).collect(),
                suffix_imms: Vec::new(),
                interleaved: None,
            }
        }
        _ => {
            let (Some(a_abs), Some(b_abs)) = (
                resolve_abs_node_ref(fn_start, frame.in_a, idx),
                resolve_abs_node_ref(fn_start, frame.in_b, idx),
            ) else {
                return CompactExprPlan::Canonical;
            };
            let args = inline_args_backward(ctx, idx, start_cursor, &[a_abs, b_abs], consumed);
            CompactExprPlan::Positional {
                prefix_imms: Vec::new(),
                args: args.into_iter().map(Some).collect(),
                suffix_imms: Vec::new(),
                interleaved: None,
            }
        }
    }
}

const fn is_foldable_into_local_set(op: Opcode) -> bool {
    !matches!(
        op,
        Opcode::Func
            | Opcode::Block
            | Opcode::Loop
            | Opcode::If
            | Opcode::Else
            | Opcode::End
            | Opcode::Br
            | Opcode::BrIf
            | Opcode::BrTable
            | Opcode::Return
            | Opcode::LocalSet
            | Opcode::RegionStore
            | Opcode::RegionColumnStore
            | Opcode::RegionFree
            | Opcode::RegionLease
            | Opcode::RegionEndLease
            | Opcode::RegionMove
            | Opcode::RegionDrop
            | Opcode::CallArg
            | Opcode::ArenaMutate
            | Opcode::RingEnqueue
            | Opcode::AssertContract
            | Opcode::SysExit
            | Opcode::ChanClose
    )
}

fn format_compact_arg(arg: CompactArg, labels: &[Option<String>]) -> String {
    match arg {
        CompactArg::Imm(v) => v.to_string(),
        CompactArg::Local(slot) => format!("%{slot}"),
        CompactArg::Ref(abs) => labels
            .get(abs)
            .and_then(Option::as_deref)
            .map_or_else(|| format!("$n{abs}"), str::to_owned),
    }
}

fn write_compact_node_attrs(
    out: &mut String,
    frame: &NodeFrame,
    default_schedule: ScheduleHint,
    include_lane_if_non_default: bool,
) {
    if include_lane_if_non_default && frame.type_lane != default_type_lane_for_opcode(frame.opcode)
    {
        let _ = write!(out, " {}", format_type_lane(frame.type_lane));
    }
    let fg = frame.schedule.fusion_group & 0x0F;
    if fg != (default_schedule.fusion_group & 0x0F) {
        let _ = write!(out, " fg={fg}");
    }
    if frame.schedule.policy != default_schedule.policy {
        let _ = write!(out, " pol={}", format_policy(frame.schedule.policy));
    }
    if frame.proof_idx != 0 {
        let _ = write!(out, " proof={}", frame.proof_idx);
    }
    if frame.token_op != default_token_op_for_opcode(frame.opcode, frame.in_a) {
        let _ = write!(out, " tok={}", format_token_op(frame.token_op));
    }
}

fn write_compact_expr_rhs(
    out: &mut String,
    ctx: &CompactDecompileCtx<'_>,
    idx: usize,
    plan: &CompactExprPlan,
    labels: &[Option<String>],
) {
    let program = ctx.program;
    let default_schedule = ctx.default_schedule;
    let node_func_start = ctx.node_func_start;
    let Some(frame) = program.nodes.get(idx) else {
        return;
    };
    let op_str = format_opcode(frame.opcode);
    match plan {
        CompactExprPlan::ConstF64(val) => {
            out.push_str(op_str);
            write_compact_node_attrs(out, frame, default_schedule, true);
            let _ = write!(out, " {val:?}");
        }
        CompactExprPlan::ConstI64(val) => {
            out.push_str(op_str);
            write_compact_node_attrs(out, frame, default_schedule, true);
            let _ = write!(out, " {val}");
        }
        CompactExprPlan::NoOperands => {
            out.push_str(op_str);
            write_compact_node_attrs(out, frame, default_schedule, true);
        }
        CompactExprPlan::OneImm(a) => {
            out.push_str(op_str);
            write_compact_node_attrs(out, frame, default_schedule, true);
            if frame.opcode == Opcode::Func {
                let _ = write!(out, " {}", ctx.func_names.show(*a));
            } else {
                let _ = write!(out, " {a}");
            }
        }
        CompactExprPlan::TwoImm(a, b) => {
            out.push_str(op_str);
            write_compact_node_attrs(out, frame, default_schedule, true);
            let _ = write!(out, " {a} {b}");
        }
        CompactExprPlan::CallParens { func_id, args } => {
            out.push_str(op_str);
            write_compact_node_attrs(out, frame, default_schedule, true);
            let _ = write!(out, " {}(", ctx.func_names.show(*func_id));
            for (i, &arg) in args.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                out.push_str(&format_compact_arg(arg, labels));
            }
            out.push(')');
        }
        CompactExprPlan::Positional {
            prefix_imms,
            args,
            suffix_imms,
            interleaved,
        } => {
            out.push_str(op_str);
            write_compact_node_attrs(out, frame, default_schedule, true);
            if let Some(inter) = interleaved {
                match inter {
                    CompactInterleaved::ValSlotValVal(a, slot, c, d) => {
                        let _ = write!(
                            out,
                            " {} {slot} {} {}",
                            format_compact_arg(*a, labels),
                            format_compact_arg(*c, labels),
                            format_compact_arg(*d, labels)
                        );
                    }
                    CompactInterleaved::ValSlotVal(a, slot, c) => {
                        let _ = write!(
                            out,
                            " {} {slot} {}",
                            format_compact_arg(*a, labels),
                            format_compact_arg(*c, labels)
                        );
                    }
                    CompactInterleaved::Accept(fd, opt_slot, opt_off, fl) => {
                        let slot_s = opt_slot.map_or_else(|| "none".to_owned(), |s| s.to_string());
                        let off_s = opt_off
                            .map_or_else(|| "none".to_owned(), |a| format_compact_arg(a, labels));
                        let _ = write!(
                            out,
                            " {} {slot_s} {off_s} {}",
                            format_compact_arg(*fd, labels),
                            format_compact_arg(*fl, labels)
                        );
                    }
                    CompactInterleaved::Stat(fd, opt_path, out_slot, off) => {
                        let path_s = opt_path.map_or_else(|| "none".to_owned(), |s| s.to_string());
                        let _ = write!(
                            out,
                            " {} {path_s} {out_slot} {}",
                            format_compact_arg(*fd, labels),
                            format_compact_arg(*off, labels)
                        );
                    }
                }
            } else {
                for imm in prefix_imms {
                    let _ = write!(out, " {imm}");
                }
                for opt_arg in args {
                    match opt_arg {
                        Some(arg) => {
                            let _ = write!(out, " {}", format_compact_arg(*arg, labels));
                        }
                        None => out.push_str(" none"),
                    }
                }
                for imm in suffix_imms {
                    let _ = write!(out, " {imm}");
                }
            }
        }
        CompactExprPlan::Canonical => {
            write_compact_canonical_fallback(
                out,
                ctx,
                idx,
                node_func_start.get(idx).copied().flatten(),
                labels,
            );
        }
    }
}

fn format_compact_ref_or_raw(
    fn_start: Option<u32>,
    total_nodes: usize,
    raw: u32,
    labels: &[Option<String>],
) -> String {
    let abs_opt = if let Some(start) = fn_start {
        if raw == 0 {
            return "0".to_owned();
        }
        start.checked_add(raw).map(|v| v as usize)
    } else {
        Some(raw as usize)
    };
    if let Some(abs) = abs_opt {
        if abs < total_nodes {
            if let Some(lbl) = labels.get(abs).and_then(Option::as_deref) {
                return lbl.to_owned();
            }
        }
    }
    raw.to_string()
}

fn write_compact_canonical_fallback(
    out: &mut String,
    ctx: &CompactDecompileCtx<'_>,
    idx: usize,
    fn_start: Option<u32>,
    labels: &[Option<String>],
) {
    let program = ctx.program;
    let default_schedule = ctx.default_schedule;
    let chan_is_scalar = ctx.chan_is_scalar;
    let func_names = ctx.func_names;
    let Some(frame) = program.nodes.get(idx) else {
        return;
    };
    let total_nodes = program.nodes.len();
    let sentinel = u32::from(CALL_ARG_SENTINEL);
    out.push_str(format_opcode(frame.opcode));
    write_compact_node_attrs(out, frame, default_schedule, true);

    let ref_or_none = |r: u32| -> String {
        if r == sentinel {
            "none".to_owned()
        } else {
            format_compact_ref_or_raw(fn_start, total_nodes, r, labels)
        }
    };

    if frame.opcode == Opcode::ConstF64 {
        let _ = write!(out, " const={:?}", frame.decode_const_f64());
    } else if frame.opcode == Opcode::ConstI64 {
        let _ = write!(out, " const_i64={}", frame.decode_const_i64());
    } else if frame.opcode == Opcode::Fma {
        let (b, c) = frame.decode_fma_bc();
        let _ = write!(
            out,
            " a={} b={} c={}",
            format_compact_ref_or_raw(fn_start, total_nodes, frame.in_a, labels),
            format_compact_ref_or_raw(fn_start, total_nodes, b, labels),
            format_compact_ref_or_raw(fn_start, total_nodes, c, labels),
        );
    } else if frame.opcode == Opcode::RegionStore {
        let (b, c) = frame.decode_u16_pair();
        let _ = write!(
            out,
            " a={} b={} c={}",
            frame.in_a,
            format_compact_ref_or_raw(fn_start, total_nodes, b, labels),
            format_compact_ref_or_raw(fn_start, total_nodes, c, labels),
        );
    } else if frame.opcode == Opcode::RegionColumn {
        let _ = write!(out, " a={} b={}", frame.in_a, ref_or_none(frame.in_b));
    } else if frame.opcode == Opcode::RegionColumnStore {
        let (slot, len_raw) = frame.decode_in_a_u16_pair();
        let _ = write!(
            out,
            " a={slot} b={} c={}",
            ref_or_none(len_raw),
            format_compact_ref_or_raw(fn_start, total_nodes, frame.in_b, labels),
        );
    } else if matches!(frame.opcode, Opcode::Call | Opcode::TaskSpawn) {
        let (arg0, arg1) = frame.decode_u16_pair();
        let _ = write!(
            out,
            " a={} b={} c={}",
            func_names.show(frame.in_a),
            ref_or_none(arg0),
            ref_or_none(arg1),
        );
    } else if frame.opcode == Opcode::CallIndirect {
        let (table_id, idx_node) = frame.decode_in_a_u16_pair();
        let (arg0, arg1) = frame.decode_u16_pair();
        let _ = write!(
            out,
            " table={table_id} idx={} b={} c={}",
            format_compact_ref_or_raw(fn_start, total_nodes, idx_node, labels),
            ref_or_none(arg0),
            ref_or_none(arg1),
        );
    } else if frame.opcode == Opcode::CallArg {
        if frame.proof_idx == 1 {
            let (a3, a4) = frame.decode_in_a_u16_pair();
            let (a5, extra) = frame.decode_u16_pair();
            if extra == sentinel {
                let _ = write!(
                    out,
                    " a={} b={} c={}",
                    ref_or_none(a3),
                    ref_or_none(a4),
                    ref_or_none(a5),
                );
            } else {
                let _ = write!(
                    out,
                    " a={} b={} c={} d={}",
                    ref_or_none(a3),
                    ref_or_none(a4),
                    ref_or_none(a5),
                    format_compact_ref_or_raw(fn_start, total_nodes, extra, labels),
                );
            }
        } else {
            match program.nodes.get(idx + 1).map(|f| f.opcode) {
                Some(Opcode::SysOpenAt) => {
                    let (a, b) = frame.decode_in_a_u16_pair();
                    let (c, d) = frame.decode_u16_pair();
                    let _ = write!(
                        out,
                        " a={} b={} c={} d={}",
                        format_compact_ref_or_raw(fn_start, total_nodes, a, labels),
                        format_compact_ref_or_raw(fn_start, total_nodes, b, labels),
                        format_compact_ref_or_raw(fn_start, total_nodes, c, labels),
                        format_compact_ref_or_raw(fn_start, total_nodes, d, labels),
                    );
                }
                Some(Opcode::SysStat) => {
                    let (a, b) = frame.decode_in_a_u16_pair();
                    let _ = write!(
                        out,
                        " a={} b={} c={}",
                        ref_or_none(a),
                        ref_or_none(b),
                        ref_or_none(frame.in_b),
                    );
                }
                Some(Opcode::SysSendTo | Opcode::SysRecvFrom) => {
                    let (addr_slot, addr_off) = frame.decode_in_a_u16_pair();
                    let a_str = if addr_slot == sentinel {
                        "none".to_owned()
                    } else {
                        addr_slot.to_string()
                    };
                    let _ = write!(
                        out,
                        " a={a_str} b={} c={}",
                        ref_or_none(addr_off),
                        ref_or_none(frame.in_b),
                    );
                }
                _ => {
                    let _ = write!(
                        out,
                        " a={} b={}",
                        ref_or_none(frame.in_a),
                        ref_or_none(frame.in_b),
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
        let _ = write!(
            out,
            " a={slot} b={mode_s} c={} d={}",
            format_compact_ref_or_raw(fn_start, total_nodes, off_node, labels),
            format_compact_ref_or_raw(fn_start, total_nodes, len_node, labels),
        );
    } else if frame.opcode == Opcode::FfiCall {
        let (ffi_id, arg0) = frame.decode_in_a_u16_pair();
        let (arg1, arg2) = frame.decode_u16_pair();
        let _ = write!(
            out,
            " a={ffi_id} b={} c={} d={}",
            ref_or_none(arg0),
            ref_or_none(arg1),
            ref_or_none(arg2),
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
        let _ = write!(
            out,
            " a={} b={slot} c={} d={}",
            format_compact_ref_or_raw(fn_start, total_nodes, n_a, labels),
            format_compact_ref_or_raw(fn_start, total_nodes, n_c, labels),
            format_compact_ref_or_raw(fn_start, total_nodes, n_d, labels),
        );
    } else if matches!(
        frame.opcode,
        Opcode::SysSocket | Opcode::SysSetsockopt | Opcode::SysEpollCtl
    ) {
        let (n_a, n_b) = frame.decode_in_a_u16_pair();
        let _ = write!(
            out,
            " a={} b={} c={}",
            format_compact_ref_or_raw(fn_start, total_nodes, n_a, labels),
            format_compact_ref_or_raw(fn_start, total_nodes, n_b, labels),
            format_compact_ref_or_raw(fn_start, total_nodes, frame.in_b, labels),
        );
    } else if frame.opcode == Opcode::SysAccept {
        let (fd_node, addr_slot) = frame.decode_in_a_u16_pair();
        let (addr_off, flags_node) = frame.decode_u16_pair();
        let b_str = if addr_slot == sentinel {
            "none".to_owned()
        } else {
            addr_slot.to_string()
        };
        let _ = write!(
            out,
            " a={} b={b_str} c={} d={}",
            format_compact_ref_or_raw(fn_start, total_nodes, fd_node, labels),
            ref_or_none(addr_off),
            format_compact_ref_or_raw(fn_start, total_nodes, flags_node, labels),
        );
    } else if frame.opcode == Opcode::SysEpollWait {
        let (epfd_node, out_slot) = frame.decode_in_a_u16_pair();
        let _ = write!(
            out,
            " a={} b={out_slot} c={}",
            format_compact_ref_or_raw(fn_start, total_nodes, epfd_node, labels),
            format_compact_ref_or_raw(fn_start, total_nodes, frame.in_b, labels),
        );
    } else if frame.opcode == Opcode::SysStat {
        let (fd_node, path_slot) = frame.decode_in_a_u16_pair();
        let (out_slot, out_off) = frame.decode_u16_pair();
        let b_str = if path_slot == sentinel {
            "none".to_owned()
        } else {
            path_slot.to_string()
        };
        let _ = write!(
            out,
            " a={} b={b_str} c={out_slot} d={}",
            format_compact_ref_or_raw(fn_start, total_nodes, fd_node, labels),
            format_compact_ref_or_raw(fn_start, total_nodes, out_off, labels),
        );
    } else if frame.opcode == Opcode::Return {
        let a_str = if frame.in_a == 0 {
            "0".to_owned()
        } else {
            format_compact_ref_or_raw(fn_start, total_nodes, frame.in_a, labels)
        };
        let _ = write!(out, " a={a_str} b={}", frame.in_b);
    } else if matches!(
        frame.opcode,
        Opcode::ArenaMutate
            | Opcode::LocalSet
            | Opcode::ConstDataLoad
            | Opcode::RegionNew
            | Opcode::RegionGrow
            | Opcode::RegionLoad
            | Opcode::ChanBindEventfd
    ) {
        let b_str = format_compact_ref_or_raw(fn_start, total_nodes, frame.in_b, labels);
        let _ = write!(out, " a={} b={b_str}", frame.in_a);
    } else if matches!(frame.opcode, Opcode::ChanSend | Opcode::ChanTrySend) {
        let is_scalar = chan_is_scalar
            .get(frame.in_a as usize)
            .copied()
            .unwrap_or(false);
        if is_scalar {
            let _ = write!(
                out,
                " a={} b={}",
                frame.in_a,
                format_compact_ref_or_raw(fn_start, total_nodes, frame.in_b, labels),
            );
        } else {
            let _ = write!(out, " a={} b={}", frame.in_a, frame.in_b);
        }
    } else if matches!(
        frame.opcode,
        Opcode::ArenaInput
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
            | Opcode::SysCpuCount
    ) {
        if frame.opcode == Opcode::Func {
            let _ = write!(out, " a={} b={}", func_names.show(frame.in_a), frame.in_b);
        } else {
            let _ = write!(out, " a={} b={}", frame.in_a, frame.in_b);
        }
    } else if matches!(
        frame.opcode,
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
            | Opcode::TaskJoin
    ) {
        let _ = write!(
            out,
            " a={} b={}",
            format_compact_ref_or_raw(fn_start, total_nodes, frame.in_a, labels),
            frame.in_b,
        );
    } else if matches!(frame.opcode, Opcode::Else | Opcode::End) {
        let a_str = if frame.in_b == 0 {
            frame.in_a.to_string()
        } else {
            format_compact_ref_or_raw(fn_start, total_nodes, frame.in_a, labels)
        };
        let _ = write!(out, " a={a_str} b={}", frame.in_b);
    } else {
        let _ = write!(
            out,
            " a={} b={}",
            format_compact_ref_or_raw(fn_start, total_nodes, frame.in_a, labels),
            format_compact_ref_or_raw(fn_start, total_nodes, frame.in_b, labels),
        );
    }
}

/// Decompiles a binary [`RulProgram`] into lossless Compact `.rul` shorthand text.
///
/// Re-assembling the returned text via [`assemble_rul`] reproduces the exact same `NodeFrame`,
/// `ProofEntry`, and binary `.rl` image byte-for-byte (`to_rl_bytes()` and `compute_graph_hash()`),
/// while reducing character and token footprint by >= 55-75% on structured programs.
#[must_use]
pub fn program_to_compact_rul(program: &RulProgram) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "cap {:#x}", program.capability_mask);

    let default_schedule = pick_default_schedule(&program.nodes);
    let builtin_default = ScheduleHint {
        fusion_group: 1,
        policy: ExecPolicy::SimdStream,
    };
    if default_schedule != builtin_default {
        let _ = writeln!(
            out,
            "default fg={} pol={}",
            default_schedule.fusion_group,
            format_policy(default_schedule.policy)
        );
    }

    for arena in &program.arenas {
        let _ = write!(out, "arena {} len={}", arena.arena_id, arena.element_count);
        if arena.type_lane != TypeLane::F64X8 {
            let _ = write!(out, " lane={}", format_type_lane(arena.type_lane));
        }
        if arena.mutable {
            out.push_str(" mut=true");
        }
        if arena.alignment != 64 {
            let _ = write!(out, " align={}", arena.alignment);
        }
        if arena.initial_version != 1 {
            let _ = write!(out, " ver={}", arena.initial_version);
        }
        out.push('\n');
    }

    let contiguous_const = const_data_is_contiguous_partition(program);
    if !program.const_data.is_empty() && !contiguous_const {
        let _ = writeln!(
            out,
            "const_data hex \"{}\"",
            encode_hex(&program.const_data)
        );
    }
    let func_names = FuncNames::from_program(program);
    if !program.link_meta.is_empty() {
        let emitted_structured = structured_link_meta(&program.link_meta)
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
                        func_names.show(u32::from(exp.func_id)),
                        exp.sym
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

    let mut chan_is_scalar = [false; MAX_CHAN_SLOTS];
    let mut func_sig_params: HashMap<u16, Vec<ElemType>> = HashMap::new();
    for proof in &program.proofs {
        if let Some(info) = proof.decode_chan_decl() {
            if let Some(slot_flag) = chan_is_scalar.get_mut(usize::from(info.slot)) {
                *slot_flag = info.kind == ChanKind::Scalar;
            }
        }
        if let Some(sig) = proof.decode_func_sig() {
            let mut params = Vec::with_capacity(usize::from(sig.arity));
            for p_idx in 0..usize::from(sig.arity) {
                if let Some(&el) = sig.params.get(p_idx) {
                    params.push(el);
                }
            }
            func_sig_params.insert(sig.func_id, params);
        }
    }

    let mut p_idx = 0usize;
    while p_idx < program.proofs.len() {
        let Some(proof) = program.proofs.get(p_idx) else {
            break;
        };
        if contiguous_const {
            match proof.rule_kind {
                ProofRuleKind::ConstDataSeg => {
                    let lo = proof.bound_lo as usize;
                    let hi = lo.saturating_add(proof.bound_hi as usize);
                    if let Some(slice) = program.const_data.get(lo..hi) {
                        if is_printable_rul_string(slice) {
                            let _ = writeln!(
                                out,
                                "data seg {} \"{}\"",
                                proof.target_arena,
                                escape_rul_string(slice)
                            );
                        } else {
                            let _ = writeln!(
                                out,
                                "data seg {} hex \"{}\"",
                                proof.target_arena,
                                encode_hex(slice)
                            );
                        }
                        p_idx += 1;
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
                        p_idx += 1;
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
                            let _ = write!(funcs, "{}", func_names.show(fid));
                        }
                        let _ = writeln!(out, "call_table {} funcs={funcs}", proof.target_arena);
                        p_idx += 1;
                        continue;
                    }
                }
                _ => {}
            }
        }

        if proof.rule_kind == ProofRuleKind::FuncRegionEffect {
            if let Some(eff) = proof.decode_func_region_effect() {
                let pre_s = format_region_state(eff.pre);
                let post_s = format_region_state(eff.post);
                if let Some(first_slot) = eff.slot {
                    let mut slots = vec![u32::from(first_slot)];
                    let mut next_idx = p_idx + 1;
                    while let Some(next_p) = program.proofs.get(next_idx) {
                        if next_p.rule_kind != ProofRuleKind::FuncRegionEffect {
                            break;
                        }
                        let Some(next_eff) = next_p.decode_func_region_effect() else {
                            break;
                        };
                        let Some(next_slot) = next_eff.slot else {
                            break;
                        };
                        if next_eff.func_id == eff.func_id
                            && next_eff.pre == eff.pre
                            && next_eff.post == eff.post
                        {
                            slots.push(u32::from(next_slot));
                            next_idx += 1;
                        } else {
                            break;
                        }
                    }
                    if slots.len() == 1 {
                        let _ = writeln!(
                            out,
                            "func_region_effect func={} slot={first_slot} pre={pre_s} post={post_s}",
                            func_names.show(u32::from(eff.func_id))
                        );
                    } else {
                        let slots_s = format_compact_slot_list(&slots);
                        let _ = writeln!(
                            out,
                            "func_region_effect func={} slots={slots_s} pre={pre_s} post={post_s}",
                            func_names.show(u32::from(eff.func_id))
                        );
                    }
                    p_idx = next_idx;
                    continue;
                }
                let _ = writeln!(
                    out,
                    "func_region_effect func={} slot=none pre={pre_s} post={post_s}",
                    func_names.show(u32::from(eff.func_id))
                );
                p_idx += 1;
                continue;
            }
            let _ = writeln!(
                out,
                "proof {} rule=func_region_effect target={} lo={} hi={} witness={}",
                p_idx + 1,
                proof.target_arena,
                proof.bound_lo,
                proof.bound_hi,
                proof.witness_node,
            );
            p_idx += 1;
            continue;
        }

        if proof.rule_kind == ProofRuleKind::ChanDecl {
            if let Some(info) = proof.decode_chan_decl() {
                if info.kind == ChanKind::Scalar
                    && info.elem == ElemType::I64
                    && info.region_max_len == 0
                {
                    let _ = writeln!(out, "chan {} cap={} kind=i64", info.slot, info.capacity);
                    p_idx += 1;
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
                    p_idx += 1;
                    continue;
                }
            }
            let _ = writeln!(
                out,
                "proof {} rule=chan_decl target={} lo={} hi={} witness={}",
                p_idx + 1,
                proof.target_arena,
                proof.bound_lo,
                proof.bound_hi,
                proof.witness_node,
            );
            p_idx += 1;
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
        let target_s = proof_target_text(proof, &func_names);
        let _ = writeln!(
            out,
            "proof {} rule={} target={target_s} lo={} hi={hi_str} witness={witness_str}",
            p_idx + 1,
            rule_str,
            proof.bound_lo,
        );
        p_idx += 1;
    }

    let total_nodes = program.nodes.len();
    let mut node_func_start: Vec<Option<u32>> = vec![None; total_nodes];
    let mut expected_local_lane_at: Vec<Option<TypeLane>> = vec![None; total_nodes];
    let mut use_count: Vec<u32> = vec![0; total_nodes];
    let mut pinned: Vec<bool> = vec![false; total_nodes];
    if let Some(p) = pinned.get_mut(program.output_node as usize) {
        *p = true;
    }

    // Pass 1: track function scopes, inferred local slot lanes, and per-node SSA use counts.
    let mut current_func_start: Option<u32> = None;
    let mut ctrl_depth: usize = 0;
    let mut local_slot_lanes: [Option<TypeLane>; MAX_LOCAL_SLOTS] = [None; MAX_LOCAL_SLOTS];

    for (idx, frame) in program.nodes.iter().enumerate() {
        if frame.opcode == Opcode::Func && ctrl_depth == 0 {
            current_func_start = Some(u32::try_from(idx).unwrap_or(0));
            ctrl_depth = 1;
            local_slot_lanes = [None; MAX_LOCAL_SLOTS];
            if let Ok(fid) = u16::try_from(frame.in_a) {
                if let Some(params) = func_sig_params.get(&fid) {
                    for (slot_i, &elem) in params.iter().enumerate() {
                        if let Some(dst) = local_slot_lanes.get_mut(slot_i) {
                            *dst = Some(TypeLane {
                                elem,
                                width: SimdWidth::Scalar,
                            });
                        }
                    }
                }
            }
        } else if current_func_start.is_some()
            && matches!(
                frame.opcode,
                Opcode::Func | Opcode::Block | Opcode::Loop | Opcode::If
            )
        {
            ctrl_depth = ctrl_depth.saturating_add(1);
        }

        if let Some(dst) = node_func_start.get_mut(idx) {
            *dst = current_func_start;
        }
        if frame.opcode == Opcode::LocalGet {
            let expected = local_slot_lanes
                .get(frame.in_a as usize)
                .copied()
                .flatten()
                .unwrap_or(I64_SCALAR_LANE);
            if let Some(dst) = expected_local_lane_at.get_mut(idx) {
                *dst = Some(expected);
            }
        }
        count_frame_ssa_uses(
            program,
            idx,
            current_func_start,
            &chan_is_scalar,
            &mut use_count,
            &mut pinned,
        );
        if frame.opcode == Opcode::LocalSet {
            if let Some(dst) = local_slot_lanes.get_mut(frame.in_a as usize) {
                *dst = Some(frame.type_lane);
            }
        }

        if frame.opcode == Opcode::End && current_func_start.is_some() {
            ctrl_depth = ctrl_depth.saturating_sub(1);
            if ctrl_depth == 0 {
                current_func_start = None;
                local_slot_lanes = [None; MAX_LOCAL_SLOTS];
            }
        }
    }

    // Pass 2: backward topological folding & inlining pass.
    let decompile_ctx = CompactDecompileCtx {
        program,
        default_schedule,
        node_func_start: &node_func_start,
        expected_local_lane_at: &expected_local_lane_at,
        chan_is_scalar: &chan_is_scalar,
        use_count: &use_count,
        pinned: &pinned,
        func_names: &func_names,
    };
    let mut consumed: Vec<bool> = vec![false; total_nodes];
    let mut expr_plans: Vec<Option<CompactExprPlan>> = (0..total_nodes).map(|_| None).collect();
    let mut stmt_plans: Vec<Option<CompactStmtPlan>> = (0..total_nodes).map(|_| None).collect();

    for idx in (0..total_nodes).rev() {
        if consumed.get(idx).copied().unwrap_or(false) {
            continue;
        }
        let Some(frame) = program.nodes.get(idx) else {
            continue;
        };
        let fn_start = node_func_start.get(idx).copied().flatten();
        let norm_sched = ScheduleHint {
            fusion_group: frame.schedule.fusion_group & 0x0F,
            policy: frame.schedule.policy,
        };

        // Check `%slot = ...` shorthand for LocalSet.
        if frame.opcode == Opcode::LocalSet
            && (frame.in_a as usize) < MAX_LOCAL_SLOTS
            && norm_sched == default_schedule
            && frame.proof_idx == 0
            && frame.token_op == TokenOp::PURE
            && !pinned.get(idx).copied().unwrap_or(true)
            && use_count.get(idx).copied().unwrap_or(0) == 0
        {
            if let Some(val_abs) = resolve_abs_node_ref(fn_start, frame.in_b, idx) {
                if Some(val_abs) == idx.checked_sub(1)
                    && !consumed.get(val_abs).copied().unwrap_or(true)
                    && !pinned.get(val_abs).copied().unwrap_or(true)
                    && use_count.get(val_abs).copied().unwrap_or(0) == 1
                    && node_func_start.get(val_abs).copied().flatten() == fn_start
                {
                    if let Some(prev) = program.nodes.get(val_abs) {
                        if let Some(inlined) =
                            check_inlineable_operand(&decompile_ctx, val_abs, idx, &consumed)
                        {
                            if prev.type_lane == frame.type_lane {
                                if let Some(flag) = consumed.get_mut(val_abs) {
                                    *flag = true;
                                }
                                let plan = match inlined {
                                    CompactArg::Imm(v) => CompactStmtPlan::LocalSetImm {
                                        slot: frame.in_a,
                                        val: v,
                                    },
                                    CompactArg::Local(src_slot) => CompactStmtPlan::LocalSetLocal {
                                        slot: frame.in_a,
                                        src_slot,
                                    },
                                    CompactArg::Ref(r) => CompactStmtPlan::LocalSetRef {
                                        slot: frame.in_a,
                                        val_abs: r,
                                    },
                                };
                                if let Some(dst) = stmt_plans.get_mut(idx) {
                                    *dst = Some(plan);
                                }
                                continue;
                            }
                        } else if prev.type_lane == frame.type_lane
                            && is_foldable_into_local_set(prev.opcode)
                        {
                            let expr_plan =
                                plan_compact_expr_node(&decompile_ctx, val_abs, &mut consumed);
                            if !matches!(expr_plan, CompactExprPlan::Canonical) {
                                if let Some(flag) = consumed.get_mut(val_abs) {
                                    *flag = true;
                                }
                                if let Some(dst) = expr_plans.get_mut(val_abs) {
                                    *dst = Some(expr_plan);
                                }
                                if let Some(dst) = stmt_plans.get_mut(idx) {
                                    *dst = Some(CompactStmtPlan::LocalSetExpr {
                                        slot: frame.in_a,
                                        expr_idx: val_abs,
                                    });
                                }
                                continue;
                            }
                        }
                    }
                }
                if program
                    .nodes
                    .get(val_abs)
                    .is_some_and(|vf| vf.type_lane == frame.type_lane)
                {
                    if let Some(dst) = stmt_plans.get_mut(idx) {
                        *dst = Some(CompactStmtPlan::LocalSetRef {
                            slot: frame.in_a,
                            val_abs,
                        });
                    }
                    continue;
                }
            }
        }

        let expr_plan = plan_compact_expr_node(&decompile_ctx, idx, &mut consumed);
        if let Some(dst) = stmt_plans.get_mut(idx) {
            *dst = Some(CompactStmtPlan::Normal(expr_plan));
        }
    }

    // Pass 3: assign compact per-scope labels and emit lines forward.
    let mut labels: Vec<Option<String>> = vec![None; total_nodes];
    let mut next_global_lbl: u32 = 0;
    let mut next_func_lbl: u32 = 0;
    let mut prev_fn_start: Option<u32> = None;

    for (idx, frame) in program.nodes.iter().enumerate() {
        let fn_start = node_func_start.get(idx).copied().flatten();
        if fn_start != prev_fn_start {
            next_func_lbl = 0;
            prev_fn_start = fn_start;
        }
        if consumed.get(idx).copied().unwrap_or(false) {
            continue;
        }
        let needs_label = use_count.get(idx).copied().unwrap_or(0) > 0
            || pinned.get(idx).copied().unwrap_or(false);
        if needs_label {
            let lbl = if idx == program.output_node as usize && frame.opcode == Opcode::Func {
                format!("$f{}", frame.in_a)
            } else if fn_start.is_some() && frame.opcode != Opcode::Func {
                let id = next_func_lbl;
                next_func_lbl = next_func_lbl.saturating_add(1);
                format!("${id}")
            } else {
                let id = next_global_lbl;
                next_global_lbl = next_global_lbl.saturating_add(1);
                format!("${id}")
            };
            if let Some(dst) = labels.get_mut(idx) {
                *dst = Some(lbl);
            }
        }
    }

    for idx in 0..total_nodes {
        if consumed.get(idx).copied().unwrap_or(false) {
            continue;
        }
        let Some(plan) = stmt_plans.get(idx).and_then(Option::as_ref) else {
            continue;
        };
        match plan {
            CompactStmtPlan::LocalSetImm { slot, val } => {
                let _ = writeln!(out, "%{slot} = {val}");
            }
            CompactStmtPlan::LocalSetLocal { slot, src_slot } => {
                let _ = writeln!(out, "%{slot} = %{src_slot}");
            }
            CompactStmtPlan::LocalSetRef { slot, val_abs } => {
                let lbl = labels
                    .get(*val_abs)
                    .and_then(Option::as_deref)
                    .unwrap_or("$0");
                let _ = writeln!(out, "%{slot} = {lbl}");
            }
            CompactStmtPlan::LocalSetExpr { slot, expr_idx } => {
                let _ = write!(out, "%{slot} = ");
                if let Some(expr_plan) = expr_plans.get(*expr_idx).and_then(Option::as_ref) {
                    write_compact_expr_rhs(&mut out, &decompile_ctx, *expr_idx, expr_plan, &labels);
                }
                out.push('\n');
            }
            CompactStmtPlan::Normal(expr_plan) => {
                if let Some(lbl) = labels.get(idx).and_then(Option::as_deref) {
                    let _ = write!(out, "{lbl} = ");
                }
                write_compact_expr_rhs(&mut out, &decompile_ctx, idx, expr_plan, &labels);
                out.push('\n');
            }
        }
    }

    let out_idx = program.output_node as usize;
    let output_in_func_body = node_func_start.get(out_idx).copied().flatten().is_some()
        && program
            .nodes
            .get(out_idx)
            .is_some_and(|f| f.opcode != Opcode::Func);
    if output_in_func_body {
        let _ = writeln!(out, "output {}", program.output_node);
    } else if let Some(lbl) = labels.get(out_idx).and_then(Option::as_deref) {
        let _ = writeln!(out, "output {lbl}");
    } else {
        let _ = writeln!(out, "output {}", program.output_node);
    }

    out
}

const MAX_LOCAL_SLOTS: usize = 64;

const I64_SCALAR_LANE: TypeLane = TypeLane {
    elem: ElemType::I64,
    width: SimdWidth::Scalar,
};

const MASK_SCALAR_LANE: TypeLane = TypeLane {
    elem: ElemType::BoolMask,
    width: SimdWidth::Scalar,
};

const fn default_type_lane_for_opcode(opcode: Opcode) -> TypeLane {
    match opcode {
        Opcode::CmpGt
        | Opcode::CmpLt
        | Opcode::CmpLtU
        | Opcode::CmpEq
        | Opcode::MaskAnd
        | Opcode::MaskOr
        | Opcode::MaskNot => MASK_SCALAR_LANE,
        Opcode::ConstF64 => TypeLane::F64_SCALAR,
        _ => I64_SCALAR_LANE,
    }
}

fn default_token_op_for_opcode(opcode: Opcode, in_a: u32) -> TokenOp {
    let arena_u16 = u16::try_from(in_a).unwrap_or(0);
    match opcode {
        Opcode::ArenaInput => TokenOp::read_lease(arena_u16, 1),
        Opcode::ArenaMutate => TokenOp::affine_consume(arena_u16, 1),
        _ => TokenOp::PURE,
    }
}

struct ActiveDataSegBuilder {
    seg_id: u16,
    start_line: usize,
    bytes: Vec<u8>,
    seen_entries: HashSet<String>,
}

struct AssembleState {
    nodes: Vec<NodeFrame>,
    node_lines: Option<Vec<usize>>,
    current_line: usize,
    global_symbols: HashMap<String, u32>,
    func_symbols: HashMap<String, u32>,
    seg_symbols: HashMap<String, u16>,
    func_name_to_id: HashMap<String, u16>,
    func_sig_params: HashMap<u16, Vec<ElemType>>,
    const_symbols: HashMap<String, i64>,
    local_aliases: HashMap<String, u32>,
    local_slot_lanes: [Option<TypeLane>; MAX_LOCAL_SLOTS],
    chan_is_scalar: [bool; MAX_CHAN_SLOTS],
    default_schedule: ScheduleHint,
    current_func_start: Option<u32>,
    ctrl_depth: usize,
}

impl AssembleState {
    fn new(track_lines: bool) -> Self {
        Self {
            nodes: Vec::new(),
            node_lines: if track_lines { Some(Vec::new()) } else { None },
            current_line: 0,
            global_symbols: HashMap::new(),
            func_symbols: HashMap::new(),
            seg_symbols: HashMap::new(),
            func_name_to_id: HashMap::new(),
            func_sig_params: HashMap::new(),
            const_symbols: HashMap::new(),
            local_aliases: HashMap::new(),
            local_slot_lanes: [None; MAX_LOCAL_SLOTS],
            chan_is_scalar: [false; MAX_CHAN_SLOTS],
            default_schedule: ScheduleHint {
                fusion_group: 1,
                policy: ExecPolicy::SimdStream,
            },
            current_func_start: None,
            ctrl_depth: 0,
        }
    }

    fn active_symbols(&self) -> &HashMap<String, u32> {
        if self.current_func_start.is_some() {
            &self.func_symbols
        } else {
            &self.global_symbols
        }
    }

    fn push_synthetic_frame(&mut self, frame: NodeFrame) -> u32 {
        let abs_idx = u32::try_from(self.nodes.len()).unwrap_or(0);
        self.nodes.push(frame);
        if let Some(ref mut lines) = self.node_lines {
            lines.push(self.current_line);
        }
        if let Some(fn_start) = self.current_func_start {
            abs_idx.saturating_sub(fn_start)
        } else {
            abs_idx
        }
    }

    fn lookup_node_lane(&self, node_ref: u32) -> Option<TypeLane> {
        let abs = if let Some(fn_start) = self.current_func_start {
            fn_start.checked_add(node_ref)? as usize
        } else {
            node_ref as usize
        };
        self.nodes.get(abs).map(|f| f.type_lane)
    }

    fn expected_local_lane(&self, slot: u32) -> TypeLane {
        self.local_slot_lanes
            .get(slot as usize)
            .copied()
            .flatten()
            .unwrap_or(I64_SCALAR_LANE)
    }

    fn record_proof_metadata(&mut self, proof: &ProofEntry) {
        if let Some(info) = proof.decode_chan_decl() {
            if let Some(slot_flag) = self.chan_is_scalar.get_mut(usize::from(info.slot)) {
                *slot_flag = info.kind == ChanKind::Scalar;
            }
        }
        if let Some(sig) = proof.decode_func_sig() {
            let mut params = Vec::with_capacity(usize::from(sig.arity));
            for i in 0..usize::from(sig.arity) {
                if let Some(&el) = sig.params.get(i) {
                    params.push(el);
                }
            }
            self.func_sig_params.insert(sig.func_id, params);
        }
    }
}

/// Assembles a flat `.rul` symbolic text source (canonical or Compact `.rul` shorthand)
/// directly into a binary [`RulProgram`] in a single $O(N)$ pass without invoking `rustc`.
///
/// # Errors
/// Returns [`RulError`] if any directive, opcode, type lane, or symbol reference is invalid.
pub fn assemble_rul(source: &str) -> Result<RulProgram, RulError> {
    assemble_rul_inner(source, false).map(|(prog, _)| prog)
}

/// Assembles a flat `.rul` symbolic text source and additionally records the 1-based source line
/// number corresponding to each emitted 128-bit [`NodeFrame`].
///
/// Intended for cold-path diagnostic snippet extraction without adding allocation overhead to
/// [`assemble_rul`].
///
/// # Errors
/// Returns [`RulError`] if any directive, opcode, type lane, or symbol reference is invalid.
pub fn assemble_rul_with_node_lines(source: &str) -> Result<(RulProgram, Vec<usize>), RulError> {
    assemble_rul_inner(source, true)
}

fn assemble_rul_inner(
    source: &str,
    track_lines: bool,
) -> Result<(RulProgram, Vec<usize>), RulError> {
    let mut capability_mask: u64 = 0;
    let mut arenas: Vec<ArenaDescriptor> = Vec::new();
    let mut proofs: Vec<ProofEntry> = Vec::new();
    let mut const_data: Vec<u8> = Vec::new();
    let mut link_meta: Vec<u8> = Vec::new();
    let mut link_entries: Vec<LinkSymbol> = Vec::new();
    let mut func_sym_ids: HashMap<(String, LinkDirection), u16> = HashMap::new();
    let mut has_raw_link_meta = false;
    let mut ffi_meta: Vec<u8> = Vec::new();
    let mut ffi_libs: Vec<String> = Vec::new();
    let mut ffi_lib_indices: HashMap<String, u16> = HashMap::new();
    let mut ffi_imports: Vec<FfiImport> = Vec::new();
    let mut has_raw_ffi_meta = false;
    let mut export_meta: Vec<u8> = Vec::new();
    let mut c_exports: Vec<ExportSymbol> = Vec::new();
    let mut has_raw_export_meta = false;
    let mut next_seg_id: u16 = 0;
    let mut declared_records: HashSet<String> = HashSet::new();
    let mut active_record: Option<ActiveRecordBuilder> = None;
    let mut active_data_seg: Option<ActiveDataSegBuilder> = None;
    let mut state = AssembleState::new(track_lines);
    let mut explicit_output: Option<String> = None;

    for (line_idx, raw_line) in source.lines().enumerate() {
        let line_no = line_idx + 1;
        state.current_line = line_no;
        let line = strip_rul_comment(raw_line).trim();
        if line.is_empty() {
            continue;
        }

        if let Some(mut rec) = active_record.take() {
            if let Some((before_close, after_close)) = line.split_once('}') {
                if !after_close.trim().is_empty() {
                    return Err(RulError::LineParse {
                        line: line_no,
                        message: format!(
                            "unexpected tokens after '}}' closing record '{}': '{}'",
                            rec.name,
                            after_close.trim()
                        ),
                    });
                }
                parse_record_fields_chunk(
                    line_no,
                    before_close,
                    &mut rec,
                    &mut state.const_symbols,
                )?;
                finalize_record_builder(
                    line_no,
                    rec,
                    &mut state.const_symbols,
                    &mut declared_records,
                )?;
            } else {
                parse_record_fields_chunk(line_no, line, &mut rec, &mut state.const_symbols)?;
                active_record = Some(rec);
            }
            continue;
        }

        if let Some(mut seg_builder) = active_data_seg.take() {
            let closed = parse_data_seg_entries_chunk(
                line_no,
                line,
                &mut seg_builder,
                &mut state.const_symbols,
                &declared_records,
            )?;
            if closed {
                let proof = finalize_data_seg_builder(line_no, seg_builder, &mut const_data)?;
                proofs.push(proof);
            } else {
                active_data_seg = Some(seg_builder);
            }
            continue;
        }

        let Some((directive, rest)) = split_first_token(line) else {
            continue;
        };

        match directive {
            "const" => {
                parse_const_line(line_no, line, &mut state.const_symbols, &declared_records)?;
            }
            "record" => {
                if let Some(rec) = parse_record_start_line(
                    line_no,
                    line,
                    &mut state.const_symbols,
                    &mut declared_records,
                )? {
                    active_record = Some(rec);
                }
            }
            "default" => {
                parse_default_schedule_line(line_no, rest, &mut state.default_schedule)?;
            }
            "local" => {
                parse_local_alias_line(
                    line_no,
                    rest,
                    &mut state.local_aliases,
                    &state.const_symbols,
                )?;
            }
            "cap" => {
                let Some((raw_val, _)) = split_first_token(rest) else {
                    return Err(RulError::LineParse {
                        line: line_no,
                        message: "missing capability mask value".to_owned(),
                    });
                };
                capability_mask = parse_cap_mask(raw_val).ok_or_else(|| RulError::LineParse {
                    line: line_no,
                    message: format!("invalid capability mask: {raw_val}"),
                })?;
            }
            "arena" => {
                let arena = parse_arena_line(line_no, rest.split_whitespace(), arenas.len())?;
                arenas.push(arena);
            }
            "data" => {
                match parse_data_seg_line_or_block(
                    line_no,
                    line,
                    &mut const_data,
                    &mut state.seg_symbols,
                    &mut next_seg_id,
                    &mut state.const_symbols,
                    &declared_records,
                )? {
                    DataSegParseResult::Complete(proof) => {
                        proofs.push(proof);
                    }
                    DataSegParseResult::OpenBlock(builder) => {
                        active_data_seg = Some(builder);
                    }
                }
            }
            "const_data" => {
                let bytes = parse_hex_section_line(line_no, line, "const_data")?;
                const_data.extend_from_slice(&bytes);
            }
            "link_meta" => {
                if !link_entries.is_empty() {
                    return Err(RulError::LineParse {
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
                    return Err(RulError::LineParse {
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
                let sym = parse_link_symbol_line(line_no, direction, rest.split_whitespace())?;
                if sym.kind == LinkSymbolKind::Func {
                    // A name bound to different ids by an export and an import would make
                    // name -> id resolution depend on line order. Same-direction duplicates are
                    // left to the verifier, which reports them with a dedicated diagnostic.
                    let key = (sym.name.clone(), sym.direction);
                    let opposite = match sym.direction {
                        LinkDirection::Export => LinkDirection::Import,
                        LinkDirection::Import => LinkDirection::Export,
                    };
                    if let Some(&other_id) = func_sym_ids.get(&(sym.name.clone(), opposite)) {
                        if other_id != sym.local_id {
                            return Err(RulError::LineParse {
                                line: line_no,
                                message: format!(
                                    "duplicate func symbol '{}' with conflicting local ids {} and {}",
                                    sym.name, other_id, sym.local_id
                                ),
                            });
                        }
                    }
                    func_sym_ids.entry(key).or_insert(sym.local_id);
                    state.func_name_to_id.insert(sym.name.clone(), sym.local_id);
                }
                link_entries.push(sym);
            }
            "ffi_meta" => {
                if !ffi_imports.is_empty() {
                    return Err(RulError::LineParse {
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
                    return Err(RulError::LineParse {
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
                    return Err(RulError::LineParse {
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
                    return Err(RulError::LineParse {
                        line: line_no,
                        message: "cannot mix c_export directives with raw export_meta directive"
                            .to_owned(),
                    });
                }
                parse_c_export_line(line_no, line, &state.func_name_to_id, &mut c_exports)?;
            }
            "br_table" => {
                let proof = parse_br_table_line(line_no, rest.split_whitespace(), &mut const_data)?;
                proofs.push(proof);
            }
            "call_table" => {
                let proof = parse_call_table_line(
                    line_no,
                    rest.split_whitespace(),
                    &state.func_name_to_id,
                    &mut const_data,
                )?;
                proofs.push(proof);
            }
            "chan" => {
                let proof =
                    parse_chan_line(line_no, rest.split_whitespace(), &state.const_symbols)?;
                state.record_proof_metadata(&proof);
                proofs.push(proof);
            }
            "proof" => {
                let entries = parse_proof_line(
                    line_no,
                    rest.split_whitespace(),
                    None,
                    &state.seg_symbols,
                    &state.func_name_to_id,
                    &state.const_symbols,
                )?;
                for proof in entries {
                    state.record_proof_metadata(&proof);
                    proofs.push(proof);
                }
            }
            "func_region_effect" => {
                let entries = parse_proof_line(
                    line_no,
                    rest.split_whitespace(),
                    Some(ProofRuleKind::FuncRegionEffect),
                    &state.seg_symbols,
                    &state.func_name_to_id,
                    &state.const_symbols,
                )?;
                for proof in entries {
                    state.record_proof_metadata(&proof);
                    proofs.push(proof);
                }
            }
            "node" => {
                parse_explicit_node_line(line_no, rest, &mut state)?;
            }
            "output" => {
                let Some((sym, _)) = split_first_token(rest) else {
                    return Err(RulError::LineParse {
                        line: line_no,
                        message: "missing output node symbol or index".to_owned(),
                    });
                };
                explicit_output = Some(sym.to_owned());
            }
            other if other.starts_with('$') || other == "_" => {
                let Some((eq, after_eq)) = split_first_token(rest) else {
                    return Err(RulError::LineParse {
                        line: line_no,
                        message: format!("expected '=' after '{other}'"),
                    });
                };
                if eq != "=" {
                    return Err(RulError::LineParse {
                        line: line_no,
                        message: format!("expected '=' after '{other}', got '{eq}'"),
                    });
                }
                let label = if other == "_" { None } else { Some(other) };
                parse_assigned_node_rhs(line_no, label, after_eq, &mut state)?;
            }
            other if other.starts_with('%') => {
                let Some((eq, after_eq)) = split_first_token(rest) else {
                    return Err(RulError::LineParse {
                        line: line_no,
                        message: format!("expected '=' after local target '{other}'"),
                    });
                };
                if eq != "=" {
                    return Err(RulError::LineParse {
                        line: line_no,
                        message: format!("expected '=' after local target '{other}', got '{eq}'"),
                    });
                }
                parse_local_set_shorthand(line_no, other, after_eq, &mut state)?;
            }
            other => {
                if let Some(opcode) = try_parse_opcode(other) {
                    let _ = parse_node_body(line_no, None, opcode, rest, &mut state)?;
                } else {
                    return Err(RulError::LineParse {
                        line: line_no,
                        message: format!("unknown directive '{other}'"),
                    });
                }
            }
        }
    }

    if let Some(unclosed) = active_record {
        return Err(RulError::LineParse {
            line: unclosed.start_line,
            message: format!("unclosed record '{}' block (missing '}}')", unclosed.name),
        });
    }

    if let Some(unclosed) = active_data_seg {
        return Err(RulError::LineParse {
            line: unclosed.start_line,
            message: format!("unclosed data seg {} block (missing '}}')", unclosed.seg_id),
        });
    }

    if state.nodes.is_empty() {
        return Err(RulError::EmptyProgram);
    }

    if !link_entries.is_empty() {
        link_meta = LinkMetadata {
            entries: link_entries,
        }
        .to_bytes()
        .map_err(|e| RulError::LineParse {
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
        .map_err(|e| RulError::LineParse {
            line: 0,
            message: e.to_string(),
        })?;
    }

    if !c_exports.is_empty() {
        export_meta = ExportMetadata { exports: c_exports }
            .to_bytes()
            .map_err(|e| RulError::LineParse {
                line: 0,
                message: e.to_string(),
            })?;
    }

    let output_node = if let Some(sym) = explicit_output {
        resolve_sym_or_u32(0, &sym, &state.global_symbols)?
    } else {
        u32::try_from(state.nodes.len().saturating_sub(1)).unwrap_or(0)
    };

    Ok((
        RulProgram {
            capability_mask,
            arenas,
            proofs,
            nodes: state.nodes,
            output_node,
            const_data,
            link_meta,
            ffi_meta,
            export_meta,
        },
        state.node_lines.unwrap_or_default(),
    ))
}

fn parse_default_schedule_line(
    line_no: usize,
    rest: &str,
    default_schedule: &mut ScheduleHint,
) -> Result<(), RulError> {
    let mut saw_any = false;
    for kv in rest.split_whitespace() {
        let Some((k, v)) = kv.split_once('=') else {
            return Err(RulError::LineParse {
                line: line_no,
                message: format!("expected key=value in default directive, got '{kv}'"),
            });
        };
        saw_any = true;
        match k {
            "fg" => {
                let fg = v.parse::<u8>().map_err(|_e| RulError::LineParse {
                    line: line_no,
                    message: format!("invalid default fusion_group '{v}'"),
                })?;
                default_schedule.fusion_group = fg & 0x0F;
            }
            "pol" => {
                default_schedule.policy = parse_policy(line_no, v)?;
            }
            _ => {
                return Err(RulError::LineParse {
                    line: line_no,
                    message: format!("unknown default attribute '{k}' (expected fg= or pol=)"),
                });
            }
        }
    }
    if !saw_any {
        return Err(RulError::LineParse {
            line: line_no,
            message: "default directive requires at least one of fg=<u8> or pol=<policy>"
                .to_owned(),
        });
    }
    Ok(())
}

fn parse_local_alias_line(
    line_no: usize,
    rest: &str,
    local_aliases: &mut HashMap<String, u32>,
    const_symbols: &HashMap<String, i64>,
) -> Result<(), RulError> {
    let Some((lhs, rhs)) = rest.split_once('=') else {
        return Err(RulError::LineParse {
            line: line_no,
            message: "local directive requires '=' (expected 'local %name = <slot>')".to_owned(),
        });
    };
    let raw_name = lhs.trim();
    let Some(name) = raw_name.strip_prefix('%') else {
        return Err(RulError::LineParse {
            line: line_no,
            message: format!("local alias must start with '%', got '{raw_name}'"),
        });
    };
    if !is_valid_rul_ident(name) {
        return Err(RulError::LineParse {
            line: line_no,
            message: format!("invalid local alias identifier '%{name}'"),
        });
    }
    if local_aliases.contains_key(name) {
        return Err(RulError::LineParse {
            line: line_no,
            message: format!("duplicate local alias '%{name}' in current function scope"),
        });
    }
    let slot_expr = rhs.trim();
    if slot_expr.is_empty() {
        return Err(RulError::LineParse {
            line: line_no,
            message: format!("local alias '%{name}' requires a slot index 0..63"),
        });
    }
    let slot = if let Some(num) = parse_u64_auto(slot_expr) {
        u32::try_from(num).map_err(|_e| RulError::LineParse {
            line: line_no,
            message: format!("invalid local slot '{slot_expr}'"),
        })?
    } else {
        eval_const_expr_u32(line_no, slot_expr, const_symbols, "local slot")?
    };
    if (slot as usize) >= MAX_LOCAL_SLOTS {
        return Err(RulError::LineParse {
            line: line_no,
            message: format!("local slot {slot} out of bounds (must be 0..63)"),
        });
    }
    local_aliases.insert(name.to_owned(), slot);
    Ok(())
}

fn resolve_local_slot(
    line_no: usize,
    raw: &str,
    local_aliases: &HashMap<String, u32>,
) -> Result<u32, RulError> {
    let Some(body) = raw.strip_prefix('%') else {
        return Err(RulError::LineParse {
            line: line_no,
            message: format!("expected '%<slot_or_name>', got '{raw}'"),
        });
    };
    if body.is_empty() {
        return Err(RulError::LineParse {
            line: line_no,
            message: "empty local slot reference '%'".to_owned(),
        });
    }
    if body.bytes().all(|b| b.is_ascii_digit()) {
        let slot = body.parse::<u32>().map_err(|_e| RulError::LineParse {
            line: line_no,
            message: format!("invalid numeric local slot '{raw}'"),
        })?;
        if (slot as usize) >= MAX_LOCAL_SLOTS {
            return Err(RulError::LineParse {
                line: line_no,
                message: format!("local slot {slot} out of bounds (must be 0..63)"),
            });
        }
        return Ok(slot);
    }
    local_aliases
        .get(body)
        .copied()
        .ok_or_else(|| RulError::LineParse {
            line: line_no,
            message: format!("unknown local alias '{raw}'"),
        })
}

fn parse_arena_line<'a>(
    line_no: usize,
    mut parts: impl Iterator<Item = &'a str>,
    default_id: usize,
) -> Result<ArenaDescriptor, RulError> {
    let id_token = parts.next().ok_or_else(|| RulError::LineParse {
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
            return Err(RulError::LineParse {
                line: line_no,
                message: format!("expected key=value in arena directive, got '{kv}'"),
            });
        };
        match k {
            "len" => {
                element_count = Some(v.parse::<u32>().map_err(|_e| RulError::LineParse {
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
                        return Err(RulError::LineParse {
                            line: line_no,
                            message: format!("invalid arena mutability '{v}'"),
                        })
                    }
                };
            }
            "align" => {
                alignment = v.parse::<u16>().map_err(|_e| RulError::LineParse {
                    line: line_no,
                    message: format!("invalid arena alignment '{v}'"),
                })?;
            }
            "ver" => {
                initial_version = v.parse::<u16>().map_err(|_e| RulError::LineParse {
                    line: line_no,
                    message: format!("invalid arena initial version '{v}'"),
                })?;
            }
            _ => {
                return Err(RulError::LineParse {
                    line: line_no,
                    message: format!("unknown arena attribute '{k}'"),
                });
            }
        }
    }

    let len = element_count.ok_or_else(|| RulError::LineParse {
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

fn parse_region_state(line_no: usize, raw: &str) -> Result<u32, RulError> {
    if let Some(num) = parse_u64_auto(raw) {
        return u32::try_from(num).map_err(|_e| RulError::LineParse {
            line: line_no,
            message: format!("invalid region state '{raw}'"),
        });
    }
    match raw {
        "owned" | "Owned" => Ok(RegionState::Owned as u32),
        "leased" | "Leased" => Ok(RegionState::Leased as u32),
        "moved" | "Moved" => Ok(RegionState::Moved as u32),
        _ => Err(RulError::LineParse {
            line: line_no,
            message: format!("unknown region state '{raw}'"),
        }),
    }
}

fn parse_slot_list_spec(
    line_no: usize,
    raw: &str,
    const_symbols: &HashMap<String, i64>,
) -> Result<Vec<u32>, RulError> {
    let mut slots = Vec::new();
    for item_raw in raw.split(',') {
        let item = item_raw.trim();
        if item.is_empty() {
            return Err(RulError::LineParse {
                line: line_no,
                message: format!("empty slot entry in slots='{raw}'"),
            });
        }
        if item == "none" || item == "None" {
            slots.push(REGION_FOOTPRINT_NONE);
            continue;
        }
        if let Some((lo_s, hi_s)) = item.split_once("..=") {
            let lo = parse_slot_endpoint(line_no, lo_s.trim(), const_symbols)?;
            let hi = parse_slot_endpoint(line_no, hi_s.trim(), const_symbols)?;
            if lo > hi || (hi as usize) >= MAX_REGION_SLOTS {
                return Err(RulError::LineParse {
                    line: line_no,
                    message: format!(
                        "invalid inclusive slot range '{item}' (must satisfy 0 <= lo <= hi < {MAX_REGION_SLOTS})"
                    ),
                });
            }
            for s in lo..=hi {
                slots.push(s);
            }
            continue;
        }
        if let Some((lo_s, hi_s)) = item.split_once("..") {
            let lo = parse_slot_endpoint(line_no, lo_s.trim(), const_symbols)?;
            let hi = parse_slot_endpoint(line_no, hi_s.trim(), const_symbols)?;
            if lo >= hi || (hi as usize) > MAX_REGION_SLOTS {
                return Err(RulError::LineParse {
                    line: line_no,
                    message: format!(
                        "invalid exclusive slot range '{item}' (must satisfy 0 <= lo < hi <= {MAX_REGION_SLOTS})"
                    ),
                });
            }
            for s in lo..hi {
                slots.push(s);
            }
            continue;
        }
        let s = parse_slot_endpoint(line_no, item, const_symbols)?;
        slots.push(s);
    }
    if slots.is_empty() {
        return Err(RulError::LineParse {
            line: line_no,
            message: "func_region_effect slots= requires at least one slot".to_owned(),
        });
    }
    Ok(slots)
}

fn parse_slot_endpoint(
    line_no: usize,
    raw: &str,
    const_symbols: &HashMap<String, i64>,
) -> Result<u32, RulError> {
    if let Some(num) = parse_u64_auto(raw) {
        u32::try_from(num).map_err(|_e| RulError::LineParse {
            line: line_no,
            message: format!("invalid slot '{raw}'"),
        })
    } else {
        eval_const_expr_u32(line_no, raw, const_symbols, "slot")
    }
}

fn parse_proof_line<'a>(
    line_no: usize,
    mut parts: impl Iterator<Item = &'a str>,
    implicit_rule: Option<ProofRuleKind>,
    seg_symbols: &HashMap<String, u16>,
    func_name_to_id: &HashMap<String, u16>,
    const_symbols: &HashMap<String, i64>,
) -> Result<Vec<ProofEntry>, RulError> {
    let mut rule_kind = if let Some(rule) = implicit_rule {
        rule
    } else {
        let first_tok = parts.next().ok_or_else(|| RulError::LineParse {
            line: line_no,
            message: "missing proof index".to_owned(),
        })?;
        match first_tok {
            "func_region_effect" | "FuncRegionEffect" => ProofRuleKind::FuncRegionEffect,
            "func_proof_base" | "FuncProofBase" => ProofRuleKind::FuncProofBase,
            _ => ProofRuleKind::SliceBounds,
        }
    };
    let mut raw_target: Option<&str> = None;
    let mut bound_lo: u32 = 0;
    let mut saw_single_slot = false;
    let mut raw_slots: Option<&str> = None;
    let mut raw_hi: Option<&str> = None;
    let mut raw_witness: Option<&str> = None;

    for kv in parts {
        let Some((k, v)) = kv.split_once('=') else {
            return Err(RulError::LineParse {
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
                        return Err(RulError::LineParse {
                            line: line_no,
                            message: format!("unknown proof rule '{v}'"),
                        })
                    }
                };
            }
            "target" | "func" => {
                raw_target = Some(v);
            }
            "lo" | "slot" | "base" => {
                if k == "slot" {
                    saw_single_slot = true;
                }
                bound_lo = if v == "none" || v == "None" {
                    REGION_FOOTPRINT_NONE
                } else if let Some(num) = parse_u64_auto(v) {
                    u32::try_from(num).map_err(|_e| RulError::LineParse {
                        line: line_no,
                        message: format!("invalid bound_lo '{v}'"),
                    })?
                } else {
                    eval_const_expr_u32(line_no, v, const_symbols, "bound_lo")?
                };
            }
            "slots" => {
                raw_slots = Some(v);
            }
            "hi" | "pre" | "len" => {
                raw_hi = Some(v);
            }
            "witness" | "post" => {
                raw_witness = Some(v);
            }
            _ => {
                return Err(RulError::LineParse {
                    line: line_no,
                    message: format!("unknown proof attribute '{k}'"),
                });
            }
        }
    }

    let target_arena: u16 = match raw_target {
        None => 0,
        Some(v) => {
            if let Ok(num) = v.parse::<u16>() {
                num
            } else if matches!(
                rule_kind,
                ProofRuleKind::ConstDataSeg | ProofRuleKind::ConstDataInBounds
            ) {
                seg_symbols
                    .get(v)
                    .copied()
                    .ok_or_else(|| RulError::LineParse {
                        line: line_no,
                        message: format!("invalid target arena '{v}'"),
                    })?
            } else if matches!(
                rule_kind,
                ProofRuleKind::FuncSig
                    | ProofRuleKind::FuncRegionEffect
                    | ProofRuleKind::FuncProofBase
            ) {
                func_name_to_id
                    .get(v)
                    .copied()
                    .ok_or_else(|| RulError::LineParse {
                        line: line_no,
                        message: format!("invalid target arena '{v}'"),
                    })?
            } else {
                return Err(RulError::LineParse {
                    line: line_no,
                    message: format!("invalid target arena '{v}'"),
                });
            }
        }
    };

    if rule_kind == ProofRuleKind::FuncRegionEffect {
        if raw_slots.is_some() && saw_single_slot {
            return Err(RulError::LineParse {
                line: line_no,
                message: "func_region_effect cannot specify both slot= and slots=".to_owned(),
            });
        }
        let slot_list = if let Some(slots_spec) = raw_slots {
            parse_slot_list_spec(line_no, slots_spec, const_symbols)?
        } else {
            vec![bound_lo]
        };
        let mut out = Vec::with_capacity(slot_list.len());
        for slot in slot_list {
            let bound_hi = match raw_hi {
                Some(hi_str) => parse_region_state(line_no, hi_str)?,
                None if slot == REGION_FOOTPRINT_NONE => 0,
                None => {
                    return Err(RulError::LineParse {
                        line: line_no,
                        message: "func_region_effect requires pre=<owned|leased|moved>".to_owned(),
                    });
                }
            };
            let witness_node = match raw_witness {
                Some(w_str) => parse_region_state(line_no, w_str)?,
                None if slot == REGION_FOOTPRINT_NONE => 0,
                None => {
                    return Err(RulError::LineParse {
                        line: line_no,
                        message: "func_region_effect requires post=<owned|leased|moved>".to_owned(),
                    });
                }
            };
            out.push(ProofEntry {
                rule_kind,
                target_arena,
                bound_lo: slot,
                bound_hi,
                witness_node,
            });
        }
        return Ok(out);
    }

    if raw_slots.is_some() {
        return Err(RulError::LineParse {
            line: line_no,
            message: "slots= attribute is only valid on func_region_effect".to_owned(),
        });
    }

    let hi_str = raw_hi.ok_or_else(|| RulError::LineParse {
        line: line_no,
        message: "proof directive requires hi=<u32>".to_owned(),
    })?;
    let bound_hi = if let Some(num) = parse_u64_auto(hi_str) {
        u32::try_from(num).map_err(|_e| RulError::LineParse {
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
                    return Err(RulError::LineParse {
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
            u32::try_from(num).map_err(|_e| RulError::LineParse {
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
                    return Err(RulError::LineParse {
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
                    return Err(RulError::LineParse {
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

    Ok(vec![ProofEntry {
        rule_kind,
        target_arena,
        bound_lo,
        bound_hi,
        witness_node,
    }])
}

#[derive(Clone, Copy)]
enum OperandSource<'a> {
    Keyed(&'a str),
    Positional(&'a str),
}

impl<'a> OperandSource<'a> {
    const fn as_str(self) -> &'a str {
        match self {
            Self::Keyed(s) | Self::Positional(s) => s,
        }
    }
}

fn parse_explicit_node_line(
    line_no: usize,
    rest: &str,
    state: &mut AssembleState,
) -> Result<(), RulError> {
    let Some((label_tok, after_label)) = split_first_token(rest) else {
        return Err(RulError::LineParse {
            line: line_no,
            message: "missing node label".to_owned(),
        });
    };
    let Some((eq, after_eq)) = split_first_token(after_label) else {
        return Err(RulError::LineParse {
            line: line_no,
            message: "expected '=' after node label".to_owned(),
        });
    };
    if eq != "=" {
        return Err(RulError::LineParse {
            line: line_no,
            message: format!("expected '=' after '{label_tok}', got '{eq}'"),
        });
    }
    let label = if label_tok == "_" {
        None
    } else {
        Some(label_tok)
    };
    parse_assigned_node_rhs(line_no, label, after_eq, state)
}

fn parse_assigned_node_rhs(
    line_no: usize,
    label: Option<&str>,
    after_eq: &str,
    state: &mut AssembleState,
) -> Result<(), RulError> {
    let Some((op_tok, after_op)) = split_first_token(after_eq) else {
        return Err(RulError::LineParse {
            line: line_no,
            message: "missing opcode".to_owned(),
        });
    };
    let opcode = parse_opcode(line_no, op_tok)?;
    let _ = parse_node_body(line_no, label, opcode, after_op, state)?;
    Ok(())
}

fn parse_local_set_shorthand(
    line_no: usize,
    lhs_tok: &str,
    after_eq: &str,
    state: &mut AssembleState,
) -> Result<(), RulError> {
    let slot = resolve_local_slot(line_no, lhs_tok, &state.local_aliases)?;
    let rhs = after_eq.trim();
    if rhs.is_empty() {
        return Err(RulError::LineParse {
            line: line_no,
            message: format!("missing value expression after '{lhs_tok} ='"),
        });
    }
    let Some((first_tok, rest_rhs)) = split_first_token(rhs) else {
        return Err(RulError::LineParse {
            line: line_no,
            message: format!("missing value expression after '{lhs_tok} ='"),
        });
    };

    let (val_idx, lane) = if rest_rhs.is_empty() {
        if first_tok.starts_with('$') {
            let idx = resolve_sym_or_u32(line_no, first_tok, state.active_symbols())?;
            let lane = state.lookup_node_lane(idx).unwrap_or(I64_SCALAR_LANE);
            (idx, lane)
        } else if first_tok.starts_with('%') {
            let src_slot = resolve_local_slot(line_no, first_tok, &state.local_aliases)?;
            let lane = state.expected_local_lane(src_slot);
            let idx = state.push_synthetic_frame(NodeFrame {
                opcode: Opcode::LocalGet,
                type_lane: lane,
                schedule: state.default_schedule,
                proof_idx: 0,
                token_op: TokenOp::PURE,
                in_a: src_slot,
                in_b: 0,
            });
            (idx, lane)
        } else if let Some(opcode) = (!state.const_symbols.contains_key(first_tok))
            .then(|| try_parse_opcode(first_tok))
            .flatten()
        {
            parse_node_body(line_no, None, opcode, "", state)?
        } else {
            let val = if let Some(lit) = parse_i64_auto(first_tok) {
                lit
            } else {
                eval_const_expr(line_no, first_tok, &state.const_symbols)?
            };
            let idx = state.push_synthetic_frame(NodeFrame::const_i64(val, state.default_schedule));
            (idx, I64_SCALAR_LANE)
        }
    } else if let Some(explicit_lane) = (!first_tok.contains('=')
        && !(state.const_symbols.contains_key(first_tok)
            && match rest_rhs.as_bytes().first().copied() {
                Some(b'+' | b'-' | b'*' | b'/') => true,
                Some(b'%') => rest_rhs
                    .as_bytes()
                    .get(1)
                    .is_none_or(u8::is_ascii_whitespace),
                _ => false,
            }))
    .then(|| try_parse_type_lane(first_tok))
    .flatten()
    {
        let Some((val_tok, extra)) = split_first_token(rest_rhs) else {
            return Err(RulError::LineParse {
                line: line_no,
                message: format!("missing value after lane '{first_tok}' in '{lhs_tok} ='"),
            });
        };
        if !extra.is_empty() {
            return Err(RulError::LineParse {
                line: line_no,
                message: format!("unexpected trailing tokens '{extra}' in '{lhs_tok} ='"),
            });
        }
        let idx = resolve_value_operand(line_no, OperandSource::Positional(val_tok), state)?;
        (idx, explicit_lane)
    } else if let Some(opcode) = (!(state.const_symbols.contains_key(first_tok)
        && match rest_rhs.as_bytes().first().copied() {
            Some(b'+' | b'-' | b'*' | b'/') => true,
            Some(b'%') => rest_rhs
                .as_bytes()
                .get(1)
                .is_none_or(u8::is_ascii_whitespace),
            _ => false,
        }))
    .then(|| try_parse_opcode(first_tok))
    .flatten()
    {
        parse_node_body(line_no, None, opcode, rest_rhs, state)?
    } else {
        let val = eval_const_expr(line_no, rhs, &state.const_symbols)?;
        let idx = state.push_synthetic_frame(NodeFrame::const_i64(val, state.default_schedule));
        (idx, I64_SCALAR_LANE)
    };

    let frame = NodeFrame {
        opcode: Opcode::LocalSet,
        type_lane: lane,
        schedule: state.default_schedule,
        proof_idx: 0,
        token_op: TokenOp::PURE,
        in_a: slot,
        in_b: val_idx,
    };
    let _ = push_node_and_register(line_no, None, frame, state)?;
    Ok(())
}

fn resolve_value_operand(
    line_no: usize,
    src: OperandSource<'_>,
    state: &mut AssembleState,
) -> Result<u32, RulError> {
    match src {
        OperandSource::Positional(tok) => {
            if tok.starts_with('$') {
                return resolve_sym_or_u32(line_no, tok, state.active_symbols());
            }
            if tok.starts_with('%') {
                let slot = resolve_local_slot(line_no, tok, &state.local_aliases)?;
                let lane = state.expected_local_lane(slot);
                return Ok(state.push_synthetic_frame(NodeFrame {
                    opcode: Opcode::LocalGet,
                    type_lane: lane,
                    schedule: state.default_schedule,
                    proof_idx: 0,
                    token_op: TokenOp::PURE,
                    in_a: slot,
                    in_b: 0,
                }));
            }
            if let Some(val) = parse_i64_auto(tok) {
                return Ok(
                    state.push_synthetic_frame(NodeFrame::const_i64(val, state.default_schedule))
                );
            }
            if let Ok(val) = eval_const_expr(line_no, tok, &state.const_symbols) {
                return Ok(
                    state.push_synthetic_frame(NodeFrame::const_i64(val, state.default_schedule))
                );
            }
            Err(RulError::LineParse {
                line: line_no,
                message: format!("unknown node symbol or immediate '{tok}'"),
            })
        }
        OperandSource::Keyed(tok) => {
            if tok.starts_with('%') {
                let slot = resolve_local_slot(line_no, tok, &state.local_aliases)?;
                let lane = state.expected_local_lane(slot);
                return Ok(state.push_synthetic_frame(NodeFrame {
                    opcode: Opcode::LocalGet,
                    type_lane: lane,
                    schedule: state.default_schedule,
                    proof_idx: 0,
                    token_op: TokenOp::PURE,
                    in_a: slot,
                    in_b: 0,
                }));
            }
            if let Some(idx) = state.active_symbols().get(tok).copied() {
                return Ok(idx);
            }
            if let Ok(num) = tok.parse::<u32>() {
                return Ok(num);
            }
            if let Some(val) = parse_i64_auto(tok) {
                return Ok(
                    state.push_synthetic_frame(NodeFrame::const_i64(val, state.default_schedule))
                );
            }
            if let Ok(val) = eval_const_expr(line_no, tok, &state.const_symbols) {
                return Ok(
                    state.push_synthetic_frame(NodeFrame::const_i64(val, state.default_schedule))
                );
            }
            resolve_sym_or_u32(line_no, tok, state.active_symbols())
        }
    }
}

fn resolve_value_operand_u16(
    line_no: usize,
    src: OperandSource<'_>,
    state: &mut AssembleState,
) -> Result<u16, RulError> {
    let idx = resolve_value_operand(line_no, src, state)?;
    u16::try_from(idx).map_err(|_e| {
        RulError::Symbol(TranspileError::FmaOperandIndexOverflow {
            symbol: src.as_str().to_owned(),
            node_idx: idx,
        })
    })
}

fn resolve_opt_value_operand_u16(
    line_no: usize,
    opt: Option<OperandSource<'_>>,
    state: &mut AssembleState,
) -> Result<u16, RulError> {
    match opt {
        None => Ok(CALL_ARG_SENTINEL),
        Some(src) if src.as_str() == "none" => Ok(CALL_ARG_SENTINEL),
        Some(src) => resolve_value_operand_u16(line_no, src, state),
    }
}

fn resolve_func_id_operand(
    line_no: usize,
    raw: &str,
    state: &AssembleState,
) -> Result<u32, RulError> {
    if let Ok(num) = raw.parse::<u32>() {
        return Ok(num);
    }
    if let Some(&fid) = state.func_name_to_id.get(raw) {
        return Ok(u32::from(fid));
    }
    Err(RulError::LineParse {
        line: line_no,
        message: format!("expected numeric or symbolic func id, got '{raw}'"),
    })
}

fn resolve_imm_u16_operand(
    line_no: usize,
    raw: &str,
    desc: &str,
    state: &AssembleState,
) -> Result<u16, RulError> {
    if let Ok(num) = raw.parse::<u16>() {
        return Ok(num);
    }
    if let Ok(val) = eval_const_expr_u32(line_no, raw, &state.const_symbols, desc) {
        return u16::try_from(val).map_err(|_e| RulError::LineParse {
            line: line_no,
            message: format!("expected numeric {desc}, got '{raw}'"),
        });
    }
    Err(RulError::LineParse {
        line: line_no,
        message: format!("expected numeric {desc}, got '{raw}'"),
    })
}

fn resolve_imm_u32_operand(
    line_no: usize,
    raw: &str,
    attr: &str,
    state: &AssembleState,
) -> Result<u32, RulError> {
    if let Ok(num) = raw.parse::<u32>() {
        return Ok(num);
    }
    if let Ok(val) = eval_const_expr_u32(line_no, raw, &state.const_symbols, attr) {
        return Ok(val);
    }
    Err(RulError::LineParse {
        line: line_no,
        message: format!("expected numeric operand for {attr}, got '{raw}'"),
    })
}

fn resolve_sym_or_imm_u32(
    line_no: usize,
    raw: &str,
    attr: &str,
    state: &AssembleState,
) -> Result<u32, RulError> {
    if let Some(idx) = state.active_symbols().get(raw).copied() {
        return Ok(idx);
    }
    if let Ok(num) = raw.parse::<u32>() {
        return Ok(num);
    }
    if !raw.starts_with('$') {
        if let Ok(val) = eval_const_expr_u32(line_no, raw, &state.const_symbols, attr) {
            return Ok(val);
        }
    }
    resolve_sym_or_u32(line_no, raw, state.active_symbols())
}

fn split_call_parens(line_no: usize, s: &str) -> Result<Option<(&str, &str, &str)>, RulError> {
    let trimmed = s.trim_start();
    let Some(open_pos) = trimmed.find('(') else {
        return Ok(None);
    };
    if let Some(ws_pos) = trimmed.find(char::is_whitespace) {
        if ws_pos < open_pos {
            return Ok(None);
        }
    }
    let target = trimmed.get(..open_pos).unwrap_or("");
    if target.is_empty() || target.contains('=') {
        return Ok(None);
    }
    let bytes = trimmed.as_bytes();
    let mut depth = 0usize;
    let mut close_pos: Option<usize> = None;
    for (i, &b) in bytes.iter().enumerate().skip(open_pos) {
        if b == b'(' {
            depth += 1;
        } else if b == b')' {
            depth = depth.saturating_sub(1);
            if depth == 0 {
                close_pos = Some(i);
                break;
            }
        }
    }
    let Some(cp) = close_pos else {
        return Err(RulError::LineParse {
            line: line_no,
            message: format!("unclosed '(' in call argument list '{trimmed}'"),
        });
    };
    let args_inner = trimmed.get(open_pos + 1..cp).unwrap_or("");
    let tail = trimmed.get(cp + 1..).unwrap_or("");
    Ok(Some((target, args_inner, tail)))
}

fn split_top_level_csv(line_no: usize, csv: &str) -> Result<Vec<&str>, RulError> {
    let trimmed = csv.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    let bytes = trimmed.as_bytes();
    let mut depth = 0usize;
    let mut start = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        match b {
            b'(' => depth += 1,
            b')' => depth = depth.saturating_sub(1),
            b',' if depth == 0 => {
                let piece = trimmed.get(start..i).unwrap_or("").trim();
                if piece.is_empty() {
                    return Err(RulError::LineParse {
                        line: line_no,
                        message: format!("empty argument in call argument list '({csv})'"),
                    });
                }
                out.push(piece);
                start = i + 1;
            }
            _ => {}
        }
    }
    let last = trimmed.get(start..).unwrap_or("").trim();
    if last.is_empty() {
        return Err(RulError::LineParse {
            line: line_no,
            message: format!("trailing comma in call argument list '({csv})'"),
        });
    }
    out.push(last);
    Ok(out)
}

const fn max_positional_operands(opcode: Opcode) -> usize {
    match opcode {
        Opcode::Block
        | Opcode::Loop
        | Opcode::SysArgc
        | Opcode::ChanRecvVal
        | Opcode::TaskSelf
        | Opcode::SysCpuCount => 0,
        Opcode::ConstF64
        | Opcode::ConstI64
        | Opcode::ArenaInput
        | Opcode::LocalGet
        | Opcode::ConstDataLen
        | Opcode::Br
        | Opcode::RegionLen
        | Opcode::RegionFree
        | Opcode::RegionLease
        | Opcode::RegionEndLease
        | Opcode::RegionDrop
        | Opcode::Func
        | Opcode::ChanClose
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
        | Opcode::If
        | Opcode::Return
        | Opcode::SysClose
        | Opcode::SysClockGettime
        | Opcode::SysExit
        | Opcode::SysEpollCreate
        | Opcode::TaskJoin => 1,
        Opcode::Add
        | Opcode::Sub
        | Opcode::Mul
        | Opcode::Div
        | Opcode::Rem
        | Opcode::Min
        | Opcode::Max
        | Opcode::CmpGt
        | Opcode::CmpLt
        | Opcode::CmpLtU
        | Opcode::CmpEq
        | Opcode::SelectZero
        | Opcode::FilterCompact
        | Opcode::Gather
        | Opcode::MaskAnd
        | Opcode::MaskOr
        | Opcode::BitAnd
        | Opcode::BitOr
        | Opcode::BitXor
        | Opcode::Shl
        | Opcode::ShrU
        | Opcode::ShrS
        | Opcode::SysListen
        | Opcode::SysEventfd
        | Opcode::ArenaMutate
        | Opcode::LocalSet
        | Opcode::ConstDataLoad
        | Opcode::RegionNew
        | Opcode::RegionGrow
        | Opcode::RegionLoad
        | Opcode::RegionMove
        | Opcode::RegionColumn
        | Opcode::ChanSend
        | Opcode::ChanTrySend
        | Opcode::ChanRecv
        | Opcode::ChanTryRecv
        | Opcode::ChanBindEventfd
        | Opcode::BrIf
        | Opcode::BrTable
        | Opcode::SysOpenAt
        | Opcode::Else
        | Opcode::End => 2,
        Opcode::Fma
        | Opcode::RegionStore
        | Opcode::RegionColumnStore
        | Opcode::Call
        | Opcode::TaskSpawn
        | Opcode::SysSocket
        | Opcode::SysSetsockopt
        | Opcode::SysEpollCtl
        | Opcode::SysEpollWait => 3,
        Opcode::CallIndirect
        | Opcode::CallArg
        | Opcode::FfiBuf
        | Opcode::FfiCall
        | Opcode::SysArgv
        | Opcode::SysRead
        | Opcode::SysWrite
        | Opcode::SysBind
        | Opcode::SysConnect
        | Opcode::SysGetsockname
        | Opcode::SysSendTo
        | Opcode::SysRecvFrom
        | Opcode::SysAccept
        | Opcode::SysStat => 4,
    }
}

const fn opcode_accepts_const_pos0(opcode: Opcode) -> bool {
    !matches!(
        opcode,
        Opcode::ConstF64
            | Opcode::Block
            | Opcode::Loop
            | Opcode::Func
            | Opcode::Call
            | Opcode::TaskSpawn
            | Opcode::CallIndirect
            | Opcode::FfiCall
            | Opcode::ConstDataLen
            | Opcode::ConstDataLoad
            | Opcode::SysArgc
            | Opcode::SysCpuCount
            | Opcode::TaskSelf
            | Opcode::ChanRecvVal
    )
}

fn parse_node_body(
    line_no: usize,
    label: Option<&str>,
    opcode: Opcode,
    rest: &str,
    state: &mut AssembleState,
) -> Result<(u32, TypeLane), RulError> {
    let mut rem = rest.trim_start();
    let mut explicit_lane: Option<TypeLane> = None;

    if let Some((first_tok, after_first)) = split_first_token(rem) {
        if !first_tok.contains('=') && !first_tok.contains('(') {
            let has_keyed_operand_after = after_first.split_whitespace().any(|t| {
                matches!(
                    t.split_once('=').map(|(k, _)| k),
                    Some("const" | "const_i64" | "a" | "b" | "c" | "d" | "table" | "idx")
                )
            });
            let mut pos_after_count = 0usize;
            let mut first_pos_after: Option<&str> = None;
            for t in after_first.split_whitespace() {
                if !t.contains('=') {
                    if first_pos_after.is_none() {
                        first_pos_after = Some(t);
                    }
                    pos_after_count += 1;
                }
            }
            let has_positional_after = pos_after_count > 0;
            let suppress_lane_for_func =
                matches!(opcode, Opcode::Func | Opcode::Call | Opcode::TaskSpawn)
                    && state.func_name_to_id.contains_key(first_tok)
                    && !has_keyed_operand_after
                    && !has_positional_after;
            let else_end_const_ok = if matches!(opcode, Opcode::Else | Opcode::End)
                && pos_after_count == 1
            {
                first_pos_after
                    .is_some_and(|tok| resolve_imm_u32_operand(line_no, tok, "b=", state).is_ok())
            } else {
                true
            };
            let suppress_lane_for_const = !has_keyed_operand_after
                && state.const_symbols.contains_key(first_tok)
                && opcode_accepts_const_pos0(opcode)
                && 1usize.saturating_add(pos_after_count) <= max_positional_operands(opcode)
                && else_end_const_ok;
            if !suppress_lane_for_func && !suppress_lane_for_const {
                if let Some(tl) = try_parse_type_lane(first_tok) {
                    explicit_lane = Some(tl);
                    rem = after_first;
                }
            }
        }
    }

    let type_lane = explicit_lane.unwrap_or_else(|| default_type_lane_for_opcode(opcode));

    let mut fusion_group: u8 = state.default_schedule.fusion_group;
    let mut policy = state.default_schedule.policy;
    let mut proof_idx: u8 = 0;
    let mut explicit_token: Option<TokenOp> = None;

    // Handle multi-argument parenthesized Call / TaskSpawn shorthand:
    //   $r = Call [lane] [attrs...] my_mod::fn($a, $b, 64) [attrs...]
    if matches!(opcode, Opcode::Call | Opcode::TaskSpawn) {
        let mut scan = rem;
        let mut lead_fg = fusion_group;
        let mut lead_pol = policy;
        let mut lead_proof = proof_idx;
        let mut lead_tok = explicit_token;
        let mut parsed_leading_call_attr = true;
        while let Some((tok, after)) = split_first_token(scan) {
            if let Some((k, v)) = tok.split_once('=') {
                match k {
                    "fg" => {
                        lead_fg = v.parse::<u8>().map_err(|_e| RulError::LineParse {
                            line: line_no,
                            message: format!("invalid fusion_group '{v}'"),
                        })?;
                    }
                    "pol" => {
                        lead_pol = parse_policy(line_no, v)?;
                    }
                    "proof" => {
                        lead_proof = v.parse::<u8>().map_err(|_e| RulError::LineParse {
                            line: line_no,
                            message: format!("invalid proof_idx '{v}'"),
                        })?;
                    }
                    "tok" => {
                        lead_tok = Some(parse_token_op(line_no, v)?);
                    }
                    _ => {
                        parsed_leading_call_attr = false;
                        break;
                    }
                }
                scan = after;
            } else {
                break;
            }
        }
        if parsed_leading_call_attr {
            if let Some((target, args_inner, tail)) = split_call_parens(line_no, scan)? {
                fusion_group = lead_fg;
                policy = lead_pol;
                proof_idx = lead_proof;
                explicit_token = lead_tok;
                for kv in tail.split_whitespace() {
                    let Some((k, v)) = kv.split_once('=') else {
                        return Err(RulError::LineParse {
                            line: line_no,
                            message: format!(
                                "unexpected trailing token '{kv}' after call argument list"
                            ),
                        });
                    };
                    match k {
                        "fg" => {
                            fusion_group = v.parse::<u8>().map_err(|_e| RulError::LineParse {
                                line: line_no,
                                message: format!("invalid fusion_group '{v}'"),
                            })?;
                        }
                        "pol" => {
                            policy = parse_policy(line_no, v)?;
                        }
                        "proof" => {
                            proof_idx = v.parse::<u8>().map_err(|_e| RulError::LineParse {
                                line: line_no,
                                message: format!("invalid proof_idx '{v}'"),
                            })?;
                        }
                        "tok" => {
                            explicit_token = Some(parse_token_op(line_no, v)?);
                        }
                        _ => {
                            return Err(RulError::LineParse {
                                line: line_no,
                                message: format!("unknown node attribute '{k}'"),
                            });
                        }
                    }
                }
                let func_id = resolve_func_id_operand(line_no, target, state)?;
                let raw_args = split_top_level_csv(line_no, args_inner)?;
                if raw_args.len() > 4 {
                    return Err(RulError::LineParse {
                        line: line_no,
                        message: format!(
                            "{opcode:?} supports at most 4 arguments, got {}",
                            raw_args.len()
                        ),
                    });
                }
                let mut arg_nodes: Vec<u32> = Vec::with_capacity(raw_args.len());
                for arg_tok in raw_args {
                    let arg_idx =
                        resolve_value_operand(line_no, OperandSource::Positional(arg_tok), state)?;
                    arg_nodes.push(arg_idx);
                }
                if arg_nodes.len() >= 3 {
                    let a2 = arg_nodes.get(2).copied().unwrap_or(0);
                    let a3 = arg_nodes
                        .get(3)
                        .copied()
                        .unwrap_or_else(|| u32::from(CALL_ARG_SENTINEL));
                    let _ = state.push_synthetic_frame(NodeFrame {
                        opcode: Opcode::CallArg,
                        type_lane: I64_SCALAR_LANE,
                        schedule: state.default_schedule,
                        proof_idx: 0,
                        token_op: TokenOp::PURE,
                        in_a: a2,
                        in_b: a3,
                    });
                }
                let arg0_u16 = match arg_nodes.first().copied() {
                    None => CALL_ARG_SENTINEL,
                    Some(idx) => u16::try_from(idx).map_err(|_e| {
                        RulError::Symbol(TranspileError::FmaOperandIndexOverflow {
                            symbol: target.to_owned(),
                            node_idx: idx,
                        })
                    })?,
                };
                let arg1_u16 = match arg_nodes.get(1).copied() {
                    None => CALL_ARG_SENTINEL,
                    Some(idx) => u16::try_from(idx).map_err(|_e| {
                        RulError::Symbol(TranspileError::FmaOperandIndexOverflow {
                            symbol: target.to_owned(),
                            node_idx: idx,
                        })
                    })?,
                };
                let schedule = ScheduleHint {
                    fusion_group: fusion_group & 0x0F,
                    policy,
                };
                let frame = NodeFrame {
                    opcode,
                    type_lane,
                    schedule,
                    proof_idx,
                    token_op: explicit_token.unwrap_or(TokenOp::PURE),
                    in_a: func_id,
                    in_b: NodeFrame::encode_u16_pair(arg0_u16, arg1_u16),
                };
                let rel_idx = push_node_and_register(line_no, label, frame, state)?;
                return Ok((rel_idx, type_lane));
            }
        }
    }

    let mut const_val: Option<f64> = None;
    let mut const_i64_val: Option<i64> = None;
    let mut raw_a: Option<OperandSource<'_>> = None;
    let mut raw_b: Option<OperandSource<'_>> = None;
    let mut raw_c: Option<OperandSource<'_>> = None;
    let mut raw_d: Option<OperandSource<'_>> = None;
    let mut raw_table: Option<OperandSource<'_>> = None;
    let mut raw_idx: Option<OperandSource<'_>> = None;
    let mut positional: Vec<&str> = Vec::new();

    for tok in rem.split_whitespace() {
        if let Some((k, v)) = tok.split_once('=') {
            match k {
                "fg" => {
                    fusion_group = v.parse::<u8>().map_err(|_e| RulError::LineParse {
                        line: line_no,
                        message: format!("invalid fusion_group '{v}'"),
                    })?;
                }
                "pol" => {
                    policy = parse_policy(line_no, v)?;
                }
                "proof" => {
                    proof_idx = v.parse::<u8>().map_err(|_e| RulError::LineParse {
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
                            eval_const_expr(line_no, v, &state.const_symbols)?
                        });
                    } else {
                        const_val = Some(v.parse::<f64>().map_err(|_e| RulError::LineParse {
                            line: line_no,
                            message: format!("invalid f64 constant '{v}'"),
                        })?);
                    }
                }
                "const_i64" => {
                    const_i64_val = Some(if let Some(lit) = parse_i64_auto(v) {
                        lit
                    } else {
                        eval_const_expr(line_no, v, &state.const_symbols)?
                    });
                }
                "a" => {
                    raw_a = Some(OperandSource::Keyed(v));
                }
                "b" => {
                    raw_b = Some(OperandSource::Keyed(v));
                }
                "c" => {
                    raw_c = Some(OperandSource::Keyed(v));
                }
                "d" => {
                    raw_d = Some(OperandSource::Keyed(v));
                }
                "table" => {
                    raw_table = Some(OperandSource::Keyed(v));
                }
                "idx" => {
                    raw_idx = Some(OperandSource::Keyed(v));
                }
                _ => {
                    return Err(RulError::LineParse {
                        line: line_no,
                        message: format!("unknown node attribute '{k}'"),
                    });
                }
            }
        } else {
            positional.push(tok);
        }
    }

    if !positional.is_empty() {
        let has_keyed_operand = const_val.is_some()
            || const_i64_val.is_some()
            || raw_a.is_some()
            || raw_b.is_some()
            || raw_c.is_some()
            || raw_d.is_some()
            || raw_table.is_some()
            || raw_idx.is_some();
        if has_keyed_operand {
            if positional.len() == 1 && explicit_lane.is_none() {
                if let Some(&bad_lane) = positional.first() {
                    return Err(RulError::LineParse {
                        line: line_no,
                        message: format!("unknown type lane '{bad_lane}'"),
                    });
                }
            }
            return Err(RulError::LineParse {
                line: line_no,
                message: "cannot mix positional operands with keyed operand attributes".to_owned(),
            });
        }
        match opcode {
            Opcode::ConstF64 => {
                if positional.len() > 1 {
                    return Err(RulError::LineParse {
                        line: line_no,
                        message: "ConstF64 expects a single f64 literal operand".to_owned(),
                    });
                }
                if let Some(&v) = positional.first() {
                    const_val = Some(v.parse::<f64>().map_err(|_e| RulError::LineParse {
                        line: line_no,
                        message: format!("invalid f64 constant '{v}'"),
                    })?);
                }
            }
            Opcode::ConstI64 => {
                if positional.len() > 1 {
                    return Err(RulError::LineParse {
                        line: line_no,
                        message: "ConstI64 expects a single i64 literal or const operand"
                            .to_owned(),
                    });
                }
                if let Some(&v) = positional.first() {
                    const_i64_val = Some(if let Some(lit) = parse_i64_auto(v) {
                        lit
                    } else {
                        eval_const_expr(line_no, v, &state.const_symbols)?
                    });
                }
            }
            Opcode::CallIndirect => {
                if positional.len() > 4 {
                    return Err(RulError::LineParse {
                        line: line_no,
                        message: format!(
                            "CallIndirect accepts at most 4 positional operands, got {}",
                            positional.len()
                        ),
                    });
                }
                if let Some(&v) = positional.first() {
                    raw_table = Some(OperandSource::Positional(v));
                }
                if let Some(&v) = positional.get(1) {
                    raw_idx = Some(OperandSource::Positional(v));
                }
                if let Some(&v) = positional.get(2) {
                    raw_b = Some(OperandSource::Positional(v));
                }
                if let Some(&v) = positional.get(3) {
                    raw_c = Some(OperandSource::Positional(v));
                }
            }
            _ => {
                let max_pos = max_positional_operands(opcode);
                if positional.len() > max_pos {
                    return Err(RulError::LineParse {
                        line: line_no,
                        message: format!(
                            "{opcode:?} accepts at most {max_pos} positional operand(s), got {}",
                            positional.len()
                        ),
                    });
                }
                if let Some(&v) = positional.first() {
                    raw_a = Some(OperandSource::Positional(v));
                }
                if let Some(&v) = positional.get(1) {
                    raw_b = Some(OperandSource::Positional(v));
                }
                if let Some(&v) = positional.get(2) {
                    raw_c = Some(OperandSource::Positional(v));
                }
                if let Some(&v) = positional.get(3) {
                    raw_d = Some(OperandSource::Positional(v));
                }
            }
        }
    }

    let schedule = ScheduleHint {
        fusion_group: fusion_group & 0x0F,
        policy,
    };

    let frame = if opcode == Opcode::ConstF64 {
        let c = const_val.ok_or_else(|| RulError::LineParse {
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
        let c = const_i64_val.ok_or_else(|| RulError::LineParse {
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
        let (in_a, in_b) = resolve_node_operands(
            line_no, opcode, proof_idx, raw_a, raw_b, raw_c, raw_d, raw_table, raw_idx, state,
        )?;
        let token_op = explicit_token.unwrap_or_else(|| default_token_op_for_opcode(opcode, in_a));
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

    let rel_idx = push_node_and_register(line_no, label, frame, state)?;
    Ok((rel_idx, type_lane))
}

#[expect(
    clippy::too_many_arguments,
    reason = "single-pass operand resolver mapping a/b/c/d/table/idx left-to-right into NodeFrame (in_a, in_b)"
)]
fn resolve_node_operands(
    line_no: usize,
    opcode: Opcode,
    proof_idx: u8,
    raw_a: Option<OperandSource<'_>>,
    raw_b: Option<OperandSource<'_>>,
    raw_c: Option<OperandSource<'_>>,
    raw_d: Option<OperandSource<'_>>,
    raw_table: Option<OperandSource<'_>>,
    raw_idx: Option<OperandSource<'_>>,
    state: &mut AssembleState,
) -> Result<(u32, u32), RulError> {
    if opcode == Opcode::CallIndirect {
        let table_src = raw_table.or(raw_a).ok_or_else(|| RulError::LineParse {
            line: line_no,
            message: "CallIndirect requires table=<u16> and idx=<node>".to_owned(),
        })?;
        let idx_src = raw_idx.ok_or_else(|| RulError::LineParse {
            line: line_no,
            message: "CallIndirect requires table=<u16> and idx=<node>".to_owned(),
        })?;
        let table_id =
            resolve_imm_u16_operand(line_no, table_src.as_str(), "CallIndirect table id", state)?;
        let idx16 = resolve_value_operand_u16(line_no, idx_src, state)?;
        let arg0 = resolve_opt_value_operand_u16(line_no, raw_b, state)?;
        let arg1 = resolve_opt_value_operand_u16(line_no, raw_c, state)?;
        return Ok((
            NodeFrame::encode_u16_pair(table_id, idx16),
            NodeFrame::encode_u16_pair(arg0, arg1),
        ));
    }

    if opcode == Opcode::CallArg && proof_idx == 1 {
        let a16 = resolve_opt_value_operand_u16(line_no, raw_a, state)?;
        let b16 = resolve_opt_value_operand_u16(line_no, raw_b, state)?;
        let c16 = resolve_opt_value_operand_u16(line_no, raw_c, state)?;
        let d16 = resolve_opt_value_operand_u16(line_no, raw_d, state)?;
        return Ok((
            NodeFrame::encode_u16_pair(a16, b16),
            NodeFrame::encode_u16_pair(c16, d16),
        ));
    }

    if opcode == Opcode::CallArg && (raw_c.is_some() || raw_d.is_some()) {
        let a_src = raw_a.ok_or_else(|| RulError::LineParse {
            line: line_no,
            message: "packed CallArg requires a=, b=, and c=".to_owned(),
        })?;
        let b_src = raw_b.ok_or_else(|| RulError::LineParse {
            line: line_no,
            message: "packed CallArg requires a=, b=, and c=".to_owned(),
        })?;
        let a16 = if a_src.as_str() == "none" {
            CALL_ARG_SENTINEL
        } else if raw_d.is_some() {
            // SysOpenAt: a=$path_off is always a value operand.
            resolve_value_operand_u16(line_no, a_src, state)?
        } else {
            // SysStat ($path_off) or SysSendTo/SysRecvFrom (addr_slot): keep raw numeric u32 in Keyed form.
            resolve_value_operand_u16(line_no, OperandSource::Keyed(a_src.as_str()), state)?
        };
        let b16 = resolve_opt_value_operand_u16(line_no, Some(b_src), state)?;
        let in_b = if let Some(d_src) = raw_d {
            let c_src = raw_c.ok_or_else(|| RulError::LineParse {
                line: line_no,
                message: "CallArg with d= also requires c=".to_owned(),
            })?;
            let c16 = resolve_value_operand_u16(line_no, c_src, state)?;
            let d16 = resolve_value_operand_u16(line_no, d_src, state)?;
            NodeFrame::encode_u16_pair(c16, d16)
        } else if let Some(c_src) = raw_c {
            if c_src.as_str() == "none" {
                u32::from(CALL_ARG_SENTINEL)
            } else {
                resolve_value_operand(line_no, c_src, state)?
            }
        } else {
            u32::from(CALL_ARG_SENTINEL)
        };
        return Ok((NodeFrame::encode_u16_pair(a16, b16), in_b));
    }

    if opcode == Opcode::CallArg {
        let in_a = match raw_a {
            None => 0,
            Some(src) if src.as_str() == "none" => u32::from(CALL_ARG_SENTINEL),
            Some(src) => resolve_value_operand(line_no, src, state)?,
        };
        let in_b = match raw_b {
            None => u32::from(CALL_ARG_SENTINEL),
            Some(src) if src.as_str() == "none" => u32::from(CALL_ARG_SENTINEL),
            Some(src) => resolve_value_operand(line_no, src, state)?,
        };
        return Ok((in_a, in_b));
    }

    if matches!(
        opcode,
        Opcode::SysArgv
            | Opcode::SysRead
            | Opcode::SysWrite
            | Opcode::SysBind
            | Opcode::SysConnect
            | Opcode::SysGetsockname
            | Opcode::SysSendTo
            | Opcode::SysRecvFrom
    ) {
        let a_src = raw_a.ok_or_else(|| RulError::LineParse {
            line: line_no,
            message: format!("{opcode:?} requires a=, b=, c=, and d="),
        })?;
        let b_src = raw_b.ok_or_else(|| RulError::LineParse {
            line: line_no,
            message: format!("{opcode:?} requires a=, b=, c=, and d="),
        })?;
        let c_src = raw_c.ok_or_else(|| RulError::LineParse {
            line: line_no,
            message: format!("{opcode:?} requires a=, b=, c=, and d="),
        })?;
        let d_src = raw_d.ok_or_else(|| RulError::LineParse {
            line: line_no,
            message: format!("{opcode:?} requires a=, b=, c=, and d="),
        })?;
        let a16 = resolve_value_operand_u16(line_no, a_src, state)?;
        let slot16 = resolve_imm_u16_operand(line_no, b_src.as_str(), "region slot for b=", state)?;
        let c16 = resolve_value_operand_u16(line_no, c_src, state)?;
        let d16 = resolve_value_operand_u16(line_no, d_src, state)?;
        return Ok((
            NodeFrame::encode_u16_pair(a16, slot16),
            NodeFrame::encode_u16_pair(c16, d16),
        ));
    }

    if opcode == Opcode::SysEpollWait {
        let a_src = raw_a.ok_or_else(|| RulError::LineParse {
            line: line_no,
            message: "SysEpollWait requires a=, b=, and c=".to_owned(),
        })?;
        let b_src = raw_b.ok_or_else(|| RulError::LineParse {
            line: line_no,
            message: "SysEpollWait requires a=, b=, and c=".to_owned(),
        })?;
        let c_src = raw_c.ok_or_else(|| RulError::LineParse {
            line: line_no,
            message: "SysEpollWait requires a=, b=, and c=".to_owned(),
        })?;
        let a16 = resolve_value_operand_u16(line_no, a_src, state)?;
        let slot16 = resolve_imm_u16_operand(line_no, b_src.as_str(), "region slot for b=", state)?;
        let c_idx = resolve_value_operand(line_no, c_src, state)?;
        return Ok((NodeFrame::encode_u16_pair(a16, slot16), c_idx));
    }

    if matches!(
        opcode,
        Opcode::SysSocket | Opcode::SysSetsockopt | Opcode::SysEpollCtl
    ) {
        let a_src = raw_a.ok_or_else(|| RulError::LineParse {
            line: line_no,
            message: format!("{opcode:?} requires a=, b=, and c="),
        })?;
        let b_src = raw_b.ok_or_else(|| RulError::LineParse {
            line: line_no,
            message: format!("{opcode:?} requires a=, b=, and c="),
        })?;
        let c_src = raw_c.ok_or_else(|| RulError::LineParse {
            line: line_no,
            message: format!("{opcode:?} requires a=, b=, and c="),
        })?;
        let a16 = resolve_value_operand_u16(line_no, a_src, state)?;
        let b16 = resolve_value_operand_u16(line_no, b_src, state)?;
        let c_idx = resolve_value_operand(line_no, c_src, state)?;
        return Ok((NodeFrame::encode_u16_pair(a16, b16), c_idx));
    }

    if opcode == Opcode::SysAccept {
        let a_src = raw_a.ok_or_else(|| RulError::LineParse {
            line: line_no,
            message: "SysAccept requires a=, b=, c=, and d=".to_owned(),
        })?;
        let b_src = raw_b.ok_or_else(|| RulError::LineParse {
            line: line_no,
            message: "SysAccept requires a=, b=, c=, and d=".to_owned(),
        })?;
        let c_src = raw_c.ok_or_else(|| RulError::LineParse {
            line: line_no,
            message: "SysAccept requires a=, b=, c=, and d=".to_owned(),
        })?;
        let d_src = raw_d.ok_or_else(|| RulError::LineParse {
            line: line_no,
            message: "SysAccept requires a=, b=, c=, and d=".to_owned(),
        })?;
        let a16 = resolve_value_operand_u16(line_no, a_src, state)?;
        let opt_slot16 = if b_src.as_str() == "none" {
            CALL_ARG_SENTINEL
        } else {
            resolve_imm_u16_operand(
                line_no,
                b_src.as_str(),
                "region slot or 'none' for b=",
                state,
            )?
        };
        let c16 = resolve_opt_value_operand_u16(line_no, Some(c_src), state)?;
        let d16 = resolve_value_operand_u16(line_no, d_src, state)?;
        return Ok((
            NodeFrame::encode_u16_pair(a16, opt_slot16),
            NodeFrame::encode_u16_pair(c16, d16),
        ));
    }

    if opcode == Opcode::SysStat {
        let a_src = raw_a.ok_or_else(|| RulError::LineParse {
            line: line_no,
            message: "SysStat requires a=, b=, c=, and d=".to_owned(),
        })?;
        let b_src = raw_b.ok_or_else(|| RulError::LineParse {
            line: line_no,
            message: "SysStat requires a=, b=, c=, and d=".to_owned(),
        })?;
        let c_src = raw_c.ok_or_else(|| RulError::LineParse {
            line: line_no,
            message: "SysStat requires a=, b=, c=, and d=".to_owned(),
        })?;
        let d_src = raw_d.ok_or_else(|| RulError::LineParse {
            line: line_no,
            message: "SysStat requires a=, b=, c=, and d=".to_owned(),
        })?;
        let a16 = resolve_value_operand_u16(line_no, a_src, state)?;
        let opt_slot16 = if b_src.as_str() == "none" {
            CALL_ARG_SENTINEL
        } else {
            resolve_imm_u16_operand(
                line_no,
                b_src.as_str(),
                "region slot or 'none' for b=",
                state,
            )?
        };
        let out_slot16 =
            resolve_imm_u16_operand(line_no, c_src.as_str(), "output region slot for c=", state)?;
        let d16 = resolve_value_operand_u16(line_no, d_src, state)?;
        return Ok((
            NodeFrame::encode_u16_pair(a16, opt_slot16),
            NodeFrame::encode_u16_pair(out_slot16, d16),
        ));
    }

    if opcode == Opcode::FfiBuf {
        let a_src = raw_a.ok_or_else(|| RulError::LineParse {
            line: line_no,
            message: "FfiBuf requires a=<slot>, b=<mode>, c=<off>, and d=<len>".to_owned(),
        })?;
        let b_src = raw_b.ok_or_else(|| RulError::LineParse {
            line: line_no,
            message: "FfiBuf requires a=<slot>, b=<mode>, c=<off>, and d=<len>".to_owned(),
        })?;
        let c_src = raw_c.ok_or_else(|| RulError::LineParse {
            line: line_no,
            message: "FfiBuf requires a=<slot>, b=<mode>, c=<off>, and d=<len>".to_owned(),
        })?;
        let d_src = raw_d.ok_or_else(|| RulError::LineParse {
            line: line_no,
            message: "FfiBuf requires a=<slot>, b=<mode>, c=<off>, and d=<len>".to_owned(),
        })?;
        let slot16 =
            resolve_imm_u16_operand(line_no, a_src.as_str(), "region slot for FfiBuf a=", state)?;
        let mode16 = parse_ffi_buf_mode(line_no, b_src.as_str())?;
        let c16 = resolve_value_operand_u16(line_no, c_src, state)?;
        let d16 = resolve_value_operand_u16(line_no, d_src, state)?;
        return Ok((
            NodeFrame::encode_u16_pair(slot16, mode16),
            NodeFrame::encode_u16_pair(c16, d16),
        ));
    }

    if opcode == Opcode::FfiCall {
        let a_src = raw_a.ok_or_else(|| RulError::LineParse {
            line: line_no,
            message: "FfiCall requires a=<ffi_id>".to_owned(),
        })?;
        let ffi_id = resolve_imm_u16_operand(
            line_no,
            a_src.as_str(),
            "FFI import id for FfiCall a=",
            state,
        )?;
        let arg0 = resolve_opt_value_operand_u16(line_no, raw_b, state)?;
        let arg1 = resolve_opt_value_operand_u16(line_no, raw_c, state)?;
        let arg2 = resolve_opt_value_operand_u16(line_no, raw_d, state)?;
        return Ok((
            NodeFrame::encode_u16_pair(ffi_id, arg0),
            NodeFrame::encode_u16_pair(arg1, arg2),
        ));
    }

    if opcode == Opcode::RegionColumnStore {
        let a_src = raw_a.ok_or_else(|| RulError::LineParse {
            line: line_no,
            message: "RegionColumnStore requires a=, b=, and c=".to_owned(),
        })?;
        let c_src = raw_c.ok_or_else(|| RulError::LineParse {
            line: line_no,
            message: "RegionColumnStore requires a=, b=, and c=".to_owned(),
        })?;
        let slot16 = resolve_imm_u16_operand(line_no, a_src.as_str(), "region slot for a=", state)?;
        let len16 = resolve_opt_value_operand_u16(line_no, raw_b, state)?;
        let vec_idx = resolve_value_operand(line_no, c_src, state)?;
        return Ok((NodeFrame::encode_u16_pair(slot16, len16), vec_idx));
    }

    if opcode == Opcode::Fma {
        let a_src = raw_a.ok_or_else(|| RulError::LineParse {
            line: line_no,
            message: "Fma requires a=, b=, and c=".to_owned(),
        })?;
        let b_src = raw_b.ok_or_else(|| RulError::LineParse {
            line: line_no,
            message: "Fma requires a=, b=, and c=".to_owned(),
        })?;
        let c_src = raw_c.ok_or_else(|| RulError::LineParse {
            line: line_no,
            message: "Fma requires a=, b=, and c=".to_owned(),
        })?;
        let a_idx = resolve_value_operand(line_no, a_src, state)?;
        let b16 = resolve_value_operand_u16(line_no, b_src, state)?;
        let c16 = resolve_value_operand_u16(line_no, c_src, state)?;
        return Ok((a_idx, NodeFrame::encode_u16_pair(b16, c16)));
    }

    if opcode == Opcode::RegionStore {
        let a_src = raw_a.ok_or_else(|| RulError::LineParse {
            line: line_no,
            message: "RegionStore requires a=, b=, and c=".to_owned(),
        })?;
        let b_src = raw_b.ok_or_else(|| RulError::LineParse {
            line: line_no,
            message: "RegionStore requires a=, b=, and c=".to_owned(),
        })?;
        let c_src = raw_c.ok_or_else(|| RulError::LineParse {
            line: line_no,
            message: "RegionStore requires a=, b=, and c=".to_owned(),
        })?;
        let slot = resolve_imm_u32_operand(line_no, a_src.as_str(), "a=", state)?;
        let b16 = resolve_value_operand_u16(line_no, b_src, state)?;
        let c16 = resolve_value_operand_u16(line_no, c_src, state)?;
        return Ok((slot, NodeFrame::encode_u16_pair(b16, c16)));
    }

    if opcode == Opcode::RegionColumn {
        let slot = match raw_a {
            Some(a_src) => resolve_imm_u32_operand(line_no, a_src.as_str(), "a=", state)?,
            None => 0,
        };
        let in_b = match raw_b {
            None => u32::from(CALL_ARG_SENTINEL),
            Some(src) if src.as_str() == "none" => u32::from(CALL_ARG_SENTINEL),
            Some(src) => resolve_value_operand(line_no, src, state)?,
        };
        return Ok((slot, in_b));
    }

    if matches!(opcode, Opcode::Call | Opcode::TaskSpawn) {
        let func_id = match raw_a {
            Some(a_src) => resolve_func_id_operand(line_no, a_src.as_str(), state)?,
            None => 0,
        };
        let arg0 = resolve_opt_value_operand_u16(line_no, raw_b, state)?;
        let arg1 = resolve_opt_value_operand_u16(line_no, raw_c, state)?;
        return Ok((func_id, NodeFrame::encode_u16_pair(arg0, arg1)));
    }

    if opcode == Opcode::Return {
        let in_a = match raw_a {
            None => 0,
            Some(OperandSource::Positional("void")) | Some(OperandSource::Keyed("0")) => 0,
            Some(src) => resolve_value_operand(line_no, src, state)?,
        };
        let in_b = match raw_b {
            None => 0,
            Some(b_src) => resolve_imm_u32_operand(line_no, b_src.as_str(), "b=", state)?,
        };
        return Ok((in_a, in_b));
    }

    if matches!(opcode, Opcode::Else | Opcode::End) {
        match (raw_a, raw_b) {
            (None, None) => return Ok((0, 0)),
            (None, Some(b_src)) => {
                let in_b = resolve_imm_u32_operand(line_no, b_src.as_str(), "b=", state)?;
                return Ok((0, in_b));
            }
            (Some(a_src), Some(b_src)) => {
                let in_b = resolve_imm_u32_operand(line_no, b_src.as_str(), "b=", state)?;
                let in_a = if in_b == 0 {
                    resolve_sym_or_u32(line_no, a_src.as_str(), state.active_symbols())?
                } else {
                    resolve_value_operand(line_no, a_src, state)?
                };
                return Ok((in_a, in_b));
            }
            (Some(OperandSource::Keyed("0")), None) => return Ok((0, 0)),
            (Some(a_src), None) => {
                let in_a = resolve_value_operand(line_no, a_src, state)?;
                return Ok((in_a, 1));
            }
        }
    }

    if matches!(opcode, Opcode::ChanSend | Opcode::ChanTrySend) {
        let chan_slot = match raw_a {
            Some(a_src) => resolve_imm_u32_operand(line_no, a_src.as_str(), "a=", state)?,
            None => 0,
        };
        let is_scalar = state
            .chan_is_scalar
            .get(chan_slot as usize)
            .copied()
            .unwrap_or(false);
        let in_b = match raw_b {
            None => 0,
            Some(b_src) if is_scalar => resolve_value_operand(line_no, b_src, state)?,
            Some(b_src) => resolve_sym_or_imm_u32(line_no, b_src.as_str(), "b=", state)?,
        };
        return Ok((chan_slot, in_b));
    }

    if matches!(opcode, Opcode::LocalGet | Opcode::LocalSet) {
        let slot = match raw_a {
            None => 0,
            Some(a_src) if a_src.as_str().starts_with('%') => {
                resolve_local_slot(line_no, a_src.as_str(), &state.local_aliases)?
            }
            Some(a_src) => resolve_imm_u32_operand(line_no, a_src.as_str(), "a=", state)?,
        };
        let in_b = if opcode == Opcode::LocalSet {
            match raw_b {
                None => 0,
                Some(b_src) => resolve_value_operand(line_no, b_src, state)?,
            }
        } else {
            match raw_b {
                None => 0,
                Some(b_src) => resolve_imm_u32_operand(line_no, b_src.as_str(), "b=", state)?,
            }
        };
        return Ok((slot, in_b));
    }

    if matches!(opcode, Opcode::ConstDataLen | Opcode::ConstDataLoad) {
        let seg_id = match raw_a {
            None => 0,
            Some(a_src) => {
                if let Ok(num) = a_src.as_str().parse::<u32>() {
                    num
                } else if let Some(&id) = state.seg_symbols.get(a_src.as_str()) {
                    u32::from(id)
                } else {
                    return Err(RulError::LineParse {
                        line: line_no,
                        message: format!(
                            "expected numeric or named const data segment for a=, got '{}'",
                            a_src.as_str()
                        ),
                    });
                }
            }
        };
        let in_b = if opcode == Opcode::ConstDataLoad {
            match raw_b {
                None => 0,
                Some(b_src) => resolve_value_operand(line_no, b_src, state)?,
            }
        } else {
            match raw_b {
                None => 0,
                Some(b_src) => resolve_imm_u32_operand(line_no, b_src.as_str(), "b=", state)?,
            }
        };
        return Ok((seg_id, in_b));
    }

    if opcode == Opcode::Func {
        let func_id = match raw_a {
            None => 0,
            Some(a_src) => resolve_func_id_operand(line_no, a_src.as_str(), state)?,
        };
        let in_b = match raw_b {
            None => 0,
            Some(b_src) => resolve_imm_u32_operand(line_no, b_src.as_str(), "b=", state)?,
        };
        return Ok((func_id, in_b));
    }

    if opcode == Opcode::ArenaInput {
        let in_a = match raw_a {
            None => 0,
            Some(a_src) => resolve_imm_u32_operand(line_no, a_src.as_str(), "a=", state)?,
        };
        let in_b = match raw_b {
            None => 0,
            Some(b_src) => resolve_sym_or_imm_u32(line_no, b_src.as_str(), "b=", state)?,
        };
        return Ok((in_a, in_b));
    }

    if matches!(
        opcode,
        Opcode::Block
            | Opcode::Loop
            | Opcode::Br
            | Opcode::RegionLen
            | Opcode::RegionFree
            | Opcode::RegionLease
            | Opcode::RegionEndLease
            | Opcode::RegionMove
            | Opcode::RegionDrop
            | Opcode::SysArgc
            | Opcode::ChanRecv
            | Opcode::ChanTryRecv
            | Opcode::ChanRecvVal
            | Opcode::ChanClose
            | Opcode::TaskSelf
            | Opcode::SysCpuCount
    ) {
        let in_a = match raw_a {
            None => 0,
            Some(a_src) => resolve_imm_u32_operand(line_no, a_src.as_str(), "a=", state)?,
        };
        let in_b = match raw_b {
            None => 0,
            Some(b_src) => resolve_imm_u32_operand(line_no, b_src.as_str(), "b=", state)?,
        };
        return Ok((in_a, in_b));
    }

    if matches!(
        opcode,
        Opcode::ArenaMutate
            | Opcode::RegionNew
            | Opcode::RegionGrow
            | Opcode::RegionLoad
            | Opcode::ChanBindEventfd
    ) {
        let in_a = match raw_a {
            None => 0,
            Some(a_src) => resolve_imm_u32_operand(line_no, a_src.as_str(), "a=", state)?,
        };
        let in_b = match raw_b {
            None => 0,
            Some(b_src) => resolve_value_operand(line_no, b_src, state)?,
        };
        return Ok((in_a, in_b));
    }

    if matches!(
        opcode,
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
    ) {
        let in_a = match raw_a {
            None => 0,
            Some(a_src) => resolve_value_operand(line_no, a_src, state)?,
        };
        let in_b = match raw_b {
            None => 0,
            Some(b_src) => resolve_sym_or_imm_u32(line_no, b_src.as_str(), "b=", state)?,
        };
        return Ok((in_a, in_b));
    }

    if matches!(
        opcode,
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
        let in_a = match raw_a {
            None => 0,
            Some(a_src) => resolve_value_operand(line_no, a_src, state)?,
        };
        let in_b = match raw_b {
            None => 0,
            Some(b_src) => resolve_imm_u32_operand(line_no, b_src.as_str(), "b=", state)?,
        };
        return Ok((in_a, in_b));
    }

    // Remaining binary value opcodes: Add, Sub, Mul, Div, Rem, Min, Max,
    // CmpGt, CmpLt, CmpLtU, CmpEq, MaskAnd, MaskOr, SelectZero, FilterCompact,
    // Gather, BitAnd, BitOr, BitXor, Shl, ShrU, ShrS, SysListen, SysEventfd.
    let in_a = match raw_a {
        None => 0,
        Some(a_src) => resolve_value_operand(line_no, a_src, state)?,
    };
    let in_b = match raw_b {
        None => 0,
        Some(b_src) => resolve_value_operand(line_no, b_src, state)?,
    };
    Ok((in_a, in_b))
}

fn push_node_and_register(
    _line_no: usize,
    label: Option<&str>,
    frame: NodeFrame,
    state: &mut AssembleState,
) -> Result<u32, RulError> {
    let idx = u32::try_from(state.nodes.len()).unwrap_or(0);
    let opcode = frame.opcode;
    let rel_idx = if opcode == Opcode::Func {
        if state.ctrl_depth == 0 {
            if let Some(lbl) = label {
                if state.global_symbols.contains_key(lbl) {
                    return Err(RulError::Symbol(TranspileError::DuplicateSymbol(
                        lbl.to_owned(),
                    )));
                }
                state.global_symbols.insert(lbl.to_owned(), idx);
            }
            state.func_symbols.clear();
            state.local_aliases.clear();
            state.local_slot_lanes = [None; MAX_LOCAL_SLOTS];
            if let Ok(fid) = u16::try_from(frame.in_a) {
                if let Some(params) = state.func_sig_params.get(&fid) {
                    for (slot_idx, &elem) in params.iter().enumerate() {
                        if let Some(dst) = state.local_slot_lanes.get_mut(slot_idx) {
                            *dst = Some(TypeLane {
                                elem,
                                width: SimdWidth::Scalar,
                            });
                        }
                    }
                }
            }
            state.current_func_start = Some(idx);
            state.ctrl_depth = 1;
            idx
        } else {
            state.ctrl_depth = state.ctrl_depth.saturating_add(1);
            let rel = idx.saturating_sub(state.current_func_start.unwrap_or(0));
            if let Some(lbl) = label {
                if state.func_symbols.contains_key(lbl) {
                    return Err(RulError::Symbol(TranspileError::DuplicateSymbol(
                        lbl.to_owned(),
                    )));
                }
                state.func_symbols.insert(lbl.to_owned(), rel);
            }
            rel
        }
    } else if let Some(fn_start) = state.current_func_start {
        let rel = idx.saturating_sub(fn_start);
        if let Some(lbl) = label {
            if state.func_symbols.contains_key(lbl) {
                return Err(RulError::Symbol(TranspileError::DuplicateSymbol(
                    lbl.to_owned(),
                )));
            }
            state.func_symbols.insert(lbl.to_owned(), rel);
        }
        if opcode == Opcode::LocalSet {
            if let Some(dst) = state.local_slot_lanes.get_mut(frame.in_a as usize) {
                *dst = Some(frame.type_lane);
            }
        }
        if matches!(opcode, Opcode::Block | Opcode::Loop | Opcode::If) {
            state.ctrl_depth = state.ctrl_depth.saturating_add(1);
        } else if opcode == Opcode::End {
            state.ctrl_depth = state.ctrl_depth.saturating_sub(1);
            if state.ctrl_depth == 0 {
                state.current_func_start = None;
                state.func_symbols.clear();
                state.local_aliases.clear();
                state.local_slot_lanes = [None; MAX_LOCAL_SLOTS];
            }
        }
        rel
    } else {
        if let Some(lbl) = label {
            if state.global_symbols.contains_key(lbl) {
                return Err(RulError::Symbol(TranspileError::DuplicateSymbol(
                    lbl.to_owned(),
                )));
            }
            state.global_symbols.insert(lbl.to_owned(), idx);
        }
        if opcode == Opcode::LocalSet {
            if let Some(dst) = state.local_slot_lanes.get_mut(frame.in_a as usize) {
                *dst = Some(frame.type_lane);
            }
        }
        idx
    };
    state.nodes.push(frame);
    if let Some(ref mut lines) = state.node_lines {
        lines.push(state.current_line);
    }
    Ok(rel_idx)
}

fn resolve_sym_or_u32(
    line_no: usize,
    raw: &str,
    symbols: &HashMap<String, u32>,
) -> Result<u32, RulError> {
    if let Some(idx) = symbols.get(raw).copied() {
        return Ok(idx);
    }
    if let Ok(num) = raw.parse::<u32>() {
        return Ok(num);
    }
    if line_no == 0 {
        Err(RulError::Symbol(TranspileError::UnknownSymbol(
            raw.to_owned(),
        )))
    } else {
        Err(RulError::LineParse {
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

fn is_valid_rul_ident(s: &str) -> bool {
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

fn is_reserved_rul_const_or_record_name(name: &str) -> bool {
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

fn parse_record_field_layout(line_no: usize, ty: &str) -> Result<(i64, i64), RulError> {
    match ty {
        "u8" | "U8" | "mask" | "Mask" | "bool" | "Bool" | "BoolMask" => Ok((1, 1)),
        "i64" | "I64" | "f64" | "F64" => Ok((8, 8)),
        _ => Err(RulError::LineParse {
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
) -> Result<(), RulError> {
    let Some(rest) = line.strip_prefix("const") else {
        return Err(RulError::LineParse {
            line: line_no,
            message: "expected 'const <NAME> = <expr>'".to_owned(),
        });
    };
    let rest = rest.trim();
    let Some((lhs, rhs)) = rest.split_once('=') else {
        return Err(RulError::LineParse {
            line: line_no,
            message: "const directive requires '=' (expected 'const <NAME> = <expr>')".to_owned(),
        });
    };
    let name = lhs.trim();
    if !is_valid_rul_ident(name) {
        return Err(RulError::LineParse {
            line: line_no,
            message: format!("invalid const identifier '{name}'"),
        });
    }
    if is_reserved_rul_const_or_record_name(name) {
        return Err(RulError::LineParse {
            line: line_no,
            message: format!("const name '{name}' is a reserved keyword or literal"),
        });
    }
    if const_symbols.contains_key(name)
        || declared_records.contains(name)
        || const_symbols.contains_key(&format!("{name}.off"))
        || const_symbols.contains_key(&format!("{name}.len"))
    {
        return Err(RulError::LineParse {
            line: line_no,
            message: format!("duplicate const symbol '{name}'"),
        });
    }
    let expr = rhs.trim();
    if expr.is_empty() {
        return Err(RulError::LineParse {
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
) -> Result<Option<ActiveRecordBuilder>, RulError> {
    let Some(rest) = line.strip_prefix("record") else {
        return Err(RulError::LineParse {
            line: line_no,
            message: "expected 'record <Name> { ... }'".to_owned(),
        });
    };
    let rest = rest.trim();
    let Some((raw_name, after_open)) = rest.split_once('{') else {
        return Err(RulError::LineParse {
            line: line_no,
            message: "record directive requires '{' (expected 'record <Name> { ... }')".to_owned(),
        });
    };
    let name = raw_name.trim();
    if !is_valid_rul_ident(name) {
        return Err(RulError::LineParse {
            line: line_no,
            message: format!("invalid record identifier '{name}'"),
        });
    }
    if is_reserved_rul_const_or_record_name(name) {
        return Err(RulError::LineParse {
            line: line_no,
            message: format!("record name '{name}' is a reserved keyword or literal"),
        });
    }
    if declared_records.contains(name)
        || const_symbols.contains_key(name)
        || const_symbols.contains_key(&format!("{name}.off"))
        || const_symbols.contains_key(&format!("{name}.len"))
    {
        return Err(RulError::LineParse {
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
            return Err(RulError::LineParse {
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
) -> Result<(), RulError> {
    if chunk.contains('{') || chunk.contains('}') {
        return Err(RulError::LineParse {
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
            return Err(RulError::LineParse {
                line: line_no,
                message: format!(
                    "invalid field declaration '{item}' in record '{}' (expected '<field>: <type>')",
                    builder.name
                ),
            });
        };
        if raw_ty.contains(':') {
            return Err(RulError::LineParse {
                line: line_no,
                message: format!(
                    "invalid field declaration '{item}' in record '{}' (unexpected extra ':')",
                    builder.name
                ),
            });
        }
        let field_name = raw_field.trim();
        let field_ty = raw_ty.trim();
        if !is_valid_rul_ident(field_name) {
            return Err(RulError::LineParse {
                line: line_no,
                message: format!(
                    "invalid field identifier '{field_name}' in record '{}'",
                    builder.name
                ),
            });
        }
        if matches!(field_name, "SIZE" | "ALIGN") {
            return Err(RulError::LineParse {
                line: line_no,
                message: format!(
                    "field name '{field_name}' is reserved in record '{}'",
                    builder.name
                ),
            });
        }
        if !builder.seen_fields.insert(field_name.to_owned()) {
            return Err(RulError::LineParse {
                line: line_no,
                message: format!(
                    "duplicate field '{field_name}' in record '{}'",
                    builder.name
                ),
            });
        }
        let (size, align) = parse_record_field_layout(line_no, field_ty)?;
        let aligned_off =
            align_up_i64(builder.cursor, align).ok_or_else(|| RulError::LineParse {
                line: line_no,
                message: format!(
                    "byte offset overflow laying out field '{}.{}'",
                    builder.name, field_name
                ),
            })?;
        let next_cursor = aligned_off
            .checked_add(size)
            .ok_or_else(|| RulError::LineParse {
                line: line_no,
                message: format!(
                    "byte size overflow laying out field '{}.{}'",
                    builder.name, field_name
                ),
            })?;
        let field_key = format!("{}.{field_name}", builder.name);
        if const_symbols.contains_key(&field_key) {
            return Err(RulError::LineParse {
                line: line_no,
                message: format!("duplicate const symbol '{field_key}'"),
            });
        }
        const_symbols.insert(field_key, aligned_off);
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
) -> Result<(), RulError> {
    if builder.field_count == 0 {
        return Err(RulError::LineParse {
            line: line_no,
            message: format!("record '{}' must declare at least one field", builder.name),
        });
    }
    let total_size =
        align_up_i64(builder.cursor, builder.max_align).ok_or_else(|| RulError::LineParse {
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

    fn err(&self, msg: impl Into<String>) -> RulError {
        RulError::LineParse {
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

    fn parse_expr(&mut self, depth: usize) -> Result<i64, RulError> {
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

    fn parse_term(&mut self, depth: usize) -> Result<i64, RulError> {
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

    fn parse_unary(&mut self, depth: usize) -> Result<i64, RulError> {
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

    fn parse_primary(&mut self, depth: usize) -> Result<i64, RulError> {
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

    fn parse_unsigned_literal(&mut self) -> Result<u64, RulError> {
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
) -> Result<i64, RulError> {
    let mut parser = ConstExprParser::new(line_no, expr, const_symbols);
    let val = parser.parse_expr(0)?;
    parser.skip_ws();
    if parser.peek().is_some() {
        let tail = expr.get(parser.pos..).unwrap_or("");
        return Err(RulError::LineParse {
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
) -> Result<u32, RulError> {
    let val = eval_const_expr(line_no, expr, const_symbols)?;
    u32::try_from(val).map_err(|_e| RulError::LineParse {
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

fn try_parse_type_lane(raw: &str) -> Option<TypeLane> {
    let lane = match raw {
        "f64x1" | "f64" | "scalar" => TypeLane::F64_SCALAR,
        "f64x4" => TypeLane {
            elem: ElemType::F64,
            width: SimdWidth::Lane4,
        },
        "f64x8" => TypeLane::F64X8,
        "i64x1" | "i64" => I64_SCALAR_LANE,
        "i64x4" => TypeLane {
            elem: ElemType::I64,
            width: SimdWidth::Lane4,
        },
        "i64x8" => TypeLane::I64X8,
        "maskx1" | "bool" => MASK_SCALAR_LANE,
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
        _ => return None,
    };
    Some(lane)
}

fn parse_type_lane(line_no: usize, raw: &str) -> Result<TypeLane, RulError> {
    try_parse_type_lane(raw).ok_or_else(|| RulError::LineParse {
        line: line_no,
        message: format!("unknown type lane '{raw}'"),
    })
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

fn parse_elem_short(line_no: usize, raw: &str) -> Result<ElemType, RulError> {
    match raw.trim() {
        "f64" | "F64" => Ok(ElemType::F64),
        "i64" | "I64" => Ok(ElemType::I64),
        "bool" | "BoolMask" | "mask" => Ok(ElemType::BoolMask),
        "u8" | "U8" => Ok(ElemType::U8),
        other => Err(RulError::LineParse {
            line: line_no,
            message: format!("unknown element type '{other}'"),
        }),
    }
}

fn try_parse_opcode(raw: &str) -> Option<Opcode> {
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
        _ => return None,
    };
    Some(op)
}

fn parse_opcode(line_no: usize, raw: &str) -> Result<Opcode, RulError> {
    try_parse_opcode(raw).ok_or_else(|| RulError::LineParse {
        line: line_no,
        message: format!("unknown opcode '{raw}'"),
    })
}

fn format_policy(policy: ExecPolicy) -> &'static str {
    match policy {
        ExecPolicy::AutoL1Tile => "l1",
        ExecPolicy::SimdStream => "simd",
        ExecPolicy::MultiCore => "multicore",
        ExecPolicy::GpuDma => "gpudma",
    }
}

fn parse_policy(line_no: usize, raw: &str) -> Result<ExecPolicy, RulError> {
    match raw {
        "l1" | "AutoL1Tile" => Ok(ExecPolicy::AutoL1Tile),
        "simd" | "SimdStream" | "scalar" | "Scalar" => Ok(ExecPolicy::SimdStream),
        "multicore" | "MultiCore" => Ok(ExecPolicy::MultiCore),
        "gpudma" | "GpuDma" => Ok(ExecPolicy::GpuDma),
        _ => Err(RulError::LineParse {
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

fn parse_token_op(line_no: usize, raw: &str) -> Result<TokenOp, RulError> {
    if raw == "pure" {
        return Ok(TokenOp::PURE);
    }
    if let Some(inner) = raw.strip_prefix("read(").and_then(|s| s.strip_suffix(')')) {
        let (a_str, v_str) = inner.split_once(',').ok_or_else(|| RulError::LineParse {
            line: line_no,
            message: format!("invalid read token '{raw}'"),
        })?;
        let arena_id = a_str.parse::<u16>().map_err(|_e| RulError::LineParse {
            line: line_no,
            message: format!("invalid arena_id in '{raw}'"),
        })?;
        let version = v_str.parse::<u16>().map_err(|_e| RulError::LineParse {
            line: line_no,
            message: format!("invalid version in '{raw}'"),
        })?;
        return Ok(TokenOp::read_lease(arena_id, version));
    }
    if let Some(inner) = raw
        .strip_prefix("consume(")
        .and_then(|s| s.strip_suffix(')'))
    {
        let (a_str, v_str) = inner.split_once(',').ok_or_else(|| RulError::LineParse {
            line: line_no,
            message: format!("invalid consume token '{raw}'"),
        })?;
        let arena_id = a_str.parse::<u16>().map_err(|_e| RulError::LineParse {
            line: line_no,
            message: format!("invalid arena_id in '{raw}'"),
        })?;
        let version = v_str.parse::<u16>().map_err(|_e| RulError::LineParse {
            line: line_no,
            message: format!("invalid version in '{raw}'"),
        })?;
        return Ok(TokenOp::affine_consume(arena_id, version));
    }
    Err(RulError::LineParse {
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

fn strip_rul_comment(raw_line: &str) -> &str {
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

fn is_printable_rul_string(bytes: &[u8]) -> bool {
    let Ok(text) = std::str::from_utf8(bytes) else {
        return false;
    };
    text.chars()
        .all(|c| matches!(c, '\n' | '\r' | '\t' | '\0') || !c.is_control())
}

fn escape_rul_string(bytes: &[u8]) -> String {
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

fn decode_hex(line_no: usize, raw: &str) -> Result<Vec<u8>, RulError> {
    let mut nibbles: Vec<u8> = Vec::with_capacity(raw.len());
    for b in raw.bytes() {
        if b.is_ascii_whitespace() || b == b'_' {
            continue;
        }
        let n = hex_nibble(b).ok_or_else(|| RulError::LineParse {
            line: line_no,
            message: format!("invalid hex byte in '{raw}'"),
        })?;
        nibbles.push(n);
    }
    if (nibbles.len() & 1) != 0 {
        return Err(RulError::LineParse {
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

fn parse_quoted_rul_string(line_no: usize, raw: &str) -> Result<Vec<u8>, RulError> {
    let trimmed = raw.trim();
    let Some(inner) = trimmed.strip_prefix('"').and_then(|s| s.strip_suffix('"')) else {
        return Err(RulError::LineParse {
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
            return Err(RulError::LineParse {
                line: line_no,
                message: "unescaped '\"' inside string literal".to_owned(),
            });
        }
        if b == b'\\' {
            let Some(&esc) = bytes.get(i + 1) else {
                return Err(RulError::LineParse {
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
                        return Err(RulError::LineParse {
                            line: line_no,
                            message: "truncated \\xHH escape in string literal".to_owned(),
                        });
                    };
                    let (Some(n1), Some(n2)) = (hex_nibble(h1), hex_nibble(h2)) else {
                        return Err(RulError::LineParse {
                            line: line_no,
                            message: "invalid hex digit in \\xHH escape".to_owned(),
                        });
                    };
                    out.push((n1 << 4) | n2);
                    i += 4;
                }
                other => {
                    return Err(RulError::LineParse {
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

enum DataSegParseResult {
    Complete(ProofEntry),
    OpenBlock(ActiveDataSegBuilder),
}

fn scan_quoted_rul_slice(line_no: usize, s: &str, start: usize) -> Result<usize, RulError> {
    let bytes = s.as_bytes();
    if bytes.get(start) != Some(&b'"') {
        return Err(RulError::LineParse {
            line: line_no,
            message: format!(
                "expected double-quoted string literal, got '{}'",
                s.get(start..).unwrap_or("")
            ),
        });
    }
    let mut i = start + 1;
    let mut escaped = false;
    while i < bytes.len() {
        let Some(&b) = bytes.get(i) else {
            break;
        };
        if escaped {
            escaped = false;
            i += 1;
        } else if b == b'\\' {
            escaped = true;
            i += 1;
        } else if b == b'"' {
            return Ok(i + 1);
        } else {
            i += 1;
        }
    }
    Err(RulError::LineParse {
        line: line_no,
        message: "unterminated double-quoted string literal in data seg block".to_owned(),
    })
}

fn parse_data_seg_entries_chunk(
    line_no: usize,
    chunk: &str,
    builder: &mut ActiveDataSegBuilder,
    const_symbols: &mut HashMap<String, i64>,
    declared_records: &HashSet<String>,
) -> Result<bool, RulError> {
    let bytes = chunk.as_bytes();
    let mut pos = 0usize;
    loop {
        while let Some(&b) = bytes.get(pos) {
            if b.is_ascii_whitespace() || b == b';' || b == b',' {
                pos += 1;
            } else {
                break;
            }
        }
        if pos >= bytes.len() {
            return Ok(false);
        }
        if bytes.get(pos) == Some(&b'}') {
            pos += 1;
            let trailing = chunk.get(pos..).unwrap_or("").trim();
            if !trailing.is_empty() {
                return Err(RulError::LineParse {
                    line: line_no,
                    message: format!(
                        "unexpected tokens after '}}' closing data seg {}: '{trailing}'",
                        builder.seg_id
                    ),
                });
            }
            return Ok(true);
        }
        if bytes.get(pos) == Some(&b'{') {
            return Err(RulError::LineParse {
                line: line_no,
                message: format!("unexpected '{{' inside data seg {} block", builder.seg_id),
            });
        }
        let name_start = pos;
        while let Some(&b) = bytes.get(pos) {
            if b.is_ascii_alphanumeric() || b == b'_' {
                pos += 1;
            } else {
                break;
            }
        }
        let name = chunk.get(name_start..pos).unwrap_or("");
        if !is_valid_rul_ident(name) {
            return Err(RulError::LineParse {
                line: line_no,
                message: format!(
                    "invalid data seg entry identifier '{}' in data seg {}",
                    chunk.get(name_start..).unwrap_or(""),
                    builder.seg_id
                ),
            });
        }
        if is_reserved_rul_const_or_record_name(name) {
            return Err(RulError::LineParse {
                line: line_no,
                message: format!("data seg entry name '{name}' is a reserved keyword or literal"),
            });
        }
        if declared_records.contains(name)
            || const_symbols.contains_key(name)
            || !builder.seen_entries.insert(name.to_owned())
        {
            return Err(RulError::LineParse {
                line: line_no,
                message: format!("duplicate data seg entry '{name}'"),
            });
        }
        let off_key = format!("{name}.off");
        let len_key = format!("{name}.len");
        if const_symbols.contains_key(&off_key) || const_symbols.contains_key(&len_key) {
            return Err(RulError::LineParse {
                line: line_no,
                message: format!("duplicate data seg symbol '{name}'"),
            });
        }

        while let Some(&b) = bytes.get(pos) {
            if b.is_ascii_whitespace() {
                pos += 1;
            } else {
                break;
            }
        }
        if bytes.get(pos) != Some(&b'=') {
            return Err(RulError::LineParse {
                line: line_no,
                message: format!("expected '=' after data seg entry '{name}'"),
            });
        }
        pos += 1;
        while let Some(&b) = bytes.get(pos) {
            if b.is_ascii_whitespace() {
                pos += 1;
            } else {
                break;
            }
        }

        let tail = chunk.get(pos..).unwrap_or("");
        let entry_bytes = if let Some(after_hex) = tail.strip_prefix("hex") {
            if !after_hex
                .bytes()
                .next()
                .is_some_and(|b| b.is_ascii_whitespace())
            {
                return Err(RulError::LineParse {
                    line: line_no,
                    message: "expected whitespace and quoted hex string after 'hex'".to_owned(),
                });
            }
            pos += 3;
            while let Some(&b) = bytes.get(pos) {
                if b.is_ascii_whitespace() {
                    pos += 1;
                } else {
                    break;
                }
            }
            let end_quote = scan_quoted_rul_slice(line_no, chunk, pos)?;
            let inner = chunk
                .get(pos + 1..end_quote.saturating_sub(1))
                .unwrap_or("");
            pos = end_quote;
            decode_hex(line_no, inner)?
        } else {
            let end_quote = scan_quoted_rul_slice(line_no, chunk, pos)?;
            let quoted = chunk.get(pos..end_quote).unwrap_or("");
            pos = end_quote;
            parse_quoted_rul_string(line_no, quoted)?
        };

        let off_i64 = i64::try_from(builder.bytes.len()).map_err(|_e| RulError::LineParse {
            line: line_no,
            message: "data seg entry offset exceeds i64::MAX".to_owned(),
        })?;
        let len_i64 = i64::try_from(entry_bytes.len()).map_err(|_e| RulError::LineParse {
            line: line_no,
            message: "data seg entry length exceeds i64::MAX".to_owned(),
        })?;
        const_symbols.insert(off_key, off_i64);
        const_symbols.insert(len_key, len_i64);
        builder.bytes.extend_from_slice(&entry_bytes);
    }
}

fn finalize_data_seg_builder(
    line_no: usize,
    builder: ActiveDataSegBuilder,
    const_data: &mut Vec<u8>,
) -> Result<ProofEntry, RulError> {
    let offset = u32::try_from(const_data.len()).map_err(|_e| RulError::LineParse {
        line: line_no,
        message: "const_data section offset exceeds u32::MAX".to_owned(),
    })?;
    let len = u32::try_from(builder.bytes.len()).map_err(|_e| RulError::LineParse {
        line: line_no,
        message: "const_data segment length exceeds u32::MAX".to_owned(),
    })?;
    const_data.extend_from_slice(&builder.bytes);
    Ok(ProofEntry::const_data_seg(builder.seg_id, offset, len))
}

fn parse_data_seg_line_or_block(
    line_no: usize,
    line: &str,
    const_data: &mut Vec<u8>,
    seg_symbols: &mut HashMap<String, u16>,
    next_seg_id: &mut u16,
    const_symbols: &mut HashMap<String, i64>,
    declared_records: &HashSet<String>,
) -> Result<DataSegParseResult, RulError> {
    let (_, rest) = split_first_token(line).ok_or_else(|| RulError::LineParse {
        line: line_no,
        message: "malformed data directive".to_owned(),
    })?;
    let (kw, rest) = split_first_token(rest).ok_or_else(|| RulError::LineParse {
        line: line_no,
        message: "expected 'seg' after 'data'".to_owned(),
    })?;
    if kw != "seg" {
        return Err(RulError::LineParse {
            line: line_no,
            message: format!("expected 'data seg <id> ...', got 'data {kw}'"),
        });
    }
    let (id_tok, rest) = split_first_token(rest).ok_or_else(|| RulError::LineParse {
        line: line_no,
        message: "missing segment id after 'data seg'".to_owned(),
    })?;
    let seg_id = if let Ok(num) = id_tok.parse::<u16>() {
        *next_seg_id = (*next_seg_id).max(num.saturating_add(1));
        num
    } else {
        if seg_symbols.contains_key(id_tok) {
            return Err(RulError::Symbol(TranspileError::DuplicateSymbol(
                id_tok.to_owned(),
            )));
        }
        let assigned = *next_seg_id;
        *next_seg_id = assigned.saturating_add(1);
        seg_symbols.insert(id_tok.to_owned(), assigned);
        assigned
    };

    if let Some(after_open) = rest.strip_prefix('{') {
        let mut builder = ActiveDataSegBuilder {
            seg_id,
            start_line: line_no,
            bytes: Vec::new(),
            seen_entries: HashSet::new(),
        };
        let closed = parse_data_seg_entries_chunk(
            line_no,
            after_open,
            &mut builder,
            const_symbols,
            declared_records,
        )?;
        if closed {
            let proof = finalize_data_seg_builder(line_no, builder, const_data)?;
            return Ok(DataSegParseResult::Complete(proof));
        }
        return Ok(DataSegParseResult::OpenBlock(builder));
    }

    let bytes = if let Some(after_hex) = rest.strip_prefix("hex") {
        if after_hex.is_empty()
            || !after_hex
                .bytes()
                .next()
                .is_some_and(|b| b.is_ascii_whitespace())
        {
            return Err(RulError::LineParse {
                line: line_no,
                message: "expected whitespace and quoted hex string after 'hex'".to_owned(),
            });
        }
        let trimmed = after_hex.trim();
        let Some(inner) = trimmed.strip_prefix('"').and_then(|s| s.strip_suffix('"')) else {
            return Err(RulError::LineParse {
                line: line_no,
                message: format!("expected quoted hex string, got '{trimmed}'"),
            });
        };
        decode_hex(line_no, inner)?
    } else {
        parse_quoted_rul_string(line_no, rest)?
    };

    let offset = u32::try_from(const_data.len()).map_err(|_e| RulError::LineParse {
        line: line_no,
        message: "const_data section offset exceeds u32::MAX".to_owned(),
    })?;
    let len = u32::try_from(bytes.len()).map_err(|_e| RulError::LineParse {
        line: line_no,
        message: "const_data segment length exceeds u32::MAX".to_owned(),
    })?;
    const_data.extend_from_slice(&bytes);
    Ok(DataSegParseResult::Complete(ProofEntry::const_data_seg(
        seg_id, offset, len,
    )))
}

fn parse_hex_section_line(
    line_no: usize,
    line: &str,
    directive: &str,
) -> Result<Vec<u8>, RulError> {
    let (_, rest) = split_first_token(line).ok_or_else(|| RulError::LineParse {
        line: line_no,
        message: format!("malformed {directive} directive"),
    })?;
    let (kw, rest) = split_first_token(rest).ok_or_else(|| RulError::LineParse {
        line: line_no,
        message: format!("expected 'hex' after '{directive}'"),
    })?;
    if kw != "hex" {
        return Err(RulError::LineParse {
            line: line_no,
            message: format!("expected '{directive} hex \"...\"', got '{kw}'"),
        });
    }
    let trimmed = rest.trim();
    let Some(inner) = trimmed.strip_prefix('"').and_then(|s| s.strip_suffix('"')) else {
        return Err(RulError::LineParse {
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
) -> Result<ProofEntry, RulError> {
    let id_tok = parts.next().ok_or_else(|| RulError::LineParse {
        line: line_no,
        message: "missing br_table id".to_owned(),
    })?;
    let br_table_id = id_tok.parse::<u32>().map_err(|_e| RulError::LineParse {
        line: line_no,
        message: format!("invalid br_table id '{id_tok}'"),
    })?;
    let mut default_depth: Option<u16> = None;
    let mut targets_raw: Option<&str> = None;
    for kv in parts {
        let Some((k, v)) = kv.split_once('=') else {
            return Err(RulError::LineParse {
                line: line_no,
                message: format!("expected key=value in br_table directive, got '{kv}'"),
            });
        };
        match k {
            "default" => {
                default_depth = Some(v.parse::<u16>().map_err(|_e| RulError::LineParse {
                    line: line_no,
                    message: format!("invalid br_table default depth '{v}'"),
                })?);
            }
            "targets" => {
                targets_raw = Some(v);
            }
            _ => {
                return Err(RulError::LineParse {
                    line: line_no,
                    message: format!("unknown br_table attribute '{k}'"),
                });
            }
        }
    }
    let def = default_depth.ok_or_else(|| RulError::LineParse {
        line: line_no,
        message: "br_table requires default=<u16>".to_owned(),
    })?;
    let targets_str = targets_raw.ok_or_else(|| RulError::LineParse {
        line: line_no,
        message: "br_table requires targets=<d0,d1,...>".to_owned(),
    })?;
    let offset = u32::try_from(const_data.len()).map_err(|_e| RulError::LineParse {
        line: line_no,
        message: "const_data section offset exceeds u32::MAX".to_owned(),
    })?;
    let mut count: u32 = 0;
    for tok in targets_str.split(',') {
        let d = tok
            .trim()
            .parse::<u32>()
            .map_err(|_e| RulError::LineParse {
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
    func_name_to_id: &HashMap<String, u16>,
    const_data: &mut Vec<u8>,
) -> Result<ProofEntry, RulError> {
    let id_tok = parts.next().ok_or_else(|| RulError::LineParse {
        line: line_no,
        message: "missing call_table id".to_owned(),
    })?;
    let table_id = id_tok.parse::<u16>().map_err(|_e| RulError::LineParse {
        line: line_no,
        message: format!("invalid call_table id '{id_tok}'"),
    })?;
    let mut funcs_raw: Option<&str> = None;
    for kv in parts {
        let Some((k, v)) = kv.split_once('=') else {
            return Err(RulError::LineParse {
                line: line_no,
                message: format!("expected key=value in call_table directive, got '{kv}'"),
            });
        };
        if k == "funcs" {
            funcs_raw = Some(v);
        } else {
            return Err(RulError::LineParse {
                line: line_no,
                message: format!("unknown call_table attribute '{k}'"),
            });
        }
    }
    let funcs_str = funcs_raw.ok_or_else(|| RulError::LineParse {
        line: line_no,
        message: "call_table requires funcs=<f0,f1,...>".to_owned(),
    })?;
    let offset = u32::try_from(const_data.len()).map_err(|_e| RulError::LineParse {
        line: line_no,
        message: "const_data section offset exceeds u32::MAX".to_owned(),
    })?;
    let mut count: u32 = 0;
    for tok in funcs_str.split(',') {
        let trimmed = tok.trim();
        let fid = if let Ok(num) = trimmed.parse::<u32>() {
            num
        } else if let Some(&id) = func_name_to_id.get(trimmed) {
            u32::from(id)
        } else {
            return Err(RulError::LineParse {
                line: line_no,
                message: format!("invalid call_table func_id '{tok}'"),
            });
        };
        const_data.extend_from_slice(&fid.to_le_bytes());
        count = count.saturating_add(1);
    }
    Ok(ProofEntry::call_table(table_id, offset, count))
}

fn parse_link_symbol_line<'a>(
    line_no: usize,
    direction: LinkDirection,
    mut parts: impl Iterator<Item = &'a str>,
) -> Result<LinkSymbol, RulError> {
    let dir_label = match direction {
        LinkDirection::Export => "export",
        LinkDirection::Import => "import",
    };
    let kind_tok = parts.next().ok_or_else(|| RulError::LineParse {
        line: line_no,
        message: format!("{dir_label} requires kind ('func', 'region', or 'chan')"),
    })?;
    let kind = match kind_tok {
        "func" => LinkSymbolKind::Func,
        "region" => LinkSymbolKind::Region,
        "chan" => LinkSymbolKind::Chan,
        other => {
            return Err(RulError::LineParse {
                line: line_no,
                message: format!(
                    "invalid {dir_label} kind '{other}' (expected 'func', 'region', or 'chan')"
                ),
            });
        }
    };
    let name = parts.next().ok_or_else(|| RulError::LineParse {
        line: line_no,
        message: format!("{dir_label} {kind_tok} requires symbol name"),
    })?;
    if !is_valid_link_symbol_name(name) {
        return Err(RulError::LineParse {
            line: line_no,
            message: format!(
                "invalid {dir_label} symbol name '{name}' (expected 1..=128 ASCII chars in [A-Za-z0-9_.:/-])"
            ),
        });
    }
    let id_tok = parts.next().ok_or_else(|| RulError::LineParse {
        line: line_no,
        message: format!("{dir_label} {kind_tok} '{name}' requires local id"),
    })?;
    let local_id = id_tok.parse::<u16>().map_err(|_e| RulError::LineParse {
        line: line_no,
        message: format!("invalid {dir_label} local id '{id_tok}'"),
    })?;
    if let Some(extra) = parts.next() {
        return Err(RulError::LineParse {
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
) -> Result<ProofEntry, RulError> {
    let slot_tok = parts.next().ok_or_else(|| RulError::LineParse {
        line: line_no,
        message: "chan directive requires <slot>".to_owned(),
    })?;
    let slot = slot_tok.parse::<u16>().map_err(|_e| RulError::LineParse {
        line: line_no,
        message: format!("invalid chan slot '{slot_tok}'"),
    })?;

    let mut capacity: Option<u32> = None;
    let mut kind_elem: Option<(ChanKind, ElemType)> = None;
    let mut max_len: Option<u32> = None;

    for kv in parts {
        let Some((k, v)) = kv.split_once('=') else {
            return Err(RulError::LineParse {
                line: line_no,
                message: format!("expected key=value in chan directive, got '{kv}'"),
            });
        };
        match k {
            "cap" => {
                let parsed = if let Some(n) = parse_u64_auto(v) {
                    u32::try_from(n).map_err(|_e| RulError::LineParse {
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
                    return Err(RulError::LineParse {
                        line: line_no,
                        message: format!(
                            "invalid chan kind '{v}' (expected 'i64' or 'region:<f64|i64|mask|u8>')"
                        ),
                    });
                }
            }
            "max" => {
                let parsed = if let Some(n) = parse_u64_auto(v) {
                    u32::try_from(n).map_err(|_e| RulError::LineParse {
                        line: line_no,
                        message: format!("invalid chan max_len '{v}'"),
                    })?
                } else {
                    eval_const_expr_u32(line_no, v, const_symbols, "chan max_len")?
                };
                max_len = Some(parsed);
            }
            _ => {
                return Err(RulError::LineParse {
                    line: line_no,
                    message: format!("unknown chan attribute '{k}'"),
                });
            }
        }
    }

    let cap = capacity.ok_or_else(|| RulError::LineParse {
        line: line_no,
        message: "chan directive requires cap=<1..65536>".to_owned(),
    })?;
    let (kind, elem) = kind_elem.ok_or_else(|| RulError::LineParse {
        line: line_no,
        message: "chan directive requires kind=<i64|region:<f64|i64|mask|u8>>".to_owned(),
    })?;
    let region_max_len = match kind {
        ChanKind::Scalar => max_len.unwrap_or(0),
        ChanKind::Region => max_len.ok_or_else(|| RulError::LineParse {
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

fn parse_ffi_buf_mode(line_no: usize, raw: &str) -> Result<u16, RulError> {
    match raw {
        "ptr_ro" | "PtrRo" | "ptrro" => Ok(FfiBufMode::PtrRo as u16),
        "ptr_nul" | "PtrNul" | "ptrnul" => Ok(FfiBufMode::PtrNul as u16),
        "ptr_mut" | "PtrMut" | "ptrmut" => Ok(FfiBufMode::PtrMut as u16),
        other => other.parse::<u16>().map_err(|_e| RulError::LineParse {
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

fn parse_ffi_param(line_no: usize, raw: &str) -> Result<FfiParamKind, RulError> {
    match raw.trim() {
        "i64" | "I64" => Ok(FfiParamKind::I64),
        "f64" | "F64" => Ok(FfiParamKind::F64),
        "ptr_ro" | "PtrRo" | "ptrro" => Ok(FfiParamKind::PtrRo),
        "ptr_nul" | "PtrNul" | "ptrnul" => Ok(FfiParamKind::PtrNul),
        "ptr_mut" | "PtrMut" | "ptrmut" => Ok(FfiParamKind::PtrMut),
        other => Err(RulError::LineParse {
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

fn parse_ffi_ret(line_no: usize, raw: &str) -> Result<FfiRetKind, RulError> {
    match raw.trim() {
        "void" | "Void" => Ok(FfiRetKind::Void),
        "i64" | "I64" => Ok(FfiRetKind::I64),
        "f64" | "F64" => Ok(FfiRetKind::F64),
        other => Err(RulError::LineParse {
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

fn split_quote_aware_tokens(line_no: usize, s: &str) -> Result<Vec<&str>, RulError> {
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
            return Err(RulError::LineParse {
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
) -> Result<(), RulError> {
    let tokens = split_quote_aware_tokens(line_no, line)?;
    let mut iter = tokens.into_iter();
    let _directive = iter.next();
    let id_tok = iter.next().ok_or_else(|| RulError::LineParse {
        line: line_no,
        message: "ffi directive requires dense <id>".to_owned(),
    })?;
    let id = id_tok.parse::<u16>().map_err(|_e| RulError::LineParse {
        line: line_no,
        message: format!("invalid ffi import id '{id_tok}'"),
    })?;
    if usize::from(id) != ffi_imports.len() {
        return Err(RulError::LineParse {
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
            return Err(RulError::LineParse {
                line: line_no,
                message: format!("expected key=value in ffi directive, got '{kv}'"),
            });
        };
        match k {
            "lib" => {
                let raw_bytes = parse_quoted_rul_string(line_no, v)?;
                let lib_str = String::from_utf8(raw_bytes).map_err(|_e| RulError::LineParse {
                    line: line_no,
                    message: "ffi lib SONAME must be valid ASCII/UTF-8".to_owned(),
                })?;
                if !is_valid_ffi_lib_name(&lib_str) {
                    return Err(RulError::LineParse {
                        line: line_no,
                        message: format!("invalid ffi library SONAME '{lib_str}'"),
                    });
                }
                lib_val = Some(lib_str);
            }
            "sym" => {
                let raw_bytes = parse_quoted_rul_string(line_no, v)?;
                let sym_str = String::from_utf8(raw_bytes).map_err(|_e| RulError::LineParse {
                    line: line_no,
                    message: "ffi C symbol name must be valid ASCII/UTF-8".to_owned(),
                })?;
                if !is_valid_ffi_sym_name(&sym_str) {
                    return Err(RulError::LineParse {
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
                            return Err(RulError::LineParse {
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
                    return Err(RulError::LineParse {
                        line: line_no,
                        message: "duplicate worker_safe attribute in ffi directive".to_owned(),
                    });
                }
                let parsed_bool = match v {
                    "true" => true,
                    "false" => false,
                    _ => {
                        return Err(RulError::LineParse {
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
                return Err(RulError::LineParse {
                    line: line_no,
                    message: format!("unknown ffi attribute '{k}'"),
                });
            }
        }
    }

    let lib = lib_val.ok_or_else(|| RulError::LineParse {
        line: line_no,
        message: "ffi directive requires lib=\"<soname>\"".to_owned(),
    })?;
    let sym = sym_val.ok_or_else(|| RulError::LineParse {
        line: line_no,
        message: "ffi directive requires sym=\"<c_symbol>\"".to_owned(),
    })?;
    let (arity, params) = params_val.ok_or_else(|| RulError::LineParse {
        line: line_no,
        message: "ffi directive requires params=<none|p0,p1,...>".to_owned(),
    })?;
    let ret = ret_val.ok_or_else(|| RulError::LineParse {
        line: line_no,
        message: "ffi directive requires ret=<void|i64|f64>".to_owned(),
    })?;

    let lib_idx = if let Some(&existing) = ffi_lib_indices.get(&lib) {
        existing
    } else {
        let next_idx = u16::try_from(ffi_libs.len()).map_err(|_e| RulError::LineParse {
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
        return Err(RulError::LineParse {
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

fn parse_c_export_param(line_no: usize, tok: &str) -> Result<(ExportParamKind, u8), RulError> {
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
        let slot = inner.parse::<u8>().map_err(|_e| RulError::LineParse {
            line: line_no,
            message: format!("invalid buf_ro slot '{inner}' in c_export params"),
        })?;
        if usize::from(slot) >= MAX_REGION_SLOTS {
            return Err(RulError::LineParse {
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
        let slot = inner.parse::<u8>().map_err(|_e| RulError::LineParse {
            line: line_no,
            message: format!("invalid buf_mut slot '{inner}' in c_export params"),
        })?;
        if usize::from(slot) >= MAX_REGION_SLOTS {
            return Err(RulError::LineParse {
                line: line_no,
                message: format!("c_export buf_mut slot {slot} out of bounds (must be 0..64)"),
            });
        }
        return Ok((ExportParamKind::CallerBufMut, slot));
    }
    Err(RulError::LineParse {
        line: line_no,
        message: format!(
            "invalid c_export param '{tok}' (expected i64, f64, buf_ro(<slot>), or buf_mut(<slot>))"
        ),
    })
}

fn parse_c_export_ret(line_no: usize, tok: &str) -> Result<ExportRetKind, RulError> {
    match tok {
        "void" => Ok(ExportRetKind::Void),
        "i64" => Ok(ExportRetKind::I64),
        "f64" => Ok(ExportRetKind::F64),
        _ => Err(RulError::LineParse {
            line: line_no,
            message: format!("invalid c_export ret '{tok}' (expected void, i64, or f64)"),
        }),
    }
}

fn parse_c_export_line(
    line_no: usize,
    line: &str,
    func_name_to_id: &HashMap<String, u16>,
    c_exports: &mut Vec<ExportSymbol>,
) -> Result<(), RulError> {
    let tokens = split_quote_aware_tokens(line_no, line)?;
    let mut iter = tokens.into_iter();
    let _directive = iter.next();
    let id_tok = iter.next().ok_or_else(|| RulError::LineParse {
        line: line_no,
        message: "c_export directive requires dense <id>".to_owned(),
    })?;
    let id = id_tok.parse::<u16>().map_err(|_e| RulError::LineParse {
        line: line_no,
        message: format!("invalid c_export id '{id_tok}'"),
    })?;
    if usize::from(id) != c_exports.len() {
        return Err(RulError::LineParse {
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
            return Err(RulError::LineParse {
                line: line_no,
                message: format!("expected key=value in c_export directive, got '{kv}'"),
            });
        };
        match k {
            "func" => {
                let fid = if let Ok(num) = v.parse::<u16>() {
                    num
                } else if let Some(&mapped) = func_name_to_id.get(v) {
                    mapped
                } else {
                    return Err(RulError::LineParse {
                        line: line_no,
                        message: format!("invalid c_export func id '{v}'"),
                    });
                };
                func_val = Some(fid);
            }
            "sym" => {
                let raw_bytes = parse_quoted_rul_string(line_no, v)?;
                let sym_str = String::from_utf8(raw_bytes).map_err(|_e| RulError::LineParse {
                    line: line_no,
                    message: "c_export C symbol name must be valid ASCII/UTF-8".to_owned(),
                })?;
                if !is_valid_c_export_sym_name(&sym_str) {
                    return Err(RulError::LineParse {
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
                            return Err(RulError::LineParse {
                                line: line_no,
                                message: "c_export directive supports at most 6 parameters"
                                    .to_owned(),
                            });
                        }
                        let (kind, slot) = parse_c_export_param(line_no, tok)?;
                        if kind.is_buffer() {
                            let bit = 1u64 << slot;
                            if (used_slots & bit) != 0 {
                                return Err(RulError::LineParse {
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
                return Err(RulError::LineParse {
                    line: line_no,
                    message: format!("unknown c_export attribute '{k}'"),
                });
            }
        }
    }

    let func_id = func_val.ok_or_else(|| RulError::LineParse {
        line: line_no,
        message: "c_export directive requires func=<func_id>".to_owned(),
    })?;
    let sym = sym_val.ok_or_else(|| RulError::LineParse {
        line: line_no,
        message: "c_export directive requires sym=\"<c_symbol>\"".to_owned(),
    })?;
    let (c_arity, params, bound_slots) = params_val.ok_or_else(|| RulError::LineParse {
        line: line_no,
        message: "c_export directive requires params=<void|p0,p1,...>".to_owned(),
    })?;
    let ret = ret_val.ok_or_else(|| RulError::LineParse {
        line: line_no,
        message: "c_export directive requires ret=<void|i64|f64>".to_owned(),
    })?;

    if c_exports.iter().any(|existing| existing.sym == sym) {
        return Err(RulError::LineParse {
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
    use crate::mcp_catalog::STDLIB_MODULES;
    use crate::optimizer::optimize_program;
    use crate::verifier::{verify_module, verify_program};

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

        let mut prog = assemble_rul(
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
        let decompiled = program_to_rul(&prog);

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

        let reassembled = assemble_rul(&decompiled)
            .map_err(|e| format!("reassemble utf8/nul rul failed: {e}\n{decompiled}"))?;
        verify_program(&reassembled).map_err(|e| format!("verify reassembled: {e}"))?;
        assert_eq!(reassembled, prog);
        assert_eq!(reassembled.to_rl_bytes(), prog.to_rl_bytes());
        assert_eq!(reassembled.compute_graph_hash(), prog.compute_graph_hash());

        // Verify quoted UTF-8 + NUL output achieves >2x character-count reduction vs hex literals.
        let mut quoted_literal_chars: usize = 0;
        let mut hex_literal_chars: usize = 0;
        for seg in segments {
            let quoted_lit = format!("\"{}\"", escape_rul_string(seg));
            let hex_lit = format!("hex \"{}\"", encode_hex(seg));
            quoted_literal_chars = quoted_literal_chars.saturating_add(quoted_lit.chars().count());
            hex_literal_chars = hex_literal_chars.saturating_add(hex_lit.chars().count());
        }
        assert!(
            quoted_literal_chars.saturating_mul(2) < hex_literal_chars,
            "expected >2x character-count reduction (quoted={quoted_literal_chars}, hex={hex_literal_chars})"
        );

        let cjk_quoted_line = format!("data seg 6 \"{}\"", escape_rul_string(cjk.as_bytes()));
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
        let decompiled = program_to_rul(&prog);

        for (idx, seg) in segments.iter().enumerate() {
            let expected = format!("data seg {idx} hex \"{}\"\n", encode_hex(seg));
            assert!(
                decompiled.contains(&expected),
                "expected segment {idx} to remain hex:\nexpected: {expected}\nactual:\n{decompiled}"
            );
        }

        let reassembled = assemble_rul(&decompiled)
            .map_err(|e| format!("reassemble binary/control rul failed: {e}\n{decompiled}"))?;
        verify_program(&reassembled).map_err(|e| format!("verify reassembled: {e}"))?;
        assert_eq!(reassembled, prog);
        assert_eq!(reassembled.to_rl_bytes(), prog.to_rl_bytes());
        assert_eq!(reassembled.compute_graph_hash(), prog.compute_graph_hash());

        // Exhaustively check all C0, DEL, and C1 control codepoints against is_printable_rul_string.
        for b in 0u8..=0x1Fu8 {
            let expected = matches!(b, b'\0' | b'\t' | b'\n' | b'\r');
            assert_eq!(is_printable_rul_string(&[b]), expected, "byte 0x{b:02x}");
        }
        assert!(!is_printable_rul_string(&[0x7F]));
        for cp in 0x80u32..=0x9Fu32 {
            let ch = char::from_u32(cp).ok_or_else(|| format!("invalid char U+{cp:04X}"))?;
            let mut buf = [0u8; 4];
            let encoded = ch.encode_utf8(&mut buf);
            assert!(
                !is_printable_rul_string(encoded.as_bytes()),
                "C1 control U+{cp:04X} must not be treated as printable"
            );
        }

        // Verify defensive fallback paths in escape_rul_string still round-trip via parse_quoted_rul_string.
        for raw in [c0_soh, ascii_del, c1_controls, mixed_blob, truncated_utf8] {
            let quoted = format!("\"{}\"", escape_rul_string(raw));
            let parsed = parse_quoted_rul_string(1, &quoted)
                .map_err(|e| format!("parse escaped fallback failed for {raw:?}: {e}"))?;
            assert_eq!(parsed, raw);
        }

        Ok(())
    }

    fn assert_canonical_module_roundtrip(
        label: &str,
        prog: &RulProgram,
        expect_symbolic_output: bool,
    ) -> Result<(), String> {
        verify_module(prog).map_err(|e| format!("{label}: verify_module original failed: {e}"))?;
        let orig_bytes = prog.to_rl_bytes();
        let orig_hash = prog.compute_graph_hash();
        let decoded = RulProgram::from_rl_bytes(&orig_bytes)
            .map_err(|e| format!("{label}: from_rl_bytes failed: {e}"))?;

        let decompiled = program_to_rul(&decoded);
        let last_line = decompiled
            .lines()
            .last()
            .ok_or_else(|| format!("{label}: empty decompiled output"))?;
        let expected_output_line = if expect_symbolic_output {
            format!("output $n{}", decoded.output_node)
        } else {
            format!("output {}", decoded.output_node)
        };
        assert_eq!(
            last_line, expected_output_line,
            "{label}: unexpected canonical output line:\n{decompiled}"
        );

        let reassembled = assemble_rul(&decompiled)
            .map_err(|e| format!("{label}: reassemble canonical failed: {e}\n{decompiled}"))?;
        verify_module(&reassembled)
            .map_err(|e| format!("{label}: verify_module reassembled failed: {e}"))?;
        assert_eq!(reassembled, decoded, "{label}: program struct mismatch");
        assert_eq!(
            reassembled.to_rl_bytes(),
            orig_bytes,
            "{label}: .rl bytes mismatch"
        );
        assert_eq!(
            reassembled.compute_graph_hash(),
            orig_hash,
            "{label}: graph hash mismatch"
        );
        Ok(())
    }

    #[test]
    fn canonical_decompile_module_without_output_roundtrips() -> Result<(), String> {
        let src = "\
cap NONE
export func m::f 0
proof 1 rule=func_sig target=0 lo=0 hi=0 witness=i64
Func m::f
Return 0
End 0
";
        let prog = assemble_rul(src).map_err(|e| format!("assemble minimal repro: {e}"))?;
        assert_canonical_module_roundtrip("minimal-unopt", &prog, false)?;

        let (opt_prog, _report) =
            optimize_program(&prog).map_err(|e| format!("optimize minimal repro: {e}"))?;
        assert_canonical_module_roundtrip("minimal-opt", &opt_prog, false)?;

        Ok(())
    }

    #[test]
    fn canonical_decompile_multifunc_nested_ctrl_without_output_roundtrips() -> Result<(), String> {
        let src = "\
cap NONE
export func math::clamp_sum 0
export func math::run 1
proof 1 rule=loop_bound target=0 lo=0 hi=16 witness=0
proof 2 rule=func_sig target=0 lo=2 hi=i64,i64 witness=i64
proof 3 rule=func_sig target=1 lo=1 hi=i64 witness=i64

node $fn0 = Func i64x1 a=0 b=0
node $p0 = LocalGet i64x1 a=0 b=0
node $p1 = LocalGet i64x1 a=1 b=0
node $c0 = ConstI64 i64x1 const_i64=0
node $c1 = ConstI64 i64x1 const_i64=1
node $set_acc = LocalSet i64x1 a=2 b=$c0
node $set_i = LocalSet i64x1 a=3 b=$c0
node $blk = Block i64x1 a=0 b=0
node $lp = Loop i64x1 proof=1 a=0 b=0
node $gi = LocalGet i64x1 a=3 b=0
node $lt = CmpLt maskx1 a=$gi b=$p0
node $done = MaskNot maskx1 a=$lt b=0
node $brk = BrIf i64x1 a=$done b=1
node $gacc = LocalGet i64x1 a=2 b=0
node $sum = Add i64x1 a=$gacc b=$p1
node $neg = CmpLt maskx1 a=$sum b=$c0
node $if = If i64x1 a=$neg b=0
node $zset = LocalSet i64x1 a=2 b=$c0
node $else = Else i64x1 a=0 b=0
node $sset = LocalSet i64x1 a=2 b=$sum
node $endif = End i64x1 a=0 b=0
node $ni = Add i64x1 a=$gi b=$c1
node $set_ni = LocalSet i64x1 a=3 b=$ni
node $cont = Br i64x1 a=0 b=0
node $endlp = End i64x1 a=0 b=0
node $endblk = End i64x1 a=0 b=0
node $res = LocalGet i64x1 a=2 b=0
node $ret0 = Return i64x1 a=$res b=0
node $endfn0 = End i64x1 a=$res b=1

node $fn1 = Func i64x1 a=1 b=0
node $x = LocalGet i64x1 a=0 b=0
node $c3 = ConstI64 i64x1 const_i64=3
node $call = Call i64x1 a=0 b=$c3 c=$x
node $ret1 = Return i64x1 a=$call b=0
node $endfn1 = End i64x1 a=$call b=1
";
        let prog = assemble_rul(src).map_err(|e| format!("assemble multifunc: {e}"))?;
        assert_canonical_module_roundtrip("multifunc-unopt", &prog, false)?;

        let (opt_prog, _report) =
            optimize_program(&prog).map_err(|e| format!("optimize multifunc: {e}"))?;
        assert_canonical_module_roundtrip("multifunc-opt", &opt_prog, false)?;

        Ok(())
    }

    #[test]
    fn canonical_decompile_preserves_top_level_output_labels() -> Result<(), String> {
        // 1. Module whose explicit output targets a top-level Func header.
        let func_header_src = "\
cap NONE
export func m::f 0
proof 1 rule=func_sig target=0 lo=0 hi=0 witness=i64
node $f = Func i64x1 a=0 b=0
node $c = ConstI64 i64x1 const_i64=7
node $r = Return i64x1 a=$c b=0
node $e = End i64x1 a=$c b=1
output $f
";
        let func_header_prog =
            assemble_rul(func_header_src).map_err(|e| format!("assemble func header: {e}"))?;
        assert_eq!(func_header_prog.output_node, 0);
        assert_canonical_module_roundtrip("top-level-func-header", &func_header_prog, true)?;

        // 2. Program whose output targets a regular top-level node.
        let top_node_src = "\
cap NONE
node $a = ConstI64 i64x1 const_i64=19
node $b = ConstI64 i64x1 const_i64=23
node $sum = Add i64x1 a=$a b=$b
output $sum
";
        let top_node_prog =
            assemble_rul(top_node_src).map_err(|e| format!("assemble top node: {e}"))?;
        verify_program(&top_node_prog).map_err(|e| format!("verify top node: {e}"))?;
        let top_decompiled = program_to_rul(&top_node_prog);
        assert_eq!(
            top_decompiled.lines().last(),
            Some(format!("output $n{}", top_node_prog.output_node).as_str()),
            "top-level non-Func output must stay symbolic:\n{top_decompiled}"
        );
        let top_reassembled = assemble_rul(&top_decompiled)
            .map_err(|e| format!("reassemble top node: {e}\n{top_decompiled}"))?;
        verify_program(&top_reassembled)
            .map_err(|e| format!("verify reassembled top node: {e}"))?;
        assert_eq!(top_reassembled.to_rl_bytes(), top_node_prog.to_rl_bytes());
        assert_eq!(
            top_reassembled.compute_graph_hash(),
            top_node_prog.compute_graph_hash()
        );

        // 3. Out-of-bounds output_node emits numeric output instead of an undefined `$nK`.
        let mut oob_prog = top_node_prog.clone();
        oob_prog.output_node = u32::try_from(oob_prog.nodes.len()).unwrap_or(u32::MAX);
        let oob_decompiled = program_to_rul(&oob_prog);
        assert_eq!(
            oob_decompiled.lines().last(),
            Some(format!("output {}", oob_prog.output_node).as_str()),
            "out-of-bounds output_node must emit numeric form:\n{oob_decompiled}"
        );
        let oob_reassembled = assemble_rul(&oob_decompiled)
            .map_err(|e| format!("reassemble oob output_node: {e}\n{oob_decompiled}"))?;
        assert_eq!(oob_reassembled.to_rl_bytes(), oob_prog.to_rl_bytes());

        // 4. Nested Func inside a Func body keeps outer ctrl_depth balanced so nodes after the
        //    inner End remain in function scope (matching push_node_and_register).
        let nested_func_src = "\
cap NONE
node $outer = Func i64x1 a=0 b=0
node $inner = Func i64x1 a=1 b=0
node $inner_end = End i64x1 a=0 b=0
node $after_inner = ConstI64 i64x1 const_i64=9
node $ret = Return i64x1 a=$after_inner b=0
node $outer_end = End i64x1 a=$after_inner b=1
";
        let nested_prog =
            assemble_rul(nested_func_src).map_err(|e| format!("assemble nested func: {e}"))?;
        let nested_decompiled = program_to_rul(&nested_prog);
        assert_eq!(
            nested_decompiled.lines().last(),
            Some(format!("output {}", nested_prog.output_node).as_str()),
            "outer End of nested Func must emit numeric output:\n{nested_decompiled}"
        );
        let nested_reassembled = assemble_rul(&nested_decompiled)
            .map_err(|e| format!("reassemble nested func: {e}\n{nested_decompiled}"))?;
        assert_eq!(nested_reassembled.to_rl_bytes(), nested_prog.to_rl_bytes());

        Ok(())
    }

    #[test]
    fn canonical_decompile_stdlib_unoptimized_and_optimized_roundtrips() -> Result<(), String> {
        for info in STDLIB_MODULES {
            let prog = assemble_rul(info.source)
                .map_err(|e| format!("assemble stdlib/{}.rul: {e}", info.name))?;
            verify_module(&prog)
                .map_err(|e| format!("verify_module stdlib/{} (unopt): {e}", info.name))?;

            let orig_bytes = prog.to_rl_bytes();
            let orig_hash = prog.compute_graph_hash();
            let canon = program_to_rul(&prog);
            let re = assemble_rul(&canon)
                .map_err(|e| format!("reassemble stdlib/{} (unopt): {e}", info.name))?;
            verify_module(&re).map_err(|e| {
                format!(
                    "verify_module reassembled stdlib/{} (unopt): {e}",
                    info.name
                )
            })?;
            assert_eq!(
                re.to_rl_bytes(),
                orig_bytes,
                "stdlib/{} unopt bytes",
                info.name
            );
            assert_eq!(
                re.compute_graph_hash(),
                orig_hash,
                "stdlib/{} unopt hash",
                info.name
            );

            let (opt_prog, _report) = optimize_program(&prog)
                .map_err(|e| format!("optimize stdlib/{}: {e}", info.name))?;
            verify_module(&opt_prog)
                .map_err(|e| format!("verify_module stdlib/{} (opt): {e}", info.name))?;
            let opt_bytes = opt_prog.to_rl_bytes();
            let opt_hash = opt_prog.compute_graph_hash();
            let opt_canon = program_to_rul(&opt_prog);
            let opt_re = assemble_rul(&opt_canon)
                .map_err(|e| format!("reassemble stdlib/{} (opt): {e}", info.name))?;
            verify_module(&opt_re).map_err(|e| {
                format!("verify_module reassembled stdlib/{} (opt): {e}", info.name)
            })?;
            assert_eq!(
                opt_re.to_rl_bytes(),
                opt_bytes,
                "stdlib/{} opt bytes",
                info.name
            );
            assert_eq!(
                opt_re.compute_graph_hash(),
                opt_hash,
                "stdlib/{} opt hash",
                info.name
            );
        }
        Ok(())
    }
}
