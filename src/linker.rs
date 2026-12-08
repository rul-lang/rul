//! Zero-dependency verified module linker for Rul (`.rl` / `.rls`) libraries.
//!
//! Combines two or more separately verified modules into a single self-contained, verified `.rl`
//! executable image with:
//! - Strict fail-closed capability enforcement (zero silent capability escalation).
//! - Exact cross-module `FuncSig`, remapped `FuncRegionContract`, and `RegionDecl` checking.
//! - Legacy function footprint materialization (`FuncRegionEffect`, including `0xFFFF` empty sentinel).
//! - Deduplicated node-referenced proof table layout respecting the 1-based `u8` `proof_idx <= 255` ceiling.
//! - Complete $O(\text{nodes} + \text{proofs} + \text{const\_data} + V \log V + E)$ relocation of
//!   functions, regions, constant-data segments, `BrTableSpec`s, and `CallTable`s.
//! - Deterministic min-heap Kahn topological ordering placing the entry function last (`total_funcs - 1`).

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::fmt;
use std::ops::Range;

use crate::bytecode::{
    resolve_func_proof_table_index, ChanDeclInfo, ChanKind, ExportMetadata, ExportSymbol,
    FfiImport, FfiMetadata, FuncSigInfo, LinkDirection, LinkSymbolKind, NodeFrame, Opcode,
    ProofEntry, ProofRuleKind, RegionRole, RegionState, RulFormatError, RulProgram,
    CALL_ARG_SENTINEL, CAP_DIVERGE, MAX_CHAN_SLOTS, MAX_CONST_DATA_BYTES, MAX_C_EXPORTS,
    MAX_FFI_IMPORTS, MAX_FFI_LIBS, MAX_REGION_SLOTS, MAX_SECTION_ITEMS,
};
use crate::verifier::{
    declared_region_mask, func_sig_matches, scan_chan_decls, scan_func_region_contracts,
    scan_func_sigs, scan_region_decls, verify_module, verify_program, verify_shared_library,
    FuncRegionContract, RegionDeclInfo, VerifiedSummary, VerifyDiagnostic, VerifyMode,
};

/// Maximum number of deduplicated node-referenced sidecar proofs addressable by 1-based `u8` `proof_idx`.
pub const MAX_NODE_PROOF_INDEX: usize = 255;

/// Options controlling verified module linking via [`link_modules`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LinkOptions {
    /// Exported function symbol name to select as the linked executable's entry point (`--entry <name>`).
    ///
    /// When `None`, the last module in `modules` is treated as the entry module and its final
    /// locally-defined function is used as the executable entry point.
    pub entry_export: Option<String>,
    /// Explicit capability bitmask ceiling for the linked executable (`--cap <hex>`).
    ///
    /// When `None`, defaults to the entry module's `capability_mask`. Every input module must satisfy
    /// `(module.capability_mask & !final_cap) == 0`; capabilities are never silently OR-ed or escalated.
    pub capability_mask: Option<u64>,
}

/// Output produced by [`link_modules`] upon producing a verified self-contained `.rl` executable.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LinkReport {
    /// Linked, verified, self-contained `.rl` executable program.
    pub program: RulProgram,
    /// Verification summary from [`verify_program`] on the linked executable.
    pub summary: VerifiedSummary,
    /// Number of input modules linked.
    pub module_count: usize,
    /// Total number of functions in the linked executable.
    pub func_count: usize,
    /// Total number of region slots allocated in the linked executable.
    pub region_count: usize,
    /// Total byte length of Section 5a (`const_data`) in the linked executable.
    pub const_data_bytes: usize,
    /// Final capability bitmask applied to the linked executable.
    pub capability_mask: u64,
}

/// Structured fail-closed error returned by [`link_modules`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LinkError {
    /// No input modules were supplied.
    EmptyInput,
    /// Input module failed single-pass verification via [`verify_module`].
    ModuleVerifyFailed {
        /// Zero-based index of the failing input module.
        module_index: usize,
        /// Verification diagnostic returned by [`verify_module`].
        diagnostic: VerifyDiagnostic,
    },
    /// Input module contains malformed Section 5b (`link_meta`) metadata.
    InvalidLinkMetadata {
        /// Zero-based index of the offending input module.
        module_index: usize,
        /// Format decoding error.
        error: RulFormatError,
    },
    /// Input module contains malformed Section 5c (`ffi_meta`) metadata.
    InvalidFfiMetadata {
        /// Zero-based index of the offending input module.
        module_index: usize,
        /// Format decoding error.
        error: RulFormatError,
    },
    /// Two input modules imported the same `(lib, sym)` foreign function with conflicting signatures.
    ConflictingFfiImport {
        /// Shared library SONAME.
        lib: String,
        /// Foreign C symbol identifier.
        sym: String,
        /// Module index of the first import declaration.
        first_module: usize,
        /// Module index of the conflicting import declaration.
        second_module: usize,
    },
    /// Input module declares columnar `ArenaDescriptor`s (unsupported until the `v0.7` columnar bridge).
    UnsupportedColumnarModule {
        /// Zero-based index of the columnar input module.
        module_index: usize,
    },
    /// Input module does not define function-based module units (`FuncSig`/`Func`).
    UnsupportedNonFunctionModule {
        /// Zero-based index of the non-function input module.
        module_index: usize,
    },
    /// An input module requires capability bits not granted by the entry module or explicit `--cap`.
    CapabilityEscalation {
        /// Zero-based index of the offending input module.
        module_index: usize,
        /// Capability mask declared by the offending module.
        module_cap: u64,
        /// Allowed capability ceiling for the linked executable.
        allowed_cap: u64,
    },
    /// Two input modules exported the same symbol name for the same kind.
    DuplicateExport {
        /// Symbol kind (`Func` or `Region`).
        kind: LinkSymbolKind,
        /// Conflicting symbol name.
        name: String,
        /// Module index of the first export.
        first_module: usize,
        /// Module index of the duplicate export.
        second_module: usize,
    },
    /// An imported function or region symbol has no matching export in any input module.
    UnresolvedSymbol {
        /// Zero-based index of the importing module.
        module_index: usize,
        /// Symbol kind (`Func` or `Region`).
        kind: LinkSymbolKind,
        /// Missing symbol name.
        name: String,
    },
    /// Explicit `--entry <name>` did not match any exported function.
    UnknownEntryExport {
        /// Requested entry export symbol name.
        name: String,
    },
    /// Selected entry function is not a valid 0-arity non-void entry point.
    InvalidEntryFunction {
        /// Reason the selected entry function was rejected.
        reason: &'static str,
    },
    /// Imported function signature (`arity`, parameter types, or return type) disagrees with export.
    FuncSigMismatch {
        /// Conflicting function symbol name.
        name: String,
        /// Zero-based index of the importing module.
        importer_module: usize,
        /// Zero-based index of the exporting module.
        exporter_module: usize,
    },
    /// Imported function remapped `FuncRegionContract` disagrees with the exported function's contract.
    FuncRegionEffectMismatch {
        /// Conflicting function symbol name.
        name: String,
        /// Zero-based index of the importing module.
        importer_module: usize,
        /// Zero-based index of the exporting module.
        exporter_module: usize,
    },
    /// Imported region `(elem, role, min_len, max_len)` disagrees with the exported region.
    RegionDeclMismatch {
        /// Conflicting region symbol name.
        name: String,
        /// Zero-based index of the importing module.
        importer_module: usize,
        /// Zero-based index of the exporting module.
        exporter_module: usize,
    },
    /// Imported channel `(capacity, kind, elem, region_max_len)` disagrees with the exported channel.
    ChanDeclMismatch {
        /// Conflicting channel symbol name.
        name: String,
        /// Zero-based index of the importing module.
        importer_module: usize,
        /// Zero-based index of the exporting module.
        exporter_module: usize,
    },
    /// Combined unique regions across linked modules exceed `MAX_REGION_SLOTS` (64).
    TooManyRegions {
        /// Total unique region slots needed.
        needed: usize,
        /// Maximum supported region slots (`64`).
        max: usize,
    },
    /// Combined unique channels across linked modules exceed `MAX_CHAN_SLOTS` (64).
    TooManyChannels {
        /// Total unique channel slots needed.
        needed: usize,
        /// Maximum supported channel slots (`64`).
        max: usize,
    },
    /// Linked modules declare multiple distinct `Input` or `Output` I/O regions.
    ConflictingIoRegion {
        /// Conflicting I/O region role (`Input` or `Output`).
        role: RegionRole,
    },
    /// Combined functions across linked modules exceed `u16` `func_id` space (`65_536`).
    TooManyFunctions {
        /// Total functions needed.
        needed: usize,
        /// Maximum supported function count (`65_536`).
        max: usize,
    },
    /// Deduplicated node-referenced proofs exceed the 1-based `u8` `proof_idx` ceiling (`255`).
    ProofIndexOverflow {
        /// Total unique node-referenced proofs required after relocation and deduplication.
        needed: usize,
        /// Maximum representable 1-based `u8` proof index (`255`).
        max: usize,
    },
    /// Inter-module or intra-module call cycle detected while `CAP_DIVERGE` is not granted.
    CycleWithoutDiverge,
    /// Combined linked binary exceeds a bounded section or identifier limit.
    ResourceLimitExceeded {
        /// Specific bounded limit exceeded.
        reason: &'static str,
    },
    /// Defense-in-depth failure if the final linked `.rl` image fails [`verify_program`] or [`verify_shared_library`].
    LinkedVerifyFailed(VerifyDiagnostic),
    /// Input module contains malformed Section 5d (`export_meta`) metadata.
    InvalidExportMetadata {
        /// Zero-based index of the offending input module.
        module_index: usize,
        /// Format decoding error.
        error: RulFormatError,
    },
    /// Two input modules declared the same Section 5d C-ABI exported symbol name.
    DuplicateCExport {
        /// Conflicting C-ABI symbol name.
        sym: String,
        /// Module index of the first C export declaration.
        first_module: usize,
        /// Module index of the conflicting C export declaration.
        second_module: usize,
    },
}

impl fmt::Display for LinkError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyInput => write!(f, "linker requires at least one input module"),
            Self::ModuleVerifyFailed {
                module_index,
                diagnostic,
            } => write!(f, "module #{module_index} failed verification: {diagnostic}"),
            Self::InvalidLinkMetadata {
                module_index,
                error,
            } => write!(f, "module #{module_index} has invalid link_meta: {error}"),
            Self::InvalidFfiMetadata {
                module_index,
                error,
            } => write!(f, "module #{module_index} has invalid ffi_meta: {error}"),
            Self::ConflictingFfiImport {
                lib,
                sym,
                first_module,
                second_module,
            } => write!(
                f,
                "conflicting FFI import ({lib}, {sym}) signatures between module #{first_module} and module #{second_module}"
            ),
            Self::UnsupportedColumnarModule { module_index } => write!(
                f,
                "module #{module_index} uses columnar arenas, which are unsupported by the v0.6 linker"
            ),
            Self::UnsupportedNonFunctionModule { module_index } => write!(
                f,
                "module #{module_index} contains no Func declarations; linker requires function modules"
            ),
            Self::CapabilityEscalation {
                module_index,
                module_cap,
                allowed_cap,
            } => write!(
                f,
                "capability escalation rejected: module #{module_index} requests {module_cap:#x}, exceeding allowed cap {allowed_cap:#x}"
            ),
            Self::DuplicateExport {
                kind,
                name,
                first_module,
                second_module,
            } => write!(
                f,
                "duplicate {kind:?} export '{name}' in modules #{first_module} and #{second_module}"
            ),
            Self::UnresolvedSymbol {
                module_index,
                kind,
                name,
            } => write!(
                f,
                "unresolved {kind:?} import '{name}' in module #{module_index}"
            ),
            Self::UnknownEntryExport { name } => {
                write!(f, "entry export function '{name}' not found in any module")
            }
            Self::InvalidEntryFunction { reason } => {
                write!(f, "invalid entry function: {reason}")
            }
            Self::FuncSigMismatch {
                name,
                importer_module,
                exporter_module,
            } => write!(
                f,
                "FuncSig mismatch for '{name}' between importer module #{importer_module} and exporter module #{exporter_module}"
            ),
            Self::FuncRegionEffectMismatch {
                name,
                importer_module,
                exporter_module,
            } => write!(
                f,
                "FuncRegionEffect contract mismatch for '{name}' between importer module #{importer_module} and exporter module #{exporter_module}"
            ),
            Self::RegionDeclMismatch {
                name,
                importer_module,
                exporter_module,
            } => write!(
                f,
                "RegionDecl mismatch for '{name}' between importer module #{importer_module} and exporter module #{exporter_module}"
            ),
            Self::ChanDeclMismatch {
                name,
                importer_module,
                exporter_module,
            } => write!(
                f,
                "ChanDecl mismatch for '{name}' between importer module #{importer_module} and exporter module #{exporter_module}"
            ),
            Self::TooManyRegions { needed, max } => {
                write!(f, "too many regions after linking: needed {needed}, max {max}")
            }
            Self::TooManyChannels { needed, max } => {
                write!(f, "too many channels after linking: needed {needed}, max {max}")
            }
            Self::ConflictingIoRegion { role } => {
                write!(f, "conflicting multiple {role:?} regions across linked modules")
            }
            Self::TooManyFunctions { needed, max } => {
                write!(f, "too many functions after linking: needed {needed}, max {max}")
            }
            Self::ProofIndexOverflow { needed, max } => write!(
                f,
                "node-referenced proof index overflow: needed {needed} unique proofs, max {max}"
            ),
            Self::CycleWithoutDiverge => write!(
                f,
                "call graph cycle detected across linked modules without CAP_DIVERGE"
            ),
            Self::ResourceLimitExceeded { reason } => {
                write!(f, "linker resource limit exceeded: {reason}")
            }
            Self::LinkedVerifyFailed(diag) => {
                write!(f, "linked program failed final verification: {diag}")
            }
            Self::InvalidExportMetadata {
                module_index,
                error,
            } => write!(f, "module #{module_index} has invalid export_meta: {error}"),
            Self::DuplicateCExport {
                sym,
                first_module,
                second_module,
            } => write!(
                f,
                "duplicate C-ABI export symbol '{sym}' across module #{first_module} and module #{second_module}"
            ),
        }
    }
}

impl std::error::Error for LinkError {}

struct RawCallTable {
    offset: u32,
    entry_count: u32,
}

struct ParsedModule {
    regions: [Option<RegionDeclInfo>; MAX_REGION_SLOTS],
    chans: [Option<ChanDeclInfo>; MAX_CHAN_SLOTS],
    func_sigs: Vec<FuncSigInfo>,
    func_contracts: Vec<FuncRegionContract>,
    func_proof_windows: Vec<(u32, u32)>,
    imported_funcs: Vec<Option<String>>,
    exported_funcs: Vec<(String, u16)>,
    imported_regions: [Option<String>; MAX_REGION_SLOTS],
    exported_regions: Vec<(String, u16)>,
    imported_chans: [Option<String>; MAX_CHAN_SLOTS],
    exported_chans: Vec<(String, u16)>,
    ffi_meta: FfiMetadata,
    export_meta: ExportMetadata,
    func_bodies: Vec<Option<Range<usize>>>,
    call_tables: Vec<RawCallTable>,
    seg_count: usize,
    br_table_count: usize,
}

struct DefinedFunc {
    module_index: usize,
    orig_func_id: u16,
    sig: FuncSigInfo,
    remapped_contract: FuncRegionContract,
    body_range: Range<usize>,
}

fn parse_and_verify_module(
    module_index: usize,
    prog: &RulProgram,
) -> Result<ParsedModule, LinkError> {
    if !prog.arenas.is_empty() {
        return Err(LinkError::UnsupportedColumnarModule { module_index });
    }
    let export_meta =
        prog.decode_export_meta()
            .map_err(|error| LinkError::InvalidExportMetadata {
                module_index,
                error,
            })?;
    verify_module(prog).map_err(|diagnostic| LinkError::ModuleVerifyFailed {
        module_index,
        diagnostic,
    })?;
    let link_meta = prog
        .decode_link_meta()
        .map_err(|error| LinkError::InvalidLinkMetadata {
            module_index,
            error,
        })?;
    let ffi_meta = prog
        .decode_ffi_meta()
        .map_err(|error| LinkError::InvalidFfiMetadata {
            module_index,
            error,
        })?;

    let regions = scan_region_decls(prog).map_err(|diagnostic| LinkError::ModuleVerifyFailed {
        module_index,
        diagnostic,
    })?;
    let chans = scan_chan_decls(prog).map_err(|diagnostic| LinkError::ModuleVerifyFailed {
        module_index,
        diagnostic,
    })?;
    let declared_mask = declared_region_mask(&regions);
    let func_sigs = scan_func_sigs(prog).map_err(|diagnostic| LinkError::ModuleVerifyFailed {
        module_index,
        diagnostic,
    })?;
    if func_sigs.is_empty() {
        return Err(LinkError::UnsupportedNonFunctionModule { module_index });
    }
    let func_contracts = scan_func_region_contracts(
        prog,
        &regions,
        declared_mask,
        &func_sigs,
        VerifyMode::Module,
    )
    .map_err(|diagnostic| LinkError::ModuleVerifyFailed {
        module_index,
        diagnostic,
    })?;

    let mut imported_funcs: Vec<Option<String>> = vec![None; func_sigs.len()];
    let mut exported_funcs: Vec<(String, u16)> = Vec::new();
    let mut imported_regions: [Option<String>; MAX_REGION_SLOTS] = std::array::from_fn(|_| None);
    let mut exported_regions: Vec<(String, u16)> = Vec::new();
    let mut imported_chans: [Option<String>; MAX_CHAN_SLOTS] = std::array::from_fn(|_| None);
    let mut exported_chans: Vec<(String, u16)> = Vec::new();

    for entry in link_meta.entries {
        match (entry.direction, entry.kind) {
            (LinkDirection::Import, LinkSymbolKind::Func) => {
                if let Some(slot) = imported_funcs.get_mut(usize::from(entry.local_id)) {
                    *slot = Some(entry.name);
                }
            }
            (LinkDirection::Export, LinkSymbolKind::Func) => {
                exported_funcs.push((entry.name, entry.local_id));
            }
            (LinkDirection::Import, LinkSymbolKind::Region) => {
                if let Some(slot) = imported_regions.get_mut(usize::from(entry.local_id)) {
                    *slot = Some(entry.name);
                }
            }
            (LinkDirection::Export, LinkSymbolKind::Region) => {
                exported_regions.push((entry.name, entry.local_id));
            }
            (LinkDirection::Import, LinkSymbolKind::Chan) => {
                if let Some(slot) = imported_chans.get_mut(usize::from(entry.local_id)) {
                    *slot = Some(entry.name);
                }
            }
            (LinkDirection::Export, LinkSymbolKind::Chan) => {
                exported_chans.push((entry.name, entry.local_id));
            }
        }
    }

    // Index each locally-defined Func body range [start..=end] in a single O(N) scan.
    let mut func_bodies: Vec<Option<Range<usize>>> = vec![None; func_sigs.len()];
    let mut ctrl_depth: usize = 0;
    let mut active_func: Option<(usize, usize)> = None;
    for (idx, frame) in prog.nodes.iter().enumerate() {
        match frame.opcode {
            Opcode::Func => {
                active_func = Some((frame.in_a as usize, idx));
                ctrl_depth = 1;
            }
            Opcode::Block | Opcode::Loop | Opcode::If => {
                ctrl_depth = ctrl_depth.saturating_add(1);
            }
            Opcode::End => {
                ctrl_depth = ctrl_depth.saturating_sub(1);
                if ctrl_depth == 0 {
                    if let Some((fid, start)) = active_func.take() {
                        if let Some(slot) = func_bodies.get_mut(fid) {
                            *slot = Some(start..(idx + 1));
                        }
                    }
                }
            }
            _ => {}
        }
    }

    // Count const_data tables, index CallTables by dense table_id, and capture any FuncProofBase windows in O(proofs).
    let proof_count_u32 = u32::try_from(prog.proofs.len()).unwrap_or(u32::MAX);
    let default_window_len = proof_count_u32.min(255);
    let mut func_proof_windows: Vec<(u32, u32)> = vec![(0, default_window_len); func_sigs.len()];
    let mut seg_count: usize = 0;
    let mut br_table_count: usize = 0;
    let mut raw_call_tables: Vec<(u16, RawCallTable)> = Vec::new();
    for proof in &prog.proofs {
        match proof.rule_kind {
            ProofRuleKind::ConstDataSeg => seg_count = seg_count.saturating_add(1),
            ProofRuleKind::BrTableSpec => br_table_count = br_table_count.saturating_add(1),
            ProofRuleKind::CallTable => {
                raw_call_tables.push((
                    proof.target_arena,
                    RawCallTable {
                        offset: proof.bound_lo,
                        entry_count: proof.bound_hi,
                    },
                ));
            }
            ProofRuleKind::FuncProofBase => {
                if let Some(slot) = func_proof_windows.get_mut(usize::from(proof.target_arena)) {
                    *slot = (proof.bound_lo, proof.bound_hi);
                }
            }
            _ => {}
        }
    }
    let mut call_tables: Vec<RawCallTable> = Vec::with_capacity(raw_call_tables.len());
    for _ in 0..raw_call_tables.len() {
        call_tables.push(RawCallTable {
            offset: 0,
            entry_count: 0,
        });
    }
    for (tid, ct) in raw_call_tables {
        if let Some(slot) = call_tables.get_mut(usize::from(tid)) {
            *slot = ct;
        }
    }

    Ok(ParsedModule {
        regions,
        chans,
        func_sigs,
        func_contracts,
        func_proof_windows,
        imported_funcs,
        exported_funcs,
        imported_regions,
        exported_regions,
        imported_chans,
        exported_chans,
        ffi_meta,
        export_meta,
        func_bodies,
        call_tables,
        seg_count,
        br_table_count,
    })
}

fn remap_region_mask(mut mask: u64, map: &[Option<u16>; MAX_REGION_SLOTS]) -> u64 {
    let mut out: u64 = 0;
    while mask != 0 {
        let bit_idx = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        if let Some(Some(global_slot)) = map.get(bit_idx) {
            out |= 1u64 << *global_slot;
        }
    }
    out
}

fn remap_contract(
    c: FuncRegionContract,
    map: &[Option<u16>; MAX_REGION_SLOTS],
) -> FuncRegionContract {
    FuncRegionContract {
        dom_mask: remap_region_mask(c.dom_mask, map),
        pre_owned: remap_region_mask(c.pre_owned, map),
        pre_leased: remap_region_mask(c.pre_leased, map),
        post_owned: remap_region_mask(c.post_owned, map),
        post_leased: remap_region_mask(c.post_leased, map),
        has_main_only_ffi: c.has_main_only_ffi,
        has_worker_safe_ffi: c.has_worker_safe_ffi,
    }
}

fn order_functions_deterministic(
    modules: &[RulProgram],
    parsed: &[ParsedModule],
    defined_funcs: &[DefinedFunc],
    local_func_to_def: &[Vec<usize>],
    entry_def_id: Option<usize>,
    allow_diverge: bool,
) -> Result<Vec<usize>, LinkError> {
    let v_count = defined_funcs.len();
    if allow_diverge {
        let mut ordered = Vec::with_capacity(v_count);
        for def_id in 0..v_count {
            if Some(def_id) != entry_def_id {
                ordered.push(def_id);
            }
        }
        if let Some(eid) = entry_def_id {
            ordered.push(eid);
        }
        return Ok(ordered);
    }

    // Build callee -> caller dependency graph in O(total nodes + total const_data + E).
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); v_count];
    let mut in_degree: Vec<usize> = vec![0; v_count];
    let mut seen_callees: HashSet<usize> = HashSet::new();
    let mut seen_tables: HashSet<u16> = HashSet::new();

    for (caller_def, df) in defined_funcs.iter().enumerate() {
        seen_callees.clear();
        seen_tables.clear();
        let m = df.module_index;
        let Some(prog) = modules.get(m) else {
            continue;
        };
        let Some(pm) = parsed.get(m) else {
            continue;
        };
        let Some(f2d) = local_func_to_def.get(m) else {
            continue;
        };
        let Some(body_nodes) = prog.nodes.get(df.body_range.clone()) else {
            continue;
        };

        for frame in body_nodes {
            match frame.opcode {
                Opcode::Call | Opcode::TaskSpawn => {
                    if let Some(&callee_def) = f2d.get(frame.in_a as usize) {
                        if seen_callees.insert(callee_def) {
                            if let Some(list) = adj.get_mut(callee_def) {
                                list.push(caller_def);
                            }
                            if let Some(deg) = in_degree.get_mut(caller_def) {
                                *deg = deg.saturating_add(1);
                            }
                        }
                    }
                }
                Opcode::CallIndirect => {
                    let (table_id_u32, _) = frame.decode_in_a_u16_pair();
                    if let Ok(table_id) = u16::try_from(table_id_u32) {
                        if seen_tables.insert(table_id) {
                            if let Some(ct) = pm.call_tables.get(usize::from(table_id)) {
                                let lo = ct.offset as usize;
                                let hi =
                                    lo.saturating_add((ct.entry_count as usize).saturating_mul(4));
                                if let Some(slice) = prog.const_data.get(lo..hi) {
                                    for chunk in slice.as_chunks::<4>().0 {
                                        let orig_fid = u32::from_le_bytes(*chunk);
                                        if let Some(&callee_def) = f2d.get(orig_fid as usize) {
                                            if seen_callees.insert(callee_def) {
                                                if let Some(list) = adj.get_mut(callee_def) {
                                                    list.push(caller_def);
                                                }
                                                if let Some(deg) = in_degree.get_mut(caller_def) {
                                                    *deg = deg.saturating_add(1);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }

    // Deterministic min-heap Kahn topological sort keyed by (module_index, orig_func_id).
    // Give `entry_def_id` the maximal sort key so it always pops last whenever no cycle exists
    // and no other function depends on `entry_def_id`.
    let make_key = |def_id: usize| -> (usize, u16, usize) {
        if Some(def_id) == entry_def_id {
            (usize::MAX, u16::MAX, def_id)
        } else if let Some(df) = defined_funcs.get(def_id) {
            (df.module_index, df.orig_func_id, def_id)
        } else {
            (usize::MAX, u16::MAX, def_id)
        }
    };

    let mut heap: BinaryHeap<Reverse<(usize, u16, usize)>> = BinaryHeap::new();
    for (def_id, &deg) in in_degree.iter().enumerate() {
        if deg == 0 {
            heap.push(Reverse(make_key(def_id)));
        }
    }

    let mut ordered = Vec::with_capacity(v_count);
    while let Some(Reverse((_, _, u))) = heap.pop() {
        ordered.push(u);
        if let Some(neighbors) = adj.get(u) {
            for &v in neighbors {
                if let Some(deg) = in_degree.get_mut(v) {
                    *deg = deg.saturating_sub(1);
                    if *deg == 0 {
                        heap.push(Reverse(make_key(v)));
                    }
                }
            }
        }
    }

    if ordered.len() != v_count {
        return Err(LinkError::CycleWithoutDiverge);
    }
    if let Some(eid) = entry_def_id {
        if ordered.last().copied() != Some(eid) {
            return Err(LinkError::InvalidEntryFunction {
                reason: "entry function cannot be called by another function without CAP_DIVERGE",
            });
        }
    }
    Ok(ordered)
}

fn relocate_node_proof(
    orig: ProofEntry,
    region_map: &[Option<u16>; MAX_REGION_SLOTS],
    seg_map: &[u16],
) -> Result<ProofEntry, LinkError> {
    let mut relocated = orig;
    match orig.rule_kind {
        ProofRuleKind::RegionIndexInBounds => {
            let new_slot = region_map
                .get(usize::from(orig.target_arena))
                .and_then(|s| *s)
                .ok_or(LinkError::ResourceLimitExceeded {
                    reason: "RegionIndexInBounds target slot missing from region relocation table",
                })?;
            relocated.target_arena = new_slot;
        }
        ProofRuleKind::ConstDataInBounds => {
            let new_seg = seg_map.get(usize::from(orig.target_arena)).copied().ok_or(
                LinkError::ResourceLimitExceeded {
                    reason: "ConstDataInBounds target seg_id missing from segment relocation table",
                },
            )?;
            relocated.target_arena = new_seg;
        }
        ProofRuleKind::SliceBounds
        | ProofRuleKind::GatherIndexInBounds
        | ProofRuleKind::BlockSig
        | ProofRuleKind::LoopBound => {}
        ProofRuleKind::FuncSig
        | ProofRuleKind::RegionDecl
        | ProofRuleKind::FuncRegionEffect
        | ProofRuleKind::ConstDataSeg
        | ProofRuleKind::BrTableSpec
        | ProofRuleKind::CallTable
        | ProofRuleKind::ChanDecl
        | ProofRuleKind::FuncProofBase => {
            return Err(LinkError::ResourceLimitExceeded {
                reason: "node proof_idx referenced a non-node proof rule kind",
            });
        }
    }
    Ok(relocated)
}

/// Links one or more separately verified Rul modules into a single self-contained, verified `.rl` executable.
///
/// # Errors
/// Returns a typed [`LinkError`] if any module fails verification, requests capabilities above the
/// allowed ceiling, has unresolved/duplicate/mismatched symbols, exceeds region/proof/function bounds,
/// or forms a call cycle without [`CAP_DIVERGE`].
pub fn link_modules(
    modules: &[RulProgram],
    options: &LinkOptions,
) -> Result<LinkReport, LinkError> {
    link_modules_core(modules, options, false)
}

/// Links one or more separately verified Rul modules into a single self-contained, verified `.rl`
/// `v1.1` C-ABI shared library (`Section 5d RLFX` v1) without requiring a dummy `arity == 0`
/// standalone executable entry function.
///
/// Relocates every module's `ExportMetadata` (`func_id` and `CallerBuf*` region slots), rejects
/// duplicate C export symbols ([`LinkError::DuplicateCExport`]), enforces zero silent capability
/// escalation against `capability_mask` (defaulting to the last input module's capability mask),
/// and verifies the linked output via [`verify_shared_library`].
///
/// # Errors
/// Returns a typed [`LinkError`] if any module fails verification, has malformed/conflicting
/// metadata, escalates capabilities, has unresolved symbols, or fails post-link shared-library
/// verification.
pub fn link_shared_modules(
    modules: &[RulProgram],
    capability_mask: Option<u64>,
) -> Result<LinkReport, LinkError> {
    let options = LinkOptions {
        entry_export: None,
        capability_mask,
    };
    link_modules_core(modules, &options, true)
}

#[expect(
    clippy::too_many_lines,
    reason = "linear multi-stage module linker with explicit fail-closed validation and relocation"
)]
fn link_modules_core(
    modules: &[RulProgram],
    options: &LinkOptions,
    shared_mode: bool,
) -> Result<LinkReport, LinkError> {
    if modules.is_empty() {
        return Err(LinkError::EmptyInput);
    }

    // Stage 1: Verify every input module via `verify_module` and parse its interface.
    let mut parsed: Vec<ParsedModule> = Vec::with_capacity(modules.len());
    for (mod_idx, prog) in modules.iter().enumerate() {
        parsed.push(parse_and_verify_module(mod_idx, prog)?);
    }

    // Stage 2: Build global export registry (rejecting duplicate exports).
    let mut func_exports: HashMap<String, (usize, u16)> = HashMap::new();
    let mut region_exports: HashMap<String, (usize, u16)> = HashMap::new();
    let mut chan_exports: HashMap<String, (usize, u16)> = HashMap::new();
    for (mod_idx, pm) in parsed.iter().enumerate() {
        for (name, local_id) in &pm.exported_funcs {
            if let Some(&(first_module, _)) = func_exports.get(name) {
                return Err(LinkError::DuplicateExport {
                    kind: LinkSymbolKind::Func,
                    name: name.clone(),
                    first_module,
                    second_module: mod_idx,
                });
            }
            func_exports.insert(name.clone(), (mod_idx, *local_id));
        }
        for (name, local_slot) in &pm.exported_regions {
            if let Some(&(first_module, _)) = region_exports.get(name) {
                return Err(LinkError::DuplicateExport {
                    kind: LinkSymbolKind::Region,
                    name: name.clone(),
                    first_module,
                    second_module: mod_idx,
                });
            }
            region_exports.insert(name.clone(), (mod_idx, *local_slot));
        }
        for (name, local_slot) in &pm.exported_chans {
            if let Some(&(first_module, _)) = chan_exports.get(name) {
                return Err(LinkError::DuplicateExport {
                    kind: LinkSymbolKind::Chan,
                    name: name.clone(),
                    first_module,
                    second_module: mod_idx,
                });
            }
            chan_exports.insert(name.clone(), (mod_idx, *local_slot));
        }
    }

    // Stage 3: Select entry function (executable mode) and enforce zero silent capability escalation.
    let entry_target: Option<(usize, u16)> = if shared_mode {
        None
    } else if let Some(ref entry_name) = options.entry_export {
        Some(func_exports.get(entry_name).copied().ok_or_else(|| {
            LinkError::UnknownEntryExport {
                name: entry_name.clone(),
            }
        })?)
    } else {
        let last_mod = modules.len() - 1;
        let last_pm = parsed.get(last_mod).ok_or(LinkError::EmptyInput)?;
        let mut last_local_fid: Option<u16> = None;
        for (fid, imp) in last_pm.imported_funcs.iter().enumerate() {
            if imp.is_none() {
                last_local_fid = u16::try_from(fid).ok();
            }
        }
        let fid = last_local_fid.ok_or(LinkError::InvalidEntryFunction {
            reason: "entry module defines no local function",
        })?;
        Some((last_mod, fid))
    };

    let cap_source_mod_idx = entry_target.map_or(modules.len() - 1, |(m, _)| m);
    let entry_module_cap = modules
        .get(cap_source_mod_idx)
        .map_or(0, |prog| prog.capability_mask);
    let final_cap = options.capability_mask.unwrap_or(entry_module_cap);
    for (mod_idx, prog) in modules.iter().enumerate() {
        if (prog.capability_mask & !final_cap) != 0 {
            return Err(LinkError::CapabilityEscalation {
                module_index: mod_idx,
                module_cap: prog.capability_mask,
                allowed_cap: final_cap,
            });
        }
    }

    // Validate entry function arity, return type, and Owned entry precondition (executable mode only).
    if let Some((entry_mod_idx, entry_orig_func_id)) = entry_target {
        let entry_pm = parsed
            .get(entry_mod_idx)
            .ok_or(LinkError::InvalidEntryFunction {
                reason: "entry module index out of bounds",
            })?;
        let entry_sig = entry_pm
            .func_sigs
            .get(usize::from(entry_orig_func_id))
            .copied()
            .ok_or(LinkError::InvalidEntryFunction {
                reason: "entry function signature missing",
            })?;
        if entry_sig.arity != 0 {
            return Err(LinkError::InvalidEntryFunction {
                reason: "entry function must have arity 0",
            });
        }
        if entry_sig.ret_elem.is_none() {
            return Err(LinkError::InvalidEntryFunction {
                reason: "entry function must have a non-void return type",
            });
        }
        let entry_contract = entry_pm
            .func_contracts
            .get(usize::from(entry_orig_func_id))
            .copied()
            .ok_or(LinkError::InvalidEntryFunction {
                reason: "entry function region contract missing",
            })?;
        if (entry_contract.pre_owned & entry_contract.dom_mask) != entry_contract.dom_mask
            || entry_contract.pre_leased != 0
        {
            return Err(LinkError::InvalidEntryFunction {
                reason:
                    "entry function precondition must be Owned for every region in its footprint",
            });
        }
    }

    // Stage 4: Allocate global region slots for non-imported regions and resolve imported regions.
    let mut region_maps: Vec<[Option<u16>; MAX_REGION_SLOTS]> =
        vec![[None; MAX_REGION_SLOTS]; modules.len()];
    let mut global_regions: Vec<RegionDeclInfo> = Vec::new();
    let mut has_input_region = false;
    let mut has_output_region = false;

    for (mod_idx, pm) in parsed.iter().enumerate() {
        for slot in 0..MAX_REGION_SLOTS {
            let Some(decl) = pm.regions.get(slot).and_then(|r| *r) else {
                continue;
            };
            if pm
                .imported_regions
                .get(slot)
                .and_then(Option::as_ref)
                .is_some()
            {
                continue;
            }
            if global_regions.len() >= MAX_REGION_SLOTS {
                return Err(LinkError::TooManyRegions {
                    needed: global_regions.len() + 1,
                    max: MAX_REGION_SLOTS,
                });
            }
            match decl.role {
                RegionRole::Plain => {}
                RegionRole::Input => {
                    if has_input_region {
                        return Err(LinkError::ConflictingIoRegion {
                            role: RegionRole::Input,
                        });
                    }
                    has_input_region = true;
                }
                RegionRole::Output => {
                    if has_output_region {
                        return Err(LinkError::ConflictingIoRegion {
                            role: RegionRole::Output,
                        });
                    }
                    has_output_region = true;
                }
            }
            let global_slot =
                u16::try_from(global_regions.len()).map_err(|_e| LinkError::TooManyRegions {
                    needed: global_regions.len() + 1,
                    max: MAX_REGION_SLOTS,
                })?;
            global_regions.push(RegionDeclInfo {
                slot: global_slot,
                min_len: decl.min_len,
                max_len: decl.max_len,
                elem: decl.elem,
                role: decl.role,
            });
            if let Some(rmap) = region_maps.get_mut(mod_idx) {
                if let Some(entry) = rmap.get_mut(slot) {
                    *entry = Some(global_slot);
                }
            }
        }
    }

    for (mod_idx, pm) in parsed.iter().enumerate() {
        for slot in 0..MAX_REGION_SLOTS {
            let Some(imp_name) = pm.imported_regions.get(slot).and_then(Option::as_ref) else {
                continue;
            };
            let local_decl =
                pm.regions
                    .get(slot)
                    .and_then(|r| *r)
                    .ok_or(LinkError::ResourceLimitExceeded {
                        reason: "imported region slot missing RegionDecl",
                    })?;
            let &(exp_mod, exp_slot) =
                region_exports
                    .get(imp_name)
                    .ok_or_else(|| LinkError::UnresolvedSymbol {
                        module_index: mod_idx,
                        kind: LinkSymbolKind::Region,
                        name: imp_name.clone(),
                    })?;
            let global_slot = region_maps
                .get(exp_mod)
                .and_then(|rmap| rmap.get(usize::from(exp_slot)))
                .and_then(|s| *s)
                .ok_or(LinkError::ResourceLimitExceeded {
                    reason: "exported region missing global slot allocation",
                })?;
            let exp_decl = global_regions
                .get(usize::from(global_slot))
                .copied()
                .ok_or(LinkError::ResourceLimitExceeded {
                    reason: "global region slot out of range",
                })?;
            if local_decl.elem != exp_decl.elem
                || local_decl.role != exp_decl.role
                || local_decl.min_len != exp_decl.min_len
                || local_decl.max_len != exp_decl.max_len
            {
                return Err(LinkError::RegionDeclMismatch {
                    name: imp_name.clone(),
                    importer_module: mod_idx,
                    exporter_module: exp_mod,
                });
            }
            if let Some(rmap) = region_maps.get_mut(mod_idx) {
                if let Some(entry) = rmap.get_mut(slot) {
                    *entry = Some(global_slot);
                }
            }
        }
    }

    // Stage 4b: Allocate global channel slots for non-imported channels and resolve imported channels.
    let mut chan_maps: Vec<[Option<u16>; MAX_CHAN_SLOTS]> =
        vec![[None; MAX_CHAN_SLOTS]; modules.len()];
    let mut global_chans: Vec<ChanDeclInfo> = Vec::new();

    for (mod_idx, pm) in parsed.iter().enumerate() {
        for slot in 0..MAX_CHAN_SLOTS {
            let Some(decl) = pm.chans.get(slot).and_then(|c| *c) else {
                continue;
            };
            if pm
                .imported_chans
                .get(slot)
                .and_then(Option::as_ref)
                .is_some()
            {
                continue;
            }
            if global_chans.len() >= MAX_CHAN_SLOTS {
                return Err(LinkError::TooManyChannels {
                    needed: global_chans.len() + 1,
                    max: MAX_CHAN_SLOTS,
                });
            }
            let global_slot =
                u16::try_from(global_chans.len()).map_err(|_e| LinkError::TooManyChannels {
                    needed: global_chans.len() + 1,
                    max: MAX_CHAN_SLOTS,
                })?;
            global_chans.push(ChanDeclInfo {
                slot: global_slot,
                capacity: decl.capacity,
                kind: decl.kind,
                elem: decl.elem,
                region_max_len: decl.region_max_len,
            });
            if let Some(cmap) = chan_maps.get_mut(mod_idx) {
                if let Some(entry) = cmap.get_mut(slot) {
                    *entry = Some(global_slot);
                }
            }
        }
    }

    for (mod_idx, pm) in parsed.iter().enumerate() {
        for slot in 0..MAX_CHAN_SLOTS {
            let Some(imp_name) = pm.imported_chans.get(slot).and_then(Option::as_ref) else {
                continue;
            };
            let local_decl =
                pm.chans
                    .get(slot)
                    .and_then(|c| *c)
                    .ok_or(LinkError::ResourceLimitExceeded {
                        reason: "imported channel slot missing ChanDecl",
                    })?;
            let &(exp_mod, exp_slot) =
                chan_exports
                    .get(imp_name)
                    .ok_or_else(|| LinkError::UnresolvedSymbol {
                        module_index: mod_idx,
                        kind: LinkSymbolKind::Chan,
                        name: imp_name.clone(),
                    })?;
            let global_slot = chan_maps
                .get(exp_mod)
                .and_then(|cmap| cmap.get(usize::from(exp_slot)))
                .and_then(|s| *s)
                .ok_or(LinkError::ResourceLimitExceeded {
                    reason: "exported channel missing global slot allocation",
                })?;
            let exp_decl = global_chans.get(usize::from(global_slot)).copied().ok_or(
                LinkError::ResourceLimitExceeded {
                    reason: "global channel slot out of range",
                },
            )?;
            if local_decl.capacity != exp_decl.capacity
                || local_decl.kind != exp_decl.kind
                || local_decl.elem != exp_decl.elem
                || local_decl.region_max_len != exp_decl.region_max_len
            {
                return Err(LinkError::ChanDeclMismatch {
                    name: imp_name.clone(),
                    importer_module: mod_idx,
                    exporter_module: exp_mod,
                });
            }
            if let Some(cmap) = chan_maps.get_mut(mod_idx) {
                if let Some(entry) = cmap.get_mut(slot) {
                    *entry = Some(global_slot);
                }
            }
        }
    }

    // Stage 4c: Deduplicate Section 5c FFI imports across modules and check signature agreement.
    let mut global_ffi_libs: Vec<String> = Vec::new();
    let mut global_ffi_lib_map: HashMap<String, u16> = HashMap::new();
    let mut global_ffi_imports: Vec<FfiImport> = Vec::new();
    let mut global_ffi_import_map: HashMap<(String, String), (u16, usize)> = HashMap::new();
    let mut ffi_maps: Vec<Vec<u16>> = Vec::with_capacity(modules.len());

    for (mod_idx, pm) in parsed.iter().enumerate() {
        let mut mod_ffi_map: Vec<u16> = Vec::with_capacity(pm.ffi_meta.imports.len());
        for imp in &pm.ffi_meta.imports {
            let lib_name = pm.ffi_meta.libs.get(usize::from(imp.lib_idx)).ok_or(
                LinkError::ResourceLimitExceeded {
                    reason: "FFI import lib_idx out of bounds in parsed module",
                },
            )?;
            let key = (lib_name.clone(), imp.sym.clone());
            if let Some(&(existing_gid, first_module)) = global_ffi_import_map.get(&key) {
                let existing = global_ffi_imports.get(usize::from(existing_gid)).ok_or(
                    LinkError::ResourceLimitExceeded {
                        reason: "global FFI import index out of bounds",
                    },
                )?;
                if existing.arity != imp.arity
                    || existing.params != imp.params
                    || existing.ret != imp.ret
                    || existing.import_flags != imp.import_flags
                {
                    return Err(LinkError::ConflictingFfiImport {
                        lib: lib_name.clone(),
                        sym: imp.sym.clone(),
                        first_module,
                        second_module: mod_idx,
                    });
                }
                mod_ffi_map.push(existing_gid);
            } else {
                let global_lib_idx =
                    if let Some(&existing_lib_idx) = global_ffi_lib_map.get(lib_name) {
                        existing_lib_idx
                    } else {
                        if global_ffi_libs.len() >= MAX_FFI_LIBS {
                            return Err(LinkError::ResourceLimitExceeded {
                                reason: "combined FFI library count exceeds MAX_FFI_LIBS (4096)",
                            });
                        }
                        let next_lib = u16::try_from(global_ffi_libs.len()).map_err(|_e| {
                            LinkError::ResourceLimitExceeded {
                                reason: "combined FFI library count exceeds u16::MAX",
                            }
                        })?;
                        global_ffi_libs.push(lib_name.clone());
                        global_ffi_lib_map.insert(lib_name.clone(), next_lib);
                        next_lib
                    };
                if global_ffi_imports.len() >= MAX_FFI_IMPORTS {
                    return Err(LinkError::ResourceLimitExceeded {
                        reason: "combined FFI import count exceeds MAX_FFI_IMPORTS (4096)",
                    });
                }
                let global_id = u16::try_from(global_ffi_imports.len()).map_err(|_e| {
                    LinkError::ResourceLimitExceeded {
                        reason: "combined FFI import count exceeds u16::MAX",
                    }
                })?;
                global_ffi_imports.push(FfiImport {
                    lib_idx: global_lib_idx,
                    sym: imp.sym.clone(),
                    arity: imp.arity,
                    params: imp.params,
                    ret: imp.ret,
                    import_flags: imp.import_flags,
                });
                global_ffi_import_map.insert(key, (global_id, mod_idx));
                mod_ffi_map.push(global_id);
            }
        }
        ffi_maps.push(mod_ffi_map);
    }

    let linked_ffi_meta = FfiMetadata {
        libs: global_ffi_libs,
        imports: global_ffi_imports,
    }
    .to_bytes()
    .map_err(|_e| LinkError::ResourceLimitExceeded {
        reason: "combined Section 5c ffi_meta exceeds MAX_FFI_META_BYTES (2 MiB)",
    })?;

    // Stage 5: Collect locally-defined functions and resolve imported functions with exact sig & contract checks.
    let mut defined_funcs: Vec<DefinedFunc> = Vec::new();
    let mut local_func_to_def: Vec<Vec<usize>> = Vec::with_capacity(modules.len());
    for (mod_idx, pm) in parsed.iter().enumerate() {
        let mut map = vec![0usize; pm.func_sigs.len()];
        let rmap = region_maps
            .get(mod_idx)
            .ok_or(LinkError::ResourceLimitExceeded {
                reason: "missing region map",
            })?;
        for (fid, &sig) in pm.func_sigs.iter().enumerate() {
            if pm
                .imported_funcs
                .get(fid)
                .and_then(Option::as_ref)
                .is_some()
            {
                continue;
            }
            let body_range = pm
                .func_bodies
                .get(fid)
                .and_then(Option::as_ref)
                .cloned()
                .ok_or(LinkError::ResourceLimitExceeded {
                    reason: "locally-defined function missing Func body",
                })?;
            let local_contract =
                pm.func_contracts
                    .get(fid)
                    .copied()
                    .ok_or(LinkError::ResourceLimitExceeded {
                        reason: "locally-defined function missing FuncRegionContract",
                    })?;
            let remapped_contract = remap_contract(local_contract, rmap);
            let orig_func_id = u16::try_from(fid).map_err(|_e| LinkError::TooManyFunctions {
                needed: fid + 1,
                max: usize::from(u16::MAX) + 1,
            })?;
            let def_id = defined_funcs.len();
            defined_funcs.push(DefinedFunc {
                module_index: mod_idx,
                orig_func_id,
                sig,
                remapped_contract,
                body_range,
            });
            if let Some(slot) = map.get_mut(fid) {
                *slot = def_id;
            }
        }
        local_func_to_def.push(map);
    }

    if defined_funcs.len() > usize::from(u16::MAX) + 1 {
        return Err(LinkError::TooManyFunctions {
            needed: defined_funcs.len(),
            max: usize::from(u16::MAX) + 1,
        });
    }

    for (mod_idx, pm) in parsed.iter().enumerate() {
        let rmap = region_maps
            .get(mod_idx)
            .ok_or(LinkError::ResourceLimitExceeded {
                reason: "missing region map",
            })?;
        for (fid, imp_opt) in pm.imported_funcs.iter().enumerate() {
            let Some(ref imp_name) = imp_opt else {
                continue;
            };
            let &(exp_mod, exp_orig_id) =
                func_exports
                    .get(imp_name)
                    .ok_or_else(|| LinkError::UnresolvedSymbol {
                        module_index: mod_idx,
                        kind: LinkSymbolKind::Func,
                        name: imp_name.clone(),
                    })?;
            let exp_def_id = local_func_to_def
                .get(exp_mod)
                .and_then(|m| m.get(usize::from(exp_orig_id)))
                .copied()
                .ok_or(LinkError::ResourceLimitExceeded {
                    reason: "exported function missing definition index",
                })?;
            let exp_df = defined_funcs
                .get(exp_def_id)
                .ok_or(LinkError::ResourceLimitExceeded {
                    reason: "exported function definition out of range",
                })?;
            let imp_sig =
                pm.func_sigs
                    .get(fid)
                    .copied()
                    .ok_or(LinkError::ResourceLimitExceeded {
                        reason: "imported function missing FuncSig",
                    })?;
            if !func_sig_matches(imp_sig, exp_df.sig) {
                return Err(LinkError::FuncSigMismatch {
                    name: imp_name.clone(),
                    importer_module: mod_idx,
                    exporter_module: exp_mod,
                });
            }
            let imp_contract =
                pm.func_contracts
                    .get(fid)
                    .copied()
                    .ok_or(LinkError::ResourceLimitExceeded {
                        reason: "imported function missing FuncRegionContract",
                    })?;
            let imp_remapped = remap_contract(imp_contract, rmap);
            if imp_remapped != exp_df.remapped_contract {
                return Err(LinkError::FuncRegionEffectMismatch {
                    name: imp_name.clone(),
                    importer_module: mod_idx,
                    exporter_module: exp_mod,
                });
            }
            if let Some(m) = local_func_to_def.get_mut(mod_idx) {
                if let Some(slot) = m.get_mut(fid) {
                    *slot = exp_def_id;
                }
            }
        }
    }

    // Stage 6: Deterministically order linked functions (placing entry last in executable mode).
    let entry_def_id: Option<usize> = match entry_target {
        Some((entry_mod_idx, entry_orig_func_id)) => Some(
            local_func_to_def
                .get(entry_mod_idx)
                .and_then(|m| m.get(usize::from(entry_orig_func_id)))
                .copied()
                .ok_or(LinkError::InvalidEntryFunction {
                    reason: "entry function definition not found",
                })?,
        ),
        None => None,
    };
    let allow_diverge = (final_cap & CAP_DIVERGE) != 0;
    let ordered = order_functions_deterministic(
        modules,
        &parsed,
        &defined_funcs,
        &local_func_to_def,
        entry_def_id,
        allow_diverge,
    )?;

    let mut def_to_final: Vec<u16> = vec![0; defined_funcs.len()];
    for (final_idx, &def_id) in ordered.iter().enumerate() {
        let final_u16 = u16::try_from(final_idx).map_err(|_e| LinkError::TooManyFunctions {
            needed: ordered.len(),
            max: usize::from(u16::MAX) + 1,
        })?;
        if let Some(slot) = def_to_final.get_mut(def_id) {
            *slot = final_u16;
        }
    }

    let mut func_maps: Vec<Vec<u16>> = Vec::with_capacity(modules.len());
    for f2d in &local_func_to_def {
        let mut fmap = Vec::with_capacity(f2d.len());
        for &def_id in f2d {
            let final_id =
                def_to_final
                    .get(def_id)
                    .copied()
                    .ok_or(LinkError::ResourceLimitExceeded {
                        reason: "function mapping out of range",
                    })?;
            fmap.push(final_id);
        }
        func_maps.push(fmap);
    }

    // Stage 7: Concatenate and relocate Section 5a (`const_data`), `ConstDataSeg`, `BrTableSpec`, and `CallTable`.
    let mut linked_const_data: Vec<u8> = Vec::new();
    let mut linked_const_table_proofs: Vec<ProofEntry> = Vec::new();
    let mut seg_maps: Vec<Vec<u16>> = Vec::with_capacity(modules.len());
    let mut br_table_maps: Vec<Vec<u32>> = Vec::with_capacity(modules.len());
    let mut call_table_maps: Vec<Vec<u16>> = Vec::with_capacity(modules.len());
    let mut next_seg_id: u32 = 0;
    let mut next_br_table_id: u32 = 0;
    let mut next_call_table_id: u32 = 0;

    for (mod_idx, prog) in modules.iter().enumerate() {
        let pm = parsed
            .get(mod_idx)
            .ok_or(LinkError::ResourceLimitExceeded {
                reason: "missing parsed module",
            })?;
        let fmap = func_maps
            .get(mod_idx)
            .ok_or(LinkError::ResourceLimitExceeded {
                reason: "missing function relocation map",
            })?;
        let mut seg_map = vec![0u16; pm.seg_count];
        let mut br_map = vec![0u32; pm.br_table_count];
        let mut ct_map = vec![0u16; pm.call_tables.len()];

        for proof in &prog.proofs {
            match proof.rule_kind {
                ProofRuleKind::ConstDataSeg => {
                    let new_seg = u16::try_from(next_seg_id).map_err(|_e| {
                        LinkError::ResourceLimitExceeded {
                            reason: "combined ConstDataSeg count exceeds u16::MAX",
                        }
                    })?;
                    next_seg_id = next_seg_id.saturating_add(1);
                    if let Some(slot) = seg_map.get_mut(usize::from(proof.target_arena)) {
                        *slot = new_seg;
                    }
                    let new_off = u32::try_from(linked_const_data.len()).map_err(|_e| {
                        LinkError::ResourceLimitExceeded {
                            reason: "combined const_data exceeds u32::MAX bytes",
                        }
                    })?;
                    let lo = proof.bound_lo as usize;
                    let hi = lo.saturating_add(proof.bound_hi as usize);
                    let slice =
                        prog.const_data
                            .get(lo..hi)
                            .ok_or(LinkError::ResourceLimitExceeded {
                                reason: "ConstDataSeg slice out of bounds",
                            })?;
                    linked_const_data.extend_from_slice(slice);
                    if linked_const_data.len() > (MAX_CONST_DATA_BYTES as usize) {
                        return Err(LinkError::ResourceLimitExceeded {
                            reason: "combined const_data exceeds MAX_CONST_DATA_BYTES (8 MiB)",
                        });
                    }
                    linked_const_table_proofs.push(ProofEntry::const_data_seg(
                        new_seg,
                        new_off,
                        proof.bound_hi,
                    ));
                }
                ProofRuleKind::BrTableSpec => {
                    let new_br = next_br_table_id;
                    next_br_table_id = next_br_table_id.checked_add(1).ok_or(
                        LinkError::ResourceLimitExceeded {
                            reason: "combined BrTableSpec count exceeds u32::MAX",
                        },
                    )?;
                    if let Some(slot) = br_map.get_mut(proof.witness_node as usize) {
                        *slot = new_br;
                    }
                    let new_off = u32::try_from(linked_const_data.len()).map_err(|_e| {
                        LinkError::ResourceLimitExceeded {
                            reason: "combined const_data exceeds u32::MAX bytes",
                        }
                    })?;
                    let lo = proof.bound_lo as usize;
                    let hi = lo.saturating_add((proof.bound_hi as usize).saturating_mul(4));
                    let slice =
                        prog.const_data
                            .get(lo..hi)
                            .ok_or(LinkError::ResourceLimitExceeded {
                                reason: "BrTableSpec slice out of bounds",
                            })?;
                    linked_const_data.extend_from_slice(slice);
                    if linked_const_data.len() > (MAX_CONST_DATA_BYTES as usize) {
                        return Err(LinkError::ResourceLimitExceeded {
                            reason: "combined const_data exceeds MAX_CONST_DATA_BYTES (8 MiB)",
                        });
                    }
                    linked_const_table_proofs.push(ProofEntry::br_table_spec(
                        new_br,
                        proof.target_arena,
                        new_off,
                        proof.bound_hi,
                    ));
                }
                ProofRuleKind::CallTable => {
                    let new_ct = u16::try_from(next_call_table_id).map_err(|_e| {
                        LinkError::ResourceLimitExceeded {
                            reason: "combined CallTable count exceeds u16::MAX",
                        }
                    })?;
                    next_call_table_id = next_call_table_id.saturating_add(1);
                    if let Some(slot) = ct_map.get_mut(usize::from(proof.target_arena)) {
                        *slot = new_ct;
                    }
                    let new_off = u32::try_from(linked_const_data.len()).map_err(|_e| {
                        LinkError::ResourceLimitExceeded {
                            reason: "combined const_data exceeds u32::MAX bytes",
                        }
                    })?;
                    let lo = proof.bound_lo as usize;
                    let hi = lo.saturating_add((proof.bound_hi as usize).saturating_mul(4));
                    let slice =
                        prog.const_data
                            .get(lo..hi)
                            .ok_or(LinkError::ResourceLimitExceeded {
                                reason: "CallTable slice out of bounds",
                            })?;
                    for chunk in slice.as_chunks::<4>().0 {
                        let orig_fid = u32::from_le_bytes(*chunk);
                        let new_fid = fmap.get(orig_fid as usize).copied().ok_or(
                            LinkError::ResourceLimitExceeded {
                                reason: "CallTable entry func_id missing from relocation map",
                            },
                        )?;
                        linked_const_data.extend_from_slice(&u32::from(new_fid).to_le_bytes());
                    }
                    if linked_const_data.len() > (MAX_CONST_DATA_BYTES as usize) {
                        return Err(LinkError::ResourceLimitExceeded {
                            reason: "combined const_data exceeds MAX_CONST_DATA_BYTES (8 MiB)",
                        });
                    }
                    linked_const_table_proofs.push(ProofEntry::call_table(
                        new_ct,
                        new_off,
                        proof.bound_hi,
                    ));
                }
                _ => {}
            }
        }
        seg_maps.push(seg_map);
        br_table_maps.push(br_map);
        call_table_maps.push(ct_map);
    }

    // Stage 8: Relocate function bodies in deterministic order, deduplicating node-referenced proofs.
    // Track both global deduplication (for v1.0 minor=0 when <= 255 unique proofs) and per-function
    // deduplication (for v1.1 FuncProofBase auto-windowing when combined proofs > 255).
    let mut node_proofs: Vec<ProofEntry> = Vec::new();
    let mut node_proof_dedup: HashMap<[u8; 16], usize> = HashMap::new();
    let mut per_func_node_proofs: Vec<Vec<ProofEntry>> = Vec::with_capacity(ordered.len());
    let mut per_func_node_patches: Vec<(usize, u8)> = Vec::new();
    let mut linked_nodes: Vec<NodeFrame> = Vec::new();
    let mut entry_start_node: u32 = 0;

    for (final_idx, &def_id) in ordered.iter().enumerate() {
        let mut local_proofs: Vec<ProofEntry> = Vec::new();
        let mut local_proof_dedup: HashMap<[u8; 16], u8> = HashMap::new();
        let df = defined_funcs
            .get(def_id)
            .ok_or(LinkError::ResourceLimitExceeded {
                reason: "ordered function index out of range",
            })?;
        let m = df.module_index;
        let prog = modules.get(m).ok_or(LinkError::ResourceLimitExceeded {
            reason: "module index out of range",
        })?;
        let pm = parsed.get(m).ok_or(LinkError::ResourceLimitExceeded {
            reason: "parsed module missing",
        })?;
        let prog_proof_count = u32::try_from(prog.proofs.len()).unwrap_or(u32::MAX);
        let (orig_proof_base, orig_window_len) = pm
            .func_proof_windows
            .get(usize::from(df.orig_func_id))
            .copied()
            .unwrap_or((0, prog_proof_count.min(255)));
        let rmap = region_maps.get(m).ok_or(LinkError::ResourceLimitExceeded {
            reason: "region map missing",
        })?;
        let cmap = chan_maps.get(m).ok_or(LinkError::ResourceLimitExceeded {
            reason: "channel map missing",
        })?;
        let fmap = func_maps.get(m).ok_or(LinkError::ResourceLimitExceeded {
            reason: "func map missing",
        })?;
        let smap = seg_maps.get(m).ok_or(LinkError::ResourceLimitExceeded {
            reason: "seg map missing",
        })?;
        let bmap = br_table_maps
            .get(m)
            .ok_or(LinkError::ResourceLimitExceeded {
                reason: "br_table map missing",
            })?;
        let ctmap = call_table_maps
            .get(m)
            .ok_or(LinkError::ResourceLimitExceeded {
                reason: "call_table map missing",
            })?;
        let ffimap = ffi_maps.get(m).ok_or(LinkError::ResourceLimitExceeded {
            reason: "ffi map missing",
        })?;

        let final_func_id = u32::try_from(final_idx).map_err(|_e| LinkError::TooManyFunctions {
            needed: ordered.len(),
            max: usize::from(u16::MAX) + 1,
        })?;
        if entry_def_id.is_none() || Some(def_id) == entry_def_id {
            entry_start_node = u32::try_from(linked_nodes.len()).map_err(|_e| {
                LinkError::ResourceLimitExceeded {
                    reason: "linked node count exceeds u32::MAX",
                }
            })?;
        }

        let body_nodes =
            prog.nodes
                .get(df.body_range.clone())
                .ok_or(LinkError::ResourceLimitExceeded {
                    reason: "function body slice out of bounds",
                })?;

        for (body_idx, &orig_frame) in body_nodes.iter().enumerate() {
            let mut frame = orig_frame;
            match frame.opcode {
                Opcode::Func => {
                    frame.in_a = final_func_id;
                }
                Opcode::CallArg => {
                    if matches!(
                        body_nodes.get(body_idx + 1).map(|nf| nf.opcode),
                        Some(Opcode::SysSendTo | Opcode::SysRecvFrom)
                    ) {
                        let (orig_addr_slot, addr_off_node) = frame.decode_in_a_u16_pair();
                        let new_addr_slot = if orig_addr_slot == u32::from(CALL_ARG_SENTINEL) {
                            CALL_ARG_SENTINEL
                        } else {
                            rmap.get(orig_addr_slot as usize).and_then(|s| *s).ok_or(
                                LinkError::ResourceLimitExceeded {
                                    reason: "SysSendTo/SysRecvFrom CallArg addr region slot missing from relocation map",
                                },
                            )?
                        };
                        let off_u16 = u16::try_from(addr_off_node).map_err(|_e| {
                            LinkError::ResourceLimitExceeded {
                                reason: "SysSendTo/SysRecvFrom CallArg addr_off operand exceeds u16::MAX",
                            }
                        })?;
                        frame.in_a = NodeFrame::encode_u16_pair(new_addr_slot, off_u16);
                    }
                }
                Opcode::Call | Opcode::TaskSpawn => {
                    let new_fid = fmap.get(frame.in_a as usize).copied().ok_or(
                        LinkError::ResourceLimitExceeded {
                            reason: "Call/TaskSpawn target func_id missing from relocation map",
                        },
                    )?;
                    frame.in_a = u32::from(new_fid);
                }
                Opcode::CallIndirect => {
                    let (orig_tid, idx_node) = frame.decode_in_a_u16_pair();
                    let new_tid = ctmap.get(orig_tid as usize).copied().ok_or(
                        LinkError::ResourceLimitExceeded {
                            reason: "CallIndirect table_id missing from relocation map",
                        },
                    )?;
                    let idx_u16 =
                        u16::try_from(idx_node).map_err(|_e| LinkError::ResourceLimitExceeded {
                            reason: "CallIndirect index node exceeds u16::MAX",
                        })?;
                    frame.in_a = NodeFrame::encode_u16_pair(new_tid, idx_u16);
                }
                Opcode::BrTable => {
                    let new_br = bmap.get(frame.in_b as usize).copied().ok_or(
                        LinkError::ResourceLimitExceeded {
                            reason: "BrTable br_table_id missing from relocation map",
                        },
                    )?;
                    frame.in_b = new_br;
                }
                Opcode::ConstDataLen | Opcode::ConstDataLoad => {
                    let new_seg = smap.get(frame.in_a as usize).copied().ok_or(
                        LinkError::ResourceLimitExceeded {
                            reason: "ConstData seg_id missing from relocation map",
                        },
                    )?;
                    frame.in_a = u32::from(new_seg);
                }
                Opcode::RegionNew
                | Opcode::RegionGrow
                | Opcode::RegionLen
                | Opcode::RegionLoad
                | Opcode::RegionStore
                | Opcode::RegionFree
                | Opcode::RegionLease
                | Opcode::RegionEndLease
                | Opcode::RegionDrop
                | Opcode::RegionColumn => {
                    let new_slot = rmap.get(frame.in_a as usize).and_then(|s| *s).ok_or(
                        LinkError::ResourceLimitExceeded {
                            reason: "Region opcode slot missing from relocation map",
                        },
                    )?;
                    frame.in_a = u32::from(new_slot);
                }
                Opcode::RegionColumnStore => {
                    let (orig_slot, len_raw) = frame.decode_in_a_u16_pair();
                    let new_slot = rmap.get(orig_slot as usize).and_then(|s| *s).ok_or(
                        LinkError::ResourceLimitExceeded {
                            reason: "RegionColumnStore region slot missing from relocation map",
                        },
                    )?;
                    let len_u16 =
                        u16::try_from(len_raw).map_err(|_e| LinkError::ResourceLimitExceeded {
                            reason: "RegionColumnStore len operand exceeds u16::MAX",
                        })?;
                    frame.in_a = NodeFrame::encode_u16_pair(new_slot, len_u16);
                }
                Opcode::RegionMove => {
                    let new_src = rmap.get(frame.in_a as usize).and_then(|s| *s).ok_or(
                        LinkError::ResourceLimitExceeded {
                            reason: "RegionMove source slot missing from relocation map",
                        },
                    )?;
                    let new_dst = rmap.get(frame.in_b as usize).and_then(|s| *s).ok_or(
                        LinkError::ResourceLimitExceeded {
                            reason: "RegionMove dest slot missing from relocation map",
                        },
                    )?;
                    frame.in_a = u32::from(new_src);
                    frame.in_b = u32::from(new_dst);
                }
                Opcode::SysArgv
                | Opcode::SysRead
                | Opcode::SysWrite
                | Opcode::SysBind
                | Opcode::SysConnect
                | Opcode::SysGetsockname
                | Opcode::SysSendTo
                | Opcode::SysRecvFrom
                | Opcode::SysEpollWait => {
                    let (lo_node, orig_slot) = frame.decode_in_a_u16_pair();
                    let new_slot = rmap.get(orig_slot as usize).and_then(|s| *s).ok_or(
                        LinkError::ResourceLimitExceeded {
                            reason: "Sys opcode region slot missing from relocation map",
                        },
                    )?;
                    let lo_u16 =
                        u16::try_from(lo_node).map_err(|_e| LinkError::ResourceLimitExceeded {
                            reason: "Sys opcode operand exceeds u16::MAX",
                        })?;
                    frame.in_a = NodeFrame::encode_u16_pair(lo_u16, new_slot);
                }
                Opcode::SysAccept => {
                    let (fd_node, orig_addr_slot) = frame.decode_in_a_u16_pair();
                    let new_addr_slot = if orig_addr_slot == u32::from(CALL_ARG_SENTINEL) {
                        CALL_ARG_SENTINEL
                    } else {
                        rmap.get(orig_addr_slot as usize).and_then(|s| *s).ok_or(
                            LinkError::ResourceLimitExceeded {
                                reason: "SysAccept addr region slot missing from relocation map",
                            },
                        )?
                    };
                    let fd_u16 =
                        u16::try_from(fd_node).map_err(|_e| LinkError::ResourceLimitExceeded {
                            reason: "SysAccept fd operand exceeds u16::MAX",
                        })?;
                    frame.in_a = NodeFrame::encode_u16_pair(fd_u16, new_addr_slot);
                }
                Opcode::SysOpenAt => {
                    let new_slot = rmap.get(frame.in_b as usize).and_then(|s| *s).ok_or(
                        LinkError::ResourceLimitExceeded {
                            reason: "SysOpenAt path region slot missing from relocation map",
                        },
                    )?;
                    frame.in_b = u32::from(new_slot);
                }
                Opcode::SysStat => {
                    let (fd_node, orig_path_slot) = frame.decode_in_a_u16_pair();
                    let new_path_slot = if orig_path_slot == u32::from(CALL_ARG_SENTINEL) {
                        CALL_ARG_SENTINEL
                    } else {
                        rmap.get(orig_path_slot as usize).and_then(|s| *s).ok_or(
                            LinkError::ResourceLimitExceeded {
                                reason: "SysStat path region slot missing from relocation map",
                            },
                        )?
                    };
                    let fd_u16 =
                        u16::try_from(fd_node).map_err(|_e| LinkError::ResourceLimitExceeded {
                            reason: "SysStat fd operand exceeds u16::MAX",
                        })?;
                    frame.in_a = NodeFrame::encode_u16_pair(fd_u16, new_path_slot);

                    let (orig_out_slot, out_off_node) = frame.decode_u16_pair();
                    let new_out_slot = rmap.get(orig_out_slot as usize).and_then(|s| *s).ok_or(
                        LinkError::ResourceLimitExceeded {
                            reason: "SysStat output region slot missing from relocation map",
                        },
                    )?;
                    let off_u16 = u16::try_from(out_off_node).map_err(|_e| {
                        LinkError::ResourceLimitExceeded {
                            reason: "SysStat out_off operand exceeds u16::MAX",
                        }
                    })?;
                    frame.in_b = NodeFrame::encode_u16_pair(new_out_slot, off_u16);
                }
                Opcode::ChanSend | Opcode::ChanTrySend | Opcode::ChanRecv | Opcode::ChanTryRecv => {
                    let orig_chan = frame.in_a as usize;
                    let new_chan = cmap.get(orig_chan).and_then(|s| *s).ok_or(
                        LinkError::ResourceLimitExceeded {
                            reason: "Chan opcode slot missing from channel relocation map",
                        },
                    )?;
                    frame.in_a = u32::from(new_chan);
                    if let Some(cdecl) = pm.chans.get(orig_chan).and_then(|c| *c) {
                        if cdecl.kind == ChanKind::Region {
                            let new_rslot = rmap
                                .get(frame.in_b as usize)
                                .and_then(|s| *s)
                                .ok_or(LinkError::ResourceLimitExceeded {
                                reason:
                                    "Region channel opcode region slot missing from relocation map",
                            })?;
                            frame.in_b = u32::from(new_rslot);
                        }
                    }
                }
                Opcode::ChanClose | Opcode::ChanBindEventfd => {
                    let new_chan = cmap.get(frame.in_a as usize).and_then(|s| *s).ok_or(
                        LinkError::ResourceLimitExceeded {
                            reason: "ChanClose/ChanBindEventfd slot missing from channel relocation map",
                        },
                    )?;
                    frame.in_a = u32::from(new_chan);
                }
                Opcode::FfiBuf => {
                    let (orig_slot, mode_raw) = frame.decode_in_a_u16_pair();
                    let new_slot = rmap.get(orig_slot as usize).and_then(|s| *s).ok_or(
                        LinkError::ResourceLimitExceeded {
                            reason: "FfiBuf region slot missing from relocation map",
                        },
                    )?;
                    let mode_u16 =
                        u16::try_from(mode_raw).map_err(|_e| LinkError::ResourceLimitExceeded {
                            reason: "FfiBuf mode operand exceeds u16::MAX",
                        })?;
                    frame.in_a = NodeFrame::encode_u16_pair(new_slot, mode_u16);
                }
                Opcode::FfiCall => {
                    let (orig_ffi_id, arg0_raw) = frame.decode_in_a_u16_pair();
                    let new_ffi_id = ffimap.get(orig_ffi_id as usize).copied().ok_or(
                        LinkError::ResourceLimitExceeded {
                            reason: "FfiCall ffi_id missing from relocation map",
                        },
                    )?;
                    let arg0_u16 =
                        u16::try_from(arg0_raw).map_err(|_e| LinkError::ResourceLimitExceeded {
                            reason: "FfiCall arg0 operand exceeds u16::MAX",
                        })?;
                    frame.in_a = NodeFrame::encode_u16_pair(new_ffi_id, arg0_u16);
                }
                _ => {}
            }

            if frame.proof_idx != 0 && frame.opcode != Opcode::CallArg {
                let orig_abs_idx = resolve_func_proof_table_index(
                    orig_proof_base,
                    orig_window_len,
                    prog_proof_count,
                    frame.proof_idx,
                )
                .ok_or(LinkError::ResourceLimitExceeded {
                    reason: "node proof_idx out of bounds in source module",
                })?;
                let orig_proof = prog.proofs.get(orig_abs_idx).copied().ok_or(
                    LinkError::ResourceLimitExceeded {
                        reason: "node proof_idx out of bounds in source module",
                    },
                )?;
                let relocated_proof = relocate_node_proof(orig_proof, rmap, smap)?;
                let key = relocated_proof.to_bytes();
                let assigned_idx = if let Some(&existing) = node_proof_dedup.get(&key) {
                    existing
                } else {
                    node_proofs.push(relocated_proof);
                    let idx = node_proofs.len();
                    node_proof_dedup.insert(key, idx);
                    idx
                };
                if let Ok(idx_u8) = u8::try_from(assigned_idx) {
                    frame.proof_idx = idx_u8;
                }
                let local_idx = if let Some(&existing) = local_proof_dedup.get(&key) {
                    existing
                } else {
                    let next_len = local_proofs.len() + 1;
                    let idx_u8 =
                        u8::try_from(next_len).map_err(|_e| LinkError::ProofIndexOverflow {
                            needed: next_len,
                            max: MAX_NODE_PROOF_INDEX,
                        })?;
                    local_proofs.push(relocated_proof);
                    local_proof_dedup.insert(key, idx_u8);
                    idx_u8
                };
                per_func_node_patches.push((linked_nodes.len(), local_idx));
            }

            linked_nodes.push(frame);
            if linked_nodes.len() > (MAX_SECTION_ITEMS as usize) {
                return Err(LinkError::ResourceLimitExceeded {
                    reason: "combined node count exceeds MAX_SECTION_ITEMS",
                });
            }
        }
        per_func_node_proofs.push(local_proofs);
    }

    // Decide between pure v1.0 global node-proof table (<= 255 unique proofs, zero FuncProofBase)
    // and v1.1 auto-windowed per-function FuncProofBase layout (> 255 combined unique proofs).
    let (final_node_proofs, func_proof_base_entries): (Vec<ProofEntry>, Vec<ProofEntry>) =
        if node_proofs.len() <= MAX_NODE_PROOF_INDEX {
            (node_proofs, Vec::new())
        } else {
            for (node_pos, local_idx) in per_func_node_patches {
                if let Some(node) = linked_nodes.get_mut(node_pos) {
                    node.proof_idx = local_idx;
                }
            }
            let mut windowed_proofs: Vec<ProofEntry> = Vec::new();
            let mut base_entries: Vec<ProofEntry> = Vec::new();
            for (final_idx, func_proofs) in per_func_node_proofs.iter().enumerate() {
                if func_proofs.is_empty() {
                    continue;
                }
                let proof_base = u32::try_from(windowed_proofs.len()).map_err(|_e| {
                    LinkError::ResourceLimitExceeded {
                        reason: "FuncProofBase proof_base exceeds u32::MAX",
                    }
                })?;
                let window_len = u32::try_from(func_proofs.len()).map_err(|_e| {
                    LinkError::ProofIndexOverflow {
                        needed: func_proofs.len(),
                        max: MAX_NODE_PROOF_INDEX,
                    }
                })?;
                if func_proofs.len() > MAX_NODE_PROOF_INDEX {
                    return Err(LinkError::ProofIndexOverflow {
                        needed: func_proofs.len(),
                        max: MAX_NODE_PROOF_INDEX,
                    });
                }
                let final_u16 =
                    u16::try_from(final_idx).map_err(|_e| LinkError::TooManyFunctions {
                        needed: ordered.len(),
                        max: usize::from(u16::MAX) + 1,
                    })?;
                windowed_proofs.extend_from_slice(func_proofs);
                if windowed_proofs.len() > (MAX_SECTION_ITEMS as usize) {
                    return Err(LinkError::ResourceLimitExceeded {
                        reason: "combined proof count exceeds MAX_SECTION_ITEMS",
                    });
                }
                base_entries.push(ProofEntry::func_proof_base(
                    final_u16, proof_base, window_len,
                ));
            }
            (windowed_proofs, base_entries)
        };

    // Stage 9: Assemble final proof table:
    //   [0..M): node-referenced proofs (global <= 255 in v1.0, or per-function slices in v1.1)
    //   [M..):  RegionDecl, ChanDecl, FuncSig, materialized FuncRegionEffect, ConstDataSeg/BrTableSpec/CallTable, FuncProofBase
    let mut linked_proofs: Vec<ProofEntry> = Vec::with_capacity(
        final_node_proofs.len()
            + global_regions.len()
            + global_chans.len()
            + ordered.len() * 2
            + linked_const_table_proofs.len()
            + func_proof_base_entries.len(),
    );
    linked_proofs.extend_from_slice(&final_node_proofs);

    for decl in &global_regions {
        linked_proofs.push(ProofEntry::region_decl(
            decl.slot,
            decl.min_len,
            decl.max_len,
            decl.elem,
            decl.role,
        ));
    }

    for decl in &global_chans {
        linked_proofs.push(ProofEntry::chan_decl(
            decl.slot,
            decl.capacity,
            decl.kind,
            decl.elem,
            decl.region_max_len,
        ));
    }

    for (final_idx, &def_id) in ordered.iter().enumerate() {
        let df = defined_funcs
            .get(def_id)
            .ok_or(LinkError::ResourceLimitExceeded {
                reason: "ordered function index out of range",
            })?;
        let final_u16 = u16::try_from(final_idx).map_err(|_e| LinkError::TooManyFunctions {
            needed: ordered.len(),
            max: usize::from(u16::MAX) + 1,
        })?;
        let param_slice = df
            .sig
            .params
            .get(..usize::from(df.sig.arity))
            .unwrap_or(&[]);
        linked_proofs.push(ProofEntry::func_sig(
            final_u16,
            param_slice,
            df.sig.ret_elem,
        ));
    }

    for (final_idx, &def_id) in ordered.iter().enumerate() {
        let df = defined_funcs
            .get(def_id)
            .ok_or(LinkError::ResourceLimitExceeded {
                reason: "ordered function index out of range",
            })?;
        let final_u16 = u16::try_from(final_idx).map_err(|_e| LinkError::TooManyFunctions {
            needed: ordered.len(),
            max: usize::from(u16::MAX) + 1,
        })?;
        let c = df.remapped_contract;
        if c.dom_mask == 0 {
            linked_proofs.push(ProofEntry::func_region_effect(
                final_u16,
                None,
                RegionState::Owned,
                RegionState::Owned,
            ));
        } else {
            let mut dom = c.dom_mask;
            while dom != 0 {
                let slot_u32 = dom.trailing_zeros();
                dom &= dom - 1;
                let bit = 1u64 << slot_u32;
                let pre = if (c.pre_owned & bit) != 0 {
                    RegionState::Owned
                } else if (c.pre_leased & bit) != 0 {
                    RegionState::Leased
                } else {
                    RegionState::Moved
                };
                let post = if (c.post_owned & bit) != 0 {
                    RegionState::Owned
                } else if (c.post_leased & bit) != 0 {
                    RegionState::Leased
                } else {
                    RegionState::Moved
                };
                let slot_u16 = u16::try_from(slot_u32).unwrap_or(0);
                linked_proofs.push(ProofEntry::func_region_effect(
                    final_u16,
                    Some(slot_u16),
                    pre,
                    post,
                ));
            }
        }
    }

    linked_proofs.extend_from_slice(&linked_const_table_proofs);
    linked_proofs.extend_from_slice(&func_proof_base_entries);

    if linked_proofs.len() > (MAX_SECTION_ITEMS as usize) {
        return Err(LinkError::ResourceLimitExceeded {
            reason: "combined proof count exceeds MAX_SECTION_ITEMS",
        });
    }

    // Stage 9b: Relocate and deduplicate Section 5d (`export_meta`) C-ABI exports across modules.
    let mut linked_c_exports: Vec<ExportSymbol> = Vec::new();
    let mut seen_c_exports: HashMap<String, usize> = HashMap::new();
    for (mod_idx, pm) in parsed.iter().enumerate() {
        let fmap = func_maps
            .get(mod_idx)
            .ok_or(LinkError::ResourceLimitExceeded {
                reason: "missing function relocation map for export_meta",
            })?;
        let rmap = region_maps
            .get(mod_idx)
            .ok_or(LinkError::ResourceLimitExceeded {
                reason: "missing region relocation map for export_meta",
            })?;
        for exp in &pm.export_meta.exports {
            if let Some(&first_module) = seen_c_exports.get(&exp.sym) {
                return Err(LinkError::DuplicateCExport {
                    sym: exp.sym.clone(),
                    first_module,
                    second_module: mod_idx,
                });
            }
            if linked_c_exports.len() >= MAX_C_EXPORTS {
                return Err(LinkError::ResourceLimitExceeded {
                    reason: "combined C export count exceeds MAX_C_EXPORTS (4096)",
                });
            }
            let new_func_id = fmap.get(usize::from(exp.func_id)).copied().ok_or(
                LinkError::ResourceLimitExceeded {
                    reason: "c_export func_id missing from relocation map",
                },
            )?;
            let mut new_bound_slots = [0u8; crate::bytecode::MAX_C_EXPORT_ARITY];
            let c_arity = usize::from(exp.c_arity);
            for (dst_slot, (&p, &orig_slot)) in new_bound_slots
                .iter_mut()
                .zip(exp.params.iter().zip(exp.bound_slots.iter()))
                .take(c_arity)
            {
                if p.is_buffer() {
                    let global_slot = rmap.get(usize::from(orig_slot)).and_then(|s| *s).ok_or(
                        LinkError::ResourceLimitExceeded {
                            reason: "c_export buffer slot missing from region relocation map",
                        },
                    )?;
                    *dst_slot = u8::try_from(global_slot).map_err(|_e| {
                        LinkError::ResourceLimitExceeded {
                            reason: "relocated c_export region slot exceeds u8::MAX",
                        }
                    })?;
                }
            }
            seen_c_exports.insert(exp.sym.clone(), mod_idx);
            linked_c_exports.push(ExportSymbol {
                func_id: new_func_id,
                sym: exp.sym.clone(),
                c_arity: exp.c_arity,
                ret: exp.ret,
                params: exp.params,
                bound_slots: new_bound_slots,
            });
        }
    }
    let linked_export_meta = ExportMetadata {
        exports: linked_c_exports,
    }
    .to_bytes()
    .map_err(|e| LinkError::ResourceLimitExceeded {
        reason: match e {
            RulFormatError::InvalidExportMetadata(reason) => reason,
            _ => "combined Section 5d export_meta serialization failed",
        },
    })?;

    // Stage 10: Construct self-contained executable or shared library with stripped imports and verify.
    let const_data_bytes = linked_const_data.len();
    let linked_program = RulProgram {
        capability_mask: final_cap,
        arenas: Vec::new(),
        proofs: linked_proofs,
        nodes: linked_nodes,
        output_node: entry_start_node,
        const_data: linked_const_data,
        link_meta: Vec::new(),
        ffi_meta: linked_ffi_meta,
        export_meta: linked_export_meta,
    };

    let summary = if shared_mode {
        verify_shared_library(&linked_program).map_err(LinkError::LinkedVerifyFailed)?
    } else {
        verify_program(&linked_program).map_err(LinkError::LinkedVerifyFailed)?
    };

    Ok(LinkReport {
        program: linked_program,
        summary,
        module_count: modules.len(),
        func_count: ordered.len(),
        region_count: global_regions.len(),
        const_data_bytes,
        capability_mask: final_cap,
    })
}
