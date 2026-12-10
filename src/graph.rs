//! Graph export (`rul graph`) — a deterministic projection of a parsed
//! [`RulProgram`]'s instruction DAG into JSON, Graphviz DOT, and Mermaid.
//!
//! A `.rl` file already *is* a graph database: every [`NodeFrame`] carries its
//! edges inline as `in_a` / `in_b`. This module performs no indexing, no
//! analysis, and no execution — it only re-expresses the stored frames in
//! formats that external tools (and other AI agents) can consume:
//!
//! - **JSON** is the agent-facing surface: structured, stable key order, no
//!   timestamps, byte-identical for identical input, so another agent can
//!   build static cost estimates, program diffs, or repair plans on top of it.
//! - **DOT / Mermaid** are the human-oversight surface: a rendered DAG is the
//!   fastest way for a reviewer to sanity-check what an agent generated.
//!
//! # Edge rule
//!
//! An edge is emitted for an operand slot only when the *entire* 32-bit slot
//! is documented in [`crate::bytecode::Opcode`] to hold a single SSA node
//! index (for example both slots of `Add`, slot `a` of `ReduceSum`, or slot
//! `b` of `LocalSet`). Slots that instead hold constants (`ConstF64`,
//! `ConstI64`), arena / region / channel / segment identifiers, local slots,
//! function ids, relative branch depths, flag words, or **packed `u16` pairs**
//! of node indices (`RegionStore`, `Call` / `CallIndirect` /
//! `TaskSpawn` arguments, most `Sys*` pairs, `FfiBuf` / `FfiCall`) never
//! produce an edge: a single edge cannot faithfully name two packed nodes.
//! Two documented exceptions apply. `Fma`'s slot `b` packs exactly two node
//! indices (`b` in the low half, `c` in the high half), so it yields one
//! edge per half, labelled `b` and `c`. And `ChanSend` / `ChanTrySend` slot
//! `b` is a node index only when the channel named by slot `a` is declared
//! `Scalar` in the program's `ChanDecl` proofs; for a `Region` channel (or
//! an undeclared slot) slot `b` is a region slot and yields no edge.
//!
//! Inside a `Func` scope, value operands are function-relative (see
//! `verifier::get_prior_meta_raw`): a raw operand `r > 0` of a node inside the
//! function denotes the absolute node `func_start + r`, and `r == 0` names
//! the `Func` header itself, which is not a value. Edges are resolved to
//! absolute indices with that rule, and an edge is only emitted when the
//! resolved source is a strict predecessor of the node (the SSA topological
//! property), so a parsed-but-unverified program can never fabricate a
//! forward or self edge.

use std::fmt::Write as _;

use crate::bytecode::{
    ChanKind, ElemType, ExecPolicy, NodeFrame, Opcode, RulProgram, SimdWidth, TypeLane,
    CALL_ARG_SENTINEL, MAX_CHAN_SLOTS,
};
use crate::diagnostics::escape_json_string;

/// Node-count above which DOT / Mermaid output is flagged on stderr as
/// exceeding the human-readable range (rendering thousands of nodes helps no
/// one). JSON output is never truncated.
pub const HUMAN_READABLE_NODE_LIMIT: usize = 200;

/// Output format accepted by `rul graph --format`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GraphFormat {
    /// Structured JSON for agent / tool consumers (the default).
    Json,
    /// Graphviz DOT digraph for human rendering.
    Dot,
    /// Mermaid `flowchart TD` block (renders natively in GitHub markdown).
    Mermaid,
}

impl GraphFormat {
    /// Parses the exact CLI spellings (`json`, `dot`, `mermaid`).
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw {
            "json" => Some(Self::Json),
            "dot" => Some(Self::Dot),
            "mermaid" => Some(Self::Mermaid),
            _ => None,
        }
    }

    /// Returns the canonical CLI spelling of this format.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Json => "json",
            Self::Dot => "dot",
            Self::Mermaid => "mermaid",
        }
    }
}

/// Which operand slot an edge was read from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GraphOperand {
    /// The `in_a` slot.
    A,
    /// The `in_b` slot (or, for `Fma`, the low `u16` half of `in_b`).
    B,
    /// The high `u16` half of `Fma`'s `in_b` slot (its `c` operand).
    C,
}

impl GraphOperand {
    /// Returns the stable JSON spelling (`"a"`, `"b"`, or `"c"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::A => "a",
            Self::B => "b",
            Self::C => "c",
        }
    }
}

/// One node of the exported graph: a verbatim copy of one [`NodeFrame`]'s
/// exportable fields, in program order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GraphNode {
    /// Absolute node index in `program.nodes`.
    pub index: u32,
    /// Operation code (`Algorithm`).
    pub opcode: Opcode,
    /// Element type and SIMD lane width (`Algorithm`).
    pub type_lane: TypeLane,
    /// Kernel fusion group (`Schedule`).
    pub fusion_group: u8,
    /// Hardware execution policy name (`Schedule`), as spelled by
    /// `ExecPolicy`'s `Debug` representation (e.g. `"SimdStream"`).
    pub policy: &'static str,
    /// Proof certificate index (`Proof`).
    pub proof_idx: u8,
    /// Raw first operand, exactly as stored in the frame.
    pub in_a: u32,
    /// Raw second operand, exactly as stored in the frame.
    pub in_b: u32,
}

/// One directed dataflow edge `from -> to`, read from operand slot `operand`
/// of node `to`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GraphEdge {
    /// Absolute index of the source (producer) node.
    pub from: u32,
    /// Absolute index of the consuming node.
    pub to: u32,
    /// Operand slot of the consuming node that carries the reference.
    pub operand: GraphOperand,
}

/// The complete exported graph: header metadata plus nodes and edges in
/// deterministic (program) order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProgramGraph {
    /// Version of the `.rl` binary format the program serializes to
    /// (`"1.0"`, or `"1.1"` when the program requires the v1.1 container).
    pub rl_format_version: &'static str,
    /// Number of instruction nodes.
    pub node_count: usize,
    /// Number of declared columnar arenas.
    pub arena_count: usize,
    /// Primary output node index, as stored in the program.
    pub output_node: u32,
    /// Exported nodes, in program order.
    pub nodes: Vec<GraphNode>,
    /// Exported edges, ordered by consuming node, then operand (`a` before `b`).
    pub edges: Vec<GraphEdge>,
}

/// Returns the stable `.rls`-style spelling of a [`TypeLane`] (e.g. `f64x8`),
/// matching `transpiler::format_type_lane`.
fn type_lane_label(lane: TypeLane) -> String {
    let elem = match lane.elem {
        ElemType::F64 => "f64",
        ElemType::I64 => "i64",
        ElemType::BoolMask => "mask",
        ElemType::U8 => "u8",
    };
    let width = match lane.width {
        SimdWidth::Scalar => 1,
        SimdWidth::Lane4 => 4,
        SimdWidth::Lane8 => 8,
    };
    format!("{elem}x{width}")
}

/// Returns the stable policy name for a schedule policy value.
fn policy_label(policy: ExecPolicy) -> &'static str {
    match policy {
        ExecPolicy::AutoL1Tile => "AutoL1Tile",
        ExecPolicy::SimdStream => "SimdStream",
        ExecPolicy::MultiCore => "MultiCore",
        ExecPolicy::GpuDma => "GpuDma",
    }
}

/// Classifies whether the whole `in_a` / `in_b` slot of `frame` holds a single
/// SSA node index, per the operand documentation on [`Opcode`]. Returns
/// `(a_is_node_ref, b_is_node_ref)`.
///
/// `Else` / `End` carry an optional result in `in_a` that is only present
/// when `in_b != 0` (`has_result`); `Return` carries a value node only when
/// `in_a != 0` (`0` is `void`); `RegionColumn` carries a length node in
/// `in_b` unless the slot holds the `0xFFFF` sentinel.
fn operand_node_refs(
    frame: &NodeFrame,
    chan_kinds: &[Option<ChanKind>; MAX_CHAN_SLOTS],
) -> (bool, bool) {
    let both = (true, true);
    let a_only = (true, false);
    let b_only = (false, true);
    let none = (false, false);
    match frame.opcode {
        // Both slots are whole node indices.
        Opcode::Add
        | Opcode::Sub
        | Opcode::Mul
        | Opcode::Div
        | Opcode::CmpGt
        | Opcode::CmpLt
        | Opcode::CmpEq
        | Opcode::Min
        | Opcode::Max
        | Opcode::SelectZero
        | Opcode::FilterCompact
        | Opcode::MaskAnd
        | Opcode::MaskOr
        | Opcode::BitAnd
        | Opcode::BitOr
        | Opcode::BitXor
        | Opcode::Shl
        | Opcode::ShrU
        | Opcode::ShrS
        | Opcode::Rem
        | Opcode::CmpLtU
        | Opcode::Gather
        | Opcode::SysListen
        | Opcode::SysEventfd => both,
        // Only `in_a` is a whole node index (`in_b` is `0`, a depth, or a flag).
        Opcode::ArenaSlice
        | Opcode::ReduceSum
        | Opcode::ReduceMax
        | Opcode::ReduceMin
        | Opcode::Abs
        | Opcode::Sqrt
        | Opcode::Floor
        | Opcode::Ceil
        | Opcode::Ln
        | Opcode::Exp
        | Opcode::MaskNot
        | Opcode::Cast
        | Opcode::AssertContract
        | Opcode::RingEnqueue
        | Opcode::If
        | Opcode::BrIf
        | Opcode::BrTable
        | Opcode::TaskJoin
        | Opcode::SysClose
        | Opcode::SysClockGettime
        | Opcode::SysExit
        | Opcode::SysEpollCreate => a_only,
        // Only `in_b` is a whole node index (`in_a` is an arena / region /
        // channel / segment identifier, a local slot, or a packed pair).
        Opcode::ArenaMutate
        | Opcode::LocalSet
        | Opcode::ConstDataLoad
        | Opcode::RegionNew
        | Opcode::RegionGrow
        | Opcode::RegionLoad
        | Opcode::RegionColumnStore
        | Opcode::ChanBindEventfd
        | Opcode::SysSetsockopt
        | Opcode::SysEpollCtl
        | Opcode::SysEpollWait => b_only,
        // `Fma`'s `in_a` is a whole node index; its `in_b` packs the `b` and
        // `c` node indices as a `u16` pair, which the caller emits as
        // separate `b` / `c` edges (see `build_program_graph`).
        Opcode::Fma => a_only,
        // `ChanSend` / `ChanTrySend`: `in_b` is a value node only for a
        // `Scalar` channel; for a `Region` channel it is a source region
        // slot, and an undeclared slot proves nothing — neither yields an
        // edge. `in_a` is the channel slot, never a node.
        Opcode::ChanSend | Opcode::ChanTrySend => (
            false,
            usize::try_from(frame.in_a)
                .ok()
                .and_then(|slot| chan_kinds.get(slot).copied().flatten())
                == Some(ChanKind::Scalar),
        ),
        // Optional-result slots: present only when the flag word says so.
        Opcode::Else | Opcode::End => (frame.in_b != 0, false),
        Opcode::Return => (frame.in_a != 0, false),
        Opcode::RegionColumn => (false, frame.in_b != u32::from(CALL_ARG_SENTINEL)),
        // Constants, identifiers, slots, packed pairs, and operand-free ops.
        _ => none,
    }
}

/// Scope bookkeeping for function-relative operand resolution.
enum Scope {
    /// A `Block` / `Loop` / `If` structured scope.
    Block,
    /// A `Func` scope, storing the absolute index of the `Func` node.
    Func(u32),
}

/// Resolves a raw node-index operand of node `to` to an absolute predecessor
/// index, applying the function-relative rule when `func_start` is active.
/// Returns `None` when the value cannot name a strict predecessor.
fn resolve_node_ref(raw: u32, to: u32, func_start: Option<u32>) -> Option<u32> {
    let abs = match func_start {
        Some(start) => {
            if raw == 0 {
                return None;
            }
            start.checked_add(raw)?
        }
        None => raw,
    };
    if abs < to {
        Some(abs)
    } else {
        None
    }
}

/// Builds the exported graph from a parsed program. This is a pure,
/// deterministic projection: it never verifies, executes, or mutates the
/// program, and identical programs always yield identical graphs.
#[must_use]
pub fn build_program_graph(program: &RulProgram) -> ProgramGraph {
    // Channel kinds by slot, decoded once from the `ChanDecl` proof sidecar;
    // `ChanSend` / `ChanTrySend` edge classification depends on them.
    let mut chan_kinds: [Option<ChanKind>; MAX_CHAN_SLOTS] = [None; MAX_CHAN_SLOTS];
    for proof in &program.proofs {
        if let Some(info) = proof.decode_chan_decl() {
            if let Some(entry) = chan_kinds.get_mut(usize::from(info.slot)) {
                *entry = Some(info.kind);
            }
        }
    }

    let mut nodes: Vec<GraphNode> = Vec::with_capacity(program.nodes.len());
    let mut edges: Vec<GraphEdge> = Vec::new();
    let mut scopes: Vec<Scope> = Vec::new();

    for (idx, frame) in program.nodes.iter().enumerate() {
        let Ok(idx_u32) = u32::try_from(idx) else {
            break;
        };
        nodes.push(GraphNode {
            index: idx_u32,
            opcode: frame.opcode,
            type_lane: frame.type_lane,
            fusion_group: frame.schedule.fusion_group,
            policy: policy_label(frame.schedule.policy),
            proof_idx: frame.proof_idx,
            in_a: frame.in_a,
            in_b: frame.in_b,
        });

        let func_start = scopes.iter().rev().find_map(|scope| match scope {
            Scope::Func(start) => Some(*start),
            Scope::Block => None,
        });
        let (a_ref, b_ref) = operand_node_refs(frame, &chan_kinds);
        if a_ref {
            if let Some(from) = resolve_node_ref(frame.in_a, idx_u32, func_start) {
                edges.push(GraphEdge {
                    from,
                    to: idx_u32,
                    operand: GraphOperand::A,
                });
            }
        }
        if b_ref {
            if let Some(from) = resolve_node_ref(frame.in_b, idx_u32, func_start) {
                edges.push(GraphEdge {
                    from,
                    to: idx_u32,
                    operand: GraphOperand::B,
                });
            }
        }
        if frame.opcode == Opcode::Fma {
            // `in_b` packs the `b` (low half) and `c` (high half) node
            // indices as a `u16` pair; each half names one producer node.
            for (raw, operand) in [
                (frame.in_b & 0xFFFF, GraphOperand::B),
                (frame.in_b >> 16, GraphOperand::C),
            ] {
                if let Some(from) = resolve_node_ref(raw, idx_u32, func_start) {
                    edges.push(GraphEdge {
                        from,
                        to: idx_u32,
                        operand,
                    });
                }
            }
        }

        match frame.opcode {
            Opcode::Block | Opcode::Loop | Opcode::If => scopes.push(Scope::Block),
            Opcode::Func => scopes.push(Scope::Func(idx_u32)),
            Opcode::End => {
                let _ = scopes.pop();
            }
            _ => {}
        }
    }

    ProgramGraph {
        rl_format_version: if program.requires_v1_1_container() {
            "1.1"
        } else {
            "1.0"
        },
        node_count: program.nodes.len(),
        arena_count: program.arenas.len(),
        output_node: program.output_node,
        nodes,
        edges,
    }
}

impl ProgramGraph {
    /// Returns `true` when the graph exceeds the human-readable range for
    /// rendered (DOT / Mermaid) output.
    #[must_use]
    pub fn exceeds_human_readable(&self) -> bool {
        self.node_count > HUMAN_READABLE_NODE_LIMIT
    }

    /// Renders the graph in the requested format. The output is
    /// deterministic: identical graphs render byte-identically.
    #[must_use]
    pub fn render(&self, format: GraphFormat) -> String {
        match format {
            GraphFormat::Json => self.to_json(),
            GraphFormat::Dot => self.to_dot(),
            GraphFormat::Mermaid => self.to_mermaid(),
        }
    }

    /// Renders the graph as a structured JSON object with stable key order.
    #[must_use]
    pub fn to_json(&self) -> String {
        let mut out = String::new();
        out.push_str("{\n");
        let _ = writeln!(
            out,
            "  \"rl_format_version\": \"{}\",",
            escape_json_string(self.rl_format_version)
        );
        let _ = writeln!(out, "  \"node_count\": {},", self.node_count);
        let _ = writeln!(out, "  \"arena_count\": {},", self.arena_count);
        let _ = writeln!(out, "  \"output_node\": {},", self.output_node);
        out.push_str("  \"nodes\": [");
        if self.nodes.is_empty() {
            out.push_str("],\n");
        } else {
            out.push('\n');
            let last = self.nodes.len().saturating_sub(1);
            for (pos, node) in self.nodes.iter().enumerate() {
                let comma = if pos == last { "" } else { "," };
                let _ = writeln!(
                    out,
                    "    {{\"index\": {}, \"opcode\": \"{}\", \"type_lane\": \"{}\", \"schedule\": {{\"fusion_group\": {}, \"policy\": \"{}\"}}, \"proof_idx\": {}, \"in_a\": {}, \"in_b\": {}}}{comma}",
                    node.index,
                    escape_json_string(&format!("{:?}", node.opcode)),
                    escape_json_string(&type_lane_label(node.type_lane)),
                    node.fusion_group,
                    escape_json_string(node.policy),
                    node.proof_idx,
                    node.in_a,
                    node.in_b,
                );
            }
            out.push_str("  ],\n");
        }
        out.push_str("  \"edges\": [");
        if self.edges.is_empty() {
            out.push_str("]\n");
        } else {
            out.push('\n');
            let last = self.edges.len().saturating_sub(1);
            for (pos, edge) in self.edges.iter().enumerate() {
                let comma = if pos == last { "" } else { "," };
                let _ = writeln!(
                    out,
                    "    {{\"from\": {}, \"to\": {}, \"operand\": \"{}\"}}{comma}",
                    edge.from,
                    edge.to,
                    edge.operand.as_str(),
                );
            }
            out.push_str("  ]\n");
        }
        out.push_str("}\n");
        out
    }

    /// Renders the graph as a Graphviz DOT digraph.
    #[must_use]
    pub fn to_dot(&self) -> String {
        let mut out = String::new();
        out.push_str("digraph rul {\n");
        out.push_str("  rankdir=TD;\n");
        out.push_str("  node [shape=box, fontname=\"monospace\"];\n");
        for node in &self.nodes {
            let _ = writeln!(
                out,
                "  n{} [label=\"#{} {:?} {}\"];",
                node.index,
                node.index,
                node.opcode,
                type_lane_label(node.type_lane)
            );
        }
        for edge in &self.edges {
            let _ = writeln!(
                out,
                "  n{} -> n{} [label=\"{}\"];",
                edge.from,
                edge.to,
                edge.operand.as_str()
            );
        }
        out.push_str("}\n");
        out
    }

    /// Renders the graph as a Mermaid `flowchart TD` block that renders
    /// natively in GitHub markdown.
    #[must_use]
    pub fn to_mermaid(&self) -> String {
        let mut out = String::new();
        out.push_str("flowchart TD\n");
        for node in &self.nodes {
            let _ = writeln!(
                out,
                "  n{}[\"#{} {:?} {}\"]",
                node.index,
                node.index,
                node.opcode,
                type_lane_label(node.type_lane)
            );
        }
        for edge in &self.edges {
            let _ = writeln!(
                out,
                "  n{} -->|{}| n{}",
                edge.from,
                edge.operand.as_str(),
                edge.to
            );
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transpiler::assemble_rls;

    const SMALL_RLS: &str = "\
arena 0 len=4 lane=f64x8
node $a = ArenaInput f64x8 a=0
node $p = Mul f64x8 a=$a b=$a
node $s = ReduceSum f64x1 a=$p
output $s
";

    const PIPELINE_RLS: &str = "\
cap 0x0
arena 0 len=4096 lane=f64x8 mut=false align=64 ver=1
node $n0 = ArenaInput f64x8 fg=1 pol=simd proof=0 tok=read(0,1) a=0 b=0
node $n1 = ConstF64 f64x1 fg=1 pol=simd proof=0 tok=pure const=100.0
node $n2 = CmpGt maskx8 fg=1 pol=simd proof=0 tok=pure a=$n0 b=$n1
node $n3 = Mul f64x8 fg=1 pol=simd proof=0 tok=pure a=$n0 b=$n0
node $n4 = SelectZero f64x8 fg=1 pol=simd proof=0 tok=pure a=$n2 b=$n3
node $n5 = ReduceSum f64x1 fg=1 pol=simd proof=0 tok=pure a=$n4 b=0
output $n5
";

    fn graph_of(rls: &str) -> Result<ProgramGraph, String> {
        let prog = assemble_rls(rls).map_err(|e| e.to_string())?;
        Ok(build_program_graph(&prog))
    }

    #[test]
    fn test_graph_small_program_edges_follow_operand_semantics() -> Result<(), String> {
        let graph = graph_of(SMALL_RLS)?;
        assert_eq!(graph.node_count, 3);
        assert_eq!(graph.arena_count, 1);
        // ArenaInput's `in_a` is an arena id (no edge); Mul references node 0
        // through both slots; ReduceSum references node 1 through slot `a`.
        let expected = [
            GraphEdge {
                from: 0,
                to: 1,
                operand: GraphOperand::A,
            },
            GraphEdge {
                from: 0,
                to: 1,
                operand: GraphOperand::B,
            },
            GraphEdge {
                from: 1,
                to: 2,
                operand: GraphOperand::A,
            },
        ];
        assert_eq!(graph.edges.as_slice(), expected.as_slice());
        Ok(())
    }

    #[test]
    fn test_graph_const_nodes_have_no_edges() -> Result<(), String> {
        let graph = graph_of(PIPELINE_RLS)?;
        assert_eq!(graph.node_count, 6);
        // No edge may originate from the ConstF64 node (index 1): its slots
        // hold the constant's bit halves. CmpGt (2) reads nodes 0 and 1,
        // SelectZero (4) reads nodes 2 and 3, ReduceSum (5) reads node 4.
        assert!(graph.edges.iter().all(|e| e.to != 1));
        let to_2: Vec<GraphEdge> = graph.edges.iter().copied().filter(|e| e.to == 2).collect();
        assert_eq!(to_2.len(), 2);
        assert_eq!(to_2.first().map(|e| e.from), Some(0));
        assert_eq!(to_2.get(1).map(|e| e.from), Some(1));
        let to_5: Vec<GraphEdge> = graph.edges.iter().copied().filter(|e| e.to == 5).collect();
        assert_eq!(
            to_5.as_slice(),
            [GraphEdge {
                from: 4,
                to: 5,
                operand: GraphOperand::A
            }]
            .as_slice()
        );
        Ok(())
    }

    #[test]
    fn test_graph_json_golden() -> Result<(), String> {
        let graph = graph_of(SMALL_RLS)?;
        let expected = "\
{
  \"rl_format_version\": \"1.0\",
  \"node_count\": 3,
  \"arena_count\": 1,
  \"output_node\": 2,
  \"nodes\": [
    {\"index\": 0, \"opcode\": \"ArenaInput\", \"type_lane\": \"f64x8\", \"schedule\": {\"fusion_group\": 1, \"policy\": \"SimdStream\"}, \"proof_idx\": 0, \"in_a\": 0, \"in_b\": 0},
    {\"index\": 1, \"opcode\": \"Mul\", \"type_lane\": \"f64x8\", \"schedule\": {\"fusion_group\": 1, \"policy\": \"SimdStream\"}, \"proof_idx\": 0, \"in_a\": 0, \"in_b\": 0},
    {\"index\": 2, \"opcode\": \"ReduceSum\", \"type_lane\": \"f64x1\", \"schedule\": {\"fusion_group\": 1, \"policy\": \"SimdStream\"}, \"proof_idx\": 0, \"in_a\": 1, \"in_b\": 0}
  ],
  \"edges\": [
    {\"from\": 0, \"to\": 1, \"operand\": \"a\"},
    {\"from\": 0, \"to\": 1, \"operand\": \"b\"},
    {\"from\": 1, \"to\": 2, \"operand\": \"a\"}
  ]
}
";
        assert_eq!(graph.to_json(), expected);
        Ok(())
    }

    #[test]
    fn test_graph_dot_golden() -> Result<(), String> {
        let graph = graph_of(SMALL_RLS)?;
        let expected = "\
digraph rul {
  rankdir=TD;
  node [shape=box, fontname=\"monospace\"];
  n0 [label=\"#0 ArenaInput f64x8\"];
  n1 [label=\"#1 Mul f64x8\"];
  n2 [label=\"#2 ReduceSum f64x1\"];
  n0 -> n1 [label=\"a\"];
  n0 -> n1 [label=\"b\"];
  n1 -> n2 [label=\"a\"];
}
";
        assert_eq!(graph.to_dot(), expected);
        Ok(())
    }

    #[test]
    fn test_graph_mermaid_golden() -> Result<(), String> {
        let graph = graph_of(SMALL_RLS)?;
        let expected = "\
flowchart TD
  n0[\"#0 ArenaInput f64x8\"]
  n1[\"#1 Mul f64x8\"]
  n2[\"#2 ReduceSum f64x1\"]
  n0 -->|a| n1
  n0 -->|b| n1
  n1 -->|a| n2
";
        assert_eq!(graph.to_mermaid(), expected);
        Ok(())
    }

    #[test]
    fn test_graph_render_is_deterministic() -> Result<(), String> {
        let prog = assemble_rls(PIPELINE_RLS).map_err(|e| e.to_string())?;
        let first = build_program_graph(&prog);
        let second = build_program_graph(&prog);
        for format in [GraphFormat::Json, GraphFormat::Dot, GraphFormat::Mermaid] {
            assert_eq!(first.render(format), second.render(format));
            assert_eq!(first.render(format), first.render(format));
        }
        Ok(())
    }

    #[test]
    fn test_graph_function_relative_operands_resolve_to_absolute() -> Result<(), String> {
        // Inside a `Func` scope, value operands are function-relative: the
        // `End` node's result operand names the `ConstI64` node by its
        // function-relative index, which must resolve to absolute node 1.
        let rls = "\
cap NONE
proof 1 rule=region_decl target=0 lo=0 hi=16 witness=i64:plain
proof 2 rule=func_sig target=0 lo=0 hi=0 witness=i64
node $f0 = Func i64x1 a=0 b=0
node $v = ConstI64 i64x1 const_i64=42
node $e0 = End i64x1 a=$v b=1
output $f0
";
        let graph = graph_of(rls)?;
        assert_eq!(
            graph.edges.as_slice(),
            [GraphEdge {
                from: 1,
                to: 2,
                operand: GraphOperand::A
            }]
            .as_slice()
        );
        Ok(())
    }

    #[test]
    fn test_graph_format_parse() {
        assert_eq!(GraphFormat::parse("json"), Some(GraphFormat::Json));
        assert_eq!(GraphFormat::parse("dot"), Some(GraphFormat::Dot));
        assert_eq!(GraphFormat::parse("mermaid"), Some(GraphFormat::Mermaid));
        assert_eq!(GraphFormat::parse("svg"), None);
        assert_eq!(GraphFormat::parse(""), None);
    }

    fn manual_program(
        nodes: Vec<NodeFrame>,
        proofs: Vec<crate::bytecode::ProofEntry>,
    ) -> RulProgram {
        RulProgram {
            capability_mask: 0,
            arenas: Vec::new(),
            proofs,
            output_node: u32::try_from(nodes.len().saturating_sub(1)).unwrap_or(0),
            nodes,
            const_data: Vec::new(),
            link_meta: Vec::new(),
            ffi_meta: Vec::new(),
            export_meta: Vec::new(),
        }
    }

    fn plain_frame(opcode: Opcode, in_a: u32, in_b: u32) -> NodeFrame {
        NodeFrame {
            opcode,
            type_lane: TypeLane::I64_SCALAR,
            schedule: crate::bytecode::ScheduleHint::UNFUSED,
            proof_idx: 0,
            token_op: crate::bytecode::TokenOp::PURE,
            in_a,
            in_b,
        }
    }

    #[test]
    fn test_graph_fma_packed_operands_yield_b_and_c_edges() {
        // Nodes 0..2 are producers; node 3 is `Fma` with `a = 0` and the
        // packed pair `(b = 1, c = 2)` in `in_b`.
        let program = manual_program(
            vec![
                NodeFrame::const_i64(1, crate::bytecode::ScheduleHint::UNFUSED),
                NodeFrame::const_i64(2, crate::bytecode::ScheduleHint::UNFUSED),
                NodeFrame::const_i64(3, crate::bytecode::ScheduleHint::UNFUSED),
                NodeFrame::fma(
                    TypeLane::F64_SCALAR,
                    0,
                    1,
                    2,
                    crate::bytecode::ScheduleHint::UNFUSED,
                ),
            ],
            Vec::new(),
        );
        let graph = build_program_graph(&program);
        assert_eq!(
            graph.edges.as_slice(),
            [
                GraphEdge {
                    from: 0,
                    to: 3,
                    operand: GraphOperand::A
                },
                GraphEdge {
                    from: 1,
                    to: 3,
                    operand: GraphOperand::B
                },
                GraphEdge {
                    from: 2,
                    to: 3,
                    operand: GraphOperand::C
                },
            ]
            .as_slice()
        );
        // The `c` edge is visible under its own label in the JSON surface.
        assert!(graph.to_json().contains("\"operand\": \"c\""));
    }

    #[test]
    fn test_graph_chan_send_edge_only_for_scalar_channels() {
        use crate::bytecode::{ChanKind, ElemType, ProofEntry};
        // Slot 0: scalar channel. Slot 1: region channel. Slot 2: undeclared.
        let proofs = vec![
            ProofEntry::chan_decl(0, 4, ChanKind::Scalar, ElemType::I64, 0),
            ProofEntry::chan_decl(1, 4, ChanKind::Region, ElemType::F64, 16),
        ];
        let program = manual_program(
            vec![
                NodeFrame::const_i64(7, crate::bytecode::ScheduleHint::UNFUSED),
                plain_frame(Opcode::ChanSend, 0, 0),
                plain_frame(Opcode::ChanSend, 1, 0),
                plain_frame(Opcode::ChanTrySend, 2, 0),
            ],
            proofs,
        );
        let graph = build_program_graph(&program);
        // Only the scalar-channel send (node 1) carries a value edge; the
        // region send's `in_b` is a region slot and the undeclared slot
        // proves nothing, so nodes 2 and 3 have no edges.
        assert_eq!(
            graph.edges.as_slice(),
            [GraphEdge {
                from: 0,
                to: 1,
                operand: GraphOperand::B
            }]
            .as_slice()
        );
    }
}
