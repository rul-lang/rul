# Rul Language & `.rl` Binary Execution Specification (`v0.9.0` — 105-Opcode Core, Ownership, Linking, OS Systems I/O, Columnar Bridge, Thread-Per-Core Concurrency, `CAP_FFI` & Structured JSON Diagnostics)

> **Note (`v1.0.0` Format Freeze)**: This historical `v0.9.0` specification is preserved verbatim for pre-`v1.0` regression tests. The canonical frozen `v1.0.0` specification (including dual `x86_64` + `AArch64` `ELF64` ABIs, Kani formal proofs, differential fuzzing, and the `v1.x` compatibility contract) is published in [`docs/rul_spec_v1.md`](./rul_spec_v1.md).

- **Status**: APPROVED (`v0.9.0` Release — Columnar Dataflow, AVX2 Vector Math, Complete `v0.5` Turing-Complete Core, Complete `v0.6` Milestone 2, Complete `v0.7` Milestone 3, Complete `v0.8.0` 103-Opcode Milestone 4, and Complete `v0.9.0` 105-Opcode Milestone 5 across `v0-9-ffi-format-verifier-1`, `v0-9-ffi-aot-tier0-2`, `v0-9-json-repair-diagnostics-3`, and `v0-9-sqlite-rul50-exit-4`: `Section 5c` (`RLFF` v1) foreign-function import table, `CAP_FFI = 0x400`, `FfiBuf = 0x91` & `FfiCall = 0x92` (`CallArg proof=1` for 4–6 args), zero-LLVM dynamic `ELF64` emission (`PT_INTERP`, `PT_DYNAMIC`, `DT_NEEDED`, `.dynsym`, `.dynstr`, `.rela.dyn` `R_X86_64_GLOB_DAT`) alongside zero-unsafe out-of-process `Tier 0` FFI worker bridge, exhaustive `RUL-E001..RUL-E088` structured JSON diagnostics (`rul check --json`, `rul link --json`, `rul_diagnose_and_repair_hint`) with actionable `repair_hint` & `example_fix`, `stdlib/sqlite.rul` (`cap 0x408`), standalone persistent HTTP/1.1 + `SQLite` + OpenSSL `SHA-256` service `perf/v0_9_exit/sqlite_service.rul` under least-privilege `CapabilityMask = 0x548`, and the **Rul-50** LLM synthesis benchmark (`pass@1 = 96.0%`, `pass@2 = 98.0%`)). Milestone 6 (`v1.0` `AArch64` & format freeze) listed in [`ROADMAP.md`](../ROADMAP.md) is not part of this specification until implemented.
- **File Extensions**: `.rl` (128-bit binary graph), `.rul` (lossless flat symbolic IR)
- **Core Equation**:
  $$\text{Artifact (}\mathtt{.rl}\text{)} = \text{Algorithm} + \text{Schedule} + \text{Proof}$$
  $$\text{Engine} = \text{Linear Verifier } O(N) + \text{Tiered Stencil/Fuser/ELF64 AOT Engine } O(N)$$

---

## 1. Scope & Architectural Invariants

1. **Binary-First Single Source of Truth**:
   - Every executable Rul program and linkable library module is a flat binary `.rl` image aligned on 16-byte and 64-byte boundaries for direct zero-copy memory mapping (`mmap`).
   - The core execution engine contains zero textual lexers or AST parsers. Any conversion between an AI Agent's symbolic representation (`.rul`) and `.rl` is performed at the boundary by the $O(N)$ symbolic assembler/decompiler ([`src/transpiler.rs`](../src/transpiler.rs)).
2. **Forward-Ordered SSA Graph with Termination as a Capability Policy**:
   - Every instruction node at index $i$ (`0 <= i < node_count`, or function-relative index inside a `Func`..`End` scope) may only reference input nodes with indices strictly `< i`, so the entire program is verified in **a single forward linear scan $O(N)$**.
   - A columnar program (no structured opcodes) is a **Topological Single-Static-Assignment Directed Acyclic Graph (SSA-DAG)** and always terminates.
   - A structured program adds back edges only through `Loop` with `Br`/`BrIf` and recursion through `Call`/`CallIndirect`. Without `CAP_DIVERGE` (`0x08`) in `capability_mask`, every `Loop` must carry a `LoopBound` proof and the call graph must be acyclic, so the program is guaranteed to halt and the verifier computes a deterministic `StaticCostSummary`. With `CAP_DIVERGE`, unbounded loops and recursion are admitted subject to host-independent ISA stack/depth bounds (`MAX_CALL_DEPTH = 4096`, `MAX_STACK_UNITS = 1 << 20`).
3. **Orthogonal Separation of `Safety Verification` and `Intent Verification`**:
   - **Layer 1 — Safety Verification ($O(N)$ Static Check)**: Mathematically proves 100% absence of Use-After-Consume, Read/Write aliasing, mutation under live read leases, use of moved/dropped regions, buffer overflows, token version wraparound, capability escalation across linked modules, and unauthorized hardware I/O (`CapabilityMask`).
   - **Layer 2 — Intent & White-Box Verification (`AssertContract` + Tier 0 Golden Oracle + `rul trace`)**: Verifies output domain invariants (`!is_nan() && is_finite()`) and provides deterministic node-by-node telemetry (`min`, `max`, `sum`, `nan_or_inf_count`, and sample head values) across every SSA instruction.

---

## 2. Binary Layout of `.rl`

A `.rl` file or memory buffer consists of 4 mandatory sections followed by optional `v0.6` Section 5a (`const_data`), Section 5b (`link_meta`), and `v0.9` Section 5c (`ffi_meta`):

```text
+-----------------------------------------------------------------------+
| 1. RulHeader (64 bytes, 64-byte aligned)                              |
+-----------------------------------------------------------------------+
| 2. ArenaDescriptor Table (arena_count * 16 bytes)                     |
+-----------------------------------------------------------------------+
| 3. ProofEntry Sidecar Table (proof_count * 16 bytes)                  |
+-----------------------------------------------------------------------+
| 4. NodeFrame Table (node_count * 16 bytes — 128-bit Instruction DAG)  |
+-----------------------------------------------------------------------+
| 5a. Constant Data Section (const_data_bytes bytes, max 8 MiB) [v0.6]  |
+-----------------------------------------------------------------------+
| 5b. Module Link Metadata (link_meta_bytes bytes, max 2 MiB) [v0.6]    |
+-----------------------------------------------------------------------+
| 5c. Foreign-Function Import Table (ffi_meta_bytes, max 2 MiB) [v0.9]  |
+-----------------------------------------------------------------------+
```

When `const_data_bytes == 0`, `link_meta_bytes == 0`, and `ffi_meta_bytes == 0`, the binary image and its 64-bit FNV-1a `graph_hash` are byte-for-byte identical to `v0.5.0` (and `v0.8.0` whenever `ffi_meta_bytes == 0`).

### 2.1. `RulHeader` (64 bytes)

| Byte Offset | Field | Type | Description |
| :--- | :--- | :--- | :--- |
| `0..8` | `magic` | `[u8; 8]` | Canonical magic bytes: `b"RUL\x00\x01\x00\x00\x00"` |
| `8..16` | `graph_hash` | `u64` | 64-bit FNV-1a integrity hash over Sections 2–4; when Section 5a, 5b, or 5c is non-empty, folds domain-separated `0xD5` (`const_data`), `0xD6` (`link_meta`), and `0xD7` (`ffi_meta`) |
| `16..24` | `capability_mask` | `u64` | Hardware & OS capability bitmask (`CAP_NONE = 0x00`: pure compute with zero syscalls and deterministic `StaticCostSummary`; `CAP_NET_RING = 0x01`: hardware NIC ring; `CAP_STORAGE_DMA = 0x02`: StorageDMA; `CAP_GPU_DISPATCH = 0x04`: GpuDispatch; `CAP_DIVERGE = 0x08`: unbounded `Loop` & recursion; `CAP_FS_READ = 0x10`: read-only FS `SysOpenAt`/`SysRead`/`SysStat`/`SysClose`; `CAP_FS_WRITE = 0x20`: mutating FS `SysOpenAt`/`SysWrite`/`SysClose`; `CAP_NET = 0x40`: OS POSIX/BSD sockets & `epoll`, distinct from legacy `CAP_NET_RING = 0x01`; `CAP_CLOCK = 0x80`: `SysClockGettime`; `CAP_STDIO = 0x100`: `stdin`/`stdout`/`stderr`, `SysArgc`/`SysArgv`, and `SysExit`; `CAP_TASK = 0x200`: bounded MPMC channel primitives; `CAP_FFI = 0x400`: C ABI foreign-function imports (`Section 5c`, `FfiBuf`, `FfiCall`); `CAP_OS_IO_MASK = 0x5F0`) |
| `24..28` | `arena_count` | `u32` | Number of declared columnar `ArenaDescriptor` entries |
| `28..32` | `proof_count` | `u32` | Number of refinement certificates in the `ProofEntry` sidecar table |
| `32..36` | `node_count` | `u32` | Number of 128-bit instruction frames in the `NodeFrame` table |
| `36..40` | `output_node` | `u32` | 0-based index of the primary output node (entry `Func` node in function programs) |
| `40..44` | `const_data_bytes` | `u32` | Byte length of Section 5a (`const_data`, `<= MAX_CONST_DATA_BYTES = 8 MiB`) |
| `44..48` | `link_meta_bytes` | `u32` | Byte length of Section 5b (`link_meta`, `<= MAX_LINK_META_BYTES = 2 MiB`) |
| `48..52` | `ffi_meta_bytes` | `u32` | Byte length of Section 5c (`ffi_meta`, `RLFF` v1, `<= MAX_FFI_META_BYTES = 2 MiB`) |
| `52..64` | `reserved` | `[u8; 12]` | Reserved trailing header bytes (must be all zeros; non-zero fails closed with `InvalidReservedHeader`) |

### 2.2. `ArenaDescriptor` (16 bytes)

Every columnar input or mutable memory arena is a homogeneous **Structure-of-Arrays (SoA) Column**:

| Byte Offset | Field | Type | Description |
| :--- | :--- | :--- | :--- |
| `0..4` | `arena_id` | `u32` | Arena identifier (`0 .. arena_count - 1`) |
| `4..8` | `element_count` | `u32` | Number of elements in the column (`Shape Length`) |
| `8` | `type_lane` | `u8` | Element type and SIMD lane width (see Section 2.4) |
| `9` | `mutability` | `u8` | `0 = Immutable Input`, `1 = Linear Mutable Region` |
| `10..12` | `alignment` | `u16` | Byte alignment requirement (`64` bytes for AVX-512 / CPU cache line) |
| `12..16` | `initial_version` | `u32` | Initial `AffineToken` version (`u16` lower bits) for this `Arena` |

### 2.3. `ProofEntry` (16 bytes — Sidecar Refinement & Metadata Table)

In columnar data pipelines, over 90% of nodes use `proof_idx = 0` (`TRIVIAL_BY_SHAPE` — bounds-safe by construction because operand columns share an identical `element_count`). The `ProofEntry` sidecar table carries 13 `ProofRuleKind`s (`1..=13`), split between node-referenced proofs (`proof_idx` in `1..=255`) and pre-scanned declarative tables (`FuncSig`, `RegionDecl`, `FuncRegionEffect`, `ConstDataSeg`, `BrTableSpec`, `CallTable`, `ChanDecl`):

| `rule_kind` | `target_arena` (`u16`) | `bound_lo` (`u32`) | `bound_hi` (`u32`) | `witness_node` (`u32`) |
| :--- | :--- | :--- | :--- | :--- |
| `1 = SliceBounds` | Target `Arena` ID | Non-negative `lo` | `hi <= effective_target_len` | `0` |
| `2 = GatherIndexInBounds` | Target `Arena` ID | `0` | `hi <= effective_target_len` | Witness index node (`in_b`) |
| `3 = BlockSig` | Tracked arena ID (`0` if none) | Arena version on entry | Arena version on exit (`lo <= hi`) | Result `type_lane` byte, or `0` for void |
| `4 = LoopBound` | `0` | `0` | Max back-edge iterations (`1..=1_000_000`) | `0` |
| `5 = FuncSig` | Dense `func_id` (`0..N`) | `arity` (`0..=4`) | Packed 4-bit param `ElemType`s | Return `ElemType`, or `0` for `void` |
| `6 = RegionDecl` | Region `slot` (`0..63`) | `min_len` | `max_len` (`max_len * elem_bytes <= 256 MiB`) | `elem \| (role << 8)` (`0=Plain`, `1=Input`, `2=Output`) |
| `7 = RegionIndexInBounds` | Region `slot` (`0..63`) | `0` | `hi <= min_len` (proves `ConstI64` or `BitAnd(_, C)`) | `0` |
| `8 = FuncRegionEffect` | `func_id` | Region `slot` (`0..63`), or `0xFFFF` (`REGION_FOOTPRINT_NONE`) | `pre` state (`0=Owned`, `1=Leased`, `2=Moved`) | `post` state (`0=Owned`, `1=Leased`, `2=Moved`) |
| `9 = ConstDataSeg` | Dense `seg_id` (`0..S`) | Byte offset in Section 5a | Byte length in Section 5a | `0` |
| `10 = ConstDataInBounds` | `seg_id` | `0` | `hi <= seg_len` (elides `ConstDataLoad` check) | `0` |
| `11 = BrTableSpec` | `default_depth` | Byte offset of `u32` target depths in Section 5a | `case_count` (`1..=4096`) | Dense `br_table_id` (`0..B`) |
| `12 = CallTable` | Dense `table_id` (`0..T`) | Byte offset of `u32` `func_id`s in Section 5a | `entry_count` (`1..=4096`) | `0` |
| `13 = ChanDecl` | Channel `slot` (`0..63`) | `capacity` (`1..=65_536`) | `region_max_len` (`0` for `Scalar`, `>= 1` for `Region`) | `kind \| (elem << 8)` (`0=Scalar`, `1=Region`) |

**`FuncRegionEffect` (`rule_kind = 8`) & `pre=leased` Semantics**:
- Each function `f` declares its touched region footprint `dom(f)` via one or more `FuncRegionEffect` entries (or a single empty-footprint sentinel `slot=none` / `0xFFFF`). Omitting all `FuncRegionEffect` entries for `f` defaults `dom(f)` to all declared regions as `Owned -> Owned` (backward-compatible with `v0.5`).
- At every `Call` and `CallIndirect` site, the verifier enforces the **frame rule**: `dom(callee) ⊆ dom(caller)`, and for every slot in `dom(callee)`, the caller's live typestate bitmasks must **match the callee's precondition exactly** (`(state.region_owned & dom) == callee.pre_owned && (state.region_leased & dom) == callee.pre_leased`).
- Specifically, declaring **`pre=leased, post=leased`** on slot `S` means:
  1. The caller **must** hold an active `RegionLease` on slot `S` at the call site (calling with `S` in `Owned` or `Moved` state is rejected with `RegionTypestateMismatch`).
  2. Inside the callee, slot `S` begins in `Leased` state, allowing read-only operations (`RegionLen`, `RegionLoad`) while statically forbidding mutation (`RegionStore`, `RegionGrow`, `RegionNew`, `RegionFree`, `RegionDrop`, `RegionMove`) or nested `RegionLease`.
  3. On return, slot `S` remains `Leased` in the caller until the caller executes `RegionEndLease`. The slot is then read-only for that function: it may `RegionEndLease S` and `RegionLease S` again, but any operation that writes, reallocates, or moves `S` (in the function or in any callee) is rejected with `InvalidRegionEffect`. `TaskSpawn` writes none of the caller's slots, because a worker has its own regions. The check is a single pass: a forward, recursive, or otherwise not yet verified callee is conservatively assumed to write its whole footprint except the slots it declares `pre=leased, post=leased`. Imported callees are checked when the linker verifies the linked image.
  4. Slots outside `dom(callee)` retain their caller typestate unchanged across the call (frame rule).
  5. Entry functions must require `Owned` (`pre_leased == 0`) on every slot in `dom(entry)`.

### 2.4. 128-Bit `NodeFrame` Instruction Layout (16 bytes)

```text
Byte:  0          1            2            3            4..7 (32-bit)
     +----------+------------+------------+------------+------------------------+
     | opcode   | type_lane  | schedule   | proof_idx  | token_op (32 bits)     |
     | (u8)     | (u8)       | _hint (u8) | (u8)       | [mode:2b|id:14b|ver:16]|
     +----------+------------+------------+------------+------------------------+
     | in_a (u32)                         | in_b (u32)                          |
     +------------------------------------+-------------------------------------+
Byte:  8..11 (32-bit)                       12..15 (32-bit)
```

1. **`opcode (u8)` — 103-Opcode Instruction Set (30 columnar opcodes from `v0.4`, 30 `v0.5` TC Core opcodes across slices `1..3`, 8 `v0.6` ownership, constant-data, and dispatch opcodes, 23 `v0.7` OS systems I/O, networking/epoll, and columnar region bridge opcodes, and 12 `v0.8` bounded MPMC channel, eventfd wakeup, and share-nothing 1:1 worker task opcodes)**:
   - **Data, Constants & Locals (`0x01..=0x09`)**:
     - `0x01` `ArenaInput`: Load columnar slice from `ArenaDescriptor[in_a]`.
     - `0x02` `ConstF64`: 64-bit IEEE-754 floating-point constant (`bits = in_a | (in_b << 32)`).
     - `0x03` `ArenaSlice`: Zero-copy sub-slice of `in_a` certified by `proof_idx`.
     - `0x04` `ArenaMutate`: Linear in-place mutation of mutable `Arena[in_a]` with values from `in_b`, consuming the current `AffineToken` and advancing its version by `+1`.
     - `0x05` `ConstI64`: 64-bit integer constant (`bits = in_a | (in_b << 32)`).
     - `0x06` `LocalGet`: Read scalar local slot `in_a` (`0 <= in_a < 64`).
     - `0x07` `LocalSet`: Write scalar node `in_b` to local slot `in_a` (`0 <= in_a < 64`).
     - `0x08` `ConstDataLen`: Query byte length of declared `ConstDataSeg[in_a]` (`I64`, `in_b == 0`, `proof_idx == 0`).
     - `0x09` `ConstDataLoad`: Load scalar `U8` or little-endian `I64` at byte offset `in_b` from `ConstDataSeg[in_a]` (runtime bounds-checked unless `proof_idx -> ConstDataInBounds`).
   - **Arithmetic, Comparisons, Math, Reductions, Masks & Bitwise (`0x10..=0x2F`, `0x38..=0x39`)**:
     - `0x10` `Add`: Elementwise/scalar addition (`I64`/`U8` wrapping).
     - `0x11` `Sub`: Elementwise/scalar subtraction (`I64`/`U8` wrapping).
     - `0x12` `Mul`: Elementwise/scalar multiplication (`I64`/`U8` wrapping).
     - `0x13` `Div`: Elementwise IEEE-754 `F64` division, or checked scalar `I64` (signed) / `U8` (unsigned) division (traps with exit `72` on zero or `i64::MIN / -1`).
     - `0x14` `CmpGt`: Branchless greater-than predicate (`a > b`).
     - `0x15` `SelectZero`: Branchless predicated selection (`mask ? val : 0`).
     - `0x16` `Min`: Branchless elementwise minimum.
     - `0x17` `Max`: Branchless elementwise maximum.
     - `0x18` `CmpLt`: Branchless less-than predicate (`a < b`).
     - `0x19` `CmpEq`: Branchless equality predicate (`a == b`).
     - `0x1A` `Abs`: Branchless IEEE-754 absolute value.
     - `0x1B` `Sqrt`: Branchless IEEE-754 square root.
     - `0x1C` `Floor`: Branchless floor rounding toward $-\infty$.
     - `0x1D` `Ceil`: Branchless ceiling rounding toward $+\infty$.
     - `0x1E` `Ln`: Elementwise natural logarithm.
     - `0x1F` `Exp`: Elementwise natural exponential.
     - `0x20` `FilterCompact`: Stream compaction filtering elements of `in_b` where mask `in_a` is true.
     - `0x21` `ReduceSum`: Horizontal sum reduction of column `in_a` to scalar `f64`.
     - `0x22` `ReduceMax`: Horizontal maximum reduction of column `in_a` to scalar `f64`.
     - `0x23` `Gather`: Indirect indexed gather `target[indices[i]]` (requires `proof_idx > 0` and exact integer float indices `idx.fract() == 0.0`).
     - `0x24` `ReduceMin`: Horizontal minimum reduction of column `in_a` to scalar `f64`.
     - `0x25` `MaskAnd`: Branchless boolean mask conjunction.
     - `0x26` `MaskOr`: Branchless boolean mask disjunction.
     - `0x27` `Fma`: Single-rounded IEEE-754 fused multiply-add (`in_b` packs `(b: u16) | (c << 16)`).
     - `0x28` `MaskNot`: Scalar boolean mask negation (`!in_a`).
     - `0x29` `Cast`: Explicit scalar cast (`F64`/`I64`/`U8`/`BoolMask`; float-to-int out-of-range/NaN traps with exit `73`).
     - `0x2A` `BitAnd`: Scalar `I64`/`U8` bitwise AND.
     - `0x2B` `BitOr`: Scalar `I64`/`U8` bitwise OR.
     - `0x2C` `BitXor`: Scalar `I64`/`U8` bitwise XOR.
     - `0x2D` `Shl`: Scalar `I64`/`U8` shift left (`& 63` / `& 7`).
     - `0x2E` `ShrU`: Scalar `I64`/`U8` logical shift right (`& 63` / `& 7`).
     - `0x2F` `Rem`: Checked scalar `I64` (signed) / `U8` (unsigned) remainder (traps with exit `72`).
     - `0x38` `ShrS`: Scalar `I64` arithmetic shift right (`& 63`).
     - `0x39` `CmpLtU`: Scalar `I64` unsigned less-than comparison (`(a as u64) < (b as u64)`).
   - **Hardware I/O & Contract (`0x30`, `0x40`)**:
     - `0x30` `RingEnqueue`: Enqueue output to hardware ring buffer (requires `CAP_NET_RING`).
     - `0x40` `AssertContract`: Runtime contract assertion verifying finite, non-NaN scalar output.
   - **Structured Control Flow, Functions & Dispatch (`0x50..=0x5C`)**:
     - `0x50` `Block`: Structured forward-exit block header (optional `proof_idx -> BlockSig`).
     - `0x51` `Loop`: Structured backward-branch loop header (`proof_idx -> LoopBound`, or `0` with `CAP_DIVERGE`).
     - `0x52` `If`: Structured conditional header (`in_a = cond_node`; optional `proof_idx -> BlockSig`).
     - `0x53` `Else`: Alternate branch delimiter of enclosing `If` (`in_a = optional_then_result`, `in_b = has_result`).
     - `0x54` `End`: Terminator of innermost `Func`, `Block`, `Loop`, or `If` (`in_a = optional_result`, `in_b = has_result`).
     - `0x55` `Br`: Unconditional relative structured branch (`in_a = relative_depth`).
     - `0x56` `BrIf`: Conditional relative structured branch (`in_a = cond_node`, `in_b = relative_depth`).
     - `0x57` `Func`: Function scope header (`proof_idx == 0`, `in_a = func_id`, `in_b = 0`; function-relative operands, `<= 65,535` nodes per function).
     - `0x58` `Return`: Return from enclosing function (`in_a = rel_val_node` or `0` for `void`).
     - `0x59` `Call`: Direct function call (`in_a = target_func_id`, `in_b = (arg0: u16) | (arg1 << 16)` with `0xFFFF` sentinel).
     - `0x5A` `CallArg`: Extra call arguments `arg2`/`arg3` immediately preceding `Call` or `CallIndirect`.
     - `0x5B` `BrTable`: Dense multi-way structured switch (`in_a = selector_node` of `I64` or `U8`, `in_b = br_table_id`, `proof_idx == 0`; each `BrTableSpec` is single-use).
     - `0x5C` `CallIndirect`: Typed indirect function call (`in_a = (table_id: u16) | (idx_node << 16)`, `in_b = (arg0: u16) | (arg1 << 16)`, optional preceding `CallArg`; out-of-range table index traps with exit `76`).
   - **Statically Named Growable Regions & Typestate Ownership (`0x60..=0x69`)**:
     - `0x60` `RegionNew`: Reset declared region `in_a` to `in_b` zeroed elements (`Moved` or `Owned` -> `Owned`).
     - `0x61` `RegionGrow`: Append `in_b` zeroed elements to `Owned` region `in_a`; yields new length (`I64`).
     - `0x62` `RegionLen`: Query current element length of `Owned` or `Leased` region `in_a` (`I64`).
     - `0x63` `RegionLoad`: Load element at index `in_b` from `Owned` or `Leased` region `in_a` (runtime bounds-checked unless `proof_idx -> RegionIndexInBounds`).
     - `0x64` `RegionStore`: Store element into `Owned` region `in_a` (`in_b = (idx: u16) | (val << 16)`).
     - `0x65` `RegionFree`: Unmap `Owned` region `in_a` (`min_len == 0`) and set length to `0` (remains `Owned`).
     - `0x66` `RegionLease`: Begin zero-cost compile-time read lease on region `in_a` (`Owned -> Leased`).
     - `0x67` `RegionEndLease`: End zero-cost compile-time read lease on region `in_a` (`Leased -> Owned`).
     - `0x68` `RegionMove`: Move descriptor ownership from `Owned` `in_a` to `Moved` `in_b` (`src: Owned -> Moved`, `dst: Moved -> Owned`; requires matching `elem`, `Plain` role, `dst.min_len == 0`, `src.max_len <= dst.max_len`).
     - `0x69` `RegionDrop`: Unmap and mark `Owned` `Plain` (`min_len == 0`) region `in_a` as `Moved` (`Owned -> Moved`).
   - **Columnar Region Bridge (`0x6A..=0x6B`)**:
     - `0x6A` `RegionColumn`: Zero-copy columnar view of a declared `Owned` or `Leased` `F64`/`BoolMask` region inside a Columnar Kernel `Func` (`in_a = slot`, `in_b = len_node` or `0xFFFF` for full region length).
     - `0x6B` `RegionColumnStore`: In-place columnar write to an `Owned` `F64`/`BoolMask` region inside a Columnar Kernel `Func` (`in_a = (slot: u16) | (len_node_or_0xFFFF << 16)`, `in_b = col_val_node`; void).
   - **Capability-Gated OS Arguments, Filesystem, Clock & Exit Syscalls (`0x70..=0x78`)**:
     - `0x70` `SysArgc`: Query user argument count (`argc - 1 >= 0`, excluding `argv[0]`; `in_a = 0`, `in_b = 0`; yields `I64`; requires `CAP_STDIO`).
     - `0x71` `SysArgv`: Copy user argument `arg_idx` into an `Owned` `U8` region slice (`in_a = (arg_idx_node, dst_slot)`, `in_b = (dst_off_node, max_len_node)`; yields length or `-EINVAL`/`-ERANGE`; requires `CAP_STDIO`).
     - `0x72` `SysOpenAt`: Open a file or directory relative to `dirfd` (`AT_FDCWD = -100` or open directory VFD) using a `U8` path region (`Owned` or `Leased`; `in_a = dirfd_node`, `in_b = path_slot`, preceded by `CallArg(path_off, path_len, flags, mode)`; yields VFD `>= 3` or `-errno`; requires `CAP_FS_READ` and/or `CAP_FS_WRITE`, always OR-ing `O_CLOEXEC`).
     - `0x73` `SysRead`: Read bytes from `fd 0` (`CAP_STDIO`), file VFD (`CAP_FS_READ`), or socket VFD (`CAP_NET`) into an `Owned` `U8` region slice (`in_a = (fd_node, dst_slot)`, `in_b = (dst_off_node, len_node)`; yields bytes read or `-errno`).
     - `0x74` `SysWrite`: Write bytes from an `Owned` or `Leased` `U8` region slice to `fd 1`/`2` (`CAP_STDIO`), file VFD (`CAP_FS_WRITE`), or socket VFD (`CAP_NET`, `MSG_NOSIGNAL`-safe) (`in_a = (fd_node, src_slot)`, `in_b = (src_off_node, len_node)`; yields bytes written or `-errno`).
     - `0x75` `SysClose`: Close an open virtual file descriptor `>= 3` (`in_a = fd_node`, `in_b = 0`; yields `0` or `-errno`; requires `CAP_FS_READ | CAP_FS_WRITE | CAP_NET`; closing `0..=2` returns `-EPERM`).
     - `0x76` `SysStat`: Stat a file by FD (`path_slot == 0xFFFF`) or path (`dirfd`, `Owned`/`Leased` `U8` `path_slot`) writing 8 canonical `I64` fields (`size`, `mode`, `mtime_sec`, `mtime_nsec`, `ino`, `nlink`, `uid`, `gid`) into an `Owned` `I64` region `out_slot[out_off..out_off+8]` (`in_a = (fd_or_dirfd_node, path_slot_or_0xFFFF)`, `in_b = (out_slot, out_off_node)`, preceded by `CallArg(path_off, path_len, flags)`; requires `CAP_FS_READ`).
     - `0x77` `SysClockGettime`: Query OS clock in nanoseconds (`0 = CLOCK_REALTIME`, `1 = CLOCK_MONOTONIC`; `in_a = clock_id_node`, `in_b = 0`; yields `I64` or `-EINVAL`; requires `CAP_CLOCK`).
     - `0x78` `SysExit`: Terminate the process immediately with exit status clamped to `0..=63` (`<= 0 -> 0`, `1..=63 -> code`, `> 63 -> 63`; `in_a = code_node`, `in_b = 0`; void terminator with bottom typestate `⊥`; requires `CAP_STDIO`).
   - **Capability-Gated OS Sockets & Portable `epoll` Multiplexing (`0x79..=0x84`, all require `CAP_NET = 0x40`)**:
     - `0x79` `SysSocket`: Create an IPv4 (`AF_INET = 2`) or IPv6 (`AF_INET6 = 10`) TCP (`SOCK_STREAM = 1`) or UDP (`SOCK_DGRAM = 2`) socket (`in_a = (domain_node, type_node)`, `in_b = flags_node` with `SOCK_CLOEXEC` always OR-ed and optional `SOCK_NONBLOCK`; yields VFD `>= 3` or `-errno`).
     - `0x7A` `SysSetsockopt`: Configure portable socket options (`1 = SO_REUSEADDR`, `2 = TCP_NODELAY`, `3 = SO_REUSEPORT`; `in_a = (fd_node, opt_kind_node)`, `in_b = val_node`; yields `0` or `-errno`).
     - `0x7B` `SysBind`: Bind a socket VFD to a POSIX `sockaddr_in` (`16 B`) or `sockaddr_in6` (`28 B`) in an `Owned`/`Leased` `U8` region (`in_a = (fd_node, addr_slot)`, `in_b = (addr_off_node, addr_len_node)`; yields `0` or `-errno`).
     - `0x7C` `SysListen`: Mark a bound TCP socket as passive listening (`in_a = fd_node`, `in_b = backlog_node`; yields `0` or `-errno`).
     - `0x7D` `SysAccept`: Accept a pending TCP connection (`in_a = (fd_node, addr_slot_or_0xFFFF)`, `in_b = (addr_off_node_or_0xFFFF, flags_node)` with `SOCK_CLOEXEC` always OR-ed; optional `Owned` `U8` `addr_slot`; yields client VFD `>= 3` or `-errno`).
     - `0x7E` `SysConnect`: Connect a socket VFD to a remote `sockaddr_in`/`sockaddr_in6` in an `Owned`/`Leased` `U8` region (`in_a = (fd_node, addr_slot)`, `in_b = (addr_off_node, addr_len_node)`; yields `0`, `-EINPROGRESS` on non-blocking TCP connect, or `-errno`).
     - `0x7F` `SysGetsockname`: Query a socket VFD's local address into an `Owned` `U8` region (`in_a = (fd_node, addr_slot)`, `in_b = (addr_off_node, max_len_node)`; yields `16`/`28` or `-errno`).
     - `0x80` `SysSendTo`: Send bytes from an `Owned`/`Leased` `U8` region on a socket VFD with `MSG_NOSIGNAL` (never raising `SIGPIPE`) and optional destination `sockaddr` (`in_a = (fd_node, buf_slot)`, `in_b = (buf_off_node, buf_len_node)`, preceded by `CallArg(addr_slot_or_0xFFFF, addr_off_node, addr_len_node)`; yields bytes sent or `-errno`).
     - `0x81` `SysRecvFrom`: Receive bytes into an `Owned` `U8` region from a socket VFD with optional `Owned` `U8` peer `sockaddr` (`in_a = (fd_node, buf_slot)`, `in_b = (buf_off_node, buf_len_node)`, preceded by `CallArg(addr_slot_or_0xFFFF, addr_off_node, addr_max_len_node)`; yields bytes received or `-errno`).
     - `0x82` `SysEpollCreate`: Create a Linux `epoll` instance (`in_a = flags_node`, `in_b = 0`, always OR-ing `EPOLL_CLOEXEC`; yields epoll VFD `>= 3` or `-errno`).
     - `0x83` `SysEpollCtl`: Add (`1`), delete (`2`), or modify (`3`) a socket or `eventfd` VFD watch on an `epoll` VFD (`in_a = (epfd_node, op_node)`, `in_b = fd_node`, preceded by `CallArg(events_node, token_node)` permitting `EPOLLIN | EPOLLOUT | EPOLLERR | EPOLLHUP`; yields `0` or `-errno`).
     - `0x84` `SysEpollWait`: Wait for ready socket events (`max_events` in `1..=1024`) and unpack canonical `[events_mask, user_token]` `I64` pairs into an `Owned` `I64` region `out_slot[out_off .. out_off + 2 * max_events]` (`in_a = (epfd_node, out_slot)`, `in_b = out_off_node`, preceded by `CallArg(max_events_node, timeout_ms_node)`; yields ready event count or `-errno`).
   - *Bounded MPMC Channels (`v0.8`, `CAP_TASK = 0x200`; blocking ops also require `CAP_DIVERGE = 0x08`)*:
     - `0x85` `ChanSend`: Blocking send on channel `in_a` (`in_b = val_node` for `Scalar` or `src_region_slot` `Owned -> Moved` for `Region`; yields `0` or `-32` `-EPIPE`; requires `CAP_TASK | CAP_DIVERGE`).
     - `0x86` `ChanTrySend`: Non-blocking send on channel `in_a` (`in_b = val_node` for `Scalar` or `src_region_slot` `Owned -> Owned` for `Region`; yields `0`, `-11` `-EAGAIN`, or `-32` `-EPIPE`; requires `CAP_TASK`).
     - `0x87` `ChanRecv`: Blocking receive on channel `in_a` (`in_b = 0` for `Scalar` storing payload in `[r15 + 2184]` or `dst_region_slot` `Moved -> Owned` for `Region`; yields `1` or `0`; requires `CAP_TASK | CAP_DIVERGE`).
     - `0x88` `ChanTryRecv`: Non-blocking receive on channel `in_a` (`in_b = 0` for `Scalar` or `dst_region_slot` `Moved -> Owned` for `Region`; yields `1`, `0`, or `-11` `-EAGAIN`; requires `CAP_TASK`).
     - `0x89` `ChanRecvVal`: Read thread-private last dequeued scalar `I64` payload from `[r15 + 2184]` (`in_a = 0`, `in_b = 0`; yields `I64`; requires `CAP_TASK`).
     - `0x8A` `ChanClose`: Close channel `in_a` idempotently and wake all waiters (`in_a = chan_slot`, `in_b = 0`; yields `0`; requires `CAP_TASK`).
   - *Eventfd Wakeup & Share-Nothing 1:1 Worker Tasks (`v0.8`, `0x8B..=0x90`)*:
     - `0x8B` `SysEventfd`: Create a Linux `eventfd2` VFD (`in_a = initval_node` in `0..=u32::MAX`, `in_b = flags_node` permitting `EFD_NONBLOCK | EFD_CLOEXEC`, always OR-ing `EFD_CLOEXEC`; yields VFD `>= 3` or `-errno`; requires `CAP_NET = 0x40`).
     - `0x8C` `ChanBindEventfd`: Bind an `eventfd` VFD (`in_b = evfd_node`) or unbind (`-1`) on channel `in_a` so `ChanSend`, `ChanTrySend`, and `ChanClose` automatically wake `SysEpollWait` (`yields 0` or `-EBADF`/`-EINVAL`; requires `CAP_TASK | CAP_NET = 0x240`). Closing a bound `eventfd` VFD via `SysClose` automatically unbinds it from every channel that references it (and removes it from all `epoll` instances), so subsequent wakes never write to a closed or reused OS descriptor.
     - `0x8D` `TaskSpawn`: Spawn a 1:1 OS worker thread executing declared `target_func_id` (`in_a = func_id` with `0..=4` `I64` args packed in `in_b` + optional preceding `CallArg`, return `I64` or `void`, transitive $O(1)$ region isolation forbidding `Input`/`Output` regions in `dom`, `pre_leased != 0`, and `pre_owned` on `min_len > 0` regions while permitting `Plain` `min_len > 0` regions with `pre=moved` allocated via `RegionNew`; yields generation-tagged handle `(gen << 16) | slot` in `1..=64` or `-11` `-EAGAIN`; requires `CAP_TASK | CAP_DIVERGE = 0x208`).
     - `0x8E` `TaskJoin`: Join worker task handle `in_a` (`in_b = 0`), reclaiming its stack, `worker_r15`, and un-dropped worker-local regions (`yields` worker `I64` result or `0` for `void`, or `-EINVAL`/`-ESRCH`/`-EDEADLK`; requires `CAP_TASK | CAP_DIVERGE = 0x208`).
     - `0x8F` `TaskSelf`: Read the current thread's handle (`0` on `main`, `(gen << 16) | slot` on a worker; `in_a = 0`, `in_b = 0`; yields `I64`; requires `CAP_TASK = 0x200`).
     - `0x90` `SysCpuCount`: Query available hardware CPU count `>= 1` (`in_a = 0`, `in_b = 0`; yields `I64`; requires `CAP_TASK = 0x200`).
   - *Bounds- & Typestate-Checked C ABI FFI (`v0.9`, `0x91..=0x92`, `CAP_FFI = 0x400`; extends the `v0.8` 103-Opcode base to 105 opcodes)*:
     - `0x91` `FfiBuf`: Construct a non-escaping region slice descriptor (`in_a = (slot: u16) | ((mode: u16) << 16)` where `0 = PtrRo`, `1 = PtrNul`, `2 = PtrMut`; `in_b = (off_node: u16) | ((len_node: u16) << 16)` both `Scalar I64`; `PtrRo`/`PtrNul` require `Leased` `U8`; `PtrMut` requires `Owned` unleased `Plain`/`Output` `U8` or `I64`; requires `CAP_FFI = 0x400`).
     - `0x92` `FfiCall`: Invoke Section 5c foreign function `ffi_id` (`in_a = (ffi_id: u16) | ((arg0: u16) << 16)`, `in_b = (arg1: u16) | ((arg2: u16) << 16)` with `0xFFFF` sentinels; optional immediately preceding `CallArg` with `proof_idx = 1` packing `arg3..=arg5`; statically rejects mutable slot aliasing and transitive execution inside `TaskSpawn` workers; requires `CAP_FFI = 0x400`).
2. **`type_lane (u8)`**:
   - High 4 bits (`ElemType`): `0x1 = F64`, `0x2 = I64`, `0x3 = BoolMask`, `0x5 = U8`.
   - Low 4 bits (`SimdWidth`): `0x1 = Scalar`, `0x4 = Lane4 (256-bit AVX2)`, `0x8 = Lane8 (512-bit AVX-512 / 8-way unrolled)`.
3. **`schedule_hint (u8)`**:
   - High 4 bits (`fusion_group`): `0` = Unfused; `1..15` = Kernel Fusion Group ID.
   - Low 4 bits (`exec_policy`): `0 = AutoL1Tile`, `1 = SimdStream`, `2 = MultiCore`, `3 = GpuDma`.
4. **`token_op (u32)`**:
   - High 2 bits (`TokenMode`): `0b00` (`PureValue`), `0b01` (`ReadLease`), `0b10` (`AffineConsume`, advancing live version via `checked_add(1)` with `TokenVersionOverflow` protection on `u16::MAX`).

### 2.5. Section 5a (`const_data`) Layout & Validation Rules

When non-empty, Section 5a carries up to `MAX_CONST_DATA_BYTES = 8 MiB` (`8,388,608` bytes) of immutable read-only payload bytes referenced by `ProofRuleKind::ConstDataSeg`, `BrTableSpec`, and `CallTable`:

- **In-bounds, ascending, non-overlapping table rule**: Scanning `program.proofs` in proof-table order, every `ConstDataSeg`, `BrTableSpec`, and `CallTable` payload byte range `[lo, hi)` must satisfy `lo >= prev_end && hi <= const_data_bytes` (monotonically ascending and strictly non-overlapping across all three table kinds). Any violation fails verification with `VerifyErrorKind::InvalidConstDataTable` (`out of bounds, unordered, or overlaps a previous table`).
- **Payload encodings and dense IDs**:
  - `ConstDataSeg` (`rule_kind = 9`): `[bound_lo .. bound_lo + bound_hi)` stores raw immutable segment bytes (`witness_node == 0`; `seg_id` must form a dense `0..S` range with no duplicates or gaps).
  - `BrTableSpec` (`rule_kind = 11`): `[bound_lo .. bound_lo + 4 * case_count)` stores `case_count` (`1..=4096`) little-endian `u32` relative branch target depths (`br_table_id` in `witness_node` must form a dense `0..B` range; each table may be referenced by at most one `BrTable`).
  - `CallTable` (`rule_kind = 12`): `[bound_lo .. bound_lo + 4 * entry_count)` stores `entry_count` (`1..=4096`) little-endian `u32` `func_id`s (`witness_node == 0`; `table_id` must form a dense `0..T` range; every entry must name a declared function and all entries in a table must share an identical `FuncSig` and `FuncRegionContract`).

### 2.6. Section 5b (`link_meta`) Canonical Symbol Table (`RLMK` v1)

When non-empty, Section 5b encodes module exports and imports for separate verification (`verify_module`) and linking (`link_modules` / `rul link`):

| Offset | Field | Type | Description |
| :--- | :--- | :--- | :--- |
| `0..4` | `magic` | `[u8; 4]` | `b"RLMK"` |
| `4..6` | `version` | `u16` | `1` |
| `6..8` | `entry_count` | `u16` | Number of `LinkSymbol` records (`<= 4096`) |
| `8..` | `entries` | `[LinkSymbol]` | Packed `(direction: u8 [0=Export, 1=Import], kind: u8 [0=Func, 1=Region, 2=Chan], local_id: u16, name_len: u16 [1..=128], name_ascii: [u8; name_len])` with charset `[A-Za-z0-9_.:/-]+` |

In `.rul`, these correspond losslessly to `export func <name> <fid>`, `import func <name> <fid>`, `export region <name> <slot>`, `import region <name> <slot>`, `export chan <name> <slot>`, and `import chan <name> <slot>`.

### 2.7. Section 5c (`ffi_meta`) Foreign-Function Import Table (`RLFF` v1)

When non-empty (`RulHeader[48..52]`, up to `MAX_FFI_META_BYTES = 2 MiB`), Section 5c encodes explicit `CAP_FFI`-gated C ABI shared-library imports (`RLFF` v1):

| Offset | Field | Type | Description |
| :--- | :--- | :--- | :--- |
| `0..4` | `magic` | `[u8; 4]` | `b"RLFF"` |
| `4..6` | `version` | `u16` | `1` |
| `6..8` | `lib_count` | `u16` | Number of unique SONAME library strings (`1..=64`) |
| `8..10` | `import_count` | `u16` | Number of `FfiImport` declarations (`1..=1024`) |
| `10..` | `libs` + `imports` | Packed | SONAME table `(len: u16, ascii: [u8; len])` (forbidding path separators `/` and NULs) followed by `import_count` records `(lib_idx: u16, sym_len: u16, sym_ascii, arity: u8 [0..=6], ret_kind: u8 [0=Void, 1=I64, 2=F64], param_kinds: [u8; arity] [1=I64, 2=F64, 3=PtrRo, 4=PtrNul, 5=PtrMut])` |

In `.rul`, Section 5c corresponds losslessly to `ffi <id> lib="<soname>" sym="<c_name>" params=<p0,...|none> ret=<void|i64|f64>`.
- **`FfiBuf` (`0x91`) & `FfiCall` (`0x92`) Static & Runtime Safety**:
  - `FfiBuf` descriptors are non-escaping (`FfiBufEscape` rejected by the $O(N)$ verifier), bound to the region's current mutation/lease epoch (`FfiBufStaleEpoch` rejected if the region is resized, dropped, moved, or unleased before `FfiCall`), and validated in $O(1)$ at runtime (`off >= 0`, `len >= 0`, `off + len <= region.len`, and for `PtrNul` `len >= 1`, trailing `0x00`, and zero interior NULs — trapping fail-closed with exit `71` / `RegionBoundsOutOfRange` BEFORE entering C).
  - `PtrRo` and `PtrNul` require an active `RegionLease` on a `U8` region; `PtrMut` requires an `Owned`, unleased `Plain`/`Output` `U8` or `I64` region; `off = -1, len = 0` encodes an explicit C `NULL` pointer for `PtrRo`/`PtrMut` (forbidden for `PtrNul`).
  - `FfiCall` rejects mutable slot aliasing within a call (`FfiAliasingViolation`), rejects transitive execution inside `TaskSpawn` worker functions (`FfiInsideTaskWorker`), and deduplicates identical SONAMEs and `(lib, sym, sig)` records across modules during `link_modules` / `rul link` (failing closed with `ConflictingFfiImport` on conflicting signatures for the same `(lib, sym)`).
- **Structured JSON Diagnostics (`RUL-E*`, `src/diagnostics.rs`)**:
  - Every assembler (`RulError`), format (`RulFormatError`), verifier (`VerifyErrorKind`), and linker (`LinkError`) failure maps deterministically to a canonical `RUL-E001..RUL-E088` diagnostic JSON object (`stage`, `code`, `line`, `node_idx`, `func_id`, `opcode`, `message`, `expected`, `actual`, `repair_hint`, `example_fix`), exposed via `rul check [--module] --json`, `rul link --json`, and MCP `rul_diagnose_and_repair_hint` to power single-turn LLM self-repair.

---

## 3. Single-Pass $O(N)$ Linear Verification, Ownership, Cost & Linking Rules

The verifier ([`verify_program`](../src/verifier.rs) / [`verify_module`](../src/verifier.rs)) scans `nodes[0..node_count]` exactly once in linear time:

1. **Topological SSA Rule**:
   - For every node at index $i$, all node-index operands (`in_a`, `in_b`, and packed `u16` operands) must satisfy `operand < i` (function-relative inside `Func`..`End` scopes).
2. **Linear Ownership Conservation (`AffineToken`, `ReadLease` & `ArenaVersionTrie` `O(N + A)`)**:
   - Each `Arena[a]` initializes with `live_version = initial_version`.
   - `ReadLease(a, ver)` requires `live_version[a] == ver` (multiple nodes may hold concurrent `ReadLease` tokens at the same live version).
   - `AffineConsume(a, ver)` requires `live_version[a] == ver` AND `Arena[a].mutable == true`, then updates `live_version[a] = live_version[a].checked_add(1)`. Any reuse of a stale or already-consumed version fails with `StaleOrConsumedToken`, and any increment past `u16::MAX` fails with `TokenVersionOverflow`.
   - Multi-arena `AffineToken` version vectors across `A` arenas (addressable via `u16`, so trie height $H = \lceil \log_2(\min(A, 65536)) \rceil \le 16$) are tracked in **`ArenaVersionTrie`** — a persistent, hash-consed canonical binary trie paired with a straight-line write-combining buffer (`pending`). Identical version vectors produce the exact same canonical `root: u32` ID regardless of mutation order or control nesting, so control-flow joins (`If`/`Else`/`End`), `Loop` invariant checks, and branch target checks compare `root: u32` in **`O(1)`** on the happy path (and pinpoint the lowest differing arena in $O(H) \le 16$ steps on mismatch), avoiding $O(N \cdot A)$ blowup and allocating zero heap memory when no `ArenaMutate` occurs.
3. **Statically Named, Typestate-Tracked Regions & Frame-Rule Composition**:
   - Each of the 64 declared region slots tracks its compile-time typestate (`Owned`, `Leased`, or `Moved`) in two 64-bit bitmasks (`region_owned: u64`, `region_leased: u64`, with `Moved` represented by `0, 0`).
   - Control-flow joins (`Else`/`End`, `Br`/`BrIf`/`BrTable`) join typestate masks by exact equality in `O(1)`; a `Loop` body must exit with the exact typestate it entered with.
   - `RegionLease`/`RegionEndLease` transition `Owned <-> Leased` at zero runtime cost; mutations and nested leases under a live lease fail closed with `MutationUnderLiveLease`; accessing a moved/dropped slot fails closed with `UseOfMovedRegion`.
   - Every `Call`/`CallIndirect` checks `FuncRegionEffect` frame-rule inclusion (`dom(callee) ⊆ dom(caller)`) and exact precondition matching (`RegionTypestateMismatch` on mismatch, including `pre=leased` semantics).
4. **Shape Unification, Origin-Bound Refinement Proofs & `zero_runtime_bounds_checks`**:
   - Elementwise binary ops (`Add`, `Sub`, `Mul`, `Div`, `Min`, `Max`, `CmpGt`, `CmpLt`, `CmpEq`, `SelectZero`, `MaskAnd`, `MaskOr`) require matching column shapes (`Column(N) == Column(N)`) or scalar broadcasting (`Scalar` with `Column(N)`), failing with `ShapeMismatch` otherwise.
   - `ArenaSlice` and `Gather` require a valid 1-based `proof_idx` whose `ProofEntry.target_arena` matches the input operand's `origin_arena` and satisfies `bound_lo <= bound_hi <= effective_target_len`, where `effective_target_len = n.min(target_arena.element_count)` (`n` is the column length of operand `in_a`). When `in_a` is an `ArenaSlice`, `bound_hi` is bounded by the sliced column length rather than only the base arena's `element_count`.
   - `RegionIndexInBounds` and `ConstDataInBounds` elide runtime bounds checks in `O(1)` for `ConstI64` and `BitAnd(_, ConstI64)` indices proven strictly below `bound_hi` (`bound_hi <= min_len` or `bound_hi <= seg_len`).
   - `VerifiedSummary.zero_runtime_bounds_checks` is `true` iff the program contains no dynamic `Gather`, no unproven `RegionLoad`/`RegionStore`, and no unproven `ConstDataLoad`.
5. **Structured Control Stack Rule**:
   - `Func`, `Block`, `Loop`, and `If` push a frame on an explicit control stack; `Else` must match an open `If`; `End` pops the innermost frame. Unmatched `Else`/`End` and frames left open at the last node are rejected.
   - `Br`, `BrIf`, and every target depth in `BrTable` (including `default_depth`) must name a `relative_depth` strictly smaller than the open control stack depth (`BrTable` cannot target a `Func` frame, a value-returning block, or a bounded/non-`CAP_DIVERGE` `Loop`, and each `BrTableSpec` is single-use). `If` and `BrIf` conditions must be scalar `BoolMask` nodes.
   - SSA nodes defined inside a scope are sealed at its `Else`/`End` and cannot be referenced afterwards (`ScopedValueEscaped`). State crosses a scope boundary only through typed locals or the scope's declared result, and `output_node` must be a non-void node visible at the end of the program (or the entry `Func` node in function programs).
   - A `BlockSig` proof declares the arena version transition and result type of a `Block`/`If` scope so both arms of an `If` join every `AffineToken` version and region typestate identically.
6. **Typed Local Rule**:
   - There are 64 scalar local slots (`0..63`; out-of-range indices fail with `LocalSlotOutOfRange`). Inside a `Func`, slots `0..arity` are pre-initialized with the function's declared parameter types.
   - `LocalSet` fixes a slot's `ElemType` on first write and every later write must use the same type (`LocalTypeMismatch` otherwise).
   - `LocalGet` requires the slot to be definitely initialized on every path that reaches it (`UninitializedLocalRead` otherwise).
7. **Zero-Trust Capability Policy, Termination & Sandbox `StaticCostSummary` (`rul check --json`)**:
   - `RingEnqueue` requires `(header.capability_mask & CAP_NET_RING) != 0` (`MissingCapability` otherwise).
   - **Fine-grained `v0.7` OS capabilities**:
     - `CAP_NONE = 0x00` guarantees pure computation with zero syscalls and deterministic `StaticCostSummary`.
     - `CAP_STDIO = 0x100` gates `SysArgc`, `SysArgv`, `SysExit`, and `SysRead(0)`/`SysWrite(1|2)`.
     - `CAP_FS_READ = 0x10` gates read-mode `SysOpenAt`, file `SysRead`, `SysStat`, and file `SysClose`; `CAP_FS_WRITE = 0x20` gates write/create/trunc/append `SysOpenAt`, file `SysWrite`, and file `SysClose` (enforced both statically in the verifier and dynamically at runtime on open flags and VFD kind/permissions).
     - `CAP_NET = 0x40` gates all 12 socket and `epoll` opcodes (`0x79..=0x84`), socket `SysRead`/`SysWrite`/`SysClose`, and is strictly orthogonal to legacy hardware `CAP_NET_RING = 0x01`.
     - `CAP_CLOCK = 0x80` gates `SysClockGettime`.
     - `CAP_TASK = 0x200` gates bounded MPMC channel operations (`ChanTrySend`, `ChanTryRecv`, `ChanRecvVal`, `ChanClose`), `TaskSelf`, and `SysCpuCount`; blocking channel/task operations (`ChanSend`, `ChanRecv`, `TaskSpawn`, `TaskJoin`) additionally require `CAP_DIVERGE = 0x08` (`0x208`); `ChanBindEventfd` requires `CAP_TASK | CAP_NET = 0x240`; `SysEventfd` requires `CAP_NET = 0x40`.
     - **Linear `Region` Channel Ownership & Share-Nothing `TaskSpawn` Isolation (`v0.8`)**:
       - Every `Region`-kind `ChanDecl` (`ProofRuleKind::ChanDecl = 13`) binds a typed element kind (`elem`) and maximum region length (`region_max_len`). `ChanSend` transfers ownership linearly (`Owned -> Moved`, zero-copy descriptor handoff), `ChanTrySend` preserves `Owned` when returning `-EAGAIN`/`-EPIPE` and drops/clears the descriptor (`len = 0, ptr = 0`) on successful send (`Owned -> Owned`), and `ChanRecv`/`ChanTryRecv` populate a `Moved` destination region (`Moved -> Owned`, or zeroed empty `Owned` on closed/`-EAGAIN`). Sending a `Leased` or `Moved` region is rejected statically in $O(N)$.
       - `TaskSpawn` enforces transitive $O(1)$ share-nothing region isolation on `target_func_id`: the spawned function's `dom(f)` must forbid `RegionRole::Input` and `RegionRole::Output` regions, must require `pre_leased == 0`, and must not require `pre=owned` on any `min_len > 0` region (permitting `Plain` `min_len == 0` regions and `Plain` `min_len > 0` regions with `pre=moved` allocated inside the worker via `RegionNew`). Consequently, zero mutable memory regions are ever shared across threads; inter-worker state moves solely through linearly typed `Chan*` channels.
     - Read-only syscalls (`SysOpenAt` path, `SysWrite` src, `SysStat` path, `SysBind`/`SysConnect`/`SysSendTo` buffers) accept both `Owned` and `Leased` regions (`pre=leased` compatible), while mutating syscalls (`SysArgv`, `SysRead`, `SysStat` out, `SysGetsockname`, `SysAccept` addr, `SysRecvFrom`, `SysEpollWait`) require `Owned` regions and reject `Leased` with `MutationUnderLiveLease`. All syscalls reject `Moved` regions with `UseOfMovedRegion` and trap fail-closed (`71` / `RegionBoundsOutOfRange`) on out-of-bounds slice ranges before invoking the OS kernel.
     - `SysExit(code)` clamps user exit status to `0..=63` (`<= 0 -> 0`, `> 63 -> 63`), keeping user exit codes strictly disjoint from ISA fail-closed runtime trap exit codes (`70..=76`).
   - When `(header.capability_mask & CAP_DIVERGE) == 0`, a `Loop` with `proof_idx == 0` is rejected with `MissingCapability`, every `Loop` must reference a valid `LoopBound` proof (`1..=1_000_000`), and `Call`/`CallIndirect` targets must have strictly lower `func_id`s (acyclic call graph; self/mutual recursion or forward calls are rejected with `MissingCapability`). In this sandbox mode, `verify_program` computes a deterministic `StaticCostSummary { worst_case_steps, max_call_depth, max_stack_units, max_stack_bytes, max_region_bytes }` (including `r15` 4-tier descriptor/scratch/VFD sizing and `columnar_func_frame_units` for Columnar Kernel `Func`s).
   - When `CAP_DIVERGE` (`0x08`) is set, both unbounded (`proof_idx == 0`) and bounded (`proof_idx > 0`) loops and general recursion are admitted, and `static_cost` is `None`.
   - `rul check [--json] [file]` reports verification status, `capability_mask`, telemetry, and `static_cost` (or `null` under `CAP_DIVERGE`).
8. **Separate Verification (`verify_module`) & Verified Linking (`link_modules` / `rul link`)**:
   - `verify_module` validates partial library modules with imported functions/regions and returns `static_cost = None` when unresolved imports exist.
   - `verify_program`, `Tier 0`, and `ELF64` AOT fail closed with `UnresolvedImport` if invoked on an unlinked module.
   - `link_modules` / `rul link <mods...> -o <out.rl> [--entry <name>] [--cap <hex>]` verifies every input module, enforces **zero silent capability escalation** (`(module.capability_mask & !final_cap) == 0`), checks exact `FuncSig`, remapped `FuncRegionContract`, `RegionDecl`, and `ChanDecl` (`LinkSymbolKind::Chan = 2`) agreement across exports/imports, relocates functions, regions (including all `Sys*`, `Chan*`, and `RegionColumn`/`RegionColumnStore` slot operands while preserving `0xFFFF` sentinels and function-relative length nodes), channels (`ChanSend`/`ChanTrySend`/`ChanRecv`/`ChanTryRecv`/`ChanClose`/`ChanBindEventfd`), Section 5a tables (`ConstDataSeg`, `BrTableSpec`, `CallTable`), and deduplicated node-referenced proofs (`<= 255`), orders functions deterministically via min-heap Kahn topological sort (rejecting cycles without `CAP_DIVERGE` and placing the entry function last), strips Section 5b, and re-verifies the linked `.rl` executable via `verify_program`.
9. **Columnar Kernel `Func` Rules (`RegionColumn = 0x6A`, `RegionColumnStore = 0x6B`)**:
   - Inside a `Func`..`End` scope, introducing `RegionColumn` or `RegionColumnStore` designates the function as a pure **Columnar Kernel `Func`** that forbids structured control-flow, calls, syscalls, and region resizing (`Block`/`Loop`/`If`/`Call`/`Sys*`/`RegionNew`/`RegionGrow`/`RegionFree`/`RegionMove`/`RegionDrop`), while allowing scalar prologue/epilogue setup, columnar arithmetic/math/masks/select/filter/reduce pipelines, and in-place read-then-write `RegionColumnStore` (forbidding store-then-read or double-store aliasing on the same slot).
   - Every `RegionColumn`/`RegionColumnStore` validates runtime length bounds (`0 <= N <= region.len`, and matching lengths across full-region `b=none` operands) before any load/store, failing closed with `RegionBoundsOutOfRange` / exit `71`.
   - In `CAP_NONE` sandbox mode, each dynamic columnar op charges `u64::from(max_len)` steps, and stack budget charges `columnar_func_frame_units(node_count, reduction_count, has_vec_math)` (accounting for 32-byte alignment, 32-byte `YMM` slots, 64-byte 8-lane accumulators, and optional `38 * 32 B` AVX2 transcendental math scratch).
   - **Canonical 8-Lane `ReduceSum` Reduction Order**: Both `Tier 0` and AVX2 `ELF64` AOT accumulate element `k` into lane `acc[k & 7]` and reduce via the pairwise left fold `(((acc[0] + acc[1]) + (acc[2] + acc[3])) + (acc[4] + acc[5])) + (acc[6] + acc[7])`, guaranteeing exact IEEE-754 bit-for-bit parity (`Tier 0 == ELF64 AOT`) across all element counts `N >= 0`.

---

## 4. 3-Tier Execution Engine, Direct `ELF64` AOT, Stdlib & Exit Programs

1. **Tier 0 — Zero-Copy Reference Columnar & Structured Interpreter (`execute_tier0_interpreter`)**:
   - Evaluates columnar pipelines and general structured/function/region programs with explicit heap-stack frames (zero host stack recursion), serving as the Golden Oracle (`Tier 0 == ELF64 AOT`).
2. **Tier 1 & Tier 2 — Columnar Accelerators (`execute_tier1_stencil`, `execute_tier2_fused`, `execute_tier2_with_zonemap`)**:
   - Dedicated SIMD/L1-tile/MultiCore/`ArenaZoneMap` accelerators for columnar subgraphs; fail closed with `ExecError::UnsupportedInColumnarTier` on structured programs.
3. **Direct Linux `x86_64` `ELF64` AOT Compiler (`compile_rl_to_executable`, `compile_to_elf64_bytes`)**:
   - **Columnar path**: emits standalone statically-linked `x86_64` AVX2 `YMM` + SSE2 `ELF64` binaries in microseconds.
   - **Structured scalar/function path (`compile_structured_to_elf64_bytes`) & Register Contract**:
     - Per function, compilation runs one `O(N)` liveness pre-scan (loop-extended last uses, barrier prefix counts, loop-weighted local scores, scope result slots, and adjacent compare-branch fusion flags) followed by one forward linear-scan allocation and emission pass with forward `rel32` patching (single home per SSA value/local, no interval splitting, no IR, no inlining, and no interprocedural passes).
     - **Fixed non-allocatable registers**: `rsp` (private `8 * MAX_STACK_UNITS + 4096` `mmap` stack with bottom `PROT_NONE` guard page in function programs), `rbp` (frame pointer for unpinned locals, optional `x87` scratch, and spill slots; omitted in zero-spill functions), `r15` (program-global descriptor & runtime scratch region sized across **4 exact tiers**: `0` bytes for pure register-only scalar programs; `4096` bytes when regions or non-path/non-VFD syscalls are used — `[0..2048)` = 64 x 32-byte region descriptors, `[2048..2064)` = initial `rsp` / syscall scratch, `[2064..2072)` = scalar stdout/EOF scratch, `[2080..2136)` = callee-save spill area; `8192` bytes when `SysOpenAt`/`SysStat` path or `struct stat` scratch is required — `[4096..8192)` = NUL-terminated path & stat buffer; and `16384` bytes when file/socket/epoll VFD syscalls are used — `[8192..16384)` = **program-owned 1024-entry Virtual FD Table** of 8-byte packed entries mapping guest VFDs `3..=1026` to OS FDs, resource kind `FILE`/`SOCKET`/`EPOLL`, and read/write permission bits), and `r14` (packed remaining stack budget `((MAX_CALL_DEPTH - live_call_depth) << 22) | (MAX_STACK_UNITS - live_stack_units)` updated via 32-bit immediate `(1 << 22) | func_frame_units(node_count)` or `columnar_func_frame_units(...)`, checking bit 63 for call-depth underflow and bit 21 for stack-unit underflow against a shared out-of-line `exit(75)` stub).
     - **Scratch registers**: `rax`, `r11` (GPR) and `xmm0`, `xmm1` (`F64`), clobberable within any single opcode emission.
     - **Allocatable pools**: 10 GPRs (`rdi`/`rsi`/`rdx`/`rcx` caller-saved matching incoming arguments `0..4`, `rbx`/`r12`/`r13`/`r8`/`r9`/`r10` callee-saved; intervals crossing `Call`/`CallIndirect`/`RegionNew`/`RegionGrow`/`RegionFree` take a callee-saved GPR or reused 8-byte spill slot; each `Func` saves only the callee-saved subset it assigns) and 14 caller-saved `XMM` registers (`xmm2..=xmm15` for `F64`; barrier-crossing `F64` values spill to an 8-byte frame slot).
     - **Frame layout & stack budget**: below `rbp`, the frame holds `[unpinned used locals] [optional 8B x87 scratch] [optional 8B stdout staging] [reused 8B spill slots]`. The native activation frame (including return address, saved callee registers, and `rbp`) is strictly `<= 8 * func_frame_units(node_count) = 8 * (72 + node_count)` bytes.
     - **Single-pass instruction selection & `v0.6` dispatch**: on-demand `ConstI64`/`ConstF64`/`Cast(ConstI64, U8)` materialization, fused integer `Cmp*` / `MaskNot(Cmp*)` branches, 32-bit zero-extending move for `BitAnd 0xFFFF_FFFF`, 3-operand `lea` for `I64` `Add`/`Sub`, dying-operand register reuse, in-place GPR-immediate ALU fast path, non-mutating early-return base-case `If` guards, a separate read-only `PF_R` `PT_LOAD` ELF segment for Section 5a (`const_data`), inline PC-relative `i32` displacement jump tables for `BrTable`, and PC-relative `CallTable` dispatch with bounds checking for `CallIndirect`.
     - **Columnar Kernel `Func` AVX2 Bridge**: Columnar Kernel `Func`s compile directly to the 256-bit AVX2 `YMM` + SSE2 scalar-tail backend (`AotCompileReport.avx2_vectorized == true`) with canonical 8-lane `acc[k & 7]` `ReduceSum` reduction and stack-budget accounting via `columnar_func_frame_units`, supporting `RegionColumn` (`F64`/`BoolMask`) and `RegionColumnStore` over dynamically grown regions.
     - **OS Syscalls, Sockets (`MSG_NOSIGNAL`/`EINPROGRESS`) & `epoll`**: `SysWrite`/`SysSendTo` on sockets always pass `MSG_NOSIGNAL` (preventing `SIGPIPE`), non-blocking `SysConnect` propagates `-EINPROGRESS`, `SysOpenAt`/`SysSocket`/`SysAccept`/`SysEpollCreate` always OR `O_CLOEXEC`/`SOCK_CLOEXEC`/`EPOLL_CLOEXEC`, `SysEpollWait` unpacks Linux kernel `struct epoll_event` into portable 16-byte `[events_mask, user_token]` `I64` pairs, and `SysExit(0..=63)` terminates cleanly without emitting an 8-byte scalar stdout trailer.
     - **Per-Thread `r15` vs Shared Concurrency & VFD Runtime Invariants (`v0.8`)**:
       - Each 1:1 OS worker spawned by `TaskSpawn` (`SYS_clone` with `CLONE_VM | CLONE_THREAD | CLONE_SIGHAND | CLONE_FILES | CLONE_FS | CLONE_SYSVSEM | CLONE_CHILD_CLEARTID`) receives its own private guarded `mmap` stack (`8 * MAX_STACK_UNITS + 4096` with bottom `PROT_NONE` guard page), its own private `r15` descriptor/scratch block (zero-initialized 64 x 32-byte region descriptors at `[r15 + 0..2048)`, thread-private `ChanRecvVal` scalar slot at `[r15 + 2184]`, worker task handle at `[r15 + 2192]`, and cached pointers to the process-global shared concurrency & VFD blocks), and independent `r14` depth/stack-unit budget.
       - All bounded MPMC channel ring buffers (spin/futex-synchronized), the 64-slot generation-tagged task table (`MAX_LIVE_TASKS = 64`), and the 1024-entry Virtual FD Table (`[vfd_base + 0..8192)`, spinlock-protected across threads) live in shared `mmap` blocks referenced via `r15`, guaranteeing zero shared mutable user regions while allowing workers to bind `SO_REUSEPORT` sockets, wake peer `epoll` loops via `ChanBindEventfd`, and close/reclaim VFDs safely across cores.
       - On `TaskJoin`, the parent waits on `CLONE_CHILD_CLEARTID` futex completion, reclaims the worker's stack, private `r15`, and any un-dropped worker-local regions, and returns the worker's `I64` exit value.
       - **Shared Out-of-Line Runtime Stubs (`v0.8`)**: In `func_mode`, `compile_structured_to_elf64_bytes` factors repeated `SysClose`/`SysEpollCtl`/`SysRead`/`SysWrite`/`SysSetsockopt`/`Chan*`/`Region{New,Grow,Free}`/bounds-trap (`exit(71)`) sequences into on-demand out-of-line runtime stubs emitted once per binary (keeping multi-module servers such as `http_kv_server` compact at `<= 64 KiB` ELF64 and `< 1.0 ms` AOT codegen while preserving single-pass $O(N)$ linear compilation).
     - **Current path limits**: no top-level columnar arena operands in structured/function programs (use `RegionColumn` inside a Columnar Kernel `Func` instead), and at most `65,535` nodes per `Func` scope (`65,536` nodes for single-body structured programs without `Func`).
   - **Fail-closed exit codes (identical in `Tier 0` and `ELF64` AOT, emitting zero stdout on trap; strictly disjoint from user `SysExit(0..=63)`)**:
     - `70`: `AssertContract` failure or bounded-loop `LoopBound` overrun
     - `71`: Region or `ConstDataLoad` index out of bounds
     - `72`: Integer division/remainder by zero or `i64::MIN / -1`
     - `73`: Float-to-integer `Cast` out of range or `NaN`
     - `74`: Region allocation / growth failure (`> max_len` or `mmap`/`mremap` error)
     - `75`: Call-depth (`MAX_CALL_DEPTH = 4096`) or stack-budget (`MAX_STACK_UNITS = 1 << 20`) overflow (host-independent private `mmap` stack with bottom `PROT_NONE` guard page)
     - `76`: `CallIndirect` table index out of bounds (`< 0` or `>= entry_count`, `AOT_EXIT_INDIRECT_CALL_OOB`)
4. **Rul Standard Library (`stdlib/`, `cap 0x0`) & `v0.6` Linked Exit Programs (`perf/v0_6_exit/`)**:
   - Implemented strictly in Rul `.rul` with **zero new opcodes** (Principle 5: "Library Over ISA Bloat") over declared region bounds (`std.io.in <= 128 MiB`, `std.io.out <= 256 MiB` = `MAX_REGION_BYTES`):
     - [`stdlib/vec.rul`](../stdlib/vec.rul): region-backed multi-instance growable `I64` & `U8` vector module (descriptor table in `vec.meta` up to 1,023 instances, `vec.i64_data` up to `4,194,304` `i64`s / `32 MiB`, `vec.u8_data` up to `16,777,216` bytes / `16 MiB`, tagged-enum `BrTable` dispatch in `vec::clear`, bulk `vec::append_i64` / `vec::append_u8`).
     - [`stdlib/string.rul`](../stdlib/string.rul): bulk/span RFC 3629 `str::utf8_validate` (`const_data` byte-class table + `BrTable`), `str::eq_span`, 4x-unrolled `str::find_substr`, `str::parse_i64`, `str::fmt_i64`, and `str::append_input_span`, with `std.io.in` declared `Leased -> Leased` and chunked `256 x 999,999` static `LoopBound` loops covering the full `128 MiB` input region (including long digit runs and `> 1,000,000`-byte patterns).
     - [`stdlib/hashmap.rul`](../stdlib/hashmap.rul): power-of-two open-addressing byte-keyed `I64` hash map using 64-bit FNV-1a (`map::init`, `map::set_span`, `map::get_span`, `map::del_span`, `map::count`, `map::last_found`) over SoA columns (`map.kmeta` packing `[state:2 | koff:30 | klen:30]`, `map.hash`, `map.val`, `map.keys` + zero-copy `RegionDrop`/`RegionMove` scratch regions), `BrTable` state dispatch, key-arena compaction during rehash/churn, chunked hash/copy/compare/rehash/probe loops, up to `33,554,432` slots (`23.48M` live keys at `0.7` load, exceeding the theoretical `~14.92M` distinct-key ceiling of a `128 MiB` KV stream) and `128 MiB` compacted live key bytes, with `std.io.in` declared `Leased -> Leased`.
   - Three separately verified, `rul link`-assembled exit programs under [`perf/v0_6_exit/`](../perf/v0_6_exit/) (`json_parser` with shared `MAX_JSON_DEPTH = 128`, `kv_store`, `wc_grep`) match their safe-Rust `rustc -O` references byte-for-byte across `Tier 0 == ELF64 AOT == rustc -O` within these declared region bounds (exceeding `std.io.in = 128 MiB` or `std.io.out = 256 MiB` fails closed via ISA exit codes `71`/`74`), and pass the `<= 2.0x` release performance gate and `O(N)` verify/link/codegen scaling gate (see `CHANGELOG.md` for reference-host measurements).
   - **`v0.7` Streaming I/O Stdlib (`stdlib/io.rul`), CLI `rul run` Modes & Four Linked Exit Programs (`perf/v0_7_exit/`)**:
     - [`stdlib/io.rul`](../stdlib/io.rul) (`cap STDIO|DIVERGE = 0x108`, zero declarative `u8:input`/`u8:output` regions): exports `64 KiB` plain `U8` streaming scratch regions (`io.buf`, `io.out`, `io.path`), partial-write-safe `io::write_all_buf` (`io.buf` `Leased -> Leased`) and `io::write_all_out`, decimal/integer-cent formatters (`io::fmt_u64_out`, `io::fmt_cents_out`), and `io::finish_errno_stderr`.
     - **CLI `rul run [--tier0 | --diff-ro] [file] [-- <args...>]`**: executes pure-compute programs with default dual `Tier 0 == ELF64 AOT` verification, OS I/O programs once natively by default (avoiding duplicate side effects), `--tier0` once in `Tier 0`, and `--diff-ro` across both `Tier 0` and `ELF64` AOT for read-only/stdio programs (`capability_mask & (CAP_FS_WRITE | CAP_NET | CAP_CLOCK) == 0`, forbidding mutating/non-deterministic capabilities and asserting byte-identical `stdout`, `stderr`, and exit status). Guest arguments are passed after `--`.
     - Four standalone exit programs under [`perf/v0_7_exit/`](../perf/v0_7_exit/) — `cat`, `wc`, `grep` (`-F` fixed-substring with 64 KiB buffered stdout and `> 64 KiB` multi-chunk line carry), and `csv_agg` (single-pass leaf CSV parser with upfront `SysStat` `RegionNew` pre-allocation linked with pure `cap 0x0` AVX2 columnar kernel [`perf/v0_7_exit/csv_kernel.rul`](../perf/v0_7_exit/csv_kernel.rul), `avx2_vectorized == true`) — are linked under least-privilege `CapabilityMask = 0x118` (`CAP_STDIO | CAP_FS_READ | CAP_DIVERGE`, zero `CAP_FS_WRITE`/`CAP_NET`/`CAP_CLOCK`), match independent specifications and safe `std`-only `rustc -O` references across `Tier 0 == ELF64 AOT == rustc -O` (and `rul run --diff-ro`), and pass the `<= 2.0x` release performance gate (`cat`: `1.08x` / `0.96x`, `wc`: `1.06x`, `grep`: `0.78x` / `0.82x`, `csv_agg`: `1.14x` / `1.06x`), the `<= 1.15x` AVX2 bridge gate (`0.47x`–`0.52x` steady-state over `8M` `f64` elements), and the `O(N)` verify/link/codegen scaling gate (`10.38x` verify, `10.37x` link, `10.49x` codegen `<= 15.0x`; `45.03 ns/node <= 50 ns/node` on `stress_60k`; see `CHANGELOG.md`).
   - **`v0.8` HTTP/1.1 Stdlib (`stdlib/http.rul`) & Standalone Thread-Per-Core HTTP/1.1 KV Server (`perf/v0_8_exit/http_kv_server.rul`)**:
     - [`stdlib/http.rul`](../stdlib/http.rul) (`cap NONE = 0x0`, zero new opcodes): exports 16 `RegionRole::Plain` (`min_len == 0`, `TaskSpawn`-compatible) regions (`http.*`, including `http.env` `hi = 73,728` and worker-private KV tables `kv.meta`/`kv.hash`/`kv.keys`/`kv.vals` up to `64 MiB` value arena with automatic compaction) and 19 `http::*` functions covering streaming HTTP/1.1 request parsing (`MAX_HEADER_BYTES = 8192`, `MAX_KEY_LEN = 256`, `MAX_BODY_LEN = 65536`, pipelining, partial TCP segments, `400`/`404`/`405`/`413`), canonical response formatting (`http::fmt_resp_{fixed,rx_body,env,kv}`), 64-bit FNV-1a key sharding (`http::key_shard`), zero-copy `Region(U8)` shard envelope pack/unpack, and lock-free worker-private KV operations (both remote-envelope `http::kv_{init,put,get,del}` and local zero-copy `http::kv_{put,get,del}_rx`).
     - [`perf/v0_8_exit/http_kv_server.rul`](../perf/v0_8_exit/http_kv_server.rul): linked with `stdlib/io.rul` and `stdlib/http.rul` under least-privilege `CapabilityMask = 0x348` (`CAP_TASK | CAP_STDIO | CAP_NET | CAP_DIVERGE` — zero `CAP_FS_READ`, zero `CAP_FS_WRITE`, zero `CAP_CLOCK`). Binds `127.0.0.1:<port_or_0>` on Worker 0 with `SO_REUSEPORT`, discovers kernel-assigned port `P` via `SysGetsockname`, spawns Workers `1..W-1` (`W` in `1..=8`) with `SO_REUSEPORT` listeners and `ChanBindEventfd`-wired inbound/outbound `Region(U8)` shard channels + steady-state envelope recycling pool, emits `READY <P>\n` once all `W` workers enter their `epoll` loops, enforces global cross-worker KV linearizability across all `W` shards with zero shared mutable regions and zero locks, handles `POST /shutdown` cleanly (`TaskJoin` all workers -> `SysExit(0)`), and matches [`perf/v0_8_exit/http_kv_server.rs`](../perf/v0_8_exit/http_kv_server.rs) byte-for-byte across `Tier 0 == ELF64 AOT == rustc -O`.
     - **Measured `v0.8` Head-to-Head Benchmark & Scaling Gates (`x86_64`, release build, `W = 4`, `64` persistent `keep-alive` connections, `120,000` mixed `50% GET / 40% PUT / 10% DELETE` across `4,096` keys with 64B values, median of 5 runs after warmup)**:
       - Standalone `ELF64` AOT binary: **`63,152 B`** (`<= 65,536 B` / `64 KiB`), warm AOT codegen **`807.50 us`** (`< 1.0 ms`).
       - Throughput & tail latency: Rul `ELF64` AOT **`109,823.6 RPS`** (`p50 = 402.8 us`, `p99 = 2,415.9 us`) vs Go `net/http` `38,701.9 RPS` (`p99 = 12,840.8 us`; Rul **`2.84x` RPS**, **`0.19x` p99**) and Rust `axum` `47,648.6 RPS` (`p99 = 7,037.8 us`; Rul **`2.30x` RPS**, **`0.34x` p99**) — and in an alternate lower-load run (`85,812.8 RPS` vs Go `65,077.4 RPS` = **`1.32x`** / Axum `60,630.0 RPS` = **`1.42x`**, `p99` **`0.71x`** / **`0.63x`**), passing `RPS >= 0.85x` and `p99 <= 1.50x` against both baselines.
       - `O(N)` compiler & verifier scaling (`stress_60k` vs `stress_6k` mixing `TaskSpawn`, `Chan*`, `SysEpoll*`, and Columnar Kernel `Func`s): **`10.09x` verify**, **`10.65x` link**, **`9.88x` AOT codegen** (`<= 15.0x`), and **`41.33 ns/node`** (`<= 50.0 ns/node`) on `stress_60k` (see `CHANGELOG.md`).
    - **`v0.9` `CAP_FFI` `SQLite` Stdlib (`stdlib/sqlite.rul`), Persistent Ledger HTTP/1.1 Service (`perf/v0_9_exit/sqlite_service.rul`) & `Rul-50` LLM Synthesis Benchmark (`docs/RUL_50_BENCHMARK_V0_9.md`)**:
      - **Zero-LLVM Dynamic `ELF64` AOT & Zero-Unsafe Out-of-Process `Tier 0` FFI Bridge**: Programs with empty `ffi_meta` remain 100% static `ET_EXEC` (`PT_LOAD`-only); programs declaring `CAP_FFI` (`0x400`) emit dynamic `ELF64` binaries (`PT_PHDR`, `PT_INTERP` `/lib64/ld-linux-x86-64.so.2`, `PT_LOAD(RX)`, optional `PT_LOAD(R const_data)`, `PT_LOAD(RW .dynamic+.got)`, `PT_DYNAMIC`, `PT_GNU_STACK`, `DT_NEEDED`, `.dynsym`, `.dynstr`, `.rela.dyn` `R_X86_64_GLOB_DAT`), while `Tier 0` isolates foreign C calls inside a persistent worker child ELF64 bridge preserving stateful C handles (`sqlite3*`, `sqlite3_stmt*`) with zero `unsafe` Rust.
      - [`stdlib/sqlite.rul`](../stdlib/sqlite.rul) (`cap FFI|DIVERGE = 0x408`, zero new opcodes): exports 6 `RegionRole::Plain` (`min_len == 0`) regions (`sqlite.{handles,sql,key,val,hex,null}`) and 8 reusable parameterized `libsqlite3.so.0` + `libc.so.6` `memcpy` wrapper functions (`sqlite::{init,open,ledger_init,ledger_put,ledger_get,ledger_del,ledger_stats,close}`), configuring `sqlite3_busy_timeout(db, 5000)` on open.
      - [`perf/v0_9_exit/sqlite_service.rul`](../perf/v0_9_exit/sqlite_service.rul): linked with `stdlib/{io,http,sqlite}.rul` under least-privilege `CapabilityMask = 0x548` (`CAP_FFI | CAP_STDIO | CAP_NET | CAP_DIVERGE` — zero `CAP_FS_READ`, zero `CAP_FS_WRITE`, zero `CAP_CLOCK`, zero `CAP_TASK`, proving explicit `CAP_FFI` trust-boundary isolation; 32-slot concurrent `epoll` connection table with `EPOLLOUT`-only backpressure flow control and RFC 9112 §9.6 close-window RX rejection). Serves HTTP/1.1 `keep-alive` + pipelined `GET /health`, `PUT/GET/DELETE /kv/<key>` (0..64 KiB payloads hashed via `libcrypto.so.3` `SHA256` and persisted via parameterized `libsqlite3.so.0` statements, mapping SQLite busy/execution errors across `PUT`/`GET`/`DELETE`/`GET /stats` to `503 Service Unavailable` `db busy` without acknowledging failed writes), `GET /stats`, and clean `POST /shutdown` (`sqlite3_close_v2 == 0`), matching [`perf/v0_9_exit/sqlite_service.rs`](../perf/v0_9_exit/sqlite_service.rs) byte-for-byte across `Tier 0 == ELF64 AOT == safe-Rust reference` on CRUD, SQL-injection payloads, SQLite `SHARED`/`EXCLUSIVE` lock-contention recovery, and database persistence across process restarts, plus `ELF64 AOT == safe-Rust reference` on high-water pipelining/backpressure resume, close-window late-write & in-band rejection, and zero-busy-spin flow control (`6,957` nodes, `61,768 B` dynamic `ELF64` `<= 64 KiB`, `877.44 us < 1.0 ms` warm AOT codegen).
      - **Measured `v0.9` $O(N)$ Linearity & Dynamic `ELF64` Scaling (`stress_60k` vs `stress_6k` mixing `FfiBuf`/`FfiCall`, `TaskSpawn`, `Chan*`, `Sys*`, and Columnar Kernel `Func`s)**: **`10.41x` verify**, **`10.27x` link**, **`9.60x` AOT codegen** (all `<= 15.0x`), and **`43.38 ns/node`** (`<= 50.0 ns/node`) on `stress_60k`; `sqlite_service` **`61,768 B`** dynamic `ELF64` (`<= 64 KiB`, `6,957` nodes).
      - **Rul-50 LLM Synthesis Benchmark (`bench/rul50/`, `src/v09_rul50_tests.rs`, [`docs/RUL_50_BENCHMARK_V0_9.md`](RUL_50_BENCHMARK_V0_9.md))**: 50 stratified tasks across Tiers A–E (`10` per tier) with 50/50 offline ground-truth `Tier 0 == ELF64 AOT` and negative-mutation oracle integrity checks in `cargo test`, achieving live zero-shot **`pass@1 = 48/50` (`96.0%` `>= 70.0%`)** and 1-turn `RUL-E*` JSON `repair_hint` **`pass@2 = 49/50` (`98.0%` `>= 86.0%`)** on `claude` (`sonnet`).
5. **White-Box Execution Tracer (`trace_program` & `rul trace`)**:
   - Records deterministic per-node statistics (`min`, `max`, `sum/trues`, `nan_or_inf_count`, and sample head values) for every SSA node `#0..#N-1`.
