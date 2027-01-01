# Rul Language & `.rl` Binary Execution Specification (`v1.0.0` — Frozen 105-Opcode Binary Format, Dual `x86_64` + `AArch64` Native ABI, Formal Proofs & Compatibility Contract)

- **Status**: FROZEN (`v1.0.0` Official Specification — Milestone 6 Completed). This document is the canonical normative specification for the frozen `.rl` `v1.0` binary format (`RL_MAGIC = b"RUL\x00\x01\x00\x00\x00"`, major = `1`, minor = `0`), the 105-opcode 128-bit ISA (`0x01..=0x92`), the 13 `ProofRuleKind` refinement and metadata records (`1..=13`), Sections 1–5c (`const_data`, `RLMK` v1 `link_meta`, `RLFF` v1 `ffi_meta`), the single-pass $O(N)$ linear verifier and verified module linker, canonical deterministic IEEE-754 `ReduceSum` semantics, dual zero-LLVM Linux `x86_64` and `AArch64` (`ARM64`) static & dynamic `ELF64` execution ABIs, Kani bounded model-checking proofs & differential fuzzing guarantees, and the `v1.x` binary compatibility contract.
- **Historical Specification**: Pre-freeze `v0.1`–`v0.9` development history is retained verbatim in [`docs/rul_spec_v0.md`](./rul_spec_v0.md).
- **File Extensions**: `.rl` (frozen 128-bit flat binary graph), `.rul` (lossless flat symbolic assembly IR)
- **Core Equation**:
  $$\text{Artifact (}\mathtt{.rl}\text{)} = \text{Algorithm} + \text{Schedule} + \text{Proof}$$
  $$\text{Compiler} = \text{Linear Verifier } O(N) + \text{Tiered Stencil/Fuser/Dual-Arch ELF64 AOT Engine } O(N)$$

---

## 1. Scope & Architectural Invariants

1. **Binary-First Single Source of Truth**:
   - Every executable Rul program and linkable library module is a flat binary `.rl` image aligned on 16-byte and 64-byte boundaries for direct zero-copy memory mapping (`mmap`).
   - The core execution engine contains zero textual lexers or AST parsers. Lossless conversion between `.rul` symbolic text and `.rl` binary frames occurs strictly at the boundary in [`src/transpiler.rs`](../src/transpiler.rs).
2. **Forward-Ordered SSA Graph with Termination as a Capability Policy**:
   - Every instruction node at index $i$ (`0 <= i < node_count`, or function-relative inside a `Func`..`End` scope) may only reference operand indices strictly `< i`, guaranteeing single-pass $O(N)$ verification with zero backtracking constraint solvers.
   - Columnar programs (no structured control-flow opcodes) form a pure Topological SSA-DAG and always terminate.
   - Structured programs introduce back-edges solely via `Loop` (`Br`/`BrIf`) and recursion via `Call`/`CallIndirect`. Without `CAP_DIVERGE = 0x08`, every `Loop` requires a verified `LoopBound` witness (`1..=1_000_000`), the call graph must be acyclic, and the verifier computes a deterministic `StaticCostSummary`. With `CAP_DIVERGE = 0x08`, unbounded loops and general recursion are permitted under host-independent ISA limits (`MAX_CALL_DEPTH = 4096`, `MAX_STACK_UNITS = 1 << 20`, fail-closed exit `75`).
3. **Orthogonal Separation of Safety Verification and Intent Verification**:
   - **Layer 1 — Safety Verification ($O(N)$ Static Check)**: Proves absence of Use-After-Consume, Read/Write aliasing, mutation under live read leases, use of moved/dropped regions, arena/slice/region/const-data/FFI buffer overflows, `u16::MAX` token version wraparound, silent capability escalation across linked modules, cross-thread shared mutable regions, and unauthorized OS/FFI capability access.
   - **Layer 2 — Intent & White-Box Verification (`AssertContract` + Tier 0 Golden Oracle + `rul trace`)**: Verifies output domain invariants (`!is_nan() && is_finite()`) and provides deterministic node-by-node telemetry (`min`, `max`, `sum`, `nan_or_inf_count`, and sample head values).
4. **Zero External Dependencies & Zero-Unsafe Compiler Core**:
   - The root Rust crate (`Cargo.toml`) uses zero external crate dependencies and enforces `#![forbid(unsafe_code)]`, `#![deny(clippy::unwrap_used)]`, `#![deny(clippy::expect_used)]`, `#![deny(clippy::panic)]`, and `#![deny(clippy::indexing_slicing)]` across all library and binary targets.

---

## 2. Frozen `.rl` `v1.0` Binary Container Layout

A `.rl` binary image consists of 4 mandatory sections followed by 3 optional trailing sections (Sections 5a, 5b, and 5c):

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
| 5a. Constant Data Section (const_data_bytes bytes, max 8 MiB)         |
+-----------------------------------------------------------------------+
| 5b. Module Link Metadata (link_meta_bytes bytes, max 2 MiB, RLMK v1)  |
+-----------------------------------------------------------------------+
| 5c. Foreign-Function Import Table (ffi_meta_bytes, max 2 MiB, RLFF v1)|
+-----------------------------------------------------------------------+
```

**Total Byte Length Invariant**:
$$\text{len}(\mathtt{.rl}) = 64 + 16 \cdot (\text{arena\_count} + \text{proof\_count} + \text{node\_count}) + \text{const\_data\_bytes} + \text{link\_meta\_bytes} + \text{ffi\_meta\_bytes}$$

When `const_data_bytes == 0`, `link_meta_bytes == 0`, and `ffi_meta_bytes == 0`, the binary image and its 64-bit FNV-1a `graph_hash` are byte-for-byte identical across `v0.4`–`v1.0` (100% backward compatibility with every historical `.rl` image).

### 2.1. `RulHeader` (64 bytes, Little-Endian)

| Byte Offset | Field | Type | Description |
| :--- | :--- | :--- | :--- |
| `0..8` | `magic` | `[u8; 8]` | Frozen canonical magic bytes: `b"RUL\x00\x01\x00\x00\x00"` (prefix `"RUL\x00"`, major = `1`, minor = `0`, trailing `[0, 0]`). Any other value fails closed with `BadMagic`. |
| `8..16` | `graph_hash` | `u64` | 64-bit FNV-1a integrity hash (`offset = 0xcbf29ce484222325`, `prime = 0x0100000001b3`) computed strictly over Sections 2–4 (`ArenaDescriptor`, `ProofEntry`, and `NodeFrame` tables); when non-empty, folds domain-separated `0xD5 || len_le64 || const_data`, `0xD6 || len_le64 || link_meta`, and `0xD7 || len_le64 || ffi_meta`. Does not hash `capability_mask` or `output_node`. Mismatch fails closed with `HashMismatch`. |
| `16..24` | `capability_mask` | `u64` | Hardware & OS capability bitmask (`CAP_NONE = 0x00`, `CAP_NET_RING = 0x01`, `CAP_STORAGE_DMA = 0x02`, `CAP_GPU_DISPATCH = 0x04`, `CAP_DIVERGE = 0x08`, `CAP_FS_READ = 0x10`, `CAP_FS_WRITE = 0x20`, `CAP_NET = 0x40`, `CAP_CLOCK = 0x80`, `CAP_STDIO = 0x100`, `CAP_TASK = 0x200`, `CAP_FFI = 0x400`; `CAP_OS_IO_MASK = 0x5F0`). |
| `24..28` | `arena_count` | `u32` | Number of `ArenaDescriptor` entries (`<= MAX_SECTION_ITEMS = 1_000_000`). |
| `28..32` | `proof_count` | `u32` | Number of `ProofEntry` records (`<= MAX_SECTION_ITEMS = 1_000_000`). |
| `32..36` | `node_count` | `u32` | Number of 128-bit `NodeFrame` instructions (`<= MAX_SECTION_ITEMS = 1_000_000`). |
| `36..40` | `output_node` | `u32` | 0-based index of the primary output node (or entry `Func` node in function programs). |
| `40..44` | `const_data_bytes` | `u32` | Byte length of Section 5a (`const_data`, `<= MAX_CONST_DATA_BYTES = 8 MiB`). |
| `44..48` | `link_meta_bytes` | `u32` | Byte length of Section 5b (`link_meta`, `RLMK` v1, `<= MAX_LINK_META_BYTES = 2 MiB`). |
| `48..52` | `ffi_meta_bytes` | `u32` | Byte length of Section 5c (`ffi_meta`, `RLFF` v1, `<= MAX_FFI_META_BYTES = 2 MiB`). |
| `52..64` | `reserved` | `[u8; 12]` | Reserved trailing header bytes. MUST be all zeros (`[0u8; 12]`); ANY non-zero byte fails closed with `InvalidReservedHeader`. |

### 2.2. `ArenaDescriptor` (16 bytes)

Every columnar input or mutable memory arena is a homogeneous Structure-of-Arrays (SoA) column:

| Byte Offset | Field | Type | Description |
| :--- | :--- | :--- | :--- |
| `0..4` | `arena_id` | `u32` | Dense arena identifier (`0 .. arena_count - 1`) |
| `4..8` | `element_count` | `u32` | Number of elements in the column (`Shape Length`) |
| `8` | `type_lane` | `u8` | Element type (high 4 bits) and SIMD lane width (low 4 bits) |
| `9` | `mutability` | `u8` | `0 = Immutable Input`, `1 = Linear Mutable Region` |
| `10..12` | `alignment` | `u16` | Byte alignment requirement (`64` bytes for cache-line alignment) |
| `12..16` | `initial_version` | `u32` | Initial `AffineToken` version (`u16` lower bits) |

### 2.3. `ProofEntry` (16 bytes — 13 Frozen `ProofRuleKind`s `1..=13`)

Every `ProofEntry` is a fixed 16-byte little-endian record `(rule_kind: u16, target_arena: u16, bound_lo: u32, bound_hi: u32, witness_node: u32)`. `proof_idx = 0` denotes `TRIVIAL_BY_SHAPE`. All 13 frozen `ProofRuleKind`s are:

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

### 2.4. 128-Bit `NodeFrame` Instruction Layout (16 bytes) & Frozen 105-Opcode ISA (`0x01..=0x92`)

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

- **`type_lane (u8)`**: High 4 bits (`ElemType`): `0x1 = F64`, `0x2 = I64`, `0x3 = BoolMask`, `0x5 = U8`. Low 4 bits (`SimdWidth`): `0x1 = Scalar`, `0x4 = Lane4`, `0x8 = Lane8`.
- **`schedule_hint (u8)`**: High 4 bits = `fusion_group` (`0` = unfused, `1..15` = fusion group ID). Low 4 bits = `exec_policy` (`0 = AutoL1Tile`, `1 = SimdStream`, `2 = MultiCore`, `3 = GpuDma`).
- **`token_op (u32)`**: High 2 bits (`TokenMode`): `0b00 = PureValue`, `0b01 = ReadLease`, `0b10 = AffineConsume` (checked `+1` with `TokenVersionOverflow` on `u16::MAX`); middle 14 bits = `arena_id`; low 16 bits = `version`.

#### Complete Frozen 105-Opcode Catalog (`0x01..=0x92`)

1. **Data, Constants & Locals (`0x01..=0x09` — 9 opcodes)**:
   - `0x01` `ArenaInput`: Load columnar slice from `ArenaDescriptor[in_a]`.
   - `0x02` `ConstF64`: 64-bit IEEE-754 floating-point constant (`bits = in_a | (in_b << 32)`).
   - `0x03` `ArenaSlice`: Zero-copy sub-slice of `in_a` certified by `proof_idx -> SliceBounds`.
   - `0x04` `ArenaMutate`: Linear in-place mutation of mutable `Arena[in_a]` with `in_b`, consuming `AffineToken` and advancing version `+1`.
   - `0x05` `ConstI64`: 64-bit two's-complement integer constant (`bits = in_a | (in_b << 32)`).
   - `0x06` `LocalGet`: Read definitely-initialized scalar local slot `in_a` (`0..64`).
   - `0x07` `LocalSet`: Write scalar node `in_b` to typed scalar local slot `in_a` (`0..64`).
   - `0x08` `ConstDataLen`: Query byte length of `ConstDataSeg[in_a]` (`I64`).
   - `0x09` `ConstDataLoad`: Load scalar `U8` or little-endian `I64` at byte offset `in_b` from `ConstDataSeg[in_a]` (bounds-checked unless `proof_idx -> ConstDataInBounds`).

2. **Arithmetic, Comparisons, Math, Reductions, Masks & Bitwise (`0x10..=0x2F`, `0x38..=0x39` — 34 opcodes)**:
   - `0x10` `Add`: Elementwise/scalar addition (`I64`/`U8` wrapping).
   - `0x11` `Sub`: Elementwise/scalar subtraction (`I64`/`U8` wrapping).
   - `0x12` `Mul`: Elementwise/scalar multiplication (`I64`/`U8` wrapping).
   - `0x13` `Div`: Elementwise IEEE-754 `F64` division, or checked scalar `I64`/`U8` division (traps with exit `72` on zero or `i64::MIN / -1`).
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
   - `0x20` `FilterCompact`: Stream compaction filtering `in_b` where mask `in_a` is true.
   - `0x21` `ReduceSum`: Horizontal sum reduction of column `in_a` to scalar `f64` via the canonical left-paired 8-lane reduction fold (Section 4.1).
   - `0x22` `ReduceMax`: Horizontal maximum reduction of column `in_a` to scalar `f64`.
   - `0x23` `Gather`: Indirect indexed gather `target[indices[i]]` (requires `proof_idx -> GatherIndexInBounds` and exact integer indices).
   - `0x24` `ReduceMin`: Horizontal minimum reduction of column `in_a` to scalar `f64`.
   - `0x25` `MaskAnd`: Branchless boolean mask conjunction.
   - `0x26` `MaskOr`: Branchless boolean mask disjunction.
   - `0x27` `Fma`: Single-rounded IEEE-754 fused multiply-add (`in_b = (b: u16) | (c << 16)`).
   - `0x28` `MaskNot`: Scalar boolean mask negation (`!in_a`).
   - `0x29` `Cast`: Explicit scalar cast (`F64`/`I64`/`U8`/`BoolMask`; float-to-int NaN/out-of-range traps with exit `73`).
   - `0x2A` `BitAnd`: Scalar `I64`/`U8` bitwise AND.
   - `0x2B` `BitOr`: Scalar `I64`/`U8` bitwise OR.
   - `0x2C` `BitXor`: Scalar `I64`/`U8` bitwise XOR.
   - `0x2D` `Shl`: Scalar `I64`/`U8` shift left (`& 63` / `& 7`).
   - `0x2E` `ShrU`: Scalar `I64`/`U8` logical shift right (`& 63` / `& 7`).
   - `0x2F` `Rem`: Checked scalar `I64`/`U8` remainder (traps with exit `72`).
   - `0x38` `ShrS`: Scalar `I64` arithmetic shift right (`& 63`).
   - `0x39` `CmpLtU`: Scalar `I64` unsigned less-than comparison (`(a as u64) < (b as u64)`).

3. **Hardware I/O & Contract (`0x30`, `0x40` — 2 opcodes)**:
   - `0x30` `RingEnqueue`: Enqueue output to hardware ring buffer (requires `CAP_NET_RING = 0x01`).
   - `0x40` `AssertContract`: Runtime contract assertion verifying finite, non-NaN scalar output (traps with exit `70`).

4. **Structured Control Flow, Functions & Dispatch (`0x50..=0x5C` — 13 opcodes)**:
   - `0x50` `Block`: Structured forward-exit block header (optional `proof_idx -> BlockSig`).
   - `0x51` `Loop`: Structured backward-branch loop header (`proof_idx -> LoopBound`, or `0` with `CAP_DIVERGE = 0x08`).
   - `0x52` `If`: Structured conditional header (`in_a = cond_node`; optional `proof_idx -> BlockSig`).
   - `0x53` `Else`: Alternate branch delimiter of enclosing `If`.
   - `0x54` `End`: Terminator of innermost `Func`, `Block`, `Loop`, or `If`.
   - `0x55` `Br`: Unconditional relative structured branch (`in_a = relative_depth`).
   - `0x56` `BrIf`: Conditional relative structured branch (`in_a = cond_node`, `in_b = relative_depth`).
   - `0x57` `Func`: Function scope header (`in_a = func_id`, function-relative operands, `<= 65,535` nodes per function).
   - `0x58` `Return`: Return from enclosing function.
   - `0x59` `Call`: Direct function call (`in_a = target_func_id`, `in_b = (arg0, arg1)` with `0xFFFF` sentinel).
   - `0x5A` `CallArg`: Extra arguments preceding `Call`, `CallIndirect`, multi-arg `Sys*`, `TaskSpawn`, or `FfiCall` (`proof_idx = 1` for `arg3..=arg5`).
   - `0x5B` `BrTable`: Dense multi-way structured switch (`in_a = selector_node`, `in_b = br_table_id`; single-use `BrTableSpec`).
   - `0x5C` `CallIndirect`: Typed indirect function call via `CallTable` (out-of-range index traps with exit `76`).

5. **Statically Named Growable Regions, Typestate & Columnar Bridge (`0x60..=0x6B` — 12 opcodes)**:
   - `0x60` `RegionNew`: Reset declared region `in_a` to `in_b` zeroed elements (`Moved`/`Owned -> Owned`).
   - `0x61` `RegionGrow`: Append `in_b` zeroed elements to `Owned` region `in_a`; yields new length (`I64`).
   - `0x62` `RegionLen`: Query element length of `Owned`/`Leased` region `in_a` (`I64`).
   - `0x63` `RegionLoad`: Load element at index `in_b` from `Owned`/`Leased` region `in_a` (bounds-checked unless `proof_idx -> RegionIndexInBounds`).
   - `0x64` `RegionStore`: Store element into `Owned` region `in_a` (`in_b = (idx: u16) | (val << 16)`).
   - `0x65` `RegionFree`: Unmap `Owned` region `in_a` (`min_len == 0`) and set length to `0` (remains `Owned`).
   - `0x66` `RegionLease`: Begin zero-cost compile-time read lease on region `in_a` (`Owned -> Leased`).
   - `0x67` `RegionEndLease`: End zero-cost compile-time read lease on region `in_a` (`Leased -> Owned`).
   - `0x68` `RegionMove`: Linear descriptor move (`src: Owned -> Moved`, `dst: Moved -> Owned`).
   - `0x69` `RegionDrop`: Unmap and mark `Owned` `Plain` (`min_len == 0`) region `in_a` as `Moved` (`Owned -> Moved`).
   - `0x6A` `RegionColumn`: Zero-copy columnar view of `Owned`/`Leased` `F64`/`BoolMask` region inside a Columnar Kernel `Func`.
   - `0x6B` `RegionColumnStore`: In-place columnar write to `Owned` `F64`/`BoolMask` region inside a Columnar Kernel `Func`.

6. **Capability-Gated OS Arguments, Filesystem, Clock & Exit Syscalls (`0x70..=0x78` — 9 opcodes)**:
   - `0x70` `SysArgc`: Query guest argument count (`argc - 1 >= 0`; requires `CAP_STDIO`).
   - `0x71` `SysArgv`: Copy guest argument `arg_idx` into `Owned` `U8` region slice (requires `CAP_STDIO`).
   - `0x72` `SysOpenAt`: Open file/directory relative to `dirfd` (`AT_FDCWD = -100` or directory VFD) using portable Rul open flags (always OR-ing `O_CLOEXEC`; requires `CAP_FS_READ` and/or `CAP_FS_WRITE`).
   - `0x73` `SysRead`: Read bytes from `fd 0` (`CAP_STDIO`), file VFD (`CAP_FS_READ`), or socket VFD (`CAP_NET`) into `Owned` `U8` region.
   - `0x74` `SysWrite`: Write bytes from `Owned`/`Leased` `U8` region to `fd 1`/`2` (`CAP_STDIO`), file VFD (`CAP_FS_WRITE`), or socket VFD (`CAP_NET`, `MSG_NOSIGNAL`-safe).
   - `0x75` `SysClose`: Close open VFD `>= 3` (closing `0..=2` returns `-EPERM`; requires `CAP_FS_READ | CAP_FS_WRITE | CAP_NET`).
   - `0x76` `SysStat`: Stat by VFD or path into 8 canonical `I64` fields (`size`, `mode`, `mtime_sec`, `mtime_nsec`, `ino`, `nlink`, `uid`, `gid`; requires `CAP_FS_READ`).
   - `0x77` `SysClockGettime`: Query `CLOCK_REALTIME (0)` or `CLOCK_MONOTONIC (1)` in nanoseconds (requires `CAP_CLOCK`).
   - `0x78` `SysExit`: Terminate immediately with user exit code clamped to `0..=63` (disjoint from ISA trap codes `70..=76`; bottom typestate `⊥`; requires `CAP_STDIO`).

7. **Capability-Gated OS Sockets & Portable `epoll` Multiplexing (`0x79..=0x84` — 12 opcodes, all require `CAP_NET = 0x40`)**:
   - `0x79` `SysSocket`: Create IPv4 (`AF_INET = 2`) or IPv6 (`AF_INET6 = 10`) TCP (`1`) / UDP (`2`) socket (always OR-ing `SOCK_CLOEXEC`).
   - `0x7A` `SysSetsockopt`: Portable socket options (`1 = SO_REUSEADDR`, `2 = TCP_NODELAY`, `3 = SO_REUSEPORT`).
   - `0x7B` `SysBind`: Bind socket VFD to POSIX `sockaddr_in` (`16 B`) or `sockaddr_in6` (`28 B`).
   - `0x7C` `SysListen`: Mark bound TCP socket as passive listening.
   - `0x7D` `SysAccept`: Accept TCP connection (always OR-ing `SOCK_CLOEXEC`).
   - `0x7E` `SysConnect`: Connect socket VFD (propagates `-EINPROGRESS` on non-blocking TCP).
   - `0x7F` `SysGetsockname`: Query local bound socket address into `Owned` `U8` region.
   - `0x80` `SysSendTo`: Send bytes on socket VFD with `MSG_NOSIGNAL` and optional peer `sockaddr`.
   - `0x81` `SysRecvFrom`: Receive bytes into `Owned` `U8` region with optional peer `sockaddr`.
   - `0x82` `SysEpollCreate`: Create `epoll` VFD (always OR-ing `EPOLL_CLOEXEC`).
   - `0x83` `SysEpollCtl`: Add (`1`), delete (`2`), or modify (`3`) socket/`eventfd` watch (`EPOLLIN | EPOLLOUT | EPOLLERR | EPOLLHUP`).
   - `0x84` `SysEpollWait`: Wait for ready events (`1..=1024`) unpacked into portable `[events_mask, user_token]` `I64` pairs.

8. **Bounded MPMC Channels, `eventfd` Wakeups & Share-Nothing 1:1 Worker Tasks (`0x85..=0x90` — 12 opcodes)**:
   - `0x85` `ChanSend`: Blocking send on channel `in_a` (linear `Owned -> Moved` for `Region`; requires `CAP_TASK | CAP_DIVERGE`).
   - `0x86` `ChanTrySend`: Non-blocking send on channel `in_a` (`0`, `-EAGAIN`, `-EPIPE`; requires `CAP_TASK`).
   - `0x87` `ChanRecv`: Blocking receive on channel `in_a` (`Moved -> Owned` for `Region`; requires `CAP_TASK | CAP_DIVERGE`).
   - `0x88` `ChanTryRecv`: Non-blocking receive on channel `in_a` (`1`, `0`, `-EAGAIN`; requires `CAP_TASK`).
   - `0x89` `ChanRecvVal`: Read thread-private last dequeued scalar `I64` payload (requires `CAP_TASK`).
   - `0x8A` `ChanClose`: Close channel `in_a` idempotently and wake all waiters (requires `CAP_TASK`).
   - `0x8B` `SysEventfd`: Create Linux `eventfd2` VFD (`EFD_CLOEXEC` always OR-ed; requires `CAP_NET = 0x40`).
   - `0x8C` `ChanBindEventfd`: Bind/unbind (`-1`) an `eventfd` VFD on channel `in_a` for `epoll` wakeup (requires `CAP_TASK | CAP_NET = 0x240`).
   - `0x8D` `TaskSpawn`: Spawn a share-nothing `1:1` OS worker thread executing `func_id` with transitive $O(1)$ region isolation (requires `CAP_TASK | CAP_DIVERGE = 0x208`).
   - `0x8E` `TaskJoin`: Join worker task handle, reclaiming stack, thread metadata, and un-dropped worker regions (requires `CAP_TASK | CAP_DIVERGE = 0x208`).
   - `0x8F` `TaskSelf`: Read current thread handle (`0` on `main`, `(gen << 16) | slot` on worker; requires `CAP_TASK`).
   - `0x90` `SysCpuCount`: Query available hardware CPU count `>= 1` (requires `CAP_TASK`).

9. **Bounds- & Typestate-Checked C ABI FFI (`0x91..=0x92` — 2 opcodes, `CAP_FFI = 0x400`)**:
   - `0x91` `FfiBuf`: Construct non-escaping epoch-bound region slice descriptor (`0 = PtrRo`, `1 = PtrNul`, `2 = PtrMut`; `off = -1, len = 0` encodes C `NULL` for `PtrRo`/`PtrMut`).
   - `0x92` `FfiCall`: Invoke Section 5c foreign function `ffi_id` (`0..=6` args; statically forbids mutable aliasing and execution inside `TaskSpawn` workers).

### 2.5. Sections 5a (`const_data`), 5b (`RLMK` v1) & 5c (`RLFF` v1)

- **Section 5a (`const_data`, max `8 MiB`)**: Stores immutable payloads referenced by `ConstDataSeg` (`9`), `BrTableSpec` (`11`), and `CallTable` (`12`). Ranges in proof-table order MUST be strictly ascending, non-overlapping, and within `const_data_bytes` (`InvalidConstDataTable` otherwise).
- **Section 5b (`link_meta`, `RLMK` v1, max `2 MiB`)**: Header `b"RLMK"` (`4 B`), `version = 1` (`u16`), `entry_count <= 4096` (`u16`), followed by packed `LinkSymbol` entries `(direction: u8 [0=Export, 1=Import], kind: u8 [0=Func, 1=Region, 2=Chan], local_id: u16, name_len: u16 [1..=128], name_ascii)`. Stripped by `link_modules` / `rul link` after verified linking.
- **Section 5c (`ffi_meta`, `RLFF` v1, max `2 MiB`)**: 12-byte header `(b"RLFF", version: u8 = 1, reserved: u8 = 0, lib_count: u16 [1..=4096], import_count: u16 [1..=4096], reserved: [u8; 2] = [0, 0])`, SONAME table `(len: u16 [1..=128], name_ascii)` (forbidding `/` and NUL bytes), and `FfiImport` entries `(lib_idx: u16, arity: u8 [0..=6], ret_kind: u8 [0=Void|1=I64|2=F64], params: [u8; 6] [0=I64|1=F64|2=PtrRo|3=PtrNul|4=PtrMut; unused trailing slots must be 0], sym_len: u16 [1..=128], sym_ascii)`. Any invalid discriminant, non-zero reserved/unused byte, duplicate entry, or trailing byte fails closed with `InvalidFfiMetadata`.

### 2.6. Portable ISA Constants (Architecture-Independent `.rl` ABI)

All OS flag constants embedded in `.rl` binaries are canonical ISA values independent of host CPU architecture:
- `SysOpenAt`: `AT_FDCWD = -100`, `O_RDONLY = 0`, `O_WRONLY = 1`, `O_RDWR = 2`, `O_CREAT = 64`, `O_EXCL = 128`, `O_TRUNC = 512`, `O_APPEND = 1024`, `O_NONBLOCK = 2048`, `O_DIRECTORY = 65536` (`0x10000`), `O_CLOEXEC = 524288` (`0x80000`). Architecture backends MUST translate differing kernel bit positions transparently (e.g., the Linux `AArch64` backend translates canonical `O_DIRECTORY = 0x10000` to kernel `0x4000`).
- `SysSocket`/`SysAccept`/`SysSetsockopt`: `AF_INET = 2`, `AF_INET6 = 10`, `SOCK_STREAM = 1`, `SOCK_DGRAM = 2`, `SOCK_NONBLOCK = 0x800`, `SOCK_CLOEXEC = 0x80000`, `SO_REUSEADDR = 1`, `TCP_NODELAY = 2`, `SO_REUSEPORT = 3`, `sockaddr_in = 16 B`, `sockaddr_in6 = 28 B`.
- `SysEpoll*`/`SysEventfd`: `EPOLL_CLOEXEC = 0x80000`, `EPOLL_CTL_{ADD=1,DEL=2,MOD=3}`, `EPOLLIN = 1`, `EPOLLOUT = 4`, `EPOLLERR = 8`, `EPOLLHUP = 16`, `SYS_EPOLL_MAX_EVENTS = 1024`, `EFD_NONBLOCK = 0x800`, `EFD_CLOEXEC = 0x80000`.
- **Fail-Closed ISA Trap Exit Codes** (strictly disjoint from user `SysExit(0..=63)`): `70` (`AssertContract`/`LoopBound`), `71` (out-of-bounds `Gather`/`Region`/`ConstData`/`FfiBuf`), `72` (checked integer `Div`/`Rem`), `73` (float-to-int `Cast` NaN/OOB), `74` (region allocation/growth limit), `75` (`MAX_CALL_DEPTH`/`MAX_STACK_UNITS` overflow), `76` (`CallIndirect` index out of bounds).

---

## 3. Single-Pass $O(N)$ Linear Verification, Linking & Structured Diagnostics

1. **Topological SSA & Scope Sealing**: Every node operand must reference an earlier visible node `< i` (function-relative inside `Func`..`End`); values defined inside a `Block`/`Loop`/`If`/`Else` seal at `Else`/`End` (`ScopedValueEscaped`).
2. **Multi-Arena `AffineToken` Ownership (`ArenaVersionTrie`)**: Persistent hash-consed binary trie of height $H \le 16$ with straight-line write-combining gives $O(N + A)$ verification and $O(1)$ root-ID equality joins across branches and loops, with `checked_add(1)` `TokenVersionOverflow` protection at `u16::MAX`.
3. **Statically Named Region Typestate & Frame-Rule Composition**: 64 region slots track `Owned`/`Leased`/`Moved` in two `u64` bitmasks (`O(1)` join equality), enforcing `FuncRegionEffect` frame-rule inclusion (`dom(callee) ⊆ dom(caller)`), `pre=leased` read-lease contracts, linear `Region` channel ownership transfer, and transitive $O(1)$ `TaskSpawn` share-nothing isolation.
4. **Verified Linking (`link_modules` / `rul link`)**: Verifies every input module, enforces zero silent capability escalation (`(mod.cap & !final_cap) == 0`), checks exact `FuncSig`/`FuncRegionContract`/`RegionDecl`/`ChanDecl` agreement, deduplicates Section 5c SONAMEs and imports (`ConflictingFfiImport` on signature mismatch), relocates all slot/table/proof indices (`<= 255` node proofs), orders functions via deterministic min-heap Kahn topological sort, strips Section 5b, and re-verifies the linked executable with `verify_program`.
5. **Exhaustive `RUL-E*` Structured JSON Diagnostics (`src/diagnostics.rs`)**: Every assembler, format, verifier, and linker error maps deterministically to `RUL-E001..RUL-E088` with `repair_hint` and `example_fix` (`rul check [--module] --json`, `rul link --json`, MCP `rul_diagnose_and_repair_hint`).

---

## 4. Execution Semantics & Dual-Architecture (`x86_64` + `AArch64`) Native `ELF64` ABIs

### 4.1. Canonical Deterministic `ReduceSum` Tree (Cross-Tier & Cross-Arch Bit-Exact Parity)

To guarantee bit-for-bit identical IEEE-754 `f64` `ReduceSum` outputs across **`Tier 0 == Tier 1 == x86_64 AVX2 == AArch64 NEON`** for every element count $N \ge 0$ (including arbitrary non-multiples of 8), and across those and single-core `Tier 2` for $N \le 1024$ (see the `Tier 2` tile folding rule below):
1. Initialize 8 `f64` lane accumulators `acc[0..8] = [0.0; 8]`.
2. Accumulate each active element at logical index $k$ (`0 <= k < N`) into `acc[k & 7] += val[k]` in ascending order of $k$.
3. Reduce the 8 lane accumulators using the canonical left-paired horizontal fold:
   ```text
   (((acc[0] + acc[1]) + (acc[2] + acc[3])) + (acc[4] + acc[5])) + (acc[6] + acc[7])
   ```
   - `Tier 0`/`Tier 1` implement this directly in `stencil_reduce_sum_f64x8` (`src/engine.rs`).
   - `x86_64` AVX2 (`src/aot.rs`) accumulates into `ymm14` (`lanes 0..4`) and `ymm15` (`lanes 4..8`) + scalar tail into `acc[k & 7]`, then folds with `addsd` in the exact order above.
   - `AArch64` NEON (`src/aot_aarch64.rs`) accumulates into `v28..v31` (`v*.2d` pairs `0..2`, `2..4`, `4..6`, `6..8`) + scalar tail into `acc[k & 7]`, then folds with `faddp d0, v0.2d` / `faddp d1, v1.2d` / `fadd d0, d0, d1` / `faddp d1, v2.2d` / `fadd d0, d0, d1` / `faddp d1, v3.2d` / `fadd d0, d0, d1`, producing bit-identical `f64` bits to `x86_64` and `Tier 0`.

**`Tier 2` tile folding**: `Tier 2` applies steps 1–3 to each `1024`-element tile and adds the tile results in ascending tile order. Across single-core `Tier 2` executions (zoned, unzoned, and `TileDecodeProvider`), all paths fold the same `1024`-element tiles and remain bit-identical to one another for every $N \ge 0$ (and zoned and unzoned remain bit-identical under `MultiCore`). Only for $N > 1024$ can `Tier 2`'s result differ from `Tier 0`, `Tier 1`, and `AOT`, on data where the summation order matters. Usually only the low bits differ; when the true sum is close to zero, the relative difference can be much larger. With multicore execution, partial sums are also merged per thread, so the result can also depend on the number of threads.

### 4.2. Linux `x86_64` (`EM_X86_64 = 62`) Native `ELF64` ABI (`src/aot.rs`)

- **Binary Packaging**: Static `ET_EXEC` (1 `PT_LOAD(RX)` + optional W^X `PT_LOAD(R)` for `const_data`) with zero `libc` when `ffi_meta` is empty; direct dynamic `ELF64` (`PT_PHDR`, `PT_INTERP = "/lib64/ld-linux-x86-64.so.2"`, `PT_LOAD(RX)`, optional `PT_LOAD(R)`, `PT_LOAD(RW .dynamic+.got)`, `PT_DYNAMIC`, non-executable `PT_GNU_STACK(RW)`, `DT_NEEDED`, `.dynsym`, `.dynstr`, `.rela.dyn` `R_X86_64_GLOB_DAT = 6`) when `CAP_FFI` imports are declared.
- **SIMD & Scalar Register Contract**:
  - Columnar & bridged `RegionColumn` kernels: 256-bit AVX2 `YMM` linear-scan (`ymm2..ymm13`), `ymm14`/`ymm15` reduction accumulators, FMA3 `vfmadd213pd`, and vectorized `Ln`/`Exp` + SSE2 scalar tail.
  - Structured/function path: single-pass linear-scan across 10 GPRs (`rdi`/`rsi`/`rdx`/`rcx` caller-saved, `rbx`/`r12`/`r13`/`r8`/`r9`/`r10` callee-saved) + 14 `XMM`s (`xmm2..=xmm15`), `r15` 4-tier metadata/VFD block (`0`/`4096`/`8192`/`16384` B), `r14` packed depth/stack-unit budget, private guarded `mmap` stacks (`8 * MAX_STACK_UNITS + 4096` with `PROT_NONE` guard page), on-demand out-of-line runtime stubs, and `SYS_clone` `1:1` workers with futex MPMC channels.

### 4.3. Linux `AArch64` (`EM_AARCH64 = 183`) Native `ELF64` ABI (`src/aot_aarch64.rs`)

- **Binary Packaging & 64 KiB `PT_LOAD` Congruence**:
  - Static `ET_EXEC`: 1 `PT_LOAD(RX)` (4-byte aligned ARM64 instructions and `e_entry`) + optional W^X `PT_LOAD(R)` for `const_data` with zero `libc`.
  - Dynamic `CAP_FFI` `ELF64`: `PT_PHDR`, `PT_INTERP = "/lib/ld-linux-aarch64.so.1"`, separate 64 KiB-aligned (`p_align = 0x1_0000`, `(p_vaddr & 0xFFFF) == (p_offset & 0xFFFF)`) `PT_LOAD` segments (`R` headers/`.dynsym`/`.dynstr`/`.rela.dyn`, `RX` pure machine code, optional `R` `const_data`, `RW` `.dynamic` + `.got`), `PT_DYNAMIC`, non-executable `PT_GNU_STACK(RW)`, and `R_AARCH64_GLOB_DAT = 1025` GOT relocations — guaranteeing compatibility across Linux 4 KiB, 16 KiB, and 64 KiB ARM64 kernels and `ld-linux-aarch64.so.1`.
- **SIMD & Scalar Register Contract (AAPCS64)**:
  - Columnar & bridged `RegionColumn` kernels: 128-bit `NEON` `v*.2d` linear-scan (`v4..=v27`, `A64_ALLOC_FP_MASK = 0x0FFF_FFF0`, with `v0..=v3` scratch and `v28..=v31` 8-lane reduction accumulators), `fmla.2d`, vectorized `Ln`/`Exp`, and scalar `d` tail.
  - Structured/function path: single-pass linear-scan across caller-saved GPRs `x0..=x3, x9..=x12` (`x4..=x8` scratch/syscall), callee-saved GPRs `x19..=x26`, and scalar FP `d4..=d27` (`d0..=d3` scratch; AAPCS64 argument registers `x0..=x3` for internal calls and `x0..=x5`/`d0..=d5` for `FfiCall`), fixed `sp` (16-byte aligned private guarded `mmap` stack), `x29` (`fp`), `x30` (`lr`), `x28` per-thread metadata/VFD block, `x27` packed depth/stack-unit budget, and Linux `asm-generic/unistd.h` `svc #0` syscalls (translating canonical Rul `O_DIRECTORY = 0x10000` to ARM64 `0x4000`).
- **Weak-Memory Concurrency Ordering (`ldar`/`stlr`/`ldaxr`/`stlxr`)**:
  - Because `AArch64` implements a weakly-ordered memory model (unlike `x86_64` TSO), every shared MPMC channel ring index/state transition, `TaskSpawn`/`TaskJoin` publication handoff, and multi-threaded Virtual FD Table spinlock uses explicit ARM64 acquire-release atomics (`ldar`, `stlr`, `ldaxr`, `stlxr`, `dmb ish`) so zero data races or stale reads can occur across ARM64 cores.
- **Out-of-Process `Tier 0` FFI Worker Bridge**:
  - On both `x86_64` and `AArch64`, `Tier 0` compiles and spawns a minimal native dynamic `ELF64` FFI bridge worker for `AotTarget::host()` preserving stateful C handles (`sqlite3*`, `sqlite3_stmt*`) with `#![forbid(unsafe_code)]`.

---

## 5. Formal Verification (Kani), Differential Fuzzing & 64-Program Conformance

### 5.1. Kani Bounded Model-Checking Proofs (`src/kani_proofs.rs`, `verify-kani` CI)

Five symbolic `#[kani::proof]` harnesses (`#[kani::solver(cadical)]`) verify the production `pub(crate)` deserializer, verifier, and bounds-validation kernels directly:
1. `proof_rl_header_deser_no_overflow_or_panic`: Proves `RulProgram::from_rl_bytes` and 16-byte frame decoders never panic, never overflow section length arithmetic, enforce `RL_MAGIC`/`InvalidReservedHeader`/`SectionTooLarge`, and maintain exact byte-length accounting.
2. `proof_affine_token_linear_ownership_and_version_cap`: Proves `ReadLease` and `AffineConsume` transitions conserve linear ownership and fail closed with `TokenVersionOverflow` at `u16::MAX` across all symbolic mutation sequences.
3. `proof_region_typestate_transitions_and_branch_join`: Proves `Owned`/`Leased`/`Moved` bitmask transitions and `If`/`Else` join equality forbid mutation under live leases and use of moved regions.
4. `proof_slice_and_ffi_buf_bounds_arithmetic_soundness`: Proves `SliceBounds`, `RegionIndexInBounds`, and `FfiBuf` (`PtrRo`/`PtrNul`/`PtrMut`, including `off = -1, len = 0` C `NULL`) bounds arithmetic never overflows and rejects every out-of-range slice.
5. `proof_capability_mask_sandboxing_fail_closed`: Proves the verifier capability gate fails closed across all `0..=255` raw opcode bytes and arbitrary 64-bit `CapabilityMask` bitmasks.

### 5.2. Deterministic Adversarial & Differential Fuzzing (`src/fuzz_harness.rs`, `rul-bench --fuzz`)

- **Adversarial Byte/Text/Metadata Fuzzer**: Mutates `.rl`, `.rul`, `RLMK` v1, and `RLFF` v1 inputs (`25,000` iterations in `cargo test`, `250,000` iterations in CI `rul-bench --fuzz`), asserting zero panics, structured `RUL-E*` JSON diagnostics on all rejected inputs, and deterministic seed reproducibility.
- **Multi-Tier Differential Fuzzer**: Generates random valid columnar and structured `.rl` graphs, asserting exact `Tier 0 == Tier 1 == Tier 2 == host ELF64 AOT` equivalence on the generated graphs, whose arrays fit in one `1024`-element tile (see §4.1 for `Tier 2` `ReduceSum` over longer arrays), plus valid `AArch64` `ELF64` structural/disassembly output.

### 5.3. 64-Program Cross-Architecture Conformance & $O(N)$ Scaling Gate (`src/v10_conformance_tests.rs`)

- **64-Program Cross-Arch Conformance Suite**: All 50 `Rul-50` benchmark tasks (`bench/rul50/ref/RUL50-01.rul`..`RUL50-50.rul`) plus all 14 Milestone 1–5 exit programs (`brainfuck`, `fib`, `quicksort`, `sieve`, `sha256`, `json_parser`, `kv_store`, `wc_grep`, `cat`, `wc`, `grep`, `csv_agg`, `http_kv_server`, `sqlite_service`) roundtrip through `.rl`, cross-compile to BOTH `X86_64Linux` and `AArch64Linux` passing full static/dynamic `ELF64` structural invariants, and execute natively matching `Tier 0` on both `x86_64` and `AArch64` Linux hosts.
- **Both-Arch $O(N)$ Scaling Gate**: `verify_module`, `link_modules`, `X86_64Linux` codegen, and `AArch64Linux` codegen scale linearly (`stress_60k / stress_6k <= 15.0x` and `<= 50.0 ns/node` on `stress_60k`), while both `http_kv_server` and `sqlite_service` emit standalone `ELF64` binaries `<= 64 KiB` on BOTH `x86_64` and `AArch64`.

---

## 6. `v1.x` Binary Compatibility & Forward-Extensibility Contract

1. **Frozen Guarantees Across All `v1.x` Releases (`major == 1`)**:
   - `RL_MAGIC = b"RUL\x00\x01\x00\x00\x00"` (major = `1`, minor = `0`), the 64-byte `RulHeader`, the 16-byte `ArenaDescriptor`/`ProofEntry`/`NodeFrame` layouts, Sections 5a/5b (`RLMK` v1)/5c (`RLFF` v1), the 64-bit FNV-1a `graph_hash` algorithm, all 105 opcodes (`0x01..=0x92`), all 13 `ProofRuleKind`s (`1..=13`), all capability bit positions (`0x00..=0x400`), all portable OS constants, and all ISA trap exit codes (`70..=76`) are **permanently frozen**.
   - Every valid `.rl` `v1.0` image MUST verify and execute with identical observable semantics on every future `v1.x` toolchain.
2. **Additive Minor Extensions Only (`v1.y`, `y > 0`)**:
   - Minor `v1.y` releases MAY only assign previously unassigned opcode values, previously unassigned `ProofRuleKind` discriminants (`>= 14`), previously unused capability bits (`>= 0x800`), or previously zeroed `RulHeader[52..64]` bytes — and MUST increment the minor version byte `RL_MAGIC[5]` whenever a binary uses a post-`v1.0` extension.
   - Any `v1.0` consumer encountering an unknown major/minor version byte (`BadMagic`), any non-zero byte in `RulHeader[52..64]` (`InvalidReservedHeader`), or any unassigned opcode/proof discriminant MUST **fail closed** without executing.
3. **Breaking Changes Require Major Version `2` (`v2.0`)**:
   - No `v1.x` release may alter the meaning, bit layout, trap code, or `graph_hash` of any valid `v1.0` binary. Any incompatible container or ISA change requires incrementing `RL_MAGIC[4]` to `2`.
