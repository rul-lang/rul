# Rul (`.rul`) v1.0 Complete ISA Reference Card

Every Rul program is a flat, single-pass forward SSA graph of fixed 128-bit (16-byte) `NodeFrame` instructions (`RL_MAGIC = "RUL\0\x01\0\0\0"`, **105 frozen opcodes `0x01..=0x92`**, **13 frozen `ProofRuleKind`s `1..=13`**). Every operand node reference (`$label`) MUST point to a strictly earlier node, or a function-relative node inside `Func`..`End`. Output valid `.rul` text without prose when synthesizing programs.

---

## 1. Header Directives, Capabilities, Proofs & Node Syntax

Place all header directives before the first `node` line.

### 1.1 Capability Mask (`cap`)

- `cap <MASK>` — Required first directive declaring the program's least-privilege hardware/OS sandbox bitmask. Combine symbolic flags with `|` (or supply hex/decimal).
  - `NONE` (`0x00`) — Pure compute only (zero external I/O; enables static `StaticCostSummary` bounds).
  - `NET_RING` (`0x01`) — Hardware NIC ring enqueue (`RingEnqueue`).
  - `STORAGE_DMA` (`0x02`) — Direct storage DMA reservation bit.
  - `GPU_DISPATCH` (`0x04`) — Heterogeneous GPU/NPU dispatch reservation bit.
  - `DIVERGE` (`0x08`) — Permits unbounded `Loop`s (without `LoopBound`), blocking `ChanSend`/`ChanRecv`, `TaskSpawn`/`TaskJoin`, and inter-module call cycles.
  - `FS_READ` (`0x10`) — Read-only filesystem syscalls (`SysOpenAt` read modes, `SysRead` on file FDs, `SysStat`, `SysClose`).
  - `FS_WRITE` (`0x20`) — Mutating filesystem syscalls (`SysOpenAt` write/create/trunc/append modes, `SysWrite` on file FDs, `SysClose`).
  - `NET` (`0x40`) — Linux POSIX/BSD TCP/UDP sockets, `epoll`, and `SysEventfd`.
  - `CLOCK` (`0x80`) — OS clock (`SysClockGettime`).
  - `STDIO` (`0x100`) — Standard streams (`fd 0/1/2`), process CLI args (`SysArgc`/`SysArgv`), and clean exit (`SysExit`).
  - `TASK` (`0x200`) — Bounded MPMC channels (`Chan*`) and share-nothing `1:1` worker tasks (`Task*`, `SysCpuCount`).
  - `FFI` (`0x400`) — Dynamic C ABI foreign function calls (`ffi`, `FfiBuf`, `FfiCall`).
- Example: `cap STDIO|FS_READ|DIVERGE` (`0x118`).

### 1.2 Container & Sidecar Directives

- `arena <id> len=<N> lane=f64x8 [mut=true|false] [align=64] [ver=1]` — Columnar `f64` input/mutable arena (`id` dense `0..A-1`, `v0.4` dataflow programs).
- `export <func|region|chan> <symbol_name> <local_id>` / `import <func|region|chan> <symbol_name> <local_id>` — Section 5b (`RLMK` v1) linkable module symbol table (`verify_module` + `rul link` / `rul_link_modules`).
- `data seg <id> "ascii"` or `data seg <id> hex "0011..."` — Section 5a read-only `const_data` segment (`id` dense `0..S-1`). Appends a `ConstDataSeg` proof entry automatically.
- `br_table <id> default=<depth> targets=<d0>,<d1>,...` — Dense switch target table (`id` dense `0..B-1`). Appends a `BrTableSpec` proof entry automatically.
- `call_table <id> funcs=<f0>,<f1>,...` — Typed indirect call table (`id` dense `0..T-1`); all listed `func_id`s must share identical `FuncSig` and `FuncRegionEffect`. Appends a `CallTable` proof entry automatically.
- `chan <slot> cap=<C> kind=i64` or `chan <slot> cap=<C> kind=region:<u8|i64|f64|mask> max=<M>` — Bounded MPMC channel (`slot` in `0..63`, `C` in `1..=65536`). Appends a `ChanDecl` proof entry automatically.
- `ffi <id> lib="<soname>" sym="<c_name>" params=<p0,p1,...|none> ret=<i64|f64|void> [worker_safe=true|false]` — Section 5c (`RLFF` v1 / v2) C ABI import (`id` dense `0..F-1`, `0..=6` params; kinds: `i64`, `f64`, `ptr_ro`, `ptr_nul`, `ptr_mut`; requires `cap FFI`; setting `worker_safe=true` emits `RLFF` v2 + `.rl` `minor = 1` and permits `TaskSpawn` workers to call this import under `pthread` TLS).
- `const <NAME> = <expr>` — Single-pass symbolic `i64` constant declaration (supports decimal/hex literals, unary `-`, binary `+`/`-`/`*`, parentheses `(...)`, and previously declared `const`/`record` symbols via checked `i64` arithmetic; folds into standard `.rl` `ConstI64`, `proof` `lo`/`hi`, and `chan` `cap`/`max` immediates with zero `.rl` binary change).
- `record <Name> { <field>: <type> ... }` — Single-pass canonical natural-alignment struct byte-offset layout (`u8`/`mask`/`bool` = 1B/align 1; `i64`/`f64` = 8B/align 8), binding `<Name>.<field>`, `<Name>.ALIGN`, and `<Name>.SIZE` (padded to `<Name>.ALIGN`) as symbolic `const` values (e.g., `Lead.id`, `Lead.amount_cents`, `Lead.SIZE`).

### 1.3 All 14 `ProofRuleKind`s (13 Frozen `v1.0` + `v1.1` `FuncProofBase`) & Proof Numbering Rules

**CRITICAL Proof Numbering Rule**: `data seg`, `br_table`, `call_table`, and `chan` each **automatically append one 1-based `ProofEntry`** in file order. Either place all node-referenced `proof 1..K` directives **BEFORE** `data seg`/`br_table`/`call_table`/`chan`, OR number subsequent `proof <k>` indices sequentially after them (node `proof=<k>` references 1-based index `k` in the function's proof window, `1..=255`).

1. `SliceBounds` (`rule=slice_bounds`, id `1`): `proof <k> rule=slice_bounds target=<arena> lo=<lo> hi=<hi> witness=0` — Proves `[lo..hi]` lies within `arena.len`.
2. `GatherIndexInBounds` (`rule=gather_bounds`, id `2`): `proof <k> rule=gather_bounds target=<target_arena> lo=0 hi=<max_idx> witness=<index_node_idx>` — Certifies `Gather` indices `< target_arena.len` (`witness` is the 0-based index node index in the node table, matching `Gather`'s `b=$index_col`).
3. `BlockSig` (`rule=block_sig`, id `3`): `proof <k> rule=block_sig target=<arena> lo=<pre_ver> hi=<post_ver> witness=<type_lane_byte_or_0>` — Optional structured block arena version transition and/or typed scalar result (`TypeLane::to_u8()`).
4. `LoopBound` (`rule=loop_bound`, id `4`): `proof <k> rule=loop_bound target=0 lo=0 hi=<max_iters> witness=0` — Required on every `Loop` when `DIVERGE` is NOT set (`hi` in `1..=1000000`).
5. `FuncSig` (`rule=func_sig`, id `5`): `proof <k> rule=func_sig target=<func_id> lo=<arity> hi=<elem0,elem1,...|0> witness=<i64|f64|u8|mask|void>` — Declares function signature (`arity` in `0..=4`).
6. `RegionDecl` (`rule=region_decl`, id `6`): `proof <k> rule=region_decl target=<slot> lo=<min_len> hi=<max_len> witness=<u8|i64|f64|mask>:<plain|input|output>` — Declares bounded growable region slot `0..63` (`<= 256 MiB`).
7. `RegionIndexInBounds` (`rule=region_index_in_bounds`, id `7`): `proof <k> rule=region_index_in_bounds target=<slot> lo=0 hi=<hi> witness=0` — Elides runtime bounds check on `RegionLoad`/`RegionStore` when `hi <= min_len`.
8. `FuncRegionEffect` (`rule=func_region_effect`, id `8`): `proof <k> rule=func_region_effect func=<fid> slot=<slot|none> pre=<owned|leased|moved> post=<owned|leased|moved>` — Frame-rule region footprint & typestate transition (`slot=none` declares an empty footprint).
9. `ConstDataSeg` (`rule=const_data_seg`, id `9`): Auto-emitted by `data seg <id> ...` (or raw `proof <k> rule=const_data_seg target=<seg_id> lo=<off> hi=<len> witness=0`).
10. `ConstDataInBounds` (`rule=const_data_in_bounds`, id `10`): `proof <k> rule=const_data_in_bounds target=<seg_id> lo=0 hi=<hi> witness=0` — Certifies `ConstDataLoad` index `< hi <= seg_len`.
11. `BrTableSpec` (`rule=br_table_spec`, id `11`): Auto-emitted by `br_table <id> default=<d> targets=...`.
12. `CallTable` (`rule=call_table`, id `12`): Auto-emitted by `call_table <id> funcs=...`.
13. `ChanDecl` (`rule=chan_decl`, id `13`): Auto-emitted by `chan <slot> cap=<C> kind=...` (or raw `rule=chan_decl`).
14. `FuncProofBase` (`rule=func_proof_base`, id `14`, `v1.1` `minor = 1`): `proof <k> rule=func_proof_base func=<fid> lo=<proof_base> hi=<window_len> witness=0` (aliases: `base=`/`len=`) — Binds local function `<fid>`'s 1-based `proof=<1..=window_len>` indices to 0-based proof-table slice `[proof_base..proof_base+window_len)` (`1 <= window_len <= 255`), enabling up to `1,000,000` proofs across linked modules (automatically emitted by `rul link` / `rul_link_modules` whenever combined unique node proofs exceed `255`; diagnostic `RUL-E093`).

### 1.4 Node Syntax, Type Lanes, Schedule Hints & Output

```text
node $<name> = <Opcode> <lane> [fg=0] [pol=l1|simd|multicore|gpu] [proof=0] [tok=pure|read(a,v)|consume(a,v)] <operands>
output $<label>
```

- **Type Lanes**: `f64x1`, `f64x4`, `f64x8`, `i64x1`, `u8x1`, `maskx1`, `maskx4`, `maskx8`.
- **Schedule Hints**: `fg=<0..63>` (fusion group), `pol=l1` (`AutoL1Tile`), `pol=simd` (`SimdStream`), `pol=multicore` (`MultiCore`), `pol=gpu` (`GpuDispatch`).
- **Linear Tokens**: `tok=pure`, `tok=read(arena_id, ver)`, `tok=consume(arena_id, ver)` (version starts at `1`, `ArenaMutate` consumes `ver` and advances to `ver + 1`).
- **Final Directive**: `output $<label>` MUST be last and point to a non-void scalar node (or the entry `Func` node in a multi-function program).

### 1.5 Compact `.rul` Shorthand Syntax (Single-Pass `O(N)` Desugaring)

`assemble_rul` accepts 100% backward-compatible Compact `.rul` shorthand alongside canonical `.rul`, expanding deterministically in one forward `O(N)` pass into bit-identical `.rl` v1.0/v1.1 binaries (emit via `rul decompile --compact <file.rl>` or `rul_decompile_and_inspect` with `compact: true` / `format: "compact_rul"`):

1. **Defaults, Optional `node` Prefix, Positional Operands & Bare Statements**:
   - `default fg=<u8> pol=<l1|simd|scalar|multicore|gpudma>` sets the module-wide default `ScheduleHint` (default `fg=1 pol=simd`; `pol=scalar` aliases `pol=simd`).
   - Omit `node` and `a=`/`b=`/`c=`/`d=` keys: `$x = Add $a $b`, `$b = RegionLoad u8x1 0 $i`, `_ = RegionStore u8x1 0 $i $b`, or bare void/effect lines (`Block`, `Loop proof=1`, `If $cond`, `Else`, `End`, `Return 0`, `Br 0`, `BrIf $done 1`, `RegionEndLease u8x1 0`).
   - Default `type_lane` when omitted: `maskx1` for `CmpGt | CmpLt | CmpLtU | CmpEq | MaskAnd | MaskOr | MaskNot`, `f64x1` for `ConstF64`, and `i64x1` for all other opcodes.
2. **Inline Immediates & `%slot` / `%name` Locals**:
   - `local %buf_len = 0` binds a function-scoped alias `%buf_len -> slot 0` (reset at each `Func` boundary; numeric `%0..%63` require no declaration).
   - Integer immediates (`0`, `-1`, `0xFF`, `const`, `K.off`/`K.len`) and `%slot`/`%name` in value-operand positions (e.g. `$y = Add %0 1`, `$m = CmpLt %i 256`, `Return 0`) expand strictly left-to-right into preceding `ConstI64` / `LocalGet` frames (never emitted for immediate non-SSA fields like slot, seg, depth, or func IDs).
   - `%0 = $val`, `%buf_len = 42`, or `%0 = Add %0 1` emits `LocalSet`.
3. **Multi-Argument `Call` Shorthand & Symbolic Function Targets**:
   - `$r = Call my_mod::fn($a, $b, 64)`, `Call 3($a)`, or `_ = Call app::helper()` resolves `export func`/`import func` names (or numeric IDs), evaluates arguments left-to-right, and auto-emits `CallArg` for 3–4 arguments. Symbolic function names also resolve in `Func`, `func_sig`, `func_region_effect`, `call_table`, and `c_export`.
4. **Named `data seg` Auto-Layout**:
   - `data seg <id_or_$sym> { K_METHOD = "method"; K_CRLF = hex "0d0a" }` (single- or multi-line) packs bytes sequentially into one `ConstDataSeg` and binds `<NAME>.off` and `<NAME>.len` in `const_symbols`.
5. **Batched `func_region_effect`**:
   - `proof auto rule=func_region_effect func=<id_or_sym> slots=0,1,3,14 pre=owned post=owned` and `func_region_effect func=<id_or_sym> slots=0..=3,7 pre=owned post=owned` expand in order into sequential `ProofEntry` rows.

---

## 2. Columnar SIMD & Dataflow Opcodes (`v0.4`, 30 Opcodes)

Used on top-level `arena` pipelines (`cap 0x0`, or `cap NET_RING` for `RingEnqueue`) and inside pure Columnar Kernel `Func`s via `RegionColumn`/`RegionColumnStore`.

- **Inputs, Constants & Arena Operations**:
  - `ArenaInput` (`0x01`): `ArenaInput f64x8 fg=1 pol=simd tok=read(<arena>,<ver>) a=<arena> b=0` — Load columnar `f64` input arena.
  - `ConstF64` (`0x02`): `ConstF64 <f64x1|f64x4|f64x8> const=<float>` — 64-bit IEEE-754 scalar constant (`f64x1` broadcasts cleanly with `f64x8`/`f64x4`).
  - `ArenaSlice` (`0x03`): `ArenaSlice f64x8 proof=<slice_proof> tok=read(<a>,<v>) a=$col b=0` — Zero-copy sub-slice proven by `SliceBounds`.
  - `ArenaMutate` (`0x04`): `ArenaMutate f64x8 tok=consume(<arena>,<ver>) a=<arena> b=$val_col` — In-place linear mutation of a `mut=true` arena; consumes version `<ver>` and advances arena version to `<ver>+1`.
- **Elementwise Binary Arithmetic**:
  - `Add` (`0x10`), `Sub` (`0x11`), `Mul` (`0x12`), `Div` (`0x13`): `<Op> <lane> a=$x b=$y` (`f64x8`/`f64x4`/`f64x1`; scalar also works on `i64x1`/`u8x1`).
  - `Min` (`0x16`), `Max` (`0x17`): `<Op> <f64x8|f64x4|f64x1> a=$x b=$y` (`f64` lanes only).
- **Elementwise Unary Math** (`f64x8`/`f64x4`/`f64x1`):
  - `Abs` (`0x1A`), `Sqrt` (`0x1B`), `Floor` (`0x1C`), `Ceil` (`0x1D`), `Ln` (`0x1E`), `Exp` (`0x1F`): `<Op> <lane> a=$x b=0`.
- **Fused Multiply-Add**:
  - `Fma` (`0x27`): `Fma <f64x8|f64x4|f64x1> a=$x b=$y c=$z` — Single-rounding `x * y + z`.
- **Comparisons & Masks**:
  - `CmpGt` (`0x14`), `CmpLt` (`0x18`), `CmpEq` (`0x19`): `<Op> <maskx8|maskx4|maskx1> a=$x b=$y`.
  - `MaskAnd` (`0x25`), `MaskOr` (`0x26`): `<Op> <maskx8|maskx4|maskx1> a=$m1 b=$m2`.
  - `SelectZero` (`0x15`): `SelectZero <f64x8|f64x4> a=$mask b=$vals` — Branchless `mask ? vals : 0.0`.
- **Compaction, Gather & Reductions**:
  - `FilterCompact` (`0x20`): `FilterCompact f64x8 a=$mask b=$vals` — Stream compaction retaining elements where `$mask` is true.
  - `Gather` (`0x23`): `Gather f64x8 proof=<gather_proof> a=$target_col b=$index_col` — Indirect indexed gather (`target[indices[i]]`), certified by `GatherIndexInBounds` (traps with exit `71` if runtime index invalid).
  - `ReduceSum` (`0x21`), `ReduceMax` (`0x22`), `ReduceMin` (`0x24`): `<Op> f64x1 a=$col b=0` — Horizontal reduction (`ReduceSum` uses canonical left-paired 8-lane tree across all tiers & `x86_64`/`aarch64`).
- **Hardware Ring & Contract Assertion**:
  - `RingEnqueue` (`0x30`): `RingEnqueue f64x1 a=$scalar b=0` — Enqueues scalar/column result to hardware NIC ring (requires `cap NET_RING`).
  - `AssertContract` (`0x40`): `AssertContract f64x1 a=$scalar b=0` — Asserts finite non-`NaN` output scalar (traps on `NaN`/`Inf`).

---

## 3. Structured Core Opcodes (`v0.5`, 30 Opcodes)

### 3.1 Constants, Locals & Typed Scalar ALU
- `ConstI64` (`0x05`): `ConstI64 i64x1 const_i64=<signed_i64>` — 64-bit signed integer constant.
- `LocalSet` (`0x07`): `LocalSet <lane> a=<slot_0_63> b=$val` — Write scalar local slot (must precede `LocalGet`; inside `Func`, parameters pre-populate slots `0..arity`).
- `LocalGet` (`0x06`): `LocalGet <lane> a=<slot_0_63> b=0` — Read definitely-initialized scalar local slot.
- Scalar ALU (`i64x1`/`u8x1`/`f64x1` as applicable): `Add`, `Sub`, `Mul`, `Div` (checked on `I64`/`U8`, traps exit `72` on `/0` or `i64::MIN / -1`), `Rem` (`0x2F`, checked remainder on `i64x1`/`u8x1`), `BitAnd` (`0x2A`), `BitOr` (`0x2B`), `BitXor` (`0x2C`), `Shl` (`0x2D`), `ShrU` (`0x2E`), `ShrS` (`0x38`, signed `i64x1`), `CmpGt`, `CmpLt`, `CmpLtU` (`0x39`, unsigned `i64x1`), `CmpEq`, `MaskNot` (`0x28`, `maskx1`, `a=$m b=0`), `Cast` (`0x29`, `<dst_lane> a=$src b=0`; float-to-int out-of-range traps exit `73`).

### 3.2 Structured Control Flow
SSA values defined inside a `Block`/`Loop`/`If` scope CANNOT be referenced outside it — thread mutable state through `LocalSet`/`LocalGet`!
- `Block` (`0x50`): `Block i64x1 [proof=<block_sig>] a=0 b=0` ... `End` (branching to `Block` exits forward).
- `Loop` (`0x51`): `Loop i64x1 proof=<loop_bound_or_0> a=0 b=0` ... `End` (branching to `Loop` jumps backward to header; requires `LoopBound` unless `cap DIVERGE`).
- `If` (`0x52`) / `Else` (`0x53`) / `End` (`0x54`): `If i64x1 a=$mask b=0` ... `[Else i64x1 a=0 b=0 ...]` `End i64x1 a=<0|$res> b=<0|1>`.
- `Br` (`0x55`): `Br i64x1 a=<rel_depth> b=0` (`0` = innermost enclosing `Block`/`Loop`/`If`).
- `BrIf` (`0x56`): `BrIf i64x1 a=$mask b=<rel_depth>`.
- Canonical loop idiom: `Block` -> `Loop` -> exit check `BrIf $done 1` -> body -> `Br 0` -> `End` -> `End`.

### 3.3 Functions & Calls
If any `Func` is present, all nodes must belong to `Func`..`End` scopes; `output $fn_entry` names the 0-arity entry `Func`. Call depth limit `MAX_CALL_DEPTH = 4096`, stack limit `MAX_STACK_UNITS = 1<<20` (traps exit `75`).
- `Func` (`0x57`): `Func <ret_lane> a=<func_id> b=0` (with matching `FuncSig` proof).
- `Return` (`0x58`): `Return <ret_lane> a=<$val|0> b=0` (`a=0` for `void`).
- `Call` (`0x59`): `Call <ret_lane> a=<func_id> b=<$arg0|none> c=<$arg1|none>`.
- `CallArg` (`0x5A`): Immediately precedes `Call`/`CallIndirect`/`TaskSpawn` for args 2–3 (`CallArg i64x1 a=$arg2 b=<$arg3|none>`), multi-arg `Sys*`, or `FfiCall` args 3–5 (`CallArg i64x1 proof=1 a=$a3 b=<$a4|none> c=<$a5|none>`).

### 3.4 Statically Declared Growable Regions (`0..63`)
Declared via `proof <k> rule=region_decl target=<slot> lo=<min> hi=<max> witness=<elem>:<plain|input|output>`. `u8:input` is pre-filled from stdin; `u8:output` is flushed to stdout on normal return.
- `RegionNew` (`0x60`): `RegionNew <elem_lane> a=<slot> b=$len` — Reset slot to `$len` zeroed elements (`Moved|Owned -> Owned`).
- `RegionGrow` (`0x61`): `RegionGrow i64x1 a=<slot> b=$delta` — Append `$delta` zeroed elements; returns new length (`i64x1`).
- `RegionLen` (`0x62`): `RegionLen i64x1 a=<slot> b=0` — Current element count (`i64x1`).
- `RegionLoad` (`0x63`): `RegionLoad <elem_lane> [proof=<idx_proof>] a=<slot> b=$idx` — Bounds-checked element read (traps exit `71` if OOB; elided when `RegionIndexInBounds` proof attached).
- `RegionStore` (`0x64`): `RegionStore <elem_lane> [proof=<idx_proof>] a=<slot> b=$idx c=$val` — Bounds-checked element write (requires `Owned`).
- `RegionFree` (`0x65`): `RegionFree <elem_lane> a=<slot> b=0` — Releases mapping (`min_len == 0`), sets length to `0`, remains `Owned`.

---

## 4. Ownership Typestate, ConstData & Indirect Dispatch (`v0.6`, 8 Opcodes)

- **Compile-Time Region Ownership Typestate** (`Owned`, `Leased`, `Moved`; zero runtime cost):
  - `RegionLease` (`0x66`): `RegionLease <lane> a=<slot> b=0` (`Owned -> Leased`; read-only, required before `FfiBuf ptr_ro`/`ptr_nul` or calling leased-effect functions).
  - `RegionEndLease` (`0x67`): `RegionEndLease <lane> a=<slot> b=0` (`Leased -> Owned`).
  - `RegionMove` (`0x68`): `RegionMove <lane> a=<src_slot> b=<dst_slot>` (`src: Owned -> Moved`, `dst: Moved -> Owned`; same elem, `Plain`, `dst.min_len == 0`, `src.max_len <= dst.max_len`).
  - `RegionDrop` (`0x69`): `RegionDrop <lane> a=<slot> b=0` (`Owned -> Moved`; requires `Plain` and `min_len == 0`).
- **Read-Only Constant Data Segments (Section 5a, W^X `PF_R`)**:
  - `ConstDataLen` (`0x08`): `ConstDataLen i64x1 a=<seg_id> b=0` — Byte length of segment `<seg_id>`.
  - `ConstDataLoad` (`0x09`): `ConstDataLoad <u8x1|i64x1> [proof=<cd_proof>] a=<seg_id> b=$byte_off` — Load `u8` or little-endian `i64` (`ConstDataInBounds` elides bounds check).
- **Multi-Way & Indirect Dispatch**:
  - `BrTable` (`0x5B`): `BrTable i64x1 a=$sel_i64_or_u8 b=<br_table_id>` — Dense switch over nested `Block`s using `br_table <id>`.
  - `CallIndirect` (`0x5C`): `CallIndirect <ret_lane> table=<table_id> idx=$idx_i64 b=<$arg0|none> c=<$arg1|none>` — Bounds-checked typed indirect call (traps exit `76` if OOB; precede with `CallArg` for 3–4 args).

---

## 5. OS Syscalls, Sockets, Epoll, Eventfd & Columnar Bridge (`v0.7`–`v0.8`, 24 Opcodes)

All kernel FDs `>= 3` are isolated inside a program-owned 1,024-entry atomic Virtual FD Table (`fd 0=stdin`, `fd 1=stdout`, `fd 2=stderr`).

- **Process & Stdio (`cap STDIO`)**:
  - `SysArgc` (`0x70`): `SysArgc i64x1 a=0 b=0` — User argument count (`argc - 1 >= 0`).
  - `SysArgv` (`0x71`): `SysArgv i64x1 a=$arg_idx b=<dst_slot> c=$dst_off d=$max_len` — Copies `argv[idx+1]` into `Owned` `U8` region; returns copied length or `-errno`.
  - `SysRead` (`0x73`): `SysRead i64x1 a=$fd b=<dst_slot> c=$dst_off d=$len` (`fd 0`: `STDIO`, file: `FS_READ`, sock/eventfd: `NET`).
  - `SysWrite` (`0x74`): `SysWrite i64x1 a=$fd b=<src_slot> c=$src_off d=$len` (`fd 1/2`: `STDIO`, file: `FS_WRITE`, sock/eventfd: `NET`; accepts `Owned` or `Leased` `U8`).
  - `SysClose` (`0x75`): `SysClose i64x1 a=$fd b=0` (`FS_READ|FS_WRITE|NET`; closes VFD `>= 3`).
  - `SysExit` (`0x78`): `SysExit i64x1 a=$code b=0` (`STDIO`; terminates immediately with exit code clamped `0..=63`).
- **Filesystem & Clock (`cap FS_READ`, `cap FS_WRITE`, `cap CLOCK`)**:
  - `SysOpenAt` (`0x72`): Preceded by `CallArg i64x1 a=$path_off b=$path_len c=$flags d=$mode`, then `SysOpenAt i64x1 a=$dirfd b=<path_slot>` (`dirfd=-100` `AT_FDCWD`, `O_RDONLY=0`, `O_CREAT|O_WRONLY|O_TRUNC=577`, `mode=420`).
  - `SysStat` (`0x76`): Preceded by `CallArg i64x1 a=$path_off b=$path_len c=$flags`, then `SysStat i64x1 a=$fd_or_dirfd b=<path_slot|none> c=<out_i64_slot> d=$out_off` (writes 8 `i64` fields: `[0]=size, [1]=mode, ...`).
  - `SysClockGettime` (`0x77`): `SysClockGettime i64x1 a=$clock_id b=0` (`CLOCK`; `0=REALTIME`, `1=MONOTONIC`; returns nanoseconds).
- **Networking, `epoll` & `eventfd` (`cap NET`)**:
  - `SysSocket` (`0x79`): `SysSocket i64x1 a=$domain b=$type c=$flags` (`AF_INET=2`, `AF_INET6=10`, `SOCK_STREAM=1`, `SOCK_DGRAM=2`, `SOCK_NONBLOCK=2048`).
  - `SysSetsockopt` (`0x7A`): `SysSetsockopt i64x1 a=$fd b=$opt c=$val` (`1=SO_REUSEADDR`, `2=TCP_NODELAY`, `3=SO_REUSEPORT`).
  - `SysBind` (`0x7B`): `SysBind i64x1 a=$fd b=<addr_slot> c=$off d=$len` (`sockaddr_in`=16B, `sockaddr_in6`=28B).
  - `SysListen` (`0x7C`): `SysListen i64x1 a=$fd b=$backlog`.
  - `SysAccept` (`0x7D`): `SysAccept i64x1 a=$fd b=<addr_slot|none> c=<$off|none> d=$flags`.
  - `SysConnect` (`0x7E`): `SysConnect i64x1 a=$fd b=<addr_slot> c=$off d=$len`.
  - `SysGetsockname` (`0x7F`): `SysGetsockname i64x1 a=$fd b=<addr_slot> c=$off d=$max_len`.
  - `SysSendTo` (`0x80`): Preceded by `CallArg i64x1 a=<addr_slot|none> b=<$addr_off|none> c=<$addr_len|none>`, then `SysSendTo i64x1 a=$fd b=<buf_slot> c=$buf_off d=$buf_len`.
  - `SysRecvFrom` (`0x81`): Preceded by `CallArg i64x1 a=<addr_slot|none> b=<$addr_off|none> c=<$addr_max|none>`, then `SysRecvFrom i64x1 a=$fd b=<buf_slot> c=$buf_off d=$buf_len`.
  - `SysEpollCreate` (`0x82`): `SysEpollCreate i64x1 a=$flags b=0`.
  - `SysEpollCtl` (`0x83`): Preceded by `CallArg i64x1 a=$events b=$token`, then `SysEpollCtl i64x1 a=$epfd b=$op c=$fd` (`op`: `1=ADD`, `2=DEL`, `3=MOD`; `events`: `1=EPOLLIN`, `4=EPOLLOUT`).
  - `SysEpollWait` (`0x84`): Preceded by `CallArg i64x1 a=$max_ev b=$timeout_ms`, then `SysEpollWait i64x1 a=$epfd b=<out_i64_slot> c=$out_off` (writes `[events, token]` pairs).
  - `SysEventfd` (`0x8B`): `SysEventfd i64x1 a=$initval b=$flags` (`EFD_NONBLOCK=2048`, `EFD_CLOEXEC=524288`; creates a Linux `eventfd2` VFD).
- **Columnar Region Bridge (`cap 0x0`, inside a pure Columnar Kernel `Func`)**:
  - `RegionColumn` (`0x6A`): `RegionColumn <f64x4|f64x8|maskx4|maskx8> fg=1 pol=simd a=<slot> b=<$len_i64|none>` — Zero-copy SIMD column view over a declared `F64`/`BoolMask` region.
  - `RegionColumnStore` (`0x6B`): `RegionColumnStore <f64x4|f64x8|maskx4|maskx8> fg=1 pol=simd a=<slot> b=<$len_i64|none> c=$vec` — In-place SIMD store into an `Owned` `F64`/`BoolMask` region.

---

## 6. Concurrency, Channels, `CAP_FFI` & Dual-Arch Targets (`v0.8`–`v1.0`, 13 Opcodes)

### 6.1 Bounded MPMC Channels (`cap TASK`, blocking ops also require `cap DIVERGE`)
- `ChanSend` (`0x85`): `ChanSend i64x1 a=<chan_slot> b=<$val_i64|src_region_slot>` (`0=ok`, `-32=EPIPE`; region transfers `Owned -> Moved`).
- `ChanTrySend` (`0x86`): `ChanTrySend i64x1 a=<chan_slot> b=<$val_i64|src_region_slot>` (`0=ok`, `-11=EAGAIN`, `-32=EPIPE`; non-blocking).
- `ChanRecv` (`0x87`): `ChanRecv i64x1 a=<chan_slot> b=<0|dst_region_slot>` (`1=got`, `0=closed`; scalar reads value via `ChanRecvVal`; region requires `dst_region_slot` in `Moved` state via `RegionDrop`, transitioning `Moved -> Owned`).
- `ChanTryRecv` (`0x88`): `ChanTryRecv i64x1 a=<chan_slot> b=<0|dst_region_slot>` (`1=got`, `0=closed`, `-11=EAGAIN`).
- `ChanRecvVal` (`0x89`): `ChanRecvVal i64x1 a=0 b=0` — Reads thread-private last received `I64` scalar payload.
- `ChanClose` (`0x8A`): `ChanClose i64x1 a=<chan_slot> b=0` — Idempotently closes channel and wakes waiters.
- `ChanBindEventfd` (`0x8C`): `ChanBindEventfd i64x1 a=<chan_slot> b=$evfd` (requires `cap TASK|NET`; binds `SysEventfd` VFD so `ChanSend`/`ChanTrySend`/`ChanClose` wakes `SysEpollWait`; `-1` unbinds).

### 6.2 Share-Nothing `1:1` Worker Tasks (`cap TASK|DIVERGE`)
Worker `Func`s MUST have `func_region_effect` touching NO `Input`/`Output` regions, NO `pre=leased`, and NO `pre=owned` on `min_len > 0` regions (use `slot=none` for pure workers). Workers may call `FfiBuf` and `FfiCall` ONLY for `RLFF` v2 imports explicitly marked `worker_safe=true` (`RUL-E064` otherwise); when `cap FFI` or `ET_DYN` shared-library mode is active, `TaskSpawn`/`TaskJoin` lower to `pthread_create`/`pthread_join` with genuine per-worker `libc` TLS.
- `TaskSpawn` (`0x8D`): `TaskSpawn i64x1 a=<worker_fid> b=<$arg0|none> c=<$arg1|none>` (precede with `CallArg` for 3–4 args; returns generation-tagged handle `i64` or `-11`).
- `TaskJoin` (`0x8E`): `TaskJoin i64x1 a=$handle b=0` — Joins worker, reclaims stack, returns worker `i64` result (`0` for `void`).
- `TaskSelf` (`0x8F`): `TaskSelf i64x1 a=0 b=0` (`cap TASK`; `0` on main thread, `> 0` on worker).
- `SysCpuCount` (`0x90`): `SysCpuCount i64x1 a=0 b=0` (`cap TASK`; available hardware threads `>= 1`).

### 6.3 Foreign Function Interface (`cap FFI`)
- `FfiBuf` (`0x91`): `FfiBuf i64x1 a=<slot> b=<ptr_ro|ptr_nul|ptr_mut> c=$off_i64 d=$len_i64`
  - `ptr_ro` / `ptr_nul` REQUIRE `RegionLease` on `<slot>` (`U8`) BEFORE `FfiBuf` and `RegionEndLease` AFTER `FfiCall`.
  - `ptr_nul` REQUIRES `len >= 1`, `region[off + len - 1] == 0`, and no interior NUL bytes.
  - `ptr_mut` REQUIRES `<slot>` (`U8` or `I64`, `Plain`/`Output`) to be `Owned` and NOT leased; never alias two `ptr_mut` or `ptr_ro`+`ptr_mut` on the same slot in one `FfiCall`.
  - C `NULL` sentinel (allowed for `ptr_ro`/`ptr_mut`, NOT `ptr_nul`): `off = -1`, `len = 0`.
- `FfiCall` (`0x92`): `FfiCall <i64x1|f64x1> a=<ffi_id> b=<$a0|none> c=<$a1|none> d=<$a2|none>` (use `i64x1` for `void` return, yielding `0`).
  - For 4–6 arguments, place `CallArg i64x1 proof=1 a=$a3 b=<$a4|none> c=<$a5|none>` IMMEDIATELY before `FfiCall` (`proof=1` is MANDATORY!).

### 6.4 Native Compilation Targets (`x86_64`, `aarch64`, `aarch64-macos`, & `x86_64-windows`)
- `x86_64` (`amd64`, `x86_64-linux`): `EM_X86_64 = 62`, AVX2 `YMM` + SSE2 `XMM`, `/lib64/ld-linux-x86-64.so.2`, `R_X86_64_GLOB_DAT`.
- `aarch64` (`arm64`, `aarch64-linux`): `EM_AARCH64 = 183`, 128-bit `NEON` `v*.2d`, 64 KiB `PT_LOAD` congruence, `ldar`/`stlr` MPMC ordering, `/lib/ld-linux-aarch64.so.1`, `R_AARCH64_GLOB_DAT`.
- `aarch64-macos` (`arm64-macos`, `aarch64-apple-darwin`, `macos-arm64`): `Mach-O 64` `CPU_TYPE_ARM64 = 0x0100000C` (`MH_EXECUTE` + `MH_DYLIB` `.dylib`), 16 KiB (`0x4000`) alignment, `/usr/lib/libSystem.B.dylib` (zero raw XNU `svc` syscalls, zero `x18` writes), `kqueue`/`kevent64` readiness lowering, and embedded pure-Rust ad-hoc SHA-256 `LC_CODE_SIGNATURE`.
- `x86_64-windows` (`win64`, `windows-x86_64`, `x86_64-pc-windows-msvc`, `x86_64-pc-windows-gnu`): `PE32+` `IMAGE_FILE_MACHINE_AMD64 = 0x8664` (`.exe` + `.dll`), strict `W^X` sections + ASLR `.reloc` (`HIGH_ENTROPY_VA | DYNAMIC_BASE | NX_COMPAT`), Microsoft Win64 ABI (hidden `sret` in `RCX` + `XMM6..XMM15` preservation on `.dll` exports, 32-byte shadow space on `FfiCall`), `WaitOnAddress` MPMC channels, and Winsock2/`WSAPoll` readiness lowering (zero raw Linux `syscall` instructions).
- Linux targets emit 100% static `ET_EXEC` when `ffi_meta` is empty and dynamic `ELF64` when `ffi` imports are declared; all 4 targets achieve 105/105 opcode parity with zero LLVM dependencies.

---

## 7. Modular Linking (`import` / `export` & `rul_link_modules`)

Multi-module programs split reusable functions, regions, and channels into separately verified `.rul`/`.rl` units (`verify_module`) and combine them deterministically via `rul link` or MCP `rul_link_modules`:

- **Directives** (in header section):
  - `export func <name> <local_fid>` / `import func <name> <local_fid>`
  - `export region <name> <local_slot>` / `import region <name> <local_slot>`
  - `export chan <name> <local_chan_slot>` / `import chan <name> <local_chan_slot>`
- **Imported stubs**: Imported functions still declare `proof <k> rule=func_sig` (and `func_region_effect` matching the exporter) in the importing module, but have NO `Func`..`End` body in the importer.
- **Ordering & Entry**: Order modules **library-first, entry-last**. When `entry` is omitted, the last module's final local `Func` is the 0-arity entry function; pass `entry: "<export_name>"` to select any exported 0-arity function.
- **Capability Ceiling (Zero Escalation)**: Every input module must satisfy `(module.cap & !final_cap) == 0`. Default `final_cap` is the entry module's `cap`; pass `cap: "STDIO|DIVERGE"` (or hex) to set an explicit ceiling.
- **Built-in Stdlib (17 Embedded Modules)**: Pass `stdlib: ["vec"]`, `["string"]`, `["str_buf"]`, `["hashmap"]`, `["io"]`, `["http"]`, `["sqlite"]`, `["sqlite_stmt"]`, `["group_by"]`, `["slab"]`, `["json_tape"]`, `["http_client"]`, `["ws_frame"]`, `["tls"]`, `["hex"]`, `["base64"]`, or `["sha256"]` to `rul_link_modules` to prepend embedded zero-new-opcode standard library modules automatically in memory (no repository checkout required). `stdlib/slab.rul` (`CAP_NONE`, zero loops, `Plain` `lo=0` regions) provides generational 64-bit `GenHandle` record management (`slab::{init,alloc,free,offset,live_count,get_u8,set_u8,get_i64,set_i64}`) composing directly with `.rul` `record` byte offsets; `stdlib/json_tape.rul` (`CAP_NONE`, bounded `LoopBound`) indexes RFC 8259 JSON into a flat 64-bit structural tape with $O(1)$ subtree-skip key/element lookup and UTF-16 surrogate-pair unescaping; `stdlib/http_client.rul` (`CAP_NONE`, 2-level bounded `LoopBound`, up to 64 MiB bodies with `httpc::set_max_body`) provides injection-safe HTTP/1.1 request/WebSocket-upgrade serialization and streaming `Transfer-Encoding: chunked` response parsing; `stdlib/ws_frame.rul` (`CAP_NONE`, 2-level bounded `LoopBound`, up to 64 MiB payloads with `ws::set_max_payload`) implements RFC 6455 WebSocket framing & 32-bit XOR masking; `stdlib/hex.rul`, `stdlib/base64.rul`, and `stdlib/sha256.rul` (`CAP_NONE`, 2-level bounded `LoopBound`, `Plain` `lo=0` regions) provide zero-syscall RFC 4648 Hex, Base64/Base64URL, and FIPS 180-4 SHA-256 / RFC 2104 HMAC-SHA256 codecs; `stdlib/sqlite_stmt.rul` (`CAP_FFI|DIVERGE`, `RLFF` v2 `worker_safe=true`, 1 MiB SQL / 64 MiB auto-growing result buffer) wraps parameterized SQLite3 statements; and `stdlib/tls.rul` (`CAP_FFI|DIVERGE`, `RLFF` v2 `worker_safe=true`) wraps OpenSSL 3 Memory BIOs (`libssl.so.3` + `libcrypto.so.3`, cross-mapped across Linux, macOS, and Windows). Query `rul_isa_reference(stdlib_module="<name>", include_source=false)` for ready-to-paste `.rul` caller import header templates.
- **Segmented group-by**. `stdlib/group_by.rul` (`CAP_NONE`) scans up to 1,000,000 rows per call. For `grp::group_by_i64` or `grp::group_by_f64`, sort key/value pairs by key, lease the two inputs, and provide five equally sized output regions for keys, counts, sums, minima and maxima. End the leases after the call. The return value is the number of groups written, or `-1` for unsorted keys, `-2` for insufficient capacity or `-3` for mismatched lengths or a NaN key. Discard outputs on error.
- **Zero-Token-Copy File-Path & `.rl` Binary Handoff (MCP)**: Large `.rul` projects and stdlib links (e.g., `vec` + `string` = `> 2,000` nodes / `> 160 KB` `.rul`) can waste thousands of JSON-RPC tokens if passed inline. Prefer file-path inputs (`rul_path` <= 16 MiB, `module_paths` up to `256` modules with 64 MiB aggregate cap, deterministic order `stdlib -> module_paths -> modules`) and `.rl` binary handoff:
  1. `rul_assemble_and_verify(rul_path: "app.rul", output_rl_path: "/tmp/app.rl", perf_hints: true, format: "json")` (or `rul_diagnose_and_repair_hint(rul_path: "app.rul")` — returns compact `line_snippet` context on parse/verify errors)
  2. `rul_link_modules(stdlib: [...], module_paths: ["lib.rul", "main.rul"], include_linked_rul: false, output_rl_path: "/tmp/app.rl")`
  3. `rul_lint_and_optimize(rul_path: "app.rul", output_rl_path: "/tmp/app.opt.rl", output_rul_path: "/tmp/app.compact.rul")` — sub-2 ms $O(N)$ static advisor covering `dup_const_pool`, `broken_branch_fusion`, `register_spill_pressure`, `scalar_byte_loop`, and `compact_rul_format`, with optional peephole optimization + Compact `.rul` (`emit_compact_rul: true`) rewrite
  4. `rul_test_differential(rl_path: "/tmp/app.rl", stdin_utf8: ..., args: ...)` (also accepts `rul_path`, `rul_source`, or `rl_hex <= 512 KiB`; strictly mutually exclusive — exactly one input source required)
  5. `rul_compile_standalone(rl_path: "/tmp/app.rl", output_path: "/tmp/app.elf")` (likewise `rul_trace`, `rul_autotune_schedule`, and `rul_decompile_and_inspect` accept `rul_path` XOR `rul_source` XOR `rl_path` XOR `rl_hex`, surfacing `RUL-E001..RUL-E013` on malformed `.rl` bytes).

---

## 8. Worked `.rul` Examples (Tiers A–E & Modular Linking)

### Example A (Tier A — Columnar SIMD): Sum `x > 5.0`
```rul
cap 0x0
arena 0 len=8 lane=f64x8
node $x = ArenaInput f64x8 fg=1 pol=simd tok=read(0,1) a=0 b=0
node $c = ConstF64 f64x1 fg=1 pol=simd const=5.0
node $m = CmpGt maskx8 fg=1 pol=simd a=$x b=$c
node $s = SelectZero f64x8 fg=1 pol=simd a=$m b=$x
node $r = ReduceSum f64x1 fg=1 pol=simd a=$s b=0
node $o = AssertContract f64x1 fg=1 pol=simd a=$r b=0
output $o
```

### Example B (Tier B — Structured Core): Sum Bytes in `u8:input`
```rul
cap 0x0
proof 1 rule=loop_bound target=0 lo=0 hi=1024 witness=0
proof 2 rule=region_decl target=0 lo=0 hi=1024 witness=u8:input
node $z = ConstI64 i64x1 const_i64=0
node $one = ConstI64 i64x1 const_i64=1
node $n = RegionLen i64x1 a=0 b=0
node $s0 = LocalSet i64x1 a=0 b=$z
node $s1 = LocalSet i64x1 a=1 b=$z
node $blk = Block i64x1 a=0 b=0
node $lp = Loop i64x1 proof=1 a=0 b=0
node $i = LocalGet i64x1 a=0 b=0
node $lt = CmpLt maskx1 a=$i b=$n
node $done = MaskNot maskx1 a=$lt b=0
node $exit = BrIf i64x1 a=$done b=1
node $b = RegionLoad u8x1 a=0 b=$i
node $bi = Cast i64x1 a=$b b=0
node $acc = LocalGet i64x1 a=1 b=0
node $acc2 = Add i64x1 a=$acc b=$bi
node $sa = LocalSet i64x1 a=1 b=$acc2
node $i2 = Add i64x1 a=$i b=$one
node $si = LocalSet i64x1 a=0 b=$i2
node $cont = Br i64x1 a=0 b=0
node $e1 = End i64x1 a=0 b=0
node $e2 = End i64x1 a=0 b=0
node $res = LocalGet i64x1 a=1 b=0
output $res
```

### Example C (Tier C — `BrTable` Dense Switch)
```rul
cap 0x0
proof 1 rule=region_decl target=0 lo=0 hi=16 witness=u8:input
br_table 0 default=2 targets=0,1
node $i0 = ConstI64 i64x1 const_i64=0
node $sel_u8 = RegionLoad u8x1 a=0 b=$i0
node $sel = Cast i64x1 a=$sel_u8 b=0
node $s_out = LocalSet i64x1 a=0 b=$i0
node $b_out = Block i64x1 a=0 b=0
node $b_def = Block i64x1 a=0 b=0
node $b_1 = Block i64x1 a=0 b=0
node $b_0 = Block i64x1 a=0 b=0
node $bt = BrTable i64x1 a=$sel b=0
node $e0 = End i64x1 a=0 b=0
node $v0 = ConstI64 i64x1 const_i64=10
node $sv0 = LocalSet i64x1 a=0 b=$v0
node $br0 = Br i64x1 a=2 b=0
node $e1 = End i64x1 a=0 b=0
node $v1 = ConstI64 i64x1 const_i64=20
node $sv1 = LocalSet i64x1 a=0 b=$v1
node $br1 = Br i64x1 a=1 b=0
node $edef = End i64x1 a=0 b=0
node $vd = ConstI64 i64x1 const_i64=99
node $svd = LocalSet i64x1 a=0 b=$vd
node $eout = End i64x1 a=0 b=0
node $res = LocalGet i64x1 a=0 b=0
output $res
```

### Example D (Tier D — `CAP_STDIO` CLI Arguments & `SysExit`)
```rul
cap STDIO
proof 1 rule=region_decl target=0 lo=0 hi=64 witness=u8:plain
node $n64 = ConstI64 i64x1 const_i64=64
node $z = ConstI64 i64x1 const_i64=0
node $fd1 = ConstI64 i64x1 const_i64=1
node $rn = RegionNew u8x1 a=0 b=$n64
node $len = SysArgv i64x1 a=$z b=0 c=$z d=$n64
node $w = SysWrite i64x1 a=$fd1 b=0 c=$z d=$len
node $ex = SysExit i64x1 a=$z b=0
output $z
```

### Example E (Tier E — `CAP_FFI` `libcrypto.so.3` `SHA256`)
```rul
cap FFI
ffi 0 lib="libcrypto.so.3" sym="SHA256" params=ptr_ro,i64,ptr_mut ret=void
proof 1 rule=region_decl target=0 lo=0 hi=1024 witness=u8:input
proof 2 rule=region_decl target=1 lo=32 hi=32 witness=u8:output
node $z = ConstI64 i64x1 const_i64=0
node $n32 = ConstI64 i64x1 const_i64=32
node $len = RegionLen i64x1 a=0 b=0
node $l0 = RegionLease u8x1 a=0 b=0
node $bin = FfiBuf i64x1 a=0 b=ptr_ro c=$z d=$len
node $bout = FfiBuf i64x1 a=1 b=ptr_mut c=$z d=$n32
node $rc = FfiCall i64x1 a=0 b=$bin c=$len d=$bout
node $u0 = RegionEndLease u8x1 a=0 b=0
output $rc
```

### Example F (Modular Linking — Entry Module Importing `math::add1`)
Library module (`modules[0]`):
```rul
cap NONE
export func math::add1 0
proof 1 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 2 rule=func_region_effect func=0 slot=none pre=owned post=owned
node $f0 = Func i64x1 a=0 b=0
node $x = LocalGet i64x1 a=0 b=0
node $one = ConstI64 i64x1 const_i64=1
node $y = Add i64x1 a=$x b=$one
node $e0 = End i64x1 a=$y b=1
output $f0
```
Entry module (`modules[1]`):
```rul
cap NONE
import func math::add1 0
export func app::main 1
proof 1 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 2 rule=func_sig target=1 lo=0 hi=0 witness=i64
proof 3 rule=func_region_effect func=0 slot=none pre=owned post=owned
proof 4 rule=func_region_effect func=1 slot=none pre=owned post=owned
node $f1 = Func i64x1 a=1 b=0
node $c = ConstI64 i64x1 const_i64=41
node $r = Call i64x1 a=0 b=$c c=none
node $e1 = End i64x1 a=$r b=1
output $f1
```
Link with `rul_link_modules` (`modules: [lib, entry], entry: "app::main"`) to produce a verified executable returning `42`.

### Example G (`v1.1` Section 5d `RLFX` v1 — C-ABI Shared Library `.so` + `.h`)
```rul
cap NONE
c_export 0 func=0 sym="rul_scale_sum" params=buf_ro(0),buf_mut(1),i64 ret=i64
proof 1 rule=region_decl target=0 lo=0 hi=4096 witness=i64:plain
proof 2 rule=region_decl target=1 lo=0 hi=4096 witness=i64:plain
proof 3 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 4 rule=func_region_effect func=0 slot=0 pre=leased post=leased
proof 5 rule=func_region_effect func=0 slot=1 pre=owned post=owned
```
Build with `rul check --shared lib.rul`, `rul link --shared stdlib/vec.rul lib.rul -o build/lib.rl`, and `rul build --shared --header build/lib.h -o build/libdemo.so build/lib.rl` (or MCP `rul_link_modules(shared: true)` + `rul_compile_standalone(shared: true, header_path: "...")`). Every exported function returns `rul_abi_result_t { int32_t status; uint32_t reserved; uint64_t bits; }` where `0` = OK, `-1..-4` = fail-closed C-ABI slice validation error, and `70..76` = fail-closed Rul ISA trap isolated at the landing pad (zero host-process termination).

### Example H (Compact `.rul` Shorthand — Multi-Func with Auto-Layout `data seg` & Batched Effects)
```rul
cap NONE
default fg=1 pol=simd
export func app::sum3 0
export func app::main 1
proof 1 rule=region_decl target=0 lo=0 hi=64 witness=u8:plain
proof 2 rule=region_decl target=1 lo=0 hi=64 witness=u8:plain
proof 3 rule=func_sig target=app::sum3 lo=3 hi=i64,i64,i64 witness=i64
proof 4 rule=func_sig target=app::main lo=0 hi=0 witness=i64
func_region_effect func=app::sum3 slots=0..=1 pre=owned post=owned
func_region_effect func=app::main slots=0,1 pre=owned post=owned
data seg 0 {
  K_TAG = "RUL"
  K_CRLF = hex "0d0a"
}

Func app::sum3
local %a = 0
local %b = 1
local %c = 2
$ab = Add %a %b
$res = Add $ab %c
End $res

$entry = Func app::main
RegionNew u8x1 0 16
$v10 = Cast u8x1 10
RegionStore u8x1 0 0 $v10
$b0 = RegionLoad u8x1 0 0
$b0i = Cast $b0
$sum = Call app::sum3($b0i, K_TAG.len, K_CRLF.off)
End $sum
output $entry
```

