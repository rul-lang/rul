# Rul (.rl) Technical Roadmap

This document defines the engineering roadmap for **Rul (`.rl`)**, tracking what has already shipped (`v0.1.0` through `v0.4.0`) and the six program-driven milestones (`v0.5` through `v1.0`) taking Rul from a verified columnar compute engine to a Turing-complete systems programming language designed to replace Rust and Go for AI-generated services and CLIs.

---

## 1. Foundation Shipped (`v0.1` to `v0.4` — Columnar & Vector Compute Core)

Traditional languages like C, Go, and Rust were designed around human text files (`fn main() { ... }`), requiring multi-second lexing, parsing, constraint-solving borrow checks, and 100+ heuristic LLVM passes.

Rul replaces text source files with a flat array of 16-byte binary instruction frames (`.rl`), where each instruction carries its **operation**, **hardware schedule hint**, and **safety witness** up front:
- **`v0.1.0` (Initial Binary Core)**: 64-byte `RulHeader`, 16-byte `NodeFrame`, single-pass `O(N)` verifier, 3-tier execution engine, and direct Linux `x86_64` `ELF64` native compiler.
- **`v0.2.0` (Standalone Toolchain & MCP)**: Standalone `rul` CLI (`new`, `check`, `build`, `run`, `autotune`, `inspect`, `decompile`), lossless `.rls` symbolic assembler, `rul-mcp` server, content-addressed intrinsics (`rul-cas`), and C-compatible embedding pods (`rul-ffi`).
- **`v0.3.0` (White-Box Tracer & Verifier Hardening)**: Expanded ISA, node-by-node white-box execution tracer (`rul trace`), and IEEE-754 edge-case verification.
- **`v0.4.0` + `P0/P1/P1b` (30-Opcode ISA, `YMM` Register Allocator & AVX2 Vector Math)**: Linear-scan `ymm2..ymm13` register allocator + `ymm14/ymm15` reduction accumulators, explicit single-rounded `Opcode::Fma (0x27)`, 256-bit AVX2 vectorized `Ln`/`Exp`, multi-reduction scalar DAGs, and hardened slice/gather bounds (`~5.8 ns/node` verification, `~6.4–10.1 us` native compilation, `51.53 GB/s` effective columnar throughput, `3.33x` faster than hand-written C/Rust 8-accumulator Horner-50).

---

## 2. Architectural Principles for `v0.5`–`v1.0` (Turing-Complete Systems Language)

To break the traditional compiler triangle (**Memory Safe · C-Level Execution Speed · Microsecond Compilation**) while achieving full Turing-completeness without bloating the core compiler:

1. **Termination as a Capability Policy (`CAP_DIVERGE = 0x08`), Not a Hardwired Cage**:
   - **Without `CAP_DIVERGE` (`0x00` Sandbox Mode)**: Every loop must carry a verified `LoopBound` witness and recursive function calls are rejected at load time. AI plugins, UDFs, and sandboxed filters are mathematically guaranteed to halt.
   - **With `CAP_DIVERGE` (`0x08` Systems/Daemon Mode)**: Unbounded structured loops and general recursion are permitted, enabling Turing-complete interpreters, parsers, and long-lived network servers. Recursion stays fail-closed through two limits defined by the ISA rather than by the host: a call-depth limit (`MAX_CALL_DEPTH`) and a stack budget counted in frame units (`MAX_STACK_UNITS`). Compiled binaries run on a stack they map themselves, so the outcome never depends on `ulimit -s` and is identical in `Tier 0` and AOT.
2. **WASM-Style Structured Control Flow + Typed Locals + Witness Signatures in `O(N)`**:
   - Instead of inventing ad-hoc graph-sealing rules for branches, loops, and functions separately, Rul uses a single push/pop control stack (`Block`, `Loop`, `If`, `Else`, `End`, `Br`, `BrIf`, `Func`, `Return`) paired with definitely-initialized typed scalar locals (`LocalGet`/`LocalSet`) and sidecar witness signatures (`BlockSig` / `FuncSig`) carrying return types and `AffineToken` ownership states. Validation remains a single forward `O(N)` pass with unlimited nesting depth.
   - Function signatures are resolved by function id from one pre-scan of the proof table, so the number of functions is not tied to the 8-bit `proof_idx`. Node operands inside a function are relative to its `Func` node, so 16-bit operand packing limits one function (65,535 nodes) instead of the whole program, and function bodies are position-independent for later linking.
3. **Runtime Bounds Checks by Default, Static Proofs to Elide Checks**:
   - Regions are declared up front (`RegionDecl`: slot, element type, minimum and maximum length), so the verifier checks every region access against a declaration in `O(1)` with no flow-sensitive liveness analysis.
   - Dynamic indexed memory accesses (`RegionLoad` / `RegionStore`) emit a fast unsigned bounds check (`cmp + jae`, ~1–3% overhead, identical to Rust) by default when `proof_idx == 0`, and elide the runtime check when a `RegionIndexInBounds` witness certifies an index the verifier can bound in `O(1)`: a constant or constant-masked index below the region's declared minimum length. Wider proof classes are added only when they can be checked the same way.
4. **Dual-Track Execution Equivalence (`Tier 0 == AOT` for General Code, `Tier 1/2` for Columnar SIMD)**:
   - General-purpose control flow, growable heap regions, syscalls, and concurrency target **`Tier 0` (Reference Oracle) == `ELF64` AOT**.
   - `Tier 1` (vector stencils) and `Tier 2` (L1-cache tile fuser + `ArenaZoneMap`) remain dedicated high-throughput accelerators for columnar subgraphs and fail closed with an explicit error on non-columnar constructs.
   - The two tracks meet in Milestone 3, where a region can be viewed as an arena so that structured programs call columnar kernels.
5. **Library Over ISA Bloat**:
   - Data structures and text routines (`Vec`, `String`, `utf8_validate`, `HashMap`, JSON parsing) are implemented as standard library modules in Rul rather than dedicated compiler opcodes.
6. **Static Resource Bounds in Sandbox Mode**:
   - Without `CAP_DIVERGE`, everything a program can consume is bounded before it runs: iterations by `LoopBound` witnesses, call depth by the acyclic call graph, stack by the frame-unit budget, and heap by the sum of declared region maxima. The verifier reports these bounds so a host can admit or reject a program without executing it.
7. **Speed From Schedules and Single-Pass Register Allocation, Not Optimization Passes**:
   - Columnar code already gets its speed from AI-provided schedule hints and a linear-scan `YMM` allocator. Structured scalar code follows the same rule: one forward linear-scan pass assigns SSA values and hot locals to general-purpose and `XMM` registers. Every milestone that adds a code path also states a measured performance gate for it.

---

## 3. Program-Driven Roadmap to `v1.0` (7–9 Months)

Every milestone is defined by **concrete runnable programs passing `Tier 0 == ELF64 AOT`**, not merely a checklist of opcodes:

### Milestone 1 (`v0.5` — Weeks 1–8): Turing-Complete Core (`TC Core`)
- **Scope**:
  - **`v0-5-tc-core-1` (Structured Control Flow & `CAP_DIVERGE`) — implemented**: `ConstI64`, definitely-initialized scalar locals (`LocalGet`, `LocalSet`), structured control stack (`Block`, `Loop`, `If`, `Else`, `End`, `Br`, `BrIf`), `BlockSig`/`LoopBound` proofs, and `CAP_DIVERGE` (`0x08`) termination policy across `.rl`, `.rls`, `O(N)` Verifier, `Tier 0`, and `x86_64` `ELF64` AOT (40-opcode ISA).
  - **`v0-5-tc-core-2` (`I64`/`U8` Arithmetic, Declared Regions & Byte I/O) — implemented**: Scalar `I64`/`U8` operations (`Cast`, wrapping `Add`/`Sub`/`Mul`, checked `Div`/`Rem`, bitwise `BitAnd`/`BitOr`/`BitXor`/`Shl`/`ShrU`/`ShrS`, `CmpLtU`, `MaskNot`), statically declared growable regions (`RegionDecl` proofs with `RegionNew`, `RegionGrow`, `RegionLen`, `RegionLoad`, `RegionStore`, `RegionFree` backed by `SYS_mmap`/`SYS_mremap`), one declared byte input region and one byte output region (program input and output without any syscall opcode), typed scalar output, and runtime bounds checks (elided by `RegionIndexInBounds` proofs).
  - **`v0-5-tc-core-3` (Function Table & Recursion) — implemented**: `Func`..`End` scopes with `FuncSig` resolved by function id, function-relative operands, `Call`/`CallArg`/`Return`, `CAP_DIVERGE`-gated recursion, deterministic host-independent guards (`MAX_CALL_DEPTH = 4096` and `MAX_STACK_UNITS = 1 << 20`, fail-closed with exit `75` in `Tier 0` and `ELF64` AOT), and all five `v0.5` exit programs (Brainf\*ck interpreter, recursive `fib`, in-place `quicksort`, prime `sieve`, and `sha256`) passing `Tier 0 == ELF64 AOT`.
  - **`v0-5-tc-core-4` (Scalar Register Allocation & Performance Gate) — implemented**: Single-pass linear-scan allocation of SSA scalars and hot locals to 10 GPRs (`rdi`/`rsi`/`rdx`/`rcx` caller-saved, `rbx`/`r12`/`r13`/`r8`/`r9`/`r10` callee-saved) and 14 `XMM` registers (`xmm2..=xmm15`) in the structured `x86_64` `ELF64` AOT path, spilling to reused frame slots strictly within the ISA frame-unit budget (`<= 8 * func_frame_units(f)` bytes), with `O(N)` codegen at `~32 ns/node` (`189.6 us` for 6,000 nodes, `1.93 ms` for 60,000 nodes, `10.19x` ratio). All five `v0.5` exit benchmarks under `perf/v0_5_exit/` match `rustc -O` stdout byte-for-byte and pass the `<= 2.0x` wall-time gate (`fib`: `1.98x`, `quicksort`: `1.46x`, `sieve`: `1.13x`, `sha256`: `1.66x`, `brainfuck`: `1.57x`).
- **Exit Programs (`Tier 0 == ELF64 AOT`)**:
  - **A complete Brainf\*ck interpreter written in Rul** (executable proof of Turing-completeness), recursive `fib`, in-place `quicksort`, prime `sieve`, and `sha256`.
- **Performance Gate — passed**: Each exit program runs within `2x` the wall time of an equivalent `rustc -O` program given the same runtime-opaque inputs (`1.13x`–`1.98x`).

### Milestone 2 (`v0.6` — Weeks 9–15): Ownership Across Joins, Linking & Rul Standard Library — implemented
- **Scope**:
  - **`v0-6-ownership-1` (Multi-Arena `AffineToken` Joins, Region Typestate & Sandbox Static Cost) — implemented**:
    - Replaced per-join full-arena cloning with **`ArenaVersionTrie`** (persistent canonical binary trie of height `H <= 16` with straight-line write-combining), achieving `O(N + A)` multi-arena `AffineToken` verification and `O(1)` root-ID equality joins across `If`/`Else`/`End`/`Loop` boundaries.
    - Added **statically named, typestate-tracked regions** (`Owned`/`Leased`/`Moved` tracked in 64-bit bitmasks and joined by `O(1)` equality; loop bodies must preserve entry typestate), zero-cost `RegionLease` (`0x66`) / `RegionEndLease` (`0x67`), `RegionMove` (`0x68`), `RegionDrop` (`0x69`), and per-function frame-rule `FuncRegionEffect` (`ProofRuleKind = 8`, including `pre=leased` exact-match read-lease contracts).
    - Added `StaticCostSummary` (`worst_case_steps`, `max_call_depth`, `max_stack_units`, `max_stack_bytes`, `max_region_bytes`) for `CAP_NONE` sandbox programs and structured `rul check --json`.
  - **`v0-6-data-dispatch-2` (Constant Data Section, Dense `BrTable` & Typed `CallIndirect`) — implemented**:
    - Added Section 5a (`const_data`, up to `8 MiB`, `RulHeader[40..44]`, `PF_R` ELF64 segment) and domain-separated 64-bit FNV-1a hashing (preserving `v0.5.0` binary/hash compatibility when empty) plus `RulCasStore` hash-collision rejection.
    - Added `ConstDataLen` (`0x08`), `ConstDataLoad` (`0x09`), `BrTable` (`0x5B`, inline PC-relative jump table), `CallIndirect` (`0x5C`, fail-closed exit `76` on out-of-range table index), and `ProofRuleKind` `9..=12` (`ConstDataSeg`, `ConstDataInBounds`, `BrTableSpec`, `CallTable`), completing the 68-opcode `v0.6` ISA.
  - **`v0-6-linker-3` (Module Export/Import Metadata & Verified `rul link`) — implemented**:
    - Added Section 5b (`link_meta`, canonical `RLMK` v1 binary symbol table, `RulHeader[44..48]`, lossless `.rls` `export`/`import` directives), separate module verification (`verify_module` vs fail-closed `UnresolvedImport` in `verify_program`), and `link_modules` / `rul link` enforcing zero silent capability escalation, exact `FuncSig`/`FuncRegionContract`/`RegionDecl` agreement, deduplicated node-proof `<= 255` relocation, and deterministic min-heap Kahn topological ordering.
  - **`v0-6-stdlib-exit-4` (Region-Backed Stdlib, Three Linked Exit Programs & Performance Gate) — implemented**:
    - Added `CAP_NONE` sandbox-compatible Rul standard library modules with **zero new opcodes** over declared region bounds (`std.io.in <= 128 MiB`, `std.io.out <= 256 MiB`): `stdlib/vec.rls` (multi-instance descriptor-backed `I64`/`U8` `Vec` up to `32 MiB`/`16 MiB` backing storage with `BrTable` tagged-enum dispatch and bulk append), `stdlib/string.rls` (RFC 3629 `str::utf8_validate` with `const_data` lookup table + `BrTable`, `str::eq_span`, 4x-unrolled `str::find_substr`, `str::parse_i64`, `str::fmt_i64` with `std.io.in` `Leased -> Leased` and chunked `256 x 999,999` loops covering `128 MiB` inputs), and `stdlib/hashmap.rls` (64-bit FNV-1a open-addressing power-of-two SoA `HashMap` up to `33,554,432` slots / `23.48M` live keys and `128 MiB` compacted key arena with tombstones, key compaction on rehash/churn via `RegionDrop`+`RegionMove`, chunked loops, and `std.io.in` `Leased -> Leased`).
    - Shipped three separately verified, `rul link`-assembled exit programs under `perf/v0_6_exit/` matching safe-Rust `rustc -O` references byte-for-byte across `Tier 0 == ELF64 AOT == rustc -O` within their declared region bounds (and shared `MAX_JSON_DEPTH = 128` for `json_parser`): zero-GC RFC 8259 `json_parser`, FNV-1a `kv_store`, and buffer-level `wc_grep`.
- **Exit Programs (`Tier 0 == ELF64 AOT == rustc -O`)**: Zero-GC JSON parser, in-memory key-value store, and buffer-level `wc`/`grep`, each linked from separately verified modules.
- **Performance Gate — passed**: All three linked exit programs run within `<= 2.0x` of `rustc -O` (`json_parser`: `1.69x`, `kv_store`: `1.55x`, `wc_grep`: `1.67x` on reference `x86_64` host; exact wall-time ratios vary with CPU frequency/load), while `verify_module`, `link_modules`, and `ELF64` AOT codegen scale linearly `O(N)` (`stress_60k` vs `stress_6k`: `10.01x` verify, `10.48x` link, `10.43x` AOT codegen `<= 15.0x`; `31.17 ns/node` `<= 50 ns/node` on `stress_60k` at load ~9.4).

### Milestone 3 (`v0.7` — Weeks 16–19): Capability-Gated Linux Systems I/O & Columnar Bridge — implemented
- **Scope**:
  - **`v0-7-fs-clock-args-1` (Fine-Grained OS Capabilities, Process Arguments, `SysExit` & FS/Clock Syscalls) — implemented**:
    - Added fine-grained `CapabilityMask` bits (`CAP_FS_READ = 0x10`, `CAP_FS_WRITE = 0x20`, `CAP_NET = 0x40`, `CAP_CLOCK = 0x80`, `CAP_STDIO = 0x100`), 9 region-safe syscalls (`SysArgc = 0x70`, `SysArgv = 0x71`, `SysOpenAt = 0x72`, `SysRead = 0x73`, `SysWrite = 0x74`, `SysClose = 0x75`, `SysStat = 0x76`, `SysClockGettime = 0x77`, `SysExit = 0x78` clamped to `0..=63` disjoint from runtime trap codes `70..=76`), `r15` 4-tier sizing (`0`/`4096`/`8192`/`16384` bytes), program-owned 1024-entry Virtual FD Table (`[r15 + 8192..16384)`), Stage 8 linker relocation, and `rul run [--tier0 | --diff-ro] [file] [-- <args...>]`.
  - **`v0-7-net-epoll-2` (IPv4/IPv6 TCP/UDP Sockets & Portable `epoll` Multiplexing) — implemented**:
    - Added 12 `CAP_NET`-gated networking & readiness-multiplexing opcodes (`SysSocket = 0x79`, `SysSetsockopt = 0x7A`, `SysBind = 0x7B`, `SysListen = 0x7C`, `SysAccept = 0x7D`, `SysConnect = 0x7E`, `SysGetsockname = 0x7F`, `SysSendTo = 0x80`, `SysRecvFrom = 0x81`, `SysEpollCreate = 0x82`, `SysEpollCtl = 0x83`, `SysEpollWait = 0x84`) with `MSG_NOSIGNAL`, non-blocking `EINPROGRESS`, `SOCK_CLOEXEC`/`EPOLL_CLOEXEC`, portable `[events_mask, user_token]` `I64` pairs, and full `Tier 0 == ELF64 AOT` parity.
  - **`v0-7-columnar-bridge-3` (Region-as-Arena Columnar AVX2 SIMD Bridge) — implemented**:
    - Added `RegionColumn = 0x6A` and `RegionColumnStore = 0x6B` completing the 91-opcode `v0.7` ISA, enabling pure Columnar Kernel `Func`s compiled directly to the 256-bit AVX2 `YMM` + SSE2 scalar-tail path (`AotCompileReport.avx2_vectorized == true`) with canonical 8-lane `acc[k & 7]` `ReduceSum` bit-for-bit `Tier 0 == ELF64 AOT` parity, `columnar_func_frame_units` stack-budget accounting, and Stage 8 linker slot relocation.
  - **`v0-7-cli-csv-exit-4` (Standalone Native `cat`, `wc`, `grep`, Columnar SIMD `csv_agg` & Performance Gate) — implemented**:
    - Added `stdlib/io.rls` (`cap 0x108`, zero new opcodes) and four separately verified, `rul link`-assembled Linux CLI exit programs under `perf/v0_7_exit/` linked at least-privilege `CapabilityMask = 0x118` (`CAP_STDIO | CAP_FS_READ | CAP_DIVERGE`): `cat`, `wc`, `grep` (`-F` fixed-substring with 64 KiB buffered stdout and `> 64 KiB` multi-chunk line carry), and `csv_agg` invoking pure `cap 0x0` AVX2 `perf/v0_7_exit/csv_kernel.rls`, verified across independent specs, `rul run --diff-ro`, and safe `std`-only `rustc -O` references.
- **Exit Programs (`Tier 0 == ELF64 AOT == rustc -O`)**: Standalone native `cat`, `wc`, and `grep` CLI binaries, plus `csv_agg` invoking Rul's linked AVX2 columnar SIMD engine (`csv_kernel`).
- **Performance Gate — passed**: All four exit programs run within `<= 2.0x` of `rustc -O` (`cat`: `0.96x`–`1.08x`, `wc`: `1.06x`, `grep`: `0.78x`–`0.82x`, `csv_agg`: `1.06x`–`1.14x` on reference `x86_64` host), the bridged `RegionColumn` AVX2 kernel runs at `0.47x`–`0.52x` (`<= 1.15x`) of the standalone `.rl` AVX2 binary over `8M` `f64` elements (`128 MiB`), and `verify_module`, `link_modules`, and `ELF64` AOT codegen scale linearly `O(N)` (`stress_60k` vs `stress_6k`: `10.38x` verify, `10.37x` link, `10.49x` AOT codegen `<= 15.0x`; `45.03 ns/node <= 50 ns/node` on `stress_60k`).

### Milestone 4 (`v0.8` — Weeks 20–27): Thread-Per-Core Concurrency & Network Servers — implemented
- **Scope**:
  - **`v0-8-chan-ownership-1` (`CAP_TASK`, `ChanDecl`, `LinkSymbolKind::Chan` & Bounded MPMC Scalar/Region Channels) — implemented**:
    - Added `CAP_TASK = 0x200`, `ProofRuleKind::ChanDecl = 13`, `LinkSymbolKind::Chan = 2` (`export chan` / `import chan`), and 6 bounded MPMC channel opcodes (`ChanSend = 0x85`, `ChanTrySend = 0x86`, `ChanRecv = 0x87`, `ChanTryRecv = 0x88`, `ChanRecvVal = 0x89`, `ChanClose = 0x8A`) transferring linear `Region` ownership (`Owned -> Moved` / `Moved -> Owned`) with zero copies and zero data races across `Tier 0 == ELF64 AOT`.
  - **`v0-8-task-epoll-2` (`SysEventfd`, `ChanBindEventfd` & Share-Nothing 1:1 Worker Tasks) — implemented**:
    - Added 6 opcodes completing the 103-opcode `v0.8` ISA (`SysEventfd = 0x8B`, `ChanBindEventfd = 0x8C`, `TaskSpawn = 0x8D`, `TaskJoin = 0x8E`, `TaskSelf = 0x8F`, `SysCpuCount = 0x90`), transitive $O(1)$ share-nothing region isolation on `TaskSpawn`, per-thread `r15` + shared concurrency/VFD tables, `SO_REUSEPORT` multi-core listeners, and `eventfd`-backed channel-to-`epoll` wakeups across `Tier 0 == ELF64 AOT`.
  - **`v0-8-net-http-stdlib-3` (Zero-New-Opcode HTTP/1.1 Parser, Formatter, Shard Envelope & Worker-Private KV Stdlib) — implemented**:
    - Added `stdlib/http.rls` (`cap NONE = 0x0`, zero new opcodes, 16 `RegionRole::Plain` `min_len == 0` regions, 19 exported `http::*` functions) delivering streaming HTTP/1.1 parsing (`400`/`404`/`405`/`413`, pipelining, partial TCP segments), canonical wire formatting, 64-bit FNV-1a key sharding, zero-copy `Region(U8)` shard envelope codecs, and lock-free worker-private KV storage with automatic compaction.
  - **`v0-8-http-kv-exit-4` (Standalone Thread-Per-Core HTTP/1.1 KV Server, Go/Axum Benchmark Gate & `v0.8` Spec) — implemented**:
    - Shipped `perf/v0_8_exit/http_kv_server.rls` (linked with `stdlib/{io,http}.rls` at least-privilege `CapabilityMask = 0x348` = `CAP_TASK | CAP_STDIO | CAP_NET | CAP_DIVERGE`) paired with zero-dependency safe-Rust reference `perf/v0_8_exit/http_kv_server.rs`, passing byte-for-byte `Tier 0 == ELF64 AOT == rustc -O` triple-equivalence on `W = 4` workers (global cross-worker KV linearizability, binary/`32 KiB` `EPOLLOUT`, pipelined batches, split 7-byte segments, `Connection: close`, `400`/`404`/`405`/`413`, and clean `POST /shutdown` -> `TaskJoin` -> `SysExit(0)`).
    - Added isolated benchmark targets `perf/v0_8_bench/go_net_http/` (Go `net/http`) and `perf/v0_8_bench/rust_axum/` (standalone `[workspace]` `axum` + `tokio`, keeping root `Cargo.toml` 100% zero-dependency), plus shared out-of-line runtime stubs and TLS scratch reuse in `src/aot.rs`.
- **Exit Programs (`Tier 0 == ELF64 AOT == rustc -O`)**: Standalone **HTTP/1.1 Key-Value Server** (`perf/v0_8_exit/http_kv_server.rls`, `63,152 B` `ELF64`, `807.50 us` AOT codegen) benchmarked head-to-head against Go (`net/http`) and Rust (`axum`).
- **Performance & Scaling Gate — passed**: On a 4-worker loopback HTTP/1.1 `keep-alive` KV workload (`64` connections, `120,000` mixed `50% GET / 40% PUT / 10% DELETE` across `4,096` keys, 64B values, median of 5 runs), Rul's `63,152 B` (`<= 64 KiB`) standalone `ELF64` binary compiled in **`807.50 us`** (`< 1.0 ms`) achieves **`109,823.6 RPS`** (`p50 = 402.8 us`, `p99 = 2,415.9 us`) vs Go `net/http` `38,701.9 RPS` (`2.84x` RPS `>= 0.85x`, `0.19x` p99 `<= 1.50x`, `8.88 MB` binary) and Rust `axum` `47,648.6 RPS` (`2.30x` RPS `>= 0.85x`, `0.34x` p99 `<= 1.50x`, `1.49 MB` binary; alternate run: `85,812.8 RPS`, `1.32x` Go / `1.42x` Axum, `p99` `0.71x` / `0.63x`). `verify_module`, `link_modules`, and `ELF64` AOT codegen scale linearly `O(N)` (`stress_60k` vs `stress_6k`: `10.09x` verify, `10.65x` link, `9.88x` AOT codegen `<= 15.0x`; `41.33 ns/node <= 50.0 ns/node` on `stress_60k`).

### Milestone 5 (`v0.9` — Weeks 28–31): C ABI Ecosystem FFI & AI Synthesis (`pass@1`) — implemented
- **Scope**:
  - **`v0-9-ffi-format-verifier-1` (`CAP_FFI`, Section 5c `RLFF` v1, `FfiBuf`/`FfiCall`, Verifier & Linker) — implemented**:
    - Added `CAP_FFI = 0x400`, Section 5c (`ffi_meta`, `RLFF` v1, `RulHeader[48..52]`, up to `2 MiB`), `FfiBuf = 0x91` (`PtrRo`/`PtrNul`/`PtrMut` with `off=-1, len=0` C `NULL` sentinel), and `FfiCall = 0x92` (`CallArg proof=1` for 4–6 args), completing the 105-opcode `v0.9` ISA with $O(N)$ non-escaping/epoch/aliasing/worker-isolation verification and linker SONAME/import deduplication (`src/v09_ffi_format_tests.rs`).
  - **`v0-9-ffi-aot-tier0-2` (Zero-LLVM Dynamic `ELF64` AOT Backend & Zero-Unsafe Out-of-Process `Tier 0` FFI Bridge) — implemented**:
    - Added dynamic `ELF64` emission (`PT_PHDR`, `PT_INTERP`, `PT_DYNAMIC`, `DT_NEEDED`, `.dynsym`, `.dynstr`, `.rela.dyn` `R_X86_64_GLOB_DAT`, preserving 100% static `ET_EXEC` when `ffi_meta` is empty) and persistent out-of-process `Tier 0` worker FFI bridge verified across `libc.so.6`, `libm.so.6`, `libcrypto.so.3` (`SHA256`), and `libsqlite3.so.0` (`src/v09_ffi_aot_tier0_tests.rs`).
  - **`v0-9-json-repair-diagnostics-3` (Structured JSON Verifier Diagnostics, `RUL-E*` Repair Hints & MCP Loop) — implemented**:
    - Added exhaustive `RUL-E001..RUL-E088` structured JSON diagnostics (`src/diagnostics.rs`) with `repair_hint` and `example_fix` across `rul check [--module] --json`, `rul link --json`, and MCP `rul_diagnose_and_repair_hint` (`src/v09_diagnostics_tests.rs`, `tests/cli_diagnostics_v09.rs`).
  - **`v0-9-sqlite-rul50-exit-4` (`CAP_FFI` `SQLite` + `SHA-256` HTTP Service, `Rul-50` LLM Synthesis Benchmark & `v0.9` Spec) — implemented**:
    - Shipped reusable `stdlib/sqlite.rls` (`cap FFI|DIVERGE = 0x408`, zero new opcodes, `sqlite3_busy_timeout(db, 5000)`) and standalone persistent HTTP/1.1 + `SQLite` + OpenSSL `SHA-256` ledger service `perf/v0_9_exit/sqlite_service.rls` linked with `stdlib/{io,http,sqlite}.rls` under least-privilege `CapabilityMask = 0x548` (`CAP_FFI | CAP_STDIO | CAP_NET | CAP_DIVERGE` — zero `CAP_FS_READ`, zero `CAP_FS_WRITE`, zero `CAP_CLOCK`; `6,957` nodes, `61,768 B` dynamic `ELF64`, 32-slot concurrent `epoll` table), verified byte-for-byte across `Tier 0 == ELF64 AOT == safe-Rust reference` (`perf/v0_9_exit/sqlite_service.rs`) on CRUD, SQL-injection payloads, SQLite `SHARED`/`EXCLUSIVE` lock-contention (`503 Service Unavailable` `db busy`) recovery, and database persistence across process restarts, plus `ELF64 AOT == safe-Rust reference` on high-water backpressure/pipelining resume, RFC 9112 §9.6 close-window late-write & in-band rejection, and zero-busy-spin stalled-client flow control (`0.00 ticks/s`) (`src/v09_exit_tests.rs`, `tests/cli_exit_v09.rs`).
    - Built the 50-task stratified **Rul-50 LLM Synthesis Benchmark** (`bench/rul50/`, `src/v09_rul50_tests.rs`, `docs/RUL_50_BENCHMARK_V0_9.md`) with 50/50 offline ground-truth + negative-mutation oracle verification in `cargo test` and live LLM evaluation measuring **`pass@1 = 48/50` (`96.0%` `>= 70.0%`)** and 1-turn diagnostic repair **`pass@2 = 49/50` (`98.0%` `>= 86.0%`)**.
    - Verified $O(N)$ scaling (`stress_60k` vs `stress_6k`: **`10.41x` verify**, **`10.27x` link**, **`9.60x` AOT codegen** `<= 15.0x`, **`43.38 ns/node <= 50.0 ns/node`** on `stress_60k`; `sqlite_service` **`61,768 B <= 64 KiB`**, **`877.44 us < 1.0 ms`** AOT codegen).
- **Exit Programs (`Tier 0 == ELF64 AOT == safe-Rust reference`)**: Standalone persistent HTTP/1.1 + `SQLite` + `SHA-256` ledger service (`perf/v0_9_exit/sqlite_service.rls`, `6,957` nodes, `61,768 B` dynamic `ELF64`) and measured `Rul-50` LLM `pass@1`/`pass@2` report (`docs/RUL_50_BENCHMARK_V0_9.md`).

### Milestone 6 (`v1.0` — Weeks 32–37): Linux `AArch64` Backend, Formal Proofs & Binary Freeze
- **Scope**: Native zero-LLVM `AArch64` (`ARM64`) Linux `ELF64` backend alongside `x86_64`, continuous differential fuzzing (`Tier 0` vs `AOT`), Kani bounded model-checking proofs for the `O(N)` verifier, and `.rl` `v1.0` format freeze.
- **Exit Deliverable**: 50-program cross-architecture (`x86_64` + `AArch64`) conformance suite.

### Binary Format Change Schedule

All changes to the `.rl` container land by `v0.9`; `v1.0` only freezes it.

| Version | Change to the `.rl` format |
| :--- | :--- |
| `v0.5` | New opcodes, `ElemType::U8`, and proof kinds (`RegionDecl`, `RegionIndexInBounds`, `FuncSig`); the 4-section layout and 16-byte frames are unchanged. |
| `v0.6` | Fifth section for constant data and module/link metadata, sized through reserved `RulHeader` bytes. |
| `v0.7` | New capability bits and syscall opcodes; no layout change. |
| `v0.8` | Task and channel opcodes; no layout change. |
| `v0.9` | Foreign-function import table. |
| `v1.0` | Format freeze. |

---

## 4. Core Engineering Invariants (Non-Goals)

1. **No Backtracking Constraint Solvers in the Verifier**: Every safety property (types, definite local initialization, `AffineToken` ownership, `ProofEntry` bounds, and `CapabilityMask` permissions) must be verifiable in a single forward `O(N)` pass.
2. **No Garbage Collector or Hidden M:N Runtime Scheduler**: Memory lifetime is governed explicitly by versioned arenas/regions, and concurrency uses explicit share-nothing thread-per-core execution.
3. **No Silent Fallbacks**: Every supported execution tier must match the `Tier 0` reference oracle (`Tier 0 == AOT` for general programs; `Tier 0 == Tier 1 == Tier 2 == AOT` for columnar pipelines) or fail closed with an explicit error. Fail-closed limits are defined by the ISA, never by host settings such as the process stack limit.
4. **No Whole-Program Optimization Passes**: Code generation stays a single forward pass per function with no intermediate representation, inlining heuristics, or global analyses. Performance comes from schedule hints and proofs supplied in the binary and from linear-scan register allocation.
