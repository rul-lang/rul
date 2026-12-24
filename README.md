<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/logo/rul-banner-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="./assets/logo/rul-banner-light.svg">
    <img alt="Rul (.rl) — AI-Native 128-Bit Binary Programming Language" src="./assets/logo/rul-banner-dark.svg" width="100%">
  </picture>
</p>

# Rul (`.rl`) — A 128-Bit Binary Programming Language for AI Agents

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23722094.svg)](https://doi.org/10.5281/zenodo.23722094)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/License-MIT%20OR%20Apache--2.0-blue.svg)](./LICENSE-APACHE)
[![Spec: Rul v1.0 Frozen](https://img.shields.io/badge/Spec-.rl%20v1.0%20Frozen%20(128--bit%20Binary%20IR)-success.svg)](./docs/rul_spec_v1.md)
[![Roadmap: v1.3 Complete](https://img.shields.io/badge/Roadmap-v1.3%20Complete%20(Linux%20%2B%20macOS%20%2B%20Windows%20%2B%20Wasm)-informational.svg)](./ROADMAP.md)
[![Whitepaper: v0.1](https://img.shields.io/badge/Whitepaper-Zenodo%20Open%20Archive-orange.svg)](./docs/WHITEPAPER_RUL_V0_1.md)

## What is Rul in Plain English?

Languages like C, Go, and Rust were built for humans typing text at a keyboard. When an AI agent writes Rust or C today, it outputs thousands of characters of text, and the compiler (`rustc` or `LLVM`) spends seconds parsing that text, checking memory rules, and searching for loop optimizations.

**Rul (`.rl`)** removes the human text layer. Instead of writing text source files, an AI agent emits a compact list of fixed **16-byte (128-bit) binary instructions**. Every 16-byte instruction carries three pieces of information up front:

1. **The operation** (such as add, compare, filter, or reduce).
2. **How to run it on the CPU** (a 1-byte schedule hint selecting single-core SIMD or multi-core execution).
3. **A memory safety tag** (a version number and bounds index proving the memory access is valid).

Because the AI provides the CPU schedule and safety tags inside each instruction, the Rul compiler does not need to guess or run slow optimization passes:
- **Fast safety checks**: Rul verifies memory ownership, array bounds, the termination policy, and I/O permissions in a single forward pass (**~5.8 nanoseconds per instruction**, or under 60 microseconds for 10,000 instructions).
- **Microsecond native compilation (`x86_64` + `AArch64`)**: Rul compiles verified `.rl` programs directly into standalone Linux `x86_64` (AVX2/SSE2) and `AArch64` (NEON/ARM64) `ELF64` executables (**628 to 1,037 bytes** for columnar pipelines; `<= 64 KiB` for full HTTP/1.1 + SQLite services) in microseconds, without LLVM or an external linker.
- **Easy for humans to inspect**: Humans never need to write `.rl` by hand, but can inspect any program at any time using `rul decompile` (readable text view) or `rul trace` (which prints the exact `min`, `max`, `sum`, and `NaN` count at every step).

---

## 30-Second Quickstart

Install the standalone `rul` binary and create, verify, compile, run, and trace a `.rl` program in 30 seconds (no `Cargo.toml` or `rustc` required to run `.rl` projects):

```bash
# 1. Install the standalone rul toolchain
curl -fsSL https://raw.githubusercontent.com/rul-lang/rul/main/install.sh | sh

# 2. Create a sample Rul project (rul.toml, src/main.rul, data/arena_0.bin)
rul new my-ai-pipeline && cd my-ai-pipeline

# 3. Verify in microseconds, compile a standalone ~880-byte Linux ELF64 binary, and run
rul check
rul run

# 4. Inspect the exact min/max/sum/NaN output at every step (#0..#6)
rul trace
```

**Readable Assembly View (`src/main.rul` — 7 instructions = `208 bytes` in binary `.rl`)**:
```text
cap 0x0
arena 0 len=4096 lane=f64x8 mut=false align=64 ver=1
node $n0 = ArenaInput f64x8 fg=1 pol=simd proof=0 tok=read(0,1) a=0 b=0
node $n1 = ConstF64   f64x1 fg=1 pol=simd proof=0 tok=pure const=100.0
node $n2 = CmpGt      maskx8 fg=1 pol=simd proof=0 tok=pure a=$n0 b=$n1
node $n3 = Mul        f64x8 fg=1 pol=simd proof=0 tok=pure a=$n0 b=$n0
node $n4 = SelectZero f64x8 fg=1 pol=simd proof=0 tok=pure a=$n2 b=$n3
node $n5 = ReduceSum  f64x1 fg=1 pol=simd proof=0 tok=pure a=$n4 b=0
node $n6 = AssertContract f64x1 fg=1 pol=simd proof=0 tok=pure a=$n5 b=0
output $n6
```

**Output of `rul trace` (Step-by-Step Inspector)**:
```text
=== RUL (.rl) WHITE-BOX EXECUTION TRACE (7 SSA Nodes) ===
NODE   OPCODE          LIVE  KIND             LEN          MIN          MAX      SUM/TRUES NAN/INF  SAMPLE[0..4]
#0     ArenaInput      yes   ColumnF64       4096       0.5000     249.5000    504608.0000       0  [0.500, 1.500, 2.500, 3.500]
#1     ConstF64        yes   Scalar             1     100.0000     100.0000       100.0000       0  [100.000]
#2     CmpGt           yes   ColumnMask      4096       0.0000       1.0000      2400.0000       0  [0.000, 0.000, 0.000, 0.000]
#3     Mul             yes   ColumnF64       4096       0.2500   62250.2500  83627904.0000       0  [0.250, 2.250, 6.250, 12.250]
#4     SelectZero      yes   ColumnF64       4096       0.0000   62250.2500  77999800.0000       0  [0.000, 0.000, 0.000, 0.000]
#5     ReduceSum       yes   Scalar             1 77999800.0000 77999800.0000  77999800.0000       0  [77999800.000]
#6     AssertContract  yes   Scalar             1 77999800.0000 77999800.0000  77999800.0000       0  [77999800.000]
```

---

## How Rul Achieves Safety, Runtime Speed, and Microsecond Compilation Together

Traditional languages force a trade-off between memory safety, runtime speed, and compile time because the compiler has to infer what the human programmer meant. Rul avoids that trade-off through four simple mechanisms:

1. **No Text Parsing (`0%` Syntax Errors)**:
   - AI agents emit 16-byte binary instructions directly (or assemble flat `.rul` listings in ~8.8 microseconds).
   - A 7-step pipeline over 10 million numbers is **`192 bytes`** in `.rl` and compiles into a standalone **`817-byte`** Linux `ELF64` binary.
2. **Versioned Memory Buffers Instead of a Slow Borrow Checker**:
   - Every memory buffer (`Arena`) starts at version `1`.
   - Multiple instructions can read version `1` at the same time (`ReadLease`).
   - If an instruction modifies a mutable buffer in place (`AffineConsume`), it consumes version `1` and advances the buffer to version `2`. Any later instruction that still tries to read or write version `1` is rejected immediately.
   - This gives AI-generated code Rust-grade protection against use-after-free and aliasing bugs in a single linear scan (`5.78 ns/instruction`).
3. **Compile-Time Bounds Proofs and Hardware Capability Bits**:
   - Operations on matching array lengths need zero runtime bounds checks. Sub-slices (`ArenaSlice`) and indirect lookups (`Gather`) reference a 16-byte `ProofEntry` table checked at load time.
   - The 64-byte file header includes a `CapabilityMask` bitfield. When set to `0x0` (`CAP_NONE`), instructions that perform external I/O are rejected before the program can run.
4. **Cache-Friendly Columnar Memory and Single-Byte Schedule Tuning**:
   - Data is stored in 64-byte-aligned columnar arrays (`Structure-of-Arrays`) so CPU vector registers only load the fields they actually use.
   - Changing a single byte (`ScheduleHint`) switches execution from single-core SIMD (`pol=simd`) to all CPU cores (`pol=multicore`) without rewriting the algorithm.

---

## Benchmark (`10,000,000` `f64` Elements = `80 MB` Array)

> **Provenance (`Author-reported locally reproducible`)**: The latencies and throughputs below were measured locally with `./target/release/rul-bench` on `x86_64`. See [`docs/BENCHMARKS.md`](./docs/BENCHMARKS.md) for the full provenance classification across all repository claims, local reproduction commands (`python3 scripts/collect_benchmarks.py --suite rul-bench`), and scheduled non-gating CI artifacts from [`.github/workflows/benchmarks.yml`](./.github/workflows/benchmarks.yml).

Workload: Filter elements `> 1000.0`, square matching values, and sum to a scalar.

| Implementation | Execution Mode | Median Latency | Effective Logical Bandwidth | Speedup vs. C 8-Acc (1-Core) | Speedup vs. Legacy AoS |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `[A]` Imperative AoS + `Vec::collect()` | 1-Core AoS + Heap | `70.66 ms` | `1.13 GB/s` | `0.10x` | `1.00x` |
| `[B]` Idiomatic Rust SoA (`filter().map().sum()`) | 1-Core SoA Iterator | `19.12 ms` | `4.18 GB/s` | `0.38x` | `3.70x` |
| `[C]` Hand-Written C/Rust 8-Accumulator SoA | **1-Core 8-Lane Unrolled** | `7.32 ms` | `10.92 GB/s` | **`1.00x` (Baseline)** | `9.65x` |
| **`[D]` Rul (`.rl`) Tier 2 Fused SIMD** | **1-Core L1-Tile SIMD (`SimdStream`)** | **`5.91 ms`** | **`13.53 GB/s`** | **`1.24x` (1-Core vs. 1-Core)** | **`11.95x`** |
| **`[E]` Rul (`.rl`) Tier 2 MultiCore** | **All Cores (`MultiCore` 1-Byte Hint)** | **`3.19 ms`** | **`25.04 GB/s`** | **`2.29x` (Schedule Mutation)** | **`22.12x`** |
| **`[F]` Rul (`.rl`) Tier 2 MultiCore + ZoneMap** | **All Cores + `O(1)` Tile Skipping** | **`1.55 ms`** | **`51.53 GB/s`** | **`4.72x` (With Block Min/Max)** | **`45.51x`** |

> **These numbers need re-measuring.** They predate a fix to `[C]`, which built its mask through a `bool -> u8 -> f64` conversion that the Rul kernel does not perform, so the `vs. C 8-Acc` ratios may overstate Rul. On an Apple M1 the fix moved single-core `[D]` from `2.4x`-`2.9x` to `0.96x`-`1.03x` of `[C]`. `rul-bench` now also reports `[G]`, the same hand-written loop on all threads (`[E]` ran at `0.99x`-`1.06x` of it on the M1). The `x86_64` table has not been re-run yet.

Notes on the numbers above:
- **`[C]` vs. `[D]` (`1.24x`)** is the strict single-core comparison on the exact same `80 MB` array.
- **`[E]` (`2.29x`)** changes only the 1-byte `ScheduleHint` from `pol=simd` (`0x11`) to `pol=multicore` (`0x12`), parallelizing 1,024-element L1 tiles across cores.
- **`[F]` (`4.72x` / `51.53 GB/s` logical bandwidth)** adds block min/max metadata (`ArenaZoneMap`) on partitioned data so cold 1,024-element tiles that cannot match the filter are skipped in `O(1)` without reading them from RAM.

On deep arithmetic pipelines (`BM-HORNER-50`, a 50-step Horner polynomial with 104 SSA nodes over 10,000,000 `f64` elements), the linear-scan `YMM` register allocator in `src/aot.rs` compiles a `3,872-byte` `ELF64` binary in `~20.4 us` and executes in **`106.58 ms`**, matching hand-written 8-accumulator C/Rust (`107.96 ms`).

---

## Why `.rl` Does Not Become an Unmaintainable Black Box

A common question is: *"If humans do not write `.rl` code, how do teams debug or maintain a system over time?"*

1. **Humans Define the Boundaries; AI Agents Regenerate the Binary**:
   - Human engineers define the input/output schemas (`ArenaDescriptor`), hardware permissions (`CapabilityMask`), and output assertions (`AssertContract`).
   - Because verifying and compiling a `.rl` module takes microseconds, you never patch old AI-generated code. When requirements change, the AI regenerates the `.rl` module and verifies it from scratch.
2. **Scheduling is Separate from Logic**:
   - In C or Rust, adding SIMD intrinsics, cache tiling, and multi-threading tangles hardware tuning with business logic.
   - In Rul, the operation (`opcode`, `in_a`, `in_b`), the CPU schedule (`schedule_hint`), and the safety tags (`proof_idx`, `token_op`) sit in separate fields of each 16-byte instruction. Running `rul autotune` updates only the schedule byte.
3. **Built-In Step-by-Step Inspection (`rul trace`, `rul decompile`, `rul inspect`)**:
   - At any time, engineers can run `rul decompile` to view the readable `.rul` listing or `rul trace` to inspect `min`, `max`, `sum`, `NaN/Inf` counts, and sample values at every instruction node `#0..#N-1`.

---

## Where Rul is Today and Roadmap (`v1.0` Frozen + `v1.1`, `v1.2` & `v1.3` Shipped)

We intentionally restricted `v0.1` through `v0.4.0` to **array and vector dataflow pipelines** (`29 opcodes` at the `v0.4.0` release) to prove the 16-byte binary instruction format, single-pass `O(N)` verifier, and zero-LLVM native `ELF64` compiler on real hardware first.

**All nine roadmap milestones (`v0.5.0` through `v1.3.3`) are now complete** across the frozen **105-opcode** 128-bit `.rl` `v1.0` binary format ([`docs/rul_spec_v1.md`](./docs/rul_spec_v1.md)) and its opt-in canonical `v1.1` (`minor = 1`) extension (with zero `.rl` binary format changes in `v1.2` or `v1.3`): structured control flow (`Block`, `Loop`, `If`, `Else`, `End`, `Br`, `BrIf`, `BrTable`), typed scalar locals, `CAP_DIVERGE` termination policy, `I64`/`U8` bitwise & checked arithmetic, statically named, typestate-tracked growable regions (`RegionLease`, `RegionEndLease`, `RegionMove`, `RegionDrop`) with frame-rule `FuncRegionEffect` footprints and `ArenaVersionTrie` `O(N + A)` multi-arena joins, `CAP_NONE` `StaticCostSummary` + exhaustive `RUL-E001..RUL-E093` structured JSON repair diagnostics (`rul check [--module|--shared] --json`, `rul link [--shared] --json`), Section 5a read-only `const_data` segments (`ConstDataLen`, `ConstDataLoad`), typed `CallIndirect`, Section 5b `link_meta` (`RLMK` v1) separate verification & auto-windowed verified module linking (`rul link`, scaling beyond `> 1,000` proofs via `ProofRuleKind::FuncProofBase = 14`), Section 5c (`RLFF` v1/v2) `CAP_FFI`-gated C ABI imports (`FfiBuf`, `FfiCall`, `worker_safe=true` with POSIX `pthread` / Win32 `CreateThread` worker TLS and multi-threaded `AF_UNIX` `Tier 0` FFI isolation), Section 5d (`RLFX` v1) bidirectional C-ABI shared libraries (`.so`/`.dylib`/`.dll` via `rul build --shared --header` with trap-isolated `rul_abi_result_t` landing pads, lock-free 64-slot cache-line-padded context pooling with unload reclamation, and C header generation), deterministic single-pass `.rul` `const`/`record` byte-offset schema lowering, lossless **Compact `.rul` shorthand** (`68%–85%` token reduction) & `rul decompile --compact`, single-pass $O(N)$ SSA peephole optimizer (`rul optimize` / `--optimize`) + `13.5x–21.3x` bulk `u8x1` AOT memory loops, deterministic `rul graph` (`DOT`/`Mermaid`/`JSON`) exporter, fine-grained OS capability bits (`CAP_FS_READ`, `CAP_FS_WRITE`, `CAP_NET`, `CAP_CLOCK`, `CAP_STDIO`, `CAP_TASK`, `CAP_FFI`) over an atomic shared 1,024-entry Virtual FD Table (`SysArgc`..`SysExit`, IPv4/IPv6 TCP/UDP sockets, `SO_REUSEPORT`, portable `epoll`/`kqueue`/`WSAPoll`), the 256-bit AVX2 / 128-bit `NEON` `RegionColumn`/`RegionColumnStore` Columnar Kernel `Func` bridge (`0.52x` vs standalone `.rl` AVX2), `1:1` share-nothing OS worker threads (`TaskSpawn`, `TaskJoin`, `TaskSelf`, `SysCpuCount`) communicating over bounded MPMC scalar & zero-copy linear-`Region` channels (`ChanSend`..`ChanClose`, `SysEventfd`, `ChanBindEventfd`), **four zero-LLVM cross-OS native AOT backends** (`Linux x86_64` & `Linux AArch64` static/dynamic `ELF64` + `ET_DYN` `.so`, `macOS AArch64` `Mach-O 64` + `MH_DYLIB` `.dylib` with ad-hoc SHA-256 `LC_CODE_SIGNATURE` & `kqueue`, and `Windows x86_64` `PE32+` `.exe`/`.dll` with Win64 ABI, `WaitOnAddress` & `WSAPoll`) plus **`wasm32-unknown-unknown` library target portability**, **9 symbolic Kani bounded model-checking proofs**, deterministic adversarial & differential fuzzing, a 64-program cross-architecture conformance suite (`50` `Rul-50` + `14` Milestone 1–5 exit programs), **17 zero-new-opcode Rul standard library modules** (`stdlib/{vec,string,str_buf,hashmap,io,http,sqlite,sqlite_stmt,group_by,slab,json_tape,http_client,ws_frame,tls,hex,base64,sha256}.rul`) across **20 embedded MCP `resources/*`** and **12 MCP tools** (including `rul_lint_and_optimize` and `rul_report_issue`), and the zero-external-crate reference Rust desktop host ([`examples/desktop_host/`](./examples/desktop_host/)). All five `v0.5` exit programs (`1.13x`–`1.98x`), all three linked `v0.6` exit programs (`1.55x`–`1.69x`), all four linked `v0.7` exit programs (`0.78x`–`1.14x` vs `rustc -O`), the standalone `v0.8` thread-per-core **HTTP/1.1 Key-Value Server** (`<= 64 KiB` `ELF64` on both `x86_64` & `AArch64`, `< 1.0 ms` AOT codegen, **`1.32x`–`2.84x` RPS** / `0.19x`–`0.71x` p99 vs Go `net/http` and **`1.42x`–`2.30x` RPS** / `0.34x`–`0.63x` p99 vs Rust `axum`), and the standalone `v0.9` persistent **HTTP/1.1 + `SQLite` + OpenSSL `SHA-256` Ledger Service** (`<= 64 KiB` dynamic `ELF64` on both `x86_64` & `AArch64`, least-privilege `cap 0x548` with zero `CAP_FS_*`) pass `Tier 0 == ELF64 AOT == safe-Rust reference` byte-for-byte, while the **Rul-50** LLM synthesis benchmark achieves **`pass@1 = 96.0%` (`48/50`)** and 1-turn verifier-guided **`pass@2 = 98.0%` (`49/50`)**.

> **Benchmark provenance note**: Default PR/push CI ([`.github/workflows/ci.yml`](./.github/workflows/ci.yml)) continuously measures conformance, `9/9` Kani proofs, `250k`/`50k`-iteration fuzzing, `>= 55%` optimizer `ConstI64` reduction, `>= 55%` compact `.rul` token reduction, bulk copy correctness & trap parity, and `50/50` offline `Rul-50` corpus/oracle integrity. Release-mode latency, speedup, and scaling gates above (including `>= 4.0x` / `13.5x–21.3x` bulk `u8x1` loops and `v0.5`–`v0.8` performance gates) are **author-reported locally reproducible** (and collected weekly via [`.github/workflows/benchmarks.yml`](./.github/workflows/benchmarks.yml)), while live `Rul-50` `pass@1`/`pass@2` scores are **external live-LLM evaluations without archived raw transcripts** — see [`docs/BENCHMARKS.md`](./docs/BENCHMARKS.md).

We have completed a nine-milestone roadmap (see **[`ROADMAP.md`](./ROADMAP.md)**) expanding Rul from a columnar compute engine into a **cross-OS general-purpose systems language capable of replacing Rust and Go for AI-generated services, CLIs, and desktop cores**. Each milestone is defined by programs that must run identically in `Tier 0` and as native binaries:

1. **Milestone 1 (`v0.5` — Shipped): Turing-Complete Core**
   - Integer and byte arithmetic, declared growable memory regions with runtime bounds checks, byte input and output, a function table with recursion guarded by host-independent call-depth and stack limits, and single-pass scalar register allocation. Exit programs passing `Tier 0 == ELF64 AOT` (`1.13x`–`1.98x` vs `rustc -O`): a Brainf\*ck interpreter written in Rul, recursive `fib`, `quicksort`, a prime `sieve`, and `sha256`.
2. **Milestone 2 (`v0.6` — Shipped): Ownership Across Joins, Linking & Standard Library**
   - Statically named, typestate-tracked region ownership and leases with frame-rule footprints across branches, loops, and calls in `O(N)`, `ArenaVersionTrie` `O(N + A)` multi-arena joins, `CAP_NONE` `StaticCostSummary` + `rul check --json`, Section 5a read-only `const_data` segments, dense `BrTable` and typed `CallIndirect`, Section 5b `link_meta` + `rul link` verified module linking with zero silent capability escalation, and `stdlib/` (`Vec`, `String` + RFC 3629 `utf8_validate`, `HashMap`) written in Rul with zero new opcodes. Linked exit programs passing `Tier 0 == ELF64 AOT == rustc -O` (`1.55x`–`1.69x` vs `rustc -O`): zero-GC `json_parser`, `kv_store`, and `wc_grep`.
3. **Milestone 3 (`v0.7` — Shipped): Capability-Gated Linux Systems I/O & Columnar Bridge**
   - Fine-grained `CapabilityMask` bits (`CAP_FS_READ`, `CAP_FS_WRITE`, `CAP_NET`, `CAP_CLOCK`, `CAP_STDIO`), process CLI arguments & `SysExit(0..=63)`, region-safe filesystem/clock syscalls, IPv4/IPv6 TCP/UDP sockets, and portable `epoll` multiplexing isolated inside a program-owned 1,024-entry Virtual FD Table, plus `RegionColumn`/`RegionColumnStore` bridging general regions directly into 256-bit AVX2 Columnar Kernel `Func`s (`0.52x` vs standalone `.rl` AVX2) and `stdlib/io.rul`. Linked `--cap 0x118` exit programs passing `rul run --diff-ro` (`Tier 0 == ELF64 AOT == rustc -O`, `0.78x`–`1.14x` vs `rustc -O`): `cat`, `wc`, `grep`, and AVX2 `csv_agg`.
4. **Milestone 4 (`v0.8` — Shipped): Thread-Per-Core Concurrency & Network Servers**
   - `CAP_TASK`-gated `1:1` share-nothing OS worker threads (`TaskSpawn`, `TaskJoin`, `TaskSelf`, `SysCpuCount`) with transitive $O(1)$ per-thread region isolation, bounded MPMC scalar & linear-`Region` channels (`ProofRuleKind::ChanDecl = 13`, `LinkSymbolKind::Chan = 2`, `ChanSend`..`ChanClose`), `SysEventfd` + `ChanBindEventfd` channel-to-`epoll` wakeups, `SO_REUSEPORT` multi-core listeners, and `stdlib/http.rul` (`cap 0x0`, zero new opcodes). Linked `--cap 0x348` exit server (`perf/v0_8_exit/http_kv_server.rul`, `63,152 B` `ELF64`, `< 1.0 ms` compile) passes `Tier 0 == ELF64 AOT == rustc -O` and beats Go `net/http` (`1.32x`–`2.84x` RPS, `0.19x`–`0.71x` p99) and Rust `axum` (`1.42x`–`2.30x` RPS, `0.34x`–`0.63x` p99) on a 4-worker `120,000`-request `keep-alive` KV benchmark.
5. **Milestone 5 (`v0.9` — Shipped): C ABI Ecosystem FFI & AI Synthesis (`pass@1`)**
   - `CAP_FFI`-gated C ABI imports (`Section 5c` `RLFF` v1, `FfiBuf = 0x91`, `FfiCall = 0x92` with non-escaping epoch/bounds/aliasing & worker-isolation checks), zero-LLVM dynamic `ELF64` emission (`PT_INTERP`, `PT_DYNAMIC`, `DT_NEEDED`, `.dynsym`, `.dynstr`, `.rela.dyn` `R_X86_64_GLOB_DAT`) + zero-unsafe out-of-process `Tier 0` FFI worker bridge, exhaustive `RUL-E001..RUL-E088` structured JSON diagnostics (`rul check [--module] --json`, `rul link --json`, `rul_diagnose_and_repair_hint`), `stdlib/sqlite.rul` (`cap 0x408`), standalone persistent `--cap 0x548` HTTP/1.1 + `SQLite` + `SHA-256` ledger service (`perf/v0_9_exit/sqlite_service.rul`, `61,768 B` dynamic `ELF64`), and the 50-task **Rul-50** LLM synthesis benchmark achieving **`pass@1 = 96.0%` (`48/50`)** and **`pass@2 = 98.0%` (`49/50`)** ([`docs/RUL_50_BENCHMARK_V0_9.md`](./docs/RUL_50_BENCHMARK_V0_9.md)).
6. **Milestone 6 (`v1.0` — Shipped): Linux `AArch64` Backend, Formal Proofs & Binary Freeze**
   - Full 105-opcode zero-LLVM Linux `AArch64` (`EM_AARCH64 = 183`, 128-bit `NEON` `v*.2d`, 64 KiB `PT_LOAD` congruence, weak-memory `ldar`/`stlr` MPMC ordering, dynamic `CAP_FFI` `/lib/ld-linux-aarch64.so.1`, `rul build --target aarch64`, native `ubuntu-24.04-arm` CI), 5 symbolic Kani bounded model-checking proofs (`src/kani_proofs.rs`, `verify-kani` CI), deterministic adversarial & differential fuzzing (`src/fuzz_harness.rs`, `rul-bench --fuzz`), 64-program cross-architecture (`x86_64` + `AArch64`) conformance suite (`src/v10_conformance_tests.rs`), frozen `.rl` `v1.0` specification ([`docs/rul_spec_v1.md`](./docs/rul_spec_v1.md)), and dual-architecture 100% static zero-`GLIBC` (`musl`) Linux release tarballs (`rul-linux-x86_64.tar.gz` + `rul-linux-aarch64.tar.gz`).
7. **Milestone 7 (`v1.1` — Shipped): Bidirectional C-ABI Shared Libraries (`.so`), Thread-Safe Worker FFI (`pthread` TLS), Per-Function Proof Windows & Record/Slab Scaling**
   - Opt-in canonical `.rl` `minor = 1` extension (`v1.0` `minor = 0` stays 100% frozen): Section 5d `RLFX` v1 C-ABI `ET_DYN` `.so` shared libraries (`rul build --shared --header`, trap-isolated `rul_abi_result_t` landing pads, `dlopen`/`dlsym` + generated `.h` headers on `x86_64` & `AArch64`), Section 5c `RLFF` v2 `worker_safe=true` FFI with `pthread`-backed `TaskSpawn`/`TaskJoin` TLS lifecycle and multi-threaded `AF_UNIX` `Tier 0` FFI bridging, `ProofRuleKind::FuncProofBase = 14` (`RUL-E093`, auto-windowed `> 1,000`-proof multi-module linking), deterministic single-pass `.rul` `const`/`record` byte-offset schema lowering, `stdlib/slab.rul` (`GenHandle` 64-bit generational slab allocator, embedded as `rul://stdlib/slab`), and 9 symbolic Kani bounded model-checking proofs (`RUL-E001..RUL-E093`).
8. **Milestone 8 (`v1.2` — Shipped): Cross-OS Desktop & Client Protocol Architecture**
   - Zero `.rl` binary format changes (`minor = 0` and `minor = 1` unchanged): `AotTarget::AArch64Macos` Apple Silicon `Mach-O 64` executables & `.dylib` shared libraries (`src/aot_macos.rs`, `kqueue`/`kevent64` readiness, pure-Rust ad-hoc SHA-256 `LC_CODE_SIGNATURE`), `AotTarget::X86_64Windows` `PE32+` `.exe`/`.dll` (`src/aot_windows.rs`/`src/aot_windows_rt.rs`, Microsoft Win64 ABI, `WaitOnAddress` MPMC, `WSAPoll` readiness), four zero-new-opcode client protocol & TLS stdlib modules (`stdlib/json_tape.rul`, `stdlib/http_client.rul`, `stdlib/ws_frame.rul`, and `worker_safe=true` OpenSSL 3 Memory-BIO `stdlib/tls.rul`), 11-module / 14-resource `rul-mcp` onboarding catalog, isolated zero-external-crate reference Rust desktop host (`examples/desktop_host/`), and 4-target cross-OS GitHub Release archives (`Linux x86_64`, `Linux AArch64`, `macOS AArch64`, `Windows x86_64`).
9. **Milestone 9 (`v1.3` — Shipped): AI Synthesis Ergonomics, Single-Pass SSA Optimizer, Lock-Free `RLFX` Pool & 16-Module Standard Library**
   - Zero `.rl` binary format changes (`minor = 0` and `minor = 1` unchanged): lossless Compact `.rul` shorthand (`68%–85%` token reduction) + `rul decompile --compact` + printable UTF-8/`\0` `data seg` literals, single-pass $O(N)$ SSA peephole optimizer (`src/optimizer.rs`, `rul optimize`, `--optimize` / `-O`), generalized non-adjacent branch fusion (`x86_64` + `AArch64`) & `13.5x–21.3x` AOT bulk `u8x1` Region/`ConstData` memory loops, immutable `VerifiedProgram` verify-once / execute-many engine handle (`telemetry.verify_ns == 0` + pinned `L1TilePlan`), 4-OS lock-free 64-slot cache-line-padded `RLFX` context pool with unload reclamation (`DT_FINI` / `___cxa_atexit` / `DllMain`), 5 new zero-new-opcode stdlib modules (`11 -> 16`: `hex`, `base64`, `sha256`, `sqlite_stmt`, `str_buf`) + `1 MiB`/`64 MiB` 2-level chunked `LoopBound` ceilings, 19-resource / 12-tool `rul-mcp` with workspace-confined file-path inputs (`rul_path`, `module_paths` up to 256 modules) & `rul_lint_and_optimize` static advisor, `rul graph` (`DOT`/`Mermaid`/`JSON`), `rul report-issue` / `rul_report_issue`, `wasm32-unknown-unknown` library target portability, and the C-vs-Rul columnar kernel benchmark + `rul` agent skill.

---

## Comparison: C vs. Go vs. Rust vs. Rul (`.rl`)

| Dimension | C (`clang -O3`) | Go (`gc`) | Rust (`rustc + LLVM`) | **Rul (`.rl`)** |
| :--- | :--- | :--- | :--- | :--- |
| **Primary Author** | Human programmer | Human engineering teams | Human systems engineers | **AI Agents (with human-auditable tools)** |
| **Artifact Format** | Text (`.c`, `.h`) | Text (`.go`) | Text (`.rs`) | **Flat Binary `.rl` (16-Byte Instructions)** |
| **Parse Overhead** | High | Medium | Very High (Macros, AST) | **0 ms (Direct binary load)** |
| **Memory Safety** | None (Manual pointers) | Garbage Collector | Borrow Checker (Constraint solver) | **Versioned `TokenOp` (`O(1)` check per node)** |
| **Bounds Checking** | Unchecked | Runtime branch per access | Runtime branch (unless elided) | **Load-time `Shape` + `ProofEntry` table** |
| **Verify + Compile Time** | Seconds | Sub-second to seconds | Seconds to minutes | **`~5.8 ns/node` Verify + `~6.4 us` `ELF64` AOT** |
| **Sandbox Security** | Full OS process | Full OS process | Full OS process (`unsafe` crates) | **64-Bit `CapabilityMask` in File Header** |

---

## Repository Architecture

1. **16-Byte Binary Format ([`src/bytecode.rs`](./src/bytecode.rs)), Symbolic/Compact Assembler ([`src/transpiler.rs`](./src/transpiler.rs)), SSA Optimizer ([`src/optimizer.rs`](./src/optimizer.rs)) & Graph Exporter ([`src/graph.rs`](./src/graph.rs))**:
   - 64-byte `RulHeader` (including Section 5a `const_data`, Section 5b `link_meta`, Section 5c `ffi_meta` (`RLFF` v1/v2), and opt-in `v1.1` Section 5d `export_meta` (`RLFX` v1) lengths), 16-byte `ArenaDescriptor` table, 16-byte `ProofEntry` table (`14` rule kinds including `FuncProofBase = 14`), and 16-byte `NodeFrame` instructions across 105 opcodes (30 columnar dataflow opcodes, 30 `v0.5` Turing-complete core opcodes, 8 `v0.6` ownership/constant-data/dispatch opcodes, 23 `v0.7` capability-gated OS syscall & AVX2 Columnar Bridge opcodes, 12 `v0.8` MPMC channel, `eventfd`, & worker task opcodes, and 2 `v0.9` `CAP_FFI` `FfiBuf`/`FfiCall` opcodes).
   - Lossless `.rul` <-> `.rl` assembler and decompiler (`assemble_rul`, `program_to_rul`, `program_to_compact_rul`) including Compact `.rul` shorthand (`68%–85%` token reduction), printable UTF-8/`\0` `data seg` string literals, forward-only `const`/`record` byte-offset schema lowering, `chan`, `ffi` (`worker_safe=true|false`), `c_export`, `br_table`, `call_table`, and module `export`/`import` (`func`, `region`, `chan`) directives, paired with the single-pass $O(N)$ SSA peephole optimizer (`optimize_program` + 5-category static advisor) and deterministic `rul graph` (`DOT`/`Mermaid`/`JSON`) exporter.
2. **Single-Pass `O(N)` Static Verifier ([`src/verifier.rs`](./src/verifier.rs)), Diagnostics ([`src/diagnostics.rs`](./src/diagnostics.rs)) & Verified Linker ([`src/linker.rs`](./src/linker.rs))**:
   - Unified `verify_program` / `verify_module` / `verify_shared_library` single-pass verifier checking acyclic instruction ordering (`in_a < idx`), `ArenaVersionTrie` `O(N + A)` multi-arena `AffineConsume`/`ReadLease` joins, statically named region typestate & `FuncRegionEffect` frame-rule footprints, linear `Region` channel ownership transfer & transitive $O(1)$ `TaskSpawn` share-nothing + `worker_safe` FFI isolation, `FfiBuf` non-escaping/epoch/aliasing rules, `FuncProofBase` per-function proof windows, slice/gather/region/const-data bounds proofs, `BrTable`/`CallIndirect` safety, fine-grained `CapabilityMask` OS permissions, pure Columnar Kernel `Func` bridge rules (`RegionColumn`/`RegionColumnStore`), `CAP_NONE` `StaticCostSummary`, and dense `RUL-E001..RUL-E093` structured JSON repair hints.
   - Zero-dependency module linker (`link_modules` / `link_shared_modules` / `rul link [--shared]`) enforcing zero silent capability escalation, exact signature/region/channel/effect/FFI-flag compatibility, SONAME & foreign-import deduplication, automatic per-function `FuncProofBase` proof windowing (`> 1,000` proofs, preserving bit-for-bit `v1.0` at `<= 255`), full Stage 8 region/channel/syscall/columnar/FFI/export slot relocation, and deterministic Kahn topological ordering.
3. **3-Tier Execution Engine & Autotuner ([`src/engine.rs`](./src/engine.rs))**:
   - **Tier 0 (`execute_tier0_interpreter` / `execute_tier0_with_io` / `execute_tier0_export_call`)**: Reference interpreter and golden oracle (including structured control flow, regions, constant segments, `BrTable`, `CallIndirect`, thread-safe Virtual FD Table syscall/socket/`epoll`/`eventfd` execution, `1:1` worker tasks & MPMC channels, zero-unsafe multi-threaded `AF_UNIX` out-of-process `ELF64` FFI worker bridge, and canonical 8-lane `acc[k & 7]` `ReduceSum` parity).
   - **Tier 1 (`execute_tier1_stencil`)**: 8-lane vectorized column kernels.
   - **Tier 2 (`execute_tier2_fused` & `execute_tier2_with_zonemap`)**: L1-cache tile fusion (`1,024` elements/tile), multi-core execution, and `ArenaZoneMap` tile skipping.
     For repeated `CmpEq` lookups on tiles with few distinct values, use `ArenaZoneMap::build_with_bloom(&column)` and pass the map to `execute_tier2_with_zonemap` or `execute_tier2_with_zonemaps`. Each 1,024-row block costs 32 extra bytes. Bloom misses can skip blocks even when the key is inside the min/max interval. Possible matches still run the exact comparison. Build the map over the full column and rebuild it after changes. The default `ArenaZoneMap::build` skips Bloom hashing and storage.
     For compressed columns, implement the `Sync` `TileDecodeProvider` trait and pass it per arena to `execute_tier2_with_tile_providers` or `VerifiedProgram::execute_tier2_with_tile_providers`. The engine invokes the callback only for tiles that survive zone-map and Bloom pruning — pruned tiles cost zero decode work — decoding one 1,024-element tile at a time instead of materializing a decompressed column. Provider-backed arenas may pass an empty `&[]` input slice (length comes from `ArenaDescriptor.element_count`). A provider error aborts execution fail-closed (`ExecError::TileDecodeFailed`), and supplying any provider for a program without a Tier 2 L1 tile plan fails closed (`ExecError::TileDecodeRequiresL1Plan`).
   - **Verify-Once Handle (`VerifiedProgram`)**: Immutable `Send + Sync` handle (`VerifiedProgram::verify`) running `verify_program` and precomputing columnar liveness + `L1TilePlan` once for zero-re-verification hot-loop execution (`telemetry.verify_ns == 0`) across Tier 0, Tier 1, and Tier 2.
   - **White-Box Tracer (`trace_program`)**: Computes per-node `min`, `max`, `sum`, `NaN/Inf` counts, and sample values.
4. **4-Target Cross-OS Native AOT Compilers ([`src/aot.rs`](./src/aot.rs), [`src/aot_aarch64.rs`](./src/aot_aarch64.rs), [`src/aot_macos.rs`](./src/aot_macos.rs), [`src/aot_windows.rs`](./src/aot_windows.rs) & [`src/aot_windows_rt.rs`](./src/aot_windows_rt.rs))**:
   - Emits standalone executables and trap-isolated C-ABI shared libraries (`.so`/`.dylib`/`.dll` with `rul_abi_result_t` landing pads, lock-free 64-slot cache-line-padded `RLFX` context pools with `DT_FINI`/`___cxa_atexit`/`DllMain` unload reclamation, and generated `.h` headers) across four zero-LLVM native targets (`rul build [--optimize] [--shared --header <out.h>] [--target x86_64|aarch64|aarch64-macos|x86_64-windows]`): Linux `x86_64` (`ELF64` `EM_X86_64 = 62`, AVX2 `YMM` + SSE2 `XMM`, static/dynamic `ET_EXEC` & `ET_DYN` `.so`), Linux `AArch64` (`ELF64` `EM_AARCH64 = 183`, 128-bit `NEON` `v*.2d`, 64 KiB `PT_LOAD` congruence, weak-memory `ldar`/`stlr`/`ldaxr`/`stlxr` MPMC), macOS `AArch64` (`Mach-O 64` `MH_EXECUTE` & `MH_DYLIB` `.dylib`, 16 KiB alignment, `/usr/lib/libSystem.B.dylib`, `kqueue`/`kevent64`, embedded pure-Rust ad-hoc SHA-256 `LC_CODE_SIGNATURE`), and Windows `x86_64` (`PE32+` `.exe` & `.dll`, Win64 ABI + `XMM6..XMM15` save + hidden `sret`, `W^X` + ASLR `.reloc`, `VirtualAlloc` guard pages, `CreateThread`, `WaitOnAddress` MPMC, Winsock2/`WSAPoll`). All four targets preserve canonical left-paired 8-lane `ReduceSum` bit-for-bit parity, single-pass linear-scan register allocation, generalized non-adjacent branch fusion, `13.5x–21.3x` bulk `u8x1` Region/`ConstData` memory loops, private guarded stacks, atomic 1,024-entry Virtual FD Table, W^X `const_data`, inline `BrTable`, and bounds-checked `CallIndirect`, while the core `rul` library crate also compiles cleanly to `wasm32-unknown-unknown`.
5. **Formal Verification & Fuzzing ([`src/kani_proofs.rs`](./src/kani_proofs.rs), [`src/fuzz_harness.rs`](./src/fuzz_harness.rs) & [`src/v10_conformance_tests.rs`](./src/v10_conformance_tests.rs))**:
   - Nine symbolic Kani bounded model-checking proofs (`verify-kani` CI) covering deserializer overflow safety, `AffineToken` linear ownership, region typestate joins, `SliceBounds`/`RegionIndexInBounds`/`FfiBuf` arithmetic, fail-closed `CapabilityMask` sandboxing, `RLFX` v1 ABI slice bounds, `RLFF` v2 `worker_safe` FFI splitting, and `FuncProofBase` proof-window resolution, paired with deterministic adversarial/differential fuzzing (`rul-bench --fuzz`) and the 64-program cross-architecture conformance suite.
6. **Region-Backed Rul Standard Library ([`stdlib/`](./stdlib/)) & Reference Rust Desktop Host ([`examples/desktop_host/`](./examples/desktop_host/))**:
   - **17** separately verifiable, zero-new-opcode Rul standard library modules linked cleanly via `rul link`: `stdlib/vec.rul`, `stdlib/string.rul` (RFC 3629 `str::utf8_validate`), `stdlib/str_buf.rul` (`CAP_NONE` plain-region string variant for `RLFX` shared libraries), `stdlib/hashmap.rul` (64-bit FNV-1a open addressing + tombstones), `stdlib/io.rul`, `stdlib/http.rul` (streaming HTTP/1.1 server & worker-safe KV), `stdlib/sqlite.rul` (`CAP_FFI` `libsqlite3`), `stdlib/sqlite_stmt.rul` (`worker_safe=true` generic parameterized SQLite3 statements with `1 MiB` SQL / `64 MiB` value ceilings), [`stdlib/group_by.rul`](./stdlib/group_by.rul) (single-pass count, sum, min and max over sorted `i64` or `f64` keys), `stdlib/slab.rul` (64-bit `GenHandle` generational slab), `stdlib/json_tape.rul` (`CAP_NONE` flat 64-bit RFC 8259 structural tape), `stdlib/http_client.rul` (`CAP_NONE` CRLF-safe HTTP/1.1 client + streaming chunked parser + WebSocket Upgrade up to `64 MiB`), `stdlib/ws_frame.rul` (`CAP_NONE` RFC 6455 frame codec & 32-bit XOR masking up to `64 MiB`), `stdlib/tls.rul` (`worker_safe=true` cross-OS OpenSSL 3 Memory-BIO TLS 1.2/1.3), `stdlib/hex.rul` (`CAP_NONE` hex codec), `stdlib/base64.rul` (`CAP_NONE` standard & URL-safe Base64 codec), and `stdlib/sha256.rul` (`CAP_NONE` FIPS 180-4 SHA-256 & HMAC-SHA256).
   - Standalone zero-external-crate reference desktop architecture ([`examples/desktop_host/`](./examples/desktop_host/)): `#![forbid(unsafe_code)]` native Rust shell + `abi_bridge` loader dynamically calling compiled Rul `.so`/`.dylib`/`.dll` desktop cores and isolating trap-`72` faults in hot-swapped `CAP_NONE` AI rule plugins.
7. **Self-Onboarding Model Context Protocol Server ([`src/mcp.rs`](./src/mcp.rs), [`src/mcp_catalog.rs`](./src/mcp_catalog.rs), [`src/issue_report.rs`](./src/issue_report.rs) & [`src/bin/rul_mcp.rs`](./src/bin/rul_mcp.rs))**:
   - In-memory `stdio` JSON-RPC 2.0 MCP server (`rul-mcp`) advertising cold-start `initialize` `instructions`, **20** embedded MCP `resources/*` (`rul://spec/isa-card`, `rul://spec/diagnostics`, `rul://stdlib/catalog`, and verbatim embedded `rul://stdlib/{vec,string,str_buf,hashmap,io,http,sqlite,sqlite_stmt,group_by,slab,json_tape,http_client,ws_frame,tls,hex,base64,sha256}`), embedded `prompts/*` (`write_verified_rul_program`), and **12 tools** with full CLI-to-MCP parity, workspace-confined file-path inputs (`rul_path`, `module_paths` up to 256 modules, `output_rl_path`, `output_rul_path`), and zero-token-copy `.rl` binary handoff: `rul_isa_reference` (with topic aliases and ready-to-paste stdlib caller import templates), `rul_assemble_and_verify`, `rul_diagnose_and_repair_hint`, `rul_lint_and_optimize` (5-category sub-2 ms static advisor + optional optimized `.rl`/Compact `.rul` rewrite), `rul_link_modules`, `rul_decompile_and_inspect` (including `compact_rul`), `rul_test_differential` (supporting custom `stdin_utf8`, `stdin_hex`, and `args`), `rul_autotune_schedule`, `rul_compile_standalone` (`target`, `shared`, `header_path`), `rul_trace`, `rul_cas_intrinsics`, and `rul_report_issue` (confirmation-gated dual-target GitHub issue reporter routing toolchain/stdlib defects to `rul-lang/rul` and application bugs to `current_project`).
8. **Content-Addressed Intrinsics ([`src/cas.rs`](./src/cas.rs)) & Embedding API ([`src/ffi.rs`](./src/ffi.rs))**:
   - Collision-safe 64-bit FNV-1a content-addressed store (`RulCasStore`) with `I64`/`F64`/`U8` kernels (`sort`, `hash_join`, `group_by`, `group_by_segmented`, `hash_join_pairs`, `set_membership`, `simd_scan_byte`, `fnv1a_hash`) and zero-panic `#[repr(C)]` embedding functions under `#![forbid(unsafe_code)]`.

---

## Toolchain Commands

```bash
# Install from prebuilt release tarball or source
curl -fsSL https://raw.githubusercontent.com/rul-lang/rul/main/install.sh | sh

# Or build and install with Cargo
cargo install --git https://github.com/rul-lang/rul --bins --force

# CLI workflow
rul new my-ai-pipeline
cd my-ai-pipeline
rul check          # Run single-pass O(N) static verifier + StaticCostSummary (--json supported)
rul link a.rul b.rul -o app.rl  # Verify and deterministically link modular .rl/.rul units (--optimize supported)
rul optimize app.rul -o app.rl  # Run single-pass O(N) SSA peephole optimizer (--compact / --json supported)
rul build          # Assemble .rul -> build/main.rl and emit standalone native binary (`--optimize`, `--shared --header <out.h>` for C-ABI `.so`/`.dylib`/`.dll`)
rul decompile --compact app.rl  # Losslessly decompile .rl into Compact .rul shorthand (68%–85% fewer tokens)
rul graph --format mermaid app.rl  # Export SSA/CFG/call graph as DOT, Mermaid, or JSON
rul run            # Execute Tier 2 / Tier 0 + ELF64 AOT (--tier0 / --diff-ro / -- <args...>)
rul trace          # Print per-node min/max/sum/NaN inspection table
rul autotune       # Sweep ScheduleHint policies and pick fastest schedule
rul report-issue   # Draft, sanitize, deduplicate, and confirmation-gate GitHub issue reports (preview by default; --submit --confirm-token <tok> --yes to create)

# Run the full 10-pipeline differential and AOT benchmark suite
rul-bench

# Run the MCP server for AI agents
rul-mcp

# Run all unit, verifier, differential, and AOT tests
cargo test
```

---

## Documentation

- **[`ROADMAP.md`](./ROADMAP.md)**: Nine-Milestone Technical Roadmap from the `v0.4` Columnar Engine through `v0.5` Turing-Complete Core, `v0.6` Ownership/Linking/Stdlib, `v0.7` Capability-Gated Linux Systems I/O & Columnar Bridge, `v0.8` Thread-Per-Core Concurrency & Network Servers, `v0.9` C ABI Ecosystem FFI & AI Synthesis (`pass@1`), `v1.0` Linux `AArch64` & Binary Freeze, `v1.1` Bidirectional C-ABI Shared Libraries & Proof/Slab Scaling, `v1.2` Cross-OS Desktop (`macOS Mach-O`, `Windows PE32+`) & Client Protocol/TLS Architecture, and `v1.3` AI Synthesis Ergonomics (Compact `.rul`), Single-Pass SSA Optimizer, Lock-Free `RLFX` Pool & 16-Module Standard Library.
- **[`docs/rul_spec_v1.md`](./docs/rul_spec_v1.md)**: Official Frozen `.rl` `v1.0.0` Binary Layout, 105-Opcode ISA, Dual `x86_64`/`AArch64` ABI, Formal Proofs & `v1.x` Compatibility Specification.
- **[`docs/rul_isa_card_v1.md`](./docs/rul_isa_card_v1.md)**: Complete 105-Opcode Frozen `v1.0`/`v1.1` `.rul` ISA Reference Card (embedded at compile time inside `rul-mcp` alongside all 17 stdlib modules across 20 MCP resources for cold-start AI agent onboarding).
- **[`docs/rul_v1_1_v1_2_rfc.md`](./docs/rul_v1_1_v1_2_rfc.md)**: Post-`v1.0` Architecture RFC (`v1.1` & `v1.2`) for Bidirectional C-ABI Shared Libraries (`Section 5d RLFX`), Thread-Safe Worker FFI, `>100k`-Node Scale (`FuncProofBase`, `GenHandle` Slab, `.rul` `record` Schema), and Cross-OS Desktop Targets (`macOS Mach-O` & `Windows PE32+`).
- **[`examples/desktop_host/`](./examples/desktop_host/)**: Reference zero-external-crate **"Thin Native Rust Shell + Verified Rul Core"** desktop host dynamically loading compiled Rul `.so`/`.dylib`/`.dll` cores and isolating `CAP_NONE` AI rule plugins.
- **[`docs/rul_spec_v0.md`](./docs/rul_spec_v0.md)**: Historical Pre-Freeze `.rl` `v0.9.0` Specification (retained for `v0.7`–`v0.9` regression tests).
- **[`docs/BENCHMARKS.md`](./docs/BENCHMARKS.md)**: Benchmark Provenance Policy, Claims-to-Harness Matrix, Local Reproduction Commands & Scheduled CI Artifacts ([`.github/workflows/benchmarks.yml`](./.github/workflows/benchmarks.yml)).
- **[`docs/RUL_50_BENCHMARK_V0_9.md`](./docs/RUL_50_BENCHMARK_V0_9.md)**: 50-Task Stratified LLM Synthesis Benchmark (`pass@1 = 96.0%`, `pass@2 = 98.0%` external live-LLM evaluation; 50/50 offline corpus/oracle integrity `CI-measured`).
- **[`docs/about_rul.md`](./docs/about_rul.md)**: Plain-English Overview of How Rul Works.
- **[`docs/new_language_for_AI.md`](./docs/new_language_for_AI.md)**: Design Notes & Architectural Breakdown.
- **[`docs/WHITEPAPER_RUL_V0_1.md`](./docs/WHITEPAPER_RUL_V0_1.md)**: Technical Whitepaper & Empirical Evaluation (Zenodo Archive).
- **[`docs/prior_art/`](./docs/prior_art/)**: Cryptographic SHA-256 Prior Art Manifest & OpenTimestamps Proofs.

---

## Infrastructure & Open-Source Support

Multi-architecture (`AArch64` AWS Graviton & `x86_64`) differential verification, continuous benchmarking, and formal verification infrastructure for Rul are supported by promotional credits from the **[AWS Open Source Credits Program](https://aws.amazon.com/opensource/)**.

---

## License, Citation & Trademark

- **License**: Dual-licensed under either the **[MIT License](./LICENSE-MIT)** or the **[Apache License, Version 2.0](./LICENSE-APACHE)** at your option.
- **Attribution**: Redistributions must preserve the attribution notice in [`NOTICE`](./NOTICE).
- **Trademark Policy**: The **"Rul"** name, logo, and `RL_MAGIC` conformance mark are governed by [`TRADEMARK.md`](./TRADEMARK.md).
- **Citation**: See [`CITATION.cff`](./CITATION.cff).

**Creator & Lead Architect**: Tran Trong Tri (Tymon Tran) — `<tymon3568@gmail.com>`
