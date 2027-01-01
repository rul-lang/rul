<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/logo/rul-banner-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="./assets/logo/rul-banner-light.svg">
    <img alt="Rul (.rl) — Production &amp; Enterprise Systems Programming Language for AI / SI Agents" src="./assets/logo/rul-banner-dark.svg" width="100%">
  </picture>
</p>

# Rul (`.rl`) — Production & Enterprise Systems Programming Language for AI / SI Agents

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23722094.svg)](https://doi.org/10.5281/zenodo.23722094)
[![crates.io](https://img.shields.io/crates/v/rul.svg)](https://crates.io/crates/rul)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/License-MIT%20OR%20Apache--2.0-blue.svg)](./LICENSE-APACHE)
[![Spec: Rul v1.0 Frozen](https://img.shields.io/badge/Spec-.rl%20v1.0%20Frozen%20(105%20Opcodes)-success.svg)](./docs/rul_spec_v1.md)
[![Roadmap: v1.3 Complete](https://img.shields.io/badge/Roadmap-v1.3%20Complete%20(4%20OS%20Native%20%2B%20Wasm)-informational.svg)](./ROADMAP.md)
[![Whitepaper: v0.1](https://img.shields.io/badge/Whitepaper-Zenodo%20Open%20Archive-orange.svg)](./docs/WHITEPAPER_RUL_V0_1.md)

**Website:** [rul-lang.org](https://rul-lang.org) · [Spec](https://rul-lang.org/spec) · [Changelog](https://rul-lang.org/changelog) · [`/llms.txt`](https://rul-lang.org/llms.txt) · [`/llms-full.txt`](https://rul-lang.org/llms-full.txt) · [Discord](https://rul-lang.org/discord)

---

## Why Rul Exists

Languages like C, Go, and Rust were designed for humans typing text files at a keyboard. When **AI and SI Agents** write production services in text-first languages, they spend thousands of tokens on syntax boilerplate, wait seconds to minutes for LLVM, and can still hallucinate unsafe memory access or silent privilege escalation.

**Rul (`.rl` / `.rul`)** solves both sides at once: it is engineered for **AI / SI Agents** to generate reliably and for **engineering teams** to run in enterprise production with hard safety guarantees.

- **68%–85% fewer tokens for AI / SI Agents:** Agents write lossless **Compact `.rul`** shorthand or emit fixed **16-byte (128-bit) `.rl` binary instructions** where every instruction carries its opcode, 1-byte CPU schedule hint, and memory safety proof up front.
- **`O(N)` verification blocks AI hallucinations before execution:** A single forward pass (`~5.8 ns/instruction`) statically verifies linear region ownership, array bounds, termination policy, and 64-bit OS capabilities before a single byte of machine code runs.
- **Zero-LLVM native AOT across 4 OS targets:** Compiles directly to standalone binaries and C-ABI shared libraries (`.so` / `.dylib` / `.dll` + `.h`) in microseconds to milliseconds — fast iteration for agents, minimal footprint and zero GC pauses in production.
- **Human-auditable by design:** Engineers inspect any binary anytime via `rul decompile --compact` (readable source), `rul trace` (per-node `min`/`max`/`sum`/`NaN` table), and `rul graph` (`DOT`/`Mermaid`/`JSON`).

---

## Current Status (`v1.3.4` — Production Ready)

All **9 core roadmap milestones** are shipped on top of the frozen **105-opcode** `.rl` `v1.0` binary format ([`docs/rul_spec_v1.md`](./docs/rul_spec_v1.md)) and its opt-in `v1.1` (`minor = 1`) C-ABI shared library extension (zero `.rl` format changes in `v1.2` or `v1.3`):

| Capability | Current `v1.3.4` State |
| :--- | :--- |
| **Instruction Set** | **105 frozen `v1.0` opcodes** (16-byte `NodeFrame`, 64-byte `RulHeader`, 14 `ProofRuleKind`s) |
| **4 Native AOT Targets (Zero LLVM)** | **Linux `x86_64`** (`ELF64`, `--target-cpu=native`, `io_uring` + `epoll` fallback, vDSO clock), **Linux `AArch64`** (`ELF64` NEON + `io_uring`), **macOS Apple Silicon** (`Mach-O 64` + `kqueue` + ad-hoc SHA-256 signing), **Windows `x64`** (`PE32+` + `WSAPoll` + `WaitOnAddress`) |
| **Wasm & C-ABI Interop** | `wasm32-unknown-unknown` library target + bidirectional C-ABI shared libraries (`rul build --shared --header` -> `.so`/`.dylib`/`.dll` + `.h`, trap-isolated `rul_abi_result_t`, lock-free 64-slot context pool) |
| **Safety Core** | Single-pass `O(N)` verifier, **9 Kani proofs**, `#![forbid(unsafe_code)]`, **0 external crates** in compiler core, **64-bit `CapabilityMask`**, zero GC |
| **Ecosystem** | **17 Tier-1 `stdlib` modules** + **7 Tier-2 [`rul-ext`](https://github.com/rul-lang/rul-ext) packages** + **`rul-mcp`** (**12 tools**, **20 embedded resources**) |

---

## 30-Second Quickstart

Install the standalone toolchain (no `rustc` or LLVM needed to run `.rul`/`.rl` projects) or install via `crates.io`:

```bash
# Option 1: Standalone prebuilt toolchain (Linux x86_64/AArch64, macOS Apple Silicon, Windows x64)
curl -fsSL https://raw.githubusercontent.com/rul-lang/rul/main/install.sh | sh

# Option 2: Install from crates.io (https://crates.io/crates/rul)
cargo install rul

# Create, verify, compile to native code, and inspect step by step
rul new my-service && cd my-service
rul check
rul build -O --target-cpu=native
rul run
rul trace
```

**Example (`src/main.rul` — 7 nodes = `208 bytes` as binary `.rl`, compiles to an `~880-byte` native binary):**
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

### AI / SI Agent Onboarding via `rul-mcp` (12 Tools, 20 Embedded Resources)

Register the built-in `stdio` JSON-RPC 2.0 MCP server so AI / SI Agents get cold-start ISA cards, all 17 stdlib templates, `RUL-E001..RUL-E093` structured repair hints, sub-2 ms lint/optimization, linking (up to 256 modules), differential testing, and native AOT compilation out of the box:

```json
{
  "mcpServers": {
    "rul": {
      "command": "rul-mcp",
      "args": []
    }
  }
}
```

> **AI synthesis benchmark (`Rul-50`):** `pass@1 = 96.0%` (`48/50`) and 1-turn verifier-guided `pass@2 = 98.0%` (`49/50`) in a live LLM evaluation at `v0.9.0` ([`docs/RUL_50_BENCHMARK_V0_9.md`](./docs/RUL_50_BENCHMARK_V0_9.md); raw transcripts are not archived, while CI continuously verifies `50/50` task corpus and negative-mutation oracle integrity — see [`docs/BENCHMARKS.md`](./docs/BENCHMARKS.md)).

---

## Public Production Proof

Real open-source systems you can inspect, build, and benchmark directly — matching the public numbers on [rul-lang.org](https://rul-lang.org):

### 1. [Enzy v0.2.0](https://github.com/creditbird/enzy) — Pure-Rul Production Web Framework

2-node isolated AWS EC2 cluster (1 pinned vCPU, `c=64`, constant-time SHA-256 Auth + RBAC + JSON schema validation + SQLite WAL, **159.6M total validated requests, 0 errors**):

**AWS `c7i.2xlarge` (`x86_64`, 85.0M requests, 0 errors):**

| Stack | GET `/health` (p99) | GET Auth+SQLite (p99) | POST Auth+SQLite (p99) | Build | Binary | Peak RAM |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Enzy v0.2.0 (Pure Rul)** | **286.2k** (`0.30 ms`) | **166.1k** (`0.66 ms`) | **101.2k** (`1.04 ms`) | **74 ms** | **168 KiB** | **6.28 MiB** |
| C++ `uWebSockets` (`-O3 -flto`) | 246.6k (`0.49 ms`) | 146.3k (`0.80 ms`) | 82.5k (`1.43 ms`) | 10.22 s | 358 KiB | 19.25 MiB |
| Rust Axum (`tokio current_thread`) | 176.3k (`0.45 ms`) | 108.4k (`0.81 ms`) | 66.4k (`1.82 ms`) | 16.30 s | 1.26 MiB | 14.90 MiB |
| Hono + Bun (`bun:sqlite`) | 159.7k (`0.76 ms`) | 90.0k (`1.38 ms`) | 52.7k (`2.36 ms`) | 56 ms\* | 77.0 MiB\* | 65.87 MiB |
| Go `net/http` (`GOMAXPROCS=1`) | 93.3k (`1.40 ms`) | 53.9k (`1.89 ms`) | 36.3k (`2.54 ms`) | 13.06 s | 6.82 MiB | 23.04 MiB |

**AWS `c7g.2xlarge` (`ARM64` Graviton3, 74.5M requests, 0 errors):**

| Stack | GET `/health` (p99) | GET Auth+SQLite (p99) | POST Auth+SQLite (p99) | Build | Binary | Peak RAM |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Enzy v0.2.0 (Pure Rul)** | **256.1k** (`0.46 ms`) | **118.8k** (`0.94 ms`) | **60.5k** (`1.93 ms`) | **84 ms** | **172 KiB** | **5.91 MiB** |
| C++ `uWebSockets` (`-O3 -flto`) | 264.5k (`0.44 ms`) | 116.3k (`1.04 ms`) | 55.4k (`2.24 ms`) | 9.61 s | 322 KiB | 16.84 MiB |
| Rust Axum (`tokio current_thread`) | 164.3k (`0.45 ms`) | 82.2k (`0.84 ms`) | 42.4k (`1.60 ms`) | 16.74 s | 1.19 MiB | 12.51 MiB |
| Go `net/http` (`GOMAXPROCS=1`) | 69.3k (`1.97 ms`) | 32.5k (`2.73 ms`) | 17.7k (`4.50 ms`) | 12.13 s | 6.25 MiB | 20.61 MiB |
| Hono + Bun (`bun:sqlite`) | 61.5k (`2.00 ms`) | 28.1k (`4.26 ms`) | 16.2k (`5.52 ms`) | 55 ms\* | 76.9 MiB\* | 63.55 MiB |

> **Transparent caveats:** On `x86_64`, Enzy beats C++ `uWebSockets` 3/3 and is `2.8–3.1x` faster than Go and `1.8–1.9x` faster than Bun. On `ARM64`, Enzy is `3.4–3.7x` faster than Go and `3.7–4.2x` faster than Bun, while C++ `uWebSockets` is faster on `/health` (`264.5k` RPS / `0.44 ms` vs `256.1k` / `0.46 ms`). `/health` repeats identical request bytes (with 256 distinct local requests the margin over C++ drops from `4.4%` to `0.5%`); Enzy's build was timed alone, while C++, Go, and Rust were built in parallel and Rust's `16.3 s` includes downloading crates; every stack calls system `libsqlite3.so` through FFI; \*Hono + Bun runs on a `~77 MiB` JIT runtime.

### 2. [NEP v0.3.2](https://github.com/creditbird/nep) — Pure-Rul Local-First AI Memory Engine

- **Artifacts (`v0.3.2`):** Standalone `~700 kB` native binary (`nepd`) for Linux `x86_64`/`AArch64` and Windows `x64`, plus a `62.0 kB` `CAP_NONE` C-ABI shared library (`libnep_core.so`, `86/86` C-ABI checks).
- **Latency (`nepd 0.2.1` `x86_64`, median of 5 runs):** `GET /v1/context/{entity_id}` `p95 = 0.41 ms`, `POST /v1/ingest` `p95 = 0.80 ms`, `POST /v1/recall` hybrid `p95 = 4.43 ms`.
- **Retrieval recall (`LongMemEval-S`, `n = 470`, local ONNX vectors, `nepd v0.1.0`, retrieval recall only — not end-to-end QA):** `R@5 = 97.2%`, `R@10 = 98.7%`, `R@20 = 99.6%`, `NDCG@10 = 90.2%`, `MRR = 90.7%`.

### 3. Embedded Rust Crate ([`rul` on crates.io](https://crates.io/crates/rul)) & `rul-sqlite`

- Embed Rul directly inside Rust hosts via `rul` (`crates.io`): immutable `Send + Sync` `VerifiedProgram` handles (verify once, execute many times with `telemetry.verify_ns == 0`), multi-column `ArenaZoneMap` with opt-in 256-bit per-tile Bloom filters (`ArenaZoneMap::build_with_bloom`), and `Sync` `TileDecodeProvider` decoding compressed tiles only after zone-map/Bloom pruning (used in `rul-sqlite`).

> **Columnar 80 MB benchmark (`rul-bench`):** On `10,000,000` `f64` elements (`80 MB`), Rul Tier 2 runs in `5.91 ms` single-core SIMD (`0x11`), `3.19 ms` MultiCore (`0x12`, 1-byte schedule change), and `1.55 ms` (`51.53 GB/s`) with `ArenaZoneMap` tile skipping. Note: historical `x86_64` ratios vs hand-written C `[C]` predate a `v1.3.2` fix to `[C]` (after the fix on Apple M1, single-core `[D]` ran at `0.96x–1.03x` of `[C]` and MultiCore `[E]` ran at `0.99x–1.06x` of multi-core `[G]`). Full provenance and reproduction commands are in [`docs/BENCHMARKS.md`](./docs/BENCHMARKS.md) and [`.github/workflows/benchmarks.yml`](./.github/workflows/benchmarks.yml).

---

## Safety by Construction

Rul eliminates entire classes of bugs and supply-chain risks statically before execution:

- **9 symbolic Kani bounded model-checking proofs** ([`src/kani_proofs.rs`](./src/kani_proofs.rs), enforced in `verify-kani` CI): deserializer overflow safety, `AffineToken` linear ownership, region typestate joins, `SliceBounds`/`RegionIndexInBounds`/`FfiBuf` arithmetic, fail-closed `CapabilityMask` sandboxing, `RLFX` v1 ABI slice bounds, `RLFF` v2 `worker_safe` FFI splitting, and `FuncProofBase` proof-window resolution.
- **`#![forbid(unsafe_code)]` and 0 external crates** in the compiler core (`Cargo.toml`).
- **Single-pass `O(N)` static verifier (`~5.8 ns/node`):** Checks acyclic SSA ordering, `ArenaVersionTrie` `O(N + A)` multi-arena joins, typestate `Region` ownership (`Owned` / `Leased` / `Moved`), frame-rule `FuncRegionEffect` footprints, `BrTable`/`CallIndirect` safety, and `CAP_NONE` `StaticCostSummary` with structured `RUL-E001..RUL-E093` JSON repair diagnostics.
- **64-bit `CapabilityMask` in the 64-byte file header:** `CAP_NONE = 0x0` statically proves zero network, zero filesystem, zero FFI, and no unbounded loops; OS access requires explicit least-privilege bits (`CAP_FS_READ`, `CAP_FS_WRITE`, `CAP_NET`, `CAP_CLOCK`, `CAP_STDIO`, `CAP_TASK`, `CAP_FFI`) over an isolated 1,024-entry Virtual FD Table and share-nothing `1:1` worker threads.
- **Continuous adversarial testing:** `250k`-iteration deterministic differential fuzzing (`rul-bench --fuzz`) and a 64-program cross-architecture conformance suite (`x86_64` + `AArch64` + `macOS` + `Windows`) on every PR.

---

## Standard Library & Official Extensions

### 17 Tier-1 Embedded `stdlib/` Modules (Zero New Opcodes)

All 17 modules live in [`stdlib/`](./stdlib/), are linked via `rul link`, and are embedded inside `rul-mcp` as `rul://stdlib/*` resources:

| Category | Modules & Minimum Capability |
| :--- | :--- |
| **Pure Data & Text (`cap 0x0`)** | `vec`, `string` (RFC 3629 UTF-8), `str_buf` (`RLFX`-safe), `hashmap` (FNV-1a), `slab` (`GenHandle`), `group_by` (segmented `i64`/`f64`), `json_tape` (RFC 8259) |
| **Encoding & Crypto (`cap 0x0`)** | `hex`, `base64`, `sha256` (FIPS 180-4 SHA-256 & HMAC-SHA256, lowers to SHA-NI / ARMv8 Crypto) |
| **Protocols (`cap 0x0`)** | `http` (streaming HTTP/1.1 server), `http_client` (HTTP/1.1 + chunked + WS upgrade, 64 MiB), `ws_frame` (RFC 6455, 64 MiB) |
| **Systems & FFI** | `io` (`0x108`), `sqlite` (`0x408`), `sqlite_stmt` (`0x408`, `worker_safe=true`), `tls` (`0x408`, `worker_safe=true` OpenSSL 3 Memory-BIO) |

### 7 Tier-2 Official [`rul-lang/rul-ext`](https://github.com/rul-lang/rul-ext) Packages

| Package | Cap | External Deps | Summary |
| :--- | :--- | :--- | :--- |
| `csv` | `0x0` | none | Zero-syscall RFC 4180 CSV parser & writer (`RLFX` / `TaskSpawn` safe) |
| `time_iso` | `0x0` | none | Zero-syscall ISO-8601 UTC <-> Unix seconds/ms codec |
| `openapi` | `0x0` / `0x138` | none | OpenAPI 3.1.0 generator + Scalar/Swagger HTML5 CLI from `.rul` annotations |
| `redis` | `0xc8` | none | Zero-FFI RESP2 Redis client with pipelining, `AUTH`, and deadlines |
| `pg` | `0x0` / `0xc8` / `0x4c8` | optional `tls` | Pure-Rul PostgreSQL 3.0 wire client (SCRAM-SHA-256, prepared statements, no `libpq`) |
| `zip` | `0x408` | `libz` | PKWARE ZIP reader & DEFLATE extractor with ZIP-Slip and zip-bomb guards |
| `smtp` | `0x408` | `tls`, `base64` | RFC 5321/3207 SMTP client with STARTTLS, implicit TLS, and buffer zeroization |

---

## Comparison: C vs. Go vs. Rust vs. Rul (`.rl`)

| Dimension | C (`clang -O3`) | Go (`gc`) | Rust (`rustc + LLVM`) | **Rul (`.rl` / `.rul`)** |
| :--- | :--- | :--- | :--- | :--- |
| **Source & IR** | Text (`.c`, `.h`) | Text (`.go`) | Text (`.rs`) | **Compact `.rul` (68%–85% fewer tokens) + 16B binary `.rl`** |
| **Build Speed (Full Service)** | `~10.2 s` (`-O3 -flto`) | `~13.1 s` | `~16.3 s` (with crate download) | **`74 ms` (zero LLVM, timed alone)** |
| **Memory Safety** | Manual (UB / UAF) | Tracing GC pauses | Borrow checker + `unsafe` crates | **Linear regions verified in `O(N)`; zero GC** |
| **Sandbox Security** | Full OS process | Full OS process | Full OS process | **64-bit `CapabilityMask` (`CAP_NONE`: 0 net/disk/unbounded loops)** |
| **Targets & Interop** | Native + C ABI | Native + `cgo` | LLVM targets + C ABI | **4 native OS targets + `wasm32` lib + `.so`/`.dylib`/`.dll`** |
| **Peak Service Footprint** | `358 KiB` · `19.25 MiB` RAM | `6.82 MiB` · `23.04 MiB` RAM | `1.26 MiB` · `14.90 MiB` RAM | **`168 KiB` · `6.28 MiB` RAM (Enzy v0.2.0 AWS `x86_64`)** |
| **AI / SI Agent Tooling** | External linters | `gopls` / CLI | `rust-analyzer` / CLI | **Built-in `rul-mcp` (12 tools, 20 resources, structured repairs)** |

---

## Roadmap & Repository Architecture

All nine milestones in [`ROADMAP.md`](./ROADMAP.md) are shipped and tested in CI:

| Milestone | Release | Summary |
| :--- | :--- | :--- |
| **Foundation** | `v0.1`–`v0.4` | 16-byte columnar IR, `O(N)` verifier, 3-tier engine, `ArenaZoneMap`, `rul trace`, AVX2 `ELF64` AOT |
| **Milestone 1** | `v0.5` | Turing-complete core (`Block`/`Loop`/`If`/`Br`), growable regions, recursion guards, scalar regalloc |
| **Milestone 2** | `v0.6` | Region typestate ownership, `ArenaVersionTrie`, `const_data`, `BrTable`/`CallIndirect`, `rul link`, core stdlib |
| **Milestone 3** | `v0.7` | Capability-gated OS syscalls, Virtual FD Table (1,024 slots), TCP/UDP/`epoll`, `RegionColumn` SIMD bridge |
| **Milestone 4** | `v0.8` | `CAP_TASK` `1:1` share-nothing workers, linear-`Region` MPMC channels, `eventfd`, `SO_REUSEPORT`, `stdlib/http` |
| **Milestone 5** | `v0.9` | `CAP_FFI` C ABI imports (`FfiBuf`/`FfiCall`), dynamic `ELF64`, `RUL-E001..E088` JSON repairs, `stdlib/sqlite`, `Rul-50` |
| **Milestone 6** | `v1.0` | Frozen 105-opcode `.rl` `v1.0` spec, Linux `AArch64` NEON AOT, Kani proofs, fuzzing, 64-program conformance |
| **Milestone 7** | `v1.1` | Bidirectional C-ABI `.so` (`RLFX` v1), `worker_safe=true` `pthread` TLS FFI, `FuncProofBase`, `record`, `stdlib/slab`, 9 Kani proofs |
| **Milestone 8** | `v1.2` | Cross-OS native AOT (`macOS` Apple Silicon `Mach-O 64` & `Windows x64` `PE32+`), `json_tape`/`http_client`/`ws_frame`/`tls`, desktop host |
| **Milestone 9** | `v1.3.x` | Compact `.rul`, `O(N)` SSA optimizer, lock-free `RLFX` pool, Linux `io_uring`, `--target-cpu=native`, SHA-NI/ARMv8 Crypto, `VerifiedProgram`, Bloom/`TileDecodeProvider`, 17 stdlib, 12 MCP tools, `wasm32`, `crates.io` |

**Core repository modules:**
- **Binary IR, Assembler, Optimizer & Graph:** [`src/bytecode.rs`](./src/bytecode.rs), [`src/transpiler.rs`](./src/transpiler.rs), [`src/optimizer.rs`](./src/optimizer.rs), [`src/graph.rs`](./src/graph.rs)
- **Verifier, Diagnostics & Linker:** [`src/verifier.rs`](./src/verifier.rs), [`src/diagnostics.rs`](./src/diagnostics.rs), [`src/linker.rs`](./src/linker.rs)
- **3-Tier Execution Engine, CAS & Embedding API:** [`src/engine.rs`](./src/engine.rs), [`src/cas.rs`](./src/cas.rs), [`src/ffi.rs`](./src/ffi.rs)
- **4-Target Zero-LLVM Native AOT:** [`src/aot.rs`](./src/aot.rs), [`src/aot_aarch64.rs`](./src/aot_aarch64.rs), [`src/aot_macos.rs`](./src/aot_macos.rs), [`src/aot_windows.rs`](./src/aot_windows.rs), [`src/aot_windows_rt.rs`](./src/aot_windows_rt.rs), [`src/aot_io_uring.rs`](./src/aot_io_uring.rs), [`src/aot_cpu.rs`](./src/aot_cpu.rs)
- **Formal Proofs, Fuzzing & Conformance:** [`src/kani_proofs.rs`](./src/kani_proofs.rs), [`src/fuzz_harness.rs`](./src/fuzz_harness.rs), [`src/v10_conformance_tests.rs`](./src/v10_conformance_tests.rs)
- **MCP Server & Reference Host:** [`src/mcp.rs`](./src/mcp.rs), [`src/mcp_catalog.rs`](./src/mcp_catalog.rs), [`src/issue_report.rs`](./src/issue_report.rs), [`src/bin/rul_mcp.rs`](./src/bin/rul_mcp.rs), [`examples/desktop_host/`](./examples/desktop_host/)

---

## Current Limitations

- **No package manager yet** ([#103](https://github.com/rul-lang/rul/discussions/103), planned for `v1.4`: `rul add` and SHA-256 `rul.lock`).
- **Popcount is not lowered to hardware instructions yet** ([#147](https://github.com/rul-lang/rul/issues/147), planned for `v1.5`).
- **In releases up to `v1.3.4`, column pipelines in `x86_64` baseline builds need AVX or AVX2** ([#156](https://github.com/rul-lang/rul/issues/156)).
- **Above 1,024 elements, Tier 2 `ReduceSum` folds per 1,024-element tile**, so it can differ from Tier 0, Tier 1, and AOT in the low bits (Spec 4.1).
- **Self-hosting is a proposal under discussion** ([#102](https://github.com/rul-lang/rul/discussions/102)); there is no code for it yet.

---

## Toolchain Commands

```bash
rul new my-service                          # Scaffold a project (rul.toml, src/main.rul)
rul check [--json]                          # Single-pass O(N) static verification + StaticCostSummary
rul link a.rul b.rul -o app.rl [--optimize] # Verify and link up to 256 modular units
rul optimize app.rul -o app.rl [--compact]  # Run single-pass O(N) SSA peephole optimizer
rul build [-O] [--target-cpu=native]        # Compile standalone native binary (4 OS targets)
rul build --shared --header out.h           # Compile trap-isolated C-ABI .so / .dylib / .dll + .h
rul decompile --compact app.rl              # Losslessly decompile .rl into Compact .rul
rul graph --format mermaid app.rl           # Export SSA/CFG/call graph (DOT, Mermaid, or JSON)
rul run [--tier0 | --diff-ro]               # Execute Tier 2 / Tier 0 + native AOT
rul trace                                   # Per-node min/max/sum/NaN white-box trace
rul autotune                                # Sweep 1-byte ScheduleHint policies
rul report-issue                            # Sanitized, confirmation-gated GitHub issue reporter
rul-mcp                                     # Start stdio JSON-RPC 2.0 MCP server (12 tools, 20 resources)
rul-bench                                   # Run differential, columnar, and fuzzing suites
cargo test                                  # Run unit, verifier, differential, and AOT test suites
```

---

## Documentation

- **Website & Machine Endpoints:** [rul-lang.org](https://rul-lang.org) · [`/spec`](https://rul-lang.org/spec) · [`/changelog`](https://rul-lang.org/changelog) · [`/roadmap`](https://rul-lang.org/roadmap) · [`/llms.txt`](https://rul-lang.org/llms.txt) · [`/llms-full.txt`](https://rul-lang.org/llms-full.txt)
- **[`docs/rul_spec_v1.md`](./docs/rul_spec_v1.md):** Frozen `.rl` `v1.0.0` Binary Layout, 105-Opcode ISA, ABI & Formal Proofs Specification.
- **[`docs/rul_isa_card_v1.md`](./docs/rul_isa_card_v1.md):** Complete 105-Opcode `.rul` ISA Reference Card (embedded in `rul-mcp`).
- **[`ROADMAP.md`](./ROADMAP.md)** & **[`CHANGELOG.md`](./CHANGELOG.md):** Full 9-milestone roadmap and release history.
- **[`docs/BENCHMARKS.md`](./docs/BENCHMARKS.md):** Benchmark provenance policy, claims-to-harness matrix, and local reproduction commands.
- **[`docs/RUL_50_BENCHMARK_V0_9.md`](./docs/RUL_50_BENCHMARK_V0_9.md):** 50-task stratified LLM synthesis benchmark (`pass@1 = 96.0%`, `pass@2 = 98.0%`).
- **[`docs/rul_v1_1_v1_2_rfc.md`](./docs/rul_v1_1_v1_2_rfc.md):** Post-`v1.0` Architecture RFC (`RLFX` shared libraries, worker FFI, `macOS`/`Windows` targets).
- **[`examples/desktop_host/`](./examples/desktop_host/):** Zero-external-crate reference Rust desktop host loading compiled Rul cores.
- **[`docs/WHITEPAPER_RUL_V0_1.md`](./docs/WHITEPAPER_RUL_V0_1.md)**, **[`docs/about_rul.md`](./docs/about_rul.md)**, **[`docs/new_language_for_AI.md`](./docs/new_language_for_AI.md)**, **[`docs/rul_spec_v0.md`](./docs/rul_spec_v0.md)**, **[`docs/prior_art/`](./docs/prior_art/)**.

---

## Infrastructure & Open-Source Support

Multi-architecture (`AArch64` AWS Graviton & `x86_64`) differential verification, continuous benchmarking, and formal verification infrastructure for Rul are supported by promotional credits from the **[AWS Open Source Credits Program](https://aws.amazon.com/opensource/)**.

---

## License, Citation & Trademark

- **License:** Dual-licensed under either the **[MIT License](./LICENSE-MIT)** or the **[Apache License, Version 2.0](./LICENSE-APACHE)** at your option.
- **Attribution:** Redistributions must preserve the attribution notice in [`NOTICE`](./NOTICE).
- **Trademark Policy:** The **"Rul"** name, logo, and `RL_MAGIC` conformance mark are governed by [`TRADEMARK.md`](./TRADEMARK.md).
- **Citation:** See [`CITATION.cff`](./CITATION.cff).

**Creator & Lead Architect:** Tran Trong Tri (Tymon Tran) — `<tymon3568@gmail.com>`
