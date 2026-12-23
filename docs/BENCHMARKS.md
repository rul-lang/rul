# Rul Benchmark Provenance, Claims Matrix & Reproduction Guide

This document classifies every quantitative performance, scaling, and synthesis claim published across the `rul-lang/rul` repository, maps each claim to its exact executable harness, provides copy-pasteable local reproduction commands, and documents the scheduled non-gating benchmark CI workflow ([`.github/workflows/benchmarks.yml`](../.github/workflows/benchmarks.yml)).

---

## 1. Provenance Classification

Every quantitative claim in this repository belongs to exactly one of three provenance tiers:

| Provenance Tier | Definition | Evidence & Where It Runs |
| :--- | :--- | :--- |
| **`CI-measured`** | Executed automatically in GitHub Actions on public runners. Covers both mandatory PR/push verification gates in [`.github/workflows/ci.yml`](../.github/workflows/ci.yml) and scheduled/on-demand offline benchmark artifact runs in [`.github/workflows/benchmarks.yml`](../.github/workflows/benchmarks.yml) collected via [`scripts/collect_benchmarks.py`](../scripts/collect_benchmarks.py) (`"provenance": "ci-measured"`). | GitHub Actions run logs, `$GITHUB_STEP_SUMMARY`, and downloadable `results.json` + `logs/<id>.log` artifacts. |
| **`Author-reported locally reproducible`** | Release-mode latency, throughput, speedup, and scaling numbers reported in [`README.md`](../README.md), [`CHANGELOG.md`](../CHANGELOG.md), [`ROADMAP.md`](../ROADMAP.md), [`docs/rul_spec_v0.md`](./rul_spec_v0.md), and [`perf/c-vs-rul/README.md`](../perf/c-vs-rul/README.md) whose complete benchmark harnesses and reference programs are checked into this repository (`rul-bench`, `perf/c-vs-rul/bench.sh`, and the 17 offline `#[ignore]` release gates). | Reproducible on any compatible host with `cargo test --release` or `python3 scripts/collect_benchmarks.py` (`"provenance": "local-measured"`). Exact ratios vary with CPU microarchitecture, clock frequency, and system load. |
| **`External live-LLM without archived raw transcripts`** | Aggregate live LLM synthesis results (`pass@1` / `pass@2`) in [`docs/RUL_50_BENCHMARK_V0_9.md`](./RUL_50_BENCHMARK_V0_9.md) measured by invoking an external LLM CLI (`claude -p --model sonnet`) via `v09_rul50_tests::test_v09_rul50_live_llm_pass_at_1_gate`. The 50 tasks, reference `.rul` solutions, and negative-mutation oracles are checked in and `CI-measured`, while raw LLM prompt/response transcripts and exact provider model-snapshot IDs are not archived in-repo. | Reproducible locally with an authenticated LLM CLI; excluded from secretless CI (`excluded_live_llm_gates` in `results.json`). |

---

## 2. Master Claims-to-Harness Matrix

### 2.1 Default CI Gates (`CI-measured` on Every PR & Push in `.github/workflows/ci.yml`)

These quantitative assertions and verification suites run automatically on every pull request and push to `main` (without `--ignored`):

| Published Claim / Check | Provenance | Harness / Exact Target | Enforced Assertion / Scope |
| :--- | :--- | :--- | :--- |
| Optimizer `ConstI64` pooling reduction across embedded `stdlib/*.rul` | `CI-measured` | `v12_optimizer_bulk_tests::optimizer_const_pooling_dce_remap_and_stdlib_equivalence` | Asserts `>= 55%` `ConstI64` reduction across all embedded stdlib modules + clean `verify_module` + equivalence. |
| Bulk `u8x1` AOT copy correctness, trap parity & cross-target compilation | `CI-measured` | `v12_optimizer_bulk_tests::aot_bulk_u8_region_copy_fastpath_and_trap_parity` | Default CI enforces O(1) fast-path detection, exact trap-`70`/`71` parity, 1 MiB bulk vs. scalar output parity (`== 77`), and cross-target compilation parity (`AArch64 Linux/macOS`, `Windows x64`). The wall-clock `>= 4.0x` speedup gate runs under `#[ignore]` in §2.2 (`aot_bulk_u8_region_copy_speedup_gate`); `13.5x–21.3x` in `README.md`/`CHANGELOG.md`/`ROADMAP.md` reflects author-reported local release measurements. |
| Compact `.rul` lossless roundtrip & token reduction (`68%–85%` reported range) | `CI-measured` (floor) / `Author-reported locally reproducible` (`68%–85%` headline) | `compact_rul_tests::compact_rul_lossless_roundtrip_and_token_reduction_gate` | Default CI enforces bit-identical `.rl` assembly and `>= 55%` character & estimated BPE token reduction on stdlib modules (`68%–85%` reflects author-reported measured range across modules). The `< 2 ms` assemble-overhead timing gate runs under `#[ignore]` in §2.2 (`compact_rul_assemble_overhead_gate`). |
| `Rul-50` offline corpus, reference solutions & negative-mutation oracle integrity (`50/50`) | `CI-measured` | `v09_rul50_tests::test_v09_rul50_corpus_and_oracle_integrity` | 50/50 ASCII tasks, `>= 3` deterministic vectors/task, 50/50 reference `.rul` `Tier 0 == ELF64 AOT`, and 50/50 mutant rejections. |
| 64-program cross-architecture conformance (`50` Rul-50 + `14` Milestone 1–5 exit programs) | `CI-measured` | `v10_conformance_tests::test_v10_cross_arch_50_program_conformance_suite` | Cross-compiles all 64 programs to both `X86_64Linux` and `AArch64Linux` (`ELF64` structural invariants + native `Tier 0 == AOT` parity). |
| Deterministic adversarial & differential fuzzing (`250k` Linux `x86_64`, `50k` macOS ARM64 & Windows x64) | `CI-measured` | `./target/release/rul-bench --fuzz --iterations 250000 --seed 1381321777` (+ `50000` on macOS/Windows; `25000` in `v10_fuzz_tests`) | Seed-reproducible fuzzing of `.rl`, `.rul`, `RLMK`, `RLFF`, and multi-tier differential execution. |
| `9 / 9` symbolic Kani bounded model-checking proofs | `CI-measured` | `verify-kani` job (`cargo kani --lib`, [`src/kani_proofs.rs`](../src/kani_proofs.rs)) | 9 `#[kani::proof]` harnesses covering deserializer overflow, `AffineToken`, region typestate joins, bounds arithmetic, `CapabilityMask`, `RLFX` v1, `RLFF` v2, and `FuncProofBase`. |
| 4-OS native test suites + `wasm32-unknown-unknown` library portability | `CI-measured` | `.github/workflows/ci.yml` (`verify`, `verify-aarch64`, `verify-macos-arm64`, `verify-windows-x64`) | `cargo fmt`, `cargo clippy --all-targets -- -D warnings`, `cargo test --all-targets`, `examples/desktop_host`, and `cargo check --target wasm32-unknown-unknown --lib`. |

> **Wall-clock flake isolation in default CI:** Correctness, parity (`Tier 0 == AOT`, cross-target), trap-`70`/`71`, SIMD/AVX2/ELF-size/`AssertContract`, `verify_program` graph invariants, and `>= 55%` token-reduction assertions all remain enforced in default `cargo test`. Load-sensitive wall-clock latency and speedup assertions (`aot_standalone_elf64_compile_latency_gate`, `tc_core1_verifier_20k_linear_latency_gate`, `tc_core3_brainfuck_compile_latency_gate`, `compact_rul_assemble_overhead_gate`, and `aot_bulk_u8_region_copy_speedup_gate`) run in release mode under `#[ignore]` in §2.2 so noisy shared hosts never trigger spurious PR test failures.

### 2.2 Offline Benchmarks & `#[ignore]` Release Gates (`Author-reported locally reproducible`; Collected by `benchmarks.yml`)

All 18 entries below are registered in [`scripts/collect_benchmarks.py`](../scripts/collect_benchmarks.py) and executed offline (no external API keys) by [`.github/workflows/benchmarks.yml`](../.github/workflows/benchmarks.yml):

| Collector ID | Category | Published Claims & Source Docs | Provenance | Exact Harness (`--lib` / Binary) | Gate Assertion / Prerequisites |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `rul-bench` | `rul-bench` | `~5.8 ns/node` (`5.78 ns/instruction`, `< 60 us` for 10k nodes) verify; `~6.4 us` `ELF64` compile (`817 B`); 10M `f64` (`80 MB`) pipeline: `[A]` `70.66 ms` .. `[C]` `7.32 ms` .. `[D]` `5.91 ms` (`1.24x`, `13.53 GB/s`) .. `[E]` `3.19 ms` (`2.29x`, `25.04 GB/s`) .. `[F]` `1.55 ms` (`4.72x`, `51.53 GB/s`); `BM-HORNER-50` (`3,872 B`, `~20.4 us` compile, `106.58 ms` vs. `107.96 ms` C-8Acc, `3.33x` FMA); `BM-TRANSCENDENTAL-LN-EXP` (`README.md`, `ROADMAP.md`, `docs/new_language_for_AI.md`). | `Author-reported locally reproducible` (+ weekly `CI-measured` artifact) | `./target/release/rul-bench` ([`src/bin/rul_bench.rs`](../src/bin/rul_bench.rs)) | Exact differential parity (`rel_diff <= 1e-9` / `1e-11`); Rust toolchain. |
| `aot_standalone_elf64_compile_latency_gate` | `perf` | Standalone columnar `ELF64` compile latency budget (`< 5 ms` median across 5 release runs). | `Author-reported locally reproducible` (+ weekly `CI-measured` artifact) | `tests::test_aot_standalone_elf64_compile_latency_gate` | Median `total_compile_ns < 5_000_000` (5 ms) after warmup. |
| `tc_core1_verifier_20k_linear_latency_gate` | `linearity` | Single-pass `O(A + N)` control-stack verifier latency over `20,000` arenas x `40,000+` control nodes (`< 100 ms`). | `Author-reported locally reproducible` (+ weekly `CI-measured` artifact) | `tests::test_tc_core1_control_stack_verifier_linear_latency_gate` | Median `verify_program` elapsed `< 100 ms` across 5 release runs. |
| `tc_core3_brainfuck_compile_latency_gate` | `perf` | Brainf\*ck interpreter microsecond-class native compile latency (`< 10 ms`). | `Author-reported locally reproducible` (+ weekly `CI-measured` artifact) | `tc_core3_tests::test_tc_core3_brainfuck_compile_latency_gate` | Median `total_compile_ns < 10_000_000` (10 ms) across 5 release runs. |
| `tc_core4_performance_gate` | `perf` | Five `v0.5` exit programs (`fib`, `quicksort`, `sieve`, `sha256`, `brainfuck`): `1.13x–1.98x` vs. `rustc -O` (`v1.0-rc3`: `1.19x–1.71x`) (`README.md`, `ROADMAP.md`, `CHANGELOG.md`). | `Author-reported locally reproducible` (+ weekly `CI-measured` artifact) | `tc_core4_tests::test_tc_core4_performance_gate` | Byte-identical stdout; ref min `>= 50 ms`; each ratio `<= 2.0x` vs. `rustc -O`. |
| `tc_core4_codegen_time_is_linear` | `linearity` | `v0.5` scalar codegen `~32 ns/node` (`v1.0-rc3`: `48.28 ns/node`, `10.22x` `60k/6k`) (`ROADMAP.md`, `CHANGELOG.md`). | `Author-reported locally reproducible` (+ weekly `CI-measured` artifact) | `tc_core4_tests::test_tc_core4_codegen_time_is_linear` | `codegen_ns <= 20_000 + 50 * N`; `60k/6k <= 15.0x`. |
| `v06_performance_gate` | `perf` | Three linked `v0.6` exit programs (`json_parser` `1.69x`, `kv_store` `1.55x`, `wc_grep` `1.67x` -> `1.55x–1.69x` vs. `rustc -O`) (`README.md`, `ROADMAP.md`). | `Author-reported locally reproducible` (+ weekly `CI-measured` artifact) | `v06_stdlib_tests::test_v06_performance_gate` | Byte-identical stdout; ref min `>= 100 ms`; each ratio `<= 2.0x` vs. `rustc -O`. |
| `v06_linear_verify_link_codegen` | `linearity` | `v0.6` `60k/6k`: `10.01x` verify, `10.48x` link, `10.43x` codegen, `31.17 ns/node` (`ROADMAP.md`). | `Author-reported locally reproducible` (+ weekly `CI-measured` artifact) | `v06_stdlib_tests::test_v06_linear_verify_link_codegen` | `60k/6k <= 15.0x` (verify, link, codegen); `stress_60k <= 50.0 ns/node`. |
| `v07_columnar_bridge_avx2_perf_gate` | `perf` | Bridged `RegionColumn` AVX2 kernel over `32M` `f64` (`488.3 MiB` across two regions, `10` steady-state iters; sized up from `8M` / `128 MiB` so standalone stays `>= 10 ms` on fast CPUs): `0.47x–0.52x` vs. standalone `.rl` AVX2 (`README.md`, `ROADMAP.md`, `docs/rul_spec_v0.md`). | `Author-reported locally reproducible` (+ weekly `CI-measured` artifact) | `v07_columnar_bridge_tests::test_v07_columnar_bridge_avx2_perf_gate` | `ratio_loop <= 1.15x`; standalone `>= 10 ms`; **requires AVX2 on `x86_64`**. |
| `v07_performance_gate` | `perf` | Four linked `v0.7` exit programs (`cat` `512 MiB`, `wc` & `grep` `6.4M` lines / `~397 MiB`, `csv_agg` `5.5M` rows / `~101 MiB`; `cat` `0.96x–1.08x`, `wc` `1.06x`, `grep` `0.78x–0.82x`, `csv_agg` `1.06x–1.14x` -> `0.78x–1.14x` vs. `rustc -O`) (`README.md`, `ROADMAP.md`, `docs/rul_spec_v0.md`). | `Author-reported locally reproducible` (+ weekly `CI-measured` artifact) | `v07_exit_tests::test_v07_performance_gate` | Byte-identical outputs; ref min `>= 100 ms`; each ratio `<= 2.0x`; **requires AVX2 on `x86_64`** (`csv_agg`). |
| `v07_linear_verify_link_codegen` | `linearity` | `v0.7` `60k/6k`: `10.38x` verify, `10.37x` link, `10.49x` codegen, `45.03 ns/node` (`ROADMAP.md`, `docs/rul_spec_v0.md`). | `Author-reported locally reproducible` (+ weekly `CI-measured` artifact) | `v07_exit_tests::test_v07_linear_verify_link_codegen` | `60k/6k <= 15.0x`; `stress_60k <= 50.0 ns/node`. |
| `v08_http_kv_vs_go_and_axum_gate` | `perf` | 4-worker HTTP/1.1 `keep-alive` KV (`63,152 B` `ELF64`, `807.50 us` compile): **`1.32x–2.84x` RPS (`0.19x–0.71x` p99) vs. Go `net/http`** and **`1.42x–2.30x` RPS (`0.34x–0.63x` p99) vs. Rust `axum`** (see §2.3 below). | `Author-reported locally reproducible` (+ weekly `CI-measured` artifact) | `v08_exit_tests::test_v08_http_kv_vs_go_and_axum_gate` | `ELF64 <= 64 KiB`, compile `< 1.0 ms`, `RPS >= 0.85x`, `p99 <= 1.50x`; **requires Go `1.27` + pre-fetched `rust_axum` Cargo cache**. |
| `v08_linear_verify_link_codegen` | `linearity` | `v0.8` `60k/6k`: `10.09x` verify, `10.65x` link, `9.88x` codegen, `41.33 ns/node` (`ROADMAP.md`, `CHANGELOG.md`). | `Author-reported locally reproducible` (+ weekly `CI-measured` artifact) | `v08_exit_tests::test_v08_linear_verify_link_codegen` | `60k/6k <= 15.0x`; `stress_60k <= 50.0 ns/node`. |
| `v09_linear_verify_link_codegen` | `linearity` | `sqlite_service` (`61,768 B` dynamic `ELF64`, `877.44 us` compile); `v0.9` `60k/6k`: `10.41x` verify, `10.27x` link, `9.60x` codegen, `43.38 ns/node` (`ROADMAP.md`, `CHANGELOG.md`, `docs/rul_spec_v0.md`). | `Author-reported locally reproducible` (+ weekly `CI-measured` artifact) | `v09_exit_tests::test_v09_linear_verify_link_codegen` | `sqlite_service <= 64 KiB` & `< 1.0 ms`; `60k/6k <= 15.0x`; `stress_60k <= 50.0 ns/node`. |
| `v10_linear_verify_link_codegen_both_archs` | `linearity` | Both-arch `60k/6k`: `10.34x` verify, `10.24x` link, `x86_64` `9.26x` (`47.18 ns/node`), `AArch64` `8.64x` (`48.31 ns/node`); `http_kv` `63,152 B`/`59,416 B`, `sqlite_svc` `61,768 B`/`57,672 B` (`CHANGELOG.md`, `ROADMAP.md`). | `Author-reported locally reproducible` (+ weekly `CI-measured` artifact) | `v10_conformance_tests::test_v10_linear_verify_link_codegen_both_archs` | Both targets `<= 64 KiB` for servers, `60k/6k <= 15.0x`, `stress_60k <= 50.0 ns/node`. |
| `compact_rul_assemble_overhead_gate` | `perf` | Compact `.rul` assembly overhead vs. canonical `.rul` across `ws_frame`, `http_client`, `json_tape`, and `sqlite_stmt` (`< 2 ms` extra). | `Author-reported locally reproducible` (+ weekly `CI-measured` artifact) | `compact_rul_tests::compact_rul_assemble_overhead_gate` | Median `extra_ns < 2_000_000` (2 ms) per gated stdlib module. |
| `aot_bulk_u8_region_copy_speedup_gate` | `perf` | Bulk `u8x1` AOT copy speedup (`64 x 1 MiB = 64 MiB` vs. forced scalar loop; `13.5x–21.3x` local headline in `README.md`/`CHANGELOG.md`/`ROADMAP.md`). | `Author-reported locally reproducible` (+ weekly `CI-measured` artifact) | `v12_optimizer_bulk_tests::aot_bulk_u8_region_copy_speedup_gate` | Median `speedup >= 4.0x` across 3 alternating release runs (`== 77` parity). |
| `zonemap_multicolumn_1m_release_speedup` | `perf` | 1M-row multi-column `MaskAnd` zone-map tile pruning speedup (`~95%` tiles skipped). | `Author-reported locally reproducible` (+ weekly `CI-measured` artifact) | `v13_multicolumn_zonemap_tests::zonemap_multicolumn_1m_release_speedup` | Asserts `pruned >= 900` tiles and `med_zm < med_no`. |

> **Additional standalone benchmark (`perf/c-vs-rul/`):** [`perf/c-vs-rul/bench.sh`](../perf/c-vs-rul/bench.sh) compares C intrinsics / `-O3 -ffast-math` auto-vectorization against Rul Tier-2 and standalone AOT on an `N = 8,388,608` (`64 MiB`) `f64` kernel. The Apple Silicon sample numbers in [`perf/c-vs-rul/README.md`](../perf/c-vs-rul/README.md) are **`Author-reported locally reproducible`** (`cd perf/c-vs-rul && ./bench.sh`).

### 2.3 Reconciliation of `v0.8` HTTP/1.1 KV Benchmark Figures

Earlier summaries in `README.md` cited mismatched shorthand ranges (`1.73x–2.84x` RPS / `0.19x–0.40x` p99 vs. Go and `1.10x–2.30x` RPS vs. Axum). The two author-reported `x86_64` release runs recorded verbatim in [`CHANGELOG.md`](../CHANGELOG.md), [`ROADMAP.md`](../ROADMAP.md), and [`docs/rul_spec_v0.md`](./rul_spec_v0.md) (4 workers, 64 persistent `keep-alive` connections, `120,000` mixed `50% GET / 40% PUT / 10% DELETE` requests across `4,096` keys with 64-byte values, median of 5 runs after warmup) are:

| Run | Rul `ELF64` AOT | Go `net/http` (`GOMAXPROCS=4`) | Rust `axum` (4-worker `tokio`) | Rul vs. Go | Rul vs. Rust `axum` |
| :--- | ---: | ---: | ---: | :---: | :---: |
| **Primary run** | `109,823.6 RPS` (`p50 = 402.8 us`, `p99 = 2,415.9 us`, `63,152 B`, `807.50 us` compile) | `38,701.9 RPS` (`p50 = 967.0 us`, `p99 = 12,840.8 us`, `8.88 MB`) | `47,648.6 RPS` (`p50 = 948.8 us`, `p99 = 7,037.8 us`, `1.49 MB`) | **`2.84x` RPS**, **`0.19x` p99** | **`2.30x` RPS**, **`0.34x` p99** |
| **Alternate lower-load run** | `85,812.8 RPS` (`p99 = 3,465.9 us`) | `65,077.4 RPS` (`p99 = 4,890.8 us`) | `60,630.0 RPS` (`p99 = 5,465.7 us`) | **`1.32x` RPS**, **`0.71x` p99** | **`1.42x` RPS**, **`0.63x` p99** |
| **Canonical synchronized range** | `85.8k–109.8k RPS` | — | — | **`1.32x–2.84x` RPS (`0.19x–0.71x` p99)** | **`1.42x–2.30x` RPS (`0.34x–0.63x` p99)** |

[`README.md`](../README.md) is now synchronized to this exact canonical range.

### 2.4 External Live-LLM Synthesis Benchmark (`External live-LLM without archived raw transcripts`)

| Published Claim | Provenance | Harness | Caveats & Archival Status |
| :--- | :--- | :--- | :--- |
| `Rul-50` live LLM synthesis: `pass@1 = 96.0%` (`48/50`), `pass@2 = 98.0%` (`49/50`), independent run `pass@1 = 98.0%` (`49/50`) (`README.md`, `CHANGELOG.md`, `ROADMAP.md`, [`docs/RUL_50_BENCHMARK_V0_9.md`](./RUL_50_BENCHMARK_V0_9.md)) | **`External live-LLM without archived raw transcripts`** (offline 50/50 corpus & oracle integrity is `CI-measured`) | `v09_rul50_tests::test_v09_rul50_live_llm_pass_at_1_gate` | Requires external `claude -p --model sonnet` CLI credentials; raw LLM prompt/response transcripts and exact provider model-snapshot IDs are not archived in this repository; excluded from secretless CI. |

---

## 3. Exact Local Reproduction Commands

### 3.1 Using the Unified Offline Collector (`scripts/collect_benchmarks.py`)

`scripts/collect_benchmarks.py` uses Python 3 standard library only (no `pip` packages) and emits `results.json`, `summary.md`, and per-benchmark raw logs under `<out-dir>/logs/<id>.log`:

```bash
# Inspect all 18 catalog entries and hardware/toolchain prerequisites
python3 scripts/collect_benchmarks.py --list

# Preview environment metadata and exact commands without executing cargo benchmarks
python3 scripts/collect_benchmarks.py --dry-run --out-dir benchmark-artifacts

# Build release binaries first (recommended so `rul-bench` runs the compiled binary directly)
cargo build --release --bins

# Run by suite: `rul-bench`, `linearity`, `perf`, or `all`
python3 scripts/collect_benchmarks.py --suite rul-bench --out-dir benchmark-artifacts
python3 scripts/collect_benchmarks.py --suite linearity --out-dir benchmark-artifacts
python3 scripts/collect_benchmarks.py --suite perf --out-dir benchmark-artifacts
python3 scripts/collect_benchmarks.py --suite all --out-dir benchmark-artifacts

# Run specific allowlisted benchmark ID(s) only (add --non-gating to keep exit code 0 on noisy hosts)
python3 scripts/collect_benchmarks.py \
  --only tc_core4_codegen_time_is_linear,v10_linear_verify_link_codegen_both_archs \
  --out-dir benchmark-artifacts \
  --non-gating
```

### 3.2 Direct Manual Commands by Benchmark Group

**1. Columnar & AOT suite (`rul-bench` and `perf/c-vs-rul`):**

```bash
cargo build --release --bin rul-bench
./target/release/rul-bench

# Optional standalone C-vs-Rul 64 MiB columnar comparison (requires `cc` and `python3`)
(cd perf/c-vs-rul && ./bench.sh)
```

**2. `v0.5`–`v1.3` offline `#[ignore]` performance, latency, and linearity gates:**

```bash
# Core compile-latency, 20k-arena verifier latency, Compact .rul overhead, and 64 MiB bulk-copy speedup gates
cargo test --release --lib tests::test_aot_standalone_elf64_compile_latency_gate -- --exact --ignored --nocapture --test-threads=1
cargo test --release --lib tests::test_tc_core1_control_stack_verifier_linear_latency_gate -- --exact --ignored --nocapture --test-threads=1
cargo test --release --lib tc_core3_tests::test_tc_core3_brainfuck_compile_latency_gate -- --exact --ignored --nocapture --test-threads=1
cargo test --release --lib compact_rul_tests::compact_rul_assemble_overhead_gate -- --exact --ignored --nocapture --test-threads=1
cargo test --release --lib v12_optimizer_bulk_tests::aot_bulk_u8_region_copy_speedup_gate -- --exact --ignored --nocapture --test-threads=1

# v0.5 Turing-complete core vs rustc -O + O(N) codegen linearity
cargo test --release --lib tc_core4_tests::test_tc_core4_performance_gate -- --exact --ignored --nocapture --test-threads=1
cargo test --release --lib tc_core4_tests::test_tc_core4_codegen_time_is_linear -- --exact --ignored --nocapture --test-threads=1

# v0.6 linked stdlib exit programs vs rustc -O + O(N) verify/link/codegen
cargo test --release --lib v06_stdlib_tests::test_v06_performance_gate -- --exact --ignored --nocapture --test-threads=1
cargo test --release --lib v06_stdlib_tests::test_v06_linear_verify_link_codegen -- --exact --ignored --nocapture --test-threads=1

# v0.7 Linux systems I/O + AVX2 columnar bridge (on x86_64, verify AVX2 first!)
grep -m1 -w avx2 /proc/cpuinfo   # must match on x86_64 Linux for the two AVX2 gates below
cargo test --release --lib v07_columnar_bridge_tests::test_v07_columnar_bridge_avx2_perf_gate -- --exact --ignored --nocapture --test-threads=1
cargo test --release --lib v07_exit_tests::test_v07_performance_gate -- --exact --ignored --nocapture --test-threads=1
cargo test --release --lib v07_exit_tests::test_v07_linear_verify_link_codegen -- --exact --ignored --nocapture --test-threads=1

# v0.8 linearity, v0.9 linearity, v1.0 both-arch linearity, and v1.3 multi-column zone-map
cargo test --release --lib v08_exit_tests::test_v08_linear_verify_link_codegen -- --exact --ignored --nocapture --test-threads=1
cargo test --release --lib v09_exit_tests::test_v09_linear_verify_link_codegen -- --exact --ignored --nocapture --test-threads=1
cargo test --release --lib v10_conformance_tests::test_v10_linear_verify_link_codegen_both_archs -- --exact --ignored --nocapture --test-threads=1
cargo test --release --lib v13_multicolumn_zonemap_tests::zonemap_multicolumn_1m_release_speedup -- --exact --ignored --nocapture --test-threads=1
```

For an optional local measurement, compare min/max alone with `ArenaZoneMap::build_with_bloom` on one million rows. Every block spans the key `63`, but only 49 of 977 blocks contain it. The test reports median build and Tier 2 query times separately over 21 samples. It checks the exact result and the number of skipped blocks without a timing threshold. Blocks with many distinct values can saturate the Bloom filter.

```bash
cargo test --release --lib v13_multicolumn_zonemap_tests::zonemap_bloom_1m -- --exact --ignored --nocapture --test-threads=1
```

**3. `v0.8` HTTP/1.1 KV head-to-head vs. Go `net/http` and Rust `axum` (extra prerequisites):**

`perf/v0_8_bench/go_net_http/go.mod` targets **Go `1.27`** and `test_v08_http_kv_vs_go_and_axum_gate` compiles the isolated `rust_axum` crate with `cargo build --release --offline`, so you must pre-fetch its locked dependencies once before running the test:

```bash
go version   # requires Go 1.27+ (matching perf/v0_8_bench/go_net_http/go.mod)
cargo fetch --locked --manifest-path perf/v0_8_bench/rust_axum/Cargo.toml
cargo test --release --lib v08_exit_tests::test_v08_http_kv_vs_go_and_axum_gate -- --exact --ignored --nocapture --test-threads=1
```

**4. Default CI checks (already run on every PR/push):**

```bash
cargo test --all-targets
cargo build --release --bins
./target/release/rul-bench --fuzz --iterations 250000 --seed 1381321777
cargo kani --lib   # requires Kani installed locally
```

**5. External live-LLM `Rul-50` gate (requires authenticated local `claude` CLI or `RUL50_LLM_CMD`):**

```bash
cargo test --release --lib v09_rul50_tests::test_v09_rul50_live_llm_pass_at_1_gate -- --exact --ignored --nocapture --test-threads=1
```

---

## 4. Scheduled Non-Gating CI Workflow (`.github/workflows/benchmarks.yml`)

- **Schedule & manual runs**: [`.github/workflows/benchmarks.yml`](../.github/workflows/benchmarks.yml) runs on a weekly schedule and supports on-demand `workflow_dispatch` runs selecting `all`, `rul-bench`, `linearity`, or `perf` (for single-gate local runs, pass an allowlisted `--only` subset directly to `scripts/collect_benchmarks.py`).
- **Artifacts & Step Summary**: Each run executes [`scripts/collect_benchmarks.py`](../scripts/collect_benchmarks.py), writes the Markdown table from `summary.md` to `$GITHUB_STEP_SUMMARY`, and uploads the full artifact bundle (`results.json` with commit SHA, runner OS, CPU model/core count/AVX2 flag, toolchain versions, exact commands, and parsed metrics, plus verbatim raw logs in `logs/<id>.log`). Anyone can inspect the summary or download the raw JSON and logs directly from the GitHub Actions run page.
- **Why the benchmark workflow is non-gating**: Several `#[ignore]` release gates assert tight bare-metal ceilings (for example, `<= 50.0 ns/node` AOT codegen on `stress_60k`, `<= 1.15x` steady-state AVX2 bridge ratio, `<= 2.0x` wall time vs. `rustc -O`, or `>= 0.85x` loopback RPS). Multi-tenant virtualized CI runners experience CPU steal, turbo-boost variance, and noisy-neighbor jitter that can transiently trip bare-metal ceilings without indicating a compiler regression. Running with `--non-gating` publishes transparent `CI-measured` telemetry and raw logs without causing spurious PR merge blocks.
- **Why `test_v09_rul50_live_llm_pass_at_1_gate` is excluded from secretless CI**: The live `Rul-50` gate requires external LLM API credentials (`claude -p --model sonnet`), incurs third-party inference cost, and depends on non-deterministic hosted model snapshots. Public secretless CI therefore runs only the deterministic offline integrity gate (`test_v09_rul50_corpus_and_oracle_integrity` in `ci.yml`) and explicitly records `v09_rul50_tests::test_v09_rul50_live_llm_pass_at_1_gate` in `excluded_live_llm_gates` inside every generated `results.json`.
