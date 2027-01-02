# Changelog

All notable changes to the **Rul** (`.rl`) binary representation, verifier, 3-Tier execution engine, and cross-OS native AOT compilers (`ELF64`, `Mach-O 64`, `PE32+`) are documented in this file.

## [1.3.6] — 2027-01-02

Maintenance release on top of `v1.3.5` fixing `x86_64` x87 `Exp` accuracy under 53-bit precision on Windows x64 and shared-library hosts (`#165`), hardening Linux CI disassembly and `io_uring` / subprocess test reliability (`#166`, `#167`), and updating `SECURITY.md` for `v1.3.x` (`#168`). No `.rl` format change, no new opcode, `#![forbid(unsafe_code)]`, zero external crates.

**Numerical & portability notes**:
- Closes the `v1.3.5` known limitation (`#165`): scalar `Exp`, columnar `Exp` scalar tails, and `--target-cpu baseline` columnar `Exp` fallback now stay within `<= 2` ULP across `[-700, 700]` on Windows x64 (where processes start at 53-bit x87 precision) and in C-ABI shared libraries (`.so`/`.dll`) regardless of the host's x87 control word, while restoring the caller's x87 control word before return.
- Linux `x86_64` standalone executables keep byte-identical machine code (`0` byte delta vs `v1.3.5`).

### Fixed
- **`x86_64` x87 `Exp` precision on Windows x64 and shared libraries ([`src/aot.rs`](src/aot.rs), [`tests/x87_exp_precision.rs`](tests/x87_exp_precision.rs); `#165`, `#171`)**:
  - In `emit_x87_exp_slot` (covering scalar `Exp`, columnar `Exp` tails, and baseline columnar `Exp` fallback), Windows x64 PE32+ targets and x86_64 shared libraries now save the caller's x87 control word (`fnstcw`), load `0x037F` (64-bit precision, round-to-nearest-even, exceptions masked) around the finite x87 sequence, and restore the original control word (`fldcw`) before returning, keeping 16-byte stack alignment with zero red-zone writes.
  - Added native Windows/Linux executable ULP tests (`<= 2` ULP across `[-1, 1]`, `[-20, 20]`, `[-700, 700]`, and special values), shared-library C host tests verifying 53-bit (`0x027F`) and non-default rounding (`0x067F`) caller CW preservation, and `llvm-objdump` disassembly checks.
- **Linux CI machine-code disassembly coverage and intermittent `io_uring` tests ([`.github/workflows/ci.yml`](.github/workflows/ci.yml), [`src/fuzz_harness.rs`](src/fuzz_harness.rs), [`src/v13_uring_acked_bytes_tests.rs`](src/v13_uring_acked_bytes_tests.rs), [`src/v13_uring_multishot_tests.rs`](src/v13_uring_multishot_tests.rs); `#166`, `#169`)**:
  - Installed `llvm` in the Linux `x86_64` `verify` job and removed silent `llvm-objdump` skips across all 16 disassembly test modules on Linux CI (always failing on non-zero `llvm-objdump` exit status on every OS).
  - Updated `build_tcp_pressure` to proceed when `FILLER_CAP` is reached above the kernel's `tcp_mem[1]` pressure threshold, and updated `test_v13_multishot_polls_before_sleeping_only_for_fast_peers` to check `poll_state` so busy-host packet pre-delivery is not miscounted as an active poll burst.
- **Linux `ETXTBSY` subprocess retry helper in test suite ([`src/test_exec_retry.rs`](src/test_exec_retry.rs), [`src/issue_report.rs`](src/issue_report.rs); `#167`, `#170`)**:
  - Consolidated transient `ETXTBSY` (`os error 26` / `ExecutableFileBusy`) retries into a bounded `#[cfg(test)]` helper used by `issue_report` and freshly compiled test binary runners across the test suite, keeping production `run_bounded_command` unchanged and printing full error details in `issue_report` test assertions.

### Documentation
- **Updated security policy for `v1.3.x` ([`SECURITY.md`](SECURITY.md); `#168`)**:
  - Updated supported versions, all four native AOT targets, shared-library/linker/optimizer scope, and `RulProgram::from_rl_bytes` API references.

## [1.3.5] — 2027-01-02

Patch release on top of `v1.3.4` completing portable `--target-cpu baseline` `x86_64` compatibility down to SSE2-only CPUs (including `qemu64`, `kvm64`, Core 2 Conroe, Nehalem, and AVX-only Sandy Bridge / Ivy Bridge) and fixing `Exp(±inf)` in the x87 scalar/tail path (`#158`, `#159`, `#156`). No `.rl` format change, no new opcode, `#![forbid(unsafe_code)]`, zero external crates.

**Numerical & portability notes**:
- On `x86_64` CPUs without AVX2, columnar `Ln` and `Exp` take the x87 scalar fallback, which can differ from the 256-bit AVX2 path in the last bits (measured on Linux: up to `1` ULP for `Ln` and up to `2` ULP for `Exp`).
- Known limitation, also present in `v1.3.4`: Windows x64 starts processes with the x87 unit at 53-bit precision, where scalar, tail, and fallback `Exp` lose accuracy as `|x|` grows (up to about `350` ULP for `|x| <= 700`). `Ln` and the AVX2 path are not affected (`#165`).
- In `ReduceMin` and `ReduceMax` over mixed signed zeros (`+0.0` / `-0.0`), the sign of zero can differ between the vector and scalar fallback paths; Rul comparisons treat `+0.0` and `-0.0` as equal.

### Added
- **`AotCpuFeatures::avx` flag ([`src/aot_cpu.rs`](src/aot_cpu.rs); `#156`, `#163`)**:
  - Track `x86_64` `AVX` separately from `AVX2` across `baseline`, `x86-64-v3`/`v4`, `detect_host()` (`--target-cpu=native`), `has_any_x86_64()`, and alphabetical `canonical_summary()`.

### Fixed
- **Scalar and tail `Exp(+inf)` / `Exp(-inf)` no longer return `NaN` on `x86_64` ([`src/aot.rs`](src/aot.rs), [`tests/x87_exp_inf.rs`](tests/x87_exp_inf.rs); `#158`, `#160`)**:
  - `emit_x87_exp_slot` now handles `+inf -> +inf` and `-inf -> +0.0` before the x87 `frndint`/`fsub` range-reduction step, matching Tier 0 and `AArch64` across scalar code, `RegionColumn` kernels, and flat columnar pipelines on both `baseline` and `x86-64-v3`.
- **Portable `--target-cpu baseline` no longer emits unguarded SSE4.1 `roundsd` ([`src/aot.rs`](src/aot.rs), [`tests/baseline_sse41_roundsd.rs`](tests/baseline_sse41_roundsd.rs); `#159`, `#162`)**:
  - Under `baseline` (and any `x86_64` profile with `sse4_1 == false`), scalar, columnar pre/post-reduce, `RegionColumn` tail, and flat pipeline `Floor` and `Ceil` lower via x87 `fnstcw`/`fldcw`/`frndint` (preserving all GPRs, XMM registers, caller FCW, and 16-byte stack alignment with no red-zone writes), and `Cast (F64 -> U8)` lowers via pure SSE2 range checks plus `cvttsd2si`.
  - Profiles with `sse4_1 == true` (`x86-64-v3`, `x86-64-v4`, and `native` on SSE4.1 hosts) continue emitting `roundsd` directly.
- **Portable `--target-cpu baseline` gates AVX/AVX2 in columnar pipelines at run time ([`src/aot.rs`](src/aot.rs), [`src/aot_cpu.rs`](src/aot_cpu.rs), [`src/aot_fma.rs`](src/aot_fma.rs), [`src/columnar_baseline_tests.rs`](src/columnar_baseline_tests.rs); `#156`, `#163`)**:
  - Split `SC_CPU_FEAT_AVX` and `SC_CPU_FEAT_AVX2` from `SC_CPU_FEAT_FMA` and `SC_CPU_FEAT_SHA256` with `OSXSAVE` + `XGETBV(0)` YMM checks, gating `RegionColumn` and flat columnar vector loops before any `YMM` load or `vzeroupper` and branching to the existing scalar loop when the host CPU lacks `AVX` (or `AVX2` for `Ln`, `Exp`, and `BoolMask` column loads).
  - Removed the unconditional `vzeroupper` from the `RegionColumn` epilogue so non-AVX CPUs execute cleanly even for empty (`n == 0`) inputs and across repeated multi-threaded `.so`/`.dll` invocations.
  - Reused `.so`/`.dll` call contexts keep the cached CPU feature word, so each context runs `cpuid` once instead of once per exported call (exported `Exp` and `Ln` kernels over small arrays are also faster than in `v1.3.4`).
  - `x86-64-v3`, `x86-64-v4`, and `native` on an AVX2 host emit no runtime AVX/AVX2 checks.

## [1.3.4] — 2027-01-01

Patch release on top of `v1.3.3`: faster native AOT output on `x86_64` and `AArch64` (hardware lowering, register caching, inlining, a Linux `io_uring` backend), `>=`/`<=` fusion in the Tier 2 engine, a faster `stdlib/json_tape.rul`, three correctness fixes (`#150`, `#134`, `#151`), and a smaller published crate. No `.rl` format change, no new opcode, `#![forbid(unsafe_code)]`, zero external crates.

**Upgrade notes**:
- Linux programs that use epoll now run on an `io_uring` backend by default, with automatic fallback to `epoll`. Set `RUL_IO_URING=0` to force `epoll`.
- A conditional sum over more than `1024` elements in the Tier 2 engine without a zone map can differ from `v1.3.3`, and from Tier 0 and Tier 1, on data where the summation order matters. Usually only the last bits differ; when the true sum is close to zero, the relative difference can be much larger (`#134`).
- Anonymous mappings of `2 MiB` and more are now advised `MADV_NOHUGEPAGE` on Linux. This lowers resident memory when the host has THP set to `always`, but page-strided access over large `f64` arrays can be slower (`#131`).

### Added
- **Deploy-time CPU specialization ([`src/aot_cpu.rs`](src/aot_cpu.rs), [`src/aot.rs`](src/aot.rs), [`src/aot_aarch64.rs`](src/aot_aarch64.rs); `#141`, `#143`)**:
  - `rul build` and `rul run` accept `--target-cpu=<profile>` (`baseline` by default, `native`, `x86-64-v3`, `x86-64-v4`, their `+sha` variants, `armv8.2-a+crypto`), with matching library APIs (`AotCompileOptions`, `AotCpuFeatures`, `TargetCpu`). Invalid or mismatched profiles fail with `AotError::InvalidTargetCpu`. Default output is unchanged by this option.
- **Linux `io_uring` backend ([`src/aot_io_uring.rs`](src/aot_io_uring.rs); `#142`, `#144`, `#148`, `#149`)**:
  - Batched, fixed-buffer socket I/O behind the existing epoll, read, write, and close opcodes on `x86_64` and `AArch64`, with multishot receive and a provided buffer ring where the kernel supports them, and automatic fallback when it does not.

### Changed
- **Tier 2 `>=`, `<=`, and `<` predicates use the fused kernel ([`src/engine.rs`](src/engine.rs); `#132`, contributed by `@tuannx`)**: the canonical `CmpGt`/`CmpLt` + `CmpEq` + `MaskOr` shapes and `CmpLt` now fuse like `CmpGt`, with consistent zone-map pruning for `NaN` and signed zero.
- **32-bit rotate lowering and huge-page advice (`#129`, `#131`)**: proven `(x >> k) | (x << (32 - k))` idioms become one rotate instruction, and large anonymous mappings on Linux are advised `MADV_NOHUGEPAGE`.
- **SIMD byte scan and copy (`#129`, `#130`)**: canonical `u8` scan loops and copy loops with a redundant cast pair lower to SSE2 and NEON.
- **Inlining and local forwarding ([`src/optimizer.rs`](src/optimizer.rs); `#129`, `#135`)**: `--optimize` inlines small leaf and wrapper functions within fixed growth caps and removes redundant `LocalSet`/`LocalGet` pairs.
- **Linux vDSO `SysClockGettime` (`#136`, `#137`)**: standalone Linux executables read the clock through the vDSO, with a syscall fallback. The pull request measured `101.98` ns per call before and `12.21` ns after on `x86_64`.
- **Hot-loop local register caching (`#136`, `#138`)**: `O(N)` caching of loop locals in free registers on `x86_64` and `AArch64`.
- **SHA-256 hardware lowering (`#139`, `#140`)**: canonical block compression functions use `SHA-NI` or ARMv8 Crypto, with a scalar fallback. The pull request measured `618.23` ns per call before and `91.30` ns after on an i7-1195G7.
- **Faster `stdlib/json_tape.rul` hot paths (`#145`, `#146`)**, in pure Rul.
- **Word peephole and dead-function elimination (`#148`, `#149`)**: x86_64 fuses contiguous byte sequences into 4 and 8 byte accesses, and `rul link --optimize` removes unreferenced functions from executables that have no named or exported functions.
- **Smaller published crate (`#133`)**: benchmarks, performance data, assets, CI files, and scripts are no longer packaged.

### Fixed
- **`io_uring` no longer drops acknowledged bytes on close ([`src/aot_io_uring.rs`](src/aot_io_uring.rs); `#150`, `#152`)**:
  - `SysWrite` could acknowledge a small staged write before its send had completed, and `SysClose`, closing the epoll instance, or exiting then discarded up to `4096` unsent bytes. A write is now acknowledged early only while the socket send buffer can take all of it, the close and exit paths hand any remainder to the kernel without blocking, and `SysClose` returns `-EIO` when it cannot. A program that exits without closing its sockets gets no such error.
- **Conditional sums are bit-identical with and without a zone map ([`src/engine.rs`](src/engine.rs), [`src/bin/rul.rs`](src/bin/rul.rs); `#134`, `#154`, reported by `@tuannx`)**:
  - The Tier 2 fused predicated kernel now folds a sum tile by tile (`1024` elements) without a zone map, as it already did with one. This changes results for more than `1024` elements: an unzoned conditional sum in Tier 2 can differ from `v1.3.3` and from Tier 0 and Tier 1 on data where the summation order matters. Usually only the last bits differ; when the true sum is close to zero, the relative difference can be much larger.
  - `rul run` and `autotune_schedule` now fall back to comparing Tier 2 against Tier 0 evaluated in Tier 2's tile addition order when whole-column Tier 0 differs on heavy-cancellation inputs, so balanced near-zero sums no longer trigger false differential failures while out-of-tolerance errors still fail.
- **AOT output no longer requires FMA3 below `x86-64-v3` ([`src/aot.rs`](src/aot.rs), [`src/aot_fma.rs`](src/aot_fma.rs); `#151`, `#155`)**:
  - `rul build` with `--target-cpu` `baseline` (the default) emitted FMA3 instructions unconditionally, so the binary raised `SIGILL` on an `x86_64` CPU without FMA3. It now checks at run time and falls back to a correctly rounded software FMA. `v3`, `v4`, and `native` on an FMA3 host emit the FMA3 instructions directly, without a check.
  - Baseline binaries that use `Fma`, `Ln`, or `Exp` grow by roughly `950`–`1,250` B fixed plus `220`–`245` B per FMA site. On an FMA3 host (`i7-1195G7`), `v3`/`v4`/`native` and non-FMA `baseline` binaries are byte-identical (`+0%`), scalar `baseline` FMA loops add `0.05%`–`4.6%`, and dense columnar `baseline` FMA loops add roughly `0.26` ns per vector FMA.
  - Remaining limitation: columnar programs at `baseline` still need AVX, and `Ln`/`Exp` and boolean mask loads there still need AVX2 (`#156`).

## [1.3.3] — 2026-12-24

Patch release on top of `v1.3.2` with two correctness fixes: the verifier now rejects writes to a region slot inherited as `pre=leased, post=leased` (`#124`), and the x86_64 bulk `u8` copy writes the same prefix as Tier 0 before it traps (`#125`). No `.rl` format change, no new opcode, `#![forbid(unsafe_code)]`, zero external crates.

**Compatibility**: a program that verified under `v1.3.2` but writes a slot it declares `pre=leased, post=leased` is now rejected with `InvalidRegionEffect`.

### Fixed
- **A slot inherited as leased cannot be written ([`src/verifier.rs`](src/verifier.rs), [`src/v13_inherited_lease_tests.rs`](src/v13_inherited_lease_tests.rs), [`docs/rul_spec_v0.md`](docs/rul_spec_v0.md); `#124`, `#127`)**:
  - A function declaring `pre=leased, post=leased` on a slot (including `CallerBufRo` exports) could end the caller's read lease, write, reallocate or move the slot, and retake the lease before returning, while the caller still assumed the data was unchanged.
  - Such a slot is now read-only for the whole function. `RegionEndLease` and `RegionLease` on it stay valid, but any write, reallocation or move, directly or through a callee, fails with `InvalidRegionEffect`. `TaskSpawn` does not count as a write, because a worker has its own regions.
  - The check stays a single O(N) pass. Forward, recursive and not yet verified callees are assumed to write their whole footprint except the slots they declare `pre=leased, post=leased`, so a valid program can be rejected when such a callee only reads. Imported callees are checked when the linker verifies the linked image.
- **x86_64 bulk `u8` copy writes the Tier 0 prefix before trapping ([`src/aot.rs`](src/aot.rs), [`src/v13_bulk_copy_trap_parity_tests.rs`](src/v13_bulk_copy_trap_parity_tests.rs); `#125`, `#126`)**:
  - On x86_64 (Linux and Windows) the bulk copy stub raised trap `71` (out of bounds) or `70` (`LoopBound` exceeded) before storing any byte, while Tier 0 and AArch64 store every iteration that precedes the trap. Callers of a shared library could see the difference in their destination buffer.
  - The stub now copies exactly the bytes the scalar loop would have written, then raises the pending trap. Copies that do not trap are unchanged; the shared stub grows by 16 bytes.

## [1.3.2] — 2026-12-23

Stabilization, columnar analytics, and MCP protocol release on top of `v1.3.1`: adds multi-column `ArenaZoneMap` predicate pruning with opt-in per-tile Bloom filters (`#99`, `#108`), `Sync` per-tile `TileDecodeProvider` on `VerifiedProgram` (`#115`), `stdlib/group_by.rul` (17th stdlib module / 20 embedded MCP resources) plus pair-emitting hash join and constant-set membership CAS primitives (`#101`, `#105`, `#107`), `rul-mcp` protocol negotiation, `server/discover`, tool annotations, and cache hints (`#116`), non-gating Benchmarks CI and release-gate isolation (`#104`, `#106`, `#118`), and fixes for non-blocking `SysConnect` `-EINPROGRESS` across all backends (`#119`), canonical decompiler `output <idx>` and symbolic names (`#109`, `#111`), `hash_join_sum_i64` key mixing (`#112`), OpenSSL error-queue draining in `stdlib/tls.rul` (`bf422e1`), and `rul-bench` parity (`#114`). **Zero `.rl` binary format changes** (`v1.0` `minor = 0` and `v1.1` `minor = 1` unchanged), no new opcode, `#![forbid(unsafe_code)]`, and zero external crates in root `Cargo.toml`.

### Added
- **`rul-mcp` protocol negotiation, `server/discover`, tool annotations, and cache metadata ([`src/mcp.rs`](src/mcp.rs); `#116`, `#121`, Discussion `#100`)**:
  - `initialize` answers the client's `protocolVersion` when it is `2024-11-05`, `2025-03-26`, `2025-06-18`, or `2025-11-25`, answers `2025-11-25` for any other version string, and still answers `2024-11-05` when no version is sent. It never returns `2026-07-28`.
  - New `server/discover` returns `supportedVersions`, `capabilities`, `instructions`, `resultType: "complete"`, and `serverInfo` under `_meta["io.modelcontextprotocol/serverInfo"]`.
  - A request whose `params._meta["io.modelcontextprotocol/protocolVersion"]` is not a supported version fails with JSON-RPC error `-32022` (`data.supported`, and `data.requested` cut to 64 characters). `initialize`, `ping`, and notifications ignore it.
  - Every tool in `tools/list` carries `annotations.readOnlyHint`: `true` for the 4 tools that only read embedded data or analyze their input (`rul_isa_reference`, `rul_diagnose_and_repair_hint`, `rul_decompile_and_inspect`, `rul_cas_intrinsics`), `false` for the other 8. `rul_trace`, `rul_autotune_schedule`, and `rul_test_differential` are `false` because they execute the program (real file descriptors, temporary ELF files, spawned processes). A tool not on the read-only list is advertised as `false`.
  - `server/discover`, `tools/list`, `resources/list`, `resources/templates/list`, `resources/read`, and `prompts/list` now include `ttlMs` (`3600000`) and `cacheScope` (`"public"`). Requests that carry `_meta["io.modelcontextprotocol/protocolVersion"] = "2026-07-28"` also get `resultType: "complete"`.
  - `structuredContent` is not added. No new crate, no `.rl` format, verifier, or backend change.
- **Multi-column `ArenaZoneMap` predicate pruning & opt-in per-tile Bloom filters ([`src/engine.rs`](src/engine.rs), [`src/v13_multicolumn_zonemap_tests.rs`](src/v13_multicolumn_zonemap_tests.rs); Discussion `#68` Phase 4, `#99`, `#108`)**:
  - Generalized `ArenaZoneMap` pruning to multi-column predicates with scratch-buffer reuse, validated tile bounds, and signed-zero `ReduceMax`/`ReduceMin` alignment (`#99`).
  - Added opt-in 256-bit per-tile Bloom filters (`ArenaZoneMap::build_with_bloom`) for `CmpEq` point-predicate pruning, skipping sliced tiles whenever every covered block rules out the key (`#108`).
- **`Sync` per-tile `TileDecodeProvider` on `VerifiedProgram` ([`src/engine.rs`](src/engine.rs), [`src/v13_tile_decode_provider_tests.rs`](src/v13_tile_decode_provider_tests.rs); Discussion `#68` Gap E, `#115`)**:
  - Added `execute_tier2_with_tile_providers` and `VerifiedProgram::execute_tier2_with_tile_providers` invoking a `Sync` `TileDecodeProvider` only for tiles surviving zone-map and Bloom pruning, failing closed with `ExecError::TileDecodeRequiresL1Plan` / `ExecError::TileDecodeFailed` (with multicore early cancellation) and allowing empty `&[]` input slices for provider-backed arenas.
- **Segmented group-by stdlib module & CAS join/membership primitives ([`stdlib/group_by.rul`](stdlib/group_by.rul), [`src/cas.rs`](src/cas.rs), [`src/mcp_catalog.rs`](src/mcp_catalog.rs), [`src/v13_group_by_tests.rs`](src/v13_group_by_tests.rs), [`src/v13_cas_join_membership_tests.rs`](src/v13_cas_join_membership_tests.rs); Discussion `#78`, Discussion `#68` Gaps C & D, `#101`, `#105`, `#107`)**:
  - Added `stdlib/group_by.rul` (17th stdlib module, expanding `rul-mcp` to 20 embedded resources) and `std::group_by_segmented_i64` / `std::group_by_segmented_f64` CAS primitives for single-pass segmented group-by over sorted keys, canonicalizing `-0.0` group keys to `+0.0`, covering `NaN`/`±Inf` values, and using wrapping counters (`#101`, `#105`).
  - Added pair-emitting hash join (`std::hash_join_pairs_i64` / `std::hash_join_pairs_f64`) and constant-set membership (`std::set_membership_i64` / `std::set_membership_f64`) with SplitMix64 bucket spreading, fail-closed `-2`/`-3` contracts, and canonical `f64` `-0.0`/`NaN`/`±Inf` semantics (`#107`).
- **Scheduled non-gating Benchmarks CI, collector & provenance guide ([`.github/workflows/benchmarks.yml`](.github/workflows/benchmarks.yml), [`scripts/collect_benchmarks.py`](scripts/collect_benchmarks.py), [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md); `#104`, `#106`, `#118`)**:
  - Added weekly and on-demand non-gating Benchmarks CI, offline benchmark collector (`scripts/collect_benchmarks.py`), and provenance documentation (`docs/BENCHMARKS.md`) (`#106`).
  - Isolated 5 load-sensitive default-suite wall-clock assertions into release gates and resized `v07` perf inputs so debug-mode test runs stay reliable under host load (`#118`, fixes `#104`).

### Fixed
- **`SysConnect` on a `SOCK_NONBLOCK` socket no longer blocks ([`src/engine.rs`](src/engine.rs), [`src/aot.rs`](src/aot.rs), [`src/aot_aarch64.rs`](src/aot_aarch64.rs), [`src/aot_windows_rt.rs`](src/aot_windows_rt.rs); `#119`, `#120`)**:
  - The ELF64 x86_64, AArch64 (Linux and macOS) and Windows x64 backends waited in `poll(-1)` / `WSAPoll(-1)` after `-EINPROGRESS`, so a connect that never completed (full accept queue, dropped SYN) hung for minutes. They now return `-115` immediately, as the spec says; completion is reported through `SysEpollWait`. The `-111` pre-check for bound, non-listening sockets on macOS and Windows stays.
  - Tier 0 connects a non-blocking TCP socket on a bounded background worker (at most 256, 60 s connect timeout) and returns `-115` at once. `SysEpollWait` reports `EPOLLOUT` on success and `EPOLLERR|EPOLLHUP` on failure; a repeated `SysConnect` returns `-114` while pending, then `0` once after success (`-106` afterwards) or the saved `-errno` once after failure.
  - Windows x64: a pending non-blocking connect used to leave the socket without the `CONNECTED` flag, so `SysWrite` / `SysRead` / `SysSendTo` / `SysRecvFrom` answered `-32` / `-107` until `SysConnect` was called again. A program that waits on `SysEpollWait` and then writes (as the `tier0_vs_aot` network test does) never sent its data, and the peer's blocking read hung CI for 43 minutes. The I/O stubs now accept a socket that is connecting, and a re-issued `SysConnect` maps `WSAEISCONN` to success once, `WSAEALREADY` to `-114`, and any other error to the saved `-errno`.
  - `run_compiled_executable_with_io_timeout` runs a standalone binary with a deadline and kills it on expiry; the network differential tests use it (90 s), so a hung AOT binary now fails the test fast instead of stalling the job.
  - No new opcode, no `.rl` format change, no `unsafe`, no new crate.
- **Canonical `rul decompile` numeric `output <idx>` for in-function nodes ([`src/transpiler.rs`](src/transpiler.rs); `#111`, `#117`)**:
  - Tracked whether `program.output_node` is registered in `global_symbols` (matching `push_node_and_register`) and emitted numeric `output <idx>` when `output_node` lies inside a function body or out of bounds so canonical round-trip reassembly resolves without `RUL-E016`, while preserving `output $n<idx>` for top-level nodes and function headers.
- **`hash_join_sum_i64` shifted-key avalanche mixing ([`src/cas.rs`](src/cas.rs), [`src/v13_cas_join_membership_tests.rs`](src/v13_cas_join_membership_tests.rs); `#112`, `#113`)**:
  - Applied SplitMix64 avalanche mixing to `hash_join_sum_i64` keys so shifted `i64` keys spread evenly across hash table buckets.
- **OpenSSL thread error-queue draining in `stdlib/tls.rul` ([`stdlib/tls.rul`](stdlib/tls.rul); `bf422e1`)**:
  - Drained the OpenSSL thread error queue (bounded to 64 entries) before SSL I/O and on error paths so stale thread errors do not leak into subsequent TLS operations.
- **`rul-bench` compares like with like ([`src/bin/rul_bench.rs`](src/bin/rul_bench.rs), [`src/suite10.rs`](src/suite10.rs), [`scripts/collect_benchmarks.py`](scripts/collect_benchmarks.py); `#114`)**:
  - The hand-written 8-accumulator baseline `[C]` now uses the same plain select as the Tier 2 kernel instead of multiplying by a `bool -> u8 -> f64` mask, which made it slower than it should be.
  - Added `[G]`, the same loop on as many threads as `ExecPolicy::MultiCore` uses, and a summary line comparing Rul with it at equal thread counts. The collector records `[G]` too.
  - `NaN` results now fail. A failed AOT run was turned into `NaN`, which passed the `rel_diff > tol` check.
  - `[G]` splits the column into chunks of a multiple of 8 elements, so 3-, 6- and 7-thread hosts do not run a scalar tail in every chunk.
  - The collector's row regex no longer matches across lines, so a skipped row cannot pick up numbers from a later table.
- **Decompilers print symbolic function names ([`src/transpiler.rs`](src/transpiler.rs), [`src/compact_rul_tests.rs`](src/compact_rul_tests.rs); `#109`, `#110`)**:
  - `program_to_rul` and `program_to_compact_rul` now build a `local_id -> name` table from structured `link_meta` once and print the name (instead of a bare number) at `Func` / `Call` / `TaskSpawn` operands, `c_export func=`, `call_table funcs=`, `func_region_effect func=`, and `func_sig` / `func_region_effect` / `func_proof_base` proof targets.
  - A name is used only when the assembler parses it back to the same id: it must start with a letter or `_`, use `[A-Za-z0-9_.:]`, not be `none` or a type-lane word, and map to a single id. Every other function keeps its number, so `.rul -> .rl -> decompile -> .rl` stays byte-identical.
  - The assembler now rejects an `export func` and an `import func` that bind the same name to different local ids with `RulError::LineParse` instead of silently keeping the last binding.
  - No `.rl` format, opcode, verifier, backend, or linker change.

---

## [1.3.1] — 2026-12-15

Stabilization, `.rul` source-extension consolidation, and verify-once execution handle release on top of `v1.3.0` — standardizing the symbolic assembly source format and public Rust/MCP surfaces exclusively on `.rul` alongside frozen binary `.rl`, and adding the immutable `VerifiedProgram` verify-once / execute-many handle in `src/engine.rs` (`telemetry.verify_ns == 0` with pinned columnar backward liveness and `L1TilePlan`) with **zero `.rl` binary format changes** (`v1.0` `minor = 0` and `v1.1` `minor = 1` unchanged), `#![forbid(unsafe_code)]`, and zero external crates in root `Cargo.toml`.

### Added
- **Immutable `VerifiedProgram` Verify-Once / Execute-Many Engine Handle ([`src/engine.rs`](src/engine.rs), [`src/v13_verified_program_tests.rs`](src/v13_verified_program_tests.rs); Discussion `#68` Phase 2, `#93`, `#97`)**:
  - Added `rul::engine::VerifiedProgram` (`VerifiedProgram::verify(program: RulProgram) -> Result<Self, VerifyDiagnostic>`), an immutable, `Send + Sync` (`Arc<VerifiedProgram>`-shareable) handle with private fields that runs single-pass $O(N)$ `verify_program` once at construction, precomputes backward node liveness (`compute_live_nodes`) and pins the Tier 2 `L1TilePlan` (`build_l1_tile_plan`) for columnar DAGs, and never mutably exposes `RulProgram` (`program`, `summary`, `verify_ns`, `has_l1_tile_plan`, `into_program`).
  - Added zero-re-verification execution methods (`execute_tier0`, `execute_tier0_with_input`, `execute_tier0_with_io`, `execute_tier1`, `execute_tier2`, `execute_tier2_with_zonemap`) reporting `telemetry.verify_ns == 0` while enforcing per-call runtime `validate_inputs`, input-region `max_len`, `Gather` dynamic index bounds, and `AssertContract` traps, and factored shared internal `*_verified*` helpers eliminating duplicate re-verification on Tier-2 -> Tier-1 `FilterCompact`/`Gather` fallback.

### Changed
- **Exclusive `.rul` Symbolic Source Extension & Identifier Standardization ([`src/transpiler.rs`](src/transpiler.rs), [`src/mcp.rs`](src/mcp.rs), [`src/mcp_catalog.rs`](src/mcp_catalog.rs), [`src/bin/rul.rs`](src/bin/rul.rs), [`stdlib/`](stdlib/); `#94`, `#95`, `#96`)**:
  - Standardized all symbolic Rul source files, `rul new` project scaffolds, embedded standard library modules (`stdlib/*.rul`), CLI help/diagnostics, and documentation exclusively on `.rul` alongside `.rl` binary artifacts.
  - Standardized public Rust transpiler and MCP identifiers on `rul` (`assemble_rul`, `assemble_rul_with_node_lines`, `program_to_rul`, `program_to_compact_rul`, `RulError`, `MAX_MCP_RUL_FILE_BYTES`, `MAX_MCP_LINK_TOTAL_RUL_BYTES`) and `rul-mcp` JSON-RPC schema fields (`rul_source`, `rul_path`, `output_rul_path`, `include_linked_rul`, `emit_compact_rul`, `format: "compact_rul"`).

---

## [1.3.0] — 2026-12-15

Milestone 9 (**AI Synthesis Ergonomics, Single-Pass SSA Optimizer, Lock-Free `RLFX` Pool & 16-Module Standard Library**) — slashing `.rls` synthesis and MCP round-trip token overhead via lossless Compact `.rls` shorthand (`68%–85%` token reduction) and workspace-confined MCP file-path inputs (`rls_path`, `module_paths` up to 256 modules), adding a single-pass $O(N)$ SSA peephole optimizer (`src/optimizer.rs`, `rul optimize`, `--optimize` / `-O`) alongside generalized non-adjacent branch fusion and `13.5x–21.3x` AOT bulk `u8x1` Region/`ConstData` memory loops, shipping a lock-free 64-slot cache-line-padded `RLFX` shared-library context pool with deterministic unload reclamation across all 4 native AOT targets, expanding the zero-new-opcode embedded standard library from 11 to **16 modules** (`hex`, `base64`, `sha256`, `sqlite_stmt`, `str_buf`) with `1 MiB`/`64 MiB` 2-level chunked `LoopBound` buffer ceilings, upgrading `rul-mcp` to **19 resources / 12 tools** (adding `rul_lint_and_optimize` and `rul_report_issue`), and adding `rul graph`, `wasm32-unknown-unknown` library portability, and the C-vs-Rul columnar benchmark + `rul` agent skill — all with **zero `.rl` binary format changes** (`v1.0` `minor = 0` and `v1.1` `minor = 1` unchanged), `#![forbid(unsafe_code)]`, and zero external crates in root `Cargo.toml`.

### Added
- **Compact `.rls` Shorthand Syntax & `--compact` Decompiler ([`src/transpiler.rs`](src/transpiler.rs), [`src/bin/rul.rs`](src/bin/rul.rs), [`src/mcp.rs`](src/mcp.rs), [`src/compact_rls_tests.rs`](src/compact_rls_tests.rs), [`tests/cli_compact_rls.rs`](tests/cli_compact_rls.rs); `#82`, `#89`)**:
  - Added single-pass $O(N)$ Compact `.rls` desugaring (default attribute/lane/`node` keyword omission, positional operands, inline immediates & `%local` reads/writes, multi-arg `Call` shorthand, named `data seg` auto-layout blocks, and batched `func_region_effect` proofs) delivering **`68%–85%`** character/BPE token reduction while assembling bit-identical `.rl` instruction frames.
  - Added lossless `program_to_compact_rls`, CLI `rul decompile --compact` / `-c`, and `compact_rls` emission in `rul_decompile_and_inspect`.
- **Single-Pass $O(N)$ SSA Peephole Optimizer (`src/optimizer.rs`, `rul optimize`, `--optimize` / `-O`; `#84`, `#90`)**:
  - Added `optimize_program` / `optimize_executable_program` / `optimize_shared_library_program` in [`src/optimizer.rs`](src/optimizer.rs) performing intra-function `ConstI64`/`ConstF64` pooling, pure dead-code elimination, and branch-fusion adjacency sinking with full SSA and `ProofEntry` remapping plus mandatory output re-verification.
  - Added `rul optimize` (`rul opt`) supporting `.rl` and `.rls` (`--compact`, `--json`, `-o`) outputs and wired `--optimize` / `-O` into `rul build` and `rul link` ([`src/bin/rul.rs`](src/bin/rul.rs), [`tests/cli_optimize.rs`](tests/cli_optimize.rs)).
- **Five New Zero-New-Opcode Standard Library Modules (11 -> 16 Modules) & `1 MiB`/`64 MiB` Chunked Buffer Ceilings ([`stdlib/hex.rls`](stdlib/hex.rls), [`stdlib/base64.rls`](stdlib/base64.rls), [`stdlib/sha256.rls`](stdlib/sha256.rls), [`stdlib/sqlite_stmt.rls`](stdlib/sqlite_stmt.rls), [`stdlib/str_buf.rls`](stdlib/str_buf.rls), [`stdlib/http_client.rls`](stdlib/http_client.rls), [`stdlib/ws_frame.rls`](stdlib/ws_frame.rls); `#73`/`#77`/`#80`, `#76`, `#86`/`#88`)**:
  - Added `CAP_NONE` codec and cryptographic modules `stdlib/hex.rls` (`hex::encode`, `hex::encode_upper`, `hex::decode`), `stdlib/base64.rls` (`base64::encode`, `base64::encode_url`, `base64::decode`, `base64::decode_url`), and `stdlib/sha256.rls` (FIPS 180-4 SHA-256 & HMAC-SHA256: `sha256::digest`, `sha256::digest_hex`, `sha256::hmac`, `sha256::hmac_hex`), verified against NIST/RFC test vectors with `Tier 0 == AOT` parity (`src/v12_stdlib_codecs_and_caps_tests.rs`).
  - Added `stdlib/sqlite_stmt.rls` (`sqlitx::*`, `CAP_FFI|DIVERGE`, 22 `worker_safe=true` `RLFF` v2 SQLite3 imports across 63 statement slots with fail-closed `SQLITE_MISUSE` guards, active-slot auto-finalization, and `SQL NULL (-1)` vs zero-length `TEXT`/`BLOB` distinction; `src/v12_sqlite_stmt_stdlib_tests.rs`).
  - Added `stdlib/str_buf.rls` (`CAP_NONE` plain-region `str.in`/`str.out` variant of `stdlib/string.rls` for `RLFX` shared libraries).
  - Lifted buffer ceilings via 2-level chunked `LoopBound` proofs in `stdlib/sqlite_stmt.rls` (`1 MiB` SQL / `64 MiB` value buffer), `stdlib/http_client.rls` (`64 MiB` body + `httpc::set_max_body`), and `stdlib/ws_frame.rls` (`64 MiB` payload + `ws::set_max_payload`).
- **Expanded 19-Resource / 12-Tool `rul-mcp` Server, File-Path Inputs & `rul_lint_and_optimize` Static Advisor ([`src/mcp.rs`](src/mcp.rs), [`src/mcp_catalog.rs`](src/mcp_catalog.rs), [`src/optimizer.rs`](src/optimizer.rs), [`src/v12_mcp_paths_lint_tests.rs`](src/v12_mcp_paths_lint_tests.rs); `#85`, `#91`)**:
  - Embedded all 16 stdlib modules (**19** MCP `resources/*` including `rul://stdlib/{hex,base64,sha256,sqlite_stmt,str_buf}`) and added workspace-confined file-path inputs (`rls_path`, `module_paths` up to 256 modules, `output_rl_path`, `output_rls_path`), `perf_hints`, and compact `line_snippet` diagnostic context across `rul-mcp` tools.
  - Added tool `rul_lint_and_optimize` (12th MCP tool) running a sub-2 ms 5-category static advisor (`dup_const_pool`, `broken_branch_fusion`, `register_spill_pressure`, `scalar_byte_loop`, `compact_rls_format`) with optional optimized `.rl` and Compact `.rls` rewrite.
- **CLI Developer Tooling, `wasm32-unknown-unknown` Portability & Columnar Benchmark ([`src/graph.rs`](src/graph.rs), [`src/issue_report.rs`](src/issue_report.rs), [`src/engine.rs`](src/engine.rs), [`perf/c-vs-rul/`](perf/c-vs-rul/), [`.agents/skills/rul/SKILL.md`](.agents/skills/rul/SKILL.md); `#62`, `#67`, `#70`, `#74`)**:
  - Added deterministic `rul graph` exporter (`DOT`, `Mermaid`, `JSON`) projecting `program.nodes` SSA/CFG/call graphs with zero external dependencies ([`tests/cli_graph.rs`](tests/cli_graph.rs); `#70`).
  - Added confirmation-gated dual-target GitHub issue reporter (`rul report-issue` CLI and `rul_report_issue` MCP tool) with preview-by-default redaction, duplicate search, and routing between `rul-lang/rul` and `current_project` ([`tests/cli_report_issue.rs`](tests/cli_report_issue.rs); `#67`).
  - Enabled `wasm32-unknown-unknown` library target portability (`cargo check --target wasm32-unknown-unknown --lib`) with gated OS Tier-0 paths and a zero-dependency `monotonic_now()` shim (`#74`).
  - Added the C-vs-Rul 3-array columnar kernel benchmark suite (`perf/c-vs-rul/`) and `rul` agent authoring skill (`.agents/skills/rul/SKILL.md`) (`#62`).

### Performance
- **Lock-Free 64-Slot `RLFX` Shared-Library Context Pool & Unload Reclamation ([`src/aot.rs`](src/aot.rs), [`src/aot_aarch64.rs`](src/aot_aarch64.rs), [`src/aot_macos.rs`](src/aot_macos.rs), [`src/aot_windows.rs`](src/aot_windows.rs), [`src/v11_rlfx_shared_lib_tests.rs`](src/v11_rlfx_shared_lib_tests.rs); `#79`, `#81`)**:
  - Eliminated steady-state per-invocation `mmap`/`mprotect`/`munmap` (`VirtualAlloc`/`VirtualProtect`/`VirtualFree`) syscalls and `mm->mmap_lock` / TLB-shootdown contention across all 4 native AOT targets (`Linux x86_64`, `Linux AArch64`, `macOS AArch64`, `Windows x86_64`) via a 64-slot, 64-byte cache-line-padded lock-free `(meta, guarded_stack)` pool with deterministic unload reclamation (`DT_FINI` on Linux ELF64 `.so`, one-time `___cxa_atexit` on macOS `MH_DYLIB`, and `DllMain(DLL_PROCESS_DETACH)` on Windows `PE32+` `.dll`).
- **Generalized Non-Adjacent Branch Fusion & `13.5x–21.3x` AOT Bulk `u8x1` Region/`ConstData` Fast Paths ([`src/aot.rs`](src/aot.rs), [`src/aot_aarch64.rs`](src/aot_aarch64.rs), [`src/v12_optimizer_bulk_tests.rs`](src/v12_optimizer_bulk_tests.rs); `#84`, `#90`)**:
  - Generalized non-adjacent basic-block `Cmp*`/`MaskNot(Cmp*)` -> `BrIf`/`If` branch fusion across `x86_64` and `AArch64` and lowered canonical bounded `u8x1` Region/`ConstData` copy and unconditional-exit equality loops to 8-byte bulk memory loops achieving **`13.5x–21.3x`** speedups while preserving exact `Tier 0` trap parity.

### Fixed
- **Printable UTF-8 & `\0`-Terminated C/SQLite `data seg` String Literals ([`src/transpiler.rs`](src/transpiler.rs); `#83`, `#87`)**:
  - Emitted valid UTF-8 `const_data` slices whose control characters are limited to `\n`, `\r`, `\t`, and `\0` as compact quoted `data seg` string literals instead of 2x–3x hex dumps while preserving hex encoding for arbitrary binary blobs and other C0/DEL/C1 control bytes.
- **Accurate `Cost=deferred(module)` CLI Reporting ([`src/bin/rul.rs`](src/bin/rul.rs), [`tests/cli_check_v06.rs`](tests/cli_check_v06.rs); `#75`)**:
  - Distinguished deferred link-time static cost on bounded `CAP_DIVERGE`-free library modules (`Cost=deferred(module)`) from genuinely unbounded `CAP_DIVERGE` modules (`Cost=unbounded(CAP_DIVERGE)`) in `rul check --module`.

---

## [1.2.0] — 2026-12-09

Milestone 8 (**Cross-OS Desktop & Client Protocol Architecture**: `v1-2-macos-macho-kqueue-1`, `v1-2-windows-pe64-wsapoll-2`, and `v1-2-client-protocols-tls-3` plus 4-target cross-OS release archives) — expanding Rul from Linux-only `ELF64` to four zero-LLVM native AOT targets (`Linux ELF64 x86_64`, `Linux ELF64 AArch64`, `macOS Mach-O 64 ARM64`, and `Windows PE32+ x86_64`) for standalone executables and bidirectional C-ABI shared libraries (`.so`/`.dylib`/`.dll`), shipping four zero-new-opcode client protocol & cross-OS OpenSSL 3 Memory-BIO TLS 1.2/1.3 standard library modules (`json_tape`, `http_client`, `ws_frame`, `tls`) across an expanded 11-module / 14-resource `rul-mcp` catalog, and adding the isolated zero-external-crate reference Rust desktop host (`examples/desktop_host/`) and 4-target GitHub Release pipeline (`rul-linux-x86_64.tar.gz`, `rul-linux-aarch64.tar.gz`, `rul-macos-aarch64.tar.gz`, `rul-windows-x86_64.zip`) with **zero `.rl` binary format changes** (`v1.0` `minor = 0` and `v1.1` `minor = 1` unchanged), `#![forbid(unsafe_code)]`, and zero external crates in root `Cargo.toml`.

### Added (`v1-2-client-protocols-tls-3` — `CAP_NONE` Client Protocol Stdlib, Cross-OS OpenSSL 3 Memory-BIO TLS 1.2/1.3, 11-Module `rul-mcp` Catalog & Reference Desktop Host)
- **Zero-New-Opcode Client Protocol & Cross-OS TLS 1.2/1.3 Standard Library ([`stdlib/json_tape.rls`](stdlib/json_tape.rls), [`stdlib/http_client.rls`](stdlib/http_client.rls), [`stdlib/ws_frame.rls`](stdlib/ws_frame.rls), [`stdlib/tls.rls`](stdlib/tls.rls), [`src/v12_client_protocols_tls_tests.rs`](src/v12_client_protocols_tls_tests.rs))**:
  - Shipped `stdlib/json_tape.rls` (`CAP_NONE`, bounded `LoopBound`, `Plain` `lo=0` regions): flat 64-bit RFC 8259 structural tape indexer (`MAX_DEPTH = 64`), $O(1)$ subtree-skip key/element lookup, checked full-range `i64` decoding, and UTF-16 surrogate-pair unescaping.
  - Shipped `stdlib/http_client.rls` (`CAP_NONE`, bounded `LoopBound`, `Plain` `lo=0` regions): CRLF-injection-safe HTTP/1.1 request and WebSocket Upgrade serializer plus streaming incremental `Transfer-Encoding: chunked` response parser with RFC 9112 smuggling rejection.
  - Shipped `stdlib/ws_frame.rls` (`CAP_NONE`, bounded `LoopBound`, `Plain` `lo=0` regions): RFC 6455 7/16/64-bit WebSocket frame codec and 32-bit XOR payload masker/unmasker.
  - Shipped `stdlib/tls.rls` (`CAP_FFI|DIVERGE`, `RLFF` v2 `worker_safe=true`, `Plain` `lo=0` regions): cross-OS OpenSSL 3 Memory-BIO (`BIO_s_mem` + `SSL_set_bio`) TLS 1.2/1.3 wrapper enforcing strict `libcrypto.so.3` vs `libssl.so.3` two-level namespace separation across Linux, macOS (`@rpath/lib{crypto,ssl}.3.dylib`), and Windows (`lib{crypto,ssl}-3-x64.dll`), verified with live offline HTTPS/WSS loopback, X.509 untrusted-CA/hostname fail-closed, and `TaskSpawn` worker-thread TLS tests.
- **11-Module / 14-Resource `rul-mcp` Catalog & Reference Rust Desktop Host ([`src/mcp_catalog.rs`](src/mcp_catalog.rs), [`examples/desktop_host/`](examples/desktop_host/), [`tests/desktop_host_v12.rs`](tests/desktop_host_v12.rs), [`.github/workflows/release.yml`](.github/workflows/release.yml))**:
  - Expanded the compile-time embedded `rul-mcp` catalog from 7 to 11 stdlib modules (**14** MCP `resources/*` including `rul://stdlib/{json_tape,http_client,ws_frame,tls}` and ready-to-paste caller import templates).
  - Shipped the standalone zero-external-crate reference **"Thin Native Rust Shell + Verified Rul Core"** desktop host (`examples/desktop_host/`: `#![forbid(unsafe_code)]` shell, `abi_bridge` dynamic loader, `desktop_core.rls`, and valid/faulty `CAP_NONE` AI rule plugins isolating trap `72` cleanly across `.so`/`.dylib`/`.dll`).
  - Expanded `.github/workflows/release.yml` to build, smoke-test (`rul`, `rul-bench`, `rul build --shared --header`, and `rul-mcp` cold-start), checksum, and publish 4-target cross-OS GitHub Release archives (`rul-linux-x86_64.tar.gz`, `rul-linux-aarch64.tar.gz`, `rul-macos-aarch64.tar.gz`, and `rul-windows-x86_64.zip` + `.sha256`) with top-level `permissions: {}` and 40-char SHA-pinned actions.

### Added (`v1-2-windows-pe64-wsapoll-2` — `AotTarget::X86_64Windows` `PE32+` `.exe`/`.dll`, Win64 ABI, `WaitOnAddress` MPMC & `WSAPoll` Readiness)
- **Zero-LLVM Windows `x86_64` `PE32+` Native AOT Backend ([`src/aot_windows.rs`](src/aot_windows.rs), [`src/aot_windows_rt.rs`](src/aot_windows_rt.rs), [`src/v12_windows_pe64_wsapoll_tests.rs`](src/v12_windows_pe64_wsapoll_tests.rs))**:
  - Added `AotTarget::X86_64Windows` (`IMAGE_FILE_MACHINE_AMD64 = 0x8664`, `rul build --target x86_64-windows|win64`) emitting both standalone `.exe` binaries and bidirectional C-ABI `.dll` shared libraries with strict `W^X` sections, ASLR `.reloc`, Microsoft Win64 ABI (`rcx`/`rdx`/`r8`/`r9`, hidden `sret` for `rul_abi_result_t`, `XMM6..XMM15` callee-save preservation, 32-byte shadow space), `VirtualAlloc` + `PAGE_NOACCESS` guard pages, `CreateThread` workers, `WaitOnAddress`/`WakeByAddressAll` MPMC channels, Winsock2/`WSAPoll` readiness + refcounted `ReusePortGroup` lowering of `SysEpoll*`/`SysEventfd`/`ChanBindEventfd`/`SO_REUSEPORT`, deterministic Windows DLL SONAME mapping (`lib{ssl,crypto}-3-x64.dll`, `sqlite3.dll`), and native `verify-windows-x64` CI.

### Added (`v1-2-macos-macho-kqueue-1` — `AotTarget::AArch64Macos` `Mach-O 64` `.dylib`/Executable, `kqueue`/`kevent64` Readiness & Ad-Hoc Code Signing)
- **Zero-LLVM Apple Silicon macOS `AArch64` `Mach-O 64` Native AOT Backend ([`src/aot_macos.rs`](src/aot_macos.rs), [`src/aot_aarch64.rs`](src/aot_aarch64.rs), [`src/v12_macos_macho_kqueue_tests.rs`](src/v12_macos_macho_kqueue_tests.rs), [`install.sh`](install.sh))**:
  - Added `AotTarget::AArch64Macos` (`CPU_TYPE_ARM64 = 0x0100000C`, `rul build --target aarch64-macos|macos`, 16 KiB `0x4000` page alignment, `/usr/lib/libSystem.B.dylib`, zero raw XNU `svc`, zero `x18` writes) emitting both `MH_EXECUTE` standalone binaries and `MH_DYLIB` `.dylib` shared libraries with embedded pure-Rust ad-hoc SHA-256 `LC_CODE_SIGNATURE` passing `codesign --verify --strict`, `kqueue`/`kevent64` lowering of `SysEpoll*`/`SysEventfd`/`ChanBindEventfd`, deterministic Darwin SONAME mapping (`@rpath/lib{ssl,crypto}.3.dylib`, `/usr/lib/libsqlite3.dylib`), `install.sh` `Darwin/arm64` support, and native Apple Silicon `verify-macos-arm64` CI.

---

## [1.1.0] — 2026-12-08

Milestone 7 (**Bidirectional C-ABI Shared Libraries (`.so`), Thread-Safe Worker FFI (`pthread` TLS), Per-Function Proof Windows & Record/Slab Scaling**: `v1-1-rlfx-shared-lib-1` through `v1-1-proof-window-record-slab-3`) — extending the frozen `.rl` `v1.0` (`minor = 0`) container with an opt-in canonical `minor = 1` profile shipping Section 5d `RLFX` v1 C-ABI `ET_DYN` `.so` shared libraries (`rul build --shared --header` with trap-isolated `rul_abi_result_t` landing pads and C header generation), Section 5c `RLFF` v2 `worker_safe=true` FFI with POSIX `pthread`-backed `TaskSpawn`/`TaskJoin` TLS lifecycle and multi-threaded `AF_UNIX` `Tier 0` FFI bridging, `ProofRuleKind::FuncProofBase = 14` (`RUL-E093`, auto-windowed `> 1,000`-proof multi-module linking), deterministic single-pass `.rls` `const`/`record` byte-offset schema lowering, the zero-new-opcode `stdlib/slab.rls` (`GenHandle` 64-bit generational slab allocator, `rul://stdlib/slab`), and 9 symbolic Kani bounded model-checking proofs while preserving 100% bit-for-bit `.rl` `v1.0` compatibility, `#![forbid(unsafe_code)]`, and zero external crates in root `Cargo.toml`.

### Added (`v1-1-proof-window-record-slab-3` — Per-Function Proof Window `FuncProofBase`, Single-Pass `.rls` `const` & `record` Schema Lowerer, and `stdlib/slab.rls`)
- **Per-Function Proof Window (`ProofRuleKind::FuncProofBase = 14`), `RUL-E093`, Auto-Windowed Linker & Multi-Tier Parity ([`src/bytecode.rs`](src/bytecode.rs), [`src/verifier.rs`](src/verifier.rs), [`src/diagnostics.rs`](src/diagnostics.rs), [`src/engine.rs`](src/engine.rs), [`src/aot.rs`](src/aot.rs), [`src/aot_aarch64.rs`](src/aot_aarch64.rs), [`src/linker.rs`](src/linker.rs))**:
  - Added `ProofRuleKind::FuncProofBase = 14`, `ProofEntry::func_proof_base`, `RulProgram::uses_func_proof_base()`, stack-only zero-heap `validate_func_proof_base_fields` / `resolve_func_proof_table_index`, and updated `RulProgram::requires_v1_1_container()` to gate `.rl` `minor = 1` minimally.
  - Routed all node-level `proof_idx` lookups in the single-pass $O(N)$ verifier (`BlockSig`, `SliceBounds`, `GatherIndexInBounds`, `LoopBound`, `RegionIndexInBounds`, `ConstDataInBounds`, keeping `CallArg` `proof_idx == 1` untouched) through each function's `(proof_base, window_len)` window, added dense diagnostic `RUL-E093` (`DIAGNOSTIC_CODE_COUNT = 93`), propagated `func_proof_base` across `Tier 0`, `x86_64` AOT, and `AArch64` AOT, and upgraded `link_modules` / `link_shared_modules` to preserve byte-for-byte `v1.0` output at `<= 255` proofs while automatically emitting per-function `FuncProofBase` windows (`<= 1,000,000` proofs) above `255`.
- **Single-Pass `.rls` `const` & `record` Byte-Offset Schema Lowerer ([`src/transpiler.rs`](src/transpiler.rs), [`docs/rul_isa_card_v1.md`](docs/rul_isa_card_v1.md))**:
  - Extended `assemble_rls` with forward-only `const <NAME> = <expr>` and `record <Name> { <field>: <type> ... }` declarations using canonical natural alignment (`u8`/`mask`/`bool` = 1B, `i64`/`f64` = 8B, `<Name>.SIZE` padded to `<Name>.ALIGN`) with checked `i64` arithmetic folded across `ConstI64`, `proof`, and `chan` directives with zero `.rl` binary format changes.
- **Generational Slab Allocator Stdlib (`stdlib/slab.rls`), MCP Integration & Kani Proof ([`stdlib/slab.rls`](stdlib/slab.rls), [`src/mcp_catalog.rs`](src/mcp_catalog.rs), [`src/kani_proofs.rs`](src/kani_proofs.rs), [`src/v11_proof_window_record_slab_tests.rs`](src/v11_proof_window_record_slab_tests.rs))**:
  - Added loop-free `CAP_NONE` `stdlib/slab.rls` (`lo=0` `Plain` regions `slab.meta` + `slab.data`, 64-bit `GenHandle = (gen << 32) | slot` with non-wrapping retirement at `0x7FFF_FFFF`, $O(1)$ intrusive free-list, and immediate trap `71` on stale/OOB `get_*`/`set_*`), embedded `rul://stdlib/slab` (`10` MCP resources) with a ready-to-paste caller template, added decoupled zero-heap `kani_verify_func_proof_base_resolution` (`#[kani::unwind(4)]`), and verified `> 1,000`-proof multi-module `Tier 0 == ET_EXEC == dlopen(ET_DYN .so)` + `AArch64` emission and 10,000+ alloc/free ABA/UAF slab workloads.

### Added (`v1-1-worker-ffi-pthread-2` — Section 5c `RLFF` v2 `worker_safe` Worker FFI, `pthread`-Backed `TaskSpawn`/`TaskJoin` & Multi-Threaded `Tier 0` FFI Bridge)
- **Section 5c (`RLFF` v2) Wire Codec, Canonical `.rl` `minor = 1` Gate & `.rls` Syntax ([`src/bytecode.rs`](src/bytecode.rs), [`src/transpiler.rs`](src/transpiler.rs))**:
  - Extended `FfiImport` with `import_flags: u16` (`FFI_IMPORT_WORKER_SAFE = 0x0001`), keeping `FFI_META_VERSION = 1` unchanged and adding `FFI_META_VERSION_V2 = 2` with canonical minimal-version encoding (`RLFF` v1 when all `import_flags == 0`, `RLFF` v2 iff any import sets `FFI_IMPORT_WORKER_SAFE`; all-zero `RLFF` v2 payloads and unknown flag bits fail closed with `InvalidFfiMetadata`).
  - Updated `RulProgram::requires_v1_1_container()` to `!self.export_meta.is_empty() || self.uses_rlff_v2()` with bijective minimal-minor enforcement in `from_rl_bytes()`, added `.rls` `worker_safe=true|false` syntax on `ffi` directives and `[worker_safe]` disassembly tags.
- **Single-Pass $O(N + E)$ Verifier FFI Split & Linker Non-Escalation ([`src/verifier.rs`](src/verifier.rs), [`src/linker.rs`](src/linker.rs), [`src/diagnostics.rs`](src/diagnostics.rs), [`docs/rul_isa_card_v1.md`](docs/rul_isa_card_v1.md), [`src/mcp_catalog.rs`](src/mcp_catalog.rs))**:
  - Split `FuncRegionContract` transitive FFI reachability into `has_main_only_ffi` and `has_worker_safe_ffi` across direct `Call` and `CallTable` edges (without seeding `FfiBuf`), rejecting main-only FFI in `TaskSpawn` workers with `RUL-E064` while permitting `worker_safe=true` worker calls, and enforcing exact `import_flags` equality (`ConflictingFfiImport`) across linked modules.
- **POSIX `pthread_create`/`pthread_join` Worker TLS (`x86_64` & `AArch64`, `ET_EXEC` + `ET_DYN` `.so`), Multi-Threaded `AF_UNIX` `Tier 0` FFI Bridge & Kani Proofs ([`src/aot.rs`](src/aot.rs), [`src/aot_aarch64.rs`](src/aot_aarch64.rs), [`src/engine.rs`](src/engine.rs), [`src/kani_proofs.rs`](src/kani_proofs.rs), [`src/v11_worker_ffi_pthread_tests.rs`](src/v11_worker_ffi_pthread_tests.rs))**:
  - Preserved static zero-`libc` `SYS_clone` on pure non-FFI `ET_EXEC` binaries while lowering `TaskSpawn`/`TaskJoin` to `pthread_create`/`pthread_join` (with `libpthread.so.0` + `libc.so.6` `DT_NEEDED`, hybrid `pthread` TLS + Rul `8 MiB + 4 KiB` guarded stack, `ET_DYN` worker trap landing pads, and leak-free unjoined-worker epilogue cleanup) whenever `export_meta` or `ffi_meta` is active.
  - Upgraded `Tier0FfiBridge` to an `AF_UNIX` `SOCK_STREAM` server spawning one persistent `pthread` per `Tier 0` thread (`main` + workers) with shared C virtual memory and per-thread `errno` affinity, updated Kani Theorem 1, added zero-heap `kani_verify_rlff_v2_codec_and_worker_safe_split`, and verified `Tier 0 == ET_EXEC == ET_DYN .so` parity on concurrent multi-worker `SQLite3` WAL + OpenSSL `SHA-256` workloads and `ET_DYN` worker traps.

### Added (`v1-1-rlfx-shared-lib-1` — Section 5d `RLFX` v1 C-ABI Shared Libraries, Trap-Isolated `rul_abi_result_t` Landing Pad & Dual-Arch `ET_DYN` `.so` Backend)
- **Canonical `.rl` `v1.1` Dual-Minor Header Gate & Section 5d (`RLFX` v1) Codec ([`src/bytecode.rs`](src/bytecode.rs), [`src/transpiler.rs`](src/transpiler.rs), [`src/diagnostics.rs`](src/diagnostics.rs))**:
  - Added `RL_MAGIC_V1_1` (`minor = 1`), `RulHeader[52..56]` `export_meta_bytes` (`<= 2 MiB`), `0xD8` domain-separated FNV-1a `graph_hash` folding, `ExportMetadata` (`RLFX` v1) wire codec (`ExportParamKind`, `ExportRetKind`, `ExportSymbol`), canonical minimal-minor enforcement (`minor = 1` with `export_meta_bytes == 0` fails closed with `BadMagic`, preserving 100% bit-for-bit `.rl` `v1.0` compatibility), lossless `.rls` `c_export` / `export_meta hex` directives, and structured `RUL-E089..=RUL-E092` diagnostics.
- **Single-Pass $O(N)$ Shared-Library Verifier & Multi-Module Linker ([`src/verifier.rs`](src/verifier.rs), [`src/linker.rs`](src/linker.rs))**:
  - Validated `ExportMetadata` in `verify_program_core` (`FuncSig` scalar/return match, pairwise-distinct `Plain` `U8`/`I64`/`F64` caller buffers, `pre=leased post=leased` on `CallerBufRo`, `pre=owned post=owned` on `CallerBufMut`, zero unbound leases, zero `Input`/`Output` footprint), added `verify_shared_library` (computing worst-case `StaticCostSummary` across all exported `func_id`s in `CAP_NONE`), and added `link_shared_modules` with `func_id` / `bound_slots` relocation and `LinkError::DuplicateCExport`.
- **Trap-Isolated `ET_DYN` `.so` Backend (`x86_64` & `AArch64`), `Tier 0` Oracle, C Header Generator, CLI, MCP & Kani Proofs ([`src/aot.rs`](src/aot.rs), [`src/aot_aarch64.rs`](src/aot_aarch64.rs), [`src/engine.rs`](src/engine.rs), [`src/bin/rul.rs`](src/bin/rul.rs), [`src/mcp.rs`](src/mcp.rs), [`src/kani_proofs.rs`](src/kani_proofs.rs))**:
  - Implemented position-independent `ET_DYN` `ELF64` emission with populated SysV `DT_HASH`, `.dynsym` (`STB_GLOBAL | STT_FUNC`), section headers for `dlopen`/`dlsym` and `-L/-l` linking, 12-byte trap jumps to per-invocation landing pads (`70..=76` returned cleanly in `rul_abi_result_t` with zero leaked `mmap` pages or VFDs), caller-pinned buffer guards (`RegionNew`/`RegionGrow`/`RegionFree` -> trap `74`), `generate_c_header`, `execute_tier0_export_call`, CLI `rul check/link/build --shared [--header] [-o]`, MCP `shared`/`header_path`, and Kani Theorem 1 + Theorem 6 (`kani_verify_rlfx_codec_and_abi_slice_bounds`).

---

## [1.0.0] — 2026-12-06

Milestone 6 (**Linux `AArch64` Backend, Formal Proofs & Binary Freeze**: `v1-0-aarch64-core-columnar-1` through `v1-0-conformance-freeze-rc1-4`) — freezing the 105-opcode `.rl` `v1.0` binary container (`RL_MAGIC = b"RUL\x00\x01\x00\x00\x00"`), shipping a second zero-LLVM native backend for Linux `AArch64` (`EM_AARCH64 = 183`) with 105/105 opcode parity, proving core verifier and deserializer safety invariants with Kani bounded model checking + deterministic adversarial/differential fuzzing, passing a 64-program cross-architecture conformance suite, and establishing a SHA-pinned multi-architecture Linux release pipeline (`x86_64` + `AArch64`) with zero external crates in root `Cargo.toml` and `#![forbid(unsafe_code)]`.

### Added (`v1-0-rc3-static-musl-and-perf-polish` — 100% Static Zero-`GLIBC` `musl` Tarballs, `x86_64` Single-Pass Codegen Linearity/Recursion Polish & MCP Zero-Copy `.rl` Binary Handoff)
- **100% Static Zero-`GLIBC` Multi-Arch Release Tarballs ([`.github/workflows/release.yml`](.github/workflows/release.yml), [`src/v10_conformance_tests.rs`](src/v10_conformance_tests.rs))**:
  - Upgraded `build-x86_64` (`ubuntu-latest`) and `build-aarch64` (`ubuntu-24.04-arm`) to build stripped static-PIE release binaries targeting `x86_64-unknown-linux-musl` and `aarch64-unknown-linux-musl` via SHA-pinned `dtolnay/rust-toolchain`, asserting via `readelf -d` that `rul`, `rul-mcp`, and `rul-bench` carry **zero `(NEEDED)` dynamic shared-library dependencies** (running across Ubuntu 20.04/22.04/24.04, Debian 11/12, RHEL 8/9, Alpine Linux, and minimal containers) and smoke-testing both the `rul` CLI and `rul-mcp` cold-start + `.rl` binary handoff before packaging `rul-linux-x86_64.tar.gz` and `rul-linux-aarch64.tar.gz`.
- **`x86_64` Single-Pass Codegen Linearity & Recursive Call Polish ([`src/aot.rs`](src/aot.rs), [`src/tc_core4_tests.rs`](src/tc_core4_tests.rs))**:
  - Extended `can_use_transient_rax` so single-use integer nodes under full register pressure (`free_gpr_mask == 0`) stay in scratch `REG_RAX` across immediately following commutative integer binary ops and `Sub` (with `in_a == idx`) for any non-`F64` partner home (`Gpr`/`AliasGpr` != `rax`, `Spill`, `ConstI64`, `ConstU8`), cutting `stress_6k` / `stress_60k` codegen well under the `20_000 + 50 * N` ns linear ceiling (**`47.22 ns/node`** on `stress_6k`, **`48.28 ns/node`** / **`10.22x`** on `stress_60k`).
  - Added conservative `depth_dominates_stack_units` analysis (`!flags.has_task_spawn_or_join` and every function non-columnar with `func_frame_units(fn_len) <= MAX_STACK_UNITS / MAX_CALL_DEPTH = 256`) eliding the redundant `test reg32, 0x0020_0000; jnz` check in `emit_sc_budget_sub_check` and emitting a single non-mutating `cmp r14, imm32(budget_delta_u32); jb` in `early_guard` while keeping full 2-check stack-unit enforcement (`exit(75)`) whenever any function exceeds `256` frame units or spawns tasks.
  - Added direct `ScHome::AliasGpr(REG_RDI)` targeting for single-use integer `Add | Sub | Mul | BitAnd | BitOr | BitXor` nodes immediately feeding `Call` `arg0` when `REG_RDI` is free and not read by another call argument (or `home_b` on `Sub`), eliminating redundant `mov rdi, reg` argument moves on recursive calls (`test_tc_core4_performance_gate`: `fib` **`1.71x`**, `quicksort` **`1.28x`**, `sieve` **`1.19x`**, `sha256` **`1.70x`**, `brainfuck` **`1.61x`** vs `rustc -O`, all `<= 2.0x`).
- **`rul-mcp` Zero-Copy `.rl` Binary Handoff & Stdlib Caller Templates ([`src/mcp.rs`](src/mcp.rs), [`src/mcp_catalog.rs`](src/mcp_catalog.rs), [`docs/rul_isa_card_v1.md`](docs/rul_isa_card_v1.md), [`src/v10_mcp_rc2_tests.rs`](src/v10_mcp_rc2_tests.rs), [`tests/mcp_stdio_v10.rs`](tests/mcp_stdio_v10.rs))**:
  - Factored `load_mcp_program_input` validating `rls_source` XOR `rl_path` XOR `rl_hex` (`<= 512 KiB`) with `RUL-E001..RUL-E013` format diagnostics across `rul_test_differential`, `rul_compile_standalone`, `rul_trace`, and `rul_autotune_schedule`, enabling zero-token-copy `rul_link_modules(output_rl_path, include_linked_rls=false) -> rul_test_differential(rl_path) -> rul_compile_standalone(rl_path)` handoff.
  - Added natural `rul_isa_reference` `topic` aliases (`"overview"`, `"quickstart"`, `"intro"`, `"summary"`, `"all"` -> `"isa_card"`) and embedded ready-to-paste `.rls` caller import header templates (`export`/`import` + `region_decl` + `func_sig` + `func_region_effect`) in the default (`include_source: false`) summaries of `vec`, `string`, `hashmap`, `io`, and `sqlite`.

### Added (`v1-0-rc2-mcp-agent-onboarding` — Self-Onboarding `rul-mcp` Server & Full CLI-to-MCP Toolchain Parity)
- **Cold-Start AI Agent Onboarding ([`docs/rul_isa_card_v1.md`](docs/rul_isa_card_v1.md), [`src/mcp_catalog.rs`](src/mcp_catalog.rs), [`src/mcp.rs`](src/mcp.rs))**:
  - Authored and embedded the complete 105-opcode, 13-`ProofRuleKind` frozen `v1.0` `.rls` ISA Reference Card (`docs/rul_isa_card_v1.md`) alongside all six built-in zero-new-opcode standard library sources (`stdlib/{vec,string,hashmap,io,http,sqlite}.rls`) via `include_str!` so standalone `rul-mcp` installations work cold-start in any empty directory with zero `.rl` binary format changes and zero external crates (leaving `bench/rul50/isa_card.md` untouched for `v0.9` benchmark tests).
  - Upgraded MCP `initialize` to advertise `tools`, `resources`, and `prompts` capabilities plus cold-start `instructions`, implemented `resources/list`, `resources/templates/list`, `resources/read` (`rul://spec/isa-card`, `rul://spec/diagnostics`, `rul://stdlib/catalog`, `rul://stdlib/{vec,string,hashmap,io,http,sqlite}`), `prompts/list`, and `prompts/get` (`write_verified_rul_program`), and added tool `rul_isa_reference` with `topic`, case-insensitive `opcode`, `stdlib_module`, and `include_source` filters.
- **Full CLI-to-MCP Toolchain Parity (`rul_link_modules` & `rul_decompile_and_inspect`)**:
  - Added `rul_link_modules` for bounded in-memory multi-module linking (`1..=32` `.rls` modules plus optional embedded `stdlib` names prepended automatically, optional `entry`, symbolic/hex `cap`, `include_linked_rls` thresholded at `<= 4096` nodes by default, optional `output_rl_path`, and structured `RUL-E*` diagnostics with `module_index`).
  - Added `rul_decompile_and_inspect` accepting `rl_hex` (`<= 512 KiB`), `rl_path`, or `rls_source` for lossless `.rls` decompilation and 128-bit `NodeFrame` disassembly, mapping corrupted `.rl` binary inputs through `diagnose_format_error` (`RUL-E001..RUL-E013`).
- **Custom `stdin`/`args` Differential Testing, Uniform `RUL-E*` Hints & Release Smoke Checks ([`src/v10_mcp_rc2_tests.rs`](src/v10_mcp_rc2_tests.rs), [`tests/mcp_stdio_v10.rs`](tests/mcp_stdio_v10.rs), [`.github/workflows/release.yml`](.github/workflows/release.yml))**:
  - Upgraded `rul_test_differential` to accept `stdin_utf8`, `stdin_hex` (`<= 256 KiB`), and `args` (`<= 64`, `<= 64 KiB`) comparing `execute_tier0_with_io` against native `ELF64` AOT (`run_compiled_executable_with_io`) across `exit_code`, `stderr`, `stdout`, and scalar/`output_bytes` while rejecting mutating/non-deterministic `CAP_FS_WRITE | CAP_NET | CAP_CLOCK | CAP_FFI` differential runs.
  - Upgraded `.rls` assembly and verification failure paths in `rul_test_differential`, `rul_autotune_schedule`, `rul_compile_standalone`, and `rul_trace` to always emit structured `[RUL-E0xx] HINT: ... FIX: ...` guidance, added release workflow `rul-mcp` cold-start smoke tests on both `x86_64` and `AArch64`, and updated `README.md`.

### Added (`v1-0-conformance-freeze-rc1-4` — `.rl` `v1.0` Binary Freeze, `docs/rul_spec_v1.md`, 64-Program Cross-Arch Conformance & Multi-Arch Release Pipeline)
- **Frozen `.rl` `v1.0.0` Binary Specification & Compatibility Contract ([`docs/rul_spec_v1.md`](docs/rul_spec_v1.md))**:
  - Published the canonical frozen `v1.0.0` specification locking `RL_MAGIC = b"RUL\x00\x01\x00\x00\x00"` (major = `1`, minor = `0`), fail-closed `InvalidReservedHeader` on `RulHeader[52..64]`, all 105 opcodes (`0x01..=0x92`), all 13 `ProofRuleKind`s (`1..=13`), Sections 1–5c (`const_data`, `RLMK` v1 `link_meta`, `RLFF` v1 `ffi_meta`), portable architecture-independent ISA constants, canonical left-paired 8-lane `ReduceSum` reduction (`(((acc[0] + acc[1]) + (acc[2] + acc[3])) + (acc[4] + acc[5])) + (acc[6] + acc[7])`), dual `x86_64` + `AArch64` Linux static/dynamic `ELF64` ABIs (64 KiB `PT_LOAD` congruence and `ldar`/`stlr` MPMC ordering), Kani formal proofs, differential fuzzing guarantees, and the `v1.x` compatibility contract, while preserving [`docs/rul_spec_v0.md`](docs/rul_spec_v0.md) verbatim with a non-destructive pointer note for historical `v0.7`–`v0.9` spec tests.
- **Binary Freeze Golden Vectors & 64-Program Cross-Arch Conformance Suite ([`src/v10_conformance_tests.rs`](src/v10_conformance_tests.rs))**:
  - Added `test_v10_binary_freeze_golden_vectors_and_portability` pinning exact byte lengths, 64-bit FNV-1a `graph_hash` values, and full-image digests across all 5 capability tiers (`v0.4`–`v0.9`) plus 5 representative `Rul-50` corpus tasks, verifying fail-closed `InvalidReservedHeader` on every byte of `RulHeader[52..64]`, `BadMagic` on unsupported major/minor versions, and architecture-independent portable ISA constants.
  - Added `test_v10_cross_arch_50_program_conformance_suite` verifying all **64 conformance programs** (50 `Rul-50` tasks `RUL50-01`..`RUL50-50` + all 14 Milestone 1–5 exit programs: `brainfuck`, `fib`, `quicksort`, `sieve`, `sha256`, `json_parser`, `kv_store`, `wc_grep`, `cat`, `wc`, `grep`, `csv_agg`, `http_kv_server`, `sqlite_service`) cross-compile to BOTH `AotTarget::X86_64Linux` and `AotTarget::AArch64Linux` passing static/dynamic `ELF64` structural invariants and execute natively matching `Tier 0`.
- **Single-Pass `AArch64` Codegen Speedup & Both-Arch Release $O(N)$ Scaling Gate ([`src/aot_aarch64.rs`](src/aot_aarch64.rs), `test_v10_linear_verify_link_codegen_both_archs`)**:
  - Upgraded `A64RegAllocState` to bitmask-indexed $O(1)$ register expiry/allocation (`live_gpr_mask`/`live_fp_mask`/`min_*_expire`) and added thread-local `ScUnitScratch` + body buffer reuse (`A64_SCRATCH_TLS` / `A64_BODY_TLS`), cutting `AArch64` `stress_60k` codegen latency by `2.3x` (`111.11 ns/node` -> **`48.31 ns/node`**).
  - **Measured `v1.0` Both-Arch Scaling Gate (`stress_60k` vs `stress_6k`, `59,998` vs `5,998` nodes, release build)**:
    - `verify_module`: **`10.34x`** (`6.64 ms / 642.22 us <= 15.0x`).
    - `link_modules`: **`10.24x`** (`14.23 ms / 1.39 ms <= 15.0x`).
    - `X86_64Linux` codegen: **`9.26x`** (`2.83 ms / 305.82 us <= 15.0x`), **`47.18 ns/node`** (`<= 50.0 ns/node`).
    - `AArch64Linux` codegen: **`8.64x`** (`2.90 ms / 335.46 us <= 15.0x`), **`48.31 ns/node`** (`<= 50.0 ns/node`).
    - Standalone server `ELF64` sizes (`<= 65,536 B` / `64 KiB` on both architectures): `http_kv_server` **`63,152 B`** (`x86_64`) / **`59,416 B`** (`AArch64`, `924.52 us` codegen); `sqlite_service` **`61,768 B`** (`x86_64`) / **`57,672 B`** (`AArch64`, `849.06 us` codegen).
- **Multi-Arch Release Pipeline & Installer Hardening ([`.github/workflows/release.yml`](.github/workflows/release.yml), [`install.sh`](install.sh), [`tests/cli_aarch64_v10.rs`](tests/cli_aarch64_v10.rs))**:
  - Added `.github/workflows/release.yml` (triggered on `v*` tags) with top-level `permissions: {}`, least-privilege per-job permissions, and 40-char commit-SHA-pinned actions building, smoke-testing (`rul new demo && rul check && rul build && rul run`), checksum-signing, and publishing both `rul-linux-x86_64.tar.gz` (`ubuntu-latest`) and `rul-linux-aarch64.tar.gz` (`ubuntu-24.04-arm`) + `.sha256` via built-in `gh release`.
  - Upgraded `install.sh` to support Linux `x86_64`/`amd64` and `aarch64`/`arm64`, optional `RUL_VERSION` / `RUL_RELEASE_BASE_URL`, fail-closed `.sha256` verification via `sha256sum`/`shasum`, and clean temp-directory extraction installing ONLY `rul`, `rul-mcp`, and `rul-bench` into `$INSTALL_DIR` (verified by `test_install_sh_clean_extraction_and_sha256_verification`), and updated `ROADMAP.md`, `CITATION.cff`, and `README.md`.

### Added (`v1-0-fuzz-kani-proofs-3` — Adversarial/Differential Fuzzing & Kani Bounded Model-Checking Proofs)
- Added deterministic seed-reproducible adversarial (`.rl`, `.rls`, `RLMK` v1, `RLFF` v1) and multi-tier differential fuzzing (`src/fuzz_harness.rs`, `src/v10_fuzz_tests.rs`, `rul-bench --fuzz --iterations 250000`) plus 5 symbolic `#[kani::proof]` verifier/deserializer proofs (`src/kani_proofs.rs`, `verify-kani` CI job).

### Added (`v1-0-aarch64-os-conc-ffi-2` — Full 105-Opcode Linux `AArch64` Syscalls, Concurrency & Dynamic `CAP_FFI`)
- Completed full 105/105 opcode parity on `AArch64Linux`: bridged `NEON` `RegionColumn`/`RegionColumnStore`, all 21 Linux `asm-generic/unistd.h` `svc #0` syscalls/sockets/`epoll`, weak-memory `ldar`/`stlr`/`ldaxr`/`stlxr` MPMC channels, `eventfd`, `SYS_clone` `1:1` workers, dynamic `CAP_FFI` `ELF64` (64 KiB `PT_LOAD` congruence, `/lib/ld-linux-aarch64.so.1`, `R_AARCH64_GLOB_DAT = 1025`), out-of-process `AArch64` `Tier 0` FFI worker bridge, and native `ubuntu-24.04-arm` CI (`verify-aarch64`).

### Added (`v1-0-aarch64-core-columnar-1` — Zero-LLVM Linux `AArch64` Core & `NEON` Columnar Backend)
- Added `AotTarget` (`X86_64Linux`, `AArch64Linux`), `rul build --target x86_64|aarch64`, MCP `"target"` dispatch, and native Linux `AArch64` (`EM_AARCH64 = 183`) static `ELF64` emission (`src/aot_aarch64.rs`, `src/v10_aarch64_tests.rs`, `tests/cli_aarch64_v10.rs`) across the 70 `v0.4`–`v0.6` core + `NEON` `v*.2d` opcodes.

---

## [0.9.0] — 2026-12-05

Milestone 5 (**C ABI Ecosystem FFI & AI Synthesis `pass@1`**: `v0-9-ffi-format-verifier-1` through `v0-9-sqlite-rul50-exit-4`) — completing the 105-opcode `v0.9` ISA (`0x01..=0x92`), Section 5c (`RLFF` v1) foreign-function import table, zero-LLVM dynamic `ELF64` AOT + zero-unsafe out-of-process `Tier 0` FFI bridge, structured `RUL-E*` JSON repair diagnostics, standalone `CAP_FFI` `SQLite` + `SHA-256` HTTP/1.1 ledger service, and the **Rul-50** LLM synthesis benchmark with zero external crates in root `Cargo.toml`.

### Added (`v0-9-sqlite-rul50-exit-4` — `CAP_FFI` `SQLite` + `SHA-256` HTTP Service, `Rul-50` Benchmark & `v0.9` Spec)
- **Reusable `CAP_FFI` SQLite3 stdlib & persistent HTTP/1.1 ledger service (`stdlib/sqlite.rls`, `perf/v0_9_exit/sqlite_service.rls`, `perf/v0_9_exit/sqlite_service.rs`, `src/v09_exit_tests.rs`, `tests/cli_exit_v09.rs`)**:
  - Added `stdlib/sqlite.rls` (`cap FFI|DIVERGE = 0x408`, zero new opcodes, 6 `RegionRole::Plain` `min_len == 0` regions, 8 exported parameterized `libsqlite3.so.0` + `libc.so.6` `memcpy` functions, configuring `sqlite3_busy_timeout(db, 5000)` on open).
  - Shipped `perf/v0_9_exit/sqlite_service.rls` linked with `stdlib/{io,http,sqlite}.rls` under least-privilege `CapabilityMask = 0x548` (`CAP_FFI | CAP_STDIO | CAP_NET | CAP_DIVERGE` — zero `CAP_FS_READ`, zero `CAP_FS_WRITE`, zero `CAP_CLOCK`, zero `CAP_TASK`; `6,957` nodes, **`61,768 B`** dynamic `ELF64` `<= 64 KiB`, 32-slot concurrent `epoll` connection table), serving HTTP/1.1 `keep-alive` + pipelined `GET /health`, `PUT/GET/DELETE /kv/<key>` (0..64 KiB payloads hashed via `libcrypto.so.3` `SHA256`, checking SQLite open/prepare/step/close return codes and emitting `503 Service Unavailable` `db busy` on DB errors), `GET /stats`, and clean `POST /shutdown` (`sqlite3_close_v2 == 0`), with RFC 9112 §9.6 close-window RX rejection and `EPOLLOUT`-only backpressure flow control (`0.00 ticks/s` when a client stops reading).
  - Verified byte-for-byte HTTP wire equivalence across `Tier 0 == ELF64 AOT == safe-Rust reference` (`perf/v0_9_exit/sqlite_service.rs`, `#![forbid(unsafe_code)]` via persistent `python3` stdlib `sqlite3`+`hashlib` helper) on CRUD, overwrites, 0B/binary/64KiB blobs, SQL-injection-shaped payloads, SQLite `SHARED`/`EXCLUSIVE` lock contention (`503 Service Unavailable` `db busy` and post-unlock recovery), `400`/`404`/`405`/`413`/`503`, and database persistence across process restarts, plus `ELF64 AOT == safe-Rust reference` on high-water `SO_RCVBUF` backpressure/pipelining resume, close-window late-write & in-band pipelined-write rejection (`Connection: close`, `400`, `413`, `POST /shutdown`), and zero-busy-spin stalled-client flow control.
- **Rul-50 LLM Synthesis Benchmark (`bench/rul50/`, `src/v09_rul50_tests.rs`, `docs/RUL_50_BENCHMARK_V0_9.md`)**:
  - Added compact `.rls` ISA reference card (`bench/rul50/isa_card.md`) and 50 stratified synthesis tasks (`RUL50-01`..`RUL50-50`, 10 per tier across `v0.4` Columnar SIMD through `v0.9` `CAP_FFI` `SQLite`/`libcrypto`) with 50 ground-truth reference solutions (`bench/rul50/ref/`), `>= 3` deterministic test vectors per task, and 50/50 negative-mutation oracle integrity checks running offline in `cargo test` (`0.65s`).
  - Measured live LLM synthesis (`claude -p --tools "" --no-session-persistence --model sonnet`, 8 workers): zero-shot **`pass@1 = 48/50` (`96.0%` `>= 70.0%`)** (`10/10` Tier A, `10/10` Tier B, `10/10` Tier C, `9/10` Tier D, `9/10` Tier E) and 1-turn `RUL-E*` JSON `repair_hint` **`pass@2 = 49/50` (`98.0%` `>= 86.0%`)** (repairing `RUL50-50` `FfiAliasingViolation` in 1 turn to `10/10` Tier E).
- **Measured `v0.9` Linearity & Dynamic `ELF64` Scaling (`x86_64`, release build, 2-module `stress_6k` vs `stress_60k` mixing `FfiBuf`/`FfiCall`, `TaskSpawn`, `Chan*`, `Sys*`, and Columnar Kernel `Func`s + linked `sqlite_service`)**:
  - `sqlite_service` (`6,957` nodes, 4 linked modules, `49` funcs, `cap 0x548`): **`61,768 B`** dynamic `ELF64` (`<= 65,536 B` / `64 KiB`), **`877.44 us`** (`< 1.0 ms`) warm AOT codegen.
  - `stress_60k` vs `stress_6k` (`59,998` vs `5,998` nodes): **`10.41x` verify**, **`10.27x` link**, **`9.60x` AOT codegen** (all `<= 15.0x`), and **`43.38 ns/node`** (`<= 50.0 ns/node`) on `stress_60k`.
- **Specification, Roadmap & Consistency Gate**: Finalized `docs/rul_spec_v0.md` to `v0.9.0` (105 opcodes `0x01..=0x92`, 13 `ProofRuleKind`s, `Section 5c` `RLFF` v1, `CAP_FFI = 0x400`, structured `RUL-E*` JSON diagnostics, `stdlib/sqlite.rls`, `sqlite_service`, `Rul-50`) preserving all `v0.4`–`v0.8` normative sections, updated `ROADMAP.md` Milestone 5, and added `test_v09_spec_opcode_catalog_consistency`.

### Added (`v0-9-json-repair-diagnostics-3` — Exhaustive `RUL-E*` JSON Verifier Diagnostics & MCP Repair Loop)
- Added `src/diagnostics.rs` (`RUL-E001..RUL-E088` structured diagnostics with `repair_hint` & `example_fix`), `rul check [--module] --json`, `rul link --json`, and MCP `rul_diagnose_and_repair_hint` (`src/v09_diagnostics_tests.rs`, `tests/cli_diagnostics_v09.rs`).

### Added (`v0-9-ffi-aot-tier0-2` — Zero-LLVM Dynamic `ELF64` AOT Backend & Out-of-Process `Tier 0` FFI Bridge)
- Added dynamic `ELF64` emission (`PT_INTERP`, `PT_DYNAMIC`, `DT_NEEDED`, `.dynsym`, `.dynstr`, `.rela.dyn` `R_X86_64_GLOB_DAT`) preserving 100% static `ET_EXEC` when `ffi_meta` is empty, plus zero-unsafe out-of-process `Tier 0` worker FFI bridge verified across `libc.so.6`, `libm.so.6`, `libcrypto.so.3`, and `libsqlite3.so.0` (`src/v09_ffi_aot_tier0_tests.rs`).

### Added (`v0-9-ffi-format-verifier-1` — 105-Opcode ISA: `CAP_FFI`, Section 5c `RLFF` v1, `FfiBuf` & `FfiCall`)
- Added `CAP_FFI = 0x400`, Section 5c (`RLFF` v1, `RulHeader[48..52]`), `FfiBuf = 0x91`, `FfiCall = 0x92` (`CallArg proof=1` for 4–6 args), single-pass $O(N)$ FFI verification, and multi-module `link_modules` SONAME/import deduplication (`src/v09_ffi_format_tests.rs`).

---

## [0.8.0] — 2026-12-05

Milestone 4 (**Thread-Per-Core Concurrency & Network Servers**: `v0-8-chan-ownership-1` through `v0-8-http-kv-exit-4`) — completing the 103-opcode `v0.8` ISA with zero binary container layout changes, zero external crates in root `Cargo.toml`, and zero new opcodes in the HTTP stdlib or exit server.

### Added (`v0-8-http-kv-exit-4` — Standalone Thread-Per-Core HTTP/1.1 KV Server, Go/Axum Benchmark Gate & `v0.8` Spec)
- **Standalone thread-per-core HTTP/1.1 Key-Value Server (`perf/v0_8_exit/http_kv_server.rls`, `perf/v0_8_exit/http_kv_server.rs`, `src/v08_exit_tests.rs`, `tests/cli_exit_v08.rs`)**:
  - Linked `perf/v0_8_exit/http_kv_server.rls` with `stdlib/io.rls` and `stdlib/http.rls` under least-privilege `CapabilityMask = 0x348` (`CAP_TASK | CAP_STDIO | CAP_NET | CAP_DIVERGE` — zero `CAP_FS_READ`, zero `CAP_FS_WRITE`, zero `CAP_CLOCK`).
  - Runs a globally consistent, key-sharded (`fnv1a64(k) % W`), share-nothing thread-per-core `SO_REUSEPORT` + `epoll` + `ChanBindEventfd`-wired linear-`Region(U8)` channel server (`W` in `1..=8`, lock-free local-shard fast path + steady-state recycled `http.env` envelope pool for remote shards, `SysGetsockname` ephemeral port discovery, `READY <P>\n` after all `W` workers enter `epoll`, `TCP_NODELAY`, partial non-blocking `EPOLLOUT` writes, pipelining, and clean `POST /shutdown` -> `TaskJoin` -> `SysExit(0)`).
  - Verified byte-for-byte HTTP/1.1 parity across `Tier 0 == ELF64 AOT == rustc -O` on `W = 4` workers (`GET /health`, global cross-worker `PUT`/`GET`/`DELETE` linearizability across 16 concurrent persistent connections, binary `0x00`/`\r\n`, `32 KiB` payloads, 10-request pipelined `keep-alive` batches, split 7-byte TCP segments, `Connection: close`, `400`/`404`/`405`/`413`, and clean `POST /shutdown`), plus end-to-end `rul link --cap 0x348` + `rul build` + `rul run` CLI testing (`tests/cli_exit_v08.rs`).
- **Isolated head-to-head Go (`net/http`) & Rust (`axum`) benchmark suite (`perf/v0_8_bench/`)**:
  - Added `perf/v0_8_bench/go_net_http/` (Go `1.27` stdlib `net/http`) and `perf/v0_8_bench/rust_axum/` (standalone `[workspace]` `axum 0.8.9` + `tokio 1.54.1` with committed `Cargo.lock`, built strictly into `temp_dir` inside the `#[ignore]` release gate so root `Cargo.toml` stays 100% zero-dependency).
- **AOT shared out-of-line runtime stubs & single-pass codegen speedups (`src/aot.rs`)**:
  - Factored repeated `func_mode` `Sys*`/`Chan*`/`Region{New,Grow,Free}`/`exit(71)` sequences into on-demand out-of-line runtime stubs (shrinking `http_kv_server` `ELF64` from `128,688 B` to **`63,152 B`** `<= 64 KiB`), replaced per-node `call_prefix` with sorted `barrier_positions` + monotonic cursor, fused program/function/columnar scanning, outlined cold `Sys*`/`Chan*`/`Task*` analysis/emission paths, added inline `else_end_patch` on `AotCtrlKind::If`, and reused `ScUnitScratch` via thread-local storage.
- **Measured `v0.8` Head-to-Head Benchmark Gate (`x86_64`, release build, `W = 4`, `64` persistent `keep-alive` connections, `120,000` mixed `50% GET / 40% PUT / 10% DELETE` across `4,096` keys with 64B values, median of 5 runs after warmup; exact ratios vary with host CPU frequency/load)**:
  - `Rul ELF64 AOT`: **`109,823.6 RPS`**, `p50 = 402.8 us`, `p99 = 2,415.9 us`, **`63,152 B` ELF64** (`<= 65,536 B`), **`807.50 us` AOT codegen** (`< 1.0 ms`).
  - `Go net/http` (`GOMAXPROCS=4`): `38,701.9 RPS`, `p50 = 967.0 us`, `p99 = 12,840.8 us`, `8,875,042 B` binary -> Rul **`2.84x` RPS** (`>= 0.85x`), **`0.19x` p99** (`<= 1.50x`).
  - `Rust axum` (4-worker `tokio`): `47,648.6 RPS`, `p50 = 948.8 us`, `p99 = 7,037.8 us`, `1,490,280 B` binary -> Rul **`2.30x` RPS** (`>= 0.85x`), **`0.34x` p99** (`<= 1.50x`).
  - *(Alternate lower-load run: Rul `85,812.8 RPS` / `p99 3,465.9 us` vs Go `65,077.4 RPS` / `p99 4,890.8 us` = `1.32x` RPS / `0.71x` p99 and Rust `axum` `60,630.0 RPS` / `p99 5,465.7 us` = `1.42x` RPS / `0.63x` p99.)*
- **Measured `v0.8` Linearity Gate (`x86_64`, release build, 2-module `stress_6k` vs `stress_60k` mixing `TaskSpawn`, `Chan*`, `SysEpoll*`, and Columnar Kernel `Func`s + linked `http_kv`)**:
  - `http_kv` (7,778 nodes): verify `636.24 us`, link `1.50 ms`, AOT codegen `866.61 us` (`111.42 ns/node`).
  - `stress_6k` (6,000 nodes): verify `486.12 us`, link `1.07 ms`, AOT codegen `251.03 us` (`41.84 ns/node`).
  - `stress_60k` (60,000 nodes): verify `4.90 ms` (**`10.09x`** `<= 15.0x`), link `11.41 ms` (**`10.65x`** `<= 15.0x`), AOT codegen `2.48 ms` (**`41.33 ns/node`** `<= 50.0 ns/node`, **`9.88x`** `<= 15.0x`).
- **Specification, Roadmap & Automated Consistency Gate**: Finalized `docs/rul_spec_v0.md` to `v0.8.0` (all 103 opcodes `0x01..=0x90`, 13 `ProofRuleKind`s, `LinkSymbolKind::Chan = 2`, `CAP_TASK = 0x200`, per-thread `r15` vs shared concurrency/VFD invariants, `stdlib/http.rls`, and `http_kv_server`) preserving all `v0.4`–`v0.7` normative sections, updated `ROADMAP.md` Milestone 4, and added `test_v08_spec_opcode_catalog_consistency`.

### Added (`v0-8-net-http-stdlib-3` — Zero-New-Opcode HTTP/1.1 Parser, Formatter, Shard Codec & Worker-Private KV Stdlib)
- Added `stdlib/http.rls` (`cap NONE = 0x0`, 16 `RegionRole::Plain` `min_len == 0` regions, 19 exported `http::*` functions) providing streaming HTTP/1.1 parsing (`400`/`404`/`405`/`413`, pipelining, partial TCP chunks), canonical response formatting, 64-bit FNV-1a key sharding, linear-`Region(U8)` shard envelope codecs, and lock-free worker-private byte-slice KV storage with automatic compaction (`src/v08_stdlib_http_tests.rs`).

### Added (`v0-8-task-epoll-2` — 103-Opcode ISA: `SysEventfd`, `ChanBindEventfd` & Share-Nothing 1:1 Worker Tasks)
- Added `SysEventfd = 0x8B`, `ChanBindEventfd = 0x8C`, `TaskSpawn = 0x8D`, `TaskJoin = 0x8E`, `TaskSelf = 0x8F`, and `SysCpuCount = 0x90`, transitive $O(1)$ share-nothing region isolation on `TaskSpawn`, per-thread `r15` with shared concurrency/VFD tables, and `eventfd` channel-to-`epoll` wakeups across `Tier 0 == ELF64 AOT` (`src/v08_task_epoll_tests.rs`).

### Added (`v0-8-chan-ownership-1` — 97-Opcode ISA: `CAP_TASK`, `ChanDecl`, `LinkSymbolKind::Chan` & Bounded MPMC Channels)
- Added `CAP_TASK = 0x200`, `ProofRuleKind::ChanDecl = 13`, `LinkSymbolKind::Chan = 2` (`export chan` / `import chan`), and 6 bounded MPMC scalar/region channel opcodes (`ChanSend = 0x85`, `ChanTrySend = 0x86`, `ChanRecv = 0x87`, `ChanTryRecv = 0x88`, `ChanRecvVal = 0x89`, `ChanClose = 0x8A`) with linear zero-copy `Region` ownership transfer across `Tier 0 == ELF64 AOT` (`src/v08_chan_tests.rs`, `tests/cli_chan_v08.rs`).

---

## [0.7.0] — 2026-12-04

Milestone 3 (**Capability-Gated Linux Systems I/O & Columnar Bridge**: `v0-7-fs-clock-args-1` through `v0-7-cli-csv-exit-4`) — completing the 91-opcode `v0.7` ISA with zero binary container layout changes and zero new opcodes or proof rules in the final exit-program slice.

### Added (`v0-7-cli-csv-exit-4` — Standalone Native `cat`, `wc`, `grep`, Columnar SIMD `csv_agg` & Performance Gate)
- **Streaming stdio library & four least-privilege linked CLI exit programs (`stdlib/io.rls`, `perf/v0_7_exit/`, `src/v07_exit_tests.rs`, `tests/cli_exit_v07.rs`)**:
  - Added `stdlib/io.rls` (`cap 0x108 = CAP_STDIO | CAP_DIVERGE`, plain `U8` buffers without declarative `u8:input`/`u8:output` roles) providing partial-write retry loops (`io::write_all_buf` with `Leased` `io.buf`, `io::write_all_out`), decimal/integer-cent formatters (`io::fmt_u64_out`, `io::fmt_cents_out` handling negative cents such as `-0.05`), and `io::finish_errno_stderr`.
  - Shipped four standalone exit programs linked under least-privilege `CapabilityMask = 0x118` (`CAP_STDIO | CAP_FS_READ | CAP_DIVERGE` — zero `CAP_FS_WRITE`, zero `CAP_NET`, zero `CAP_CLOCK`) paired with safe `std`-only Rust references (`perf/v0_7_exit/{cat,wc,grep,csv_agg}.rs`), passing independent output/exit-code specs and `rul run --diff-ro` (`Tier 0 == ELF64 AOT == rustc -O`):
    - `cat.{rls,rs}`: streams `stdin` or arbitrary file operands through a fixed `64 KiB` buffer with partial-write retry, binary `0x00`/`0xFF` preservation, and `cat: <path>: errno <POS_ERRNO>` continuation on error.
    - `wc.{rls,rs}`: streams `stdin` or file operands through a fixed `64 KiB` buffer preserving cross-chunk POSIX `"C"` whitespace word state, single-space unpadded counts, and multi-file `total` line.
    - `grep.{rls,rs}`: fixed-substring `grep -F` with single-pass 4x-unrolled chunk scanning, `64 KiB` buffered `stdout`, growable carry-over buffer handling `> 64 KiB` (`150 KiB`) multi-chunk lines, `<path>:` multi-file prefixing, empty-pattern semantics, and POSIX `0`/`1`/`2` exit-code precedence.
    - `csv_agg.{rls,rs}` + `csv_kernel.rls` (`cap 0x0`): single-pass leaf `id,flag,price,qty` parser (`\n`/`\r\n`, upfront `SysStat` `RegionNew` pre-allocation into exact integer-cent `F64`/`BoolMask` columns with `RegionGrow` fallback) dispatching active revenue and min/max price to linked 256-bit AVX2 `RegionColumn`/`RegionColumnStore`/`SelectZero`/`Mul`/`ReduceSum`/`ReduceMin`/`ReduceMax` kernels (`AotCompileReport.avx2_vectorized == true`).
  - **Measured `v0.7` Performance Gate (`x86_64`, release build, min of 5 alternating single-threaded runs, `>= 100 ms` `rustc -O` baseline, byte-identical output; exact ratios vary with host CPU frequency/load)**:
    - `cat` (`320.00 MiB`): `182.45 ms` vs `rustc -O` `169.54 ms` (**`1.08x`** `<= 2.0x`, `8,207 B` ELF64, `72.35 us` codegen)
    - `wc` (`198.36 MiB`, 3.2M lines): `310.76 ms` vs `rustc -O` `293.32 ms` (**`1.06x`** `<= 2.0x`, `12,308 B` ELF64, `105.94 us` codegen)
    - `grep` (`198.36 MiB`, 3.2M lines): `265.09 ms` vs `rustc -O` `340.49 ms` (**`0.78x`** `<= 2.0x`, `20,517 B` ELF64, `297.32 us` codegen)
    - `csv_agg` (`100.91 MiB`, 5.5M rows, AVX2 `csv_kernel`): `410.69 ms` vs `rustc -O` `360.86 ms` (**`1.14x`** `<= 2.0x`, `16,570 B` ELF64, `164.23 us` codegen; back-to-back rerun: `480.04 ms` vs `451.60 ms` = **`1.06x`**)
  - **Measured `v0.7` Linearity Gate (`x86_64`, release build, 2-module 6,000-node vs 60,000-node stress inputs mixing `Sys*` and Columnar Kernel `Func`s + 4 exit programs)**:
    - `stress_6k` (6,000 nodes): verify `372.23 us`, link `856.19 us`, AOT codegen `257.67 us` (`42.95 ns/node`)
    - `stress_60k` (60,000 nodes): verify `3.87 ms` (**`10.38x`** `<= 15.0x`), link `8.88 ms` (**`10.37x`** `<= 15.0x`), AOT codegen `2.70 ms` (**`45.03 ns/node`** `<= 50 ns/node`, **`10.49x`** `<= 15.0x`)
    - Linked exit programs: `cat` (630 nodes: `50.07 us` verify / `113.80 us` link / `51.81 us` codegen), `wc` (1,017 nodes: `79.43 us` / `177.34 us` / `81.05 us`), `grep` (2,894 nodes: `247.84 us` / `542.03 us` / `210.50 us`), `csv_agg` (1,477 nodes: `118.00 us` / `281.33 us` / `132.81 us`).
  - **Specification, Roadmap & Consistency Test**: Finalized `docs/rul_spec_v0.md` to the full 91-opcode / 12-`ProofRuleKind` `v0.7` specification without removing any `v0.4`–`v0.6` normative rules, updated `ROADMAP.md` Milestone 3, and added automated spec-vs-ISA consistency verification (`test_v07_spec_opcode_catalog_consistency`).

### Added (`v0-7-columnar-bridge-3` — 91-Opcode ISA: `RegionColumn` & `RegionColumnStore` AVX2 SIMD Bridge)
- Added `RegionColumn = 0x6A` and `RegionColumnStore = 0x6B` enabling pure Columnar Kernel `Func`s compiled directly through the 256-bit AVX2 `YMM` + SSE2 scalar-tail backend (`AotCompileReport.avx2_vectorized == true`) with canonical 8-lane `acc[k & 7]` `ReduceSum` bit-for-bit `Tier 0 == ELF64 AOT` parity, `columnar_func_frame_units` stack-budget accounting, and Stage 8 linker slot relocation (`src/v07_columnar_bridge_tests.rs`).
- **Measured `v0.7` AVX2 Bridge Gate (`N = 8,000,000` `f64` = `128 MiB`, 20 iterations, 7 runs)**: bridged steady-state `16.447 ms` vs standalone `.rl` AVX2 binary `31.657 ms` (**`0.52x`** `<= 1.15x`, `avx2_vectorized == true`).

### Added (`v0-7-net-epoll-2` — 89-Opcode ISA: IPv4/IPv6 TCP/UDP Sockets & Portable `epoll` Multiplexing)
- Added 12 `CAP_NET` (`0x40`)-gated socket & `epoll` opcodes (`SysSocket = 0x79`, `SysSetsockopt = 0x7A`, `SysBind = 0x7B`, `SysListen = 0x7C`, `SysAccept = 0x7D`, `SysConnect = 0x7E`, `SysGetsockname = 0x7F`, `SysSendTo = 0x80`, `SysRecvFrom = 0x81`, `SysEpollCreate = 0x82`, `SysEpollCtl = 0x83`, `SysEpollWait = 0x84`) with `MSG_NOSIGNAL`, non-blocking `EINPROGRESS`, `SOCK_CLOEXEC`/`EPOLL_CLOEXEC`, portable `[events_mask, user_token]` `I64` pairs, and `Tier 0 == ELF64 AOT` parity (`src/v07_net_epoll_tests.rs`).

### Added (`v0-7-fs-clock-args-1` — 77-Opcode ISA: Fine-Grained OS Capabilities, Process Arguments, `SysExit` & FS/Clock Syscalls)
- Added fine-grained `CapabilityMask` bits (`CAP_FS_READ = 0x10`, `CAP_FS_WRITE = 0x20`, `CAP_NET = 0x40`, `CAP_CLOCK = 0x80`, `CAP_STDIO = 0x100`), 9 region-safe syscalls (`SysArgc = 0x70`, `SysArgv = 0x71`, `SysOpenAt = 0x72`, `SysRead = 0x73`, `SysWrite = 0x74`, `SysClose = 0x75`, `SysStat = 0x76`, `SysClockGettime = 0x77`, `SysExit = 0x78` clamped to `0..=63`), 4-tier `r15` sizing (`0`/`4096`/`8192`/`16384` bytes) with a program-owned 1024-entry Virtual FD Table (`[r15 + 8192..16384)`), Stage 8 linker relocation, and `rul run [--tier0 | --diff-ro] [file] [-- <args...>]` (`src/v07_fs_clock_args_tests.rs`, `tests/cli_fs_v07.rs`).

### Changed (CLI)
- `rul run <file> -- <args...>` now requires an explicit `--` separator before forwarding guest CLI arguments to the executed Rul program, and OS I/O programs run natively once by default (use `--tier0` for interpreter-only or `--diff-ro` for read-only/stdio differential `Tier 0 == ELF64 AOT` checks).

---

## [0.6.0] — 2026-11-26

Milestone 2 (**Ownership Across Joins, Linking & Rul Standard Library**: `v0-6-ownership-1` through `v0-6-stdlib-exit-4`) — completing the 68-opcode ISA with zero new opcodes added for the standard library or exit programs.

### Added (`v0-6-stdlib-exit-4` — Region-Backed Stdlib, Three Linked Exit Programs & Performance Gate)
- **Region-backed Rul standard library modules (`stdlib/`, `cap 0x0`, zero new opcodes)**:
  - Declared I/O region bounds across stdlib and exit programs: `std.io.in <= 128 MiB` (`134,217,728` bytes), `std.io.out <= 256 MiB` (`268,435,456` bytes, `MAX_REGION_BYTES`); exceeding declared region bounds fails closed via ISA exit codes `71`/`74`.
  - `stdlib/vec.rls`: multi-instance growable `I64` & `U8` vector module using a descriptor table (`vec.meta`: up to 1,023 descriptors `[kind, offset, len, cap]`) and backing storage regions (`vec.i64_data` up to `4,194,304` `i64`s / `32 MiB`, `vec.u8_data` up to `16,777,216` bytes / `16 MiB`) supporting `>= 2` concurrent logical `Vec` instances, `BrTable` tagged-enum dispatch in `vec::clear`, exponential growth with frontier/relocation handling, and bulk span `vec::append_i64` / `vec::append_u8`.
  - `stdlib/string.rls`: bulk/span RFC 3629 `str::utf8_validate` (256-byte `const_data` byte-class table + `BrTable` validating 1..4-byte UTF-8 and rejecting overlong encodings, UTF-16 surrogates `U+D800..U+DFFF`, `> U+10FFFF`, and truncated sequences), `str::eq_span`, 4x-unrolled `str::find_substr`, `str::parse_i64`, `str::fmt_i64`, and `str::append_input_span`, declaring `FuncRegionEffect` `Leased -> Leased` on `std.io.in`, with chunked `256 x 999,999` static `LoopBound` loops covering the full `128 MiB` input region (including long digit strings and `> 1,000,000`-byte patterns).
  - `stdlib/hashmap.rls`: open-addressing power-of-two byte-keyed `I64` hash map using 64-bit FNV-1a (`map::init`, `map::set_span`, `map::get_span`, `map::del_span`, `map::count`, `map::last_found`) over SoA columns (`map.kmeta` packing `[state:2 | koff:30 | klen:30]`, `map.hash`, `map.val`, `map.keys` + zero-copy `RegionDrop`/`RegionMove` scratch regions), supporting up to `33,554,432` slots (`23.48M` live keys at `0.7` load, exceeding the `~14.92M` theoretical distinct-key ceiling of a `128 MiB` KV stream) and `128 MiB` compacted live key bytes, tombstone deletion dispatched via `BrTable`, live-key compaction during rehash and under dead-key churn, chunked hash/copy/compare/rehash/probe loops, and `Leased -> Leased` on `std.io.in`.
- **Three separately verified, `rul link`-assembled exit programs & safe-Rust references (`perf/v0_6_exit/`, `src/v06_stdlib_tests.rs`)**:
  - Within the declared `128 MiB` input / `256 MiB` output bounds (and shared `MAX_JSON_DEPTH = 128` for `json_parser`), all three linked exit programs match their safe-Rust `rustc -O` references byte-for-byte across `Tier 0 == ELF64 AOT == rustc -O`:
  - `json_parser.{rls,rs}` (`stdlib/string.rls` + `stdlib/vec.rls`): zero-GC RFC 8259 JSON parser with `BrTable` token dispatch, `str::utf8_validate` on strings under live `RegionLease`, and shared deterministic `MAX_JSON_DEPTH = 128`.
  - `kv_store.{rls,rs}` (`stdlib/hashmap.rls` + `stdlib/string.rls`): line-delimited batch KV store (`SET`/`GET`/`DEL`/`COUNT`) using 64-bit FNV-1a hashing in both Rul and safe `std`-only Rust, backed by a `1 MiB` flush-on-full scratch buffer into `std.io.out` (`<= 256 MiB`).
  - `wc_grep.{rls,rs}` (`stdlib/string.rls`): buffer-level `wc` (`lines`/`words`/`bytes`) + `grep` (`matches` + 63-bit FNV-1a matched-line digest) using `str::find_substr` under live `RegionLease`.
  - Added single-pass `ScRegAllocState::live_gpr_mask` tracking, in-place GPR-immediate ALU fast path, single-lookup node analysis/emission, and `fn_body_buf` pre-reservation in `src/aot.rs` (preserving `Tier 0 == ELF64 AOT` equivalence while keeping `stress_60k` codegen well under `50 ns/node` on an unthrottled host).
  - **Representative `v0.6` Performance Gate (`x86_64`, release build, min of 5 alternating single-threaded runs, `Tier 0 == ELF64 AOT == rustc -O`, `>= 100 ms` reference; exact timings vary with host CPU frequency/load)**:
    - `json_parser` (`100.80 MiB`, 900k records): `631.42 ms` vs `rustc -O` `373.15 ms` (**`1.69x`** `<= 2.0x`, `25,506 B` ELF64)
    - `kv_store` (`32.80 MiB`, 2.0M ops, FNV-1a): `631.99 ms` vs `rustc -O` `406.86 ms` (**`1.55x`** `<= 2.0x`, `25,110 B` ELF64)
    - `wc_grep` (`86.64 MiB`, 1.4M lines): `885.27 ms` vs `rustc -O` `530.86 ms` (**`1.67x`** `<= 2.0x`, `12,880 B` ELF64)
  - **Measured `v0.6` Linearity Gate (`x86_64`, release build, 2-module 6,000-node vs 60,000-node stress inputs & exit programs; load average ~9.4)**:
    - `stress_6k` (6,000 nodes): verify `230.13 us`, link `532.33 us`, AOT codegen `179.24 us` (`29.87 ns/node`)
    - `stress_60k` (60,000 nodes): verify `2.30 ms` (**`10.01x`** `<= 15.0x`), link `5.58 ms` (**`10.48x`** `<= 15.0x`), AOT codegen `1.87 ms` (**`31.17 ns/node`** `<= 50 ns/node`, **`10.43x`** `<= 15.0x`)
    - Linked exit programs: `json_parser` (3,477 nodes: `161.07 us` verify / `389.86 us` link / `219.08 us` codegen), `kv_store` (2,666 nodes: `128.49 us` / `313.55 us` / `181.46 us`), `wc_grep` (1,369 nodes: `63.78 us` / `156.52 us` / `79.64 us`).
- **Specification & Roadmap Finalization (`docs/rul_spec_v0.md`, `ROADMAP.md`, `CHANGELOG.md`)**:
  - Updated `docs/rul_spec_v0.md` to the full 68-opcode `v0.6` catalog, Section 5a/5b binary layout, `ProofRuleKind` `1..=12`, `ArenaVersionTrie` `O(N + A)` multi-arena joins, `FuncRegionEffect` `pre=leased` exact-match semantics, exit code `76`, `rul check --json`, `rul link`, and `stdlib/`.
  - Aligned `ROADMAP.md` terminology to "statically named, typestate-tracked regions" and recorded all Milestone 2 deliverables and measured benchmark ratios.

### Added (`v0-6-linker-3` — Section 5b `link_meta`, Separate Verification & Verified `rul link`)
- Added Section 5b (`link_meta`, canonical `RLMK` v1 symbol table, `RulHeader[44..48]`, max `2 MiB`), lossless `.rls` `export`/`import` directives (`func` and `region`), `verify_module` vs fail-closed `UnresolvedImport` in `verify_program`, and `link_modules` / `rul link` enforcing zero silent capability escalation, exact `FuncSig`/`FuncRegionContract`/`RegionDecl` checking, Section 5a + proof relocation with `<= 255` deduplicated node-proof ceiling, and deterministic min-heap Kahn topological ordering (`src/linker.rs`, `src/bin/rul.rs`, `src/v06_linker_tests.rs`, `tests/cli_link_v06.rs`).

### Added (`v0-6-data-dispatch-2` — 68-Opcode ISA: Section 5a `const_data`, Dense `BrTable` & Typed `CallIndirect`)
- Added Section 5a (`const_data`, `RulHeader[40..44]`, max `8 MiB`, `PF_R` ELF64 segment), domain-separated 64-bit FNV-1a hashing (preserving `v0.5.0` binary/hash compatibility when empty), and `RulCasStore` hash-collision rejection.
- Added `ConstDataLen = 0x08`, `ConstDataLoad = 0x09`, `BrTable = 0x5B` (inline PC-relative jump table), `CallIndirect = 0x5C` (fail-closed exit code `76` / `AOT_EXIT_INDIRECT_CALL_OOB` on out-of-range table index), and `ProofRuleKind` `9..=12` (`ConstDataSeg`, `ConstDataInBounds`, `BrTableSpec`, `CallTable`) (`src/v06_data_dispatch_tests.rs`).

### Added (`v0-6-ownership-1` — 64-Opcode ISA: `ArenaVersionTrie`, Region Typestate, Frame Rule & `StaticCostSummary`)
- Added `ArenaVersionTrie` (`O(N + A)` multi-arena `AffineToken` tracking with `O(1)` canonical root-ID joins across control-flow boundaries).
- Added statically named, typestate-tracked region ownership (`Owned`/`Leased`/`Moved` bitmasks), `RegionLease = 0x66`, `RegionEndLease = 0x67`, `RegionMove = 0x68`, `RegionDrop = 0x69`, and `ProofRuleKind::FuncRegionEffect = 8` (frame-rule composition with exact `pre=leased` semantics).
- Added `CAP_NONE` `StaticCostSummary` and `rul check --json` (`src/v06_ownership_tests.rs`, `tests/cli_check_v06.rs`).

---

## [0.5.0] — 2026-11-20

Milestone 1 (**Turing-Complete Core**: `v0-5-tc-core-1` through `v0-5-tc-core-4`) plus Phase P0 (Safety & Correctness), Phase P1 (AOT `YMM` Register Allocation), and Phase P1b (`Opcode::Fma` & AVX2 Vectorized `Ln`/`Exp`).

### Added (`v0-5-tc-core-4` — Single-Pass Structured Scalar Register Allocator & `v0.5` Performance Gate)
- **Single-pass linear-scan scalar register allocator (`src/aot.rs`, `docs/rul_spec_v0.md` §4)**:
  - Replaced the one-stack-slot-per-node structured `x86_64` `ELF64` emitter with one `O(N)` liveness pre-scan (16-byte compact `ScNodeInfo` records with loop-extended `last_use`, lazy barrier prefix counts, loop-depth-weighted local scores, scope-result reservation, and adjacent compare-branch fusion) plus one forward linear-scan register-allocating emission pass with forward `rel32` patching.
  - Allocated 10 GPRs (4 caller-saved `rdi`/`rsi`/`rdx`/`rcx` + 6 callee-saved `rbx`/`r12`/`r13`/`r8`/`r9`/`r10`) for `I64`/`U8`/`BoolMask`/loop fuel and 14 caller-saved `XMM` registers (`xmm2..=xmm15`) for `F64`, with reused 8-byte frame spill slots strictly bounded by `<= 8 * func_frame_units(node_count) = 8 * (72 + node_count)` bytes.
  - Added single-pass instruction selection: on-demand `ConstI64`/`ConstF64`/`Cast(ConstI64, U8)` materialization, fused integer `Cmp*` / `MaskNot(Cmp*)` branches, 32-bit `mov` lowering for `BitAnd 0xFFFF_FFFF`, 3-operand `lea` for `I64` `Add`/`Sub`, dying-operand two-operand register reuse, transient `rax` spill avoidance for immediately-consumed commutative ops, packed 32-bit-delta `r14` call-depth + stack-unit budget checks with a shared out-of-line `exit(75)` stub, zero-NOP function prologues, and non-mutating early-return base-case guards.
  - Kept the `.rl` binary format, opcode set, proof rules, `src/verifier.rs`, `src/engine.rs` (`Tier 0`), and the columnar AVX2 AOT path unchanged.
- **`v0.5` Exit Benchmarks, Rust References & Regression Gates (`perf/v0_5_exit/`, `src/tc_core4_tests.rs`)**:
  - Added standalone `.rls` programs and safe-Rust `std`-only references under `perf/v0_5_exit/` for `fib`, `quicksort`, `sieve`, `sha256`, and `brainfuck`.
  - Added `test_tc_core4_regalloc_differential` (520 deterministic fixed-seed structured programs including 120 high-pressure >16 live GPR + >16 live `F64` cases across loops, `If`/`Else`, and `Call`, verifying `Tier 0 == ELF64 AOT` and byte-identical deterministic `ELF64` output), `test_tc_core4_spilled_frames_stay_within_stack_budget` (>40 live `I64` values across recursive `Call` verifying exact `MAX_STACK_UNITS` boundary and exit `75` under `ulimit -s 64`), `test_tc_core4_performance_gate` (`#[ignore]`), and `test_tc_core4_codegen_time_is_linear` (`#[ignore]`).
  - **Measured `v0.5` Performance Gate (`x86_64`, release build, 5 alternating single-threaded runs, `ELF64 AOT == rustc -O`; `Tier 0 == ELF64 AOT` verified at `tc-core-3` sizes)**:
    - `fib(40)`: `378.47 ms` vs `rustc -O` `190.77 ms` (**`1.98x`** <= `2.0x`, `1,262 B` ELF64, `4.28 us` min codegen)
    - `quicksort` (2,000,000 `I64`s): `179.36 ms` vs `rustc -O` `122.80 ms` (**`1.46x`** <= `2.0x`, `2,084 B` ELF64, `8.54 us` min codegen)
    - `sieve` (`N = 50,000,000`): `408.08 ms` vs `rustc -O` `362.25 ms` (**`1.13x`** <= `2.0x`, `1,752 B` ELF64, `6.10 us` min codegen)
    - `sha256` (64 MiB): `396.71 ms` vs `rustc -O` `239.52 ms` (**`1.66x`** <= `2.0x`, `5,368 B` ELF64, `30.12 us` min codegen)
    - `brainfuck` (3x nested loop): `510.44 ms` vs `rustc -O` `326.14 ms` (**`1.57x`** <= `2.0x`, `2,964 B` ELF64, `10.02 us` min codegen)
  - **Measured Codegen Linearity (`AotCompileReport.codegen_ns`, min of 5 release compilations)**:
    - `stress_6k` (6,000 nodes, >=64 live): `189.64 us` (`31.61 ns/node` <= `50 ns/node`)
    - `stress_60k` (60,000 nodes, >=64 live): `1,932.44 us` (`32.21 ns/node` <= `50 ns/node`, **`10.19x`** scaling <= `15.0x`)

### Added (`v0-5-tc-core-3` — 60-Opcode ISA: Modular Function Table, `CAP_DIVERGE`-Gated Recursion, Host-Independent Stack Budget & Five `v0.5` Exit Programs)
- **Modular function scopes & `FuncSig` (`src/bytecode.rs`, `src/verifier.rs`)**:
  - Added `Func = 0x57`, `Return = 0x58`, `Call = 0x59`, `CallArg = 0x5A`, `ProofRuleKind::FuncSig = 5`, `FuncSigInfo`, `MAX_CALL_DEPTH = 4096`, `MAX_STACK_UNITS = 1 << 20`, `MAX_FUNC_NODES = 65_535`, `CALL_ARG_SENTINEL = 0xFFFF`, and `func_frame_units(node_count) = 72 + node_count`.
  - Indexed `FuncSig` entries by `func_id` in one linear proof pre-scan (supporting >255 functions and >65,536 total program nodes), enforced dense ascending declaration order `0..N`, `Func.proof_idx == 0`, function-relative node operands (`<= 65,535` nodes per function scope), per-activation 64 locals pre-initialized with `0..arity` parameters (`0..=4`), pure `token_op` enforcement in function programs, and entry point validation (`last Func`, `arity == 0`, non-`void` return, `header.output_node == entry Func`).
  - Gated recursive and forward `Call` edges (`target_func_id >= caller_func_id`) behind `CAP_DIVERGE = 0x08` (`VerifyErrorKind::MissingCapability`), admitting self and mutual recursion under `CAP_DIVERGE`.
- **Host-independent fail-closed execution (`src/engine.rs`, `src/aot.rs`)**:
  - Implemented explicit heap-stack `Tier 0` function interpreter (`eval_functions_tier0`) with zero host stack recursion, enforcing `MAX_CALL_DEPTH` and `MAX_STACK_UNITS` (`ExecError::CallDepthExceeded`).
  - Extended single-pass forward-patch `ELF64` AOT emitter (`emit_x86_64_scalar_control_flow`) to map a private stack (`8 * MAX_STACK_UNITS + 4096` bytes with bottom `PROT_NONE` guard page), enforce identical `live_call_depth` and `live_stack_units` counters via `[r15 + 2048/2056]` (`AOT_EXIT_STACK_OVERFLOW = 75` / `AotError::StackOverflow`, never `SIGSEGV`, invariant under `ulimit -s 64`), and patch forward/recursive `call rel32` targets in one pass.
- **`.rls` assembler/decompiler (`src/transpiler.rs`)**: Lossless `.rls` $\leftrightarrow$ `.rl` round-trip for `Func`, `Return`, `Call`, `CallArg`, `func_sig` proof lines, and per-function symbolic-to-relative operand translation.
- **`v0.5` Exit Programs Suite (`src/tc_core3_tests.rs`)**: Verified `Tier 0 == ELF64 AOT` bit-for-bit and lossless `.rls` round-trip for all five `v0.5` exit programs: **Brainf\*ck interpreter** (Turing-completeness proof with nested `[...]`, `<>+-.,`, `!` input separator, 30,000-byte `U8` tape), recursive `fib(20)`, in-place `quicksort`, prime `sieve(N = 10_000)`, and FIPS 180-4 `sha256`.

### Added (`v0-5-tc-core-2` — 56-Opcode ISA: `U8`, `I64`/`U8` Bitwise & Checked Div/Rem, Declared Growable Regions, Byte I/O Regions & Proof-Based Bounds Elision)
- **Unsigned byte type & scalar integer/cast/mask ops (`src/bytecode.rs`, `src/verifier.rs`, `src/engine.rs`, `src/aot.rs`)**:
  - Added `ElemType::U8 = 0x5` (`u8x1` in `.rls`), `MaskNot = 0x28`, `Cast = 0x29`, `BitAnd = 0x2A`, `BitOr = 0x2B`, `BitXor = 0x2C`, `Shl = 0x2D`, `ShrU = 0x2E`, `Rem = 0x2F`, `ShrS = 0x38`, and `CmpLtU = 0x39`.
  - Extended `Add`/`Sub`/`Mul`/`Div`/`CmpGt`/`CmpLt`/`CmpEq`/`SelectZero` to scalar `U8` (wrapping modulo 256, unsigned compare/div/rem, shifts masked `& 7`) and `Div`/`Rem` to checked signed `I64` (shifts masked `& 63`).
  - Fail-closed equivalence across `Tier 0` and `ELF64` AOT on integer division/remainder by zero or `i64::MIN / -1` (`ExecError::IntegerDivisionError` / `AOT_EXIT_INT_DIV_ERR = 72`) and on `NaN` or out-of-range float-to-integer `Cast` (`ExecError::CastOutOfRange` / `AOT_EXIT_CAST_ERR = 73`).
  - Added `TypedScalar` / `RuntimeValue::TypedScalar` in `Tier 0` so non-`F64` scalar outputs report `(ElemType, bits)` directly instead of smuggling through `f64::from_bits`.
- **Statically declared growable regions & byte I/O (`ProofRuleKind::RegionDecl = 6`, `RegionIndexInBounds = 7`)**:
  - Added `RegionNew = 0x60`, `RegionGrow = 0x61`, `RegionLen = 0x62`, `RegionLoad = 0x63`, `RegionStore = 0x64`, and `RegionFree = 0x65` over `U8`, `I64`, and `F64` across up to 64 program-global region slots (`MAX_REGION_BYTES = 256 MiB`).
  - Verified declarations in one linear pre-scan of the proof table and checked every region opcode in `O(1)` (`tok=pure`), enforcing `min_len <= len <= max_len` (`ExecError::RegionAllocationFailed` / `AOT_EXIT_REGION_OOM = 74`), zero-initialization on startup/`RegionNew`/`RegionGrow`, and unsigned runtime bounds checks (`ExecError::RegionBoundsOutOfRange` / `AOT_EXIT_GATHER_OOB = 71`).
  - Added `RegionIndexInBounds` proof-based bounds-check elision for `ConstI64` and `BitAnd(_, ConstI64)` indices strictly below `bound_hi <= min_len`, preserving `VerifiedSummary.zero_runtime_bounds_checks = true` when all accesses are proven.
  - Added declarative byte input (`u8:input`, pre-filled from stdin / caller slice) and output (`u8:output`, flushed to stdout / returned bytes with zero stdout on fail-closed exit) regions, plus `SYS_mmap`/`SYS_mremap`/`SYS_munmap`/`SYS_read`/`SYS_write` lowering in `src/aot.rs` and stdin/stdout forwarding in `rul run`.
- **`.rls` assembler/decompiler (`src/transpiler.rs`)**: Lossless round-trip for `u8x1`, all 16 new opcodes, `region_decl` (`<elem>:<role>`), and `region_index_in_bounds`.

### Added (`v0-5-tc-core-1` — 40-Opcode ISA: Structured Control Flow, Typed Scalar Locals & `CAP_DIVERGE`)
- **Termination capability `CAP_DIVERGE = 0x08` (`src/bytecode.rs`, `src/verifier.rs`)**:
  - Termination is now a capability policy. Without `CAP_DIVERGE`, every `Loop` must carry a `ProofRuleKind::LoopBound = 4` witness (`1 <= bound_hi <= 1_000_000` back-edge iterations) or the verifier rejects the program with `VerifyErrorKind::MissingCapability`. With `CAP_DIVERGE`, unbounded loops (`proof_idx == 0`) are admitted.
- **Structured control flow (`Block = 0x50`, `Loop = 0x51`, `If = 0x52`, `Else = 0x53`, `End = 0x54`, `Br = 0x55`, `BrIf = 0x56`)**:
  - Verified in the same single forward `O(N)` pass with an explicit control stack: block matching, relative branch depths, scalar `BoolMask` conditions, sealing of inner SSA temporaries at `Else`/`End`, and `AffineToken` conservation across joins through `ProofRuleKind::BlockSig = 3`.
- **64-bit integer constants and typed scalar locals (`ConstI64 = 0x05`, `LocalGet = 0x06`, `LocalSet = 0x07`)**:
  - 64 local slots with definite-initialization and fixed-type checks (`VerifyErrorKind::UninitializedLocalRead`, `VerifyErrorKind::LocalTypeMismatch`); scalar `I64` `Add`/`Sub`/`Mul` wrap.
- **Execution (`src/engine.rs`, `src/aot.rs`)**:
  - Structured programs run in `Tier 0` and compile to standalone `x86_64` `ELF64` binaries through a dedicated single-pass scalar code generator (`compile_structured_to_elf64_bytes`) with `Tier 0 == AOT` results. A bounded loop that exceeds its `LoopBound` fails closed (`ExecError::LoopBoundExceeded` in `Tier 0`, exit code `70` in AOT).
  - `Tier 1` and `Tier 2` fail closed on structured programs with `ExecError::UnsupportedInColumnarTier`.
- **`.rls` assembler/decompiler (`src/transpiler.rs`)**: Lossless round-trip for all ten new opcodes and the `block_sig` / `loop_bound` proof rules.

### Changed (Roadmap & Documentation)
- `ROADMAP.md` now states host-independent recursion limits, function signatures resolved by function id with function-relative operands, statically declared regions, static resource bounds in sandbox mode, a scalar register-allocation slice with a performance gate, the `v0.6` ownership/linking/data-section work, the `v0.7` columnar bridge, and a binary format change schedule.
- `README.md`, `docs/about_rul.md`, `docs/new_language_for_AI.md`, and `docs/rul_spec_v0.md` are aligned with the six-milestone roadmap and the 40-opcode ISA.

### Added (Phase P1b — 30-Opcode ISA: `Opcode::Fma` & Vectorized 256-Bit AVX2 `Ln`/`Exp`)
- **Explicit `Opcode::Fma = 0x27` (`src/bytecode.rs`, `src/verifier.rs`, `src/transpiler.rs`, `src/engine.rs`, `src/aot.rs`)**:
  - Added single-rounded IEEE-754 fused multiply-add (`out[i] = fma(a[i], b[i], c[i]) = a[i] * b[i] + c[i]`) as the 30th opcode in the 128-bit `NodeFrame` ISA, packing ternary operands `(b: u16, c: u16)` into `in_b: u32` (`NodeFrame::encode_fma_bc` / `NodeFrame::decode_fma_bc`) while preserving the fixed 16-byte frame layout.
  - Added `.rls` $\leftrightarrow$ `.rl` assembly/decompilation/disassembly support (`node $dst = Fma f64x8 a=$a b=$b c=$c`, `SymbolicGraphBuilder::emit_fma_op`).
  - Lowered `Opcode::Fma` in `src/aot.rs` to 256-bit AVX2 FMA3 (`vfmadd213pd` / `vfmadd231pd`) in the `5a` vector loop and 64-bit FMA3 (`vfmadd213sd`) in the `5b` scalar tail and `8` post-reduction scalar epilogue.
  - **Measured Speedup (`BM-HORNER-50`, 50-step Horner polynomial, 10,000,000 `f64` elements = 80 MB SoA)**:
    - Explicit `Opcode::Fma` cuts the graph from 104 SSA nodes (`Mul+Add`) to 54 SSA nodes (`Fma`), shrinking the standalone `ELF64` binary from **3,872 B** to **2,877 B** (`2,757 B` machine code, compiled in **`10.07 us`**).
    - Execution time on 10,000,000 elements drops to **40.34 ms median (`34.74 ms` min, `1.98 GB/s`)** — **`3.33x` faster** than `[A] Hand-Written C/Rust 8-Acc Horner-50` (**134.24 ms**), **`2.70x` faster** than `Mul+Add` AOT (**108.75 ms**), and **`9.81x` faster** than the pre-P1 stack-slot AOT baseline (**396 ms**).
- **Vectorized 256-Bit AVX2 `Opcode::Ln` and `Opcode::Exp` (`src/aot.rs`)**:
  - Replaced the 4-way scalar `x87` (`fyl2x` / `f2xm1`) calls inside the 256-bit AVX2 loop (`5a`) with branchless 4-lane AVX2 + FMA3 polynomial evaluation (`emit_avx2_ln_ymm` using `2^54` subnormal normalization, `fdlibm` rational reduction `s = (m - 1) / (m + 1)` + `Lg1..Lg7`, and Cody-Waite `LN2_HI`/`LN2_LO`; `emit_avx2_exp_ymm` using Cody-Waite range reduction, split `2^k1 * 2^k2` scaling for `k = 1024` and gradual subnormal underflow, and degree-12 FMA3 Horner evaluation) with full IEEE-754 special-case masking (`Ln`: `0 -> -Inf`, `< 0 -> NaN`, `+Inf -> +Inf`, `NaN -> NaN`; `Exp`: `< -745.1332 -> 0.0`, `> 709.7827 -> +Inf`, `NaN -> NaN`).
  - Math constant slots (`38 x 32 B = 1,216 B`) are allocated and pre-broadcast only when `needs_vec_math` is true (`has_live_ln || has_live_exp`), incurring zero frame or code size overhead for non-transcendental programs.
  - **Measured Speedup (`BM-TRANSCENDENTAL-LN-EXP`, `sum(exp(ln(x) * 0.5))` on 1,000,000 `f64` elements = 8 MB SoA)**:
    - Standalone `ELF64` binary (`2,962 B`, `2,842 B` machine code) executes in **4.44..8.17 ms median across runs (`1.22x..2.26x` faster than `Rust/glibc` scalar `x.ln() + exp()` at `6.95..12.87 ms`, including standalone `ELF64` subprocess spawn and `mmap` overhead)** while matching `libm` output to `< 1e-13` relative error (`2.202161542e6`) across normal and subnormal domains.

### Breaking / Tightened Verifier Semantics
- **`src/verifier.rs` (`ArenaSlice` & `Gather` Effective Target Bound Check)**:
  - Tightened `ProofEntry` validation for `Opcode::ArenaSlice` (`proof.rule_kind == 1`) and `Opcode::Gather` (`proof.rule_kind == 2`).
  - Previously, `proof.bound_hi` was checked only against `target_arena.element_count`. When the target operand `in_a` was an `ArenaSlice` of length `n < target_arena.element_count`, a proof with `n < bound_hi <= target_arena.element_count` was accepted by the verifier.
  - Now, `proof.bound_hi` is checked against `effective_target_len = n.min(target_arena.element_count)`, rejecting any `ArenaSlice` or `Gather` whose `bound_hi` exceeds the sliced target column length with `VerifyErrorKind::InvalidRefinementProof`.

### Fixed (Phase P0 — AOT & CLI Safety)
- **`src/aot.rs` (Per-Column `slice_offset` & `effective_len` Propagation)**:
  - Replaced global `domain_start` overwrite on `ArenaSlice` with per-column `AotColMeta { arena_id, slice_offset, effective_len }` tracking across `ArenaInput`, `ArenaSlice` (including nested `ArenaSlice(ArenaSlice)`), and `Gather(ArenaSlice)`.
  - `Gather` now validates runtime index `rax < target_meta.effective_len` (`cmp rax, r9; jae exit(67)`) and addresses `target_base + (target_meta.slice_offset + rax) * 8`, eliminating cross-arena out-of-bounds reads on sliced arenas.
- **`src/aot.rs` (Zero-SIGBUS Arena File Size Verification)**:
  - Added `SYS_lseek(fd, 0, SEEK_END)` file-size verification before `SYS_mmap` in standalone `ELF64` binaries so truncated or short arena data files exit cleanly with code `66` instead of crashing with `SIGBUS`.
- **`src/aot.rs` (Exact IEEE-754 Integer Validation in `Gather`)**:
  - Added `roundsd xmm1, xmm0, 3` (`round toward zero`) + `ucomisd xmm0, xmm1` (`jne` / `jp` to `exit(67)`) before `cvttsd2si rax, xmm0` in both the AVX2 4-lane loop and SSE2 scalar tail, rejecting fractional (`1.5`), negative (`-0.5`), out-of-range (`1e20`), and `NaN` indices identically to Tier 0/1/2 while accepting `-0.0` as index `0`.
- **`src/bin/rul.rs` (1 GiB Arena Data File Limit)**:
  - Separated `MAX_ARENA_DATA_BYTES = 1 GiB` (`1,073,741,824` bytes) for `arena_*.bin` columnar inputs from `MAX_RL_FILE_BYTES = 16 MiB` for `.rl` bytecode files.

### Performance (Phase P1 — Linear-Scan `YMM` Register Allocator & Vectorized `Abs`)
- **`src/aot.rs` (Linear-Scan `YMM` Register Allocation)**:
  - Computed exact per-node `last_use` lifetimes inside the elementwise loop and allocated 12 caller-saved `YMM` registers (`ymm2..ymm13`) across `ConstF64` (up to 4 hot constants pre-broadcast into `YMM` before the loop), `ArenaInput`, `ArenaSlice`, `Add`, `Sub`, `Mul`, `Div`, `Min`, `Max`, `Sqrt`, `Floor`, `Ceil`, `Abs`, `CmpGt`, `CmpLt`, `CmpEq`, `MaskAnd`, `MaskOr`, and `SelectZero`, with automatic stack-frame spill/reload when more than 12 columns are simultaneously live.
  - Vectorized `Opcode::Abs` in the AVX2 loop into a single 256-bit `vandpd` instruction against a pre-broadcast `0x7FFF_FFFF_FFFF_FFFF` sign-clear mask at `[rbp - 64]`.
  - **Measured Speedup (`BM-HORNER-50`, 50-step Horner polynomial, 104 SSA nodes, 10,000,000 `f64` elements = 80 MB SoA)**:
    - AOT loop instructions per 4-lane vector iteration dropped from **303 (`vmovupd` stack round-trips)** to **103 (`vmulpd`/`vaddpd` register-to-register)**.
    - Standalone `ELF64` binary size for `BM-HORNER-50` shrank from **5,312 B (`main`)** to **3,872 B** (compile latency `~20.4 us`).
    - Execution time on 10,000,000 elements dropped from **396 ms (`main`)** to **106.58 ms (`3.72x`..`3.96x` speedup)**, matching `[A] Hand-Written C/Rust 8-Acc Horner-50` (**107.96 ms**, **`1.01x`**) and `gcc -O3 -mavx2 -mno-fma` (**94 ms**).

---

## [0.4.0] — 2026-11-03

### Added
- **29-Opcode ISA (`src/bytecode.rs`, `src/verifier.rs`, `src/transpiler.rs`, `src/engine.rs`, `src/aot.rs`)**:
  - Added unary math opcodes: `Abs` (`0x1A`), `Sqrt` (`0x1B`), `Floor` (`0x1C`), `Ceil` (`0x1D`), `Ln` (`0x1E`), and `Exp` (`0x1F`), including hardware x87 transcendental stencils (`fyl2x`, `f2xm1`, `fscale`) in `src/aot.rs`.
  - Added binary boolean mask logic opcodes: `MaskAnd` (`0x25`) and `MaskOr` (`0x26`).
  - Added horizontal minimum reduction opcode: `ReduceMin` (`0x24`).
- **Multi-Reduction and Post-Reduction Scalar DAGs (`src/engine.rs`, `src/aot.rs`)**:
  - Extended Tier 2 fused execution and standalone `ELF64` AOT compilation to evaluate multiple reductions in a single pass and compute arbitrary scalar DAG expressions after reduction.
- **Community Governance Documents**:
  - Added `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, and `SECURITY.md`.

---

## [0.3.1] — 2026-11-02

### Fixed
- Eliminated redundant arena file writes during `rul run` AOT execution.
- Added explicit disclosure when `rul-mcp` tools (`rul_trace`, `rul_test_differential`, `rul_autotune_schedule`) evaluate synthetic fallback inputs.
- Synchronized crate version and `rul-mcp` protocol server metadata.

---

## [0.3.0] — 2026-11-01

### Added
- **Expanded 20-Opcode ISA**: Added `Div` (`0x13`), `Min` (`0x16`), `Max` (`0x17`), `CmpLt` (`0x18`), and `CmpEq` (`0x19`) across all execution tiers and `x86_64` AVX2 `ELF64` AOT codegen.
- **White-Box Execution Tracer (`rul trace` & `rul_trace` MCP tool)**:
  - Implemented `trace_program` and `format_trace_table` in `src/engine.rs` to inspect per-node `min`, `max`, `sum`, `nan_or_inf_count`, and sample head values across all SSA nodes.

### Fixed
- Replaced `wrapping_add(1)` on `AffineConsume` version transitions with `checked_add(1)` returning `VerifyErrorKind::TokenVersionOverflow` on `u16::MAX`.
- Hardened `Opcode::Gather` to reject fractional floating-point indices (`raw_idx.fract() != 0.0`).
- Updated `VerifiedSummary.zero_runtime_bounds_checks` to reflect `!has_gather`.

---

## [0.2.0] — 2026-10-29

### Added
- Standalone `rul` CLI toolchain (`new`, `check`, `build`, `run`, `autotune`, `inspect`, `decompile`) and `install.sh` installer.
- Lossless `.rls` <-> `.rl` symbolic assembler and decompiler (`src/transpiler.rs`).
- In-memory JSON-RPC 2.0 MCP server (`src/mcp.rs`, `src/bin/rul_mcp.rs`).
- Content-Addressed Store (`RulCasStore`) with `I64`/`U8` verified intrinsics (`src/cas.rs`) and zero-panic `#[repr(C)]` embedding API (`src/ffi.rs`).

---

## [0.1.0] — 2026-10-28

### Added
- Initial `.rl` binary specification (`RulHeader`, `ArenaDescriptor`, `ProofEntry`, and 16-byte `NodeFrame`).
- Single-pass `O(N)` linear static verifier (`src/verifier.rs`).
- 3-tier execution engine (`Tier 0` interpreter, `Tier 1` vector stencils, `Tier 2` L1-cache tile fuser with `ArenaZoneMap` skipping) and direct Linux `x86_64` `ELF64` AOT compiler (`src/aot.rs`).
- 10-pipeline differential verification suite (`src/suite10.rs`) and Zenodo archival registration (`DOI: 10.5281/zenodo.23722094`).
