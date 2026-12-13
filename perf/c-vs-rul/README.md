# c-vs-rul-bench

Benchmark the same `f64` columnar kernel written in C and in Rul (`.rl`) - <https://github.com/rul-lang/rul>,
with identical input data and comparable timing methodology on Linux and Apple Silicon macOS.

## The kernel

Both implementations compute, over a flat `f64` column of length `N`:

```text
sum += (x > 100.0) ? x * x : 0.0
```

The workload is memory-bound SIMD streaming: read 8 bytes/element, compare,
multiply, select, and reduce — the canonical shape Rul's columnar
`f64x8`/`maskx8` ISA is designed for.

## Repository layout

| File | Purpose |
|---|---|
| `main.rls` | Rul program — 7-node SSA-DAG: `ArenaInput` → `ConstF64` → `CmpGt` → `Mul` → `SelectZero` → `ReduceSum` → `AssertContract` (`f64x8`, `pol=simd`) |
| `main.c` | C program with the same math. Two builds: hand-written AVX2 (x86) / NEON (ARM) intrinsics, and a `-O3 -ffast-math` auto-vectorized scalar variant (`-DRUL_BENCH_NO_INTRINSICS`) |
| `gen_data.py` | Generates `data/arena_0.bin` — N little-endian `f64` values, deterministic, ~80% above the threshold |
| `bench.sh` | Portable Bash 3.2+ orchestrator: toolchain discovery/build, data generation, C compilation, Tier-2 + standalone AOT timing, and summary table |

## Quickstart

```bash
./bench.sh [N] [C_ITERS] [RUL_ROUNDS]
```

Defaults: `N=8388608` (64 MiB), `C_ITERS=7`, `RUL_ROUNDS=5`.

Prerequisites: `python3`, a C compiler (`cc`), and the `rul` toolchain.
`bench.sh` locates `rul` via `$RUL_BIN`, then `<repo>/target/release/rul`,
then `PATH`; if none exists it runs `cargo build --release --bin rul`
in the repository root.

## How timing works

- **C (`bench_intrinsics` / `bench_autovec`)**: the 64 MiB arena file is `fread` once into memory outside the timer, then the compute kernel runs `C_ITERS` times; best in-memory wall time wins (file I/O and process startup excluded).
- **Rul Tier-2 (`rul autotune main.rls`)**: `rul check` verifies the program, then `rul autotune` sweeps `ExecPolicy` candidates (`AutoL1Tile`, `SimdStream`, `MultiCore`) and reports pure in-memory `ExecNs` for the Tier-2 fused SIMD engine. `bench.sh` takes the minimum `ExecNs` per policy across `RUL_ROUNDS` invocations, directly matching C's best-of-`N` in-memory compute methodology.
- **Rul Standalone AOT (`rul build main.rls`)**: on Linux (`ELF64` `x86_64`/`AArch64`) and Apple Silicon macOS (`Mach-O 64` `AArch64`), `bench.sh` also builds and executes the standalone native AOT binary (`build/main`) `C_ITERS` times, reporting both best and average wall time. Unlike the in-memory `C` and `Rul-T2` measurements, each standalone AOT run spawns a new OS process and maps/loads the 64 MiB `arena_0.bin` file from disk.

## Sample results

macOS (Apple Silicon), `N = 8,388,608` (64 MiB):

```text
C-intrinsics (NEON)   4.25 ms
C-auto-vec (-O3)      2.17 ms
Rul-T2 MultiCore      1.40 ms   (~46 GB/s)
Rul-T2 SimdStream     1.79 ms   (~37 GB/s)
```

→ In-memory compute: Rul Tier-2 is ~1.5x faster than the best C variant, ~3x vs hand-written 2-lane NEON.

All implementations produce identical output (`6.9236808061e+11`),
cross-checked against `rul trace` / `rul run --tier0` and the standalone AOT binary's 8-byte `f64` stdout.

## Caveats

- **In-memory compute vs. standalone AOT process timing**: `main.c` (`fread` once outside the loop) and `Rul-T2` (`rul autotune` `ExecNs`) both measure pure in-memory kernel compute, so the headline speedup compares `C-intrinsics` against `Rul-T2` (and `SimdStream` for single-core apples-to-apples). Standalone `Rul-AOT` (`build/main data/arena_0.bin`) is reported alongside as an end-to-end reference that includes OS process creation + mapping the 64 MiB arena file on every iteration.
- `bench.sh` avoids Bash 4+ associative arrays so it works out of the box on stock macOS `/bin/bash` 3.2 as well as Linux Bash 4/5.
- When modifying the kernel, keep the threshold (`100.0`) in sync across `main.rls` (`ConstF64` node) and `main.c` — they are independent literals.

## Manual commands

```bash
python3 gen_data.py 8388608 # regenerate data/arena_0.bin
cc -O3 -march=native -o bench_intrinsics main.c
./bench_intrinsics data/arena_0.bin 7

RUL=../../target/release/rul # or any `rul` binary on PATH
$RUL check main.rls
$RUL autotune main.rls # per-policy in-memory ExecNs
$RUL build main.rls # native ELF64 (Linux) or Mach-O 64 (macOS)
$RUL trace main.rls # white-box per-node trace
```
