# c-vs-rul-bench

Benchmark the same `f64` columnar kernel written in C and in Rul (`.rl`) - <https://github.com/rul-lang/rul>,
with identical input data and comparable timing methodology on any host.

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
| `bench.sh` | Orchestrates toolchain discovery/build, data generation, C compilation, timing, and the summary table |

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

- C: the arena file is `fread` once, then the compute kernel runs
  `C_ITERS` times; best wall time wins (file I/O excluded).
- Rul: `rul check` verifies the program, then `rul autotune main.rls`
  sweeps `ExecPolicy` candidates (`AutoL1Tile`, `SimdStream`, `MultiCore`)
  and reports `exec_ns` for the in-process Tier-2 fused engine. The script
  takes the min `ExecNs` per policy across `RUL_ROUNDS` invocations to
  damp single-shot noise.
- Rul AOT (Linux only): on Linux, `bench.sh` additionally runs
  `rul build` and times the resulting standalone ELF64 directly.

## Sample results

macOS (Apple Silicon), `N = 8,388,608` (64 MiB):

```text
C-intrinsics (NEON)   4.25 ms
C-auto-vec (-O3)      2.17 ms
Rul-T2 MultiCore      1.40 ms   (~46 GB/s)
Rul-T2 SimdStream     1.79 ms   (~37 GB/s)
```

→ Rul is ~1.5x faster than the best C variant, ~3x vs hand-written NEON.

All implementations produce identical output (`6.9236808061e+11`),
cross-checked against `rul trace` / `rul run --tier0`.

## Caveats

- `rul build`/`rul run` emit Linux ELF64 only (no Mach-O/PE backend
  yet). On macOS the native binary cannot exec, so `bench.sh` reports
  Tier-2 engine timings via `rul autotune`. On Linux it also times the
  compiled AOT ELF.
- Rul `exec_ns` is measured per autotune round inside the Rust engine —
  it excludes verify/compile time and process startup, matching the C
  side which times only the compute loop.
- When modifying the kernel, keep the threshold (`100.0`) in sync across
  `main.rls` (`ConstF64` node) and `main.c` — they are independent literals.

## Manual commands

```bash
python3 gen_data.py 8388608 # regenerate data/arena_0.bin
cc -O3 -march=native -o bench_intrinsics main.c
./bench_intrinsics data/arena_0.bin 7

RUL=../../target/release/rul # or any `rul` binary on PATH
$RUL check main.rls
$RUL autotune main.rls # per-policy ExecNs
$RUL trace main.rls # white-box per-node trace
```
