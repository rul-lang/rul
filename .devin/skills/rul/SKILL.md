---
name: rul
description: Author, verify, compile, and run Rul (.rl/.rls) programs — the 128-bit binary/columnar DSL with the `rul` CLI toolchain. Use when writing or debugging .rls source, assembling .rl binaries, or benchmarking Rul kernels.
---

# Rul Language Skill

Rul (`.rl`) is a 128-bit binary programming language for AI agents: programs
are flat forward SSA graphs of fixed 16-byte `NodeFrame` instructions.
Humans/agents write symbolic `.rls` text; the toolchain assembles it to
binary `.rl`, verifies it in a single O(N) pass, and compiles to native code.

## Toolchain

Binary: `rul` (build with `cargo build --release --bin rul` in this repo;
release tarballs also exist). Companion: `rul-bench` (`--bin rul-bench`).

```bash
rul new <dir> # scaffold project: rul.toml, src/main.rls, data/arena_0.bin
rul check [file.rls] # single-pass O(N) verifier (add --json for diagnostics)
rul run [--tier0|--diff-ro] [file] # verify + execute
rul trace [file] # white-box per-node min/max/sum/NaN trace
rul inspect <file> # disassemble .rl/.rls into NodeFrame table
rul decompile <file.rl> # binary .rl -> lossless .rls text
rul link <mods...> -o out.rl --entry <name> # link modular .rl/.rls
rul build [--target x86_64|aarch64] [file] # .rls -> standalone ELF64
rul autotune [file] # sweep ExecPolicy (AutoL1Tile/SimdStream/MultiCore), prints exec_ns
rul-bench # built-in perf suite (verifier + 10M-record pipelines)
rul-bench --fuzz # adversarial/differential fuzz campaign
```

## Authoring `.rls`

Structure rules (violations fail `rul check`):

- First directive must be `cap <MASK>` — least-privilege capability mask
  (`NONE`, `DIVERGE`, `FS_READ`, `FS_WRITE`, `NET`, `CLOCK`, `STDIO`,
  `TASK`, `FFI`; combine with `|` or hex).
- Then container directives: `arena`, `data seg`, `br_table`, `call_table`,
  `chan`, `ffi`, `proof`, `const`, `record`.
- Nodes: `node $name = <Opcode> <lane> [fg=0] [pol=l1] [proof=0] [tok=pure] <operands>`
- Forward SSA only: every `$operand` must reference a strictly earlier
  node (or function-relative inside `Func`..`End`). Values defined inside a
  `Block`/`Loop`/`If` scope cannot escape — pass state via `LocalSet`/`LocalGet`.
- End with `output $<scalar_node>` (or the entry `Func` node).
- Lanes: `f64x1/f64x4/f64x8`, `i64x1`, `u8x1`, `maskx1/maskx4/maskx8`.
- Columnar dataflow: `arena` + `ArenaInput` (`tok=read(0,1)`) is the input;
  finish with `ReduceSum`/`ReduceMax`/`ReduceMin` → `AssertContract`.

Proof numbering gotcha: `data seg`, `br_table`, `call_table`, `chan`
auto-append `ProofEntry`s in file order — put explicit `proof` directives
first or number sequentially after them.

Canonical references (read before non-trivial programs):

- `docs/rul_isa_card_v1.md` — full opcode/proof/directive reference (v1.0, 105 opcodes)
- `docs/rul_spec_v1.md` — frozen spec
- `bench/rul50/ref/RUL50-*.rls` — 50 example programs
- `perf/v0_*_exit/*.rls`, `perf/v0_8_exit/http_kv_server.rls` — real programs
- `stdlib/*.rls` — stdlib modules (vec, string, hashmap, io, http, sqlite)

## Data files

`arena <id>` columns are read from `data/arena_<id>.bin` relative to the
working directory: flat little-endian `f64` array, exactly `len*8` bytes
(see `write_arena_data_file` / `rul new` generator). Missing files fall
back to synthetic demo data with a `[RUL WARN]`.

## Execution tiers & platform caveat

- Tier 0: reference interpreter (`rul run --tier0`). Always works.
- Tier 2: fused SIMD/multi-core engine (`execute_tier2_fused`,
  surfaced via `rul autotune` `ExecNs`). Works on any host.
- AOT: `rul build`/`rul run` emit Linux ELF64 only (x86_64 +
  AArch64; Mach-O/PE are RFC-stage). On macOS the ELF cannot exec —
  `rul run` fails at the native stage; use `--tier0`, `autotune`, or `trace`
  for in-process verification/timing instead.

## Verify loop for new programs

```bash
rul check prog.rls # static verify first (fast, ~µs)
rul trace prog.rls # inspect per-node values
rul run --tier0 prog.rls # interpreter oracle (macOS-safe)
rul autotune prog.rls # engine timing per policy
```

`rul run` default mode cross-checks Tier0 == Tier2 == AOT automatically
on Linux; on macOS expect the AOT exec to fail — that is a platform
limitation, not a program bug.
