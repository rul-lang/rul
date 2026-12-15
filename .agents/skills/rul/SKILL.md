---
name: rul
description: Author, verify, compile, and run Rul (.rul/.rl) programs — the 128-bit binary/columnar systems language with the `rul` CLI toolchain. Use when writing or debugging .rul source, assembling .rl binaries, linking stdlib/shared libraries, or benchmarking Rul kernels.
---

# Rul Language Skill

Rul (`.rl`) is a 128-bit binary programming language for AI agents: programs
are flat forward SSA graphs of fixed 16-byte `NodeFrame` instructions.
Humans and agents write symbolic `.rul` source files; the toolchain assembles
them to binary `.rl`, verifies them in a single O(N) pass, and compiles directly
to zero-dependency native machine code.

## Toolchain

Binary: `rul` (build with `cargo build --release --bin rul` in this repo;
release tarballs also exist). Companions: `rul-mcp` (`--bin rul-mcp`),
`rul-bench` (`--bin rul-bench`).

```bash
rul new <dir> # scaffold project: rul.toml, .gitattributes, src/main.rul, data/arena_0.bin
rul check [--module|--shared] [--json] [file.rul] # single-pass O(N) verifier
rul run [--tier0|--diff-ro] [file] [-- <args...>] # verify + execute
rul trace [file] # white-box per-node min/max/sum/NaN trace
rul inspect <file> # disassemble .rl/.rul into NodeFrame table
rul decompile <file.rl> # binary .rl -> lossless .rul text
rul graph [--format dot|mermaid|json] [--output <path>] [file] # export DAG
rul link [--shared] <mods...> -o out.rl [--entry <name>] # link modular .rul/.rl
rul build [--target x86_64|aarch64|aarch64-macos|x86_64-windows] [--shared --header <out.h>] [-o <out>] [file]
rul autotune [file] # sweep ExecPolicy (AutoL1Tile/SimdStream/MultiCore), prints exec_ns
rul report-issue [OPTS] # confirmation-gated sanitized GitHub issue reporter
rul-bench # built-in perf suite (verifier + 10M-record pipelines)
rul-bench --fuzz # adversarial/differential fuzz campaign
```

## Authoring `.rul`

Structure rules (violations fail `rul check` with structured `RUL-E*` hints):

- First directive must be `cap <MASK>` — least-privilege capability mask
  (`NONE`, `DIVERGE`, `FS_READ`, `FS_WRITE`, `NET`, `CLOCK`, `STDIO`,
  `TASK`, `FFI`; combine with `|` or hex).
- Then container directives: `arena`, `export`/`import`, `c_export`,
  `data seg`, `br_table`, `call_table`, `chan`, `ffi`, `proof`, `const`, `record`.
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
- `bench/rul50/ref/RUL50-*.rul` — 50 example programs
- `perf/v0_*_exit/*.rul`, `examples/desktop_host/` — real multi-module programs & hosts
- `stdlib/*.rul` — built-in stdlib modules (`vec`, `string`, `str_buf`, `hashmap`, `io`, `http`, `sqlite`, `sqlite_stmt`, `slab`, `json_tape`, `http_client`, `ws_frame`, `tls`, `hex`, `base64`, `sha256`)

## Data files

`arena <id>` columns are read from `data/arena_<id>.bin` relative to the
working directory: flat little-endian `f64` array, exactly `len*8` bytes
(see `write_arena_data_file` / `rul new` generator). Missing files fall
back to synthetic demo data with a `[RUL WARN]`.

## Execution tiers & native AOT targets

- **Tier 0**: reference oracle interpreter (`rul run --tier0`). Works on all hosts (including `wasm32-unknown-unknown` for pure compute).
- **Tier 2**: fused L1-tile SIMD / multi-core engine (`execute_tier2_fused`, surfaced via `rul autotune` `ExecNs`). Works in-process on all hosts including WebAssembly (`wasm32-unknown-unknown`).
- **Native AOT (`v1.2+`)**: `rul build` and `rul run` emit zero-LLVM standalone executables and C-ABI shared libraries (`.so` / `.dylib` / `.dll`) across four native targets:
  - Linux `x86_64` (`ELF64` AVX2/SSE2)
  - Linux `AArch64` (`ELF64` NEON)
  - Apple Silicon macOS `AArch64` (`Mach-O 64` NEON with embedded ad-hoc SHA-256 `LC_CODE_SIGNATURE`)
  - Windows `x86_64` (`PE32+` AVX2/SSE2, Win64 ABI)

## Verify loop for new programs

```bash
rul check prog.rul # static verify first (fast, ~µs)
rul trace prog.rul # inspect per-node values
rul run prog.rul # cross-checks Tier 0 == Tier 2 == native AOT on Linux, macOS, and Windows
rul autotune prog.rul # pure in-memory engine timing per policy
```
