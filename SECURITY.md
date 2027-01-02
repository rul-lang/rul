# Security Policy

## Supported Versions

Security updates and verifier soundness fixes are applied to the latest minor release on the `main` branch:

| Version | Supported |
| :--- | :--- |
| `1.3.x` (`main`) | Yes |
| `< 1.3.0` | No (Upgrade to `>= 1.3.0`) |

---

## Scope of Security & Soundness Vulnerabilities

Because **Rul (`.rl`)** is designed as a zero-trust, proof-carrying execution engine and native AOT compiler for Autonomous AI Agents, we treat the following classes of bugs as **security vulnerabilities**:

1. **$O(N)$ Static Verifier Soundness Bypass (`src/verifier.rs`)**:
   - Any malformed `.rl` binary or `.rul` program that passes `verify_program` while violating SSA topological dominance, `AffineConsume`/`ReadLease` linear ownership, `ProofEntry` slice/gather bounds, or `CapabilityMask` hardware sandboxing.
2. **AOT Native Machine Code Safety & Equivalence Escape (`src/aot.rs`, `src/aot_aarch64.rs`, `src/aot_macos.rs`, `src/aot_windows.rs`, `src/aot_windows_rt.rs`, `src/linker.rs`, `src/optimizer.rs`)**:
   - Any verified `.rl` program compiled via `compile_to_elf64_bytes_for_target` (or `rul build`) for any supported AOT target—Linux `x86_64` (`ELF64`, `src/aot.rs`), Linux `AArch64` (`ELF64`, `src/aot_aarch64.rs`), macOS Apple Silicon (`Mach-O 64`, `src/aot_aarch64.rs`, `src/aot_macos.rs`), or Windows `x64` (`PE32+`, `src/aot.rs`, `src/aot_windows.rs`, `src/aot_windows_rt.rs`)—that performs out-of-bounds memory access, executes uninitialized stack slots, bypasses `AssertContract` / `Gather` bounds checks, or silently diverges from the Tier 0 Golden Oracle.
   - Any native shared library (`.so`, `.dylib`, `.dll`) produced via `compile_shared_lib_elf64_bytes_for_target` / `rul build --shared`, any multi-module artifact produced by the native module linker (`src/linker.rs`: `link_modules`, `link_shared_modules`), or any transformation performed by the optimizer (`src/optimizer.rs`: `optimize_program`) that violates memory safety, sandboxing guarantees, or semantic equivalence with the Tier 0 Golden Oracle.
3. **Denial of Service (`DoS`) or Panic in Zero-Panic Entrypoints (`src/bytecode.rs`, `src/lib.rs`, `src/ffi.rs`, `src/mcp.rs`)**:
   - Any `.rl` byte payload or JSON-RPC input that triggers a panic, integer overflow crash, or algorithmic complexity blowup ($> O(N)$) in `RulProgram::from_rl_bytes`, `verify_program`, `rul-ffi`, or `rul-mcp`.

---

## Reporting a Vulnerability

**Please do NOT report security or verifier soundness vulnerabilities through public GitHub Issues or Discussions.**

Instead, please report them privately using one of the following channels:

1. **GitHub Private Vulnerability Reporting (Preferred)**:
   - Submit a private advisory directly at: **[https://github.com/rul-lang/rul/security/advisories/new](https://github.com/rul-lang/rul/security/advisories/new)**
2. **Direct Maintainer Email**:
   - Send an email to **Tran Trong Tri (Tymon Tran)** at `<tymon3568@gmail.com>` with the subject line `[RUL SECURITY] <brief summary>`.

### What to Include in Your Report

- The exact `.rul` symbolic listing or hex-encoded `.rl` binary payload that reproduces the issue.
- The command or API entrypoint invoked (`rul check`, `rul run`, `rul build`, `RulProgram::from_rl_bytes`, `verify_program`, `compile_to_elf64_bytes_for_target`, `compile_shared_lib_elf64_bytes_for_target`, etc.).
- Expected behavior vs. actual behavior (e.g., expected `VerifyErrorKind` vs. actual verifier pass or native crash).

### Response Timeline

- **Initial Acknowledgment**: Within **48 hours**.
- **Triage & Fix Verification**: Within **7 days** for critical verifier or AOT soundness issues, followed by a coordinated release and credit in the security advisory.
