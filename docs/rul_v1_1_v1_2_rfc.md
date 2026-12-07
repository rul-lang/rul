# Rul Post-`v1.0` Architecture RFC (`v1.1` & `v1.2`): Bidirectional C-ABI Shared Libraries, Thread-Safe Worker FFI, `>100k`-Node Scale & Cross-OS Desktop Targets

- **Status**: `DRAFT` (Post-`v1.0.0` Engineering RFC — Scheduled strictly after official `v1.0.0` binary freeze release)
- **Canonical Baseline Authority**: [`docs/rul_spec_v1.md`](./rul_spec_v1.md) (`v1.0.0` Frozen 105-Opcode Binary Specification & §6 `v1.x` Compatibility Contract) and [`ROADMAP.md`](../ROADMAP.md) (§4 Core Engineering Invariants)
- **Target Releases**:
  - **Milestone 7 (`v1.1.0`, `RL_MAGIC[5] = 0x01`)**: Section 5d (`RLFX` v1) C-ABI Shared Library Export (`ET_DYN` `.so`), `pthread`-Backed Worker FFI (`RLFF` v2), Per-Function Proof Windows (`ProofRuleKind = 14`), Generational Slab Stdlib (`stdlib/slab.rls`), and Deterministic `.rls` Record/Schema Lowering.
  - **Milestone 8 (`v1.2.0`)**: Cross-OS Native Containers (`AArch64Macos` `Mach-O` + `kqueue`, `X86_64Windows` / `AArch64Windows` `PE32+` + `WSAPoll`/Win64 ABI) and Zero-Copy Client Protocol Stdlib (`json_tape`, `http_client`, `ws_frame`, C-ABI TLS wrapper).

---

## 1. Motivation & Non-Negotiable Invariants

### 1.1. Problem Statement: From Capability-Gated Turing-Completeness to Large-Scale Desktop & Embedded Systems

Rul `v1.0` achieves capability-gated Turing-completeness (`CAP_NONE` total termination with `StaticCostSummary` vs. `CAP_DIVERGE` general computation), zero-LLVM dual-architecture Linux `ELF64` compilation (`x86_64` + `AArch64`) at `<= 50 ns/node`, Kani-proven verifier kernels, and `96%–98%` zero-shot / 1-turn LLM synthesis accuracy.

However, embedding Rul as the business-logic, storage, sync, and hot-synthesized AI plugin core of a large commercial desktop application (`100k+` lines of domain logic across Linux, macOS, and Windows) requires closing five infrastructure boundaries without weakening Rul's core guarantees:

1. **Bidirectional C-ABI Boundary & In-Process Fault Isolation**: Exporting verified Rul functions as position-independent native shared libraries (`.so` / `.dylib` / `.dll`) callable directly from a thin native GUI/WebView host without IPC overhead — and ensuring fail-closed Rul traps (`70..=76`) unwind cleanly to the C-ABI boundary instead of terminating the host GUI process.
2. **Concurrent Worker FFI**: Allowing `TaskSpawn` worker threads to invoke thread-safe C libraries (such as `SQLite3` connections in `SQLITE_OPEN_NOMUTEX` mode or TLS cipher contexts) under full OS thread-local storage (`TLS`) initialization.
3. **Scaling Beyond Microservice Proof & Object Ceilings**: Supporting `> 255` node-attached proofs per linked binary (`u8` `NodeFrame.proof_idx`) and millions of dynamically allocated domain records without exceeding the 64-slot region bitmask (`[u64; 2]`) that makes single-pass $O(N)$ verification and Kani proofs tractable.
4. **Cross-OS Desktop Execution (`macOS` & `Windows`)**: Emitting native `Mach-O` and `PE32+` binaries/libraries from the same platform-neutral `.rl` graph while preserving `Tier 0 == AOT` semantics.
5. **Schema-Level Ergonomics at `100k+`-Node Scale**: Eliminating manual byte-offset arithmetic in `.rls` across hundreds of domain tables while keeping `.rl` binary frames as the single source of truth.

### 1.2. Protected Core Engineering Invariants (Hard Rules)

Every design in `v1.1` and `v1.2` MUST preserve all four Core Engineering Invariants from [`ROADMAP.md` §4](../ROADMAP.md) and the `v1.x` compatibility contract from [`docs/rul_spec_v1.md` §6](./rul_spec_v1.md):

1. **Single-Pass $O(N)$ Verification (Zero Backtracking Solvers)**: Every new metadata table, export boundary, and proof window MUST verify in one forward linear scan with $O(1)$ per-node lookup.
2. **Zero Garbage Collector & Zero Hidden `M:N` Scheduler**: Dynamic object lifetimes use explicit 64-bit generational handles inside bounded regions; concurrency remains strictly `1:1` OS threads with share-nothing regions and explicit MPMC channels.
3. **Zero Silent Fallbacks & Host-Process Survival**: `Tier 0 == Native AOT` holds across all targets. Standalone executables exit with ISA trap codes `70..=76`; shared-library exports catch `70..=76` at the C-ABI landing pad and return structured status codes without aborting the host process.
4. **Single-Pass Forward Codegen (Zero LLVM / Zero Whole-Program Passes)**: Position-independent `ET_DYN`, `Mach-O`, and `PE32+` emitters remain single-pass linear-scan backends.
5. **100% `.rl` `v1.0` Backward Compatibility**: Any `.rl` image using purely `v1.0` features retains `RL_MAGIC = b"RUL\x00\x01\x00\x00\x00"` (`minor = 0`), `RulHeader[52..64] == [0; 12]`, and identical 64-bit FNV-1a `graph_hash`. Post-`v1.0` binary extensions increment `RL_MAGIC[5]` to `0x01` (`v1.1`), causing legacy `v1.0` runtimes to fail closed with `BadMagic` while `v1.1+` runtimes execute both `minor = 0` and `minor = 1` images identically.

---

## 2. Milestone 7 (`v1.1.0`) Normative Architecture Specification

### 2.1. `.rl` `v1.1` Header Extension & `graph_hash` Domain Folding

* **Architecture / SPEC Rule**:
  - **`RL_MAGIC` Minor Version**:
    - `minor = 0` (`b"RUL\x00\x01\x00\x00\x00"`): Valid iff `export_meta_bytes == 0`, no `ProofEntry` uses `rule_kind >= 14`, and Section 5c (if non-empty) uses `RLFF` version `1`.
    - `minor = 1` (`b"RUL\x00\x01\x01\x00\x00"`): Required whenever `export_meta_bytes > 0`, any `ProofEntry` uses `rule_kind == 14`, or Section 5c uses `RLFF` version `2`. Any `minor > 1` fails closed with `BadMagic`.
  - **`RulHeader` Bytes `52..64`**:
    - `52..56`: `export_meta_bytes: u32` (little-endian byte length of Section 5d `RLFX` v1, `<= MAX_EXPORT_META_BYTES = 2 MiB`; MUST be `0` when `minor == 0`, else `InvalidReservedHeader`).
    - `56..64`: `reserved: [u8; 8]` (MUST be `[0u8; 8]`; any non-zero byte fails closed with `InvalidReservedHeader`).
  - **Container Length & `graph_hash` Invariant**:
    - Section 5d (`export_meta`) is appended immediately after Section 5c (`ffi_meta`).
    - When `export_meta_bytes > 0`, the 64-bit FNV-1a `graph_hash` folds domain separator `0xD8 || u64::from(export_meta_bytes).to_le_bytes() || export_meta` immediately after Section 5c (`0xD7`). When `export_meta_bytes == 0`, no `0xD8` bytes are folded, preserving 100% `v1.0` hash identity.

### 2.2. Section 5d (`RLFX` v1) C-ABI Shared Library Export & Trap-Isolated Boundary Contract

* **Architecture / SPEC Rule**:
  - **Wire Format (`RLFX` v1)**:
    - 12-byte header: `magic = b"RLFX"` (`0..4`), `version = 1u8` (`4`), `flags = 0u8` (`5`), `export_count: u16` (`6..8`, `1..=4096`), `reserved = [0u8; 4]` (`8..12`).
    - Followed by `export_count` records:
      - `func_id: u16` (must reference a locally defined `Func` with `pre_leased == 0` and no `RegionRole::Input`/`Output` footprint),
      - `c_arity: u8` (`0..=6`),
      - `ret_kind: u8` (`0 = Void`, `1 = I64`, `2 = F64`),
      - `params: [u8; 6]` (`0 = I64` scalar, `1 = F64` scalar, `2 = CallerBufRo(region_slot)`, `3 = CallerBufMut(region_slot)`),
      - `bound_slots: [u8; 6]` (target `Plain` `U8`/`I64`/`F64` region slot `0..63` for `CallerBuf*`, `0` for scalar params; distinct `CallerBufMut` parameters MUST NOT alias the same region slot),
      - `sym_len: u16` (`1..=128`, ASCII C identifier `[A-Za-z_][A-Za-z0-9_]*`, deduplicated across Section 5d),
      - `sym_bytes: [u8; sym_len]`.
  - **Calling & Fault-Isolation ABI (Zero Host-Process Termination)**:
    - Every C-ABI exported function has the deterministic C signature returning a 16-byte register-returned status+value pod (`rax`+`rdx` on System V `x86_64`; `x0`+`x1` on AAPCS64):
      ```c
      typedef struct rul_abi_result_t {
          int32_t  status;    /* 0 = OK, 70..76 = fail-closed Rul ISA trap code, <0 = ABI arg error */
          uint32_t reserved;  /* always 0 */
          uint64_t bits;      /* i64 / IEEE-754 f64 return bits (0 for void or non-zero status) */
      } rul_abi_result_t;
      ```
    - Each `CallerBufRo` / `CallerBufMut` parameter expands at the C-ABI boundary to a `(ptr, byte_len)` pair (or a 16-byte `rul_slice_t { void *ptr; size_t byte_len; }` pointer). Before entering the Rul function body, the generated prologue validates:
      1. `ptr != NULL` whenever `byte_len > 0` (and `ptr` aligned to element width `1` or `8`),
      2. `elem_len = byte_len / elem_bytes` satisfies `region_decl.min_len <= elem_len <= region_decl.max_len`,
      3. Non-overlapping address ranges across all active `CallerBuf*` slices (`ptr_a + len_a <= ptr_b || ptr_b + len_b <= ptr_a`), returning `status < 0` immediately without executing a single node if violated.
    - **Trap Landing Pad (No `SYS_exit_group` in Shared Libraries)**:
      - In `ET_DYN` shared-library mode, the export prologue allocates an isolated per-invocation metadata + guarded stack context (or reuses a caller-managed thread-local `rul_vm_ctx_t`), saves host callee-saved registers and a local landing-pad instruction pointer/stack pointer into the context header, initializes the call-depth/stack-unit budget register (`r14` / `x27`), and binds `CallerBufRo` as `Leased` (forbidding `RegionGrow`/`RegionFree`/`RegionDrop`/`RegionStore`) and `CallerBufMut` as pinned-capacity `Owned` (forbidding `RegionGrow`/`RegionFree`/`RegionDrop` so Rul never `munmap`s caller memory!).
      - Any runtime trap (`70 = ContractAssertionFailed` .. `76 = IndirectCallOutOfBounds`) jumps directly to the export landing pad, unmaps all internal `Plain` scratch regions allocated during the call, restores host registers, and returns `rul_abi_result_t { .status = trap_code, .reserved = 0, .bits = 0 }`.
  - **Native `ET_DYN` Shared Library Emission**:
    - `ELF64` header uses `e_type = ET_DYN (3)` with position-independent addressing (`RIP`-relative on `x86_64`, `adrp + add` with 64 KiB `PT_LOAD` congruence on `AArch64`), exporting all Section 5d symbols in `.dynsym` (`STB_GLOBAL | STT_FUNC`) and optionally emitting a zero-dependency C/Rust header (`--header <path.h>`).

### 2.3. Thread-Safe Worker FFI (`RLFF` v2 & `pthread`-Backed `TaskSpawn`)

* **Architecture / SPEC Rule**:
  - **Section 5c `RLFF` v2 (`FFI_META_VERSION = 2`, requires `RL_MAGIC[5] >= 1`)**:
    - Extends each import record with a 16-bit `import_flags: u16` field (`0x0001 = FFI_IMPORT_WORKER_SAFE`; bits `1..16` reserved `0`, failing closed with `InvalidFfiMetadata` if non-zero). `RLFF` v1 continues to decode identically with `import_flags = 0` (main-thread only).
    - Symbolic `.rls` syntax adds optional `worker_safe=true` on `ffi` directives (`ffi 0 lib="libsqlite3.so.0" sym="sqlite3_step" params=i64 ret=i64 worker_safe=true`).
  - **$O(N + E)$ Static Verifier Separation**:
    - Reverse-BFS reachability tracks two boolean flags per function: `has_main_only_ffi` (reaches `FfiCall` with `FFI_IMPORT_WORKER_SAFE == 0`) and `has_worker_safe_ffi`.
    - `TaskSpawn` rejects `has_main_only_ffi` with `FfiInTaskWorker` (`RUL-E064`) in $O(1)$, while permitting `has_worker_safe_ffi` under the existing share-nothing region contract (`no Input/Output`, `pre_leased == 0`, `no pre_owned on min_len > 0`).
  - **OS Thread-Local Storage (`TLS`) Runtime Contract**:
    - Whenever a linked program declares `CAP_TASK | CAP_FFI` (or builds as an `ET_DYN` shared library), `TaskSpawn` and `TaskJoin` lower to the platform C runtime thread lifecycle (`pthread_create` / `pthread_join` on POSIX; `CreateThread` / `WaitForSingleObject` on Windows in `v1.2`) rather than raw `SYS_clone`, guaranteeing a valid `libc` TCB/TLS block (`errno`, allocator arenas, OpenSSL/SQLite thread state) on every worker while preserving Rul's explicit 64-slot `TaskSlot` table and private guarded execution budget.
    - Pure static executables without `CAP_FFI` retain zero-`libc` raw `SYS_clone` (`ET_EXEC`).

### 2.4. Per-Function Proof Window (`ProofRuleKind = 14: FuncProofBase`)

* **Architecture / SPEC Rule**:
  - **16-Byte `ProofEntry` Definition**:
    | `rule_kind` | `target_arena` (`u16`) | `bound_lo` (`u32`) | `bound_hi` (`u32`) | `witness_node` (`u32`) |
    | :--- | :--- | :--- | :--- | :--- |
    | `14 = FuncProofBase` | Dense `func_id` (`0..F`) | `proof_base` (`0..proof_count`) | `window_len` (`1..=255`, `proof_base + window_len <= proof_count`) | `0` (must be `0`) |
  - **$O(1)$ Resolution Rule**:
    - At most one `FuncProofBase` entry may target a given `func_id` (duplicate fails closed). Functions without a `FuncProofBase` entry default to `proof_base = 0` (`window_len = min(255, proof_count)`), preserving 100% `v1.0` semantics.
    - Inside `Func(func_id)`..`End`, a `NodeFrame` with `proof_idx = k` (`1 <= k <= window_len`, except `CallArg` before `FfiCall` where `proof_idx == 1` remains an immediate opcode-mode tag) resolves in $O(1)$ to 0-based table index `(proof_base + u32::from(k) - 1) as usize`.
  - **Automatic Linker Relocation**:
    - When linking modules whose combined node-referenced proof entries fit within `<= 255`, the linker emits `minor = 0` with global `1..=255` indices.
    - When combined node-referenced proofs exceed `255`, the linker automatically assigns each function its own `FuncProofBase` window (`<= 255` unique proofs per function, up to `1,000,000` total proofs across the binary!) and sets `RL_MAGIC[5] = 1` without changing a single bit of the 16-byte `NodeFrame`.

### 2.5. Generational Slab Handles (`stdlib/slab.rls`) & Multi-Field Argument Regions

* **Implementation Suggestion & Standard Library Contract (`Zero New Opcodes`, `CAP_NONE`)**:
  - Instead of widening `MAX_REGION_SLOTS` beyond `64` (which would bloat verifier join states and break Kani bitmask tractability), large applications multiplex millions of fixed- or bucket-sized records inside a single `Plain` region pair (`slab.meta: i64:plain`, `slab.data: u8:plain` or `i64:plain`) addressed by a 64-bit **`GenHandle`** (`i64`):
    $$\text{GenHandle} = (\text{generation}_{32} \ll 32) \mid \text{slot\_index}_{32}, \quad \text{generation} \in [1, 2^{31}-1], \quad 0 = \mathtt{NULL\_HANDLE}$$
  - `slab::alloc() -> handle` pops from an intrusive $O(1)$ free-list (or bumps high-water capacity via `RegionGrow`); `slab::free(handle) -> status` increments the slot's 32-bit generation counter and pushes onto the free-list; `slab::offset(handle) -> byte_off` verifies `slot < live_cap && slot_gen[slot] == (handle >> 32)` in $O(1)$ and traps / returns `-1` on stale handles — preventing Use-After-Free and ABA bugs with zero GC and zero lifetime-solver backtracking.
  - Functions requiring `> 4` logical parameters pass a single `GenHandle` or scratch-region byte offset accompanied by an explicit `FuncRegionEffect` (`pre=leased` for read-only DTOs, `pre=owned` for mutable commands).

### 2.6. Deterministic Single-Pass `.rls` Schema / `record` & `const` Lowerer

* **Architecture / SPEC Rule (`.rls` Symbolic Boundary Only — Zero `.rl` Binary Change)**:
  - The `.rls` assembler (`assemble_rls`) and `rul-mcp` add deterministic single-pass header declarations:
    ```text
    const MAX_LEADS = 65536
    record Lead {
        id: i64
        stage: u8
        flags: u8
        amount_cents: i64
    }
    ```
  - **Canonical Deterministic Layout Rule**: Fields are laid out in declaration order using natural primitive alignment (`u8`/`mask` = 1-byte aligned, `i64`/`f64` = 8-byte aligned), with total `Lead.SIZE` padded up to a multiple of the record's maximum field alignment (`1` or `8` bytes; e.g., `Lead.id = 0`, `Lead.stage = 8`, `Lead.flags = 9`, `Lead.amount_cents = 16`, `Lead.SIZE = 24`).
  - Symbolic constant expressions `Lead.SIZE`, `Lead.amount_cents`, and `MAX_LEADS` fold in $O(1)$ during single-pass `.rls` assembly into standard `ConstI64` / `ProofEntry` literals (`RegionDecl`, `RegionIndexInBounds`). No global type inference or multi-pass AST transformation is permitted.

---

## 3. Milestone 8 (`v1.2.0`) Cross-OS Desktop & Client Protocol Architecture

### 3.1. Cross-OS Native Containers (`AArch64Macos`, `X86_64Windows`, `AArch64Windows`)

* **Architecture / SPEC Rule**:
  - `.rl` binaries remain 100% operating-system independent (portable `SYS_*` constants from [`docs/rul_spec_v1.md` §2.6](./rul_spec_v1.md) are translated strictly inside the per-target AOT emitter and `Tier 0`).
  - **`AArch64Macos` (`Mach-O 64`, `CPU_TYPE_ARM64 = 0x0100000C`)**:
    - Emits `MH_EXECUTE` standalone binaries and `MH_DYLIB` (`.dylib`) shared libraries (`Section 5d RLFX`) linked against `/usr/lib/libSystem.B.dylib` via `/usr/lib/dyld` (`LC_MAIN`, `LC_DYLD_INFO_ONLY` / chained fixups, 16 KiB page alignment `0x4000`, and embedded ad-hoc SHA-256 `LC_CODE_SIGNATURE` directory required by Apple Silicon `amfid`).
    - Reuses Rul's existing AAPCS64 register allocator (`x0..=x3, x9..=x12`, `x19..=x26`, `x27` budget, `x28` metadata, `v4..=v27`), which **already excludes Apple-reserved platform register `x18`**.
  - **`X86_64Windows` (`PE32+`, `IMAGE_FILE_MACHINE_AMD64 = 0x8664`)**:
    - Emits standalone `.exe` and C-ABI `.dll` (`IMAGE_DIRECTORY_ENTRY_EXPORT` populated from `Section 5d RLFX`; `IMAGE_DIRECTORY_ENTRY_IMPORT` binding `kernel32.dll`, `ws2_32.dll`, `bcrypt.dll`, plus user `RLFF` DLLs).
    - Adapts the `x86_64` calling-convention shim at function/FFI boundaries to Microsoft x64 ABI (`rcx`, `rdx`, `r8`, `r9` / `xmm0..xmm3` + 32-byte shadow space, preserving `xmm6..xmm15`, `rdi`, `rsi`, `rbx`, `r12..r15`), `VirtualAlloc` + `PAGE_NOACCESS` guard pages for regions/stacks, `CreateThread` for `1:1` workers, and `WaitOnAddress` / `WakeByAddressAll` as the exact Win32 equivalent of Linux `futex` for MPMC channels.

### 3.2. Portable Readiness Poll Lowering (`SysEpoll*` + `SysEventfd` Across OSes)

* **Architecture / SPEC Rule**:
  - Opcodes `SysEpollCreate` (`0x82`), `SysEpollCtl` (`0x83`), `SysEpollWait` (`0x84`), `SysEventfd` (`0x8B`), and `ChanBindEventfd` (`0x8C`) retain their exact 128-bit `NodeFrame` encoding and Virtual FD Table semantics across all operating systems:
    - **Linux (`x86_64` / `AArch64`)**: Direct kernel `epoll_create1` / `epoll_ctl` / `epoll_pwait` + `eventfd2`.
    - **macOS (`AArch64Macos`)**: Runtime stub lowers VFD readiness watches to `kqueue()` + `kevent64()` (`EPOLLIN -> EVFILT_READ`, `EPOLLOUT -> EVFILT_WRITE`, `SysEventfd` / `ChanBindEventfd -> EVFILT_USER` with `NOTE_TRIGGER`, storing the 64-bit Rul user `token` directly in `kevent64_s.udata`).
    - **Windows (`X86_64Windows`)**: Runtime stub lowers socket readiness + channel wakeups to `WSAPoll` (with an internal loopback/AFD wake handle for `SysEventfd` / `ChanBindEventfd`), delivering identical `[events, token]` `i64` pairs into the destination `I64` region.

### 3.3. Client-Side Zero-Copy Protocol Stdlib & C-ABI TLS

* **Implementation Suggestion & Standard Library Architecture**:
  - **`CAP_NONE` Pure-Rul Protocol Modules (Total-Termination Safe)**:
    - `stdlib/json_tape.rls`: Flat 64-bit structural tape indexer over `U8` regions (zero pointer trees, optional bounded `LoopBound` mode guaranteeing untrusted network payloads cannot stall CPU).
    - `stdlib/http_client.rls` & `stdlib/ws_frame.rls`: Zero-copy HTTP/1.1 client request/chunked-response state machine and RFC 6455 WebSocket frame codec/masker over `Plain` regions.
  - **`CAP_FFI` Industrial TLS Wrapper (`stdlib/tls.rls`)**:
    - Thin, `FfiBuf`-verified C-ABI binding over `libssl.so.3` / `libcrypto.so.3` (or `librustls_ffi`) marked `worker_safe=true` under `RLFF` v2, keeping complex X.509/TLS 1.3 cryptography in audited C/Rust libraries while keeping all payload parsing and business state inside memory-safe Rul regions.

---

## 4. Reference Desktop Architecture & Suggested Post-`v1.0.0` Slice Plan

### 4.1. "Thin Native Shell + Verified Rul Core" Desktop Topology

```text
+-------------------------------------------------------------------------+
| Thin Native Desktop UI Shell (Rust / Tauri / WebView / Native OS — ~8%) |
|   - OS Windowing, GPU Compositor, System Tray, File Picker, WebView IPC |
+------------------------------------+------------------------------------+
                                     | Direct In-Process C-ABI Call (< 15 ns)
                                     | Section 5d RLFX (.so / .dylib / .dll)
                                     v
+-------------------------------------------------------------------------+
| Verified Rul Application & AI Plugin Core (.rl v1.1 / v1.2 — ~92%)      |
|   - Domain State Machines, Pricing/Tax/CRM Logic, Record/Slab Regions   |
|   - Concurrent Worker Pool (pthread TaskSpawn + MPMC Channels)          |
|   - Persistent SQLite WAL & TLS/HTTPS Sync (CAP_FFI RLFF v2)            |
|   - Hot-Synthesized Customer AI Rules/Plugins (CAP_NONE, < 1 ms AOT,    |
|     mathematically guaranteed termination + StaticCostSummary)          |
+-------------------------------------------------------------------------+
```

### 4.2. Proposed Zeroshot Execution Slices (After `v1.0.0` Final Tag)

1. **`v1-1-rlfx-shared-lib-1`**: `.rl` `minor = 1` header gate, Section 5d `RLFX` v1 codec/verifier/linker, trap-isolated `rul_abi_result_t` landing pad, and `rul build --shared [--header]` `ET_DYN .so` emission on Linux `x86_64` & `AArch64` + Kani proof extension.
2. **`v1-1-worker-ffi-pthread-2`**: Section 5c `RLFF` v2 `worker_safe` flag, split `propagate_func_has_ffi` verifier check, and `pthread_create`/`pthread_join` worker TLS lifecycle on `x86_64` & `AArch64` (verified with concurrent multi-worker `SQLite3` + `SHA-256`).
3. **`v1-1-proof-window-record-slab-3`**: `ProofRuleKind = 14` (`FuncProofBase`) verifier + auto-relocating `link_modules` (`> 1,000` proofs integration test), single-pass `.rls` `const`/`record` schema lowerer in `transpiler.rs` & `rul-mcp`, and `stdlib/slab.rls` (`GenHandle` `[gen:32 | slot:32]`).
4. **`v1-2-macos-macho-kqueue-1`**: `AotTarget::AArch64Macos` (`MH_EXECUTE` + `MH_DYLIB` `.dylib` + ad-hoc `LC_CODE_SIGNATURE` + `kqueue` readiness shim) and `macos-14` ARM64 CI.
5. **`v1-2-windows-pe64-wsapoll-2`**: `AotTarget::X86_64Windows` (`PE32+` `.exe` + `.dll` + Win64 ABI shim + `WaitOnAddress` futex + `WSAPoll` readiness shim) and `windows-latest` CI.
6. **`v1-2-client-protocols-tls-3`**: `stdlib/{json_tape, http_client, ws_frame, tls}.rls` + reference Rust host embedding a compiled Rul `.so`/`.dylib`/`.dll` desktop core.
