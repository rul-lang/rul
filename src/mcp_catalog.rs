//! Embedded Cold-Start Onboarding Catalog, Resources, Prompts, and ISA Lookup for `rul-mcp`.
//!
//! Embeds [`docs/rul_isa_card_v1.md`](../docs/rul_isa_card_v1.md) and all seventeen zero-new-opcode
//! Rul standard library modules (`stdlib/*.rul`) at compile time via `include_str!` so a standalone
//! `rul-mcp` binary installed via `install.sh` in an empty directory can onboard any AI model or
//! agent with zero repository checkout on disk.

use std::fmt::Write as _;

use crate::diagnostics::escape_json_string;

/// Complete 105-opcode frozen `v1.0` Rul (`.rul` / `.rl`) ISA Reference Card embedded at compile time.
pub const RUL_ISA_CARD_V1: &str = include_str!("../docs/rul_isa_card_v1.md");

/// Verbatim embedded `stdlib/vec.rul` module source.
pub const STDLIB_VEC_RUL: &str = include_str!("../stdlib/vec.rul");
/// Verbatim embedded `stdlib/string.rul` module source.
pub const STDLIB_STRING_RUL: &str = include_str!("../stdlib/string.rul");
/// Verbatim embedded `stdlib/str_buf.rul` module source.
pub const STDLIB_STR_BUF_RUL: &str = include_str!("../stdlib/str_buf.rul");
/// Verbatim embedded `stdlib/hashmap.rul` module source.
pub const STDLIB_HASHMAP_RUL: &str = include_str!("../stdlib/hashmap.rul");
/// Verbatim embedded `stdlib/io.rul` module source.
pub const STDLIB_IO_RUL: &str = include_str!("../stdlib/io.rul");
/// Verbatim embedded `stdlib/http.rul` module source.
pub const STDLIB_HTTP_RUL: &str = include_str!("../stdlib/http.rul");
/// Verbatim embedded `stdlib/sqlite.rul` module source.
pub const STDLIB_SQLITE_RUL: &str = include_str!("../stdlib/sqlite.rul");

/// Verbatim embedded `stdlib/sqlite_stmt.rul` module source.
pub const STDLIB_SQLITE_STMT_RUL: &str = include_str!("../stdlib/sqlite_stmt.rul");
/// Verbatim embedded `stdlib/group_by.rul` module source.
pub const STDLIB_GROUP_BY_RUL: &str = include_str!("../stdlib/group_by.rul");
/// Verbatim embedded `stdlib/slab.rul` module source.
pub const STDLIB_SLAB_RUL: &str = include_str!("../stdlib/slab.rul");
/// Verbatim embedded `stdlib/json_tape.rul` module source.
pub const STDLIB_JSON_TAPE_RUL: &str = include_str!("../stdlib/json_tape.rul");
/// Verbatim embedded `stdlib/http_client.rul` module source.
pub const STDLIB_HTTP_CLIENT_RUL: &str = include_str!("../stdlib/http_client.rul");
/// Verbatim embedded `stdlib/ws_frame.rul` module source.
pub const STDLIB_WS_FRAME_RUL: &str = include_str!("../stdlib/ws_frame.rul");
/// Verbatim embedded `stdlib/tls.rul` module source.
pub const STDLIB_TLS_RUL: &str = include_str!("../stdlib/tls.rul");
/// Verbatim embedded `stdlib/hex.rul` module source.
pub const STDLIB_HEX_RUL: &str = include_str!("../stdlib/hex.rul");
/// Verbatim embedded `stdlib/base64.rul` module source.
pub const STDLIB_BASE64_RUL: &str = include_str!("../stdlib/base64.rul");
/// Verbatim embedded `stdlib/sha256.rul` module source.
pub const STDLIB_SHA256_RUL: &str = include_str!("../stdlib/sha256.rul");

/// Concise MCP `2024-11-05` `initialize` instructions teaching cold-start AI agents
/// how to discover the Rul `.rul` ISA, repair diagnostics, link stdlib modules,
/// differentially test, and AOT-compile standalone Linux `ELF64` binaries.
pub const MCP_INITIALIZE_INSTRUCTIONS: &str = concat!(
    "rul-mcp is the in-memory compiler, O(N) verifier, linker, differential tester, and ",
    "x86_64/aarch64 Linux ELF64, aarch64-macos Apple Silicon Mach-O 64 & x86_64-windows PE32+ AOT server for Rul (.rul/.rl v1.0/v1.1, 105 frozen opcodes, 14 ProofRuleKinds including FuncProofBase). ",
    "Recommended cold-start workflow: ",
    "(1) Read the embedded ISA reference via `rul_isa_reference` (accepts `topic` aliases `overview`/`quickstart`/`intro`/`summary`/`all` -> `isa_card` including Compact `.rul` shorthand grammar, ",
    "`stdlib_module` with ready-to-paste caller import templates, or MCP resources `rul://spec/isa-card`, `rul://stdlib/catalog`, `rul://spec/diagnostics`, ",
    "or prompt `write_verified_rul_program`) before authoring .rul; ",
    "(2) Validate and iteratively repair .rul using `rul_diagnose_and_repair_hint` or `rul_assemble_and_verify` (`rul_path` <= 16 MiB or `rul_source`, `mode`: \"executable\" | \"module\" | \"shared\", optional `output_rl_path` and `perf_hints: true`) ",
    "which return structured `RUL-E001..RUL-E093` diagnostics with compact `line_snippet`, `repair_hint`, and `example_fix`; ",
    "(3) Link up to 256 multi-module programs and built-in stdlib (`vec`, `string`, `str_buf`, `hashmap`, `io`, `http`, `sqlite`, `sqlite_stmt`, `group_by`, `slab`, `json_tape`, `http_client`, `ws_frame`, `tls`, `hex`, `base64`, `sha256`) ",
    "via `rul_link_modules` using file-path inputs (`module_paths`, deterministic order `stdlib -> module_paths -> modules`) and zero-token-copy `.rl` binary handoff (`include_linked_rul: false`, `output_rl_path: \"/tmp/app.rl\"`); ",
    "(4) Audit and peephole-optimize verified programs in < 2 ms via `rul_lint_and_optimize` (`dup_const_pool`, `broken_branch_fusion`, `register_spill_pressure`, `scalar_byte_loop`, `compact_rul_format`; optional `output_rl_path` / `output_rul_path` with `emit_compact_rul: true`); ",
    "(5) Verify Tier 0 == native ELF64 AOT equivalence by passing `rl_path`, `rul_path`, `rl_hex`, or `rul_source` to `rul_test_differential` ",
    "(supports `stdin_utf8`, `stdin_hex`, `args`, `sample_size`), and inspect/trace/autotune via `rul_decompile_and_inspect` (pass `compact: true` or `format: \"compact_rul\"` for lossless Compact `.rul`), `rul_trace`, or `rul_autotune_schedule`; ",
    "(6) Emit standalone native binaries (`x86_64`, `aarch64`, `aarch64-macos`, or `x86_64-windows`) directly from `rl_path` / `rul_path` / `rl_hex` / `rul_source` via `rul_compile_standalone`; ",
    "(7) If you encounter a genuine Rul toolchain/stdlib defect (on a verified program, `RUL-E088`, or `stdlib_bug`) or an application bug in the active project, call `rul_report_issue` in `action: \"preview\"` mode first, show `target_repo`, `title`, `duplicate_issues`, and `markdown_body` to the user, and ONLY call `action: \"submit\"` with `user_confirmed: true` and the exact `confirm_token` after explicit user approval."
);

/// Structured diagnostics & repair loop guide served by `rul://spec/diagnostics` and `rul_isa_reference`.
pub const DIAGNOSTICS_GUIDE_MD: &str = r#"# Rul (`RUL-E001`..=`RUL-E093`) Structured Diagnostics & Repair Loop

Every static failure across binary decoding, `.rul` assembly, single-pass $O(N)$ verification, and multi-module linking emits a deterministic `StructuredDiagnostic` JSON object:

```json
{
  "stage": "format | assemble | verify | link",
  "code": "RUL-E0xx",
  "line": 12,
  "node_idx": 5,
  "func_id": 0,
  "opcode": "Loop",
  "message": "...",
  "expected": "...",
  "actual": "...",
  "repair_hint": "...",
  "example_fix": "..."
}
```

## Diagnostic Code Ranges

- **`RUL-E001`..=`RUL-E013` (`stage: "format"`)**: Binary `.rl` container decoding errors (`BadMagic`, `TruncatedSection`, `SectionTooLarge`, `LengthMismatch`, `HashMismatch`, `UnknownOpcode`, `InvalidTypeLane`, `InvalidScheduleHint`, `InvalidTokenMode`, `InvalidProofRule`, `InvalidReservedHeader`, `InvalidLinkMetadata`, `InvalidFfiMetadata`). Surfaced by `rul_decompile_and_inspect`.
- **`RUL-E014`..=`RUL-E018` (`stage: "assemble"`)**: Flat `.rul` syntax, directive, symbol, or operand assembly errors (`LineParse`, `EmptyProgram`, `Symbol(TranspileError)`). Surfaced by `rul_diagnose_and_repair_hint`, `rul_assemble_and_verify`, `rul_link_modules`, and all execution/compile tools.
- **`RUL-E019`..=`RUL-E064` (`stage: "verify"`)**: Single-pass $O(N)$ verifier errors covering SSA order, types/shapes, linear `AffineToken` versions, `CapabilityMask` sandboxing (`RUL-E033`), `LoopBound` (`RUL-E038`), `FuncSig` (`RUL-E041..E042`), region typestate/leases (`RUL-E046..E050`), `ConstData`/`BrTable`/`CallIndirect` (`RUL-E051..E054`), syscalls/channels/tasks (`RUL-E055..E061`), and `CAP_FFI` `FfiBuf`/`FfiCall` aliasing & lease checks (`RUL-E062..E064`).
- **`RUL-E065`..=`RUL-E088` (`stage: "link"`)**: Verified module linker errors (`EmptyInput`, `ModuleVerifyFailed` `RUL-E066` wrapping inner `RUL-E019..E064`, `ConflictingFfiImport` `RUL-E069`, `CapabilityEscalation` `RUL-E072`, `DuplicateExport` `RUL-E073`, `UnresolvedSymbol` `RUL-E074`, `UnknownEntryExport` `RUL-E075`, `InvalidEntryFunction` `RUL-E076`, `FuncSigMismatch` `RUL-E077`, `FuncRegionEffectMismatch` `RUL-E078`, `RegionDeclMismatch` `RUL-E079`, `ChanDeclMismatch` `RUL-E080`, `ConflictingIoRegion` `RUL-E083`, `ProofIndexOverflow` `RUL-E085`, `CycleWithoutDiverge` `RUL-E086`, `LinkedVerifyFailed` `RUL-E088`).
- **`RUL-E089`..=`RUL-E092` (`v1.1` Section 5d `RLFX` v1 C-ABI Exports)**: Binary `export_meta` format error (`RUL-E089`, `stage: "format"`), verifier C-ABI export contract mismatch (`RUL-E090`, `stage: "verify"`), linker malformed `export_meta` (`RUL-E091`, `stage: "link"`), and duplicate C-ABI export symbol across linked modules (`RUL-E092`, `stage: "link"`).
- **`RUL-E093` (`v1.1` Per-Function Proof Window `FuncProofBase`)**: Verifier error (`VerifyErrorKind::InvalidFuncProofBase`, `stage: "verify"`) on malformed `ProofRuleKind::FuncProofBase` (`14`) entries (non-`Func` program, unknown/imported `func_id`, duplicate entry per `func_id`, `witness_node != 0`, `window_len` outside `1..=255`, or `proof_base + window_len > proof_count`).

## Single-Turn AI Repair Loop

1. Call `rul_diagnose_and_repair_hint` (`mode: "executable"` for standalone programs, `mode: "module"` for linkable libraries).
2. If `"status"` is `"error"`, apply `diagnostic.repair_hint` and `diagnostic.example_fix` directly at `diagnostic.line` / `diagnostic.node_idx` / `diagnostic.func_id`.
3. For multi-module programs, call `rul_link_modules` (`format: "json"`) and inspect `module_index` + `diagnostic` on error.
4. Once `"status"` is `"VERIFIED_OK"` or `"LINKED_OK"`, run `rul_test_differential` with real `stdin_utf8`/`stdin_hex`/`args` to confirm `Tier 0 == native ELF64 AOT` parity before calling `rul_compile_standalone`.
"#;

/// Built-in zero-new-opcode standard library catalog served by `rul://stdlib/catalog` and `rul_isa_reference`.
pub const STDLIB_CATALOG_MD: &str = r#"# Rul v1.3 Embedded Standard Library Catalog

All seventeen standard library modules are written in pure Rul (`.rul`) with zero new opcodes and are embedded directly inside `rul-mcp`. Pass their short names in `rul_link_modules`'s `stdlib` array (e.g. `"stdlib": ["vec"]`, `"stdlib": ["hex", "base64", "sha256"]`, `"stdlib": ["slab", "json_tape"]`, or `"stdlib": ["http_client", "ws_frame", "tls"]`), or inspect their verbatim source via MCP resource `rul://stdlib/<name>` or `rul_isa_reference(stdlib_module="<name>", include_source=true)`.

| Module | Cap | Regions (Export / Import) | Key Exported Functions |
| :--- | :--- | :--- | :--- |
| `vec` | `NONE` (`0x0`) | exports `vec.meta` (`i64:plain` 4096..4096), `vec.i64_data` (`i64:plain` 0..4M), `vec.u8_data` (`u8:plain` 0..16M) | `vec::new_i64(cap)->id`, `vec::new_u8(cap)->id`, `vec::len(id)->i64`, `vec::clear(id)->i64`, `vec::push_i64(id,v)->i64`, `vec::pop_i64(id)->i64`, `vec::get_i64(id,i)->i64`, `vec::set_i64(id,i,v)->i64`, `vec::append_i64(dst,src)->i64`, `vec::push_u8(id,b)->i64`, `vec::pop_u8(id)->u8`, `vec::get_u8(id,i)->u8`, `vec::set_u8(id,i,b)->i64`, `vec::append_u8(dst,src)->i64` |
| `string` | `NONE` (`0x0`) | imports `std.io.in` (`u8:input` 0..134217728), `std.io.out` (`u8:output` 0..268435456) | `str::utf8_validate(off,len)->i64` (leased `std.io.in`), `str::eq_span(o1,o2,len)->i64`, `str::find_substr(ho,hl,no,nl)->i64`, `str::parse_i64(off,len)->i64`, `str::fmt_i64(val)->i64` (owned `std.io.out`), `str::append_input_span(off,len)->i64` |
| `str_buf` | `NONE` (`0x0`) | exports `str.in` (`u8:plain` 0..134217728), `str.out` (`u8:plain` 0..268435456) (`RLFX` shared-library safe; plain-region variant of `string` — link either `string` or `str_buf`, never both) | `str::utf8_validate(off,len)->i64` (leased `str.in`), `str::eq_span(o1,o2,len)->i64`, `str::find_substr(ho,hl,no,nl)->i64`, `str::parse_i64(off,len)->i64`, `str::fmt_i64(val)->i64` (owned `str.out`), `str::append_input_span(off,len)->i64` |
| `hashmap` | `NONE` (`0x0`) | imports `std.io.in` (`u8:input` 0..134217728); exports `map.meta` (`i64:plain` 8..8), `map.kmeta`, `map.hash`, `map.val`, `map.keys`, `map.*_scratch` | `map::init(cap)->i64`, `map::set_span(koff,klen,val)->i64` (leased `std.io.in`), `map::get_span(koff,klen)->i64`, `map::del_span(koff,klen)->i64`, `map::count()->i64`, `map::last_found()->i64` |
| `io` | `STDIO\|DIVERGE` (`0x108`) | exports `io.buf`, `io.out`, `io.path` (each `u8:plain` 65536..65536) | `io::write_all_buf(fd,off,len)->i64` (leased `io.buf`), `io::write_all_out(fd,off,len)->i64`, `io::fmt_u64_out(val,off)->i64`, `io::fmt_cents_out(cents,off)->i64`, `io::finish_errno_stderr(po,pl,err,code)->i64` |
| `http` | `NONE` (`0x0`) | exports 16 `Plain` `min_len==0` worker-safe regions: `http.rx`, `http.tx`, `http.req`, `http.env`, `http.env_meta`, `http.kv_*` | `http::parse_req`, `http::fmt_resp_fixed`, `http::fmt_resp_rx_body`, `http::key_shard`, `http::pack_shard_req`, `http::unpack_shard_req`, `http::unpack_shard_resp`, `http::fmt_resp_env`, `http::kv_init`, `http::kv_put`, `http::kv_get`, `http::kv_del`, `http::pack_shard_resp`, `http::kv_put_rx`, `http::kv_get_rx`, `http::kv_del_rx`, `http::fmt_resp_kv`, `http::kv_count`, `http::kv_cap` |
| `sqlite` | `FFI\|DIVERGE` (`0x408`) | exports `sqlite.handles` (`i64:plain` 0..16), `sqlite.sql` (`u8:plain` 0..512), `sqlite.key` (`u8:plain` 0..512), `sqlite.val` (`u8:plain` 0..65536), `sqlite.hex` (`u8:plain` 0..128), `sqlite.null` (`u8:plain` 0..16) | `sqlite::init()->i64`, `sqlite::open(path_len)->i64`, `sqlite::ledger_init()->i64`, `sqlite::ledger_put(klen,vlen)->i64`, `sqlite::ledger_get(klen)->i64`, `sqlite::ledger_del(klen)->i64`, `sqlite::ledger_stats()->i64`, `sqlite::close()->i64` |
| `sqlite_stmt` | `FFI\|DIVERGE` (`0x408`) | exports `sqlitx.handles` (`i64:plain` 0..64), `sqlitx.sql` (`u8:plain` 0..1M), `sqlitx.buf` (`u8:plain` 0..64M), `sqlitx.null` (`u8:plain` 0..16) (all imports `RLFF` v2 `worker_safe=true`) | `sqlitx::init()->i64`, `sqlitx::open(path_len)->i64`, `sqlitx::close()->i64`, `sqlitx::exec(sql_len)->i64`, `sqlitx::wal_enable()->i64`, `sqlitx::prepare(sql_len,slot)->i64`, `sqlitx::bind_text/blob(slot,idx,len)->i64`, `sqlitx::bind_int64(slot,idx,v)->i64`, `sqlitx::bind_double(slot,idx,v)->i64`, `sqlitx::bind_null(slot,idx)->i64`, `sqlitx::step/reset/clear_bindings/finalize(slot)->i64`, `sqlitx::column_text/blob(slot,col)->i64`, `sqlitx::column_int64/bytes/type(slot,col)->i64`, `sqlitx::column_double(slot,col)->f64`, `sqlitx::changes()->i64`, `sqlitx::busy_timeout(ms)->i64` |
| `group_by` | `NONE` (`0x0`) | exports `grp.keys_i`/`grp.vals_i` (`i64:plain` 0..1000000), `grp.keys_f`/`grp.vals_f` (`f64:plain` 0..1000000), `grp.out_keys_i`/`grp.out_keys_f`, `grp.out_counts` (`i64:plain`), `grp.out_sums_i`/`grp.out_sums_f`, `grp.out_mins_i`/`grp.out_maxs_i`, `grp.out_mins_f`/`grp.out_maxs_f` (all 0..1000000) | `grp::group_by_i64()->i64`, `grp::group_by_f64()->i64` (returns `G>=0` or `-1` unsorted / `-2` overflow / `-3` mismatch-or-NaN-key) |
| `slab` | `NONE` (`0x0`) | exports `slab.meta` (`i64:plain` 0..4194304), `slab.data` (`u8:plain` 0..268435456) (`TaskSpawn` & `ET_DYN` safe, zero loops) | `slab::init(stride,init_slots)->i64`, `slab::alloc()->GenHandle`, `slab::free(h)->i64`, `slab::offset(h)->i64`, `slab::live_count()->i64`, `slab::get_u8(h,off)->u8`, `slab::set_u8(h,off,v)->i64`, `slab::get_i64(h,off)->i64`, `slab::set_i64(h,off,v)->i64` |
| `json_tape` | `NONE` (`0x0`) | exports `json.src` (`u8:plain` 0..4M), `json.tape` (`i64:plain` 0..4M), `json.stack` (`i64:plain` 0..256), `json.out` (`u8:plain` 0..4M) (`LoopBound`, `TaskSpawn` & `RLFX` safe) | `json::init()->i64`, `json::parse(len)->i64`, `json::node_count()->i64`, `json::node_kind/off/len/size/next(idx)->i64`, `json::obj_find_key(obj,ko,kl)->i64`, `json::arr_get(arr,nth)->i64`, `json::read_i64(idx)->i64`, `json::last_status()->i64`, `json::unescape_str(idx,doff)->i64` |
| `http_client` | `NONE` (`0x0`) | exports `httpc.tx`, `httpc.rx` (`u8:plain` 0..65M), `httpc.body` (`u8:plain` 0..64M), `httpc.scratch` (`u8:plain` 0..64K), `httpc.meta` (`i64:plain` 0..64) (`LoopBound`, `TaskSpawn` & `RLFX` safe) | `httpc::init()->i64`, `httpc::span(off,len)->i64`, `httpc::req_begin(m,pspan,hspan)->i64`, `httpc::req_add_header(no,nl,vo,vl)->i64`, `httpc::req_finish(bo,bl,ka)->i64`, `httpc::req_ws_upgrade(ps,hs,ks)->i64`, `httpc::resp_reset()->i64`, `httpc::resp_parse(rx_len,is_head)->i64`, `httpc::resp_status/body_len/keep_alive()->i64`, `httpc::resp_find_header(no,nl,doff)->i64`, `httpc::set_max_body(limit)->i64` |
| `ws_frame` | `NONE` (`0x0`) | exports `ws.rx`, `ws.tx` (`u8:plain` 0..67108880), `ws.payload` (`u8:plain` 0..64M), `ws.meta` (`i64:plain` 0..16) (`LoopBound`, `TaskSpawn` & `RLFX` safe) | `ws::init()->i64`, `ws::encode_frame(hdr_flags,poff,plen,mask_u32)->i64`, `ws::decode_frame(roff,rlen,req_unmasked)->i64`, `ws::frame_fin()->i64`, `ws::frame_opcode()->i64`, `ws::frame_payload_len()->i64`, `ws::frame_close_code()->i64`, `ws::set_max_payload(limit)->i64` |
| `tls` | `FFI\|DIVERGE` (`0x408`) | exports `tls.slots` (`i64:plain` 0..256), `tls.cipher` (`u8:plain` 0..1M), `tls.plain` (`u8:plain` 0..1M), `tls.str` (`u8:plain` 0..8K) (all OpenSSL 3 imports `RLFF` v2 `worker_safe=true`) | `tls::init()->i64`, `tls::ctx_client_new(vp)->i64`, `tls::ctx_load_ca_file(c,po,pl)->i64`, `tls::ctx_server_new_der(co,cl,ko,kl)->i64`, `tls::ctx_server_new_pem(co,cl,ko,kl)->i64`, `tls::ctx_free(c)->i64`, `tls::session_new(c,srv,ho,hl)->i64`, `tls::feed_ciphertext(s,o,l)->i64`, `tls::drain_ciphertext(s,do,ml)->i64`, `tls::handshake_step(s)->i64`, `tls::write_plain(s,o,l)->i64`, `tls::read_plain(s,do,ml)->i64`, `tls::shutdown(s)->i64`, `tls::session_free(s)->i64` |
| `hex` | `NONE` (`0x0`) | exports `hex.in` (`u8:plain` 0..64M), `hex.out` (`u8:plain` 0..64M) (`LoopBound`, `TaskSpawn` & `RLFX` safe) | `hex::init()->i64`, `hex::encode(io,il,oo)->i64`, `hex::encode_upper(io,il,oo)->i64`, `hex::decode(io,il,oo)->i64` |
| `base64` | `NONE` (`0x0`) | exports `base64.in` (`u8:plain` 0..64M), `base64.out` (`u8:plain` 0..64M) (`LoopBound`, `TaskSpawn` & `RLFX` safe) | `base64::init()->i64`, `base64::encode(io,il,oo)->i64`, `base64::encode_url(io,il,oo,pad)->i64`, `base64::decode(io,il,oo)->i64`, `base64::decode_url(io,il,oo)->i64` |
| `sha256` | `NONE` (`0x0`) | exports `sha256.msg` (`u8:plain` 0..64M), `sha256.key` (`u8:plain` 0..64K), `sha256.out` (`u8:plain` 0..4K), `sha256.state` (`i64:plain` 0..256) (`LoopBound`, `TaskSpawn` & `RLFX` safe) | `sha256::init()->i64`, `sha256::digest(mo,ml,oo)->i64`, `sha256::digest_hex(mo,ml,oo)->i64`, `sha256::hmac(ko,kl,mo,ml)->i64`, `sha256::hmac_hex(ko,kl,mo,ml)->i64` |

## Linking Notes

- Remember to match `region_decl` (`lo`, `hi`, `elem:role`) and `func_region_effect` (`pre`, `post`) in your importing module!
- For `string` and `hashmap`, your entry module (or a shared I/O module) must `export region std.io.in <slot>` (`lo=0 hi=134217728 witness=u8:input`) and, for `string`, `export region std.io.out <slot>` (`lo=0 hi=268435456 witness=u8:output`).
- For `CAP_NONE` (`RLFX`) shared libraries, use `str_buf` instead of `string`: it exports its own `Plain` regions `str.in` / `str.out`, so no `std.io.in` / `std.io.out` provider module is required (and `Input`/`Output` role regions can never bind to a `c_export` buffer parameter).
- For `io` (`cap STDIO|DIVERGE`), `sqlite` (`cap FFI|DIVERGE`), `sqlite_stmt` (`cap FFI|DIVERGE`), or `tls` (`cap FFI|DIVERGE`), grant at least those capability bits in your entry module's `cap` directive or pass `cap` to `rul_link_modules`.
"#;

/// Metadata describing an embedded stdlib module.
#[derive(Debug, Clone, Copy)]
pub struct StdlibModuleInfo {
    /// Short module name (`"vec"`, `"string"`, `"str_buf"`, `"hashmap"`, `"io"`, `"http"`, `"sqlite"`, `"sqlite_stmt"`, `"group_by"`, `"slab"`, `"json_tape"`, `"http_client"`, `"ws_frame"`, `"tls"`, `"hex"`, `"base64"`, `"sha256"`).
    pub name: &'static str,
    /// MCP resource URI (`"rul://stdlib/<name>"`).
    pub uri: &'static str,
    /// Required capability mask string.
    pub cap: &'static str,
    /// Concise summary of regions, exported functions, and usage rules.
    pub summary: &'static str,
    /// Verbatim embedded `.rul` source.
    pub source: &'static str,
}

/// All 17 embedded zero-new-opcode Rul standard library modules.
pub const STDLIB_MODULES: &[StdlibModuleInfo] = &[
    StdlibModuleInfo {
        name: "vec",
        uri: "rul://stdlib/vec",
        cap: "NONE (0x0)",
        summary: concat!(
            "# stdlib/vec (`cap NONE` / `0x0`)\n",
            "Multi-instance growable `I64` & `U8` vector library backed by 3 exported `Plain` regions:\n",
            "- `export region vec.meta 0` (`lo=4096 hi=4096 witness=i64:plain`)\n",
            "- `export region vec.i64_data 1` (`lo=0 hi=4194304 witness=i64:plain`)\n",
            "- `export region vec.u8_data 2` (`lo=0 hi=16777216 witness=u8:plain`)\n",
            "Exported functions (all `func_region_effect` `owned->owned` on touched slots):\n",
            "- `vec::new_i64(init_cap: i64) -> i64` (touches `vec.meta`, `vec.i64_data`)\n",
            "- `vec::new_u8(init_cap: i64) -> i64` (touches `vec.meta`, `vec.u8_data`)\n",
            "- `vec::len(id: i64) -> i64`, `vec::clear(id: i64) -> i64` (touches `vec.meta`)\n",
            "- `vec::push_i64(id, val) -> i64`, `vec::pop_i64(id) -> i64`, `vec::get_i64(id, idx) -> i64`, ",
            "`vec::set_i64(id, idx, val) -> i64`, `vec::append_i64(dst, src) -> i64` (touches `vec.meta`, `vec.i64_data`)\n",
            "- `vec::push_u8(id, b: u8) -> i64`, `vec::pop_u8(id) -> u8`, `vec::get_u8(id, idx) -> u8`, ",
            "`vec::set_u8(id, idx, b: u8) -> i64`, `vec::append_u8(dst, src) -> i64` (touches `vec.meta`, `vec.u8_data`)\n\n",
            "## Caller Import Header Template (`.rul`)\n",
            "```rul\n",
            "cap NONE\n",
            "import region vec.meta 0\n",
            "import region vec.i64_data 1\n",
            "import func vec::new_i64 0\n",
            "import func vec::push_i64 1\n",
            "import func vec::get_i64 2\n",
            "import func vec::len 3\n",
            "export func app::entry 4\n",
            "proof 1 rule=region_decl target=0 lo=4096 hi=4096 witness=i64:plain\n",
            "proof 2 rule=region_decl target=1 lo=0 hi=4194304 witness=i64:plain\n",
            "proof 3 rule=func_sig target=0 lo=1 hi=i64 witness=i64\n",
            "proof 4 rule=func_sig target=1 lo=2 hi=i64,i64 witness=i64\n",
            "proof 5 rule=func_sig target=2 lo=2 hi=i64,i64 witness=i64\n",
            "proof 6 rule=func_sig target=3 lo=1 hi=i64 witness=i64\n",
            "proof 7 rule=func_sig target=4 lo=0 hi=0 witness=i64\n",
            "proof 8 rule=func_region_effect func=0 slot=0 pre=owned post=owned\n",
            "proof 9 rule=func_region_effect func=0 slot=1 pre=owned post=owned\n",
            "proof 10 rule=func_region_effect func=1 slot=0 pre=owned post=owned\n",
            "proof 11 rule=func_region_effect func=1 slot=1 pre=owned post=owned\n",
            "proof 12 rule=func_region_effect func=2 slot=0 pre=owned post=owned\n",
            "proof 13 rule=func_region_effect func=2 slot=1 pre=owned post=owned\n",
            "proof 14 rule=func_region_effect func=3 slot=0 pre=owned post=owned\n",
            "proof 15 rule=func_region_effect func=4 slot=0 pre=owned post=owned\n",
            "proof 16 rule=func_region_effect func=4 slot=1 pre=owned post=owned\n",
            "```\n"
        ),
        source: STDLIB_VEC_RUL,
    },
    StdlibModuleInfo {
        name: "string",
        uri: "rul://stdlib/string",
        cap: "NONE (0x0)",
        summary: concat!(
            "# stdlib/string (`cap NONE` / `0x0`)\n",
            "Bulk/span string utilities and RFC 3629 UTF-8 validator.\n",
            "Imported regions (caller MUST export these with exact bounds):\n",
            "- `import region std.io.in 0` (`lo=0 hi=134217728 witness=u8:input`)\n",
            "- `import region std.io.out 1` (`lo=0 hi=268435456 witness=u8:output`)\n",
            "Exported functions:\n",
            "- `str::utf8_validate(off: i64, len: i64) -> i64` (`std.io.in: leased->leased`)\n",
            "- `str::eq_span(o1: i64, o2: i64, len: i64) -> i64` (`std.io.in: leased->leased`)\n",
            "- `str::find_substr(ho: i64, hl: i64, no: i64, nl: i64) -> i64` (`std.io.in: leased->leased`)\n",
            "- `str::parse_i64(off: i64, len: i64) -> i64` (`std.io.in: leased->leased`)\n",
            "- `str::fmt_i64(val: i64) -> i64` (`std.io.out: owned->owned`)\n",
            "- `str::append_input_span(off: i64, len: i64) -> i64` (`std.io.in: leased->leased`, `std.io.out: owned->owned`)\n",
            "Note: Wrap calls touching `std.io.in` inside `RegionLease` .. `RegionEndLease`.\n\n",
            "## Caller Import Header Template (`.rul`)\n",
            "```rul\n",
            "cap NONE\n",
            "export region std.io.in 0\n",
            "export region std.io.out 1\n",
            "import func str::utf8_validate 0\n",
            "import func str::parse_i64 1\n",
            "import func str::fmt_i64 2\n",
            "export func app::entry 3\n",
            "proof 1 rule=region_decl target=0 lo=0 hi=134217728 witness=u8:input\n",
            "proof 2 rule=region_decl target=1 lo=0 hi=268435456 witness=u8:output\n",
            "proof 3 rule=func_sig target=0 lo=2 hi=i64,i64 witness=i64\n",
            "proof 4 rule=func_sig target=1 lo=2 hi=i64,i64 witness=i64\n",
            "proof 5 rule=func_sig target=2 lo=1 hi=i64 witness=i64\n",
            "proof 6 rule=func_sig target=3 lo=0 hi=0 witness=i64\n",
            "proof 7 rule=func_region_effect func=0 slot=0 pre=leased post=leased\n",
            "proof 8 rule=func_region_effect func=1 slot=0 pre=leased post=leased\n",
            "proof 9 rule=func_region_effect func=2 slot=1 pre=owned post=owned\n",
            "proof 10 rule=func_region_effect func=3 slot=0 pre=owned post=owned\n",
            "proof 11 rule=func_region_effect func=3 slot=1 pre=owned post=owned\n",
            "```\n"
        ),
        source: STDLIB_STRING_RUL,
    },
    StdlibModuleInfo {
        name: "str_buf",
        uri: "rul://stdlib/str_buf",
        cap: "NONE (0x0)",
        summary: concat!(
            "# stdlib/str_buf (`cap NONE` / `0x0`)\n",
            "Plain-region variant of `stdlib/string.rul` for `CAP_NONE` Section 5d RLFX shared libraries: ",
            "identical `str::*` functions and effects, but the module exports its own `Plain` regions ",
            "instead of importing the caller-provided `std.io.in` / `std.io.out` role regions, so it links ",
            "with no `CAP_STDIO` provider module. Link either `string` or `str_buf`, never both ",
            "(duplicate `str::*` exports, `RUL-E073`).\n",
            "Exported regions:\n",
            "- `export region str.in 0` (`lo=0 hi=134217728 witness=u8:plain`)\n",
            "- `export region str.out 1` (`lo=0 hi=268435456 witness=u8:plain`)\n",
            "Exported functions:\n",
            "- `str::utf8_validate(off: i64, len: i64) -> i64` (`str.in: leased->leased`)\n",
            "- `str::eq_span(o1: i64, o2: i64, len: i64) -> i64` (`str.in: leased->leased`)\n",
            "- `str::find_substr(ho: i64, hl: i64, no: i64, nl: i64) -> i64` (`str.in: leased->leased`)\n",
            "- `str::parse_i64(off: i64, len: i64) -> i64` (`str.in: leased->leased`)\n",
            "- `str::fmt_i64(val: i64) -> i64` (`str.out: owned->owned`)\n",
            "- `str::append_input_span(off: i64, len: i64) -> i64` (`str.in: leased->leased`, `str.out: owned->owned`)\n",
            "Note: Wrap calls touching `str.in` inside `RegionLease` .. `RegionEndLease`; in-process callers must `RegionGrow` `str.in` to the span length before storing bytes (Plain regions start at length 0).\n\n",
            "## Caller Import Header Template (`.rul`)\n",
            "```rul\n",
            "cap NONE\n",
            "import region str.in 0\n",
            "import region str.out 1\n",
            "import func str::utf8_validate 0\n",
            "import func str::parse_i64 1\n",
            "import func str::fmt_i64 2\n",
            "export func app::entry 3\n",
            "proof 1 rule=region_decl target=0 lo=0 hi=134217728 witness=u8:plain\n",
            "proof 2 rule=region_decl target=1 lo=0 hi=268435456 witness=u8:plain\n",
            "proof 3 rule=func_sig target=0 lo=2 hi=i64,i64 witness=i64\n",
            "proof 4 rule=func_sig target=1 lo=2 hi=i64,i64 witness=i64\n",
            "proof 5 rule=func_sig target=2 lo=1 hi=i64 witness=i64\n",
            "proof 6 rule=func_sig target=3 lo=0 hi=0 witness=i64\n",
            "proof 7 rule=func_region_effect func=0 slot=0 pre=leased post=leased\n",
            "proof 8 rule=func_region_effect func=1 slot=0 pre=leased post=leased\n",
            "proof 9 rule=func_region_effect func=2 slot=1 pre=owned post=owned\n",
            "proof 10 rule=func_region_effect func=3 slot=0 pre=owned post=owned\n",
            "proof 11 rule=func_region_effect func=3 slot=1 pre=owned post=owned\n",
            "```\n"
        ),
        source: STDLIB_STR_BUF_RUL,
    },
    StdlibModuleInfo {
        name: "hashmap",
        uri: "rul://stdlib/hashmap",
        cap: "NONE (0x0)",
        summary: concat!(
            "# stdlib/hashmap (`cap NONE` / `0x0`)\n",
            "Open-addressing power-of-two byte-keyed `I64` HashMap (64-bit FNV-1a, tombstones, zero-copy `RegionDrop`/`RegionMove` rehash).\n",
            "Imported region: `std.io.in` (`lo=0 hi=134217728 witness=u8:input`).\n",
            "Exported regions: `map.meta` (`i64:plain` 8..8), `map.kmeta`, `map.hash`, `map.val`, `map.keys`, ",
            "`map.kmeta_scratch`, `map.hash_scratch`, `map.val_scratch`, `map.keys_scratch`.\n",
            "Exported functions:\n",
            "- `map::init(cap: i64) -> i64` (owned->owned on all 9 `map.*` regions)\n",
            "- `map::set_span(koff: i64, klen: i64, val: i64) -> i64` (`std.io.in: leased->leased` + all 9 `map.*`)\n",
            "- `map::get_span(koff: i64, klen: i64) -> i64` (`std.io.in: leased->leased` + `map.{meta,kmeta,hash,val,keys}`)\n",
            "- `map::del_span(koff: i64, klen: i64) -> i64` (`std.io.in: leased->leased` + `map.{meta,kmeta,hash,val,keys}`)\n",
            "- `map::count() -> i64`, `map::last_found() -> i64` (`map.meta: owned->owned`)\n\n",
            "## Caller Import Header Template (`.rul`)\n",
            "```rul\n",
            "cap NONE\n",
            "export region std.io.in 0\n",
            "import region map.meta 1\n",
            "import region map.kmeta 2\n",
            "import region map.hash 3\n",
            "import region map.val 4\n",
            "import region map.keys 5\n",
            "import region map.kmeta_scratch 6\n",
            "import region map.hash_scratch 7\n",
            "import region map.val_scratch 8\n",
            "import region map.keys_scratch 9\n",
            "import func map::init 0\n",
            "import func map::set_span 1\n",
            "import func map::get_span 2\n",
            "export func app::entry 3\n",
            "proof 1 rule=region_decl target=0 lo=0 hi=134217728 witness=u8:input\n",
            "proof 2 rule=region_decl target=1 lo=8 hi=8 witness=i64:plain\n",
            "proof 3 rule=region_decl target=2 lo=0 hi=33554432 witness=i64:plain\n",
            "proof 4 rule=region_decl target=3 lo=0 hi=33554432 witness=i64:plain\n",
            "proof 5 rule=region_decl target=4 lo=0 hi=33554432 witness=i64:plain\n",
            "proof 6 rule=region_decl target=5 lo=0 hi=134217728 witness=u8:plain\n",
            "proof 7 rule=region_decl target=6 lo=0 hi=33554432 witness=i64:plain\n",
            "proof 8 rule=region_decl target=7 lo=0 hi=33554432 witness=i64:plain\n",
            "proof 9 rule=region_decl target=8 lo=0 hi=33554432 witness=i64:plain\n",
            "proof 10 rule=region_decl target=9 lo=0 hi=134217728 witness=u8:plain\n",
            "proof 11 rule=func_sig target=0 lo=1 hi=i64 witness=i64\n",
            "proof 12 rule=func_sig target=1 lo=3 hi=i64,i64,i64 witness=i64\n",
            "proof 13 rule=func_sig target=2 lo=2 hi=i64,i64 witness=i64\n",
            "proof 14 rule=func_sig target=3 lo=0 hi=0 witness=i64\n",
            "proof 15 rule=func_region_effect func=0 slot=1 pre=owned post=owned\n",
            "proof 16 rule=func_region_effect func=0 slot=2 pre=owned post=owned\n",
            "proof 17 rule=func_region_effect func=0 slot=3 pre=owned post=owned\n",
            "proof 18 rule=func_region_effect func=0 slot=4 pre=owned post=owned\n",
            "proof 19 rule=func_region_effect func=0 slot=5 pre=owned post=owned\n",
            "proof 20 rule=func_region_effect func=0 slot=6 pre=owned post=owned\n",
            "proof 21 rule=func_region_effect func=0 slot=7 pre=owned post=owned\n",
            "proof 22 rule=func_region_effect func=0 slot=8 pre=owned post=owned\n",
            "proof 23 rule=func_region_effect func=0 slot=9 pre=owned post=owned\n",
            "proof 24 rule=func_region_effect func=1 slot=0 pre=leased post=leased\n",
            "proof 25 rule=func_region_effect func=1 slot=1 pre=owned post=owned\n",
            "proof 26 rule=func_region_effect func=1 slot=2 pre=owned post=owned\n",
            "proof 27 rule=func_region_effect func=1 slot=3 pre=owned post=owned\n",
            "proof 28 rule=func_region_effect func=1 slot=4 pre=owned post=owned\n",
            "proof 29 rule=func_region_effect func=1 slot=5 pre=owned post=owned\n",
            "proof 30 rule=func_region_effect func=1 slot=6 pre=owned post=owned\n",
            "proof 31 rule=func_region_effect func=1 slot=7 pre=owned post=owned\n",
            "proof 32 rule=func_region_effect func=1 slot=8 pre=owned post=owned\n",
            "proof 33 rule=func_region_effect func=1 slot=9 pre=owned post=owned\n",
            "proof 34 rule=func_region_effect func=2 slot=0 pre=leased post=leased\n",
            "proof 35 rule=func_region_effect func=2 slot=1 pre=owned post=owned\n",
            "proof 36 rule=func_region_effect func=2 slot=2 pre=owned post=owned\n",
            "proof 37 rule=func_region_effect func=2 slot=3 pre=owned post=owned\n",
            "proof 38 rule=func_region_effect func=2 slot=4 pre=owned post=owned\n",
            "proof 39 rule=func_region_effect func=2 slot=5 pre=owned post=owned\n",
            "proof 40 rule=func_region_effect func=3 slot=0 pre=owned post=owned\n",
            "proof 41 rule=func_region_effect func=3 slot=1 pre=owned post=owned\n",
            "proof 42 rule=func_region_effect func=3 slot=2 pre=owned post=owned\n",
            "proof 43 rule=func_region_effect func=3 slot=3 pre=owned post=owned\n",
            "proof 44 rule=func_region_effect func=3 slot=4 pre=owned post=owned\n",
            "proof 45 rule=func_region_effect func=3 slot=5 pre=owned post=owned\n",
            "proof 46 rule=func_region_effect func=3 slot=6 pre=owned post=owned\n",
            "proof 47 rule=func_region_effect func=3 slot=7 pre=owned post=owned\n",
            "proof 48 rule=func_region_effect func=3 slot=8 pre=owned post=owned\n",
            "proof 49 rule=func_region_effect func=3 slot=9 pre=owned post=owned\n",
            "```\n"
        ),
        source: STDLIB_HASHMAP_RUL,
    },
    StdlibModuleInfo {
        name: "io",
        uri: "rul://stdlib/io",
        cap: "STDIO|DIVERGE (0x108)",
        summary: concat!(
            "# stdlib/io (`cap STDIO|DIVERGE` / `0x108`)\n",
            "Streaming stdio, partial-write retry loops, decimal/cents formatting, and stderr errno helper.\n",
            "Exported regions (all `u8:plain` `lo=65536 hi=65536` — zero declarative `Input`/`Output` roles):\n",
            "- `io.buf` (slot 0), `io.out` (slot 1), `io.path` (slot 2)\n",
            "Exported functions:\n",
            "- `io::write_all_buf(fd, off, len) -> i64` (`io.buf: leased->leased`)\n",
            "- `io::write_all_out(fd, off, len) -> i64` (`io.out: owned->owned`)\n",
            "- `io::fmt_u64_out(val, off) -> i64` (`io.out: owned->owned`)\n",
            "- `io::fmt_cents_out(cents, off) -> i64` (`io.out: owned->owned`)\n",
            "- `io::finish_errno_stderr(po, pl, err, code) -> i64` (`io.out: owned->owned`, `io.path: owned->owned`)\n\n",
            "## Caller Import Header Template (`.rul`)\n",
            "```rul\n",
            "cap STDIO|DIVERGE\n",
            "import region io.buf 0\n",
            "import region io.out 1\n",
            "import func io::write_all_buf 0\n",
            "import func io::write_all_out 1\n",
            "import func io::fmt_u64_out 2\n",
            "export func app::entry 3\n",
            "proof 1 rule=region_decl target=0 lo=65536 hi=65536 witness=u8:plain\n",
            "proof 2 rule=region_decl target=1 lo=65536 hi=65536 witness=u8:plain\n",
            "proof 3 rule=func_sig target=0 lo=3 hi=i64,i64,i64 witness=i64\n",
            "proof 4 rule=func_sig target=1 lo=3 hi=i64,i64,i64 witness=i64\n",
            "proof 5 rule=func_sig target=2 lo=2 hi=i64,i64 witness=i64\n",
            "proof 6 rule=func_sig target=3 lo=0 hi=0 witness=i64\n",
            "proof 7 rule=func_region_effect func=0 slot=0 pre=leased post=leased\n",
            "proof 8 rule=func_region_effect func=1 slot=1 pre=owned post=owned\n",
            "proof 9 rule=func_region_effect func=2 slot=1 pre=owned post=owned\n",
            "proof 10 rule=func_region_effect func=3 slot=0 pre=owned post=owned\n",
            "proof 11 rule=func_region_effect func=3 slot=1 pre=owned post=owned\n",
            "```\n"
        ),
        source: STDLIB_IO_RUL,
    },
    StdlibModuleInfo {
        name: "http",
        uri: "rul://stdlib/http",
        cap: "NONE (0x0)",
        summary: concat!(
            "# stdlib/http (`cap NONE` / `0x0`)\n",
            "Zero-new-opcode HTTP/1.1 streaming wire parser, response formatter, shard envelope codec, and worker-safe byte-slice KV store.\n",
            "Exported regions (all 16 strictly `Plain`, `min_len == 0`, `TaskSpawn` share-nothing safe):\n",
            "- `http.rx`, `http.tx`, `http.req`, `http.env`, `http.env_meta`, `http.kv_meta`, `http.kv_kmeta`, `http.kv_hash`, ",
            "`http.kv_vmeta`, `http.kv_keys`, `http.kv_vals`, `http.kv_kmeta_s`, `http.kv_hash_s`, `http.kv_vmeta_s`, `http.kv_keys_s`, `http.kv_vals_s`\n",
            "Exported functions (19): `http::parse_req`, `http::fmt_resp_fixed`, `http::fmt_resp_rx_body`, `http::key_shard`, ",
            "`http::pack_shard_req`, `http::unpack_shard_req`, `http::unpack_shard_resp`, `http::fmt_resp_env`, `http::kv_init`, ",
            "`http::kv_put`, `http::kv_get`, `http::kv_del`, `http::pack_shard_resp`, `http::kv_put_rx`, `http::kv_get_rx`, ",
            "`http::kv_del_rx`, `http::fmt_resp_kv`, `http::kv_count`, `http::kv_cap`.\n"
        ),
        source: STDLIB_HTTP_RUL,
    },
    StdlibModuleInfo {
        name: "sqlite",
        uri: "rul://stdlib/sqlite",
        cap: "FFI|DIVERGE (0x408)",
        summary: concat!(
            "# stdlib/sqlite (`cap FFI|DIVERGE` / `0x408`)\n",
            "Parameterized `libsqlite3.so.0` + `libc.so.6` `memcpy` wrapper with 6 `Plain` `min_len == 0` regions.\n",
            "Exported regions: `sqlite.handles` (`i64:plain` 0..16), `sqlite.sql` (`u8:plain` 0..512), ",
            "`sqlite.key` (`u8:plain` 0..512), `sqlite.val` (`u8:plain` 0..65536), `sqlite.hex` (`u8:plain` 0..128), `sqlite.null` (`u8:plain` 0..16).\n",
            "Exported functions (8): `sqlite::init() -> i64`, `sqlite::open(path_len: i64) -> i64`, `sqlite::ledger_init() -> i64`, ",
            "`sqlite::ledger_put(klen, vlen) -> i64`, `sqlite::ledger_get(klen) -> i64`, `sqlite::ledger_del(klen) -> i64`, ",
            "`sqlite::ledger_stats() -> i64`, `sqlite::close() -> i64`.\n\n",
            "## Caller Import Header Template (`.rul`)\n",
            "```rul\n",
            "cap FFI|DIVERGE\n",
            "import region sqlite.handles 0\n",
            "import region sqlite.sql 1\n",
            "import region sqlite.key 2\n",
            "import region sqlite.val 3\n",
            "import region sqlite.hex 4\n",
            "import region sqlite.null 5\n",
            "import func sqlite::init 0\n",
            "import func sqlite::open 1\n",
            "import func sqlite::ledger_init 2\n",
            "import func sqlite::ledger_put 3\n",
            "import func sqlite::ledger_get 4\n",
            "import func sqlite::close 5\n",
            "export func app::entry 6\n",
            "proof 1 rule=region_decl target=0 lo=0 hi=16 witness=i64:plain\n",
            "proof 2 rule=region_decl target=1 lo=0 hi=512 witness=u8:plain\n",
            "proof 3 rule=region_decl target=2 lo=0 hi=512 witness=u8:plain\n",
            "proof 4 rule=region_decl target=3 lo=0 hi=65536 witness=u8:plain\n",
            "proof 5 rule=region_decl target=4 lo=0 hi=128 witness=u8:plain\n",
            "proof 6 rule=region_decl target=5 lo=0 hi=16 witness=u8:plain\n",
            "proof 7 rule=func_sig target=0 lo=0 hi=0 witness=i64\n",
            "proof 8 rule=func_sig target=1 lo=1 hi=i64 witness=i64\n",
            "proof 9 rule=func_sig target=2 lo=0 hi=0 witness=i64\n",
            "proof 10 rule=func_sig target=3 lo=2 hi=i64,i64 witness=i64\n",
            "proof 11 rule=func_sig target=4 lo=1 hi=i64 witness=i64\n",
            "proof 12 rule=func_sig target=5 lo=0 hi=0 witness=i64\n",
            "proof 13 rule=func_sig target=6 lo=0 hi=0 witness=i64\n",
            "proof 14 rule=func_region_effect func=0 slot=0 pre=owned post=owned\n",
            "proof 15 rule=func_region_effect func=0 slot=1 pre=owned post=owned\n",
            "proof 16 rule=func_region_effect func=0 slot=2 pre=owned post=owned\n",
            "proof 17 rule=func_region_effect func=0 slot=3 pre=owned post=owned\n",
            "proof 18 rule=func_region_effect func=0 slot=4 pre=owned post=owned\n",
            "proof 19 rule=func_region_effect func=0 slot=5 pre=owned post=owned\n",
            "proof 20 rule=func_region_effect func=1 slot=0 pre=owned post=owned\n",
            "proof 21 rule=func_region_effect func=1 slot=1 pre=owned post=owned\n",
            "proof 22 rule=func_region_effect func=1 slot=5 pre=owned post=owned\n",
            "proof 23 rule=func_region_effect func=2 slot=0 pre=owned post=owned\n",
            "proof 24 rule=func_region_effect func=2 slot=1 pre=owned post=owned\n",
            "proof 25 rule=func_region_effect func=2 slot=5 pre=owned post=owned\n",
            "proof 26 rule=func_region_effect func=3 slot=0 pre=owned post=owned\n",
            "proof 27 rule=func_region_effect func=3 slot=2 pre=owned post=owned\n",
            "proof 28 rule=func_region_effect func=3 slot=3 pre=owned post=owned\n",
            "proof 29 rule=func_region_effect func=3 slot=4 pre=owned post=owned\n",
            "proof 30 rule=func_region_effect func=4 slot=0 pre=owned post=owned\n",
            "proof 31 rule=func_region_effect func=4 slot=2 pre=owned post=owned\n",
            "proof 32 rule=func_region_effect func=4 slot=3 pre=owned post=owned\n",
            "proof 33 rule=func_region_effect func=5 slot=0 pre=owned post=owned\n",
            "proof 34 rule=func_region_effect func=6 slot=0 pre=owned post=owned\n",
            "proof 35 rule=func_region_effect func=6 slot=1 pre=owned post=owned\n",
            "proof 36 rule=func_region_effect func=6 slot=2 pre=owned post=owned\n",
            "proof 37 rule=func_region_effect func=6 slot=3 pre=owned post=owned\n",
            "proof 38 rule=func_region_effect func=6 slot=4 pre=owned post=owned\n",
            "proof 39 rule=func_region_effect func=6 slot=5 pre=owned post=owned\n",
            "```\n"
        ),
        source: STDLIB_SQLITE_RUL,
    },
    StdlibModuleInfo {
        name: "sqlite_stmt",
        uri: "rul://stdlib/sqlite_stmt",
        cap: "FFI|DIVERGE (0x408)",
        summary: concat!(
            "# stdlib/sqlite_stmt (`cap FFI|DIVERGE` / `0x408`)\n",
            "Generic parameterized SQLite3 statement wrapper (companion to the ledger-specific `stdlib/sqlite`): full prepare / bind / step / column lifecycle for arbitrary multi-table schemas, `sqlite3_exec`, WAL setup, and `changes` / `busy_timeout` helpers. All 22 `libsqlite3.so.0` + `libc.so.6` `memcpy` imports are `RLFF` v2 `worker_safe=true` (serialized-mode libsqlite3), and the canonical soname is auto-mapped per target (macOS `/usr/lib/libsqlite3.dylib`, Windows `sqlite3.dll`).\n",
            "Exported regions: `sqlitx.handles` (`i64:plain` 0..64; [0]=connection, [slot]=statement), `sqlitx.sql` (`u8:plain` 0..1048576), ",
            "`sqlitx.buf` (`u8:plain` 0..67108864, auto-grows on `column_text`/`column_blob`), `sqlitx.null` (`u8:plain` 0..16).\n",
            "Exported functions (23): `sqlitx::init() -> i64`, `sqlitx::open(path_len) -> i64`, `sqlitx::close() -> i64`, `sqlitx::exec(sql_len) -> i64`, ",
            "`sqlitx::wal_enable() -> i64`, `sqlitx::prepare(sql_len, slot) -> i64`, `sqlitx::bind_text(slot, idx, len) -> i64`, `sqlitx::bind_blob(slot, idx, len) -> i64`, ",
            "`sqlitx::bind_int64(slot, idx, v) -> i64`, `sqlitx::bind_double(slot, idx, v: f64) -> i64`, `sqlitx::bind_null(slot, idx) -> i64`, `sqlitx::step(slot) -> i64`, ",
            "`sqlitx::reset(slot) -> i64`, `sqlitx::clear_bindings(slot) -> i64`, `sqlitx::finalize(slot) -> i64`, `sqlitx::column_text(slot, col) -> i64`, ",
            "`sqlitx::column_blob(slot, col) -> i64`, `sqlitx::column_int64(slot, col) -> i64`, `sqlitx::column_double(slot, col) -> f64`, `sqlitx::column_bytes(slot, col) -> i64`, ",
            "`sqlitx::column_type(slot, col) -> i64`, `sqlitx::changes() -> i64`, `sqlitx::busy_timeout(ms) -> i64`.\n",
            "`sqlite3_create_function_v2` is intentionally not wrapped: it requires C callback function pointers, which the import-only Section 5c FFI surface cannot express; do case-folding/search in Rul over `column_*` values instead.\n\n",
            "## Caller Import Header Template (`.rul`)\n",
            "```rul\n",
            "cap FFI|DIVERGE\n",
            "import region sqlitx.handles 0\n",
            "import region sqlitx.sql 1\n",
            "import region sqlitx.buf 2\n",
            "import region sqlitx.null 3\n",
            "import func sqlitx::init 0\n",
            "import func sqlitx::open 1\n",
            "import func sqlitx::close 2\n",
            "import func sqlitx::exec 3\n",
            "import func sqlitx::wal_enable 4\n",
            "import func sqlitx::prepare 5\n",
            "import func sqlitx::bind_text 6\n",
            "import func sqlitx::bind_blob 7\n",
            "import func sqlitx::bind_int64 8\n",
            "import func sqlitx::bind_double 9\n",
            "import func sqlitx::bind_null 10\n",
            "import func sqlitx::step 11\n",
            "import func sqlitx::reset 12\n",
            "import func sqlitx::clear_bindings 13\n",
            "import func sqlitx::finalize 14\n",
            "import func sqlitx::column_text 15\n",
            "import func sqlitx::column_blob 16\n",
            "import func sqlitx::column_int64 17\n",
            "import func sqlitx::column_double 18\n",
            "import func sqlitx::column_bytes 19\n",
            "import func sqlitx::column_type 20\n",
            "import func sqlitx::changes 21\n",
            "import func sqlitx::busy_timeout 22\n",
            "export func app::entry 23\n",
            "proof 1 rule=region_decl target=0 lo=0 hi=64 witness=i64:plain\n",
            "proof 2 rule=region_decl target=1 lo=0 hi=1048576 witness=u8:plain\n",
            "proof 3 rule=region_decl target=2 lo=0 hi=67108864 witness=u8:plain\n",
            "proof 4 rule=region_decl target=3 lo=0 hi=16 witness=u8:plain\n",
            "proof 5 rule=func_sig target=0 lo=0 hi=0 witness=i64\n",
            "proof 6 rule=func_sig target=1 lo=1 hi=i64 witness=i64\n",
            "proof 7 rule=func_sig target=2 lo=0 hi=0 witness=i64\n",
            "proof 8 rule=func_sig target=3 lo=1 hi=i64 witness=i64\n",
            "proof 9 rule=func_sig target=4 lo=0 hi=0 witness=i64\n",
            "proof 10 rule=func_sig target=5 lo=2 hi=i64,i64 witness=i64\n",
            "proof 11 rule=func_sig target=6 lo=3 hi=i64,i64,i64 witness=i64\n",
            "proof 12 rule=func_sig target=7 lo=3 hi=i64,i64,i64 witness=i64\n",
            "proof 13 rule=func_sig target=8 lo=3 hi=i64,i64,i64 witness=i64\n",
            "proof 14 rule=func_sig target=9 lo=3 hi=i64,i64,f64 witness=i64\n",
            "proof 15 rule=func_sig target=10 lo=2 hi=i64,i64 witness=i64\n",
            "proof 16 rule=func_sig target=11 lo=1 hi=i64 witness=i64\n",
            "proof 17 rule=func_sig target=12 lo=1 hi=i64 witness=i64\n",
            "proof 18 rule=func_sig target=13 lo=1 hi=i64 witness=i64\n",
            "proof 19 rule=func_sig target=14 lo=1 hi=i64 witness=i64\n",
            "proof 20 rule=func_sig target=15 lo=2 hi=i64,i64 witness=i64\n",
            "proof 21 rule=func_sig target=16 lo=2 hi=i64,i64 witness=i64\n",
            "proof 22 rule=func_sig target=17 lo=2 hi=i64,i64 witness=i64\n",
            "proof 23 rule=func_sig target=18 lo=2 hi=i64,i64 witness=f64\n",
            "proof 24 rule=func_sig target=19 lo=2 hi=i64,i64 witness=i64\n",
            "proof 25 rule=func_sig target=20 lo=2 hi=i64,i64 witness=i64\n",
            "proof 26 rule=func_sig target=21 lo=0 hi=0 witness=i64\n",
            "proof 27 rule=func_sig target=22 lo=1 hi=i64 witness=i64\n",
            "proof 28 rule=func_sig target=23 lo=0 hi=0 witness=i64\n",
            "proof 29 rule=func_region_effect func=0 slot=0 pre=owned post=owned\n",
            "proof 30 rule=func_region_effect func=0 slot=1 pre=owned post=owned\n",
            "proof 31 rule=func_region_effect func=0 slot=2 pre=owned post=owned\n",
            "proof 32 rule=func_region_effect func=0 slot=3 pre=owned post=owned\n",
            "proof 33 rule=func_region_effect func=1 slot=0 pre=owned post=owned\n",
            "proof 34 rule=func_region_effect func=1 slot=1 pre=owned post=owned\n",
            "proof 35 rule=func_region_effect func=1 slot=3 pre=owned post=owned\n",
            "proof 36 rule=func_region_effect func=2 slot=0 pre=owned post=owned\n",
            "proof 37 rule=func_region_effect func=3 slot=0 pre=owned post=owned\n",
            "proof 38 rule=func_region_effect func=3 slot=1 pre=owned post=owned\n",
            "proof 39 rule=func_region_effect func=3 slot=3 pre=owned post=owned\n",
            "proof 40 rule=func_region_effect func=4 slot=0 pre=owned post=owned\n",
            "proof 41 rule=func_region_effect func=4 slot=1 pre=owned post=owned\n",
            "proof 42 rule=func_region_effect func=4 slot=3 pre=owned post=owned\n",
            "proof 43 rule=func_region_effect func=5 slot=0 pre=owned post=owned\n",
            "proof 44 rule=func_region_effect func=5 slot=1 pre=owned post=owned\n",
            "proof 45 rule=func_region_effect func=5 slot=3 pre=owned post=owned\n",
            "proof 46 rule=func_region_effect func=6 slot=0 pre=owned post=owned\n",
            "proof 47 rule=func_region_effect func=6 slot=2 pre=owned post=owned\n",
            "proof 48 rule=func_region_effect func=7 slot=0 pre=owned post=owned\n",
            "proof 49 rule=func_region_effect func=7 slot=2 pre=owned post=owned\n",
            "proof 50 rule=func_region_effect func=8 slot=0 pre=owned post=owned\n",
            "proof 51 rule=func_region_effect func=9 slot=0 pre=owned post=owned\n",
            "proof 52 rule=func_region_effect func=10 slot=0 pre=owned post=owned\n",
            "proof 53 rule=func_region_effect func=11 slot=0 pre=owned post=owned\n",
            "proof 54 rule=func_region_effect func=12 slot=0 pre=owned post=owned\n",
            "proof 55 rule=func_region_effect func=13 slot=0 pre=owned post=owned\n",
            "proof 56 rule=func_region_effect func=14 slot=0 pre=owned post=owned\n",
            "proof 57 rule=func_region_effect func=15 slot=0 pre=owned post=owned\n",
            "proof 58 rule=func_region_effect func=15 slot=2 pre=owned post=owned\n",
            "proof 59 rule=func_region_effect func=16 slot=0 pre=owned post=owned\n",
            "proof 60 rule=func_region_effect func=16 slot=2 pre=owned post=owned\n",
            "proof 61 rule=func_region_effect func=17 slot=0 pre=owned post=owned\n",
            "proof 62 rule=func_region_effect func=18 slot=0 pre=owned post=owned\n",
            "proof 63 rule=func_region_effect func=19 slot=0 pre=owned post=owned\n",
            "proof 64 rule=func_region_effect func=20 slot=0 pre=owned post=owned\n",
            "proof 65 rule=func_region_effect func=21 slot=0 pre=owned post=owned\n",
            "proof 66 rule=func_region_effect func=22 slot=0 pre=owned post=owned\n",
            "proof 67 rule=func_region_effect func=23 slot=0 pre=owned post=owned\n",
            "proof 68 rule=func_region_effect func=23 slot=1 pre=owned post=owned\n",
            "proof 69 rule=func_region_effect func=23 slot=2 pre=owned post=owned\n",
            "proof 70 rule=func_region_effect func=23 slot=3 pre=owned post=owned\n",
            "```\n"
        ),
        source: STDLIB_SQLITE_STMT_RUL,
    },
    StdlibModuleInfo {
        name: "group_by",
        uri: "rul://stdlib/group_by",
        cap: "NONE (0x0)",
        summary: concat!(
            "# stdlib/group_by (`cap NONE` / `0x0`)\n",
            "Canonical single-pass segmented group-by over a SORTED key column (Discussion #78, Option A + C; zero new opcodes, zero wire-format changes), twin of the `src/cas.rs` intrinsics `std::group_by_segmented_i64` / `std::group_by_segmented_f64`. The caller fills the input regions, pre-allocates the output regions (common length = declared capacity `G_max`), and calls one function; it returns `G >= 0` groups written or a negative error code (`-1` unsorted input, `-2` output capacity overflow, `-3` slice length mismatch / `NaN` f64 key). Sortedness is checked fail-closed inside the same single O(N) pass; within-segment f64 sums accumulate in strictly ascending index order (bit-exact vs sequential references). Single I64/F64 key column (v1): pack composite dictionary keys most-significant-first into one i64. Caller sorts; there is no hash group-by. At most 1_000_000 rows per call (LoopBound = MAX_SECTION_ITEMS).\n",
            "Exported regions (all `plain`, `lo=0 hi=1000000`): `grp.keys_i` / `grp.vals_i` (`i64`), `grp.keys_f` / `grp.vals_f` (`f64`), `grp.out_keys_i` / `grp.out_keys_f`, `grp.out_counts` (`i64`), `grp.out_sums_i` / `grp.out_sums_f`, `grp.out_mins_i` / `grp.out_maxs_i`, `grp.out_mins_f` / `grp.out_maxs_f`.\n",
            "Exported functions: `grp::group_by_i64() -> i64` (input slots 0,1 `leased->leased` read-only borrows, output slots 4,6,7,9,10 `owned->owned`), `grp::group_by_f64() -> i64` (input slots 2,3 `leased->leased`, output slots 5,6,8,11,12 `owned->owned`). Callers lease their input regions before the call and end the lease after it (`RegionLease` / `RegionEndLease`); the leased input contract is also what lets an RLFX consumer bind the inputs as `buf_ro`.\n\n",
            "## Caller Import Header Template (`.rul`)\n",
            "```rul\n",
            "cap NONE\n",
            "import region grp.keys_i 0\n",
            "import region grp.vals_i 1\n",
            "import region grp.keys_f 2\n",
            "import region grp.vals_f 3\n",
            "import region grp.out_keys_i 4\n",
            "import region grp.out_keys_f 5\n",
            "import region grp.out_counts 6\n",
            "import region grp.out_sums_i 7\n",
            "import region grp.out_sums_f 8\n",
            "import region grp.out_mins_i 9\n",
            "import region grp.out_maxs_i 10\n",
            "import region grp.out_mins_f 11\n",
            "import region grp.out_maxs_f 12\n",
            "import func grp::group_by_i64 0\n",
            "import func grp::group_by_f64 1\n",
            "export func app::entry 2\n",
            "proof 1 rule=region_decl target=0 lo=0 hi=1000000 witness=i64:plain\n",
            "proof 2 rule=region_decl target=1 lo=0 hi=1000000 witness=i64:plain\n",
            "proof 3 rule=region_decl target=2 lo=0 hi=1000000 witness=f64:plain\n",
            "proof 4 rule=region_decl target=3 lo=0 hi=1000000 witness=f64:plain\n",
            "proof 5 rule=region_decl target=4 lo=0 hi=1000000 witness=i64:plain\n",
            "proof 6 rule=region_decl target=5 lo=0 hi=1000000 witness=f64:plain\n",
            "proof 7 rule=region_decl target=6 lo=0 hi=1000000 witness=i64:plain\n",
            "proof 8 rule=region_decl target=7 lo=0 hi=1000000 witness=i64:plain\n",
            "proof 9 rule=region_decl target=8 lo=0 hi=1000000 witness=f64:plain\n",
            "proof 10 rule=region_decl target=9 lo=0 hi=1000000 witness=i64:plain\n",
            "proof 11 rule=region_decl target=10 lo=0 hi=1000000 witness=i64:plain\n",
            "proof 12 rule=region_decl target=11 lo=0 hi=1000000 witness=f64:plain\n",
            "proof 13 rule=region_decl target=12 lo=0 hi=1000000 witness=f64:plain\n",
            "proof 14 rule=func_sig target=0 lo=0 hi=0 witness=i64\n",
            "proof 15 rule=func_sig target=1 lo=0 hi=0 witness=i64\n",
            "proof 16 rule=func_sig target=2 lo=0 hi=0 witness=i64\n",
            "proof 17 rule=func_region_effect func=0 slot=0 pre=leased post=leased\n",
            "proof 18 rule=func_region_effect func=0 slot=1 pre=leased post=leased\n",
            "proof 19 rule=func_region_effect func=0 slot=4 pre=owned post=owned\n",
            "proof 20 rule=func_region_effect func=0 slot=6 pre=owned post=owned\n",
            "proof 21 rule=func_region_effect func=0 slot=7 pre=owned post=owned\n",
            "proof 22 rule=func_region_effect func=0 slot=9 pre=owned post=owned\n",
            "proof 23 rule=func_region_effect func=0 slot=10 pre=owned post=owned\n",
            "proof 24 rule=func_region_effect func=1 slot=2 pre=leased post=leased\n",
            "proof 25 rule=func_region_effect func=1 slot=3 pre=leased post=leased\n",
            "proof 26 rule=func_region_effect func=1 slot=5 pre=owned post=owned\n",
            "proof 27 rule=func_region_effect func=1 slot=6 pre=owned post=owned\n",
            "proof 28 rule=func_region_effect func=1 slot=8 pre=owned post=owned\n",
            "proof 29 rule=func_region_effect func=1 slot=11 pre=owned post=owned\n",
            "proof 30 rule=func_region_effect func=1 slot=12 pre=owned post=owned\n",
            "```\n"
        ),
        source: STDLIB_GROUP_BY_RUL,
    },
    StdlibModuleInfo {
        name: "slab",
        uri: "rul://stdlib/slab",
        cap: "NONE (0x0)",
        summary: concat!(
            "# stdlib/slab (`cap NONE` / `0x0`, zero loops, `TaskSpawn` & `ET_DYN` safe)\n",
            "Generational fixed-stride record slab allocator (`GenHandle = (gen << 32) | slot`, `gen in 1..=0x7FFFFFFF`, `0 = NULL_HANDLE`, non-wrapping generation retirement at `0x7FFFFFFF`).\n",
            "Exported `lo=0` `Plain` regions:\n",
            "- `export region slab.meta 0` (`lo=0 hi=4194304 witness=i64:plain`)\n",
            "- `export region slab.data 1` (`lo=0 hi=268435456 witness=u8:plain`)\n",
            "Exported functions (all `owned->owned` on touched slots; compose directly with `.rul` `record` byte offsets such as `Lead.SIZE` and `Lead.amount_cents`):\n",
            "- `slab::init(stride_bytes: i64, init_slots: i64) -> i64` (`0` = ok, `-1` = invalid; touches `slab.meta`, `slab.data`)\n",
            "- `slab::alloc() -> i64` (`GenHandle` or `0` = `NULL_HANDLE`; touches `slab.meta`, `slab.data`)\n",
            "- `slab::free(handle: i64) -> i64` (`0` = ok, `-1` = null/stale/double-free; touches `slab.meta`)\n",
            "- `slab::offset(handle: i64) -> i64` (`slot * stride_bytes` or `-1` on stale/null; touches `slab.meta`)\n",
            "- `slab::live_count() -> i64` (touches `slab.meta`)\n",
            "- `slab::get_u8(handle: i64, field_off: i64) -> u8`, `slab::set_u8(handle: i64, field_off: i64, val: u8) -> i64`, ",
            "`slab::get_i64(handle: i64, field_off: i64) -> i64`, `slab::set_i64(handle: i64, field_off: i64, val: i64) -> i64` ",
            "(validate live `GenHandle` + stride bounds, trap `71` on stale/OOB; touch `slab.meta`, `slab.data`)\n\n",
            "## Caller Import Header Template (`.rul`)\n",
            "```rul\n",
            "cap NONE\n",
            "import region slab.meta 0\n",
            "import region slab.data 1\n",
            "import func slab::init 0\n",
            "import func slab::alloc 1\n",
            "import func slab::free 2\n",
            "import func slab::offset 3\n",
            "import func slab::live_count 4\n",
            "import func slab::get_u8 5\n",
            "import func slab::set_u8 6\n",
            "import func slab::get_i64 7\n",
            "import func slab::set_i64 8\n",
            "export func app::entry 9\n",
            "proof 1 rule=region_decl target=0 lo=0 hi=4194304 witness=i64:plain\n",
            "proof 2 rule=region_decl target=1 lo=0 hi=268435456 witness=u8:plain\n",
            "proof 3 rule=func_sig target=0 lo=2 hi=i64,i64 witness=i64\n",
            "proof 4 rule=func_sig target=1 lo=0 hi=0 witness=i64\n",
            "proof 5 rule=func_sig target=2 lo=1 hi=i64 witness=i64\n",
            "proof 6 rule=func_sig target=3 lo=1 hi=i64 witness=i64\n",
            "proof 7 rule=func_sig target=4 lo=0 hi=0 witness=i64\n",
            "proof 8 rule=func_sig target=5 lo=2 hi=i64,i64 witness=u8\n",
            "proof 9 rule=func_sig target=6 lo=3 hi=i64,i64,u8 witness=i64\n",
            "proof 10 rule=func_sig target=7 lo=2 hi=i64,i64 witness=i64\n",
            "proof 11 rule=func_sig target=8 lo=3 hi=i64,i64,i64 witness=i64\n",
            "proof 12 rule=func_sig target=9 lo=0 hi=0 witness=i64\n",
            "proof 13 rule=func_region_effect func=0 slot=0 pre=owned post=owned\n",
            "proof 14 rule=func_region_effect func=0 slot=1 pre=owned post=owned\n",
            "proof 15 rule=func_region_effect func=1 slot=0 pre=owned post=owned\n",
            "proof 16 rule=func_region_effect func=1 slot=1 pre=owned post=owned\n",
            "proof 17 rule=func_region_effect func=2 slot=0 pre=owned post=owned\n",
            "proof 18 rule=func_region_effect func=3 slot=0 pre=owned post=owned\n",
            "proof 19 rule=func_region_effect func=4 slot=0 pre=owned post=owned\n",
            "proof 20 rule=func_region_effect func=5 slot=0 pre=owned post=owned\n",
            "proof 21 rule=func_region_effect func=5 slot=1 pre=owned post=owned\n",
            "proof 22 rule=func_region_effect func=6 slot=0 pre=owned post=owned\n",
            "proof 23 rule=func_region_effect func=6 slot=1 pre=owned post=owned\n",
            "proof 24 rule=func_region_effect func=7 slot=0 pre=owned post=owned\n",
            "proof 25 rule=func_region_effect func=7 slot=1 pre=owned post=owned\n",
            "proof 26 rule=func_region_effect func=8 slot=0 pre=owned post=owned\n",
            "proof 27 rule=func_region_effect func=8 slot=1 pre=owned post=owned\n",
            "proof 28 rule=func_region_effect func=9 slot=0 pre=owned post=owned\n",
            "proof 29 rule=func_region_effect func=9 slot=1 pre=owned post=owned\n",
            "```\n"
        ),
        source: STDLIB_SLAB_RUL,
    },
    StdlibModuleInfo {
        name: "json_tape",
        uri: "rul://stdlib/json_tape",
        cap: "NONE (0x0)",
        summary: concat!(
            "# stdlib/json_tape (`cap NONE` / `0x0`, bounded `LoopBound`, `TaskSpawn` & `RLFX` safe)\n",
            "Flat 64-bit structural RFC 8259 JSON tape indexer (zero pointer trees, recursion-free explicit nesting stack `MAX_DEPTH=64`).\n",
            "Node kinds: `1=NULL`, `2=FALSE`, `3=TRUE`, `4=NUMBER`, `5=STRING`, `6=ARRAY`, `7=OBJECT`.\n",
            "Exported `lo=0` `Plain` regions:\n",
            "- `export region json.src 0` (`lo=0 hi=4194304 witness=u8:plain`)\n",
            "- `export region json.tape 1` (`lo=0 hi=4194304 witness=i64:plain`)\n",
            "- `export region json.stack 2` (`lo=0 hi=256 witness=i64:plain`)\n",
            "- `export region json.out 3` (`lo=0 hi=4194304 witness=u8:plain`)\n",
            "Exported functions (all `owned->owned` on touched slots):\n",
            "- `json::init() -> i64` (touches `json.src`, `json.tape`, `json.stack`, `json.out`)\n",
            "- `json::parse(src_len: i64) -> i64` (`node_count >= 1` or `< 0`; touches `json.src`, `json.tape`, `json.stack`)\n",
            "- `json::node_count()`, `json::node_kind(idx)`, `json::node_off(idx)`, `json::node_len(idx)`, `json::node_size(idx)`, `json::node_next(idx)`, `json::last_status()` (touch `json.tape`)\n",
            "- `json::obj_find_key(obj_idx, key_off, key_len) -> i64` (O(1) subtree skip, matches against `json.out`; touches `json.src`, `json.tape`, `json.out`)\n",
            "- `json::arr_get(arr_idx, nth) -> i64` (O(1) `node_next` jumps; touches `json.tape`)\n",
            "- `json::read_i64(idx) -> i64` (checked full `i64::MIN..=i64::MAX`, status in `json::last_status()`; touches `json.src`, `json.tape`)\n",
            "- `json::unescape_str(idx, dst_off) -> i64` (decodes escapes + UTF-16 surrogate pairs to UTF-8 in `json.out`, rejects lone surrogates `< 0`; touches `json.src`, `json.tape`, `json.out`)\n\n",
            "## Caller Import Header Template (`.rul`)\n",
            "```rul\n",
            "cap NONE\n",
            "import region json.src 0\n",
            "import region json.tape 1\n",
            "import region json.stack 2\n",
            "import region json.out 3\n",
            "import func json::init 0\n",
            "import func json::parse 1\n",
            "import func json::node_kind 2\n",
            "import func json::obj_find_key 3\n",
            "import func json::arr_get 4\n",
            "import func json::read_i64 5\n",
            "import func json::unescape_str 6\n",
            "export func app::entry 7\n",
            "proof 1 rule=region_decl target=0 lo=0 hi=4194304 witness=u8:plain\n",
            "proof 2 rule=region_decl target=1 lo=0 hi=4194304 witness=i64:plain\n",
            "proof 3 rule=region_decl target=2 lo=0 hi=256 witness=i64:plain\n",
            "proof 4 rule=region_decl target=3 lo=0 hi=4194304 witness=u8:plain\n",
            "proof 5 rule=func_sig target=0 lo=0 hi=0 witness=i64\n",
            "proof 6 rule=func_sig target=1 lo=1 hi=i64 witness=i64\n",
            "proof 7 rule=func_sig target=2 lo=1 hi=i64 witness=i64\n",
            "proof 8 rule=func_sig target=3 lo=3 hi=i64,i64,i64 witness=i64\n",
            "proof 9 rule=func_sig target=4 lo=2 hi=i64,i64 witness=i64\n",
            "proof 10 rule=func_sig target=5 lo=1 hi=i64 witness=i64\n",
            "proof 11 rule=func_sig target=6 lo=2 hi=i64,i64 witness=i64\n",
            "proof 12 rule=func_sig target=7 lo=0 hi=0 witness=i64\n",
            "proof 13 rule=func_region_effect func=0 slot=0 pre=owned post=owned\n",
            "proof 14 rule=func_region_effect func=0 slot=1 pre=owned post=owned\n",
            "proof 15 rule=func_region_effect func=0 slot=2 pre=owned post=owned\n",
            "proof 16 rule=func_region_effect func=0 slot=3 pre=owned post=owned\n",
            "proof 17 rule=func_region_effect func=1 slot=0 pre=owned post=owned\n",
            "proof 18 rule=func_region_effect func=1 slot=1 pre=owned post=owned\n",
            "proof 19 rule=func_region_effect func=1 slot=2 pre=owned post=owned\n",
            "proof 20 rule=func_region_effect func=2 slot=1 pre=owned post=owned\n",
            "proof 21 rule=func_region_effect func=3 slot=0 pre=owned post=owned\n",
            "proof 22 rule=func_region_effect func=3 slot=1 pre=owned post=owned\n",
            "proof 23 rule=func_region_effect func=3 slot=3 pre=owned post=owned\n",
            "proof 24 rule=func_region_effect func=4 slot=1 pre=owned post=owned\n",
            "proof 25 rule=func_region_effect func=5 slot=0 pre=owned post=owned\n",
            "proof 26 rule=func_region_effect func=5 slot=1 pre=owned post=owned\n",
            "proof 27 rule=func_region_effect func=6 slot=0 pre=owned post=owned\n",
            "proof 28 rule=func_region_effect func=6 slot=1 pre=owned post=owned\n",
            "proof 29 rule=func_region_effect func=6 slot=3 pre=owned post=owned\n",
            "proof 30 rule=func_region_effect func=7 slot=0 pre=owned post=owned\n",
            "proof 31 rule=func_region_effect func=7 slot=1 pre=owned post=owned\n",
            "proof 32 rule=func_region_effect func=7 slot=2 pre=owned post=owned\n",
            "proof 33 rule=func_region_effect func=7 slot=3 pre=owned post=owned\n",
            "```\n"
        ),
        source: STDLIB_JSON_TAPE_RUL,
    },
    StdlibModuleInfo {
        name: "http_client",
        uri: "rul://stdlib/http_client",
        cap: "NONE (0x0)",
        summary: concat!(
            "# stdlib/http_client (`cap NONE` / `0x0`, bounded `LoopBound`, `TaskSpawn` & `RLFX` safe)\n",
            "Zero-copy HTTP/1.1 client request serializer, WebSocket Upgrade handshake builder, and incremental streaming response + `Transfer-Encoding: chunked` state machine.\n",
            "Exported `lo=0` `Plain` regions:\n",
            "- `export region httpc.tx 0` (`lo=0 hi=68157440 witness=u8:plain`)\n",
            "- `export region httpc.rx 1` (`lo=0 hi=68157440 witness=u8:plain`)\n",
            "- `export region httpc.body 2` (`lo=0 hi=67108864 witness=u8:plain`)\n",
            "- `export region httpc.scratch 3` (`lo=0 hi=65536 witness=u8:plain`)\n",
            "- `export region httpc.meta 4` (`lo=0 hi=64 witness=i64:plain`)\n",
            "Exported functions (`span = (off << 32) | (len & 0xFFFFFFFF)` via `httpc::span`):\n",
            "- `httpc::init() -> i64`, `httpc::span(off, len) -> i64`, `httpc::set_max_body(limit) -> i64` (`1..=67108864`, default `64 MiB`)\n",
            "- `httpc::req_begin(method_code, path_span, host_span) -> i64` (`1=GET, 2=POST, 3=PUT, 4=DELETE, 5=HEAD`), `httpc::req_add_header(no, nl, vo, vl) -> i64`, `httpc::req_finish(bo, bl, keep_alive) -> i64`, `httpc::req_ws_upgrade(path_span, host_span, key_span) -> i64`\n",
            "- `httpc::resp_reset() -> i64`, `httpc::resp_parse(rx_len, is_head_req) -> i64` (`0=NEED_MORE`, `>0=consumed`, `<0=smuggling/syntax err`)\n",
            "- `httpc::resp_status()`, `httpc::resp_body_len()`, `httpc::resp_keep_alive()`, `httpc::resp_find_header(no, nl, dst_off) -> i64`\n\n",
            "## Caller Import Header Template (`.rul`)\n",
            "```rul\n",
            "cap NONE\n",
            "import region httpc.tx 0\n",
            "import region httpc.rx 1\n",
            "import region httpc.body 2\n",
            "import region httpc.scratch 3\n",
            "import region httpc.meta 4\n",
            "import func httpc::init 0\n",
            "import func httpc::span 1\n",
            "import func httpc::req_begin 2\n",
            "import func httpc::req_finish 3\n",
            "import func httpc::resp_reset 4\n",
            "import func httpc::resp_parse 5\n",
            "import func httpc::resp_status 6\n",
            "import func httpc::resp_body_len 7\n",
            "import func httpc::set_max_body 8\n",
            "export func app::entry 9\n",
            "proof 1 rule=region_decl target=0 lo=0 hi=68157440 witness=u8:plain\n",
            "proof 2 rule=region_decl target=1 lo=0 hi=68157440 witness=u8:plain\n",
            "proof 3 rule=region_decl target=2 lo=0 hi=67108864 witness=u8:plain\n",
            "proof 4 rule=region_decl target=3 lo=0 hi=65536 witness=u8:plain\n",
            "proof 5 rule=region_decl target=4 lo=0 hi=64 witness=i64:plain\n",
            "proof 6 rule=func_sig target=0 lo=0 hi=0 witness=i64\n",
            "proof 7 rule=func_sig target=1 lo=2 hi=i64,i64 witness=i64\n",
            "proof 8 rule=func_sig target=2 lo=3 hi=i64,i64,i64 witness=i64\n",
            "proof 9 rule=func_sig target=3 lo=3 hi=i64,i64,i64 witness=i64\n",
            "proof 10 rule=func_sig target=4 lo=0 hi=0 witness=i64\n",
            "proof 11 rule=func_sig target=5 lo=2 hi=i64,i64 witness=i64\n",
            "proof 12 rule=func_sig target=6 lo=0 hi=0 witness=i64\n",
            "proof 13 rule=func_sig target=7 lo=0 hi=0 witness=i64\n",
            "proof 14 rule=func_sig target=8 lo=1 hi=i64 witness=i64\n",
            "proof 15 rule=func_sig target=9 lo=0 hi=0 witness=i64\n",
            "proof 16 rule=func_region_effect func=0 slot=0 pre=owned post=owned\n",
            "proof 17 rule=func_region_effect func=0 slot=1 pre=owned post=owned\n",
            "proof 18 rule=func_region_effect func=0 slot=2 pre=owned post=owned\n",
            "proof 19 rule=func_region_effect func=0 slot=3 pre=owned post=owned\n",
            "proof 20 rule=func_region_effect func=0 slot=4 pre=owned post=owned\n",
            "proof 21 rule=func_region_effect func=1 slot=none pre=owned post=owned\n",
            "proof 22 rule=func_region_effect func=2 slot=0 pre=owned post=owned\n",
            "proof 23 rule=func_region_effect func=2 slot=3 pre=owned post=owned\n",
            "proof 24 rule=func_region_effect func=2 slot=4 pre=owned post=owned\n",
            "proof 25 rule=func_region_effect func=3 slot=0 pre=owned post=owned\n",
            "proof 26 rule=func_region_effect func=3 slot=2 pre=owned post=owned\n",
            "proof 27 rule=func_region_effect func=3 slot=4 pre=owned post=owned\n",
            "proof 28 rule=func_region_effect func=4 slot=4 pre=owned post=owned\n",
            "proof 29 rule=func_region_effect func=5 slot=1 pre=owned post=owned\n",
            "proof 30 rule=func_region_effect func=5 slot=2 pre=owned post=owned\n",
            "proof 31 rule=func_region_effect func=5 slot=4 pre=owned post=owned\n",
            "proof 32 rule=func_region_effect func=6 slot=4 pre=owned post=owned\n",
            "proof 33 rule=func_region_effect func=7 slot=4 pre=owned post=owned\n",
            "proof 34 rule=func_region_effect func=8 slot=4 pre=owned post=owned\n",
            "proof 35 rule=func_region_effect func=9 slot=0 pre=owned post=owned\n",
            "proof 36 rule=func_region_effect func=9 slot=1 pre=owned post=owned\n",
            "proof 37 rule=func_region_effect func=9 slot=2 pre=owned post=owned\n",
            "proof 38 rule=func_region_effect func=9 slot=3 pre=owned post=owned\n",
            "proof 39 rule=func_region_effect func=9 slot=4 pre=owned post=owned\n",
            "```\n"
        ),
        source: STDLIB_HTTP_CLIENT_RUL,
    },
    StdlibModuleInfo {
        name: "ws_frame",
        uri: "rul://stdlib/ws_frame",
        cap: "NONE (0x0)",
        summary: concat!(
            "# stdlib/ws_frame (`cap NONE` / `0x0`, bounded `LoopBound`, `TaskSpawn` & `RLFX` safe)\n",
            "RFC 6455 WebSocket frame encoder, streaming decoder, and 32-bit XOR payload masker/unmasker.\n",
            "Exported `lo=0` `Plain` regions:\n",
            "- `export region ws.rx 0` (`lo=0 hi=67108880 witness=u8:plain`)\n",
            "- `export region ws.tx 1` (`lo=0 hi=67108880 witness=u8:plain`)\n",
            "- `export region ws.payload 2` (`lo=0 hi=67108864 witness=u8:plain`)\n",
            "- `export region ws.meta 3` (`lo=0 hi=16 witness=i64:plain`)\n",
            "Exported functions (`hdr_flags = (fin << 7) | (mask_flag << 8) | (opcode & 0xF)`):\n",
            "- `ws::init() -> i64`, `ws::set_max_payload(limit) -> i64` (`1..=67108864`, default `64 MiB`)\n",
            "- `ws::encode_frame(hdr_flags, payload_off, payload_len, mask_key_u32) -> i64` (wire bytes in `ws.tx`)\n",
            "- `ws::decode_frame(rx_off, rx_len, require_unmasked) -> i64` (`0=NEED_MORE`, `>0=consumed`, `<0=RFC 6455 violation`; unmasked payload in `ws.payload`)\n",
            "- `ws::frame_fin()`, `ws::frame_opcode()`, `ws::frame_payload_len()`, `ws::frame_close_code()`\n\n",
            "## Caller Import Header Template (`.rul`)\n",
            "```rul\n",
            "cap NONE\n",
            "import region ws.rx 0\n",
            "import region ws.tx 1\n",
            "import region ws.payload 2\n",
            "import region ws.meta 3\n",
            "import func ws::init 0\n",
            "import func ws::encode_frame 1\n",
            "import func ws::decode_frame 2\n",
            "import func ws::frame_opcode 3\n",
            "import func ws::frame_payload_len 4\n",
            "import func ws::frame_close_code 5\n",
            "import func ws::set_max_payload 6\n",
            "export func app::entry 7\n",
            "proof 1 rule=region_decl target=0 lo=0 hi=67108880 witness=u8:plain\n",
            "proof 2 rule=region_decl target=1 lo=0 hi=67108880 witness=u8:plain\n",
            "proof 3 rule=region_decl target=2 lo=0 hi=67108864 witness=u8:plain\n",
            "proof 4 rule=region_decl target=3 lo=0 hi=16 witness=i64:plain\n",
            "proof 5 rule=func_sig target=0 lo=0 hi=0 witness=i64\n",
            "proof 6 rule=func_sig target=1 lo=4 hi=i64,i64,i64,i64 witness=i64\n",
            "proof 7 rule=func_sig target=2 lo=3 hi=i64,i64,i64 witness=i64\n",
            "proof 8 rule=func_sig target=3 lo=0 hi=0 witness=i64\n",
            "proof 9 rule=func_sig target=4 lo=0 hi=0 witness=i64\n",
            "proof 10 rule=func_sig target=5 lo=0 hi=0 witness=i64\n",
            "proof 11 rule=func_sig target=6 lo=1 hi=i64 witness=i64\n",
            "proof 12 rule=func_sig target=7 lo=0 hi=0 witness=i64\n",
            "proof 13 rule=func_region_effect func=0 slot=0 pre=owned post=owned\n",
            "proof 14 rule=func_region_effect func=0 slot=1 pre=owned post=owned\n",
            "proof 15 rule=func_region_effect func=0 slot=2 pre=owned post=owned\n",
            "proof 16 rule=func_region_effect func=0 slot=3 pre=owned post=owned\n",
            "proof 17 rule=func_region_effect func=1 slot=1 pre=owned post=owned\n",
            "proof 18 rule=func_region_effect func=1 slot=2 pre=owned post=owned\n",
            "proof 19 rule=func_region_effect func=1 slot=3 pre=owned post=owned\n",
            "proof 20 rule=func_region_effect func=2 slot=0 pre=owned post=owned\n",
            "proof 21 rule=func_region_effect func=2 slot=2 pre=owned post=owned\n",
            "proof 22 rule=func_region_effect func=2 slot=3 pre=owned post=owned\n",
            "proof 23 rule=func_region_effect func=3 slot=3 pre=owned post=owned\n",
            "proof 24 rule=func_region_effect func=4 slot=3 pre=owned post=owned\n",
            "proof 25 rule=func_region_effect func=5 slot=3 pre=owned post=owned\n",
            "proof 26 rule=func_region_effect func=6 slot=3 pre=owned post=owned\n",
            "proof 27 rule=func_region_effect func=7 slot=0 pre=owned post=owned\n",
            "proof 28 rule=func_region_effect func=7 slot=1 pre=owned post=owned\n",
            "proof 29 rule=func_region_effect func=7 slot=2 pre=owned post=owned\n",
            "proof 30 rule=func_region_effect func=7 slot=3 pre=owned post=owned\n",
            "```\n"
        ),
        source: STDLIB_WS_FRAME_RUL,
    },
    StdlibModuleInfo {
        name: "tls",
        uri: "rul://stdlib/tls",
        cap: "FFI|DIVERGE (0x408)",
        summary: concat!(
            "# stdlib/tls (`cap FFI|DIVERGE` / `0x408`, `RLFF` v2 `worker_safe=true`, OpenSSL 3 Memory BIOs)\n",
            "Cross-OS TLS 1.2/1.3 wrapper binding `BIO_*`/`ERR_*` to `libcrypto.so.3` and `TLS_*`/`SSL_*` to `libssl.so.3` (auto-mapped to `@rpath/lib{ssl,crypto}.3.dylib` on macOS and `lib{ssl,crypto}-3-x64.dll` on Windows).\n",
            "Exported `lo=0` `Plain` regions:\n",
            "- `export region tls.slots 0` (`lo=0 hi=256 witness=i64:plain`)\n",
            "- `export region tls.cipher 1` (`lo=0 hi=1048576 witness=u8:plain`)\n",
            "- `export region tls.plain 2` (`lo=0 hi=1048576 witness=u8:plain`)\n",
            "- `export region tls.str 3` (`lo=0 hi=8192 witness=u8:plain`)\n",
            "Exported functions:\n",
            "- `tls::init()`, `tls::ctx_client_new(verify_peer)`, `tls::ctx_load_ca_file(ctx_id, path_off, path_len)`, `tls::ctx_server_new_der(co, cl, ko, kl)`, `tls::ctx_server_new_pem(co, cl, ko, kl)`, `tls::ctx_free(ctx_id)`\n",
            "- `tls::session_new(ctx_id, is_server, host_off, host_len)` (configures SNI + `SSL_set1_host`), `tls::feed_ciphertext(sid, off, len)`, `tls::drain_ciphertext(sid, dst_off, max_len)`, `tls::handshake_step(sid)`, `tls::write_plain(sid, off, len)`, `tls::read_plain(sid, dst_off, max_len)`, `tls::shutdown(sid)`, `tls::session_free(sid)`\n\n",
            "## Caller Import Header Template (`.rul`)\n",
            "```rul\n",
            "cap FFI|DIVERGE\n",
            "import region tls.slots 0\n",
            "import region tls.cipher 1\n",
            "import region tls.plain 2\n",
            "import region tls.str 3\n",
            "import func tls::init 0\n",
            "import func tls::ctx_client_new 1\n",
            "import func tls::session_new 2\n",
            "import func tls::feed_ciphertext 3\n",
            "import func tls::drain_ciphertext 4\n",
            "import func tls::handshake_step 5\n",
            "import func tls::write_plain 6\n",
            "import func tls::read_plain 7\n",
            "import func tls::session_free 8\n",
            "export func app::entry 9\n",
            "proof 1 rule=region_decl target=0 lo=0 hi=256 witness=i64:plain\n",
            "proof 2 rule=region_decl target=1 lo=0 hi=1048576 witness=u8:plain\n",
            "proof 3 rule=region_decl target=2 lo=0 hi=1048576 witness=u8:plain\n",
            "proof 4 rule=region_decl target=3 lo=0 hi=8192 witness=u8:plain\n",
            "proof 5 rule=func_sig target=0 lo=0 hi=0 witness=i64\n",
            "proof 6 rule=func_sig target=1 lo=1 hi=i64 witness=i64\n",
            "proof 7 rule=func_sig target=2 lo=4 hi=i64,i64,i64,i64 witness=i64\n",
            "proof 8 rule=func_sig target=3 lo=3 hi=i64,i64,i64 witness=i64\n",
            "proof 9 rule=func_sig target=4 lo=3 hi=i64,i64,i64 witness=i64\n",
            "proof 10 rule=func_sig target=5 lo=1 hi=i64 witness=i64\n",
            "proof 11 rule=func_sig target=6 lo=3 hi=i64,i64,i64 witness=i64\n",
            "proof 12 rule=func_sig target=7 lo=3 hi=i64,i64,i64 witness=i64\n",
            "proof 13 rule=func_sig target=8 lo=1 hi=i64 witness=i64\n",
            "proof 14 rule=func_sig target=9 lo=0 hi=0 witness=i64\n",
            "proof 15 rule=func_region_effect func=0 slot=0 pre=owned post=owned\n",
            "proof 16 rule=func_region_effect func=0 slot=1 pre=owned post=owned\n",
            "proof 17 rule=func_region_effect func=0 slot=2 pre=owned post=owned\n",
            "proof 18 rule=func_region_effect func=0 slot=3 pre=owned post=owned\n",
            "proof 19 rule=func_region_effect func=1 slot=0 pre=owned post=owned\n",
            "proof 20 rule=func_region_effect func=2 slot=0 pre=owned post=owned\n",
            "proof 21 rule=func_region_effect func=2 slot=3 pre=owned post=owned\n",
            "proof 22 rule=func_region_effect func=3 slot=0 pre=owned post=owned\n",
            "proof 23 rule=func_region_effect func=3 slot=1 pre=owned post=owned\n",
            "proof 24 rule=func_region_effect func=4 slot=0 pre=owned post=owned\n",
            "proof 25 rule=func_region_effect func=4 slot=1 pre=owned post=owned\n",
            "proof 26 rule=func_region_effect func=5 slot=0 pre=owned post=owned\n",
            "proof 27 rule=func_region_effect func=6 slot=0 pre=owned post=owned\n",
            "proof 28 rule=func_region_effect func=6 slot=2 pre=owned post=owned\n",
            "proof 29 rule=func_region_effect func=7 slot=0 pre=owned post=owned\n",
            "proof 30 rule=func_region_effect func=7 slot=2 pre=owned post=owned\n",
            "proof 31 rule=func_region_effect func=8 slot=0 pre=owned post=owned\n",
            "proof 32 rule=func_region_effect func=9 slot=0 pre=owned post=owned\n",
            "proof 33 rule=func_region_effect func=9 slot=1 pre=owned post=owned\n",
            "proof 34 rule=func_region_effect func=9 slot=2 pre=owned post=owned\n",
            "proof 35 rule=func_region_effect func=9 slot=3 pre=owned post=owned\n",
            "```\n"
        ),
        source: STDLIB_TLS_RUL,
    },
    StdlibModuleInfo {
        name: "hex",
        uri: "rul://stdlib/hex",
        cap: "NONE (0x0)",
        summary: concat!(
            "# stdlib/hex (`cap NONE` / `0x0`, bounded `LoopBound`, `TaskSpawn` & `RLFX` safe)\n",
            "Zero-syscall RFC 4648 hexadecimal encoder (lowercase/uppercase) and strict decoder.\n",
            "Exported `lo=0` `Plain` regions:\n",
            "- `export region hex.in 0` (`lo=0 hi=67108864 witness=u8:plain`)\n",
            "- `export region hex.out 1` (`lo=0 hi=67108864 witness=u8:plain`, auto-grown via `RegionGrow`)\n",
            "Exported functions (all `owned->owned` on `hex.in`, `hex.out`):\n",
            "- `hex::init() -> i64`\n",
            "- `hex::encode(in_off, in_len, out_off) -> i64` (`2*in_len` or `<0`)\n",
            "- `hex::encode_upper(in_off, in_len, out_off) -> i64` (`2*in_len` or `<0`)\n",
            "- `hex::decode(in_off, in_len, out_off) -> i64` (`in_len/2` or `<0` on odd length, non-hex byte, or OOB)\n\n",
            "## Caller Import Header Template (`.rul`)\n",
            "```rul\n",
            "cap NONE\n",
            "import region hex.in 0\n",
            "import region hex.out 1\n",
            "import func hex::init 0\n",
            "import func hex::encode 1\n",
            "import func hex::encode_upper 2\n",
            "import func hex::decode 3\n",
            "export func app::entry 4\n",
            "proof 1 rule=region_decl target=0 lo=0 hi=67108864 witness=u8:plain\n",
            "proof 2 rule=region_decl target=1 lo=0 hi=67108864 witness=u8:plain\n",
            "proof 3 rule=func_sig target=0 lo=0 hi=0 witness=i64\n",
            "proof 4 rule=func_sig target=1 lo=3 hi=i64,i64,i64 witness=i64\n",
            "proof 5 rule=func_sig target=2 lo=3 hi=i64,i64,i64 witness=i64\n",
            "proof 6 rule=func_sig target=3 lo=3 hi=i64,i64,i64 witness=i64\n",
            "proof 7 rule=func_sig target=4 lo=0 hi=0 witness=i64\n",
            "proof 8 rule=func_region_effect func=0 slot=0 pre=owned post=owned\n",
            "proof 9 rule=func_region_effect func=0 slot=1 pre=owned post=owned\n",
            "proof 10 rule=func_region_effect func=1 slot=0 pre=owned post=owned\n",
            "proof 11 rule=func_region_effect func=1 slot=1 pre=owned post=owned\n",
            "proof 12 rule=func_region_effect func=2 slot=0 pre=owned post=owned\n",
            "proof 13 rule=func_region_effect func=2 slot=1 pre=owned post=owned\n",
            "proof 14 rule=func_region_effect func=3 slot=0 pre=owned post=owned\n",
            "proof 15 rule=func_region_effect func=3 slot=1 pre=owned post=owned\n",
            "proof 16 rule=func_region_effect func=4 slot=0 pre=owned post=owned\n",
            "proof 17 rule=func_region_effect func=4 slot=1 pre=owned post=owned\n",
            "```\n"
        ),
        source: STDLIB_HEX_RUL,
    },
    StdlibModuleInfo {
        name: "base64",
        uri: "rul://stdlib/base64",
        cap: "NONE (0x0)",
        summary: concat!(
            "# stdlib/base64 (`cap NONE` / `0x0`, bounded `LoopBound`, `TaskSpawn` & `RLFX` safe)\n",
            "Zero-syscall RFC 4648 standard Base64 (`+`/`/` with `=`) and URL-safe Base64URL (`-`/`_`, selectable padding, strict canonical bit & padding validation).\n",
            "Exported `lo=0` `Plain` regions:\n",
            "- `export region base64.in 0` (`lo=0 hi=67108864 witness=u8:plain`)\n",
            "- `export region base64.out 1` (`lo=0 hi=67108864 witness=u8:plain`, auto-grown via `RegionGrow`)\n",
            "Exported functions (all `owned->owned` on `base64.in`, `base64.out`):\n",
            "- `base64::init() -> i64`\n",
            "- `base64::encode(in_off, in_len, out_off) -> i64`\n",
            "- `base64::encode_url(in_off, in_len, out_off, pad) -> i64` (`pad != 0` emits `=`)\n",
            "- `base64::decode(in_off, in_len, out_off) -> i64` (standard `+`/`/`, strict padded)\n",
            "- `base64::decode_url(in_off, in_len, out_off) -> i64` (URL-safe `-`/`_`, padded or unpadded)\n\n",
            "## Caller Import Header Template (`.rul`)\n",
            "```rul\n",
            "cap NONE\n",
            "import region base64.in 0\n",
            "import region base64.out 1\n",
            "import func base64::init 0\n",
            "import func base64::encode 1\n",
            "import func base64::encode_url 2\n",
            "import func base64::decode 3\n",
            "import func base64::decode_url 4\n",
            "export func app::entry 5\n",
            "proof 1 rule=region_decl target=0 lo=0 hi=67108864 witness=u8:plain\n",
            "proof 2 rule=region_decl target=1 lo=0 hi=67108864 witness=u8:plain\n",
            "proof 3 rule=func_sig target=0 lo=0 hi=0 witness=i64\n",
            "proof 4 rule=func_sig target=1 lo=3 hi=i64,i64,i64 witness=i64\n",
            "proof 5 rule=func_sig target=2 lo=4 hi=i64,i64,i64,i64 witness=i64\n",
            "proof 6 rule=func_sig target=3 lo=3 hi=i64,i64,i64 witness=i64\n",
            "proof 7 rule=func_sig target=4 lo=3 hi=i64,i64,i64 witness=i64\n",
            "proof 8 rule=func_sig target=5 lo=0 hi=0 witness=i64\n",
            "proof 9 rule=func_region_effect func=0 slot=0 pre=owned post=owned\n",
            "proof 10 rule=func_region_effect func=0 slot=1 pre=owned post=owned\n",
            "proof 11 rule=func_region_effect func=1 slot=0 pre=owned post=owned\n",
            "proof 12 rule=func_region_effect func=1 slot=1 pre=owned post=owned\n",
            "proof 13 rule=func_region_effect func=2 slot=0 pre=owned post=owned\n",
            "proof 14 rule=func_region_effect func=2 slot=1 pre=owned post=owned\n",
            "proof 15 rule=func_region_effect func=3 slot=0 pre=owned post=owned\n",
            "proof 16 rule=func_region_effect func=3 slot=1 pre=owned post=owned\n",
            "proof 17 rule=func_region_effect func=4 slot=0 pre=owned post=owned\n",
            "proof 18 rule=func_region_effect func=4 slot=1 pre=owned post=owned\n",
            "proof 19 rule=func_region_effect func=5 slot=0 pre=owned post=owned\n",
            "proof 20 rule=func_region_effect func=5 slot=1 pre=owned post=owned\n",
            "```\n"
        ),
        source: STDLIB_BASE64_RUL,
    },
    StdlibModuleInfo {
        name: "sha256",
        uri: "rul://stdlib/sha256",
        cap: "NONE (0x0)",
        summary: concat!(
            "# stdlib/sha256 (`cap NONE` / `0x0`, bounded `LoopBound`, `TaskSpawn` & `RLFX` safe)\n",
            "Zero-syscall FIPS 180-4 SHA-256 and RFC 2104 / RFC 4231 HMAC-SHA256 in pure Rul.\n",
            "Exported `lo=0` `Plain` regions:\n",
            "- `export region sha256.msg 0` (`lo=0 hi=67108864 witness=u8:plain`)\n",
            "- `export region sha256.key 1` (`lo=0 hi=65536 witness=u8:plain`)\n",
            "- `export region sha256.out 2` (`lo=0 hi=4096 witness=u8:plain`)\n",
            "- `export region sha256.state 3` (`lo=0 hi=256 witness=i64:plain`)\n",
            "Exported functions:\n",
            "- `sha256::init() -> i64` (touches slots 0, 1, 2, 3)\n",
            "- `sha256::digest(msg_off, msg_len, out_off) -> 32` (touches slots 0, 2, 3)\n",
            "- `sha256::digest_hex(msg_off, msg_len, out_off) -> 64` (touches slots 0, 2, 3)\n",
            "- `sha256::hmac(key_off, key_len, msg_off, msg_len) -> 32` (writes `sha256.out[0..32]`; touches slots 0, 1, 2, 3)\n",
            "- `sha256::hmac_hex(key_off, key_len, msg_off, msg_len) -> 64` (writes `sha256.out[0..64]`; touches slots 0, 1, 2, 3)\n\n",
            "## Caller Import Header Template (`.rul`)\n",
            "```rul\n",
            "cap NONE\n",
            "import region sha256.msg 0\n",
            "import region sha256.key 1\n",
            "import region sha256.out 2\n",
            "import region sha256.state 3\n",
            "import func sha256::init 0\n",
            "import func sha256::digest 1\n",
            "import func sha256::digest_hex 2\n",
            "import func sha256::hmac 3\n",
            "import func sha256::hmac_hex 4\n",
            "export func app::entry 5\n",
            "proof 1 rule=region_decl target=0 lo=0 hi=67108864 witness=u8:plain\n",
            "proof 2 rule=region_decl target=1 lo=0 hi=65536 witness=u8:plain\n",
            "proof 3 rule=region_decl target=2 lo=0 hi=4096 witness=u8:plain\n",
            "proof 4 rule=region_decl target=3 lo=0 hi=256 witness=i64:plain\n",
            "proof 5 rule=func_sig target=0 lo=0 hi=0 witness=i64\n",
            "proof 6 rule=func_sig target=1 lo=3 hi=i64,i64,i64 witness=i64\n",
            "proof 7 rule=func_sig target=2 lo=3 hi=i64,i64,i64 witness=i64\n",
            "proof 8 rule=func_sig target=3 lo=4 hi=i64,i64,i64,i64 witness=i64\n",
            "proof 9 rule=func_sig target=4 lo=4 hi=i64,i64,i64,i64 witness=i64\n",
            "proof 10 rule=func_sig target=5 lo=0 hi=0 witness=i64\n",
            "proof 11 rule=func_region_effect func=0 slot=0 pre=owned post=owned\n",
            "proof 12 rule=func_region_effect func=0 slot=1 pre=owned post=owned\n",
            "proof 13 rule=func_region_effect func=0 slot=2 pre=owned post=owned\n",
            "proof 14 rule=func_region_effect func=0 slot=3 pre=owned post=owned\n",
            "proof 15 rule=func_region_effect func=1 slot=0 pre=owned post=owned\n",
            "proof 16 rule=func_region_effect func=1 slot=2 pre=owned post=owned\n",
            "proof 17 rule=func_region_effect func=1 slot=3 pre=owned post=owned\n",
            "proof 18 rule=func_region_effect func=2 slot=0 pre=owned post=owned\n",
            "proof 19 rule=func_region_effect func=2 slot=2 pre=owned post=owned\n",
            "proof 20 rule=func_region_effect func=2 slot=3 pre=owned post=owned\n",
            "proof 21 rule=func_region_effect func=3 slot=0 pre=owned post=owned\n",
            "proof 22 rule=func_region_effect func=3 slot=1 pre=owned post=owned\n",
            "proof 23 rule=func_region_effect func=3 slot=2 pre=owned post=owned\n",
            "proof 24 rule=func_region_effect func=3 slot=3 pre=owned post=owned\n",
            "proof 25 rule=func_region_effect func=4 slot=0 pre=owned post=owned\n",
            "proof 26 rule=func_region_effect func=4 slot=1 pre=owned post=owned\n",
            "proof 27 rule=func_region_effect func=4 slot=2 pre=owned post=owned\n",
            "proof 28 rule=func_region_effect func=4 slot=3 pre=owned post=owned\n",
            "proof 29 rule=func_region_effect func=5 slot=0 pre=owned post=owned\n",
            "proof 30 rule=func_region_effect func=5 slot=1 pre=owned post=owned\n",
            "proof 31 rule=func_region_effect func=5 slot=2 pre=owned post=owned\n",
            "proof 32 rule=func_region_effect func=5 slot=3 pre=owned post=owned\n",
            "```\n"
        ),
        source: STDLIB_SHA256_RUL,
    },
];

/// Looks up an embedded standard library module by short name (`vec`, `string`, `str_buf`, `hashmap`, `io`, `http`, `sqlite`, `sqlite_stmt`, `group_by`, `slab`, `json_tape`, `http_client`, `ws_frame`, `tls`, `hex`, `base64`, `sha256`).
#[must_use]
pub fn lookup_stdlib_module(name: &str) -> Option<&'static StdlibModuleInfo> {
    STDLIB_MODULES.iter().find(|m| m.name == name)
}

/// Returns the verbatim embedded `.rul` source for a built-in stdlib module name.
#[must_use]
pub fn stdlib_module_source(name: &str) -> Option<&'static str> {
    lookup_stdlib_module(name).map(|m| m.source)
}

/// Returns the MCP `resources/list` JSON result payload.
#[must_use]
pub fn resources_list_json() -> String {
    let mut out = String::with_capacity(2048);
    out.push_str(r#"{"resources":["#);
    out.push_str(
        r#"{"uri":"rul://spec/isa-card","name":"Rul v1.0/v1.1 ISA Reference Card","description":"Complete 105-opcode frozen v1.0 .rul grammar, all 14 ProofRuleKinds (including v1.1 FuncProofBase), const/record lowering, CapabilityMask flags, modular linking, x86_64/aarch64 targets, and worked examples.","mimeType":"text/markdown"},"#,
    );
    out.push_str(
        r#"{"uri":"rul://spec/diagnostics","name":"Rul RUL-E001..RUL-E093 Diagnostics Guide","description":"Structured JSON diagnostic code table and single-turn AI repair loop across format, assemble, verify, and link stages.","mimeType":"text/markdown"},"#,
    );
    out.push_str(
        r#"{"uri":"rul://stdlib/catalog","name":"Rul Standard Library Catalog","description":"Summary of all 17 embedded zero-new-opcode Rul stdlib modules (vec, string, str_buf, hashmap, io, http, sqlite, sqlite_stmt, group_by, slab, json_tape, http_client, ws_frame, tls, hex, base64, sha256), their capabilities, regions, and exported functions.","mimeType":"text/markdown"}"#,
    );
    for m in STDLIB_MODULES {
        let _ = write!(
            out,
            r#",{{"uri":"{}","name":"stdlib/{}.rul","description":"Embedded zero-new-opcode Rul stdlib module '{}' ({}).","mimeType":"text/plain"}}"#,
            m.uri,
            m.name,
            m.name,
            escape_json_string(m.cap)
        );
    }
    out.push_str(r#"]}"#);
    out
}

/// Returns the MCP `resources/templates/list` JSON result payload.
#[must_use]
pub const fn resource_templates_list_json() -> &'static str {
    concat!(
        r#"{"resourceTemplates":["#,
        r#"{"uriTemplate":"rul://stdlib/{module}","name":"Rul Standard Library Source","description":"Verbatim embedded .rul source for a built-in stdlib module: vec, string, str_buf, hashmap, io, http, sqlite, sqlite_stmt, group_by, slab, json_tape, http_client, ws_frame, tls, hex, base64, or sha256.","mimeType":"text/plain"}"#,
        r#"]}"#
    )
}

/// Reads an embedded MCP resource by URI, returning `(mime_type, text_content)`.
#[must_use]
pub fn read_resource(uri: &str) -> Option<(&'static str, &'static str)> {
    match uri {
        "rul://spec/isa-card" => Some(("text/markdown", RUL_ISA_CARD_V1)),
        "rul://spec/diagnostics" => Some(("text/markdown", DIAGNOSTICS_GUIDE_MD)),
        "rul://stdlib/catalog" => Some(("text/markdown", STDLIB_CATALOG_MD)),
        _ => STDLIB_MODULES
            .iter()
            .find(|m| m.uri == uri)
            .map(|m| ("text/plain", m.source)),
    }
}

/// Returns the MCP `prompts/list` JSON result payload.
#[must_use]
pub const fn prompts_list_json() -> &'static str {
    concat!(
        r#"{"prompts":["#,
        r#"{"name":"write_verified_rul_program","description":"Cold-start onboarding prompt bundling the complete Rul v1.0 105-opcode ISA Reference Card, Stdlib Catalog summary, and step-by-step verification/linking/differential-test workflow.","arguments":[{"name":"goal","description":"Optional program specification or task to implement in Rul (.rul)","required":false}]}"#,
        r#"]}"#
    )
}

/// Builds the MCP `prompts/get` JSON result object for a named prompt.
///
/// # Errors
/// Returns an error message if `name` is not a known prompt.
pub fn get_prompt_json(name: &str, goal: Option<&str>) -> Result<String, String> {
    if name != "write_verified_rul_program" {
        return Err(format!(
            "Unknown Rul MCP prompt '{name}' (available: 'write_verified_rul_program')"
        ));
    }

    let mut prompt_text =
        String::with_capacity(RUL_ISA_CARD_V1.len() + STDLIB_CATALOG_MD.len() + 1024);
    prompt_text
        .push_str("# Task: Write, Verify, and Differentially Test a Rul (`.rul` v1.0) Program\n\n");
    if let Some(g) = goal.filter(|s| !s.trim().is_empty()) {
        let _ = writeln!(prompt_text, "## User Goal\n\n{}\n", g.trim());
    }
    prompt_text.push_str(
        "## Required Agent Workflow\n\
1. Follow the frozen Rul `v1.0` `.rul` ISA Reference Card below strictly (forward SSA order, explicit `cap`, correct `proof` numbering).\n\
2. Verify your `.rul` with `rul_diagnose_and_repair_hint` or `rul_assemble_and_verify` (`rul_path` or `rul_source`, `mode: \"executable\"`, `\"module\"`, or `\"shared\"`, optional `output_rl_path` and `perf_hints: true`). If an error occurs, apply the returned `RUL-E*` `repair_hint`, `line_snippet`, and `example_fix`.\n\
3. If using built-in `stdlib` (`vec`, `string`, `str_buf`, `hashmap`, `io`, `http`, `sqlite`, `sqlite_stmt`, `group_by`, `slab`, `json_tape`, `http_client`, `ws_frame`, `tls`, `hex`, `base64`, `sha256`) or multiple modules (up to 256), copy the caller import header template from `rul_isa_reference(stdlib_module=...)` and link with `rul_link_modules` using `module_paths` and zero-token-copy `.rl` binary handoff (`stdlib` prepended automatically, `include_linked_rul: false`, `output_rl_path: \"/tmp/app.rl\"`).\n\
4. Audit and optimize verified programs in < 2 ms via `rul_lint_and_optimize` (`dup_const_pool`, `broken_branch_fusion`, `register_spill_pressure`, `scalar_byte_loop`, `compact_rul_format`; optional `output_rl_path` / `output_rul_path` with `emit_compact_rul: true`).\n\
5. Prove semantic equivalence (`Tier 0 == native ELF64 AOT`) by passing `rl_path: \"/tmp/app.rl\"` (or `rul_path` / `rl_hex` / `rul_source`) to `rul_test_differential` with realistic `stdin_utf8`/`stdin_hex`/`args` (or `sample_size` for columnar pipelines).\n\
6. Emit a standalone native binary (`x86_64`, `aarch64`, `aarch64-macos`, or `x86_64-windows`) directly from `rl_path` (or `rul_path` / `rl_hex` / `rul_source`) using `rul_compile_standalone`, and optionally inspect/trace/autotune `.rl` output with `rul_decompile_and_inspect`, `rul_trace`, or `rul_autotune_schedule`.\n\
7. If you discover a genuine Rul toolchain/stdlib defect or an application bug in the active project, draft a sanitized report with `rul_report_issue` (`action: \"preview\"`), present `target_repo`, `title`, `duplicate_issues`, and `markdown_body` to the user, and ONLY call `action: \"submit\"` with `user_confirmed: true` and the returned `confirm_token` after explicit user confirmation.\n\n",
    );
    prompt_text.push_str("---\n\n");
    prompt_text.push_str(RUL_ISA_CARD_V1);
    prompt_text.push_str("\n---\n\n");
    prompt_text.push_str(STDLIB_CATALOG_MD);

    let desc = "Structured cold-start prompt for authoring, verifying, linking, and differentially testing a Rul v1.0 program.";
    let escaped_text = escape_json_string(&prompt_text);
    Ok(format!(
        r#"{{"description":"{desc}","messages":[{{"role":"user","content":{{"type":"text","text":"{escaped_text}"}}}}]}}"#
    ))
}

/// Structured reference entry for each of the 105 frozen `v1.0` opcodes.
#[derive(Debug, Clone, Copy)]
struct OpcodeDoc {
    name: &'static str,
    byte_hex: &'static str,
    category: &'static str,
    cap: &'static str,
    syntax: &'static str,
    notes: &'static str,
}

const OPCODE_DOCS: &[OpcodeDoc] = &[
    OpcodeDoc { name: "ArenaInput", byte_hex: "0x01", category: "columnar", cap: "NONE", syntax: "ArenaInput f64x8 fg=1 pol=simd tok=read(<a>,<v>) a=<a> b=0", notes: "Load columnar f64 input arena." },
    OpcodeDoc { name: "ConstF64", byte_hex: "0x02", category: "columnar", cap: "NONE", syntax: "ConstF64 f64x1 const=<float>", notes: "64-bit IEEE-754 scalar constant (broadcasts to f64x8/f64x4)." },
    OpcodeDoc { name: "ArenaSlice", byte_hex: "0x03", category: "columnar", cap: "NONE", syntax: "ArenaSlice f64x8 proof=<k> tok=read(<a>,<v>) a=$col b=0", notes: "Zero-copy sub-slice verified by SliceBounds proof." },
    OpcodeDoc { name: "ArenaMutate", byte_hex: "0x04", category: "columnar", cap: "NONE", syntax: "ArenaMutate f64x8 tok=consume(<a>,<v>) a=<a> b=$val_col", notes: "In-place linear mutation of mut=true arena; advances version v -> v+1." },
    OpcodeDoc { name: "ConstI64", byte_hex: "0x05", category: "structured", cap: "NONE", syntax: "ConstI64 i64x1 const_i64=<int>", notes: "64-bit signed integer scalar constant." },
    OpcodeDoc { name: "LocalGet", byte_hex: "0x06", category: "structured", cap: "NONE", syntax: "LocalGet <lane> a=<slot_0_63> b=0", notes: "Read definitely-initialized scalar local slot (0..63)." },
    OpcodeDoc { name: "LocalSet", byte_hex: "0x07", category: "structured", cap: "NONE", syntax: "LocalSet <lane> a=<slot_0_63> b=$val", notes: "Write scalar local slot (0..63)." },
    OpcodeDoc { name: "ConstDataLen", byte_hex: "0x08", category: "ownership_dispatch", cap: "NONE", syntax: "ConstDataLen i64x1 a=<seg_id> b=0", notes: "Byte length of read-only Section 5a data seg." },
    OpcodeDoc { name: "ConstDataLoad", byte_hex: "0x09", category: "ownership_dispatch", cap: "NONE", syntax: "ConstDataLoad <u8x1|i64x1> [proof=<k>] a=<seg_id> b=$off", notes: "Load u8 or LE i64 from data seg (optional ConstDataInBounds proof)." },
    OpcodeDoc { name: "Add", byte_hex: "0x10", category: "columnar/structured", cap: "NONE", syntax: "Add <lane> a=$x b=$y", notes: "Addition on f64x8/f64x4/f64x1/i64x1/u8x1 (wrapping on ints)." },
    OpcodeDoc { name: "Sub", byte_hex: "0x11", category: "columnar/structured", cap: "NONE", syntax: "Sub <lane> a=$x b=$y", notes: "Subtraction on f64x8/f64x4/f64x1/i64x1/u8x1." },
    OpcodeDoc { name: "Mul", byte_hex: "0x12", category: "columnar/structured", cap: "NONE", syntax: "Mul <lane> a=$x b=$y", notes: "Multiplication on f64x8/f64x4/f64x1/i64x1/u8x1." },
    OpcodeDoc { name: "Div", byte_hex: "0x13", category: "columnar/structured", cap: "NONE", syntax: "Div <lane> a=$x b=$y", notes: "IEEE-754 f64 division, or checked i64/u8 division (traps exit 72 on /0 or MIN/-1)." },
    OpcodeDoc { name: "CmpGt", byte_hex: "0x14", category: "columnar/structured", cap: "NONE", syntax: "CmpGt <maskx8|maskx4|maskx1> a=$x b=$y", notes: "Greater-than comparison yielding boolean mask." },
    OpcodeDoc { name: "SelectZero", byte_hex: "0x15", category: "columnar", cap: "NONE", syntax: "SelectZero <f64x8|f64x4> a=$mask b=$vals", notes: "Branchless predicated selection: mask ? vals : 0.0." },
    OpcodeDoc { name: "Min", byte_hex: "0x16", category: "columnar/structured", cap: "NONE", syntax: "Min <f64x8|f64x4|f64x1> a=$x b=$y", notes: "Elementwise or scalar IEEE-754 f64 minimum (f64 lanes only)." },
    OpcodeDoc { name: "Max", byte_hex: "0x17", category: "columnar/structured", cap: "NONE", syntax: "Max <f64x8|f64x4|f64x1> a=$x b=$y", notes: "Elementwise or scalar IEEE-754 f64 maximum (f64 lanes only)." },
    OpcodeDoc { name: "CmpLt", byte_hex: "0x18", category: "columnar/structured", cap: "NONE", syntax: "CmpLt <maskx8|maskx4|maskx1> a=$x b=$y", notes: "Signed/float less-than comparison yielding boolean mask." },
    OpcodeDoc { name: "CmpEq", byte_hex: "0x19", category: "columnar/structured", cap: "NONE", syntax: "CmpEq <maskx8|maskx4|maskx1> a=$x b=$y", notes: "Equality comparison yielding boolean mask." },
    OpcodeDoc { name: "Abs", byte_hex: "0x1A", category: "columnar/structured", cap: "NONE", syntax: "Abs <f64x8|f64x4|f64x1> a=$x b=0", notes: "IEEE-754 absolute value." },
    OpcodeDoc { name: "Sqrt", byte_hex: "0x1B", category: "columnar/structured", cap: "NONE", syntax: "Sqrt <f64x8|f64x4|f64x1> a=$x b=0", notes: "IEEE-754 square root." },
    OpcodeDoc { name: "Floor", byte_hex: "0x1C", category: "columnar/structured", cap: "NONE", syntax: "Floor <f64x8|f64x4|f64x1> a=$x b=0", notes: "Round toward -inf." },
    OpcodeDoc { name: "Ceil", byte_hex: "0x1D", category: "columnar/structured", cap: "NONE", syntax: "Ceil <f64x8|f64x4|f64x1> a=$x b=0", notes: "Round toward +inf." },
    OpcodeDoc { name: "Ln", byte_hex: "0x1E", category: "columnar/structured", cap: "NONE", syntax: "Ln <f64x8|f64x4|f64x1> a=$x b=0", notes: "Natural logarithm ln(x)." },
    OpcodeDoc { name: "Exp", byte_hex: "0x1F", category: "columnar/structured", cap: "NONE", syntax: "Exp <f64x8|f64x4|f64x1> a=$x b=0", notes: "Natural exponential exp(x)." },
    OpcodeDoc { name: "FilterCompact", byte_hex: "0x20", category: "columnar", cap: "NONE", syntax: "FilterCompact f64x8 a=$mask b=$vals", notes: "Stream compaction retaining elements where $mask is true." },
    OpcodeDoc { name: "ReduceSum", byte_hex: "0x21", category: "columnar", cap: "NONE", syntax: "ReduceSum f64x1 a=$col b=0", notes: "Canonical left-paired 8-lane horizontal sum reduction to f64 scalar." },
    OpcodeDoc { name: "ReduceMax", byte_hex: "0x22", category: "columnar", cap: "NONE", syntax: "ReduceMax f64x1 a=$col b=0", notes: "Horizontal maximum reduction to f64 scalar." },
    OpcodeDoc { name: "Gather", byte_hex: "0x23", category: "columnar", cap: "NONE", syntax: "Gather f64x8 proof=<gather_proof> a=$target b=$indices", notes: "Indirect indexed gather target[indices[i]] certified by GatherIndexInBounds (traps exit 71 if OOB)." },
    OpcodeDoc { name: "ReduceMin", byte_hex: "0x24", category: "columnar", cap: "NONE", syntax: "ReduceMin f64x1 a=$col b=0", notes: "Horizontal minimum reduction to f64 scalar." },
    OpcodeDoc { name: "MaskAnd", byte_hex: "0x25", category: "columnar/structured", cap: "NONE", syntax: "MaskAnd <maskx8|maskx4|maskx1> a=$m1 b=$m2", notes: "Boolean mask logical AND." },
    OpcodeDoc { name: "MaskOr", byte_hex: "0x26", category: "columnar/structured", cap: "NONE", syntax: "MaskOr <maskx8|maskx4|maskx1> a=$m1 b=$m2", notes: "Boolean mask logical OR." },
    OpcodeDoc { name: "Fma", byte_hex: "0x27", category: "columnar/structured", cap: "NONE", syntax: "Fma <f64x8|f64x4|f64x1> a=$x b=$y c=$z", notes: "Single-rounding IEEE-754 fused multiply-add: x * y + z." },
    OpcodeDoc { name: "MaskNot", byte_hex: "0x28", category: "structured", cap: "NONE", syntax: "MaskNot maskx1 a=$m b=0", notes: "Scalar boolean mask negation (!m)." },
    OpcodeDoc { name: "Cast", byte_hex: "0x29", category: "structured", cap: "NONE", syntax: "Cast <dst_lane> a=$src b=0", notes: "Explicit scalar primitive cast (f64->i64/u8 out-of-range traps exit 73)." },
    OpcodeDoc { name: "BitAnd", byte_hex: "0x2A", category: "structured", cap: "NONE", syntax: "BitAnd <i64x1|u8x1> a=$x b=$y", notes: "Scalar integer bitwise AND." },
    OpcodeDoc { name: "BitOr", byte_hex: "0x2B", category: "structured", cap: "NONE", syntax: "BitOr <i64x1|u8x1> a=$x b=$y", notes: "Scalar integer bitwise OR." },
    OpcodeDoc { name: "BitXor", byte_hex: "0x2C", category: "structured", cap: "NONE", syntax: "BitXor <i64x1|u8x1> a=$x b=$y", notes: "Scalar integer bitwise XOR." },
    OpcodeDoc { name: "Shl", byte_hex: "0x2D", category: "structured", cap: "NONE", syntax: "Shl <i64x1|u8x1> a=$x b=$amt", notes: "Scalar integer shift left (i64 masked & 63; u8 masked & 7)." },
    OpcodeDoc { name: "ShrU", byte_hex: "0x2E", category: "structured", cap: "NONE", syntax: "ShrU <i64x1|u8x1> a=$x b=$amt", notes: "Scalar integer logical (unsigned) shift right." },
    OpcodeDoc { name: "Rem", byte_hex: "0x2F", category: "structured", cap: "NONE", syntax: "Rem <i64x1|u8x1> a=$x b=$y", notes: "Checked integer remainder (traps exit 72 on %0 or MIN%-1)." },
    OpcodeDoc { name: "RingEnqueue", byte_hex: "0x30", category: "columnar", cap: "NET_RING", syntax: "RingEnqueue f64x1 a=$scalar b=0", notes: "Enqueue scalar/column output to a hardware NIC ring (requires cap NET_RING)." },
    OpcodeDoc { name: "ShrS", byte_hex: "0x38", category: "structured", cap: "NONE", syntax: "ShrS i64x1 a=$x b=$amt", notes: "Scalar signed (arithmetic) shift right on i64 (count & 63)." },
    OpcodeDoc { name: "CmpLtU", byte_hex: "0x39", category: "structured", cap: "NONE", syntax: "CmpLtU maskx1 a=$x b=$y", notes: "Unsigned less-than comparison on i64x1 yielding maskx1." },
    OpcodeDoc { name: "AssertContract", byte_hex: "0x40", category: "columnar", cap: "NONE", syntax: "AssertContract f64x1 a=$scalar b=0", notes: "Asserts finite non-NaN scalar output." },
    OpcodeDoc { name: "Block", byte_hex: "0x50", category: "structured", cap: "NONE", syntax: "Block i64x1 [proof=<block_sig>] a=0 b=0", notes: "Structured forward-exit block header." },
    OpcodeDoc { name: "Loop", byte_hex: "0x51", category: "structured", cap: "NONE (or DIVERGE)", syntax: "Loop i64x1 proof=<loop_bound_or_0> a=0 b=0", notes: "Backward-branch loop header; requires LoopBound proof unless cap DIVERGE." },
    OpcodeDoc { name: "If", byte_hex: "0x52", category: "structured", cap: "NONE", syntax: "If i64x1 [proof=<block_sig>] a=$mask b=0", notes: "Structured conditional block header." },
    OpcodeDoc { name: "Else", byte_hex: "0x53", category: "structured", cap: "NONE", syntax: "Else i64x1 a=<0|$res> b=<0|1>", notes: "Alternate branch delimiter inside If..End." },
    OpcodeDoc { name: "End", byte_hex: "0x54", category: "structured", cap: "NONE", syntax: "End <lane> a=<0|$res> b=<0|1>", notes: "Terminates innermost Block, Loop, If, or Func scope." },
    OpcodeDoc { name: "Br", byte_hex: "0x55", category: "structured", cap: "NONE", syntax: "Br i64x1 a=<rel_depth> b=0", notes: "Unconditional relative structured branch (0 = innermost)." },
    OpcodeDoc { name: "BrIf", byte_hex: "0x56", category: "structured", cap: "NONE", syntax: "BrIf i64x1 a=$mask b=<rel_depth>", notes: "Conditional relative structured branch." },
    OpcodeDoc { name: "Func", byte_hex: "0x57", category: "structured", cap: "NONE", syntax: "Func <ret_lane> a=<func_id> b=0", notes: "Function scope header matching a FuncSig proof." },
    OpcodeDoc { name: "Return", byte_hex: "0x58", category: "structured", cap: "NONE", syntax: "Return <ret_lane> a=<$val|0> b=0", notes: "Return from enclosing Func (a=0 for void)." },
    OpcodeDoc { name: "Call", byte_hex: "0x59", category: "structured", cap: "NONE", syntax: "Call <ret_lane> a=<func_id> b=<$a0|none> c=<$a1|none>", notes: "Direct function call (precede with CallArg for 3-4 args)." },
    OpcodeDoc { name: "CallArg", byte_hex: "0x5A", category: "structured/syscalls/ffi", cap: "NONE", syntax: "CallArg i64x1 [proof=1] a=$x b=$y [c=$z] [d=$w]", notes: "Extra argument prefix immediately before Call, CallIndirect, TaskSpawn, multi-arg Sys*, or FfiCall (proof=1 mandatory for FfiCall)." },
    OpcodeDoc { name: "BrTable", byte_hex: "0x5B", category: "ownership_dispatch", cap: "NONE", syntax: "BrTable i64x1 a=$sel b=<br_table_id>", notes: "Dense multi-way switch over nested Blocks using br_table <id>." },
    OpcodeDoc { name: "CallIndirect", byte_hex: "0x5C", category: "ownership_dispatch", cap: "NONE", syntax: "CallIndirect <ret_lane> table=<tid> idx=$idx b=<$a0|none> c=<$a1|none>", notes: "Typed bounds-checked indirect call (traps exit 76 if OOB)." },
    OpcodeDoc { name: "RegionNew", byte_hex: "0x60", category: "structured", cap: "NONE", syntax: "RegionNew <elem_lane> a=<slot> b=$len", notes: "Reset region slot to $len zeroed elements (Moved|Owned -> Owned)." },
    OpcodeDoc { name: "RegionGrow", byte_hex: "0x61", category: "structured", cap: "NONE", syntax: "RegionGrow i64x1 a=<slot> b=$delta", notes: "Append $delta zeroed elements; returns new length (i64x1)." },
    OpcodeDoc { name: "RegionLen", byte_hex: "0x62", category: "structured", cap: "NONE", syntax: "RegionLen i64x1 a=<slot> b=0", notes: "Current element count of region slot." },
    OpcodeDoc { name: "RegionLoad", byte_hex: "0x63", category: "structured", cap: "NONE", syntax: "RegionLoad <elem_lane> [proof=<idx_proof>] a=<slot> b=$idx", notes: "Load one element from region (traps exit 71 if OOB unless proven)." },
    OpcodeDoc { name: "RegionStore", byte_hex: "0x64", category: "structured", cap: "NONE", syntax: "RegionStore <elem_lane> [proof=<idx_proof>] a=<slot> b=$idx c=$val", notes: "Store one element into Owned region (traps exit 71 if OOB unless proven)." },
    OpcodeDoc { name: "RegionFree", byte_hex: "0x65", category: "structured", cap: "NONE", syntax: "RegionFree <elem_lane> a=<slot> b=0", notes: "Unmap min_len==0 region and reset length to 0 (remains Owned)." },
    OpcodeDoc { name: "RegionLease", byte_hex: "0x66", category: "ownership_dispatch", cap: "NONE", syntax: "RegionLease <lane> a=<slot> b=0", notes: "Begin compile-time read lease (Owned -> Leased; zero runtime cost)." },
    OpcodeDoc { name: "RegionEndLease", byte_hex: "0x67", category: "ownership_dispatch", cap: "NONE", syntax: "RegionEndLease <lane> a=<slot> b=0", notes: "End compile-time read lease (Leased -> Owned; zero runtime cost)." },
    OpcodeDoc { name: "RegionMove", byte_hex: "0x68", category: "ownership_dispatch", cap: "NONE", syntax: "RegionMove <lane> a=<src_slot> b=<dst_slot>", notes: "Move region ownership (src Owned->Moved, dst Moved->Owned; Plain, dst min_len==0)." },
    OpcodeDoc { name: "RegionDrop", byte_hex: "0x69", category: "ownership_dispatch", cap: "NONE", syntax: "RegionDrop <lane> a=<slot> b=0", notes: "Unmap and mark Plain min_len==0 region as Moved (Owned -> Moved)." },
    OpcodeDoc { name: "RegionColumn", byte_hex: "0x6A", category: "syscalls_net/columnar", cap: "NONE", syntax: "RegionColumn <f64x4|f64x8|maskx4|maskx8> fg=1 pol=simd a=<slot> b=<$len|none>", notes: "Zero-copy SIMD columnar view over F64/BoolMask region inside Columnar Kernel Func." },
    OpcodeDoc { name: "RegionColumnStore", byte_hex: "0x6B", category: "syscalls_net/columnar", cap: "NONE", syntax: "RegionColumnStore <f64x4|f64x8|maskx4|maskx8> fg=1 pol=simd a=<slot> b=<$len|none> c=$vec", notes: "In-place SIMD write to Owned F64/BoolMask region inside Columnar Kernel Func." },
    OpcodeDoc { name: "SysArgc", byte_hex: "0x70", category: "syscalls_net", cap: "STDIO", syntax: "SysArgc i64x1 a=0 b=0", notes: "User CLI argument count (argc - 1 >= 0)." },
    OpcodeDoc { name: "SysArgv", byte_hex: "0x71", category: "syscalls_net", cap: "STDIO", syntax: "SysArgv i64x1 a=$idx b=<dst_slot> c=$off d=$max_len", notes: "Copy user arg idx into Owned U8 region; returns copied len or -errno." },
    OpcodeDoc { name: "SysOpenAt", byte_hex: "0x72", category: "syscalls_net", cap: "FS_READ or FS_WRITE", syntax: "CallArg a=$off b=$len c=$flags d=$mode ; SysOpenAt i64x1 a=$dirfd b=<path_slot>", notes: "Open file/dir relative to dirfd (-100 = AT_FDCWD); returns VFD >= 3 or -errno." },
    OpcodeDoc { name: "SysRead", byte_hex: "0x73", category: "syscalls_net", cap: "STDIO|FS_READ|NET", syntax: "SysRead i64x1 a=$fd b=<dst_slot> c=$off d=$len", notes: "Read bytes from VFD into Owned U8 region." },
    OpcodeDoc { name: "SysWrite", byte_hex: "0x74", category: "syscalls_net", cap: "STDIO|FS_WRITE|NET", syntax: "SysWrite i64x1 a=$fd b=<src_slot> c=$off d=$len", notes: "Write bytes from Owned/Leased U8 region to VFD." },
    OpcodeDoc { name: "SysClose", byte_hex: "0x75", category: "syscalls_net", cap: "FS_READ|FS_WRITE|NET", syntax: "SysClose i64x1 a=$fd b=0", notes: "Close VFD >= 3." },
    OpcodeDoc { name: "SysStat", byte_hex: "0x76", category: "syscalls_net", cap: "FS_READ", syntax: "CallArg a=$po b=$pl c=$flags ; SysStat i64x1 a=$fd b=<path_slot|none> c=<out_i64_slot> d=$off", notes: "Stat FD or path writing 8 i64 fields ([0]=size, [1]=mode, ...)." },
    OpcodeDoc { name: "SysClockGettime", byte_hex: "0x77", category: "syscalls_net", cap: "CLOCK", syntax: "SysClockGettime i64x1 a=$clock_id b=0", notes: "OS clock in ns (0=REALTIME, 1=MONOTONIC)." },
    OpcodeDoc { name: "SysExit", byte_hex: "0x78", category: "syscalls_net", cap: "STDIO", syntax: "SysExit i64x1 a=$code b=0", notes: "Terminate process immediately with exit code clamped 0..=63." },
    OpcodeDoc { name: "SysSocket", byte_hex: "0x79", category: "syscalls_net", cap: "NET", syntax: "SysSocket i64x1 a=$domain b=$type c=$flags", notes: "Create TCP/UDP IPv4/IPv6 socket VFD (AF_INET=2, SOCK_STREAM=1, SOCK_DGRAM=2)." },
    OpcodeDoc { name: "SysSetsockopt", byte_hex: "0x7A", category: "syscalls_net", cap: "NET", syntax: "SysSetsockopt i64x1 a=$fd b=$opt c=$val", notes: "Set socket option (1=SO_REUSEADDR, 2=TCP_NODELAY, 3=SO_REUSEPORT)." },
    OpcodeDoc { name: "SysBind", byte_hex: "0x7B", category: "syscalls_net", cap: "NET", syntax: "SysBind i64x1 a=$fd b=<addr_slot> c=$off d=$len", notes: "Bind socket to sockaddr_in (16B) or sockaddr_in6 (28B)." },
    OpcodeDoc { name: "SysListen", byte_hex: "0x7C", category: "syscalls_net", cap: "NET", syntax: "SysListen i64x1 a=$fd b=$backlog", notes: "Mark TCP socket passive listening." },
    OpcodeDoc { name: "SysAccept", byte_hex: "0x7D", category: "syscalls_net", cap: "NET", syntax: "SysAccept i64x1 a=$fd b=<addr_slot|none> c=<$off|none> d=$flags", notes: "Accept pending TCP connection; returns client VFD or -errno." },
    OpcodeDoc { name: "SysConnect", byte_hex: "0x7E", category: "syscalls_net", cap: "NET", syntax: "SysConnect i64x1 a=$fd b=<addr_slot> c=$off d=$len", notes: "Connect socket to remote sockaddr." },
    OpcodeDoc { name: "SysGetsockname", byte_hex: "0x7F", category: "syscalls_net", cap: "NET", syntax: "SysGetsockname i64x1 a=$fd b=<addr_slot> c=$off d=$max_len", notes: "Query local bound address (16B/28B) into Owned U8 region." },
    OpcodeDoc { name: "SysSendTo", byte_hex: "0x80", category: "syscalls_net", cap: "NET", syntax: "CallArg a=<addr_slot|none> b=<$ao|none> c=<$al|none> ; SysSendTo i64x1 a=$fd b=<buf_slot> c=$bo d=$bl", notes: "Send bytes on socket with optional peer sockaddr." },
    OpcodeDoc { name: "SysRecvFrom", byte_hex: "0x81", category: "syscalls_net", cap: "NET", syntax: "CallArg a=<addr_slot|none> b=<$ao|none> c=<$am|none> ; SysRecvFrom i64x1 a=$fd b=<buf_slot> c=$bo d=$bl", notes: "Receive bytes on socket with optional peer sockaddr." },
    OpcodeDoc { name: "SysEpollCreate", byte_hex: "0x82", category: "syscalls_net", cap: "NET", syntax: "SysEpollCreate i64x1 a=$flags b=0", notes: "Create epoll VFD." },
    OpcodeDoc { name: "SysEpollCtl", byte_hex: "0x83", category: "syscalls_net", cap: "NET", syntax: "CallArg a=$events b=$token ; SysEpollCtl i64x1 a=$epfd b=$op c=$fd", notes: "Add/Del/Mod (1/2/3) VFD watch on epoll instance." },
    OpcodeDoc { name: "SysEpollWait", byte_hex: "0x84", category: "syscalls_net", cap: "NET", syntax: "CallArg a=$max_ev b=$timeout_ms ; SysEpollWait i64x1 a=$epfd b=<out_i64_slot> c=$off", notes: "Wait for ready events; writes [events, token] i64 pairs." },
    OpcodeDoc { name: "ChanSend", byte_hex: "0x85", category: "tasks_ffi", cap: "TASK|DIVERGE", syntax: "ChanSend i64x1 a=<chan_slot> b=<$val_i64|src_region_slot>", notes: "Blocking MPMC channel send (0=ok, -32=EPIPE; region Owned->Moved)." },
    OpcodeDoc { name: "ChanTrySend", byte_hex: "0x86", category: "tasks_ffi", cap: "TASK", syntax: "ChanTrySend i64x1 a=<chan_slot> b=<$val_i64|src_region_slot>", notes: "Non-blocking MPMC channel try-send (0=ok, -11=EAGAIN, -32=EPIPE)." },
    OpcodeDoc { name: "ChanRecv", byte_hex: "0x87", category: "tasks_ffi", cap: "TASK|DIVERGE", syntax: "ChanRecv i64x1 a=<chan_slot> b=<0|dst_region_slot>", notes: "Blocking MPMC channel receive (1=got, 0=closed; region Moved->Owned)." },
    OpcodeDoc { name: "ChanTryRecv", byte_hex: "0x88", category: "tasks_ffi", cap: "TASK", syntax: "ChanTryRecv i64x1 a=<chan_slot> b=<0|dst_region_slot>", notes: "Non-blocking MPMC channel try-receive (1=got, 0=closed, -11=EAGAIN)." },
    OpcodeDoc { name: "ChanRecvVal", byte_hex: "0x89", category: "tasks_ffi", cap: "TASK", syntax: "ChanRecvVal i64x1 a=0 b=0", notes: "Read thread-private last dequeued scalar i64 channel value." },
    OpcodeDoc { name: "ChanClose", byte_hex: "0x8A", category: "tasks_ffi", cap: "TASK", syntax: "ChanClose i64x1 a=<chan_slot> b=0", notes: "Idempotently close channel and wake blocked waiters." },
    OpcodeDoc { name: "SysEventfd", byte_hex: "0x8B", category: "syscalls_net", cap: "NET", syntax: "SysEventfd i64x1 a=$initval b=$flags", notes: "Create Linux eventfd2 VFD (EFD_NONBLOCK=2048, EFD_CLOEXEC=524288)." },
    OpcodeDoc { name: "ChanBindEventfd", byte_hex: "0x8C", category: "tasks_ffi", cap: "TASK|NET", syntax: "ChanBindEventfd i64x1 a=<chan_slot> b=$evfd", notes: "Bind/unbind (-1) eventfd VFD to channel so ChanSend/ChanClose wakes SysEpollWait." },
    OpcodeDoc { name: "TaskSpawn", byte_hex: "0x8D", category: "tasks_ffi", cap: "TASK|DIVERGE", syntax: "TaskSpawn i64x1 a=<worker_fid> b=<$a0|none> c=<$a1|none>", notes: "Spawn share-nothing 1:1 OS worker thread (precede with CallArg for 3-4 args; uses pthread TLS when CAP_FFI or ET_DYN .so is active; workers may call worker_safe=true FFI imports)." },
    OpcodeDoc { name: "TaskJoin", byte_hex: "0x8E", category: "tasks_ffi", cap: "TASK|DIVERGE", syntax: "TaskJoin i64x1 a=$handle b=0", notes: "Join spawned worker thread and return its i64 result (0 for void)." },
    OpcodeDoc { name: "TaskSelf", byte_hex: "0x8F", category: "tasks_ffi", cap: "TASK", syntax: "TaskSelf i64x1 a=0 b=0", notes: "Current task handle (0 on main thread, > 0 on worker)." },
    OpcodeDoc { name: "SysCpuCount", byte_hex: "0x90", category: "tasks_ffi", cap: "TASK", syntax: "SysCpuCount i64x1 a=0 b=0", notes: "Available hardware CPU thread count (>= 1)." },
    OpcodeDoc { name: "FfiBuf", byte_hex: "0x91", category: "tasks_ffi", cap: "FFI", syntax: "FfiBuf i64x1 a=<slot> b=<ptr_ro|ptr_nul|ptr_mut> c=$off d=$len", notes: "Non-escaping bounds/typestate-checked FFI buffer descriptor (ptr_ro/ptr_nul require RegionLease; ptr_mut requires Owned)." },
    OpcodeDoc { name: "FfiCall", byte_hex: "0x92", category: "tasks_ffi", cap: "FFI", syntax: "FfiCall <i64x1|f64x1> a=<ffi_id> b=<$a0|none> c=<$a1|none> d=<$a2|none>", notes: "Invoke Section 5c C ABI import (for 4-6 args, precede with CallArg proof=1 a=$a3 b=<$a4|none> c=<$a5|none>)." },
];

/// Extracts a markdown `## <heading_prefix>` section from [`RUL_ISA_CARD_V1`].
fn slice_card_section(heading_prefix: &str) -> &'static str {
    let Some(start) = RUL_ISA_CARD_V1.find(heading_prefix) else {
        return RUL_ISA_CARD_V1;
    };
    let tail = RUL_ISA_CARD_V1.get(start..).unwrap_or(RUL_ISA_CARD_V1);
    let after_first_line = tail.find('\n').map_or(tail.len(), |i| i + 1);
    let rest = tail.get(after_first_line..).unwrap_or("");
    if let Some(next_sep) = rest.find("\n---\n") {
        tail.get(..after_first_line + next_sep).unwrap_or(tail)
    } else if let Some(next_h2) = rest.find("\n## ") {
        tail.get(..after_first_line + next_h2).unwrap_or(tail)
    } else {
        tail
    }
}

/// Serves the `rul_isa_reference` MCP tool with optional `topic`, `opcode`, `stdlib_module`,
/// and `include_source` filters.
///
/// # Errors
/// Returns an actionable error string when an unknown `topic`, `opcode`, or `stdlib_module` is passed.
pub fn query_isa_reference(
    topic: Option<&str>,
    opcode: Option<&str>,
    stdlib_module: Option<&str>,
    include_source: bool,
) -> Result<String, String> {
    let mut sections: Vec<String> = Vec::new();

    if let Some(op_query) = opcode {
        let needle = op_query.trim();
        if needle.is_empty() {
            return Err("Argument 'opcode' must be a non-empty Rul opcode name".to_owned());
        }
        let needle_lower = needle.to_ascii_lowercase();
        let exact: Vec<&OpcodeDoc> = OPCODE_DOCS
            .iter()
            .filter(|d| d.name.eq_ignore_ascii_case(needle))
            .collect();
        let matches: Vec<&OpcodeDoc> = if !exact.is_empty() {
            exact
        } else {
            OPCODE_DOCS
                .iter()
                .filter(|d| d.name.to_ascii_lowercase().contains(&needle_lower))
                .collect()
        };
        if matches.is_empty() {
            return Err(format!(
                "Unknown Rul opcode '{op_query}'. Call rul_isa_reference with topic='isa_card' to inspect all 105 frozen v1.0 opcodes."
            ));
        }
        let mut buf = String::with_capacity(256 * matches.len());
        let _ = writeln!(buf, "# Rul v1.0 Opcode Reference (filter: `{needle}`)");
        for doc in matches {
            let _ = writeln!(
                buf,
                "\n## {} ({})\n- Category: `{}`\n- Capability: `{}`\n- Syntax: `{}`\n- Semantics: {}",
                doc.name, doc.byte_hex, doc.category, doc.cap, doc.syntax, doc.notes
            );
        }
        sections.push(buf);
    }

    if let Some(mod_name) = stdlib_module {
        let trimmed = mod_name.trim();
        let Some(info) = lookup_stdlib_module(trimmed) else {
            return Err(format!(
                "Unknown stdlib_module '{mod_name}' (valid modules: 'vec', 'string', 'str_buf', 'hashmap', 'io', 'http', 'sqlite', 'sqlite_stmt', 'group_by', 'slab', 'json_tape', 'http_client', 'ws_frame', 'tls', 'hex', 'base64', 'sha256')"
            ));
        };
        let mut buf = String::with_capacity(
            info.summary.len()
                + if include_source {
                    info.source.len() + 64
                } else {
                    96
                },
        );
        buf.push_str(info.summary);
        let _ = writeln!(buf, "\nResource URI: `{}`", info.uri);
        if include_source {
            let _ = writeln!(
                buf,
                "\n## Embedded Source (`stdlib/{}.rul`)\n```rul",
                info.name
            );
            buf.push_str(info.source);
            if !info.source.ends_with('\n') {
                buf.push('\n');
            }
            buf.push_str("```\n");
        } else {
            buf.push_str(
                "Tip: pass `include_source: true` or read the MCP resource URI above for the full verbatim `.rul` source.\n",
            );
        }
        sections.push(buf);
    }

    if topic.is_some() || sections.is_empty() {
        let topic_key = topic.unwrap_or("isa_card").trim();
        let topic_lower = topic_key.to_ascii_lowercase();
        let topic_text = match topic_lower.as_str() {
            "isa_card" | "overview" | "quickstart" | "intro" | "summary" | "all" => RUL_ISA_CARD_V1,
            "headers" => slice_card_section("## 1. Header Directives"),
            "columnar" => slice_card_section("## 2. Columnar SIMD"),
            "structured" => slice_card_section("## 3. Structured Core"),
            "ownership_dispatch" => slice_card_section("## 4. Ownership Typestate"),
            "syscalls_net" => slice_card_section("## 5. OS Syscalls"),
            "tasks_ffi" => slice_card_section("## 6. Concurrency"),
            "linking" => slice_card_section("## 7. Modular Linking"),
            "examples" => slice_card_section("## 8. Worked `.rul` Examples"),
            "diagnostics" => DIAGNOSTICS_GUIDE_MD,
            "stdlib_catalog" => STDLIB_CATALOG_MD,
            _ => {
                return Err(format!(
                    "Unknown topic '{topic_key}' (valid topics: 'isa_card' [aliases: 'overview', 'quickstart', 'intro', 'summary', 'all'], 'headers', 'columnar', 'structured', 'ownership_dispatch', 'syscalls_net', 'tasks_ffi', 'linking', 'diagnostics', 'stdlib_catalog', 'examples')"
                ));
            }
        };
        sections.push(topic_text.to_owned());
    }

    Ok(sections.join("\n---\n\n"))
}

/// Returns the total number of documented opcodes in [`OPCODE_DOCS`] (must equal `105`).
#[must_use]
pub const fn documented_opcode_count() -> usize {
    OPCODE_DOCS.len()
}
