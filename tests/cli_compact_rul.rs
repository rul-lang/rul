//! Integration tests for Issue #82: `rul decompile --compact` CLI, `rul_decompile_and_inspect`
//! MCP compact modes (`compact: true` / `format: "compact_rul"`), and ISA Reference onboarding docs.

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used)]
#![deny(clippy::expect_used)]
#![deny(clippy::panic)]
#![deny(clippy::indexing_slicing)]

use std::fmt::Write as _;
use std::fs;
use std::process::Command;

use rul::mcp::RulMcpServer;
use rul::mcp_catalog::STDLIB_WS_FRAME_RUL;
use rul::suite10::save_rl_file;
use rul::transpiler::{assemble_rul, program_to_compact_rul, program_to_rul};

fn to_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        let _ = write!(out, "{b:02x}");
    }
    out
}

#[test]
fn compact_rul_cli_and_mcp_decompile() -> Result<(), String> {
    let rul_bin = env!("CARGO_BIN_EXE_rul");
    let prog = assemble_rul(STDLIB_WS_FRAME_RUL).map_err(|e| format!("assemble ws_frame: {e}"))?;
    let expected_bytes = prog.to_rl_bytes();
    let expected_hash = prog.compute_graph_hash();
    let expected_canon = program_to_rul(&prog);
    let expected_compact = program_to_compact_rul(&prog);

    let rl_path = std::env::temp_dir().join(format!(
        "rul_cli_compact_decompile_{}.rl",
        std::process::id()
    ));
    save_rl_file(&rl_path, &prog).map_err(|e| format!("save_rl_file: {e}"))?;

    // 1. CLI default `rul decompile <file.rl>` emits canonical `.rul` unchanged.
    let out_canon = Command::new(rul_bin)
        .args(["decompile", &rl_path.to_string_lossy()])
        .output()
        .map_err(|e| format!("spawn rul decompile: {e}"))?;
    assert!(
        out_canon.status.success(),
        "rul decompile failed: {}",
        String::from_utf8_lossy(&out_canon.stderr)
    );
    let cli_canon_str =
        String::from_utf8(out_canon.stdout).map_err(|e| format!("utf8 cli canon: {e}"))?;
    assert_eq!(cli_canon_str, expected_canon);

    // 2. CLI `rul decompile --compact <file.rl>` emits lossless Compact `.rul`.
    let out_compact = Command::new(rul_bin)
        .args(["decompile", "--compact", &rl_path.to_string_lossy()])
        .output()
        .map_err(|e| format!("spawn rul decompile --compact: {e}"))?;
    assert!(
        out_compact.status.success(),
        "rul decompile --compact failed: {}",
        String::from_utf8_lossy(&out_compact.stderr)
    );
    let cli_compact_str =
        String::from_utf8(out_compact.stdout).map_err(|e| format!("utf8 cli compact: {e}"))?;
    assert_eq!(cli_compact_str, expected_compact);
    let re_cli =
        assemble_rul(&cli_compact_str).map_err(|e| format!("re-assemble cli compact: {e}"))?;
    assert_eq!(re_cli.to_rl_bytes(), expected_bytes);
    assert_eq!(re_cli.compute_graph_hash(), expected_hash);

    // 3. CLI trailing flag `rul decompile <file.rl> --compact` also works, and `rul check --module`
    //    verifies the Compact `.rul` file cleanly.
    let out_compact_trail = Command::new(rul_bin)
        .args(["decompile", &rl_path.to_string_lossy(), "--compact"])
        .output()
        .map_err(|e| format!("spawn rul decompile <file> --compact: {e}"))?;
    assert!(out_compact_trail.status.success());
    assert_eq!(
        String::from_utf8_lossy(&out_compact_trail.stdout),
        expected_compact
    );

    let compact_rul_path =
        std::env::temp_dir().join(format!("rul_cli_compact_check_{}.rul", std::process::id()));
    fs::write(&compact_rul_path, &cli_compact_str)
        .map_err(|e| format!("write compact rul: {e}"))?;
    let check_out = Command::new(rul_bin)
        .args(["check", "--module", &compact_rul_path.to_string_lossy()])
        .output()
        .map_err(|e| format!("spawn rul check --module: {e}"))?;
    let _ = fs::remove_file(&compact_rul_path);
    assert!(
        check_out.status.success(),
        "rul check --module on compact .rul failed: {}",
        String::from_utf8_lossy(&check_out.stderr)
    );

    // 4. MCP `rul_decompile_and_inspect`: default canonical vs `compact: true` (JSON) vs `format: "compact_rul"`.
    let server = RulMcpServer::new();
    let rl_hex = to_hex(&expected_bytes);

    let req_default = format!(
        r#"{{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{{"name":"rul_decompile_and_inspect","arguments":{{"rl_hex":"{rl_hex}","verify_mode":"module","format":"text"}}}}}}"#
    );
    let resp_default = server.handle_line(&req_default);
    assert!(
        resp_default.contains("# Rul Flat Symbolic IR (.rul)"),
        "default MCP decompile must remain canonical .rul"
    );

    let req_compact_fmt = format!(
        r#"{{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{{"name":"rul_decompile_and_inspect","arguments":{{"rl_hex":"{rl_hex}","verify_mode":"module","format":"compact_rul"}}}}}}"#
    );
    let resp_compact_fmt = server.handle_line(&req_compact_fmt);
    assert!(
        resp_compact_fmt.contains("STATUS: DECOMPILED_OK")
            && resp_compact_fmt.contains("VERIFY_STATUS: VERIFIED_OK (mode=module)")
            && resp_compact_fmt.contains("--- DECOMPILED_RUL ---")
            && !resp_compact_fmt.contains("# Rul Flat Symbolic IR (.rul)")
            && resp_compact_fmt.contains("func_region_effect"),
        "MCP format='compact_rul' did not emit Compact .rul: {resp_compact_fmt}"
    );
    assert!(
        resp_compact_fmt.len() * 2 < resp_default.len(),
        "MCP format='compact_rul' should be >50% smaller than default canonical response"
    );

    let req_compact_json = format!(
        r#"{{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{{"name":"rul_decompile_and_inspect","arguments":{{"rl_path":"{}","verify_mode":"module","format":"json","compact":true}}}}}}"#,
        rl_path.to_string_lossy().replace('\\', "\\\\")
    );
    let resp_compact_json = server.handle_line(&req_compact_json);
    let _ = fs::remove_file(&rl_path);
    assert!(
        resp_compact_json.contains(r#"\"status\":\"DECOMPILED_OK\""#)
            && resp_compact_json.contains(r#"\"verified\":true"#)
            && resp_compact_json.contains("func_region_effect")
            && !resp_compact_json.contains("# Rul Flat Symbolic IR (.rul)"),
        "MCP compact:true JSON response mismatch: {resp_compact_json}"
    );

    // 5. MCP `rul_isa_reference`, `tools/list`, and `resources/read` (`rul://spec/isa-card`) document Compact `.rul`.
    let tools_resp = server.handle_line(r#"{"jsonrpc":"2.0","id":4,"method":"tools/list"}"#);
    assert!(
        tools_resp.contains("compact_rul") && tools_resp.contains(r#""compact""#),
        "tools/list schema for rul_decompile_and_inspect must advertise compact_rul & compact"
    );

    let ref_resp = server.handle_line(
        r#"{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"rul_isa_reference","arguments":{"topic":"isa_card"}}}"#,
    );
    assert!(
        ref_resp.contains("1.5 Compact")
            && ref_resp.contains("Example H")
            && ref_resp.contains("func_region_effect")
            && ref_resp.contains("rul decompile --compact"),
        "rul_isa_reference must document Compact .rul shorthand and Example H"
    );

    let res_resp = server.handle_line(
        r#"{"jsonrpc":"2.0","id":6,"method":"resources/read","params":{"uri":"rul://spec/isa-card"}}"#,
    );
    assert!(
        res_resp.contains("1.5 Compact")
            && res_resp.contains("Example H")
            && res_resp.contains("K_TAG.len"),
        "resources/read rul://spec/isa-card must document Compact .rul shorthand"
    );

    Ok(())
}
