//! End-to-end CLI tests for `rul graph` (DOT / Mermaid / JSON exporter).

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used)]
#![deny(clippy::expect_used)]
#![deny(clippy::panic)]
#![deny(clippy::todo)]
#![deny(clippy::unimplemented)]
#![deny(clippy::indexing_slicing)]

use std::path::PathBuf;
use std::process::Command;

use rul::suite10::save_rl_file;
use rul::transpiler::assemble_rls;

const SMALL_RLS: &str = "\
arena 0 len=4 lane=f64x8
node $a = ArenaInput f64x8 a=0
node $p = Mul f64x8 a=$a b=$a
node $s = ReduceSum f64x1 a=$p
output $s
";

fn run_graph(bin: &str, args: &[&str]) -> Result<std::process::Output, String> {
    Command::new(bin)
        .args(args)
        .output()
        .map_err(|e| e.to_string())
}

#[test]
fn test_cli_rul_graph_formats_output_and_errors() -> Result<(), String> {
    let rul_bin = env!("CARGO_BIN_EXE_rul");
    let work_dir = std::env::temp_dir().join(format!("rul_cli_graph_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&work_dir);
    std::fs::create_dir_all(&work_dir).map_err(|e| e.to_string())?;

    let rls_path = work_dir.join("small.rls");
    std::fs::write(&rls_path, SMALL_RLS).map_err(|e| e.to_string())?;
    let rls_arg = rls_path.to_string_lossy().into_owned();

    // 1. Default format is JSON, with header metadata, nodes, and edges.
    let out_json = run_graph(rul_bin, &["graph", &rls_arg])?;
    assert!(
        out_json.status.success(),
        "rul graph (json) failed: stderr={}",
        String::from_utf8_lossy(&out_json.stderr)
    );
    let json = String::from_utf8_lossy(&out_json.stdout).into_owned();
    for needle in [
        "\"rl_format_version\": \"1.0\"",
        "\"node_count\": 3",
        "\"arena_count\": 1",
        "\"opcode\": \"ArenaInput\"",
        "\"opcode\": \"Mul\"",
        "\"opcode\": \"ReduceSum\"",
        "{\"from\": 0, \"to\": 1, \"operand\": \"a\"}",
        "{\"from\": 0, \"to\": 1, \"operand\": \"b\"}",
        "{\"from\": 1, \"to\": 2, \"operand\": \"a\"}",
    ] {
        assert!(json.contains(needle), "missing `{needle}` in JSON: {json}");
    }

    // 2. Determinism: a second run is byte-identical.
    let out_json_again = run_graph(rul_bin, &["graph", &rls_arg])?;
    assert_eq!(out_json.stdout, out_json_again.stdout);

    // 3. DOT format renders a digraph with labelled nodes and edges.
    let out_dot = run_graph(rul_bin, &["graph", "--format", "dot", &rls_arg])?;
    assert!(out_dot.status.success());
    let dot = String::from_utf8_lossy(&out_dot.stdout).into_owned();
    assert!(
        dot.contains("digraph rul {"),
        "missing digraph header: {dot}"
    );
    assert!(
        dot.contains("n1 [label=\"#1 Mul f64x8\"];"),
        "missing node label: {dot}"
    );
    assert!(
        dot.contains("n0 -> n1 [label=\"b\"];"),
        "missing edge: {dot}"
    );

    // 4. Mermaid format renders a GitHub flowchart block.
    let out_mermaid = run_graph(rul_bin, &["graph", "--format", "mermaid", &rls_arg])?;
    assert!(out_mermaid.status.success());
    let mermaid = String::from_utf8_lossy(&out_mermaid.stdout).into_owned();
    assert!(
        mermaid.starts_with("flowchart TD\n"),
        "missing flowchart header: {mermaid}"
    );
    assert!(
        mermaid.contains("n0 -->|b| n1"),
        "missing edge line: {mermaid}"
    );

    // 5. `.rl` binary input (written through the library) exports identically.
    let prog = assemble_rls(SMALL_RLS).map_err(|e| e.to_string())?;
    let rl_path: PathBuf = work_dir.join("small.rl");
    save_rl_file(&rl_path, &prog).map_err(|e| e.to_string())?;
    let rl_arg = rl_path.to_string_lossy().into_owned();
    let out_rl = run_graph(rul_bin, &["graph", &rl_arg])?;
    assert!(
        out_rl.status.success(),
        "rul graph (.rl) failed: stderr={}",
        String::from_utf8_lossy(&out_rl.stderr)
    );
    assert_eq!(out_rl.stdout, out_json.stdout);

    // 6. `--output` writes the export to a file instead of stdout.
    let out_path = work_dir.join("graph.json");
    let out_arg = out_path.to_string_lossy().into_owned();
    let out_write = run_graph(rul_bin, &["graph", "--output", &out_arg, &rls_arg])?;
    assert!(out_write.status.success());
    assert!(out_write.stdout.is_empty());
    let written = std::fs::read(&out_path).map_err(|e| e.to_string())?;
    assert_eq!(written, out_json.stdout);

    // 7. Malformed input fails with diagnostics, not a panic.
    let bad_path = work_dir.join("bad.rls");
    std::fs::write(&bad_path, "node $x = NoSuchOpcode f64x8 a=???\n").map_err(|e| e.to_string())?;
    let bad_arg = bad_path.to_string_lossy().into_owned();
    let out_bad = run_graph(rul_bin, &["graph", &bad_arg])?;
    assert!(!out_bad.status.success(), "malformed input must fail");
    let stderr_bad = String::from_utf8_lossy(&out_bad.stderr).into_owned();
    assert!(
        stderr_bad.contains("Error"),
        "expected a diagnostic error, got: {stderr_bad}"
    );
    assert!(
        !stderr_bad.contains("panicked"),
        "malformed input must not panic: {stderr_bad}"
    );

    // 8. Unknown format is rejected with a clear error.
    let out_fmt = run_graph(rul_bin, &["graph", "--format", "svg", &rls_arg])?;
    assert!(!out_fmt.status.success());
    let stderr_fmt = String::from_utf8_lossy(&out_fmt.stderr).into_owned();
    assert!(
        stderr_fmt.contains("unknown graph format `svg`"),
        "unexpected stderr: {stderr_fmt}"
    );

    let _ = std::fs::remove_dir_all(&work_dir);
    Ok(())
}
