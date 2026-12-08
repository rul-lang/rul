//! End-to-end `rul-mcp` subprocess stdio integration test (Release Candidate `v1.0.0-rc.2`).
//!
//! Spawns the real `rul-mcp` binary inside an empty temporary directory (zero repository checkout
//! on disk) and drives a complete cold-start AI agent session over real `stdin`/`stdout` pipes:
//! `initialize` -> `notifications/initialized` -> `resources/list` -> `resources/read` ->
//! `prompts/get` -> `rul_isa_reference` -> `rul_link_modules` (embedded `stdlib: ["vec"]`) ->
//! `rul_test_differential` -> `rul_decompile_and_inspect` -> `rul_compile_standalone`.

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used)]
#![deny(clippy::expect_used)]
#![deny(clippy::panic)]
#![deny(clippy::indexing_slicing)]

use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

use rul::aot::run_compiled_scalar_executable;
use rul::mcp::escape_json_string;

static STDIO_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn empty_work_dir() -> PathBuf {
    let seq = STDIO_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "rul_mcp_stdio_cold_start_{}_{seq}",
        std::process::id()
    ))
}

fn send_and_recv(
    child_in: &mut ChildStdin,
    reader: &mut BufReader<ChildStdout>,
    line: &str,
) -> Result<String, String> {
    writeln!(child_in, "{line}").map_err(|e| format!("write stdin: {e}"))?;
    child_in.flush().map_err(|e| format!("flush stdin: {e}"))?;
    let mut resp = String::new();
    let n = reader
        .read_line(&mut resp)
        .map_err(|e| format!("read stdout: {e}"))?;
    if n == 0 {
        return Err("unexpected EOF from rul-mcp stdout".to_owned());
    }
    Ok(resp)
}

#[test]
fn test_rul_mcp_stdio_cold_start_end_to_end_in_empty_dir() -> Result<(), String> {
    let bin = env!("CARGO_BIN_EXE_rul-mcp");
    let work = empty_work_dir();
    fs::create_dir_all(&work).map_err(|e| format!("create empty temp dir: {e}"))?;

    let mut child = Command::new(bin)
        .current_dir(&work)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("spawn rul-mcp: {e}"))?;

    let mut child_in = child
        .stdin
        .take()
        .ok_or_else(|| "failed to open rul-mcp stdin".to_owned())?;
    let child_out = child
        .stdout
        .take()
        .ok_or_else(|| "failed to open rul-mcp stdout".to_owned())?;
    let mut reader = BufReader::new(child_out);

    // 1. Cold-start `initialize` + `notifications/initialized` (no response expected for notification).
    let init_resp = send_and_recv(
        &mut child_in,
        &mut reader,
        r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05"}}"#,
    )?;
    assert!(init_resp.contains(r#""name":"rul-mcp""#));
    assert!(init_resp.contains(concat!(r#""version":""#, env!("CARGO_PKG_VERSION"), r#"""#)));
    assert!(init_resp.contains(r#""instructions":"#));
    assert!(init_resp.contains(r#""resources":"#));
    assert!(init_resp.contains(r#""prompts":"#));

    writeln!(
        child_in,
        r#"{{"jsonrpc":"2.0","method":"notifications/initialized"}}"#
    )
    .map_err(|e| format!("write notification: {e}"))?;
    child_in
        .flush()
        .map_err(|e| format!("flush notification: {e}"))?;

    // 2. Read embedded `rul://spec/isa-card` & `rul://stdlib/vec` without any repo checkout in CWD.
    let card_resp = send_and_recv(
        &mut child_in,
        &mut reader,
        r#"{"jsonrpc":"2.0","id":2,"method":"resources/read","params":{"uri":"rul://spec/isa-card"}}"#,
    )?;
    assert!(card_resp.contains("ArenaMutate") && card_resp.contains("ChanBindEventfd"));

    let vec_resp = send_and_recv(
        &mut child_in,
        &mut reader,
        r#"{"jsonrpc":"2.0","id":3,"method":"resources/read","params":{"uri":"rul://stdlib/vec"}}"#,
    )?;
    assert!(vec_resp.contains("export func vec::push_i64"));

    // 3. `prompts/get` `write_verified_rul_program`.
    let prompt_resp = send_and_recv(
        &mut child_in,
        &mut reader,
        r#"{"jsonrpc":"2.0","id":4,"method":"prompts/get","params":{"name":"write_verified_rul_program","arguments":{"goal":"Sum two vec elements"}}}"#,
    )?;
    assert!(prompt_resp.contains("Sum two vec elements"));

    // 4. `rul_isa_reference` opcode lookup, topic alias (`overview`), and stdlib caller template.
    let ref_resp = send_and_recv(
        &mut child_in,
        &mut reader,
        r#"{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"rul_isa_reference","arguments":{"opcode":"SysEventfd"}}}"#,
    )?;
    assert!(ref_resp.contains(r#""isError":false"#) && ref_resp.contains("0x8B"));

    let alias_resp = send_and_recv(
        &mut child_in,
        &mut reader,
        r#"{"jsonrpc":"2.0","id":51,"method":"tools/call","params":{"name":"rul_isa_reference","arguments":{"topic":"overview"}}}"#,
    )?;
    assert!(alias_resp.contains(r#""isError":false"#) && alias_resp.contains("ArenaMutate"));

    let tpl_resp = send_and_recv(
        &mut child_in,
        &mut reader,
        r#"{"jsonrpc":"2.0","id":52,"method":"tools/call","params":{"name":"rul_isa_reference","arguments":{"stdlib_module":"vec","include_source":false}}}"#,
    )?;
    assert!(
        tpl_resp.contains(r#""isError":false"#)
            && tpl_resp.contains("Caller Import Header Template")
    );

    // 5. `rul_link_modules` linking embedded `stdlib: ["vec"]` + inline entry module to an `.rl` file
    //    with `include_linked_rls: false` (zero-token-copy `.rl` binary handoff).
    let user_mod = "\
cap NONE
import region vec.meta 0
import region vec.i64_data 1
import func vec::new_i64 0
import func vec::push_i64 1
import func vec::get_i64 2
export func app::entry 3
proof 1 rule=region_decl target=0 lo=4096 hi=4096 witness=i64:plain
proof 2 rule=region_decl target=1 lo=0 hi=4194304 witness=i64:plain
proof 3 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 4 rule=func_sig target=1 lo=2 hi=i64,i64 witness=i64
proof 5 rule=func_sig target=2 lo=2 hi=i64,i64 witness=i64
proof 6 rule=func_sig target=3 lo=0 hi=0 witness=i64
proof 7 rule=func_region_effect func=0 slot=0 pre=owned post=owned
proof 8 rule=func_region_effect func=0 slot=1 pre=owned post=owned
proof 9 rule=func_region_effect func=1 slot=0 pre=owned post=owned
proof 10 rule=func_region_effect func=1 slot=1 pre=owned post=owned
proof 11 rule=func_region_effect func=2 slot=0 pre=owned post=owned
proof 12 rule=func_region_effect func=2 slot=1 pre=owned post=owned
proof 13 rule=func_region_effect func=3 slot=0 pre=owned post=owned
proof 14 rule=func_region_effect func=3 slot=1 pre=owned post=owned
node $f3 = Func i64x1 a=3 b=0
node $cap = ConstI64 i64x1 const_i64=4
node $vid = Call i64x1 a=0 b=$cap c=none
node $v = ConstI64 i64x1 const_i64=99
node $p = Call i64x1 a=1 b=$vid c=$v
node $z = ConstI64 i64x1 const_i64=0
node $g = Call i64x1 a=2 b=$vid c=$z
node $e3 = End i64x1 a=$g b=1
output $f3
";
    let linked_rl = work.join("linked_app.rl");
    let link_req = format!(
        r#"{{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{{"name":"rul_link_modules","arguments":{{"stdlib":["vec"],"modules":["{}"],"entry":"app::entry","include_linked_rls":false,"output_rl_path":"{}"}}}}}}"#,
        escape_json_string(user_mod),
        escape_json_string(&linked_rl.display().to_string())
    );
    let link_resp = send_and_recv(&mut child_in, &mut reader, &link_req)?;
    assert!(link_resp.contains(r#""isError":false"#));
    assert!(link_resp.contains("LINKED_OK"));
    assert!(linked_rl.exists());

    // 6. `rul_decompile_and_inspect`, `rul_test_differential`, and `rul_compile_standalone`
    //    directly from the saved `.rl` file (`rl_path` zero-copy handoff).
    let decomp_req = format!(
        r#"{{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{{"name":"rul_decompile_and_inspect","arguments":{{"rl_path":"{}","mode":"decompile","format":"text"}}}}}}"#,
        escape_json_string(&linked_rl.display().to_string())
    );
    let decomp_resp = send_and_recv(&mut child_in, &mut reader, &decomp_req)?;
    assert!(decomp_resp.contains(r#""isError":false"#));
    assert!(decomp_resp.contains("STATUS: DECOMPILED_OK"));

    let linked_diff_req = format!(
        r#"{{"jsonrpc":"2.0","id":71,"method":"tools/call","params":{{"name":"rul_test_differential","arguments":{{"rl_path":"{}"}}}}}}"#,
        escape_json_string(&linked_rl.display().to_string())
    );
    let linked_diff_resp = send_and_recv(&mut child_in, &mut reader, &linked_diff_req)?;
    assert!(linked_diff_resp.contains("STATUS: DIFFERENTIAL_EQUIVALENCE_PASS"));
    assert!(linked_diff_resp.contains("I64=99"));

    let linked_elf = work.join(if cfg!(windows) {
        "linked_app.exe"
    } else {
        "linked_app.elf"
    });
    let linked_comp_req = format!(
        r#"{{"jsonrpc":"2.0","id":72,"method":"tools/call","params":{{"name":"rul_compile_standalone","arguments":{{"rl_path":"{}","output_path":"{}"}}}}}}"#,
        escape_json_string(&linked_rl.display().to_string()),
        escape_json_string(&linked_elf.display().to_string())
    );
    let linked_comp_resp = send_and_recv(&mut child_in, &mut reader, &linked_comp_req)?;
    assert!(linked_comp_resp.contains("STATUS: AOT_ELF64_COMPILED"));
    let linked_val = run_compiled_scalar_executable(&linked_elf)
        .map_err(|e| format!("run linked compiled ELF64: {e}"))?;
    assert_eq!(linked_val.to_bits(), 99u64);

    // 7. `rul_test_differential` + `rul_compile_standalone` on a self-contained `.rls` program.
    let prog_rls = "cap 0x0\nnode $a = ConstI64 i64x1 const_i64=40\nnode $b = ConstI64 i64x1 const_i64=2\nnode $s = Add i64x1 a=$a b=$b\noutput $s\n";
    let diff_req = format!(
        r#"{{"jsonrpc":"2.0","id":8,"method":"tools/call","params":{{"name":"rul_test_differential","arguments":{{"rls_source":"{}"}}}}}}"#,
        escape_json_string(prog_rls)
    );
    let diff_resp = send_and_recv(&mut child_in, &mut reader, &diff_req)?;
    assert!(diff_resp.contains("STATUS: DIFFERENTIAL_EQUIVALENCE_PASS"));
    assert!(diff_resp.contains("I64=42"));

    let out_elf = work.join(if cfg!(windows) {
        "answer.exe"
    } else {
        "answer.elf"
    });
    let comp_req = format!(
        r#"{{"jsonrpc":"2.0","id":9,"method":"tools/call","params":{{"name":"rul_compile_standalone","arguments":{{"rls_source":"{}","output_path":"{}"}}}}}}"#,
        escape_json_string(prog_rls),
        escape_json_string(&out_elf.display().to_string())
    );
    let comp_resp = send_and_recv(&mut child_in, &mut reader, &comp_req)?;
    assert!(comp_resp.contains("STATUS: AOT_ELF64_COMPILED"));
    let compiled_val =
        run_compiled_scalar_executable(&out_elf).map_err(|e| format!("run compiled ELF64: {e}"))?;
    assert_eq!(compiled_val.to_bits(), 42u64);

    // Close stdin and ensure rul-mcp exits cleanly with status 0.
    drop(child_in);
    let status = child.wait().map_err(|e| format!("wait rul-mcp: {e}"))?;
    let _ = fs::remove_dir_all(&work);
    assert!(
        status.success(),
        "rul-mcp exited with non-zero status: {status}"
    );
    Ok(())
}
