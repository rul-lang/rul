//! End-to-end CLI integration tests for Milestone 3a (`v0.7`):
//! `rul check --json` (`capability_mask`), `rul run [--tier0 | --diff-ro] [file] [-- <args...>]`.

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used)]
#![deny(clippy::expect_used)]
#![deny(clippy::panic)]
#![deny(clippy::todo)]
#![deny(clippy::unimplemented)]
#![deny(clippy::indexing_slicing)]

use std::io::Write;
use std::process::{Command, Stdio};

fn run_cmd_with_stdin(
    bin: &str,
    work_dir: &std::path::Path,
    args: &[&str],
    stdin_bytes: &[u8],
) -> Result<std::process::Output, String> {
    let mut child = Command::new(bin)
        .current_dir(work_dir)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("spawn `{bin} {args:?}` failed: {e}"))?;
    if let Some(mut sin) = child.stdin.take() {
        sin.write_all(stdin_bytes)
            .map_err(|e| format!("write stdin failed: {e}"))?;
    }
    child
        .wait_with_output()
        .map_err(|e| format!("wait_with_output failed: {e}"))
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end AC-4 CLI verification covering check --json, pure dual-run, single-run OS I/O, --tier0, and --diff-ro"
)]
fn test_cli_rul_run_args_tier0_and_diff_ro() -> Result<(), String> {
    let rul_bin = env!("CARGO_BIN_EXE_rul");
    let work_dir = std::env::temp_dir().join(format!("rul_cli_fs_v07_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&work_dir);
    std::fs::create_dir_all(&work_dir).map_err(|e| e.to_string())?;

    // 1. Read-only CLI tool (`cap STDIO|FS_READ|DIVERGE` = `0x118`):
    //    Reads arg0 as filename, opens & writes its bytes to stdout, reads stdin & appends to stdout,
    //    writes arg1 to stderr, and exits via `SysExit(17)`.
    let ro_cli_rls = "\
cap STDIO|FS_READ|DIVERGE
proof 1 rule=region_decl target=0 lo=256 hi=256 witness=u8:plain
node $z = ConstI64 i64x1 const_i64=0
node $one = ConstI64 i64x1 const_i64=1
node $two = ConstI64 i64x1 const_i64=2
node $atcwd = ConstI64 i64x1 const_i64=-100
node $off128 = ConstI64 i64x1 const_i64=128
node $max128 = ConstI64 i64x1 const_i64=128
node $plen = SysArgv i64x1 a=$z b=0 c=$z d=$max128
node $ca = CallArg i64x1 a=$z b=$plen c=$z d=$z
node $fd = SysOpenAt i64x1 a=$atcwd b=0
node $nf = SysRead i64x1 a=$fd b=0 c=$off128 d=$max128
node $wf = SysWrite i64x1 a=$one b=0 c=$off128 d=$nf
node $cl = SysClose i64x1 a=$fd b=0
node $ns = SysRead i64x1 a=$z b=0 c=$off128 d=$max128
node $ws = SysWrite i64x1 a=$one b=0 c=$off128 d=$ns
node $elen = SysArgv i64x1 a=$one b=0 c=$z d=$max128
node $we = SysWrite i64x1 a=$two b=0 c=$z d=$elen
node $code = ConstI64 i64x1 const_i64=17
node $ex = SysExit i64x1 a=$code b=0
output $wf
";
    let ro_cli_path = work_dir.join("ro_cli.rls");
    std::fs::write(&ro_cli_path, ro_cli_rls).map_err(|e| e.to_string())?;
    let sample_file = work_dir.join("sample.txt");
    std::fs::write(&sample_file, b"FILE_DATA:").map_err(|e| e.to_string())?;

    // 1a. `rul check --json` includes `"capability_mask":"0x118"` alongside all v0.6 JSON keys.
    let chk_out = Command::new(rul_bin)
        .current_dir(&work_dir)
        .args(["check", "--json", "ro_cli.rls"])
        .output()
        .map_err(|e| e.to_string())?;
    assert!(
        chk_out.status.success(),
        "rul check --json failed: {}",
        String::from_utf8_lossy(&chk_out.stderr)
    );
    let chk_json = String::from_utf8_lossy(&chk_out.stdout);
    for key in [
        "\"status\":\"ok\"",
        "\"file\":\"ro_cli.rls\"",
        "\"capability_mask\":\"0x118\"",
        "\"node_count\":",
        "\"fusion_groups\":",
        "\"output_shape\":\"Scalar\"",
        "\"output_elem\":\"I64\"",
        "\"zero_runtime_bounds_checks\":false",
        "\"verify_ns\":",
        "\"static_cost\":null",
    ] {
        assert!(
            chk_json.contains(key),
            "check --json missing `{key}`: {chk_json}"
        );
    }

    // 1b. Native default `rul run ro_cli.rls -- sample.txt ERR_TAG`: streams stdout/stderr & propagates exit 17.
    let out_native = run_cmd_with_stdin(
        rul_bin,
        &work_dir,
        &["run", "ro_cli.rls", "--", "sample.txt", "ERR_TAG"],
        b"STDIN_DATA",
    )?;
    assert_eq!(out_native.status.code(), Some(17));
    assert_eq!(out_native.stdout, b"FILE_DATA:STDIN_DATA");
    let native_err = String::from_utf8_lossy(&out_native.stderr);
    assert!(
        native_err.ends_with("ERR_TAG"),
        "expected stderr ending with ERR_TAG, got: {native_err}"
    );

    // 1c. `rul run --tier0 ro_cli.rls -- sample.txt ERR_TAG`: exact stdout, stderr, exit 17.
    let out_t0 = run_cmd_with_stdin(
        rul_bin,
        &work_dir,
        &[
            "run",
            "--tier0",
            "ro_cli.rls",
            "--",
            "sample.txt",
            "ERR_TAG",
        ],
        b"STDIN_DATA",
    )?;
    assert_eq!(out_t0.status.code(), Some(17));
    assert_eq!(out_t0.stdout, b"FILE_DATA:STDIN_DATA");
    assert_eq!(out_t0.stderr, b"ERR_TAG");

    // 1d. `rul run --diff-ro ro_cli.rls -- sample.txt ERR_TAG`: runs BOTH Tier 0 and ELF64 AOT,
    //     asserts byte-identical stdout/stderr/exit_code and propagates exit 17.
    let out_diff = run_cmd_with_stdin(
        rul_bin,
        &work_dir,
        &[
            "run",
            "--diff-ro",
            "ro_cli.rls",
            "--",
            "sample.txt",
            "ERR_TAG",
        ],
        b"STDIN_DATA",
    )?;
    assert_eq!(out_diff.status.code(), Some(17));
    assert_eq!(out_diff.stdout, b"FILE_DATA:STDIN_DATA");
    let diff_err = String::from_utf8_lossy(&out_diff.stderr);
    assert!(
        diff_err.ends_with("ERR_TAG"),
        "expected --diff-ro stderr ending with ERR_TAG, got: {diff_err}"
    );

    // 2. Normal-returning (no SysExit) CAP_STDIO program under `--diff-ro`:
    //    verifies byte-identical stdout, stderr, exit 0, AND trailing scalar return value!
    let scalar_stdio_rls = "\
cap STDIO
proof 1 rule=region_decl target=0 lo=64 hi=64 witness=u8:plain
node $z = ConstI64 i64x1 const_i64=0
node $one = ConstI64 i64x1 const_i64=1
node $max = ConstI64 i64x1 const_i64=64
node $len = SysArgv i64x1 a=$z b=0 c=$z d=$max
node $w = SysWrite i64x1 a=$one b=0 c=$z d=$len
node $k = ConstI64 i64x1 const_i64=100
node $res = Add i64x1 a=$w b=$k
output $res
";
    std::fs::write(work_dir.join("scalar_stdio.rls"), scalar_stdio_rls)
        .map_err(|e| e.to_string())?;
    let out_diff_scalar = run_cmd_with_stdin(
        rul_bin,
        &work_dir,
        &["run", "--diff-ro", "scalar_stdio.rls", "--", "hello"],
        &[],
    )?;
    assert_eq!(out_diff_scalar.status.code(), Some(0));
    assert_eq!(out_diff_scalar.stdout, b"hello");

    // 3. Side-effecting `CAP_STDIO|CAP_FS_WRITE` program (appends arg0 once to `counter.log`):
    //    - `rul run` executes ONCE (no duplicate side-effects -> file has 1 entry, NOT 2!)
    //    - `rul run --tier0` executes ONCE (file now has 2 entries!)
    //    - `rul run --diff-ro` MUST REJECT `CAP_FS_WRITE`, `CAP_NET`, and `CAP_CLOCK`!
    let append_rls = "\
cap STDIO|FS_WRITE
proof 1 rule=region_decl target=0 lo=64 hi=64 witness=u8:plain
node $z = ConstI64 i64x1 const_i64=0
node $one = ConstI64 i64x1 const_i64=1
node $atcwd = ConstI64 i64x1 const_i64=-100
node $flags_app = ConstI64 i64x1 const_i64=1089
node $mode = ConstI64 i64x1 const_i64=420
node $max32 = ConstI64 i64x1 const_i64=32
node $off32 = ConstI64 i64x1 const_i64=32
node $plen = SysArgv i64x1 a=$z b=0 c=$z d=$max32
node $dlen = SysArgv i64x1 a=$one b=0 c=$off32 d=$max32
node $ca = CallArg i64x1 a=$z b=$plen c=$flags_app d=$mode
node $fd = SysOpenAt i64x1 a=$atcwd b=0
node $nw = SysWrite i64x1 a=$fd b=0 c=$off32 d=$dlen
node $cl = SysClose i64x1 a=$fd b=0
node $ex = SysExit i64x1 a=$z b=0
output $nw
";
    std::fs::write(work_dir.join("append.rls"), append_rls).map_err(|e| e.to_string())?;

    let out_app1 = run_cmd_with_stdin(
        rul_bin,
        &work_dir,
        &["run", "append.rls", "--", "counter.log", "A"],
        &[],
    )?;
    assert_eq!(out_app1.status.code(), Some(0));
    assert_eq!(
        std::fs::read(work_dir.join("counter.log")).map_err(|e| e.to_string())?,
        b"A",
        "default `rul run` on CAP_FS_WRITE must execute ONCE (zero duplicate host side-effects)"
    );

    let out_app2 = run_cmd_with_stdin(
        rul_bin,
        &work_dir,
        &["run", "--tier0", "append.rls", "--", "counter.log", "B"],
        &[],
    )?;
    assert_eq!(out_app2.status.code(), Some(0));
    assert_eq!(
        std::fs::read(work_dir.join("counter.log")).map_err(|e| e.to_string())?,
        b"AB"
    );

    let rej_fsw = run_cmd_with_stdin(
        rul_bin,
        &work_dir,
        &["run", "--diff-ro", "append.rls", "--", "counter.log", "C"],
        &[],
    )?;
    assert!(!rej_fsw.status.success());
    let rej_fsw_err = String::from_utf8_lossy(&rej_fsw.stderr);
    assert!(
        rej_fsw_err.contains("--diff-ro"),
        "expected --diff-ro rejection error, got: {rej_fsw_err}"
    );
    assert_eq!(
        std::fs::read(work_dir.join("counter.log")).map_err(|e| e.to_string())?,
        b"AB",
        "--diff-ro must reject CAP_FS_WRITE before executing anything"
    );

    for (name, cap) in [("net_only.rls", "NET"), ("clock_only.rls", "CLOCK")] {
        let src = format!("cap {cap}\nnode $c = ConstI64 i64x1 const_i64=1\noutput $c\n");
        std::fs::write(work_dir.join(name), src).map_err(|e| e.to_string())?;
        let rej = run_cmd_with_stdin(rul_bin, &work_dir, &["run", "--diff-ro", name], &[])?;
        assert!(!rej.status.success(), "--diff-ro must reject {cap} program");
    }

    // 4. Pure compute program (`CAP_NONE`, no `-- <args...>`): preserves v0.6 automatic dual Tier 0 == ELF64 AOT.
    let pure_rls = "\
cap NONE
node $a = ConstI64 i64x1 const_i64=20
node $b = ConstI64 i64x1 const_i64=22
node $s = Add i64x1 a=$a b=$b
output $s
";
    std::fs::write(work_dir.join("pure.rls"), pure_rls).map_err(|e| e.to_string())?;
    let out_pure = run_cmd_with_stdin(rul_bin, &work_dir, &["run", "pure.rls"], &[])?;
    assert!(
        out_pure.status.success(),
        "pure `rul run` failed: {}",
        String::from_utf8_lossy(&out_pure.stderr)
    );
    let pure_stdout = String::from_utf8_lossy(&out_pure.stdout);
    assert!(
        pure_stdout.contains("[RUL RUN OK] Output_i64=42"),
        "expected v0.6 dual-run output, got: {pure_stdout}"
    );

    let _ = std::fs::remove_dir_all(&work_dir);
    Ok(())
}
