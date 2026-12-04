//! End-to-end CLI integration tests for Milestone 3d (`v0.7`):
//! Verifies `rul link ... --cap 0x118` and `rul run --diff-ro <linked.rl> -- <args...>`
//! across all four `v0.7` exit programs (`cat`, `wc`, `grep`, `csv_agg`).

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used)]
#![deny(clippy::expect_used)]
#![deny(clippy::panic)]
#![deny(clippy::todo)]
#![deny(clippy::unimplemented)]
#![deny(clippy::indexing_slicing)]

use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

static CLI_EXIT_SEQ: AtomicU64 = AtomicU64::new(0);

fn unique_dir(tag: &str) -> Result<PathBuf, String> {
    let seq = CLI_EXIT_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "rul_cli_v07_exit_{tag}_{}_{seq}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).map_err(|e| format!("create dir: {e}"))?;
    Ok(dir)
}

fn run_rul(work_dir: &Path, args: &[&str], stdin_bytes: &[u8]) -> Result<Output, String> {
    let rul_bin = Path::new(env!("CARGO_BIN_EXE_rul"));
    let mut child = Command::new(rul_bin)
        .args(args)
        .current_dir(work_dir)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("spawn rul: {e}"))?;
    if let Some(mut sin) = child.stdin.take() {
        let _ = sin.write_all(stdin_bytes);
    }
    child
        .wait_with_output()
        .map_err(|e| format!("wait rul: {e}"))
}

#[test]
fn test_v07_cli_link_and_diff_ro_all_four_exit_programs() -> Result<(), String> {
    let repo = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let dir = unique_dir("all4")?;

    let io_rls = repo.join("stdlib/io.rls");
    let cat_rls = repo.join("perf/v0_7_exit/cat.rls");
    let wc_rls = repo.join("perf/v0_7_exit/wc.rls");
    let grep_rls = repo.join("perf/v0_7_exit/grep.rls");
    let csvk_rls = repo.join("perf/v0_7_exit/csv_kernel.rls");
    let csva_rls = repo.join("perf/v0_7_exit/csv_agg.rls");

    let cat_rl = dir.join("cat.rl");
    let wc_rl = dir.join("wc.rl");
    let grep_rl = dir.join("grep.rl");
    let csv_rl = dir.join("csv_agg.rl");

    let io_s = io_rls.to_string_lossy().into_owned();
    let cat_s = cat_rls.to_string_lossy().into_owned();
    let wc_s = wc_rls.to_string_lossy().into_owned();
    let grep_s = grep_rls.to_string_lossy().into_owned();
    let csvk_s = csvk_rls.to_string_lossy().into_owned();
    let csva_s = csva_rls.to_string_lossy().into_owned();

    let cat_o = cat_rl.to_string_lossy().into_owned();
    let wc_o = wc_rl.to_string_lossy().into_owned();
    let grep_o = grep_rl.to_string_lossy().into_owned();
    let csv_o = csv_rl.to_string_lossy().into_owned();

    // Link all 4 exit programs via `rul link --cap 0x118`
    for (label, args) in [
        (
            "cat",
            vec![
                "link",
                io_s.as_str(),
                cat_s.as_str(),
                "-o",
                cat_o.as_str(),
                "--entry",
                "cat::main",
                "--cap",
                "0x118",
            ],
        ),
        (
            "wc",
            vec![
                "link",
                io_s.as_str(),
                wc_s.as_str(),
                "-o",
                wc_o.as_str(),
                "--entry",
                "wc::main",
                "--cap",
                "0x118",
            ],
        ),
        (
            "grep",
            vec![
                "link",
                io_s.as_str(),
                grep_s.as_str(),
                "-o",
                grep_o.as_str(),
                "--entry",
                "grep::main",
                "--cap",
                "0x118",
            ],
        ),
        (
            "csv_agg",
            vec![
                "link",
                io_s.as_str(),
                csvk_s.as_str(),
                csva_s.as_str(),
                "-o",
                csv_o.as_str(),
                "--entry",
                "csv_agg::main",
                "--cap",
                "0x118",
            ],
        ),
    ] {
        let out = run_rul(&dir, &args, b"")?;
        assert!(
            out.status.success(),
            "rul link {label} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    // Prepare test data in `dir`
    fs::write(dir.join("sample.txt"), b"hello world\nneedle line\n").map_err(|e| e.to_string())?;
    fs::write(
        dir.join("sample.csv"),
        b"id,flag,price,qty\n1,1,-0.05,1\n2,1,12.5,2\n3,0,100.00,5\n",
    )
    .map_err(|e| e.to_string())?;

    // Run all 4 via `rul run --diff-ro <prog.rl> -- <args...>`
    let r_cat = run_rul(
        &dir,
        &["run", "--diff-ro", "cat.rl", "--", "sample.txt"],
        b"",
    )?;
    assert_eq!(r_cat.status.code(), Some(0));
    assert_eq!(r_cat.stdout, b"hello world\nneedle line\n");
    assert!(!String::from_utf8_lossy(&r_cat.stderr).contains("cat:"));

    let r_cat_err = run_rul(
        &dir,
        &["run", "--diff-ro", "cat.rl", "--", "missing.txt"],
        b"",
    )?;
    assert_eq!(r_cat_err.status.code(), Some(1));
    assert!(r_cat_err.stdout.is_empty());
    assert!(String::from_utf8_lossy(&r_cat_err.stderr).ends_with("cat: missing.txt: errno 2\n"));

    let r_wc = run_rul(
        &dir,
        &["run", "--diff-ro", "wc.rl", "--", "sample.txt"],
        b"",
    )?;
    assert_eq!(r_wc.status.code(), Some(0));
    assert_eq!(r_wc.stdout, b"2 4 24 sample.txt\n");
    assert!(!String::from_utf8_lossy(&r_wc.stderr).contains("wc:"));

    let r_grep = run_rul(
        &dir,
        &["run", "--diff-ro", "grep.rl", "--", "needle", "sample.txt"],
        b"",
    )?;
    assert_eq!(r_grep.status.code(), Some(0));
    assert_eq!(r_grep.stdout, b"needle line\n");
    assert!(!String::from_utf8_lossy(&r_grep.stderr).contains("grep:"));

    let r_csv = run_rul(
        &dir,
        &["run", "--diff-ro", "csv_agg.rl", "--", "sample.csv"],
        b"",
    )?;
    assert_eq!(r_csv.status.code(), Some(0));
    assert_eq!(
        r_csv.stdout,
        b"rows=3 active_rev=24.95 min_price=-0.05 max_price=100.00\n"
    );
    assert!(!String::from_utf8_lossy(&r_csv.stderr).contains("csv_agg:"));

    let _ = fs::remove_dir_all(&dir);
    Ok(())
}
