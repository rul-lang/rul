//! End-to-end CLI integration tests for `rul report-issue` (preview-by-default & confirmation-gated submit).

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used)]
#![deny(clippy::expect_used)]
#![deny(clippy::panic)]
#![deny(clippy::todo)]
#![deny(clippy::unimplemented)]
#![deny(clippy::indexing_slicing)]

use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use rul::suite10::save_rl_file;
use rul::transpiler::assemble_rls;

static CLI_ISSUE_SEQ: AtomicU64 = AtomicU64::new(0);

fn make_work_dir(label: &str) -> Result<PathBuf, String> {
    let seq = CLI_ISSUE_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "rul_cli_report_issue_{label}_{}_{seq}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).map_err(|e| format!("create work dir: {e}"))?;
    Ok(dir)
}

fn build_child_path_with_prefix(prefix_dir: &Path) -> Result<OsString, String> {
    let mut paths = vec![prefix_dir.to_path_buf()];
    if let Some(existing) = std::env::var_os("PATH") {
        paths.extend(std::env::split_paths(&existing));
    }
    std::env::join_paths(paths).map_err(|e| format!("join PATH: {e}"))
}

#[cfg(not(any(unix, windows)))]
fn install_mock_gh(_bin_dir: &Path, _args_file: &Path, _stdin_file: &Path) -> Result<(), String> {
    Err("mock gh installation is not supported on this target".to_owned())
}

#[cfg(unix)]
fn install_mock_gh(bin_dir: &Path, args_file: &Path, stdin_file: &Path) -> Result<(), String> {
    use std::os::unix::fs::PermissionsExt;
    let script = format!(
        "#!/bin/sh\nif [ \"$1\" = \"issue\" ] && [ \"$2\" = \"list\" ]; then\n  printf '[]\\n'\n  exit 0\nfi\nif [ \"$1\" = \"issue\" ] && [ \"$2\" = \"create\" ]; then\n  printf '%s\\n' \"$@\" > '{}'\n  cat > '{}'\n  printf 'https://github.com/acme/cli-app/issues/77\\n'\n  exit 0\nfi\nexit 2\n",
        args_file.display(),
        stdin_file.display()
    );
    let gh_path = bin_dir.join("gh");
    fs::write(&gh_path, script).map_err(|e| format!("write mock gh: {e}"))?;
    let mut perms = fs::metadata(&gh_path)
        .map_err(|e| format!("stat mock gh: {e}"))?
        .permissions();
    perms.set_mode(0o755);
    fs::set_permissions(&gh_path, perms).map_err(|e| format!("chmod mock gh: {e}"))?;
    Ok(())
}

#[cfg(windows)]
fn install_mock_gh(bin_dir: &Path, args_file: &Path, stdin_file: &Path) -> Result<(), String> {
    let script = format!(
        "@echo off\r\nif \"%~1\"==\"issue\" if \"%~2\"==\"list\" goto do_list\r\nif \"%~1\"==\"issue\" if \"%~2\"==\"create\" goto do_create\r\nexit /b 2\r\n:do_list\r\necho []\r\nexit /b 0\r\n:do_create\r\necho %* > \"{}\"\r\nset \"RUL_MOCK_STDIN={}\"\r\npowershell -NoProfile -NonInteractive -Command \"$i=[Console]::OpenStandardInput();$o=[IO.File]::Create($env:RUL_MOCK_STDIN);$i.CopyTo($o);$o.Dispose()\"\r\necho https://github.com/acme/cli-app/issues/77\r\nexit /b 0\r\n",
        args_file.display(),
        stdin_file.display()
    );
    let gh_path = bin_dir.join("gh.cmd");
    fs::write(&gh_path, script).map_err(|e| format!("write mock gh.cmd: {e}"))?;
    Ok(())
}

fn extract_confirm_token(text: &str) -> Result<String, String> {
    let marker = "rul-confirm-";
    let start = text
        .find(marker)
        .ok_or_else(|| format!("missing confirm_token in output: {text}"))?;
    let tok = text
        .get(start..start + marker.len() + 16)
        .ok_or_else(|| format!("truncated confirm_token in output: {text}"))?;
    Ok(tok.to_owned())
}

#[test]
fn cli_report_issue_preview_and_submit() -> Result<(), String> {
    let rul_bin = env!("CARGO_BIN_EXE_rul");
    let work = make_work_dir("e2e")?;
    let mock_bin_dir = work.join("mock_bin");
    fs::create_dir_all(&mock_bin_dir).map_err(|e| format!("create mock bin dir: {e}"))?;

    let args_file = work.join("gh_create_args.txt");
    let stdin_file = work.join("gh_create_stdin.txt");
    install_mock_gh(&mock_bin_dir, &args_file, &stdin_file)?;
    let child_path = build_child_path_with_prefix(&mock_bin_dir)?;

    // Build a valid `.rl` binary reproducer to exercise `--file <path.rl>` decompilation.
    let prog = assemble_rls(
        "cap 0x0\nnode $a = ConstI64 i64x1 const_i64=10\nnode $b = ConstI64 i64x1 const_i64=32\nnode $s = Add i64x1 a=$a b=$b\noutput $s\n",
    )
    .map_err(|e| e.to_string())?;
    let rl_file = work.join("repro.rl");
    save_rl_file(&rl_file, &prog).map_err(|e| e.to_string())?;
    let rl_file_str = rl_file.display().to_string();

    // 1. Preview-by-default (without `--submit`) using `--json`.
    let preview_out = Command::new(rul_bin)
        .current_dir(&work)
        .env("PATH", &child_path)
        .args([
            "report-issue",
            "--target",
            "project",
            "--repo",
            "acme/cli-app",
            "--project-dir",
            &work.display().to_string(),
            "--category",
            "project_test_failure",
            "--title",
            "Regression in /home/dev/cli-app",
            "--summary",
            "Test failed with API_KEY=SuperSecretKey99",
            "--expected",
            "42",
            "--actual",
            "41",
            "--log",
            "Authorization: Bearer tok_secret_xyz",
            "--file",
            &rl_file_str,
            "--json",
        ])
        .output()
        .map_err(|e| format!("run rul report-issue preview: {e}"))?;
    let preview_stdout = String::from_utf8_lossy(&preview_out.stdout);
    assert!(
        preview_out.status.success(),
        "preview failed: stdout={preview_stdout}, stderr={}",
        String::from_utf8_lossy(&preview_out.stderr)
    );
    assert!(preview_stdout.contains(r#""status":"PREVIEW_READY""#));
    assert!(preview_stdout.contains(r#""confirmation_required":true"#));
    assert!(preview_stdout.contains(r#""gh_ready":true"#));
    assert!(preview_stdout.contains("ConstI64"));
    assert!(preview_stdout.contains("<HOME>/cli-app"));
    assert!(!preview_stdout.contains("SuperSecretKey99"));
    assert!(!preview_stdout.contains("tok_secret_xyz"));
    assert!(
        !args_file.exists(),
        "preview must not invoke gh issue create"
    );

    let confirm_token = extract_confirm_token(&preview_stdout)?;

    // 2. Human-readable preview (without `--json`) also succeeds without invoking `gh issue create`.
    let human_out = Command::new(rul_bin)
        .current_dir(&work)
        .env("PATH", &child_path)
        .args([
            "report-issue",
            "--target",
            "project",
            "--repo",
            "acme/cli-app",
            "--category",
            "project_test_failure",
            "--title",
            "Human preview check",
            "--summary",
            "Summary body",
        ])
        .output()
        .map_err(|e| format!("run human preview: {e}"))?;
    let human_stdout = String::from_utf8_lossy(&human_out.stdout);
    assert!(human_out.status.success());
    assert!(human_stdout.contains("[RUL REPORT-ISSUE PREVIEW]"));
    assert!(human_stdout.contains("--submit --confirm-token rul-confirm-"));
    assert!(!args_file.exists());

    // 3. `--submit` without `--yes` fails closed (`CONFIRMATION_REQUIRED`) and does not invoke `gh issue create`.
    let no_yes = Command::new(rul_bin)
        .current_dir(&work)
        .env("PATH", &child_path)
        .args([
            "report-issue",
            "--target",
            "project",
            "--repo",
            "acme/cli-app",
            "--project-dir",
            &work.display().to_string(),
            "--category",
            "project_test_failure",
            "--title",
            "Regression in /home/dev/cli-app",
            "--summary",
            "Test failed with API_KEY=SuperSecretKey99",
            "--expected",
            "42",
            "--actual",
            "41",
            "--log",
            "Authorization: Bearer tok_secret_xyz",
            "--file",
            &rl_file_str,
            "--submit",
            "--confirm-token",
            &confirm_token,
            "--json",
        ])
        .output()
        .map_err(|e| format!("run submit without --yes: {e}"))?;
    assert!(!no_yes.status.success());
    let no_yes_stdout = String::from_utf8_lossy(&no_yes.stdout);
    assert!(no_yes_stdout.contains(r#""status":"CONFIRMATION_REQUIRED""#));
    assert!(!args_file.exists());

    // 4. `--submit --yes` with wrong `--confirm-token` fails closed (`CONFIRM_TOKEN_MISMATCH`).
    let bad_tok = Command::new(rul_bin)
        .current_dir(&work)
        .env("PATH", &child_path)
        .args([
            "report-issue",
            "--target",
            "project",
            "--repo",
            "acme/cli-app",
            "--category",
            "project_test_failure",
            "--title",
            "Regression in /home/dev/cli-app",
            "--summary",
            "Test failed with API_KEY=SuperSecretKey99",
            "--expected",
            "42",
            "--actual",
            "41",
            "--log",
            "Authorization: Bearer tok_secret_xyz",
            "--file",
            &rl_file_str,
            "--submit",
            "--confirm-token",
            "rul-confirm-0000000000000000",
            "--yes",
            "--json",
        ])
        .output()
        .map_err(|e| format!("run submit with bad token: {e}"))?;
    assert!(!bad_tok.status.success());
    let bad_tok_stdout = String::from_utf8_lossy(&bad_tok.stdout);
    assert!(bad_tok_stdout.contains(r#""status":"CONFIRM_TOKEN_MISMATCH""#));
    assert!(!args_file.exists());

    // 5. Public CLI must reject `--gh-bin` and `--git-bin` override flags.
    for forbidden in ["--gh-bin", "--git-bin"] {
        let rej = Command::new(rul_bin)
            .current_dir(&work)
            .env("PATH", &child_path)
            .args([
                "report-issue",
                forbidden,
                "/bin/true",
                "--category",
                "project_logic_bug",
                "--title",
                "x",
                "--summary",
                "y",
            ])
            .output()
            .map_err(|e| format!("run forbidden flag test: {e}"))?;
        assert!(
            !rej.status.success(),
            "CLI must reject forbidden flag {forbidden}"
        );
    }

    // 6. Full `--submit --confirm-token <tok> --yes --json` succeeds and pipes body via stdin.
    let submit_out = Command::new(rul_bin)
        .current_dir(&work)
        .env("PATH", &child_path)
        .args([
            "report-issue",
            "--target",
            "project",
            "--repo",
            "acme/cli-app",
            "--project-dir",
            &work.display().to_string(),
            "--category",
            "project_test_failure",
            "--title",
            "Regression in /home/dev/cli-app",
            "--summary",
            "Test failed with API_KEY=SuperSecretKey99",
            "--expected",
            "42",
            "--actual",
            "41",
            "--log",
            "Authorization: Bearer tok_secret_xyz",
            "--file",
            &rl_file_str,
            "--submit",
            "--confirm-token",
            &confirm_token,
            "--yes",
            "--json",
        ])
        .output()
        .map_err(|e| format!("run rul report-issue submit: {e}"))?;
    let submit_stdout = String::from_utf8_lossy(&submit_out.stdout);
    assert!(
        submit_out.status.success(),
        "submit failed: stdout={submit_stdout}, stderr={}",
        String::from_utf8_lossy(&submit_out.stderr)
    );
    assert!(submit_stdout.contains(r#""status":"ISSUE_CREATED""#));
    assert!(submit_stdout.contains("https://github.com/acme/cli-app/issues/77"));

    let captured_args = fs::read_to_string(&args_file).map_err(|e| format!("read args: {e}"))?;
    assert!(captured_args.contains("--repo=acme/cli-app"));
    assert!(captured_args.contains("--body-file=-"));

    let captured_stdin = fs::read_to_string(&stdin_file)
        .map_err(|e| format!("read stdin: {e}"))?
        .replace("\r\n", "\n");
    assert!(captured_stdin.contains("```rls\n"));
    assert!(captured_stdin.contains("ConstI64"));
    assert!(captured_stdin.contains("rul-fp:"));
    assert!(!captured_stdin.contains("SuperSecretKey99"));
    assert!(!captured_stdin.contains("tok_secret_xyz"));

    let _ = fs::remove_dir_all(&work);
    Ok(())
}
