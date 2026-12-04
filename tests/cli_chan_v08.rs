//! CLI integration tests for Milestone 4a (`v0.8`) bounded MPMC channels (`rul run --diff-ro`, `rul check`, `rul link`).

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used)]
#![deny(clippy::expect_used)]
#![deny(clippy::panic)]
#![deny(clippy::indexing_slicing)]

use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static CLI_CHAN_SEQ: AtomicU64 = AtomicU64::new(0);

#[test]
fn test_v08_scalar_channels_tier0_vs_aot_cli_diff_ro() -> Result<(), String> {
    let tmp_dir = std::env::temp_dir().join(format!(
        "rul_v08_cli_chan_{}_{}",
        std::process::id(),
        CLI_CHAN_SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).map_err(|e| format!("mkdir: {e}"))?;

    let diff_ro_src = r#"
cap TASK
chan 0 cap=4 kind=i64
node $a = ConstI64 i64x1 const_i64=100
node $b = ConstI64 i64x1 const_i64=-32
node $s0 = ChanTrySend i64x1 a=0 b=$a
node $s1 = ChanTrySend i64x1 a=0 b=$b
node $r0 = ChanTryRecv i64x1 a=0 b=0
node $v0 = ChanRecvVal i64x1 a=0 b=0
node $r1 = ChanTryRecv i64x1 a=0 b=0
node $v1 = ChanRecvVal i64x1 a=0 b=0
node $sum = Add i64x1 a=$v0 b=$v1
output $sum
"#;
    let rls_path = tmp_dir.join("chan_diff_ro.rls");
    std::fs::write(&rls_path, diff_ro_src).map_err(|e| format!("write rls: {e}"))?;

    let rul_bin = env!("CARGO_BIN_EXE_rul");

    // 1. `rul check` passes on pure CAP_TASK program.
    let chk = Command::new(rul_bin)
        .arg("check")
        .arg(&rls_path)
        .output()
        .map_err(|e| format!("spawn rul check: {e}"))?;
    if !chk.status.success() {
        let _ = std::fs::remove_dir_all(&tmp_dir);
        return Err(format!(
            "rul check failed: stdout={}, stderr={}",
            String::from_utf8_lossy(&chk.stdout),
            String::from_utf8_lossy(&chk.stderr)
        ));
    }

    // 2. `rul run` (default dual Tier 0 == ELF64 AOT mode since CAP_TASK is outside CAP_OS_IO_MASK).
    let run_default = Command::new(rul_bin)
        .arg("run")
        .arg(&rls_path)
        .output()
        .map_err(|e| format!("spawn rul run: {e}"))?;
    if !run_default.status.success() {
        let _ = std::fs::remove_dir_all(&tmp_dir);
        return Err(format!(
            "rul run failed: stdout={}, stderr={}",
            String::from_utf8_lossy(&run_default.stdout),
            String::from_utf8_lossy(&run_default.stderr)
        ));
    }
    let default_stdout = String::from_utf8_lossy(&run_default.stdout);
    if !default_stdout.contains("68") {
        let _ = std::fs::remove_dir_all(&tmp_dir);
        return Err(format!(
            "expected result 68 in rul run stdout, got: {default_stdout}"
        ));
    }

    // 3. `rul run --diff-ro` passes bit-for-bit on CAP_TASK program.
    let run_diff_ro = Command::new(rul_bin)
        .arg("run")
        .arg("--diff-ro")
        .arg(&rls_path)
        .output()
        .map_err(|e| format!("spawn rul run --diff-ro: {e}"))?;
    let _ = std::fs::remove_dir_all(&tmp_dir);
    if !run_diff_ro.status.success() {
        return Err(format!(
            "rul run --diff-ro failed: stdout={}, stderr={}",
            String::from_utf8_lossy(&run_diff_ro.stdout),
            String::from_utf8_lossy(&run_diff_ro.stderr)
        ));
    }

    Ok(())
}
