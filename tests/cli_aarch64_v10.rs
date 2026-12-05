//! CLI integration tests for `rul build [--target x86_64|aarch64]` (Milestone 6a / v1.0).

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used)]
#![deny(clippy::expect_used)]
#![deny(clippy::panic)]
#![deny(clippy::indexing_slicing)]

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static CLI_V10_SEQ: AtomicU64 = AtomicU64::new(0);

fn tmp_dir(tag: &str) -> PathBuf {
    let seq = CLI_V10_SEQ.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!("rul_cli_v10_{tag}_{}_{seq}", std::process::id()))
}

fn read_e_machine(elf_path: &PathBuf) -> Result<u16, String> {
    let bytes = fs::read(elf_path).map_err(|e| format!("read {}: {e}", elf_path.display()))?;
    let pair: [u8; 2] = bytes
        .get(18..20)
        .and_then(|s| s.try_into().ok())
        .ok_or_else(|| {
            format!(
                "ELF {} too small ({} bytes)",
                elf_path.display(),
                bytes.len()
            )
        })?;
    Ok(u16::from_le_bytes(pair))
}

#[test]
fn test_cli_build_target_flags_and_rejection() -> Result<(), String> {
    let bin = env!("CARGO_BIN_EXE_rul");
    let work = tmp_dir("build_target");
    fs::create_dir_all(&work).map_err(|e| format!("create tmp dir: {e}"))?;

    let rls_file = work.join("sample.rls");
    let rls_src = "\
cap NONE
arena 0 len=64 lane=f64x8 mut=false
node $a = ArenaInput f64x8 fg=1 pol=simd proof=0 tok=read(0,1) a=0 b=1
node $k = ConstF64 f64x8 fg=1 pol=simd proof=0 tok=pure const=3.0
node $p = Mul f64x8 fg=1 pol=simd proof=0 tok=pure a=$a b=$k
node $s = ReduceSum f64x1 fg=1 pol=simd proof=0 tok=pure a=$p b=0
output $s
";
    fs::write(&rls_file, rls_src).map_err(|e| format!("write sample.rls: {e}"))?;

    let expected_exe = work.join("build").join("sample");

    // 1. `--target aarch64` -> EM_AARCH64 (183).
    let out_a64 = Command::new(bin)
        .current_dir(&work)
        .args(["build", "--target", "aarch64", "sample.rls"])
        .output()
        .map_err(|e| format!("run rul build --target aarch64: {e}"))?;
    if !out_a64.status.success() {
        let _ = fs::remove_dir_all(&work);
        return Err(format!(
            "rul build --target aarch64 failed: {}",
            String::from_utf8_lossy(&out_a64.stderr)
        ));
    }
    let stdout_a64 = String::from_utf8_lossy(&out_a64.stdout);
    assert!(
        stdout_a64.contains("ELF64 aarch64") && stdout_a64.contains("SIMD=true"),
        "unexpected stdout for --target aarch64: {stdout_a64}"
    );
    assert_eq!(read_e_machine(&expected_exe)?, 183);

    // 2. `--target=arm64` alias -> EM_AARCH64 (183).
    let out_arm64 = Command::new(bin)
        .current_dir(&work)
        .args(["build", "--target=arm64", "sample.rls"])
        .output()
        .map_err(|e| format!("run rul build --target=arm64: {e}"))?;
    assert!(out_arm64.status.success());
    assert_eq!(read_e_machine(&expected_exe)?, 183);

    // 3. `--target x86_64` -> EM_X86_64 (62).
    let out_x64 = Command::new(bin)
        .current_dir(&work)
        .args(["build", "--target", "x86_64", "sample.rls"])
        .output()
        .map_err(|e| format!("run rul build --target x86_64: {e}"))?;
    assert!(out_x64.status.success());
    let stdout_x64 = String::from_utf8_lossy(&out_x64.stdout);
    assert!(
        stdout_x64.contains("ELF64 x86_64"),
        "unexpected stdout for --target x86_64: {stdout_x64}"
    );
    assert_eq!(read_e_machine(&expected_exe)?, 62);

    // 4. Default (no `--target`) matches host architecture.
    let out_host = Command::new(bin)
        .current_dir(&work)
        .args(["build", "sample.rls"])
        .output()
        .map_err(|e| format!("run rul build default target: {e}"))?;
    assert!(out_host.status.success());
    let expected_host_machine = if cfg!(target_arch = "aarch64") {
        183u16
    } else {
        62u16
    };
    assert_eq!(read_e_machine(&expected_exe)?, expected_host_machine);

    // 5. Unknown target rejected with clear diagnostic.
    let out_bad = Command::new(bin)
        .current_dir(&work)
        .args(["build", "--target", "riscv64", "sample.rls"])
        .output()
        .map_err(|e| format!("run rul build --target riscv64: {e}"))?;
    assert!(!out_bad.status.success());
    let stderr_bad = String::from_utf8_lossy(&out_bad.stderr);
    assert!(
        stderr_bad.contains("unknown target"),
        "expected clear unknown target diagnostic, got: {stderr_bad}"
    );

    let _ = fs::remove_dir_all(&work);
    Ok(())
}
