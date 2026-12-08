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

    // 3b. `--target aarch64-macos` and `--target=arm64-macos` -> Mach-O 64 `MH_EXECUTE` ARM64.
    for flag_args in [
        vec!["build", "--target", "aarch64-macos", "sample.rls"],
        vec!["build", "--target=arm64-macos", "sample.rls"],
    ] {
        let out_macos = Command::new(bin)
            .current_dir(&work)
            .args(&flag_args)
            .output()
            .map_err(|e| format!("run rul {flag_args:?}: {e}"))?;
        assert!(
            out_macos.status.success(),
            "rul {flag_args:?} failed: {}",
            String::from_utf8_lossy(&out_macos.stderr)
        );
        let stdout_macos = String::from_utf8_lossy(&out_macos.stdout);
        assert!(
            stdout_macos.contains("Mach-O 64 aarch64-macos"),
            "unexpected stdout for {flag_args:?}: {stdout_macos}"
        );
        let macos_bytes = fs::read(&expected_exe).map_err(|e| format!("read Mach-O exe: {e}"))?;
        assert_eq!(
            macos_bytes.get(0..4),
            Some(&0xFEED_FACF_u32.to_le_bytes()[..])
        );
        assert_eq!(
            macos_bytes.get(4..8),
            Some(&0x0100_000C_u32.to_le_bytes()[..])
        );
        assert_eq!(macos_bytes.get(12..16), Some(&2u32.to_le_bytes()[..]));
    }

    // 3c. `--target x86_64-windows` and `--target=win64` -> PE32+ `.exe` (`build/sample.exe`).
    let expected_win_exe = work.join("build").join("sample.exe");
    for flag_args in [
        vec!["build", "--target", "x86_64-windows", "sample.rls"],
        vec!["build", "--target=win64", "sample.rls"],
    ] {
        let out_win = Command::new(bin)
            .current_dir(&work)
            .args(&flag_args)
            .output()
            .map_err(|e| format!("run rul {flag_args:?}: {e}"))?;
        assert!(
            out_win.status.success(),
            "rul {flag_args:?} failed: {}",
            String::from_utf8_lossy(&out_win.stderr)
        );
        let stdout_win = String::from_utf8_lossy(&out_win.stdout);
        assert!(
            stdout_win.contains("PE32+ x86_64-windows"),
            "unexpected stdout for {flag_args:?}: {stdout_win}"
        );
        let win_bytes = fs::read(&expected_win_exe).map_err(|e| format!("read PE32+ exe: {e}"))?;
        assert_eq!(win_bytes.get(0..2), Some(&b"MZ"[..]));
        assert_eq!(win_bytes.get(0x80..0x84), Some(&b"PE\0\0"[..]));
        assert_eq!(
            win_bytes.get(0x84..0x86),
            Some(&0x8664_u16.to_le_bytes()[..])
        );
    }

    // 4. Default (no `--target`) matches host architecture/OS.
    let out_host = Command::new(bin)
        .current_dir(&work)
        .args(["build", "sample.rls"])
        .output()
        .map_err(|e| format!("run rul build default target: {e}"))?;
    assert!(out_host.status.success());
    if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        let host_bytes = fs::read(&expected_exe).map_err(|e| format!("read host Mach-O: {e}"))?;
        assert_eq!(
            host_bytes.get(0..4),
            Some(&0xFEED_FACF_u32.to_le_bytes()[..]),
            "expected Mach-O 64 magic on macOS ARM64"
        );
    } else if cfg!(all(target_os = "windows", target_arch = "x86_64")) {
        let host_bytes =
            fs::read(&expected_win_exe).map_err(|e| format!("read host PE32+: {e}"))?;
        assert_eq!(
            host_bytes.get(0..2),
            Some(&b"MZ"[..]),
            "expected PE32+ MZ header on Windows x64"
        );
    } else {
        let expected_host_machine = if cfg!(target_arch = "aarch64") {
            183u16
        } else {
            62u16
        };
        assert_eq!(read_e_machine(&expected_exe)?, expected_host_machine);
    }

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

#[cfg(unix)]
#[test]
fn test_install_sh_clean_extraction_and_sha256_verification() -> Result<(), String> {
    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let install_sh = repo_root.join("install.sh");
    let work = tmp_dir("install_sh");
    let stage = work.join("stage");
    let dist = work.join("dist");
    let install_dir = work.join("bin");
    fs::create_dir_all(&stage).map_err(|e| format!("create stage: {e}"))?;
    fs::create_dir_all(&dist).map_err(|e| format!("create dist: {e}"))?;

    let tarball_name = if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        "rul-macos-aarch64.tar.gz"
    } else if cfg!(target_arch = "aarch64") {
        "rul-linux-aarch64.tar.gz"
    } else {
        "rul-linux-x86_64.tar.gz"
    };

    // Populate mock release archive matching `.github/workflows/release.yml`
    for bin_name in ["rul", "rul-mcp", "rul-bench"] {
        let p = stage.join(bin_name);
        fs::write(&p, format!("#!/usr/bin/env sh\necho {bin_name}-ok\n"))
            .map_err(|e| format!("write {bin_name}: {e}"))?;
    }
    for doc_name in ["LICENSE-MIT", "LICENSE-APACHE", "NOTICE", "README.md"] {
        fs::write(stage.join(doc_name), format!("{doc_name} content\n"))
            .map_err(|e| format!("write {doc_name}: {e}"))?;
    }

    let tarball_path = dist.join(tarball_name);
    let tar_status = Command::new("tar")
        .arg("-C")
        .arg(&stage)
        .arg("-czf")
        .arg(&tarball_path)
        .args([
            "rul",
            "rul-mcp",
            "rul-bench",
            "LICENSE-MIT",
            "LICENSE-APACHE",
            "NOTICE",
            "README.md",
        ])
        .status()
        .map_err(|e| format!("run tar: {e}"))?;
    assert!(tar_status.success(), "tar packaging failed");

    let sha_out = match Command::new("sha256sum")
        .current_dir(&dist)
        .arg(tarball_name)
        .output()
    {
        Ok(out) if out.status.success() => out,
        _ => Command::new("shasum")
            .current_dir(&dist)
            .args(["-a", "256", tarball_name])
            .output()
            .map_err(|e| format!("run sha256sum/shasum: {e}"))?,
    };
    assert!(sha_out.status.success(), "sha256sum/shasum failed");
    let sha_path = dist.join(format!("{tarball_name}.sha256"));
    fs::write(&sha_path, &sha_out.stdout).map_err(|e| format!("write .sha256: {e}"))?;

    let base_url = format!("file://{}", dist.display());

    // 1. Happy path: valid tarball + valid .sha256 installs ONLY the 3 executables
    let ok_out = Command::new("sh")
        .arg(&install_sh)
        .env("RUL_INSTALL_DIR", &install_dir)
        .env("RUL_RELEASE_BASE_URL", &base_url)
        .output()
        .map_err(|e| format!("run install.sh happy path: {e}"))?;
    if !ok_out.status.success() {
        let _ = fs::remove_dir_all(&work);
        return Err(format!(
            "install.sh failed:\nstdout={}\nstderr={}",
            String::from_utf8_lossy(&ok_out.stdout),
            String::from_utf8_lossy(&ok_out.stderr)
        ));
    }

    for bin_name in ["rul", "rul-mcp", "rul-bench"] {
        let installed = install_dir.join(bin_name);
        assert!(installed.is_file(), "missing installed binary {bin_name}");
        let out = Command::new(&installed)
            .output()
            .map_err(|e| format!("exec installed {bin_name}: {e}"))?;
        assert!(out.status.success(), "installed {bin_name} not executable");
        assert_eq!(
            String::from_utf8_lossy(&out.stdout).trim(),
            format!("{bin_name}-ok")
        );
    }
    // Verify documentation/license files from the tarball NEVER pollute `$INSTALL_DIR`
    for doc_name in ["LICENSE-MIT", "LICENSE-APACHE", "NOTICE", "README.md"] {
        assert!(
            !install_dir.join(doc_name).exists(),
            "{doc_name} must not pollute INSTALL_DIR"
        );
    }

    // 2. Tampered .sha256 MUST fail closed before installing
    fs::write(
        &sha_path,
        format!(
            "0000000000000000000000000000000000000000000000000000000000000000  {tarball_name}\n"
        ),
    )
    .map_err(|e| format!("tamper .sha256: {e}"))?;
    let bad_dir = work.join("bad_bin");
    let bad_out = Command::new("sh")
        .arg(&install_sh)
        .env("RUL_INSTALL_DIR", &bad_dir)
        .env("RUL_RELEASE_BASE_URL", &base_url)
        .output()
        .map_err(|e| format!("run install.sh tampered checksum: {e}"))?;
    assert!(
        !bad_out.status.success(),
        "install.sh must fail closed on tampered .sha256"
    );
    assert!(
        !bad_dir.join("rul").exists(),
        "tampered archive must not install rul"
    );

    let _ = fs::remove_dir_all(&work);
    Ok(())
}
