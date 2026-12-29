//! End-to-end CLI integration tests for `--target-cpu` on `rul build` and `rul run` (Issue #141).

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used)]
#![deny(clippy::expect_used)]
#![deny(clippy::panic)]
#![deny(clippy::todo)]
#![deny(clippy::unimplemented)]
#![deny(clippy::indexing_slicing)]

use std::fs;
use std::process::Command;

use rul::aot::AotTarget;

#[test]
fn test_cli_build_and_run_target_cpu_profiles_and_fail_closed() -> Result<(), String> {
    let rul_bin = env!("CARGO_BIN_EXE_rul");
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let work_dir =
        std::env::temp_dir().join(format!("rul_cli_tcpu_{}_{nanos}", std::process::id()));
    let _ = fs::remove_dir_all(&work_dir);
    fs::create_dir_all(&work_dir).map_err(|e| e.to_string())?;

    let src_path = work_dir.join("sample.rul");
    let src = "\
cap 0x0
default fg=1 pol=simd
proof auto rule=func_sig target=0 lo=0 hi=0 witness=i64
$entry_fn = Func 0
$a = ConstI64 305419896
$b = ConstI64 7
$m = BitAnd $a 4294967295
$r1 = ShrU $m 7
$r2 = Shl $m 25
$rot = BitOr $r1 $r2
$rot_m = BitAnd $rot 4294967295
$sh = Shl $rot_m $b
End $sh
output $entry_fn
";
    fs::write(&src_path, src).map_err(|e| e.to_string())?;

    // 1. Default build vs explicit `--target-cpu=baseline` -> byte-identical binaries + metadata log.
    let exe_default = work_dir.join("out_default");
    let exe_base = work_dir.join("out_baseline");
    let exe_native = work_dir.join("out_native");

    let out_default = Command::new(rul_bin)
        .current_dir(&work_dir)
        .arg("build")
        .arg("-o")
        .arg(&exe_default)
        .arg(&src_path)
        .output()
        .map_err(|e| format!("spawn default build: {e}"))?;
    assert!(
        out_default.status.success(),
        "default build failed: {}",
        String::from_utf8_lossy(&out_default.stderr)
    );
    let stdout_default = String::from_utf8_lossy(&out_default.stdout);
    assert!(
        stdout_default.contains("[RUL BUILD OK]"),
        "{stdout_default}"
    );
    assert!(
        stdout_default.contains("TargetCpu=baseline"),
        "{stdout_default}"
    );
    assert!(
        stdout_default.contains("CpuFeatures=baseline"),
        "{stdout_default}"
    );
    assert!(stdout_default.contains("RlSha256="), "{stdout_default}");

    let out_base = Command::new(rul_bin)
        .current_dir(&work_dir)
        .arg("build")
        .arg("--target-cpu=portable")
        .arg("-o")
        .arg(&exe_base)
        .arg(&src_path)
        .output()
        .map_err(|e| format!("spawn baseline build: {e}"))?;
    assert!(
        out_base.status.success(),
        "baseline build failed: {}",
        String::from_utf8_lossy(&out_base.stderr)
    );
    let bytes_default = fs::read(&exe_default).map_err(|e| e.to_string())?;
    let bytes_base = fs::read(&exe_base).map_err(|e| e.to_string())?;
    assert_eq!(bytes_default, bytes_base);

    // 2. Native build succeeds and logs `TargetCpu=native` + deterministic `RlSha256=`.
    let out_native = Command::new(rul_bin)
        .current_dir(&work_dir)
        .arg("build")
        .arg("--target-cpu=native")
        .arg("-o")
        .arg(&exe_native)
        .arg(&src_path)
        .output()
        .map_err(|e| format!("spawn native build: {e}"))?;
    assert!(
        out_native.status.success(),
        "native build failed: {}",
        String::from_utf8_lossy(&out_native.stderr)
    );
    let stdout_native = String::from_utf8_lossy(&out_native.stdout);
    assert!(stdout_native.contains("[RUL BUILD OK]"), "{stdout_native}");
    assert!(
        stdout_native.contains("TargetCpu=native"),
        "{stdout_native}"
    );

    // 3. Explicit cross-arch profiles succeed on matching target.
    let x64_v3_out = work_dir.join("out_x64_v3");
    let out_x64_v3 = Command::new(rul_bin)
        .current_dir(&work_dir)
        .args(["build", "--target=x86_64", "--target-cpu", "x86-64-v3+sha"])
        .arg("-o")
        .arg(&x64_v3_out)
        .arg(&src_path)
        .output()
        .map_err(|e| format!("spawn x86-64-v3+sha build: {e}"))?;
    assert!(
        out_x64_v3.status.success(),
        "x86-64-v3+sha failed: {}",
        String::from_utf8_lossy(&out_x64_v3.stderr)
    );
    let a64_crypto_out = work_dir.join("out_a64_crypto");
    let out_a64_crypto = Command::new(rul_bin)
        .current_dir(&work_dir)
        .args(["build", "--target=aarch64", "--target-cpu=armv8.2-a+crypto"])
        .arg("-o")
        .arg(&a64_crypto_out)
        .arg(&src_path)
        .output()
        .map_err(|e| format!("spawn armv8.2-a+crypto build: {e}"))?;
    assert!(
        out_a64_crypto.status.success(),
        "armv8.2-a+crypto failed: {}",
        String::from_utf8_lossy(&out_a64_crypto.stderr)
    );

    // 4. Fail-closed checks: cross-compile + `--target-cpu=native`, arch mismatch, unknown profile.
    let foreign_target = if AotTarget::host().is_x86_64() {
        "aarch64"
    } else {
        "x86_64"
    };
    let out_cross_native = Command::new(rul_bin)
        .current_dir(&work_dir)
        .args(["build", "--target", foreign_target, "--target-cpu=native"])
        .arg(&src_path)
        .output()
        .map_err(|e| format!("spawn cross native: {e}"))?;
    assert!(
        !out_cross_native.status.success(),
        "cross-compile with --target-cpu=native must fail closed"
    );
    let err_cross = String::from_utf8_lossy(&out_cross_native.stderr);
    assert!(err_cross.contains("cross-compiling"), "{err_cross}");

    let out_arch_mismatch = Command::new(rul_bin)
        .current_dir(&work_dir)
        .args(["build", "--target=aarch64", "--target-cpu=x86-64-v3"])
        .arg(&src_path)
        .output()
        .map_err(|e| format!("spawn arch mismatch: {e}"))?;
    assert!(!out_arch_mismatch.status.success());

    let out_bad_cpu = Command::new(rul_bin)
        .current_dir(&work_dir)
        .args(["build", "--target-cpu=bogus-cpu"])
        .arg(&src_path)
        .output()
        .map_err(|e| format!("spawn bogus cpu: {e}"))?;
    assert!(!out_bad_cpu.status.success());

    // 5. `rul run --target-cpu=native` executes dual Tier 0 == Native AOT parity cleanly.
    let out_run = Command::new(rul_bin)
        .current_dir(&work_dir)
        .args(["run", "--target-cpu=native"])
        .arg(&src_path)
        .output()
        .map_err(|e| format!("spawn rul run native: {e}"))?;
    assert!(
        out_run.status.success(),
        "rul run --target-cpu=native failed: {}",
        String::from_utf8_lossy(&out_run.stderr)
    );
    let run_stdout = String::from_utf8_lossy(&out_run.stdout);
    assert!(run_stdout.contains("[RUL RUN OK]"), "{run_stdout}");

    let _ = fs::remove_dir_all(&work_dir);
    Ok(())
}
