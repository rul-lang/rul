//! End-to-end Milestone 8 Slice 8c (`v1-2-client-protocols-tls-3`) integration test for the
//! reference "Thin Native Rust Shell + Verified Rul Core" desktop host (`examples/desktop_host/`).
//!
//! Compiles `desktop_core.rls` (linked with `stdlib/{slab, json_tape, http_client, ws_frame}.rls`)
//! and the valid + faulty `CAP_NONE` AI rule plugins into native host shared libraries
//! (`.so` / `.dylib` / `.dll`), verifies cross-compilation to all 4 OS/arch targets
//! (`x86_64`, `aarch64`, `aarch64-macos`, `x86_64-windows`), and executes the
//! `#![forbid(unsafe_code)]` Rust desktop host end-to-end.

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used)]
#![deny(clippy::expect_used)]
#![deny(clippy::panic)]
#![deny(clippy::indexing_slicing)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static DESKTOP_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(tag: &str) -> Result<Self, String> {
        let seq = DESKTOP_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "rul_desktop_host_v12_{tag}_{}_{seq}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).map_err(|e| format!("create_dir_all {}: {e}", dir.display()))?;
        Ok(Self(dir))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn host_shared_lib_ext() -> &'static str {
    if cfg!(target_os = "macos") {
        "dylib"
    } else if cfg!(target_os = "windows") {
        "dll"
    } else {
        "so"
    }
}

fn run_checked(cmd: &mut Command, label: &str) -> Result<String, String> {
    let out = cmd
        .output()
        .map_err(|e| format!("failed to spawn {label}: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "{label} failed (status={:?}):\nstdout:\n{}\nstderr:\n{}",
            out.status.code(),
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

#[test]
fn test_desktop_host_v12_end_to_end_core_and_ai_plugin_isolation() -> Result<(), String> {
    let rul_bin = env!("CARGO_BIN_EXE_rul");
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let tmp = TempDirGuard::new("e2e")?;
    let ext = host_shared_lib_ext();

    let stdlib_slab = repo_root.join("stdlib/slab.rls");
    let stdlib_json = repo_root.join("stdlib/json_tape.rls");
    let stdlib_httpc = repo_root.join("stdlib/http_client.rls");
    let stdlib_ws = repo_root.join("stdlib/ws_frame.rls");
    let core_rls = repo_root.join("examples/desktop_host/rul_core/desktop_core.rls");
    let ai_good_rls = repo_root.join("examples/desktop_host/rul_core/ai_rule_plugin.rls");
    let ai_bad_rls = repo_root.join("examples/desktop_host/rul_core/ai_faulty_plugin.rls");
    let host_manifest = repo_root.join("examples/desktop_host/Cargo.toml");

    // 1. Link `desktop_core.rls` + 4 CAP_NONE stdlib modules into a verified RLFX `.rl`.
    let linked_core_rl = tmp.path().join("desktop_core.rl");
    let link_stdout = run_checked(
        Command::new(rul_bin)
            .arg("link")
            .arg("--shared")
            .arg(&stdlib_slab)
            .arg(&stdlib_json)
            .arg(&stdlib_httpc)
            .arg(&stdlib_ws)
            .arg(&core_rls)
            .arg("-o")
            .arg(&linked_core_rl),
        "rul link --shared desktop_core",
    )?;
    assert!(
        link_stdout.contains("Cap=0x0"),
        "expected CAP_NONE linked core: {link_stdout}"
    );

    // 2. Verify finite StaticCostSummary on linked core & both AI plugins via `rul check --shared`.
    for (label, path) in [
        ("desktop_core.rl", linked_core_rl.as_path()),
        ("ai_rule_plugin.rls", ai_good_rls.as_path()),
        ("ai_faulty_plugin.rls", ai_bad_rls.as_path()),
    ] {
        let check_out = run_checked(
            Command::new(rul_bin).arg("check").arg("--shared").arg(path),
            &format!("rul check --shared {label}"),
        )?;
        assert!(
            check_out.contains("Mode=shared") && check_out.contains("Cost(steps="),
            "{label} must have finite StaticCostSummary in shared mode: {check_out}"
        );
    }

    // 3. Cross-compile `desktop_core.rl` across all 4 OS/arch targets and verify binary headers.
    let targets = [
        ("x86_64", "libdesktop_core_x86.so"),
        ("aarch64", "libdesktop_core_a64.so"),
        ("aarch64-macos", "libdesktop_core_macos.dylib"),
        ("x86_64-windows", "desktop_core_win64.dll"),
    ];
    for (target, fname) in targets {
        let out_path = tmp.path().join(fname);
        let _ = run_checked(
            Command::new(rul_bin)
                .arg("build")
                .arg("--shared")
                .arg("--target")
                .arg(target)
                .arg(&linked_core_rl)
                .arg("-o")
                .arg(&out_path),
            &format!("rul build --shared --target {target}"),
        )?;
        let bytes = fs::read(&out_path).map_err(|e| format!("read {fname}: {e}"))?;
        match target {
            "x86_64" => {
                assert_eq!(bytes.get(0..4), Some(&[0x7F, b'E', b'L', b'F'][..]));
                assert_eq!(bytes.get(16..18), Some(&3u16.to_le_bytes()[..]));
                assert_eq!(bytes.get(18..20), Some(&62u16.to_le_bytes()[..]));
            }
            "aarch64" => {
                assert_eq!(bytes.get(0..4), Some(&[0x7F, b'E', b'L', b'F'][..]));
                assert_eq!(bytes.get(16..18), Some(&3u16.to_le_bytes()[..]));
                assert_eq!(bytes.get(18..20), Some(&183u16.to_le_bytes()[..]));
            }
            "aarch64-macos" => {
                assert_eq!(
                    bytes.get(0..4),
                    Some(&0xFEED_FACF_u32.to_le_bytes()[..]),
                    "expected Mach-O 64 MH_DYLIB magic"
                );
            }
            "x86_64-windows" => {
                assert_eq!(bytes.get(0..2), Some(&b"MZ"[..]));
            }
            _ => {}
        }
    }

    // 4. Build native host shared libraries for desktop_core, valid AI plugin, and faulty AI plugin.
    let core_so = tmp.path().join(format!("libdesktop_core_host.{ext}"));
    let ai_good_so = tmp.path().join(format!("libai_rule_host.{ext}"));
    let ai_bad_so = tmp.path().join(format!("libai_faulty_host.{ext}"));
    let core_hdr = tmp.path().join("desktop_core.h");

    let _ = run_checked(
        Command::new(rul_bin)
            .arg("build")
            .arg("--shared")
            .arg("--header")
            .arg(&core_hdr)
            .arg(&linked_core_rl)
            .arg("-o")
            .arg(&core_so),
        "rul build --shared host desktop_core",
    )?;
    let hdr_text = fs::read_to_string(&core_hdr).map_err(|e| format!("read header: {e}"))?;
    assert!(hdr_text.contains("rul_core_apply_json_cmd"));
    assert!(hdr_text.contains("rul_core_build_http_sync"));
    assert!(hdr_text.contains("rul_core_parse_http_and_wrap_ws"));

    let _ = run_checked(
        Command::new(rul_bin)
            .arg("build")
            .arg("--shared")
            .arg(&ai_good_rls)
            .arg("-o")
            .arg(&ai_good_so),
        "rul build --shared host ai_rule_plugin",
    )?;
    let _ = run_checked(
        Command::new(rul_bin)
            .arg("build")
            .arg("--shared")
            .arg(&ai_bad_rls)
            .arg("-o")
            .arg(&ai_bad_so),
        "rul build --shared host ai_faulty_plugin",
    )?;

    // 5. Execute the isolated `#![forbid(unsafe_code)]` Rust desktop host shell against the
    //    compiled native `.so`/`.dylib`/`.dll` core and hot-swapped AI rule plugins.
    let host_target_dir = tmp.path().join("host_target");
    let host_stdout = run_checked(
        Command::new("cargo")
            .arg("run")
            .arg("--quiet")
            .arg("--manifest-path")
            .arg(&host_manifest)
            .arg("--target-dir")
            .arg(&host_target_dir)
            .arg("--")
            .arg("--core")
            .arg(&core_so)
            .arg("--plugin")
            .arg(&ai_good_so)
            .arg("--faulty-plugin")
            .arg(&ai_bad_so),
        "cargo run examples/desktop_host",
    )?;
    assert!(
        host_stdout.contains("DESKTOP_HOST_OK live=2 total_cents=125000 top_id=101 top_priority=3"),
        "unexpected desktop_host summary: {host_stdout}"
    );
    assert!(
        host_stdout.contains(r#"ws_payload={"sync":"ok","v":12} ai_score=390000 isolated_trap=72"#),
        "unexpected desktop_host WS/AI/trap output: {host_stdout}"
    );

    Ok(())
}
