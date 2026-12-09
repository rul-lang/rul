//! End-to-end CLI (`rul check --shared`, `rul link --shared`, `rul build --shared --header -o`)
//! and MCP (`rul_link_modules(shared: true)`, `rul_compile_standalone(shared: true, header_path)`)
//! integration tests for `v1.1` Section 5d (`RLFX` v1) shared libraries.

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used)]
#![deny(clippy::expect_used)]
#![deny(clippy::panic)]
#![deny(clippy::indexing_slicing)]

use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

static CLI_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn unique_dir(tag: &str) -> Result<PathBuf, String> {
    let seq = CLI_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("rul_cli_v11_{tag}_{}_{seq}", std::process::id()));
    fs::create_dir_all(&dir).map_err(|e| format!("create_dir_all: {e}"))?;
    Ok(dir)
}

const HELPER_MOD_RLS: &str = r#"
cap NONE
export func math::mul3 0
proof 1 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 2 rule=func_region_effect func=0 slot=none pre=owned post=owned
node $f0 = Func i64x1 a=0 b=0
node $x = LocalGet i64x1 a=0 b=0
node $three = ConstI64 i64x1 const_i64=3
node $y = Mul i64x1 a=$x b=$three
node $e0 = End i64x1 a=$y b=1
output $f0
"#;

const API_MOD_RLS: &str = r#"
cap NONE
import func math::mul3 0
c_export 0 func=1 sym="rul_cli_triple_plus" params=i64,i64 ret=i64
proof 1 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 2 rule=func_sig target=1 lo=2 hi=i64,i64 witness=i64
proof 3 rule=func_region_effect func=0 slot=none pre=owned post=owned
proof 4 rule=func_region_effect func=1 slot=none pre=owned post=owned
node $f1 = Func i64x1 a=1 b=0
node $a = LocalGet i64x1 a=0 b=0
node $b = LocalGet i64x1 a=1 b=0
node $t = Call i64x1 a=0 b=$a c=none
node $r = Add i64x1 a=$t b=$b
node $e1 = End i64x1 a=$r b=1
output $f1
"#;

#[test]
fn test_cli_v11_shared_link_check_build_and_dlopen() -> Result<(), String> {
    let rul_bin = env!("CARGO_BIN_EXE_rul");
    let dir = unique_dir("cli")?;
    let helper_path = dir.join("helper.rls");
    let api_path = dir.join("api.rls");
    let linked_rl = dir.join("libdemo.rl");
    let so_x86 = dir.join("libdemo_x86.so");
    let so_a64 = dir.join("libdemo_a64.so");
    let hdr_path = dir.join("demo.h");

    fs::write(&helper_path, HELPER_MOD_RLS).map_err(|e| format!("write helper: {e}"))?;
    fs::write(&api_path, API_MOD_RLS).map_err(|e| format!("write api: {e}"))?;

    // 1. `rul link --shared`
    let link_out = Command::new(rul_bin)
        .arg("link")
        .arg("--shared")
        .arg(&helper_path)
        .arg(&api_path)
        .arg("-o")
        .arg(&linked_rl)
        .output()
        .map_err(|e| format!("run rul link --shared: {e}"))?;
    if !link_out.status.success() {
        let _ = fs::remove_dir_all(&dir);
        return Err(format!(
            "rul link --shared failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&link_out.stdout),
            String::from_utf8_lossy(&link_out.stderr)
        ));
    }

    // 2. `rul check --shared`
    let check_out = Command::new(rul_bin)
        .arg("check")
        .arg("--shared")
        .arg(&linked_rl)
        .output()
        .map_err(|e| format!("run rul check --shared: {e}"))?;
    if !check_out.status.success() {
        let _ = fs::remove_dir_all(&dir);
        return Err(format!(
            "rul check --shared failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&check_out.stdout),
            String::from_utf8_lossy(&check_out.stderr)
        ));
    }
    let check_stdout = String::from_utf8_lossy(&check_out.stdout);
    assert!(check_stdout.contains("Mode=shared"));

    // 3. `rul build --shared --header <hdr> -o <so> --target x86_64` AND `--target aarch64`
    for (target, out_so) in [("x86_64", &so_x86), ("aarch64", &so_a64)] {
        let build_out = Command::new(rul_bin)
            .arg("build")
            .arg("--shared")
            .arg("--header")
            .arg(&hdr_path)
            .arg("-o")
            .arg(out_so)
            .arg("--target")
            .arg(target)
            .arg(&linked_rl)
            .output()
            .map_err(|e| format!("run rul build --shared --target {target}: {e}"))?;
        if !build_out.status.success() {
            let _ = fs::remove_dir_all(&dir);
            return Err(format!(
                "rul build --shared --target {target} failed:\nstdout: {}\nstderr: {}",
                String::from_utf8_lossy(&build_out.stdout),
                String::from_utf8_lossy(&build_out.stderr)
            ));
        }
        let so_bytes = fs::read(out_so).map_err(|e| format!("read {target} .so: {e}"))?;
        assert_eq!(so_bytes.get(0..4), Some(&[0x7F, b'E', b'L', b'F'][..]));
        assert_eq!(so_bytes.get(16..18), Some(&3u16.to_le_bytes()[..])); // ET_DYN
        let expected_machine: u16 = if target == "aarch64" { 183 } else { 62 };
        assert_eq!(
            so_bytes.get(18..20),
            Some(&expected_machine.to_le_bytes()[..])
        );
    }

    // 3b. Cross-compile `aarch64-macos` `.dylib` via CLI (both explicit `-o` and default `build/lib<stem>.dylib`).
    let dylib_macos = dir.join("libdemo_macos.dylib");
    let build_macos = Command::new(rul_bin)
        .arg("build")
        .arg("--shared")
        .arg("-o")
        .arg(&dylib_macos)
        .arg("--target")
        .arg("aarch64-macos")
        .arg(&linked_rl)
        .output()
        .map_err(|e| format!("run rul build --shared --target aarch64-macos: {e}"))?;
    assert!(
        build_macos.status.success(),
        "rul build --shared --target aarch64-macos failed: {}",
        String::from_utf8_lossy(&build_macos.stderr)
    );
    let macos_bytes =
        fs::read(&dylib_macos).map_err(|e| format!("read aarch64-macos .dylib: {e}"))?;
    assert_eq!(
        macos_bytes.get(0..4),
        Some(&0xFEED_FACF_u32.to_le_bytes()[..]),
        "expected MH_MAGIC_64"
    );
    assert_eq!(
        macos_bytes.get(12..16),
        Some(&6u32.to_le_bytes()[..]),
        "expected MH_DYLIB"
    );

    let default_macos = Command::new(rul_bin)
        .current_dir(&dir)
        .arg("build")
        .arg("--shared")
        .arg("--target")
        .arg("aarch64-macos")
        .arg(&linked_rl)
        .output()
        .map_err(|e| format!("run default rul build --shared --target aarch64-macos: {e}"))?;
    assert!(
        default_macos.status.success(),
        "default rul build --shared --target aarch64-macos failed: {}",
        String::from_utf8_lossy(&default_macos.stderr)
    );
    let default_dylib = dir.join("build").join("liblibdemo.dylib");
    let default_bytes = fs::read(&default_dylib)
        .map_err(|e| format!("read default build/liblibdemo.dylib: {e}"))?;
    assert_eq!(
        default_bytes.get(0..4),
        Some(&0xFEED_FACF_u32.to_le_bytes()[..]),
        "expected MH_MAGIC_64 for default dylib"
    );
    assert_eq!(
        default_bytes.get(12..16),
        Some(&6u32.to_le_bytes()[..]),
        "expected MH_DYLIB for default dylib"
    );
    assert!(
        macos_bytes
            .windows(b"@rpath/libdemo_macos.dylib\0".len())
            .any(|w| w == b"@rpath/libdemo_macos.dylib\0"),
        "expected LC_ID_DYLIB @rpath/libdemo_macos.dylib"
    );
    assert!(
        default_bytes
            .windows(b"@rpath/liblibdemo.dylib\0".len())
            .any(|w| w == b"@rpath/liblibdemo.dylib\0"),
        "expected LC_ID_DYLIB @rpath/liblibdemo.dylib"
    );

    let hdr_text = fs::read_to_string(&hdr_path).map_err(|e| format!("read header: {e}"))?;
    assert!(hdr_text.contains("rul_abi_result_t rul_cli_triple_plus(int64_t arg0, int64_t arg1);"));

    // 3c. Cross-compile `x86_64-windows` `.dll` via CLI (both explicit `-o` and default `build/<stem>.dll`).
    let dll_win = dir.join("demo_win.dll");
    let out_win = Command::new(rul_bin)
        .current_dir(&dir)
        .args([
            "build",
            "--shared",
            "--target",
            "x86_64-windows",
            "-o",
            dll_win.to_str().ok_or("utf8 dll_win")?,
            linked_rl.to_str().ok_or("utf8 linked_rl")?,
        ])
        .output()
        .map_err(|e| format!("run rul build --shared x86_64-windows: {e}"))?;
    assert!(
        out_win.status.success(),
        "rul build --shared x86_64-windows failed:\nstderr: {}",
        String::from_utf8_lossy(&out_win.stderr)
    );
    let win_stdout = String::from_utf8_lossy(&out_win.stdout);
    assert!(
        win_stdout.contains("[RUL BUILD SHARED OK]")
            && win_stdout.contains("PE32+ DLL x86_64-windows"),
        "unexpected x86_64-windows shared build stdout: {win_stdout}"
    );
    let win_dll_bytes = fs::read(&dll_win).map_err(|e| format!("read demo_win.dll: {e}"))?;
    assert_eq!(win_dll_bytes.get(0..2), Some(&b"MZ"[..]));
    assert_eq!(win_dll_bytes.get(0x80..0x84), Some(&b"PE\0\0"[..]));
    assert_eq!(
        win_dll_bytes.get(0x84..0x86),
        Some(&0x8664_u16.to_le_bytes()[..])
    );

    let out_win_def = Command::new(rul_bin)
        .current_dir(&dir)
        .args([
            "build",
            "--shared",
            "--target=win64",
            linked_rl.to_str().ok_or("utf8 linked_rl")?,
        ])
        .output()
        .map_err(|e| format!("run rul build --shared --target=win64 default: {e}"))?;
    assert!(
        out_win_def.status.success(),
        "rul build --shared --target=win64 default failed: {}",
        String::from_utf8_lossy(&out_win_def.stderr)
    );
    let def_win_dll = dir.join("build").join("libdemo.dll");
    let def_win_bytes =
        fs::read(&def_win_dll).map_err(|e| format!("read default build/libdemo.dll: {e}"))?;
    assert_eq!(def_win_bytes.get(0..2), Some(&b"MZ"[..]));

    // 4. Execute host shared library (`.so` on Linux, `.dylib` on macOS, `.dll` on Windows) from a compiled C harness!
    let host_so = if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        &dylib_macos
    } else if cfg!(all(target_os = "windows", target_arch = "x86_64")) {
        &dll_win
    } else if cfg!(target_arch = "aarch64") {
        &so_a64
    } else {
        &so_x86
    };
    let host_c = dir.join("cli_host.c");
    let host_bin = dir.join(if cfg!(windows) {
        "cli_host.exe"
    } else {
        "cli_host"
    });
    fs::write(
        &host_c,
        r#"
#ifdef _WIN32
#include <windows.h>
#define DL_OPEN(p) ((void *)LoadLibraryA(p))
#define DL_SYM(h, s) ((void *)GetProcAddress((HMODULE)(h), (s)))
#define DL_CLOSE(h) FreeLibrary((HMODULE)(h))
#else
#include <dlfcn.h>
#define DL_OPEN(p) dlopen((p), RTLD_NOW | RTLD_LOCAL)
#define DL_SYM(h, s) dlsym((h), (s))
#define DL_CLOSE(h) dlclose(h)
#endif
#include <stdio.h>
#include "demo.h"

int main(int argc, char **argv) {
    if (argc != 2) return 1;
    void *h = DL_OPEN(argv[1]);
    if (!h) { fprintf(stderr, "load library failed\n"); return 2; }
    typedef rul_abi_result_t (*fn_t)(int64_t, int64_t);
    fn_t f = (fn_t)DL_SYM(h, "rul_cli_triple_plus");
    if (!f) return 3;
    rul_abi_result_t r = f(12, 6);
    DL_CLOSE(h);
    if (r.status != 0 || r.reserved != 0 || r.bits != 42ULL) return 4;
    return 0;
}
"#,
    )
    .map_err(|e| format!("write cli_host.c: {e}"))?;
    let cc_candidates: &[&str] = if cfg!(windows) {
        &["clang", "gcc", "cc"]
    } else {
        &["cc", "clang", "gcc"]
    };
    let mut cc_out_opt = None;
    for &cc in cc_candidates {
        let mut cmd = Command::new(cc);
        cmd.arg("-O2")
            .arg("-I")
            .arg(&dir)
            .arg(&host_c)
            .arg("-o")
            .arg(&host_bin);
        if !cfg!(windows) {
            cmd.arg("-ldl");
        }
        if let Ok(out) = cmd.output() {
            cc_out_opt = Some(out);
            break;
        }
    }
    let cc_out = cc_out_opt.ok_or_else(|| "no C compiler (cc/clang/gcc) found".to_owned())?;
    if !cc_out.status.success() {
        let _ = fs::remove_dir_all(&dir);
        return Err(format!(
            "cc cli_host failed:\n{}",
            String::from_utf8_lossy(&cc_out.stderr)
        ));
    }
    let run_out = Command::new(&host_bin)
        .arg(host_so)
        .output()
        .map_err(|e| format!("run cli_host: {e}"))?;
    let _ = fs::remove_dir_all(&dir);
    if !run_out.status.success() {
        return Err(format!(
            "cli_host failed (code {:?}):\n{}",
            run_out.status.code(),
            String::from_utf8_lossy(&run_out.stderr)
        ));
    }
    Ok(())
}

#[test]
fn test_mcp_v11_shared_link_and_compile_end_to_end() -> Result<(), String> {
    let mcp_bin = env!("CARGO_BIN_EXE_rul-mcp");
    let dir = unique_dir("mcp")?;
    let linked_rl = dir.join("mcp_shared.rl");
    let so_path = dir.join("libmcp_shared.so");
    let hdr_path = dir.join("mcp_shared.h");

    let esc = |s: &str| -> String {
        let mut out = String::with_capacity(s.len() + 16);
        for ch in s.chars() {
            match ch {
                '\\' => out.push_str("\\\\"),
                '"' => out.push_str("\\\""),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                other => out.push(other),
            }
        }
        out
    };

    let req_init = r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"test","version":"1.0"}}}"#;
    let req_link = format!(
        r#"{{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{{"name":"rul_link_modules","arguments":{{"modules":["{}","{}"],"shared":true,"include_linked_rls":false,"output_rl_path":"{}"}}}}}}"#,
        esc(HELPER_MOD_RLS),
        esc(API_MOD_RLS),
        esc(&linked_rl.display().to_string()),
    );
    let req_compile = format!(
        r#"{{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{{"name":"rul_compile_standalone","arguments":{{"rl_path":"{}","output_path":"{}","shared":true,"header_path":"{}"}}}}}}"#,
        esc(&linked_rl.display().to_string()),
        esc(&so_path.display().to_string()),
        esc(&hdr_path.display().to_string()),
    );

    let mut child = Command::new(mcp_bin)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("spawn rul-mcp: {e}"))?;

    if let Some(mut stdin) = child.stdin.take() {
        writeln!(stdin, "{req_init}").map_err(|e| format!("write init: {e}"))?;
        writeln!(stdin, "{req_link}").map_err(|e| format!("write link: {e}"))?;
        writeln!(stdin, "{req_compile}").map_err(|e| format!("write compile: {e}"))?;
    }
    let output = child
        .wait_with_output()
        .map_err(|e| format!("wait rul-mcp: {e}"))?;
    if !output.status.success() {
        let _ = fs::remove_dir_all(&dir);
        return Err(format!(
            "rul-mcp failed:\n{}",
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    let lines: Vec<&str> = stdout.lines().collect();
    if lines.len() < 3 {
        let _ = fs::remove_dir_all(&dir);
        return Err(format!("expected 3 JSON-RPC responses, got:\n{stdout}"));
    }
    assert!(lines
        .get(1)
        .is_some_and(|l| l.contains("LINKED_OK") && l.contains("\"isError\":false")));
    assert!(lines.get(2).is_some_and(
        |l| l.contains("AOT_ELF64_SHARED_COMPILED") && l.contains("\"isError\":false")
    ));
    assert!(so_path.exists());
    assert!(hdr_path.exists());
    let hdr = fs::read_to_string(&hdr_path).map_err(|e| format!("read mcp header: {e}"))?;
    assert!(hdr.contains("rul_cli_triple_plus"));

    let _ = fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn test_cli_v11_toolchain_version_binaries_match_crate_version() -> Result<(), String> {
    let expected = env!("CARGO_PKG_VERSION");
    assert_eq!(expected, "1.2.0");

    for (label, bin) in [
        ("rul", env!("CARGO_BIN_EXE_rul")),
        ("rul-bench", env!("CARGO_BIN_EXE_rul-bench")),
    ] {
        let out = Command::new(bin)
            .arg("--version")
            .output()
            .map_err(|e| format!("run {label} --version: {e}"))?;
        if !out.status.success() {
            return Err(format!(
                "{label} --version failed:\nstdout: {}\nstderr: {}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            ));
        }
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            stdout.contains(expected),
            "{label} --version output '{stdout}' missing expected version '{expected}'"
        );
    }

    Ok(())
}
