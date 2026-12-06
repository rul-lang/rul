//! Milestone 3d (`v0.7`): Standalone native `cat`, `wc`, `grep`, and columnar SIMD `csv_agg`
//! exit programs (`--cap 0x118`), `Tier 0 == ELF64 AOT == rustc -O` differential verification,
//! release `<= 2.0x` performance gate, release `O(N)` verify/link/codegen linearity gate, and
//! `91`-opcode / `12`-proof-rule normative specification consistency test.

use std::ffi::OsStr;
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{Read, Write as _};
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use crate::aot::{
    compile_rl_to_executable, compile_to_elf64_bytes, run_compiled_executable_with_io,
    AotCompileReport,
};
use crate::bytecode::{
    Opcode, ProofRuleKind, RulProgram, CAP_CLOCK, CAP_DIVERGE, CAP_FS_READ, CAP_FS_WRITE, CAP_NET,
    CAP_NONE, CAP_STDIO,
};
use crate::engine::{execute_tier0_with_io, Tier0IoEnv};
use crate::linker::{link_modules, LinkOptions};
use crate::transpiler::{assemble_rls, program_to_rls};
use crate::verifier::{verify_module, verify_program};

const V07_EXIT_CAP: u64 = CAP_STDIO | CAP_FS_READ | CAP_DIVERGE; // 0x118

static EXIT_TEST_SEQ: AtomicU64 = AtomicU64::new(0);

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn unique_tmp_path(tag: &str, ext: &str) -> PathBuf {
    let seq = EXIT_TEST_SEQ.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "rul_v07_exit_{tag}_{}_{seq}{ext}",
        std::process::id()
    ))
}

fn unique_tmp_dir(tag: &str) -> Result<PathBuf, String> {
    let dir = unique_tmp_path(tag, "_dir");
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).map_err(|e| format!("create dir {}: {e}", dir.display()))?;
    Ok(dir)
}

fn load_and_verify_module(rel_path: &str) -> Result<RulProgram, String> {
    let full = repo_root().join(rel_path);
    let src = fs::read_to_string(&full).map_err(|e| format!("read {}: {e}", full.display()))?;
    let prog = assemble_rls(&src).map_err(|e| format!("assemble {rel_path}: {e}"))?;
    verify_module(&prog).map_err(|e| format!("verify_module({rel_path}): {e}"))?;
    let rl_bytes = prog.to_rl_bytes();
    let decoded =
        RulProgram::from_rl_bytes(&rl_bytes).map_err(|e| format!("decode {rel_path}: {e}"))?;
    if decoded != prog {
        return Err(format!("{rel_path}: .rl binary round-trip mismatch"));
    }
    let rls_rt = program_to_rls(&decoded);
    let reassembled = assemble_rls(&rls_rt).map_err(|e| format!("reassemble {rel_path}: {e}"))?;
    if reassembled != prog {
        return Err(format!("{rel_path}: .rls round-trip mismatch"));
    }
    Ok(prog)
}

fn link_v07_program(
    mod_paths: &[&str],
    entry_export: &str,
) -> Result<(RulProgram, AotCompileReport), String> {
    let mut mods = Vec::with_capacity(mod_paths.len());
    for &p in mod_paths {
        mods.push(load_and_verify_module(p)?);
    }
    let link_rep = link_modules(
        &mods,
        &LinkOptions {
            entry_export: Some(entry_export.to_owned()),
            capability_mask: Some(V07_EXIT_CAP),
        },
    )
    .map_err(|e| format!("link {entry_export}: {e}"))?;
    let prog = link_rep.program;
    assert_eq!(
        prog.capability_mask, V07_EXIT_CAP,
        "{entry_export} must be linked with exact capability mask 0x118"
    );
    assert_eq!(
        prog.capability_mask & (CAP_FS_WRITE | CAP_NET | CAP_CLOCK),
        0,
        "{entry_export} must not declare CAP_FS_WRITE, CAP_NET, or CAP_CLOCK"
    );
    verify_program(&prog).map_err(|e| format!("verify linked {entry_export}: {e}"))?;
    let (_elf, aot_rep) =
        compile_to_elf64_bytes(&prog).map_err(|e| format!("compile {entry_export}: {e}"))?;
    Ok((prog, aot_rep))
}

fn compile_rust_ref(rel_rs: &str, tag: &str) -> Result<PathBuf, String> {
    let rs_path = repo_root().join(rel_rs);
    let out_exe = unique_tmp_path(tag, "_rs_bin");
    let out = Command::new("rustc")
        .arg("-O")
        .arg(&rs_path)
        .arg("-o")
        .arg(&out_exe)
        .output()
        .map_err(|e| format!("invoke rustc -O {}: {e}", rs_path.display()))?;
    if !out.status.success() {
        let _ = fs::remove_file(&out_exe);
        return Err(format!(
            "rustc -O {} failed: {}",
            rs_path.display(),
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    Ok(out_exe)
}

fn compile_rul_bin(prog: &RulProgram, tag: &str) -> Result<(PathBuf, AotCompileReport), String> {
    let exe = unique_tmp_path(tag, "_rul_elf");
    let rep =
        compile_rl_to_executable(prog, &exe).map_err(|e| format!("aot compile {tag}: {e}"))?;
    if let Ok(f) = File::open(&exe) {
        let _ = f.sync_all();
    }
    Ok((exe, rep))
}

fn run_bin_with_io(
    exe: &Path,
    args: &[Vec<u8>],
    stdin_bytes: &[u8],
    cwd: Option<&Path>,
) -> Result<(i32, Vec<u8>, Vec<u8>), String> {
    let mut attempt = 0u32;
    loop {
        let mut cmd = Command::new(exe);
        for a in args {
            cmd.arg(OsStr::from_bytes(a));
        }
        if let Some(d) = cwd {
            cmd.current_dir(d);
        }
        cmd.stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        match cmd.spawn() {
            Ok(mut child) => {
                let child_stdin = child.stdin.take();
                let wait_res = std::thread::scope(|s| {
                    let _writer = child_stdin.map(|mut sin| {
                        s.spawn(move || {
                            let _ = sin.write_all(stdin_bytes);
                        })
                    });
                    child.wait_with_output()
                });
                let out = wait_res.map_err(|e| format!("wait {}: {e}", exe.display()))?;
                return Ok((out.status.code().unwrap_or(-1), out.stdout, out.stderr));
            }
            Err(e) if e.raw_os_error() == Some(26) && attempt < 64 => {
                attempt += 1;
                std::thread::sleep(Duration::from_micros(500));
            }
            Err(e) => return Err(format!("spawn {}: {e}", exe.display())),
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "differential helper checks Tier 0, ELF64 AOT, rustc -O, and independent expected outputs"
)]
fn assert_triple_eq(
    tag: &str,
    prog: &RulProgram,
    rul_exe: &Path,
    rs_exe: &Path,
    args: &[Vec<u8>],
    stdin_bytes: &[u8],
    cwd: Option<&Path>,
    expected_code: i32,
    expected_stdout: &[u8],
    expected_stderr: &[u8],
    run_tier0: bool,
) -> Result<(), String> {
    let aot = run_compiled_executable_with_io(rul_exe, args, stdin_bytes, cwd)
        .map_err(|e| format!("{tag}: AOT failed: {e}"))?;
    let (rs_code, rs_out, rs_err) = run_bin_with_io(rs_exe, args, stdin_bytes, cwd)?;

    if aot.exit_code != expected_code || rs_code != expected_code {
        return Err(format!(
            "{tag}: exit mismatch (expected={expected_code}, aot={}, rs={rs_code})\n  aot_err={:?}\n  rs_err={:?}",
            aot.exit_code,
            String::from_utf8_lossy(&aot.stderr),
            String::from_utf8_lossy(&rs_err)
        ));
    }
    if aot.stdout != expected_stdout {
        return Err(format!(
            "{tag}: AOT stdout mismatch (aot_len={} vs exp_len={})\n  aot_head={:?}\n  exp_head={:?}",
            aot.stdout.len(),
            expected_stdout.len(),
            String::from_utf8_lossy(aot.stdout.get(..aot.stdout.len().min(120)).unwrap_or(&[])),
            String::from_utf8_lossy(
                expected_stdout
                    .get(..expected_stdout.len().min(120))
                    .unwrap_or(&[])
            )
        ));
    }
    if rs_out != expected_stdout {
        return Err(format!(
            "{tag}: rustc -O stdout mismatch (rs_len={} vs exp_len={})",
            rs_out.len(),
            expected_stdout.len()
        ));
    }
    if aot.stderr != expected_stderr || rs_err != expected_stderr {
        return Err(format!(
            "{tag}: stderr mismatch:\n  exp={:?}\n  aot={:?}\n  rs ={:?}",
            String::from_utf8_lossy(expected_stderr),
            String::from_utf8_lossy(&aot.stderr),
            String::from_utf8_lossy(&rs_err)
        ));
    }

    if run_tier0 {
        let t0 = execute_tier0_with_io(
            prog,
            &[],
            &Tier0IoEnv {
                args,
                stdin: stdin_bytes,
                cwd,
            },
        )
        .map_err(|e| format!("{tag}: Tier 0 failed: {e}"))?;
        if t0.exit_code != expected_code {
            return Err(format!(
                "{tag}: Tier 0 exit mismatch ({} vs expected {expected_code})",
                t0.exit_code
            ));
        }
        if t0.stdout != expected_stdout {
            return Err(format!(
                "{tag}: Tier 0 stdout mismatch (len {} vs expected {})",
                t0.stdout.len(),
                expected_stdout.len()
            ));
        }
        if t0.stderr != expected_stderr {
            return Err(format!(
                "{tag}: Tier 0 stderr mismatch ({:?} vs expected {:?})",
                String::from_utf8_lossy(&t0.stderr),
                String::from_utf8_lossy(expected_stderr)
            ));
        }
    }
    Ok(())
}

// =========================================================================
// AC-1: `cat` and `wc` (`Tier 0 == ELF64 AOT == rustc -O` + Independent Spec)
// =========================================================================
#[test]
#[expect(
    clippy::too_many_lines,
    reason = "AC-1 tests both cat and wc across stdin, single/multi-file, >64KiB chunk boundaries, binary bytes, and missing files"
)]
fn test_v07_exit_cat_and_wc_tier0_vs_aot() -> Result<(), String> {
    let (cat_prog, _cat_rep) =
        link_v07_program(&["stdlib/io.rls", "perf/v0_7_exit/cat.rls"], "cat::main")?;
    let (wc_prog, _wc_rep) =
        link_v07_program(&["stdlib/io.rls", "perf/v0_7_exit/wc.rls"], "wc::main")?;

    let (cat_rul, _) = compile_rul_bin(&cat_prog, "cat")?;
    let (wc_rul, _) = compile_rul_bin(&wc_prog, "wc")?;
    let cat_rs = compile_rust_ref("perf/v0_7_exit/cat.rs", "cat")?;
    let wc_rs = compile_rust_ref("perf/v0_7_exit/wc.rs", "wc")?;

    let dir = unique_tmp_dir("cat_wc")?;
    let empty_f = dir.join("empty.bin");
    let small_f = dir.join("small.txt");
    let bin_f = dir.join("binary.bin");
    let big1_f = dir.join("big1.bin");
    let big2_f = dir.join("big2.bin");
    let split_word_f = dir.join("split_word.txt");
    let ws_f = dir.join("ws.txt");
    let missing_f = dir.join("does_not_exist.txt");

    fs::write(&empty_f, b"").map_err(|e| e.to_string())?;
    let small_data = b"hello world\nsecond line\n";
    fs::write(&small_f, small_data).map_err(|e| e.to_string())?;
    let bin_data: Vec<u8> = (0u8..=255u8).cycle().take(70_000).collect();
    fs::write(&bin_f, &bin_data).map_err(|e| e.to_string())?;
    let big1_data: Vec<u8> = (0usize..70_000)
        .map(|i| u8::try_from((i * 31 + 7) & 0xFF).unwrap_or(0))
        .collect();
    let big2_data: Vec<u8> = (0usize..70_500)
        .map(|i| u8::try_from((i * 17 + 3) & 0xFF).unwrap_or(0))
        .collect();
    fs::write(&big1_f, &big1_data).map_err(|e| e.to_string())?;
    fs::write(&big2_f, &big2_data).map_err(|e| e.to_string())?;

    // Word straddling exact 65536-byte chunk boundary: 65530 'a' + 12 'b' + "\nend" -> 1 line, 2 words, 65546 bytes.
    let mut split_word = vec![b'a'; 65_530];
    split_word.extend_from_slice(&[b'b'; 12]);
    split_word.extend_from_slice(b"\nend");
    fs::write(&split_word_f, &split_word).map_err(|e| e.to_string())?;

    // All 6 POSIX "C" whitespace bytes (' ', '\t', '\n', '\r', 0x0B, 0x0C) + control non-ws bytes (0x00, 0x01, 0xFF).
    let ws_data = b"  alpha\tbeta\r\ngamma\x0Bdelta\x0C\x00\x01\xFF  ";
    fs::write(&ws_f, ws_data).map_err(|e| e.to_string())?;

    // --- CAT TESTS ---
    // 1. stdin (argc == 0) spanning > 64 KiB with binary NUL/0xFF bytes
    assert_triple_eq(
        "cat_stdin_binary_70k",
        &cat_prog,
        &cat_rul,
        &cat_rs,
        &[],
        &bin_data,
        None,
        0,
        &bin_data,
        b"",
        true,
    )?;

    // 2. Single file
    assert_triple_eq(
        "cat_single_file",
        &cat_prog,
        &cat_rul,
        &cat_rs,
        &[small_f.as_os_str().as_bytes().to_vec()],
        b"",
        None,
        0,
        small_data,
        b"",
        true,
    )?;

    // 3. Empty file
    assert_triple_eq(
        "cat_empty_file",
        &cat_prog,
        &cat_rul,
        &cat_rs,
        &[empty_f.as_os_str().as_bytes().to_vec()],
        b"",
        None,
        0,
        b"",
        b"",
        true,
    )?;

    // 4. 3-file concatenation spanning > 64 KiB chunk boundaries (big1 + empty + big2)
    let mut concat3 = Vec::with_capacity(big1_data.len() + big2_data.len());
    concat3.extend_from_slice(&big1_data);
    concat3.extend_from_slice(&big2_data);
    assert_triple_eq(
        "cat_3file_concat_140k",
        &cat_prog,
        &cat_rul,
        &cat_rs,
        &[
            big1_f.as_os_str().as_bytes().to_vec(),
            empty_f.as_os_str().as_bytes().to_vec(),
            big2_f.as_os_str().as_bytes().to_vec(),
        ],
        b"",
        None,
        0,
        &concat3,
        b"",
        true,
    )?;

    // 5. Missing middle file (continues remaining files, stderr errno 2, exit 1)
    let miss_bytes = missing_f.as_os_str().as_bytes().to_vec();
    let expected_cat_err = format!("cat: {}: errno 2\n", missing_f.display());
    let mut expected_cat_mid = Vec::new();
    expected_cat_mid.extend_from_slice(small_data);
    expected_cat_mid.extend_from_slice(ws_data);
    assert_triple_eq(
        "cat_missing_middle",
        &cat_prog,
        &cat_rul,
        &cat_rs,
        &[
            small_f.as_os_str().as_bytes().to_vec(),
            miss_bytes.clone(),
            ws_f.as_os_str().as_bytes().to_vec(),
        ],
        b"",
        None,
        1,
        &expected_cat_mid,
        expected_cat_err.as_bytes(),
        true,
    )?;

    // --- WC TESTS ---
    // 1. stdin (argc == 0)
    assert_triple_eq(
        "wc_stdin",
        &wc_prog,
        &wc_rul,
        &wc_rs,
        &[],
        ws_data,
        None,
        0,
        format!("1 5 {}\n", ws_data.len()).as_bytes(),
        b"",
        true,
    )?;

    // 2. Single file with word split right across 65536-byte read chunk boundary
    assert_triple_eq(
        "wc_split_64k_word",
        &wc_prog,
        &wc_rul,
        &wc_rs,
        &[split_word_f.as_os_str().as_bytes().to_vec()],
        b"",
        None,
        0,
        format!("1 2 {} {}\n", split_word.len(), split_word_f.display()).as_bytes(),
        b"",
        true,
    )?;

    // 3. Multi-file with empty file + total line
    let exp_wc_multi = format!(
        "2 4 {} {}\n0 0 0 {}\n1 5 {} {}\n3 9 {} total\n",
        small_data.len(),
        small_f.display(),
        empty_f.display(),
        ws_data.len(),
        ws_f.display(),
        small_data.len() + ws_data.len()
    );
    assert_triple_eq(
        "wc_multi_total",
        &wc_prog,
        &wc_rul,
        &wc_rs,
        &[
            small_f.as_os_str().as_bytes().to_vec(),
            empty_f.as_os_str().as_bytes().to_vec(),
            ws_f.as_os_str().as_bytes().to_vec(),
        ],
        b"",
        None,
        0,
        exp_wc_multi.as_bytes(),
        b"",
        true,
    )?;

    // 4. Missing middle file (continues remaining files, sums successful files in total, exit 1)
    let exp_wc_miss_out = format!(
        "2 4 {} {}\n1 5 {} {}\n3 9 {} total\n",
        small_data.len(),
        small_f.display(),
        ws_data.len(),
        ws_f.display(),
        small_data.len() + ws_data.len()
    );
    let exp_wc_miss_err = format!("wc: {}: errno 2\n", missing_f.display());
    assert_triple_eq(
        "wc_missing_middle",
        &wc_prog,
        &wc_rul,
        &wc_rs,
        &[
            small_f.as_os_str().as_bytes().to_vec(),
            miss_bytes,
            ws_f.as_os_str().as_bytes().to_vec(),
        ],
        b"",
        None,
        1,
        exp_wc_miss_out.as_bytes(),
        exp_wc_miss_err.as_bytes(),
        true,
    )?;

    let _ = fs::remove_dir_all(&dir);
    let _ = fs::remove_file(&cat_rul);
    let _ = fs::remove_file(&wc_rul);
    let _ = fs::remove_file(&cat_rs);
    let _ = fs::remove_file(&wc_rs);
    Ok(())
}

// =========================================================================
// AC-2: `grep` (-F Fixed-Substring, >64 KiB Lines, POSIX 0/1/2 Exit Codes)
// =========================================================================
#[test]
#[expect(
    clippy::too_many_lines,
    reason = "AC-2 tests grep across missing pattern, stdin, empty pattern, multi-file prefix, 150 KiB lines, and exit code 2 precedence"
)]
fn test_v07_exit_grep_tier0_vs_aot() -> Result<(), String> {
    let (grep_prog, _rep) =
        link_v07_program(&["stdlib/io.rls", "perf/v0_7_exit/grep.rls"], "grep::main")?;
    let (grep_rul, _) = compile_rul_bin(&grep_prog, "grep")?;
    let grep_rs = compile_rust_ref("perf/v0_7_exit/grep.rs", "grep")?;

    let dir = unique_tmp_dir("grep")?;
    let f1 = dir.join("f1.txt");
    let f2 = dir.join("f2.txt");
    let long_f = dir.join("long_150k.txt");
    let miss_f = dir.join("missing_grep.txt");

    let f1_data = b"alpha one\nbeta needle needle two\ngamma\nlast needle no nl";
    let f2_data = b"only miss\nsecond needle hit\n";
    fs::write(&f1, f1_data).map_err(|e| e.to_string())?;
    fs::write(&f2, f2_data).map_err(|e| e.to_string())?;

    // 150 KiB lines straddling 3 read chunks:
    // Line 1: 150 KiB non-matching line
    // Line 2: 150 KiB line with needle placed RIGHT across the 65536-byte boundary!
    // Line 3: 140 KiB matched line with NO trailing '\n' at EOF!
    let mut long_data = Vec::with_capacity(460_000);
    long_data.extend(std::iter::repeat_n(b'x', 150_000));
    long_data.push(b'\n');

    let mut line2 = vec![b'y'; 65_532];
    line2.extend_from_slice(b"CROSS_BOUNDARY_NEEDLE");
    line2.extend(std::iter::repeat_n(b'z', 85_000));
    line2.push(b'\n');
    long_data.extend_from_slice(&line2);

    let mut line3 = vec![b'q'; 140_000];
    line3.extend_from_slice(b"CROSS_BOUNDARY_NEEDLE_EOF");
    long_data.extend_from_slice(&line3);
    fs::write(&long_f, &long_data).map_err(|e| e.to_string())?;

    // 1. argc == 0 -> missing pattern, exit 2
    assert_triple_eq(
        "grep_no_args",
        &grep_prog,
        &grep_rul,
        &grep_rs,
        &[],
        b"",
        None,
        2,
        b"",
        b"grep: missing pattern\n",
        true,
    )?;

    // 2. stdin match (exit 0) and no-match (exit 1), preserving no-trailing-newline EOF
    assert_triple_eq(
        "grep_stdin_match",
        &grep_prog,
        &grep_rul,
        &grep_rs,
        &[b"needle".to_vec()],
        f1_data,
        None,
        0,
        b"beta needle needle two\nlast needle no nl",
        b"",
        true,
    )?;
    assert_triple_eq(
        "grep_stdin_nomatch",
        &grep_prog,
        &grep_rul,
        &grep_rs,
        &[b"NOT_PRESENT".to_vec()],
        f1_data,
        None,
        1,
        b"",
        b"",
        true,
    )?;

    // 3. Empty pattern "" semantics: empty input -> exit 1; "\n" -> "\n" exit 0; "a\nb" -> "a\nb" exit 0
    assert_triple_eq(
        "grep_empty_pat_empty_in",
        &grep_prog,
        &grep_rul,
        &grep_rs,
        &[b"".to_vec()],
        b"",
        None,
        1,
        b"",
        b"",
        true,
    )?;
    assert_triple_eq(
        "grep_empty_pat_nl",
        &grep_prog,
        &grep_rul,
        &grep_rs,
        &[b"".to_vec()],
        b"\n",
        None,
        0,
        b"\n",
        b"",
        true,
    )?;
    assert_triple_eq(
        "grep_empty_pat_nonl",
        &grep_prog,
        &grep_rul,
        &grep_rs,
        &[b"".to_vec()],
        b"abc\ndef",
        None,
        0,
        b"abc\ndef",
        b"",
        true,
    )?;

    // 4. Single file (no prefix) vs multi-file (with "<path>:" prefix)
    assert_triple_eq(
        "grep_single_file",
        &grep_prog,
        &grep_rul,
        &grep_rs,
        &[b"needle".to_vec(), f1.as_os_str().as_bytes().to_vec()],
        b"",
        None,
        0,
        b"beta needle needle two\nlast needle no nl",
        b"",
        true,
    )?;
    let exp_multi = format!(
        "{}:beta needle needle two\n{}:last needle no nl{}:second needle hit\n",
        f1.display(),
        f1.display(),
        f2.display()
    );
    assert_triple_eq(
        "grep_multi_file_prefix",
        &grep_prog,
        &grep_rul,
        &grep_rs,
        &[
            b"needle".to_vec(),
            f1.as_os_str().as_bytes().to_vec(),
            f2.as_os_str().as_bytes().to_vec(),
        ],
        b"",
        None,
        0,
        exp_multi.as_bytes(),
        b"",
        true,
    )?;

    // 5. > 64 KiB (150 KiB) lines straddling 3 read chunks + pipe partial-write safety
    let mut exp_long = Vec::with_capacity(line2.len() + line3.len());
    exp_long.extend_from_slice(&line2);
    exp_long.extend_from_slice(&line3);
    assert_triple_eq(
        "grep_150k_lines",
        &grep_prog,
        &grep_rul,
        &grep_rs,
        &[
            b"CROSS_BOUNDARY_NEEDLE".to_vec(),
            long_f.as_os_str().as_bytes().to_vec(),
        ],
        b"",
        None,
        0,
        &exp_long,
        b"",
        true,
    )?;

    // 6. Missing file error precedence: exit 2 even when other files matched!
    let exp_err_multi = format!(
        "{}:beta needle needle two\n{}:last needle no nl{}:second needle hit\n",
        f1.display(),
        f1.display(),
        f2.display()
    );
    let exp_grep_err = format!("grep: {}: errno 2\n", miss_f.display());
    assert_triple_eq(
        "grep_missing_file_precedence_2",
        &grep_prog,
        &grep_rul,
        &grep_rs,
        &[
            b"needle".to_vec(),
            f1.as_os_str().as_bytes().to_vec(),
            miss_f.as_os_str().as_bytes().to_vec(),
            f2.as_os_str().as_bytes().to_vec(),
        ],
        b"",
        None,
        2,
        exp_err_multi.as_bytes(),
        exp_grep_err.as_bytes(),
        true,
    )?;

    let _ = fs::remove_dir_all(&dir);
    let _ = fs::remove_file(&grep_rul);
    let _ = fs::remove_file(&grep_rs);
    Ok(())
}

// =========================================================================
// AC-3: `csv_agg` + Linked AVX2 `csv_kernel` (`avx2_vectorized == true`)
// =========================================================================
fn generate_deterministic_csv(n: usize) -> (Vec<u8>, i64, i64, i64) {
    let mut out = String::with_capacity(n * 24 + 32);
    out.push_str("id,flag,price,qty\n");
    let mut active_rev_cents = 0i64;
    let mut min_price = i64::MAX;
    let mut max_price = i64::MIN;

    for i in 0..n {
        let id = if i % 11 == 0 {
            -i64::try_from(i + 1).unwrap_or(1)
        } else {
            i64::try_from(i + 1).unwrap_or(1)
        };
        let flag = usize::from(i % 3 != 0);
        // Include negative prices (including -0.05 -> -5 cents), .D, .DD, and integer prices.
        let cents: i64 = match i % 7 {
            0 => -5,
            1 => 1250,
            2 => -105,
            3 => 0,
            4 => 499,
            5 => 9990,
            _ => -2500 + i64::try_from((i * 13) % 5000).unwrap_or(0),
        };
        let qty = i64::try_from((i * 7) % 25 + 1).unwrap_or(1);

        let neg = cents < 0;
        let abs_c = if neg { -cents } else { cents };
        let dol = abs_c / 100;
        let rem = abs_c % 100;
        let sign = if neg { "-" } else { "" };
        let eol = if i % 5 == 0 { "\r\n" } else { "\n" };

        if rem == 0 && i % 2 == 0 {
            let _ = write!(out, "{id},{flag},{sign}{dol},{qty}{eol}");
        } else if rem % 10 == 0 && i % 3 == 1 {
            let _ = write!(out, "{id},{flag},{sign}{dol}.{},{qty}{eol}", rem / 10);
        } else {
            let _ = write!(out, "{id},{flag},{sign}{dol}.{rem:02},{qty}{eol}");
        }

        if flag == 1 {
            active_rev_cents += cents * qty;
        }
        if cents < min_price {
            min_price = cents;
        }
        if cents > max_price {
            max_price = cents;
        }
    }

    if n == 0 {
        (out.into_bytes(), 0, 0, 0)
    } else {
        (out.into_bytes(), active_rev_cents, min_price, max_price)
    }
}

fn format_cents_expected(cents: i64) -> String {
    let neg = cents < 0;
    let abs_c = if neg { -cents } else { cents };
    let dol = abs_c / 100;
    let rem = abs_c % 100;
    if neg {
        format!("-{dol}.{rem:02}")
    } else {
        format!("{dol}.{rem:02}")
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "AC-3 tests linked AVX2 csv_kernel + csv_agg across usage, errno, malformed rows, and N=0,1,5,7,8,9,10_003"
)]
fn test_v07_exit_csv_agg_tier0_vs_aot() -> Result<(), String> {
    // Verify csv_kernel.rls independently is CAP_NONE (pure compute sandbox!)
    let kernel_mod = load_and_verify_module("perf/v0_7_exit/csv_kernel.rls")?;
    assert_eq!(
        kernel_mod.capability_mask, CAP_NONE,
        "csv_kernel.rls must be CAP_NONE pure compute"
    );

    let (csv_prog, aot_rep) = link_v07_program(
        &[
            "stdlib/io.rls",
            "perf/v0_7_exit/csv_kernel.rls",
            "perf/v0_7_exit/csv_agg.rls",
        ],
        "csv_agg::main",
    )?;
    assert!(
        aot_rep.simd_vectorized,
        "linked csv_agg with csv_kernel must report simd_vectorized == true in AotCompileReport"
    );
    if cfg!(target_arch = "x86_64") {
        assert!(
            aot_rep.avx2_vectorized,
            "linked csv_agg with csv_kernel must report avx2_vectorized == true on x86_64"
        );
    }

    let (csv_rul, exe_rep) = compile_rul_bin(&csv_prog, "csv_agg")?;
    assert!(exe_rep.simd_vectorized);
    if cfg!(target_arch = "x86_64") {
        assert!(exe_rep.avx2_vectorized);
    }
    let csv_rs = compile_rust_ref("perf/v0_7_exit/csv_agg.rs", "csv_agg")?;

    let dir = unique_tmp_dir("csv_agg")?;

    // 1. Usage error (argc == 0 and argc == 2 -> exit 2)
    assert_triple_eq(
        "csv_usage_0",
        &csv_prog,
        &csv_rul,
        &csv_rs,
        &[],
        b"",
        None,
        2,
        b"",
        b"csv_agg: usage: csv_agg <file.csv>\n",
        true,
    )?;
    assert_triple_eq(
        "csv_usage_2",
        &csv_prog,
        &csv_rul,
        &csv_rs,
        &[b"a.csv".to_vec(), b"b.csv".to_vec()],
        b"",
        None,
        2,
        b"",
        b"csv_agg: usage: csv_agg <file.csv>\n",
        true,
    )?;

    // 2. Missing file (errno 2, exit 1)
    let miss_csv = dir.join("no_such.csv");
    let exp_miss_err = format!("csv_agg: {}: errno 2\n", miss_csv.display());
    assert_triple_eq(
        "csv_missing_file",
        &csv_prog,
        &csv_rul,
        &csv_rs,
        &[miss_csv.as_os_str().as_bytes().to_vec()],
        b"",
        None,
        1,
        b"",
        exp_miss_err.as_bytes(),
        true,
    )?;

    // 3. Malformed header & rows (1-based line numbers, exit 1)
    let bad_cases: &[(&str, &[u8], u64)] = &[
        ("empty_file", b"", 1),
        ("bad_header", b"id,flag,price\n1,1,1.00,1\n", 1),
        (
            "bad_header_dbl_cr",
            b"id,flag,price,qty\r\r\n1,1,1.00,1\n",
            1,
        ),
        ("missing_header", b"1,1,1.00,1\n", 1),
        ("bad_flag", b"id,flag,price,qty\n1,2,1.00,1\n", 2),
        ("bad_price_3dec", b"id,flag,price,qty\n1,1,1.234,1\n", 2),
        ("bad_price_dot", b"id,flag,price,qty\n1,1,1.,1\n", 2),
        ("bad_price_lead_dot", b"id,flag,price,qty\n1,1,.5,1\n", 2),
        ("bad_price_plus_dot", b"id,flag,price,qty\n1,1,+.5,1\n", 2),
        ("bad_price_neg_dot", b"id,flag,price,qty\n1,1,-.5,1\n", 2),
        ("bad_lone_cr", b"id,flag,price,qty\n1,1,1.00,2\r3\n", 2),
        ("bad_dbl_cr_lf", b"id,flag,price,qty\n1,1,1.00,2\r\r\n", 2),
        ("bad_dbl_cr_eof", b"id,flag,price,qty\n1,1,1.00,2\r\r", 2),
        (
            "bad_trailing_garbage",
            b"id,flag,price,qty\n1,1,1.00,2x\n",
            2,
        ),
        (
            "bad_price_overflow",
            b"id,flag,price,qty\n1,1,90071992547409.93,1\n",
            2,
        ),
        (
            "bad_qty_overflow",
            b"id,flag,price,qty\n1,1,1.00,9007199254740993\n",
            2,
        ),
        (
            "bad_neg_qty",
            b"id,flag,price,qty\n1,1,1.00,2\n2,0,3.50,-4\n",
            3,
        ),
        (
            "bad_extra_col",
            b"id,flag,price,qty\n1,1,1.00,2\n2,1,3.50,4,9\n",
            3,
        ),
        (
            "bad_empty_mid_line",
            b"id,flag,price,qty\n1,1,1.00,2\n\n3,1,2.00,1\n",
            3,
        ),
        (
            "bad_empty_crlf_line",
            b"id,flag,price,qty\r\n1,1,1.00,2\r\n\r\n3,1,2.00,1\r\n",
            3,
        ),
    ];
    for &(name, bytes, bad_line) in bad_cases {
        let p = dir.join(format!("{name}.csv"));
        fs::write(&p, bytes).map_err(|e| e.to_string())?;
        let exp_err = format!("csv_agg: malformed line {bad_line}\n");
        assert_triple_eq(
            &format!("csv_malformed_{name}"),
            &csv_prog,
            &csv_rul,
            &csv_rs,
            &[p.as_os_str().as_bytes().to_vec()],
            b"",
            None,
            1,
            b"",
            exp_err.as_bytes(),
            true,
        )?;
    }

    // 4. Special hand-verified negative cents (-0.05), exact 2^53 boundary, header-only EOF,
    //    64 KiB CRLF boundary split, short-row RegionGrow fallback, and >64 KiB single row.
    let neg_csv = dir.join("neg_cents.csv");
    fs::write(&neg_csv, b"id,flag,price,qty\r\n-1,1,-0.05,1\r\n2,0,0.5,3")
        .map_err(|e| e.to_string())?;
    assert_triple_eq(
        "csv_neg_cents_no_trailing_nl",
        &csv_prog,
        &csv_rul,
        &csv_rs,
        &[neg_csv.as_os_str().as_bytes().to_vec()],
        b"",
        None,
        0,
        b"rows=2 active_rev=-0.05 min_price=-0.05 max_price=0.50\n",
        b"",
        true,
    )?;

    let hdr_eof_csv = dir.join("hdr_only_no_nl.csv");
    fs::write(&hdr_eof_csv, b"id,flag,price,qty").map_err(|e| e.to_string())?;
    assert_triple_eq(
        "csv_hdr_only_no_nl",
        &csv_prog,
        &csv_rul,
        &csv_rs,
        &[hdr_eof_csv.as_os_str().as_bytes().to_vec()],
        b"",
        None,
        0,
        b"rows=0 active_rev=0.00 min_price=0.00 max_price=0.00\n",
        b"",
        true,
    )?;

    let exact_2p53_csv = dir.join("exact_2p53_cr_eof.csv");
    fs::write(
        &exact_2p53_csv,
        b"id,flag,price,qty\n1,1,90071992547409.92,1\n2,0,0.00,9007199254740992\r",
    )
    .map_err(|e| e.to_string())?;
    assert_triple_eq(
        "csv_exact_2p53_cr_eof",
        &csv_prog,
        &csv_rul,
        &csv_rs,
        &[exact_2p53_csv.as_os_str().as_bytes().to_vec()],
        b"",
        None,
        0,
        b"rows=2 active_rev=90071992547409.92 min_price=0.00 max_price=90071992547409.92\n",
        b"",
        true,
    )?;

    // Canonical 8-lane ReduceSum left-fold rounding parity:
    // acc[0] = 2^53 cents, acc[4] = 1 cent, acc[6] = 1 cent ->
    // left fold (((2^53 + 0) + (0 + 0)) + (1 + 0)) + (1 + 0) rounds to 2^53 (90071992547409.92),
    // whereas a balanced tree ((2^53 + 0) + (0 + 0)) + ((1 + 0) + (1 + 0)) yields 2^53 + 2 (.94).
    let fold_order_csv = dir.join("reduce_sum_left_fold.csv");
    fs::write(
        &fold_order_csv,
        b"id,flag,price,qty\n0,1,90071992547409.92,1\n1,0,0,0\n2,0,0,0\n3,0,0,0\n4,1,0.01,1\n5,0,0,0\n6,1,0.01,1\n7,0,0,0\n",
    )
    .map_err(|e| e.to_string())?;
    assert_triple_eq(
        "csv_reduce_sum_left_fold_rounding",
        &csv_prog,
        &csv_rul,
        &csv_rs,
        &[fold_order_csv.as_os_str().as_bytes().to_vec()],
        b"",
        None,
        0,
        b"rows=8 active_rev=90071992547409.92 min_price=0.00 max_price=90071992547409.92\n",
        b"",
        true,
    )?;

    // Short 8-byte rows (`0,1,1,1\n` x 5000): st_size = 40_018 -> upfront hint = 2757 < 5000,
    // exercising the RegionGrow fallback path past upfront SysStat pre-allocation.
    let short_rows_csv = dir.join("short_rows_grow.csv");
    {
        let mut s = String::from("id,flag,price,qty\n");
        for _ in 0..5000 {
            s.push_str("0,1,1,1\n");
        }
        fs::write(&short_rows_csv, s.as_bytes()).map_err(|e| e.to_string())?;
    }
    assert_triple_eq(
        "csv_short_rows_region_grow",
        &csv_prog,
        &csv_rul,
        &csv_rs,
        &[short_rows_csv.as_os_str().as_bytes().to_vec()],
        b"",
        None,
        0,
        b"rows=5000 active_rev=5000.00 min_price=1.00 max_price=1.00\n",
        b"",
        true,
    )?;

    // Exact 65536-byte CRLF split: place '\r' at byte offset 65535 and '\n' at byte offset 65536!
    let split_crlf_csv = dir.join("split_64k_crlf.csv");
    {
        let mut buf = Vec::with_capacity(66_000);
        // 18-byte header followed by 9-byte `1,1,1,1\r\n` rows until < 20 bytes before offset 65535.
        buf.extend_from_slice(b"id,flag,price,qty\n");
        let mut n_rows = 0usize;
        while buf.len() + 20 < 65_535 {
            buf.extend_from_slice(b"1,1,1,1\r\n");
            n_rows += 1;
        }
        // Construct a row whose '\r' lands at EXACTLY byte index 65535 and '\n' at 65536!
        // Row body is "<digits>,1,2.50,2\r\n" -> suffix ",1,2.50,2\r" has length 10 bytes.
        let need_digits = 65_536usize.saturating_sub(buf.len()).saturating_sub(10);
        buf.extend(std::iter::repeat_n(b'9', need_digits));
        buf.extend_from_slice(b",1,2.50,2\r\n");
        assert_eq!(buf.get(65_535), Some(&b'\r'));
        assert_eq!(buf.get(65_536), Some(&b'\n'));
        n_rows += 1;
        buf.extend_from_slice(b"7,1,3.00,1\n");
        n_rows += 1;
        fs::write(&split_crlf_csv, &buf).map_err(|e| e.to_string())?;
        let exp_rev_cents = i64::try_from(n_rows - 2).unwrap_or(0) * 100 + 500 + 300;
        let exp_out = format!(
            "rows={n_rows} active_rev={} min_price=1.00 max_price=3.00\n",
            format_cents_expected(exp_rev_cents)
        );
        assert_triple_eq(
            "csv_split_64k_crlf",
            &csv_prog,
            &csv_rul,
            &csv_rs,
            &[split_crlf_csv.as_os_str().as_bytes().to_vec()],
            b"",
            None,
            0,
            exp_out.as_bytes(),
            b"",
            true,
        )?;
    }

    // Single >64 KiB row (70,000-digit leading-zero ID) exercising readbuf carry-over without truncation.
    let long_row_csv = dir.join("long_70k_row.csv");
    {
        let mut buf = Vec::with_capacity(70_100);
        buf.extend_from_slice(b"id,flag,price,qty\n");
        buf.extend(std::iter::repeat_n(b'0', 70_000));
        buf.extend_from_slice(b"1,1,12.34,5\n");
        fs::write(&long_row_csv, &buf).map_err(|e| e.to_string())?;
    }
    assert_triple_eq(
        "csv_long_70k_row",
        &csv_prog,
        &csv_rul,
        &csv_rs,
        &[long_row_csv.as_os_str().as_bytes().to_vec()],
        b"",
        None,
        0,
        b"rows=1 active_rev=61.70 min_price=12.34 max_price=12.34\n",
        b"",
        true,
    )?;

    // 5. Required row counts: N = 0, 1, 5, 7, 8, 9, 10_003 (AVX2 vector + tail + RegionGrow!)
    for &n in &[0usize, 1, 5, 7, 8, 9, 10_003] {
        let (bytes, exp_rev, exp_min, exp_max) = generate_deterministic_csv(n);
        let p = dir.join(format!("rows_{n}.csv"));
        fs::write(&p, &bytes).map_err(|e| e.to_string())?;
        let exp_out = format!(
            "rows={n} active_rev={} min_price={} max_price={}\n",
            format_cents_expected(exp_rev),
            format_cents_expected(exp_min),
            format_cents_expected(exp_max)
        );
        assert_triple_eq(
            &format!("csv_rows_{n}"),
            &csv_prog,
            &csv_rul,
            &csv_rs,
            &[p.as_os_str().as_bytes().to_vec()],
            b"",
            None,
            0,
            exp_out.as_bytes(),
            b"",
            true,
        )?;
    }

    let _ = fs::remove_dir_all(&dir);
    let _ = fs::remove_file(&csv_rul);
    let _ = fs::remove_file(&csv_rs);
    Ok(())
}

// =========================================================================
// AC-4 (`#[ignore]`): Release Performance Gate (`<= 2.0x` vs `rustc -O`, `>= 100 ms`)
// =========================================================================
fn run_exe_timed_to_file(
    exe: &Path,
    args: &[&Path],
    extra_front_arg: Option<&str>,
    out_file: &Path,
) -> Result<Duration, String> {
    let mut attempt = 0u32;
    loop {
        let out_f =
            File::create(out_file).map_err(|e| format!("create {}: {e}", out_file.display()))?;
        let mut cmd = Command::new(exe);
        if let Some(first) = extra_front_arg {
            cmd.arg(first);
        }
        for a in args {
            cmd.arg(a);
        }
        cmd.stdin(Stdio::null())
            .stdout(Stdio::from(out_f))
            .stderr(Stdio::piped());
        let t0 = Instant::now();
        match cmd.output() {
            Ok(res) => {
                let elapsed = t0.elapsed();
                if !res.status.success() {
                    return Err(format!(
                        "{} exited with {:?}, stderr={}",
                        exe.display(),
                        res.status,
                        String::from_utf8_lossy(&res.stderr)
                    ));
                }
                return Ok(elapsed);
            }
            Err(e) if e.raw_os_error() == Some(26) && attempt < 64 => {
                attempt += 1;
                std::thread::sleep(Duration::from_micros(500));
            }
            Err(e) => return Err(format!("spawn {}: {e}", exe.display())),
        }
    }
}

fn files_byte_identical(a: &Path, b: &Path) -> Result<bool, String> {
    let mut fa = File::open(a).map_err(|e| format!("open {}: {e}", a.display()))?;
    let mut fb = File::open(b).map_err(|e| format!("open {}: {e}", b.display()))?;
    let ma = fa.metadata().map_err(|e| e.to_string())?;
    let mb = fb.metadata().map_err(|e| e.to_string())?;
    if ma.len() != mb.len() {
        return Ok(false);
    }
    let mut ba = vec![0u8; 65536];
    let mut bb = vec![0u8; 65536];
    loop {
        let na = fa.read(&mut ba).map_err(|e| e.to_string())?;
        let nb = fb.read(&mut bb).map_err(|e| e.to_string())?;
        if na != nb {
            return Ok(false);
        }
        if na == 0 {
            return Ok(true);
        }
        if ba.get(..na) != bb.get(..nb) {
            return Ok(false);
        }
    }
}

fn write_large_text_file(path: &Path, lines: usize) -> Result<u64, String> {
    let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut w = std::io::BufWriter::with_capacity(1 << 20, f);
    let mut total = 0u64;
    for i in 0..lines {
        let line = if i % 19 == 0 {
            format!(
                "row {i:07} status ok payload alpha_target_42 checksum {:04} done\n",
                (i * 31) % 9973
            )
        } else {
            format!(
                "row {i:07} status ok payload beta_regular_99 checksum {:04} done\n",
                (i * 37) % 9973
            )
        };
        w.write_all(line.as_bytes()).map_err(|e| e.to_string())?;
        total += u64::try_from(line.len()).unwrap_or(0);
    }
    w.flush().map_err(|e| e.to_string())?;
    Ok(total)
}

fn write_large_csv_file(path: &Path, rows: usize) -> Result<u64, String> {
    let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut w = std::io::BufWriter::with_capacity(1 << 20, f);
    let header = b"id,flag,price,qty\n";
    w.write_all(header).map_err(|e| e.to_string())?;
    let mut total = u64::try_from(header.len()).unwrap_or(0);
    for i in 0..rows {
        let flag = usize::from(i % 3 != 0);
        let cents = ((i * 37) % 99_999) + 1;
        let dol = cents / 100;
        let rem = cents % 100;
        let qty = (i * 7) % 20 + 1;
        let line = format!("{i},{flag},{dol}.{rem:02},{qty}\n");
        w.write_all(line.as_bytes()).map_err(|e| e.to_string())?;
        total += u64::try_from(line.len()).unwrap_or(0);
    }
    w.flush().map_err(|e| e.to_string())?;
    Ok(total)
}

#[test]
#[ignore = "AC-4 release performance gate against rustc -O; run with cargo test --release test_v07_performance_gate -- --ignored --nocapture --test-threads=1"]
#[expect(
    clippy::too_many_lines,
    reason = "AC-4 benchmarks all four v0.7 exit programs with 5 alternating runs, byte-identical output verification, and >= 100 ms rustc -O baseline"
)]
fn test_v07_performance_gate() -> Result<(), String> {
    let tmp_dir = unique_tmp_dir("perf_gate")?;

    let (cat_prog, _) =
        link_v07_program(&["stdlib/io.rls", "perf/v0_7_exit/cat.rls"], "cat::main")?;
    let (wc_prog, _) = link_v07_program(&["stdlib/io.rls", "perf/v0_7_exit/wc.rls"], "wc::main")?;
    let (grep_prog, _) =
        link_v07_program(&["stdlib/io.rls", "perf/v0_7_exit/grep.rls"], "grep::main")?;
    let (csv_prog, csv_rep) = link_v07_program(
        &[
            "stdlib/io.rls",
            "perf/v0_7_exit/csv_kernel.rls",
            "perf/v0_7_exit/csv_agg.rls",
        ],
        "csv_agg::main",
    )?;
    assert!(
        csv_rep.simd_vectorized,
        "csv_agg must compile with simd_vectorized == true"
    );
    if cfg!(target_arch = "x86_64") {
        assert!(
            csv_rep.avx2_vectorized,
            "csv_agg must compile with avx2_vectorized == true on x86_64"
        );
    }

    let (cat_rul, cat_aot) = compile_rul_bin(&cat_prog, "perf_cat")?;
    let (wc_rul, wc_aot) = compile_rul_bin(&wc_prog, "perf_wc")?;
    let (grep_rul, grep_aot) = compile_rul_bin(&grep_prog, "perf_grep")?;
    let (csv_rul, csv_aot) = compile_rul_bin(&csv_prog, "perf_csv")?;

    let cat_rs = compile_rust_ref("perf/v0_7_exit/cat.rs", "perf_cat")?;
    let wc_rs = compile_rust_ref("perf/v0_7_exit/wc.rs", "perf_wc")?;
    let grep_rs = compile_rust_ref("perf/v0_7_exit/grep.rs", "perf_grep")?;
    let csv_rs = compile_rust_ref("perf/v0_7_exit/csv_agg.rs", "perf_csv")?;

    // Runtime-opaque inputs sized so every `rustc -O` minimum across 5 alternating runs is >= 100 ms.
    let text_file = tmp_dir.join("bench_text.txt");
    let text_bytes = write_large_text_file(&text_file, 3_200_000)?; // ~205 MB
    let cat_file = tmp_dir.join("bench_cat.bin");
    {
        // 320 MiB deterministic file for `cat` so kernel read+write to /tmp output file is >= 100 ms
        let f = File::create(&cat_file).map_err(|e| e.to_string())?;
        let mut w = std::io::BufWriter::with_capacity(1 << 20, f);
        let chunk: Vec<u8> = (0usize..65536)
            .map(|i| u8::try_from((i * 131 + 17) & 0xFF).unwrap_or(0))
            .collect();
        for _ in 0..5120 {
            w.write_all(&chunk).map_err(|e| e.to_string())?;
        }
        w.flush().map_err(|e| e.to_string())?;
    }
    let cat_bytes = fs::metadata(&cat_file).map_err(|e| e.to_string())?.len();
    let csv_file = tmp_dir.join("bench_csv.csv");
    let csv_bytes = write_large_csv_file(&csv_file, 5_500_000)?; // ~105 MB, 5.5M rows

    let out_ref_path = tmp_dir.join("out_ref.bin");
    let out_rul_path = tmp_dir.join("out_rul.bin");

    struct PerfBenchCase<'a> {
        name: &'a str,
        rul_exe: &'a Path,
        rs_exe: &'a Path,
        in_file: &'a Path,
        front_arg: Option<&'a str>,
        in_bytes: u64,
        aot_rep: &'a AotCompileReport,
    }

    let cases: [PerfBenchCase<'_>; 4] = [
        PerfBenchCase {
            name: "cat",
            rul_exe: &cat_rul,
            rs_exe: &cat_rs,
            in_file: &cat_file,
            front_arg: None,
            in_bytes: cat_bytes,
            aot_rep: &cat_aot,
        },
        PerfBenchCase {
            name: "wc",
            rul_exe: &wc_rul,
            rs_exe: &wc_rs,
            in_file: &text_file,
            front_arg: None,
            in_bytes: text_bytes,
            aot_rep: &wc_aot,
        },
        PerfBenchCase {
            name: "grep",
            rul_exe: &grep_rul,
            rs_exe: &grep_rs,
            in_file: &text_file,
            front_arg: Some("alpha_target_42"),
            in_bytes: text_bytes,
            aot_rep: &grep_aot,
        },
        PerfBenchCase {
            name: "csv_agg",
            rul_exe: &csv_rul,
            rs_exe: &csv_rs,
            in_file: &csv_file,
            front_arg: None,
            in_bytes: csv_bytes,
            aot_rep: &csv_aot,
        },
    ];

    println!(
        "\n{:<10} {:>10} {:>10} {:>8} {:>10} {:>10} {:>10}",
        "Benchmark", "rustc -O", "Rul AOT", "Ratio", "Input MB", "ELF (B)", "Codegen"
    );
    println!("{}", "-".repeat(74));

    let mut failures: Vec<String> = Vec::new();
    for c in cases {
        let PerfBenchCase {
            name,
            rul_exe,
            rs_exe,
            in_file,
            front_arg,
            in_bytes,
            aot_rep,
        } = c;
        let mut ref_min = Duration::MAX;
        let mut rul_min = Duration::MAX;

        for iter in 0..5usize {
            let d_ref = run_exe_timed_to_file(rs_exe, &[in_file], front_arg, &out_ref_path)?;
            if d_ref < ref_min {
                ref_min = d_ref;
            }
            let d_rul = run_exe_timed_to_file(rul_exe, &[in_file], front_arg, &out_rul_path)?;
            if d_rul < rul_min {
                rul_min = d_rul;
            }
            if iter == 0 && !files_byte_identical(&out_ref_path, &out_rul_path)? {
                failures.push(format!(
                    "{name}: output mismatch between Rul AOT and rustc -O"
                ));
            }
        }

        let ref_ms = ref_min.as_secs_f64() * 1000.0;
        let rul_ms = rul_min.as_secs_f64() * 1000.0;
        let ratio = rul_ms / ref_ms;
        let in_mb = (in_bytes as f64) / (1024.0 * 1024.0);
        let cg_us = (aot_rep.codegen_ns as f64) / 1000.0;

        println!(
            "{name:<10} {ref_ms:>8.2}ms {rul_ms:>8.2}ms {ratio:>7.2}x {in_mb:>8.2}MB {:>10} {cg_us:>8.2}us",
            aot_rep.elf_bytes
        );

        if ref_min < Duration::from_millis(100) {
            failures.push(format!(
                "{name}: rustc -O min wall time {ref_ms:.2}ms is below 100ms minimum"
            ));
        }
        if ratio > 2.0 {
            failures.push(format!(
                "{name}: ratio {ratio:.3}x exceeds 2.0x gate (rul={rul_ms:.2}ms, ref={ref_ms:.2}ms)"
            ));
        }
    }

    let _ = fs::remove_dir_all(&tmp_dir);
    for p in [
        &cat_rul, &wc_rul, &grep_rul, &csv_rul, &cat_rs, &wc_rs, &grep_rs, &csv_rs,
    ] {
        let _ = fs::remove_file(p);
    }

    if !failures.is_empty() {
        return Err(format!(
            "AC-4 v0.7 performance gate failed:\n  - {}",
            failures.join("\n  - ")
        ));
    }
    Ok(())
}

// =========================================================================
// AC-5 (`#[ignore]`): Release O(N) Verify + Link + Codegen Linearity Gate
// =========================================================================
fn build_v07_synthetic_multi_module(total_nodes: usize) -> Result<Vec<RulProgram>, String> {
    let lib_nodes = total_nodes / 2;
    let app_nodes = total_nodes.saturating_sub(lib_nodes);

    // Module 0: Pure Columnar Kernel Func + scalar ALU export (`cap NONE`)
    let mut s0 = String::with_capacity(lib_nodes * 56);
    s0.push_str("cap NONE\n");
    s0.push_str("export region syn.col 0\n");
    s0.push_str("export func syn::col_sum 0\n");
    s0.push_str("export func syn::work 1\n");
    s0.push_str("proof 1 rule=region_decl target=0 lo=0 hi=1024 witness=f64:plain\n");
    s0.push_str("proof 2 rule=func_sig target=0 lo=1 hi=i64 witness=f64\n");
    s0.push_str("proof 3 rule=func_sig target=1 lo=1 hi=i64 witness=i64\n");
    s0.push_str("proof 4 rule=func_region_effect func=0 slot=0 pre=owned post=owned\n");
    s0.push_str("proof 5 rule=func_region_effect func=1 slot=none pre=owned post=owned\n");
    // f0: Columnar Kernel Func using RegionColumn + Mul + RegionColumnStore + ReduceSum
    s0.push_str("node $f0 = Func f64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0\n");
    s0.push_str("node $cn = LocalGet i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0\n");
    s0.push_str("node $ck = ConstF64 f64x1 fg=1 pol=simd proof=0 tok=pure const=1.5\n");
    s0.push_str("node $cx = RegionColumn f64x4 fg=1 pol=simd proof=0 tok=pure a=0 b=$cn\n");
    s0.push_str("node $cy = Mul f64x4 fg=1 pol=simd proof=0 tok=pure a=$cx b=$ck\n");
    s0.push_str(
        "node $cs = RegionColumnStore f64x4 fg=1 pol=simd proof=0 tok=pure a=0 b=$cn c=$cy\n",
    );
    s0.push_str("node $cr = ReduceSum f64x1 fg=1 pol=simd proof=0 tok=pure a=$cy b=0\n");
    s0.push_str("node $cret = Return f64x1 fg=0 pol=l1 proof=0 tok=pure a=$cr b=0\n");
    s0.push_str("node $fe0 = End f64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0\n");
    // f1: Scalar ALU chain of ~(lib_nodes - 13) nodes
    s0.push_str("node $f1 = Func i64x1 fg=0 pol=l1 proof=0 tok=pure a=1 b=0\n");
    s0.push_str("node $x = LocalGet i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0\n");
    s0.push_str("node $c1 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=1\n");
    let ops0 = lib_nodes.saturating_sub(13);
    let mut prev = "$x".to_owned();
    for k in 0..ops0 {
        let lbl = format!("$a{k}");
        let op = match k % 3 {
            0 => "Add",
            1 => "BitXor",
            _ => "Sub",
        };
        let _ = writeln!(
            s0,
            "node {lbl} = {op} i64x1 fg=0 pol=l1 proof=0 tok=pure a={prev} b=$c1"
        );
        prev = lbl;
    }
    let _ = writeln!(
        s0,
        "node $fe1 = End i64x1 fg=0 pol=l1 proof=0 tok=pure a={prev} b=1"
    );
    s0.push_str("output $f1\n");

    // Module 1: Imports columnar kernel + scalar work, mixes SysArgc/SysWrite/SysExit (`cap 0x118`)
    let mut s1 = String::with_capacity(app_nodes * 56);
    s1.push_str("cap STDIO|FS_READ|DIVERGE\n");
    s1.push_str("import region syn.col 0\n");
    s1.push_str("import func syn::col_sum 0\n");
    s1.push_str("import func syn::work 1\n");
    s1.push_str("export func syn::main 2\n");
    s1.push_str("proof 1 rule=region_decl target=0 lo=0 hi=1024 witness=f64:plain\n");
    s1.push_str("proof 2 rule=region_decl target=1 lo=64 hi=64 witness=u8:plain\n");
    s1.push_str("proof 3 rule=func_sig target=0 lo=1 hi=i64 witness=f64\n");
    s1.push_str("proof 4 rule=func_sig target=1 lo=1 hi=i64 witness=i64\n");
    s1.push_str("proof 5 rule=func_sig target=2 lo=0 hi=none witness=i64\n");
    s1.push_str("proof 6 rule=func_region_effect func=0 slot=0 pre=owned post=owned\n");
    s1.push_str("proof 7 rule=func_region_effect func=1 slot=none pre=owned post=owned\n");
    s1.push_str("proof 8 rule=func_region_effect func=2 slot=0 pre=owned post=owned\n");
    s1.push_str("proof 9 rule=func_region_effect func=2 slot=1 pre=owned post=owned\n");
    s1.push_str("node $f2 = Func i64x1 fg=0 pol=l1 proof=0 tok=pure a=2 b=0\n");
    s1.push_str("node $ac = SysArgc i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0\n");
    s1.push_str("node $z = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=0\n");
    s1.push_str("node $one = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=1\n");
    s1.push_str("node $n8 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=8\n");
    s1.push_str("node $c3 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=3\n");
    s1.push_str("node $rn = RegionNew f64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$n8\n");
    s1.push_str("node $csum = Call f64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$n8 c=none\n");
    s1.push_str("node $csum_i = Cast i64x1 fg=0 pol=l1 proof=0 tok=pure a=$csum b=0\n");
    s1.push_str("node $wres = Call i64x1 fg=0 pol=l1 proof=0 tok=pure a=1 b=$ac c=none\n");
    s1.push_str("node $wr = SysWrite i64x1 fg=0 pol=l1 proof=0 tok=pure a=$one b=1 c=$z d=$z\n");
    s1.push_str("node $seed1 = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$wres b=$csum_i\n");
    s1.push_str("node $seed = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$seed1 b=$wr\n");
    let ops1 = app_nodes.saturating_sub(15);
    let mut prev1 = "$seed".to_owned();
    for k in 0..ops1 {
        let lbl = format!("$b{k}");
        let op = match k % 3 {
            0 => "Add",
            1 => "Sub",
            _ => "BitXor",
        };
        let _ = writeln!(
            s1,
            "node {lbl} = {op} i64x1 fg=0 pol=l1 proof=0 tok=pure a={prev1} b=$c3"
        );
        prev1 = lbl;
    }
    let _ = writeln!(
        s1,
        "node $ex = SysExit i64x1 fg=0 pol=l1 proof=0 tok=pure a={prev1} b=0"
    );
    s1.push_str("node $fe2 = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0\n");
    s1.push_str("output $f2\n");

    let m0 = assemble_rls(&s0).map_err(|e| format!("assemble v07 syn m0 ({total_nodes}): {e}"))?;
    let m1 = assemble_rls(&s1).map_err(|e| format!("assemble v07 syn m1 ({total_nodes}): {e}"))?;
    Ok(vec![m0, m1])
}

#[test]
#[ignore = "AC-5 release linearity gate; run with cargo test --release test_v07_linear_verify_link_codegen -- --ignored --nocapture --test-threads=1"]
fn test_v07_linear_verify_link_codegen() -> Result<(), String> {
    let m_io = load_and_verify_module("stdlib/io.rls")?;
    let m_cat = load_and_verify_module("perf/v0_7_exit/cat.rls")?;
    let m_wc = load_and_verify_module("perf/v0_7_exit/wc.rls")?;
    let m_grep = load_and_verify_module("perf/v0_7_exit/grep.rls")?;
    let m_csvk = load_and_verify_module("perf/v0_7_exit/csv_kernel.rls")?;
    let m_csva = load_and_verify_module("perf/v0_7_exit/csv_agg.rls")?;

    let syn_6k = build_v07_synthetic_multi_module(6_000)?;
    let syn_60k = build_v07_synthetic_multi_module(60_000)?;

    let cases: [(&str, &str, Vec<RulProgram>); 6] = [
        ("cat", "cat::main", vec![m_io.clone(), m_cat]),
        ("wc", "wc::main", vec![m_io.clone(), m_wc]),
        ("grep", "grep::main", vec![m_io.clone(), m_grep]),
        ("csv_agg", "csv_agg::main", vec![m_io, m_csvk, m_csva]),
        ("stress_6k", "syn::main", syn_6k),
        ("stress_60k", "syn::main", syn_60k),
    ];

    println!(
        "\n{:<12} {:>8} {:>12} {:>12} {:>12} {:>10}",
        "Program", "Nodes", "Verify (ns)", "Link (ns)", "Codegen (ns)", "cg ns/node"
    );
    println!("{}", "-".repeat(72));

    let mut v_6k = 0u64;
    let mut l_6k = 0u64;
    let mut c_6k = 0u64;
    let mut v_60k = 0u64;
    let mut l_60k = 0u64;
    let mut c_60k = 0u64;

    for (name, entry, mods) in &cases {
        let mut best_verify = u64::MAX;
        let mut best_link = u64::MAX;
        let mut best_cg = u64::MAX;
        let mut linked_prog: Option<RulProgram> = None;

        for _ in 0..5 {
            let tv0 = Instant::now();
            for m in mods {
                verify_module(m).map_err(|e| format!("{name} verify_module: {e}"))?;
            }
            let v_ns = u64::try_from(tv0.elapsed().as_nanos()).unwrap_or(u64::MAX);
            best_verify = best_verify.min(v_ns);

            let tl0 = Instant::now();
            let rep = link_modules(
                mods,
                &LinkOptions {
                    entry_export: Some((*entry).to_owned()),
                    capability_mask: Some(V07_EXIT_CAP),
                },
            )
            .map_err(|e| format!("{name} link: {e}"))?;
            let l_ns = u64::try_from(tl0.elapsed().as_nanos()).unwrap_or(u64::MAX);
            best_link = best_link.min(l_ns);
            linked_prog = Some(rep.program);
        }

        let prog = linked_prog.ok_or_else(|| format!("{name}: missing linked program"))?;
        for _ in 0..15 {
            let (_, cg_rep) =
                compile_to_elf64_bytes(&prog).map_err(|e| format!("{name} codegen: {e}"))?;
            best_cg = best_cg.min(cg_rep.codegen_ns);
        }

        let nodes = prog.nodes.len() as u64;
        let cg_ns_per_node = (best_cg as f64) / (nodes.max(1) as f64);
        println!(
            "{name:<12} {nodes:>8} {best_verify:>12} {best_link:>12} {best_cg:>12} {cg_ns_per_node:>9.2}"
        );

        if *name == "stress_6k" {
            v_6k = best_verify;
            l_6k = best_link;
            c_6k = best_cg;
        } else if *name == "stress_60k" {
            v_60k = best_verify;
            l_60k = best_link;
            c_60k = best_cg;
            assert!(
                cg_ns_per_node <= 50.0,
                "stress_60k AOT codegen {cg_ns_per_node:.2} ns/node exceeded 50.0 ns/node limit"
            );
        }
    }

    let rv = (v_60k as f64) / (v_6k.max(1) as f64);
    let rl = (l_60k as f64) / (l_6k.max(1) as f64);
    let rc = (c_60k as f64) / (c_6k.max(1) as f64);
    println!("\n60k / 6k scaling ratios (limit <= 15.0x):");
    println!("  verify_module : {rv:.2}x ({v_60k} ns / {v_6k} ns)");
    println!("  link_modules  : {rl:.2}x ({l_60k} ns / {l_6k} ns)");
    println!("  AOT codegen   : {rc:.2}x ({c_60k} ns / {c_6k} ns)");

    assert!(rv <= 15.0, "verify_module 60k/6k ratio {rv:.2}x > 15.0x");
    assert!(rl <= 15.0, "link_modules 60k/6k ratio {rl:.2}x > 15.0x");
    assert!(rc <= 15.0, "AOT codegen 60k/6k ratio {rc:.2}x > 15.0x");
    Ok(())
}

// =========================================================================
// AC-6: Normative `docs/rul_spec_v0.md` 91-Opcode & 12-ProofRuleKind Check
// =========================================================================
#[test]
fn test_v07_spec_opcode_catalog_consistency() -> Result<(), String> {
    let spec_path = repo_root().join("docs/rul_spec_v0.md");
    let spec =
        fs::read_to_string(&spec_path).map_err(|e| format!("read {}: {e}", spec_path.display()))?;

    // 1. Enumerate EVERY Opcode variant from 0x00..=0xFF and assert exact count == 91
    //    and exact presence of `0xXX` + variant name in docs/rul_spec_v0.md.
    let mut opcodes: Vec<(u8, Opcode)> = Vec::new();
    for raw in 0u8..=u8::MAX {
        if let Ok(op) = Opcode::from_u8(raw) {
            opcodes.push((raw, op));
        }
    }
    assert_eq!(
        opcodes.len(),
        105,
        "expected exactly 105 opcodes in v0.9 ISA (91 v0.7 + 12 v0.8 channel/task/eventfd + 2 v0.9 FFI opcodes), found {}",
        opcodes.len()
    );

    let mut missing_ops: Vec<String> = Vec::new();
    for (raw, op) in &opcodes {
        let needle = format!("`0x{raw:02X}` `{op:?}`");
        if !spec.contains(&needle) {
            missing_ops.push(needle);
        }
    }
    assert!(
        missing_ops.is_empty(),
        "docs/rul_spec_v0.md is missing opcode catalog entries: {missing_ops:?}"
    );

    // 2. Verify all 13 ProofRuleKind variants appear with their discriminant and name.
    let proof_kinds: [(u16, ProofRuleKind); 13] = [
        (1, ProofRuleKind::SliceBounds),
        (2, ProofRuleKind::GatherIndexInBounds),
        (3, ProofRuleKind::BlockSig),
        (4, ProofRuleKind::LoopBound),
        (5, ProofRuleKind::FuncSig),
        (6, ProofRuleKind::RegionDecl),
        (7, ProofRuleKind::RegionIndexInBounds),
        (8, ProofRuleKind::FuncRegionEffect),
        (9, ProofRuleKind::ConstDataSeg),
        (10, ProofRuleKind::ConstDataInBounds),
        (11, ProofRuleKind::BrTableSpec),
        (12, ProofRuleKind::CallTable),
        (13, ProofRuleKind::ChanDecl),
    ];
    for (disc, kind) in proof_kinds {
        assert_eq!(kind as u16, disc);
        let needle = format!("`{disc} = {kind:?}`");
        assert!(
            spec.contains(&needle),
            "docs/rul_spec_v0.md is missing ProofRuleKind entry {needle}"
        );
    }

    // 3. Assert all v0.4-v0.6 normative sections remain intact (no accidental deletion/abbreviation).
    let required_headings = [
        "## 1. Scope & Architectural Invariants",
        "## 2. Binary Layout of `.rl`",
        "### 2.1. `RulHeader` (64 bytes)",
        "### 2.2. `ArenaDescriptor` (16 bytes)",
        "### 2.3. `ProofEntry` (16 bytes",
        "### 2.4. 128-Bit `NodeFrame` Instruction Layout (16 bytes)",
        "### 2.5. Section 5a (`const_data`) Layout & Validation Rules",
        "### 2.6. Section 5b (`link_meta`) Canonical Symbol Table (`RLMK` v1)",
        "## 3. Single-Pass $O(N)$ Linear Verification, Ownership, Cost & Linking Rules",
        "## 4. 3-Tier Execution Engine, Direct `ELF64` AOT, Stdlib & Exit Programs",
    ];
    for h in required_headings {
        assert!(
            spec.contains(h),
            "docs/rul_spec_v0.md lost normative heading: {h}"
        );
    }

    // 4. Assert key v0.7 normative concepts are documented.
    let required_v07_terms = [
        "CAP_FS_READ",
        "CAP_FS_WRITE",
        "CAP_NET",
        "CAP_NET_RING",
        "CAP_CLOCK",
        "CAP_STDIO",
        "CAP_NONE",
        "0..=63",
        "columnar_func_frame_units",
        "acc[k & 7]",
        "(((acc[0] + acc[1]) + (acc[2] + acc[3])) + (acc[4] + acc[5])) + (acc[6] + acc[7])",
        "MSG_NOSIGNAL",
        "EINPROGRESS",
        "--diff-ro",
        "csv_agg",
    ];
    for term in required_v07_terms {
        assert!(
            spec.contains(term),
            "docs/rul_spec_v0.md is missing required v0.7 normative detail: {term}"
        );
    }

    Ok(())
}
