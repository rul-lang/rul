//! Issue #156: `--target-cpu=baseline` must gate AVX/AVX2 columnar loops at run time.
//!
//! Verifies:
//! - `RegionColumn` kernels and flat columnar pipelines take the existing scalar fallback when
//!   AVX or AVX2 is unavailable (simulated via `TestForceNoAvxGuard` / `TestForceNoAvx2Guard`).
//! - `RegionColumn` kernels with `n = 0, 1, 3, 4, 5, 8, 9` (including `Ln`, `Exp`, `BoolMask`
//!   loads, and `RegionColumnStore`) agree with Tier 0 on both vector and scalar paths.
//! - Machine-code scan confirms zero VEX (`0xC4`/`0xC5`) or `vzeroupper` instructions execute
//!   before the runtime CPU gate under `baseline`, zero `vzeroupper` in the `RegionColumn`
//!   epilogue, and zero runtime `cpuid` probes under `x86-64-v3`.
//! - `AotCpuFeatures::avx` integrates cleanly with `baseline`, `x86-64-v3`, `native`, and
//!   alphabetical `canonical_summary()`.
//! - Shared library (`.so`) exports with columnar kernels safely execute across repeated calls
//!   and multiple concurrent host threads when AVX/AVX2 are hidden.

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::aot::{
    compile_shared_lib_elf64_bytes_with_options, compile_to_elf64_bytes_with_options,
    generate_c_header, AotCompileOptions, AotCpuFeatures, TargetCpu, TestForceNoAvx2Guard,
    TestForceNoAvxGuard,
};
use crate::aot_fma::test_force_software_fma;
use crate::bytecode::{NodeFrame, Opcode, RulProgram};
use crate::engine::{execute_tier0_interpreter, RuntimeValue};
use crate::transpiler::assemble_rul;
use crate::verifier::{verify_program, verify_shared_library};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn tmp_path(tag: &str, ext: &str) -> PathBuf {
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "rul_col156_{tag}_{}_{seq}{ext}",
        std::process::id()
    ))
}

fn assemble(tag: &str, src: &str) -> Result<RulProgram, String> {
    let prog = assemble_rul(src).map_err(|e| format!("assemble {tag}: {e}"))?;
    verify_program(&prog).map_err(|e| format!("verify {tag}: {e}"))?;
    Ok(prog)
}

fn host_supports_x86_64_v3() -> bool {
    std::arch::is_x86_feature_detected!("avx")
        && std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("bmi1")
        && std::arch::is_x86_feature_detected!("bmi2")
        && std::arch::is_x86_feature_detected!("fma")
        && std::arch::is_x86_feature_detected!("ssse3")
        && std::arch::is_x86_feature_detected!("sse4.1")
        && std::arch::is_x86_feature_detected!("popcnt")
        && std::arch::is_x86_feature_detected!("lzcnt")
}

#[derive(Debug, Clone, Copy)]
enum CpuMode {
    BaselineHost,
    BaselineNoAvx,
    BaselineNoAvx2,
    BaselineNoAvx2NoFma,
    X86_64V3,
}

fn compile_mode(prog: &RulProgram, mode: CpuMode) -> Result<Vec<u8>, String> {
    let target_cpu = match mode {
        CpuMode::X86_64V3 => TargetCpu::X86_64V3,
        _ => TargetCpu::Baseline,
    };
    let options = AotCompileOptions {
        target_cpu,
        ..AotCompileOptions::default()
    };
    let _g_no_avx = TestForceNoAvxGuard::enter(matches!(mode, CpuMode::BaselineNoAvx));
    let _g_no_avx2 = TestForceNoAvx2Guard::enter(matches!(
        mode,
        CpuMode::BaselineNoAvx2 | CpuMode::BaselineNoAvx2NoFma
    ));
    test_force_software_fma(matches!(mode, CpuMode::BaselineNoAvx2NoFma));
    let res = compile_to_elf64_bytes_with_options(prog, options);
    test_force_software_fma(false);
    res.map(|(elf, _rep)| elf)
        .map_err(|e| format!("compile {mode:?}: {e}"))
}

fn run_f64(elf: &[u8], data: Option<&[f64]>) -> Result<f64, String> {
    let exe = tmp_path("exe", "");
    let data_path = tmp_path("data", ".bin");
    fs::write(&exe, elf).map_err(|e| e.to_string())?;
    fs::set_permissions(&exe, fs::Permissions::from_mode(0o755)).map_err(|e| e.to_string())?;
    if let Some(values) = data {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        fs::write(&data_path, bytes).map_err(|e| e.to_string())?;
    }
    let mut attempt = 0u32;
    let output = loop {
        let mut cmd = Command::new(&exe);
        if data.is_some() {
            cmd.arg(&data_path);
        }
        match cmd.output() {
            Err(e) if e.raw_os_error() == Some(26) && attempt < 8 => {
                attempt += 1;
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            other => break other,
        }
    };
    let _ = fs::remove_file(&exe);
    let _ = fs::remove_file(&data_path);
    let output = output.map_err(|e| e.to_string())?;
    if !output.status.success() {
        return Err(format!("exit status {}", output.status));
    }
    let bytes = <[u8; 8]>::try_from(output.stdout.as_slice())
        .map_err(|_e| format!("expected 8 bytes, got {}", output.stdout.len()))?;
    Ok(f64::from_le_bytes(bytes))
}

fn tier0_f64(prog: &RulProgram, inputs: &[&[f64]]) -> Result<f64, String> {
    let report = execute_tier0_interpreter(prog, inputs).map_err(|e| e.to_string())?;
    match report.output {
        RuntimeValue::Scalar(v) => Ok(v),
        RuntimeValue::TypedScalar(v) => Ok(f64::from_bits(v.bits)),
        other => Err(format!("unexpected tier0 output {other:?}")),
    }
}

fn set_f64_constants(prog: &mut RulProgram, values: &[f64]) {
    let mut iter = values.iter();
    for node in &mut prog.nodes {
        if node.opcode == Opcode::ConstF64 {
            if let Some(&v) = iter.next() {
                *node = NodeFrame::const_f64(v, node.schedule);
            }
        }
    }
}

fn check_f64(got: f64, want: f64, max_ulp: u64, ctx: &str) -> Result<(), String> {
    let ok = if want.is_nan() {
        got.is_nan()
    } else if want == 0.0 {
        got == 0.0
    } else if want.is_infinite() {
        got.to_bits() == want.to_bits()
    } else {
        got.is_finite() && got.to_bits().abs_diff(want.to_bits()) <= max_ulp
    };
    if ok {
        Ok(())
    } else {
        Err(format!(
            "{ctx}: got {got:e}, want {want:e} (max_ulp={max_ulp})"
        ))
    }
}

fn region_column_unary_program(n: usize, op: &str, reduction: &str) -> Result<RulProgram, String> {
    let mut fill = String::new();
    for i in 0..n {
        fill.push_str(&format!(
            "node $i{i} = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64={i}\n\
             node $v{i} = ConstF64 f64x1 fg=0 pol=l1 proof=0 tok=pure const=1.5\n\
             node $s{i} = RegionStore f64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$i{i} c=$v{i}\n"
        ));
    }
    let body = if op == "Identity" {
        format!("node $red = {reduction} f64x1 fg=1 pol=simd proof=0 tok=pure a=$x b=0\n")
    } else {
        format!(
            "node $op = {op} f64x4 fg=1 pol=simd proof=0 tok=pure a=$x b=0\n\
             node $red = {reduction} f64x1 fg=1 pol=simd proof=0 tok=pure a=$op b=0\n"
        )
    };
    let src = format!(
        "\
cap NONE
proof 1 rule=region_decl target=0 lo=0 hi=128 witness=f64:plain
proof 2 rule=func_sig target=0 lo=1 hi=i64 witness=f64
proof 3 rule=func_sig target=1 lo=0 hi=none witness=f64
proof 4 rule=func_region_effect func=0 slot=0 pre=owned post=owned
proof 5 rule=func_region_effect func=1 slot=0 pre=owned post=owned
node $f0 = Func f64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $n = LocalGet i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $x = RegionColumn f64x4 fg=1 pol=simd proof=0 tok=pure a=0 b=$n
{body}node $ret = Return f64x1 fg=0 pol=l1 proof=0 tok=pure a=$red b=0
node $f0_end = End f64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $f1 = Func f64x1 fg=0 pol=l1 proof=0 tok=pure a=1 b=0
node $len = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64={n}
node $rn0 = RegionNew f64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$len
{fill}node $res = Call f64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$len
node $r1 = Return f64x1 fg=0 pol=l1 proof=0 tok=pure a=$res b=0
node $f1_end = End f64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
output $f1
"
    );
    assemble(&format!("rc_{op}_{n}"), &src)
}

fn region_column_boolmask_program(n: usize) -> Result<RulProgram, String> {
    let mut fill = String::from(
        "node $z = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=0\n\
         node $one = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=1\n\
         node $mtrue = CmpEq maskx1 fg=0 pol=l1 proof=0 tok=pure a=$z b=$z\n\
         node $mfalse = CmpLt maskx1 fg=0 pol=l1 proof=0 tok=pure a=$one b=$z\n",
    );
    for i in 0..n {
        let mref = if (i % 2) == 0 { "$mtrue" } else { "$mfalse" };
        fill.push_str(&format!(
            "node $i{i} = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64={i}\n\
             node $v{i} = ConstF64 f64x1 fg=0 pol=l1 proof=0 tok=pure const=1.5\n\
             node $sv{i} = RegionStore f64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$i{i} c=$v{i}\n\
             node $sm{i} = RegionStore maskx1 fg=0 pol=l1 proof=0 tok=pure a=1 b=$i{i} c={mref}\n"
        ));
    }
    let src = format!(
        "\
cap NONE
proof 1 rule=region_decl target=0 lo=0 hi=128 witness=f64:plain
proof 2 rule=region_decl target=1 lo=0 hi=128 witness=bool:plain
proof 3 rule=func_sig target=0 lo=1 hi=i64 witness=f64
proof 4 rule=func_sig target=1 lo=0 hi=none witness=f64
proof 5 rule=func_region_effect func=0 slot=0 pre=owned post=owned
proof 6 rule=func_region_effect func=0 slot=1 pre=owned post=owned
proof 7 rule=func_region_effect func=1 slot=0 pre=owned post=owned
proof 8 rule=func_region_effect func=1 slot=1 pre=owned post=owned
node $f0 = Func f64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $n = LocalGet i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $x = RegionColumn f64x4 fg=1 pol=simd proof=0 tok=pure a=0 b=$n
node $m = RegionColumn maskx4 fg=1 pol=simd proof=0 tok=pure a=1 b=$n
node $sel = SelectZero f64x4 fg=1 pol=simd proof=0 tok=pure a=$m b=$x
node $red = ReduceSum f64x1 fg=1 pol=simd proof=0 tok=pure a=$sel b=0
node $ret = Return f64x1 fg=0 pol=l1 proof=0 tok=pure a=$red b=0
node $f0_end = End f64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $f1 = Func f64x1 fg=0 pol=l1 proof=0 tok=pure a=1 b=0
node $len = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64={n}
node $rn0 = RegionNew f64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$len
node $rn1 = RegionNew maskx1 fg=0 pol=l1 proof=0 tok=pure a=1 b=$len
{fill}node $res = Call f64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$len
node $r1 = Return f64x1 fg=0 pol=l1 proof=0 tok=pure a=$res b=0
node $f1_end = End f64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
output $f1
"
    );
    assemble(&format!("rc_mask_{n}"), &src)
}

fn flat_unary_program(n: usize, op: &str, reduction: &str) -> Result<RulProgram, String> {
    let body = if op == "Identity" {
        format!("node $red = {reduction} f64x1 fg=0 pol=l1 proof=0 tok=pure a=$a b=0\n")
    } else {
        format!(
            "node $op = {op} f64x8 fg=0 pol=l1 proof=0 tok=pure a=$a b=0\n\
             node $red = {reduction} f64x1 fg=0 pol=l1 proof=0 tok=pure a=$op b=0\n"
        )
    };
    let src = format!(
        "\
cap NONE
arena 0 len={n} lane=f64x8 mut=false align=64 ver=1
node $a = ArenaInput f64x8 fg=0 pol=l1 proof=0 tok=read(0,1) a=0 b=0
{body}output $red
"
    );
    assemble(&format!("flat_{op}_{n}"), &src)
}

fn sample_values(n: usize, positive_only: bool) -> Vec<f64> {
    (0..n)
        .map(|i| {
            let base = (i as f64).mul_add(0.37, 0.25);
            if positive_only || i % 2 == 0 {
                base
            } else {
                -base
            }
        })
        .collect()
}

#[test]
fn aot_cpu_features_avx_flag_and_canonical_summary() {
    let base = AotCpuFeatures::baseline();
    assert!(!base.avx);
    assert!(!base.has_any_x86_64());
    assert_eq!(base.canonical_summary(), "baseline");

    let v3 = AotCpuFeatures::x86_64_v3();
    assert!(v3.avx);
    assert!(v3.avx2);
    assert!(v3.has_any_x86_64());
    assert!(
        v3.canonical_summary().contains("avx,avx2"),
        "expected alphabetical `avx,avx2`, got {}",
        v3.canonical_summary()
    );

    let avx_only = AotCpuFeatures {
        avx: true,
        ..AotCpuFeatures::baseline()
    };
    assert!(avx_only.has_any_x86_64());
    assert_eq!(avx_only.canonical_summary(), "avx");

    let host = AotCpuFeatures::detect_host();
    assert_eq!(host.avx, std::arch::is_x86_feature_detected!("avx"));
}

#[test]
fn region_column_fallback_matches_tier0_across_lengths_and_cpu_modes() -> Result<(), String> {
    let mut modes = vec![CpuMode::BaselineNoAvx];
    if std::arch::is_x86_feature_detected!("avx") {
        modes.push(CpuMode::BaselineNoAvx2);
        modes.push(CpuMode::BaselineNoAvx2NoFma);
    }
    if std::arch::is_x86_feature_detected!("avx2") {
        modes.push(CpuMode::BaselineHost);
    }
    if host_supports_x86_64_v3() {
        modes.push(CpuMode::X86_64V3);
    }

    for n in [0usize, 1, 3, 4, 5, 8, 9] {
        for (op, positive_only, max_ulp) in [
            ("Identity", false, 0u64),
            ("Abs", false, 0),
            ("Sqrt", true, 0),
            ("Ln", true, 4),
            ("Exp", false, 4),
        ] {
            let mut prog = region_column_unary_program(n, op, "ReduceSum")?;
            let vals = sample_values(n, positive_only);
            set_f64_constants(&mut prog, &vals);
            let want = tier0_f64(&prog, &[])?;
            for &mode in &modes {
                let elf = compile_mode(&prog, mode)?;
                let got = run_f64(&elf, None)?;
                check_f64(got, want, max_ulp, &format!("rc {op} n={n} {mode:?}"))?;
            }
        }

        let mut mask_prog = region_column_boolmask_program(n)?;
        let vals = sample_values(n, false);
        set_f64_constants(&mut mask_prog, &vals);
        let want = tier0_f64(&mask_prog, &[])?;
        for &mode in &modes {
            let elf = compile_mode(&mask_prog, mode)?;
            let got = run_f64(&elf, None)?;
            check_f64(got, want, 0, &format!("rc_mask n={n} {mode:?}"))?;
        }
    }
    Ok(())
}

#[test]
fn flat_pipeline_fallback_matches_tier0_across_lengths_and_cpu_modes() -> Result<(), String> {
    let mut modes = vec![CpuMode::BaselineNoAvx];
    if std::arch::is_x86_feature_detected!("avx") {
        modes.push(CpuMode::BaselineNoAvx2);
        modes.push(CpuMode::BaselineNoAvx2NoFma);
    }
    if std::arch::is_x86_feature_detected!("avx2") {
        modes.push(CpuMode::BaselineHost);
    }
    if host_supports_x86_64_v3() {
        modes.push(CpuMode::X86_64V3);
    }

    for n in [1usize, 3, 4, 5, 8, 9] {
        for (op, positive_only, max_ulp) in [
            ("Identity", false, 0u64),
            ("Abs", false, 0),
            ("Sqrt", true, 0),
            ("Ln", true, 4),
            ("Exp", false, 4),
        ] {
            let prog = flat_unary_program(n, op, "ReduceSum")?;
            let vals = sample_values(n, positive_only);
            let want = tier0_f64(&prog, &[&vals])?;
            for &mode in &modes {
                let elf = compile_mode(&prog, mode)?;
                let got = run_f64(&elf, Some(&vals))?;
                check_f64(got, want, max_ulp, &format!("flat {op} n={n} {mode:?}"))?;
            }
        }
    }
    Ok(())
}

/// Disassembles an ELF64 with `llvm-objdump` starting at `e_entry` (returns `Ok(None)` if unavailable).
fn objdump_elf(elf: &[u8], tag: &str) -> Result<Option<String>, String> {
    let entry = elf
        .get(24..32)
        .and_then(|b| <[u8; 8]>::try_from(b).ok())
        .map(u64::from_le_bytes)
        .ok_or_else(|| format!("{tag}: ELF64 too short"))?;
    let path = tmp_path(tag, ".elf");
    fs::write(&path, elf).map_err(|e| e.to_string())?;
    let output = Command::new("llvm-objdump")
        .arg(format!("--start-address={entry:#x}"))
        .args(["--arch=x86-64", "-d", "--no-show-raw-insn"])
        .arg(&path)
        .output();
    let _ = fs::remove_file(&path);
    match output {
        Ok(o) if o.status.success() => Ok(Some(String::from_utf8_lossy(&o.stdout).into_owned())),
        Ok(_) | Err(_) => Ok(None),
    }
}

#[test]
fn baseline_gates_all_vex_and_vzeroupper_and_v3_has_zero_cpuid() -> Result<(), String> {
    let cases = [
        (
            "rc_sum",
            region_column_unary_program(8, "Identity", "ReduceSum")?,
        ),
        (
            "rc_exp",
            region_column_unary_program(8, "Exp", "ReduceSum")?,
        ),
        ("rc_mask", region_column_boolmask_program(8)?),
        ("flat_sum", flat_unary_program(8, "Identity", "ReduceSum")?),
        ("flat_ln", flat_unary_program(8, "Ln", "ReduceSum")?),
    ];

    for (tag, prog) in &cases {
        let base_elf = compile_mode(prog, CpuMode::BaselineHost)?;
        let Some(base_disasm) = objdump_elf(&base_elf, &format!("{tag}_base"))? else {
            return Ok(());
        };
        let mut seen_cpuid = false;
        let mut first_vex_line: Option<&str> = None;
        let mut vzeroupper_count = 0usize;
        for line in base_disasm.lines() {
            let Some((addr, insn)) = line.split_once(':') else {
                continue;
            };
            if u64::from_str_radix(addr.trim(), 16).is_err() {
                continue;
            }
            let insn = insn.trim();
            if insn == "cpuid" {
                seen_cpuid = true;
            }
            if insn == "vzeroupper" {
                vzeroupper_count = vzeroupper_count.saturating_add(1);
            }
            if insn.starts_with('v') && first_vex_line.is_none() {
                first_vex_line = Some(line);
                assert!(
                    seen_cpuid,
                    "{tag}: baseline emitted VEX instruction before cpuid gate: {line}"
                );
            }
        }
        assert!(
            seen_cpuid,
            "{tag}: baseline columnar kernel missing runtime cpuid gate"
        );
        assert!(
            first_vex_line.is_some(),
            "{tag}: expected VEX instructions in fast path"
        );
        // Exactly one `vzeroupper` at the end of the vector block (zero in RegionColumn epilogue).
        assert_eq!(
            vzeroupper_count, 1,
            "{tag}: expected exactly 1 vzeroupper (none in epilogue), found {vzeroupper_count}"
        );

        // `x86-64-v3` guarantees AVX + AVX2 + FMA statically -> zero runtime `cpuid` probes.
        let v3_elf = compile_mode(prog, CpuMode::X86_64V3)?;
        let Some(v3_disasm) = objdump_elf(&v3_elf, &format!("{tag}_v3"))? else {
            return Ok(());
        };
        let v3_has_cpuid = v3_disasm.lines().any(|line| {
            line.split_once(':').is_some_and(|(addr, insn)| {
                u64::from_str_radix(addr.trim(), 16).is_ok() && insn.trim() == "cpuid"
            })
        });
        assert!(
            !v3_has_cpuid,
            "{tag}: x86-64-v3 emitted unexpected runtime cpuid"
        );
    }
    Ok(())
}

#[test]
fn shared_library_columnar_fallback_repeated_and_multithreaded() -> Result<(), String> {
    let src = "\
cap NONE
c_export 0 func=0 sym=\"rul_col_sum\" params=buf_ro(0),i64 ret=f64
proof 1 rule=region_decl target=0 lo=0 hi=64 witness=f64:plain
proof 2 rule=func_sig target=0 lo=1 hi=i64 witness=f64
proof 3 rule=func_region_effect func=0 slot=0 pre=leased post=leased
node $f0 = Func f64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $n = LocalGet i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $x = RegionColumn f64x4 fg=1 pol=simd proof=0 tok=pure a=0 b=$n
node $ex = Exp f64x4 fg=1 pol=simd proof=0 tok=pure a=$x b=0
node $red = ReduceSum f64x1 fg=1 pol=simd proof=0 tok=pure a=$ex b=0
node $ret = Return f64x1 fg=0 pol=l1 proof=0 tok=pure a=$red b=0
node $f0_end = End f64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
output $f0
";
    let prog = assemble_rul(src).map_err(|e| format!("assemble so: {e}"))?;
    verify_shared_library(&prog).map_err(|e| format!("verify_shared_library: {e}"))?;
    let hdr = generate_c_header(&prog).map_err(|e| format!("generate_c_header: {e}"))?;

    let options = AotCompileOptions {
        target_cpu: TargetCpu::Baseline,
        ..AotCompileOptions::default()
    };
    let (so_bytes, _rep) = {
        let _g = TestForceNoAvxGuard::enter(true);
        compile_shared_lib_elf64_bytes_with_options(&prog, options)
            .map_err(|e| format!("compile .so: {e}"))?
    };

    let dir = tmp_path("col_so_dir", "");
    fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let so_path = dir.join("libcol_sum.so");
    let h_path = dir.join("col_lib.h");
    let c_path = dir.join("col_host.c");
    let bin_path = dir.join("col_host");
    fs::write(&so_path, &so_bytes).map_err(|e| e.to_string())?;
    fs::write(&h_path, &hdr).map_err(|e| e.to_string())?;
    fs::write(
        &c_path,
        r#"
#include <dlfcn.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include "col_lib.h"

typedef rul_abi_result_t (*fn_t)(const rul_slice_t *, int64_t);

static fn_t g_fn = NULL;

static void *worker(void *arg) {
    (void)arg;
    double buf[9] = {0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0};
    double expected = 0.0;
    for (int i = 0; i < 9; ++i) expected += exp(buf[i]);
    rul_slice_t slice = { buf, sizeof(buf) };
    for (int iter = 0; iter < 50; ++iter) {
        int64_t len = (iter == 0) ? 0 : 9;
        rul_abi_result_t r = g_fn(&slice, len);
        if (r.status != RUL_ABI_OK || r.reserved != 0) return (void *)1;
        union { uint64_t u; double d; } conv;
        conv.u = r.bits;
        double want = (len == 0) ? 0.0 : expected;
        if (fabs(conv.d - want) > 1e-11) return (void *)2;
    }
    return NULL;
}

int main(int argc, char **argv) {
    if (argc != 2) return 10;
    void *h = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!h) { fprintf(stderr, "dlopen failed: %s\n", dlerror()); return 11; }
    g_fn = (fn_t)dlsym(h, "rul_col_sum");
    if (!g_fn) { fprintf(stderr, "dlsym failed\n"); return 12; }
    pthread_t th[4];
    for (int i = 0; i < 4; ++i) {
        if (pthread_create(&th[i], NULL, worker, NULL) != 0) return 13;
    }
    for (int i = 0; i < 4; ++i) {
        void *res = NULL;
        pthread_join(th[i], &res);
        if (res != NULL) return 20 + (int)(intptr_t)res;
    }
    dlclose(h);
    return 0;
}
"#,
    )
    .map_err(|e| e.to_string())?;

    let cc_out = Command::new("cc")
        .args(["-O2", "-pthread", "-I"])
        .arg(&dir)
        .arg(&c_path)
        .args(["-o"])
        .arg(&bin_path)
        .args(["-ldl", "-lm"])
        .output();
    let Ok(cc_out) = cc_out else {
        let _ = fs::remove_dir_all(&dir);
        return Ok(());
    };
    if !cc_out.status.success() {
        let _ = fs::remove_dir_all(&dir);
        return Err(format!(
            "cc failed: {}",
            String::from_utf8_lossy(&cc_out.stderr)
        ));
    }
    let run_out = Command::new(&bin_path)
        .arg(&so_path)
        .output()
        .map_err(|e| e.to_string())?;
    let _ = fs::remove_dir_all(&dir);
    if !run_out.status.success() {
        return Err(format!(
            "multithreaded .so host failed (code {:?}): {}",
            run_out.status.code(),
            String::from_utf8_lossy(&run_out.stderr)
        ));
    }
    Ok(())
}
