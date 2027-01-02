//! Issue #165: x87 `Exp` accuracy under 53-bit x87 precision (Windows x64 default
//! and shared-library hosts) with zero codegen changes on Linux x64 executables.
//!
//! Verifies:
//! 1. Disassembly (`llvm-objdump`): Linux x64 executables emit zero `fnstcw`/`fldcw`
//!    in `emit_x87_exp_slot`, while Windows x64 PE32+ executables and x86_64 shared
//!    libraries (`.so` and `.dll`) emit `fnstcw`, `0x37f` (`64`-bit precision), and
//!    `fldcw` restore around the x87 sequence.
//! 2. Native execution on Windows x64 (where processes start at 53-bit x87 CW `0x027F`)
//!    and Linux x64 across `[-1, 1]`, `[-20, 20]`, `[-700, 700]`, and special values
//!    (`0.0`, `-0.0`, `±inf`, `NaN`, underflow, overflow) for scalar `Exp`, columnar
//!    `Exp` tail, and `--target-cpu baseline` columnar `Exp`, asserting `<= 2 ULP`.
//! 3. Shared-library C host harness (Linux `.so` and Windows `.dll`) that explicitly
//!    sets the x87 control word to `0x027F` (53-bit, round-to-nearest) and `0x067F`
//!    (53-bit, round-down) before every call, asserting both `<= 2 ULP` accuracy across
//!    `[-700, 700]` and exact preservation of the caller's x87 control word on return.

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used)]
#![deny(clippy::expect_used)]
#![deny(clippy::panic)]
#![deny(clippy::indexing_slicing)]

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use rul::aot::{
    compile_shared_lib_elf64_bytes_with_options, compile_to_elf64_bytes_with_options,
    AotCompileOptions, AotTarget, TargetCpu,
};
use rul::bytecode::{NodeFrame, Opcode, RulProgram};
use rul::transpiler::assemble_rul;
use rul::verifier::{verify_program, verify_shared_library};

#[cfg(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
))]
use rul::aot::{
    compile_rl_to_executable_with_options, compile_shared_lib_elf64_with_options,
    generate_c_header, run_compiled_executable, run_compiled_structured_executable,
    write_arena_data_file,
};
#[cfg(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
))]
use rul::engine::{execute_tier0_interpreter, RuntimeValue};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn tmp_path(tag: &str, ext: &str) -> PathBuf {
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "rul_exp_prec_{tag}_{}_{seq}{ext}",
        std::process::id()
    ))
}

/// Exact x86-64 machine-code prologue emitted by `emit_x87_exp_slot` on Win64 / shared libs:
/// `sub rsp, 16; fnstcw [rsp]; mov word [rsp+2], 0x037F; fldcw [rsp+2]`.
const X87_CW_PROLOGUE: &[u8] = &[
    0x48, 0x83, 0xEC, 0x10, // sub rsp, 16
    0xD9, 0x3C, 0x24, // fnstcw word ptr [rsp]
    0x66, 0xC7, 0x44, 0x24, 0x02, 0x7F, 0x03, // mov word ptr [rsp + 2], 0x037F
    0xD9, 0x6C, 0x24, 0x02, // fldcw word ptr [rsp + 2]
];

/// Exact x86-64 machine-code epilogue emitted by `emit_x87_exp_slot` on Win64 / shared libs:
/// `fldcw [rsp]; add rsp, 16`.
const X87_CW_EPILOGUE: &[u8] = &[
    0xD9, 0x2C, 0x24, // fldcw word ptr [rsp]
    0x48, 0x83, 0xC4, 0x10, // add rsp, 16
];

fn count_subslice(haystack: &[u8], needle: &[u8]) -> usize {
    haystack
        .windows(needle.len())
        .filter(|w| *w == needle)
        .count()
}

fn has_llvm_objdump() -> bool {
    Command::new("llvm-objdump")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success())
}

fn disassemble_bytes(bytes: &[u8], start_vaddr: Option<u64>, tag: &str) -> Result<String, String> {
    let path = tmp_path(tag, ".bin");
    fs::write(&path, bytes).map_err(|e| format!("{tag}: write temp binary: {e}"))?;
    let mut cmd = Command::new("llvm-objdump");
    cmd.args(["-d", "--no-show-raw-insn"]);
    if let Some(addr) = start_vaddr {
        cmd.arg(format!("--start-address={addr:#x}"));
        cmd.arg("--arch=x86-64");
    }
    cmd.arg(&path);
    let out = cmd.output();
    let _ = fs::remove_file(&path);
    let out = out.map_err(|e| format!("{tag}: invoke llvm-objdump: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "{tag}: llvm-objdump failed ({}): {}",
            out.status,
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    if text.trim().is_empty() {
        return Err(format!("{tag}: llvm-objdump produced empty output"));
    }
    Ok(text)
}

fn elf_entry_addr(elf: &[u8], tag: &str) -> Result<u64, String> {
    let arr: [u8; 8] = elf
        .get(24..32)
        .and_then(|s| s.try_into().ok())
        .ok_or_else(|| format!("{tag}: ELF64 too short"))?;
    Ok(u64::from_le_bytes(arr))
}

fn scalar_exp_program() -> Result<RulProgram, String> {
    let src = "\
cap 0x0
proof auto rule=func_sig target=0 lo=0 hi=0 witness=f64

$entry = Func f64x1 0
$a = ConstF64 1.5
$r = Exp f64x1 $a
End f64x1 $r
output $entry
";
    let prog = assemble_rul(src).map_err(|e| format!("assemble scalar: {e}"))?;
    verify_program(&prog).map_err(|e| format!("verify scalar: {e}"))?;
    Ok(prog)
}

fn region_column_exp_program(n: usize) -> Result<RulProgram, String> {
    let mut fill = String::new();
    for i in 0..n {
        fill.push_str(&format!(
            "node $i{i} = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64={i}\n\
             node $v{i} = ConstF64 f64x1 fg=0 pol=l1 proof=0 tok=pure const=1.5\n\
             node $s{i} = RegionStore f64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$i{i} c=$v{i}\n"
        ));
    }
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
node $ex = Exp f64x4 fg=1 pol=simd proof=0 tok=pure a=$x b=0
node $red = ReduceSum f64x1 fg=1 pol=simd proof=0 tok=pure a=$ex b=0
node $ret = Return f64x1 fg=0 pol=l1 proof=0 tok=pure a=$red b=0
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
    let prog = assemble_rul(&src).map_err(|e| format!("assemble rc n={n}: {e}"))?;
    verify_program(&prog).map_err(|e| format!("verify rc n={n}: {e}"))?;
    Ok(prog)
}

fn flat_columnar_exp_program(n: usize) -> Result<RulProgram, String> {
    let src = format!(
        "\
cap NONE
arena 0 len={n} lane=f64x8 mut=false align=64 ver=1
node $a = ArenaInput f64x8 fg=0 pol=l1 proof=0 tok=read(0,1) a=0 b=0
node $ex = Exp f64x8 fg=0 pol=l1 proof=0 tok=pure a=$a b=0
node $red = ReduceSum f64x1 fg=0 pol=l1 proof=0 tok=pure a=$ex b=0
output $red
"
    );
    let prog = assemble_rul(&src).map_err(|e| format!("assemble flat n={n}: {e}"))?;
    verify_program(&prog).map_err(|e| format!("verify flat n={n}: {e}"))?;
    Ok(prog)
}

fn shared_lib_exp_program() -> Result<RulProgram, String> {
    let src = "\
cap NONE
c_export 0 func=0 sym=\"rul_exp_scalar\" params=f64 ret=f64
c_export 1 func=1 sym=\"rul_exp_col_sum\" params=buf_ro(0),i64 ret=f64
proof 1 rule=region_decl target=0 lo=0 hi=64 witness=f64:plain
proof 2 rule=func_sig target=0 lo=1 hi=f64 witness=f64
proof 3 rule=func_sig target=1 lo=1 hi=i64 witness=f64
proof 4 rule=func_region_effect func=0 slot=none pre=owned post=owned
proof 5 rule=func_region_effect func=1 slot=0 pre=leased post=leased
node $f0 = Func f64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $x = LocalGet f64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $ex = Exp f64x1 fg=0 pol=l1 proof=0 tok=pure a=$x b=0
node $r0 = Return f64x1 fg=0 pol=l1 proof=0 tok=pure a=$ex b=0
node $e0 = End f64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $f1 = Func f64x1 fg=0 pol=l1 proof=0 tok=pure a=1 b=0
node $n = LocalGet i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $col = RegionColumn f64x4 fg=1 pol=simd proof=0 tok=pure a=0 b=$n
node $cex = Exp f64x4 fg=1 pol=simd proof=0 tok=pure a=$col b=0
node $sum = ReduceSum f64x1 fg=1 pol=simd proof=0 tok=pure a=$cex b=0
node $r1 = Return f64x1 fg=0 pol=l1 proof=0 tok=pure a=$sum b=0
node $e1 = End f64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
output $f0
";
    let prog = assemble_rul(src).map_err(|e| format!("assemble shared lib: {e}"))?;
    verify_shared_library(&prog).map_err(|e| format!("verify shared lib: {e}"))?;
    Ok(prog)
}

#[allow(dead_code)]
fn set_constants(program: &mut RulProgram, values: &[f64]) {
    let mut iter = values.iter();
    for node in &mut program.nodes {
        if node.opcode == Opcode::ConstF64 {
            if let Some(&v) = iter.next() {
                *node = NodeFrame::const_f64(v, node.schedule);
            }
        }
    }
}

#[test]
fn x87_exp_cw_emitted_only_for_win64_and_shared_libs() -> Result<(), String> {
    let run_objdump = has_llvm_objdump();

    let scalar = scalar_exp_program()?;
    let rc_col = region_column_exp_program(5)?;
    let flat_col = flat_columnar_exp_program(5)?;
    let shared = shared_lib_exp_program()?;

    // 1. Linux x64 executables must emit ZERO x87 CW save/restore sequences in Exp.
    for (tag, prog) in [
        ("linux_exe_scalar", &scalar),
        ("linux_exe_rc_col", &rc_col),
        ("linux_exe_flat_col", &flat_col),
    ] {
        let (elf, _) = compile_to_elf64_bytes_with_options(
            prog,
            AotCompileOptions::with_target_cpu(AotTarget::X86_64Linux, TargetCpu::Baseline),
        )
        .map_err(|e| format!("{tag}: compile: {e}"))?;
        assert_eq!(
            count_subslice(&elf, X87_CW_PROLOGUE),
            0,
            "{tag}: Linux executable must not emit x87 CW prologue in emit_x87_exp_slot"
        );
        assert_eq!(
            count_subslice(&elf, X87_CW_EPILOGUE),
            0,
            "{tag}: Linux executable must not emit x87 CW epilogue in emit_x87_exp_slot"
        );
        if run_objdump {
            let entry = elf_entry_addr(&elf, tag)?;
            let asm = disassemble_bytes(&elf, Some(entry), tag)?;
            assert!(
                !asm.contains("fnstcw") && !asm.contains("fldcw"),
                "{tag}: Linux executable must not emit x87 CW save/restore in emit_x87_exp_slot"
            );
        }
    }

    // 2. Windows x64 PE32+ executables MUST emit fnstcw, 0x37f, and fldcw around x87 Exp.
    for (tag, prog) in [
        ("win64_exe_scalar", &scalar),
        ("win64_exe_rc_col", &rc_col),
        ("win64_exe_flat_col", &flat_col),
    ] {
        let (pe, _) = compile_to_elf64_bytes_with_options(
            prog,
            AotCompileOptions::with_target_cpu(AotTarget::X86_64Windows, TargetCpu::Baseline),
        )
        .map_err(|e| format!("{tag}: compile: {e}"))?;
        let pro_cnt = count_subslice(&pe, X87_CW_PROLOGUE);
        let epi_cnt = count_subslice(&pe, X87_CW_EPILOGUE);
        assert!(
            pro_cnt >= 1,
            "{tag}: expected >= 1 x87 CW prologue in Win64 PE32+ Exp sequence, got {pro_cnt}"
        );
        assert_eq!(
            epi_cnt, pro_cnt,
            "{tag}: mismatched x87 CW prologue ({pro_cnt}) vs epilogue ({epi_cnt}) in Win64 PE32+"
        );
        if run_objdump {
            let asm = disassemble_bytes(&pe, None, tag)?;
            let fnstcw_cnt = asm.lines().filter(|l| l.contains("fnstcw")).count();
            let fldcw_cnt = asm.lines().filter(|l| l.contains("fldcw")).count();
            assert!(
                fnstcw_cnt >= 1,
                "{tag}: expected fnstcw in Win64 PE32+ Exp sequence"
            );
            assert_eq!(
                fldcw_cnt,
                fnstcw_cnt * 2,
                "{tag}: expected 2 fldcw (load 0x037F + restore) per fnstcw, got {fldcw_cnt} vs {fnstcw_cnt}"
            );
            assert!(
                asm.contains("0x37f") || asm.contains("$895"),
                "{tag}: expected 0x037F x87 control word immediate in Win64 PE32+ disassembly"
            );
        }
    }

    // 3. Shared libraries on both Linux (.so) and Windows (.dll) MUST emit fnstcw, 0x37f, and fldcw.
    for (tag, target) in [
        ("linux_so_exp", AotTarget::X86_64Linux),
        ("win64_dll_exp", AotTarget::X86_64Windows),
    ] {
        let (bytes, _) = compile_shared_lib_elf64_bytes_with_options(
            &shared,
            AotCompileOptions::with_target_cpu(target, TargetCpu::Baseline),
        )
        .map_err(|e| format!("{tag}: compile: {e}"))?;
        let pro_cnt = count_subslice(&bytes, X87_CW_PROLOGUE);
        let epi_cnt = count_subslice(&bytes, X87_CW_EPILOGUE);
        assert!(
            pro_cnt >= 2,
            "{tag}: expected >= 2 x87 CW prologues in scalar + columnar shared-lib exports, got {pro_cnt}"
        );
        assert_eq!(
            epi_cnt, pro_cnt,
            "{tag}: mismatched x87 CW prologue ({pro_cnt}) vs epilogue ({epi_cnt}) in shared lib"
        );
        if run_objdump {
            let asm = disassemble_bytes(&bytes, None, tag)?;
            let fnstcw_cnt = asm.lines().filter(|l| l.contains("fnstcw")).count();
            let fldcw_cnt = asm.lines().filter(|l| l.contains("fldcw")).count();
            assert!(
                fnstcw_cnt >= 2,
                "{tag}: expected fnstcw in both scalar and columnar shared-lib exports, got {fnstcw_cnt}"
            );
            assert_eq!(
                fldcw_cnt,
                fnstcw_cnt * 2,
                "{tag}: expected 2 fldcw per fnstcw, got {fldcw_cnt} vs {fnstcw_cnt}"
            );
            assert!(
                asm.contains("0x37f") || asm.contains("$895"),
                "{tag}: expected 0x037F x87 control word immediate in shared-lib disassembly"
            );
        }
    }

    Ok(())
}

#[cfg(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
))]
mod native_x86_64_tests {
    use super::*;

    const DOMAIN_AND_SPECIAL_INPUTS: [f64; 34] = [
        // [-1, 1]
        -1.0,
        -0.73,
        -0.125,
        -0.0,
        0.0,
        0.125,
        0.73,
        1.0,
        // [-20, 20]
        -20.0,
        -17.3,
        -11.7,
        -5.5,
        5.5,
        11.7,
        17.3,
        20.0,
        // [-700, 700]
        -700.0,
        -650.25,
        -512.7,
        -300.3,
        -123.456,
        123.456,
        300.3,
        512.7,
        650.25,
        700.0,
        // Specials, overflow, underflow
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        709.0,
        709.78,
        710.0,
        -708.5,
        -746.0,
    ];

    fn check_ulp2(got: f64, want: f64, context: &str) -> Result<(), String> {
        let ok = if want.is_nan() {
            got.is_nan()
        } else if want.is_infinite() || want == 0.0 {
            got.to_bits() == want.to_bits()
        } else {
            got.is_finite() && got.to_bits().abs_diff(want.to_bits()) <= 2
        };
        if ok {
            Ok(())
        } else {
            let ulp = got.to_bits().abs_diff(want.to_bits());
            Err(format!(
                "{context}: got {got:e} ({:#018x}), want {want:e} ({:#018x}), diff={ulp} ULP",
                got.to_bits(),
                want.to_bits()
            ))
        }
    }

    fn tier0_f64(prog: &RulProgram, inputs: &[&[f64]]) -> Result<f64, String> {
        let rep = execute_tier0_interpreter(prog, inputs).map_err(|e| format!("tier0: {e}"))?;
        match rep.output {
            RuntimeValue::Scalar(v) => Ok(v),
            RuntimeValue::TypedScalar(ts) => Ok(f64::from_bits(ts.bits)),
            other => Err(format!("unexpected tier0 output {other:?}")),
        }
    }

    fn run_structured_f64(prog: &RulProgram, cpu: TargetCpu, tag: &str) -> Result<f64, String> {
        let host = AotTarget::host();
        let exe = tmp_path(tag, host.executable_extension());
        compile_rl_to_executable_with_options(
            prog,
            &exe,
            AotCompileOptions::with_target_cpu(host, cpu),
        )
        .map_err(|e| format!("{tag}: compile: {e}"))?;
        let out = run_compiled_structured_executable(&exe, &[]);
        let _ = fs::remove_file(&exe);
        let bytes = out.map_err(|e| format!("{tag}: run: {e}"))?;
        let arr: [u8; 8] = bytes
            .as_slice()
            .try_into()
            .map_err(|_e| format!("{tag}: expected 8 bytes, got {}", bytes.len()))?;
        Ok(f64::from_le_bytes(arr))
    }

    fn run_flat_f64(
        prog: &RulProgram,
        values: &[f64],
        cpu: TargetCpu,
        tag: &str,
    ) -> Result<f64, String> {
        let host = AotTarget::host();
        let exe = tmp_path(tag, host.executable_extension());
        let data = tmp_path(tag, ".bin");
        compile_rl_to_executable_with_options(
            prog,
            &exe,
            AotCompileOptions::with_target_cpu(host, cpu),
        )
        .map_err(|e| format!("{tag}: compile: {e}"))?;
        write_arena_data_file(&data, &[values]).map_err(|e| format!("{tag}: write data: {e}"))?;
        let res = run_compiled_executable(&exe, &data);
        let _ = fs::remove_file(&exe);
        let _ = fs::remove_file(&data);
        res.map_err(|e| format!("{tag}: run: {e}"))
    }

    #[test]
    fn native_exe_exp_accuracy_within_2_ulp_across_domains() -> Result<(), String> {
        // On Windows x64, processes start at 53-bit x87 precision (0x027F); before #165,
        // exp(±700) in scalar / columnar tail / baseline columnar paths drifted by ~349 ULP.
        let mut scalar = scalar_exp_program()?;
        for &x in &DOMAIN_AND_SPECIAL_INPUTS {
            set_constants(&mut scalar, &[x]);
            let want = tier0_f64(&scalar, &[])?;
            let got = run_structured_f64(&scalar, TargetCpu::Baseline, "scalar_base")?;
            check_ulp2(got, want, &format!("scalar baseline exp({x:e})"))?;
        }

        // Columnar RegionColumn (n=1 single tail element and n=5 = 4-lane vector + 1 scalar tail)
        // under `--target-cpu baseline` (always exercises the scalar/x87 fallback path).
        let tail_samples: &[&[f64]] = &[
            &[0.73],
            &[-17.3],
            &[650.25],
            &[-700.0],
            &[700.0],
            &[f64::INFINITY],
            &[f64::NEG_INFINITY],
            &[f64::NAN],
            &[710.0],
            &[-746.0],
            // 5-element slices where lanes 0..4 underflow to 0.0 (-746.0) so element[4] (the x87
            // scalar tail after one 4-lane vector iteration) is directly measured to <= 2 ULP.
            &[-746.0, -746.0, -746.0, -746.0, 700.0],
            &[-746.0, -746.0, -746.0, -746.0, 512.7],
            &[-746.0, -746.0, -746.0, -746.0, -700.0],
            &[-746.0, -746.0, -746.0, -746.0, -20.0],
            &[-746.0, -746.0, -746.0, -746.0, f64::INFINITY],
            &[-746.0, -746.0, -746.0, -746.0, f64::NEG_INFINITY],
            &[-746.0, -746.0, -746.0, -746.0, f64::NAN],
        ];
        for (idx, values) in tail_samples.iter().enumerate() {
            let mut rc = region_column_exp_program(values.len())?;
            set_constants(&mut rc, values);
            let want_rc = tier0_f64(&rc, &[])?;
            let got_rc = run_structured_f64(&rc, TargetCpu::Baseline, &format!("rc_base_{idx}"))?;
            check_ulp2(
                got_rc,
                want_rc,
                &format!("RegionColumn baseline case {idx}"),
            )?;

            let flat = flat_columnar_exp_program(values.len())?;
            let want_flat = tier0_f64(&flat, &[values])?;
            let got_flat = run_flat_f64(
                &flat,
                values,
                TargetCpu::Baseline,
                &format!("flat_base_{idx}"),
            )?;
            check_ulp2(got_flat, want_flat, &format!("flat baseline case {idx}"))?;
        }
        Ok(())
    }

    #[test]
    fn shared_lib_exp_53bit_host_cw_accuracy_and_cw_restoration() -> Result<(), String> {
        let host = AotTarget::host();
        let dir = tmp_path("so_host", "");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).map_err(|e| format!("create_dir_all: {e}"))?;

        let lib_ext = if host.is_pe() { ".dll" } else { ".so" };
        let lib_path = dir.join(format!("librul_exp_prec{lib_ext}"));
        let hdr_path = dir.join("rul_exp_prec.h");
        let c_path = dir.join("host.c");
        let bin_path = dir.join(format!("host{}", host.executable_extension()));

        let prog = shared_lib_exp_program()?;
        compile_shared_lib_elf64_with_options(
            &prog,
            &lib_path,
            AotCompileOptions::with_target_cpu(host, TargetCpu::Baseline),
        )
        .map_err(|e| format!("compile shared lib: {e}"))?;
        let hdr = generate_c_header(&prog).map_err(|e| format!("generate_c_header: {e}"))?;
        fs::write(&hdr_path, hdr.as_bytes()).map_err(|e| format!("write header: {e}"))?;

        let c_src = if host.is_pe() {
            r#"
#include <windows.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "rul_exp_prec.h"

static uint16_t read_x87_cw(void) {
    uint16_t cw = 0;
    __asm__ __volatile__("fnstcw %0" : "=m"(cw));
    return cw;
}
static void write_x87_cw(uint16_t cw) {
    __asm__ __volatile__("fldcw %0" : : "m"(cw));
}
static uint64_t dbl_bits(double d) {
    uint64_t u = 0;
    memcpy(&u, &d, sizeof(u));
    return u;
}
static double bits_dbl(uint64_t u) {
    double d = 0.0;
    memcpy(&d, &u, sizeof(d));
    return d;
}
static int check_val(double got, double want, const char *ctx, double x) {
    if (isnan(want)) {
        if (!isnan(got)) { fprintf(stderr, "%s(%.17g): expected NaN, got %.17g\n", ctx, x, got); return 1; }
        return 0;
    }
    if (isinf(want) || want == 0.0) {
        if (dbl_bits(got) != dbl_bits(want)) {
            fprintf(stderr, "%s(%.17g): bits mismatch got=0x%016llx want=0x%016llx\n",
                    ctx, x, (unsigned long long)dbl_bits(got), (unsigned long long)dbl_bits(want));
            return 1;
        }
        return 0;
    }
    if (!isfinite(got)) {
        fprintf(stderr, "%s(%.17g): non-finite got=%.17g want=%.17g\n", ctx, x, got, want);
        return 1;
    }
    uint64_t a = dbl_bits(got), b = dbl_bits(want);
    uint64_t diff = (a > b) ? (a - b) : (b - a);
    if (diff > 2ULL) {
        fprintf(stderr, "%s(%.17g): diff=%llu ULP (>2) got=%.17g want=%.17g\n",
                ctx, x, (unsigned long long)diff, got, want);
        return 1;
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 2) return 10;
    HMODULE h = LoadLibraryA(argv[1]);
    if (!h) { fprintf(stderr, "LoadLibraryA failed: %lu\n", GetLastError()); return 11; }
    typedef rul_abi_result_t (*fn_scalar_t)(double);
    typedef rul_abi_result_t (*fn_col_t)(const rul_slice_t *, int64_t);
    fn_scalar_t f_scalar = (fn_scalar_t)(void *)(uintptr_t)GetProcAddress(h, "rul_exp_scalar");
    fn_col_t f_col = (fn_col_t)(void *)(uintptr_t)GetProcAddress(h, "rul_exp_col_sum");
    if (!f_scalar || !f_col) return 12;

    const uint16_t saved_default = read_x87_cw();
    const uint16_t test_cws[2] = { 0x027F, 0x067F };
    const double specials[] = {
        0.0, -0.0, 1.0, -1.0, INFINITY, -INFINITY, NAN,
        709.0, 709.78, 710.0, -708.5, -745.0, -745.2, -746.0
    };

    for (int ci = 0; ci < 2; ++ci) {
        uint16_t target_cw = test_cws[ci];
        for (int i = -700; i <= 700; i += 7) {
            double x = (double)i + 0.371;
            if (x > 700.0) x = 700.0;
            write_x87_cw(saved_default);
            double want = exp(x);
            write_x87_cw(target_cw);
            rul_abi_result_t r = f_scalar(x);
            uint16_t after = read_x87_cw();
            write_x87_cw(saved_default);
            if (r.status != RUL_ABI_OK || r.reserved != 0) return 20;
            if (after != target_cw) {
                fprintf(stderr, "scalar CW clobbered: got 0x%04x want 0x%04x\n", after, target_cw);
                return 21;
            }
            if (check_val(bits_dbl(r.bits), want, "scalar", x) != 0) return 22;
        }
        for (size_t si = 0; si < sizeof(specials)/sizeof(specials[0]); ++si) {
            double x = specials[si];
            write_x87_cw(saved_default);
            double want = exp(x);
            write_x87_cw(target_cw);
            rul_abi_result_t r = f_scalar(x);
            uint16_t after = read_x87_cw();
            write_x87_cw(saved_default);
            if (r.status != RUL_ABI_OK || r.reserved != 0) return 23;
            if (after != target_cw) {
                fprintf(stderr, "special CW clobbered: got 0x%04x want 0x%04x\n", after, target_cw);
                return 24;
            }
            if (check_val(bits_dbl(r.bits), want, "special", x) != 0) return 25;
        }
        // Columnar tail (1-element and 5-element slices)
        double one_vals[] = { -700.0, -20.0, -0.73, 0.73, 20.0, 512.7, 700.0, INFINITY, -INFINITY, NAN };
        for (size_t k = 0; k < sizeof(one_vals)/sizeof(one_vals[0]); ++k) {
            double buf[5] = { -746.0, -746.0, -746.0, -746.0, one_vals[k] };
            rul_slice_t sl1 = { &one_vals[k], sizeof(double) };
            rul_slice_t sl5 = { buf, sizeof(buf) };
            write_x87_cw(saved_default);
            double want1 = exp(one_vals[k]);
            double want5 = exp(buf[0]) + exp(buf[1]) + exp(buf[2]) + exp(buf[3]) + exp(buf[4]);
            write_x87_cw(target_cw);
            rul_abi_result_t r1 = f_col(&sl1, 1);
            uint16_t after1 = read_x87_cw();
            rul_abi_result_t r5 = f_col(&sl5, 5);
            uint16_t after5 = read_x87_cw();
            write_x87_cw(saved_default);
            if (r1.status != RUL_ABI_OK || r5.status != RUL_ABI_OK) return 30;
            if (after1 != target_cw || after5 != target_cw) {
                fprintf(stderr, "col CW clobbered: after1=0x%04x after5=0x%04x want=0x%04x\n",
                        after1, after5, target_cw);
                return 31;
            }
            if (check_val(bits_dbl(r1.bits), want1, "col1", one_vals[k]) != 0) return 32;
            if (check_val(bits_dbl(r5.bits), want5, "col5", one_vals[k]) != 0) return 33;
        }
    }
    FreeLibrary(h);
    return 0;
}
"#
        } else {
            r#"
#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "rul_exp_prec.h"

static uint16_t read_x87_cw(void) {
    uint16_t cw = 0;
    __asm__ __volatile__("fnstcw %0" : "=m"(cw));
    return cw;
}
static void write_x87_cw(uint16_t cw) {
    __asm__ __volatile__("fldcw %0" : : "m"(cw));
}
static uint64_t dbl_bits(double d) {
    uint64_t u = 0;
    memcpy(&u, &d, sizeof(u));
    return u;
}
static double bits_dbl(uint64_t u) {
    double d = 0.0;
    memcpy(&d, &u, sizeof(d));
    return d;
}
static int check_val(double got, double want, const char *ctx, double x) {
    if (isnan(want)) {
        if (!isnan(got)) { fprintf(stderr, "%s(%.17g): expected NaN, got %.17g\n", ctx, x, got); return 1; }
        return 0;
    }
    if (isinf(want) || want == 0.0) {
        if (dbl_bits(got) != dbl_bits(want)) {
            fprintf(stderr, "%s(%.17g): bits mismatch got=0x%016llx want=0x%016llx\n",
                    ctx, x, (unsigned long long)dbl_bits(got), (unsigned long long)dbl_bits(want));
            return 1;
        }
        return 0;
    }
    if (!isfinite(got)) {
        fprintf(stderr, "%s(%.17g): non-finite got=%.17g want=%.17g\n", ctx, x, got, want);
        return 1;
    }
    uint64_t a = dbl_bits(got), b = dbl_bits(want);
    uint64_t diff = (a > b) ? (a - b) : (b - a);
    if (diff > 2ULL) {
        fprintf(stderr, "%s(%.17g): diff=%llu ULP (>2) got=%.17g want=%.17g\n",
                ctx, x, (unsigned long long)diff, got, want);
        return 1;
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 2) return 10;
    void *h = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!h) { fprintf(stderr, "dlopen failed: %s\n", dlerror()); return 11; }
    typedef rul_abi_result_t (*fn_scalar_t)(double);
    typedef rul_abi_result_t (*fn_col_t)(const rul_slice_t *, int64_t);
    fn_scalar_t f_scalar = (fn_scalar_t)dlsym(h, "rul_exp_scalar");
    fn_col_t f_col = (fn_col_t)dlsym(h, "rul_exp_col_sum");
    if (!f_scalar || !f_col) return 12;

    const uint16_t saved_default = read_x87_cw();
    const uint16_t test_cws[2] = { 0x027F, 0x067F };
    const double specials[] = {
        0.0, -0.0, 1.0, -1.0, INFINITY, -INFINITY, NAN,
        709.0, 709.78, 710.0, -708.5, -745.0, -745.2, -746.0
    };

    for (int ci = 0; ci < 2; ++ci) {
        uint16_t target_cw = test_cws[ci];
        for (int i = -700; i <= 700; i += 7) {
            double x = (double)i + 0.371;
            if (x > 700.0) x = 700.0;
            write_x87_cw(saved_default);
            double want = exp(x);
            write_x87_cw(target_cw);
            rul_abi_result_t r = f_scalar(x);
            uint16_t after = read_x87_cw();
            write_x87_cw(saved_default);
            if (r.status != RUL_ABI_OK || r.reserved != 0) return 20;
            if (after != target_cw) {
                fprintf(stderr, "scalar CW clobbered: got 0x%04x want 0x%04x\n", after, target_cw);
                return 21;
            }
            if (check_val(bits_dbl(r.bits), want, "scalar", x) != 0) return 22;
        }
        for (size_t si = 0; si < sizeof(specials)/sizeof(specials[0]); ++si) {
            double x = specials[si];
            write_x87_cw(saved_default);
            double want = exp(x);
            write_x87_cw(target_cw);
            rul_abi_result_t r = f_scalar(x);
            uint16_t after = read_x87_cw();
            write_x87_cw(saved_default);
            if (r.status != RUL_ABI_OK || r.reserved != 0) return 23;
            if (after != target_cw) {
                fprintf(stderr, "special CW clobbered: got 0x%04x want 0x%04x\n", after, target_cw);
                return 24;
            }
            if (check_val(bits_dbl(r.bits), want, "special", x) != 0) return 25;
        }
        double one_vals[] = { -700.0, -20.0, -0.73, 0.73, 20.0, 512.7, 700.0, INFINITY, -INFINITY, NAN };
        for (size_t k = 0; k < sizeof(one_vals)/sizeof(one_vals[0]); ++k) {
            double buf[5] = { -746.0, -746.0, -746.0, -746.0, one_vals[k] };
            rul_slice_t sl1 = { &one_vals[k], sizeof(double) };
            rul_slice_t sl5 = { buf, sizeof(buf) };
            write_x87_cw(saved_default);
            double want1 = exp(one_vals[k]);
            double want5 = exp(buf[0]) + exp(buf[1]) + exp(buf[2]) + exp(buf[3]) + exp(buf[4]);
            write_x87_cw(target_cw);
            rul_abi_result_t r1 = f_col(&sl1, 1);
            uint16_t after1 = read_x87_cw();
            rul_abi_result_t r5 = f_col(&sl5, 5);
            uint16_t after5 = read_x87_cw();
            write_x87_cw(saved_default);
            if (r1.status != RUL_ABI_OK || r5.status != RUL_ABI_OK) return 30;
            if (after1 != target_cw || after5 != target_cw) {
                fprintf(stderr, "col CW clobbered: after1=0x%04x after5=0x%04x want=0x%04x\n",
                        after1, after5, target_cw);
                return 31;
            }
            if (check_val(bits_dbl(r1.bits), want1, "col1", one_vals[k]) != 0) return 32;
            if (check_val(bits_dbl(r5.bits), want5, "col5", one_vals[k]) != 0) return 33;
        }
    }
    dlclose(h);
    return 0;
}
"#
        };
        fs::write(&c_path, c_src).map_err(|e| format!("write host.c: {e}"))?;

        let compilers = if host.is_pe() {
            ["clang", "gcc", "cc"]
        } else {
            ["cc", "clang", "gcc"]
        };
        let mut cc_out_opt = None;
        for cc in compilers {
            let mut cmd = Command::new(cc);
            cmd.args(["-O2", "-I"])
                .arg(&dir)
                .arg(&c_path)
                .arg("-o")
                .arg(&bin_path);
            if !host.is_pe() {
                cmd.args(["-ldl", "-lm"]);
            }
            if let Ok(out) = cmd.output() {
                cc_out_opt = Some(out);
                break;
            }
        }
        let Some(cc_out) = cc_out_opt else {
            let _ = fs::remove_dir_all(&dir);
            if std::env::var_os("CI").is_some() {
                return Err("no C compiler found on CI to verify shared-lib x87 CW".to_owned());
            }
            return Ok(());
        };
        if !cc_out.status.success() {
            let _ = fs::remove_dir_all(&dir);
            return Err(format!(
                "C host compile failed: {}",
                String::from_utf8_lossy(&cc_out.stderr)
            ));
        }

        // Retry only on transient Linux ETXTBSY (ExecutableFileBusy).
        let mut attempt = 0u32;
        let run_out = loop {
            match Command::new(&bin_path).arg(&lib_path).output() {
                Err(e) if e.kind() == std::io::ErrorKind::ExecutableFileBusy && attempt < 20 => {
                    attempt += 1;
                    std::thread::sleep(std::time::Duration::from_millis(5));
                }
                other => break other,
            }
        };
        let _ = fs::remove_dir_all(&dir);
        let run_out = run_out.map_err(|e| format!("run C host: {e}"))?;
        if !run_out.status.success() {
            return Err(format!(
                "C host failed ({:?}): {}",
                run_out.status.code(),
                String::from_utf8_lossy(&run_out.stderr)
            ));
        }
        Ok(())
    }
}
