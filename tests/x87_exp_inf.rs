//! Issue #158: `Exp(+inf)` and `Exp(-inf)` through the x87 lowering.
//!
//! Every case is compared with the Tier 0 interpreter: scalar code, `RegionColumn`
//! kernels and flat columnar pipelines of 1..=9 lanes with an infinity in every lane.

#![cfg(all(target_os = "linux", target_arch = "x86_64"))]
#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used)]
#![deny(clippy::expect_used)]
#![deny(clippy::panic)]
#![deny(clippy::indexing_slicing)]

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use rul::aot::{compile_to_elf64_bytes_with_options, AotCompileOptions, TargetCpu};
use rul::bytecode::{NodeFrame, Opcode, RulProgram};
use rul::engine::{execute_tier0_interpreter, RuntimeValue};
use rul::transpiler::assemble_rul;

/// Finite boundary inputs around overflow, underflow and the subnormal range.
const SPECIALS: [f64; 16] = [
    f64::INFINITY,
    f64::NEG_INFINITY,
    f64::NAN,
    0.0,
    -0.0,
    1.0,
    -1.0,
    709.0,
    709.78,
    710.0,
    -708.5,
    -745.0,
    -745.2,
    -746.0,
    5e-324,
    -2.5e-310,
];

const REDUCTIONS: [&str; 3] = ["ReduceSum", "ReduceMin", "ReduceMax"];

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn tmp_path(tag: &str) -> PathBuf {
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!("rul_exp_{tag}_{}_{seq}", std::process::id()))
}

fn host_supports_x86_64_v3() -> bool {
    std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("bmi1")
        && std::arch::is_x86_feature_detected!("bmi2")
        && std::arch::is_x86_feature_detected!("fma")
        && std::arch::is_x86_feature_detected!("ssse3")
        && std::arch::is_x86_feature_detected!("sse4.1")
        && std::arch::is_x86_feature_detected!("popcnt")
        && std::arch::is_x86_feature_detected!("lzcnt")
}

fn target_profiles(require_avx2: bool) -> Vec<TargetCpu> {
    let mut profiles = Vec::new();
    if !require_avx2 || std::arch::is_x86_feature_detected!("avx2") {
        profiles.push(TargetCpu::Baseline);
    }
    if host_supports_x86_64_v3() {
        profiles.push(TargetCpu::X86_64V3);
    }
    profiles
}

fn run(program: &RulProgram, data: Option<&[f64]>, target_cpu: TargetCpu) -> Result<f64, String> {
    let options = AotCompileOptions {
        target_cpu,
        ..AotCompileOptions::default()
    };
    let (elf, _report) = compile_to_elf64_bytes_with_options(program, options)
        .map_err(|e| format!("compile: {e}"))?;
    let exe = tmp_path("exe");
    let data_path = tmp_path("data");
    fs::write(&exe, elf).map_err(|e| e.to_string())?;
    fs::set_permissions(&exe, fs::Permissions::from_mode(0o755)).map_err(|e| e.to_string())?;
    let mut command_data = None;
    if let Some(values) = data {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        fs::write(&data_path, bytes).map_err(|e| e.to_string())?;
        command_data = Some(&data_path);
    }
    let mut attempt = 0u32;
    let output = loop {
        let mut cmd = Command::new(&exe);
        if let Some(path) = command_data {
            cmd.arg(path);
        }
        match cmd.output() {
            // ETXTBSY: another test thread forked while this file was still open.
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

fn tier0(program: &RulProgram, inputs: &[&[f64]]) -> Result<f64, String> {
    let report = execute_tier0_interpreter(program, inputs).map_err(|e| e.to_string())?;
    match report.output {
        RuntimeValue::Scalar(v) => Ok(v),
        RuntimeValue::TypedScalar(v) => Ok(f64::from_bits(v.bits)),
        other => Err(format!("unexpected tier0 output {other:?}")),
    }
}

/// NaN, infinities and zeros must match exactly; other values within 2 ULP.
fn check(got: f64, want: f64, context: &str) -> Result<(), String> {
    let same = if want.is_nan() {
        got.is_nan()
    } else if want.is_infinite() || want == 0.0 {
        got.to_bits() == want.to_bits()
    } else {
        got.is_finite() && got.to_bits().abs_diff(want.to_bits()) <= 2
    };
    if same {
        Ok(())
    } else {
        Err(format!("{context}: got {got:e}, Tier 0 {want:e}"))
    }
}

/// Replaces the `ConstF64` payloads of `program`, in node order.
fn set_constants(program: &mut RulProgram, values: &[f64]) {
    let mut values = values.iter();
    for node in &mut program.nodes {
        if node.opcode == Opcode::ConstF64 {
            if let Some(&v) = values.next() {
                *node = NodeFrame::const_f64(v, node.schedule);
            }
        }
    }
}

#[test]
fn scalar_exp_matches_tier0() -> Result<(), String> {
    let source = "\
cap 0x0
proof auto rule=func_sig target=0 lo=0 hi=0 witness=f64

$entry = Func f64x1 0
$a = ConstF64 1.5
$r = Exp f64x1 $a
End f64x1 $r
output $entry
";
    let mut program = assemble_rul(source).map_err(|e| e.to_string())?;
    for target_cpu in target_profiles(false) {
        for x in SPECIALS {
            set_constants(&mut program, &[x]);
            check(
                run(&program, None, target_cpu)?,
                tier0(&program, &[])?,
                &format!("scalar [{target_cpu}] exp({x:e})"),
            )?;
        }
    }
    Ok(())
}

/// `n` lanes of finite values with `special` at `position`.
fn lanes(n: usize, position: usize, special: f64) -> Vec<f64> {
    (0..n)
        .map(|i| {
            if i == position {
                special
            } else {
                (i as f64).mul_add(0.5, -1.0)
            }
        })
        .collect()
}

/// The inputs of every shape: each infinity in every lane, then all the specials.
fn lane_cases() -> Vec<Vec<f64>> {
    let mut cases = Vec::new();
    for n in 1..=9 {
        for position in 0..n {
            for special in [f64::INFINITY, f64::NEG_INFINITY] {
                cases.push(lanes(n, position, special));
            }
        }
    }
    cases
}

fn special_cases() -> Vec<Vec<f64>> {
    SPECIALS
        .iter()
        .flat_map(|&x| [vec![x], vec![x; 3], vec![x; 5]])
        .collect()
}

/// A `RegionColumn` kernel applying `Exp` to a region filled lane by lane.
fn kernel_program(n: usize, reduction: &str) -> Result<RulProgram, String> {
    let mut fill = String::new();
    for i in 0..n {
        fill.push_str(&format!(
            "node $i{i} = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64={i}\n\
             node $v{i} = ConstF64 f64x1 fg=0 pol=l1 proof=0 tok=pure const=1.5\n\
             node $s{i} = RegionStore f64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$i{i} c=$v{i}\n"
        ));
    }
    let source = format!(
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
node $red = {reduction} f64x1 fg=1 pol=simd proof=0 tok=pure a=$ex b=0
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
    assemble_rul(&source).map_err(|e| format!("kernel n={n}: {e}"))
}

fn flat_program(n: usize, reduction: &str) -> Result<RulProgram, String> {
    let source = format!(
        "\
cap NONE
arena 0 len={n} lane=f64x8 mut=false align=64 ver=1
node $a = ArenaInput f64x8 fg=0 pol=l1 proof=0 tok=read(0,1) a=0 b=0
node $ex = Exp f64x8 fg=0 pol=l1 proof=0 tok=pure a=$a b=0
node $red = {reduction} f64x1 fg=0 pol=l1 proof=0 tok=pure a=$ex b=0
output $red
"
    );
    assemble_rul(&source).map_err(|e| format!("flat n={n}: {e}"))
}

#[test]
fn region_column_exp_matches_tier0() -> Result<(), String> {
    // The vector loop of this path needs AVX2.
    let profiles = target_profiles(true);
    if profiles.is_empty() {
        return Ok(());
    }
    // `min` / `max` over NaN lanes are outside this test: only `sum` sees them.
    for target_cpu in profiles {
        let infinities = lane_cases().into_iter().map(|c| (c, &REDUCTIONS[..]));
        let specials = special_cases().into_iter().map(|c| (c, &REDUCTIONS[..1]));
        for (values, reductions) in infinities.chain(specials) {
            for reduction in reductions {
                let mut program = kernel_program(values.len(), reduction)?;
                set_constants(&mut program, &values);
                check(
                    run(&program, None, target_cpu)?,
                    tier0(&program, &[])?,
                    &format!("kernel [{target_cpu}] {reduction} {values:?}"),
                )?;
            }
        }
    }
    Ok(())
}

#[test]
fn flat_pipeline_exp_matches_tier0() -> Result<(), String> {
    let profiles = target_profiles(true);
    if profiles.is_empty() {
        return Ok(());
    }
    for target_cpu in profiles {
        let infinities = lane_cases().into_iter().map(|c| (c, &REDUCTIONS[..]));
        let specials = special_cases().into_iter().map(|c| (c, &REDUCTIONS[..1]));
        for (values, reductions) in infinities.chain(specials) {
            for reduction in reductions {
                let program = flat_program(values.len(), reduction)?;
                check(
                    run(&program, Some(&values), target_cpu)?,
                    tier0(&program, &[&values])?,
                    &format!("flat [{target_cpu}] {reduction} {values:?}"),
                )?;
            }
        }
    }
    Ok(())
}
