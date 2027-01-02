//! Issue #159: baseline x86_64 AOT must not emit ungated SSE4.1 `roundsd` instructions.
//!
//! Verifies machine-code encoding (`baseline` emits zero `roundsd`, `x86-64-v3` retains
//! `roundsd` for `Floor`/`Ceil`) and differential equivalence against Tier 0 for `Floor`,
//! `Ceil`, and `Cast (F64 -> U8)` across scalar, columnar, tail, and post-reduction paths.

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

use rul::aot::{
    compile_to_elf64_bytes_with_options, AotCompileOptions, TargetCpu, AOT_EXIT_CAST_ERR,
};
use rul::bytecode::{NodeFrame, Opcode, RulProgram};
use rul::engine::{execute_tier0_interpreter, RuntimeValue};
use rul::transpiler::assemble_rul;

/// Boundary inputs for `Floor` and `Ceil`, including signed zeros, half-integers,
/// infinities, NaN, `±2^52` integer-precision boundary, huge floats, and subnormals.
const ROUND_BOUNDARIES: [f64; 27] = [
    0.0,
    -0.0,
    0.5,
    -0.5,
    1.0,
    -1.0,
    1.5,
    -1.5,
    2.0,
    -2.0,
    f64::INFINITY,
    f64::NEG_INFINITY,
    f64::NAN,
    4_503_599_627_370_496.0,  // +2^52
    -4_503_599_627_370_496.0, // -2^52
    4_503_599_627_370_495.5,  // +(2^52 - 0.5)
    -4_503_599_627_370_495.5, // -(2^52 - 0.5)
    4_503_599_627_370_497.5,  // rounds in f64 to 2^52 + 2
    -4_503_599_627_370_497.5, // rounds in f64 to -(2^52 + 2)
    1.0e300,
    -1.0e300,
    f64::MAX,
    f64::MIN,
    5.0e-324,
    -5.0e-324,
    2.225_073_858_507_201e-308,
    -2.225_073_858_507_201e-308,
];

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn tmp_path(tag: &str) -> PathBuf {
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!("rul_roundsd_{tag}_{}_{seq}", std::process::id()))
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

fn target_profiles() -> Vec<TargetCpu> {
    let mut profiles = vec![TargetCpu::Baseline];
    if host_supports_x86_64_v3() {
        profiles.push(TargetCpu::X86_64V3);
    }
    profiles
}

fn compile_elf(program: &RulProgram, target_cpu: TargetCpu) -> Result<Vec<u8>, String> {
    let options = AotCompileOptions {
        target_cpu,
        ..AotCompileOptions::default()
    };
    let (elf, _report) = compile_to_elf64_bytes_with_options(program, options)
        .map_err(|e| format!("compile [{target_cpu}]: {e}"))?;
    Ok(elf)
}

/// Returns the executable `.text` segment slice from an ELF64 image emitted by Rul.
fn elf_exec_segment(elf: &[u8]) -> Result<&[u8], String> {
    if elf.len() < 64 {
        return Err("ELF image shorter than 64 bytes".to_string());
    }
    let phoff = u64::from_le_bytes(
        elf.get(32..40)
            .and_then(|s| <[u8; 8]>::try_from(s).ok())
            .ok_or_else(|| "missing e_phoff".to_string())?,
    ) as usize;
    let phentsize = u16::from_le_bytes(
        elf.get(54..56)
            .and_then(|s| <[u8; 2]>::try_from(s).ok())
            .ok_or_else(|| "missing e_phentsize".to_string())?,
    ) as usize;
    let phnum = u16::from_le_bytes(
        elf.get(56..58)
            .and_then(|s| <[u8; 2]>::try_from(s).ok())
            .ok_or_else(|| "missing e_phnum".to_string())?,
    ) as usize;
    for i in 0..phnum {
        let base = phoff.saturating_add(i.saturating_mul(phentsize));
        let p_type = u32::from_le_bytes(
            elf.get(base..base + 4)
                .and_then(|s| <[u8; 4]>::try_from(s).ok())
                .ok_or_else(|| "truncated phdr".to_string())?,
        );
        let p_flags = u32::from_le_bytes(
            elf.get(base + 4..base + 8)
                .and_then(|s| <[u8; 4]>::try_from(s).ok())
                .ok_or_else(|| "truncated phdr flags".to_string())?,
        );
        // PT_LOAD (1) with PF_X (1)
        if p_type == 1 && (p_flags & 1) != 0 {
            let p_offset = u64::from_le_bytes(
                elf.get(base + 8..base + 16)
                    .and_then(|s| <[u8; 8]>::try_from(s).ok())
                    .ok_or_else(|| "truncated p_offset".to_string())?,
            ) as usize;
            let p_filesz = u64::from_le_bytes(
                elf.get(base + 32..base + 40)
                    .and_then(|s| <[u8; 8]>::try_from(s).ok())
                    .ok_or_else(|| "truncated p_filesz".to_string())?,
            ) as usize;
            let start = p_offset.max(phoff.saturating_add(phnum.saturating_mul(phentsize)));
            let end = p_offset.saturating_add(p_filesz).min(elf.len());
            return elf
                .get(start..end)
                .ok_or_else(|| "invalid executable segment bounds".to_string());
        }
    }
    Err("no executable PT_LOAD segment found".to_string())
}

/// Counts SSE4.1 `roundsd` encodings (`66 [REX] 0F 3A 0B`) in an executable machine-code slice.
fn count_roundsd_encodings(code: &[u8]) -> usize {
    let mut count = 0usize;
    for i in 0..code.len() {
        if code.get(i).copied() != Some(0x66) {
            continue;
        }
        if code.get(i + 1..i + 4) == Some(&[0x0F, 0x3A, 0x0B]) {
            count = count.saturating_add(1);
        } else if let Some(&rex) = code.get(i + 1) {
            if (0x40..=0x4F).contains(&rex) && code.get(i + 2..i + 5) == Some(&[0x0F, 0x3A, 0x0B]) {
                count = count.saturating_add(1);
            }
        }
    }
    count
}

fn run_raw(
    program: &RulProgram,
    data: Option<&[f64]>,
    target_cpu: TargetCpu,
) -> Result<(Option<i32>, Vec<u8>), String> {
    let elf = compile_elf(program, target_cpu)?;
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
    Ok((output.status.code(), output.stdout))
}

fn run_f64(
    program: &RulProgram,
    data: Option<&[f64]>,
    target_cpu: TargetCpu,
) -> Result<f64, String> {
    let (code, stdout) = run_raw(program, data, target_cpu)?;
    if code != Some(0) {
        return Err(format!("non-zero exit code {code:?}"));
    }
    let bytes = <[u8; 8]>::try_from(stdout.as_slice())
        .map_err(|_e| format!("expected 8 bytes, got {}", stdout.len()))?;
    Ok(f64::from_le_bytes(bytes))
}

fn tier0_f64(program: &RulProgram, inputs: &[&[f64]]) -> Result<f64, String> {
    let report = execute_tier0_interpreter(program, inputs).map_err(|e| e.to_string())?;
    match report.output {
        RuntimeValue::Scalar(v) => Ok(v),
        RuntimeValue::TypedScalar(v) => Ok(f64::from_bits(v.bits)),
        other => Err(format!("unexpected tier0 output {other:?}")),
    }
}

fn check_exact_f64(got: f64, want: f64, context: &str) -> Result<(), String> {
    let ok = if want.is_nan() {
        got.is_nan()
    } else {
        got.to_bits() == want.to_bits()
    };
    if ok {
        Ok(())
    } else {
        Err(format!(
            "{context}: got {got:e} (0x{:016x}), Tier 0 {want:e} (0x{:016x})",
            got.to_bits(),
            want.to_bits()
        ))
    }
}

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

fn scalar_round_program(op: &str) -> Result<RulProgram, String> {
    let source = format!(
        "\
cap 0x0
proof auto rule=func_sig target=0 lo=0 hi=0 witness=f64

$entry = Func f64x1 0
$a = ConstF64 1.5
$r = {op} f64x1 $a
End f64x1 $r
output $entry
"
    );
    assemble_rul(&source).map_err(|e| e.to_string())
}

/// Scalar `Func` keeping 12 live `f64` values across `Floor`/`Ceil` so both low and high
/// XMM registers (`xmm2..=xmm15`, REX-encoded) are exercised.
fn high_xmm_pressure_round_program(op: &str) -> Result<RulProgram, String> {
    let mut body = String::new();
    for i in 0..12usize {
        body.push_str(&format!("$c{i} = ConstF64 1.5\n"));
    }
    for i in 0..12usize {
        body.push_str(&format!("$r{i} = {op} f64x1 $c{i}\n"));
    }
    body.push_str("$s0 = Add f64x1 $r0 $r1\n");
    for i in 2..12usize {
        let prev = i - 2;
        let cur = i - 1;
        body.push_str(&format!("$s{cur} = Add f64x1 $s{prev} $r{i}\n"));
    }
    let source = format!(
        "\
cap 0x0
proof auto rule=func_sig target=0 lo=0 hi=0 witness=f64

$entry = Func f64x1 0
{body}End f64x1 $s10
output $entry
"
    );
    assemble_rul(&source).map_err(|e| e.to_string())
}

fn scalar_cast_f64_u8_program() -> Result<RulProgram, String> {
    let source = "\
cap 0x0
proof auto rule=func_sig target=0 lo=0 hi=0 witness=u8

$entry = Func u8x1 0
$a = ConstF64 42.9
$r = Cast u8x1 $a
End u8x1 $r
output $entry
";
    assemble_rul(source).map_err(|e| e.to_string())
}

fn region_column_round_program(
    n: usize,
    op: &str,
    post_op: Option<&str>,
) -> Result<RulProgram, String> {
    let mut fill = String::new();
    for i in 0..n {
        fill.push_str(&format!(
            "node $i{i} = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64={i}\n\
             node $v{i} = ConstF64 f64x1 fg=0 pol=l1 proof=0 tok=pure const=1.5\n\
             node $s{i} = RegionStore f64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$i{i} c=$v{i}\n"
        ));
    }
    let (post_line, ret_ref) = if let Some(p) = post_op {
        (
            format!("node $post = {p} f64x1 fg=0 pol=l1 proof=0 tok=pure a=$red b=0\n"),
            "$post",
        )
    } else {
        (String::new(), "$red")
    };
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
node $rd = {op} f64x4 fg=1 pol=simd proof=0 tok=pure a=$x b=0
node $red = ReduceSum f64x1 fg=1 pol=simd proof=0 tok=pure a=$rd b=0
{post_line}node $ret = Return f64x1 fg=0 pol=l1 proof=0 tok=pure a={ret_ref} b=0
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
    assemble_rul(&source).map_err(|e| e.to_string())
}

fn flat_round_program(n: usize, op: &str, post_op: Option<&str>) -> Result<RulProgram, String> {
    let (post_line, out_ref) = if let Some(p) = post_op {
        (
            format!("node $post = {p} f64x1 fg=0 pol=l1 proof=0 tok=pure a=$red b=0\n"),
            "$post",
        )
    } else {
        (String::new(), "$red")
    };
    let source = format!(
        "\
cap NONE
arena 0 len={n} lane=f64x8 mut=false align=64 ver=1
node $a = ArenaInput f64x8 fg=0 pol=l1 proof=0 tok=read(0,1) a=0 b=0
node $rd = {op} f64x8 fg=0 pol=l1 proof=0 tok=pure a=$a b=0
node $red = ReduceSum f64x1 fg=0 pol=l1 proof=0 tok=pure a=$rd b=0
{post_line}output {out_ref}
"
    );
    assemble_rul(&source).map_err(|e| e.to_string())
}

#[test]
fn baseline_emits_zero_roundsd_and_v3_retains_roundsd() -> Result<(), String> {
    let round_programs = [
        ("scalar Floor", scalar_round_program("Floor")?),
        ("scalar Ceil", scalar_round_program("Ceil")?),
        ("high-xmm Floor", high_xmm_pressure_round_program("Floor")?),
        ("high-xmm Ceil", high_xmm_pressure_round_program("Ceil")?),
        (
            "RegionColumn Floor+post",
            region_column_round_program(3, "Floor", Some("Ceil"))?,
        ),
        (
            "RegionColumn Ceil+post",
            region_column_round_program(3, "Ceil", Some("Floor"))?,
        ),
        (
            "flat Floor+post",
            flat_round_program(3, "Floor", Some("Ceil"))?,
        ),
        (
            "flat Ceil+post",
            flat_round_program(3, "Ceil", Some("Floor"))?,
        ),
    ];

    for (label, program) in &round_programs {
        let base_elf = compile_elf(program, TargetCpu::Baseline)?;
        let base_code = elf_exec_segment(&base_elf)?;
        let base_count = count_roundsd_encodings(base_code);
        if base_count != 0 {
            return Err(format!(
                "{label}: baseline emitted {base_count} roundsd instructions"
            ));
        }

        let v3_elf = compile_elf(program, TargetCpu::X86_64V3)?;
        let v3_code = elf_exec_segment(&v3_elf)?;
        let v3_count = count_roundsd_encodings(v3_code);
        if v3_count == 0 {
            return Err(format!(
                "{label}: x86-64-v3 did not emit roundsd for Floor/Ceil"
            ));
        }
    }

    let cast_prog = scalar_cast_f64_u8_program()?;
    let cast_base_elf = compile_elf(&cast_prog, TargetCpu::Baseline)?;
    let cast_base_count = count_roundsd_encodings(elf_exec_segment(&cast_base_elf)?);
    if cast_base_count != 0 {
        return Err(format!(
            "Cast F64->U8 baseline emitted {cast_base_count} roundsd instructions"
        ));
    }
    Ok(())
}

#[test]
fn scalar_floor_and_ceil_match_tier0() -> Result<(), String> {
    for op in ["Floor", "Ceil"] {
        let mut program = scalar_round_program(op)?;
        for target_cpu in target_profiles() {
            for x in ROUND_BOUNDARIES {
                set_constants(&mut program, &[x]);
                let got = run_f64(&program, None, target_cpu)?;
                let want = tier0_f64(&program, &[])?;
                check_exact_f64(got, want, &format!("scalar [{target_cpu}] {op}({x:e})"))?;
            }
        }
    }

    // High-XMM register pressure test (preserves live registers across x87 sequence).
    let sample: [f64; 12] = [
        -2.5,
        -1.5,
        -0.5,
        -0.0,
        0.0,
        0.5,
        1.5,
        2.5,
        4_503_599_627_370_495.5,
        -4_503_599_627_370_495.5,
        5.0e-324,
        -5.0e-324,
    ];
    for op in ["Floor", "Ceil"] {
        let mut program = high_xmm_pressure_round_program(op)?;
        set_constants(&mut program, &sample);
        let want = tier0_f64(&program, &[])?;
        for target_cpu in target_profiles() {
            let got = run_f64(&program, None, target_cpu)?;
            check_exact_f64(got, want, &format!("high-xmm [{target_cpu}] {op}"))?;
        }
    }
    Ok(())
}

#[test]
fn flat_tail_and_post_reduce_floor_ceil_match_tier0() -> Result<(), String> {
    for op in ["Floor", "Ceil"] {
        let post_op = if op == "Floor" { "Ceil" } else { "Floor" };
        let prog_1 = flat_round_program(1, op, None)?;
        let prog_post = flat_round_program(3, op, Some(post_op))?;
        for target_cpu in target_profiles() {
            for x in ROUND_BOUNDARIES {
                let data = [x];
                let got = run_f64(&prog_1, Some(&data), target_cpu)?;
                let want = tier0_f64(&prog_1, &[&data])?;
                check_exact_f64(got, want, &format!("flat1 [{target_cpu}] {op}({x:e})"))?;
            }
            let triples: [[f64; 3]; 4] = [
                [-0.5, 0.5, -1.5],
                [4_503_599_627_370_495.5, -4_503_599_627_370_495.5, 1.25],
                [-5.0e-324, 5.0e-324, -0.0],
                [0.0, -0.0, 0.0],
            ];
            for data in triples {
                let got = run_f64(&prog_post, Some(&data), target_cpu)?;
                let want = tier0_f64(&prog_post, &[&data])?;
                check_exact_f64(
                    got,
                    want,
                    &format!("flat3+post [{target_cpu}] {op}/{post_op} {data:?}"),
                )?;
            }
        }
    }
    Ok(())
}

#[test]
fn region_column_tail_and_post_floor_ceil_match_tier0() -> Result<(), String> {
    if !std::arch::is_x86_feature_detected!("avx") {
        return Ok(());
    }
    for op in ["Floor", "Ceil"] {
        let post_op = if op == "Floor" { "Ceil" } else { "Floor" };
        let mut prog_1 = region_column_round_program(1, op, None)?;
        let mut prog_post = region_column_round_program(3, op, Some(post_op))?;
        for target_cpu in target_profiles() {
            for x in ROUND_BOUNDARIES {
                set_constants(&mut prog_1, &[x]);
                let got = run_f64(&prog_1, None, target_cpu)?;
                let want = tier0_f64(&prog_1, &[])?;
                check_exact_f64(got, want, &format!("region1 [{target_cpu}] {op}({x:e})"))?;
            }
            set_constants(&mut prog_post, &[-0.5, 1.75, -2.25]);
            let got = run_f64(&prog_post, None, target_cpu)?;
            let want = tier0_f64(&prog_post, &[])?;
            check_exact_f64(
                got,
                want,
                &format!("region3+post [{target_cpu}] {op}/{post_op}"),
            )?;
        }
    }
    Ok(())
}

#[test]
fn cast_f64_to_u8_matches_tier0() -> Result<(), String> {
    let neg_one_plus_ulp = f64::from_bits((-1.0_f64).to_bits() - 1);
    let below_256_ulp = f64::from_bits(256.0_f64.to_bits() - 1);
    let neg_one_minus_ulp = f64::from_bits((-1.0_f64).to_bits() + 1);
    let above_256_ulp = f64::from_bits(256.0_f64.to_bits() + 1);

    let valid_cases: [(f64, u8); 13] = [
        (neg_one_plus_ulp, 0),
        (-0.5, 0),
        (-5.0e-324, 0),
        (-0.0, 0),
        (0.0, 0),
        (5.0e-324, 0),
        (0.999_999, 0),
        (1.0, 1),
        (42.9, 42),
        (127.5, 127),
        (254.999, 254),
        (255.0, 255),
        (below_256_ulp, 255),
    ];
    let invalid_cases: [f64; 10] = [
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        -1.0,
        neg_one_minus_ulp,
        -100.0,
        256.0,
        above_256_ulp,
        1.0e300,
        -1.0e300,
    ];

    let mut program = scalar_cast_f64_u8_program()?;
    for target_cpu in target_profiles() {
        for (input, expected) in valid_cases {
            set_constants(&mut program, &[input]);
            let tier0_res = execute_tier0_interpreter(&program, &[]).map_err(|e| e.to_string())?;
            let RuntimeValue::TypedScalar(t0) = tier0_res.output else {
                return Err(format!("expected TypedScalar from tier0 for {input:e}"));
            };
            if t0.bits != u64::from(expected) {
                return Err(format!(
                    "tier0 mismatch for {input:e}: got {}, want {expected}",
                    t0.bits
                ));
            }
            let (code, stdout) = run_raw(&program, None, target_cpu)?;
            if code != Some(0) {
                return Err(format!(
                    "cast [{target_cpu}] ({input:e}): expected exit 0, got {code:?}"
                ));
            }
            let bytes = <[u8; 8]>::try_from(stdout.as_slice())
                .map_err(|_e| format!("expected 8 bytes, got {}", stdout.len()))?;
            let got = u64::from_le_bytes(bytes);
            if got != u64::from(expected) {
                return Err(format!(
                    "cast [{target_cpu}] ({input:e}): got {got}, want {expected}"
                ));
            }
        }

        for input in invalid_cases {
            set_constants(&mut program, &[input]);
            if execute_tier0_interpreter(&program, &[]).is_ok() {
                return Err(format!("tier0 unexpectedly accepted cast({input:e})"));
            }
            let (code, _stdout) = run_raw(&program, None, target_cpu)?;
            if code != Some(AOT_EXIT_CAST_ERR) {
                return Err(format!(
                    "cast [{target_cpu}] ({input:e}): expected exit {AOT_EXIT_CAST_ERR}, got {code:?}"
                ));
            }
        }
    }
    Ok(())
}
