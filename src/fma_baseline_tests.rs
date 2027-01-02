//! Issue #151: `--target-cpu=baseline` must not execute FMA3 on CPUs that lack it.
//!
//! - Every `vfmadd*` in a baseline binary is reachable only through the CPU check.
//! - The software path matches the hardware path bit for bit, NaN payloads included.

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::aot::{compile_to_elf64_bytes_with_options, AotCompileOptions, TargetCpu};
use crate::aot_fma::test_force_software_fma;
use crate::bytecode::{NodeFrame, Opcode, RulProgram};
use crate::engine::{execute_tier0_interpreter, RuntimeValue};
use crate::transpiler::assemble_rul;
use crate::verifier::verify_program;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn tmp_path(tag: &str) -> PathBuf {
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!("rul_fma_{tag}_{}_{seq}", std::process::id()))
}

fn assemble(tag: &str, src: &str) -> Result<RulProgram, String> {
    let prog = assemble_rul(src).map_err(|e| format!("assemble {tag}: {e}"))?;
    verify_program(&prog).map_err(|e| format!("verify {tag}: {e}"))?;
    Ok(prog)
}

fn compile(prog: &RulProgram, cpu: TargetCpu, software: bool) -> Result<Vec<u8>, String> {
    let options = AotCompileOptions {
        target_cpu: cpu,
        ..AotCompileOptions::default()
    };
    test_force_software_fma(software);
    let result = compile_to_elf64_bytes_with_options(prog, options);
    test_force_software_fma(false);
    result
        .map(|(elf, _report)| elf)
        .map_err(|e| format!("compile: {e}"))
}

fn run(elf: &[u8], data: Option<&[u8]>) -> Result<Vec<u8>, String> {
    use std::os::unix::fs::PermissionsExt;
    let exe = tmp_path("exe");
    let data_path = tmp_path("data");
    fs::write(&exe, elf).map_err(|e| e.to_string())?;
    fs::set_permissions(&exe, fs::Permissions::from_mode(0o755)).map_err(|e| e.to_string())?;
    if let Some(bytes) = data {
        fs::write(&data_path, bytes).map_err(|e| e.to_string())?;
    }
    let mut attempt = 0u32;
    let output = loop {
        let mut cmd = Command::new(&exe);
        if data.is_some() {
            cmd.arg(&data_path);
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
    Ok(output.stdout)
}

/// Scalar FMA of three constants, as in the report.
const SCALAR_CONSTANTS: &str = r"cap 0x0
proof auto rule=func_sig target=0 lo=0 hi=0 witness=f64

$entry = Func f64x1 0
$a = ConstF64 2.0
$b = ConstF64 3.0
$c = ConstF64 4.0
$r = Fma f64x1 $a $b $c
End f64x1 $r
output $entry
";

/// Structured scalar path, with constant and live FMA operands.
const STRUCTURED_SCALAR: &str = r"cap 0x0
proof auto rule=func_sig target=0 lo=2 hi=f64,f64 witness=f64
proof auto rule=func_sig target=1 lo=0 hi=0 witness=f64

Func f64x1 0
$a = LocalGet f64x1 0
$b = LocalGet f64x1 1
$k = ConstF64 0.1
$r0 = Fma f64x1 $a $b $k
$r1 = Fma f64x1 $r0 $a $b
$r2 = Fma f64x1 $a $r1 $r0
$r3 = Fma f64x1 $r2 $r2 $r2
$t = Add $r3 $r1
End f64x1 $t

$entry = Func f64x1 1
$x = ConstF64 1.0000000001
$y = ConstF64 -3.7
$c0 = Call f64x1 0 $x $y
End f64x1 $c0
output $entry
";

/// Columnar kernel `Func` (structured path): `RegionColumn` + `Fma` + `Exp` + `Ln`.
const COLUMNAR_KERNEL: &str = "\
cap NONE
proof 1 rule=region_decl target=0 lo=0 hi=128 witness=f64:plain
proof 2 rule=func_sig target=0 lo=2 hi=i64,f64 witness=f64
proof 3 rule=func_sig target=1 lo=0 hi=none witness=f64
proof 4 rule=func_region_effect func=0 slot=0 pre=owned post=owned
proof 5 rule=func_region_effect func=1 slot=0 pre=owned post=owned
node $f0 = Func f64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $n = LocalGet i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $alpha = LocalGet f64x1 fg=0 pol=l1 proof=0 tok=pure a=1 b=0
node $c1 = ConstF64 f64x1 fg=0 pol=l1 proof=0 tok=pure const=0.3
node $x = RegionColumn f64x4 fg=1 pol=simd proof=0 tok=pure a=0 b=$n
node $y = Fma f64x4 fg=1 pol=simd proof=0 tok=pure a=$x b=$alpha c=$c1
node $ex = Exp f64x4 fg=1 pol=simd proof=0 tok=pure a=$y b=0
node $ln = Ln f64x4 fg=1 pol=simd proof=0 tok=pure a=$ex b=0
node $z = Fma f64x4 fg=1 pol=simd proof=0 tok=pure a=$ln b=$ex c=$y
node $st = RegionColumnStore f64x4 fg=1 pol=simd proof=0 tok=pure a=0 b=$n c=$z
node $sum = ReduceSum f64x1 fg=1 pol=simd proof=0 tok=pure a=$z b=0
node $ret = Return f64x1 fg=0 pol=l1 proof=0 tok=pure a=$sum b=0
node $f0_end = End f64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $f1 = Func f64x1 fg=0 pol=l1 proof=0 tok=pure a=1 b=0
node $len = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=23
node $a = ConstF64 f64x1 fg=0 pol=l1 proof=0 tok=pure const=1.7
node $rn0 = RegionNew f64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$len
node $res = Call f64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$len c=$a
node $r1 = Return f64x1 fg=0 pol=l1 proof=0 tok=pure a=$res b=0
node $f1_end = End f64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
output $f1
";

/// Structured program without any `Func`: its code is emitted by a separate branch.
const STRUCTURED_TOP_LEVEL: &str = "\
cap 0x0
$a = ConstF64 2.0
$b = ConstF64 3.0
$c = ConstF64 4.0
$n = ConstI64 1
$f = Cast f64x1 $n
$r = Fma f64x1 $a $b $c
$t = Add $r $f
output $t
";

const LANES: usize = 8192;

fn arena_header(count: usize) -> String {
    let mut s = String::from("cap NONE\n");
    for i in 0..count {
        s.push_str(&format!(
            "arena {i} len={LANES} lane=f64x8 mut=false align=64 ver=1\n"
        ));
    }
    for i in 0..count {
        s.push_str(&format!(
            "node $a{i} = ArenaInput f64x8 fg=0 pol=l1 proof=0 tok=read({i},1) a={i} b=0\n"
        ));
    }
    s
}

/// Flat columnar path: counts the lanes whose FMA differs from the expected arena
/// (`$a3`), with `1 / r` compared against `$a4` to tell `-0.0` from `+0.0`.
fn flat_compare_program() -> String {
    arena_header(5)
        + "\
node $one = ConstF64 f64x1 fg=0 pol=l1 proof=0 tok=pure const=1.0
node $r = Fma f64x8 fg=0 pol=l1 proof=0 tok=pure a=$a0 b=$a1 c=$a2
node $eq = CmpEq f64x8 fg=0 pol=l1 proof=0 tok=pure a=$r b=$a3
node $inv = Div f64x8 fg=0 pol=l1 proof=0 tok=pure a=$one b=$r
node $eqi = CmpEq f64x8 fg=0 pol=l1 proof=0 tok=pure a=$inv b=$a4
node $s0 = SelectZero f64x8 fg=0 pol=l1 proof=0 tok=pure a=$eq b=$one
node $s1 = SelectZero f64x8 fg=0 pol=l1 proof=0 tok=pure a=$eqi b=$s0
node $sum = ReduceSum f64x1 fg=0 pol=l1 proof=0 tok=pure a=$s1 b=0
output $sum
"
}

/// Flat columnar path through the `ln` / `exp` kernels, which use FMA internally.
fn flat_math_program() -> String {
    arena_header(2)
        + "\
node $ex = Exp f64x8 fg=0 pol=l1 proof=0 tok=pure a=$a0 b=0
node $ln = Ln f64x8 fg=0 pol=l1 proof=0 tok=pure a=$a1 b=0
node $f = Fma f64x8 fg=0 pol=l1 proof=0 tok=pure a=$ex b=$ln c=$a0
node $sum = ReduceSum f64x1 fg=0 pol=l1 proof=0 tok=pure a=$f b=0
output $sum
"
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// Random binary64 bit patterns weighted towards the hard cases.
    fn float_bits(&mut self) -> u64 {
        const SPECIAL: [u64; 15] = [
            0,
            1,
            2,
            0x000F_FFFF_FFFF_FFFF,
            0x0010_0000_0000_0000,
            0x3FF0_0000_0000_0000,
            0x3FF0_0000_0000_0001,
            0x3FEF_FFFF_FFFF_FFFF,
            0x7FEF_FFFF_FFFF_FFFF,
            0x7FF0_0000_0000_0000,
            0x7FF0_0000_0000_0001,
            0x7FF8_0000_0000_0000,
            0x7FF8_0000_0000_0123,
            0x4340_0000_0000_0000,
            0x3CA0_0000_0000_0000,
        ];
        let kind = self.next() % 8;
        let mantissa = self.next() & 0x000F_FFFF_FFFF_FFFF;
        let sign = self.next() & (1 << 63);
        let pick = self.next();
        let exp = |e: u64| sign | (e << 52) | mantissa;
        match kind {
            0 => self.next(),
            1 => sign | SPECIAL.get((pick % 15) as usize).copied().unwrap_or(1),
            2 => exp(pick % 60 + 1),
            3 => exp(1019 + pick % 9),
            4 => exp(963 + pick % 120) & !((1 << (self.next() % 52)) - 1),
            5 => exp(2046 - pick % 60),
            6 => exp(if pick & 1 == 0 { 511 } else { 1533 } + (pick >> 1) % 20),
            _ => sign | (mantissa >> (pick % 52)),
        }
    }

    /// An `(x, y, z)` triple; every third one nearly cancels `x * y`.
    fn triple(&mut self, i: usize) -> [u64; 3] {
        let x = self.float_bits();
        let y = self.float_bits();
        let z = if i % 3 == 1 {
            let product = f64::from_bits(x) * f64::from_bits(y);
            (-product)
                .to_bits()
                .wrapping_add(self.next() % 5)
                .wrapping_sub(2)
        } else {
            self.float_bits()
        };
        [x, y, z]
    }
}

/// Correctly rounded `x * y + z`. `f64::mul_add` is the oracle, except that the
/// musl `fma` returns `+0.0` when `z` is zero and the product underflows to a
/// negative zero.
fn expected_fma(x: f64, y: f64, z: f64) -> f64 {
    if z == 0.0 && x != 0.0 && y != 0.0 && x * y == 0.0 {
        x * y
    } else {
        x.mul_add(y, z)
    }
}

/// `(a, b, c, a * b + c, 1 / (a * b + c))` arenas with non-NaN expected values.
fn compare_arenas(seed: u64) -> Vec<u8> {
    let mut rng = Rng(seed);
    let mut arenas: [Vec<u64>; 5] = Default::default();
    let mut i = 0usize;
    while arenas[0].len() < LANES {
        let [x, y, z] = rng.triple(i);
        i += 1;
        let r = expected_fma(f64::from_bits(x), f64::from_bits(y), f64::from_bits(z));
        if r.is_nan() {
            continue;
        }
        for (arena, bits) in arenas
            .iter_mut()
            .zip([x, y, z, r.to_bits(), (1.0 / r).to_bits()])
        {
            arena.push(bits);
        }
    }
    arenas
        .iter()
        .flatten()
        .flat_map(|b| b.to_le_bytes())
        .collect()
}

fn math_arenas() -> Vec<u8> {
    let exp_in = (0..LANES).map(|i| (i as f64).mul_add(0.0137, -56.0));
    let ln_in = (0..LANES).map(|i| (i as f64).mul_add(1.37, 0.001));
    exp_in.chain(ln_in).flat_map(f64::to_le_bytes).collect()
}

/// `(tag, program, arena data)`.
type Case = (&'static str, RulProgram, Option<Vec<u8>>);

fn programs() -> Result<Vec<Case>, String> {
    Ok(vec![
        ("constants", assemble("constants", SCALAR_CONSTANTS)?, None),
        (
            "structured_scalar",
            assemble("structured_scalar", STRUCTURED_SCALAR)?,
            None,
        ),
        (
            "structured_top_level",
            assemble("structured_top_level", STRUCTURED_TOP_LEVEL)?,
            None,
        ),
        (
            "columnar_kernel",
            assemble("columnar_kernel", COLUMNAR_KERNEL)?,
            None,
        ),
        (
            "flat_compare",
            assemble("flat_compare", &flat_compare_program())?,
            Some(compare_arenas(0x9E37_79B9_7F4A_7C15)),
        ),
        (
            "flat_math",
            assemble("flat_math", &flat_math_program())?,
            Some(math_arenas()),
        ),
    ])
}

/// Every `vfmadd*` address, paired with whether it is only reachable after a
/// `testb $0x4` gate check: `testb; je <stub>; vfmadd` inline, and every branch
/// back to it is a `testb; jne <vfmadd>`.
fn fma_sites(elf: &[u8]) -> Result<Option<Vec<(u64, bool)>>, String> {
    if !crate::fuzz_harness::require_llvm_objdump("fma_sites")? {
        return Ok(None);
    }
    let entry = elf
        .get(24..32)
        .and_then(|b| <[u8; 8]>::try_from(b).ok())
        .map(u64::from_le_bytes)
        .ok_or("ELF too short")?;
    let path = tmp_path("disasm");
    fs::write(&path, elf).map_err(|e| e.to_string())?;
    let output = Command::new("llvm-objdump")
        .arg(format!("--start-address={entry:#x}"))
        .args(["-d", "--no-show-raw-insn"])
        .arg(&path)
        .output();
    let _ = fs::remove_file(&path);
    let output = output.map_err(|e| format!("invoke llvm-objdump: {e}"))?;
    if !output.status.success() {
        return Err(String::from_utf8_lossy(&output.stderr).into_owned());
    }
    let text = String::from_utf8_lossy(&output.stdout);
    let insns: Vec<(u64, &str)> = text
        .lines()
        .filter_map(|line| {
            let (addr, insn) = line.split_once(':')?;
            let addr = u64::from_str_radix(addr.trim(), 16).ok()?;
            Some((addr, insn.trim()))
        })
        .collect();
    let target = |insn: &str| {
        insn.split_whitespace()
            .nth(1)
            .and_then(|t| u64::from_str_radix(t.strip_prefix("0x")?, 16).ok())
    };
    let gate_test = |i: Option<usize>| {
        i.and_then(|i| insns.get(i))
            .is_some_and(|(_, insn)| insn.starts_with("testb\t$0x4,"))
    };
    let mut sites = Vec::new();
    for (i, &(addr, insn)) in insns.iter().enumerate() {
        if !insn.starts_with("vfmadd") {
            continue;
        }
        let inline_check = i
            .checked_sub(1)
            .and_then(|j| insns.get(j))
            .is_some_and(|(_, prev)| prev.starts_with("je"))
            && gate_test(i.checked_sub(2));
        let branches_checked = insns.iter().enumerate().all(|(j, &(_, other))| {
            !other.starts_with('j')
                || target(other) != Some(addr)
                || (other.starts_with("jne") && gate_test(j.checked_sub(1)))
        });
        sites.push((addr, inline_check && branches_checked));
    }
    Ok(Some(sites))
}

#[test]
fn baseline_fma3_is_only_reached_through_the_cpu_check() -> Result<(), String> {
    for (tag, prog, _data) in programs()? {
        let Some(sites) = fma_sites(&compile(&prog, TargetCpu::Baseline, false)?)? else {
            return Ok(());
        };
        assert!(!sites.is_empty(), "{tag}: expected vfmadd in the fast path");
        for (addr, checked) in sites {
            assert!(checked, "{tag}: unguarded vfmadd at {addr:#x}");
        }
        // Profiles that guarantee FMA3 keep the bare instruction.
        let Some(sites) = fma_sites(&compile(&prog, TargetCpu::X86_64V3, false)?)? else {
            return Ok(());
        };
        assert!(!sites.is_empty(), "{tag}: v3 must emit vfmadd");
        assert!(
            sites.iter().all(|&(_, checked)| !checked),
            "{tag}: v3 must not check the CPU"
        );
    }
    Ok(())
}

#[test]
fn software_fma_path_matches_hardware_path() -> Result<(), String> {
    let has_fma = std::arch::is_x86_feature_detected!("fma");
    for (tag, prog, data) in programs()? {
        // The columnar `ln` / `exp` lowerings need AVX2 integer instructions.
        let needs_avx2 = matches!(tag, "columnar_kernel" | "flat_math");
        if needs_avx2 && !std::arch::is_x86_feature_detected!("avx2") {
            continue;
        }
        let data = data.as_deref();
        let software = run(&compile(&prog, TargetCpu::Baseline, true)?, data)
            .map_err(|e| format!("{tag} software: {e}"))?;
        let detected = run(&compile(&prog, TargetCpu::Baseline, false)?, data)
            .map_err(|e| format!("{tag} baseline: {e}"))?;
        assert_eq!(software, detected, "{tag}: software vs detected path");
        if has_fma {
            let native = run(&compile(&prog, TargetCpu::Native, false)?, data)
                .map_err(|e| format!("{tag} native: {e}"))?;
            assert_eq!(software, native, "{tag}: software vs native");
        }
        if tag == "flat_compare" {
            assert_eq!(
                software,
                (LANES as f64).to_le_bytes(),
                "{tag}: lanes differ"
            );
        }
    }
    Ok(())
}

/// Replaces the three `ConstF64` payloads of the issue program.
fn with_constants(template: &RulProgram, bits: [u64; 3]) -> RulProgram {
    let mut prog = template.clone();
    let mut values = bits.into_iter();
    for node in &mut prog.nodes {
        if node.opcode == Opcode::ConstF64 {
            if let Some(v) = values.next() {
                *node = NodeFrame::const_f64(f64::from_bits(v), node.schedule);
            }
        }
    }
    prog
}

/// Exact output bits, including NaN payloads and signs of zero.
#[test]
fn software_fma_bits_match_mul_add_and_hardware() -> Result<(), String> {
    let template = assemble("bits", SCALAR_CONSTANTS)?;
    let qnan = |p: u64| 0x7FF8_0000_0000_0000 | p;
    let snan = |p: u64| 0x7FF0_0000_0000_0000 | p;
    let one = 1.0f64.to_bits();
    let inf = f64::INFINITY.to_bits();
    let neg = 1u64 << 63;
    let max = f64::MAX.to_bits();
    let mut cases: Vec<[u64; 3]> = vec![
        // NaN priority and quieting.
        [qnan(1), qnan(2), qnan(3)],
        [one, qnan(2), qnan(3)],
        [qnan(1), one, qnan(3)],
        [one, one, snan(5)],
        [snan(7), qnan(2), one],
        [0, inf, qnan(3)],
        // Invalid operations and infinities.
        [0, inf, one],
        [inf, one, inf | neg],
        [inf, neg | one, one],
        [one, one, inf | neg],
        // Signed zeros and exact cancellation.
        [0, one, neg],
        [neg, one, neg],
        [neg, one, 0],
        [one, one, neg | one],
        // Halfway cases, subnormals, overflow and underflow.
        [one + 1, one + 1, neg | one],
        [0x3CA0_0000_0000_0000, one, one],
        [0x3CA0_0000_0000_0000, one, one + 1],
        [1, 1, 0],
        [1, 1, 1],
        [1, 0x3FE0_0000_0000_0000, 1],
        [0x0010_0000_0000_0000, 0x3FEF_FFFF_FFFF_FFFF, 0],
        [max, 2.0f64.to_bits(), neg | max],
        [max, max, neg | inf],
        [max, one + 1, 0],
    ];
    let mut rng = Rng(0x2545_F491_4F6C_DD1D);
    cases.extend((0..600).map(|i| rng.triple(i)));

    let has_fma = std::arch::is_x86_feature_detected!("fma");
    for bits in cases {
        let prog = with_constants(&template, bits);
        let out = run(&compile(&prog, TargetCpu::Baseline, true)?, None)?;
        let got = f64::from_le_bytes(
            out.as_slice()
                .try_into()
                .map_err(|_e| "expected 8 bytes".to_owned())?,
        );
        let [x, y, z] = bits.map(f64::from_bits);
        let want = expected_fma(x, y, z);
        if want.is_nan() {
            assert!(got.is_nan(), "{bits:x?}: {:#x}", got.to_bits());
        } else {
            assert_eq!(got.to_bits(), want.to_bits(), "{bits:x?}");
        }
        if has_fma {
            let hw = run(&compile(&prog, TargetCpu::Baseline, false)?, None)?;
            assert_eq!(out, hw, "{bits:x?}: software vs hardware bits");
        }
    }
    // Tier 0 agrees on a plain case.
    match execute_tier0_interpreter(&template, &[])
        .map_err(|e| e.to_string())?
        .output
    {
        RuntimeValue::Scalar(v) => assert_eq!(v.to_bits(), 10.0f64.to_bits()),
        RuntimeValue::TypedScalar(v) => assert_eq!(v.bits, 10.0f64.to_bits()),
        other => return Err(format!("unexpected tier0 output {other:?}")),
    }
    Ok(())
}
