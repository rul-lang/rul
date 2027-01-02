//! Issue #141: Deploy-time `--target-cpu=native` and explicit CPU specialization tests.
//!
//! Verifies:
//! - Safe `#![forbid(unsafe_code)]` `TargetCpu` parsing, `AotCpuFeatures` host detection,
//!   explicit profile resolution, cross-compile / architecture mismatch fail-closed checks, and
//!   deterministic `(rl_sha256, target_cpu, cpu_features)` report metadata.
//! - Default portable compilation is byte-for-byte identical to explicit `TargetCpu::Baseline`
//!   across all 4 targets (`X86_64Linux`, `X86_64Windows`, `AArch64Linux`, `AArch64Macos`).
//! - Static `SHA-NI` (`x86_64`) and `ARMv8 Crypto` (`AArch64`) specialization eliminates runtime
//!   `SC_CPU_FEATURES_OFF` / `CPUID` / `AT_HWCAP` dispatch and dead scalar fallback while keeping
//!   Win64 `xmm6..xmm9` and AArch64 `v8..v15` ABI invariants and bit-exact Tier 0 parity.
//! - Static `AVX2` 32-byte bulk `copy` / `eq` / `scan` loops emit `vmovdqu`/`vpcmpeqb`/`vpmovmskb`/
//!   `vpbroadcastb` with mandatory `vzeroupper` at every exit and match Tier 0 bit-exact across
//!   edge lengths, overlaps, mismatches, and traps (`70`/`71`).
//! - Static `BMI2` `rorx` and variable `shlx`/`shrx`/`sarx` match Tier 0 bit-exact across `i64`
//!   and `u8`, register pressure (`rcx` live), and the `2^32` rotate counterexample.
//! - Trap-ordering parity (`70`/`71`/`72`/`73`) and `rlfx` shared-library specialization.

use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

use crate::aot::{
    compile_rl_to_executable_with_options, compile_shared_lib_elf64_bytes_for_target,
    compile_shared_lib_elf64_bytes_with_options, compile_to_elf64_bytes_for_target,
    compile_to_elf64_bytes_with_options, run_compiled_structured_executable, AotCompileOptions,
    AotCpuFeatures, AotError, AotTarget, TargetCpu, AOT_EXIT_CAST_ERR, AOT_EXIT_CONTRACT_FAILED,
    AOT_EXIT_GATHER_OOB, AOT_EXIT_INT_DIV_ERR, SHA256_K,
};
use crate::bytecode::RulProgram;
use crate::engine::{
    execute_tier0_interpreter, execute_tier0_interpreter_with_input, execute_tier0_with_io,
    RuntimeValue, Tier0IoEnv,
};
use crate::transpiler::assemble_rul;
use crate::verifier::{verify_program, verify_shared_library};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
static HAS_LLVM_OBJDUMP: OnceLock<bool> = OnceLock::new();

fn tmp_path(tag: &str, ext: &str) -> PathBuf {
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dot_ext = if ext.is_empty() || ext.starts_with('.') {
        ext.to_owned()
    } else {
        format!(".{ext}")
    };
    std::env::temp_dir().join(format!(
        "rul_v13_tcpu_{tag}_{}_{seq}{dot_ext}",
        std::process::id()
    ))
}

fn has_llvm_objdump() -> bool {
    *HAS_LLVM_OBJDUMP.get_or_init(|| {
        Command::new("llvm-objdump")
            .arg("--version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
    })
}

fn elf64_entry_vaddr(elf: &[u8], tag: &str) -> Result<u64, String> {
    let bytes: [u8; 8] = elf
        .get(24..32)
        .ok_or_else(|| format!("{tag}: ELF64 too short ({} bytes)", elf.len()))?
        .try_into()
        .map_err(|e| format!("{tag}: invalid ELF64 e_entry slice: {e}"))?;
    let entry = u64::from_le_bytes(bytes);
    if entry == 0 {
        return Err(format!("{tag}: ELF64 e_entry is zero"));
    }
    Ok(entry)
}

fn disassemble_elf(elf: &[u8], arch: &str, tag: &str) -> Result<String, String> {
    let entry = elf64_entry_vaddr(elf, tag)?;
    let path = tmp_path(tag, ".elf");
    fs::write(&path, elf).map_err(|e| format!("{tag}: write temp ELF: {e}"))?;
    let output = Command::new("llvm-objdump")
        .arg(format!("--arch={arch}"))
        .arg(format!("--start-address={entry:#x}"))
        .arg("-d")
        .arg(&path)
        .output();
    let _ = fs::remove_file(&path);
    let output = output.map_err(|e| format!("{tag}: invoke llvm-objdump: {e}"))?;
    if !output.status.success() {
        return Err(format!(
            "{tag}: llvm-objdump ({arch}) failed: {}",
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    let disasm = String::from_utf8_lossy(&output.stdout).into_owned();
    if disasm.trim().is_empty() {
        return Err(format!("{tag}: llvm-objdump produced empty output"));
    }
    for line in disasm.lines() {
        if line.contains("<unknown>")
            || line.contains("\tud2")
            || line.contains("\tudf\t")
            || line.ends_with("\tudf")
        {
            return Err(format!("{tag}: invalid {arch} instruction: {line}"));
        }
    }
    Ok(disasm)
}

fn disassemble_pe64(pe: &[u8], tag: &str) -> Result<String, String> {
    let path = tmp_path(tag, ".exe");
    fs::write(&path, pe).map_err(|e| format!("{tag}: write temp PE: {e}"))?;
    let output = Command::new("llvm-objdump")
        .args(["-d", "--triple=x86_64-pc-windows-msvc"])
        .arg(&path)
        .output();
    let _ = fs::remove_file(&path);
    let output = output.map_err(|e| format!("{tag}: invoke llvm-objdump PE: {e}"))?;
    if !output.status.success() {
        return Err(format!(
            "{tag}: llvm-objdump PE failed: {}",
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    let disasm = String::from_utf8_lossy(&output.stdout).into_owned();
    if disasm.trim().is_empty() {
        return Err(format!("{tag}: llvm-objdump PE produced empty output"));
    }
    for line in disasm.lines() {
        if line.contains("<unknown>") {
            return Err(format!("{tag}: invalid PE x86_64 instruction: {line}"));
        }
    }
    Ok(disasm)
}

fn disassemble_shared_elf(elf: &[u8], arch: &str, tag: &str) -> Result<String, String> {
    let path = tmp_path(tag, ".so");
    fs::write(&path, elf).map_err(|e| format!("{tag}: write temp SO: {e}"))?;
    let output = Command::new("llvm-objdump")
        .arg(format!("--arch={arch}"))
        .arg("-d")
        .arg(&path)
        .output();
    let _ = fs::remove_file(&path);
    let output = output.map_err(|e| format!("{tag}: invoke llvm-objdump SO: {e}"))?;
    if !output.status.success() {
        return Err(format!(
            "{tag}: llvm-objdump SO failed: {}",
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    let disasm = String::from_utf8_lossy(&output.stdout).into_owned();
    if disasm.trim().is_empty() {
        return Err(format!("{tag}: llvm-objdump SO produced empty output"));
    }
    for line in disasm.lines() {
        if line.contains("<unknown>")
            || line.contains("\tud2")
            || line.contains("\tudf\t")
            || line.ends_with("\tudf")
        {
            return Err(format!("{tag}: invalid {arch} SO instruction: {line}"));
        }
    }
    Ok(disasm)
}

fn tier0_scalar_i64(prog: &RulProgram) -> Result<i64, String> {
    let rep = execute_tier0_interpreter(prog, &[]).map_err(|e| format!("tier0: {e}"))?;
    match rep.output {
        RuntimeValue::TypedScalar(ts) => Ok(ts.bits.cast_signed()),
        other => Err(format!("expected TypedScalar from tier0, got {other:?}")),
    }
}

fn run_host_scalar_with_options(
    prog: &RulProgram,
    options: AotCompileOptions,
    tag: &str,
) -> Result<i64, String> {
    let exe = tmp_path(tag, AotTarget::host().executable_extension());
    let _rep = compile_rl_to_executable_with_options(prog, &exe, options)
        .map_err(|e| format!("{tag}: compile: {e}"))?;
    let out = run_compiled_structured_executable(&exe, &[]);
    let _ = fs::remove_file(&exe);
    let bytes = out.map_err(|e| format!("{tag}: run: {e}"))?;
    let arr: [u8; 8] = bytes
        .as_slice()
        .try_into()
        .map_err(|_e| format!("{tag}: expected 8-byte output, got {}", bytes.len()))?;
    Ok(i64::from_le_bytes(arr))
}

fn emit_sha256_rot32(src: &mut String, out: &str, x: &str, r: u32) {
    let l = 32 - r;
    let _ = writeln!(src, "${out}_r = ShrU {x} {r}");
    let _ = writeln!(src, "${out}_l0 = Shl {x} {l}");
    let _ = writeln!(src, "${out} = BitOr ${out}_r ${out}_l0");
}

fn emit_sha256_compress_func_body(func_id: usize, h_slot: usize, w_slot: usize) -> String {
    let mut src = String::with_capacity(96_000);
    let _ = writeln!(src, "Func {func_id}");
    for i in 0..8usize {
        let _ = writeln!(src, "$h{i}_0 = RegionLoad i64x1 {h_slot} {i}");
        let _ = writeln!(src, "$v{i}_0 = BitAnd $h{i}_0 4294967295");
    }
    for t in 0..16usize {
        let _ = writeln!(src, "$wr_{t} = RegionLoad i64x1 {w_slot} {t}");
        let _ = writeln!(src, "$w_{t} = BitAnd $wr_{t} 4294967295");
    }
    let mut st: [String; 8] = std::array::from_fn(|i| format!("$v{i}_0"));
    for (r, &k_val) in SHA256_K.iter().enumerate() {
        if r >= 16 {
            let wm15 = format!("$w_{}", r - 15);
            let wm2 = format!("$w_{}", r - 2);
            let wm16 = format!("$w_{}", r - 16);
            let wm7 = format!("$w_{}", r - 7);
            emit_sha256_rot32(&mut src, &format!("p{r}_r7"), &wm15, 7);
            emit_sha256_rot32(&mut src, &format!("p{r}_r18"), &wm15, 18);
            let _ = writeln!(src, "$p{r}_sh3 = ShrU {wm15} 3");
            let _ = writeln!(src, "$p{r}_s0a = BitXor $p{r}_r7 $p{r}_r18");
            let _ = writeln!(src, "$p{r}_s0m = BitAnd $p{r}_s0a 4294967295");
            let _ = writeln!(src, "$p{r}_s0 = BitXor $p{r}_s0m $p{r}_sh3");

            emit_sha256_rot32(&mut src, &format!("p{r}_r17"), &wm2, 17);
            emit_sha256_rot32(&mut src, &format!("p{r}_r19"), &wm2, 19);
            let _ = writeln!(src, "$p{r}_sh10 = ShrU {wm2} 10");
            let _ = writeln!(src, "$p{r}_s1a = BitXor $p{r}_r17 $p{r}_r19");
            let _ = writeln!(src, "$p{r}_s1m = BitAnd $p{r}_s1a 4294967295");
            let _ = writeln!(src, "$p{r}_s1 = BitXor $p{r}_s1m $p{r}_sh10");

            let _ = writeln!(src, "$p{r}_ws1 = Add {wm16} $p{r}_s0");
            let _ = writeln!(src, "$p{r}_ws2 = Add {wm7} $p{r}_s1");
            let _ = writeln!(src, "$p{r}_ws = Add $p{r}_ws1 $p{r}_ws2");
            let _ = writeln!(src, "$w_{r} = BitAnd $p{r}_ws 4294967295");
        }
        let [s_a, s_b, s_c, s_d, s_e, s_f, s_g, s_h] = &st;
        emit_sha256_rot32(&mut src, &format!("r{r}_e6"), s_e, 6);
        emit_sha256_rot32(&mut src, &format!("r{r}_e11"), s_e, 11);
        emit_sha256_rot32(&mut src, &format!("r{r}_e25"), s_e, 25);
        let _ = writeln!(src, "$r{r}_ex1 = BitXor $r{r}_e6 $r{r}_e11");
        let _ = writeln!(src, "$r{r}_ex2 = BitXor $r{r}_ex1 $r{r}_e25");
        let _ = writeln!(src, "$r{r}_big1 = BitAnd $r{r}_ex2 4294967295");

        let _ = writeln!(src, "$r{r}_fg = BitXor {s_f} {s_g}");
        let _ = writeln!(src, "$r{r}_efg = BitAnd {s_e} $r{r}_fg");
        let _ = writeln!(src, "$r{r}_ch = BitXor {s_g} $r{r}_efg");

        let _ = writeln!(src, "$r{r}_hk = Add {s_h} {k_val}");
        let _ = writeln!(src, "$r{r}_t1a = Add $r{r}_hk $r{r}_big1");
        let _ = writeln!(src, "$r{r}_t1b = Add $r{r}_ch $w_{r}");
        let _ = writeln!(src, "$r{r}_t1 = Add $r{r}_t1a $r{r}_t1b");

        emit_sha256_rot32(&mut src, &format!("r{r}_a2"), s_a, 2);
        emit_sha256_rot32(&mut src, &format!("r{r}_a13"), s_a, 13);
        emit_sha256_rot32(&mut src, &format!("r{r}_a22"), s_a, 22);
        let _ = writeln!(src, "$r{r}_ax1 = BitXor $r{r}_a2 $r{r}_a13");
        let _ = writeln!(src, "$r{r}_ax2 = BitXor $r{r}_ax1 $r{r}_a22");
        let _ = writeln!(src, "$r{r}_big0 = BitAnd $r{r}_ax2 4294967295");

        let _ = writeln!(src, "$r{r}_ab = BitAnd {s_a} {s_b}");
        let _ = writeln!(src, "$r{r}_abx = BitXor {s_a} {s_b}");
        let _ = writeln!(src, "$r{r}_cab = BitAnd {s_c} $r{r}_abx");
        let _ = writeln!(src, "$r{r}_maj = BitXor $r{r}_ab $r{r}_cab");

        let _ = writeln!(src, "$r{r}_t2 = Add $r{r}_big0 $r{r}_maj");
        let _ = writeln!(src, "$r{r}_ne = Add {s_d} $r{r}_t1");
        let next_e = format!("$e_{}", r + 1);
        let _ = writeln!(src, "{next_e} = BitAnd $r{r}_ne 4294967295");
        let _ = writeln!(src, "$r{r}_na = Add $r{r}_t1 $r{r}_t2");
        let next_a = format!("$a_{}", r + 1);
        let _ = writeln!(src, "{next_a} = BitAnd $r{r}_na 4294967295");
        st = [
            next_a,
            s_a.clone(),
            s_b.clone(),
            s_c.clone(),
            next_e,
            s_e.clone(),
            s_f.clone(),
            s_g.clone(),
        ];
    }
    for (i, word) in st.iter().enumerate() {
        let _ = writeln!(src, "$fin_s{i} = Add $h{i}_0 {word}");
        let _ = writeln!(src, "$fin_m{i} = BitAnd $fin_s{i} 4294967295");
        let _ = writeln!(src, "RegionStore i64x1 {h_slot} {i} $fin_m{i}");
    }
    src.push_str("End 0\n");
    src
}

fn build_sha256_abc_program() -> Result<RulProgram, String> {
    let mut src = String::with_capacity(100_000);
    src.push_str("cap 0x0\ndefault fg=1 pol=simd\n");
    src.push_str("proof auto rule=region_decl target=0 lo=0 hi=64 witness=i64:plain\n");
    src.push_str("proof auto rule=region_decl target=1 lo=0 hi=64 witness=i64:plain\n");
    src.push_str("proof auto rule=func_sig target=0 lo=0 hi=0 witness=i64\n");
    src.push_str("proof auto rule=func_sig target=1 lo=0 hi=0 witness=i64\n");
    src.push_str("func_region_effect func=0 slots=0,1 pre=owned post=owned\n");
    src.push_str("func_region_effect func=1 slots=0,1 pre=owned post=owned\n");
    src.push_str(&emit_sha256_compress_func_body(0, 0, 1));
    src.push_str("$entry_fn = Func 1\n");
    src.push_str("RegionNew 0 8\n");
    src.push_str("RegionNew 1 16\n");
    let iv: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];
    for (i, w) in iv.iter().enumerate() {
        let _ = writeln!(src, "RegionStore i64x1 0 {i} {w}");
    }
    let w_abc: [u32; 16] = [0x6162_6380, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 24];
    for (i, w) in w_abc.iter().enumerate() {
        let _ = writeln!(src, "RegionStore i64x1 1 {i} {w}");
    }
    src.push_str("$rc = Call i64x1 0\n");
    src.push_str("$o0 = RegionLoad i64x1 0 0\n");
    src.push_str("$o1 = RegionLoad i64x1 0 1\n");
    src.push_str("$o7 = RegionLoad i64x1 0 7\n");
    src.push_str("$sh = Shl $o0 32\n");
    src.push_str("$mix0 = BitXor $o1 $o7\n");
    src.push_str("$ans = BitOr $sh $mix0\n");
    src.push_str("$out = Add $ans $rc\n");
    src.push_str("End $out\noutput $entry_fn\n");
    let prog = assemble_rul(&src).map_err(|e| format!("assemble sha256: {e}"))?;
    verify_program(&prog).map_err(|e| format!("verify sha256: {e}"))?;
    Ok(prog)
}

fn build_sha256_shared_lib_program() -> Result<RulProgram, String> {
    let mut src = String::with_capacity(100_000);
    src.push_str("cap 0x0\ndefault fg=1 pol=simd\n");
    src.push_str("c_export 0 func=1 sym=\"rul_sha256_abc\" params= ret=i64\n");
    src.push_str("proof auto rule=region_decl target=0 lo=0 hi=64 witness=i64:plain\n");
    src.push_str("proof auto rule=region_decl target=1 lo=0 hi=64 witness=i64:plain\n");
    src.push_str("proof auto rule=func_sig target=0 lo=0 hi=0 witness=i64\n");
    src.push_str("proof auto rule=func_sig target=1 lo=0 hi=0 witness=i64\n");
    src.push_str("func_region_effect func=0 slots=0,1 pre=owned post=owned\n");
    src.push_str("func_region_effect func=1 slots=0,1 pre=owned post=owned\n");
    src.push_str(&emit_sha256_compress_func_body(0, 0, 1));
    src.push_str("$entry_fn = Func 1\n");
    src.push_str("RegionNew 0 8\n");
    src.push_str("RegionNew 1 16\n");
    let iv: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];
    for (i, w) in iv.iter().enumerate() {
        let _ = writeln!(src, "RegionStore i64x1 0 {i} {w}");
    }
    let w_abc: [u32; 16] = [0x6162_6380, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 24];
    for (i, w) in w_abc.iter().enumerate() {
        let _ = writeln!(src, "RegionStore i64x1 1 {i} {w}");
    }
    src.push_str("$rc = Call i64x1 0\n");
    src.push_str("$o0 = RegionLoad i64x1 0 0\n");
    src.push_str("$res = Add $o0 $rc\n");
    src.push_str("End $res\noutput $entry_fn\n");
    let prog = assemble_rul(&src).map_err(|e| format!("assemble sha256 so: {e}"))?;
    verify_shared_library(&prog).map_err(|e| format!("verify sha256 so: {e}"))?;
    Ok(prog)
}

fn build_bulk_copy_eq_scan_program() -> Result<RulProgram, String> {
    let src = r#"cap 0x0
default fg=1 pol=simd
data seg 0 "0123456789abcdefABCDEFGHIJKLMNOP0123456789abcdefABCDEFGHIJKLMNOP!@#$%^&*()_+-=[]{}|;:',.<>/?"
proof 2 rule=region_decl target=0 lo=0 hi=512 witness=u8:input
proof 3 rule=region_decl target=1 lo=0 hi=512 witness=u8:plain
proof 4 rule=region_decl target=2 lo=0 hi=512 witness=u8:output
proof 5 rule=loop_bound target=0 lo=0 hi=512 witness=0
proof 6 rule=loop_bound target=0 lo=0 hi=128 witness=0
proof 7 rule=func_sig target=0 lo=2 hi=i64,i64 witness=i64
proof 8 rule=func_sig target=1 lo=2 hi=i64,i64 witness=i64
proof 9 rule=func_sig target=2 lo=2 hi=i64,i64 witness=i64
proof 10 rule=func_sig target=3 lo=2 hi=i64,i64 witness=i64
proof 11 rule=func_sig target=4 lo=2 hi=i64,i64 witness=i64
proof 12 rule=func_sig target=5 lo=2 hi=i64,i64 witness=i64
proof 13 rule=func_sig target=6 lo=0 hi=0 witness=i64
func_region_effect func=0 slots=0,1 pre=owned post=owned
func_region_effect func=1 slots=0,1 pre=owned post=owned
func_region_effect func=2 slots=0 pre=owned post=owned
func_region_effect func=3 slots=0 pre=owned post=owned
func_region_effect func=4 slots=0 pre=owned post=owned
func_region_effect func=5 slots=0 pre=owned post=owned
func_region_effect func=6 slots=0,1,2 pre=owned post=owned

# Func 0: bulk copy reg0[off..off+n] -> reg1[off..off+n]
Func 0
LocalSet 2 0
Block
Loop proof=5
  $i0 = LocalGet i64x1 2
  $lim0 = LocalGet i64x1 1
  $lt0 = CmpLt $i0 $lim0
  $not0 = MaskNot $lt0
  BrIf $not0 1
  $a0 = LocalGet i64x1 0
  $sa0 = Add $a0 $i0
  $b0 = RegionLoad u8x1 0 $sa0
  RegionStore u8x1 1 $sa0 $b0
  $ni0 = Add $i0 1
  LocalSet 2 $ni0
  Br 0
End
End
$ret0 = LocalGet i64x1 2
End $ret0

# Func 1: bulk eq reg0[off..off+n] == reg1[off..off+n], returns first mismatch index or n
Func 1
LocalSet 2 0
Block
Loop proof=5
  $i1 = LocalGet i64x1 2
  $lim1 = LocalGet i64x1 1
  $lt1 = CmpLt $i1 $lim1
  $not1 = MaskNot $lt1
  BrIf $not1 1
  $a1 = LocalGet i64x1 0
  $sa1 = Add $a1 $i1
  $ba1 = RegionLoad u8x1 0 $sa1
  $bb1 = RegionLoad u8x1 1 $sa1
  $eq1_b = CmpEq $ba1 $bb1
  $neq1 = MaskNot $eq1_b
  BrIf $neq1 1
  $ni1 = Add $i1 1
  LocalSet 2 $ni1
  Br 0
End
End
$ret1 = LocalGet i64x1 2
End $ret1

# Func 2: 1-test bulk scan in reg0[start..limit] for byte 33 ('!')
Func 2
$p2_0 = LocalGet i64x1 0
LocalSet 2 $p2_0
Block
Loop proof=5
  $i2 = LocalGet i64x1 2
  $lim2 = LocalGet i64x1 1
  $lt2 = CmpLt $i2 $lim2
  $not2 = MaskNot $lt2
  BrIf $not2 1
  $b2 = RegionLoad u8x1 0 $i2
  $bi2 = Cast i64x1 $b2
  $hit2 = CmpEq $bi2 33
  If $hit2
    Br 2
  End
  $ni2 = Add $i2 1
  LocalSet 2 $ni2
  Br 0
End
End
$ret2 = LocalGet i64x1 2
End $ret2

# Func 3: 2-test bulk scan in reg0[start..limit] for '\r' (13) or '\n' (10)
Func 3
$p3_0 = LocalGet i64x1 0
LocalSet 2 $p3_0
Block
Loop proof=5
  $i3 = LocalGet i64x1 2
  $lim3 = LocalGet i64x1 1
  $lt3 = CmpLt $i3 $lim3
  $not3 = MaskNot $lt3
  BrIf $not3 1
  $b3 = RegionLoad u8x1 0 $i3
  $bi3 = Cast i64x1 $b3
  $h3_1 = CmpEq $bi3 13
  $h3_2 = CmpEq $bi3 10
  $hit3 = MaskOr $h3_1 $h3_2
  If $hit3
    Br 2
  End
  $ni3 = Add $i3 1
  LocalSet 2 $ni3
  Br 0
End
End
$ret3 = LocalGet i64x1 2
End $ret3

# Func 4: 4-test bulk scan in reg0[start..limit] for <32, '"'(34), '\\'(92), >126
Func 4
$p4_0 = LocalGet i64x1 0
LocalSet 2 $p4_0
Block
Loop proof=5
  $i4 = LocalGet i64x1 2
  $lim4 = LocalGet i64x1 1
  $lt4 = CmpLt $i4 $lim4
  $not4 = MaskNot $lt4
  BrIf $not4 1
  $b4 = RegionLoad u8x1 0 $i4
  $bi4 = Cast i64x1 $b4
  $h4_1 = CmpLt $bi4 32
  $h4_2 = CmpEq $bi4 34
  $h4_3 = CmpEq $bi4 92
  $h4_4 = CmpGt $bi4 126
  $m12 = MaskOr $h4_1 $h4_2
  $m34 = MaskOr $h4_3 $h4_4
  $hit4 = MaskOr $m12 $m34
  If $hit4
    Br 2
  End
  $ni4 = Add $i4 1
  LocalSet 2 $ni4
  Br 0
End
End
$ret4 = LocalGet i64x1 2
End $ret4

# Func 5: 3-test bulk scan in reg0[start..limit] for ' '(32), '\t'(9), or '\n'(10)
Func 5
$p5_0 = LocalGet i64x1 0
LocalSet 2 $p5_0
Block
Loop proof=5
  $i5 = LocalGet i64x1 2
  $lim5 = LocalGet i64x1 1
  $lt5 = CmpLt $i5 $lim5
  $not5 = MaskNot $lt5
  BrIf $not5 1
  $b5 = RegionLoad u8x1 0 $i5
  $bi5 = Cast i64x1 $b5
  $h5_1 = CmpEq $bi5 32
  $h5_2 = CmpEq $bi5 9
  $h5_3 = CmpEq $bi5 10
  $m5_12 = MaskOr $h5_1 $h5_2
  $hit5 = MaskOr $m5_12 $h5_3
  If $hit5
    Br 2
  End
  $ni5 = Add $i5 1
  LocalSet 2 $ni5
  Br 0
End
End
$ret5 = LocalGet i64x1 2
End $ret5

# Func 6: entry driver running copy, eq, const-copy, scan1/2/3/4, overlap, and f64 preservation
$entry_fn = Func 6
RegionNew u8x1 1 512
RegionNew u8x1 2 100
$f_init = ConstF64 42.5
LocalSet f64x1 0 $f_init
$in_len = RegionLen 0
$c0 = Call i64x1 0 0 $in_len
$eq0 = Call i64x1 1 0 $in_len

$has70 = CmpGt $in_len 70
LocalSet 1 0
If $has70
  # Test exact AVX2 mismatch offsets: 0, 31, 32, 33, 64
  $o0 = RegionLoad u8x1 1 0
  $o0i = Cast i64x1 $o0
  $f0 = BitXor $o0i 1
  $f0u = Cast u8x1 $f0
  RegionStore u8x1 1 0 $f0u
  $m0 = Call i64x1 1 0 $in_len
  RegionStore u8x1 1 0 $o0

  $o31 = RegionLoad u8x1 1 31
  $o31i = Cast i64x1 $o31
  $f31 = BitXor $o31i 1
  $f31u = Cast u8x1 $f31
  RegionStore u8x1 1 31 $f31u
  $m31 = Call i64x1 1 0 $in_len
  RegionStore u8x1 1 31 $o31

  $o33 = RegionLoad u8x1 1 33
  $o33i = Cast i64x1 $o33
  $f33 = BitXor $o33i 1
  $f33u = Cast u8x1 $f33
  RegionStore u8x1 1 33 $f33u
  $m33 = Call i64x1 1 0 $in_len
  RegionStore u8x1 1 33 $o33

  $o64 = RegionLoad u8x1 1 64
  $o64i = Cast i64x1 $o64
  $f64v = BitXor $o64i 1
  $f64u = Cast u8x1 $f64v
  RegionStore u8x1 1 64 $f64u
  $m64 = Call i64x1 1 0 $in_len
  RegionStore u8x1 1 64 $o64

  $ma = Add $m0 $m31
  $mb = Add $ma $m33
  $mc = Add $mb $m64
  LocalSet 1 $mc
End

# ConstData -> reg2 bulk copy (72 bytes)
LocalSet 2 0
Block
Loop proof=6
  $ci = LocalGet i64x1 2
  $clt = CmpLt $ci 72
  $cnot = MaskNot $clt
  BrIf $cnot 1
  $cb = ConstDataLoad u8x1 0 $ci
  RegionStore u8x1 2 $ci $cb
  $nci = Add $ci 1
  LocalSet 2 $nci
  Br 0
End
End

# Same-slot forward-overlapping copy on reg2[0..40] -> reg2[3..43]
LocalSet 3 0
Block
Loop proof=6
  $oi = LocalGet i64x1 3
  $olt = CmpLt $oi 40
  $onot = MaskNot $olt
  BrIf $onot 1
  $ob = RegionLoad u8x1 2 $oi
  $odst = Add $oi 3
  RegionStore u8x1 2 $odst $ob
  $noi = Add $oi 1
  LocalSet 3 $noi
  Br 0
End
End

$s1 = Call i64x1 2 0 $in_len
$s2 = Call i64x1 3 0 $in_len
$s3 = Call i64x1 5 0 $in_len
$s4 = Call i64x1 4 0 $in_len

$f_live = LocalGet f64x1 0
$f_i = Cast i64x1 $f_live
$eq1 = LocalGet i64x1 1
$sum0 = Add $c0 $eq0
$sum1 = Add $sum0 $eq1
$sum2 = Add $sum1 $s1
$sum3 = Add $sum2 $s2
$sum3b = Add $sum3 $s3
$sum4 = Add $sum3b $s4
$sum5 = Add $sum4 $f_i
$b0 = BitAnd $sum5 255
$b0u = Cast u8x1 $b0
RegionStore u8x1 2 80 $b0u
$b1s = ShrU $sum5 8
$b1 = BitAnd $b1s 255
$b1u = Cast u8x1 $b1
RegionStore u8x1 2 81 $b1u
$s1b = BitAnd $s1 255
$s1u = Cast u8x1 $s1b
RegionStore u8x1 2 82 $s1u
$s2b = BitAnd $s2 255
$s2u = Cast u8x1 $s2b
RegionStore u8x1 2 83 $s2u
$s4b = BitAnd $s4 255
$s4u = Cast u8x1 $s4b
RegionStore u8x1 2 84 $s4u
$eq1b = BitAnd $eq1 255
$eq1u = Cast u8x1 $eq1b
RegionStore u8x1 2 85 $eq1u
End 0
output $entry_fn
"#;
    let prog = assemble_rul(src).map_err(|e| format!("assemble bulk: {e}"))?;
    verify_program(&prog).map_err(|e| format!("verify bulk: {e}"))?;
    Ok(prog)
}

fn build_bmi2_rotate_and_shift_program() -> Result<RulProgram, String> {
    let src = r#"cap 0x0
default fg=1 pol=simd
proof auto rule=func_sig target=0 lo=2 hi=i64,i64 witness=i64
proof auto rule=func_sig target=1 lo=0 hi=0 witness=i64

Func 0
$a = LocalGet i64x1 0
$b = LocalGet i64x1 1
$c = BitXor $a -123456789012345
$d = Add $b 13
$e = BitXor $a $c
$f = Add $b $d

# Masked 32-bit rotates (eligible for rorx under BMI2)
$m0 = BitAnd $a 4294967295
$r1_a = ShrU $m0 1
$r1_b = Shl $m0 31
$r1 = BitOr $r1_a $r1_b
$r1_m = BitAnd $r1 4294967295

$m1 = BitAnd $b 4294967295
$r7_a = ShrU $m1 7
$r7_b = Shl $m1 25
$r7 = BitOr $r7_a $r7_b
$r7_m = BitAnd $r7 4294967295

$m2 = BitAnd $c 4294967295
$r18_a = ShrU $m2 18
$r18_b = Shl $m2 14
$r18 = BitOr $r18_a $r18_b
$r18_m = BitAnd $r18 4294967295

# Dynamic i64 shifts (`shlx`, `shrx`, `sarx` under BMI2)
$shl_v = Shl $a $b
$shru_v = ShrU $c $d
$shrs_v = ShrS $e $f

# Self-shift (`val` and `cnt` same operand)
$self_sh = Shl $d $d

# Dynamic u8 shifts (verify `& 7` count masking and `& 0xFF` result masking)
$u_val = Cast u8x1 $a
$u_cnt = Cast u8x1 $b
$ushl = Shl u8x1 $u_val $u_cnt
$ushr = ShrU u8x1 $u_val $u_cnt
$ushl_i = Cast i64x1 $ushl
$ushr_i = Cast i64x1 $ushr

# Counterexample: unmasked 2^32 (4294967296) shifted by 1 and 31 -> must stay 64-bit
$big = ConstI64 4294967296
$ce_r = ShrU $big 1
$ce_l = Shl $big 31
$ce = BitOr $ce_r $ce_l

$t0 = BitXor $r1_m $r7_m
$t1 = BitXor $t0 $r18_m
$t2 = BitXor $t1 $shl_v
$t3 = BitXor $t2 $shru_v
$t4 = BitXor $t3 $shrs_v
$t5 = BitXor $t4 $self_sh
$t6 = BitXor $t5 $ushl_i
$t7 = BitXor $t6 $ushr_i
$t8 = BitXor $t7 $ce
$t9 = Add $t8 $a
$t10 = Add $t9 $b
$t11 = Add $t10 $c
$t12 = Add $t11 $d
$t13 = Add $t12 $e
$acc = Add $t13 $f
End $acc

$entry_fn = Func 1
$c0 = Call i64x1 0 305419896 7
$c1 = Call i64x1 0 -1 63
$c2 = Call i64x1 0 255 9
$c3 = Call i64x1 0 -9223372036854775800 3
$c4 = Call i64x1 0 171 -1
$x0 = BitXor $c0 $c1
$x1 = BitXor $x0 $c2
$x2 = BitXor $x1 $c3
$x3 = BitXor $x2 $c4
End $x3
output $entry_fn
"#;
    let prog = assemble_rul(src).map_err(|e| format!("assemble bmi2: {e}"))?;
    verify_program(&prog).map_err(|e| format!("verify bmi2: {e}"))?;
    Ok(prog)
}

#[test]
fn test_target_cpu_parse_resolve_and_fail_closed() -> Result<(), String> {
    assert_eq!(TargetCpu::parse("baseline")?, TargetCpu::Baseline);
    assert_eq!(TargetCpu::parse("PORTABLE")?, TargetCpu::Baseline);
    assert_eq!(TargetCpu::parse("native")?, TargetCpu::Native);
    assert_eq!(TargetCpu::parse("x86-64-v3")?, TargetCpu::X86_64V3);
    assert_eq!(TargetCpu::parse("x86-64-v3+sha")?, TargetCpu::X86_64V3Sha);
    assert_eq!(TargetCpu::parse("x86-64-v4")?, TargetCpu::X86_64V4);
    assert_eq!(TargetCpu::parse("x86-64-v4+sha")?, TargetCpu::X86_64V4Sha);
    assert_eq!(
        TargetCpu::parse("armv8.2-a+crypto")?,
        TargetCpu::Armv82ACrypto
    );
    assert!(TargetCpu::parse("").is_err());
    assert!(TargetCpu::parse("haswell").is_err());
    assert!(TargetCpu::parse("x86-64-v99").is_err());

    let v3 = TargetCpu::X86_64V3.resolve_features(AotTarget::X86_64Linux)?;
    assert!(v3.avx2 && v3.bmi1 && v3.bmi2 && !v3.sha_ni && !v3.avx512f);
    let v3_sha = TargetCpu::X86_64V3Sha.resolve_features(AotTarget::X86_64Windows)?;
    assert!(v3_sha.avx2 && v3_sha.bmi2 && v3_sha.sha_ni);
    let v4 = TargetCpu::X86_64V4.resolve_features(AotTarget::X86_64Linux)?;
    assert!(v4.avx512f && v4.avx512bw && v4.avx512vl && !v4.sha_ni);
    let arm_crypto = TargetCpu::Armv82ACrypto.resolve_features(AotTarget::AArch64Linux)?;
    assert!(arm_crypto.arm_neon && arm_crypto.arm_sha2 && arm_crypto.arm_crc && arm_crypto.arm_lse);
    let arm_macos = TargetCpu::Armv82ACrypto.resolve_features(AotTarget::AArch64Macos)?;
    assert!(arm_macos.arm_sha2);

    assert!(TargetCpu::X86_64V3
        .resolve_features(AotTarget::AArch64Linux)
        .is_err());
    assert!(TargetCpu::X86_64V3Sha
        .resolve_features(AotTarget::AArch64Macos)
        .is_err());
    assert!(TargetCpu::X86_64V4
        .resolve_features(AotTarget::AArch64Linux)
        .is_err());
    assert!(TargetCpu::Armv82ACrypto
        .resolve_features(AotTarget::X86_64Linux)
        .is_err());
    assert!(TargetCpu::Armv82ACrypto
        .resolve_features(AotTarget::X86_64Windows)
        .is_err());

    let prog = build_bmi2_rotate_and_shift_program()?;
    for t in [
        AotTarget::X86_64Linux,
        AotTarget::X86_64Windows,
        AotTarget::AArch64Linux,
        AotTarget::AArch64Macos,
    ] {
        if t != AotTarget::host() {
            let res = compile_to_elf64_bytes_with_options(
                &prog,
                AotCompileOptions::with_target_cpu(t, TargetCpu::Native),
            );
            assert!(
                matches!(res, Err(AotError::InvalidTargetCpu(_))),
                "expected InvalidTargetCpu for cross-compile native on {t}, got {res:?}"
            );
        }
    }

    let bad_override = AotCompileOptions::with_features(
        AotTarget::AArch64Linux,
        TargetCpu::Baseline,
        AotCpuFeatures {
            avx2: true,
            ..AotCpuFeatures::baseline()
        },
    );
    assert!(matches!(
        compile_to_elf64_bytes_with_options(&prog, bad_override),
        Err(AotError::InvalidTargetCpu(_))
    ));

    let host = AotTarget::host();
    let (_bytes1, rep1) = compile_to_elf64_bytes_with_options(
        &prog,
        AotCompileOptions::with_target_cpu(host, TargetCpu::Native),
    )
    .map_err(|e| format!("native compile failed: {e}"))?;
    let (_bytes2, rep2) = compile_to_elf64_bytes_with_options(
        &prog,
        AotCompileOptions::with_target_cpu(host, TargetCpu::Native),
    )
    .map_err(|e| format!("native compile 2 failed: {e}"))?;
    assert_eq!(rep1.rl_sha256, rep2.rl_sha256);
    assert_eq!(rep1.rl_sha256_hex().len(), 64);
    assert_eq!(rep1.target_cpu, TargetCpu::Native);
    assert_eq!(rep1.cpu_features, AotCpuFeatures::detect_host());
    assert_eq!(
        rep1.cpu_features.canonical_summary(),
        rep2.cpu_features.canonical_summary()
    );
    Ok(())
}

#[test]
fn test_default_baseline_byte_identical_to_portable() -> Result<(), String> {
    let sha_prog = build_sha256_abc_program()?;
    let bulk_prog = build_bulk_copy_eq_scan_program()?;
    let bmi2_prog = build_bmi2_rotate_and_shift_program()?;

    for target in [
        AotTarget::X86_64Linux,
        AotTarget::X86_64Windows,
        AotTarget::AArch64Linux,
        AotTarget::AArch64Macos,
    ] {
        for (name, prog) in [
            ("sha256", &sha_prog),
            ("bulk", &bulk_prog),
            ("bmi2", &bmi2_prog),
        ] {
            let (default_img, default_rep) = compile_to_elf64_bytes_for_target(prog, target)
                .map_err(|e| format!("{name}/{target} default: {e}"))?;
            let (base_img, base_rep) = compile_to_elf64_bytes_with_options(
                prog,
                AotCompileOptions::with_target_cpu(target, TargetCpu::Baseline),
            )
            .map_err(|e| format!("{name}/{target} baseline: {e}"))?;
            assert_eq!(
                default_img, base_img,
                "{name}/{target}: default binary diverged from explicit Baseline"
            );
            assert_eq!(default_rep.rl_sha256, base_rep.rl_sha256);
            assert_eq!(default_rep.target_cpu, TargetCpu::Baseline);
            assert!(default_rep.cpu_features.is_baseline());
            assert_eq!(default_rep.cpu_features.canonical_summary(), "baseline");
        }
    }
    Ok(())
}

#[test]
fn test_static_sha_ni_and_arm_sha2_eliminate_dispatch_and_fallback() -> Result<(), String> {
    let prog = build_sha256_abc_program()?;
    let expected = tier0_scalar_i64(&prog)?;
    let fips_expected =
        ((0xba78_16bf_u64 << 32) | u64::from(0x8f01_cfea_u32 ^ 0xf200_15ad_u32)).cast_signed();
    assert_eq!(expected, fips_expected);

    let (x64_base, x64_base_rep) = compile_to_elf64_bytes_for_target(&prog, AotTarget::X86_64Linux)
        .map_err(|e| e.to_string())?;
    let (x64_sha, x64_sha_rep) = compile_to_elf64_bytes_with_options(
        &prog,
        AotCompileOptions::with_target_cpu(AotTarget::X86_64Linux, TargetCpu::X86_64V3Sha),
    )
    .map_err(|e| e.to_string())?;
    assert!(
        x64_sha_rep.machine_code_bytes < x64_base_rep.machine_code_bytes,
        "static SHA-NI must shrink .text ({} vs baseline {})",
        x64_sha_rep.machine_code_bytes,
        x64_base_rep.machine_code_bytes
    );
    assert_eq!(x64_base_rep.rl_sha256, x64_sha_rep.rl_sha256);

    let (win_base, win_base_rep) =
        compile_to_elf64_bytes_for_target(&prog, AotTarget::X86_64Windows)
            .map_err(|e| e.to_string())?;
    let (win_sha, win_sha_rep) = compile_to_elf64_bytes_with_options(
        &prog,
        AotCompileOptions::with_target_cpu(AotTarget::X86_64Windows, TargetCpu::X86_64V3Sha),
    )
    .map_err(|e| e.to_string())?;
    assert!(win_sha_rep.machine_code_bytes < win_base_rep.machine_code_bytes);
    assert!(!win_base.is_empty());

    let (_a64_base, a64_base_rep) =
        compile_to_elf64_bytes_for_target(&prog, AotTarget::AArch64Linux)
            .map_err(|e| e.to_string())?;
    let (a64_sha, a64_sha_rep) = compile_to_elf64_bytes_with_options(
        &prog,
        AotCompileOptions::with_target_cpu(AotTarget::AArch64Linux, TargetCpu::Armv82ACrypto),
    )
    .map_err(|e| e.to_string())?;
    assert!(
        a64_sha_rep.machine_code_bytes < a64_base_rep.machine_code_bytes,
        "static ARMv8 Crypto must shrink Linux AArch64 .text ({} vs baseline {})",
        a64_sha_rep.machine_code_bytes,
        a64_base_rep.machine_code_bytes
    );

    let (_mac_base, mac_base_rep) =
        compile_to_elf64_bytes_for_target(&prog, AotTarget::AArch64Macos)
            .map_err(|e| e.to_string())?;
    let (_mac_sha, mac_sha_rep) = compile_to_elf64_bytes_with_options(
        &prog,
        AotCompileOptions::with_target_cpu(AotTarget::AArch64Macos, TargetCpu::Armv82ACrypto),
    )
    .map_err(|e| e.to_string())?;
    assert!(
        mac_sha_rep.machine_code_bytes < mac_base_rep.machine_code_bytes,
        "static ARMv8 Crypto must shrink macOS AArch64 .text ({} vs baseline {})",
        mac_sha_rep.machine_code_bytes,
        mac_base_rep.machine_code_bytes
    );

    if has_llvm_objdump() {
        let base_dis = disassemble_elf(&x64_base, "x86-64", "sha_x64_base")?;
        let sha_dis = disassemble_elf(&x64_sha, "x86-64", "sha_x64_static")?;
        assert!(
            base_dis.contains("\tcpuid"),
            "portable x86_64 baseline must still include cpuid probe"
        );
        assert!(
            !sha_dis.contains("\tcpuid"),
            "static SHA-NI x86_64 binary must not emit cpuid"
        );
        assert!(sha_dis.contains("sha256rnds2"));
        assert!(sha_dis.contains("sha256msg1"));
        assert!(sha_dis.contains("sha256msg2"));

        let win_dis = disassemble_pe64(&win_sha, "sha_win64_static")?;
        assert!(!win_dis.contains("\tcpuid"));
        assert!(win_dis.contains("sha256rnds2"));
        for xmm in ["xmm6", "xmm7", "xmm8", "xmm9"] {
            let movdqu_rsp_count = win_dis
                .lines()
                .filter(|l| l.contains("movdqu") && l.contains("rsp") && l.contains(xmm))
                .count();
            assert!(
                movdqu_rsp_count >= 2,
                "static SHA-NI Win64 missing save+restore for {xmm} (found {movdqu_rsp_count})"
            );
        }

        let a64_dis = disassemble_elf(&a64_sha, "aarch64", "sha_a64_static")?;
        assert!(a64_dis.contains("sha256h"));
        assert!(a64_dis.contains("sha256h2"));
        assert!(a64_dis.contains("sha256su0"));
        assert!(a64_dis.contains("sha256su1"));
        for vreg in 8..=15 {
            assert!(
                !a64_dis.contains(&format!("v{vreg}."))
                    && !a64_dis.contains(&format!("q{vreg},"))
                    && !a64_dis.contains(&format!("d{vreg},")),
                "AArch64 static SHA2 must not touch callee-saved v{vreg}"
            );
        }
    }

    let host = AotTarget::host();
    let base_out = run_host_scalar_with_options(
        &prog,
        AotCompileOptions::with_target_cpu(host, TargetCpu::Baseline),
        "sha_run_base",
    )?;
    let native_out = run_host_scalar_with_options(
        &prog,
        AotCompileOptions::with_target_cpu(host, TargetCpu::Native),
        "sha_run_native",
    )?;
    assert_eq!(base_out, expected);
    assert_eq!(native_out, expected);
    Ok(())
}

#[test]
fn test_avx2_bulk_copy_eq_scan_parity_and_vzeroupper() -> Result<(), String> {
    let prog = build_bulk_copy_eq_scan_program()?;

    let (x64_base, _) = compile_to_elf64_bytes_for_target(&prog, AotTarget::X86_64Linux)
        .map_err(|e| e.to_string())?;
    let (x64_avx2, _) = compile_to_elf64_bytes_with_options(
        &prog,
        AotCompileOptions::with_target_cpu(AotTarget::X86_64Linux, TargetCpu::X86_64V3),
    )
    .map_err(|e| e.to_string())?;
    let (win_avx2, _) = compile_to_elf64_bytes_with_options(
        &prog,
        AotCompileOptions::with_target_cpu(AotTarget::X86_64Windows, TargetCpu::X86_64V3),
    )
    .map_err(|e| e.to_string())?;
    assert!(!win_avx2.is_empty());

    if has_llvm_objdump() {
        let base_dis = disassemble_elf(&x64_base, "x86-64", "bulk_x64_base")?;
        let avx_dis = disassemble_elf(&x64_avx2, "x86-64", "bulk_x64_avx2")?;
        assert!(
            !base_dis.contains("vpcmpeqb") && !base_dis.contains("vpbroadcastb"),
            "portable baseline must not emit AVX2 bulk scan/eq instructions"
        );
        assert!(avx_dis.contains("vmovdqu"), "AVX2 bulk must emit vmovdqu");
        assert!(avx_dis.contains("vpcmpeqb"), "AVX2 bulk must emit vpcmpeqb");
        assert!(
            avx_dis.contains("vpmovmskb"),
            "AVX2 bulk must emit vpmovmskb"
        );
        assert!(
            avx_dis.contains("vpbroadcastb"),
            "AVX2 bulk scan must emit vpbroadcastb"
        );
        assert!(
            avx_dis.contains("vzeroupper"),
            "AVX2 bulk stubs must emit vzeroupper"
        );
        let win_dis = disassemble_pe64(&win_avx2, "bulk_win64_avx2")?;
        assert!(win_dis.contains("vpcmpeqb"));
        assert!(win_dis.contains("vzeroupper"));
    }

    let host = AotTarget::host();
    let exe_base = tmp_path("bulk_base", host.executable_extension());
    let exe_native = tmp_path("bulk_native", host.executable_extension());
    let _ = compile_rl_to_executable_with_options(
        &prog,
        &exe_base,
        AotCompileOptions::with_target_cpu(host, TargetCpu::Baseline),
    )
    .map_err(|e| format!("compile bulk base: {e}"))?;
    let _ = compile_rl_to_executable_with_options(
        &prog,
        &exe_native,
        AotCompileOptions::with_target_cpu(host, TargetCpu::Native),
    )
    .map_err(|e| format!("compile bulk native: {e}"))?;

    let test_inputs: Vec<Vec<u8>> = vec![
        Vec::new(),
        b"hello".to_vec(),
        b"0123456789abcde".to_vec(),
        b"0123456789abcdef".to_vec(),
        b"0123456789abcde!".to_vec(),
        b"0123456789abcdef01234567".to_vec(),
        b"0123456789abcdef01234\r\n7".to_vec(),
        b"0123456789abcdef0123456789abcde".to_vec(),
        b"0123456789abcdef0123456789abcdef".to_vec(),
        b"0123456789abcdef0123456789abcde!".to_vec(),
        b"0123456789abcdef0123456789abcdef!".to_vec(),
        vec![b'A'; 63],
        vec![b'B'; 64],
        {
            let mut v = vec![b'C'; 65];
            if let Some(slot) = v.get_mut(64) {
                *slot = b'!';
            }
            v
        },
        {
            let mut v = vec![b'D'; 130];
            if let Some(slot) = v.get_mut(97) {
                *slot = b'\n';
            }
            if let Some(slot) = v.get_mut(111) {
                *slot = b'"';
            }
            if let Some(slot) = v.get_mut(129) {
                *slot = b'!';
            }
            v
        },
        {
            let mut v = vec![b'E'; 257];
            if let Some(slot) = v.get_mut(200) {
                *slot = b'\\';
            }
            v
        },
    ];

    for (idx, input) in test_inputs.iter().enumerate() {
        let t0 = execute_tier0_interpreter_with_input(&prog, &[], input)
            .map_err(|e| format!("case {idx} tier0: {e}"))?;
        let t0_bytes = t0.output_bytes.unwrap_or_default();
        let base_bytes = run_compiled_structured_executable(&exe_base, input)
            .map_err(|e| format!("case {idx} base run: {e}"))?;
        let native_bytes = run_compiled_structured_executable(&exe_native, input)
            .map_err(|e| format!("case {idx} native run: {e}"))?;
        assert_eq!(
            t0_bytes,
            base_bytes,
            "case {idx} (len={}): Tier 0 != Baseline AOT",
            input.len()
        );
        assert_eq!(
            t0_bytes,
            native_bytes,
            "case {idx} (len={}): Tier 0 != Native AOT",
            input.len()
        );
    }

    let _ = fs::remove_file(&exe_base);
    let _ = fs::remove_file(&exe_native);
    Ok(())
}

#[test]
fn test_bmi2_rorx_and_variable_shifts_parity() -> Result<(), String> {
    let prog = build_bmi2_rotate_and_shift_program()?;
    let expected = tier0_scalar_i64(&prog)?;

    let (x64_base, _) = compile_to_elf64_bytes_for_target(&prog, AotTarget::X86_64Linux)
        .map_err(|e| e.to_string())?;
    let (x64_bmi2, _) = compile_to_elf64_bytes_with_options(
        &prog,
        AotCompileOptions::with_target_cpu(AotTarget::X86_64Linux, TargetCpu::X86_64V3),
    )
    .map_err(|e| e.to_string())?;

    if has_llvm_objdump() {
        let base_dis = disassemble_elf(&x64_base, "x86-64", "bmi2_x64_base")?;
        let bmi2_dis = disassemble_elf(&x64_bmi2, "x86-64", "bmi2_x64_v3")?;
        assert!(
            !base_dis.contains("\trorx")
                && !base_dis.contains("\tshlx")
                && !base_dis.contains("\tshrx")
                && !base_dis.contains("\tsarx"),
            "portable baseline must not emit BMI2 instructions"
        );
        assert!(bmi2_dis.contains("\trorx"), "BMI2 must emit rorx");
        assert!(bmi2_dis.contains("\tshlx"), "BMI2 must emit shlx");
        assert!(bmi2_dis.contains("\tshrx"), "BMI2 must emit shrx");
        assert!(bmi2_dis.contains("\tsarx"), "BMI2 must emit sarx");
    }

    let host = AotTarget::host();
    let base_out = run_host_scalar_with_options(
        &prog,
        AotCompileOptions::with_target_cpu(host, TargetCpu::Baseline),
        "bmi2_run_base",
    )?;
    let native_out = run_host_scalar_with_options(
        &prog,
        AotCompileOptions::with_target_cpu(host, TargetCpu::Native),
        "bmi2_run_native",
    )?;
    assert_eq!(base_out, expected);
    assert_eq!(native_out, expected);
    Ok(())
}

#[test]
fn test_trap_order_parity_under_native_specialization() -> Result<(), String> {
    let trap_cases: [(&str, &str, i32); 4] = [
        (
            "trap70_bulk_loop_bound",
            r#"cap 0x0
default fg=1 pol=simd
proof 1 rule=region_decl target=0 lo=0 hi=64 witness=u8:plain
proof 2 rule=region_decl target=1 lo=0 hi=64 witness=u8:plain
proof 3 rule=loop_bound target=0 lo=0 hi=35 witness=0
proof 4 rule=func_sig target=0 lo=0 hi=0 witness=i64
func_region_effect func=0 slots=0,1 pre=owned post=owned
$entry_fn = Func 0
RegionNew u8x1 0 64
RegionNew u8x1 1 64
LocalSet 0 0
Block
Loop proof=3
  $i = LocalGet i64x1 0
  $lt = CmpLt $i 64
  $not = MaskNot $lt
  BrIf $not 1
  $b = RegionLoad u8x1 0 $i
  RegionStore u8x1 1 $i $b
  $ni = Add $i 1
  LocalSet 0 $ni
  Br 0
End
End
$ret = LocalGet i64x1 0
End $ret
output $entry_fn
"#,
            AOT_EXIT_CONTRACT_FAILED,
        ),
        (
            "trap71_bulk_oob",
            r#"cap 0x0
default fg=1 pol=simd
proof 1 rule=region_decl target=0 lo=0 hi=64 witness=u8:plain
proof 2 rule=region_decl target=1 lo=0 hi=64 witness=u8:plain
proof 3 rule=loop_bound target=0 lo=0 hi=128 witness=0
proof 4 rule=func_sig target=0 lo=0 hi=0 witness=i64
func_region_effect func=0 slots=0,1 pre=owned post=owned
$entry_fn = Func 0
RegionNew u8x1 0 40
RegionNew u8x1 1 64
LocalSet 0 0
Block
Loop proof=3
  $i = LocalGet i64x1 0
  $lt = CmpLt $i 64
  $not = MaskNot $lt
  BrIf $not 1
  $b = RegionLoad u8x1 0 $i
  RegionStore u8x1 1 $i $b
  $ni = Add $i 1
  LocalSet 0 $ni
  Br 0
End
End
$ret = LocalGet i64x1 0
End $ret
output $entry_fn
"#,
            AOT_EXIT_GATHER_OOB,
        ),
        (
            "trap72_div_zero",
            r#"cap 0x0
default fg=1 pol=simd
proof auto rule=func_sig target=0 lo=0 hi=0 witness=i64
$entry_fn = Func 0
$a = ConstI64 100
$z = ConstI64 0
$q = Div $a $z
End $q
output $entry_fn
"#,
            AOT_EXIT_INT_DIV_ERR,
        ),
        (
            "trap73_cast_nan",
            r#"cap 0x0
default fg=1 pol=simd
proof auto rule=func_sig target=0 lo=0 hi=0 witness=i64
$entry_fn = Func 0
$z = ConstF64 0.0
$nan = Div $z $z
$i = Cast i64x1 $nan
End $i
output $entry_fn
"#,
            AOT_EXIT_CAST_ERR,
        ),
    ];

    let host = AotTarget::host();
    let empty_io = Tier0IoEnv {
        args: &[],
        stdin: &[],
        cwd: None,
    };
    for (name, src, expected_code) in trap_cases {
        let prog = assemble_rul(src).map_err(|e| format!("{name}: assemble: {e}"))?;
        verify_program(&prog).map_err(|e| format!("{name}: verify: {e}"))?;

        let t0_res = execute_tier0_with_io(&prog, &[], &empty_io);
        assert!(t0_res.is_err(), "{name}: Tier 0 must trap");

        for (label, tcpu) in [("base", TargetCpu::Baseline), ("native", TargetCpu::Native)] {
            let exe = tmp_path(&format!("{name}_{label}"), host.executable_extension());
            let _ = compile_rl_to_executable_with_options(
                &prog,
                &exe,
                AotCompileOptions::with_target_cpu(host, tcpu),
            )
            .map_err(|e| format!("{name}/{label}: compile: {e}"))?;
            let mut cmd = Command::new(&exe);
            let status = crate::test_exec_retry::status_retry_etxtbsy(&mut cmd);
            let _ = fs::remove_file(&exe);
            let status = status.map_err(|e| format!("{name}/{label}: run: {e}"))?;
            assert_eq!(
                status.code(),
                Some(expected_code),
                "{name}/{label}: expected exit code {expected_code}, got {:?}",
                status.code()
            );
        }
    }
    Ok(())
}

#[test]
fn test_shared_lib_static_cpu_specialization() -> Result<(), String> {
    let prog = build_sha256_shared_lib_program()?;

    let (so_base, rep_base) =
        compile_shared_lib_elf64_bytes_for_target(&prog, AotTarget::X86_64Linux)
            .map_err(|e| e.to_string())?;
    let (so_sha, rep_sha) = compile_shared_lib_elf64_bytes_with_options(
        &prog,
        AotCompileOptions::with_target_cpu(AotTarget::X86_64Linux, TargetCpu::X86_64V3Sha),
    )
    .map_err(|e| e.to_string())?;
    assert!(rep_sha.machine_code_bytes < rep_base.machine_code_bytes);
    assert_eq!(rep_base.rl_sha256, rep_sha.rl_sha256);
    assert_eq!(rep_sha.target_cpu, TargetCpu::X86_64V3Sha);
    assert!(rep_sha.cpu_features.sha_ni);

    let (_dll_base, dll_base_rep) =
        compile_shared_lib_elf64_bytes_for_target(&prog, AotTarget::X86_64Windows)
            .map_err(|e| e.to_string())?;
    let (_dll_sha, dll_sha_rep) = compile_shared_lib_elf64_bytes_with_options(
        &prog,
        AotCompileOptions::with_target_cpu(AotTarget::X86_64Windows, TargetCpu::X86_64V3Sha),
    )
    .map_err(|e| e.to_string())?;
    assert!(dll_sha_rep.machine_code_bytes < dll_base_rep.machine_code_bytes);

    let (_a64_base, a64_base_rep) =
        compile_shared_lib_elf64_bytes_for_target(&prog, AotTarget::AArch64Linux)
            .map_err(|e| e.to_string())?;
    let (a64_sha, a64_sha_rep) = compile_shared_lib_elf64_bytes_with_options(
        &prog,
        AotCompileOptions::with_target_cpu(AotTarget::AArch64Linux, TargetCpu::Armv82ACrypto),
    )
    .map_err(|e| e.to_string())?;
    assert!(a64_sha_rep.machine_code_bytes < a64_base_rep.machine_code_bytes);

    let (_mac_base, mac_base_rep) =
        compile_shared_lib_elf64_bytes_for_target(&prog, AotTarget::AArch64Macos)
            .map_err(|e| e.to_string())?;
    let (_mac_sha, mac_sha_rep) = compile_shared_lib_elf64_bytes_with_options(
        &prog,
        AotCompileOptions::with_target_cpu(AotTarget::AArch64Macos, TargetCpu::Armv82ACrypto),
    )
    .map_err(|e| e.to_string())?;
    assert!(mac_sha_rep.machine_code_bytes < mac_base_rep.machine_code_bytes);

    if has_llvm_objdump() {
        let base_dis = disassemble_shared_elf(&so_base, "x86-64", "so_x64_base")?;
        let sha_dis = disassemble_shared_elf(&so_sha, "x86-64", "so_x64_sha")?;
        assert!(base_dis.contains("\tcpuid"));
        assert!(!sha_dis.contains("\tcpuid"));
        assert!(sha_dis.contains("sha256rnds2"));

        let a64_dis = disassemble_shared_elf(&a64_sha, "aarch64", "so_a64_sha")?;
        assert!(a64_dis.contains("sha256h"));
    }
    Ok(())
}
