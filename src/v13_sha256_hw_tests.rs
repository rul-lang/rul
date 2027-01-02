//! Issue #139: Hardware-accelerated canonical SHA-256 block compression lowering
//! (`x86_64` `SHA-NI` + `AArch64` `ARMv8 Crypto`) with runtime CPU feature detection
//! (`CPUID` / `AT_HWCAP` / Darwin baseline) and compact bit-exact scalar loop fallback.

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
use crate::aot::compile_shared_lib_elf64_for_target;
use crate::aot::{
    compile_rl_to_executable, compile_to_elf64_bytes_for_target, detect_sha256_compress_func,
    run_compiled_executable_with_io, AotRegionDecl, AotTarget, Sha256CompressPlan,
    TestForceSha256FallbackGuard, SHA256_K,
};
use crate::bytecode::{
    FuncSigInfo, Opcode, ProofEntry, ProofRuleKind, RulProgram, MAX_REGION_SLOTS,
};
use crate::engine::{execute_tier0_with_io, RuntimeValue, Tier0IoEnv};
use crate::optimizer::optimize_executable_program;
use crate::transpiler::assemble_rul;
use crate::verifier::verify_program;
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
use crate::verifier::verify_shared_library;

static SHA256_TMP_SEQ: AtomicU64 = AtomicU64::new(0);
static HAS_LLVM_OBJDUMP: OnceLock<bool> = OnceLock::new();
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
static HAS_CC: OnceLock<bool> = OnceLock::new();

fn tmp_path(tag: &str, ext: &str) -> PathBuf {
    let seq = SHA256_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "rul_v13_sha256_{tag}_{}_{seq}{ext}",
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

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
fn has_cc() -> bool {
    *HAS_CC.get_or_init(|| {
        Command::new("cc")
            .arg("--version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
    })
}

const SHA256_IV: [u32; 8] = [
    0x6a09_e667,
    0xbb67_ae85,
    0x3c6e_f372,
    0xa54f_f53a,
    0x510e_527f,
    0x9b05_688c,
    0x1f83_d9ab,
    0x5be0_cd19,
];

fn iv_i64() -> [i64; 8] {
    SHA256_IV.map(i64::from)
}

#[derive(Clone, Copy)]
struct CompressGenOpts {
    h_slot: usize,
    h_base: usize,
    w_slot: usize,
    w_base: usize,
    alt_ch_maj: bool,
    masked_shl: bool,
    upfront_schedule: bool,
    void_return: bool,
    rounds: usize,
    flip_k_round: Option<usize>,
    bad_rot_round: Option<usize>,
    extra_store: bool,
    omit_final_mask: bool,
    return_nonzero: bool,
}

impl Default for CompressGenOpts {
    fn default() -> Self {
        Self {
            h_slot: 0,
            h_base: 0,
            w_slot: 0,
            w_base: 8,
            alt_ch_maj: false,
            masked_shl: false,
            upfront_schedule: false,
            void_return: false,
            rounds: 64,
            flip_k_round: None,
            bad_rot_round: None,
            extra_store: false,
            omit_final_mask: false,
            return_nonzero: false,
        }
    }
}

fn emit_rot32(src: &mut String, out: &str, x: &str, r: u32, masked_shl: bool) {
    let l = 32 - r;
    src.push_str(&format!("${out}_r = ShrU {x} {r}\n"));
    src.push_str(&format!("${out}_l0 = Shl {x} {l}\n"));
    if masked_shl {
        src.push_str(&format!("${out}_l = BitAnd ${out}_l0 4294967295\n"));
        src.push_str(&format!("${out} = BitOr ${out}_r ${out}_l\n"));
    } else {
        src.push_str(&format!("${out} = BitOr ${out}_r ${out}_l0\n"));
    }
}

fn emit_schedule_word(src: &mut String, t: usize, masked_shl: bool) {
    let wm15 = format!("$w_{}", t - 15);
    let wm2 = format!("$w_{}", t - 2);
    let wm16 = format!("$w_{}", t - 16);
    let wm7 = format!("$w_{}", t - 7);
    emit_rot32(src, &format!("p{t}_r7"), &wm15, 7, masked_shl);
    emit_rot32(src, &format!("p{t}_r18"), &wm15, 18, masked_shl);
    src.push_str(&format!("$p{t}_sh3 = ShrU {wm15} 3\n"));
    src.push_str(&format!("$p{t}_s0a = BitXor $p{t}_r7 $p{t}_r18\n"));
    src.push_str(&format!("$p{t}_s0m = BitAnd $p{t}_s0a 4294967295\n"));
    src.push_str(&format!("$p{t}_s0 = BitXor $p{t}_s0m $p{t}_sh3\n"));

    emit_rot32(src, &format!("p{t}_r17"), &wm2, 17, masked_shl);
    emit_rot32(src, &format!("p{t}_r19"), &wm2, 19, masked_shl);
    src.push_str(&format!("$p{t}_sh10 = ShrU {wm2} 10\n"));
    src.push_str(&format!("$p{t}_s1a = BitXor $p{t}_r17 $p{t}_r19\n"));
    src.push_str(&format!("$p{t}_s1m = BitAnd $p{t}_s1a 4294967295\n"));
    src.push_str(&format!("$p{t}_s1 = BitXor $p{t}_s1m $p{t}_sh10\n"));

    src.push_str(&format!("$p{t}_ws1 = Add {wm16} $p{t}_s0\n"));
    src.push_str(&format!("$p{t}_ws2 = Add {wm7} $p{t}_s1\n"));
    src.push_str(&format!("$p{t}_ws = Add $p{t}_ws1 $p{t}_ws2\n"));
    src.push_str(&format!("$w_{t} = BitAnd $p{t}_ws 4294967295\n"));
}

fn generate_compress_func_body(func_id: usize, opts: CompressGenOpts) -> String {
    let mut src = String::with_capacity(140_000);
    src.push_str(&format!("Func {func_id}\n"));
    for i in 0..8usize {
        src.push_str(&format!(
            "$h{i}_0 = RegionLoad i64x1 {} {}\n",
            opts.h_slot,
            opts.h_base + i
        ));
        src.push_str(&format!("$v{i}_0 = BitAnd $h{i}_0 4294967295\n"));
    }
    for t in 0..16usize {
        src.push_str(&format!(
            "$wr_{t} = RegionLoad i64x1 {} {}\n",
            opts.w_slot,
            opts.w_base + t
        ));
        src.push_str(&format!("$w_{t} = BitAnd $wr_{t} 4294967295\n"));
    }
    if opts.upfront_schedule {
        for t in 16..opts.rounds {
            emit_schedule_word(&mut src, t, opts.masked_shl);
        }
    }

    let mut st: [String; 8] = std::array::from_fn(|i| format!("$v{i}_0"));
    for (r, &k_base) in SHA256_K.iter().enumerate().take(opts.rounds) {
        if r >= 16 && !opts.upfront_schedule {
            emit_schedule_word(&mut src, r, opts.masked_shl);
        }
        let r6 = if opts.bad_rot_round == Some(r) { 5 } else { 6 };
        let [s_a, s_b, s_c, s_d, s_e, s_f, s_g, s_h] = &st;
        emit_rot32(&mut src, &format!("r{r}_e6"), s_e, r6, opts.masked_shl);
        emit_rot32(&mut src, &format!("r{r}_e11"), s_e, 11, opts.masked_shl);
        emit_rot32(&mut src, &format!("r{r}_e25"), s_e, 25, opts.masked_shl);
        src.push_str(&format!("$r{r}_ex1 = BitXor $r{r}_e6 $r{r}_e11\n"));
        src.push_str(&format!("$r{r}_ex2 = BitXor $r{r}_ex1 $r{r}_e25\n"));
        src.push_str(&format!("$r{r}_big1 = BitAnd $r{r}_ex2 4294967295\n"));

        if opts.alt_ch_maj {
            // Ch Form 2: (e & f) ^ ((e ^ MASK32) & g)
            src.push_str(&format!("$r{r}_ef = BitAnd {s_e} {s_f}\n"));
            src.push_str(&format!("$r{r}_ne0 = BitXor {s_e} 4294967295\n"));
            src.push_str(&format!("$r{r}_neg = BitAnd $r{r}_ne0 {s_g}\n"));
            src.push_str(&format!("$r{r}_ch = BitXor $r{r}_ef $r{r}_neg\n"));
        } else {
            // Ch Form 1: g ^ (e & (f ^ g))
            src.push_str(&format!("$r{r}_fg = BitXor {s_f} {s_g}\n"));
            src.push_str(&format!("$r{r}_efg = BitAnd {s_e} $r{r}_fg\n"));
            src.push_str(&format!("$r{r}_ch = BitXor {s_g} $r{r}_efg\n"));
        }

        let mut k_val = k_base;
        if opts.flip_k_round == Some(r) {
            k_val ^= 1;
        }
        if opts.alt_ch_maj {
            src.push_str(&format!("$r{r}_t1a = Add $w_{r} {k_val}\n"));
            src.push_str(&format!("$r{r}_t1b = Add $r{r}_big1 $r{r}_ch\n"));
            src.push_str(&format!("$r{r}_t1c = Add $r{r}_t1a $r{r}_t1b\n"));
            src.push_str(&format!("$r{r}_t1 = Add $r{r}_t1c {s_h}\n"));
        } else {
            src.push_str(&format!("$r{r}_hk = Add {s_h} {k_val}\n"));
            src.push_str(&format!("$r{r}_t1a = Add $r{r}_hk $r{r}_big1\n"));
            src.push_str(&format!("$r{r}_t1b = Add $r{r}_ch $w_{r}\n"));
            src.push_str(&format!("$r{r}_t1 = Add $r{r}_t1a $r{r}_t1b\n"));
        }

        emit_rot32(&mut src, &format!("r{r}_a2"), s_a, 2, opts.masked_shl);
        emit_rot32(&mut src, &format!("r{r}_a13"), s_a, 13, opts.masked_shl);
        emit_rot32(&mut src, &format!("r{r}_a22"), s_a, 22, opts.masked_shl);
        src.push_str(&format!("$r{r}_ax1 = BitXor $r{r}_a2 $r{r}_a13\n"));
        src.push_str(&format!("$r{r}_ax2 = BitXor $r{r}_ax1 $r{r}_a22\n"));
        src.push_str(&format!("$r{r}_big0 = BitAnd $r{r}_ax2 4294967295\n"));

        if opts.alt_ch_maj {
            // Maj Form 2: (a & b) ^ (a & c) ^ (b & c)
            src.push_str(&format!("$r{r}_ab = BitAnd {s_a} {s_b}\n"));
            src.push_str(&format!("$r{r}_ac = BitAnd {s_a} {s_c}\n"));
            src.push_str(&format!("$r{r}_bc = BitAnd {s_b} {s_c}\n"));
            src.push_str(&format!("$r{r}_m1 = BitXor $r{r}_ab $r{r}_ac\n"));
            src.push_str(&format!("$r{r}_maj = BitXor $r{r}_m1 $r{r}_bc\n"));
        } else {
            // Maj Form 1: (a & b) ^ (c & (a ^ b))
            src.push_str(&format!("$r{r}_ab = BitAnd {s_a} {s_b}\n"));
            src.push_str(&format!("$r{r}_abx = BitXor {s_a} {s_b}\n"));
            src.push_str(&format!("$r{r}_cab = BitAnd {s_c} $r{r}_abx\n"));
            src.push_str(&format!("$r{r}_maj = BitXor $r{r}_ab $r{r}_cab\n"));
        }

        src.push_str(&format!("$r{r}_t2 = Add $r{r}_big0 $r{r}_maj\n"));
        src.push_str(&format!("$r{r}_ne = Add {s_d} $r{r}_t1\n"));
        let next_e = format!("$e_{}", r + 1);
        src.push_str(&format!("{next_e} = BitAnd $r{r}_ne 4294967295\n"));
        src.push_str(&format!("$r{r}_na = Add $r{r}_t1 $r{r}_t2\n"));
        let next_a = format!("$a_{}", r + 1);
        src.push_str(&format!("{next_a} = BitAnd $r{r}_na 4294967295\n"));

        let [s0, s1, s2, _, s4, s5, s6, _] = st;
        st = [next_a, s0, s1, s2, next_e, s4, s5, s6];
    }

    for (i, s_final) in st.iter().enumerate() {
        src.push_str(&format!("$s{i}b = Add $h{i}_0 {s_final}\n"));
        if opts.omit_final_mask && i == 7 {
            src.push_str(&format!(
                "RegionStore i64x1 {} {} $s{i}b\n",
                opts.h_slot,
                opts.h_base + i
            ));
        } else {
            src.push_str(&format!("$n{i} = BitAnd $s{i}b 4294967295\n"));
            src.push_str(&format!(
                "RegionStore i64x1 {} {} $n{i}\n",
                opts.h_slot,
                opts.h_base + i
            ));
        }
    }
    if opts.extra_store {
        src.push_str(&format!(
            "RegionStore i64x1 {} {} $n0\n",
            opts.h_slot, opts.h_base
        ));
    }
    if opts.void_return {
        src.push_str("End\n");
    } else if opts.return_nonzero {
        src.push_str("End 1\n");
    } else {
        src.push_str("End 0\n");
    }
    src
}

fn sha256_pad_blocks(msg: &[u8]) -> Vec<[u32; 16]> {
    let bit_len = (msg.len() as u64).wrapping_mul(8);
    let mut padded = msg.to_vec();
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());
    let mut blocks = Vec::with_capacity(padded.len() / 64);
    for chunk in padded.as_chunks::<64>().0 {
        let mut w = [0u32; 16];
        for (dst, word_bytes) in w.iter_mut().zip(chunk.as_chunks::<4>().0.iter()) {
            *dst = u32::from_be_bytes(*word_bytes);
        }
        blocks.push(w);
    }
    blocks
}

fn build_multi_block_sha256_program(
    init_h: [i64; 8],
    blocks: &[[i64; 16]],
    opts: CompressGenOpts,
    region_alloc_h: usize,
    region_alloc_w: usize,
) -> String {
    let mut src = String::with_capacity(160_000);
    src.push_str("cap 0x0\n");
    src.push_str("default fg=1 pol=simd\n");
    if opts.h_slot == opts.w_slot {
        src.push_str(&format!(
            "proof auto rule=region_decl target={} lo=0 hi=1024 witness=i64:plain\n",
            opts.h_slot
        ));
    } else {
        src.push_str(&format!(
            "proof auto rule=region_decl target={} lo=0 hi=1024 witness=i64:plain\n",
            opts.h_slot
        ));
        src.push_str(&format!(
            "proof auto rule=region_decl target={} lo=0 hi=1024 witness=i64:plain\n",
            opts.w_slot
        ));
    }
    if opts.void_return {
        src.push_str("proof auto rule=func_sig target=0 lo=0 hi=0 witness=void\n");
    } else {
        src.push_str("proof auto rule=func_sig target=0 lo=0 hi=0 witness=i64\n");
    }
    src.push_str("proof auto rule=func_sig target=1 lo=0 hi=0 witness=i64\n");
    let slots_csv = if opts.h_slot == opts.w_slot {
        format!("{}", opts.h_slot)
    } else {
        format!("{},{}", opts.h_slot, opts.w_slot)
    };
    src.push_str(&format!(
        "func_region_effect func=0 slots={slots_csv} pre=owned post=owned\n"
    ));
    src.push_str(&format!(
        "func_region_effect func=1 slots={slots_csv} pre=owned post=owned\n"
    ));

    src.push_str(&generate_compress_func_body(0, opts));

    src.push_str("$entry_fn = Func 1\n");
    if opts.h_slot == opts.w_slot {
        if region_alloc_h > 0 {
            src.push_str(&format!("RegionNew {} {region_alloc_h}\n", opts.h_slot));
        }
    } else {
        if region_alloc_h > 0 {
            src.push_str(&format!("RegionNew {} {region_alloc_h}\n", opts.h_slot));
        }
        if region_alloc_w > 0 {
            src.push_str(&format!("RegionNew {} {region_alloc_w}\n", opts.w_slot));
        }
    }
    for (i, &hv) in init_h.iter().enumerate() {
        if region_alloc_h > opts.h_base + i {
            src.push_str(&format!(
                "RegionStore i64x1 {} {} {hv}\n",
                opts.h_slot,
                opts.h_base + i
            ));
        }
    }
    for (bi, blk) in blocks.iter().enumerate() {
        for (i, &wv) in blk.iter().enumerate() {
            let need = if opts.h_slot == opts.w_slot {
                region_alloc_h
            } else {
                region_alloc_w
            };
            if need > opts.w_base + i {
                src.push_str(&format!(
                    "RegionStore i64x1 {} {} {wv}\n",
                    opts.w_slot,
                    opts.w_base + i
                ));
            }
        }
        if opts.void_return {
            src.push_str("Call 0\n");
        } else {
            src.push_str(&format!("$call_{bi} = Call 0\n"));
        }
    }
    src.push_str("$acc_0 = ConstI64 0\n");
    for i in 0..8usize {
        src.push_str(&format!(
            "$out_{i} = RegionLoad i64x1 {} {}\n",
            opts.h_slot,
            opts.h_base + i
        ));
        src.push_str(&format!("$mul_{i} = Mul $acc_{i} 1315423911\n"));
        src.push_str(&format!("$acc_{} = BitXor $mul_{i} $out_{i}\n", i + 1));
    }
    src.push_str("End $acc_8\n");
    src.push_str("output $entry_fn\n");
    src
}

fn expected_digest_checksum(digest: [u32; 8]) -> i64 {
    let mut acc: i64 = 0;
    for w in digest {
        acc = acc.wrapping_mul(1_315_423_911) ^ i64::from(w);
    }
    acc
}

fn scalar_i64(rv: &RuntimeValue) -> Result<i64, String> {
    let Some(ts) = rv.as_typed_scalar() else {
        return Err(format!("expected typed scalar, got {rv:?}"));
    };
    Ok(i64::from_ne_bytes(ts.bits.to_ne_bytes()))
}

fn run_tier0_and_aot(
    prog: &RulProgram,
    tag: &str,
    force_fallback: bool,
) -> Result<(i32, Option<i64>, i32, Option<i64>), String> {
    let env = Tier0IoEnv {
        args: &[],
        stdin: &[],
        cwd: None,
    };
    let (t0_exit, t0_val) = match execute_tier0_with_io(prog, &[], &env) {
        Ok(res) => {
            let v = match res.report {
                Some(rep) => Some(scalar_i64(&rep.output)?),
                None => None,
            };
            (res.exit_code, v)
        }
        Err(
            crate::engine::ExecError::GatherIndexOutOfBounds { .. }
            | crate::engine::ExecError::RegionBoundsOutOfRange { .. },
        ) => (71, None),
        Err(e) => return Err(format!("{tag}: Tier 0 error: {e}")),
    };

    let exe = tmp_path(tag, if cfg!(windows) { ".exe" } else { "" });
    {
        let _guard = TestForceSha256FallbackGuard::enter(force_fallback);
        compile_rl_to_executable(prog, &exe).map_err(|e| format!("{tag}: AOT compile: {e}"))?;
    }
    let aot_res = run_compiled_executable_with_io(&exe, &[], &[], None);
    let _ = fs::remove_file(&exe);
    let (aot_exit, aot_val) = match aot_res {
        Ok(aot) => {
            let v = if aot.exit_code == 0 && aot.stdout.len() >= 8 {
                let tail: [u8; 8] = aot
                    .stdout
                    .get(aot.stdout.len() - 8..)
                    .and_then(|s| s.try_into().ok())
                    .ok_or_else(|| format!("{tag}: missing stdout trailer"))?;
                Some(i64::from_le_bytes(tail))
            } else {
                None
            };
            (aot.exit_code, v)
        }
        Err(crate::aot::AotError::GatherOutOfBounds) => (71, None),
        Err(e) => return Err(format!("{tag}: AOT exec: {e}")),
    };
    Ok((t0_exit, t0_val, aot_exit, aot_val))
}

fn detect_func0(prog: &RulProgram) -> Option<Sha256CompressPlan> {
    let mut regions: [Option<AotRegionDecl>; MAX_REGION_SLOTS] = [None; MAX_REGION_SLOTS];
    let mut sig0: Option<FuncSigInfo> = None;
    for p in &prog.proofs {
        match p.rule_kind {
            ProofRuleKind::RegionDecl => {
                if let Some((elem, role)) = ProofEntry::decode_region_decl_witness(p.witness_node) {
                    if let Some(slot) = regions.get_mut(usize::from(p.target_arena)) {
                        *slot = Some(AotRegionDecl {
                            min_len: u64::from(p.bound_lo),
                            max_len: u64::from(p.bound_hi),
                            elem,
                            role,
                        });
                    }
                }
            }
            ProofRuleKind::FuncSig => {
                if let Some(s) = p.decode_func_sig() {
                    if s.func_id == 0 {
                        sig0 = Some(s);
                    }
                }
            }
            _ => {}
        }
    }
    let sig = sig0?;
    let mut depth = 0usize;
    let mut end_idx = 0usize;
    for (idx, f) in prog.nodes.iter().enumerate() {
        match f.opcode {
            Opcode::Func | Opcode::Block | Opcode::Loop | Opcode::If => depth += 1,
            Opcode::End => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    end_idx = idx;
                    break;
                }
            }
            _ => {}
        }
    }
    detect_sha256_compress_func(prog.nodes.get(0..=end_idx)?, &regions, sig)
}

fn read_u64_le_at(bytes: &[u8], off: usize) -> Result<u64, String> {
    let slice = bytes
        .get(off..off + 8)
        .ok_or_else(|| format!("slice OOB at {off}"))?;
    let arr: [u8; 8] = slice
        .try_into()
        .map_err(|_e| format!("failed to read u64 at {off}"))?;
    Ok(u64::from_le_bytes(arr))
}

#[test]
fn test_sha256_nist_fips_180_4_vectors_hw_and_fallback_plain_and_opt() -> Result<(), String> {
    let vectors: &[(&str, &[u8], [u32; 8])] = &[
        (
            "empty",
            b"",
            [
                0xe3b0_c442,
                0x98fc_1c14,
                0x9afb_f4c8,
                0x996f_b924,
                0x27ae_41e4,
                0x649b_934c,
                0xa495_991b,
                0x7852_b855,
            ],
        ),
        (
            "abc",
            b"abc",
            [
                0xba78_16bf,
                0x8f01_cfea,
                0x4141_40de,
                0x5dae_2223,
                0xb003_61a3,
                0x9617_7a9c,
                0xb410_ff61,
                0xf200_15ad,
            ],
        ),
        (
            "two_block_448bit",
            b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
            [
                0x248d_6a61,
                0xd206_38b8,
                0xe5c0_2693,
                0x0c3e_6039,
                0xa33c_e459,
                0x64ff_2167,
                0xf6ec_edd4,
                0x19db_06c1,
            ],
        ),
        (
            "len_55",
            &[b'a'; 55],
            [
                0x9f43_90f8,
                0xd30c_2dd9,
                0x2ec9_f095,
                0xb65e_2b9a,
                0xe9b0_a925,
                0xa525_8e24,
                0x1c9f_1e91,
                0x0f73_4318,
            ],
        ),
        (
            "len_63",
            &[b'b'; 63],
            [
                0x94e4_19fa,
                0xbac7_f930,
                0x810f_9636,
                0x3540_42f8,
                0xc142_6d2f,
                0x834d_4ab6,
                0x5c93_dc1e,
                0x6932_6b13,
            ],
        ),
        (
            "len_64",
            &[b'c'; 64],
            [
                0x52b6_419d,
                0x27bd_7f54,
                0x7cee_3b92,
                0xf8c1_7a90,
                0x8b8a_4960,
                0x1ecb_ec16,
                0x1e50_30de,
                0x1dfe_9e0a,
            ],
        ),
        (
            "len_65",
            &[b'd'; 65],
            [
                0x8999_87f2,
                0x9536_4060,
                0xc6ab_d752,
                0xa7e8_9512,
                0x4b46_7fd7,
                0xcf56_b52c,
                0xe22f_4a68,
                0x4a57_23f4,
            ],
        ),
    ];

    let opts = CompressGenOpts {
        h_slot: 1,
        h_base: 16,
        w_slot: 1,
        w_base: 24,
        ..CompressGenOpts::default()
    };
    let init_h = iv_i64();

    for &(name, msg, expected_digest) in vectors {
        let blocks_u32 = sha256_pad_blocks(msg);
        let blocks_i64: Vec<[i64; 16]> = blocks_u32.iter().map(|b| b.map(i64::from)).collect();
        let src = build_multi_block_sha256_program(init_h, &blocks_i64, opts, 64, 64);
        let prog = assemble_rul(&src).map_err(|e| format!("{name}: assemble failed: {e}"))?;
        verify_program(&prog).map_err(|e| format!("{name}: verify_program: {e}"))?;
        assert_eq!(
            detect_func0(&prog),
            Some(Sha256CompressPlan {
                h_slot: 1,
                h_base: 16,
                w_slot: 1,
                w_base: 24,
            }),
            "{name}: detector must match plain program"
        );

        let (opt_prog, _, _) =
            optimize_executable_program(&prog).map_err(|e| format!("{name}: optimize: {e}"))?;
        assert!(
            detect_func0(&opt_prog).is_some(),
            "{name}: detector must still match after optimize_executable_program"
        );

        let expected_chk = expected_digest_checksum(expected_digest);
        for (variant, p) in [("plain", &prog), ("opt", &opt_prog)] {
            for force_fb in [false, true] {
                let tag = format!("{name}_{variant}_fb{}", u8::from(force_fb));
                let (t0_e, t0_v, aot_e, aot_v) = run_tier0_and_aot(p, &tag, force_fb)?;
                assert_eq!(t0_e, 0, "{tag}: Tier 0 exit");
                assert_eq!(aot_e, 0, "{tag}: AOT exit");
                assert_eq!(t0_v, Some(expected_chk), "{tag}: Tier 0 vs NIST digest");
                assert_eq!(aot_v, t0_v, "{tag}: AOT vs Tier 0 mismatch");
            }
        }
    }
    Ok(())
}

#[test]
fn test_sha256_upper32_garbage_aliasing_and_distinct_regions() -> Result<(), String> {
    let block_u32 = sha256_pad_blocks(b"abc")
        .first()
        .copied()
        .ok_or_else(|| "missing padded block".to_owned())?;
    let garbage: [i64; 8] = [
        i64::from_ne_bytes(0xDEAD_BEEF_0000_0000u64.to_ne_bytes()),
        i64::from_ne_bytes(0xFFFF_FFFF_0000_0000u64.to_ne_bytes()),
        i64::from_ne_bytes(0x8000_0000_0000_0000u64.to_ne_bytes()),
        i64::from_ne_bytes(0x1234_5678_0000_0000u64.to_ne_bytes()),
        i64::from_ne_bytes(0xCAFE_BABE_0000_0000u64.to_ne_bytes()),
        i64::from_ne_bytes(0x7FFF_FFFF_0000_0000u64.to_ne_bytes()),
        i64::from_ne_bytes(0x0000_0001_0000_0000u64.to_ne_bytes()),
        i64::from_ne_bytes(0xAAAA_5555_0000_0000u64.to_ne_bytes()),
    ];
    let dirty_h: [i64; 8] = std::array::from_fn(|i| {
        garbage.get(i).copied().unwrap_or(0) | i64::from(SHA256_IV.get(i).copied().unwrap_or(0))
    });
    let dirty_w: [i64; 16] = std::array::from_fn(|i| {
        garbage.get(i & 7).copied().unwrap_or(0) | i64::from(block_u32.get(i).copied().unwrap_or(0))
    });

    // 1. Distinct regions with non-zero offsets & upper-32-bit garbage in both H and W.
    let distinct_opts = CompressGenOpts {
        h_slot: 3,
        h_base: 10,
        w_slot: 5,
        w_base: 7,
        ..CompressGenOpts::default()
    };
    let src_distinct = build_multi_block_sha256_program(dirty_h, &[dirty_w], distinct_opts, 32, 32);
    let prog_distinct =
        assemble_rul(&src_distinct).map_err(|e| format!("distinct assemble: {e}"))?;
    verify_program(&prog_distinct).map_err(|e| format!("distinct verify: {e}"))?;
    assert_eq!(
        detect_func0(&prog_distinct),
        Some(Sha256CompressPlan {
            h_slot: 3,
            h_base: 10,
            w_slot: 5,
            w_base: 7,
        })
    );
    for force_fb in [false, true] {
        let tag = format!("distinct_dirty_fb{}", u8::from(force_fb));
        let (t0_e, t0_v, aot_e, aot_v) = run_tier0_and_aot(&prog_distinct, &tag, force_fb)?;
        assert_eq!((t0_e, aot_e), (0, 0), "{tag}: exit codes");
        assert_eq!(aot_v, t0_v, "{tag}: Tier 0 == AOT mismatch");
    }

    // 2. Overlapping aliased regions (`r_h == r_w`) across 3 overlap layouts (plain & -O).
    for (label, h_base, w_base) in [
        ("overlap_h0_w4", 0usize, 4usize),
        ("overlap_h4_w0", 4usize, 0usize),
        ("overlap_h0_w0", 0usize, 0usize),
    ] {
        let opts = CompressGenOpts {
            h_slot: 2,
            h_base,
            w_slot: 2,
            w_base,
            ..CompressGenOpts::default()
        };
        let src = build_multi_block_sha256_program(dirty_h, &[dirty_w], opts, 32, 32);
        let prog = assemble_rul(&src).map_err(|e| format!("{label}: {e}"))?;
        verify_program(&prog).map_err(|e| format!("{label} verify: {e}"))?;
        assert_eq!(
            detect_func0(&prog),
            Some(Sha256CompressPlan {
                h_slot: 2,
                h_base: h_base as u64,
                w_slot: 2,
                w_base: w_base as u64,
            }),
            "{label}: plain detect"
        );
        let (opt_prog, _, _) =
            optimize_executable_program(&prog).map_err(|e| format!("{label} opt: {e}"))?;
        assert_eq!(
            detect_func0(&opt_prog),
            Some(Sha256CompressPlan {
                h_slot: 2,
                h_base: h_base as u64,
                w_slot: 2,
                w_base: w_base as u64,
            }),
            "{label}: opt detect"
        );
        for (vname, p) in [("plain", &prog), ("opt", &opt_prog)] {
            for force_fb in [false, true] {
                let tag = format!("{label}_{vname}_fb{}", u8::from(force_fb));
                let (t0_e, t0_v, aot_e, aot_v) = run_tier0_and_aot(p, &tag, force_fb)?;
                assert_eq!((t0_e, aot_e), (0, 0), "{tag}");
                assert_eq!(aot_v, t0_v, "{tag}: aliased Tier 0 == AOT mismatch");
            }
        }
    }
    Ok(())
}

#[test]
fn test_sha256_alternate_algebraic_forms_and_void_return() -> Result<(), String> {
    let opts = CompressGenOpts {
        h_slot: 0,
        h_base: 2,
        w_slot: 0,
        w_base: 10,
        alt_ch_maj: true,
        masked_shl: true,
        upfront_schedule: true,
        void_return: true,
        ..CompressGenOpts::default()
    };
    let init_h = iv_i64();
    let blocks_i64: Vec<[i64; 16]> = sha256_pad_blocks(b"abc")
        .iter()
        .map(|b| b.map(i64::from))
        .collect();
    let src = build_multi_block_sha256_program(init_h, &blocks_i64, opts, 32, 32);
    let prog = assemble_rul(&src).map_err(|e| format!("alt form assemble: {e}"))?;
    verify_program(&prog).map_err(|e| format!("alt form verify: {e}"))?;
    assert_eq!(
        detect_func0(&prog),
        Some(Sha256CompressPlan {
            h_slot: 0,
            h_base: 2,
            w_slot: 0,
            w_base: 10,
        }),
        "alternate Ch/Maj/masked-rot/upfront-W/void-return form must be detected"
    );
    for force_fb in [false, true] {
        let tag = format!("alt_form_fb{}", u8::from(force_fb));
        let (t0_e, t0_v, aot_e, aot_v) = run_tier0_and_aot(&prog, &tag, force_fb)?;
        assert_eq!((t0_e, aot_e), (0, 0), "{tag}");
        assert_eq!(aot_v, t0_v, "{tag}");
    }
    Ok(())
}

#[test]
fn test_sha256_oob_71_trap_parity() -> Result<(), String> {
    let init_h = iv_i64();
    let blk: [i64; 16] = [0; 16];

    let cases: &[(&str, CompressGenOpts, usize, usize)] = &[
        (
            "same_region_len_zero",
            CompressGenOpts {
                h_slot: 1,
                h_base: 16,
                w_slot: 1,
                w_base: 24,
                ..CompressGenOpts::default()
            },
            0,
            0,
        ),
        (
            "same_region_w_short_by_1",
            CompressGenOpts {
                h_slot: 1,
                h_base: 16,
                w_slot: 1,
                w_base: 24,
                ..CompressGenOpts::default()
            },
            39,
            39,
        ),
        (
            "distinct_h_short_by_1",
            CompressGenOpts {
                h_slot: 0,
                h_base: 4,
                w_slot: 1,
                w_base: 0,
                ..CompressGenOpts::default()
            },
            11,
            16,
        ),
        (
            "distinct_w_short_by_1",
            CompressGenOpts {
                h_slot: 0,
                h_base: 4,
                w_slot: 1,
                w_base: 0,
                ..CompressGenOpts::default()
            },
            12,
            15,
        ),
    ];

    for &(name, opts, alloc_h, alloc_w) in cases {
        let src = build_multi_block_sha256_program(init_h, &[blk], opts, alloc_h, alloc_w);
        let prog = assemble_rul(&src).map_err(|e| format!("{name}: {e}"))?;
        verify_program(&prog).map_err(|e| format!("{name} verify: {e}"))?;
        assert!(detect_func0(&prog).is_some(), "{name}: must lower");
        for force_fb in [false, true] {
            let tag = format!("oob_{name}_fb{}", u8::from(force_fb));
            let (t0_e, _t0_v, aot_e, _aot_v) = run_tier0_and_aot(&prog, &tag, force_fb)?;
            assert_eq!(t0_e, 71, "{tag}: Tier 0 must trap 71");
            assert_eq!(aot_e, 71, "{tag}: AOT must trap 71");
        }
    }
    Ok(())
}

#[test]
fn test_sha256_zero_false_positives_and_fallback_correctness() -> Result<(), String> {
    let init_h = iv_i64();
    let blk: [i64; 16] = sha256_pad_blocks(b"abc")
        .first()
        .copied()
        .ok_or_else(|| "missing padded block".to_owned())?
        .map(i64::from);

    let negative_cases: &[(&str, CompressGenOpts)] = &[
        (
            "flip_k37_1bit",
            CompressGenOpts {
                flip_k_round: Some(37),
                ..CompressGenOpts::default()
            },
        ),
        (
            "only_63_rounds",
            CompressGenOpts {
                rounds: 63,
                ..CompressGenOpts::default()
            },
        ),
        (
            "bad_rot_round12",
            CompressGenOpts {
                bad_rot_round: Some(12),
                ..CompressGenOpts::default()
            },
        ),
        (
            "extra_9th_store",
            CompressGenOpts {
                extra_store: true,
                ..CompressGenOpts::default()
            },
        ),
        (
            "omit_final_mask32",
            CompressGenOpts {
                omit_final_mask: true,
                ..CompressGenOpts::default()
            },
        ),
        (
            "nonzero_return_const",
            CompressGenOpts {
                return_nonzero: true,
                ..CompressGenOpts::default()
            },
        ),
    ];

    for &(name, opts) in negative_cases {
        let src = build_multi_block_sha256_program(init_h, &[blk], opts, 32, 32);
        let prog = assemble_rul(&src).map_err(|e| format!("{name}: {e}"))?;
        verify_program(&prog).map_err(|e| format!("{name} verify: {e}"))?;
        assert_eq!(
            detect_func0(&prog),
            None,
            "{name}: detector MUST decline mutated SHA-256 function (zero false positives)"
        );
        let (t0_e, t0_v, aot_e, aot_v) = run_tier0_and_aot(&prog, name, false)?;
        assert_eq!((t0_e, aot_e), (0, 0), "{name}: exit codes");
        assert_eq!(
            aot_v, t0_v,
            "{name}: unlowered standard AOT must still match Tier 0"
        );
    }
    Ok(())
}

#[test]
fn test_sha256_worker_thread_task_spawn_hw_and_fallback() -> Result<(), String> {
    let opts = CompressGenOpts {
        h_slot: 0,
        h_base: 0,
        w_slot: 0,
        w_base: 8,
        ..CompressGenOpts::default()
    };
    let blk = sha256_pad_blocks(b"abc")
        .first()
        .copied()
        .ok_or_else(|| "missing padded block".to_owned())?;
    let expected_chk = expected_digest_checksum([
        0xba78_16bf,
        0x8f01_cfea,
        0x4141_40de,
        0x5dae_2223,
        0xb003_61a3,
        0x9617_7a9c,
        0xb410_ff61,
        0xf200_15ad,
    ]);

    let mut src = String::with_capacity(150_000);
    src.push_str("cap TASK|DIVERGE\n");
    src.push_str("default fg=1 pol=simd\n");
    src.push_str("proof auto rule=region_decl target=0 lo=0 hi=64 witness=i64:plain\n");
    src.push_str("proof auto rule=func_sig target=0 lo=0 hi=0 witness=i64\n");
    src.push_str("proof auto rule=func_sig target=1 lo=0 hi=0 witness=i64\n");
    src.push_str("proof auto rule=func_sig target=2 lo=0 hi=0 witness=i64\n");
    src.push_str("func_region_effect func=0 slots=0 pre=owned post=owned\n");
    src.push_str("func_region_effect func=1 slots=0 pre=owned post=owned\n");
    src.push_str("func_region_effect func=2 slots=none\n");
    src.push_str(&generate_compress_func_body(0, opts));

    src.push_str("Func 1\n");
    src.push_str("RegionNew 0 24\n");
    for (i, &hv) in SHA256_IV.iter().enumerate() {
        src.push_str(&format!("RegionStore i64x1 0 {i} {hv}\n"));
    }
    for (i, &wv) in blk.iter().enumerate() {
        src.push_str(&format!("RegionStore i64x1 0 {} {wv}\n", 8 + i));
    }
    src.push_str("$_c = Call 0\n");
    src.push_str("$acc_0 = ConstI64 0\n");
    for i in 0..8usize {
        src.push_str(&format!("$out_{i} = RegionLoad i64x1 0 {i}\n"));
        src.push_str(&format!("$mul_{i} = Mul $acc_{i} 1315423911\n"));
        src.push_str(&format!("$acc_{} = BitXor $mul_{i} $out_{i}\n", i + 1));
    }
    src.push_str("End $acc_8\n");

    src.push_str("$entry_fn = Func 2\n");
    src.push_str("$h = TaskSpawn 1\n");
    src.push_str("$res = TaskJoin $h\n");
    src.push_str("End $res\n");
    src.push_str("output $entry_fn\n");

    let prog = assemble_rul(&src).map_err(|e| format!("worker assemble: {e}"))?;
    verify_program(&prog).map_err(|e| format!("worker verify: {e}"))?;
    assert!(detect_func0(&prog).is_some());

    for force_fb in [false, true] {
        let tag = format!("worker_sha256_fb{}", u8::from(force_fb));
        let (t0_e, t0_v, aot_e, aot_v) = run_tier0_and_aot(&prog, &tag, force_fb)?;
        assert_eq!((t0_e, aot_e), (0, 0), "{tag}");
        assert_eq!(t0_v, Some(expected_chk), "{tag}: Tier 0 vs NIST");
        assert_eq!(aot_v, Some(expected_chk), "{tag}: AOT worker vs NIST");
    }
    Ok(())
}

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[test]
fn test_sha256_rlfx_shared_lib_dlopen_hw_fallback_and_oob71() -> Result<(), String> {
    if !has_cc() {
        return Ok(());
    }
    let opts = CompressGenOpts {
        h_slot: 0,
        h_base: 0,
        w_slot: 0,
        w_base: 8,
        ..CompressGenOpts::default()
    };
    let mut src = String::with_capacity(150_000);
    src.push_str("cap 0x0\n");
    src.push_str("default fg=1 pol=simd\n");
    src.push_str("proof auto rule=region_decl target=0 lo=0 hi=64 witness=i64:plain\n");
    src.push_str("proof auto rule=func_sig target=0 lo=0 hi=0 witness=i64\n");
    src.push_str("proof auto rule=func_sig target=1 lo=0 hi=0 witness=i64\n");
    src.push_str("func_region_effect func=0 slots=0 pre=owned post=owned\n");
    src.push_str("func_region_effect func=1 slots=0 pre=owned post=owned\n");
    src.push_str("c_export 0 func=1 sym=\"sha256_compress_buf\" params=buf_mut(0) ret=i64\n");
    src.push_str(&generate_compress_func_body(0, opts));
    src.push_str("$entry_fn = Func 1\n");
    src.push_str("$r = Call 0\n");
    src.push_str("End $r\n");
    src.push_str("output $entry_fn\n");

    let prog = assemble_rul(&src).map_err(|e| format!("rlfx assemble: {e}"))?;
    verify_shared_library(&prog).map_err(|e| format!("rlfx verify: {e}"))?;
    assert!(detect_func0(&prog).is_some());

    let host_target = if cfg!(target_arch = "aarch64") {
        AotTarget::AArch64Linux
    } else {
        AotTarget::X86_64Linux
    };

    let c_src = r#"
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct { int64_t *ptr; uint64_t byte_len; } RulBuf;
typedef struct { int64_t status; int64_t value; } RulResult;
typedef RulResult (*sha256_fn)(RulBuf *buf);

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    void *h = dlopen(argv[1], RTLD_NOW);
    if (!h) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 3; }
    sha256_fn fn = (sha256_fn)dlsym(h, "sha256_compress_buf");
    if (!fn) { fprintf(stderr, "dlsym: %s\n", dlerror()); return 4; }

    const uint32_t iv[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    const uint32_t exp[8] = {
        0xba7816bfu, 0x8f01cfeau, 0x414140deu, 0x5dae2223u,
        0xb00361a3u, 0x96177a9cu, 0xb410ff61u, 0xf20015adu
    };
    int64_t buf_data[24];
    for (int iter = 0; iter < 3; iter++) {
        for (int i = 0; i < 8; i++) buf_data[i] = (int64_t)iv[i] | ((int64_t)0x55AA0000 << 32);
        for (int i = 0; i < 16; i++) buf_data[8 + i] = 0;
        buf_data[8] = 0x61626380LL;
        buf_data[23] = 24LL;
        RulBuf b = { buf_data, sizeof(buf_data) };
        RulResult res = fn(&b);
        if (res.status != 0 || res.value != 0) {
            fprintf(stderr, "iter %d bad status=%lld val=%lld\n", iter, (long long)res.status, (long long)res.value);
            return 5;
        }
        for (int i = 0; i < 8; i++) {
            if ((uint64_t)buf_data[i] != (uint64_t)exp[i]) {
                fprintf(stderr, "iter %d word %d got 0x%llx exp 0x%x\n", iter, i, (unsigned long long)buf_data[i], exp[i]);
                return 6;
            }
        }
    }

    RulBuf short_b = { buf_data, 23 * sizeof(int64_t) };
    RulResult oob = fn(&short_b);
    if (oob.status != 71) {
        fprintf(stderr, "expected OOB trap status 71, got %lld\n", (long long)oob.status);
        return 7;
    }

    dlclose(h);
    return 0;
}
"#;
    let c_path = tmp_path("rlfx_host", ".c");
    let bin_path = tmp_path("rlfx_host", "");
    fs::write(&c_path, c_src).map_err(|e| format!("write C harness: {e}"))?;
    let cc_out = Command::new("cc")
        .args(["-O2", "-o"])
        .arg(&bin_path)
        .arg(&c_path)
        .arg("-ldl")
        .output()
        .map_err(|e| format!("cc spawn: {e}"))?;
    let _ = fs::remove_file(&c_path);
    assert!(
        cc_out.status.success(),
        "cc failed: {}",
        String::from_utf8_lossy(&cc_out.stderr)
    );

    for force_fb in [false, true] {
        let so_path = tmp_path(&format!("rlfx_fb{}", u8::from(force_fb)), ".so");
        {
            let _guard = TestForceSha256FallbackGuard::enter(force_fb);
            let _rep = compile_shared_lib_elf64_for_target(&prog, &so_path, host_target)
                .map_err(|e| format!("compile_shared_lib: {e}"))?;
        }
        let mut run_cmd = Command::new(&bin_path);
        run_cmd.arg(&so_path);
        let run = crate::test_exec_retry::output_retry_etxtbsy(&mut run_cmd)
            .map_err(|e| format!("run rlfx harness: {e}"))?;
        let _ = fs::remove_file(&so_path);
        assert!(
            run.status.success(),
            "rlfx dlopen test (force_fb={force_fb}) failed ({:?}): {}",
            run.status.code(),
            String::from_utf8_lossy(&run.stderr)
        );
    }
    let _ = fs::remove_file(&bin_path);
    Ok(())
}

#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
#[test]
fn test_aarch64_hwcap_sha2_auxv_probe() -> Result<(), String> {
    if !has_cc() {
        return Ok(());
    }
    let probe_code = crate::aot_aarch64::test_build_aarch64_cpu_features_probe()
        .map_err(|e| format!("build aarch64 cpu_features probe: {e}"))?;
    let mut bytes_c = String::new();
    for b in &probe_code {
        bytes_c.push_str(&format!("0x{b:02x},"));
    }
    let c_src = format!(
        r#"
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>

static const uint8_t PROBE_CODE[] = {{ {bytes_c} }};
typedef uint64_t (*probe_fn)(void *meta_4k, void *init_sp);

int main(void) {{
    void *mem = mmap(NULL, 4096, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mem == MAP_FAILED) return 2;
    memcpy(mem, PROBE_CODE, sizeof(PROBE_CODE));
    __builtin___clear_cache((char *)mem, (char *)mem + sizeof(PROBE_CODE));
    probe_fn fn = (probe_fn)mem;

    uint8_t meta[4096];
    memset(meta, 0, sizeof(meta));
    uint64_t stack_sha2[] = {{ 0, 0, 0, 16, (1ULL << 6), 0, 0 }};
    uint64_t r1 = fn(meta, stack_sha2);
    if (r1 != 3) {{ fprintf(stderr, "case1 got %llu exp 3\n", (unsigned long long)r1); return 3; }}

    memset(meta, 0, sizeof(meta));
    uint64_t stack_nosha2[] = {{ 0, 0, 0, 16, 0x3FULL, 0, 0 }};
    uint64_t r2 = fn(meta, stack_nosha2);
    if (r2 != 1) {{ fprintf(stderr, "case2 got %llu exp 1\n", (unsigned long long)r2); return 4; }}

    memset(meta, 0, sizeof(meta));
    uint64_t stack_nohwcap[] = {{ 0, 0, 0, 6, 4096, 0, 0 }};
    uint64_t r3 = fn(meta, stack_nohwcap);
    if (r3 != 0) {{ fprintf(stderr, "case3 got %llu exp 0\n", (unsigned long long)r3); return 5; }}

    memset(meta, 0, sizeof(meta));
    uint64_t r4 = fn(meta, NULL);
    if (r4 != 0) {{ fprintf(stderr, "case4 got %llu exp 0\n", (unsigned long long)r4); return 6; }}
    return 0;
}}
"#
    );
    let c_path = tmp_path("a64_hwcap_probe", ".c");
    let bin_path = tmp_path("a64_hwcap_probe", "");
    fs::write(&c_path, c_src).map_err(|e| format!("write probe C: {e}"))?;
    let cc = Command::new("cc")
        .args(["-O2", "-o"])
        .arg(&bin_path)
        .arg(&c_path)
        .output()
        .map_err(|e| format!("cc: {e}"))?;
    let _ = fs::remove_file(&c_path);
    assert!(
        cc.status.success(),
        "cc failed: {}",
        String::from_utf8_lossy(&cc.stderr)
    );
    let mut run_cmd = Command::new(&bin_path);
    let run = crate::test_exec_retry::output_retry_etxtbsy(&mut run_cmd)
        .map_err(|e| format!("run probe: {e}"))?;
    let _ = fs::remove_file(&bin_path);
    assert!(
        run.status.success(),
        "aarch64 AT_HWCAP probe failed ({:?}): {}",
        run.status.code(),
        String::from_utf8_lossy(&run.stderr)
    );
    Ok(())
}

#[test]
fn test_sha256_disassembly_and_cross_compile_all_targets() -> Result<(), String> {
    let opts = CompressGenOpts {
        h_slot: 1,
        h_base: 16,
        w_slot: 1,
        w_base: 24,
        ..CompressGenOpts::default()
    };
    let init_h = iv_i64();
    let blk: [i64; 16] = sha256_pad_blocks(b"abc")
        .first()
        .copied()
        .ok_or_else(|| "missing padded block".to_owned())?
        .map(i64::from);
    let src = build_multi_block_sha256_program(init_h, &[blk], opts, 64, 64);
    let prog = assemble_rul(&src).map_err(|e| format!("assemble: {e}"))?;
    verify_program(&prog).map_err(|e| format!("verify: {e}"))?;

    let mut bad_opts = opts;
    bad_opts.flip_k_round = Some(37);
    let bad_src = build_multi_block_sha256_program(init_h, &[blk], bad_opts, 64, 64);
    let bad_prog = assemble_rul(&bad_src).map_err(|e| format!("assemble bad: {e}"))?;

    // 1. x86_64 Linux ELF64
    let (x86_elf, x86_rep) = compile_to_elf64_bytes_for_target(&prog, AotTarget::X86_64Linux)
        .map_err(|e| format!("x86_64 compile: {e}"))?;
    let (_bad_elf, bad_rep) = compile_to_elf64_bytes_for_target(&bad_prog, AotTarget::X86_64Linux)
        .map_err(|e| format!("x86_64 bad compile: {e}"))?;
    assert!(
        x86_rep.machine_code_bytes * 5 < bad_rep.machine_code_bytes,
        "lowered x86_64 SHA-256 ({} B) should be >5x smaller than unrolled scalar ({} B)",
        x86_rep.machine_code_bytes,
        bad_rep.machine_code_bytes
    );

    // 2. AArch64 Linux ELF64
    let (a64_elf, a64_rep) = compile_to_elf64_bytes_for_target(&prog, AotTarget::AArch64Linux)
        .map_err(|e| format!("aarch64 compile: {e}"))?;
    let (_bad_a64, bad_a64_rep) =
        compile_to_elf64_bytes_for_target(&bad_prog, AotTarget::AArch64Linux)
            .map_err(|e| format!("aarch64 bad compile: {e}"))?;
    assert!(
        a64_rep.machine_code_bytes * 5 < bad_a64_rep.machine_code_bytes,
        "lowered AArch64 SHA-256 ({} B) should be >5x smaller than unrolled scalar ({} B)",
        a64_rep.machine_code_bytes,
        bad_a64_rep.machine_code_bytes
    );

    // 3. Cross-compile Windows x64 PE64
    let (win_pe, win_rep) = compile_to_elf64_bytes_for_target(&prog, AotTarget::X86_64Windows)
        .map_err(|e| format!("windows x64 compile: {e}"))?;
    assert!(win_pe.starts_with(b"MZ"), "valid PE64 MZ header");
    assert!(win_rep.machine_code_bytes > 512);

    // 4. Cross-compile macOS Apple Silicon Mach-O 64
    let (mac_macho, mac_rep) = compile_to_elf64_bytes_for_target(&prog, AotTarget::AArch64Macos)
        .map_err(|e| format!("macos arm64 compile: {e}"))?;
    assert!(
        mac_macho.starts_with(&0xFEED_FACFu32.to_le_bytes()),
        "valid Mach-O 64 magic"
    );
    assert!(mac_rep.machine_code_bytes > 512);

    // 5. Verify exact machine instructions via llvm-objdump when available.
    if has_llvm_objdump() {
        // 5a. x86_64 Linux ELF64 disassembly
        let x86_path = tmp_path("objdump_x86", ".elf");
        fs::write(&x86_path, &x86_elf).map_err(|e| format!("write x86 elf: {e}"))?;
        let e_entry_x86 = read_u64_le_at(&x86_elf, 24)?;
        let text_stop_x86 = e_entry_x86 + x86_rep.machine_code_bytes as u64;
        let out_x86 = Command::new("llvm-objdump")
            .args([
                "-d",
                "--triple=x86_64-unknown-linux-gnu",
                &format!("--start-address=0x{e_entry_x86:x}"),
                &format!("--stop-address=0x{text_stop_x86:x}"),
            ])
            .arg(&x86_path)
            .output()
            .map_err(|e| format!("llvm-objdump x86: {e}"))?;
        let _ = fs::remove_file(&x86_path);
        assert!(out_x86.status.success());
        let dis_x86 = String::from_utf8_lossy(&out_x86.stdout);
        assert!(dis_x86.contains("sha256rnds2"), "missing sha256rnds2");
        assert!(dis_x86.contains("sha256msg1"), "missing sha256msg1");
        assert!(dis_x86.contains("sha256msg2"), "missing sha256msg2");
        assert!(dis_x86.contains("cpuid"), "missing cpuid");
        assert!(
            !dis_x86.contains("<unknown>"),
            "x86_64 disassembly contains <unknown>"
        );
        assert!(!dis_x86.contains("ud2"), "x86_64 disassembly contains ud2");

        // 5b. AArch64 Linux ELF64 disassembly (verify ARMv8 Crypto + zero v8..v15 clobbers)
        let a64_path = tmp_path("objdump_a64", ".elf");
        fs::write(&a64_path, &a64_elf).map_err(|e| format!("write a64 elf: {e}"))?;
        let e_entry_a64 = read_u64_le_at(&a64_elf, 24)?;
        let text_stop_a64 = e_entry_a64 + a64_rep.machine_code_bytes as u64;
        let out_a64 = Command::new("llvm-objdump")
            .args([
                "-d",
                "--triple=aarch64-unknown-linux-gnu",
                "--mattr=+sha2",
                &format!("--start-address=0x{e_entry_a64:x}"),
                &format!("--stop-address=0x{text_stop_a64:x}"),
            ])
            .arg(&a64_path)
            .output()
            .map_err(|e| format!("llvm-objdump a64: {e}"))?;
        let _ = fs::remove_file(&a64_path);
        assert!(out_a64.status.success());
        let dis_a64 = String::from_utf8_lossy(&out_a64.stdout);
        assert!(
            dis_a64.contains("sha256h\t") || dis_a64.contains("sha256h "),
            "missing sha256h"
        );
        assert!(dis_a64.contains("sha256h2"), "missing sha256h2");
        assert!(dis_a64.contains("sha256su0"), "missing sha256su0");
        assert!(dis_a64.contains("sha256su1"), "missing sha256su1");
        assert!(
            !dis_a64.contains("<unknown>"),
            "AArch64 disassembly contains <unknown>"
        );
        assert!(
            !dis_a64.contains("\tudf"),
            "AArch64 disassembly contains udf"
        );
        for callee_v in 8..=15 {
            assert!(
                !dis_a64.contains(&format!("v{callee_v}."))
                    && !dis_a64.contains(&format!("q{callee_v},"))
                    && !dis_a64.contains(&format!("d{callee_v},")),
                "AArch64 SHA-256 touched callee-saved vector register v{callee_v}"
            );
        }

        // 5c. Windows x64 PE64 disassembly (verify SHA-NI + Win64 xmm6..xmm9 save/restore)
        let win_path = tmp_path("objdump_win64", ".exe");
        fs::write(&win_path, &win_pe).map_err(|e| format!("write win64 pe: {e}"))?;
        let out_win = Command::new("llvm-objdump")
            .args(["-d", "--triple=x86_64-pc-windows-msvc"])
            .arg(&win_path)
            .output()
            .map_err(|e| format!("llvm-objdump win64: {e}"))?;
        let _ = fs::remove_file(&win_path);
        assert!(out_win.status.success());
        let dis_win = String::from_utf8_lossy(&out_win.stdout);
        assert!(dis_win.contains("sha256rnds2"), "win64 missing sha256rnds2");
        assert!(dis_win.contains("sha256msg1"), "win64 missing sha256msg1");
        assert!(dis_win.contains("sha256msg2"), "win64 missing sha256msg2");
        assert!(dis_win.contains("cpuid"), "win64 missing cpuid");
        for xmm in ["xmm6", "xmm7", "xmm8", "xmm9"] {
            let movdqu_rsp_count = dis_win
                .lines()
                .filter(|l| l.contains("movdqu") && l.contains("rsp") && l.contains(xmm))
                .count();
            assert!(
                movdqu_rsp_count >= 2,
                "win64 missing prologue/epilogue movdqu save+restore for {xmm} (found {movdqu_rsp_count})"
            );
        }
        assert!(
            !dis_win.contains("<unknown>"),
            "win64 disassembly contains <unknown>"
        );

        // 5d. macOS ARM64 Mach-O 64 disassembly
        let mac_path = tmp_path("objdump_mac64", ".macho");
        fs::write(&mac_path, &mac_macho).map_err(|e| format!("write mac64 macho: {e}"))?;
        let out_mac = Command::new("llvm-objdump")
            .args(["--arch=aarch64", "--mattr=+sha2", "-d"])
            .arg(&mac_path)
            .output()
            .map_err(|e| format!("llvm-objdump mac64: {e}"))?;
        let _ = fs::remove_file(&mac_path);
        assert!(out_mac.status.success());
        let dis_mac = String::from_utf8_lossy(&out_mac.stdout);
        let has_sha256h = dis_mac
            .lines()
            .any(|l| l.contains("sha256h") && !l.contains("sha256h2"));
        assert!(
            has_sha256h,
            "mac64 missing sha256h; sample={}",
            dis_mac.lines().take(40).collect::<Vec<_>>().join("\n")
        );
        assert!(dis_mac.contains("sha256h2"), "mac64 missing sha256h2");
        assert!(dis_mac.contains("sha256su0"), "mac64 missing sha256su0");
        assert!(dis_mac.contains("sha256su1"), "mac64 missing sha256su1");
        assert!(
            !dis_mac.contains("<unknown>"),
            "mac64 disassembly contains <unknown>"
        );
        assert!(!dis_mac.contains("\tudf"), "mac64 disassembly contains udf");
    }
    Ok(())
}
