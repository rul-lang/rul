//! Milestone 7 Slice 1 (`v1-1-rlfx-shared-lib-1`):
//! Section 5d (`RLFX` v1) C-ABI shared-library binary codec, dual-minor `.rl` `v1.1` header gate,
//! single-pass $O(N)$ verifier, multi-module shared linker, `Tier 0` reference oracle, generated C
//! headers, Linux `x86_64` & `AArch64` `ET_DYN` `.so` emission, trap-isolated `dlopen`/`-l` host
//! integration, and zero-leak `/proc/self/maps` verification.

use std::fs;
use std::path::Path;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::aot::{
    compile_shared_lib_elf64_bytes_for_target, compile_shared_lib_elf64_for_target, elf_sysv_hash,
    generate_c_header, AotError, AotTarget, AOT_EXIT_CAST_ERR, AOT_EXIT_CONTRACT_FAILED,
    AOT_EXIT_GATHER_OOB, AOT_EXIT_INDIRECT_CALL_OOB, AOT_EXIT_INT_DIV_ERR, AOT_EXIT_REGION_OOM,
    AOT_EXIT_STACK_OVERFLOW,
};
use crate::bytecode::{
    ExportMetadata, ExportParamKind, ExportRetKind, ExportSymbol, RulFormatError, RulProgram,
    CAP_DIVERGE, CAP_FFI, CAP_NONE, EXPORT_META_MAGIC, EXPORT_META_VERSION, MAX_EXPORT_META_BYTES,
    RL_MAGIC, RL_MAGIC_V1_1, RUL_ABI_ERR_BAD_PTR, RUL_ABI_ERR_BOUNDS, RUL_ABI_ERR_NULL_DESC,
    RUL_ABI_ERR_OVERLAP, RUL_ABI_OK,
};
use crate::diagnostics::{diagnose_format_error, diagnose_link_error, diagnose_verify_error};
use crate::engine::{execute_tier0_export_call, RulAbiResult, Tier0ExportArg};
use crate::linker::{link_modules, link_shared_modules, LinkError, LinkOptions};
use crate::mcp_catalog::stdlib_module_source;
use crate::transpiler::{assemble_rul, disassemble_rl, program_to_rul};
use crate::verifier::{verify_module, verify_shared_library, VerifyErrorKind};

static TEST_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn unique_tmp_dir(tag: &str) -> Result<std::path::PathBuf, String> {
    let seq = TEST_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("rul_v11_{tag}_{}_{seq}", std::process::id()));
    fs::create_dir_all(&dir).map_err(|e| format!("create_dir_all {}: {e}", dir.display()))?;
    Ok(dir)
}

fn read_u16_le(buf: &[u8], off: usize) -> Result<u16, String> {
    let arr: [u8; 2] = buf
        .get(off..off + 2)
        .and_then(|s| s.try_into().ok())
        .ok_or_else(|| format!("u16 OOB at {off}"))?;
    Ok(u16::from_le_bytes(arr))
}

fn read_u32_le(buf: &[u8], off: usize) -> Result<u32, String> {
    let arr: [u8; 4] = buf
        .get(off..off + 4)
        .and_then(|s| s.try_into().ok())
        .ok_or_else(|| format!("u32 OOB at {off}"))?;
    Ok(u32::from_le_bytes(arr))
}

fn read_u64_le(buf: &[u8], off: usize) -> Result<u64, String> {
    let arr: [u8; 8] = buf
        .get(off..off + 8)
        .and_then(|s| s.try_into().ok())
        .ok_or_else(|| format!("u64 OOB at {off}"))?;
    Ok(u64::from_le_bytes(arr))
}

fn read_cstr(buf: &[u8], off: usize) -> Result<String, String> {
    let tail = buf.get(off..).ok_or_else(|| format!("cstr OOB at {off}"))?;
    let end = tail
        .iter()
        .position(|&b| b == 0)
        .ok_or_else(|| format!("unterminated cstr at {off}"))?;
    let slice = tail
        .get(..end)
        .ok_or_else(|| format!("cstr slice OOB at {off}"))?;
    String::from_utf8(slice.to_vec()).map_err(|e| format!("invalid utf8 cstr at {off}: {e}"))
}

/// Builds a rich multi-export Rul `v1.1` shared library linked with `stdlib/vec.rul`,
/// `CAP_FFI` `libm.so.6` (`sin`), bridged AVX2/NEON `RegionColumn` SIMD kernel, scalar/buffer
/// functions, and fail-closed runtime trap probes (`70`, `71`, `72`, `73`, `74`, `75`).
fn build_comprehensive_shared_lib() -> Result<RulProgram, String> {
    let vec_src = stdlib_module_source("vec").ok_or_else(|| "missing stdlib/vec".to_owned())?;
    let vec_mod = assemble_rul(vec_src).map_err(|e| format!("assemble vec: {e}"))?;

    let user_rul = r#"
cap FFI|DIVERGE
import region vec.meta 0
import region vec.i64_data 1
import func vec::new_i64 0
import func vec::push_i64 1
import func vec::pop_i64 2

ffi 0 lib="libm.so.6" sym="sin" params=f64 ret=f64

c_export 0 func=3 sym="rul_add_i64" params=i64,i64 ret=i64
c_export 1 func=4 sym="rul_mix_f64" params=f64,i64 ret=f64
c_export 2 func=5 sym="rul_fill_void" params=buf_mut(2),i64 ret=void
c_export 3 func=6 sym="rul_scale_copy_i64" params=buf_ro(3),buf_mut(2),i64 ret=i64
c_export 4 func=7 sym="rul_simd_scale_f64" params=buf_ro(4),buf_mut(5),f64 ret=f64
c_export 5 func=8 sym="rul_vec_roundtrip" params=buf_ro(3),i64 ret=i64
c_export 6 func=9 sym="rul_ffi_sin" params=f64 ret=f64
c_export 7 func=10 sym="rul_trap_assert70" params=f64 ret=f64
c_export 8 func=11 sym="rul_trap_loop70" params=i64 ret=i64
c_export 9 func=12 sym="rul_trap_oob71" params=buf_ro(3),i64 ret=i64
c_export 10 func=13 sym="rul_trap_div72" params=i64,i64 ret=i64
c_export 11 func=14 sym="rul_trap_cast73" params=f64 ret=i64
c_export 12 func=15 sym="rul_trap_grow74" params=buf_mut(2) ret=i64
c_export 13 func=16 sym="rul_trap_free74" params=buf_mut(2) ret=i64
c_export 14 func=17 sym="rul_trap_recurse75" params=i64 ret=i64

proof 1 rule=loop_bound target=0 lo=0 hi=4 witness=0

proof 2 rule=region_decl target=0 lo=4096 hi=4096 witness=i64:plain
proof 3 rule=region_decl target=1 lo=0 hi=4194304 witness=i64:plain
proof 4 rule=region_decl target=2 lo=0 hi=1024 witness=i64:plain
proof 5 rule=region_decl target=3 lo=0 hi=1024 witness=i64:plain
proof 6 rule=region_decl target=4 lo=4 hi=1024 witness=f64:plain
proof 7 rule=region_decl target=5 lo=4 hi=1024 witness=f64:plain

proof 8 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 9 rule=func_sig target=1 lo=2 hi=i64,i64 witness=i64
proof 10 rule=func_sig target=2 lo=1 hi=i64 witness=i64
proof 11 rule=func_sig target=3 lo=2 hi=i64,i64 witness=i64
proof 12 rule=func_sig target=4 lo=2 hi=f64,i64 witness=f64
proof 13 rule=func_sig target=5 lo=1 hi=i64 witness=void
proof 14 rule=func_sig target=6 lo=1 hi=i64 witness=i64
proof 15 rule=func_sig target=7 lo=1 hi=f64 witness=f64
proof 16 rule=func_sig target=8 lo=1 hi=i64 witness=i64
proof 17 rule=func_sig target=9 lo=1 hi=f64 witness=f64
proof 18 rule=func_sig target=10 lo=1 hi=f64 witness=f64
proof 19 rule=func_sig target=11 lo=1 hi=i64 witness=i64
proof 20 rule=func_sig target=12 lo=1 hi=i64 witness=i64
proof 21 rule=func_sig target=13 lo=2 hi=i64,i64 witness=i64
proof 22 rule=func_sig target=14 lo=1 hi=f64 witness=i64
proof 23 rule=func_sig target=15 lo=0 hi=0 witness=i64
proof 24 rule=func_sig target=16 lo=0 hi=0 witness=i64
proof 25 rule=func_sig target=17 lo=1 hi=i64 witness=i64

proof 26 rule=func_region_effect func=0 slot=0 pre=owned post=owned
proof 27 rule=func_region_effect func=0 slot=1 pre=owned post=owned
proof 28 rule=func_region_effect func=1 slot=0 pre=owned post=owned
proof 29 rule=func_region_effect func=1 slot=1 pre=owned post=owned
proof 30 rule=func_region_effect func=2 slot=0 pre=owned post=owned
proof 31 rule=func_region_effect func=2 slot=1 pre=owned post=owned
proof 32 rule=func_region_effect func=3 slot=none pre=owned post=owned
proof 33 rule=func_region_effect func=4 slot=none pre=owned post=owned
proof 34 rule=func_region_effect func=5 slot=2 pre=owned post=owned
proof 35 rule=func_region_effect func=6 slot=3 pre=leased post=leased
proof 36 rule=func_region_effect func=6 slot=2 pre=owned post=owned
proof 37 rule=func_region_effect func=7 slot=4 pre=leased post=leased
proof 38 rule=func_region_effect func=7 slot=5 pre=owned post=owned
proof 39 rule=func_region_effect func=8 slot=0 pre=owned post=owned
proof 40 rule=func_region_effect func=8 slot=1 pre=owned post=owned
proof 41 rule=func_region_effect func=8 slot=3 pre=leased post=leased
proof 42 rule=func_region_effect func=9 slot=none pre=owned post=owned
proof 43 rule=func_region_effect func=10 slot=none pre=owned post=owned
proof 44 rule=func_region_effect func=11 slot=none pre=owned post=owned
proof 45 rule=func_region_effect func=12 slot=3 pre=leased post=leased
proof 46 rule=func_region_effect func=13 slot=none pre=owned post=owned
proof 47 rule=func_region_effect func=14 slot=none pre=owned post=owned
proof 48 rule=func_region_effect func=15 slot=2 pre=owned post=owned
proof 49 rule=func_region_effect func=16 slot=2 pre=owned post=owned
proof 50 rule=func_region_effect func=17 slot=none pre=owned post=owned

# func 3: rul_add_i64(a, b) -> a + b
node $f3 = Func i64x1 a=3 b=0
node $f3_a = LocalGet i64x1 a=0 b=0
node $f3_b = LocalGet i64x1 a=1 b=0
node $f3_sum = Add i64x1 a=$f3_a b=$f3_b
node $f3_end = End i64x1 a=$f3_sum b=1

# func 4: rul_mix_f64(x, k) -> x * (f64)k + 1.5
node $f4 = Func f64x1 a=4 b=0
node $f4_x = LocalGet f64x1 a=0 b=0
node $f4_k = LocalGet i64x1 a=1 b=0
node $f4_kf = Cast f64x1 a=$f4_k b=0
node $f4_p = Mul f64x1 a=$f4_x b=$f4_kf
node $f4_c = ConstF64 f64x1 const=1.5
node $f4_r = Add f64x1 a=$f4_p b=$f4_c
node $f4_end = End f64x1 a=$f4_r b=1

# func 5: rul_fill_void(buf_mut(2), val) -> fills dst[i] = val + i
node $f5 = Func i64x1 a=5 b=0
node $f5_val = LocalGet i64x1 a=0 b=0
node $f5_len = RegionLen i64x1 a=2 b=0
node $f5_z = ConstI64 i64x1 const_i64=0
node $f5_one = ConstI64 i64x1 const_i64=1
node $f5_i0 = LocalSet i64x1 a=1 b=$f5_z
node $f5_blk = Block i64x1 a=0 b=0
node $f5_lp = Loop i64x1 a=0 b=0
node $f5_i = LocalGet i64x1 a=1 b=0
node $f5_lt = CmpLt maskx1 a=$f5_i b=$f5_len
node $f5_done = MaskNot maskx1 a=$f5_lt b=0
node $f5_brk = BrIf i64x1 a=$f5_done b=1
node $f5_v = Add i64x1 a=$f5_val b=$f5_i
node $f5_st = RegionStore i64x1 a=2 b=$f5_i c=$f5_v
node $f5_ni = Add i64x1 a=$f5_i b=$f5_one
node $f5_si = LocalSet i64x1 a=1 b=$f5_ni
node $f5_cont = Br i64x1 a=0 b=0
node $f5_el = End i64x1 a=0 b=0
node $f5_eb = End i64x1 a=0 b=0
node $f5_end = End i64x1 a=0 b=0

# func 6: rul_scale_copy_i64(buf_ro(3), buf_mut(2), factor) -> dst[i] = src[i] * factor, returns sum(dst)
node $f6 = Func i64x1 a=6 b=0
node $f6_fac = LocalGet i64x1 a=0 b=0
node $f6_lsrc = RegionLen i64x1 a=3 b=0
node $f6_ldst = RegionLen i64x1 a=2 b=0
node $f6_sn0 = LocalSet i64x1 a=3 b=$f6_ldst
node $f6_cmp = CmpLt maskx1 a=$f6_lsrc b=$f6_ldst
node $f6_if = If i64x1 a=$f6_cmp b=0
node $f6_sn1 = LocalSet i64x1 a=3 b=$f6_lsrc
node $f6_eif = End i64x1 a=0 b=0
node $f6_n = LocalGet i64x1 a=3 b=0
node $f6_z = ConstI64 i64x1 const_i64=0
node $f6_one = ConstI64 i64x1 const_i64=1
node $f6_si = LocalSet i64x1 a=1 b=$f6_z
node $f6_sa = LocalSet i64x1 a=2 b=$f6_z
node $f6_blk = Block i64x1 a=0 b=0
node $f6_lp = Loop i64x1 a=0 b=0
node $f6_i = LocalGet i64x1 a=1 b=0
node $f6_lt = CmpLt maskx1 a=$f6_i b=$f6_n
node $f6_done = MaskNot maskx1 a=$f6_lt b=0
node $f6_brk = BrIf i64x1 a=$f6_done b=1
node $f6_x = RegionLoad i64x1 a=3 b=$f6_i
node $f6_y = Mul i64x1 a=$f6_x b=$f6_fac
node $f6_st = RegionStore i64x1 a=2 b=$f6_i c=$f6_y
node $f6_acc = LocalGet i64x1 a=2 b=0
node $f6_nacc = Add i64x1 a=$f6_acc b=$f6_y
node $f6_sacc = LocalSet i64x1 a=2 b=$f6_nacc
node $f6_ni = Add i64x1 a=$f6_i b=$f6_one
node $f6_si2 = LocalSet i64x1 a=1 b=$f6_ni
node $f6_cont = Br i64x1 a=0 b=0
node $f6_el = End i64x1 a=0 b=0
node $f6_eb = End i64x1 a=0 b=0
node $f6_ret = LocalGet i64x1 a=2 b=0
node $f6_end = End i64x1 a=$f6_ret b=1

# func 7: rul_simd_scale_f64(buf_ro(4), buf_mut(5), scale) -> AVX2/NEON columnar kernel
node $f7 = Func f64x1 a=7 b=0
node $f7_scale = LocalGet f64x1 a=0 b=0
node $f7_col = RegionColumn f64x8 a=4 b=none
node $f7_prod = Mul f64x8 a=$f7_col b=$f7_scale
node $f7_st = RegionColumnStore f64x8 a=5 b=none c=$f7_prod
node $f7_sum = ReduceSum f64x1 a=$f7_prod b=0
node $f7_end = End f64x1 a=$f7_sum b=1

# func 8: rul_vec_roundtrip(buf_ro(3), extra) -> allocates internal stdlib/vec, pushes src[i]+extra, pops & sums
node $f8 = Func i64x1 a=8 b=0
node $f8_extra = LocalGet i64x1 a=0 b=0
node $f8_cap = ConstI64 i64x1 const_i64=8
node $f8_vid = Call i64x1 a=0 b=$f8_cap c=none
node $f8_sv = LocalSet i64x1 a=1 b=$f8_vid
node $f8_len = RegionLen i64x1 a=3 b=0
node $f8_z = ConstI64 i64x1 const_i64=0
node $f8_one = ConstI64 i64x1 const_i64=1
node $f8_si = LocalSet i64x1 a=2 b=$f8_z
node $f8_blk1 = Block i64x1 a=0 b=0
node $f8_lp1 = Loop i64x1 a=0 b=0
node $f8_i = LocalGet i64x1 a=2 b=0
node $f8_lt = CmpLt maskx1 a=$f8_i b=$f8_len
node $f8_done = MaskNot maskx1 a=$f8_lt b=0
node $f8_brk = BrIf i64x1 a=$f8_done b=1
node $f8_x = RegionLoad i64x1 a=3 b=$f8_i
node $f8_xe = Add i64x1 a=$f8_x b=$f8_extra
node $f8_v1 = LocalGet i64x1 a=1 b=0
node $f8_push = Call i64x1 a=1 b=$f8_v1 c=$f8_xe
node $f8_ni = Add i64x1 a=$f8_i b=$f8_one
node $f8_si2 = LocalSet i64x1 a=2 b=$f8_ni
node $f8_cont1 = Br i64x1 a=0 b=0
node $f8_el1 = End i64x1 a=0 b=0
node $f8_eb1 = End i64x1 a=0 b=0
node $f8_sacc0 = LocalSet i64x1 a=3 b=$f8_z
node $f8_si0 = LocalSet i64x1 a=2 b=$f8_z
node $f8_blk2 = Block i64x1 a=0 b=0
node $f8_lp2 = Loop i64x1 a=0 b=0
node $f8_j = LocalGet i64x1 a=2 b=0
node $f8_lt2 = CmpLt maskx1 a=$f8_j b=$f8_len
node $f8_done2 = MaskNot maskx1 a=$f8_lt2 b=0
node $f8_brk2 = BrIf i64x1 a=$f8_done2 b=1
node $f8_v2 = LocalGet i64x1 a=1 b=0
node $f8_pop = Call i64x1 a=2 b=$f8_v2 c=none
node $f8_acc = LocalGet i64x1 a=3 b=0
node $f8_nacc = Add i64x1 a=$f8_acc b=$f8_pop
node $f8_sacc = LocalSet i64x1 a=3 b=$f8_nacc
node $f8_nj = Add i64x1 a=$f8_j b=$f8_one
node $f8_sj2 = LocalSet i64x1 a=2 b=$f8_nj
node $f8_cont2 = Br i64x1 a=0 b=0
node $f8_el2 = End i64x1 a=0 b=0
node $f8_eb2 = End i64x1 a=0 b=0
node $f8_ret = LocalGet i64x1 a=3 b=0
node $f8_end = End i64x1 a=$f8_ret b=1

# func 9: rul_ffi_sin(x) -> libm.so.6 sin(x)
node $f9 = Func f64x1 a=9 b=0
node $f9_x = LocalGet f64x1 a=0 b=0
node $f9_r = FfiCall f64x1 a=0 b=$f9_x c=none d=none
node $f9_end = End f64x1 a=$f9_r b=1

# func 10: rul_trap_assert70(x) -> AssertContract (traps 70 on NaN/Inf)
node $f10 = Func f64x1 a=10 b=0
node $f10_x = LocalGet f64x1 a=0 b=0
node $f10_ok = AssertContract f64x1 a=$f10_x b=0
node $f10_end = End f64x1 a=$f10_ok b=1

# func 11: rul_trap_loop70(iters) -> bounded loop (max 4, traps 70 if iters > 4)
node $f11 = Func i64x1 a=11 b=0
node $f11_n = LocalGet i64x1 a=0 b=0
node $f11_z = ConstI64 i64x1 const_i64=0
node $f11_one = ConstI64 i64x1 const_i64=1
node $f11_si = LocalSet i64x1 a=1 b=$f11_z
node $f11_blk = Block i64x1 a=0 b=0
node $f11_lp = Loop i64x1 proof=1 a=0 b=0
node $f11_i = LocalGet i64x1 a=1 b=0
node $f11_lt = CmpLt maskx1 a=$f11_i b=$f11_n
node $f11_done = MaskNot maskx1 a=$f11_lt b=0
node $f11_brk = BrIf i64x1 a=$f11_done b=1
node $f11_ni = Add i64x1 a=$f11_i b=$f11_one
node $f11_si2 = LocalSet i64x1 a=1 b=$f11_ni
node $f11_cont = Br i64x1 a=0 b=0
node $f11_el = End i64x1 a=0 b=0
node $f11_eb = End i64x1 a=0 b=0
node $f11_ret = LocalGet i64x1 a=1 b=0
node $f11_end = End i64x1 a=$f11_ret b=1

# func 12: rul_trap_oob71(buf_ro(3), idx) -> RegionLoad (traps 71 on OOB)
node $f12 = Func i64x1 a=12 b=0
node $f12_idx = LocalGet i64x1 a=0 b=0
node $f12_v = RegionLoad i64x1 a=3 b=$f12_idx
node $f12_end = End i64x1 a=$f12_v b=1

# func 13: rul_trap_div72(a, b) -> Div (traps 72 on b == 0)
node $f13 = Func i64x1 a=13 b=0
node $f13_a = LocalGet i64x1 a=0 b=0
node $f13_b = LocalGet i64x1 a=1 b=0
node $f13_q = Div i64x1 a=$f13_a b=$f13_b
node $f13_end = End i64x1 a=$f13_q b=1

# func 14: rul_trap_cast73(x) -> Cast f64 -> i64 (traps 73 on NaN/Inf/OOB)
node $f14 = Func i64x1 a=14 b=0
node $f14_x = LocalGet f64x1 a=0 b=0
node $f14_i = Cast i64x1 a=$f14_x b=0
node $f14_end = End i64x1 a=$f14_i b=1

# func 15: rul_trap_grow74(buf_mut(2)) -> RegionGrow on caller-pinned buffer (traps 74)
node $f15 = Func i64x1 a=15 b=0
node $f15_one = ConstI64 i64x1 const_i64=1
node $f15_g = RegionGrow i64x1 a=2 b=$f15_one
node $f15_end = End i64x1 a=$f15_g b=1

# func 16: rul_trap_free74(buf_mut(2)) -> RegionFree on caller-pinned buffer (traps 74)
node $f16 = Func i64x1 a=16 b=0
node $f16_fr = RegionFree i64x1 a=2 b=0
node $f16_z = ConstI64 i64x1 const_i64=0
node $f16_new = RegionNew i64x1 a=2 b=$f16_z
node $f16_end = End i64x1 a=$f16_z b=1

# func 17: rul_trap_recurse75(depth) -> recursive countdown (traps 75 when depth > MAX_CALL_DEPTH)
node $f17 = Func i64x1 a=17 b=0
node $f17_n = LocalGet i64x1 a=0 b=0
node $f17_z = ConstI64 i64x1 const_i64=0
node $f17_one = ConstI64 i64x1 const_i64=1
node $f17_pos = CmpGt maskx1 a=$f17_n b=$f17_z
node $f17_if = If i64x1 a=$f17_pos b=0
node $f17_nm1 = Sub i64x1 a=$f17_n b=$f17_one
node $f17_rec = Call i64x1 a=17 b=$f17_nm1 c=none
node $f17_inc = Add i64x1 a=$f17_rec b=$f17_one
node $f17_r1 = Return i64x1 a=$f17_inc b=0
node $f17_ei = End i64x1 a=0 b=0
node $f17_end = End i64x1 a=$f17_z b=1

output $f17
"#;

    let user_mod = assemble_rul(user_rul).map_err(|e| format!("assemble user shared lib: {e}"))?;
    let linked = link_shared_modules(&[vec_mod, user_mod], Some(CAP_FFI | CAP_DIVERGE))
        .map_err(|e| format!("link_shared_modules failed: {e}"))?;
    Ok(linked.program)
}

#[test]
fn test_v11_rlfx_format_verifier_and_linker() -> Result<(), String> {
    // 1. Canonical ExportMetadata (RLFX v1) codec & dual-minor header gate.
    let meta = ExportMetadata {
        exports: vec![
            ExportSymbol {
                func_id: 0,
                sym: "rul_alpha".to_owned(),
                c_arity: 3,
                ret: ExportRetKind::I64,
                params: [
                    ExportParamKind::CallerBufRo,
                    ExportParamKind::CallerBufMut,
                    ExportParamKind::I64,
                    ExportParamKind::I64,
                    ExportParamKind::I64,
                    ExportParamKind::I64,
                ],
                bound_slots: [0, 1, 0, 0, 0, 0],
            },
            ExportSymbol {
                func_id: 1,
                sym: "rul_beta".to_owned(),
                c_arity: 0,
                ret: ExportRetKind::Void,
                params: [ExportParamKind::I64; 6],
                bound_slots: [0; 6],
            },
        ],
    };
    let raw_rlfx = meta.to_bytes().map_err(|e| format!("RLFX to_bytes: {e}"))?;
    assert_eq!(raw_rlfx.get(0..4), Some(&EXPORT_META_MAGIC[..]));
    assert_eq!(raw_rlfx.get(4).copied(), Some(EXPORT_META_VERSION));
    assert_eq!(ExportMetadata::from_bytes(&raw_rlfx), Ok(meta.clone()));
    assert_eq!(
        ExportMetadata::from_bytes(&[]),
        Ok(ExportMetadata::default())
    );

    // Reject trailing bytes, bad magic, duplicate symbol, duplicate buffer slot, non-zero unused slot.
    let mut with_trail = raw_rlfx.clone();
    with_trail.push(0);
    let trail_err = ExportMetadata::from_bytes(&with_trail)
        .err()
        .ok_or_else(|| "expected trailing bytes error".to_owned())?;
    assert_eq!(diagnose_format_error(&trail_err).code, "RUL-E089");

    let mut dup_slot = meta.clone();
    if let Some(e0) = dup_slot.exports.first_mut() {
        e0.bound_slots[1] = 0;
    }
    assert!(matches!(
        dup_slot.to_bytes(),
        Err(RulFormatError::InvalidExportMetadata(_))
    ));

    let mut dup_sym = meta.clone();
    if let Some(e1) = dup_sym.exports.get_mut(1) {
        e1.sym = "rul_alpha".to_owned();
    }
    assert!(matches!(
        dup_sym.to_bytes(),
        Err(RulFormatError::InvalidExportMetadata(_))
    ));

    // 2. Dual-minor `.rl` header gate & `0xD8` graph hash domain separation.
    let pure_v10 = assemble_rul(
        r#"
cap NONE
proof 1 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 2 rule=func_region_effect func=0 slot=none pre=owned post=owned
node $f0 = Func i64x1 a=0 b=0
node $x = LocalGet i64x1 a=0 b=0
node $e0 = End i64x1 a=$x b=1
output $f0
"#,
    )
    .map_err(|e| format!("assemble pure v1.0: {e}"))?;
    assert!(!pure_v10.requires_v1_1_container());
    let pure_bytes = pure_v10.to_rl_bytes();
    assert_eq!(pure_bytes.get(0..8), Some(&RL_MAGIC[..]));
    assert_eq!(pure_bytes.get(52..64), Some(&[0u8; 12][..]));

    // Stamping minor = 1 onto pure v1.0 (export_meta_bytes == 0) MUST return BadMagic.
    let mut forged_minor1 = pure_bytes.clone();
    if let Some(b) = forged_minor1.get_mut(5) {
        *b = 1;
    }
    assert_eq!(
        RulProgram::from_rl_bytes(&forged_minor1),
        Err(RulFormatError::BadMagic)
    );

    // Non-zero byte in header[52..64] when minor = 0 -> InvalidReservedHeader.
    let mut bad_res_v10 = pure_bytes.clone();
    if let Some(b) = bad_res_v10.get_mut(52) {
        *b = 1;
    }
    assert_eq!(
        RulProgram::from_rl_bytes(&bad_res_v10),
        Err(RulFormatError::InvalidReservedHeader)
    );

    // Shared library with c_export emits minor = 1, header[52..56] = export_meta_bytes, 0xD8 hash fold,
    // and lossless `.rul` <-> `.rl` roundtrip.
    let shared_rul = r#"
cap NONE
c_export 0 func=0 sym="rul_id" params=i64 ret=i64
c_export 1 func=1 sym="rul_copy" params=buf_ro(0),buf_mut(1) ret=void
proof 1 rule=region_decl target=0 lo=0 hi=64 witness=i64:plain
proof 2 rule=region_decl target=1 lo=0 hi=64 witness=i64:plain
proof 3 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 4 rule=func_sig target=1 lo=0 hi=0 witness=void
proof 5 rule=func_region_effect func=0 slot=none pre=owned post=owned
proof 6 rule=func_region_effect func=1 slot=0 pre=leased post=leased
proof 7 rule=func_region_effect func=1 slot=1 pre=owned post=owned
node $f0 = Func i64x1 a=0 b=0
node $x = LocalGet i64x1 a=0 b=0
node $e0 = End i64x1 a=$x b=1
node $f1 = Func i64x1 a=1 b=0
node $z = ConstI64 i64x1 const_i64=0
node $e1 = End i64x1 a=0 b=0
output $f1
"#;
    let p_shared = assemble_rul(shared_rul).map_err(|e| format!("assemble shared: {e}"))?;
    assert!(p_shared.requires_v1_1_container());
    let shared_bytes = p_shared.to_rl_bytes();
    assert_eq!(shared_bytes.get(0..8), Some(&RL_MAGIC_V1_1[..]));
    assert_eq!(
        read_u32_le(&shared_bytes, 52)? as usize,
        p_shared.export_meta.len()
    );
    assert_eq!(shared_bytes.get(56..64), Some(&[0u8; 8][..]));
    let p_dec =
        RulProgram::from_rl_bytes(&shared_bytes).map_err(|e| format!("decode v1.1 shared: {e}"))?;
    assert_eq!(p_dec, p_shared);
    assert_ne!(p_shared.compute_graph_hash(), pure_v10.compute_graph_hash());

    // Non-zero byte in header[56..64] when minor = 1 -> InvalidReservedHeader.
    let mut bad_res_v11 = shared_bytes.clone();
    if let Some(b) = bad_res_v11.get_mut(56) {
        *b = 1;
    }
    assert_eq!(
        RulProgram::from_rl_bytes(&bad_res_v11),
        Err(RulFormatError::InvalidReservedHeader)
    );

    // Export meta > MAX_EXPORT_META_BYTES -> SectionTooLarge.
    let mut huge_exp = shared_bytes.clone();
    if let Some(slot) = huge_exp.get_mut(52..56) {
        slot.copy_from_slice(&(MAX_EXPORT_META_BYTES + 1).to_le_bytes());
    }
    assert_eq!(
        RulProgram::from_rl_bytes(&huge_exp),
        Err(RulFormatError::SectionTooLarge)
    );

    // Lossless `.rul` decompile -> re-assemble roundtrip + disassemble_rl summary.
    let decomp = program_to_rul(&p_shared);
    assert!(decomp.contains("c_export 0 func=0 sym=\"rul_id\" params=i64 ret=i64"));
    assert!(
        decomp.contains("c_export 1 func=1 sym=\"rul_copy\" params=buf_ro(0),buf_mut(1) ret=void")
    );
    let p_rt = assemble_rul(&decomp).map_err(|e| format!("roundtrip assemble: {e}"))?;
    assert_eq!(p_rt.to_rl_bytes(), shared_bytes);
    let dis = disassemble_rl(&p_shared);
    assert!(dis.contains("ExportMeta="));
    assert!(dis.contains("C_EXPORT[0]: Func=0 | Sym=\"rul_id\""));

    // Raw `export_meta hex` fallback roundtrip.
    let mut hex_str = String::new();
    for &b in &p_shared.export_meta {
        use std::fmt::Write as _;
        let _ = write!(hex_str, "{b:02x}");
    }
    let raw_hex_rul = format!(
        "cap NONE\nexport_meta hex \"{hex_str}\"\nproof 1 rule=region_decl target=0 lo=0 hi=64 witness=i64:plain\nproof 2 rule=region_decl target=1 lo=0 hi=64 witness=i64:plain\nproof 3 rule=func_sig target=0 lo=1 hi=i64 witness=i64\nproof 4 rule=func_sig target=1 lo=0 hi=0 witness=void\nproof 5 rule=func_region_effect func=0 slot=none pre=owned post=owned\nproof 6 rule=func_region_effect func=1 slot=0 pre=leased post=leased\nproof 7 rule=func_region_effect func=1 slot=1 pre=owned post=owned\nnode $f0 = Func i64x1 a=0 b=0\nnode $x = LocalGet i64x1 a=0 b=0\nnode $e0 = End i64x1 a=$x b=1\nnode $f1 = Func i64x1 a=1 b=0\nnode $z = ConstI64 i64x1 const_i64=0\nnode $e1 = End i64x1 a=0 b=0\noutput $f1\n"
    );
    let p_hex = assemble_rul(&raw_hex_rul).map_err(|e| format!("assemble export_meta hex: {e}"))?;
    assert_eq!(p_hex.to_rl_bytes(), shared_bytes);

    // 3. Verifier: verify_shared_library succeeds without 0-arity entry & computes StaticCostSummary.
    let summary =
        verify_shared_library(&p_shared).map_err(|e| format!("verify_shared_library: {e}"))?;
    assert!(summary.static_cost.is_some());
    assert!(verify_module(&p_shared).is_ok());

    // Empty export_meta rejected by verify_shared_library with RUL-E090.
    let empty_err = verify_shared_library(&pure_v10)
        .err()
        .ok_or_else(|| "expected verify_shared_library to reject empty export_meta".to_owned())?;
    assert!(matches!(
        empty_err.kind,
        VerifyErrorKind::InvalidExportMetadata { .. }
    ));
    let diag90 = diagnose_verify_error(&pure_v10, &empty_err);
    assert_eq!(diag90.code, "RUL-E090");
    assert!(!diag90.repair_hint.is_empty());

    // Semantic verifier failures (RUL-E090):
    let bad_cases = [
        // Return type mismatch
        r#"
cap NONE
c_export 0 func=0 sym="bad_ret" params=i64 ret=f64
proof 1 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 2 rule=func_region_effect func=0 slot=none pre=owned post=owned
node $f0 = Func i64x1 a=0 b=0
node $x = LocalGet i64x1 a=0 b=0
node $e0 = End i64x1 a=$x b=1
output $f0
"#,
        // CallerBufRo missing pre=leased/post=leased (has owned instead)
        r#"
cap NONE
c_export 0 func=0 sym="bad_ro_lease" params=buf_ro(0) ret=void
proof 1 rule=region_decl target=0 lo=0 hi=64 witness=i64:plain
proof 2 rule=func_sig target=0 lo=0 hi=0 witness=void
proof 3 rule=func_region_effect func=0 slot=0 pre=owned post=owned
node $f0 = Func i64x1 a=0 b=0
node $e0 = End i64x1 a=0 b=0
output $f0
"#,
        // CallerBufMut on Input region (forbidden)
        r#"
cap NONE
c_export 0 func=0 sym="bad_io_buf" params=buf_mut(0) ret=void
proof 1 rule=region_decl target=0 lo=0 hi=64 witness=u8:input
proof 2 rule=func_sig target=0 lo=0 hi=0 witness=void
proof 3 rule=func_region_effect func=0 slot=0 pre=owned post=owned
node $f0 = Func i64x1 a=0 b=0
node $e0 = End i64x1 a=0 b=0
output $f0
"#,
        // BoolMask caller buffer (forbidden)
        r#"
cap NONE
c_export 0 func=0 sym="bad_mask_buf" params=buf_mut(0) ret=void
proof 1 rule=region_decl target=0 lo=0 hi=64 witness=mask:plain
proof 2 rule=func_sig target=0 lo=0 hi=0 witness=void
proof 3 rule=func_region_effect func=0 slot=0 pre=owned post=owned
node $f0 = Func i64x1 a=0 b=0
node $e0 = End i64x1 a=0 b=0
output $f0
"#,
        // Unbound leased region in function contract
        r#"
cap NONE
c_export 0 func=0 sym="bad_unbound_lease" params=void ret=void
proof 1 rule=region_decl target=0 lo=0 hi=64 witness=i64:plain
proof 2 rule=func_sig target=0 lo=0 hi=0 witness=void
proof 3 rule=func_region_effect func=0 slot=0 pre=leased post=leased
node $f0 = Func i64x1 a=0 b=0
node $e0 = End i64x1 a=0 b=0
output $f0
"#,
    ];
    for (idx, src) in bad_cases.iter().enumerate() {
        let p = assemble_rul(src).map_err(|e| format!("assemble bad case {idx}: {e}"))?;
        let err = verify_shared_library(&p)
            .err()
            .ok_or_else(|| format!("bad case {idx} unexpectedly passed verify_shared_library"))?;
        assert_eq!(
            diagnose_verify_error(&p, &err).code,
            "RUL-E090",
            "bad case {idx} wrong diagnostic code: {err:?}"
        );
    }

    // 4. Multi-module shared linker: relocation, DuplicateCExport (RUL-E092), InvalidExportMetadata (RUL-E091).
    let linked_prog = build_comprehensive_shared_lib()?;
    let decoded_exports = linked_prog
        .decode_export_meta()
        .map_err(|e| format!("decode linked export_meta: {e}"))?;
    assert_eq!(decoded_exports.exports.len(), 15);
    // Verify stdlib/vec functions were prepended so user func_ids were relocated upward!
    assert!(decoded_exports.exports.iter().all(|e| e.func_id >= 14));

    // Duplicate C export across two modules -> LinkError::DuplicateCExport (RUL-E092).
    let mod_a = assemble_rul(
        r#"
cap NONE
c_export 0 func=0 sym="shared_dup" params=i64 ret=i64
proof 1 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 2 rule=func_region_effect func=0 slot=none pre=owned post=owned
node $f0 = Func i64x1 a=0 b=0
node $x = LocalGet i64x1 a=0 b=0
node $e0 = End i64x1 a=$x b=1
output $f0
"#,
    )
    .map_err(|e| format!("assemble mod_a: {e}"))?;
    let dup_err = link_shared_modules(&[mod_a.clone(), mod_a.clone()], Some(CAP_NONE))
        .err()
        .ok_or_else(|| "expected DuplicateCExport".to_owned())?;
    assert!(matches!(dup_err, LinkError::DuplicateCExport { .. }));
    assert_eq!(diagnose_link_error(&dup_err).code, "RUL-E092");

    // Malformed export_meta passed to link_modules / link_shared_modules -> LinkError::InvalidExportMetadata (RUL-E091).
    let mut bad_mod = mod_a;
    bad_mod.export_meta = b"NOPE".to_vec();
    let bad_link_err = link_modules(&[bad_mod], &LinkOptions::default())
        .err()
        .ok_or_else(|| "expected InvalidExportMetadata from linker".to_owned())?;
    assert!(matches!(
        bad_link_err,
        LinkError::InvalidExportMetadata { .. }
    ));
    assert_eq!(diagnose_link_error(&bad_link_err).code, "RUL-E091");

    Ok(())
}

/// Issue #71 regression: `stdlib/string.rul` imports the caller-provided
/// `std.io.in` / `std.io.out` role regions, so a `CAP_NONE` RLFX shared library
/// cannot link it (`RUL-E074`). `stdlib/str_buf.rul` is the plain-region variant
/// (exports its own `str.in` / `str.out` `Plain` regions, same `str::*` surface),
/// so it must link cleanly next to a `CAP_NONE` C-ABI plugin.
#[test]
fn test_v11_rlfx_str_buf_links_into_cap_none_shared_library() -> Result<(), String> {
    let str_src =
        stdlib_module_source("string").ok_or_else(|| "missing stdlib/string".to_owned())?;
    let str_buf_src =
        stdlib_module_source("str_buf").ok_or_else(|| "missing stdlib/str_buf".to_owned())?;
    let plugin_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("examples/desktop_host/rul_core/ai_rule_plugin.rul");
    let plugin_src = fs::read_to_string(&plugin_path)
        .map_err(|e| format!("read {}: {e}", plugin_path.display()))?;
    let str_mod = assemble_rul(str_src).map_err(|e| format!("assemble string: {e}"))?;
    let str_buf_mod = assemble_rul(str_buf_src).map_err(|e| format!("assemble str_buf: {e}"))?;
    let plugin_mod = assemble_rul(&plugin_src).map_err(|e| format!("assemble plugin: {e}"))?;
    verify_module(&str_buf_mod).map_err(|e| format!("verify_module(str_buf): {e}"))?;

    // Negative control: string.rul still fails the shared link with RUL-E074
    // (its std.io role-region contract is unchanged by this fix).
    let err = link_shared_modules(&[str_mod, plugin_mod.clone()], Some(CAP_NONE))
        .err()
        .ok_or_else(|| "expected string.rul CAP_NONE shared link to fail".to_owned())?;
    assert_eq!(diagnose_link_error(&err).code, "RUL-E074");

    // The fix: str_buf.rul links into the same CAP_NONE shared library.
    let linked = link_shared_modules(&[str_buf_mod, plugin_mod], Some(CAP_NONE))
        .map_err(|e| format!("link_shared_modules str_buf + plugin: {e}"))?;
    assert_eq!(linked.capability_mask, CAP_NONE);
    verify_shared_library(&linked.program)
        .map_err(|e| format!("verify_shared_library(str_buf linked): {e}"))?;

    // The linked library still executes its C-ABI export:
    // rul_ai_eval_rule(10000, 3) = 10000 * clamp(3, 1..=5) + 15000 = 45000.
    let res = execute_tier0_export_call(
        &linked.program,
        "rul_ai_eval_rule",
        &mut [Tier0ExportArg::I64(10_000), Tier0ExportArg::I64(3)],
    )
    .map_err(|e| format!("tier0 rul_ai_eval_rule: {e}"))?;
    assert_eq!(res.status, RUL_ABI_OK);
    assert_eq!(res.bits, 45_000);
    Ok(())
}

/// Runs the native C host interop tests (both `dlopen`/`dlsym` AND direct `-L/-l` linking)
/// against a compiled `ET_DYN` `.so` + generated `.h` header on the current host architecture.
fn run_native_c_host_shared_lib_suite(program: &RulProgram, tmp_dir: &Path) -> Result<(), String> {
    let ext = AotTarget::host().shared_lib_extension();
    let so_path = tmp_dir.join(format!("librul_v11_test.{ext}"));
    let hdr_path = tmp_dir.join("rul_v11_test.h");
    let _rep = compile_shared_lib_elf64_for_target(program, &so_path, AotTarget::host())
        .map_err(|e| format!("compile_shared_lib_elf64_for_target: {e}"))?;
    let header_src = generate_c_header(program).map_err(|e| format!("generate_c_header: {e}"))?;
    fs::write(&hdr_path, header_src.as_bytes()).map_err(|e| format!("write header: {e}"))?;

    // Compute exact Tier 0 oracle outputs for differential assertions!
    let t0_add = execute_tier0_export_call(
        program,
        "rul_add_i64",
        &mut [Tier0ExportArg::I64(19), Tier0ExportArg::I64(23)],
    )
    .map_err(|e| format!("tier0 rul_add_i64: {e}"))?;
    assert_eq!(
        t0_add,
        RulAbiResult {
            status: RUL_ABI_OK,
            reserved: 0,
            bits: 42
        }
    );

    let t0_mix = execute_tier0_export_call(
        program,
        "rul_mix_f64",
        &mut [Tier0ExportArg::F64(2.5), Tier0ExportArg::I64(4)],
    )
    .map_err(|e| format!("tier0 rul_mix_f64: {e}"))?;
    assert_eq!(t0_mix.status, 0);
    assert_eq!(t0_mix.bits, 11.5_f64.to_bits());

    let mut dst_fill = vec![0u8; 4 * 8];
    let t0_fill = execute_tier0_export_call(
        program,
        "rul_fill_void",
        &mut [
            Tier0ExportArg::BufMut(&mut dst_fill),
            Tier0ExportArg::I64(100),
        ],
    )
    .map_err(|e| format!("tier0 rul_fill_void: {e}"))?;
    assert_eq!(
        t0_fill,
        RulAbiResult {
            status: 0,
            reserved: 0,
            bits: 0
        }
    );
    let fill_vals: Vec<i64> = dst_fill
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| i64::from_le_bytes(*c))
        .collect();
    assert_eq!(fill_vals, vec![100, 101, 102, 103]);

    let src_i64_bytes: Vec<u8> = [3i64, 5, 7, 11]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let mut dst_i64_bytes = vec![0u8; 4 * 8];
    let t0_scale = execute_tier0_export_call(
        program,
        "rul_scale_copy_i64",
        &mut [
            Tier0ExportArg::BufRo(&src_i64_bytes),
            Tier0ExportArg::BufMut(&mut dst_i64_bytes),
            Tier0ExportArg::I64(10),
        ],
    )
    .map_err(|e| format!("tier0 rul_scale_copy_i64: {e}"))?;
    assert_eq!(t0_scale.status, 0);
    assert_eq!(t0_scale.bits, 260);

    let src_f64_bytes: Vec<u8> = [1.0f64, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let mut dst_f64_bytes = vec![0u8; 8 * 8];
    let t0_simd = execute_tier0_export_call(
        program,
        "rul_simd_scale_f64",
        &mut [
            Tier0ExportArg::BufRo(&src_f64_bytes),
            Tier0ExportArg::BufMut(&mut dst_f64_bytes),
            Tier0ExportArg::F64(2.5),
        ],
    )
    .map_err(|e| format!("tier0 rul_simd_scale_f64: {e}"))?;
    assert_eq!(t0_simd.status, 0);
    assert_eq!(t0_simd.bits, 90.0_f64.to_bits());

    let t0_vec = execute_tier0_export_call(
        program,
        "rul_vec_roundtrip",
        &mut [
            Tier0ExportArg::BufRo(&src_i64_bytes),
            Tier0ExportArg::I64(1),
        ],
    )
    .map_err(|e| format!("tier0 rul_vec_roundtrip: {e}"))?;
    assert_eq!(t0_vec.status, 0);
    assert_eq!(t0_vec.bits, 30); // (3+1)+(5+1)+(7+1)+(11+1) = 30

    let t0_sin = execute_tier0_export_call(program, "rul_ffi_sin", &mut [Tier0ExportArg::F64(1.0)])
        .map_err(|e| format!("tier0 rul_ffi_sin: {e}"))?;
    assert_eq!(t0_sin.status, 0);

    // Tier 0 negative ABI & trap parity checks:
    let t0_null = execute_tier0_export_call(
        program,
        "rul_trap_oob71",
        &mut [
            Tier0ExportArg::RawBuf {
                desc_is_null: true,
                ptr: 0,
                byte_len: 0,
            },
            Tier0ExportArg::I64(0),
        ],
    )
    .map_err(|e| format!("tier0 null desc: {e}"))?;
    assert_eq!(t0_null.status, RUL_ABI_ERR_NULL_DESC);

    let t0_bad_ptr = execute_tier0_export_call(
        program,
        "rul_trap_oob71",
        &mut [
            Tier0ExportArg::RawBuf {
                desc_is_null: false,
                ptr: 0x1004, // unaligned for i64
                byte_len: 8,
            },
            Tier0ExportArg::I64(0),
        ],
    )
    .map_err(|e| format!("tier0 bad ptr: {e}"))?;
    assert_eq!(t0_bad_ptr.status, RUL_ABI_ERR_BAD_PTR);

    let t0_bounds = execute_tier0_export_call(
        program,
        "rul_trap_oob71",
        &mut [
            Tier0ExportArg::RawBuf {
                desc_is_null: false,
                ptr: 0x1000,
                byte_len: 7, // non-multiple of 8
            },
            Tier0ExportArg::I64(0),
        ],
    )
    .map_err(|e| format!("tier0 bounds: {e}"))?;
    assert_eq!(t0_bounds.status, RUL_ABI_ERR_BOUNDS);

    let t0_overlap = execute_tier0_export_call(
        program,
        "rul_scale_copy_i64",
        &mut [
            Tier0ExportArg::RawBuf {
                desc_is_null: false,
                ptr: 0x2000,
                byte_len: 32,
            },
            Tier0ExportArg::RawBuf {
                desc_is_null: false,
                ptr: 0x2010,
                byte_len: 32,
            },
            Tier0ExportArg::I64(2),
        ],
    )
    .map_err(|e| format!("tier0 overlap: {e}"))?;
    assert_eq!(t0_overlap.status, RUL_ABI_ERR_OVERLAP);

    let t0_t70a = execute_tier0_export_call(
        program,
        "rul_trap_assert70",
        &mut [Tier0ExportArg::F64(f64::NAN)],
    )
    .map_err(|e| format!("tier0 trap 70a: {e}"))?;
    assert_eq!(t0_t70a.status, AOT_EXIT_CONTRACT_FAILED);

    let t0_t70b =
        execute_tier0_export_call(program, "rul_trap_loop70", &mut [Tier0ExportArg::I64(10)])
            .map_err(|e| format!("tier0 trap 70b: {e}"))?;
    assert_eq!(t0_t70b.status, AOT_EXIT_CONTRACT_FAILED);

    let t0_t71 = execute_tier0_export_call(
        program,
        "rul_trap_oob71",
        &mut [
            Tier0ExportArg::BufRo(&src_i64_bytes),
            Tier0ExportArg::I64(99),
        ],
    )
    .map_err(|e| format!("tier0 trap 71: {e}"))?;
    assert_eq!(t0_t71.status, AOT_EXIT_GATHER_OOB);

    let t0_t72 = execute_tier0_export_call(
        program,
        "rul_trap_div72",
        &mut [Tier0ExportArg::I64(10), Tier0ExportArg::I64(0)],
    )
    .map_err(|e| format!("tier0 trap 72: {e}"))?;
    assert_eq!(t0_t72.status, AOT_EXIT_INT_DIV_ERR);

    let t0_t73 = execute_tier0_export_call(
        program,
        "rul_trap_cast73",
        &mut [Tier0ExportArg::F64(f64::NAN)],
    )
    .map_err(|e| format!("tier0 trap 73: {e}"))?;
    assert_eq!(t0_t73.status, AOT_EXIT_CAST_ERR);

    let mut pin_buf = vec![0u8; 16];
    let t0_t74a = execute_tier0_export_call(
        program,
        "rul_trap_grow74",
        &mut [Tier0ExportArg::BufMut(&mut pin_buf)],
    )
    .map_err(|e| format!("tier0 trap 74 grow: {e}"))?;
    assert_eq!(t0_t74a.status, AOT_EXIT_REGION_OOM);

    let t0_t74b = execute_tier0_export_call(
        program,
        "rul_trap_free74",
        &mut [Tier0ExportArg::BufMut(&mut pin_buf)],
    )
    .map_err(|e| format!("tier0 trap 74 free: {e}"))?;
    assert_eq!(t0_t74b.status, AOT_EXIT_REGION_OOM);

    let t0_t75 = execute_tier0_export_call(
        program,
        "rul_trap_recurse75",
        &mut [Tier0ExportArg::I64(5000)],
    )
    .map_err(|e| format!("tier0 trap 75: {e}"))?;
    assert_eq!(t0_t75.status, AOT_EXIT_STACK_OVERFLOW);

    // Harness 1: dlopen + dlsym host verifying normal calls, SIMD, stdlib/vec, CAP_FFI,
    // all negative ABI errors (-1..-4), all traps (70..75), host survival, and zero mmap leaks!
    let dlopen_c = tmp_dir.join("host_dlopen.c");
    let dlopen_bin = tmp_dir.join(if cfg!(windows) {
        "host_dlopen.exe"
    } else {
        "host_dlopen"
    });
    let expected_sin_bits = t0_sin.bits;
    let dlopen_src = format!(
        r#"
#ifdef _WIN32
#include <windows.h>
#define dlopen(p, f) ((void *)LoadLibraryA(p))
#define dlsym(h, s) ((void *)GetProcAddress((HMODULE)(h), (s)))
#define dlclose(h) FreeLibrary((HMODULE)(h))
#define dlerror() "LoadLibraryA/GetProcAddress failed"
#else
#include <dlfcn.h>
#endif
#include <math.h>
#ifdef __APPLE__
#include <mach/mach.h>
#include <mach/mach_vm.h>
#endif
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "rul_v11_test.h"

static int count_proc_maps_lines(void) {{
#ifdef _WIN32
    DWORD hcnt = 0;
    if (!GetProcessHandleCount(GetCurrentProcess(), &hcnt)) return 1;
    return (int)hcnt;
#elif defined(__APPLE__)
    mach_vm_address_t addr = 0;
    mach_vm_size_t size = 0;
    int lines = 0;
    for (;;) {{
        vm_region_basic_info_data_64_t info;
        mach_msg_type_number_t count = VM_REGION_BASIC_INFO_COUNT_64;
        mach_port_t obj = MACH_PORT_NULL;
        kern_return_t kr = mach_vm_region(
            mach_task_self(),
            &addr,
            &size,
            VM_REGION_BASIC_INFO_64,
            (vm_region_info_t)&info,
            &count,
            &obj);
        if (kr != KERN_SUCCESS) break;
        if (obj != MACH_PORT_NULL) mach_port_deallocate(mach_task_self(), obj);
        lines++;
        if (addr + size < addr) break;
        addr += size;
    }}
    return lines;
#else
    FILE *f = fopen("/proc/self/maps", "r");
    if (!f) return -1;
    int lines = 0;
    int c;
    while ((c = fgetc(f)) != EOF) {{
        if (c == '\n') lines++;
    }}
    fclose(f);
    return lines;
#endif
}}

static uint64_t f64_to_bits(double v) {{
    uint64_t b = 0;
    memcpy(&b, &v, sizeof(b));
    return b;
}}

#define CHECK(cond, msg) do {{ if (!(cond)) {{ fprintf(stderr, "FAIL: %s (line %d)\n", (msg), __LINE__); return 1; }} }} while (0)

int main(int argc, char **argv) {{
    CHECK(argc == 2, "expected .so path");
    void *h = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!h) {{
        fprintf(stderr, "dlopen failed: %s\n", dlerror());
        return 2;
    }}

    typedef rul_abi_result_t (*fn_add_t)(int64_t, int64_t);
    typedef rul_abi_result_t (*fn_mix_t)(double, int64_t);
    typedef rul_abi_result_t (*fn_fill_t)(rul_slice_mut_t *, int64_t);
    typedef rul_abi_result_t (*fn_scale_t)(const rul_slice_t *, rul_slice_mut_t *, int64_t);
    typedef rul_abi_result_t (*fn_simd_t)(const rul_slice_t *, rul_slice_mut_t *, double);
    typedef rul_abi_result_t (*fn_vec_t)(const rul_slice_t *, int64_t);
    typedef rul_abi_result_t (*fn_sin_t)(double);
    typedef rul_abi_result_t (*fn_t70a_t)(double);
    typedef rul_abi_result_t (*fn_t70b_t)(int64_t);
    typedef rul_abi_result_t (*fn_t71_t)(const rul_slice_t *, int64_t);
    typedef rul_abi_result_t (*fn_t72_t)(int64_t, int64_t);
    typedef rul_abi_result_t (*fn_t73_t)(double);
    typedef rul_abi_result_t (*fn_t74_t)(rul_slice_mut_t *);
    typedef rul_abi_result_t (*fn_t75_t)(int64_t);

    fn_add_t   f_add   = (fn_add_t)dlsym(h, "rul_add_i64");
    fn_mix_t   f_mix   = (fn_mix_t)dlsym(h, "rul_mix_f64");
    fn_fill_t  f_fill  = (fn_fill_t)dlsym(h, "rul_fill_void");
    fn_scale_t f_scale = (fn_scale_t)dlsym(h, "rul_scale_copy_i64");
    fn_simd_t  f_simd  = (fn_simd_t)dlsym(h, "rul_simd_scale_f64");
    fn_vec_t   f_vec   = (fn_vec_t)dlsym(h, "rul_vec_roundtrip");
    fn_sin_t   f_sin   = (fn_sin_t)dlsym(h, "rul_ffi_sin");
    fn_t70a_t  f_t70a  = (fn_t70a_t)dlsym(h, "rul_trap_assert70");
    fn_t70b_t  f_t70b  = (fn_t70b_t)dlsym(h, "rul_trap_loop70");
    fn_t71_t   f_t71   = (fn_t71_t)dlsym(h, "rul_trap_oob71");
    fn_t72_t   f_t72   = (fn_t72_t)dlsym(h, "rul_trap_div72");
    fn_t73_t   f_t73   = (fn_t73_t)dlsym(h, "rul_trap_cast73");
    fn_t74_t   f_t74g  = (fn_t74_t)dlsym(h, "rul_trap_grow74");
    fn_t74_t   f_t74f  = (fn_t74_t)dlsym(h, "rul_trap_free74");
    fn_t75_t   f_t75   = (fn_t75_t)dlsym(h, "rul_trap_recurse75");

    CHECK(f_add && f_mix && f_fill && f_scale && f_simd && f_vec && f_sin, "dlsym normal fns");
    CHECK(f_t70a && f_t70b && f_t71 && f_t72 && f_t73 && f_t74g && f_t74f && f_t75, "dlsym trap fns");

    /* 1. Normal scalar, buffer, AVX2/NEON SIMD, stdlib/vec, CAP_FFI calls matching Tier 0 bit-for-bit */
    rul_abi_result_t r = f_add(19, 23);
    CHECK(r.status == RUL_ABI_OK && r.reserved == 0 && r.bits == 42ULL, "rul_add_i64");

    r = f_mix(2.5, 4);
    CHECK(r.status == RUL_ABI_OK && r.reserved == 0 && r.bits == f64_to_bits(11.5), "rul_mix_f64");

    int64_t fill_arr[4] = {{0, 0, 0, 0}};
    rul_slice_mut_t fill_s = {{ fill_arr, sizeof(fill_arr) }};
    r = f_fill(&fill_s, 100);
    CHECK(r.status == RUL_ABI_OK && r.reserved == 0 && r.bits == 0, "rul_fill_void");
    CHECK(fill_arr[0] == 100 && fill_arr[1] == 101 && fill_arr[2] == 102 && fill_arr[3] == 103, "rul_fill_void values");

    int64_t src_i[4] = {{3, 5, 7, 11}};
    int64_t dst_i[4] = {{0, 0, 0, 0}};
    rul_slice_t ro_i = {{ src_i, sizeof(src_i) }};
    rul_slice_mut_t mut_i = {{ dst_i, sizeof(dst_i) }};
    r = f_scale(&ro_i, &mut_i, 10);
    CHECK(r.status == RUL_ABI_OK && r.reserved == 0 && r.bits == 260ULL, "rul_scale_copy_i64");
    CHECK(dst_i[0] == 30 && dst_i[1] == 50 && dst_i[2] == 70 && dst_i[3] == 110, "rul_scale_copy_i64 mut");

    double src_f[8] = {{1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0}};
    double dst_f[8] = {{0}};
    rul_slice_t ro_f = {{ src_f, sizeof(src_f) }};
    rul_slice_mut_t mut_f = {{ dst_f, sizeof(dst_f) }};
    r = f_simd(&ro_f, &mut_f, 2.5);
    CHECK(r.status == RUL_ABI_OK && r.reserved == 0 && r.bits == f64_to_bits(90.0), "rul_simd_scale_f64");
    CHECK(dst_f[0] == 2.5 && dst_f[7] == 20.0, "rul_simd_scale_f64 mut");

    r = f_vec(&ro_i, 1);
    CHECK(r.status == RUL_ABI_OK && r.reserved == 0 && r.bits == 30ULL, "rul_vec_roundtrip");

    r = f_sin(1.0);
    CHECK(r.status == RUL_ABI_OK && r.reserved == 0 && r.bits == {expected_sin_bits}ULL, "rul_ffi_sin bit parity");

    /* Empty zero-length buffer allowed when min_len == 0 */
    rul_slice_mut_t empty_s = {{ NULL, 0 }};
    r = f_fill(&empty_s, 7);
    CHECK(r.status == RUL_ABI_OK && r.reserved == 0 && r.bits == 0, "empty zero-len slice");

    /* 2. Negative ABI argument validation (-1, -2, -3, -4) */
    r = f_t71(NULL, 0);
    CHECK(r.status == RUL_ABI_ERR_NULL_DESC && r.reserved == 0 && r.bits == 0, "err -1 null desc");

    rul_slice_t null_ptr_s = {{ NULL, 8 }};
    r = f_t71(&null_ptr_s, 0);
    CHECK(r.status == RUL_ABI_ERR_BAD_PTR && r.reserved == 0 && r.bits == 0, "err -2 null ptr");

    uint8_t raw_bytes[24];
    rul_slice_t unaligned_s = {{ raw_bytes + 1, 8 }};
    r = f_t71(&unaligned_s, 0);
    CHECK(r.status == RUL_ABI_ERR_BAD_PTR && r.reserved == 0 && r.bits == 0, "err -2 unaligned ptr");

    rul_slice_t overflow_s = {{ (const void *)(uintptr_t)0xFFFFFFFFFFFFFFF8ULL, 16 }};
    r = f_t71(&overflow_s, 0);
    CHECK(r.status == RUL_ABI_ERR_BAD_PTR && r.reserved == 0 && r.bits == 0, "err -2 ptr+len overflow");

    rul_slice_t bad_mod_s = {{ src_i, 7 }};
    r = f_t71(&bad_mod_s, 0);
    CHECK(r.status == RUL_ABI_ERR_BOUNDS && r.reserved == 0 && r.bits == 0, "err -3 byte_len % 8");

    double short_f[2] = {{1.0, 2.0}};
    rul_slice_t too_short_f = {{ short_f, sizeof(short_f) }};
    r = f_simd(&too_short_f, &mut_f, 1.0);
    CHECK(r.status == RUL_ABI_ERR_BOUNDS && r.reserved == 0 && r.bits == 0, "err -3 < min_len");

    rul_slice_t too_long_s = {{ src_i, 1025 * 8 }};
    r = f_t71(&too_long_s, 0);
    CHECK(r.status == RUL_ABI_ERR_BOUNDS && r.reserved == 0 && r.bits == 0, "err -3 > max_len");

    rul_slice_t ov_ro = {{ src_i, 24 }};
    rul_slice_mut_t ov_mut = {{ src_i + 1, 24 }};
    r = f_scale(&ov_ro, &ov_mut, 2);
    CHECK(r.status == RUL_ABI_ERR_OVERLAP && r.reserved == 0 && r.bits == 0, "err -4 overlap");

    /* 3. Runtime traps (70, 71, 72, 73, 74, 75) returning cleanly without killing host */
    r = f_t70a(NAN);
    CHECK(r.status == RUL_TRAP_CONTRACT_FAILED && r.reserved == 0 && r.bits == 0, "trap 70 AssertContract");

    r = f_t70b(10);
    CHECK(r.status == RUL_TRAP_CONTRACT_FAILED && r.reserved == 0 && r.bits == 0, "trap 70 LoopBound");

    r = f_t71(&ro_i, 99);
    CHECK(r.status == RUL_TRAP_BOUNDS_OOB && r.reserved == 0 && r.bits == 0, "trap 71 RegionLoad OOB");

    r = f_t72(10, 0);
    CHECK(r.status == RUL_TRAP_INT_DIV_ERR && r.reserved == 0 && r.bits == 0, "trap 72 div-by-zero");

    r = f_t73(NAN);
    CHECK(r.status == RUL_TRAP_CAST_ERR && r.reserved == 0 && r.bits == 0, "trap 73 cast NaN");

    r = f_t74g(&mut_i);
    CHECK(r.status == RUL_TRAP_REGION_OOM && r.reserved == 0 && r.bits == 0, "trap 74 pinned RegionGrow");

    r = f_t74f(&mut_i);
    CHECK(r.status == RUL_TRAP_REGION_OOM && r.reserved == 0 && r.bits == 0, "trap 74 pinned RegionFree");

    r = f_t75(5000);
    CHECK(r.status == RUL_TRAP_STACK_OVERFLOW && r.reserved == 0 && r.bits == 0, "trap 75 recursion budget");

    /* Subsequent valid call right after all traps MUST succeed */
    r = f_add(1000, 337);
    CHECK(r.status == RUL_ABI_OK && r.reserved == 0 && r.bits == 1337ULL, "post-trap valid call");

    /* 4. Zero-leak /proc/self/maps check across 200 alternating normal + vec + trap calls */
    int maps_before = count_proc_maps_lines();
    CHECK(maps_before > 0, "read /proc/self/maps before");
    for (int i = 0; i < 40; i++) {{
        r = f_vec(&ro_i, i);
        CHECK(r.status == RUL_ABI_OK && r.bits == (uint64_t)(26 + 4 * i), "loop vec ok");
        r = f_simd(&ro_f, &mut_f, 2.0);
        CHECK(r.status == RUL_ABI_OK && r.bits == f64_to_bits(72.0), "loop simd ok");
        r = f_t70a(NAN);
        CHECK(r.status == RUL_TRAP_CONTRACT_FAILED, "loop trap 70");
        r = f_t71(&ro_i, 50);
        CHECK(r.status == RUL_TRAP_BOUNDS_OOB, "loop trap 71");
        r = f_t75(4500);
        CHECK(r.status == RUL_TRAP_STACK_OVERFLOW, "loop trap 75");
    }}
    int maps_after = count_proc_maps_lines();
    CHECK(maps_after > 0, "read /proc/self/maps after");
    if (maps_after > maps_before + 2) {{
        fprintf(stderr, "LEAK DETECTED: /proc/self/maps grew from %d to %d after 200 calls\n", maps_before, maps_after);
        return 3;
    }}

    dlclose(h);
    printf("DLOPEN_OK maps_before=%d maps_after=%d\n", maps_before, maps_after);
    return 0;
}}
"#
    );
    fs::write(&dlopen_c, dlopen_src.as_bytes()).map_err(|e| format!("write dlopen_c: {e}"))?;

    let cc_candidates: &[&str] = if cfg!(windows) {
        &["clang", "gcc", "cc"]
    } else {
        &["cc", "clang", "gcc"]
    };
    let mut cc_dl_opt = None;
    for &cc in cc_candidates {
        let mut cmd = Command::new(cc);
        cmd.arg("-O2")
            .arg("-Wall")
            .arg("-Wextra")
            .arg("-I")
            .arg(tmp_dir)
            .arg(&dlopen_c)
            .arg("-o")
            .arg(&dlopen_bin);
        if !cfg!(windows) {
            cmd.arg("-ldl").arg("-lm");
        }
        if let Ok(out) = cmd.output() {
            cc_dl_opt = Some(out);
            break;
        }
    }
    let cc_dl = cc_dl_opt.ok_or_else(|| "no C compiler found for host_dlopen".to_owned())?;
    if !cc_dl.status.success() {
        return Err(format!(
            "cc (dlopen) failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&cc_dl.stdout),
            String::from_utf8_lossy(&cc_dl.stderr)
        ));
    }
    let run_dl = Command::new(&dlopen_bin)
        .arg(&so_path)
        .output()
        .map_err(|e| format!("run host_dlopen: {e}"))?;
    if !run_dl.status.success() {
        return Err(format!(
            "host_dlopen failed (status {:?}):\nstdout: {}\nstderr: {}",
            run_dl.status.code(),
            String::from_utf8_lossy(&run_dl.stdout),
            String::from_utf8_lossy(&run_dl.stderr)
        ));
    }

    // Harness 2: direct `-L<dir> -lrul_v11_test -Wl,-rpath,<dir>` compile-time linking (Unix).
    #[cfg(unix)]
    {
        let link_c = tmp_dir.join("host_link.c");
        let link_bin = tmp_dir.join("host_link");
        let link_src = r#"
#include <stdio.h>
#include "rul_v11_test.h"

int main(void) {
    rul_abi_result_t r = rul_add_i64(200, 22);
    if (r.status != RUL_ABI_OK || r.reserved != 0 || r.bits != 222ULL) {
        fprintf(stderr, "direct -l link call failed: status=%d bits=%llu\n", r.status, (unsigned long long)r.bits);
        return 1;
    }
    rul_abi_result_t t = rul_trap_div72(10, 0);
    if (t.status != RUL_TRAP_INT_DIV_ERR || t.reserved != 0 || t.bits != 0ULL) {
        fprintf(stderr, "direct -l trap failed: status=%d\n", t.status);
        return 2;
    }
    printf("DIRECT_LINK_OK\n");
    return 0;
}
"#;
        fs::write(&link_c, link_src.as_bytes()).map_err(|e| format!("write link_c: {e}"))?;
        let rpath_arg = format!("-Wl,-rpath,{}", tmp_dir.display());
        let cc_link = Command::new("cc")
            .arg("-O2")
            .arg("-Wall")
            .arg("-Wextra")
            .arg("-I")
            .arg(tmp_dir)
            .arg(&link_c)
            .arg("-L")
            .arg(tmp_dir)
            .arg("-lrul_v11_test")
            .arg(&rpath_arg)
            .arg("-o")
            .arg(&link_bin)
            .output()
            .map_err(|e| format!("invoke cc (-l): {e}"))?;
        if !cc_link.status.success() {
            return Err(format!(
                "cc (-l) failed:\nstdout: {}\nstderr: {}",
                String::from_utf8_lossy(&cc_link.stdout),
                String::from_utf8_lossy(&cc_link.stderr)
            ));
        }
        let run_link = Command::new(&link_bin)
            .output()
            .map_err(|e| format!("run host_link: {e}"))?;
        if !run_link.status.success() {
            return Err(format!(
                "host_link failed (status {:?}):\nstdout: {}\nstderr: {}",
                run_link.status.code(),
                String::from_utf8_lossy(&run_link.stdout),
                String::from_utf8_lossy(&run_link.stderr)
            ));
        }
    }
    Ok(())
}

/// Builds a dedicated safety-regression shared library covering:
/// 1. VFD cleanup epilogue (`SysEpollCreate` normal + trapped, verifying `[os_fd (+0), tag_flags (+4)]`
///    closes guest FDs without touching unrelated host FDs),
/// 2. Pinned caller-buffer protection on `RegionMove` and `ChanKind::Region` (`ChanSend`, closed
///    `ChanSend`, `ChanTrySend`) trapping `74` identically in Tier 0 and native `.so`,
/// 3. Channel-queued `ChanKind::Region` draining on normal return and runtime trap (zero `mmap` leaks),
/// 4. `SysArgc` / `SysArgv` zero-argc isolation (`SC_SHARED_ZERO_ARGC_OFF`, zero host-stack deref),
/// 5. `CallIndirect` OOB trap (`76`), completing `70..=76` trap coverage.
fn build_safety_regression_shared_lib() -> Result<RulProgram, String> {
    let rul = r#"
cap STDIO|NET|TASK|DIVERGE
chan 0 cap=4 kind=region:i64 max=1024
call_table 0 funcs=0

c_export 0 func=1 sym="rul_open_epoll_no_leak" params=void ret=i64
c_export 1 func=2 sym="rul_open_epoll_trap72" params=void ret=i64
c_export 2 func=3 sym="rul_move_pinned_src" params=buf_mut(0) ret=i64
c_export 3 func=4 sym="rul_chan_send_pinned" params=buf_mut(0) ret=i64
c_export 4 func=5 sym="rul_chan_closed_send_pinned" params=buf_mut(0) ret=i64
c_export 5 func=6 sym="rul_chan_trysend_pinned" params=buf_mut(0) ret=i64
c_export 6 func=7 sym="rul_chan_queue_no_leak" params=void ret=i64
c_export 7 func=8 sym="rul_chan_queue_trap72" params=void ret=i64
c_export 8 func=9 sym="rul_sys_argc" params=i64 ret=i64
c_export 9 func=10 sym="rul_sys_argv" params=buf_mut(2),i64,i64,i64 ret=i64
c_export 10 func=11 sym="rul_trap_indirect76" params=i64 ret=i64

proof 2 rule=region_decl target=0 lo=0 hi=1024 witness=i64:plain
proof 3 rule=region_decl target=1 lo=0 hi=1024 witness=i64:plain
proof 4 rule=region_decl target=2 lo=0 hi=1024 witness=u8:plain

proof 5 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 6 rule=func_sig target=1 lo=0 hi=0 witness=i64
proof 7 rule=func_sig target=2 lo=0 hi=0 witness=i64
proof 8 rule=func_sig target=3 lo=0 hi=0 witness=i64
proof 9 rule=func_sig target=4 lo=0 hi=0 witness=i64
proof 10 rule=func_sig target=5 lo=0 hi=0 witness=i64
proof 11 rule=func_sig target=6 lo=0 hi=0 witness=i64
proof 12 rule=func_sig target=7 lo=0 hi=0 witness=i64
proof 13 rule=func_sig target=8 lo=0 hi=0 witness=i64
proof 14 rule=func_sig target=9 lo=1 hi=i64 witness=i64
proof 15 rule=func_sig target=10 lo=3 hi=i64,i64,i64 witness=i64
proof 16 rule=func_sig target=11 lo=1 hi=i64 witness=i64

proof 17 rule=func_region_effect func=0 slot=none pre=owned post=owned
proof 18 rule=func_region_effect func=1 slot=none pre=owned post=owned
proof 19 rule=func_region_effect func=2 slot=none pre=owned post=owned
proof 20 rule=func_region_effect func=3 slot=0 pre=owned post=owned
proof 21 rule=func_region_effect func=3 slot=1 pre=moved post=moved
proof 22 rule=func_region_effect func=4 slot=0 pre=owned post=owned
proof 23 rule=func_region_effect func=4 slot=1 pre=moved post=moved
proof 24 rule=func_region_effect func=5 slot=0 pre=owned post=owned
proof 25 rule=func_region_effect func=6 slot=0 pre=owned post=owned
proof 26 rule=func_region_effect func=7 slot=1 pre=moved post=moved
proof 27 rule=func_region_effect func=8 slot=1 pre=moved post=moved
proof 28 rule=func_region_effect func=9 slot=none pre=owned post=owned
proof 29 rule=func_region_effect func=10 slot=2 pre=owned post=owned
proof 30 rule=func_region_effect func=11 slot=none pre=owned post=owned

# func 0: helper target for call_table 0
node $f0 = Func i64x1 a=0 b=0
node $f0_c = ConstI64 i64x1 const_i64=77
node $f0_e = End i64x1 a=$f0_c b=1

# func 1: rul_open_epoll_no_leak() -> opens epoll VFD without closing
node $f1 = Func i64x1 a=1 b=0
node $f1_z = ConstI64 i64x1 const_i64=0
node $f1_ep = SysEpollCreate i64x1 a=$f1_z b=0
node $f1_e = End i64x1 a=$f1_ep b=1

# func 2: rul_open_epoll_trap72() -> opens epoll VFD then traps 72
node $f2 = Func i64x1 a=2 b=0
node $f2_z = ConstI64 i64x1 const_i64=0
node $f2_ep = SysEpollCreate i64x1 a=$f2_z b=0
node $f2_div = Div i64x1 a=$f2_ep b=$f2_z
node $f2_e = End i64x1 a=$f2_div b=1

# func 3: rul_move_pinned_src(buf_mut(0)) -> attempts RegionMove(0 -> 1) -> must trap 74
node $f3 = Func i64x1 a=3 b=0
node $f3_m1 = RegionMove i64x1 a=0 b=1
node $f3_fr = RegionFree i64x1 a=1 b=0
node $f3_n = ConstI64 i64x1 const_i64=1
node $f3_rn = RegionNew i64x1 a=1 b=$f3_n
node $f3_m2 = RegionMove i64x1 a=1 b=0
node $f3_e = End i64x1 a=$f3_n b=1

# func 4: rul_chan_send_pinned(buf_mut(0)) -> attempts ChanSend(0, slot=0) -> must trap 74
node $f4 = Func i64x1 a=4 b=0
node $f4_s = ChanSend i64x1 a=0 b=0
node $f4_r = ChanRecv i64x1 a=0 b=1
node $f4_dr = RegionDrop i64x1 a=1 b=0
node $f4_z = ConstI64 i64x1 const_i64=0
node $f4_rn = RegionNew i64x1 a=0 b=$f4_z
node $f4_e = End i64x1 a=$f4_s b=1

# func 5: rul_chan_closed_send_pinned(buf_mut(0)) -> ChanClose(0) + ChanSend(0, slot=0) -> must trap 74
node $f5 = Func i64x1 a=5 b=0
node $f5_cl = ChanClose i64x1 a=0 b=0
node $f5_s = ChanSend i64x1 a=0 b=0
node $f5_z = ConstI64 i64x1 const_i64=0
node $f5_rn = RegionNew i64x1 a=0 b=$f5_z
node $f5_e = End i64x1 a=$f5_s b=1

# func 6: rul_chan_trysend_pinned(buf_mut(0)) -> ChanTrySend(0, slot=0) -> must trap 74
node $f6 = Func i64x1 a=6 b=0
node $f6_s = ChanTrySend i64x1 a=0 b=0
node $f6_e = End i64x1 a=$f6_s b=1

# func 7: rul_chan_queue_no_leak() -> RegionNew(1, 512) + ChanSend(0, 1) -> returns without receiving
node $f7 = Func i64x1 a=7 b=0
node $f7_len = ConstI64 i64x1 const_i64=512
node $f7_rn = RegionNew i64x1 a=1 b=$f7_len
node $f7_s = ChanSend i64x1 a=0 b=1
node $f7_e = End i64x1 a=$f7_s b=1

# func 8: rul_chan_queue_trap72() -> RegionNew(1, 512) + ChanSend(0, 1) + div-by-zero trap 72
node $f8 = Func i64x1 a=8 b=0
node $f8_len = ConstI64 i64x1 const_i64=512
node $f8_z = ConstI64 i64x1 const_i64=0
node $f8_rn = RegionNew i64x1 a=1 b=$f8_len
node $f8_s = ChanSend i64x1 a=0 b=1
node $f8_div = Div i64x1 a=$f8_len b=$f8_z
node $f8_e = End i64x1 a=$f8_div b=1

# func 9: rul_sys_argc(x) -> SysArgc (must return 0 regardless of host arg0!)
node $f9 = Func i64x1 a=9 b=0
node $f9_x = LocalGet i64x1 a=0 b=0
node $f9_ac = SysArgc i64x1 a=0 b=0
node $f9_e = End i64x1 a=$f9_ac b=1

# func 10: rul_sys_argv(buf_mut(2), idx, max_len, poison) -> SysArgv(idx, 0, max_len) (must return -22!)
node $f10 = Func i64x1 a=10 b=0
node $f10_idx = LocalGet i64x1 a=0 b=0
node $f10_max = LocalGet i64x1 a=1 b=0
node $f10_poison = LocalGet i64x1 a=2 b=0
node $f10_z = ConstI64 i64x1 const_i64=0
node $f10_av = SysArgv i64x1 a=$f10_idx b=2 c=$f10_z d=$f10_max
node $f10_e = End i64x1 a=$f10_av b=1

# func 11: rul_trap_indirect76(idx) -> CallIndirect on 1-entry table (traps 76 when idx != 0)
node $f11 = Func i64x1 a=11 b=0
node $f11_idx = LocalGet i64x1 a=0 b=0
node $f11_r = CallIndirect i64x1 table=0 idx=$f11_idx b=none c=none
node $f11_e = End i64x1 a=$f11_r b=1

output $f11
"#;
    let prog = assemble_rul(rul).map_err(|e| format!("assemble safety regression lib: {e}"))?;
    verify_shared_library(&prog).map_err(|e| format!("verify safety regression lib: {e}"))?;
    Ok(prog)
}

/// Runs Tier 0 parity + live C `dlopen` regression checks for VFD cleanup, `RegionMove` /
/// `ChanKind::Region` pinned-buffer guards, queued-region channel draining, `SysArgc`/`SysArgv`
/// zero-argc isolation, and `CallIndirect` OOB trap (`76`).
fn run_v11_shared_lib_safety_regressions(
    program: &RulProgram,
    tmp_dir: &Path,
) -> Result<(), String> {
    let ext = AotTarget::host().shared_lib_extension();
    let so_path = tmp_dir.join(format!("librul_v11_safety.{ext}"));
    let hdr_path = tmp_dir.join("rul_v11_safety.h");
    let _rep = compile_shared_lib_elf64_for_target(program, &so_path, AotTarget::host())
        .map_err(|e| format!("compile safety shared lib: {e}"))?;
    let header_src =
        generate_c_header(program).map_err(|e| format!("generate safety header: {e}"))?;
    fs::write(&hdr_path, header_src.as_bytes()).map_err(|e| format!("write safety header: {e}"))?;

    // Tier 0 reference parity checks:
    let mut caller_i64 = 0x1122_3344_5566_7788_u64.to_le_bytes().to_vec();
    for sym in [
        "rul_move_pinned_src",
        "rul_chan_send_pinned",
        "rul_chan_closed_send_pinned",
        "rul_chan_trysend_pinned",
    ] {
        let r =
            execute_tier0_export_call(program, sym, &mut [Tier0ExportArg::BufMut(&mut caller_i64)])
                .map_err(|e| format!("tier0 {sym}: {e}"))?;
        assert_eq!(
            r,
            RulAbiResult {
                status: AOT_EXIT_REGION_OOM,
                reserved: 0,
                bits: 0,
            },
            "Tier 0 {sym} must trap 74 on pinned caller buffer"
        );
        assert_eq!(
            caller_i64,
            0x1122_3344_5566_7788_u64.to_le_bytes(),
            "Tier 0 {sym} must leave caller buffer bytes untouched"
        );
    }

    let t0_argc =
        execute_tier0_export_call(program, "rul_sys_argc", &mut [Tier0ExportArg::I64(42)])
            .map_err(|e| format!("tier0 rul_sys_argc: {e}"))?;
    assert_eq!(
        t0_argc,
        RulAbiResult {
            status: RUL_ABI_OK,
            reserved: 0,
            bits: 0,
        }
    );

    let mut argv_buf = vec![0u8; 32];
    let t0_argv = execute_tier0_export_call(
        program,
        "rul_sys_argv",
        &mut [
            Tier0ExportArg::BufMut(&mut argv_buf),
            Tier0ExportArg::I64(0),
            Tier0ExportArg::I64(16),
            Tier0ExportArg::I64(0xdead_beef),
        ],
    )
    .map_err(|e| format!("tier0 rul_sys_argv: {e}"))?;
    assert_eq!(
        t0_argv,
        RulAbiResult {
            status: RUL_ABI_OK,
            reserved: 0,
            bits: (-22_i64).cast_unsigned(),
        }
    );

    let t0_ind_ok = execute_tier0_export_call(
        program,
        "rul_trap_indirect76",
        &mut [Tier0ExportArg::I64(0)],
    )
    .map_err(|e| format!("tier0 rul_trap_indirect76 ok: {e}"))?;
    assert_eq!(t0_ind_ok.status, RUL_ABI_OK);
    assert_eq!(t0_ind_ok.bits, 77);

    let t0_ind_oob = execute_tier0_export_call(
        program,
        "rul_trap_indirect76",
        &mut [Tier0ExportArg::I64(99)],
    )
    .map_err(|e| format!("tier0 rul_trap_indirect76 oob: {e}"))?;
    assert_eq!(
        t0_ind_oob,
        RulAbiResult {
            status: AOT_EXIT_INDIRECT_CALL_OOB,
            reserved: 0,
            bits: 0,
        }
    );

    // Live native C host harness via `dlopen` verifying every safety invariant (Unix `/proc/self/fd` + `mmap`).
    #[cfg(unix)]
    {
        let safety_c = tmp_dir.join("host_safety.c");
        let safety_bin = tmp_dir.join("host_safety");
        let safety_src = r#"
#define _GNU_SOURCE
#include <dirent.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#ifdef __APPLE__
#include <mach/mach.h>
#endif
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
#include "rul_v11_safety.h"

#define CHECK(cond, msg) do { if (!(cond)) { fprintf(stderr, "SAFETY FAIL: %s (line %d, errno=%d)\n", (msg), __LINE__, errno); return 1; } } while (0)

static int count_open_fds(void) {
#ifdef __APPLE__
    DIR *d = opendir("/dev/fd");
#else
    DIR *d = opendir("/proc/self/fd");
#endif
    if (!d) return -1;
    int count = 0;
    struct dirent *ent;
    while ((ent = readdir(d)) != NULL) {
        if (ent->d_name[0] != '.') count++;
    }
    closedir(d);
    return count;
}

static long read_statm_size_pages(void) {
#ifdef __APPLE__
    mach_task_basic_info_data_t info;
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    kern_return_t kr = task_info(
        mach_task_self(),
        MACH_TASK_BASIC_INFO,
        (task_info_t)&info,
        &count);
    if (kr != KERN_SUCCESS) return -1;
    long pg = sysconf(_SC_PAGESIZE);
    uint64_t pg_u64 = (pg > 0) ? (uint64_t)pg : 16384ULL;
    return (long)(info.virtual_size / pg_u64);
#else
    FILE *f = fopen("/proc/self/statm", "r");
    if (!f) return -1;
    long size = -1;
    if (fscanf(f, "%ld", &size) != 1) size = -1;
    fclose(f);
    return size;
#endif
}

int main(int argc, char **argv) {
    CHECK(argc == 2, "expected .so path");
    void *h = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        fprintf(stderr, "dlopen failed: %s\n", dlerror());
        return 2;
    }

    typedef rul_abi_result_t (*fn_void_t)(void);
    typedef rul_abi_result_t (*fn_mut_t)(rul_slice_mut_t *);
    typedef rul_abi_result_t (*fn_i64_t)(int64_t);
    typedef rul_abi_result_t (*fn_argv_t)(rul_slice_mut_t *, int64_t, int64_t, int64_t);

    fn_void_t f_ep_ok    = (fn_void_t)dlsym(h, "rul_open_epoll_no_leak");
    fn_void_t f_ep_trap  = (fn_void_t)dlsym(h, "rul_open_epoll_trap72");
    fn_mut_t  f_mv_pin   = (fn_mut_t)dlsym(h, "rul_move_pinned_src");
    fn_mut_t  f_ch_pin   = (fn_mut_t)dlsym(h, "rul_chan_send_pinned");
    fn_mut_t  f_ch_cl    = (fn_mut_t)dlsym(h, "rul_chan_closed_send_pinned");
    fn_mut_t  f_ch_try   = (fn_mut_t)dlsym(h, "rul_chan_trysend_pinned");
    fn_void_t f_ch_qok   = (fn_void_t)dlsym(h, "rul_chan_queue_no_leak");
    fn_void_t f_ch_qtrap = (fn_void_t)dlsym(h, "rul_chan_queue_trap72");
    fn_i64_t  f_argc     = (fn_i64_t)dlsym(h, "rul_sys_argc");
    fn_argv_t f_argv     = (fn_argv_t)dlsym(h, "rul_sys_argv");
    fn_i64_t  f_ind76    = (fn_i64_t)dlsym(h, "rul_trap_indirect76");
    CHECK(f_ep_ok && f_ep_trap && f_mv_pin && f_ch_pin && f_ch_cl && f_ch_try &&
          f_ch_qok && f_ch_qtrap && f_argc && f_argv && f_ind76, "dlsym safety exports");

    /* 1. VFD cleanup epilogue: host sentinel pipe FDs stay open AND guest epoll FDs are closed! */
    int host_pipe[2] = {-1, -1};
    CHECK(pipe(host_pipe) == 0, "create host sentinel pipe");
    int fds_before = count_open_fds();
    CHECK(fds_before > 0, "count_open_fds before");
    for (int i = 0; i < 20; i++) {
        rul_abi_result_t r = f_ep_ok();
        CHECK(r.status == RUL_ABI_OK && r.reserved == 0 && (int64_t)r.bits >= 3, "epoll ok");
        rul_abi_result_t t = f_ep_trap();
        CHECK(t.status == RUL_TRAP_INT_DIV_ERR && t.reserved == 0 && t.bits == 0, "epoll trap 72");
    }
    CHECK(fcntl(host_pipe[0], F_GETFD) >= 0, "host pipe[0] must NOT be closed by VFD epilogue");
    CHECK(fcntl(host_pipe[1], F_GETFD) >= 0, "host pipe[1] must NOT be closed by VFD epilogue");
    int fds_after = count_open_fds();
    CHECK(fds_after == fds_before, "guest epoll FDs must be closed (zero FD leak)");
    close(host_pipe[0]);
    close(host_pipe[1]);

    /* 2. Pinned caller-buffer guards on RegionMove and ChanKind::Region:
       Allocate a dedicated mmap page so any accidental SYS_munmap is caught by mincore AND value check. */
    long raw_pg = sysconf(_SC_PAGESIZE);
    size_t page_sz = (raw_pg > 0) ? (size_t)raw_pg : 4096U;
    void *caller_page = mmap(NULL, page_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    CHECK(caller_page != MAP_FAILED, "mmap caller_page");
    uint64_t *caller_words = (uint64_t *)caller_page;
    caller_words[0] = 0x1122334455667788ULL;
    caller_words[1] = 0xAABBCCDDEEFF0011ULL;
    rul_slice_mut_t pinned_s = { caller_page, 16 };
#ifdef __APPLE__
    char vec_byte = 0;
#else
    unsigned char vec_byte = 0;
#endif

    fn_mut_t pinned_probes[4] = { f_mv_pin, f_ch_pin, f_ch_cl, f_ch_try };
    for (int i = 0; i < 4; i++) {
        rul_abi_result_t r = pinned_probes[i](&pinned_s);
        CHECK(r.status == RUL_TRAP_REGION_OOM && r.reserved == 0 && r.bits == 0, "pinned probe must trap 74");
        CHECK(mincore(caller_page, page_sz, &vec_byte) == 0, "caller page must remain mapped after pinned trap");
        CHECK(caller_words[0] == 0x1122334455667788ULL && caller_words[1] == 0xAABBCCDDEEFF0011ULL,
              "caller page contents must remain untouched");
    }
    munmap(caller_page, page_sz);

    /* 3. Queued ChanKind::Region buffer draining: 100 normal + 100 trapped calls -> zero page leaks! */
    /* Warm up once so any lazy loader allocations settle before baseline measurement. */
    CHECK(f_ch_qok().status == RUL_ABI_OK, "warmup chan queue ok");
    CHECK(f_ch_qtrap().status == RUL_TRAP_INT_DIV_ERR, "warmup chan queue trap");
    long pages_before = read_statm_size_pages();
    CHECK(pages_before > 0, "read statm before");
    for (int i = 0; i < 100; i++) {
        rul_abi_result_t r = f_ch_qok();
        CHECK(r.status == RUL_ABI_OK && r.reserved == 0 && r.bits == 0, "chan queue ok");
        rul_abi_result_t t = f_ch_qtrap();
        CHECK(t.status == RUL_TRAP_INT_DIV_ERR && t.reserved == 0 && t.bits == 0, "chan queue trap");
    }
    long pages_after = read_statm_size_pages();
    CHECK(pages_after > 0, "read statm after");
    if (pages_after > pages_before + 8) {
        fprintf(stderr, "CHAN REGION LEAK: statm pages grew from %ld to %ld across 200 calls\n",
                pages_before, pages_after);
        return 3;
    }

    /* 4. SysArgc / SysArgv zero-argc isolation (no host stack leak or SIGSEGV). */
    rul_abi_result_t r_argc = f_argc(42);
    CHECK(r_argc.status == RUL_ABI_OK && r_argc.reserved == 0 && r_argc.bits == 0ULL, "SysArgc(42) == 0");

    uint8_t argv_buf[32];
    memset(argv_buf, 0x5A, sizeof(argv_buf));
    rul_slice_mut_t argv_s = { argv_buf, sizeof(argv_buf) };
    rul_abi_result_t r_argv = f_argv(&argv_s, 0, 16, (int64_t)0xdeadbeefLL);
    CHECK(r_argv.status == RUL_ABI_OK && r_argv.reserved == 0 && r_argv.bits == (uint64_t)(int64_t)-22,
          "SysArgv returns -EINVAL (-22) without SIGSEGV");
    CHECK(argv_buf[0] == 0x5A, "SysArgv leaves caller buffer untouched on -EINVAL");

    /* 5. CallIndirect OOB trap 76 (completing traps 70..=76). */
    rul_abi_result_t r_ind_ok = f_ind76(0);
    CHECK(r_ind_ok.status == RUL_ABI_OK && r_ind_ok.reserved == 0 && r_ind_ok.bits == 77ULL, "CallIndirect valid");
    rul_abi_result_t r_ind_oob = f_ind76(99);
    CHECK(r_ind_oob.status == RUL_TRAP_INDIRECT_CALL_OOB && r_ind_oob.reserved == 0 && r_ind_oob.bits == 0ULL,
          "CallIndirect OOB trap 76");

    dlclose(h);
    printf("SAFETY_REGRESSIONS_OK fds=%d->%d pages=%ld->%ld\n",
           fds_before, fds_after, pages_before, pages_after);
    return 0;
}
"#;
        fs::write(&safety_c, safety_src.as_bytes()).map_err(|e| format!("write safety_c: {e}"))?;

        let cc_safety = Command::new("cc")
            .arg("-O2")
            .arg("-Wall")
            .arg("-Wextra")
            .arg("-Werror")
            .arg("-I")
            .arg(tmp_dir)
            .arg(&safety_c)
            .arg("-o")
            .arg(&safety_bin)
            .arg("-ldl")
            .output()
            .map_err(|e| format!("invoke cc (safety): {e}"))?;
        if !cc_safety.status.success() {
            return Err(format!(
                "cc (safety) failed:\nstdout: {}\nstderr: {}",
                String::from_utf8_lossy(&cc_safety.stdout),
                String::from_utf8_lossy(&cc_safety.stderr)
            ));
        }
        let run_safety = Command::new(&safety_bin)
            .arg(&so_path)
            .output()
            .map_err(|e| format!("run host_safety: {e}"))?;
        if !run_safety.status.success() {
            return Err(format!(
                "host_safety failed (status {:?}):\nstdout: {}\nstderr: {}",
                run_safety.status.code(),
                String::from_utf8_lossy(&run_safety.stdout),
                String::from_utf8_lossy(&run_safety.stderr)
            ));
        }
    }
    Ok(())
}

#[test]
fn test_v11_rlfx_shared_lib_dlopen_traps_and_leaks() -> Result<(), String> {
    let program = build_comprehensive_shared_lib()?;
    let safety_prog = build_safety_regression_shared_lib()?;
    let tmp_dir = unique_tmp_dir("dlopen")?;
    let res = run_native_c_host_shared_lib_suite(&program, &tmp_dir)
        .and_then(|()| run_v11_shared_lib_safety_regressions(&safety_prog, &tmp_dir));
    let _ = fs::remove_dir_all(&tmp_dir);
    res?;

    // Also verify SysExit and TaskSpawn are rejected in shared-library AOT compilation.
    let sys_exit_prog = assemble_rul(
        r#"
cap STDIO
c_export 0 func=0 sym="bad_exit" params=void ret=i64
proof 1 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 2 rule=func_region_effect func=0 slot=none pre=owned post=owned
node $f0 = Func i64x1 a=0 b=0
node $z = ConstI64 i64x1 const_i64=0
node $ex = SysExit i64x1 a=$z b=0
node $e0 = End i64x1 a=$z b=1
output $f0
"#,
    )
    .map_err(|e| format!("assemble sys_exit: {e}"))?;
    assert!(matches!(
        compile_shared_lib_elf64_bytes_for_target(&sys_exit_prog, AotTarget::X86_64Linux),
        Err(AotError::UnsupportedGraph(_))
    ));
    assert!(matches!(
        compile_shared_lib_elf64_bytes_for_target(&sys_exit_prog, AotTarget::AArch64Linux),
        Err(AotError::UnsupportedGraph(_))
    ));

    Ok(())
}

#[test]
fn test_v11_rlfx_aarch64_et_dyn() -> Result<(), String> {
    let program = build_comprehensive_shared_lib()?;
    let (elf, report) =
        compile_shared_lib_elf64_bytes_for_target(&program, AotTarget::AArch64Linux)
            .map_err(|e| format!("compile AArch64 ET_DYN: {e}"))?;
    assert_eq!(report.target, AotTarget::AArch64Linux);
    assert!(
        report.simd_vectorized,
        "expected NEON columnar kernel vectorization"
    );

    // 1. Validate ELF64 header: ET_DYN (3), EM_AARCH64 (183), e_entry == 0, e_shnum == 7.
    assert_eq!(elf.get(0..4), Some(&[0x7F, b'E', b'L', b'F'][..]));
    assert_eq!(read_u16_le(&elf, 16)?, 3); // ET_DYN
    assert_eq!(read_u16_le(&elf, 18)?, 183); // EM_AARCH64
    assert_eq!(read_u64_le(&elf, 24)?, 0); // e_entry == 0
    let phoff = read_u64_le(&elf, 32)? as usize;
    let shoff = read_u64_le(&elf, 40)? as usize;
    let phentsize = read_u16_le(&elf, 54)? as usize;
    let phnum = read_u16_le(&elf, 56)? as usize;
    let shentsize = read_u16_le(&elf, 58)? as usize;
    let shnum = read_u16_le(&elf, 60)? as usize;
    assert_eq!(phentsize, 56);
    assert_eq!(shentsize, 64);
    assert_eq!(shnum, 7);

    // 2. Validate Phdrs: zero PT_INTERP, 64 KiB PT_LOAD congruence, PT_DYNAMIC, PT_GNU_STACK (RW).
    let mut pt_load_count = 0usize;
    let mut has_pt_dynamic = false;
    let mut has_pt_gnu_stack_rw = false;
    let mut text_vaddr = 0u64;
    let mut dyn_off = 0usize;
    let mut dyn_sz = 0usize;
    for i in 0..phnum {
        let off = phoff + i * phentsize;
        let p_type = read_u32_le(&elf, off)?;
        let p_flags = read_u32_le(&elf, off + 4)?;
        let p_offset = read_u64_le(&elf, off + 8)?;
        let p_vaddr = read_u64_le(&elf, off + 16)?;
        let p_filesz = read_u64_le(&elf, off + 32)?;
        let p_align = read_u64_le(&elf, off + 48)?;
        assert_ne!(p_type, 3, "ET_DYN shared library must not emit PT_INTERP");
        if p_type == 1 {
            pt_load_count += 1;
            assert_eq!(p_align, 0x1_0000, "AArch64 PT_LOAD p_align must be 64 KiB");
            assert_eq!(
                p_vaddr % 0x1_0000,
                p_offset % 0x1_0000,
                "AArch64 PT_LOAD p_vaddr must be congruent to p_offset mod 64 KiB"
            );
            if p_flags == 5 {
                text_vaddr = p_vaddr;
            }
        } else if p_type == 2 {
            has_pt_dynamic = true;
            dyn_off = p_offset as usize;
            dyn_sz = p_filesz as usize;
        } else if p_type == 0x6474_E551 {
            has_pt_gnu_stack_rw = p_flags == 6;
        }
    }
    assert!(pt_load_count >= 3);
    assert!(has_pt_dynamic);
    assert!(has_pt_gnu_stack_rw);
    assert!(text_vaddr > 0);

    // 3. Parse `.dynamic` to locate DT_HASH, DT_STRTAB, DT_SYMTAB and verify every exported symbol
    //    is resolvable through the SysV DT_HASH table!
    let mut hash_off = 0usize;
    let mut strtab_off = 0usize;
    let mut symtab_off = 0usize;
    let mut cursor = dyn_off;
    while cursor + 16 <= dyn_off + dyn_sz {
        let tag = read_u64_le(&elf, cursor)?;
        let val = read_u64_le(&elf, cursor + 8)?;
        cursor += 16;
        match tag {
            0 => break,
            4 => hash_off = val as usize,
            5 => strtab_off = val as usize,
            6 => symtab_off = val as usize,
            _ => {}
        }
    }
    assert!(hash_off > 0 && strtab_off > 0 && symtab_off > 0);
    let nbucket = read_u32_le(&elf, hash_off)? as usize;
    let nchain = read_u32_le(&elf, hash_off + 4)? as usize;
    assert!(nbucket >= 1);
    let export_meta = program
        .decode_export_meta()
        .map_err(|e| format!("decode export_meta: {e}"))?;
    for exp in &export_meta.exports {
        let h = elf_sysv_hash(exp.sym.as_bytes()) as usize;
        let mut sym_idx = read_u32_le(&elf, hash_off + 8 + (h % nbucket) * 4)? as usize;
        let mut found = false;
        let mut hops = 0usize;
        while sym_idx != 0 && hops < nchain {
            let soff = symtab_off + sym_idx * 24;
            let st_name = read_u32_le(&elf, soff)? as usize;
            let st_info = elf.get(soff + 4).copied().unwrap_or(0);
            let st_shndx = read_u16_le(&elf, soff + 6)?;
            let st_value = read_u64_le(&elf, soff + 8)?;
            let st_size = read_u64_le(&elf, soff + 16)?;
            let name = read_cstr(&elf, strtab_off + st_name)?;
            if name == exp.sym {
                assert_eq!(
                    st_info, 0x12,
                    "export {} must be STB_GLOBAL|STT_FUNC",
                    exp.sym
                );
                assert_eq!(st_shndx, 1, "export {} st_shndx must be 1 (.text)", exp.sym);
                assert!(st_value >= text_vaddr);
                assert!(st_size > 0);
                found = true;
                break;
            }
            sym_idx = read_u32_le(&elf, hash_off + 8 + (nbucket + sym_idx) * 4)? as usize;
            hops += 1;
        }
        assert!(found, "SysV DT_HASH lookup failed for export {}", exp.sym);
    }
    assert!(shoff + shnum * shentsize <= elf.len());

    // 4. External tool inspection (`readelf` & `llvm-objdump`) if installed on PATH.
    let tmp_dir = unique_tmp_dir("a64_et_dyn")?;
    let a64_so = tmp_dir.join("librul_a64_test.so");
    fs::write(&a64_so, &elf).map_err(|e| format!("write a64 so: {e}"))?;
    if let Ok(out) = Command::new("readelf")
        .args(["-h", "-l", "-d", "--dyn-syms"])
        .arg(&a64_so)
        .output()
    {
        if !out.status.success() {
            let _ = fs::remove_dir_all(&tmp_dir);
            return Err(format!(
                "readelf failed on AArch64 ET_DYN:\n{}",
                String::from_utf8_lossy(&out.stderr)
            ));
        }
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            stdout.contains("DYN (Shared object file)")
                || stdout.contains("DYN (Position-Independent")
        );
        assert!(stdout.contains("AArch64"));
        assert!(stdout.contains("rul_add_i64"));
        assert!(stdout.contains("rul_simd_scale_f64"));
    }
    if crate::fuzz_harness::require_llvm_objdump("v11_rlfx_aarch64_et_dyn")? {
        let out = Command::new("llvm-objdump")
            .args(["-d", "--triple=aarch64-unknown-linux-gnu"])
            .arg(&a64_so)
            .output()
            .map_err(|e| {
                let _ = fs::remove_dir_all(&tmp_dir);
                format!("invoke llvm-objdump on AArch64 ET_DYN: {e}")
            })?;
        if !out.status.success() {
            let _ = fs::remove_dir_all(&tmp_dir);
            return Err(format!(
                "llvm-objdump failed on AArch64 ET_DYN:\n{}",
                String::from_utf8_lossy(&out.stderr)
            ));
        }
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(stdout.contains("rul_add_i64"));
        assert!(
            !stdout.contains("<unknown>"),
            "AArch64 ET_DYN disassembly must contain zero unknown instructions"
        );
        assert!(
            stdout.contains("movk\tx0, #0xffff, lsl #16")
                || stdout.contains("movk x0, #0xffff, lsl #16")
                || stdout.contains("lsl #16"),
            "AArch64 early-error status materialization must set upper halfword via lsl #16"
        );
    }

    // 4b. Compile the safety-regression library (VFD cleanup, RegionMove/ChanKind::Region pinned
    //     guards, queued-region channel draining, SysArgc/SysArgv zero-argc isolation, CallIndirect 76)
    //     to AArch64 ET_DYN and inspect its disassembly!
    let safety_prog = build_safety_regression_shared_lib()?;
    let (a64_safety_elf, _) =
        compile_shared_lib_elf64_bytes_for_target(&safety_prog, AotTarget::AArch64Linux)
            .map_err(|e| format!("compile AArch64 safety ET_DYN: {e}"))?;
    let a64_safety_so = tmp_dir.join("librul_a64_safety.so");
    fs::write(&a64_safety_so, &a64_safety_elf).map_err(|e| format!("write a64 safety so: {e}"))?;
    if crate::fuzz_harness::require_llvm_objdump("v11_rlfx_aarch64_safety_et_dyn")? {
        let out = Command::new("llvm-objdump")
            .args(["-d", "--triple=aarch64-unknown-linux-gnu"])
            .arg(&a64_safety_so)
            .output()
            .map_err(|e| {
                let _ = fs::remove_dir_all(&tmp_dir);
                format!("invoke llvm-objdump on AArch64 safety ET_DYN: {e}")
            })?;
        if !out.status.success() {
            let _ = fs::remove_dir_all(&tmp_dir);
            return Err(format!(
                "llvm-objdump failed on AArch64 safety ET_DYN:\n{}",
                String::from_utf8_lossy(&out.stderr)
            ));
        }
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            !stdout.contains("<unknown>"),
            "AArch64 safety ET_DYN disassembly must contain zero unknown instructions"
        );
        // VFD cleanup must read tag_flags at [x21, #0x4] and os_fd via ldrsw x0, [x21].
        assert!(
            stdout.contains("ldr\tw9, [x21, #0x4]") || stdout.contains("ldr w9, [x21, #0x4]"),
            "AArch64 VFD cleanup must load tag_flags from [x21, #4]"
        );
        assert!(
            stdout.contains("ldrsw\tx0, [x21]") || stdout.contains("ldrsw x0, [x21]"),
            "AArch64 VFD cleanup must load os_fd from [x21, #0]"
        );
        // Export stubs must point SC_INIT_RSP_OFF at SC_SHARED_ZERO_ARGC_OFF (#0xe28 = 3624).
        assert!(
            stdout.contains("#0xe28") || stdout.contains("#3624"),
            "AArch64 export stub must initialize SC_INIT_RSP_OFF to SC_SHARED_ZERO_ARGC_OFF (3624)"
        );
    }

    // 5. Execute natively on Linux AArch64 hosts (e.g., `ubuntu-24.04-arm` CI!).
    if cfg!(all(target_os = "linux", target_arch = "aarch64")) {
        let res = run_native_c_host_shared_lib_suite(&program, &tmp_dir)
            .and_then(|()| run_v11_shared_lib_safety_regressions(&safety_prog, &tmp_dir));
        let _ = fs::remove_dir_all(&tmp_dir);
        res?;
    } else {
        let _ = fs::remove_dir_all(&tmp_dir);
    }

    Ok(())
}

/// Builds a pure `CAP_NONE` (zero `DT_NEEDED`) multi-export shared library containing:
/// - `rul_cap_none_scale_sum(buf_ro(0), buf_mut(1), factor)` (caller-pinned buffers, hot-path bench),
/// - `rul_cap_none_plain_sum(n)` (allocates unpinned `Plain` region slot 2, fills, sums, returns),
/// - `rul_cap_none_add(a, b)` (scalar-only export with `pinned_mask == 0`, checks zero stale-region bleed),
/// - `rul_cap_none_trap72(a, b)` (div-by-zero trap 72),
/// - `rul_cap_none_trap74(buf_mut(1))` (pinned `RegionGrow` trap 74).
fn build_pure_cap_none_shared_lib() -> Result<RulProgram, String> {
    let rul = r#"
cap 0x0

c_export 0 func=0 sym="rul_cap_none_scale_sum" params=buf_ro(0),buf_mut(1),i64 ret=i64
c_export 1 func=1 sym="rul_cap_none_plain_sum" params=i64 ret=i64
c_export 2 func=2 sym="rul_cap_none_add" params=i64,i64 ret=i64
c_export 3 func=3 sym="rul_cap_none_trap72" params=i64,i64 ret=i64
c_export 4 func=4 sym="rul_cap_none_trap74" params=buf_mut(1) ret=i64

proof 1 rule=loop_bound target=0 lo=0 hi=1024 witness=0
proof 2 rule=region_decl target=0 lo=0 hi=1024 witness=i64:plain
proof 3 rule=region_decl target=1 lo=0 hi=1024 witness=i64:plain
proof 4 rule=region_decl target=2 lo=0 hi=1024 witness=i64:plain

proof 5 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 6 rule=func_sig target=1 lo=1 hi=i64 witness=i64
proof 7 rule=func_sig target=2 lo=2 hi=i64,i64 witness=i64
proof 8 rule=func_sig target=3 lo=2 hi=i64,i64 witness=i64
proof 9 rule=func_sig target=4 lo=0 hi=0 witness=i64

proof 10 rule=func_region_effect func=0 slot=0 pre=leased post=leased
proof 11 rule=func_region_effect func=0 slot=1 pre=owned post=owned
proof 12 rule=func_region_effect func=1 slot=2 pre=moved post=moved
proof 13 rule=func_region_effect func=2 slot=none pre=owned post=owned
proof 14 rule=func_region_effect func=3 slot=none pre=owned post=owned
proof 15 rule=func_region_effect func=4 slot=1 pre=owned post=owned

# func 0: rul_cap_none_scale_sum(buf_ro(0), buf_mut(1), factor)
node $f0 = Func i64x1 a=0 b=0
node $f0_fac = LocalGet i64x1 a=0 b=0
node $f0_lsrc = RegionLen i64x1 a=0 b=0
node $f0_ldst = RegionLen i64x1 a=1 b=0
node $f0_sn0 = LocalSet i64x1 a=3 b=$f0_ldst
node $f0_cmp = CmpLt maskx1 a=$f0_lsrc b=$f0_ldst
node $f0_if = If i64x1 a=$f0_cmp b=0
node $f0_sn1 = LocalSet i64x1 a=3 b=$f0_lsrc
node $f0_eif = End i64x1 a=0 b=0
node $f0_n = LocalGet i64x1 a=3 b=0
node $f0_z = ConstI64 i64x1 const_i64=0
node $f0_one = ConstI64 i64x1 const_i64=1
node $f0_si = LocalSet i64x1 a=1 b=$f0_z
node $f0_sa = LocalSet i64x1 a=2 b=$f0_z
node $f0_blk = Block i64x1 a=0 b=0
node $f0_lp = Loop i64x1 proof=1 a=0 b=0
node $f0_i = LocalGet i64x1 a=1 b=0
node $f0_lt = CmpLt maskx1 a=$f0_i b=$f0_n
node $f0_done = MaskNot maskx1 a=$f0_lt b=0
node $f0_brk = BrIf i64x1 a=$f0_done b=1
node $f0_x = RegionLoad i64x1 a=0 b=$f0_i
node $f0_y = Mul i64x1 a=$f0_x b=$f0_fac
node $f0_st = RegionStore i64x1 a=1 b=$f0_i c=$f0_y
node $f0_acc = LocalGet i64x1 a=2 b=0
node $f0_nacc = Add i64x1 a=$f0_acc b=$f0_y
node $f0_sacc = LocalSet i64x1 a=2 b=$f0_nacc
node $f0_ni = Add i64x1 a=$f0_i b=$f0_one
node $f0_si2 = LocalSet i64x1 a=1 b=$f0_ni
node $f0_cont = Br i64x1 a=0 b=0
node $f0_el = End i64x1 a=0 b=0
node $f0_eb = End i64x1 a=0 b=0
node $f0_ret = LocalGet i64x1 a=2 b=0
node $f0_end = End i64x1 a=$f0_ret b=1

# func 1: rul_cap_none_plain_sum(n) -> allocates unpinned Plain region(2), fills i+1, sums, drops
node $f1 = Func i64x1 a=1 b=0
node $f1_n = LocalGet i64x1 a=0 b=0
node $f1_rn = RegionNew i64x1 a=2 b=$f1_n
node $f1_z = ConstI64 i64x1 const_i64=0
node $f1_one = ConstI64 i64x1 const_i64=1
node $f1_si = LocalSet i64x1 a=1 b=$f1_z
node $f1_sa = LocalSet i64x1 a=2 b=$f1_z
node $f1_blk = Block i64x1 a=0 b=0
node $f1_lp = Loop i64x1 proof=1 a=0 b=0
node $f1_i = LocalGet i64x1 a=1 b=0
node $f1_lt = CmpLt maskx1 a=$f1_i b=$f1_n
node $f1_done = MaskNot maskx1 a=$f1_lt b=0
node $f1_brk = BrIf i64x1 a=$f1_done b=1
node $f1_v = Add i64x1 a=$f1_i b=$f1_one
node $f1_st = RegionStore i64x1 a=2 b=$f1_i c=$f1_v
node $f1_ld = RegionLoad i64x1 a=2 b=$f1_i
node $f1_acc = LocalGet i64x1 a=2 b=0
node $f1_nacc = Add i64x1 a=$f1_acc b=$f1_ld
node $f1_sacc = LocalSet i64x1 a=2 b=$f1_nacc
node $f1_ni = Add i64x1 a=$f1_i b=$f1_one
node $f1_si2 = LocalSet i64x1 a=1 b=$f1_ni
node $f1_cont = Br i64x1 a=0 b=0
node $f1_el = End i64x1 a=0 b=0
node $f1_eb = End i64x1 a=0 b=0
node $f1_dr = RegionDrop i64x1 a=2 b=0
node $f1_ret = LocalGet i64x1 a=2 b=0
node $f1_end = End i64x1 a=$f1_ret b=1

# func 2: rul_cap_none_add(a, b) -> a + b
node $f2 = Func i64x1 a=2 b=0
node $f2_a = LocalGet i64x1 a=0 b=0
node $f2_b = LocalGet i64x1 a=1 b=0
node $f2_s = Add i64x1 a=$f2_a b=$f2_b
node $f2_end = End i64x1 a=$f2_s b=1

# func 3: rul_cap_none_trap72(a, b) -> a / b (traps 72 on b == 0)
node $f3 = Func i64x1 a=3 b=0
node $f3_a = LocalGet i64x1 a=0 b=0
node $f3_b = LocalGet i64x1 a=1 b=0
node $f3_q = Div i64x1 a=$f3_a b=$f3_b
node $f3_end = End i64x1 a=$f3_q b=1

# func 4: rul_cap_none_trap74(buf_mut(1)) -> RegionGrow on caller-pinned buffer (traps 74)
node $f4 = Func i64x1 a=4 b=0
node $f4_one = ConstI64 i64x1 const_i64=1
node $f4_g = RegionGrow i64x1 a=1 b=$f4_one
node $f4_end = End i64x1 a=$f4_g b=1

output $f2
"#;
    let prog = assemble_rul(rul).map_err(|e| format!("assemble pure cap_none lib: {e}"))?;
    verify_shared_library(&prog).map_err(|e| format!("verify pure cap_none lib: {e}"))?;
    Ok(prog)
}

/// Builds a `CAP_FFI` shared library whose export sleeps briefly via `libc.so.6` `usleep` while
/// holding an active `(meta, guarded_stack)` context and writes a caller buffer, enabling
/// deterministic `> 64` simultaneous active-call pool overflow tests.
fn build_overflow_sleep_shared_lib() -> Result<RulProgram, String> {
    let rul = r#"
cap FFI

ffi 0 lib="libc.so.6" sym="usleep" params=i64 ret=i64

c_export 0 func=0 sym="rul_hold_and_write" params=buf_mut(0),i64,i64 ret=i64

proof 1 rule=region_decl target=0 lo=1 hi=64 witness=i64:plain
proof 2 rule=func_sig target=0 lo=2 hi=i64,i64 witness=i64
proof 3 rule=func_region_effect func=0 slot=0 pre=owned post=owned

# func 0: rul_hold_and_write(buf_mut(0), usec, val) -> usleep(usec), buf[0] = val * 3 + 7, returns buf[0]
node $f0 = Func i64x1 a=0 b=0
node $f0_us = LocalGet i64x1 a=0 b=0
node $f0_val = LocalGet i64x1 a=1 b=0
node $f0_sl = FfiCall i64x1 a=0 b=$f0_us c=none d=none
node $f0_three = ConstI64 i64x1 const_i64=3
node $f0_seven = ConstI64 i64x1 const_i64=7
node $f0_z = ConstI64 i64x1 const_i64=0
node $f0_p = Mul i64x1 a=$f0_val b=$f0_three
node $f0_r = Add i64x1 a=$f0_p b=$f0_seven
node $f0_st = RegionStore i64x1 a=0 b=$f0_z c=$f0_r
node $f0_ld = RegionLoad i64x1 a=0 b=$f0_z
node $f0_end = End i64x1 a=$f0_ld b=1

output $f0
"#;
    let prog = assemble_rul(rul).map_err(|e| format!("assemble overflow sleep lib: {e}"))?;
    verify_shared_library(&prog).map_err(|e| format!("verify overflow sleep lib: {e}"))?;
    Ok(prog)
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "AC-1 dlopen/dlclose hot-swap zero-VMA-leak integration harness across CAP_NONE and CAP_FFI|CAP_DIVERGE shared libraries"
)]
fn test_rlfx_shared_lib_context_pool_dlclose_zero_vma_leak() -> Result<(), String> {
    let cap_none_prog = build_pure_cap_none_shared_lib()?;
    let rich_prog = build_comprehensive_shared_lib()?;

    // Verify Tier 0 reference parity for the pure CAP_NONE exports first.
    let src_bytes: Vec<u8> = [3_i64, 5, 7, 11]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let mut dst_bytes = vec![0u8; 32];
    let t0_scale = execute_tier0_export_call(
        &cap_none_prog,
        "rul_cap_none_scale_sum",
        &mut [
            Tier0ExportArg::BufRo(&src_bytes),
            Tier0ExportArg::BufMut(&mut dst_bytes),
            Tier0ExportArg::I64(10),
        ],
    )
    .map_err(|e| format!("tier0 cap_none scale: {e}"))?;
    assert_eq!(t0_scale.status, RUL_ABI_OK);
    assert_eq!(t0_scale.bits, 260);
    let t0_plain = execute_tier0_export_call(
        &cap_none_prog,
        "rul_cap_none_plain_sum",
        &mut [Tier0ExportArg::I64(10)],
    )
    .map_err(|e| format!("tier0 cap_none plain: {e}"))?;
    assert_eq!(t0_plain.status, RUL_ABI_OK);
    assert_eq!(t0_plain.bits, 55);
    let (host_rich_bytes, _) =
        compile_shared_lib_elf64_bytes_for_target(&rich_prog, AotTarget::host())
            .map_err(|e| format!("compile host rich shared lib: {e}"))?;
    assert!(!host_rich_bytes.is_empty());

    #[cfg(target_os = "linux")]
    {
        let tmp_dir = unique_tmp_dir("ctx_pool_dlclose")?;
        let cap_none_so = tmp_dir.join("libcap_none_pool.so");
        let rich_so = tmp_dir.join("librich_pool.so");
        let _ =
            compile_shared_lib_elf64_for_target(&cap_none_prog, &cap_none_so, AotTarget::host())
                .map_err(|e| format!("compile cap_none so: {e}"))?;
        let _ = compile_shared_lib_elf64_for_target(&rich_prog, &rich_so, AotTarget::host())
            .map_err(|e| format!("compile rich so: {e}"))?;
        let cap_none_hdr = tmp_dir.join("cap_none_pool.h");
        let hdr_src = generate_c_header(&cap_none_prog).map_err(|e| format!("gen hdr: {e}"))?;
        fs::write(&cap_none_hdr, hdr_src.as_bytes()).map_err(|e| format!("write hdr: {e}"))?;

        let host_c = tmp_dir.join("host_dlclose.c");
        let host_bin = tmp_dir.join("host_dlclose");
        let host_src = r#"
#define _GNU_SOURCE
#include <dlfcn.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include "cap_none_pool.h"

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "DLCLOSE_LEAK FAIL: %s (line %d)\n", (msg), __LINE__); \
        return 1; \
    } \
} while (0)

typedef struct {
    int total_maps;
    int anon_maps;
    int guarded_8m_stacks;
} maps_stats_t;

static maps_stats_t read_maps_stats(void) {
    maps_stats_t st = {0, 0, 0};
    struct rlimit rl = {0, 0};
    unsigned long long rlim_stack = 0;
    if (getrlimit(RLIMIT_STACK, &rl) == 0 && rl.rlim_cur != RLIM_INFINITY) {
        rlim_stack = (unsigned long long)rl.rlim_cur;
    }
    FILE *f = fopen("/proc/self/maps", "r");
    if (!f) return st;
    char line[512];
    int prev_is_4k_guard = 0;
    unsigned long long prev_hi = 0;
    while (fgets(line, sizeof(line), f)) {
        st.total_maps++;
        unsigned long long lo = 0, hi = 0;
        char perms[8] = {0};
        unsigned long long off = 0;
        unsigned dev_maj = 0, dev_min = 0;
        unsigned long long inode = 0;
        int n = sscanf(line, "%llx-%llx %7s %llx %x:%x %llu",
                       &lo, &hi, perms, &off, &dev_maj, &dev_min, &inode);
        if (n == 7 && inode == 0 && strchr(line, '/') == NULL && strchr(line, '[') == NULL) {
            st.anon_maps++;
            unsigned long long len = hi - lo;
            /* Private guarded execution stack has an intact 4 KiB ---p guard page directly below
             * its 8 MiB (8388608 B) rw-p body. On Linux 6.13+ / glibc 2.41+ (MADV_GUARD_INSTALL +
             * MADV_NOHUGEPAGE on pthread stacks), the kernel may merge our rw-p nh stack top with
             * an adjacent glibc rw-p gu nh pthread stack above it, yielding a single rw-p VMA
             * >= 8388608 B directly above our 4 KiB ---p guard VMA. */
            int is_nondefault_pthread_stack =
                (rlim_stack > 8388608ULL && len == rlim_stack - 4096ULL);
            if (prev_is_4k_guard && lo == prev_hi &&
                perms[0] == 'r' && perms[1] == 'w' &&
                len >= 8388608ULL && !is_nondefault_pthread_stack) {
                st.guarded_8m_stacks++;
            }
            prev_is_4k_guard =
                (len == 4096ULL && perms[0] == '-' && perms[1] == '-' && perms[2] == '-');
            prev_hi = hi;
        } else {
            prev_is_4k_guard = 0;
            prev_hi = 0;
        }
    }
    fclose(f);
    return st;
}

typedef rul_abi_result_t (*fn_scale_t)(const rul_slice_t *, rul_slice_mut_t *, int64_t);
typedef rul_abi_result_t (*fn_i64_1_t)(int64_t);
typedef rul_abi_result_t (*fn_i64_2_t)(int64_t, int64_t);
typedef rul_abi_result_t (*fn_mut_t)(rul_slice_mut_t *);
typedef rul_abi_result_t (*fn_f64_1_t)(double);
typedef rul_abi_result_t (*fn_vec_t)(const rul_slice_t *, int64_t);

typedef struct {
    int tid;
    int mode; /* 0 = cap_none, 1 = rich */
    fn_scale_t f_scale;
    fn_i64_1_t f_plain;
    fn_i64_2_t f_add;
    fn_i64_2_t f_t72;
    fn_mut_t f_t74;
    fn_f64_1_t f_sin;
    fn_f64_1_t f_t70a;
    fn_i64_1_t f_t75;
    fn_vec_t f_vec;
    pthread_barrier_t *bar;
    int err;
} worker_ctx_t;

static void *worker_fn(void *arg) {
    worker_ctx_t *w = (worker_ctx_t *)arg;
    int64_t src[4] = {3, 5, 7, 11};
    int64_t dst[4] = {0, 0, 0, 0};
    rul_slice_t ro = { src, sizeof(src) };
    rul_slice_mut_t mut = { dst, sizeof(dst) };
    pthread_barrier_wait(w->bar);
    for (int i = 0; i < 64; i++) {
        if (w->mode == 0) {
            rul_abi_result_t r = w->f_scale(&ro, &mut, 10);
            if (r.status != RUL_ABI_OK || r.reserved != 0 || r.bits != 260ULL) { w->err = 1; return NULL; }
            r = w->f_plain(10);
            if (r.status != RUL_ABI_OK || r.reserved != 0 || r.bits != 55ULL) { w->err = 2; return NULL; }
            r = w->f_add(w->tid, i);
            if (r.status != RUL_ABI_OK || r.reserved != 0 || r.bits != (uint64_t)(w->tid + i)) { w->err = 3; return NULL; }
            if ((i & 7) == 0) {
                r = w->f_t72(42, 0);
                if (r.status != RUL_TRAP_INT_DIV_ERR || r.reserved != 0 || r.bits != 0ULL) { w->err = 4; return NULL; }
                r = w->f_t74(&mut);
                if (r.status != RUL_TRAP_REGION_OOM || r.reserved != 0 || r.bits != 0ULL) { w->err = 5; return NULL; }
            }
        } else {
            rul_abi_result_t r = w->f_scale(&ro, &mut, 10);
            if (r.status != RUL_ABI_OK || r.reserved != 0 || r.bits != 260ULL) { w->err = 11; return NULL; }
            r = w->f_vec(&ro, i & 7);
            if (r.status != RUL_ABI_OK || r.reserved != 0 || r.bits != (uint64_t)(26 + 4 * (i & 7))) { w->err = 12; return NULL; }
            r = w->f_sin(0.5);
            if (r.status != RUL_ABI_OK || r.reserved != 0) { w->err = 13; return NULL; }
            r = w->f_add(w->tid, i);
            if (r.status != RUL_ABI_OK || r.reserved != 0 || r.bits != (uint64_t)(w->tid + i)) { w->err = 14; return NULL; }
            if ((i & 7) == 0) {
                r = w->f_t70a(NAN);
                if (r.status != RUL_TRAP_CONTRACT_FAILED || r.reserved != 0 || r.bits != 0ULL) { w->err = 15; return NULL; }
                r = w->f_t72(99, 0);
                if (r.status != RUL_TRAP_INT_DIV_ERR || r.reserved != 0 || r.bits != 0ULL) { w->err = 16; return NULL; }
                r = w->f_t74(&mut);
                if (r.status != RUL_TRAP_REGION_OOM || r.reserved != 0 || r.bits != 0ULL) { w->err = 17; return NULL; }
                r = w->f_t75(4500);
                if (r.status != RUL_TRAP_STACK_OVERFLOW || r.reserved != 0 || r.bits != 0ULL) { w->err = 18; return NULL; }
            }
        }
    }
    return NULL;
}

static int run_hotswap_cycles(const char *so_path, int mode) {
    /* Warm up once so any glibc/dlopen/pthread internal arenas settle before measuring baseline. */
    {
        void *hw = dlopen(so_path, RTLD_NOW | RTLD_LOCAL);
        CHECK(hw != NULL, "warmup dlopen");
        fn_i64_2_t f_add = (fn_i64_2_t)dlsym(hw, mode == 0 ? "rul_cap_none_add" : "rul_add_i64");
        CHECK(f_add != NULL, "warmup dlsym");
        rul_abi_result_t r = f_add(1, 2);
        CHECK(r.status == RUL_ABI_OK && r.bits == 3ULL, "warmup call");
        CHECK(dlclose(hw) == 0, "warmup dlclose");
    }

    maps_stats_t base = read_maps_stats();
    CHECK(base.total_maps > 0, "read baseline maps");

    for (int cycle = 0; cycle < 5; cycle++) {
        void *h = dlopen(so_path, RTLD_NOW | RTLD_LOCAL);
        CHECK(h != NULL, "cycle dlopen");

        pthread_t threads[8];
        worker_ctx_t ctxs[8];
        pthread_barrier_t bar;
        CHECK(pthread_barrier_init(&bar, NULL, 8) == 0, "barrier init");

        for (int t = 0; t < 8; t++) {
            memset(&ctxs[t], 0, sizeof(ctxs[t]));
            ctxs[t].tid = t;
            ctxs[t].mode = mode;
            ctxs[t].bar = &bar;
            if (mode == 0) {
                ctxs[t].f_scale = (fn_scale_t)dlsym(h, "rul_cap_none_scale_sum");
                ctxs[t].f_plain = (fn_i64_1_t)dlsym(h, "rul_cap_none_plain_sum");
                ctxs[t].f_add = (fn_i64_2_t)dlsym(h, "rul_cap_none_add");
                ctxs[t].f_t72 = (fn_i64_2_t)dlsym(h, "rul_cap_none_trap72");
                ctxs[t].f_t74 = (fn_mut_t)dlsym(h, "rul_cap_none_trap74");
                CHECK(ctxs[t].f_scale && ctxs[t].f_plain && ctxs[t].f_add && ctxs[t].f_t72 && ctxs[t].f_t74,
                      "dlsym cap_none exports");
            } else {
                ctxs[t].f_scale = (fn_scale_t)dlsym(h, "rul_scale_copy_i64");
                ctxs[t].f_vec = (fn_vec_t)dlsym(h, "rul_vec_roundtrip");
                ctxs[t].f_sin = (fn_f64_1_t)dlsym(h, "rul_ffi_sin");
                ctxs[t].f_add = (fn_i64_2_t)dlsym(h, "rul_add_i64");
                ctxs[t].f_t70a = (fn_f64_1_t)dlsym(h, "rul_trap_assert70");
                ctxs[t].f_t72 = (fn_i64_2_t)dlsym(h, "rul_trap_div72");
                ctxs[t].f_t74 = (fn_mut_t)dlsym(h, "rul_trap_grow74");
                ctxs[t].f_t75 = (fn_i64_1_t)dlsym(h, "rul_trap_recurse75");
                CHECK(ctxs[t].f_scale && ctxs[t].f_vec && ctxs[t].f_sin && ctxs[t].f_add &&
                      ctxs[t].f_t70a && ctxs[t].f_t72 && ctxs[t].f_t74 && ctxs[t].f_t75,
                      "dlsym rich exports");
            }
            CHECK(pthread_create(&threads[t], NULL, worker_fn, &ctxs[t]) == 0, "pthread_create");
        }
        for (int t = 0; t < 8; t++) {
            CHECK(pthread_join(threads[t], NULL) == 0, "pthread_join");
            CHECK(ctxs[t].err == 0, "worker returned zero error");
        }
        pthread_barrier_destroy(&bar);

        /* While loaded, pooled guarded stacks MUST actually be cached in memory! */
        maps_stats_t during = read_maps_stats();
        CHECK(during.guarded_8m_stacks > base.guarded_8m_stacks,
              "context pool must retain cached 8 MiB guarded stacks while library is loaded");

        /* Unload via dlclose: DT_FINI must reclaim 100% of pooled stacks and meta buffers! */
        CHECK(dlclose(h) == 0, "cycle dlclose");
        maps_stats_t after = read_maps_stats();
        if (after.guarded_8m_stacks != base.guarded_8m_stacks) {
            fprintf(stderr, "STACK VMA LEAK mode=%d cycle=%d: 8M stacks %d -> %d\n",
                    mode, cycle, base.guarded_8m_stacks, after.guarded_8m_stacks);
            return 2;
        }
        if (after.anon_maps > base.anon_maps + 4) {
            fprintf(stderr, "ANON VMA LEAK mode=%d cycle=%d: anon maps %d -> %d\n",
                    mode, cycle, base.anon_maps, after.anon_maps);
            return 3;
        }
    }
    maps_stats_t end = read_maps_stats();
    printf("HOTSWAP_OK mode=%d base_8m=%d end_8m=%d base_anon=%d end_anon=%d\n",
           mode, base.guarded_8m_stacks, end.guarded_8m_stacks, base.anon_maps, end.anon_maps);
    return 0;
}

int main(int argc, char **argv) {
    CHECK(argc == 3, "expected cap_none.so and rich.so paths");
    if (run_hotswap_cycles(argv[1], 0) != 0) return 10;
    if (run_hotswap_cycles(argv[2], 1) != 0) return 11;
    return 0;
}
"#;
        fs::write(&host_c, host_src.as_bytes()).map_err(|e| format!("write host_c: {e}"))?;
        let cc_out = Command::new("cc")
            .args(["-O2", "-Wall", "-Wextra", "-Werror", "-pthread", "-I"])
            .arg(&tmp_dir)
            .arg(&host_c)
            .arg("-o")
            .arg(&host_bin)
            .args(["-ldl", "-lm"])
            .output()
            .map_err(|e| format!("cc host_dlclose: {e}"))?;
        if !cc_out.status.success() {
            let _ = fs::remove_dir_all(&tmp_dir);
            return Err(format!(
                "cc host_dlclose failed:\n{}",
                String::from_utf8_lossy(&cc_out.stderr)
            ));
        }
        let run_out = Command::new(&host_bin)
            .arg(&cap_none_so)
            .arg(&rich_so)
            .output()
            .map_err(|e| format!("run host_dlclose: {e}"))?;
        let _ = fs::remove_dir_all(&tmp_dir);
        if !run_out.status.success() {
            return Err(format!(
                "host_dlclose failed (status {:?}):\nstdout: {}\nstderr: {}",
                run_out.status.code(),
                String::from_utf8_lossy(&run_out.stdout),
                String::from_utf8_lossy(&run_out.stderr)
            ));
        }
    }

    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "AC-2 16-thread throughput scaling, zero steady-state VMA churn, multi-export isolation, and >64 active-call overflow harness"
)]
fn test_rlfx_shared_lib_context_pool_multithread_scaling_and_overflow() -> Result<(), String> {
    let cap_none_prog = build_pure_cap_none_shared_lib()?;
    let rich_prog = build_comprehensive_shared_lib()?;
    let overflow_prog = build_overflow_sleep_shared_lib()?;

    // Verify Tier 0 oracle matches `rul_ffi_sin(1.0)` bit-for-bit.
    let t0_sin =
        execute_tier0_export_call(&rich_prog, "rul_ffi_sin", &mut [Tier0ExportArg::F64(1.0)])
            .map_err(|e| format!("tier0 rul_ffi_sin: {e}"))?;
    assert_eq!(t0_sin.status, RUL_ABI_OK);
    let expected_sin_bits = t0_sin.bits;
    assert_ne!(expected_sin_bits, 0);
    for target in [
        AotTarget::X86_64Linux,
        AotTarget::AArch64Linux,
        AotTarget::AArch64Macos,
        AotTarget::X86_64Windows,
    ] {
        for (label, prog) in [("cap_none", &cap_none_prog), ("overflow", &overflow_prog)] {
            let (bytes, _) = compile_shared_lib_elf64_bytes_for_target(prog, target)
                .map_err(|e| format!("compile {label} shared lib for {}: {e}", target.as_str()))?;
            assert!(!bytes.is_empty());
        }
    }

    #[cfg(target_os = "linux")]
    {
        let tmp_dir = unique_tmp_dir("ctx_pool_mt")?;
        let cap_none_so = tmp_dir.join("libcap_none_mt.so");
        let rich_so = tmp_dir.join("librich_mt.so");
        let overflow_so = tmp_dir.join("liboverflow_mt.so");
        let _ =
            compile_shared_lib_elf64_for_target(&cap_none_prog, &cap_none_so, AotTarget::host())
                .map_err(|e| format!("compile cap_none so: {e}"))?;
        let _ = compile_shared_lib_elf64_for_target(&rich_prog, &rich_so, AotTarget::host())
            .map_err(|e| format!("compile rich so: {e}"))?;
        let _ =
            compile_shared_lib_elf64_for_target(&overflow_prog, &overflow_so, AotTarget::host())
                .map_err(|e| format!("compile overflow so: {e}"))?;
        let cap_none_hdr = tmp_dir.join("cap_none_mt.h");
        let hdr_src = generate_c_header(&cap_none_prog).map_err(|e| format!("gen hdr: {e}"))?;
        fs::write(&cap_none_hdr, hdr_src.as_bytes()).map_err(|e| format!("write hdr: {e}"))?;

        let host_c = tmp_dir.join("host_mt.c");
        let host_bin = tmp_dir.join("host_mt");
        let host_src = format!(
            r#"
#define _GNU_SOURCE
#include <dlfcn.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>
#include "cap_none_mt.h"

#define CHECK(cond, msg) do {{ \
    if (!(cond)) {{ \
        fprintf(stderr, "MT_POOL FAIL: %s (line %d)\n", (msg), __LINE__); \
        return 1; \
    }} \
}} while (0)

static double now_sec(void) {{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}}

static int count_8m_stacks(void) {{
    struct rlimit rl = {{0, 0}};
    unsigned long long rlim_stack = 0;
    if (getrlimit(RLIMIT_STACK, &rl) == 0 && rl.rlim_cur != RLIM_INFINITY) {{
        rlim_stack = (unsigned long long)rl.rlim_cur;
    }}
    FILE *f = fopen("/proc/self/maps", "r");
    if (!f) return -1;
    int stacks = 0;
    char line[512];
    int prev_is_4k_guard = 0;
    unsigned long long prev_hi = 0;
    while (fgets(line, sizeof(line), f)) {{
        unsigned long long lo = 0, hi = 0;
        char perms[8] = {{0}};
        unsigned long long off = 0;
        unsigned dev_maj = 0, dev_min = 0;
        unsigned long long inode = 0;
        if (sscanf(line, "%llx-%llx %7s %llx %x:%x %llu",
                   &lo, &hi, perms, &off, &dev_maj, &dev_min, &inode) == 7 &&
            inode == 0 && strchr(line, '/') == NULL && strchr(line, '[') == NULL) {{
            unsigned long long len = hi - lo;
            int is_nondefault_pthread_stack =
                (rlim_stack > 8388608ULL && len == rlim_stack - 4096ULL);
            if (prev_is_4k_guard && lo == prev_hi &&
                perms[0] == 'r' && perms[1] == 'w' &&
                len >= 8388608ULL && !is_nondefault_pthread_stack) {{
                stacks++;
            }}
            prev_is_4k_guard =
                (len == 4096ULL && perms[0] == '-' && perms[1] == '-' && perms[2] == '-');
            prev_hi = hi;
        }} else {{
            prev_is_4k_guard = 0;
            prev_hi = 0;
        }}
    }}
    fclose(f);
    return stacks;
}}

static int count_total_maps(void) {{
    FILE *f = fopen("/proc/self/maps", "r");
    if (!f) return -1;
    int lines = 0;
    char buf[512];
    while (fgets(buf, sizeof(buf), f)) lines++;
    fclose(f);
    return lines;
}}

typedef rul_abi_result_t (*fn_scale_t)(const rul_slice_t *, rul_slice_mut_t *, int64_t);
typedef rul_abi_result_t (*fn_sin_t)(double);
typedef rul_abi_result_t (*fn_add_t)(int64_t, int64_t);
typedef rul_abi_result_t (*fn_vec_t)(const rul_slice_t *, int64_t);
typedef rul_abi_result_t (*fn_t70_t)(double);
typedef rul_abi_result_t (*fn_t71_t)(const rul_slice_t *, int64_t);
typedef rul_abi_result_t (*fn_t72_t)(int64_t, int64_t);
typedef rul_abi_result_t (*fn_t73_t)(double);
typedef rul_abi_result_t (*fn_t74_t)(rul_slice_mut_t *);
typedef rul_abi_result_t (*fn_t75_t)(int64_t);
typedef rul_abi_result_t (*fn_hold_t)(rul_slice_mut_t *, int64_t, int64_t);

typedef struct {{
    int tid;
    int iters;
    int kind; /* 0 = cap_none scale, 1 = rich ffi sin, 2 = mixed exports + traps */
    fn_scale_t f_scale;
    fn_sin_t f_sin;
    fn_add_t f_add;
    fn_vec_t f_vec;
    fn_t70_t f_t70;
    fn_t71_t f_t71;
    fn_t72_t f_t72;
    fn_t73_t f_t73;
    fn_t74_t f_t74;
    fn_t75_t f_t75;
    pthread_barrier_t *bar;
    int err;
}} bench_arg_t;

static void *bench_worker(void *p) {{
    bench_arg_t *a = (bench_arg_t *)p;
    int64_t src[4] = {{3, 5, 7, 11}};
    int64_t dst[4] = {{0, 0, 0, 0}};
    rul_slice_t ro = {{ src, sizeof(src) }};
    rul_slice_mut_t mut = {{ dst, sizeof(dst) }};
    /* Warm up this thread's pool slot before synchronizing start barrier. */
    if (a->kind == 0) {{
        for (int w = 0; w < 16; w++) {{
            rul_abi_result_t r = a->f_scale(&ro, &mut, 10);
            if (r.status != RUL_ABI_OK || r.bits != 260ULL) {{ a->err = 1; return NULL; }}
        }}
    }} else if (a->kind == 1) {{
        for (int w = 0; w < 16; w++) {{
            rul_abi_result_t r = a->f_sin(1.0);
            if (r.status != RUL_ABI_OK || r.bits != {expected_sin_bits}ULL) {{ a->err = 2; return NULL; }}
        }}
    }}
    if (a->bar) pthread_barrier_wait(a->bar);

    if (a->kind == 0) {{
        for (int i = 0; i < a->iters; i++) {{
            rul_abi_result_t r = a->f_scale(&ro, &mut, 10);
            if (r.status != RUL_ABI_OK || r.reserved != 0 || r.bits != 260ULL || dst[3] != 110) {{
                a->err = 10;
                return NULL;
            }}
        }}
    }} else if (a->kind == 1) {{
        for (int i = 0; i < a->iters; i++) {{
            rul_abi_result_t r = a->f_sin(1.0);
            if (r.status != RUL_ABI_OK || r.reserved != 0 || r.bits != {expected_sin_bits}ULL) {{
                a->err = 11;
                return NULL;
            }}
        }}
    }} else {{
        /* Interleave pinned buffers, unpinned stdlib/vec, pinned_mask==0 scalar, and traps 70..=75. */
        for (int i = 0; i < a->iters; i++) {{
            rul_abi_result_t r = a->f_scale(&ro, &mut, 2);
            if (r.status != RUL_ABI_OK || r.reserved != 0 || r.bits != 52ULL || dst[0] != 6) {{ a->err = 20; return NULL; }}
            r = a->f_add(a->tid, i);
            if (r.status != RUL_ABI_OK || r.reserved != 0 || r.bits != (uint64_t)(a->tid + i)) {{ a->err = 21; return NULL; }}
            r = a->f_vec(&ro, 1);
            if (r.status != RUL_ABI_OK || r.reserved != 0 || r.bits != 30ULL) {{ a->err = 22; return NULL; }}
            switch (i % 6) {{
                case 0:
                    r = a->f_t70(NAN);
                    if (r.status != RUL_TRAP_CONTRACT_FAILED || r.reserved != 0 || r.bits != 0ULL) {{ a->err = 30; return NULL; }}
                    break;
                case 1:
                    r = a->f_t71(&ro, 99);
                    if (r.status != RUL_TRAP_BOUNDS_OOB || r.reserved != 0 || r.bits != 0ULL) {{ a->err = 31; return NULL; }}
                    break;
                case 2:
                    r = a->f_t72(10, 0);
                    if (r.status != RUL_TRAP_INT_DIV_ERR || r.reserved != 0 || r.bits != 0ULL) {{ a->err = 32; return NULL; }}
                    break;
                case 3:
                    r = a->f_t73(NAN);
                    if (r.status != RUL_TRAP_CAST_ERR || r.reserved != 0 || r.bits != 0ULL) {{ a->err = 33; return NULL; }}
                    break;
                case 4:
                    r = a->f_t74(&mut);
                    if (r.status != RUL_TRAP_REGION_OOM || r.reserved != 0 || r.bits != 0ULL) {{ a->err = 34; return NULL; }}
                    break;
                default:
                    r = a->f_t75(4500);
                    if (r.status != RUL_TRAP_STACK_OVERFLOW || r.reserved != 0 || r.bits != 0ULL) {{ a->err = 35; return NULL; }}
                    break;
            }}
        }}
    }}
    return NULL;
}}

typedef struct {{
    int tid;
    fn_hold_t f_hold;
    pthread_barrier_t *bar;
    int err;
}} overflow_arg_t;

static void *overflow_worker(void *p) {{
    overflow_arg_t *a = (overflow_arg_t *)p;
    int64_t slot_buf[2] = {{0, 0}};
    rul_slice_mut_t mut = {{ slot_buf, sizeof(slot_buf) }};
    pthread_barrier_wait(a->bar);
    /* Hold active context for 40 ms so all 72 threads are simultaneously active (> 64 pool slots!). */
    rul_abi_result_t r = a->f_hold(&mut, 40000, a->tid + 10);
    int64_t expected = (a->tid + 10) * 3 + 7;
    if (r.status != RUL_ABI_OK || r.reserved != 0 || r.bits != (uint64_t)expected || slot_buf[0] != expected) {{
        a->err = 1;
    }}
    return NULL;
}}

int main(int argc, char **argv) {{
    CHECK(argc == 4, "expected cap_none.so, rich.so, overflow.so");
    long ncpus = sysconf(_SC_NPROCESSORS_ONLN);

    /* 1. CAP_NONE 1-thread vs 16-thread throughput scaling + steady-state zero VMA churn */
    void *h_none = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    CHECK(h_none != NULL, "dlopen cap_none");
    fn_scale_t f_none_scale = (fn_scale_t)dlsym(h_none, "rul_cap_none_scale_sum");
    CHECK(f_none_scale != NULL, "dlsym rul_cap_none_scale_sum");

    /* Warm up 1 thread, verify zero VMA churn across 10,000 calls */
    {{
        int64_t src[4] = {{3, 5, 7, 11}};
        int64_t dst[4] = {{0}};
        rul_slice_t ro = {{ src, sizeof(src) }};
        rul_slice_mut_t mut = {{ dst, sizeof(dst) }};
        CHECK(f_none_scale(&ro, &mut, 10).status == RUL_ABI_OK, "warmup steady state");
        int maps_before = count_total_maps();
        for (int i = 0; i < 10000; i++) {{
            rul_abi_result_t r = f_none_scale(&ro, &mut, 10);
            CHECK(r.status == RUL_ABI_OK && r.bits == 260ULL, "steady state call");
        }}
        int maps_after = count_total_maps();
        CHECK(maps_after == maps_before, "steady-state pool hits must cause ZERO VMA churn");
    }}

    const int iters_1t = 120000;
    const int iters_16t = 40000;
    bench_arg_t a1;
    memset(&a1, 0, sizeof(a1));
    a1.iters = iters_1t;
    a1.kind = 0;
    a1.f_scale = f_none_scale;
    double t0 = now_sec();
    bench_worker(&a1);
    double dt_none_1 = now_sec() - t0;
    CHECK(a1.err == 0, "cap_none 1t ok");
    double tput_none_1 = (double)iters_1t / dt_none_1;

    pthread_t th[16];
    bench_arg_t args[16];
    pthread_barrier_t bar16;
    CHECK(pthread_barrier_init(&bar16, NULL, 16) == 0, "bar16 init");
    for (int t = 0; t < 16; t++) {{
        memset(&args[t], 0, sizeof(args[t]));
        args[t].tid = t;
        args[t].iters = iters_16t;
        args[t].kind = 0;
        args[t].f_scale = f_none_scale;
        args[t].bar = &bar16;
        CHECK(pthread_create(&th[t], NULL, bench_worker, &args[t]) == 0, "create cap_none 16t");
    }}
    t0 = now_sec();
    for (int t = 0; t < 16; t++) {{
        CHECK(pthread_join(th[t], NULL) == 0, "join cap_none 16t");
        CHECK(args[t].err == 0, "cap_none 16t worker ok");
    }}
    double dt_none_16 = now_sec() - t0;
    pthread_barrier_destroy(&bar16);
    double tput_none_16 = (double)(16 * iters_16t) / dt_none_16;
    CHECK(dlclose(h_none) == 0, "dlclose cap_none");

    /* 2. CAP_FFI | CAP_DIVERGE 1-thread vs 16-thread scaling + multi-export/trap isolation */
    void *h_rich = dlopen(argv[2], RTLD_NOW | RTLD_LOCAL);
    CHECK(h_rich != NULL, "dlopen rich");
    fn_sin_t f_sin = (fn_sin_t)dlsym(h_rich, "rul_ffi_sin");
    fn_scale_t f_rscale = (fn_scale_t)dlsym(h_rich, "rul_scale_copy_i64");
    fn_add_t f_radd = (fn_add_t)dlsym(h_rich, "rul_add_i64");
    fn_vec_t f_rvec = (fn_vec_t)dlsym(h_rich, "rul_vec_roundtrip");
    fn_t70_t f_t70 = (fn_t70_t)dlsym(h_rich, "rul_trap_assert70");
    fn_t71_t f_t71 = (fn_t71_t)dlsym(h_rich, "rul_trap_oob71");
    fn_t72_t f_t72 = (fn_t72_t)dlsym(h_rich, "rul_trap_div72");
    fn_t73_t f_t73 = (fn_t73_t)dlsym(h_rich, "rul_trap_cast73");
    fn_t74_t f_t74 = (fn_t74_t)dlsym(h_rich, "rul_trap_grow74");
    fn_t75_t f_t75 = (fn_t75_t)dlsym(h_rich, "rul_trap_recurse75");
    CHECK(f_sin && f_rscale && f_radd && f_rvec && f_t70 && f_t71 && f_t72 && f_t73 && f_t74 && f_t75,
          "dlsym rich exports");

    memset(&a1, 0, sizeof(a1));
    a1.iters = iters_1t;
    a1.kind = 1;
    a1.f_sin = f_sin;
    t0 = now_sec();
    bench_worker(&a1);
    double dt_ffi_1 = now_sec() - t0;
    CHECK(a1.err == 0, "rich ffi 1t ok");
    double tput_ffi_1 = (double)iters_1t / dt_ffi_1;

    CHECK(pthread_barrier_init(&bar16, NULL, 16) == 0, "bar16 ffi init");
    for (int t = 0; t < 16; t++) {{
        memset(&args[t], 0, sizeof(args[t]));
        args[t].tid = t;
        args[t].iters = iters_16t;
        args[t].kind = 1;
        args[t].f_sin = f_sin;
        args[t].bar = &bar16;
        CHECK(pthread_create(&th[t], NULL, bench_worker, &args[t]) == 0, "create ffi 16t");
    }}
    t0 = now_sec();
    for (int t = 0; t < 16; t++) {{
        CHECK(pthread_join(th[t], NULL) == 0, "join ffi 16t");
        CHECK(args[t].err == 0, "ffi 16t worker ok");
    }}
    double dt_ffi_16 = now_sec() - t0;
    pthread_barrier_destroy(&bar16);
    double tput_ffi_16 = (double)(16 * iters_16t) / dt_ffi_16;

    /* 2b. 16-thread mixed multi-export + traps 70..=75 zero-bleed stress */
    CHECK(pthread_barrier_init(&bar16, NULL, 16) == 0, "bar16 mixed init");
    for (int t = 0; t < 16; t++) {{
        memset(&args[t], 0, sizeof(args[t]));
        args[t].tid = t;
        args[t].iters = 120;
        args[t].kind = 2;
        args[t].f_scale = f_rscale;
        args[t].f_add = f_radd;
        args[t].f_vec = f_rvec;
        args[t].f_t70 = f_t70;
        args[t].f_t71 = f_t71;
        args[t].f_t72 = f_t72;
        args[t].f_t73 = f_t73;
        args[t].f_t74 = f_t74;
        args[t].f_t75 = f_t75;
        args[t].bar = &bar16;
        CHECK(pthread_create(&th[t], NULL, bench_worker, &args[t]) == 0, "create mixed 16t");
    }}
    for (int t = 0; t < 16; t++) {{
        CHECK(pthread_join(th[t], NULL) == 0, "join mixed 16t");
        CHECK(args[t].err == 0, "mixed 16t worker ok");
    }}
    pthread_barrier_destroy(&bar16);
    CHECK(dlclose(h_rich) == 0, "dlclose rich");

    /* 3. Barrier-synchronized 72-thread simultaneous active-call overflow (> 64 pool slots!) */
    int stacks_before_ov = count_8m_stacks();
    void *h_ov = dlopen(argv[3], RTLD_NOW | RTLD_LOCAL);
    CHECK(h_ov != NULL, "dlopen overflow");
    fn_hold_t f_hold = (fn_hold_t)dlsym(h_ov, "rul_hold_and_write");
    CHECK(f_hold != NULL, "dlsym rul_hold_and_write");

    pthread_t ov_th[72];
    overflow_arg_t ov_args[72];
    pthread_barrier_t bar72;
    CHECK(pthread_barrier_init(&bar72, NULL, 72) == 0, "bar72 init");
    for (int t = 0; t < 72; t++) {{
        ov_args[t].tid = t;
        ov_args[t].f_hold = f_hold;
        ov_args[t].bar = &bar72;
        ov_args[t].err = 0;
        CHECK(pthread_create(&ov_th[t], NULL, overflow_worker, &ov_args[t]) == 0, "create overflow thread");
    }}
    for (int t = 0; t < 72; t++) {{
        CHECK(pthread_join(ov_th[t], NULL) == 0, "join overflow thread");
        CHECK(ov_args[t].err == 0, "overflow worker result ok");
    }}
    pthread_barrier_destroy(&bar72);
    int stacks_after_72 = count_8m_stacks();
    CHECK(stacks_after_72 - stacks_before_ov <= 64,
          "overflow calls beyond 64 slots must fall back to munmap (at most 64 pooled stacks retained)");
    CHECK(stacks_after_72 - stacks_before_ov >= 1,
          "pool must retain cached stacks after 72-thread wave");
    CHECK(dlclose(h_ov) == 0, "dlclose overflow");
    int stacks_after_close = count_8m_stacks();
    CHECK(stacks_after_close == stacks_before_ov,
          "dlclose after 72-thread overflow must reclaim 100% of pooled stacks");

    printf("SCALING_OK ncpus=%ld cap_none_1t=%.0f/s cap_none_16t=%.0f/s (%.2fx) ffi_1t=%.0f/s ffi_16t=%.0f/s (%.2fx) ov_pooled=%d\n",
           ncpus, tput_none_1, tput_none_16, tput_none_16 / tput_none_1,
           tput_ffi_1, tput_ffi_16, tput_ffi_16 / tput_ffi_1,
           stacks_after_72 - stacks_before_ov);
    if (ncpus >= 2) {{
        CHECK(tput_none_16 > tput_none_1, "16t CAP_NONE throughput must strictly exceed 1t");
        CHECK(tput_ffi_16 > tput_ffi_1, "16t CAP_FFI|CAP_DIVERGE throughput must strictly exceed 1t");
    }}
    return 0;
}}
"#
        );
        fs::write(&host_c, host_src.as_bytes()).map_err(|e| format!("write host_mt.c: {e}"))?;
        let cc_out = Command::new("cc")
            .args(["-O2", "-Wall", "-Wextra", "-Werror", "-pthread", "-I"])
            .arg(&tmp_dir)
            .arg(&host_c)
            .arg("-o")
            .arg(&host_bin)
            .args(["-ldl", "-lm"])
            .output()
            .map_err(|e| format!("cc host_mt: {e}"))?;
        if !cc_out.status.success() {
            let _ = fs::remove_dir_all(&tmp_dir);
            return Err(format!(
                "cc host_mt failed:\n{}",
                String::from_utf8_lossy(&cc_out.stderr)
            ));
        }
        let run_out = Command::new(&host_bin)
            .arg(&cap_none_so)
            .arg(&rich_so)
            .arg(&overflow_so)
            .output()
            .map_err(|e| format!("run host_mt: {e}"))?;
        let _ = fs::remove_dir_all(&tmp_dir);
        if !run_out.status.success() {
            return Err(format!(
                "host_mt failed (status {:?}):\nstdout: {}\nstderr: {}",
                run_out.status.code(),
                String::from_utf8_lossy(&run_out.stdout),
                String::from_utf8_lossy(&run_out.stderr)
            ));
        }
        let stdout = String::from_utf8_lossy(&run_out.stdout);
        assert!(
            stdout.contains("SCALING_OK"),
            "expected SCALING_OK marker, got: {stdout}"
        );
    }

    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "AC-3 cross-target binary header inspection across X86_64Linux, AArch64Linux, AArch64Macos, and X86_64Windows"
)]
fn test_rlfx_shared_lib_context_pool_cross_target_headers() -> Result<(), String> {
    let cap_none_prog = build_pure_cap_none_shared_lib()?;
    let rich_prog = build_comprehensive_shared_lib()?;

    // 1. X86_64Linux & AArch64Linux ET_DYN: DT_FINI (13) inside .text, RW PT_LOAD p_memsz >= p_filesz + 4096,
    //    64 KiB congruence on AArch64, and ZERO DT_NEEDED for pure CAP_NONE.
    for (target, expected_machine, expected_align) in [
        (AotTarget::X86_64Linux, 62u16, 0x1000u64),
        (AotTarget::AArch64Linux, 183u16, 0x1_0000u64),
    ] {
        for (is_cap_none, prog) in [(true, &cap_none_prog), (false, &rich_prog)] {
            let (elf, report) = compile_shared_lib_elf64_bytes_for_target(prog, target)
                .map_err(|e| format!("compile {target:?} (cap_none={is_cap_none}): {e}"))?;
            assert_eq!(report.target, target);
            assert_eq!(elf.get(0..4), Some(&[0x7F, b'E', b'L', b'F'][..]));
            assert_eq!(read_u16_le(&elf, 16)?, 3); // ET_DYN
            assert_eq!(read_u16_le(&elf, 18)?, expected_machine);
            assert_eq!(read_u64_le(&elf, 24)?, 0); // e_entry == 0

            let phoff = read_u64_le(&elf, 32)? as usize;
            let phentsize = read_u16_le(&elf, 54)? as usize;
            let phnum = read_u16_le(&elf, 56)? as usize;

            let mut text_range: Option<(u64, u64)> = None;
            let mut rw_load_ok = false;
            let mut dyn_range: Option<(usize, usize)> = None;

            for i in 0..phnum {
                let off = phoff + i * phentsize;
                let p_type = read_u32_le(&elf, off)?;
                let p_flags = read_u32_le(&elf, off + 4)?;
                let p_offset = read_u64_le(&elf, off + 8)?;
                let p_vaddr = read_u64_le(&elf, off + 16)?;
                let p_filesz = read_u64_le(&elf, off + 32)?;
                let p_memsz = read_u64_le(&elf, off + 40)?;
                let p_align = read_u64_le(&elf, off + 48)?;
                if p_type == 1 {
                    assert_eq!(p_align, expected_align);
                    assert_eq!(
                        p_vaddr % expected_align,
                        p_offset % expected_align,
                        "{target:?} PT_LOAD congruence violated"
                    );
                    if p_flags == 5 {
                        text_range = Some((p_vaddr, p_vaddr.saturating_add(p_memsz)));
                    } else if p_flags == 6 {
                        assert!(
                            p_memsz
                                >= p_filesz
                                    .saturating_add(crate::aot_windows::SHARED_CTX_POOL_BYTES as u64),
                            "{target:?} RW PT_LOAD p_memsz ({p_memsz}) must cover p_filesz ({p_filesz}) + 4096-byte pool"
                        );
                        rw_load_ok = true;
                    }
                } else if p_type == 2 {
                    dyn_range = Some((p_offset as usize, p_filesz as usize));
                }
            }
            let (text_lo, text_hi) =
                text_range.ok_or_else(|| format!("{target:?} missing RX PT_LOAD"))?;
            assert!(rw_load_ok, "{target:?} missing RW PT_LOAD");
            let (dyn_off, dyn_sz) =
                dyn_range.ok_or_else(|| format!("{target:?} missing PT_DYNAMIC"))?;

            let mut dt_fini: Option<u64> = None;
            let mut dt_needed_count = 0usize;
            let mut cur = dyn_off;
            while cur + 16 <= dyn_off + dyn_sz {
                let tag = read_u64_le(&elf, cur)?;
                let val = read_u64_le(&elf, cur + 8)?;
                cur += 16;
                match tag {
                    0 => break,
                    1 => dt_needed_count += 1,
                    13 => dt_fini = Some(val),
                    _ => {}
                }
            }
            let fini_vaddr = dt_fini.ok_or_else(|| format!("{target:?} missing DT_FINI (13)"))?;
            assert!(
                fini_vaddr >= text_lo && fini_vaddr < text_hi,
                "{target:?} DT_FINI ({fini_vaddr:#x}) must point inside .text ({text_lo:#x}..{text_hi:#x})"
            );
            if is_cap_none {
                assert_eq!(
                    dt_needed_count, 0,
                    "{target:?} pure CAP_NONE .so must have ZERO DT_NEEDED entries"
                );
                if target == AotTarget::AArch64Linux {
                    let tmp_dir = unique_tmp_dir("a64_pool_disasm")?;
                    let so_file = tmp_dir.join("libcap_none_a64.so");
                    fs::write(&so_file, &elf).map_err(|e| format!("write a64 so: {e}"))?;
                    if crate::fuzz_harness::require_llvm_objdump("v11_rlfx_aarch64_cap_none_so")? {
                        let out = Command::new("llvm-objdump")
                            .args(["-d", "--triple=aarch64-unknown-linux-gnu"])
                            .arg(&so_file)
                            .output()
                            .map_err(|e| {
                                let _ = fs::remove_dir_all(&tmp_dir);
                                format!("invoke llvm-objdump on AArch64 CAP_NONE .so: {e}")
                            })?;
                        let _ = fs::remove_dir_all(&tmp_dir);
                        if !out.status.success() {
                            return Err(format!(
                                "llvm-objdump failed on AArch64 CAP_NONE .so:\n{}",
                                String::from_utf8_lossy(&out.stderr)
                            ));
                        }
                        let disasm = String::from_utf8_lossy(&out.stdout);
                        assert!(
                            !disasm.contains("<unknown>"),
                            "AArch64 pool disassembly must have zero unknown instructions"
                        );
                        assert!(
                            disasm.contains("ldaxr")
                                && disasm.contains("stlxr")
                                && disasm.contains("clrex"),
                            "AArch64 pool must use ARMv8.0-A ldaxr/stlxr/clrex exclusives"
                        );
                        assert!(
                            !disasm.contains("\tswp")
                                && !disasm.contains(" swp")
                                && !disasm.contains("\tcas")
                                && !disasm.contains(" cas"),
                            "AArch64 pool must NOT emit ARMv8.1-A LSE swp/cas instructions"
                        );
                    } else {
                        let _ = fs::remove_dir_all(&tmp_dir);
                    }
                }
            }
        }
    }

    // 2. AArch64Macos MH_DYLIB: valid 16 KiB-aligned SHA-256 signed Mach-O, __DATA covers __got + pool,
    //    and `___cxa_atexit` bound via ordinal-1 `/usr/lib/libSystem.B.dylib`.
    for (label, prog) in [
        ("cap_none_dylib", &cap_none_prog),
        ("rich_dylib", &rich_prog),
    ] {
        let (macho, rep) = compile_shared_lib_elf64_bytes_for_target(prog, AotTarget::AArch64Macos)
            .map_err(|e| format!("compile {label} macOS: {e}"))?;
        assert_eq!(rep.target, AotTarget::AArch64Macos);
        let info = crate::aot_macos::validate_macho64_image(&macho, true, label)?;
        let min_data = (info.got_slot_count * 8)
            .saturating_add(crate::aot_windows::SHARED_CTX_POOL_BYTES)
            .saturating_add(crate::aot_windows::SHARED_CTX_POOL_STRIDE);
        assert!(
            info.data_seg_size >= min_data as u64,
            "{label}: __DATA vmsize {} must cover __got + 4096B pool + 64B guard ({min_data})",
            info.data_seg_size
        );
        assert!(
            info.bound_symbols
                .iter()
                .any(|(ord, sym)| *ord == 1 && sym == "___cxa_atexit"),
            "{label}: expected ___cxa_atexit bound via ordinal-1 libSystem.B.dylib, got {:?}",
            info.bound_symbols
        );
        // Verify the `ADRP X2 + ADD X2` `dso_handle` argument for `___cxa_atexit` resolves to
        // `&__mh_dylib_header` (`vmaddr == 0`, inside executable `__TEXT`) rather than `__DATA`,
        // matching Darwin `dyld` `__cxa_finalize_ranges` (`segExecutable`) `dlclose` requirements.
        let mut found_dso_hdr_x2 = false;
        let text_end = usize::try_from(info.text_seg_size)
            .unwrap_or(0)
            .min(macho.len());
        let mut off = 0usize;
        while off + 8 <= text_end {
            let w0 = read_u32_le(&macho, off)?;
            let w1 = read_u32_le(&macho, off + 4)?;
            // `ADRP X2, #page` (`(w0 & 0x9F00_001F) == 0x9000_0002`) followed by
            // `ADD X2, X2, #lo12` (`(w1 & 0xFFC0_03FF) == 0x9100_0042`).
            if (w0 & 0x9F00_001F) == 0x9000_0002 && (w1 & 0xFFC0_03FF) == 0x9100_0042 {
                let immlo = i64::from((w0 >> 29) & 0x3);
                let immhi = i64::from((w0 >> 5) & 0x7_FFFF);
                let raw21 = (immhi << 2) | immlo;
                let signed21 = (raw21 << 43) >> 43;
                let lo12 = i64::from((w1 >> 10) & 0xFFF);
                let pc_page = (off as i64) & !0xFFF;
                let target_vmaddr = pc_page + (signed21 << 12) + lo12;
                if target_vmaddr == 0 {
                    found_dso_hdr_x2 = true;
                    break;
                }
            }
            off += 4;
        }
        assert!(
            found_dso_hdr_x2,
            "{label}: expected ADRP+ADD X2 dso_handle targeting &__mh_dylib_header (vmaddr 0 in __TEXT)"
        );
        assert!(info.code_slots_verified > 0);
    }

    // 3. X86_64Windows PE32+ .dll vs standalone .exe:
    //    - .dll passes validate_pe64_image, has full DllMain teardown at RVA 0x1000, and .data VirtualSize >= 4096
    //    - standalone .exe keeps .data VirtualSize compact (< 4096, no context pool bloat).
    let (dll_bytes, dll_rep) =
        compile_shared_lib_elf64_bytes_for_target(&cap_none_prog, AotTarget::X86_64Windows)
            .map_err(|e| format!("compile cap_none win64 dll: {e}"))?;
    assert_eq!(dll_rep.target, AotTarget::X86_64Windows);
    crate::aot_windows::validate_pe64_image(&dll_bytes, true, "cap_none_ctx_pool_dll")?;

    let minimal_exe_prog = assemble_rul(
        r#"
cap 0x0
node $a = ConstI64 i64x1 const_i64=42
output $a
"#,
    )
    .map_err(|e| format!("assemble minimal exe: {e}"))?;
    let (exe_bytes, exe_rep) =
        crate::aot::compile_to_elf64_bytes_for_target(&minimal_exe_prog, AotTarget::X86_64Windows)
            .map_err(|e| format!("compile minimal win64 exe: {e}"))?;
    assert_eq!(exe_rep.target, AotTarget::X86_64Windows);
    crate::aot_windows::validate_pe64_image(&exe_bytes, false, "minimal_win64_exe")?;

    let pe_data_vsize_and_entry = |pe: &[u8]| -> Result<(u32, u32, [u8; 6]), String> {
        let lfanew = read_u32_le(pe, 60)? as usize;
        let num_sections = read_u16_le(pe, lfanew + 6)? as usize;
        let opt_off = lfanew + 24;
        let entry_rva = read_u32_le(pe, opt_off + 16)?;
        let sec_table = opt_off + 240;
        let mut data_vsize = 0u32;
        let mut text_head = [0u8; 6];
        for i in 0..num_sections {
            let sh = sec_table + i * 40;
            let name = pe
                .get(sh..sh + 8)
                .ok_or_else(|| "PE sec name OOB".to_owned())?;
            if name.starts_with(b".data\0") {
                data_vsize = read_u32_le(pe, sh + 8)?;
            } else if name.starts_with(b".text\0") {
                let raw_off = read_u32_le(pe, sh + 20)? as usize;
                let head = pe
                    .get(raw_off..raw_off + 6)
                    .ok_or_else(|| "PE .text head OOB".to_owned())?;
                text_head.copy_from_slice(head);
            }
        }
        Ok((entry_rva, data_vsize, text_head))
    };

    let (dll_entry, dll_data_vsize, dll_text_head) = pe_data_vsize_and_entry(&dll_bytes)?;
    assert_eq!(
        dll_entry, 0x1000,
        "DLL AddressOfEntryPoint must be RVA 0x1000"
    );
    assert!(
        dll_data_vsize >= crate::aot_windows::SHARED_CTX_POOL_BYTES as u32 + 32,
        "DLL .data VirtualSize ({dll_data_vsize}) must cover IAT + globals + 4096-byte pool"
    );
    assert_ne!(
        dll_text_head,
        [0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3],
        "DLL entry at RVA 0x1000 must emit full DllMain pool teardown (not 6-byte stub)"
    );

    let (_exe_entry, exe_data_vsize, _exe_text_head) = pe_data_vsize_and_entry(&exe_bytes)?;
    assert!(
        exe_data_vsize < crate::aot_windows::SHARED_CTX_POOL_BYTES as u32,
        "standalone .exe .data VirtualSize ({exe_data_vsize}) must remain compact without DLL context pool"
    );

    Ok(())
}
