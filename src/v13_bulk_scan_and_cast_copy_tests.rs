//! Differential parity, trap ordering (`70`/`71`), induction-variable (`%i`), and cross-arch
//! disassembly tests for Issue #129 (Item 2):
//! - Form C: `u8x1` bulk copy with redundant `u8 -> i64 -> u8` `Cast` pairs (cross-region,
//!   `ConstData`, and overlapping same-slot), including Tier 0 prefix preservation before traps.
//! - Form F: SIMD single-byte scan (`RegionLoad`/`ConstDataLoad -> Cast i64 -> CmpEq -> If`).
//! - Form S: SIMD multi-test byte-class scan (1..=4 `CmpEq`/`CmpLt`/`CmpGt` tests on one byte).
//! - Hardware MMU `PROT_NONE` guard-page verification on Linux (zero over-read before/past region).
//! - Plain and `--optimize` builds, `x86_64` and `AArch64` codegen + `llvm-objdump` validation.

use std::fmt::Write as _;
use std::fs;
use std::process::Command;

use crate::aot::{
    compile_shared_lib_elf64_for_target, detect_bulk_u8_loop, generate_c_header, sc_analyze_unit,
    AotConstSeg, AotDispatchTables, AotRegionDecl, AotTarget, BulkByteSrc, BulkScanTest,
    BulkU8LoopKind, ConstScanTest, ScProgramFlags, ScUnitScratch,
};
use crate::bytecode::{ElemType, FfiMetadata, FuncSigInfo, Opcode, RegionRole, RulProgram};
use crate::engine::{execute_tier0_export_call, Tier0ExportArg};
use crate::optimizer::{lint_program, optimize_program};
use crate::transpiler::assemble_rul;
use crate::verifier::verify_shared_library;

const CONST_HAYSTACK: &str = "0123456789abcdefABCDEFGHIJKLMNOPQRSTUVWX\r\n\"\\yz0123456789abcdef+-";
const DST_FILL: u8 = 0xEE;

#[derive(Clone, Copy, PartialEq, Eq)]
enum ExportKind {
    CopyCastRr,
    CopyCastCd,
    CopyCastSame,
    ScanFind,
    ScanRange,
    ScanConst,
    ScanPreserveF64,
}

struct ExportSpec {
    sym: &'static str,
    kind: ExportKind,
    loop_bound: Option<u32>,
    /// Extra mode selector for scan variants.
    variant: u8,
}

const EXPORTS: &[ExportSpec] = &[
    ExportSpec {
        sym: "cp_cast_rr",
        kind: ExportKind::CopyCastRr,
        loop_bound: None,
        variant: 0,
    },
    ExportSpec {
        sym: "cp_cast_rr_lb17",
        kind: ExportKind::CopyCastRr,
        loop_bound: Some(17),
        variant: 0,
    },
    ExportSpec {
        sym: "cp_cast_cd",
        kind: ExportKind::CopyCastCd,
        loop_bound: None,
        variant: 0,
    },
    ExportSpec {
        sym: "cp_cast_same_lb40",
        kind: ExportKind::CopyCastSame,
        loop_bound: Some(40),
        variant: 0,
    },
    // Form F: return inside If
    ExportSpec {
        sym: "scan_f_ret",
        kind: ExportKind::ScanFind,
        loop_bound: None,
        variant: 0,
    },
    // Form F: Br 2 out of enclosing Block, then return %i
    ExportSpec {
        sym: "scan_f_br",
        kind: ExportKind::ScanFind,
        loop_bound: None,
        variant: 1,
    },
    // Form F: bounded (LoopBound = 20)
    ExportSpec {
        sym: "scan_f_lb20",
        kind: ExportKind::ScanFind,
        loop_bound: Some(20),
        variant: 1,
    },
    // Form F: non-zero base (loads at base + i)
    ExportSpec {
        sym: "scan_f_base",
        kind: ExportKind::ScanFind,
        loop_bound: None,
        variant: 2,
    },
    // Form F: ConstData scan
    ExportSpec {
        sym: "scan_f_cd",
        kind: ExportKind::ScanConst,
        loop_bound: None,
        variant: 0,
    },
    ExportSpec {
        sym: "scan_f_cd_lb20",
        kind: ExportKind::ScanConst,
        loop_bound: Some(20),
        variant: 0,
    },
    // Form S (2 tests): CRLF (`== 13`, `== 10`), bounded = 20
    ExportSpec {
        sym: "scan_s2_crlf_lb20",
        kind: ExportKind::ScanRange,
        loop_bound: Some(20),
        variant: 0,
    },
    // Form S (3 tests): `< 32`, `== 32`, `== 9` with swapped operand order
    ExportSpec {
        sym: "scan_s3_ws",
        kind: ExportKind::ScanRange,
        loop_bound: None,
        variant: 1,
    },
    // Form S (4 tests): JSON escape (`< 32`, `== 34`, `== 92`, `> 126`) returning `i * 10 + tag`
    ExportSpec {
        sym: "scan_s4_json",
        kind: ExportKind::ScanRange,
        loop_bound: None,
        variant: 2,
    },
    // Form S (4 tests): JSON escape bounded = 20
    ExportSpec {
        sym: "scan_s4_json_lb20",
        kind: ExportKind::ScanRange,
        loop_bound: Some(20),
        variant: 2,
    },
    // Always-true constant test (`< 300`) paired with `== 10` (must NOT drop `< 300`)
    ExportSpec {
        sym: "scan_always_true",
        kind: ExportKind::ScanRange,
        loop_bound: None,
        variant: 3,
    },
    // Dead constant test (`== 300`) paired with live constant (`== 65`)
    ExportSpec {
        sym: "scan_dead_plus_live",
        kind: ExportKind::ScanRange,
        loop_bound: None,
        variant: 4,
    },
    // 4-test scan with live f64 locals across loop (proves XMM/NEON callee-save preservation)
    ExportSpec {
        sym: "scan_preserve_f64",
        kind: ExportKind::ScanPreserveF64,
        loop_bound: None,
        variant: 0,
    },
];

fn build_library() -> Result<RulProgram, String> {
    let mut rul = format!(
        "cap DIVERGE\ndata seg 0 \"{}\"\n",
        CONST_HAYSTACK
            .replace('\\', "\\\\")
            .replace('"', "\\\"")
            .replace('\r', "\\r")
            .replace('\n', "\\n")
    );
    for (f, e) in EXPORTS.iter().enumerate() {
        let params = match e.kind {
            ExportKind::CopyCastRr => "buf_ro(0),buf_mut(1),i64,i64,i64",
            ExportKind::CopyCastCd => "buf_mut(1),i64,i64,i64",
            ExportKind::CopyCastSame => "buf_mut(2),i64,i64,i64",
            ExportKind::ScanFind | ExportKind::ScanRange | ExportKind::ScanPreserveF64 => {
                "buf_ro(0),i64,i64,i64"
            }
            ExportKind::ScanConst => "i64,i64,i64",
        };
        let _ = writeln!(
            rul,
            "c_export {f} func={f} sym=\"{}\" params={params} ret=i64",
            e.sym
        );
    }

    let mut pid = 1u32;
    let mut proof = |rul: &mut String, body: String| {
        pid += 1;
        let _ = writeln!(rul, "proof {pid} {body}");
        pid
    };
    for slot in 0..3 {
        proof(
            &mut rul,
            format!("rule=region_decl target={slot} lo=0 hi=4096 witness=u8:plain"),
        );
    }
    let mut loop_proofs = Vec::with_capacity(EXPORTS.len());
    for e in EXPORTS {
        loop_proofs.push(e.loop_bound.map_or(0, |b| {
            proof(
                &mut rul,
                format!("rule=loop_bound target=0 lo=0 hi={b} witness=0"),
            )
        }));
    }
    for (f, e) in EXPORTS.iter().enumerate() {
        proof(
            &mut rul,
            format!("rule=func_sig target={f} lo=3 hi=i64,i64,i64 witness=i64"),
        );
        let effects: &[(u32, &str)] = match e.kind {
            ExportKind::CopyCastRr => &[(0, "leased"), (1, "owned")],
            ExportKind::CopyCastCd => &[(1, "owned")],
            ExportKind::CopyCastSame => &[(2, "owned")],
            ExportKind::ScanFind | ExportKind::ScanRange | ExportKind::ScanPreserveF64 => {
                &[(0, "leased")]
            }
            ExportKind::ScanConst => &[],
        };
        for (slot, state) in effects {
            proof(
                &mut rul,
                format!("rule=func_region_effect func={f} slot={slot} pre={state} post={state}"),
            );
        }
    }

    for (f, (e, loop_proof)) in EXPORTS.iter().zip(loop_proofs).enumerate() {
        match e.kind {
            ExportKind::CopyCastRr | ExportKind::CopyCastCd | ExportKind::CopyCastSame => {
                let (load, dst_slot) = if e.kind == ExportKind::CopyCastRr {
                    ("RegionLoad u8x1 a=0", 1)
                } else if e.kind == ExportKind::CopyCastCd {
                    ("ConstDataLoad u8x1 a=0", 1)
                } else {
                    ("RegionLoad u8x1 a=2", 2)
                };
                // Locals: 0=src_off, 1=dst_off, 2=count, 3=i
                let _ = write!(
                    rul,
                    "node $fn{f} = Func i64x1 a={f} b=0\n\
                     node $z{f} = ConstI64 i64x1 const_i64=0\n\
                     node $init{f} = LocalSet i64x1 a=3 b=$z{f}\n\
                     node $blk{f} = Block i64x1 a=0 b=0\n\
                     node $lp{f} = Loop i64x1 proof={loop_proof} a=0 b=0\n\
                     node $i{f} = LocalGet i64x1 a=3\n\
                     node $lim{f} = LocalGet i64x1 a=2\n\
                     node $cmp{f} = CmpLt maskx1 a=$i{f} b=$lim{f}\n\
                     node $not{f} = MaskNot maskx1 a=$cmp{f}\n\
                     node $bri{f} = BrIf i64x1 a=$not{f} b=1\n\
                     node $so{f} = LocalGet i64x1 a=0\n\
                     node $sidx{f} = Add i64x1 a=$so{f} b=$i{f}\n\
                     node $byte{f} = {load} b=$sidx{f}\n\
                     node $wide{f} = Cast i64x1 a=$byte{f}\n\
                     node $narr{f} = Cast u8x1 a=$wide{f}\n\
                     node $do{f} = LocalGet i64x1 a=1\n\
                     node $didx{f} = Add i64x1 a=$do{f} b=$i{f}\n\
                     node $st{f} = RegionStore u8x1 a={dst_slot} b=$didx{f} c=$narr{f}\n\
                     node $one{f} = ConstI64 i64x1 const_i64=1\n\
                     node $next{f} = Add i64x1 a=$i{f} b=$one{f}\n\
                     node $set{f} = LocalSet i64x1 a=3 b=$next{f}\n\
                     node $br{f} = Br i64x1 a=0 b=0\n\
                     node $elp{f} = End i64x1 a=0 b=0\n\
                     node $eblk{f} = End i64x1 a=0 b=0\n\
                     node $res{f} = LocalGet i64x1 a=3\n\
                     node $end{f} = End i64x1 a=$res{f} b=1\n"
                );
            }
            ExportKind::ScanFind | ExportKind::ScanConst => {
                // Locals: 0=i_init (or base for variant 2), 1=end, 2=ch, 3=i
                // For variant 2 (scan_f_base): 0=base, 1=end, 2=ch, 3=i (starts at 0).
                let is_const = e.kind == ExportKind::ScanConst;
                let init_expr = if e.variant == 2 {
                    format!("node $initv{f} = ConstI64 i64x1 const_i64=0\n")
                } else {
                    format!("node $initv{f} = LocalGet i64x1 a=0\n")
                };
                let load_expr = if is_const {
                    format!("node $u{f} = ConstDataLoad u8x1 a=0 b=$i{f}\n")
                } else if e.variant == 2 {
                    format!(
                        "node $base{f} = LocalGet i64x1 a=0\n\
                         node $idx{f} = Add i64x1 a=$base{f} b=$i{f}\n\
                         node $u{f} = RegionLoad u8x1 a=0 b=$idx{f}\n"
                    )
                } else {
                    format!("node $u{f} = RegionLoad u8x1 a=0 b=$i{f}\n")
                };
                let if_exit = if e.variant == 0 {
                    format!("node $ret{f} = Return i64x1 a=$i{f} b=0\n")
                } else {
                    format!("node $brex{f} = Br i64x1 a=2 b=0\n")
                };
                let _ = write!(
                    rul,
                    "node $fn{f} = Func i64x1 a={f} b=0\n\
                     {init_expr}\
                     node $init{f} = LocalSet i64x1 a=3 b=$initv{f}\n\
                     node $blk{f} = Block i64x1 a=0 b=0\n\
                     node $lp{f} = Loop i64x1 proof={loop_proof} a=0 b=0\n\
                     node $i{f} = LocalGet i64x1 a=3\n\
                     node $lim{f} = LocalGet i64x1 a=1\n\
                     node $cmp{f} = CmpLt maskx1 a=$i{f} b=$lim{f}\n\
                     node $not{f} = MaskNot maskx1 a=$cmp{f}\n\
                     node $bri{f} = BrIf i64x1 a=$not{f} b=1\n\
                     {load_expr}\
                     node $c{f} = Cast i64x1 a=$u{f}\n\
                     node $ch{f} = LocalGet i64x1 a=2\n\
                     node $q{f} = CmpEq maskx1 a=$c{f} b=$ch{f}\n\
                     node $if{f} = If i64x1 a=$q{f} b=0\n\
                     {if_exit}\
                     node $eif{f} = End i64x1 a=0 b=0\n\
                     node $one{f} = ConstI64 i64x1 const_i64=1\n\
                     node $next{f} = Add i64x1 a=$i{f} b=$one{f}\n\
                     node $set{f} = LocalSet i64x1 a=3 b=$next{f}\n\
                     node $br{f} = Br i64x1 a=0 b=0\n\
                     node $elp{f} = End i64x1 a=0 b=0\n\
                     node $eblk{f} = End i64x1 a=0 b=0\n\
                     node $res{f} = LocalGet i64x1 a=3\n\
                     node $end{f} = End i64x1 a=$res{f} b=1\n"
                );
            }
            ExportKind::ScanRange => {
                // Locals: 0=i_init, 1=end, 2=base, 3=i, 4=tag
                let tests_ir = match e.variant {
                    0 => format!(
                        // 2 tests: == 13, == 10
                        "node $k1_{f} = ConstI64 i64x1 const_i64=13\n\
                         node $q1_{f} = CmpEq maskx1 a=$c{f} b=$k1_{f}\n\
                         node $if1_{f} = If i64x1 a=$q1_{f} b=0\n\
                         node $t1_{f} = ConstI64 i64x1 const_i64=1\n\
                         node $st1_{f} = LocalSet i64x1 a=4 b=$t1_{f}\n\
                         node $br1_{f} = Br i64x1 a=2 b=0\n\
                         node $eif1_{f} = End i64x1 a=0 b=0\n\
                         node $k2_{f} = ConstI64 i64x1 const_i64=10\n\
                         node $q2_{f} = CmpEq maskx1 a=$k2_{f} b=$c{f}\n\
                         node $if2_{f} = If i64x1 a=$q2_{f} b=0\n\
                         node $t2_{f} = ConstI64 i64x1 const_i64=2\n\
                         node $st2_{f} = LocalSet i64x1 a=4 b=$t2_{f}\n\
                         node $br2_{f} = Br i64x1 a=2 b=0\n\
                         node $eif2_{f} = End i64x1 a=0 b=0\n"
                    ),
                    1 => format!(
                        // 3 tests (swapped operand order): 32 > c, c == 32, 9 == c
                        "node $k1_{f} = ConstI64 i64x1 const_i64=32\n\
                         node $q1_{f} = CmpGt maskx1 a=$k1_{f} b=$c{f}\n\
                         node $if1_{f} = If i64x1 a=$q1_{f} b=0\n\
                         node $t1_{f} = ConstI64 i64x1 const_i64=1\n\
                         node $st1_{f} = LocalSet i64x1 a=4 b=$t1_{f}\n\
                         node $br1_{f} = Br i64x1 a=2 b=0\n\
                         node $eif1_{f} = End i64x1 a=0 b=0\n\
                         node $k2_{f} = ConstI64 i64x1 const_i64=32\n\
                         node $q2_{f} = CmpEq maskx1 a=$c{f} b=$k2_{f}\n\
                         node $if2_{f} = If i64x1 a=$q2_{f} b=0\n\
                         node $t2_{f} = ConstI64 i64x1 const_i64=2\n\
                         node $st2_{f} = LocalSet i64x1 a=4 b=$t2_{f}\n\
                         node $br2_{f} = Br i64x1 a=2 b=0\n\
                         node $eif2_{f} = End i64x1 a=0 b=0\n\
                         node $k3_{f} = ConstI64 i64x1 const_i64=9\n\
                         node $q3_{f} = CmpEq maskx1 a=$k3_{f} b=$c{f}\n\
                         node $if3_{f} = If i64x1 a=$q3_{f} b=0\n\
                         node $t3_{f} = ConstI64 i64x1 const_i64=3\n\
                         node $st3_{f} = LocalSet i64x1 a=4 b=$t3_{f}\n\
                         node $br3_{f} = Br i64x1 a=2 b=0\n\
                         node $eif3_{f} = End i64x1 a=0 b=0\n"
                    ),
                    2 => format!(
                        // 4 tests: JSON escape `< 32`, `== 34`, `== 92`, `> 126`
                        "node $k1_{f} = ConstI64 i64x1 const_i64=32\n\
                         node $q1_{f} = CmpLt maskx1 a=$c{f} b=$k1_{f}\n\
                         node $if1_{f} = If i64x1 a=$q1_{f} b=0\n\
                         node $t1_{f} = ConstI64 i64x1 const_i64=1\n\
                         node $st1_{f} = LocalSet i64x1 a=4 b=$t1_{f}\n\
                         node $br1_{f} = Br i64x1 a=2 b=0\n\
                         node $eif1_{f} = End i64x1 a=0 b=0\n\
                         node $k2_{f} = ConstI64 i64x1 const_i64=34\n\
                         node $q2_{f} = CmpEq maskx1 a=$c{f} b=$k2_{f}\n\
                         node $if2_{f} = If i64x1 a=$q2_{f} b=0\n\
                         node $t2_{f} = ConstI64 i64x1 const_i64=2\n\
                         node $st2_{f} = LocalSet i64x1 a=4 b=$t2_{f}\n\
                         node $br2_{f} = Br i64x1 a=2 b=0\n\
                         node $eif2_{f} = End i64x1 a=0 b=0\n\
                         node $k3_{f} = ConstI64 i64x1 const_i64=92\n\
                         node $q3_{f} = CmpEq maskx1 a=$c{f} b=$k3_{f}\n\
                         node $if3_{f} = If i64x1 a=$q3_{f} b=0\n\
                         node $t3_{f} = ConstI64 i64x1 const_i64=3\n\
                         node $st3_{f} = LocalSet i64x1 a=4 b=$t3_{f}\n\
                         node $br3_{f} = Br i64x1 a=2 b=0\n\
                         node $eif3_{f} = End i64x1 a=0 b=0\n\
                         node $k4_{f} = ConstI64 i64x1 const_i64=126\n\
                         node $q4_{f} = CmpGt maskx1 a=$c{f} b=$k4_{f}\n\
                         node $if4_{f} = If i64x1 a=$q4_{f} b=0\n\
                         node $t4_{f} = ConstI64 i64x1 const_i64=4\n\
                         node $st4_{f} = LocalSet i64x1 a=4 b=$t4_{f}\n\
                         node $br4_{f} = Br i64x1 a=2 b=0\n\
                         node $eif4_{f} = End i64x1 a=0 b=0\n"
                    ),
                    3 => format!(
                        // Always-true `< 300` paired with `== 10`
                        "node $k1_{f} = ConstI64 i64x1 const_i64=10\n\
                         node $q1_{f} = CmpEq maskx1 a=$c{f} b=$k1_{f}\n\
                         node $if1_{f} = If i64x1 a=$q1_{f} b=0\n\
                         node $t1_{f} = ConstI64 i64x1 const_i64=1\n\
                         node $st1_{f} = LocalSet i64x1 a=4 b=$t1_{f}\n\
                         node $br1_{f} = Br i64x1 a=2 b=0\n\
                         node $eif1_{f} = End i64x1 a=0 b=0\n\
                         node $k2_{f} = ConstI64 i64x1 const_i64=300\n\
                         node $q2_{f} = CmpLt maskx1 a=$c{f} b=$k2_{f}\n\
                         node $if2_{f} = If i64x1 a=$q2_{f} b=0\n\
                         node $t2_{f} = ConstI64 i64x1 const_i64=2\n\
                         node $st2_{f} = LocalSet i64x1 a=4 b=$t2_{f}\n\
                         node $br2_{f} = Br i64x1 a=2 b=0\n\
                         node $eif2_{f} = End i64x1 a=0 b=0\n"
                    ),
                    _ => format!(
                        // Dead `== 300` paired with live `== 65` ('A')
                        "node $k1_{f} = ConstI64 i64x1 const_i64=300\n\
                         node $q1_{f} = CmpEq maskx1 a=$c{f} b=$k1_{f}\n\
                         node $if1_{f} = If i64x1 a=$q1_{f} b=0\n\
                         node $t1_{f} = ConstI64 i64x1 const_i64=1\n\
                         node $st1_{f} = LocalSet i64x1 a=4 b=$t1_{f}\n\
                         node $br1_{f} = Br i64x1 a=2 b=0\n\
                         node $eif1_{f} = End i64x1 a=0 b=0\n\
                         node $k2_{f} = ConstI64 i64x1 const_i64=65\n\
                         node $q2_{f} = CmpEq maskx1 a=$c{f} b=$k2_{f}\n\
                         node $if2_{f} = If i64x1 a=$q2_{f} b=0\n\
                         node $t2_{f} = ConstI64 i64x1 const_i64=2\n\
                         node $st2_{f} = LocalSet i64x1 a=4 b=$t2_{f}\n\
                         node $br2_{f} = Br i64x1 a=2 b=0\n\
                         node $eif2_{f} = End i64x1 a=0 b=0\n"
                    ),
                };
                // Returns `i * 10 + tag` (tag = 0 when loop ended without match).
                let _ = write!(
                    rul,
                    "node $fn{f} = Func i64x1 a={f} b=0\n\
                     node $iv{f} = LocalGet i64x1 a=0\n\
                     node $init{f} = LocalSet i64x1 a=3 b=$iv{f}\n\
                     node $tz{f} = ConstI64 i64x1 const_i64=0\n\
                     node $tinit{f} = LocalSet i64x1 a=4 b=$tz{f}\n\
                     node $blk{f} = Block i64x1 a=0 b=0\n\
                     node $lp{f} = Loop i64x1 proof={loop_proof} a=0 b=0\n\
                     node $i{f} = LocalGet i64x1 a=3\n\
                     node $lim{f} = LocalGet i64x1 a=1\n\
                     node $cmp{f} = CmpLt maskx1 a=$i{f} b=$lim{f}\n\
                     node $not{f} = MaskNot maskx1 a=$cmp{f}\n\
                     node $bri{f} = BrIf i64x1 a=$not{f} b=1\n\
                     node $base{f} = LocalGet i64x1 a=2\n\
                     node $idx{f} = Add i64x1 a=$base{f} b=$i{f}\n\
                     node $u{f} = RegionLoad u8x1 a=0 b=$idx{f}\n\
                     node $c{f} = Cast i64x1 a=$u{f}\n\
                     {tests_ir}\
                     node $one{f} = ConstI64 i64x1 const_i64=1\n\
                     node $next{f} = Add i64x1 a=$i{f} b=$one{f}\n\
                     node $set{f} = LocalSet i64x1 a=3 b=$next{f}\n\
                     node $br{f} = Br i64x1 a=0 b=0\n\
                     node $elp{f} = End i64x1 a=0 b=0\n\
                     node $eblk{f} = End i64x1 a=0 b=0\n\
                     node $fi{f} = LocalGet i64x1 a=3\n\
                     node $ten{f} = ConstI64 i64x1 const_i64=10\n\
                     node $mul{f} = Mul i64x1 a=$fi{f} b=$ten{f}\n\
                     node $ft{f} = LocalGet i64x1 a=4\n\
                     node $res{f} = Add i64x1 a=$mul{f} b=$ft{f}\n\
                     node $end{f} = End i64x1 a=$res{f} b=1\n"
                );
            }
            ExportKind::ScanPreserveF64 => {
                // Holds 8 live f64 locals (4..=11) across a 4-test SIMD scan to verify
                // XMM2..XMM11 (x86_64) and V4..V7 (AArch64) are saved/restored.
                let mut fp_init = String::new();
                for k in 0..8usize {
                    let slot = 4 + k;
                    let val = (k + 1) * 100;
                    let _ = write!(
                        fp_init,
                        "node $fc{k}_{f} = ConstF64 f64x1 const={val}.0\n\
                         node $fs{k}_{f} = LocalSet f64x1 a={slot} b=$fc{k}_{f}\n"
                    );
                }
                let mut fp_sum = format!("node $fg0_{f} = LocalGet f64x1 a=4\n");
                for k in 1..8usize {
                    let slot = 4 + k;
                    let prev = k - 1;
                    let _ = write!(
                        fp_sum,
                        "node $fg{k}_{f} = LocalGet f64x1 a={slot}\n\
                         node $fa{k}_{f} = Add f64x1 a=$f{p}_{f} b=$fg{k}_{f}\n",
                        p = if prev == 0 {
                            "g0".to_owned()
                        } else {
                            format!("a{prev}")
                        }
                    );
                }
                let _ = write!(
                    rul,
                    "node $fn{f} = Func i64x1 a={f} b=0\n\
                     node $iv{f} = LocalGet i64x1 a=0\n\
                     node $init{f} = LocalSet i64x1 a=3 b=$iv{f}\n\
                     {fp_init}\
                     node $blk{f} = Block i64x1 a=0 b=0\n\
                     node $lp{f} = Loop i64x1 proof=0 a=0 b=0\n\
                     node $i{f} = LocalGet i64x1 a=3\n\
                     node $lim{f} = LocalGet i64x1 a=1\n\
                     node $cmp{f} = CmpLt maskx1 a=$i{f} b=$lim{f}\n\
                     node $not{f} = MaskNot maskx1 a=$cmp{f}\n\
                     node $bri{f} = BrIf i64x1 a=$not{f} b=1\n\
                     node $u{f} = RegionLoad u8x1 a=0 b=$i{f}\n\
                     node $c{f} = Cast i64x1 a=$u{f}\n\
                     node $k1_{f} = ConstI64 i64x1 const_i64=32\n\
                     node $q1_{f} = CmpLt maskx1 a=$c{f} b=$k1_{f}\n\
                     node $if1_{f} = If i64x1 a=$q1_{f} b=0\n\
                     node $br1_{f} = Br i64x1 a=2 b=0\n\
                     node $eif1_{f} = End i64x1 a=0 b=0\n\
                     node $k2_{f} = ConstI64 i64x1 const_i64=34\n\
                     node $q2_{f} = CmpEq maskx1 a=$c{f} b=$k2_{f}\n\
                     node $if2_{f} = If i64x1 a=$q2_{f} b=0\n\
                     node $br2_{f} = Br i64x1 a=2 b=0\n\
                     node $eif2_{f} = End i64x1 a=0 b=0\n\
                     node $k3_{f} = ConstI64 i64x1 const_i64=92\n\
                     node $q3_{f} = CmpEq maskx1 a=$c{f} b=$k3_{f}\n\
                     node $if3_{f} = If i64x1 a=$q3_{f} b=0\n\
                     node $br3_{f} = Br i64x1 a=2 b=0\n\
                     node $eif3_{f} = End i64x1 a=0 b=0\n\
                     node $k4_{f} = ConstI64 i64x1 const_i64=126\n\
                     node $q4_{f} = CmpGt maskx1 a=$c{f} b=$k4_{f}\n\
                     node $if4_{f} = If i64x1 a=$q4_{f} b=0\n\
                     node $br4_{f} = Br i64x1 a=2 b=0\n\
                     node $eif4_{f} = End i64x1 a=0 b=0\n\
                     node $one{f} = ConstI64 i64x1 const_i64=1\n\
                     node $next{f} = Add i64x1 a=$i{f} b=$one{f}\n\
                     node $set{f} = LocalSet i64x1 a=3 b=$next{f}\n\
                     node $br{f} = Br i64x1 a=0 b=0\n\
                     node $elp{f} = End i64x1 a=0 b=0\n\
                     node $eblk{f} = End i64x1 a=0 b=0\n\
                     {fp_sum}\
                     node $fsum_i{f} = Cast i64x1 a=$fa7_{f}\n\
                     node $fi{f} = LocalGet i64x1 a=3\n\
                     node $res{f} = Add i64x1 a=$fi{f} b=$fsum_i{f}\n\
                     node $end{f} = End i64x1 a=$res{f} b=1\n"
                );
            }
        }
    }

    rul.push_str("output $fn0\n");
    let program = assemble_rul(&rul).map_err(|e| format!("assemble: {e}"))?;
    verify_shared_library(&program).map_err(|e| format!("verify: {e}"))?;
    Ok(program)
}

#[derive(Debug, Clone)]
struct TestCase {
    export: usize,
    src: Vec<u8>,
    dst_len: usize,
    a0: i64,
    a1: i64,
    a2: i64,
    /// When true, place `src` right against a trailing `PROT_NONE` page on Linux.
    guard_tail: bool,
}

fn fill_plain(len: usize) -> Vec<u8> {
    // All printable ASCII excluding `"`, `\`, space, control, >126 ('a'..='z').
    (0..len)
        .map(|i| b'a' + u8::try_from(i % 26).unwrap_or(0))
        .collect()
}

fn fill_with_byte(len: usize, pos: usize, val: u8) -> Vec<u8> {
    let mut v = fill_plain(len);
    if let Some(slot) = v.get_mut(pos) {
        *slot = val;
    }
    v
}

fn export_idx(sym: &str) -> usize {
    EXPORTS
        .iter()
        .position(|e| e.sym == sym)
        .unwrap_or(usize::MAX)
}

fn build_cases() -> Vec<TestCase> {
    let mut cases = Vec::new();

    // 1. Form C (Cast-pair copy): cross-region, ConstData, same-slot + trap prefix parity.
    for (sym, has_src, is_same) in [
        ("cp_cast_rr", true, false),
        ("cp_cast_rr_lb17", true, false),
        ("cp_cast_cd", false, false),
        ("cp_cast_same_lb40", false, true),
    ] {
        let ex = export_idx(sym);
        for (src_len, dst_len, so, d_o, n) in [
            (64, 64, 0, 0, 0),
            (64, 64, 0, 0, 1),
            (64, 64, 0, 0, 15),
            (64, 64, 0, 0, 16),
            (64, 64, 0, 0, 17),
            (64, 64, 3, 5, 33),
            (64, 64, 0, 0, 48),
            (17, 64, 0, 0, 48), // src OOB vs lb17
            (64, 17, 0, 0, 48), // dst OOB vs lb17
            (18, 64, 0, 0, 48), // lb17 before src OOB
            (64, 18, 0, 0, 48), // lb17 before dst OOB
            (64, 64, -1, 0, 20),
            (64, 64, 0, -1, 20),
        ] {
            let src = if has_src {
                (0..src_len)
                    .map(|i| u8::try_from((i % 251) + 1).unwrap_or(1))
                    .collect()
            } else {
                Vec::new()
            };
            cases.push(TestCase {
                export: ex,
                src,
                dst_len,
                a0: so,
                a1: d_o,
                a2: n,
                guard_tail: true,
            });
            if is_same {
                // Forward & backward overlap cases.
                for (os, od, cnt) in [(0, 1, 50), (4, 5, 40), (5, 4, 40), (0, 24, 48)] {
                    cases.push(TestCase {
                        export: ex,
                        src: Vec::new(),
                        dst_len: 48,
                        a0: os,
                        a1: od,
                        a2: cnt,
                        guard_tail: false,
                    });
                }
            }
        }
    }

    // 2. Form F (`scan_f_ret` & `scan_f_br`): lengths 0..=64, offsets 0..=15, matches at start/mid/end,
    //    no-match, ch out of 0..=255, extreme ch (0, 255), guard pages on both sides.
    let f_ret = export_idx("scan_f_ret");
    let f_br = export_idx("scan_f_br");
    for len in 0..=64usize {
        // No match across full buffer (with trailing guard page).
        cases.push(TestCase {
            export: f_br,
            src: fill_plain(len),
            dst_len: 0,
            a0: 0,
            a1: i64::try_from(len).unwrap_or(0),
            a2: i64::from(b'Z'),
            guard_tail: true,
        });
        if len > 0 {
            // Match at first, middle, and very last byte.
            for pos in [0, len / 2, len - 1] {
                let target = if pos == len - 1 { 0xFF } else { b'Z' };
                cases.push(TestCase {
                    export: if pos.is_multiple_of(2) { f_ret } else { f_br },
                    src: fill_with_byte(len, pos, target),
                    dst_len: 0,
                    a0: 0,
                    a1: i64::try_from(len).unwrap_or(0),
                    a2: i64::from(target),
                    guard_tail: pos == len - 1,
                });
            }
        }
    }
    // Every start offset 0..=16 on len 49 and len 64, matching at start, +15, +16, last, and miss.
    for len in [16usize, 17, 31, 32, 33, 49, 64] {
        for off in 0..=16usize {
            if off > len {
                continue;
            }
            // No match
            cases.push(TestCase {
                export: f_br,
                src: fill_plain(len),
                dst_len: 0,
                a0: i64::try_from(off).unwrap_or(0),
                a1: i64::try_from(len).unwrap_or(0),
                a2: 0,
                guard_tail: off.is_multiple_of(2),
            });
            // Match at very last byte (and also put a matching byte BEFORE `off` to ensure it's ignored!)
            if off < len {
                let mut buf = fill_with_byte(len, len - 1, 0);
                if let Some(prev) = off.checked_sub(1).and_then(|p| buf.get_mut(p)) {
                    *prev = 0;
                }
                cases.push(TestCase {
                    export: f_br,
                    src: buf,
                    dst_len: 0,
                    a0: i64::try_from(off).unwrap_or(0),
                    a1: i64::try_from(len).unwrap_or(0),
                    a2: 0,
                    guard_tail: true,
                });
            }
        }
    }
    // Match placed AFTER `end` (must NOT be reported; `%i` must equal `end`).
    cases.push(TestCase {
        export: f_br,
        src: fill_with_byte(64, 25, b'Z'),
        dst_len: 0,
        a0: 0,
        a1: 25,
        a2: i64::from(b'Z'),
        guard_tail: true,
    });
    // Out-of-range `%ch` values must NEVER match (even when buffer contains low byte `ch & 0xFF`).
    for ch in [-1i64, -128, -256, 256, 257, 300, i64::MAX, i64::MIN] {
        let mut buf = fill_plain(48);
        let low_byte = u8::try_from(ch & 0xFF).unwrap_or(0);
        if let Some(slot) = buf.get_mut(5) {
            *slot = low_byte;
        }
        if let Some(slot) = buf.get_mut(20) {
            *slot = low_byte;
        }
        cases.push(TestCase {
            export: f_br,
            src: buf,
            dst_len: 0,
            a0: 0,
            a1: 48,
            a2: ch,
            guard_tail: true,
        });
    }
    // Zero-trip and OOB cases on `scan_f_br`.
    for (len, i_init, end, hit_pos) in [
        (32usize, 10i64, 10i64, None),
        (32, 20, 5, None),
        (32, 5, i64::MIN, None),
        (32, -1, 25, None),     // negative start -> trap 71
        (32, 0, 40, None),      // end > len, no match -> trap 71
        (32, 10, 40, None),     // partial tail OOB -> trap 71
        (32, 0, 40, Some(31)),  // match at last valid byte BEFORE OOB -> succeeds!
        (32, 20, 50, Some(31)), // match in tail chunk BEFORE OOB -> succeeds!
        (10, 0, 30, None),      // len < 16, end > len -> trap 71
        (10, 0, 30, Some(9)),   // len < 16, match before OOB -> succeeds!
        (48, 48, 64, None),     // start == len -> trap 71
    ] {
        let src = match hit_pos {
            Some(p) => fill_with_byte(len, p, b'Z'),
            None => fill_plain(len),
        };
        cases.push(TestCase {
            export: f_br,
            src,
            dst_len: 0,
            a0: i_init,
            a1: end,
            a2: i64::from(b'Z'),
            guard_tail: true,
        });
    }

    // 3. Trap 70 vs Trap 71 priority matrix on `scan_f_lb20` (LoopBound = 20).
    let f_lb20 = export_idx("scan_f_lb20");
    for (len, i_init, end, hit_pos) in [
        (64usize, 0i64, 20i64, None), // trips == bound_hi == 20 -> succeeds, %i = 20
        (64, 0, 21, None),            // trips = 21 > 20 -> trap 70
        (64, 0, 25, Some(19)),        // match at k = 19 (< 20) -> succeeds, %i = 19
        (64, 0, 25, Some(20)), // match at k = 20 (== bound_hi, exits before Br 0!) -> succeeds!
        (64, 0, 25, Some(21)), // match at k = 21 -> trap 70 BEFORE seeing k=21
        (20, 0, 25, None), // bytes_left = 20 == bound_hi -> iter 20 hits OOB BEFORE Br 0 -> trap 71!
        (21, 0, 25, None), // bytes_left = 21 > bound_hi -> iter 20 loads valid byte, hits Br 0 -> trap 70!
        (19, 0, 25, None), // bytes_left = 19 < bound_hi -> trap 71
        (19, 0, 25, Some(18)), // match at 18 -> succeeds
        (64, 15, 35, None), // i_init=15, trips=20 -> succeeds, %i=35
        (64, 15, 36, None), // i_init=15, trips=21 -> trap 70
        (35, 15, 45, None), // i_init=15, bytes_left=20 -> trap 71
        (36, 15, 45, None), // i_init=15, bytes_left=21 -> trap 70
        (64, 15, 45, Some(35)), // i_init=15, match at k=20 (idx 35) -> succeeds!
    ] {
        let src = match hit_pos {
            Some(p) => fill_with_byte(len, p, b'Z'),
            None => fill_plain(len),
        };
        cases.push(TestCase {
            export: f_lb20,
            src,
            dst_len: 0,
            a0: i_init,
            a1: end,
            a2: i64::from(b'Z'),
            guard_tail: true,
        });
    }

    // 4. `scan_f_base` (base + i addressing, including negative base and overflow).
    let f_base = export_idx("scan_f_base");
    for (len, base, end, hit_pos) in [
        (64usize, 7i64, 40i64, Some(30)),
        (64, 7, 40, None),
        (64, 50, 20, None),           // base + 14 = 64 -> trap 71
        (64, 50, 20, Some(63)),       // match at i=13 (idx 63) -> succeeds
        (64, -5, 25, None),           // negative base -> trap 71
        (64, i64::MAX - 3, 20, None), // overflow -> trap 71
    ] {
        let src = match hit_pos {
            Some(p) => fill_with_byte(len, p, b'Z'),
            None => fill_plain(len),
        };
        cases.push(TestCase {
            export: f_base,
            src,
            dst_len: 0,
            a0: base,
            a1: end,
            a2: i64::from(b'Z'),
            guard_tail: true,
        });
    }

    // 5. `ConstData` scan (unbounded + bounded).
    let f_cd = export_idx("scan_f_cd");
    let f_cd_lb = export_idx("scan_f_cd_lb20");
    let cd_len = i64::try_from(CONST_HAYSTACK.len()).unwrap_or(0);
    for (ex, i_init, end, ch) in [
        (f_cd, 0, cd_len, i64::from(b'\r')),
        (f_cd, 0, cd_len, i64::from(b'\\')),
        (f_cd, 0, cd_len, i64::from(b'-')),
        (f_cd, 0, cd_len, i64::from(b'!')),
        (f_cd, 10, cd_len + 5, i64::from(b'!')), // OOB trap 71
        (f_cd, 10, cd_len + 5, i64::from(b'-')), // match before OOB -> succeeds
        (f_cd_lb, 0, 20, i64::from(b'!')),       // trips == 20 -> succeeds
        (f_cd_lb, 0, 25, i64::from(b'!')),       // trap 70
        (f_cd_lb, 22, 60, i64::from(b'\r')),     // match at 40 (k=18 < 20) -> succeeds
        (f_cd_lb, 20, 60, i64::from(b'\r')),     // match at 40 (k=20 == bound_hi) -> succeeds
        (f_cd_lb, 19, 60, i64::from(b'\r')),     // match at 40 (k=21 > bound_hi) -> trap 70
        (f_cd_lb, cd_len - 20, cd_len + 5, i64::from(b'!')), // bytes_left=20 -> trap 71
        (f_cd_lb, cd_len - 21, cd_len + 5, i64::from(b'!')), // bytes_left=21 -> trap 70
    ] {
        cases.push(TestCase {
            export: ex,
            src: Vec::new(),
            dst_len: 0,
            a0: i_init,
            a1: end,
            a2: ch,
            guard_tail: false,
        });
    }

    // 6. Form S (2, 3, and 4 tests, including boundary bytes 0, 31, 32, 33, 34, 91, 92, 93, 126, 127, 255).
    let s2 = export_idx("scan_s2_crlf_lb20");
    let s3 = export_idx("scan_s3_ws");
    let s4 = export_idx("scan_s4_json");
    let s4_lb = export_idx("scan_s4_json_lb20");
    let s_always = export_idx("scan_always_true");
    let s_dead = export_idx("scan_dead_plus_live");
    let s_f64 = export_idx("scan_preserve_f64");

    // 4-test JSON scan: every boundary byte at multiple positions (0, 15, 16, 17, 31, 47).
    for byte in [
        0u8, 1, 9, 10, 31, 32, 33, 34, 35, 91, 92, 93, 125, 126, 127, 128, 254, 255,
    ] {
        for pos in [0usize, 15, 16, 17, 31, 47] {
            cases.push(TestCase {
                export: s4,
                src: fill_with_byte(48, pos, byte),
                dst_len: 0,
                a0: 0,
                a1: 48,
                a2: 0,
                guard_tail: pos == 47,
            });
        }
    }
    // 3-test scan (`< 32`, `== 32`, `== 9`): byte 9 matches BOTH `< 32` (tag 1) AND `== 9` (tag 3) -> must report tag 1!
    for (byte, pos) in [(9u8, 23usize), (32, 23), (0, 39), (31, 40), (33, 40)] {
        cases.push(TestCase {
            export: s3,
            src: fill_with_byte(48, pos, byte),
            dst_len: 0,
            a0: 3,
            a1: 48,
            a2: 0,
            guard_tail: true,
        });
    }
    // 2-test CRLF + 4-test JSON bounded trap 70/71 priority.
    for ex in [s2, s4_lb] {
        let hit_byte = if ex == s2 { b'\n' } else { b'"' };
        for (len, i_init, end, base, hit_pos) in [
            (64usize, 0i64, 20i64, 0i64, None),
            (64, 0, 21, 0, None),
            (64, 0, 25, 0, Some(20)),
            (64, 0, 25, 0, Some(21)),
            (20, 0, 25, 0, None),      // trap 71
            (21, 0, 25, 0, None),      // trap 70
            (40, 2, 25, 10, Some(28)), // base=10, i=18 -> idx 28, k=16
            (40, 2, 40, 10, None),     // base=10, i=2 -> start=12, bytes_left=28 > 20 -> trap 70
            (32, 2, 40, 10, None),     // base=10, i=2 -> start=12, bytes_left=20 == 20 -> trap 71
        ] {
            let src = match hit_pos {
                Some(p) => fill_with_byte(len, p, hit_byte),
                None => fill_plain(len),
            };
            cases.push(TestCase {
                export: ex,
                src,
                dst_len: 0,
                a0: i_init,
                a1: end,
                a2: base,
                guard_tail: true,
            });
        }
    }
    // Always-true `< 300` test must stop at byte 0 with tag 2 (or tag 1 if byte 0 is `\n`), NOT scan past!
    cases.push(TestCase {
        export: s_always,
        src: fill_with_byte(48, 30, b'\n'),
        dst_len: 0,
        a0: 0,
        a1: 48,
        a2: 0,
        guard_tail: true,
    });
    cases.push(TestCase {
        export: s_always,
        src: fill_with_byte(48, 0, b'\n'),
        dst_len: 0,
        a0: 0,
        a1: 48,
        a2: 0,
        guard_tail: true,
    });
    // Dead `== 300` + live `== 65` ('A')
    cases.push(TestCase {
        export: s_dead,
        src: fill_with_byte(48, 29, b'A'),
        dst_len: 0,
        a0: 0,
        a1: 48,
        a2: 0,
        guard_tail: true,
    });
    cases.push(TestCase {
        export: s_dead,
        src: fill_plain(48),
        dst_len: 0,
        a0: 0,
        a1: 48,
        a2: 0,
        guard_tail: true,
    });
    // F64 register preservation across 4-test SIMD scan (hit + miss + short).
    for (len, hit_pos) in [(80usize, Some(53)), (80, None), (10, Some(4))] {
        let src = match hit_pos {
            Some(p) => fill_with_byte(len, p, b'\\'),
            None => fill_plain(len),
        };
        cases.push(TestCase {
            export: s_f64,
            src,
            dst_len: 0,
            a0: 0,
            a1: i64::try_from(len).unwrap_or(0),
            a2: 0,
            guard_tail: true,
        });
    }

    cases
}

fn format_line(status: i32, bits: u64, dst: &[u8]) -> String {
    let mut out = format!("status={status} bits={bits} dst=");
    for b in dst {
        let _ = write!(out, "{b:02x}");
    }
    out
}

fn tier0_line(program: &RulProgram, case: &TestCase) -> Result<String, String> {
    let e = EXPORTS.get(case.export).ok_or("bad export")?;
    let mut dst = if e.kind == ExportKind::CopyCastSame {
        (0..case.dst_len)
            .map(|i| u8::try_from((i % 251) + 3).unwrap_or(3))
            .collect()
    } else {
        vec![DST_FILL; case.dst_len]
    };
    let mut args = Vec::with_capacity(5);
    match e.kind {
        ExportKind::CopyCastRr => {
            args.push(Tier0ExportArg::BufRo(&case.src));
            args.push(Tier0ExportArg::BufMut(&mut dst));
        }
        ExportKind::CopyCastCd | ExportKind::CopyCastSame => {
            args.push(Tier0ExportArg::BufMut(&mut dst));
        }
        ExportKind::ScanFind | ExportKind::ScanRange | ExportKind::ScanPreserveF64 => {
            args.push(Tier0ExportArg::BufRo(&case.src));
        }
        ExportKind::ScanConst => {}
    }
    args.push(Tier0ExportArg::I64(case.a0));
    args.push(Tier0ExportArg::I64(case.a1));
    args.push(Tier0ExportArg::I64(case.a2));
    let res = execute_tier0_export_call(program, e.sym, &mut args)
        .map_err(|err| format!("tier0 {} {case:?}: {err}", e.sym))?;
    drop(args);
    Ok(format_line(res.status, res.bits, &dst))
}

fn render_host(cases: &[TestCase]) -> String {
    let mut c = String::from(
        r#"#ifdef _WIN32
#include <windows.h>
#define DL_OPEN(p) ((void *)LoadLibraryA(p))
#define DL_SYM(h, s) ((void *)GetProcAddress((HMODULE)(h), (s)))
#else
#include <dlfcn.h>
#include <sys/mman.h>
#include <unistd.h>
#define DL_OPEN(p) dlopen((p), RTLD_NOW | RTLD_LOCAL)
#define DL_SYM(h, s) dlsym((h), (s))
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "parity.h"

#define PAD 64
typedef rul_abi_result_t (*fn_rr_t)(const rul_slice_t *, rul_slice_mut_t *, int64_t, int64_t, int64_t);
typedef rul_abi_result_t (*fn_mut_t)(rul_slice_mut_t *, int64_t, int64_t, int64_t);
typedef rul_abi_result_t (*fn_ro_t)(const rul_slice_t *, int64_t, int64_t, int64_t);
typedef rul_abi_result_t (*fn_i_t)(int64_t, int64_t, int64_t);

static const unsigned char SRC_POOL[] = {
"#,
    );
    let mut offsets = Vec::with_capacity(cases.len());
    let mut cur_off = 0usize;
    for case in cases {
        offsets.push(cur_off);
        for &b in &case.src {
            let _ = write!(c, "{b},");
        }
        cur_off += case.src.len();
    }
    if cur_off == 0 {
        c.push('0');
    }
    c.push_str(
        r#"};

typedef struct {
    const char *sym;
    int kind;
    size_t src_off, src_len, dst_len;
    uint64_t a0, a1, a2;
    int guard_tail;
} case_t;

static const case_t CASES[] = {
"#,
    );
    for (case, &off) in cases.iter().zip(&offsets) {
        let Some(e) = EXPORTS.get(case.export) else {
            continue;
        };
        let kind_id = match e.kind {
            ExportKind::CopyCastRr => 0,
            ExportKind::CopyCastCd => 1,
            ExportKind::CopyCastSame => 2,
            ExportKind::ScanFind | ExportKind::ScanRange | ExportKind::ScanPreserveF64 => 3,
            ExportKind::ScanConst => 4,
        };
        let _ = writeln!(
            c,
            "    {{\"{}\", {kind_id}, {off}, {}, {}, {}ULL, {}ULL, {}ULL, {}}},",
            e.sym,
            case.src.len(),
            case.dst_len,
            case.a0.cast_unsigned(),
            case.a1.cast_unsigned(),
            case.a2.cast_unsigned(),
            i32::from(case.guard_tail),
        );
    }
    let _ = write!(
        c,
        r#"}};

int main(int argc, char **argv) {{
    static unsigned char dst_mem[4096 + 2 * PAD];
    if (argc != 2) return 1;
    void *h = DL_OPEN(argv[1]);
    if (!h) return 2;
#ifndef _WIN32
#ifndef MAP_ANONYMOUS
#define MAP_ANONYMOUS MAP_ANON
#endif
    long pg_l = sysconf(_SC_PAGESIZE);
    size_t pg = pg_l > 0 ? (size_t)pg_l : 4096;
    unsigned char *arena = mmap(NULL, 3 * pg, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (arena == MAP_FAILED) return 10;
    if (mprotect(arena, pg, PROT_NONE) != 0) return 11;
    if (mprotect(arena + 2 * pg, pg, PROT_NONE) != 0) return 12;
    unsigned char *mid_page = arena + pg;
#else
    static unsigned char fallback_page[4096];
    size_t pg = 4096;
    unsigned char *mid_page = fallback_page;
#endif
    for (size_t k = 0; k < sizeof CASES / sizeof CASES[0]; k++) {{
        const case_t *t = &CASES[k];
        unsigned char *src = t->guard_tail ? (mid_page + pg - t->src_len) : mid_page;
        if (t->src_len > 0) memcpy(src, SRC_POOL + t->src_off, t->src_len);
        unsigned char *dst = dst_mem + PAD;
        memset(dst_mem, 0xA5, sizeof dst_mem);
        for (size_t i = 0; i < t->dst_len; i++)
            dst[i] = t->kind == 2 ? (unsigned char)(i % 251 + 3) : {DST_FILL};
        rul_slice_t s = {{ src, t->src_len }};
        rul_slice_mut_t d = {{ dst, t->dst_len }};
        void *f = DL_SYM(h, t->sym);
        if (!f) return 3;
        rul_abi_result_t r;
        if (t->kind == 0)
            r = ((fn_rr_t)f)(&s, &d, (int64_t)t->a0, (int64_t)t->a1, (int64_t)t->a2);
        else if (t->kind == 1 || t->kind == 2)
            r = ((fn_mut_t)f)(&d, (int64_t)t->a0, (int64_t)t->a1, (int64_t)t->a2);
        else if (t->kind == 3)
            r = ((fn_ro_t)f)(&s, (int64_t)t->a0, (int64_t)t->a1, (int64_t)t->a2);
        else
            r = ((fn_i_t)f)((int64_t)t->a0, (int64_t)t->a1, (int64_t)t->a2);
        for (size_t i = 0; i < PAD; i++)
            if (dst_mem[i] != 0xA5 || dst[t->dst_len + i] != 0xA5) return 4;
        if (t->src_len > 0 && memcmp(src, SRC_POOL + t->src_off, t->src_len) != 0) return 5;
        printf("status=%d bits=%llu dst=", (int)r.status, (unsigned long long)r.bits);
        for (size_t i = 0; i < t->dst_len; i++) printf("%02x", dst[i]);
        printf("\n");
    }}
    return 0;
}}
"#
    );
    c
}

fn run_parity_suite(program: &RulProgram, tag: &str) -> Result<(), String> {
    let cases = build_cases();
    let expected = cases
        .iter()
        .map(|case| tier0_line(program, case))
        .collect::<Result<Vec<_>, _>>()?;

    let dir = std::env::temp_dir().join(format!("rul_gh129_{tag}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).map_err(|e| format!("create_dir_all: {e}"))?;
    let lib = dir.join(format!(
        "libparity.{}",
        AotTarget::host().shared_lib_extension()
    ));
    compile_shared_lib_elf64_for_target(program, &lib, AotTarget::host())
        .map_err(|e| format!("compile shared library ({tag}): {e}"))?;
    let header = generate_c_header(program).map_err(|e| format!("header: {e}"))?;
    fs::write(dir.join("parity.h"), header).map_err(|e| format!("write header: {e}"))?;
    let host_c = dir.join("host.c");
    fs::write(&host_c, render_host(&cases)).map_err(|e| format!("write host: {e}"))?;
    let host_bin = dir.join(if cfg!(windows) { "host.exe" } else { "host" });
    let compilers: &[&str] = if cfg!(windows) {
        &["clang", "gcc", "cc"]
    } else {
        &["cc", "clang", "gcc"]
    };
    let compiled = compilers
        .iter()
        .find_map(|cc| {
            let mut cmd = Command::new(cc);
            cmd.arg(&host_c).arg("-o").arg(&host_bin);
            if !cfg!(windows) {
                cmd.arg("-ldl");
            }
            cmd.output().ok()
        })
        .ok_or("no C compiler (cc/clang/gcc) found")?;
    if !compiled.status.success() {
        let _ = fs::remove_dir_all(&dir);
        return Err(format!(
            "cc failed:\n{}",
            String::from_utf8_lossy(&compiled.stderr)
        ));
    }
    let mut run_cmd = Command::new(&host_bin);
    run_cmd.arg(&lib);
    let run = crate::test_exec_retry::output_retry_etxtbsy(&mut run_cmd)
        .map_err(|e| format!("run host: {e}"))?;
    let _ = fs::remove_dir_all(&dir);
    if !run.status.success() {
        return Err(format!(
            "C host ({tag}) failed with status {:?} (stderr: {})",
            run.status,
            String::from_utf8_lossy(&run.stderr)
        ));
    }

    let stdout = String::from_utf8_lossy(&run.stdout);
    let actual: Vec<&str> = stdout.lines().collect();
    assert_eq!(actual.len(), cases.len(), "host ({tag}) short output");
    let mismatches: Vec<String> = cases
        .iter()
        .zip(&expected)
        .zip(&actual)
        .filter(|((_, want), got)| want.as_str() != **got)
        .map(|((case, want), got)| {
            let sym = EXPORTS.get(case.export).map_or("?", |e| e.sym);
            format!(
                "{tag}/{sym} len={} a=({}, {}, {}) guard_tail={}\n  tier0: {want}\n  aot:   {got}",
                case.src.len(),
                case.a0,
                case.a1,
                case.a2,
                case.guard_tail
            )
        })
        .collect();
    assert!(
        mismatches.is_empty(),
        "{tag}: {} of {} cases diverged from Tier 0, first 8:\n{}",
        mismatches.len(),
        cases.len(),
        mismatches
            .iter()
            .take(8)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
    Ok(())
}

#[test]
fn test_bulk_scan_const_classification_and_detector_coverage() -> Result<(), String> {
    // 1. Unit-check `BulkScanTest::from_const` boundary classifications.
    assert_eq!(
        BulkScanTest::from_const(Opcode::CmpLt, 300, true),
        Some(ConstScanTest::Always)
    );
    assert_eq!(
        BulkScanTest::from_const(Opcode::CmpLt, 256, true),
        Some(ConstScanTest::Always)
    );
    assert_eq!(
        BulkScanTest::from_const(Opcode::CmpGt, -1, true),
        Some(ConstScanTest::Always)
    );
    assert_eq!(
        BulkScanTest::from_const(Opcode::CmpLt, 0, true),
        Some(ConstScanTest::Never)
    );
    assert_eq!(
        BulkScanTest::from_const(Opcode::CmpGt, 255, true),
        Some(ConstScanTest::Never)
    );
    assert_eq!(
        BulkScanTest::from_const(Opcode::CmpEq, 256, true),
        Some(ConstScanTest::Never)
    );
    assert_eq!(
        BulkScanTest::from_const(Opcode::CmpLt, 32, true),
        Some(ConstScanTest::Range(BulkScanTest::Range {
            lo: 0,
            span: 31
        }))
    );
    assert_eq!(
        BulkScanTest::from_const(Opcode::CmpGt, 126, true),
        Some(ConstScanTest::Range(BulkScanTest::Range {
            lo: 127,
            span: 128
        }))
    );
    assert_eq!(
        BulkScanTest::from_const(Opcode::CmpGt, 32, false),
        Some(ConstScanTest::Range(BulkScanTest::Range {
            lo: 0,
            span: 31
        }))
    );
    assert_eq!(
        BulkScanTest::from_const(Opcode::CmpLt, 126, false),
        Some(ConstScanTest::Range(BulkScanTest::Range {
            lo: 127,
            span: 128
        }))
    );

    // 2. Verify `detect_bulk_u8_loop` and `lint_program` agree on plain and optimized libraries.
    let plain = build_library()?;
    let (opt, _) = optimize_program(&plain).map_err(|e| format!("optimize: {e}"))?;
    verify_shared_library(&opt).map_err(|e| format!("verify opt: {e}"))?;

    for (label, prog) in [("plain", &plain), ("opt", &opt)] {
        let lint = lint_program(prog, None);
        let eligible_funcs: Vec<u16> = lint
            .scalar_byte_loop
            .loops
            .iter()
            .filter(|f| f.aot_bulk_fast_path_eligible)
            .filter_map(|f| f.func_id)
            .collect();
        // Every export except `scan_always_true` (always-true `< 300`) must be recognized.
        let always_id = u16::try_from(export_idx("scan_always_true")).unwrap_or(u16::MAX);
        assert!(
            !eligible_funcs.contains(&always_id),
            "{label}: scan_always_true must not be eligible"
        );
        for (idx, e) in EXPORTS.iter().enumerate() {
            if e.sym == "scan_always_true" {
                continue;
            }
            let fid = u16::try_from(idx).unwrap_or(u16::MAX);
            assert!(
                eligible_funcs.contains(&fid),
                "{label}: lint missed canonical bulk loop in {} (func {fid})",
                e.sym
            );
        }

        // Direct `detect_bulk_u8_loop` check per function unit.
        let mut regions = [None; 64];
        for r in regions.iter_mut().take(3) {
            *r = Some(AotRegionDecl {
                elem: ElemType::U8,
                role: RegionRole::Plain,
                min_len: 0,
                max_len: 4096,
            });
        }
        let mut func_sigs: Vec<Option<FuncSigInfo>> = vec![None; EXPORTS.len()];
        for proof in &prog.proofs {
            if let Some(sig) = proof.decode_func_sig() {
                if let Some(slot) = func_sigs.get_mut(usize::from(sig.func_id)) {
                    *slot = Some(sig);
                }
            }
        }
        let tables = AotDispatchTables {
            const_segs: vec![AotConstSeg {
                offset: 0,
                len: u32::try_from(CONST_HAYSTACK.len()).unwrap_or(0),
            }],
            br_tables: Vec::new(),
            call_tables: Vec::new(),
            chans: [None; 64],
            task_table_offset: 0,
            shared_trap_code_offset: 0,
            has_task_table: false,
            total_chan_bytes: 0,
            ffi_meta: FfiMetadata::default(),
            pthread_create_got_id: None,
            pthread_join_got_id: None,
            shared_lib: true,
            func_proof_windows: Vec::new(),
        };
        let scan = ScProgramFlags::scan_program(prog).map_err(|e| format!("scan {label}: {e}"))?;
        let mut scratch = ScUnitScratch::new(scan.flags);
        for &(fid, fn_start, fn_end, _) in &scan.func_spans {
            let Some(unit) = prog.nodes.get(fn_start..=fn_end) else {
                break;
            };
            let cur_sig = func_sigs.get(fid).copied().flatten();
            sc_analyze_unit(
                unit,
                &regions,
                &func_sigs,
                &tables,
                cur_sig,
                None,
                &mut scratch,
            )
            .map_err(|e| format!("analyze {label} func {fid}: {e}"))?;
            let mut detected = None;
            for (i, f) in unit.iter().enumerate() {
                if f.opcode == Opcode::Loop {
                    let loop_end = scratch.nodes.get(i).map_or(0, |n| n.aux as usize);
                    detected = detect_bulk_u8_loop(
                        unit, &scratch, &regions, prog, &tables, cur_sig, i, loop_end,
                    );
                }
            }
            let sym = EXPORTS.get(fid).map_or("?", |e| e.sym);
            match sym {
                "scan_always_true" => assert!(
                    detected.is_none(),
                    "{label}: scan_always_true must be rejected by detect_bulk_u8_loop"
                ),
                "cp_cast_rr" | "cp_cast_rr_lb17" | "cp_cast_cd" | "cp_cast_same_lb40" => {
                    assert!(
                        matches!(detected.map(|d| d.kind), Some(BulkU8LoopKind::Copy { .. })),
                        "{label}: {sym} must match BulkU8LoopKind::Copy"
                    );
                }
                "scan_f_cd" | "scan_f_cd_lb20" => {
                    assert!(
                        matches!(
                            detected.map(|d| d.kind),
                            Some(BulkU8LoopKind::Scan {
                                src: BulkByteSrc::ConstData(0),
                                count: 1,
                                ..
                            })
                        ),
                        "{label}: {sym} must match ConstData Scan(1)"
                    );
                }
                "scan_s2_crlf_lb20" => {
                    assert!(
                        matches!(
                            detected.map(|d| d.kind),
                            Some(BulkU8LoopKind::Scan { count: 2, .. })
                        ),
                        "{label}: {sym} must match Scan(2)"
                    );
                }
                "scan_s3_ws" => {
                    assert!(
                        matches!(
                            detected.map(|d| d.kind),
                            Some(BulkU8LoopKind::Scan { count: 3, .. })
                        ),
                        "{label}: {sym} must match Scan(3)"
                    );
                }
                "scan_s4_json" | "scan_s4_json_lb20" | "scan_preserve_f64" => {
                    assert!(
                        matches!(
                            detected.map(|d| d.kind),
                            Some(BulkU8LoopKind::Scan { count: 4, .. })
                        ),
                        "{label}: {sym} must match Scan(4)"
                    );
                }
                "scan_dead_plus_live" => {
                    assert!(
                        matches!(
                            detected.map(|d| d.kind),
                            Some(BulkU8LoopKind::Scan { count: 1, .. })
                        ),
                        "{label}: {sym} must fold dead test and match Scan(1)"
                    );
                }
                _ => {
                    assert!(
                        matches!(
                            detected.map(|d| d.kind),
                            Some(BulkU8LoopKind::Scan { count: 1, .. })
                        ),
                        "{label}: {sym} must match Scan(1)"
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn test_bulk_scan_and_cast_copy_parity_plain_and_optimized() -> Result<(), String> {
    let plain = build_library()?;
    run_parity_suite(&plain, "plain")?;

    let (opt, _) = optimize_program(&plain).map_err(|e| format!("optimize: {e}"))?;
    verify_shared_library(&opt).map_err(|e| format!("verify opt: {e}"))?;
    run_parity_suite(&opt, "opt")?;
    Ok(())
}

#[test]
fn test_bulk_scan_cross_arch_codegen_and_disassembly() -> Result<(), String> {
    let plain = build_library()?;
    let (opt, _) = optimize_program(&plain).map_err(|e| format!("optimize: {e}"))?;
    let dir = std::env::temp_dir().join(format!("rul_gh129_disasm_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).map_err(|e| format!("create_dir_all: {e}"))?;

    let has_objdump = Command::new("llvm-objdump")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success());

    for (label, prog) in [("plain", &plain), ("opt", &opt)] {
        let a64_lib = dir.join(format!("libscan_{label}_a64.so"));
        compile_shared_lib_elf64_for_target(prog, &a64_lib, AotTarget::AArch64Linux)
            .map_err(|e| format!("aarch64 compile ({label}): {e}"))?;

        let x64_lib = dir.join(format!("libscan_{label}_x64.so"));
        compile_shared_lib_elf64_for_target(prog, &x64_lib, AotTarget::X86_64Linux)
            .map_err(|e| format!("x86_64 compile ({label}): {e}"))?;

        if has_objdump {
            let out_a64 = Command::new("llvm-objdump")
                .args(["--arch=aarch64", "-d"])
                .arg(&a64_lib)
                .output()
                .map_err(|e| format!("llvm-objdump a64: {e}"))?;
            assert!(
                out_a64.status.success(),
                "llvm-objdump aarch64 failed: {}",
                String::from_utf8_lossy(&out_a64.stderr)
            );
            let dis_a64 = String::from_utf8_lossy(&out_a64.stdout);
            assert!(
                !dis_a64.contains("<unknown>") && !dis_a64.contains("\tudf"),
                "AArch64 ({label}) disassembly contains unknown/udf instruction"
            );
            for mnemonic in ["dup", "cmhs", "shrn", "rbit", "clz"] {
                let found = dis_a64
                    .lines()
                    .any(|line| line.split_whitespace().any(|tok| tok == mnemonic));
                assert!(
                    found,
                    "AArch64 ({label}) disassembly missing expected NEON scan mnemonic `{mnemonic}`"
                );
            }

            let out_x64 = Command::new("llvm-objdump")
                .arg("-d")
                .arg(&x64_lib)
                .output()
                .map_err(|e| format!("llvm-objdump x64: {e}"))?;
            assert!(
                out_x64.status.success(),
                "llvm-objdump x86_64 failed: {}",
                String::from_utf8_lossy(&out_x64.stderr)
            );
            let dis_x64 = String::from_utf8_lossy(&out_x64.stdout);
            assert!(
                !dis_x64.contains("<unknown>") && !dis_x64.contains("\tud2"),
                "x86_64 ({label}) disassembly contains unknown/ud2 instruction"
            );
            for mnemonic in ["pminub", "pcmpeqb", "pmovmskb", "bsf"] {
                assert!(
                    dis_x64.contains(mnemonic),
                    "x86_64 ({label}) disassembly missing expected SSE2 scan mnemonic `{mnemonic}`"
                );
            }
        }
    }
    let _ = fs::remove_dir_all(&dir);
    Ok(())
}
