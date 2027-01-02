//! Regression tests for Issue #125: a trapping bulk `u8x1` copy must leave exactly the same
//! caller-visible bytes as the `Tier 0` reference oracle.
//!
//! The observable surface is an `RLFX` shared library (`.so` / `.dylib` / `.dll`) driven by a C
//! host: after a `70` / `71` trap the host still owns the destination buffer and can inspect the
//! prefix written before the trap.

use std::fmt::Write as _;
use std::fs;
use std::process::Command;

use crate::aot::{compile_shared_lib_elf64_for_target, generate_c_header, AotTarget};
use crate::bytecode::RulProgram;
use crate::engine::{execute_tier0_export_call, Tier0ExportArg};
use crate::transpiler::assemble_rul;
use crate::verifier::verify_shared_library;

const PAYLOAD: &str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789abcdefghijklmnopqrstuvwxyz+-";
const DST_FILL: u8 = 0xEE;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Shape {
    /// `buf_ro(0)` -> `buf_mut(1)`.
    RegionToRegion,
    /// `ConstData` -> `buf_mut(1)`.
    ConstToRegion,
    /// Overlapping copy inside `buf_mut(2)`.
    SameSlot,
}

struct Export {
    sym: &'static str,
    shape: Shape,
    loop_bound: Option<u32>,
}

const EXPORTS: &[Export] = &[
    Export {
        sym: "cp_rr",
        shape: Shape::RegionToRegion,
        loop_bound: None,
    },
    Export {
        sym: "cp_rr_lb17",
        shape: Shape::RegionToRegion,
        loop_bound: Some(17),
    },
    Export {
        sym: "cp_rr_lb40",
        shape: Shape::RegionToRegion,
        loop_bound: Some(40),
    },
    Export {
        sym: "cp_cd",
        shape: Shape::ConstToRegion,
        loop_bound: None,
    },
    Export {
        sym: "cp_cd_lb17",
        shape: Shape::ConstToRegion,
        loop_bound: Some(17),
    },
    Export {
        sym: "cp_same",
        shape: Shape::SameSlot,
        loop_bound: None,
    },
    Export {
        sym: "cp_same_lb40",
        shape: Shape::SameSlot,
        loop_bound: Some(40),
    },
];

#[derive(Debug, Clone, Copy)]
struct Case {
    export: usize,
    src_len: usize,
    dst_len: usize,
    src_off: i64,
    dst_off: i64,
    count: i64,
}

/// Every export takes `(src_off, dst_off, count)` in locals `0..3` and returns the final `i`
/// (local `3`).
fn build_library() -> Result<RulProgram, String> {
    let mut rul = format!("cap DIVERGE\ndata seg 0 \"{PAYLOAD}\"\n");
    for (f, e) in EXPORTS.iter().enumerate() {
        let params = match e.shape {
            Shape::RegionToRegion => "buf_ro(0),buf_mut(1)",
            Shape::ConstToRegion => "buf_mut(1)",
            Shape::SameSlot => "buf_mut(2)",
        };
        let _ = writeln!(
            rul,
            "c_export {f} func={f} sym=\"{}\" params={params},i64,i64,i64 ret=i64",
            e.sym
        );
    }
    // Loop proof references are 1-based table positions; the `data seg` directive owns position 1.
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
        let effects: &[(u32, &str)] = match e.shape {
            Shape::RegionToRegion => &[(0, "leased"), (1, "owned")],
            Shape::ConstToRegion => &[(1, "owned")],
            Shape::SameSlot => &[(2, "owned")],
        };
        for (slot, state) in effects {
            proof(
                &mut rul,
                format!("rule=func_region_effect func={f} slot={slot} pre={state} post={state}"),
            );
        }
    }
    for (f, (e, loop_proof)) in EXPORTS.iter().zip(loop_proofs).enumerate() {
        let (load, dst_slot) = match e.shape {
            Shape::RegionToRegion => ("RegionLoad u8x1 a=0", 1),
            Shape::ConstToRegion => ("ConstDataLoad u8x1 a=0", 1),
            Shape::SameSlot => ("RegionLoad u8x1 a=2", 2),
        };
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
             node $do{f} = LocalGet i64x1 a=1\n\
             node $didx{f} = Add i64x1 a=$do{f} b=$i{f}\n\
             node $st{f} = RegionStore u8x1 a={dst_slot} b=$didx{f} c=$byte{f}\n\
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
    rul.push_str("output $fn0\n");
    let program = assemble_rul(&rul).map_err(|e| format!("assemble: {e}"))?;
    verify_shared_library(&program).map_err(|e| format!("verify: {e}"))?;
    Ok(program)
}

fn build_cases() -> Vec<Case> {
    const CUTS: [usize; 13] = [1, 7, 8, 9, 16, 17, 18, 31, 32, 33, 39, 40, 41];
    let mut cases = Vec::new();
    for (export, e) in EXPORTS.iter().enumerate() {
        let mut push = |src_len, dst_len, src_off, dst_off, count| {
            cases.push(Case {
                export,
                src_len,
                dst_len,
                src_off,
                dst_off,
                count,
            });
        };
        // Zero trips (including wildly out-of-range offsets) and in-bounds copies.
        for count in [0, -3, i64::MIN] {
            push(64, 64, 0, 0, count);
            push(64, 64, 1000, -1000, count);
        }
        for count in [1, 7, 8, 9, 16, 17, 18, 31, 32, 33, 39, 40, 41, 48, 64] {
            push(64, 64, 0, 0, count);
        }
        push(64, 64, 3, 5, 33);
        // Negative and extreme bases trap on the first iteration.
        for base in [-1, -5, 64, i64::MAX, i64::MIN] {
            push(64, 64, base, 0, 48);
            push(64, 64, 0, base, 48);
        }
        // Base + i wraps past `i64::MAX` / starts negative and would become valid later.
        push(64, 64, i64::MAX - 2, 0, 8);
        push(64, 64, -3, 0, 8);
        match e.shape {
            Shape::RegionToRegion => {
                for cut in CUTS {
                    push(cut, 64, 0, 0, 48); // source OOB
                    push(64, cut, 0, 0, 48); // destination OOB
                    push(cut, cut, 0, 0, 48); // both at once
                }
                push(17, 40, 0, 0, 48);
                push(40, 17, 0, 0, 48);
            }
            Shape::ConstToRegion => {
                for cut in CUTS {
                    let off = i64::try_from(PAYLOAD.len() - cut).unwrap_or(0);
                    push(1, 64, off, 0, 48); // source OOB
                    push(1, cut, 0, 0, 48); // destination OOB
                    push(1, cut, off, 0, 48); // both at once
                }
                push(1, 40, 47, 0, 48);
                push(1, 17, 24, 0, 48);
            }
            Shape::SameSlot => {
                for len in [32, 40, 64] {
                    for (src_off, dst_off, count) in [
                        (4, 5, 40),  // forward overlap, distance 1
                        (0, 9, 48),  // forward overlap, distance 9
                        (5, 4, 40),  // backward overlap
                        (9, 0, 70),  // backward overlap, source OOB
                        (0, 1, 70),  // forward overlap, destination OOB
                        (0, 32, 32), // disjoint
                        (0, 24, 48), // destination OOB
                        (24, 0, 48), // source OOB
                    ] {
                        push(1, len, src_off, dst_off, count);
                    }
                }
            }
        }
    }
    cases
}

fn pattern(len: usize, seed: u8) -> Vec<u8> {
    (0..len)
        .map(|i| u8::try_from(i % 251).unwrap_or(0).wrapping_add(seed))
        .collect()
}

fn initial_buffers(case: Case, shape: Shape) -> (Vec<u8>, Vec<u8>) {
    let dst = if shape == Shape::SameSlot {
        pattern(case.dst_len, 3)
    } else {
        vec![DST_FILL; case.dst_len]
    };
    (pattern(case.src_len, 1), dst)
}

fn line(status: i32, bits: u64, dst: &[u8]) -> String {
    let mut out = format!("status={status} bits={bits} dst=");
    for b in dst {
        let _ = write!(out, "{b:02x}");
    }
    out
}

fn tier0_line(program: &RulProgram, case: Case) -> Result<String, String> {
    let export = EXPORTS.get(case.export).ok_or("bad export index")?;
    let (src, mut dst) = initial_buffers(case, export.shape);
    let mut args = Vec::with_capacity(5);
    if export.shape == Shape::RegionToRegion {
        args.push(Tier0ExportArg::BufRo(&src));
    }
    args.push(Tier0ExportArg::BufMut(&mut dst));
    args.push(Tier0ExportArg::I64(case.src_off));
    args.push(Tier0ExportArg::I64(case.dst_off));
    args.push(Tier0ExportArg::I64(case.count));
    let res = execute_tier0_export_call(program, export.sym, &mut args)
        .map_err(|e| format!("tier0 {case:?}: {e}"))?;
    drop(args);
    Ok(line(res.status, res.bits, &dst))
}

/// Renders a C host that runs every case against the loaded library and prints one [`line`] each.
/// Buffers are surrounded by canaries; the read-only source must stay untouched.
fn render_host(cases: &[Case]) -> String {
    let mut c = String::from(
        r#"#ifdef _WIN32
#include <windows.h>
#define DL_OPEN(p) ((void *)LoadLibraryA(p))
#define DL_SYM(h, s) ((void *)GetProcAddress((HMODULE)(h), (s)))
#else
#include <dlfcn.h>
#define DL_OPEN(p) dlopen((p), RTLD_NOW | RTLD_LOCAL)
#define DL_SYM(h, s) dlsym((h), (s))
#endif
#include <stdio.h>
#include <string.h>
#include "parity.h"

#define PAD 64
typedef rul_abi_result_t (*two_t)(const rul_slice_t *, rul_slice_mut_t *, int64_t, int64_t, int64_t);
typedef rul_abi_result_t (*one_t)(rul_slice_mut_t *, int64_t, int64_t, int64_t);
typedef struct { const char *sym; int shape; size_t src_len, dst_len; uint64_t so, d_o, n; } case_t;

static const case_t CASES[] = {
"#,
    );
    for case in cases {
        let Some(e) = EXPORTS.get(case.export) else {
            continue;
        };
        let _ = writeln!(
            c,
            "    {{\"{}\", {}, {}, {}, {}ULL, {}ULL, {}ULL}},",
            e.sym,
            e.shape as u8,
            case.src_len,
            case.dst_len,
            case.src_off.cast_unsigned(),
            case.dst_off.cast_unsigned(),
            case.count.cast_unsigned(),
        );
    }
    let _ = write!(
        c,
        r#"}};

int main(int argc, char **argv) {{
    static unsigned char src_mem[4096 + 2 * PAD], dst_mem[4096 + 2 * PAD];
    if (argc != 2) return 1;
    void *h = DL_OPEN(argv[1]);
    if (!h) return 2;
    for (size_t k = 0; k < sizeof CASES / sizeof CASES[0]; k++) {{
        const case_t *t = &CASES[k];
        unsigned char *src = src_mem + PAD, *dst = dst_mem + PAD;
        memset(src_mem, 0xA5, sizeof src_mem);
        memset(dst_mem, 0xA5, sizeof dst_mem);
        for (size_t i = 0; i < t->src_len; i++) src[i] = (unsigned char)(i % 251 + 1);
        for (size_t i = 0; i < t->dst_len; i++)
            dst[i] = t->shape == 2 ? (unsigned char)(i % 251 + 3) : {DST_FILL};
        rul_slice_t s = {{ src, t->src_len }};
        rul_slice_mut_t d = {{ dst, t->dst_len }};
        void *f = DL_SYM(h, t->sym);
        if (!f) return 3;
        rul_abi_result_t r = t->shape == 0
            ? ((two_t)f)(&s, &d, (int64_t)t->so, (int64_t)t->d_o, (int64_t)t->n)
            : ((one_t)f)(&d, (int64_t)t->so, (int64_t)t->d_o, (int64_t)t->n);
        for (size_t i = 0; i < PAD; i++)
            if (dst_mem[i] != 0xA5 || dst[t->dst_len + i] != 0xA5) return 4;
        for (size_t i = 0; i < t->src_len; i++)
            if (src[i] != (unsigned char)(i % 251 + 1)) return 5;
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

#[test]
fn test_bulk_u8_copy_trap_memory_matches_tier0_in_shared_library() -> Result<(), String> {
    let program = build_library()?;
    let cases = build_cases();
    let expected = cases
        .iter()
        .map(|&case| tier0_line(&program, case))
        .collect::<Result<Vec<_>, _>>()?;

    let dir = std::env::temp_dir().join(format!("rul_gh125_{}", std::process::id()));
    fs::create_dir_all(&dir).map_err(|e| format!("create_dir_all: {e}"))?;
    let lib = dir.join(format!(
        "libparity.{}",
        AotTarget::host().shared_lib_extension()
    ));
    compile_shared_lib_elf64_for_target(&program, &lib, AotTarget::host())
        .map_err(|e| format!("compile shared library: {e}"))?;
    let header = generate_c_header(&program).map_err(|e| format!("header: {e}"))?;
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
        return Err(format!("C host failed: {:?}", run.status.code()));
    }

    let stdout = String::from_utf8_lossy(&run.stdout);
    let actual: Vec<&str> = stdout.lines().collect();
    assert_eq!(actual.len(), cases.len(), "host printed a short report");
    let mismatches: Vec<String> = cases
        .iter()
        .zip(&expected)
        .zip(&actual)
        .filter(|((_, want), got)| want.as_str() != **got)
        .map(|((case, want), got)| {
            let sym = EXPORTS.get(case.export).map_or("?", |e| e.sym);
            format!("{sym} {case:?}\n  tier0: {want}\n  aot:   {got}")
        })
        .collect();
    assert!(
        mismatches.is_empty(),
        "{} of {} cases diverge from Tier 0, first 8:\n{}",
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

/// Guards the oracle itself: the suite is only meaningful if `Tier 0` really does write the
/// in-bounds prefix before trapping.
#[test]
fn test_bulk_u8_copy_trap_oracle_writes_prefix() -> Result<(), String> {
    let program = build_library()?;
    for cut in [0usize, 17, 40] {
        let case = Case {
            export: 0,
            src_len: 64,
            dst_len: cut.max(1),
            src_off: 0,
            dst_off: if cut == 0 { 1 } else { 0 },
            count: 48,
        };
        let mut want = pattern(cut, 1);
        if cut == 0 {
            want = vec![DST_FILL];
        }
        assert_eq!(tier0_line(&program, case)?, line(71, 0, &want));
    }
    Ok(())
}
