//! Milestone 5d (`v0.9`): Rul-50 LLM Synthesis Benchmark (`pass@1` & `pass@2`)
//!
//! - Offline gate (`test_v09_rul50_corpus_and_oracle_integrity`): runs in standard `cargo test`,
//!   validating all 50 stratified tasks (`RUL50-01`..`RUL50-50`), their reference `.rls` solutions
//!   across `verify_program` + `Tier 0 == ELF64 AOT` on >= 3 test vectors each, and 50/50 negative
//!   mutation checks proving every task's test oracle rejects wrong outputs.
//! - Live LLM gate (`test_v09_rul50_live_llm_pass_at_1_gate`, `#[ignore]`): invokes the local host
//!   CLI (`claude -p ... --tools "" --no-session-persistence --model sonnet` by default, with
//!   `RUL50_LLM_CMD` / `RUL50_LLM_MODEL` / `RUL50_WORKERS` env overrides) to measure zero-shot
//!   `pass@1` (>= 70.0% / >= 35/50) and 1-turn verifier-diagnostic repair `pass@2` (>= 86.0% / >= 43/50).

use std::collections::HashSet;
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

use crate::aot::{
    compile_rl_to_executable, run_compiled_executable, run_compiled_executable_with_io,
    run_compiled_structured_executable,
};
use crate::bytecode::RulProgram;
use crate::diagnostics::{diagnose_rls_error, diagnose_verify_error};
use crate::engine::{execute_tier0_interpreter, execute_tier0_with_io, RuntimeValue, Tier0IoEnv};
use crate::transpiler::assemble_rls;
use crate::verifier::verify_program;

static RUL50_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(tag: &str) -> Result<Self, String> {
        let seq = RUL50_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("rul50_{tag}_{}_{seq}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).map_err(|e| format!("create tmp dir {}: {e}", dir.display()))?;
        Ok(Self(dir))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tier {
    A, // v0.4 Columnar SIMD
    B, // v0.5 Structured Core
    C, // v0.6 Ownership, Regions, ConstData & Dispatch
    D, // v0.7 OS Syscalls, Sockets, Epoll & Columnar Bridge
    E, // v0.8-v0.9 Channels, Tasks & CAP_FFI
}

impl Tier {
    const fn label(self) -> &'static str {
        match self {
            Self::A => "Tier A (v0.4 Columnar SIMD)",
            Self::B => "Tier B (v0.5 Structured Core)",
            Self::C => "Tier C (v0.6 Ownership/ConstData/Dispatch)",
            Self::D => "Tier D (v0.7 OS Syscalls/Net/Bridge)",
            Self::E => "Tier E (v0.8-v0.9 Chan/Task/CAP_FFI)",
        }
    }

    const fn short(self) -> &'static str {
        match self {
            Self::A => "A",
            Self::B => "B",
            Self::C => "C",
            Self::D => "D",
            Self::E => "E",
        }
    }
}

#[derive(Debug, Clone)]
enum TestCase {
    ColumnarF64 {
        arenas: Vec<Vec<f64>>,
        expected: f64,
    },
    StructuredI64 {
        stdin: Vec<u8>,
        expected: i64,
    },
    StructuredF64 {
        stdin: Vec<u8>,
        expected: f64,
    },
    StructuredBytes {
        stdin: Vec<u8>,
        expected: Vec<u8>,
    },
    OsIo {
        /// Optional temp file content; if `Some`, a temp file is created and its path replaces `"__FILE__"` in `args`.
        temp_file_content: Option<Vec<u8>>,
        args: Vec<String>,
        stdin: Vec<u8>,
        expected_stdout: Vec<u8>,
    },
}

#[derive(Debug, Clone)]
pub(crate) struct Rul50Task {
    pub(crate) id: &'static str,
    tier: Tier,
    title: &'static str,
    prompt: &'static str,
    cases: Vec<TestCase>,
}

fn scalar_f64(rv: &RuntimeValue) -> Result<f64, String> {
    match rv {
        RuntimeValue::Scalar(v) => Ok(*v),
        RuntimeValue::TypedScalar(ts) => ts
            .as_f64()
            .ok_or_else(|| format!("expected F64 scalar, got {ts:?}")),
        other => Err(format!("expected F64 scalar, got {other:?}")),
    }
}

fn scalar_i64(rv: &RuntimeValue) -> Result<i64, String> {
    match rv {
        RuntimeValue::TypedScalar(ts) => ts
            .as_i64()
            .ok_or_else(|| format!("expected I64 scalar, got {ts:?}")),
        other => Err(format!("expected I64 scalar, got {other:?}")),
    }
}

#[derive(Debug)]
pub(crate) enum EvalOutcome {
    Pass,
    AssembleErr { raw: String, diag_json: String },
    VerifyErr { raw: String, diag_json: String },
    RuntimeErr(String),
}

pub(crate) fn evaluate_rls_on_task(rls_src: &str, task: &Rul50Task) -> EvalOutcome {
    let prog = match assemble_rls(rls_src) {
        Ok(p) => p,
        Err(e) => {
            let diag = diagnose_rls_error(&e);
            return EvalOutcome::AssembleErr {
                raw: e.to_string(),
                diag_json: diag.to_json(),
            };
        }
    };
    if let Err(e) = verify_program(&prog) {
        let diag = diagnose_verify_error(&prog, &e);
        return EvalOutcome::VerifyErr {
            raw: e.to_string(),
            diag_json: diag.to_json(),
        };
    }

    let tmp = match TempDirGuard::new(task.id) {
        Ok(t) => t,
        Err(e) => return EvalOutcome::RuntimeErr(e),
    };
    let exe = tmp.path().join("prog.elf");
    if let Err(e) = compile_rl_to_executable(&prog, &exe) {
        return EvalOutcome::RuntimeErr(format!("AOT compile failed: {e}"));
    }

    for (cidx, tc) in task.cases.iter().enumerate() {
        if let Err(e) = run_single_case(&prog, &exe, tmp.path(), cidx, tc) {
            return EvalOutcome::RuntimeErr(format!("case #{cidx}: {e}"));
        }
    }
    EvalOutcome::Pass
}

fn run_single_case(
    prog: &RulProgram,
    exe: &Path,
    tmp_dir: &Path,
    cidx: usize,
    tc: &TestCase,
) -> Result<(), String> {
    match tc {
        TestCase::ColumnarF64 { arenas, expected } => {
            let slices: Vec<&[f64]> = arenas.iter().map(Vec::as_slice).collect();
            let t0 = execute_tier0_interpreter(prog, &slices)
                .map_err(|e| format!("Tier 0 failed: {e}"))?;
            let t0_val = scalar_f64(&t0.output)?;

            let data_path = tmp_dir.join(format!("data_{cidx}.bin"));
            {
                let mut f = File::create(&data_path).map_err(|e| format!("create data: {e}"))?;
                for col in arenas {
                    for &v in col {
                        f.write_all(&v.to_le_bytes())
                            .map_err(|e| format!("write data: {e}"))?;
                    }
                }
            }
            let aot_val = run_compiled_executable(exe, &data_path)
                .map_err(|e| format!("AOT exec failed: {e}"))?;
            if (t0_val - aot_val).abs() > 1e-9 {
                return Err(format!("Tier 0 ({t0_val}) != AOT ({aot_val})"));
            }
            if (t0_val - *expected).abs() > 1e-6 {
                return Err(format!("expected {expected}, got {t0_val}"));
            }
            Ok(())
        }
        TestCase::StructuredI64 { stdin, expected } => {
            let t0 = execute_tier0_with_io(
                prog,
                &[],
                &Tier0IoEnv {
                    args: &[],
                    stdin,
                    cwd: None,
                },
            )
            .map_err(|e| format!("Tier 0 failed: {e}"))?;
            if t0.exit_code != 0 {
                return Err(format!("Tier 0 exit_code={}", t0.exit_code));
            }
            let rep = t0
                .report
                .ok_or_else(|| "missing Tier 0 report".to_owned())?;
            let t0_val = scalar_i64(&rep.output)?;

            let aot_bytes = run_compiled_structured_executable(exe, stdin)
                .map_err(|e| format!("AOT exec failed: {e}"))?;
            let arr: [u8; 8] = aot_bytes
                .as_slice()
                .try_into()
                .map_err(|_e| format!("expected 8B scalar stdout, got {} B", aot_bytes.len()))?;
            let aot_val = i64::from_le_bytes(arr);
            if t0_val != aot_val {
                return Err(format!("Tier 0 ({t0_val}) != AOT ({aot_val})"));
            }
            if t0_val != *expected {
                return Err(format!("expected {expected}, got {t0_val}"));
            }
            Ok(())
        }
        TestCase::StructuredF64 { stdin, expected } => {
            let t0 = execute_tier0_with_io(
                prog,
                &[],
                &Tier0IoEnv {
                    args: &[],
                    stdin,
                    cwd: None,
                },
            )
            .map_err(|e| format!("Tier 0 failed: {e}"))?;
            if t0.exit_code != 0 {
                return Err(format!("Tier 0 exit_code={}", t0.exit_code));
            }
            let rep = t0
                .report
                .ok_or_else(|| "missing Tier 0 report".to_owned())?;
            let t0_val = scalar_f64(&rep.output)?;

            let aot_bytes = run_compiled_structured_executable(exe, stdin)
                .map_err(|e| format!("AOT exec failed: {e}"))?;
            let arr: [u8; 8] = aot_bytes
                .as_slice()
                .try_into()
                .map_err(|_e| format!("expected 8B f64 stdout, got {} B", aot_bytes.len()))?;
            let aot_val = f64::from_le_bytes(arr);
            if (t0_val - aot_val).abs() > 1e-9 {
                return Err(format!("Tier 0 ({t0_val}) != AOT ({aot_val})"));
            }
            if (t0_val - *expected).abs() > 1e-6 {
                return Err(format!("expected {expected}, got {t0_val}"));
            }
            Ok(())
        }
        TestCase::StructuredBytes { stdin, expected } => {
            let t0 = execute_tier0_with_io(
                prog,
                &[],
                &Tier0IoEnv {
                    args: &[],
                    stdin,
                    cwd: None,
                },
            )
            .map_err(|e| format!("Tier 0 failed: {e}"))?;
            if t0.exit_code != 0 {
                return Err(format!("Tier 0 exit_code={}", t0.exit_code));
            }
            let rep = t0
                .report
                .ok_or_else(|| "missing Tier 0 report".to_owned())?;
            let t0_bytes = rep.output_bytes.unwrap_or_default();

            let aot_bytes = run_compiled_structured_executable(exe, stdin)
                .map_err(|e| format!("AOT exec failed: {e}"))?;
            if t0_bytes != aot_bytes {
                return Err(format!("Tier 0 ({:?}) != AOT ({:?})", t0_bytes, aot_bytes));
            }
            if t0_bytes != *expected {
                return Err(format!("expected {:?}, got {:?}", expected, t0_bytes));
            }
            Ok(())
        }
        TestCase::OsIo {
            temp_file_content,
            args,
            stdin,
            expected_stdout,
        } => {
            let file_path = tmp_dir.join(format!("io_case_{cidx}.dat"));
            if let Some(content) = temp_file_content {
                fs::write(&file_path, content).map_err(|e| format!("write temp io file: {e}"))?;
            }
            let resolved_args: Vec<Vec<u8>> = args
                .iter()
                .map(|a| {
                    if a == "__FILE__" {
                        file_path.to_string_lossy().into_owned().into_bytes()
                    } else {
                        a.as_bytes().to_vec()
                    }
                })
                .collect();
            let t0 = execute_tier0_with_io(
                prog,
                &[],
                &Tier0IoEnv {
                    args: &resolved_args,
                    stdin,
                    cwd: None,
                },
            )
            .map_err(|e| format!("Tier 0 OsIo failed: {e}"))?;
            if t0.exit_code != 0 {
                return Err(format!("Tier 0 exit_code={}", t0.exit_code));
            }

            let file_path_aot = tmp_dir.join(format!("io_case_{cidx}_aot.dat"));
            if let Some(content) = temp_file_content {
                fs::write(&file_path_aot, content)
                    .map_err(|e| format!("write temp io aot file: {e}"))?;
            }
            let resolved_args_aot: Vec<Vec<u8>> = args
                .iter()
                .map(|a| {
                    if a == "__FILE__" {
                        file_path_aot.to_string_lossy().into_owned().into_bytes()
                    } else {
                        a.as_bytes().to_vec()
                    }
                })
                .collect();
            let aot_out = run_compiled_executable_with_io(exe, &resolved_args_aot, stdin, None)
                .map_err(|e| format!("AOT OsIo failed: {e}"))?;
            if aot_out.exit_code != 0 {
                return Err(format!("AOT exit_code={}", aot_out.exit_code));
            }
            if t0.stdout != aot_out.stdout {
                return Err(format!(
                    "Tier 0 stdout ({:?}) != AOT stdout ({:?})",
                    String::from_utf8_lossy(&t0.stdout),
                    String::from_utf8_lossy(&aot_out.stdout)
                ));
            }
            if t0.stdout != *expected_stdout {
                return Err(format!(
                    "expected stdout {:?}, got {:?}",
                    String::from_utf8_lossy(expected_stdout),
                    String::from_utf8_lossy(&t0.stdout)
                ));
            }
            Ok(())
        }
    }
}

/// Builds a valid, verifier-passing negative mutant program matching `task`'s exact I/O contract
/// that intentionally produces a wrong output, proving the test oracle rejects incorrect programs.
fn build_negative_mutant_for_task(task: &Rul50Task) -> String {
    match task.cases.first() {
        Some(TestCase::ColumnarF64 { arenas, .. }) => {
            let mut s = String::from("cap 0x0\n");
            for (i, col) in arenas.iter().enumerate() {
                let _ = writeln!(s, "arena {i} len={} lane=f64x8", col.len());
            }
            s.push_str("node $x = ArenaInput f64x8 fg=1 pol=simd tok=read(0,1) a=0 b=0\n");
            s.push_str("node $z = ConstF64 f64x1 fg=1 pol=simd const=0.0\n");
            s.push_str("node $bad = ConstF64 f64x1 fg=1 pol=simd const=987654.25\n");
            s.push_str("node $m = Mul f64x8 fg=1 pol=simd a=$x b=$z\n");
            s.push_str("node $r = ReduceSum f64x1 fg=1 pol=simd a=$m b=0\n");
            s.push_str("node $w = Add f64x1 fg=1 pol=simd a=$r b=$bad\n");
            s.push_str("node $o = AssertContract f64x1 fg=1 pol=simd a=$w b=0\n");
            s.push_str("output $o\n");
            s
        }
        Some(TestCase::StructuredI64 { .. }) => String::from(
            "cap 0x0\n\
             proof 1 rule=region_decl target=0 lo=0 hi=1024 witness=u8:input\n\
             node $bad = ConstI64 i64x1 const_i64=987654321\n\
             output $bad\n",
        ),
        Some(TestCase::StructuredF64 { .. }) => String::from(
            "cap 0x0\n\
             proof 1 rule=region_decl target=0 lo=0 hi=1024 witness=u8:input\n\
             node $bad = ConstF64 f64x1 const=987654.25\n\
             output $bad\n",
        ),
        Some(TestCase::StructuredBytes { .. }) => String::from(
            "cap 0x0\n\
             proof 1 rule=region_decl target=0 lo=0 hi=1024 witness=u8:input\n\
             proof 2 rule=region_decl target=1 lo=0 hi=1024 witness=u8:output\n\
             node $z = ConstI64 i64x1 const_i64=0\n\
             node $n1 = ConstI64 i64x1 const_i64=1\n\
             node $rn = RegionNew u8x1 a=1 b=$n1\n\
             node $c = ConstI64 i64x1 const_i64=63\n\
             node $b = Cast u8x1 a=$c b=0\n\
             node $st = RegionStore u8x1 a=1 b=$z c=$b\n\
             output $n1\n",
        ),
        Some(TestCase::OsIo { .. }) | None => String::from(
            "cap STDIO\n\
             proof 1 rule=region_decl target=0 lo=0 hi=16 witness=u8:plain\n\
             node $z = ConstI64 i64x1 const_i64=0\n\
             node $n1 = ConstI64 i64x1 const_i64=1\n\
             node $c = ConstI64 i64x1 const_i64=63\n\
             node $rn = RegionNew u8x1 a=0 b=$n1\n\
             node $b = Cast u8x1 a=$c b=0\n\
             node $st = RegionStore u8x1 a=0 b=$z c=$b\n\
             node $w = SysWrite i64x1 a=$n1 b=0 c=$z d=$n1\n\
             node $ex = SysExit i64x1 a=$z b=0\n\
             output $z\n",
        ),
    }
}

fn fnv1a_64_i64(bytes: &[u8]) -> i64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    i64::from_ne_bytes(h.to_ne_bytes())
}

#[expect(
    clippy::too_many_lines,
    reason = "Defines all 50 stratified Rul-50 benchmark tasks across Tiers A-E with >= 3 deterministic test vectors each"
)]
pub(crate) fn build_rul50_tasks() -> Vec<Rul50Task> {
    let sha_empty: Vec<u8> = vec![
        0xe3, 0xb0, 0xc4, 0x42, 0x98, 0xfc, 0x1c, 0x14, 0x9a, 0xfb, 0xf4, 0xc8, 0x99, 0x6f, 0xb9,
        0x24, 0x27, 0xae, 0x41, 0xe4, 0x64, 0x9b, 0x93, 0x4c, 0xa4, 0x95, 0x99, 0x1b, 0x78, 0x52,
        0xb8, 0x55,
    ];
    let sha_abc: Vec<u8> = vec![
        0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea, 0x41, 0x41, 0x40, 0xde, 0x5d, 0xae, 0x22,
        0x23, 0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c, 0xb4, 0x10, 0xff, 0x61, 0xf2, 0x00,
        0x15, 0xad,
    ];
    let sha_rul: Vec<u8> = vec![
        0x35, 0xf3, 0x8c, 0x60, 0x07, 0xc0, 0xbf, 0x0f, 0x12, 0xd1, 0x51, 0x6a, 0xa3, 0xce, 0xeb,
        0x09, 0x32, 0x9d, 0x3b, 0x61, 0x97, 0x2d, 0x80, 0x33, 0x54, 0x02, 0x3e, 0x8e, 0x20, 0x98,
        0x7a, 0x44,
    ];

    vec![
        // ==================== TIER A (v0.4 Columnar SIMD) ====================
        Rul50Task {
            id: "RUL50-01",
            tier: Tier::A,
            title: "Column Sum",
            prompt: "Write a cap 0x0 columnar .rls program with one f64x8 arena (id=0, len=8) that sums all 8 elements using ReduceSum and validates with AssertContract.",
            cases: vec![
                TestCase::ColumnarF64 { arenas: vec![vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]], expected: 36.0 },
                TestCase::ColumnarF64 { arenas: vec![vec![-5.0, 5.0, -2.5, 2.5, 10.0, 0.0, 1.5, -1.5]], expected: 10.0 },
                TestCase::ColumnarF64 { arenas: vec![vec![0.0; 8]], expected: 0.0 },
            ],
        },
        Rul50Task {
            id: "RUL50-02",
            tier: Tier::A,
            title: "Threshold Filtered Sum",
            prompt: "Write a cap 0x0 columnar .rls program with arena 0 (len=8, lane=f64x8) that sums only elements strictly greater than 10.0 (using CmpGt, SelectZero, ReduceSum, AssertContract).",
            cases: vec![
                TestCase::ColumnarF64 { arenas: vec![vec![5.0, 10.0, 10.5, 20.0, -3.0, 15.0, 1.0, 100.0]], expected: 145.5 },
                TestCase::ColumnarF64 { arenas: vec![vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 10.0]], expected: 0.0 },
                TestCase::ColumnarF64 { arenas: vec![vec![11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0]], expected: 116.0 },
            ],
        },
        Rul50Task {
            id: "RUL50-03",
            tier: Tier::A,
            title: "Dot Product",
            prompt: "Write a cap 0x0 columnar .rls program with two f64x8 arenas (arena 0 and arena 1, both len=8) that computes their dot product sum(a[i]*b[i]) with Mul, ReduceSum, and AssertContract.",
            cases: vec![
                TestCase::ColumnarF64 { arenas: vec![vec![1.0, 2.0, 3.0, 4.0, 0.0, 0.0, 0.0, 0.0], vec![10.0, 20.0, 30.0, 40.0, 5.0, 6.0, 7.0, 8.0]], expected: 300.0 },
                TestCase::ColumnarF64 { arenas: vec![vec![1.0; 8], vec![2.5; 8]], expected: 20.0 },
                TestCase::ColumnarF64 { arenas: vec![vec![-1.0, 2.0, -3.0, 4.0, -5.0, 6.0, -7.0, 8.0], vec![1.0; 8]], expected: 4.0 },
            ],
        },
        Rul50Task {
            id: "RUL50-04",
            tier: Tier::A,
            title: "L1 Norm",
            prompt: "Write a cap 0x0 columnar .rls program with arena 0 (len=8, lane=f64x8) that computes the L1 norm sum(|x[i]|) using Abs, ReduceSum, and AssertContract.",
            cases: vec![
                TestCase::ColumnarF64 { arenas: vec![vec![-1.0, 2.0, -3.0, 4.0, -5.0, 6.0, -7.0, 8.0]], expected: 36.0 },
                TestCase::ColumnarF64 { arenas: vec![vec![-0.5; 8]], expected: 4.0 },
                TestCase::ColumnarF64 { arenas: vec![vec![0.0; 8]], expected: 0.0 },
            ],
        },
        Rul50Task {
            id: "RUL50-05",
            tier: Tier::A,
            title: "Clamped Maximum",
            prompt: "Write a cap 0x0 columnar .rls program with arena 0 (len=8, lane=f64x8) that clamps each element to [0.0, 100.0] using Max and Min, then returns ReduceMax with AssertContract.",
            cases: vec![
                TestCase::ColumnarF64 { arenas: vec![vec![-10.0, 25.0, 75.5, 40.0, -1.0, 12.0, 0.0, 50.0]], expected: 75.5 },
                TestCase::ColumnarF64 { arenas: vec![vec![-10.0, -5.0, -1.0, -20.0, -3.0, -4.0, -9.0, -2.0]], expected: 0.0 },
                TestCase::ColumnarF64 { arenas: vec![vec![50.0, 200.0, 10.0, 5.0, 99.0, 101.0, 0.0, 1.0]], expected: 100.0 },
            ],
        },
        Rul50Task {
            id: "RUL50-06",
            tier: Tier::A,
            title: "FMA Affine Transform Sum",
            prompt: "Write a cap 0x0 columnar .rls program with arena 0 (len=8, lane=f64x8) that computes sum(x[i] * 2.5 + 1.0) using Fma, ReduceSum, and AssertContract.",
            cases: vec![
                TestCase::ColumnarF64 { arenas: vec![vec![0.0; 8]], expected: 8.0 },
                TestCase::ColumnarF64 { arenas: vec![vec![2.0; 8]], expected: 48.0 },
                TestCase::ColumnarF64 { arenas: vec![vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]], expected: 98.0 },
            ],
        },
        Rul50Task {
            id: "RUL50-07",
            tier: Tier::A,
            title: "Compound Range Filter Sum",
            prompt: "Write a cap 0x0 columnar .rls program with arena 0 (len=8, lane=f64x8) that sums all elements strictly between 0.0 and 50.0 (0.0 < x < 50.0) using CmpGt, CmpLt, MaskAnd, SelectZero, ReduceSum, AssertContract.",
            cases: vec![
                TestCase::ColumnarF64 { arenas: vec![vec![-5.0, 0.0, 10.0, 25.0, 50.0, 60.0, 1.5, 49.5]], expected: 86.0 },
                TestCase::ColumnarF64 { arenas: vec![vec![-1.0, 0.0, 50.0, 51.0, 100.0, -10.0, 0.0, 50.0]], expected: 0.0 },
                TestCase::ColumnarF64 { arenas: vec![vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]], expected: 36.0 },
            ],
        },
        Rul50Task {
            id: "RUL50-08",
            tier: Tier::A,
            title: "Euclidean L2 Norm",
            prompt: "Write a cap 0x0 columnar .rls program with arena 0 (len=8, lane=f64x8) that computes sqrt(sum(x[i] * x[i])) using Mul, ReduceSum, Sqrt (f64x1), and AssertContract.",
            cases: vec![
                TestCase::ColumnarF64 { arenas: vec![vec![3.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], expected: 5.0 },
                TestCase::ColumnarF64 { arenas: vec![vec![2.0, 2.0, 2.0, 2.0, 0.0, 0.0, 0.0, 0.0]], expected: 4.0 },
                TestCase::ColumnarF64 { arenas: vec![vec![1.0; 8]], expected: 8.0_f64.sqrt() },
            ],
        },
        Rul50Task {
            id: "RUL50-09",
            tier: Tier::A,
            title: "Floor Then Sum",
            prompt: "Write a cap 0x0 columnar .rls program with arena 0 (len=8, lane=f64x8) that applies Floor to each element and sums the result with ReduceSum and AssertContract.",
            cases: vec![
                TestCase::ColumnarF64 { arenas: vec![vec![1.9, 2.1, 3.5, 4.99, 0.1, 0.9, 5.0, 6.7]], expected: 21.0 },
                TestCase::ColumnarF64 { arenas: vec![vec![-1.1, -2.5, 0.5, 1.5, 0.0, 0.0, 0.0, 0.0]], expected: -4.0 },
                TestCase::ColumnarF64 { arenas: vec![vec![0.0; 8]], expected: 0.0 },
            ],
        },
        Rul50Task {
            id: "RUL50-10",
            tier: Tier::A,
            title: "Slice-Bounded Sum",
            prompt: "Write a cap 0x0 columnar .rls program with arena 0 (len=8, lane=f64x8) and proof 1 rule=slice_bounds target=0 lo=2 hi=6 witness=0 that slices arena 0 to [2..6) via ArenaSlice and returns ReduceSum with AssertContract.",
            cases: vec![
                TestCase::ColumnarF64 { arenas: vec![vec![100.0, 200.0, 1.0, 2.0, 3.0, 4.0, 300.0, 400.0]], expected: 10.0 },
                TestCase::ColumnarF64 { arenas: vec![vec![9.0, 9.0, -5.0, 10.0, 2.5, 2.5, 9.0, 9.0]], expected: 10.0 },
                TestCase::ColumnarF64 { arenas: vec![vec![1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 7.0, 8.0]], expected: 0.0 },
            ],
        },

        // ==================== TIER B (v0.5 Structured Core) ====================
        Rul50Task {
            id: "RUL50-11",
            tier: Tier::B,
            title: "Sum of Input Bytes",
            prompt: "Write a cap 0x0 .rls program with a u8:input region (slot 0, lo=0 hi=1024) and a bounded Loop that returns the sum of all input bytes as an i64 scalar.",
            cases: vec![
                TestCase::StructuredI64 { stdin: b"".to_vec(), expected: 0 },
                TestCase::StructuredI64 { stdin: b"ABC".to_vec(), expected: 198 },
                TestCase::StructuredI64 { stdin: vec![10, 20, 30, 255], expected: 315 },
            ],
        },
        Rul50Task {
            id: "RUL50-12",
            tier: Tier::B,
            title: "Count Letter 'a'",
            prompt: "Write a cap 0x0 .rls program with a u8:input region (slot 0, lo=0 hi=1024) that counts how many bytes equal 97 ('a') and outputs that count as an i64 scalar.",
            cases: vec![
                TestCase::StructuredI64 { stdin: b"banana".to_vec(), expected: 3 },
                TestCase::StructuredI64 { stdin: b"hello".to_vec(), expected: 0 },
                TestCase::StructuredI64 { stdin: b"aaaaA".to_vec(), expected: 4 },
            ],
        },
        Rul50Task {
            id: "RUL50-13",
            tier: Tier::B,
            title: "ASCII Uppercase Transform",
            prompt: "Write a cap 0x0 .rls program with u8:input (slot 0, lo=0 hi=1024) and u8:output (slot 1, lo=0 hi=1024) that converts lowercase ASCII 'a'..'z' (97..=122) to uppercase ('A'..'Z') while keeping all other bytes unchanged.",
            cases: vec![
                TestCase::StructuredBytes { stdin: b"hello, Rul-09!".to_vec(), expected: b"HELLO, RUL-09!".to_vec() },
                TestCase::StructuredBytes { stdin: b"abcXYZ123".to_vec(), expected: b"ABCXYZ123".to_vec() },
                TestCase::StructuredBytes { stdin: b"".to_vec(), expected: b"".to_vec() },
            ],
        },
        Rul50Task {
            id: "RUL50-14",
            tier: Tier::B,
            title: "Reverse Input Bytes",
            prompt: "Write a cap 0x0 .rls program with u8:input (slot 0, lo=0 hi=1024) and u8:output (slot 1, lo=0 hi=1024) that writes the input bytes in reverse order into the output region.",
            cases: vec![
                TestCase::StructuredBytes { stdin: b"abcdef".to_vec(), expected: b"fedcba".to_vec() },
                TestCase::StructuredBytes { stdin: b"x".to_vec(), expected: b"x".to_vec() },
                TestCase::StructuredBytes { stdin: b"".to_vec(), expected: b"".to_vec() },
            ],
        },
        Rul50Task {
            id: "RUL50-15",
            tier: Tier::B,
            title: "Parse Unsigned Decimal",
            prompt: "Write a cap 0x0 .rls program with u8:input (slot 0, lo=0 hi=64) containing ASCII decimal digits ('0'..'9') that parses the integer and outputs it as an i64 scalar (empty input => 0).",
            cases: vec![
                TestCase::StructuredI64 { stdin: b"0".to_vec(), expected: 0 },
                TestCase::StructuredI64 { stdin: b"42".to_vec(), expected: 42 },
                TestCase::StructuredI64 { stdin: b"1234567".to_vec(), expected: 1_234_567 },
            ],
        },
        Rul50Task {
            id: "RUL50-16",
            tier: Tier::B,
            title: "Iterative Fibonacci",
            prompt: "Write a cap 0x0 .rls program with u8:input (slot 0, lo=0 hi=16) where input[0] is n (0..=40) that computes fib(n) (fib(0)=0, fib(1)=1) in a bounded loop and returns i64.",
            cases: vec![
                TestCase::StructuredI64 { stdin: vec![0], expected: 0 },
                TestCase::StructuredI64 { stdin: vec![10], expected: 55 },
                TestCase::StructuredI64 { stdin: vec![20], expected: 6765 },
            ],
        },
        Rul50Task {
            id: "RUL50-17",
            tier: Tier::B,
            title: "Recursive Factorial",
            prompt: "Write a cap DIVERGE .rls program with u8:input (slot 0, lo=0 hi=16) defining a recursive function fact(n: i64) -> i64 (fact(0)=1, fact(1)=1) and an entry main() that loads n=input[0], calls fact(n), and returns i64.",
            cases: vec![
                TestCase::StructuredI64 { stdin: vec![0], expected: 1 },
                TestCase::StructuredI64 { stdin: vec![5], expected: 120 },
                TestCase::StructuredI64 { stdin: vec![10], expected: 3_628_800 },
            ],
        },
        Rul50Task {
            id: "RUL50-18",
            tier: Tier::B,
            title: "Euclidean GCD",
            prompt: "Write a cap DIVERGE .rls program with u8:input (slot 0, lo=0 hi=16) that loads unsigned bytes a=input[0] and b=input[1], computes gcd(a, b) via Euclidean Rem loop, and returns i64.",
            cases: vec![
                TestCase::StructuredI64 { stdin: vec![48, 18], expected: 6 },
                TestCase::StructuredI64 { stdin: vec![107, 35], expected: 1 },
                TestCase::StructuredI64 { stdin: vec![100, 25], expected: 25 },
            ],
        },
        Rul50Task {
            id: "RUL50-19",
            tier: Tier::B,
            title: "64-Bit Bitwise Popcount",
            prompt: "Write a cap 0x0 .rls program with u8:input (slot 0, lo=0 hi=16) containing an 8-byte little-endian unsigned 64-bit integer that counts its set bits (popcount) and returns i64.",
            cases: vec![
                TestCase::StructuredI64 { stdin: 0u64.to_le_bytes().to_vec(), expected: 0 },
                TestCase::StructuredI64 { stdin: 0x00FF_00FF_00FF_00FFu64.to_le_bytes().to_vec(), expected: 32 },
                TestCase::StructuredI64 { stdin: 0xFFFF_FFFF_FFFF_FFFFu64.to_le_bytes().to_vec(), expected: 64 },
            ],
        },
        Rul50Task {
            id: "RUL50-20",
            tier: Tier::B,
            title: "XOR Checksum Helper Function",
            prompt: "Write a cap 0x0 .rls program with u8:input (slot 0, lo=0 hi=1024), a helper Func mix(acc: i64, b: i64) -> i64 returning ((acc << 1) ^ b) & 65535, and an entry Func folding mix over all input bytes starting from acc=0 and returning i64.",
            cases: vec![
                TestCase::StructuredI64 { stdin: b"".to_vec(), expected: 0 },
                TestCase::StructuredI64 { stdin: vec![1, 2, 3], expected: 3 },
                TestCase::StructuredI64 { stdin: b"RUL".to_vec(), expected: 430 },
            ],
        },

        // ==================== TIER C (v0.6 Ownership, ConstData & Dispatch) ====================
        Rul50Task {
            id: "RUL50-21",
            tier: Tier::C,
            title: "ConstData Hex Encoder",
            prompt: "Write a cap 0x0 .rls program with u8:input (slot 0, lo=0 hi=512), u8:output (slot 1, lo=0 hi=1024), and data seg 0 \"0123456789abcdef\" that encodes each input byte into 2 lowercase hex ASCII characters in u8:output using ConstDataLoad.",
            cases: vec![
                TestCase::StructuredBytes { stdin: vec![0x00, 0xAB, 0xFF], expected: b"00abff".to_vec() },
                TestCase::StructuredBytes { stdin: b"Hi".to_vec(), expected: b"4869".to_vec() },
                TestCase::StructuredBytes { stdin: b"".to_vec(), expected: b"".to_vec() },
            ],
        },
        Rul50Task {
            id: "RUL50-22",
            tier: Tier::C,
            title: "Dense BrTable ALU Dispatch",
            prompt: "Write a cap 0x0 .rls program with u8:input (slot 0, lo=0 hi=16) reading op=input[0], x=input[1], y=input[2] (cast to i64) and dispatching via BrTable: op=0 => x+y, op=1 => x-y, op=2 => x*y, default => x^y. Return i64.",
            cases: vec![
                TestCase::StructuredI64 { stdin: vec![0, 12, 5], expected: 17 },
                TestCase::StructuredI64 { stdin: vec![1, 12, 5], expected: 7 },
                TestCase::StructuredI64 { stdin: vec![2, 12, 5], expected: 60 },
                TestCase::StructuredI64 { stdin: vec![9, 12, 5], expected: 12 ^ 5 },
            ],
        },
        Rul50Task {
            id: "RUL50-23",
            tier: Tier::C,
            title: "Typed CallIndirect Table",
            prompt: "Write a cap 0x0 .rls program with u8:input (slot 0, lo=0 hi=16) defining 3 functions in call_table 0 (f0(x)=x+10, f1(x)=x*3, f2(x)=x*x) and an entry main() that loads idx=input[0], x=input[1] and invokes CallIndirect returning i64.",
            cases: vec![
                TestCase::StructuredI64 { stdin: vec![0, 7], expected: 17 },
                TestCase::StructuredI64 { stdin: vec![1, 7], expected: 21 },
                TestCase::StructuredI64 { stdin: vec![2, 7], expected: 49 },
            ],
        },
        Rul50Task {
            id: "RUL50-24",
            tier: Tier::C,
            title: "Read-Leased Helper Function",
            prompt: "Write a cap 0x0 .rls program with u8:input (slot 0, lo=0 hi=1024) defining a helper Func sum_leased(len: i64) -> i64 with func_region_effect slot=0 pre=leased post=leased, and an entry Func that leases slot 0, calls sum_leased(len), ends the lease, and returns the byte sum (i64).",
            cases: vec![
                TestCase::StructuredI64 { stdin: b"".to_vec(), expected: 0 },
                TestCase::StructuredI64 { stdin: vec![5, 10, 15, 20], expected: 50 },
                TestCase::StructuredI64 { stdin: b"rul".to_vec(), expected: 114 + 117 + 108 },
            ],
        },
        Rul50Task {
            id: "RUL50-25",
            tier: Tier::C,
            title: "RegionMove Ownership Transfer",
            prompt: "Write a cap 0x0 .rls program with u8:input (slot 0, lo=0 hi=16) and two i64:plain regions (slot 1 and slot 2, lo=0 hi=64). Read n=input[0], populate slot 1 with squares i*i for i in 0..n, RegionDrop slot 2, RegionMove slot 1 to slot 2, then sum all elements of slot 2 and return i64.",
            cases: vec![
                TestCase::StructuredI64 { stdin: vec![0], expected: 0 },
                TestCase::StructuredI64 { stdin: vec![5], expected: 30 },
                TestCase::StructuredI64 { stdin: vec![10], expected: 285 },
            ],
        },
        Rul50Task {
            id: "RUL50-26",
            tier: Tier::C,
            title: "RegionGrow Prefix Sums",
            prompt: "Write a cap 0x0 .rls program with u8:input (slot 0, lo=0 hi=256) and i64:plain (slot 1, lo=0 hi=256). Start slot 1 at length 0, and for each input byte grow slot 1 by 1 via RegionGrow storing the running prefix sum. Output the final element of slot 1 (or 0 if input is empty) as i64.",
            cases: vec![
                TestCase::StructuredI64 { stdin: b"".to_vec(), expected: 0 },
                TestCase::StructuredI64 { stdin: vec![1, 2, 3, 4, 5], expected: 15 },
                TestCase::StructuredI64 { stdin: vec![100, 200], expected: 300 },
            ],
        },
        Rul50Task {
            id: "RUL50-27",
            tier: Tier::C,
            title: "64-Bit FNV-1a Hash",
            prompt: "Write a cap 0x0 .rls program with u8:input (slot 0, lo=0 hi=1024) that computes the 64-bit FNV-1a hash (initial offset basis = -3750763034362895579, prime = 1099511628211; for each byte: h = (h ^ byte) * prime) and returns i64.",
            cases: vec![
                TestCase::StructuredI64 { stdin: b"".to_vec(), expected: fnv1a_64_i64(b"") },
                TestCase::StructuredI64 { stdin: b"rul".to_vec(), expected: fnv1a_64_i64(b"rul") },
                TestCase::StructuredI64 { stdin: b"hello world".to_vec(), expected: fnv1a_64_i64(b"hello world") },
            ],
        },
        Rul50Task {
            id: "RUL50-28",
            tier: Tier::C,
            title: "Run-Length Transition Count",
            prompt: "Write a cap 0x0 .rls program with u8:input (slot 0, lo=0 hi=1024) that leases slot 0, counts the number of maximal contiguous runs of identical bytes (empty => 0, \"aaabbca\" => 4), ends the lease, and returns i64.",
            cases: vec![
                TestCase::StructuredI64 { stdin: b"".to_vec(), expected: 0 },
                TestCase::StructuredI64 { stdin: b"aaabbca".to_vec(), expected: 4 },
                TestCase::StructuredI64 { stdin: b"zzzzz".to_vec(), expected: 1 },
            ],
        },
        Rul50Task {
            id: "RUL50-29",
            tier: Tier::C,
            title: "ConstData Prefix Match",
            prompt: "Write a cap 0x0 .rls program with u8:input (slot 0, lo=0 hi=256) and data seg 0 \"RUL:\" that returns 1 (i64) if the input starts with \"RUL:\" using ConstDataLen and ConstDataLoad, else 0.",
            cases: vec![
                TestCase::StructuredI64 { stdin: b"RUL:hello".to_vec(), expected: 1 },
                TestCase::StructuredI64 { stdin: b"RUL".to_vec(), expected: 0 },
                TestCase::StructuredI64 { stdin: b"XUL:hello".to_vec(), expected: 0 },
            ],
        },
        Rul50Task {
            id: "RUL50-30",
            tier: Tier::C,
            title: "Proven In-Bounds 4-Byte Sum",
            prompt: "Write a cap 0x0 .rls program with u8:input (slot 0, lo=0 hi=16), u8:plain (slot 1, lo=4 hi=4), and proof rule=region_index_in_bounds target=1 lo=0 hi=4 witness=0 that copies the first 4 input bytes into slot 1 using idx = i & 3 with that proof and returns their sum as i64.",
            cases: vec![
                TestCase::StructuredI64 { stdin: vec![1, 2, 3, 4], expected: 10 },
                TestCase::StructuredI64 { stdin: vec![10, 20, 30, 40, 99], expected: 100 },
                TestCase::StructuredI64 { stdin: vec![0, 0, 0, 255], expected: 255 },
            ],
        },

        // ==================== TIER D (v0.7 OS Syscalls, Net & Bridge) ====================
        Rul50Task {
            id: "RUL50-31",
            tier: Tier::D,
            title: "Print CLI Argument Count",
            prompt: "Write a cap STDIO .rls program that queries SysArgc (assumed 0..=9), formats it as a single ASCII digit plus newline ('\\n') into a u8:plain region, writes those 2 bytes to stdout (fd 1) via SysWrite, and exits with SysExit(0).",
            cases: vec![
                TestCase::OsIo { temp_file_content: None, args: vec![], stdin: vec![], expected_stdout: b"0\n".to_vec() },
                TestCase::OsIo { temp_file_content: None, args: vec!["one".to_owned(), "two".to_owned()], stdin: vec![], expected_stdout: b"2\n".to_vec() },
                TestCase::OsIo { temp_file_content: None, args: vec!["a".to_owned(), "b".to_owned(), "c".to_owned(), "d".to_owned()], stdin: vec![], expected_stdout: b"4\n".to_vec() },
            ],
        },
        Rul50Task {
            id: "RUL50-32",
            tier: Tier::D,
            title: "Echo First CLI Argument",
            prompt: "Write a cap STDIO .rls program that reads CLI argument 0 via SysArgv into a u8:plain region, appends '\\n', writes it to stdout (fd 1) via SysWrite, and exits with SysExit(0).",
            cases: vec![
                TestCase::OsIo { temp_file_content: None, args: vec!["hello".to_owned()], stdin: vec![], expected_stdout: b"hello\n".to_vec() },
                TestCase::OsIo { temp_file_content: None, args: vec!["rul-v09".to_owned()], stdin: vec![], expected_stdout: b"rul-v09\n".to_vec() },
                TestCase::OsIo { temp_file_content: None, args: vec!["12345".to_owned()], stdin: vec![], expected_stdout: b"12345\n".to_vec() },
            ],
        },
        Rul50Task {
            id: "RUL50-33",
            tier: Tier::D,
            title: "Streaming Stdin-to-Stdout Echo",
            prompt: "Write a cap STDIO|DIVERGE .rls program that loops reading chunks from stdin (fd 0) via SysRead into a u8:plain region and writing them verbatim to stdout (fd 1) via SysWrite until EOF (<= 0), then exits with SysExit(0).",
            cases: vec![
                TestCase::OsIo { temp_file_content: None, args: vec![], stdin: b"hello world\n".to_vec(), expected_stdout: b"hello world\n".to_vec() },
                TestCase::OsIo { temp_file_content: None, args: vec![], stdin: b"".to_vec(), expected_stdout: b"".to_vec() },
                TestCase::OsIo { temp_file_content: None, args: vec![], stdin: b"line1\nline2\nline3\n".to_vec(), expected_stdout: b"line1\nline2\nline3\n".to_vec() },
            ],
        },
        Rul50Task {
            id: "RUL50-34",
            tier: Tier::D,
            title: "File Size via SysStat",
            prompt: "Write a cap STDIO|FS_READ|DIVERGE .rls program that takes a file path in CLI arg 0 (SysArgv), calls SysStat with dirfd=-100 to read its byte size (field 0 of the 8-i64 stat buffer), prints the decimal size followed by '\\n' to stdout (fd 1), and exits with SysExit(0).",
            cases: vec![
                TestCase::OsIo { temp_file_content: Some(b"".to_vec()), args: vec!["__FILE__".to_owned()], stdin: vec![], expected_stdout: b"0\n".to_vec() },
                TestCase::OsIo { temp_file_content: Some(b"hello".to_vec()), args: vec!["__FILE__".to_owned()], stdin: vec![], expected_stdout: b"5\n".to_vec() },
                TestCase::OsIo { temp_file_content: Some(vec![b'x'; 1234]), args: vec!["__FILE__".to_owned()], stdin: vec![], expected_stdout: b"1234\n".to_vec() },
            ],
        },
        Rul50Task {
            id: "RUL50-35",
            tier: Tier::D,
            title: "Read File via SysOpenAt",
            prompt: "Write a cap STDIO|FS_READ|DIVERGE .rls program that opens the file path given in CLI arg 0 via SysOpenAt (dirfd=-100, flags=0, mode=0), reads all bytes via SysRead, writes them to stdout (fd 1) via SysWrite, closes the fd with SysClose, and exits with SysExit(0).",
            cases: vec![
                TestCase::OsIo { temp_file_content: Some(b"alpha\nbeta\n".to_vec()), args: vec!["__FILE__".to_owned()], stdin: vec![], expected_stdout: b"alpha\nbeta\n".to_vec() },
                TestCase::OsIo { temp_file_content: Some(b"".to_vec()), args: vec!["__FILE__".to_owned()], stdin: vec![], expected_stdout: b"".to_vec() },
                TestCase::OsIo { temp_file_content: Some(b"0123456789".to_vec()), args: vec!["__FILE__".to_owned()], stdin: vec![], expected_stdout: b"0123456789".to_vec() },
            ],
        },
        Rul50Task {
            id: "RUL50-36",
            tier: Tier::D,
            title: "Write File and Read Back",
            prompt: "Write a cap STDIO|FS_READ|FS_WRITE .rls program that opens the file path in CLI arg 0 with flags=577 (O_CREAT|O_WRONLY|O_TRUNC) and mode=420 (0o644), writes \"rul-v09\", closes it, reopens it read-only (flags=0, mode=0), reads it back, writes the read bytes to stdout (fd 1), closes it, and exits with SysExit(0).",
            cases: vec![
                TestCase::OsIo { temp_file_content: None, args: vec!["__FILE__".to_owned()], stdin: vec![], expected_stdout: b"rul-v09".to_vec() },
                TestCase::OsIo { temp_file_content: Some(b"old-data-to-truncate".to_vec()), args: vec!["__FILE__".to_owned()], stdin: vec![], expected_stdout: b"rul-v09".to_vec() },
                TestCase::OsIo { temp_file_content: Some(b"".to_vec()), args: vec!["__FILE__".to_owned()], stdin: vec![], expected_stdout: b"rul-v09".to_vec() },
            ],
        },
        Rul50Task {
            id: "RUL50-37",
            tier: Tier::D,
            title: "Monotonic Clock Check",
            prompt: "Write a cap STDIO|CLOCK .rls program that calls SysClockGettime(1) twice (t1, t2). If t1 > 0 and t2 >= t1 write \"ok\\n\" to stdout (fd 1), else write \"bad\\n\", then exit with SysExit(0).",
            cases: vec![
                TestCase::OsIo { temp_file_content: None, args: vec![], stdin: vec![], expected_stdout: b"ok\n".to_vec() },
                TestCase::OsIo { temp_file_content: None, args: vec!["run2".to_owned()], stdin: vec![], expected_stdout: b"ok\n".to_vec() },
                TestCase::OsIo { temp_file_content: None, args: vec!["run3".to_owned()], stdin: vec![], expected_stdout: b"ok\n".to_vec() },
            ],
        },
        Rul50Task {
            id: "RUL50-38",
            tier: Tier::D,
            title: "UDP Loopback Echo",
            prompt: "Write a cap STDIO|NET .rls program that creates an IPv4 UDP socket (AF_INET=2, SOCK_DGRAM=2), binds 127.0.0.1:0, queries its bound sockaddr via SysGetsockname, sends CLI arg 0 to itself via SysSendTo, receives it via SysRecvFrom, writes the received bytes to stdout (fd 1), closes the socket, and exits with SysExit(0).",
            cases: vec![
                TestCase::OsIo { temp_file_content: None, args: vec!["ping".to_owned()], stdin: vec![], expected_stdout: b"ping".to_vec() },
                TestCase::OsIo { temp_file_content: None, args: vec!["udp-v09-ok".to_owned()], stdin: vec![], expected_stdout: b"udp-v09-ok".to_vec() },
                TestCase::OsIo { temp_file_content: None, args: vec!["a".to_owned()], stdin: vec![], expected_stdout: b"a".to_vec() },
            ],
        },
        Rul50Task {
            id: "RUL50-39",
            tier: Tier::D,
            title: "TCP Loopback Epoll Echo",
            prompt: "Write a cap STDIO|NET|DIVERGE .rls program that binds a TCP IPv4 listener on 127.0.0.1:0, connects a client socket, accepts the server socket, registers the server socket in SysEpollCreate/SysEpollCtl (EPOLLIN=1), writes CLI arg 0 from client, waits via SysEpollWait, reads on server, writes received bytes to stdout (fd 1), closes all fds, and exits with SysExit(0).",
            cases: vec![
                TestCase::OsIo { temp_file_content: None, args: vec!["tcp-hello".to_owned()], stdin: vec![], expected_stdout: b"tcp-hello".to_vec() },
                TestCase::OsIo { temp_file_content: None, args: vec!["epoll-ok".to_owned()], stdin: vec![], expected_stdout: b"epoll-ok".to_vec() },
                TestCase::OsIo { temp_file_content: None, args: vec!["z".to_owned()], stdin: vec![], expected_stdout: b"z".to_vec() },
            ],
        },
        Rul50Task {
            id: "RUL50-40",
            tier: Tier::D,
            title: "Columnar Region Bridge Scale-Sum",
            prompt: "Write a cap 0x0 .rls program with u8:input (slot 0, lo=0 hi=64) and f64:plain (slot 1, lo=0 hi=64). In entry main(), copy each input byte cast to f64 into slot 1, then call a Columnar Kernel Func (fg=1 pol=simd) using RegionColumn (f64x4), Mul by 2.0, RegionColumnStore, and ReduceSum returning f64.",
            cases: vec![
                TestCase::StructuredF64 { stdin: vec![1, 2, 3, 4], expected: 20.0 },
                TestCase::StructuredF64 { stdin: vec![10, 20, 30, 40, 50], expected: 300.0 },
                TestCase::StructuredF64 { stdin: vec![0, 5, 0], expected: 10.0 },
            ],
        },

        // ==================== TIER E (v0.8-v0.9 Chan, Task & CAP_FFI) ====================
        Rul50Task {
            id: "RUL50-41",
            tier: Tier::E,
            title: "Bounded Scalar Channel Sum",
            prompt: "Write a cap TASK .rls program with u8:input (slot 0, lo=0 hi=16) and chan 0 cap=16 kind=i64. Read n=input[0] (1..=10), send integers 1..=n via ChanTrySend, close chan 0 via ChanClose, drain with ChanTryRecv + ChanRecvVal summing all values, and return i64.",
            cases: vec![
                TestCase::StructuredI64 { stdin: vec![1], expected: 1 },
                TestCase::StructuredI64 { stdin: vec![5], expected: 15 },
                TestCase::StructuredI64 { stdin: vec![10], expected: 55 },
            ],
        },
        Rul50Task {
            id: "RUL50-42",
            tier: Tier::E,
            title: "Linear Region Channel Transfer",
            prompt: "Write a cap TASK|DIVERGE .rls program with u8:input (slot 0, lo=0 hi=256), two u8:plain regions (slot 1 and slot 2, lo=0 hi=256), and chan 0 cap=4 kind=region:u8 max=256. Copy input into slot 1, RegionDrop slot 2, ChanSend slot 1 on chan 0, ChanRecv into slot 2, sum all bytes of slot 2, and return i64.",
            cases: vec![
                TestCase::StructuredI64 { stdin: b"".to_vec(), expected: 0 },
                TestCase::StructuredI64 { stdin: vec![10, 20, 30], expected: 60 },
                TestCase::StructuredI64 { stdin: b"RUL".to_vec(), expected: 82 + 85 + 76 },
            ],
        },
        Rul50Task {
            id: "RUL50-43",
            tier: Tier::E,
            title: "Worker TaskSpawn + TaskJoin",
            prompt: "Write a cap TASK|DIVERGE .rls program with u8:input (slot 0, lo=0 hi=16), a worker Func f0(x: i64) -> i64 (func_region_effect slot=none) returning x * x + 7, and entry main() that loads x=input[0], spawns f0(x) via TaskSpawn, joins via TaskJoin, and returns i64.",
            cases: vec![
                TestCase::StructuredI64 { stdin: vec![0], expected: 7 },
                TestCase::StructuredI64 { stdin: vec![5], expected: 32 },
                TestCase::StructuredI64 { stdin: vec![12], expected: 151 },
            ],
        },
        Rul50Task {
            id: "RUL50-44",
            tier: Tier::E,
            title: "Two-Worker Channel Fan-In",
            prompt: "Write a cap TASK|DIVERGE .rls program with u8:input (slot 0, lo=0 hi=16), chan 0 cap=4 kind=i64, a worker Func f0(x: i64) -> i64 (slot=none) that sends x * 10 to chan 0 via ChanSend, and entry main() that spawns two workers with input[0] and input[1], receives both values via ChanRecv+ChanRecvVal, joins both tasks, and returns their sum (i64).",
            cases: vec![
                TestCase::StructuredI64 { stdin: vec![3, 4], expected: 70 },
                TestCase::StructuredI64 { stdin: vec![0, 9], expected: 90 },
                TestCase::StructuredI64 { stdin: vec![15, 25], expected: 400 },
            ],
        },
        Rul50Task {
            id: "RUL50-45",
            tier: Tier::E,
            title: "CAP_FFI libc strlen",
            prompt: "Write a cap FFI .rls program with u8:input (slot 0, lo=0 hi=256) containing a NUL-terminated ASCII string and ffi 0 lib=\"libc.so.6\" sym=\"strlen\" params=ptr_nul ret=i64. Lease slot 0, construct FfiBuf ptr_nul over [0..len), call strlen via FfiCall, end lease, and return i64.",
            cases: vec![
                TestCase::StructuredI64 { stdin: b"\0".to_vec(), expected: 0 },
                TestCase::StructuredI64 { stdin: b"hello\0".to_vec(), expected: 5 },
                TestCase::StructuredI64 { stdin: b"rul-ffi-v09\0".to_vec(), expected: 11 },
            ],
        },
        Rul50Task {
            id: "RUL50-46",
            tier: Tier::E,
            title: "CAP_FFI libc memcmp Halves",
            prompt: "Write a cap FFI .rls program with u8:input (slot 0, lo=0 hi=256) of even length 2*k and ffi 0 lib=\"libc.so.6\" sym=\"memcmp\" params=ptr_ro,ptr_ro,i64 ret=i64. Lease slot 0, compare [0..k) against [k..2*k) via memcmp, end lease, and return 1 (i64) if equal (rc == 0), else 0.",
            cases: vec![
                TestCase::StructuredI64 { stdin: b"abab".to_vec(), expected: 1 },
                TestCase::StructuredI64 { stdin: b"abcd".to_vec(), expected: 0 },
                TestCase::StructuredI64 { stdin: b"rul09rul09".to_vec(), expected: 1 },
            ],
        },
        Rul50Task {
            id: "RUL50-47",
            tier: Tier::E,
            title: "CAP_FFI libm hypot",
            prompt: "Write a cap FFI .rls program with u8:input (slot 0, lo=0 hi=16) and ffi 0 lib=\"libm.so.6\" sym=\"hypot\" params=f64,f64 ret=f64. Load a=input[0] and b=input[1], cast both to f64, call hypot(a, b) via FfiCall, and return f64.",
            cases: vec![
                TestCase::StructuredF64 { stdin: vec![3, 4], expected: 5.0 },
                TestCase::StructuredF64 { stdin: vec![5, 12], expected: 13.0 },
                TestCase::StructuredF64 { stdin: vec![8, 15], expected: 17.0 },
            ],
        },
        Rul50Task {
            id: "RUL50-48",
            tier: Tier::E,
            title: "CAP_FFI libcrypto SHA256",
            prompt: "Write a cap FFI .rls program with u8:input (slot 0, lo=0 hi=1024), u8:output (slot 1, lo=32 hi=32), and ffi 0 lib=\"libcrypto.so.3\" sym=\"SHA256\" params=ptr_ro,i64,ptr_mut ret=void. Lease slot 0, compute SHA256(input, len, output), end lease, and return the FfiCall result.",
            cases: vec![
                TestCase::StructuredBytes { stdin: b"".to_vec(), expected: sha_empty },
                TestCase::StructuredBytes { stdin: b"abc".to_vec(), expected: sha_abc },
                TestCase::StructuredBytes { stdin: b"rul".to_vec(), expected: sha_rul },
            ],
        },
        Rul50Task {
            id: "RUL50-49",
            tier: Tier::E,
            title: "CAP_FFI SQLite Parameterized Query",
            prompt: "Write a cap FFI .rls program with u8:input (slot 0, lo=0 hi=16) using libsqlite3.so.0 (sqlite3_open_v2, sqlite3_prepare_v2, sqlite3_bind_int64, sqlite3_step, sqlite3_column_int64, sqlite3_finalize, sqlite3_close_v2). Open \":memory:\" (flags=6, vfs=NULL), prepare \"SELECT ?1 * ?2 + 5\", bind a=input[0] and b=input[1], step, read column 0 as i64, finalize, close DB, and return the i64 result.",
            cases: vec![
                TestCase::StructuredI64 { stdin: vec![3, 4], expected: 17 },
                TestCase::StructuredI64 { stdin: vec![0, 9], expected: 5 },
                TestCase::StructuredI64 { stdin: vec![10, 20], expected: 205 },
            ],
        },
        Rul50Task {
            id: "RUL50-50",
            tier: Tier::E,
            title: "CAP_FFI SQLite Table Insert & SUM",
            prompt: "Write a cap FFI .rls program with u8:input (slot 0, lo=0 hi=16) using libsqlite3.so.0. Open \":memory:\" (flags=6), execute \"CREATE TABLE t(v INTEGER)\", insert the 3 unsigned bytes input[0], input[1], input[2] via parameterized \"INSERT INTO t VALUES(?)\" (resetting between steps), query \"SELECT SUM(v) FROM t\" reading column 0 as i64, finalize all statements, close DB, and return the sum (i64).",
            cases: vec![
                TestCase::StructuredI64 { stdin: vec![10, 20, 30], expected: 60 },
                TestCase::StructuredI64 { stdin: vec![0, 0, 0], expected: 0 },
                TestCase::StructuredI64 { stdin: vec![100, 150, 200], expected: 450 },
            ],
        },
    ]
}

// =========================================================================
// AC-2 (Offline, runs in standard `cargo test`): Corpus & Oracle Integrity
// =========================================================================

#[test]
fn test_v09_rul50_corpus_and_oracle_integrity() -> Result<(), String> {
    let tasks = build_rul50_tasks();
    assert_eq!(
        tasks.len(),
        50,
        "Rul-50 corpus must contain exactly 50 tasks"
    );

    let isa_card = fs::read_to_string(repo_root().join("bench/rul50/isa_card.md"))
        .map_err(|e| format!("read bench/rul50/isa_card.md: {e}"))?;
    assert!(
        isa_card.contains("FfiBuf")
            && isa_card.contains("FfiCall")
            && isa_card.contains("ArenaInput"),
        "isa_card.md must cover all tiers"
    );

    let mut seen_ids = HashSet::new();
    let mut tier_counts = [0usize; 5];

    for (idx, task) in tasks.iter().enumerate() {
        let expected_id = format!("RUL50-{:02}", idx + 1);
        assert_eq!(task.id, expected_id, "task #{idx} ID mismatch");
        assert!(seen_ids.insert(task.id), "duplicate task ID {}", task.id);
        assert!(
            !task.prompt.trim().is_empty() && task.prompt.is_ascii(),
            "task {} prompt must be non-empty ASCII English",
            task.id
        );
        assert!(
            task.cases.len() >= 3,
            "task {} has only {} test vectors (need >= 3)",
            task.id,
            task.cases.len()
        );
        let t_slot = match task.tier {
            Tier::A => 0,
            Tier::B => 1,
            Tier::C => 2,
            Tier::D => 3,
            Tier::E => 4,
        };
        if let Some(c) = tier_counts.get_mut(t_slot) {
            *c += 1;
        }

        // 1. Verify ground-truth reference .rls passes assemble + verify + Tier 0 == ELF64 AOT on all vectors
        let ref_path = repo_root().join(format!("bench/rul50/ref/{}.rls", task.id));
        let ref_src = fs::read_to_string(&ref_path)
            .map_err(|e| format!("read {}: {e}", ref_path.display()))?;
        match evaluate_rls_on_task(&ref_src, task) {
            EvalOutcome::Pass => {}
            other => {
                return Err(format!(
                    "reference solution for {} failed oracle: {other:?}",
                    task.id
                ));
            }
        }

        // 2. Negative mutation check: a valid, verifier-passing mutant returning wrong output MUST be rejected
        let mutant = build_negative_mutant_for_task(task);
        let mut_prog = assemble_rls(&mutant)
            .map_err(|e| format!("mutant for {} failed assemble: {e}", task.id))?;
        verify_program(&mut_prog)
            .map_err(|e| format!("mutant for {} failed verify: {e}", task.id))?;
        match evaluate_rls_on_task(&mutant, task) {
            EvalOutcome::RuntimeErr(_) => {}
            EvalOutcome::Pass => {
                return Err(format!(
                    "negative mutation oracle check FAILED for {}: wrong mutant unexpectedly passed!",
                    task.id
                ));
            }
            other => {
                return Err(format!(
                    "negative mutation for {} failed before oracle: {other:?}",
                    task.id
                ));
            }
        }
    }

    assert_eq!(
        tier_counts,
        [10, 10, 10, 10, 10],
        "expected exactly 10 tasks per tier A..E, got {tier_counts:?}"
    );
    Ok(())
}

// =========================================================================
// AC-2 (Live LLM Gate, `#[ignore]`): pass@1 >= 70% & pass@2 >= 86%
// =========================================================================

fn extract_rls_from_llm_response(raw: &str) -> String {
    // 1. Prefer fenced ```rls ... ``` or ``` ... ``` code block if present
    let mut in_fence = false;
    let mut fence_lines: Vec<&str> = Vec::new();
    let mut found_fence = false;
    for line in raw.lines() {
        let trimmed = line.trim();
        if !in_fence {
            if trimmed.starts_with("```") {
                in_fence = true;
                fence_lines.clear();
            }
        } else if trimmed.starts_with("```") {
            in_fence = false;
            if fence_lines
                .iter()
                .any(|l| l.trim_start().starts_with("cap "))
            {
                found_fence = true;
                break;
            }
        } else {
            fence_lines.push(line);
        }
    }
    if found_fence && !fence_lines.is_empty() {
        return fence_lines.join("\n") + "\n";
    }

    // 2. Fallback: skip any Warning:/preamble lines until first `cap ` directive
    let lines: Vec<&str> = raw.lines().collect();
    if let Some(start) = lines
        .iter()
        .position(|l| l.trim_start().starts_with("cap "))
    {
        let mut end = lines.len();
        for (i, l) in lines.iter().enumerate().skip(start) {
            if l.trim_start().starts_with("output ") {
                end = i + 1;
                break;
            }
        }
        return lines.get(start..end).unwrap_or(&[]).join("\n") + "\n";
    }
    raw.to_owned()
}

fn invoke_host_llm(prompt: &str) -> Result<String, String> {
    let cmd_bin = std::env::var("RUL50_LLM_CMD").unwrap_or_else(|_| "claude".to_owned());
    let model = std::env::var("RUL50_LLM_MODEL").unwrap_or_else(|_| "sonnet".to_owned());

    let output = if cmd_bin.ends_with("agy") {
        Command::new(&cmd_bin)
            .args(["-p", prompt, "--model", &model])
            .output()
            .map_err(|e| format!("spawn {cmd_bin}: {e}"))?
    } else {
        Command::new(&cmd_bin)
            .args([
                "-p",
                prompt,
                "--tools",
                "",
                "--no-session-persistence",
                "--model",
                &model,
            ])
            .output()
            .map_err(|e| format!("spawn {cmd_bin}: {e}"))?
    };

    if !output.status.success() {
        return Err(format!(
            "{cmd_bin} exited {:?}: {}",
            output.status.code(),
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

#[derive(Debug, Clone)]
struct TaskLiveResult {
    id: &'static str,
    tier: Tier,
    title: &'static str,
    pass1: bool,
    pass2: bool,
    attempt1_status: String,
    attempt2_status: String,
    latency1_ms: u64,
    latency2_ms: u64,
}

#[test]
#[ignore = "AC-2 live LLM synthesis gate; run with cargo test --release test_v09_rul50_live_llm_pass_at_1_gate -- --ignored --nocapture --test-threads=1"]
#[expect(
    clippy::too_many_lines,
    reason = "Live Rul-50 parallel LLM evaluation harness reporting per-tier and per-task pass@1/pass@2 metrics and asserting release gates"
)]
fn test_v09_rul50_live_llm_pass_at_1_gate() -> Result<(), String> {
    let isa_card = Arc::new(
        fs::read_to_string(repo_root().join("bench/rul50/isa_card.md"))
            .map_err(|e| format!("read isa_card.md: {e}"))?,
    );
    let tasks = Arc::new(build_rul50_tasks());
    let workers: usize = std::env::var("RUL50_WORKERS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(6)
        .clamp(1, 8);
    let model = std::env::var("RUL50_LLM_MODEL").unwrap_or_else(|_| "sonnet".to_owned());

    let next_idx = Arc::new(AtomicUsize::new(0));
    let results: Arc<Mutex<Vec<Option<TaskLiveResult>>>> =
        Arc::new(Mutex::new(vec![None; tasks.len()]));

    let wall_start = Instant::now();
    let mut handles = Vec::with_capacity(workers);
    for _ in 0..workers {
        let tasks_c = Arc::clone(&tasks);
        let card_c = Arc::clone(&isa_card);
        let idx_c = Arc::clone(&next_idx);
        let res_c = Arc::clone(&results);
        handles.push(thread::spawn(move || {
            loop {
                let i = idx_c.fetch_add(1, Ordering::Relaxed);
                let Some(task) = tasks_c.get(i) else {
                    break;
                };

                // Attempt 1 (zero-shot pass@1)
                let p1 = format!(
                    "{card}\n\n---\n## Synthesis Task ({id}: {title})\n{prompt}\n\nRespond with ONLY the complete valid `.rls` program inside a single ```rls fenced code block. Do not include explanations.\n",
                    card = card_c,
                    id = task.id,
                    title = task.title,
                    prompt = task.prompt
                );
                let t1 = Instant::now();
                let resp1 = invoke_host_llm(&p1);
                let lat1 = u64::try_from(t1.elapsed().as_millis()).unwrap_or(u64::MAX);

                let (pass1, st1, cand1, feedback) = match resp1 {
                    Err(e) => (false, format!("LLM_ERR: {e}"), String::new(), e),
                    Ok(raw1) => {
                        let code1 = extract_rls_from_llm_response(&raw1);
                        match evaluate_rls_on_task(&code1, task) {
                            EvalOutcome::Pass => (true, "PASS".to_owned(), code1, String::new()),
                            EvalOutcome::AssembleErr { raw, diag_json } => (
                                false,
                                format!("ASSEMBLE_ERR: {}", raw.lines().next().unwrap_or("")),
                                code1,
                                format!("`rul check --json` diagnostic:\n```json\n{diag_json}\n```"),
                            ),
                            EvalOutcome::VerifyErr { raw, diag_json } => (
                                false,
                                format!("VERIFY_ERR: {}", raw.lines().next().unwrap_or("")),
                                code1,
                                format!("`rul check --json` diagnostic:\n```json\n{diag_json}\n```"),
                            ),
                            EvalOutcome::RuntimeErr(e) => (
                                false,
                                format!("RUNTIME_ERR: {e}"),
                                code1,
                                format!("Execution test failure: {e}"),
                            ),
                        }
                    }
                };

                // Attempt 2 (1-turn diagnostic repair -> pass@2)
                let (pass2, st2, lat2) = if pass1 {
                    (true, "PASS(from #1)".to_owned(), 0u64)
                } else {
                    let p2 = format!(
                        "{card}\n\n---\n## Repair Task ({id}: {title})\nOriginal prompt:\n{prompt}\n\nYour previous `.rls` attempt failed:\n```rls\n{cand1}\n```\n\nError feedback:\n{feedback}\n\nFix the bug and respond with ONLY the complete corrected `.rls` program inside a single ```rls fenced code block.\n",
                        card = card_c,
                        id = task.id,
                        title = task.title,
                        prompt = task.prompt,
                    );
                    let t2 = Instant::now();
                    let resp2 = invoke_host_llm(&p2);
                    let l2 = u64::try_from(t2.elapsed().as_millis()).unwrap_or(u64::MAX);
                    match resp2 {
                        Err(e) => (false, format!("LLM_ERR: {e}"), l2),
                        Ok(raw2) => {
                            let code2 = extract_rls_from_llm_response(&raw2);
                            match evaluate_rls_on_task(&code2, task) {
                                EvalOutcome::Pass => (true, "REPAIRED".to_owned(), l2),
                                EvalOutcome::AssembleErr { raw, .. } => (
                                    false,
                                    format!("ASSEMBLE_ERR: {}", raw.lines().next().unwrap_or("")),
                                    l2,
                                ),
                                EvalOutcome::VerifyErr { raw, .. } => (
                                    false,
                                    format!("VERIFY_ERR: {}", raw.lines().next().unwrap_or("")),
                                    l2,
                                ),
                                EvalOutcome::RuntimeErr(e) => (false, format!("RUNTIME_ERR: {e}"), l2),
                            }
                        }
                    }
                };

                println!(
                    "[{id} | Tier {t}] pass@1={p1} ({l1}ms) pass@2={p2} ({l2}ms) | #1={st1} | #2={st2}",
                    id = task.id,
                    t = task.tier.short(),
                    p1 = if pass1 { "OK  " } else { "FAIL" },
                    l1 = lat1,
                    p2 = if pass2 { "OK  " } else { "FAIL" },
                    l2 = lat2,
                );

                let mut guard = res_c
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if let Some(slot) = guard.get_mut(i) {
                    *slot = Some(TaskLiveResult {
                        id: task.id,
                        tier: task.tier,
                        title: task.title,
                        pass1,
                        pass2,
                        attempt1_status: st1,
                        attempt2_status: st2,
                        latency1_ms: lat1,
                        latency2_ms: lat2,
                    });
                }
            }
        }));
    }

    for h in handles {
        let _ = h.join();
    }
    let wall_secs = wall_start.elapsed().as_secs_f64();

    let guard = results
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let ordered: Vec<TaskLiveResult> = guard.iter().filter_map(Clone::clone).collect();
    assert_eq!(ordered.len(), 50, "missing live evaluation results");

    let p1_total = ordered.iter().filter(|r| r.pass1).count();
    let p2_total = ordered.iter().filter(|r| r.pass2).count();
    let p1_pct = (p1_total as f64) * 2.0;
    let p2_pct = (p2_total as f64) * 2.0;

    let mut report = String::new();
    let _ = writeln!(report, "\n=== Rul-50 Live Synthesis Summary (model={model}, workers={workers}, wall={wall_secs:.1}s) ===");
    let _ = writeln!(report, "Overall: pass@1 = {p1_total}/50 ({p1_pct:.1}%), pass@2 = {p2_total}/50 ({p2_pct:.1}%), repair uplift = +{} tasks (+{:.1}%)",
        p2_total.saturating_sub(p1_total), p2_pct - p1_pct);
    for tier in [Tier::A, Tier::B, Tier::C, Tier::D, Tier::E] {
        let t_p1 = ordered.iter().filter(|r| r.tier == tier && r.pass1).count();
        let t_p2 = ordered.iter().filter(|r| r.tier == tier && r.pass2).count();
        let _ = writeln!(
            report,
            "  {:<44}: pass@1 = {t_p1:2}/10 ({:>5.1}%), pass@2 = {t_p2:2}/10 ({:>5.1}%)",
            tier.label(),
            (t_p1 as f64) * 10.0,
            (t_p2 as f64) * 10.0
        );
    }
    let _ = writeln!(
        report,
        "\n| ID | Tier | Task | pass@1 | pass@2 | Lat1 (ms) | Lat2 (ms) | Notes |"
    );
    let _ = writeln!(
        report,
        "| :--- | :---: | :--- | :---: | :---: | ---: | ---: | :--- |"
    );
    for r in &ordered {
        let note = if r.pass1 {
            "pass@1".to_owned()
        } else if r.pass2 {
            format!("repaired from `{}`", r.attempt1_status.replace('|', "/"))
        } else {
            format!(
                "#1: `{}`; #2: `{}`",
                r.attempt1_status.replace('|', "/"),
                r.attempt2_status.replace('|', "/")
            )
        };
        let _ = writeln!(
            report,
            "| {} | {} | {} | {} | {} | {} | {} | {} |",
            r.id,
            r.tier.short(),
            r.title,
            if r.pass1 { "PASS" } else { "FAIL" },
            if r.pass2 { "PASS" } else { "FAIL" },
            r.latency1_ms,
            r.latency2_ms,
            note
        );
    }

    println!("{report}");
    let raw_out = std::env::temp_dir().join("rul50_live_report.md");
    let _ = fs::write(&raw_out, &report);
    println!("Saved raw live report to {}", raw_out.display());

    assert!(
        p1_total >= 35,
        "Rul-50 pass@1 gate failed: {p1_total}/50 ({p1_pct:.1}%) < 35/50 (70.0%)"
    );
    assert!(
        p2_total >= 43,
        "Rul-50 pass@2 gate failed: {p2_total}/50 ({p2_pct:.1}%) < 43/50 (86.0%)"
    );
    assert!(
        p2_total >= p1_total,
        "pass@2 ({p2_total}) must be >= pass@1 ({p1_total})"
    );
    Ok(())
}
