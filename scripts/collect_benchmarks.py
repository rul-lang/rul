#!/usr/bin/env python3
"""Offline benchmark collector for rul-lang/rul (Issue #104).

Runs the 18 offline benchmarks (the `rul-bench` binary plus 17 `#[ignore]`
release gates under `cargo test --release --lib`) without external Python
dependencies, writing structured provenance JSON (`results.json`), raw logs
(`logs/<id>.log`), and a GitHub Step Summary table (`summary.md`).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import subprocess
import sys
import time
from typing import Any

SCHEMA_VERSION = "1.0"
REPO_ROOT = Path(__file__).resolve().parent.parent
EXCLUDED_LIVE_LLM_GATES = (
    "v09_rul50_tests::test_v09_rul50_live_llm_pass_at_1_gate",
)


@dataclass(frozen=True)
class BenchmarkSpec:
    id: str
    category: str
    lib_test: str | None = None
    requires_avx2: bool = False
    requires_go: bool = False
    requires_axum_cache: bool = False


CATALOG: tuple[BenchmarkSpec, ...] = (
    BenchmarkSpec("rul-bench", "rul-bench"),
    BenchmarkSpec("aot_standalone_elf64_compile_latency_gate", "perf", "tests::test_aot_standalone_elf64_compile_latency_gate"),
    BenchmarkSpec("tc_core1_verifier_20k_linear_latency_gate", "linearity", "tests::test_tc_core1_control_stack_verifier_linear_latency_gate"),
    BenchmarkSpec("tc_core3_brainfuck_compile_latency_gate", "perf", "tc_core3_tests::test_tc_core3_brainfuck_compile_latency_gate"),
    BenchmarkSpec("tc_core4_performance_gate", "perf", "tc_core4_tests::test_tc_core4_performance_gate"),
    BenchmarkSpec("tc_core4_codegen_time_is_linear", "linearity", "tc_core4_tests::test_tc_core4_codegen_time_is_linear"),
    BenchmarkSpec("v06_performance_gate", "perf", "v06_stdlib_tests::test_v06_performance_gate"),
    BenchmarkSpec("v06_linear_verify_link_codegen", "linearity", "v06_stdlib_tests::test_v06_linear_verify_link_codegen"),
    BenchmarkSpec("v07_columnar_bridge_avx2_perf_gate", "perf", "v07_columnar_bridge_tests::test_v07_columnar_bridge_avx2_perf_gate", requires_avx2=True),
    BenchmarkSpec("v07_performance_gate", "perf", "v07_exit_tests::test_v07_performance_gate", requires_avx2=True),
    BenchmarkSpec("v07_linear_verify_link_codegen", "linearity", "v07_exit_tests::test_v07_linear_verify_link_codegen"),
    BenchmarkSpec("v08_http_kv_vs_go_and_axum_gate", "perf", "v08_exit_tests::test_v08_http_kv_vs_go_and_axum_gate", requires_go=True, requires_axum_cache=True),
    BenchmarkSpec("v08_linear_verify_link_codegen", "linearity", "v08_exit_tests::test_v08_linear_verify_link_codegen"),
    BenchmarkSpec("v09_linear_verify_link_codegen", "linearity", "v09_exit_tests::test_v09_linear_verify_link_codegen"),
    BenchmarkSpec("v10_linear_verify_link_codegen_both_archs", "linearity", "v10_conformance_tests::test_v10_linear_verify_link_codegen_both_archs"),
    BenchmarkSpec("compact_rul_assemble_overhead_gate", "perf", "compact_rul_tests::compact_rul_assemble_overhead_gate"),
    BenchmarkSpec("aot_bulk_u8_region_copy_speedup_gate", "perf", "v12_optimizer_bulk_tests::aot_bulk_u8_region_copy_speedup_gate"),
    BenchmarkSpec("zonemap_multicolumn_1m_release_speedup", "perf", "v13_multicolumn_zonemap_tests::zonemap_multicolumn_1m_release_speedup"),
)
CATALOG_BY_ID: dict[str, BenchmarkSpec] = {spec.id: spec for spec in CATALOG}


def _run_probe(cmd: list[str], cwd: Path | None = None) -> str | None:
    try:
        res = subprocess.run(
            cmd,
            cwd=cwd,
            shell=False,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if res.returncode != 0:
        return None
    lines = [line.strip() for line in res.stdout.splitlines() if line.strip()]
    return lines[0] if lines else ""


def _read_cpuinfo() -> tuple[str, bool]:
    machine = platform.machine().lower()
    is_x86_64 = machine in ("x86_64", "amd64")
    cpu_model = ""
    has_avx2 = False
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        try:
            text = cpuinfo.read_text(encoding="utf-8", errors="replace")
        except OSError:
            text = ""
        for line in text.splitlines():
            if not cpu_model and line.startswith(("model name", "Model", "Hardware")):
                parts = line.split(":", 1)
                if len(parts) == 2 and parts[1].strip():
                    cpu_model = parts[1].strip()
            if is_x86_64 and line.startswith("flags"):
                flags = set(line.split(":", 1)[1].split())
                if "avx2" in flags:
                    has_avx2 = True
    if not cpu_model and platform.system() == "Darwin":
        cpu_model = _run_probe(["sysctl", "-n", "machdep.cpu.brand_string"]) or ""
    if not cpu_model:
        cpu_model = platform.processor() or platform.machine() or "unknown"
    return cpu_model, has_avx2


def collect_environment() -> dict[str, Any]:
    cpu_model, has_avx2 = _read_cpuinfo()
    commit_sha = _run_probe(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT) or "unknown"
    git_ref = (
        os.environ.get("GITHUB_REF_NAME")
        or _run_probe(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=REPO_ROOT)
        or "unknown"
    )
    dirty_probe = _run_probe(["git", "status", "--porcelain"], cwd=REPO_ROOT)
    git_dirty: bool | None = None if dirty_probe is None else bool(dirty_probe)
    return {
        "commit_sha": commit_sha,
        "git_ref": git_ref,
        "git_dirty": git_dirty,
        "runner_os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "cpu_model": cpu_model,
        "cpu_cores_logical": os.cpu_count() or 0,
        "has_avx2": has_avx2,
        "rustc_version": _run_probe(["rustc", "--version"]),
        "cargo_version": _run_probe(["cargo", "--version"]),
        "go_version": _run_probe(["go", "version"]) if shutil.which("go") else None,
        "python_version": platform.python_version(),
    }


def build_command(spec: BenchmarkSpec) -> list[str]:
    if spec.lib_test is None:
        rel_bin = "./target/release/rul-bench.exe" if os.name == "nt" else "./target/release/rul-bench"
        bin_path = REPO_ROOT / rel_bin
        if bin_path.is_file() and os.access(bin_path, os.X_OK):
            return [rel_bin]
        return ["cargo", "run", "--release", "--bin", "rul-bench"]
    return [
        "cargo", "test", "--release", "--lib", spec.lib_test,
        "--", "--exact", "--ignored", "--nocapture", "--test-threads=1",
    ]


def check_skip_reason(spec: BenchmarkSpec, env: dict[str, Any]) -> str | None:
    reasons: list[str] = []
    is_x86_64 = platform.machine().lower() in ("x86_64", "amd64")
    if spec.requires_avx2 and is_x86_64 and not env["has_avx2"]:
        reasons.append("host x86_64 CPU lacks AVX2 flag")
    if spec.requires_go and shutil.which("go") is None:
        reasons.append("required 'go' toolchain not found on PATH")
    return "; ".join(reasons) if reasons else None


def parse_metrics(bench_id: str, output: str) -> dict[str, Any]:
    metrics: dict[str, Any] = {}
    if not output:
        return metrics
    try:
        if bench_id == "rul-bench":
            if m := re.search(r"Verify Latency\s*:\s*([0-9.]+)\s*us\s*\(([0-9.]+)\s*ns", output):
                metrics["verify_latency_us"] = float(m.group(1))
                metrics["verify_ns_per_node"] = float(m.group(2))
            if m := re.search(r"Verify Throughput\s*:\s*([0-9.]+)\s*GB/s", output):
                metrics["verify_gbps"] = float(m.group(1))
            rows: dict[str, dict[str, float]] = {}
            for m in re.finditer(
                r"^\s*\[([A-G])\][^|\n]+\|[ \t]*([0-9.]+)[ \t]*ms[ \t]*\|[^|\n]*\|[ \t]*([0-9.]+)[ \t]*GB/s[ \t]*\|[ \t]*([0-9.]+)x",
                output,
                re.MULTILINE,
            ):
                key = m.group(1)
                if key not in rows:
                    rows[key] = {
                        "median_ms": float(m.group(2)),
                        "gbps": float(m.group(3)),
                        "speedup_vs_c8": float(m.group(4)),
                    }
            if rows:
                metrics["columnar_10m"] = rows
        elif bench_id in ("tc_core4_performance_gate", "v06_performance_gate", "v07_performance_gate"):
            ratios: dict[str, float] = {}
            for m in re.finditer(
                r"^(fib|quicksort|sieve|sha256|brainfuck|json_parser|kv_store|wc_grep|cat|wc|grep|csv_agg)\s+([0-9.]+)ms\s+([0-9.]+)ms\s+([0-9.]+)x",
                output,
                re.MULTILINE,
            ):
                ratios[m.group(1)] = float(m.group(4))
            if ratios:
                metrics["ratio_vs_rustc_o"] = ratios
        elif bench_id == "v07_columnar_bridge_avx2_perf_gate":
            if m := re.search(
                r"standalone_min=([0-9.]+)\s*ms,\s*bridged_steady_min=([0-9.]+)\s*ms\s*\(ratio=([0-9.]+)x\)",
                output,
            ):
                metrics["standalone_min_ms"] = float(m.group(1))
                metrics["bridged_steady_min_ms"] = float(m.group(2))
                metrics["steady_ratio"] = float(m.group(3))
        elif bench_id == "v08_http_kv_vs_go_and_axum_gate":
            if m := re.search(
                r"^Rul ELF64 AOT\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9]+)\s+([0-9.]+)",
                output,
                re.MULTILINE,
            ):
                metrics["rul_rps"] = float(m.group(1))
                metrics["rul_p50_us"] = float(m.group(2))
                metrics["rul_p99_us"] = float(m.group(3))
                metrics["rul_elf_bytes"] = int(m.group(4))
                metrics["rul_compile_us"] = float(m.group(5))
            if m := re.search(r"Rul vs Go\s*:\s*RPS=([0-9.]+)x.*p99=([0-9.]+)x", output):
                metrics["rps_vs_go"] = float(m.group(1))
                metrics["p99_vs_go"] = float(m.group(2))
            if m := re.search(r"Rul vs Axum\s*:\s*RPS=([0-9.]+)x.*p99=([0-9.]+)x", output):
                metrics["rps_vs_axum"] = float(m.group(1))
                metrics["p99_vs_axum"] = float(m.group(2))
        elif bench_id in (
            "aot_standalone_elf64_compile_latency_gate",
            "tc_core3_brainfuck_compile_latency_gate",
        ):
            if m := re.search(
                r"median=(\d+)\s*ns\s*\(([0-9.]+)\s*us\),\s*min=(\d+)\s*ns,\s*elf_bytes=(\d+)",
                output,
            ):
                metrics["compile_median_ns"] = int(m.group(1))
                metrics["compile_median_us"] = float(m.group(2))
                metrics["compile_min_ns"] = int(m.group(3))
                metrics["elf_bytes"] = int(m.group(4))
        elif bench_id == "tc_core1_verifier_20k_linear_latency_gate":
            if m := re.search(
                r"arenas=(\d+),\s*nodes=(\d+),\s*runs=\d+:\s*median=([0-9.]+)\s*ms,\s*min=([0-9.]+)\s*ms",
                output,
            ):
                metrics["arenas"] = int(m.group(1))
                metrics["nodes"] = int(m.group(2))
                metrics["verify_median_ms"] = float(m.group(3))
                metrics["verify_min_ms"] = float(m.group(4))
        elif bench_id == "compact_rul_assemble_overhead_gate":
            if m := re.search(
                r"modules=(\d+),\s*max_extra_ns=(\d+),\s*max_canon_med_ns=(\d+),\s*max_compact_med_ns=(\d+)",
                output,
            ):
                metrics["modules"] = int(m.group(1))
                metrics["max_extra_ns"] = int(m.group(2))
                metrics["max_canon_med_ns"] = int(m.group(3))
                metrics["max_compact_med_ns"] = int(m.group(4))
        elif bench_id == "aot_bulk_u8_region_copy_speedup_gate":
            if m := re.search(
                r"64x1MiB copy:\s*bulk=(\d+)\s*us\s*vs\s*scalar=(\d+)\s*us\s*->\s*([0-9.]+)x\s*speedup",
                output,
            ):
                metrics["bulk_us"] = int(m.group(1))
                metrics["scalar_us"] = int(m.group(2))
                metrics["speedup"] = float(m.group(3))
        elif bench_id == "zonemap_multicolumn_1m_release_speedup":
            if m := re.search(
                r"\((\d+)/(\d+)\s+tiles pruned\):\s*no_zm=(\d+)ns,\s*with_zm=(\d+)ns,\s*speedup=([0-9.]+)x",
                output,
            ):
                metrics["tiles_pruned"] = int(m.group(1))
                metrics["total_tiles"] = int(m.group(2))
                metrics["no_zm_ns"] = int(m.group(3))
                metrics["with_zm_ns"] = int(m.group(4))
                metrics["speedup"] = float(m.group(5))
        else:
            if m := re.search(r"60k / 6k codegen ratio:\s*([0-9.]+)x", output):
                metrics["codegen_60k_6k_ratio"] = float(m.group(1))
            if m := re.search(r"verify_module\s*:\s*([0-9.]+)x", output):
                metrics["verify_60k_6k_ratio"] = float(m.group(1))
            if m := re.search(r"link_modules\s*:\s*([0-9.]+)x", output):
                metrics["link_60k_6k_ratio"] = float(m.group(1))
            if m := re.search(r"AOT codegen\s*:\s*([0-9.]+)x", output):
                metrics["codegen_60k_6k_ratio"] = float(m.group(1))
            if m := re.search(r"x86_64 codegen\s*:\s*([0-9.]+)x.*\|\s*([0-9.]+)\s*ns/node", output):
                metrics["x86_64_codegen_60k_6k_ratio"] = float(m.group(1))
                metrics["x86_64_stress_60k_ns_per_node"] = float(m.group(2))
            if m := re.search(r"AArch64 codegen\s*:\s*([0-9.]+)x.*\|\s*([0-9.]+)\s*ns/node", output):
                metrics["aarch64_codegen_60k_6k_ratio"] = float(m.group(1))
                metrics["aarch64_stress_60k_ns_per_node"] = float(m.group(2))
            if "x86_64_stress_60k_ns_per_node" not in metrics:
                if m := re.search(r"^stress_60k\s+\d+(?:\s+\d+){2,3}\s+([0-9]+\.[0-9]+)", output, re.MULTILINE):
                    metrics["stress_60k_ns_per_node"] = float(m.group(1))
    except (ValueError, TypeError):
        return metrics
    return metrics


def _tail_lines(text: str, limit: int = 20) -> list[str]:
    lines = [line[:300] for line in text.splitlines() if line.strip()]
    return lines[-limit:]


def run_one(spec: BenchmarkSpec, env: dict[str, Any], out_dir: Path, timeout_secs: int, dry_run: bool) -> dict[str, Any]:
    cmd = build_command(spec)
    skip_reason = check_skip_reason(spec, env)
    base: dict[str, Any] = {
        "id": spec.id,
        "category": spec.category,
        "requires_avx2": spec.requires_avx2,
        "requires_go": spec.requires_go,
        "requires_axum_cache": spec.requires_axum_cache,
        "exact_command": cmd,
        "command_display": shlex.join(cmd),
        "status": "dry_run",
        "skip_reason": None,
        "would_skip_reason": None,
        "exit_code": None,
        "duration_ms": None,
        "log_file": None,
        "parsed_metrics": {},
        "stdout_tail": [],
    }
    if dry_run:
        base["would_skip_reason"] = skip_reason
        return base
    if skip_reason is not None:
        base["status"] = "skipped"
        base["skip_reason"] = skip_reason
        return base

    logs_dir = out_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_rel = f"logs/{spec.id}.log"
    log_path = out_dir / log_rel
    started = time.monotonic()
    try:
        proc = subprocess.run(
            cmd,
            cwd=REPO_ROOT,
            shell=False,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_secs,
            check=False,
        )
        raw_out = proc.stdout or ""
        duration_ms = round((time.monotonic() - started) * 1000.0, 1)
        log_path.write_text(raw_out, encoding="utf-8")
        base.update(
            status="passed" if proc.returncode == 0 else "failed",
            exit_code=proc.returncode,
            duration_ms=duration_ms,
            log_file=log_rel,
            parsed_metrics=parse_metrics(spec.id, raw_out),
            stdout_tail=_tail_lines(raw_out),
        )
    except subprocess.TimeoutExpired as exc:
        raw = exc.output
        raw_out = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else (raw or "")
        raw_out = f"{raw_out}\n[collect_benchmarks] timed out after {timeout_secs}s\n"
        duration_ms = round((time.monotonic() - started) * 1000.0, 1)
        log_path.write_text(raw_out, encoding="utf-8")
        base.update(
            status="timeout",
            duration_ms=duration_ms,
            log_file=log_rel,
            parsed_metrics=parse_metrics(spec.id, raw_out),
            stdout_tail=_tail_lines(raw_out),
        )
    except OSError as exc:
        raw_out = f"[collect_benchmarks] execution error: {exc}\n"
        duration_ms = round((time.monotonic() - started) * 1000.0, 1)
        log_path.write_text(raw_out, encoding="utf-8")
        base.update(
            status="failed",
            duration_ms=duration_ms,
            log_file=log_rel,
            stdout_tail=[raw_out.strip()],
        )
    return base


def _format_metrics_cell(metrics: dict[str, Any]) -> str:
    if not metrics:
        return "—"
    parts: list[str] = []
    for k, v in metrics.items():
        if isinstance(v, dict):
            inner = ", ".join(
                f"{ik}={iv['median_ms']}ms" if isinstance(iv, dict) and "median_ms" in iv else f"{ik}={iv}x"
                for ik, iv in v.items()
            )
            parts.append(f"{k}: {inner}")
        else:
            parts.append(f"{k}={v}")
    text = "; ".join(parts)
    return text if len(text) <= 120 else f"{text[:117]}..."


def render_summary_md(payload: dict[str, Any]) -> str:
    env = payload["environment"]
    s = payload["summary"]
    sha = str(env.get("commit_sha", "unknown"))[:12]
    lines = [
        "# Rul Offline Benchmark Summary",
        "",
        f"- **Provenance**: `{payload['provenance']}` | **Generated (UTC)**: `{payload['generated_at_utc']}`",
        f"- **Commit**: `{sha}` (`{env.get('git_ref', 'unknown')}`, dirty=`{env.get('git_dirty')}`)",
        f"- **Host**: `{env.get('runner_os')}` | CPU: `{env.get('cpu_model')}` ({env.get('cpu_cores_logical')} cores, AVX2=`{env.get('has_avx2')}`)",
        f"- **Toolchains**: `{env.get('rustc_version') or 'none'}` | `{env.get('go_version') or 'go: unavailable'}` | Python `{env.get('python_version')}`",
        f"- **Counts**: total={s['total']}, passed={s['passed']}, failed={s['failed']}, skipped={s['skipped']}, timeout={s['timeout']}, dry_run={s['dry_run']}",
        "",
        "| Benchmark | Category | Status | Duration (ms) | Key Metrics | Notes |",
        "| :--- | :--- | :--- | ---: | :--- | :--- |",
    ]
    for b in payload["benchmarks"]:
        dur = "—" if b["duration_ms"] is None else f"{b['duration_ms']:.1f}"
        note = b["skip_reason"] or (f"would skip: {b['would_skip_reason']}" if b.get("would_skip_reason") else (b["log_file"] or "—"))
        metrics_cell = _format_metrics_cell(b["parsed_metrics"]).replace("|", "\\|")
        note_cell = str(note).replace("|", "\\|")
        lines.append(
            f"| `{b['id']}` | `{b['category']}` | `{b['status']}` | {dur} | {metrics_cell} | {note_cell} |"
        )
    lines.extend([
        "",
        f"> Excluded live-LLM gates (require external credentials; never run in secretless CI): "
        f"`{', '.join(payload['excluded_live_llm_gates'])}`.",
        "",
    ])
    return "\n".join(lines)


def _positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid integer: {value!r}") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def print_catalog() -> None:
    print(f"{'ID':<44} {'CATEGORY':<10} {'AVX2':<5} {'GO':<4} {'AXUM':<5} TARGET")
    print("-" * 116)
    for spec in CATALOG:
        target = spec.lib_test or "./target/release/rul-bench"
        print(
            f"{spec.id:<44} {spec.category:<10} "
            f"{'yes' if spec.requires_avx2 else 'no':<5} "
            f"{'yes' if spec.requires_go else 'no':<4} "
            f"{'yes' if spec.requires_axum_cache else 'no':<5} {target}"
        )


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect offline Rul benchmarks into JSON + Markdown.")
    parser.add_argument("--suite", choices=("all", "rul-bench", "linearity", "perf"), default="all")
    parser.add_argument("--only", default=None, help="Comma-separated catalog benchmark IDs (allowlist-validated).")
    parser.add_argument("--out-dir", default="benchmark-artifacts", help="Output directory (default: benchmark-artifacts).")
    parser.add_argument("--timeout-secs", type=_positive_int, default=600, help="Per-benchmark timeout in seconds.")
    parser.add_argument("--dry-run", action="store_true", help="Emit metadata and commands without executing benchmarks.")
    parser.add_argument("--non-gating", action="store_true", help="Exit 0 even if executed benchmarks fail or time out.")
    parser.add_argument("--list", action="store_true", help=f"List all {len(CATALOG)} catalog benchmarks and exit 0.")
    args = parser.parse_args(argv)
    if args.only is not None:
        raw_ids = [part.strip() for part in args.only.split(",")]
        if not raw_ids or any(not part for part in raw_ids):
            parser.error("--only must be a non-empty comma-separated list of catalog IDs")
        unknown = [part for part in raw_ids if part not in CATALOG_BY_ID]
        if unknown:
            parser.error(f"unknown benchmark ID(s) in --only: {', '.join(unknown)}")
        args.only_set = set(raw_ids)
    else:
        args.only_set = None
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    if args.list:
        print_catalog()
        return 0

    selected = [
        spec for spec in CATALOG
        if (args.suite == "all" or spec.category == args.suite)
        and (args.only_set is None or spec.id in args.only_set)
    ]
    env = collect_environment()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = [run_one(spec, env, out_dir, args.timeout_secs, args.dry_run) for spec in selected]
    counts = {k: sum(1 for r in results if r["status"] == k) for k in ("passed", "failed", "skipped", "timeout", "dry_run")}
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "provenance": "ci-measured" if os.environ.get("GITHUB_ACTIONS") == "true" else "local-measured",
        "environment": env,
        "excluded_live_llm_gates": list(EXCLUDED_LIVE_LLM_GATES),
        "summary": {"total": len(results), **counts},
        "benchmarks": results,
    }
    (out_dir / "results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (out_dir / "summary.md").write_text(render_summary_md(payload), encoding="utf-8")
    if not args.non_gating and (counts["failed"] > 0 or counts["timeout"] > 0):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
