#!/usr/bin/env bash
# Benchmark: identical f64 columnar kernel in C (AVX2/NEON/scalar, -O3 -march=native)
# vs Rul (.rls -> Tier-2 fused SIMD engine via `rul autotune` + standalone native AOT).
#
# Kernel: sum += (x > 100.0) ? x*x : 0.0   over data/arena_0.bin
#
# Usage: ./bench.sh [N] [C_ITERS] [RUL_ROUNDS]
#   N           column length (default 8388608 = 64 MiB)
#   C_ITERS     timed repetitions for the C & standalone AOT binaries (default 7, best-of)
#   RUL_ROUNDS  `rul autotune` invocations; min ExecNs per policy wins (default 5)
#
# Portable across stock macOS /bin/bash 3.2 and Linux Bash 4/5 (no `declare -A`).
set -euo pipefail
cd "$(dirname "$0")"
REPO_ROOT="$(cd ../.. && pwd)"

N="${1:-8388608}"
C_ITERS="${2:-7}"
RUL_ROUNDS="${3:-5}"

ORIG_ARENA_LINE="$(grep '^arena 0 len=' main.rul || true)"
restore_main_rls() {
  if [ -n "$ORIG_ARENA_LINE" ]; then
    sed -i.bak "s/^arena 0 len=.*$/$ORIG_ARENA_LINE/" main.rul && rm -f main.rul.bak
  fi
}
trap restore_main_rls EXIT

# --- locate / build the rul toolchain -------------------------------------
if [ -n "${RUL_BIN:-}" ]; then
  RUL="$RUL_BIN"
elif [ -x "$REPO_ROOT/target/release/rul" ]; then
  RUL="$REPO_ROOT/target/release/rul"
elif command -v rul >/dev/null 2>&1; then
  RUL="$(command -v rul)"
else
  echo "rul binary not found; building repo toolchain (cargo build --release --bin rul)" >&2
  (cd "$REPO_ROOT" && cargo build --release --bin rul)
  RUL="$REPO_ROOT/target/release/rul"
fi
echo "rul: $RUL ($("$RUL" version 2>/dev/null | head -1 || echo '?'))"

# --- data ------------------------------------------------------------------
python3 gen_data.py "$N"
if [ "$ORIG_ARENA_LINE" != "arena 0 len=$N lane=f64x8" ]; then
  sed -i.bak "s/^arena 0 len=[0-9]*/arena 0 len=$N/" main.rul && rm -f main.rul.bak
fi
DATA=data/arena_0.bin
BYTES=$(stat -f%z "$DATA" 2>/dev/null || stat -c%s "$DATA")

# --- C build & timed run (pure in-memory compute; fread outside timer) -----
CC="${CC:-cc}"
run_c() { # name, extra flags
  local name="$1"; shift
  "$CC" -O3 -march=native "$@" -o "bench_$name" main.c
  local out best
  out=$("./bench_$name" "$DATA" "$C_ITERS")
  best=$(echo "$out" | sed -n 's/.*best=\([0-9.]*\) ms/\1/p')
  echo "C-$name : $out"
  BEST_C_MS="$best"
}

run_c intrinsics
C_MS="$BEST_C_MS"
C_RES=$(./bench_intrinsics "$DATA" 1 | sed -n 's/result=\([^ ]*\).*/\1/p')

run_c autovec -DRUL_BENCH_NO_INTRINSICS -ffast-math
C_AUTO_MS="$BEST_C_MS"

# --- Rul: verify + autotune (Tier-2 engine, pure in-memory ExecNs) ---------
"$RUL" check main.rul >/dev/null
ALL_POLICY_LINES=""
for _ in $(seq 1 "$RUL_ROUNDS"); do
  OUT=$("$RUL" autotune main.rul)
  echo "$OUT" | sed 's/^/rul   : /' | tail -n +2
  ALL_POLICY_LINES="${ALL_POLICY_LINES}
$(echo "$OUT" | grep 'Policy=' || true)"
done

SUMMARY_T2=$(printf '%s\n' "$ALL_POLICY_LINES" | awk -v rounds="$RUL_ROUNDS" '
  /Policy=/ {
    pol = ""; ns = ""
    n = split($0, parts, /[| ]+/)
    for (i = 1; i <= n; i++) {
      if (parts[i] ~ /^Policy=/) { sub(/^Policy=/, "", parts[i]); pol = parts[i] }
      if (parts[i] ~ /^ExecNs=/) { sub(/^ExecNs=/, "", parts[i]); ns = parts[i] + 0 }
    }
    if (pol != "" && ns > 0) {
      if (!(pol in seen)) {
        seen[pol] = 1
        order[++count] = pol
        min_ns[pol] = ns
      } else if (ns < min_ns[pol]) {
        min_ns[pol] = ns
      }
    }
  }
  END {
    best_ms = -1
    best_pol = ""
    for (i = 1; i <= count; i++) {
      p = order[i]
      ms = min_ns[p] / 1e6
      printf "LINE:rul-%s(min of %s): %.3f ms\n", p, rounds, ms
      if (best_ms < 0 || ms < best_ms) {
        best_ms = ms
        best_pol = p
      }
    }
    if (best_pol != "") {
      printf "BEST:%.3f:%s\n", best_ms, best_pol
    }
  }
')

printf '%s\n' "$SUMMARY_T2" | sed -n 's/^LINE://p'
BEST_LINE=$(printf '%s\n' "$SUMMARY_T2" | sed -n 's/^BEST://p')
BEST_T2_MS=$(printf '%s' "$BEST_LINE" | cut -d: -f1)
BEST_POLICY=$(printf '%s' "$BEST_LINE" | cut -d: -f2)

# --- Rul standalone AOT binary (Linux ELF64 & Apple Silicon macOS Mach-O 64)
# Note: each invocation spawns an OS process and maps/loads the 64 MiB file,
# unlike main.c and `rul autotune` which time pure in-memory kernel compute.
RUL_AOT_BEST_MS=""
RUL_AOT_AVG_MS=""
HOST_OS="$(uname -s)"
case "$HOST_OS" in
  Linux|Darwin)
    "$RUL" build main.rul >/dev/null
    AOT_BIN=build/main
    if "$AOT_BIN" "$DATA" >/dev/null 2>&1; then
      AOT_STATS=$(python3 - "$AOT_BIN" "$DATA" "$C_ITERS" <<'PY'
import struct, subprocess, sys, time
exe, data_path, iters = sys.argv[1], sys.argv[2], int(sys.argv[3])
times = []
val = None
for _ in range(iters):
    t0 = time.perf_counter()
    out = subprocess.check_output([exe, data_path])
    dt = (time.perf_counter() - t0) * 1e3
    times.append(dt)
    if len(out) >= 8:
        val = struct.unpack("<d", out[:8])[0]
print(f"{min(times):.3f}:{sum(times)/len(times):.3f}:{val:.10e}")
PY
)
      RUL_AOT_BEST_MS=$(printf '%s' "$AOT_STATS" | cut -d: -f1)
      RUL_AOT_AVG_MS=$(printf '%s' "$AOT_STATS" | cut -d: -f2)
      RUL_AOT_VAL=$(printf '%s' "$AOT_STATS" | cut -d: -f3)
      echo "rul-AOT-standalone(best=${RUL_AOT_BEST_MS} ms, avg=${RUL_AOT_AVG_MS} ms of $C_ITERS, result=${RUL_AOT_VAL}; includes process spawn + file map)"
    fi
    ;;
  *)
    echo "rul-AOT-standalone: skipped on $HOST_OS shell harness"
    ;;
esac

# --- summary -----------------------------------------------------------------
echo "---------------------------------------------------------------"
echo "kernel: sum((x>100) ? x*x : 0), n=$N ($BYTES bytes)"
echo "C-intrinsics  best: ${C_MS} ms   (result=$C_RES, in-memory compute)"
echo "C-auto-vec    best: ${C_AUTO_MS} ms   (-O3 -ffast-math, in-memory compute)"
echo "Rul-T2        best: ${BEST_T2_MS} ms   (policy=$BEST_POLICY, in-process engine, in-memory compute)"
if [ -n "$RUL_AOT_BEST_MS" ]; then
  echo "Rul-AOT       best: ${RUL_AOT_BEST_MS} ms   (avg ${RUL_AOT_AVG_MS} ms; standalone native binary incl. process spawn + $BYTES B file map)"
fi
awk -v c="$C_MS" -v r="$BEST_T2_MS" 'BEGIN{printf "speedup (in-memory compute) C-intrinsics/Rul-T2 = %.2f x\n", c/r}'
