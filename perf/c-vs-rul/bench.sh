#!/usr/bin/env bash
# Benchmark: identical f64 columnar kernel in C (AVX2/scalar, -O3 -march=native)
# vs Rul (.rls -> Tier-2 fused SIMD engine via `rul autotune`).
#
# Kernel: sum += (x > 100.0) ? x*x : 0.0   over data/arena_0.bin
#
# Usage: ./bench.sh [N] [C_ITERS] [RUL_ROUNDS]
#   N           column length (default 8388608 = 64 MiB)
#   C_ITERS     timed repetitions for the C binary (default 7, best-of)
#   RUL_ROUNDS  `rul autotune` invocations; min ExecNs per policy wins (default 5)
#
# NOTE: `rul build`/`rul run` emit Linux ELF64 binaries. On Linux the script also
# times the native AOT ELF; on macOS it falls back to the in-process Tier-2
# engine timings reported by `rul autotune`.
set -euo pipefail
cd "$(dirname "$0")"
REPO_ROOT="$(cd ../.. && pwd)"

N="${1:-8388608}"
C_ITERS="${2:-7}"
RUL_ROUNDS="${3:-5}"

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
# keep the .rls arena length in sync with N (main.rls ships with the default)
sed -i.bak "s/^arena 0 len=[0-9]*/arena 0 len=$N/" main.rls && rm -f main.rls.bak
DATA=data/arena_0.bin
BYTES=$(stat -f%z "$DATA" 2>/dev/null || stat -c%s "$DATA")

# --- C build & timed run ----------------------------------------------------
CC="${CC:-cc}"
run_c() { # name, extra flags
  local name="$1"; shift
  "$CC" -O3 -march=native "$@" -o "bench_$name" main.c
  local out best ms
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

# --- Rul: verify + autotune (Tier-2 engine) ---------------------------------
"$RUL" check main.rls >/dev/null
BEST_T2_MS=""
BEST_POLICY=""
declare -A MIN_NS=()
for round in $(seq 1 "$RUL_ROUNDS"); do
  OUT=$("$RUL" autotune main.rls)
  echo "$OUT" | sed 's/^/rul   : /' | tail -n +2
  # parse "  - Policy=X | ExecNs=N | ..." lines
  while IFS= read -r line; do
    pol=$(echo "$line" | sed -n 's/.*Policy=\([A-Za-z0-9]*\).*/\1/p')
    ns=$(echo "$line"  | sed -n 's/.*ExecNs=\([0-9]*\).*/\1/p')
    [ -z "$pol" ] || [ -z "$ns" ] && continue
    prev=${MIN_NS[$pol]:-} 
    if [ -z "$prev" ] || [ "$ns" -lt "$prev" ]; then MIN_NS[$pol]=$ns; fi
  done <<< "$(echo "$OUT" | grep 'Policy=')"
done

for pol in "${!MIN_NS[@]}"; do
  ms=$(awk -v ns="${MIN_NS[$pol]}" 'BEGIN{printf "%.3f", ns/1e6}')
  echo "rul-$pol(min of $RUL_ROUNDS): ${ms} ms"
  # pick fastest policy for headline comparison
  if [ -z "$BEST_T2_MS" ] || awk -v a="$ms" -v b="$BEST_T2_MS" 'BEGIN{exit !(a<b)}'; then
    BEST_T2_MS="$ms"; BEST_POLICY="$pol"
  fi
done

# --- Rul AOT native ELF (Linux only) ----------------------------------------
RUL_AOT_MS=""
if [ "$(uname -s)" = "Linux" ]; then
  "$RUL" build main.rls >/dev/null
  ELF=build/main
  # probe: ELF takes the arena file path as argv[1], prints 8-byte f64 on stdout
  if "$ELF" "$DATA" >/dev/null 2>&1; then
    t0=$(python3 -c 'import time;print(time.perf_counter())')
    for _ in $(seq 1 "$C_ITERS"); do "$ELF" "$DATA" >/dev/null; done
    t1=$(python3 -c 'import time;print(time.perf_counter())')
    RUL_AOT_MS=$(awk -v d="$t0" -v e="$t1" -v i="$C_ITERS" 'BEGIN{printf "%.3f",(e-d)/i*1e3}')
    echo "rul-AOT-ELF(min-avg of $C_ITERS): ${RUL_AOT_MS} ms"
  fi
else
  echo "rul-AOT-ELF: skipped (AOT emits Linux ELF64; $(uname -s) cannot exec it)"
fi

# --- summary -----------------------------------------------------------------
echo "---------------------------------------------------------------"
echo "kernel: sum((x>100) ? x*x : 0), n=$N ($BYTES bytes)"
echo "C-intrinsics  best: ${C_MS} ms   (result=$C_RES)"
echo "C-auto-vec    best: ${C_AUTO_MS} ms   (-O3 -ffast-math, no intrinsics)"
echo "Rul-T2        best: ${BEST_T2_MS} ms   (policy=$BEST_POLICY, in-process engine)"
[ -n "$RUL_AOT_MS" ] && echo "Rul-AOT       avg : ${RUL_AOT_MS} ms   (native ELF64)"
if [ -n "$RUL_AOT_MS" ]; then
  awk -v c="$C_MS" -v r="$RUL_AOT_MS" 'BEGIN{printf "speedup  C-intrinsics/Rul-AOT = %.2f x\n", c/r}'
else
  awk -v c="$C_MS" -v r="$BEST_T2_MS" 'BEGIN{printf "speedup  C-intrinsics/Rul-T2   = %.2f x\n", c/r}'
fi
