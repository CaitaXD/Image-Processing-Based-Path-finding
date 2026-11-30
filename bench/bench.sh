#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

# QUICK=1 -> 5 frames, 1 run, two configs:
#   100x100   / 5,000 units
#   1000x1000 / 500,000 units
# GRID and UNIT_COUNTS may be set to override quick mode.
QUICK=${QUICK:-0}
if [ "$QUICK" = "1" ]; then
  FRAMES=${FRAMES:-5}
  RUNS=${RUNS:-1}
  if [ -n "${GRID:-}" ] || [ -n "${UNIT_COUNTS:-}" ]; then
    CONFIGS=("${GRID:-1000}:${UNIT_COUNTS:-500000}")
  else
    CONFIGS=("100:5000" "1000:500000")
  fi
else
  FRAMES=${FRAMES:-200}
  RUNS=${RUNS:-5}
  UNIT_COUNTS=${UNIT_COUNTS:-"1 100 1000 50000"}
  CONFIGS=("${GRID:-400}:$UNIT_COUNTS")
fi

CUDA=${CUDA:-0}
CUDA_ARG=""
CUDA_LABEL=""
if [ "$CUDA" = "1" ]; then
  CUDA_ARG="--cuda"
  CUDA_LABEL=" cuda"
  source cuda_env.sh
fi
OUT_DIR=${OUT_DIR:-/tmp/opencode/bench_results}
CSV=${CSV:-bench/results.csv}

mkdir -p "$OUT_DIR"
mkdir -p "$(dirname "$CSV")"
: > "$CSV"

if [ -n "${BENCH_MODES:-}" ]; then
  read -r -a MODES <<< "$BENCH_MODES"
elif [ "$CUDA" = "1" ]; then
  MODES=(heat geodesic tropical)
else
  MODES=(heat geodesic greedy tropical)
fi

FIRST=1
for config in "${CONFIGS[@]}"; do
  GRID=${config%%:*}
  UNIT_COUNTS=${config#*:}
  GRID_DEFINES=(-define:SIM_W="$GRID" -define:SIM_H="$GRID")
  GRID_OUT="$OUT_DIR/${GRID}x${GRID}"
  mkdir -p "$GRID_OUT"

  for m in "${MODES[@]}"; do
    odin build bench -o:speed -define:BENCH_MOVEMENT="$m" "${GRID_DEFINES[@]}" -out:"$GRID_OUT/bench_$m"
  done

  for n in $UNIT_COUNTS; do
    TMP="$GRID_OUT/bench_$n.csv"
    HF_ARGS=(--warmup 1 --runs "$RUNS" -N)
    for m in "${MODES[@]}"; do
      HF_ARGS+=(-n "$m$CUDA_LABEL ${GRID}x${GRID} $n" "$GRID_OUT/bench_$m $CUDA_ARG $n $FRAMES")
    done
    HF_ARGS+=(--export-csv "$TMP")
    hyperfine "${HF_ARGS[@]}" >/dev/null
    if [ "$FIRST" = "1" ]; then
      cp "$TMP" "$CSV"
      FIRST=0
    else
      tail -n +2 "$TMP" >> "$CSV"
    fi
  done
done

nu -c "open '$CSV' | table"
