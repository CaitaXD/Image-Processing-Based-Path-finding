#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

# QUICK=1 -> 20 measured frames after 5 warm-up frames, 3 runs, two configs:
#   100x100   / 5,000 units
#   1000x1000 / 500,000 units
# GRID and UNIT_COUNTS may be set to override quick mode.
QUICK=${QUICK:-0}
if [ "$QUICK" = "1" ]; then
  FRAMES=${FRAMES:-20}
  WARMUP=${WARMUP:-5}
  RUNS=${RUNS:-3}
  if [ -n "${GRID:-}" ] || [ -n "${UNIT_COUNTS:-}" ]; then
    CONFIGS=("${GRID:-1000}:${UNIT_COUNTS:-500000}")
  else
    CONFIGS=("100:5000" "1000:500000")
  fi
else
  FRAMES=${FRAMES:-200}
  WARMUP=${WARMUP:-10}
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
printf 'command,setup_s,frame_ms,mass\n' > "$CSV"

if [ -n "${BENCH_MODES:-}" ]; then
  read -r -a MODES <<< "$BENCH_MODES"
elif [ "$CUDA" = "1" ]; then
  MODES=(heat wavefront)
else
  MODES=(heat wavefront greedy)
fi

for config in "${CONFIGS[@]}"; do
  GRID=${config%%:*}
  UNIT_COUNTS=${config#*:}
  GRID_DEFINES=(-define:SIM_W="$GRID" -define:SIM_H="$GRID")
  GRID_OUT="$OUT_DIR/${GRID}x${GRID}"
  mkdir -p "$GRID_OUT"

  for m in "${MODES[@]}"; do
    ./build.sh build bench -o:speed -define:BENCH_MOVEMENT="$m" "${GRID_DEFINES[@]}" -out:"$GRID_OUT/bench_$m"
  done

  for n in $UNIT_COUNTS; do
    for m in "${MODES[@]}"; do
      sum_setup=0
      sum_frame=0
      mass=0
      for ((run = 1; run <= RUNS; run++)); do
        output=$("$GRID_OUT/bench_$m" $CUDA_ARG "$n" "$FRAMES" "$WARMUP")
        setup=$(awk '{for (i=1; i<=NF; i++) if ($i == "setup_s") print $(i+1)}' <<< "$output")
        frame=$(awk '{for (i=1; i<=NF; i++) if ($i == "frame_ms") print $(i+1)}' <<< "$output")
        mass=$(awk '{for (i=1; i<=NF; i++) if ($i == "mass") print $(i+1)}' <<< "$output")
        sum_setup=$(awk -v a="$sum_setup" -v b="$setup" 'BEGIN {printf "%.12f", a+b}')
        sum_frame=$(awk -v a="$sum_frame" -v b="$frame" 'BEGIN {printf "%.12f", a+b}')
      done
      avg_setup=$(awk -v s="$sum_setup" -v n="$RUNS" 'BEGIN {printf "%.9f", s/n}')
      avg_frame=$(awk -v s="$sum_frame" -v n="$RUNS" 'BEGIN {printf "%.9f", s/n}')
      label="$m$CUDA_LABEL ${GRID}x${GRID} $n"
      printf '%s,%s,%s,%s\n' "$label" "$avg_setup" "$avg_frame" "$mass" | tee -a "$CSV"
    done
  done
done

nu -c "open '$CSV' | table"
