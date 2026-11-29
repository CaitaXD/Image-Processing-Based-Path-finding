#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

FRAMES=${FRAMES:-200}
RUNS=${RUNS:-5}
UNIT_COUNTS=${UNIT_COUNTS:-"1 100 1000 50000"}
OUT_DIR=${OUT_DIR:-/tmp/opencode/bench_results}

mkdir -p "$OUT_DIR"
for m in heat geodesic greedy; do
  odin build bench -o:speed -define:BENCH_MOVEMENT="$m" -out:"$OUT_DIR/bench_$m"
done

for n in $UNIT_COUNTS; do
  hyperfine \
    --warmup 1 \
    --runs "$RUNS" \
    -N \
    -n "heat $n" "$OUT_DIR/bench_heat $n $FRAMES" \
    -n "geodesic $n" "$OUT_DIR/bench_geodesic $n $FRAMES" \
    -n "greedy $n" "$OUT_DIR/bench_greedy $n $FRAMES"
done
