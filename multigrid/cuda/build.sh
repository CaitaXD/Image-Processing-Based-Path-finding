#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
/opt/cuda/bin/nvcc -O3 -arch=sm_75 -c gpumg.cu -o gpumg.o
ar rcs libgpumg.a gpumg.o
rm -f gpumg.o
echo "built libgpumg.a"
