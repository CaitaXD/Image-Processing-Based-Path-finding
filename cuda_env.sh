#!/usr/bin/env bash
# Source this before running a --cuda binary:  source cuda_env.sh
#
# The system CUDA runtime (/opt/cuda, 13.5) is newer than the host driver
# (595.71.05, CUDA 13.2), so OpenCV fails with "driver version is insufficient".
# This points the loader at the host libcuda and a CUDA 13.0 runtime instead.

CUDA_DRV_DIR="${TMPDIR:-/tmp}/procimg-cudadrv"
CUDA_RT_DIR=/home/caita/.local/share/containers/storage/overlay/e76d1efc0de4019f92d79a33be0fe8512f36c2b9204208ef4570e06ca6ad0e75/diff/usr/local/cuda-13.0/targets/x86_64-linux/lib

mkdir -p "$CUDA_DRV_DIR"
ln -sf /run/host/usr/lib64/libcuda.so.1 "$CUDA_DRV_DIR/libcuda.so.1"
export LD_LIBRARY_PATH="$CUDA_DRV_DIR:$CUDA_RT_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
