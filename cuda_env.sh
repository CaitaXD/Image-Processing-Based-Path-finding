#!/usr/bin/env bash
# Source this before running a --cuda binary:  source cuda_env.sh
#
# The host driver (595.71.05) supports up to CUDA 13.2. Use the host libcuda
# stub plus a CUDA 13.0 userspace (cudart/nvrtc/nvjitlink) and a cuFFT 12.4
# (so.12) build that works for 128/512/2048 C2C plans on this sm_75 driver mix.

CUDA_DRV_DIR="${TMPDIR:-/tmp}/procimg-cudadrv"
CUDA_RT_DIR=/home/caita/Models/vllm_env/lib/python3.14/site-packages/nvidia/cu13/lib
CUFFT_RT_DIR="${CUFFT_RT_DIR:-/tmp/opencode/cufft12}"

mkdir -p "$CUDA_DRV_DIR"
ln -sf /run/host/usr/lib64/libcuda.so.1 "$CUDA_DRV_DIR/libcuda.so.1"
export LD_LIBRARY_PATH="$CUDA_DRV_DIR:$CUFFT_RT_DIR:$CUDA_RT_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
