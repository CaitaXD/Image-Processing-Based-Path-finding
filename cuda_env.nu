# Source this before running a --cuda binary:  source cuda_env.nu
#
# The system CUDA runtime (/opt/cuda, 13.5) is newer than the host driver
# (595.71.05, CUDA 13.2), so OpenCV fails with "driver version is insufficient".
# This points the loader at the host libcuda and a CUDA 13.0 runtime instead.

let cuda_drv_dir = "/tmp/procimg-cudadrv"
let cuda_rt_dir = "/home/caita/.local/share/containers/storage/overlay/e76d1efc0de4019f92d79a33be0fe8512f36c2b9204208ef4570e06ca6ad0e75/diff/usr/local/cuda-13.0/targets/x86_64-linux/lib"

mkdir $cuda_drv_dir
^ln -sf /run/host/usr/lib64/libcuda.so.1 $"($cuda_drv_dir)/libcuda.so.1"

$env.LD_LIBRARY_PATH = $"($cuda_drv_dir):($cuda_rt_dir)"
