package heat_cuda

import "base:runtime"
import "core:math"
import cv "../odin-opencv"
import cuda "../odin-opencv/cuda"
import "../maps"

// Re-export the HeatSolver type from heat package? No, we define our own.
// For now, this package provides CUDA-accelerated versions of the heavy
// image operations. The full solver conversion is a larger effort.

// GPU-accelerated Gaussian blur on a GpuMat
gpu_gaussian_blur :: proc(src, dst: cuda.GpuMat, ksize: i32, sigma: f64) {
    f := cuda.gpu_create_gaussian_filter(5, 5, ksize, sigma)  // CV_32F = 5
    cuda.gpu_filter_apply(f, src, dst)
    cuda.gpu_filter_destroy(f)
}

// GPU-accelerated filter2D
gpu_filter2d :: proc(src, dst: cuda.GpuMat, kernel: ^cv.Mat(f32)) {
    f := cuda.gpu_create_linear_filter(5, 5, kernel, -1, -1)
    cuda.gpu_filter_apply(f, src, dst)
    cuda.gpu_filter_destroy(f)
}

// GPU threshold
gpu_threshold :: proc(src, dst: cuda.GpuMat, thresh, maxval: f64, type: i32) -> f64 {
    return cuda.gpu_mat_threshold(src, dst, thresh, maxval, type)
}

// GPU add
gpu_add :: proc(src1, src2, dst: cuda.GpuMat) {
    cuda.gpu_mat_add(src1, src2, dst)
}

// GPU multiply
gpu_mul :: proc(src1, src2, dst: cuda.GpuMat, scale: f64 = 1) {
    cuda.gpu_mat_multiply(src1, src2, dst, scale)
}

// GPU magnitude
gpu_magnitude :: proc(x, y, mag: cuda.GpuMat) {
    cuda.gpu_mat_magnitude(x, y, mag)
}

// GPU merge (2 channels -> 2-channel? no, merge 2 -> 1? Actually merge creates multi-channel)
// Not directly needed for heat solver
