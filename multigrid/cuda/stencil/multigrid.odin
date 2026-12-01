package multigrid_stencil_cuda

import cv "procimg:odin-opencv"
import cuda "procimg:odin-opencv/cuda"
import gpumg "procimg:multigrid/cuda"
import cpush "procimg:multigrid/stencil"
import cpmg "procimg:multigrid"

Kernel :: struct {
    w, h:     int,
    coef:     [9]cuda.GpuMat,
    inv_diag: cuda.GpuMat,
    active:   cuda.GpuMat,
}

LevelWorkspace :: struct {
    x, b, r: cuda.GpuMat,
}

MG_COARSEST :: 16
MG_OMEGA :: f32(0.7)
MG_PRE_SWEEPS :: 2
MG_POST_SWEEPS :: 2
MG_COARSE_SWEEPS :: 40

@(private)
mg_upload_level :: proc(g: ^Kernel, c: ^cpush.Kernel, w, h: int) {
    g.w = w
    g.h = h
    g.inv_diag = cuda.gpu_mat_new(i32(h), i32(w), 5)
    g.active = cuda.gpu_mat_new(i32(h), i32(w), 5)
    for k in 0..<9 {
        g.coef[k] = cuda.gpu_mat_new(i32(h), i32(w), 5)
        cuda.gpu_mat_upload(g.coef[k], &c.coef[k])
    }
    cuda.gpu_mat_upload(g.active, &c.active)
    // inv_diag = 1 / coef[4], with inactive cells (coef[4]==1 from build) -> 1
    inv_cpu: cv.Mat(f32)
    cv.realloc(&inv_cpu, h, w)
    defer cv.mat_destroy(&inv_cpu)
    for i in 0..<w*h {
        v := c.coef[4].data[i]
        if v == 0 { inv_cpu.data[i] = 1 } else { inv_cpu.data[i] = 1 / v }
    }
    cuda.gpu_mat_upload(g.inv_diag, &inv_cpu)
}