package stencil_cuda

import cv "procimg:odin-opencv"
import cuda "procimg:odin-opencv/cuda"
import gpumg "procimg:multigrid/cuda"
import cpush "procimg:stencil"
import cpmg "procimg:multigrid"

Kernel :: struct {
    coef:   [9]cuda.GpuMat,
    used:   bit_set[0..<9; u16],
    active: cuda.GpuMat,
}



MG_COARSEST :: 16
MG_OMEGA :: f32(0.7)
MG_PRE_SWEEPS :: 2
MG_POST_SWEEPS :: 2
MG_COARSE_SWEEPS :: 40

@(private)
upload :: proc(g: ^Kernel, c: ^cpush.Kernel, w, h: int) {
    for k in 0..<9 {
        cuda.gpu_mat_upload(g.coef[k], &c.coef[k])
    }
    cuda.gpu_mat_upload(g.active, &c.active)
}


// Allocate GPU storage for one level set, mirroring CPU stencil.ensure (geometry from mg).
ensure :: proc(kernels: ^[dynamic]Kernel, mg: ^cpmg.Multigrid, allocator := context.allocator) {
    if kernels.allocator.procedure == nil do kernels.allocator = allocator
    resize(kernels, len(mg.levels))
    for i in 0..<len(mg.levels) {
        w, h := mg.levels[i].w, mg.levels[i].h
        kernels[i].active = cuda.gpu_mat_new(i32(h), i32(w), 5)
        for k in 0..<9 {
            kernels[i].coef[k] = cuda.gpu_mat_new(i32(h), i32(w), 5)
        }
    }
}

// Apply the stencil operator on GPU: out = A x (mirrors CPU stencil.apply).
apply :: proc(kernels: []Kernel, i: int, x, out: cuda.GpuMat, stream: rawptr = nil) {
    k := kernels[i]
    w := int(cuda.gpu_mat_cols(x))
    h := int(cuda.gpu_mat_rows(x))
    gpumg.apply(k.coef, x, out, w, h, stream)
}
