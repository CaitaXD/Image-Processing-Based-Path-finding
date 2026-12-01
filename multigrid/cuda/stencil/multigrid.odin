package multigrid_stencil_cuda

import cv "procimg:odin-opencv"
import cuda "procimg:odin-opencv/cuda"
import gpumg "procimg:multigrid/cuda"

@(private)
MG_Level :: struct {
    w, h:     int,
    coef:     [9]cuda.GpuMat,
    inv_diag: cuda.GpuMat,
    active:   cuda.GpuMat,
}

@(private)
MG_Work :: struct {
    x, b, r: cuda.GpuMat,
}

// Per-cell 3×3 row coefficients in row-major offset order, center at index 4.
// Supply a symmetric positive-definite operator suitable for damped Jacobi.
// Use an active mask of 1 for unknowns; inactive cells must be uncoupled.
// Coefficients for out-of-grid neighbors are ignored.
MG_Level_CPU :: struct {
    w, h:     int,
    coef:     [9]cv.Mat(f32),
    inv_diag: cv.Mat(f32),
    active:   cv.Mat(f32),
}

MG_COARSEST :: 16
MG_OMEGA :: f32(0.7)
MG_PRE_SWEEPS :: 2
MG_POST_SWEEPS :: 2
MG_COARSE_SWEEPS :: 40

mg_level_cpu_ensure :: proc(l: ^MG_Level_CPU, w, h: int, allocator := context.allocator) {
    l.w = w
    l.h = h
    cv.realloc(&l.inv_diag, h, w, allocator)
    cv.realloc(&l.active, h, w, allocator)
    for k in 0..<9 {
        cv.realloc(&l.coef[k], h, w, allocator)
    }
}

mg_level_cpu_destroy :: proc(l: ^MG_Level_CPU) {
    for &m in l.coef do cv.mat_destroy(&m)
    cv.mat_destroy(&l.inv_diag)
    cv.mat_destroy(&l.active)
    l^ = {}
}

@(private)
mg_upload_level :: proc(g: ^MG_Level, c: ^MG_Level_CPU) {
    g.w = c.w
    g.h = c.h
    g.inv_diag = cuda.gpu_mat_new(i32(c.h), i32(c.w), 5)
    g.active = cuda.gpu_mat_new(i32(c.h), i32(c.w), 5)
    for k in 0..<9 {
        g.coef[k] = cuda.gpu_mat_new(i32(c.h), i32(c.w), 5)
        cuda.gpu_mat_upload(g.coef[k], &c.coef[k])
    }
    cuda.gpu_mat_upload(g.inv_diag, &c.inv_diag)
    cuda.gpu_mat_upload(g.active, &c.active)
}

@(private)
mg_coarsen :: proc(f, c: ^MG_Level_CPU) {
    for k in 0..<9 {
        for i in 0..<c.w * c.h {
            c.coef[k].data[i] = 0
        }
    }
    for i in 0..<c.w * c.h {
        c.active.data[i] = 0
    }

    for y in 0..<f.h {
        for x in 0..<f.w {
            i := x + y * f.w
            if f.active.data[i] == 0 do continue
            block := x / 2 + (y / 2) * c.w
            c.active.data[block] = 1

            for k in 0..<9 {
                nx := x + k % 3 - 1
                ny := y + k / 3 - 1
                if nx < 0 || ny < 0 || nx >= f.w || ny >= f.h do continue
                if f.active.data[nx + ny * f.w] == 0 do continue
                dcx := nx / 2 - x / 2
                dcy := ny / 2 - y / 2
                c.coef[(dcy + 1) * 3 + dcx + 1].data[block] += f.coef[k].data[i]
            }
        }
    }

    for i in 0..<c.w * c.h {
        if c.active.data[i] == 0 do c.coef[4].data[i] = 1
        c.inv_diag.data[i] = 1 / c.coef[4].data[i]
    }
}

@(private)
mg_smooth :: proc(f: ^MG_Level, w: MG_Work, sweeps: int, stream: rawptr) {
    gpumg.smooth(f.coef, f.inv_diag, w.x, w.b, w.r, f.w, f.h, MG_OMEGA, sweeps, stream)
}

@(private)
mg_vcycle :: proc(levels: []MG_Level, work: []MG_Work, l: int, stream: rawptr) {
    f := &levels[l]
    fw := work[l]
    if l == len(levels) - 1 {
        gpumg.coarse_smooth(f.coef, f.inv_diag, fw.x, fw.b, f.w, f.h, MG_OMEGA, MG_COARSE_SWEEPS, stream)
        return
    }

    mg_smooth(f, fw, MG_PRE_SWEEPS, stream)
    gpumg.residual(f.coef, fw.x, fw.b, fw.r, f.w, f.h, stream)
    c := &levels[l + 1]
    cw := work[l + 1]
    gpumg.restrict(fw.r, cw.b, cw.x, f.w, f.h, c.w, c.h, stream)
    mg_vcycle(levels, work, l + 1, stream)
    gpumg.prolong(cw.x, f.active, fw.x, f.w, f.h, c.w, c.h, stream)
    mg_smooth(f, fw, MG_POST_SWEEPS, stream)
}
