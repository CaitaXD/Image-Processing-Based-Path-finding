package multigrid_stencil_cuda

import cuda "procimg:odin-opencv/cuda"
import cv "procimg:odin-opencv"
import "base:runtime"
import cpmg "procimg:multigrid"
import cpush "procimg:multigrid/stencil"

// The uploaded operator is read-only during solves and can be shared by workspaces.
Stencil :: struct {
    w, h: int,
    mg: cpmg.Multigrid,
    levels: [dynamic]Kernel,
    allocator: runtime.Allocator,
}

// Build and upload a hierarchy from one caller-defined fine operator. No host
// coefficient matrices are retained. The input may be released on return.
init :: proc(s: ^Stencil, fine: ^cpush.Kernel, w, h: int, allocator := context.allocator) {
    assert(s.levels == nil && w > 0 && h > 0)
    s.w, s.h = w, h
    s.allocator = allocator
    cpmg.init(&s.mg, w, h, MG_COARSEST, allocator)
    count := len(s.mg.levels)

    // Build the full CPU-side hierarchy from the fine operator, mirroring CPU.
    cpu_levels: [dynamic]cpush.Kernel
    cpush.ensure(&cpu_levels, &s.mg, allocator)
    // copy fine into level 0
    for k in 0..<9 {
        copy(cpu_levels[0].coef[k].data[:w*h], fine.coef[k].data[:w*h])
    }
    copy(cpu_levels[0].active.data[:w*h], fine.active.data[:w*h])
    cpush.build_coarse_levels(&s.mg, cpu_levels[:])

    // Allocate GPU levels mirroring CPU stencil.ensure, then upload.
    ensure(&s.levels, &s.mg, allocator)
    for i in 0..<count {
        upload(&s.levels[i], &cpu_levels[i], s.mg.levels[i].w, s.mg.levels[i].h)
    }

    // cleanup cpu levels
    for &k in cpu_levels {
        for kk in 0..<9 { if k.coef[kk].data != nil do cv.mat_destroy(&k.coef[kk]) }
        if k.active.data != nil do cv.mat_destroy(&k.active)
    }
    delete(cpu_levels)
}

// Destroy captured graphs and finish in-flight work before releasing either
// the solver or its workspace.
destroy :: proc(s: ^Stencil) {
    for &l in s.levels {
        for m in l.coef do cuda.gpu_mat_destroy(m)
        cuda.gpu_mat_destroy(l.inv_diag)
        cuda.gpu_mat_destroy(l.active)
    }
    if s.levels != nil do delete(s.levels)
    cpmg.destroy(&s.mg)
    s^ = {}
}

