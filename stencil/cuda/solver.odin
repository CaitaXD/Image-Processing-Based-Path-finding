package stencil_cuda

import cuda "procimg:odin-opencv/cuda"
import cv "procimg:odin-opencv"
import "base:runtime"
import cpmg "procimg:multigrid"
import cpush "procimg:stencil"

// The uploaded operator is read-only during solves and can be shared by workspaces.
Stencil :: struct {
    mg: cpmg.Multigrid,
    levels: [dynamic]Kernel,
    inv_diag_cpu: [dynamic]cv.Mat(f32),
    allocator: runtime.Allocator,
}

// Build and upload a hierarchy from one caller-defined fine operator. No host
// coefficient matrices are retained. The input may be released on return.
init :: proc(s: ^Stencil, fine: ^cpush.Kernel, w, h: int, allocator := context.allocator, coarsest := 16) {
    assert(s.levels == nil && w > 0 && h > 0)
    s.allocator = allocator
    cpmg.init(&s.mg, w, h, coarsest, allocator)
    count := len(s.mg.levels)

    // Build the full CPU-side hierarchy from the fine operator, mirroring CPU.
    cpu_levels: [dynamic]cpush.Kernel
    cpush.realloc(&cpu_levels, &s.mg, allocator)
    // copy fine into level 0
    for k in 0..<9 {
        copy(cpu_levels[0].coef[k].data[:w*h], fine.coef[k].data[:w*h])
    }
    copy(cpu_levels[0].active.data[:w*h], fine.active.data[:w*h])
    cpush.coarsen(&s.mg, cpu_levels[:])

    // Allocate GPU levels mirroring CPU stencil.realloc, then upload.
    realloc(&s.levels, &s.mg, allocator)
    for i in 0..<count {
        upload(&s.levels[i], &cpu_levels[i], s.mg.levels[i].w, s.mg.levels[i].h)
    }

    // Compute inv_diag on CPU for each level (mirrors CPU jacobi.level_init) for later upload.
    if s.inv_diag_cpu.allocator.procedure == nil do s.inv_diag_cpu.allocator = allocator
    resize(&s.inv_diag_cpu, count)
    for i in 0..<count {
        w, h := s.mg.levels[i].w, s.mg.levels[i].h
        cv.realloc(&s.inv_diag_cpu[i], h, w, allocator)
        for j in 0..<w*h {
            v := cpu_levels[i].coef[4].data[j]
            if v == 0 { s.inv_diag_cpu[i].data[j] = 1 } else { s.inv_diag_cpu[i].data[j] = 1 / v }
        }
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
        cuda.gpu_mat_destroy(l.active)
    }
    if s.levels != nil do delete(s.levels)
    for &m in s.inv_diag_cpu { if m.data != nil do cv.mat_destroy(&m) }
    if s.inv_diag_cpu != nil do delete(s.inv_diag_cpu)
    s.inv_diag_cpu = {}
    cpmg.destroy(&s.mg)
    s^ = {}
}
