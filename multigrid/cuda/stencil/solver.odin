package multigrid_stencil_cuda

import cuda "procimg:odin-opencv/cuda"
import "base:runtime"
import cpmg "procimg:multigrid"

// The uploaded operator is read-only during solves and can be shared by workspaces.
Solver :: struct {
    w, h: int,
    mg: cpmg.Multigrid,
    levels: []MG_Level,
    allocator: runtime.Allocator,
}

// Build and upload a hierarchy from one caller-defined fine operator. No host
// coefficient matrices are retained. The input may be released on return.
init :: proc(s: ^Solver, fine: ^MG_Level_CPU, allocator := context.allocator) {
    assert(s.levels == nil && fine.w > 0 && fine.h > 0)
    s.w, s.h = fine.w, fine.h
    s.allocator = allocator
    cpmg.init(&s.mg, fine.w, fine.h, MG_COARSEST, allocator)
    count := len(s.mg.levels)
    s.levels = make([]MG_Level, count, allocator)
    prev := fine^
    for i in 0..<count {
        mg_upload_level(&s.levels[i], &prev)
        if i == count - 1 do break
        next: MG_Level_CPU
        mg_level_cpu_ensure(&next, (prev.w + 1) / 2, (prev.h + 1) / 2, allocator)
        mg_coarsen(&prev, &next)
        if i > 0 do mg_level_cpu_destroy(&prev)
        prev = next
    }
    if count > 1 do mg_level_cpu_destroy(&prev)
}

// Destroy captured graphs and finish in-flight work before releasing either
// the solver or its workspace.
destroy :: proc(s: ^Solver) {
    for &l in s.levels {
        for m in l.coef do cuda.gpu_mat_destroy(m)
        cuda.gpu_mat_destroy(l.inv_diag)
        cuda.gpu_mat_destroy(l.active)
    }
    if s.levels != nil do delete(s.levels, s.allocator)
    cpmg.destroy(&s.mg)
    s^ = {}
}

