package jacobi_cuda

import cuda "procimg:odin-opencv/cuda"
import gpumg "procimg:multigrid/cuda"
import stencil "procimg:stencil/cuda"
import cpmg "procimg:multigrid"
import "base:runtime"

// Mutable PCG/V-cycle state, independent of the caller's RHS and solution.
// Use a separate workspace for each concurrent solve.
Config :: struct {
    omega:         f32,
    pre_sweeps:    int,
    post_sweeps:   int,
    coarse_sweeps: int,
}

DEFAULT_CONFIG :: Config{
    omega         = 0.7,
    pre_sweeps    = 2,
    post_sweeps   = 2,
    coarse_sweeps = 40,
}

// Per-level GPU work buffers (mirrors CPU jacobi.Workspace).
Workspace :: struct {
    inv_diag, x, b, r: cuda.GpuMat,
}

Jacobi :: struct {
    levels: []Workspace,
    direction, scalars, control, iteration: cuda.GpuMat,
    allocator: runtime.Allocator,
}

workspace_init :: proc(work: ^Jacobi, s: ^stencil.Stencil, allocator := context.allocator) {
    assert(work.levels == nil && len(s.levels) > 0)
    work.allocator = allocator
    work.levels = make([]Workspace, len(s.levels), allocator)
    for i in 0..<len(s.levels) {
        work.levels[i] = {
            inv_diag = cuda.gpu_mat_new(i32(s.mg.levels[i].h), i32(s.mg.levels[i].w), 5),
            x = cuda.gpu_mat_new(i32(s.mg.levels[i].h), i32(s.mg.levels[i].w), 5),
            b = cuda.gpu_mat_new(i32(s.mg.levels[i].h), i32(s.mg.levels[i].w), 5),
            r = cuda.gpu_mat_new(i32(s.mg.levels[i].h), i32(s.mg.levels[i].w), 5),
        }
    }
    work.direction = cuda.gpu_mat_new(i32(s.mg.levels[0].h), i32(s.mg.levels[0].w), 5)
    work.scalars = cuda.gpu_mat_new(1, 7, 5)
    work.control = cuda.gpu_mat_new(1, 1, 4)
    work.iteration = cuda.gpu_mat_new(1, 1, 4)
}

workspace_destroy :: proc(work: ^Jacobi) {
    if work.levels == nil do return
    for l in work.levels {
        cuda.gpu_mat_destroy(l.inv_diag)
        cuda.gpu_mat_destroy(l.x)
        cuda.gpu_mat_destroy(l.b)
        cuda.gpu_mat_destroy(l.r)
    }
    cuda.gpu_mat_destroy(work.direction)
    cuda.gpu_mat_destroy(work.scalars)
    cuda.gpu_mat_destroy(work.control)
    cuda.gpu_mat_destroy(work.iteration)
    delete(work.levels, work.allocator)
    work^ = {}
}

@(private)
mg_smooth :: proc(f: ^stencil.Kernel, w: Workspace, gw, gh: int, sweeps: int, stream: rawptr) {
    gpumg.smooth(f.coef, w.inv_diag, w.x, w.b, w.r, gw, gh, 0.7, sweeps, stream)
}

@(private)
mg_cycle :: proc(mg: ^cpmg.Multigrid, levels: []stencil.Kernel, work: []Workspace, l: int, stream: rawptr, w_cycle := false) {
    f := &levels[l]
    fw := work[l]
    fw_w, fw_h := mg.levels[l].w, mg.levels[l].h
    if l == len(levels) - 1 {
        gpumg.coarse_smooth(f.coef, fw.inv_diag, fw.x, fw.b, fw_w, fw_h, 0.7, 40, stream)
        return
    }

    mg_smooth(f, fw, fw_w, fw_h, 2, stream)
    gpumg.residual(f.coef, fw.x, fw.b, fw.r, fw_w, fw_h, stream)
    c := &levels[l + 1]
    cw := work[l + 1]
    cw_w, cw_h := mg.levels[l+1].w, mg.levels[l+1].h
    gpumg.restrict(fw.r, cw.b, cw.x, fw_w, fw_h, cw_w, cw_h, stream)
    mg_cycle(mg, levels, work, l + 1, stream, w_cycle)
    if w_cycle do mg_cycle(mg, levels, work, l + 1, stream, true)
    gpumg.prolong(cw.x, f.active, fw.x, fw_w, fw_h, cw_w, cw_h, stream)
    mg_smooth(f, fw, fw_w, fw_h, 2, stream)
}

// Solve A*x=b with a caller-provided initial guess in x. The result is
// written in place; b is unchanged. Both must be distinct, full-sized f32
// device matrices. Returns the number of PCG iterations.
solve :: proc(s: ^stencil.Stencil, work: ^Jacobi, b, x: cuda.GpuMat, max_iter := 5000, tol := f32(1e-2),
    w_cycle := false, diagonal := false,
) -> int {
    if max_iter <= 0 do return 0
    assert(!(w_cycle && diagonal))
    prepare(s, work, b, x, tol, w_cycle = w_cycle, diagonal = diagonal)
    if gpumg.read_int(work.control) != 0 do return 0

    for i in 1..=max_iter {
        cg_step(s, work, x, nil, w_cycle, diagonal)
        gpumg.conjugate_gradient_check(work.scalars, work.control, tol)
        if gpumg.read_int(work.control) != 0 do return i
    }
    return max_iter
}

// Enqueue the same initialization used by solve. For graph execution, capture
// this after updating b/x and before the conditional iteration node.
prepare :: proc(s: ^stencil.Stencil, work: ^Jacobi, b, x: cuda.GpuMat, tol: f32, stream: rawptr = nil,
    w_cycle := false, diagonal := false,
) {
    assert(b.ptr != nil, "jacobi prepare: b is nil")
    assert(x.ptr != nil, "jacobi prepare: x is nil")
    assert(int(cuda.gpu_mat_rows(b)) == s.mg.levels[0].h && int(cuda.gpu_mat_cols(b)) == s.mg.levels[0].w)
    assert(int(cuda.gpu_mat_rows(x)) == s.mg.levels[0].h && int(cuda.gpu_mat_cols(x)) == s.mg.levels[0].w)
    assert(cuda.gpu_mat_data(b) != cuda.gpu_mat_data(x))
    f := &s.levels[0]
    fw := work.levels[0]
    gpumg.residual_dot(f.coef, x, b, fw.b, work.scalars, 0, s.mg.levels[0].w, s.mg.levels[0].h, stream)
    gpumg.dot_device(fw.b, fw.b, work.scalars, 1, s.mg.levels[0].w, s.mg.levels[0].h, stream)
    gpumg.conjugate_gradient_init(x, fw.x, work.scalars, work.control, work.iteration, tol, s.mg.levels[0].w, s.mg.levels[0].h, stream)
    apply_preconditioner(s, work, stream, w_cycle, diagonal)
    gpumg.copy_dot(fw.x, work.direction, fw.b, work.scalars, 2, s.mg.levels[0].w, s.mg.levels[0].h, stream)
}

@(private)
apply_preconditioner :: proc(s: ^stencil.Stencil, work: ^Jacobi, stream: rawptr, w_cycle, diagonal: bool) {
    if diagonal {
        fw := &work.levels[0]
        cuda.gpu_mat_multiply(&fw.b, &fw.inv_diag, &fw.x, stream = stream)
    } else {
        mg_cycle(&s.mg, s.levels[:], work.levels, 0, stream, w_cycle)
    }
}

@(private)
cg_step :: proc(s: ^stencil.Stencil, work: ^Jacobi, x: cuda.GpuMat, stream: rawptr, w_cycle := false, diagonal := false) {
    f := &s.levels[0]
    fw := work.levels[0]
    gpumg.apply_dot(f.coef, work.direction, fw.r, work.scalars, 3, s.mg.levels[0].w, s.mg.levels[0].h, stream)
    gpumg.conjugate_gradient_update_vr(x, fw.b, work.direction, fw.r,
                                      work.scalars, work.control, fw.x, s.mg.levels[0].w, s.mg.levels[0].h, stream)
    apply_preconditioner(s, work, stream, w_cycle, diagonal)
    gpumg.dot_device(fw.b, fw.x, work.scalars, 4, s.mg.levels[0].w, s.mg.levels[0].h, stream)
    gpumg.conjugate_gradient_update_p(work.direction, fw.x, work.scalars, work.control, s.mg.levels[0].w, s.mg.levels[0].h, stream)
    gpumg.dot_device(fw.b, fw.b, work.scalars, 1, s.mg.levels[0].w, s.mg.levels[0].h, stream)
}

// Capture a reusable conditional loop. The caller owns the graph and must
// attach a prefix that calls prepare with the same x, workspace and tolerance.
// All device buffers referenced by the graph must stay alive until destruction.
capture_iterations :: proc(s: ^stencil.Stencil, work: ^Jacobi, x: cuda.GpuMat, max_iter: int, tol: f32) -> rawptr {
    assert(max_iter > 0)
    graph := gpumg.conditional_create(work.control)
    stream := gpumg.conditional_capture_begin(graph)
    cg_step(s, work, x, stream)
    gpumg.conditional_check(work.scalars, work.iteration, work.control, max_iter, tol, graph, stream)
    gpumg.conditional_capture_end(graph, stream)
    return graph
}

// Reads the status of the most recent conditional graph launch.
graph_status :: proc(work: ^Jacobi) -> (iterations: i32, converged: bool) {
    return gpumg.read_int(work.iteration), gpumg.read_int(work.control) != 0
}

// level_init is a no-op on CUDA: inv_diag is computed during upload.
level_init :: proc(s: ^stencil.Stencil, work: ^Jacobi, i: int) {
    _ = s; _ = work; _ = i
}

smooth :: proc(s: ^stencil.Stencil, work: ^Jacobi, i: int, sweeps: int, omega: f32, stream: rawptr = nil) {
    l := s.levels[i]
    w, h := s.mg.levels[i].w, s.mg.levels[i].h
    gpumg.smooth(l.coef, work.levels[i].inv_diag, work.levels[i].x, work.levels[i].b, work.levels[i].r, w, h, omega, sweeps, stream)
}

zero :: proc(s: ^stencil.Stencil, work: ^Jacobi, i: int, stream: rawptr = nil) {
    w, h := s.mg.levels[i].w, s.mg.levels[i].h
    gpumg.fill(work.levels[i].x, 0, w, h, stream)
}

restrict :: proc(s: ^stencil.Stencil, work: ^Jacobi, fi, ci: int, stream: rawptr = nil) {
    fw_w, fw_h := s.mg.levels[fi].w, s.mg.levels[fi].h
    cw_w, cw_h := s.mg.levels[ci].w, s.mg.levels[ci].h
    gpumg.restrict(work.levels[fi].r, work.levels[ci].b, work.levels[ci].x, fw_w, fw_h, cw_w, cw_h, stream)
}

prolong_add :: proc(s: ^stencil.Stencil, work: ^Jacobi, fi, ci: int, stream: rawptr = nil) {
    fw_w, fw_h := s.mg.levels[fi].w, s.mg.levels[fi].h
    cw_w, cw_h := s.mg.levels[ci].w, s.mg.levels[ci].h
    gpumg.prolong(work.levels[ci].x, s.levels[fi].active, work.levels[fi].x, fw_w, fw_h, cw_w, cw_h, stream)
}

vcycle :: proc(s: ^stencil.Stencil, work: ^Jacobi, index: int, stream: rawptr = nil) {
    mg_cycle(&s.mg, s.levels[:], work.levels, index, stream)
}
