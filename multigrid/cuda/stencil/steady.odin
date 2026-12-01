package multigrid_stencil_cuda

import cuda "procimg:odin-opencv/cuda"
import gpumg "procimg:multigrid/cuda"

// Solve A*x=b with a caller-provided initial guess in x. The result is
// written in place; b is unchanged. Both must be distinct, full-sized f32
// device matrices. Returns the number of PCG iterations.
solve :: proc(s: ^Solver, work: ^Workspace, b, x: cuda.GpuMat, max_iter := 5000, tol := f32(1e-2)) -> int {
    if max_iter <= 0 do return 0
    prepare(s, work, b, x, tol)
    if gpumg.read_int(work.control) != 0 do return 0

    for i in 1..=max_iter {
        cg_step(s, work, x, nil)
        gpumg.conjugate_gradient_check(work.scalars, work.control, tol)
        if gpumg.read_int(work.control) != 0 do return i
    }
    return max_iter
}

// Enqueue the same initialization used by solve. For graph execution, capture
// this after updating b/x and before the conditional iteration node.
prepare :: proc(s: ^Solver, work: ^Workspace, b, x: cuda.GpuMat, tol: f32, stream: rawptr = nil) {
    assert(b.ptr != nil && x.ptr != nil)
    assert(int(cuda.gpu_mat_rows(b)) == s.h && int(cuda.gpu_mat_cols(b)) == s.w)
    assert(int(cuda.gpu_mat_rows(x)) == s.h && int(cuda.gpu_mat_cols(x)) == s.w)
    assert(cuda.gpu_mat_data(b) != cuda.gpu_mat_data(x))
    f := &s.levels[0]
    fw := work.levels[0]
    gpumg.residual_dot(f.coef, x, b, fw.b, work.scalars, 0, s.w, s.h, stream)
    gpumg.dot_device(fw.b, fw.b, work.scalars, 1, s.w, s.h, stream)
    gpumg.conjugate_gradient_init(x, fw.x, work.scalars, work.control, work.iteration, tol, s.w, s.h, stream)
    mg_vcycle(s.levels, work.levels, 0, stream)
    gpumg.copy_dot(fw.x, work.direction, fw.b, work.scalars, 2, s.w, s.h, stream)
}

@(private)
cg_step :: proc(s: ^Solver, work: ^Workspace, x: cuda.GpuMat, stream: rawptr) {
    f := &s.levels[0]
    fw := work.levels[0]
    // Reuse the fine V-cycle residual buffer for A*p: it is dead as soon
    // as x and the CG residual (the V-cycle RHS) have been updated.
    gpumg.apply_dot(f.coef, work.direction, fw.r, work.scalars, 3, s.w, s.h, stream)
    gpumg.conjugate_gradient_update_vr(x, fw.b, work.direction, fw.r,
                                      work.scalars, work.control, fw.x, s.w, s.h, stream)
    mg_vcycle(s.levels, work.levels, 0, stream)
    gpumg.dot_device(fw.b, fw.x, work.scalars, 4, s.w, s.h, stream)
    gpumg.conjugate_gradient_update_p(work.direction, fw.x, work.scalars, work.control, s.w, s.h, stream)
    gpumg.dot_device(fw.b, fw.b, work.scalars, 1, s.w, s.h, stream)
}

// Capture a reusable conditional loop. The caller owns the graph and must
// attach a prefix that calls prepare with the same x, workspace and tolerance.
// All device buffers referenced by the graph must stay alive until destruction.
capture_iterations :: proc(s: ^Solver, work: ^Workspace, x: cuda.GpuMat, max_iter: int, tol: f32) -> rawptr {
    assert(max_iter > 0)
    graph := gpumg.conditional_create(work.control)
    stream := gpumg.conditional_capture_begin(graph)
    cg_step(s, work, x, stream)
    gpumg.conditional_check(work.scalars, work.iteration, work.control, max_iter, tol, graph, stream)
    gpumg.conditional_capture_end(graph, stream)
    return graph
}

// Reads the status of the most recent conditional graph launch.
graph_status :: proc(work: ^Workspace) -> (iterations: i32, converged: bool) {
    return gpumg.read_int(work.iteration), gpumg.read_int(work.control) != 0
}
