package heat

import "base:runtime"
import "procimg:multigrid"
import "procimg:jacobi"
import stencil "procimg:stencil"
import cv "procimg:odin-opencv"

WorkBuffers :: struct {
    a, b: cv.Mat(f32),
}

HeatSolver :: struct {
    navmap:   cv.Mat(f32),
    field:    cv.Mat(f32),
    coverage: cv.Mat(f32),
    kernel:   cv.Mat(f32),
    inv_sqrt: cv.Mat(f32),
    work:     WorkBuffers,
    rhs, solution: cv.Mat(f32),
    cg:       jacobi.CG_Workspace,
    keep:     f32,
    rate:     f32,
    decay:    f32,
    mg:       multigrid.Multigrid,
    mg_coarsest: int,
    config:      jacobi.Config,
    stencil:     [dynamic]stencil.Kernel,
    jacobi:      [dynamic]jacobi.Workspace,
}

init :: proc(s: ^HeatSolver, navmap: cv.Mat(f32), rate, decay: f32, allocator := context.allocator) {
    s.rate   = rate
    s.decay  = decay
    s.keep   = 1.0 - clamp(decay, 0.0, 1.0)

    w := int(navmap.cols)
    h := int(navmap.rows)

    cv.realloc(&s.field, h, w, allocator)
    cv.realloc(&s.navmap, h, w, allocator)
    cv.realloc(&s.coverage, h, w, allocator)
    kernel_init(&s.kernel, rate, decay, allocator)

    copy(s.navmap.data[:w * h], navmap.data[:w * h])

    // Traversal cost lives in the stencil coefficients, not in a diagonal
    // scaling. A = decay*I + arm*L_w is symmetric diagonally dominant for any
    // non-negative costs, so CG/multigrid stay valid. The old inv_sqrt trick
    // (1/sqrt(filter(mask))) rescaled the operator by ~1/cost and turned cheap
    // cells negative when costs were below ~0.16.
    cv.fill(&s.coverage, 0)

    cv.realloc(&s.inv_sqrt, h, w, allocator)
    for i in 0..<w * h {
        s.inv_sqrt.data[i] = s.navmap.data[i] > 0 ? 1 : 0
    }
    cv.fill(&s.field, 0)

    cv.realloc(&s.work.a, h, w, allocator)
    cv.realloc(&s.work.b, h, w, allocator)
    cv.realloc(&s.rhs, h, w, allocator)
    cv.realloc(&s.solution, h, w, allocator)
    jacobi.cg_ensure(&s.cg, w, h, allocator)

    if s.mg_coarsest == 0 do s.mg_coarsest = 4
    if s.config == (jacobi.Config{}) do s.config = jacobi.DEFAULT_CONFIG

    multigrid.init(&s.mg, w, h, s.mg_coarsest, allocator)
    stencil.realloc(&s.stencil, &s.mg, allocator)
    jacobi.ensure(&s.jacobi, &s.mg, allocator)
    stencil.load_weighted(&s.stencil[0], s.navmap.data[:w*h], rate, decay)
    stencil.coarsen(&s.mg, s.stencil[:])
    for i in 0..<len(s.mg.levels) {
        jacobi.level_init(&s.mg, s.stencil[:], s.jacobi[:], i)
    }
}

solver :: proc(navmap: cv.Mat(f32), rate, decay: f32, allocator := context.allocator) -> (s: HeatSolver, err: runtime.Allocator_Error) #optional_allocator_error {
    init(&s, navmap, rate, decay, allocator)
    return
}
