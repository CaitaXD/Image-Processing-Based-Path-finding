package heat

import "base:runtime"
import "core:math"
import "procimg:multigrid"
import "procimg:jacobi"
import stencil "procimg:stencil"
import cv "procimg:odin-opencv"

WorkBuffers :: struct {
    a, b: cv.Mat(f32),
}

ConjugateGradient :: struct {
    b, v, r, z, p, q: cv.Mat(f32),
}

HeatSolver :: struct {
    navmap:   cv.Mat(f32),
    field:    cv.Mat(f32),
    coverage: cv.Mat(f32),
    kernel:   cv.Mat(f32),
    inv_sqrt: cv.Mat(f32),
    work:     WorkBuffers,
    cg:       ConjugateGradient,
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

    filter := s.kernel

    // SPD normalization on binary walkability (cost does not affect routing)
    // D0_i = sum_j k0_{i-j}*mask_j, mask_j = navmap_j>0
    // s_i = sqrt(mask_i/D0_i), A_ij = -k_ij*s_i*s_j, A_ii = 1-k_ii*s_i^2
    // A = I - keep*S0, eigenvalues in [decay, 2-decay]
    mask, _ := cv.mat_new(f32, h, w, context.temp_allocator)
    cv.threshold(&s.navmap, &mask, 0, 1, .BINARY)
    cv.filter_2d(&mask, &s.coverage, &filter)
    cv.convert_to(&s.coverage, &s.coverage, cv.mat_type_of(f32), f64(1 / max(s.keep, f32(1e-6))))

    cv.realloc(&s.inv_sqrt, h, w, allocator)
    for i in 0..<w * h {
        s.inv_sqrt.data[i] = 0
        if s.navmap.data[i] > 0 {
            d0 := s.coverage.data[i]
            if d0 > 0 {
                s.inv_sqrt.data[i] = 1 / math.sqrt(d0)
            }
        }
    }
    cv.fill(&s.field, 0)

    cv.realloc(&s.work.a, h, w, allocator)
    cv.realloc(&s.work.b, h, w, allocator)
    cg_mats := [?]^cv.Mat(f32){&s.cg.b, &s.cg.v, &s.cg.r, &s.cg.z, &s.cg.p, &s.cg.q}
    for m in cg_mats {
        cv.realloc(m, h, w, allocator)
    }

    if s.mg_coarsest == 0 do s.mg_coarsest = 4
    if s.config == (jacobi.Config{}) do s.config = jacobi.DEFAULT_CONFIG

    multigrid.init(&s.mg, w, h, s.mg_coarsest, allocator)
    stencil.realloc(&s.stencil, &s.mg, allocator)
    jacobi.ensure(&s.jacobi, &s.mg, allocator)
    stencil.load_weights(&s.stencil[0], s.kernel.data[:9])
    stencil.diag_scale(&s.stencil[0], s.inv_sqrt.data[:w*h])
    stencil.coarsen(&s.mg, s.stencil[:])
    for i in 0..<len(s.mg.levels) {
        jacobi.level_init(&s.mg, s.stencil[:], s.jacobi[:], i)
    }
}

solver :: proc(navmap: cv.Mat(f32), rate, decay: f32, allocator := context.allocator) -> (s: HeatSolver, err: runtime.Allocator_Error) #optional_allocator_error {
    init(&s, navmap, rate, decay, allocator)
    return
}
