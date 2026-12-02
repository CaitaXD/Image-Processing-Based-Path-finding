package jacobi

import "core:testing"
import "procimg:multigrid"
import stencil "procimg:stencil"
import cv "procimg:odin-opencv"

@(test)
smoother_settings_apply_to_next_cycle :: proc(t: ^testing.T) {
    mg: multigrid.Multigrid = {}
    config := DEFAULT_CONFIG
    config.omega = 0.5
    config.coarse_sweeps = 1
    sd: [dynamic]stencil.Kernel = {}
    jd: [dynamic]Workspace = {}
    defer {
        stencil.destroy(&sd)
        destroy(&jd)
        multigrid.destroy(&mg)
    }
    prepare_identity(&mg, &sd, &jd)

    rhs := [1]f32{8}
    result: [1]f32
    precondition(&mg, sd[:], jd[:], config, rhs[:], result[:])
    testing.expect(t, result[0] == 4)

    config.coarse_sweeps = 2
    precondition(&mg, sd[:], jd[:], config, rhs[:], result[:])
    testing.expect(t, result[0] == 6)
}

@(test)
cg_keeps_a_converged_warm_start :: proc(t: ^testing.T) {
    mg: multigrid.Multigrid
    kernels: [dynamic]stencil.Kernel
    ws: [dynamic]Workspace
    cg: CG_Workspace
    rhs, solution: cv.Mat(f32)
    defer {
        stencil.destroy(&kernels)
        destroy(&ws)
        multigrid.destroy(&mg)
        for m in ([?]^cv.Mat(f32){&rhs, &solution, &cg.r, &cg.p, &cg.q}) do cv.mat_destroy(m)
    }
    prepare_identity(&mg, &kernels, &ws)
    cv.realloc(&rhs, 1, 1)
    cv.realloc(&solution, 1, 1)
    cg_ensure(&cg, 1, 1)
    rhs.data[0] = 8
    solution.data[0] = 3
    first := cg_solve(&mg, kernels[:], ws[:], DEFAULT_CONFIG, &cg, &rhs, &solution, 4, warm = true, tol = 1e-5)
    testing.expect(t, first == 1 && abs(solution.data[0]-8) < 1e-5)
    next := cg_solve(&mg, kernels[:], ws[:], DEFAULT_CONFIG, &cg, &rhs, &solution, 4, warm = true, tol = 1e-5)
    testing.expect(t, next == 0 && abs(solution.data[0]-8) < 1e-5)
}

@(private)
prepare_identity :: proc(mg: ^multigrid.Multigrid, sd: ^[dynamic]stencil.Kernel, jd: ^[dynamic]Workspace, w := 1) {
    multigrid.init(mg, w, 1, 1)
    stencil.realloc(sd, mg)
    ensure(jd, mg)
    for &coef in sd^[0].coef do cv.fill(&coef, 0)
    cv.fill(&sd^[0].coef[4], 1)
    cv.fill(&sd^[0].active, 1)
    stencil.coarsen(mg, sd^[:])
    for i in 0..<len(mg.levels) {
        level_init(mg, sd^[:], jd^[:], i)
    }
}
