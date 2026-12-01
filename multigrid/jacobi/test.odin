package jacobi

import "core:testing"
import "procimg:multigrid"
import stencil "procimg:multigrid/stencil"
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

@(private)
prepare_identity :: proc(mg: ^multigrid.Multigrid, sd: ^[dynamic]stencil.Kernel, jd: ^[dynamic]Workspace, w := 1) {
    multigrid.init(mg, w, 1, 1)
    stencil.ensure(sd, mg)
    ensure(jd, mg)
    for &coef in sd^[0].coef do cv.fill(&coef, 0)
    cv.fill(&sd^[0].coef[4], 1)
    cv.fill(&sd^[0].active, 1)
    stencil.build_coarse_levels(mg, sd^[:])
    for i in 0..<len(mg.levels) {
        level_init(mg, sd^[:], jd^[:], i)
    }
}