package multigrid_stencil

import "core:testing"
import cv "procimg:odin-opencv"

@(test)
coarsest_controls_hierarchy_depth :: proc(t: ^testing.T) {
    levels: [dynamic]Level
    defer destroy(&levels)

    prepare_levels(&levels, 9, 5, 4)
    testing.expect(t, len(levels) == 3 && levels[2].w == 3 && levels[2].h == 2)

    prepare_levels(&levels, 9, 5, 2)
    testing.expect(t, len(levels) == 4 && levels[3].w == 2 && levels[3].h == 1)

    prepare_levels(&levels, 9, 5, 4)
    testing.expect(t, len(levels) == 3)
}

@(test)
stencil_applies_without_a_smoother :: proc(t: ^testing.T) {
    levels: [dynamic]Level
    defer destroy(&levels)
    fine := prepare_levels(&levels, 2, 1, 4)
    for &coef in fine.coef do cv.fill(&coef, 0)
    cv.fill(&fine.active, 1)
    fine.coef[4].data[0], fine.coef[4].data[1] = 4, 6
    fine.coef[5].data[0], fine.coef[3].data[1] = -1, -1
    build_coarse_levels(levels[:])

    fine.x.data[0], fine.x.data[1] = 2, 3
    apply(fine, &fine.x, &fine.r)
    testing.expect(t, fine.r.data[0] == 5)
    testing.expect(t, fine.r.data[1] == 16)
    testing.expect(t, fine.inv_diag.data[0] == 0.25)
}

@(test)
transfers_preserve_odd_edges_and_mask :: proc(t: ^testing.T) {
    levels: [dynamic]Level
    defer destroy(&levels)
    prepare_levels(&levels, 5, 3, 4)
    f, c := &levels[0], &levels[1]
    for i in 0..<15 do f.r.data[i] = f32(i+1)
    cv.fill(&c.x, 7)
    restrict(f, c)
    zero(c)
    want_coarse := [6]f32{16, 24, 15, 23, 27, 15}
    for value, i in want_coarse {
        testing.expect(t, c.b.data[i] == value)
        testing.expect(t, c.x.data[i] == 0)
        c.x.data[i] = f32(i+1)
    }

    cv.fill(&f.active, 1)
    f.active.data[1], f.active.data[4], f.active.data[12] = 0, 0, 0
    cv.fill(&f.x, 10)
    prolong_add(f, c)
    want_fine := [15]f32{11, 10, 12, 12, 10, 11, 11, 12, 12, 13, 14, 14, 10, 15, 16}
    for value, i in want_fine do testing.expect(t, f.x.data[i] == value)
}
