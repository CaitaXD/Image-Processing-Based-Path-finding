package heatmethod

import "base:runtime"
import "core:math"
import "core:testing"
import cv "procimg:odin-opencv"
import "procimg:stencil"

@(test)
moving_sources_keep_residuals_low :: proc(t: ^testing.T) {
    runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
    context.allocator = context.temp_allocator
    w, h := 192, 128
    navmap, goal, applied: cv.Mat(f32)
    cv.realloc(&navmap, h, w)
    cv.realloc(&goal, h, w)
    cv.fill(&navmap, 1)
    for y in 0..<48 do navmap.data[83+y*w] = 0
    cv.fill(&goal, 0)

    s: HeatMethodSolver
    init(&s, navmap)
    a, b := 135+34*w, 55+85*w
    goal.data[a], goal.data[b] = 1, 1
    solve(&s, &goal)

    max_heat, max_poisson: f64
    for frame in 1..=12 {
        goal.data[a], goal.data[b] = 0, 0
        a += frame % 2 == 0 ? w : 1
        b += frame % 3 == 0 ? 1 : -w
        goal.data[a], goal.data[b] = 1, 1
        solve(&s, &goal)

        stencil.apply(&s.diffusion.stencil[0], &s.diffusion.solution, &applied)
        max_heat = max(max_heat, relative_residual(&applied, &s.diffusion.rhs))
        stencil.apply(&s.poisson[0], &s.phi, &applied)
        max_poisson = max(max_poisson, relative_residual(&applied, &s.rhs))
    }
    testing.expectf(t, max_heat < 0.05, "moving heat relative residual reached %g", max_heat)
    testing.expectf(t, max_poisson < 0.18, "moving Poisson relative residual reached %g", max_poisson)
}

@(private)
relative_residual :: proc(applied, rhs: ^cv.Mat(f32)) -> f64 {
    error, norm: f64
    for v, i in cv.pixels(rhs) {
        e := f64(applied.data[i])-f64(v)
        error += e*e
        norm += f64(v)*f64(v)
    }
    return math.sqrt(error/norm)
}
