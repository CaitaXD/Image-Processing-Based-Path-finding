package heat

import "base:runtime"
import "core:testing"
import cv "procimg:odin-opencv"
import "procimg:stencil"

@(test)
fft_solves_the_open_reflecting_stencil :: proc(t: ^testing.T) {
    runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
    context.allocator = context.temp_allocator
    w, h := 23, 17
    rate, decay :: f32(0.8), f32(0.08)
    open, goal, applied: cv.Mat(f32)
    cv.realloc(&open, h, w)
    cv.realloc(&goal, h, w)
    cv.realloc(&applied, h, w)
    cv.fill(&open, 1)
    cv.fill(&goal, 0)
    goal.data[0], goal.data[w*9+8] = 0.5, 1

    spatial: Stencil_Potential
    spectral: FFT_Potential
    defer fft_potential_destroy(&spectral)
    stencil_potential_init(&spatial, open, rate, decay)
    stencil_potential_step(&spatial, &goal, 200)
    fft_potential_init(&spectral, w, h, rate, decay)
    fft_potential_solve(&spectral, &goal)
    stencil.apply(&spatial.kernel, &spectral.field, &applied)
    residual, difference: f32
    for value, i in cv.pixels(&spectral.field) {
        residual = max(residual, abs(value-applied.data[i]-goal.data[i]))
        difference = max(difference, abs(value-spatial.field.data[i]))
    }
    testing.expectf(t, residual < 1e-5, "spectral residual %g", residual)
    testing.expectf(t, difference < 1e-5, "stencil and spectral equilibrium differ by %g", difference)
}

@(test)
fft_open_symbol_leaks_across_an_interior_wall :: proc(t: ^testing.T) {
    runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
    context.allocator = context.temp_allocator
    w, h := 11, 7
    navmap, goal: cv.Mat(f32)
    cv.realloc(&navmap, h, w)
    cv.realloc(&goal, h, w)
    cv.fill(&navmap, 1)
    cv.fill(&goal, 0)
    for y in 0..<h do navmap.data[5+y*w] = 0
    goal.data[7+3*w] = 1

    spatial: Stencil_Potential
    spectral: FFT_Potential
    defer fft_potential_destroy(&spectral)
    stencil_potential_init(&spatial, navmap, 0.8, 0.08)
    stencil_potential_step(&spatial, &goal, 100)
    fft_potential_init(&spectral, w, h, 0.8, 0.08)
    fft_potential_solve(&spectral, &goal)
    testing.expect(t, spatial.field.data[3+3*w] == 0)
    testing.expect(t, spectral.field.data[3+3*w] > 0.001)
}
