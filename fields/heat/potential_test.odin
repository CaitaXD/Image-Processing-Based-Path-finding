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

    spatial: Blur_Potential
    spectral: FFT_Potential
    defer fft_potential_destroy(&spectral)
    blur_potential_init(&spatial, open, rate, decay)
    blur_potential_step(&spatial, &goal, 200)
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

    spatial: Blur_Potential
    spectral: FFT_Potential
    defer fft_potential_destroy(&spectral)
    blur_potential_init(&spatial, navmap, 0.8, 0.08)
    blur_potential_step(&spatial, &goal, 100)
    fft_potential_init(&spectral, w, h, 0.8, 0.08)
    fft_potential_solve(&spectral, &goal)
    testing.expect(t, spatial.field.data[3+3*w] == 0)
    testing.expect(t, spectral.field.data[3+3*w] > 0.001)
}

@(test)
fft_capacitance_matches_steady_stencil_with_walls :: proc(t: ^testing.T) {
    runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
    context.allocator = context.temp_allocator
    w, h := 31, 23
    navmap, goal: cv.Mat(f32)
    cv.realloc(&navmap, h, w)
    cv.realloc(&goal, h, w)
    cv.fill(&navmap, 1)
    cv.fill(&goal, 0)
    for y in 0..<h do navmap.data[15+y*w] = 0
    goal.data[7+11*w], goal.data[26+11*w] = 1, 1

    rate, decay :: f32(0.8), f32(0.08)
    spatial: HeatSolver
    init(&spatial, navmap, rate, decay, context.temp_allocator)
    solve(&spatial, &goal, 500, 1e-6)

    spectral: FFT_Capacitance
    fft_cap_init(&spectral, navmap, rate, decay)
    defer fft_cap_destroy(&spectral)
    fft_cap_solve(&spectral, &goal)

    max_error: f32
    for v, i in cv.pixels(&goal) {
        if navmap.data[i] <= 0 do continue
        max_error = max(max_error, abs(spectral.field.data[i]-spatial.field.data[i]))
    }
    testing.expectf(t, max_error < 5e-3, "capacitance field differs from steady stencil by %g", max_error)
}

@(test)
matrix_free_capacitance_matches_dense_and_spectrum :: proc(t: ^testing.T) {
    runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
    context.allocator = context.temp_allocator
    w, h :: 31, 23
    navmap, goal: cv.Mat(f32)
    cv.realloc(&navmap, h, w)
    cv.realloc(&goal, h, w)
    cv.fill(&navmap, 1)
    cv.fill(&goal, 0)
    for y in 0..<h-4 do navmap.data[15+y*w] = 0
    goal.data[7+11*w], goal.data[26+11*w] = 1, 1

    dense, free: FFT_Capacitance
    defer fft_cap_destroy(&dense)
    defer fft_cap_destroy(&free)
    fft_cap_init(&dense, navmap, 0.8, 0.02)
    fft_cap_init(&free, navmap, 0.8, 0.02, matrix_free = true)
    fft_cap_solve(&dense, &goal)
    source, box, corrected: [w*h]f32
    fft_cap_solve(&free, &goal, source_spectrum = source[:], box_spectrum = box[:],
                  corrected_spectrum = corrected[:])
    testing.expect(t, free.cmat == nil && free.last_iterations > 0)

    copy(cv.pixels(&free.spectrum), corrected[:])
    execute(free.inverse)
    dense_error, spectral_error, correction: f32
    for v, i in cv.pixels(free.field) {
        correction = max(correction, abs(corrected[i]-box[i]))
        if navmap.data[i] <= 0 do continue
        dense_error = max(dense_error, abs(dense.field.data[i]-v))
        spectral_error = max(spectral_error, abs(free.col.data[i]-v))
    }
    testing.expect(t, source[0] > 0 && correction > 0)
    testing.expectf(t, dense_error < 1e-4, "matrix-free vs dense error %g", dense_error)
    testing.expectf(t, spectral_error < 1e-5, "captured spectrum reconstruction error %g", spectral_error)
}
