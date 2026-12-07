package heat

import "core:math"
import "core:sync"
import c "core:c"
import cv "procimg:odin-opencv"

foreign import fftw "system:fftw3f"

@(default_calling_convention = "c", link_prefix = "fftwf_")
foreign fftw {
    plan_r2r_2d :: proc(rows, cols: c.int, input, output: ^f32, kind_y, kind_x: c.int, flags: c.uint) -> rawptr ---
    execute :: proc(plan: rawptr) ---
    destroy_plan :: proc(plan: rawptr) ---
}

FFT_Potential :: struct {
    field, spectrum, inverse_symbol: cv.Mat(f32),
    forward, inverse: rawptr,
}

@(private)
fft_planner: sync.Mutex

// FFTW's FFT-based cosine transforms diagonalize the open rectangular
// reflecting stencil. The symbol intentionally does not encode interior walls.
fft_potential_init :: proc(s: ^FFT_Potential, w, h: int, rate, decay: f32) {
    if w != int(s.field.cols) || h != int(s.field.rows) || s.forward == nil {
        fft_potential_destroy(s)
        cv.realloc(&s.field, h, w)
        cv.realloc(&s.spectrum, h, w)
        cv.realloc(&s.inverse_symbol, h, w)
        REDFT10 :: 5 // DCT-II
        REDFT01 :: 4 // DCT-III
        ESTIMATE :: 64
        // FFTW execution is thread-safe, but the planner is not.
        sync.mutex_lock(&fft_planner)
        s.forward = plan_r2r_2d(c.int(h), c.int(w), &s.field.data[0], &s.spectrum.data[0], REDFT10, REDFT10, ESTIMATE)
        s.inverse = plan_r2r_2d(c.int(h), c.int(w), &s.spectrum.data[0], &s.field.data[0], REDFT01, REDFT01, ESTIMATE)
        sync.mutex_unlock(&fft_planner)
        assert(s.forward != nil && s.inverse != nil, "could not create FFTW plans")
    }
    normalization := 1/f64(4*w*h)
    for y in 0..<h {
        cy := math.cos(math.PI * f64(y)/f64(h))
        for x in 0..<w {
            cx := math.cos(math.PI * f64(x)/f64(w))
            symbol := f64(decay)+f64((1-decay)*rate)*(1-(cx+cy)*0.5)
            s.inverse_symbol.data[x+y*w] = f32(normalization/symbol)
        }
    }
    cv.fill(&s.field, 0)
}

fft_potential_solve :: proc(s: ^FFT_Potential, goal: ^cv.Mat(f32),
    source_spectrum: []f32 = nil, solution_spectrum: []f32 = nil,
) {
    copy(cv.pixels(&s.field), cv.pixels(goal))
    execute(s.forward)
    copy(source_spectrum, cv.pixels(&s.spectrum))
    for &value, i in cv.pixels(&s.spectrum) do value *= s.inverse_symbol.data[i]
    copy(solution_spectrum, cv.pixels(&s.spectrum))
    execute(s.inverse)
}

fft_potential_destroy :: proc(s: ^FFT_Potential) {
    sync.mutex_lock(&fft_planner)
    if s.forward != nil do destroy_plan(s.forward)
    if s.inverse != nil do destroy_plan(s.inverse)
    sync.mutex_unlock(&fft_planner)
    s.forward, s.inverse = nil, nil
}
