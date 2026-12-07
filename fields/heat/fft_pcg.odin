package heat

import "core:math"
import "core:sync"
import c "core:c"
import cv "procimg:odin-opencv"
import "procimg:stencil"

// DCT-preconditioned CG for the masked steady operator (PDE solve).
// G = A0^{-1} is the open-box cosine (DCT) solve used as preconditioner.
// Solves A_masked * x = g. Kept for the PDE-introduction slide.
FFT_PCG :: struct {
    field, spectrum, inverse_symbol, scratch: cv.Mat(f32),
    navmap: cv.Mat(f32),
    forward, inverse: rawptr,
    r, z, p, ap: cv.Mat(f32),
    k: stencil.Kernel,
}

@(private="file")
fft_planner_pcg: sync.Mutex

fft_pcg_init :: proc(s: ^FFT_PCG, navmap: cv.Mat(f32), rate, decay: f32) {
    w, h := int(navmap.cols), int(navmap.rows)
    fft_pcg_destroy(s)
    cv.realloc(&s.field, h, w)
    cv.realloc(&s.spectrum, h, w)
    cv.realloc(&s.inverse_symbol, h, w)
    cv.realloc(&s.scratch, h, w)
    cv.realloc(&s.navmap, h, w)
    cv.realloc(&s.r, h, w)
    cv.realloc(&s.z, h, w)
    cv.realloc(&s.p, h, w)
    cv.realloc(&s.ap, h, w)
    copy(s.navmap.data[:w*h], navmap.data[:w*h])

    REDFT10 :: 5
    REDFT01 :: 4
    ESTIMATE :: 64
    sync.mutex_lock(&fft_planner_pcg)
    s.forward = plan_r2r_2d(c.int(h), c.int(w), &s.scratch.data[0], &s.spectrum.data[0], REDFT10, REDFT10, ESTIMATE)
    s.inverse = plan_r2r_2d(c.int(h), c.int(w), &s.spectrum.data[0], &s.z.data[0], REDFT01, REDFT01, ESTIMATE)
    sync.mutex_unlock(&fft_planner_pcg)
    assert(s.forward != nil && s.inverse != nil, "could not create FFTW plans (pcg)")

    normalization := 1 / f64(4*w*h)
    keep := 1 - f64(clamp(decay, 0, 1))
    arm := keep * f64(clamp(rate, 0, 1)) / 4
    for y in 0..<h {
        cy := math.cos(math.PI * f64(y)/f64(h))
        for x in 0..<w {
            cx := math.cos(math.PI * f64(x)/f64(w))
            symbol := f64(decay) + 2*arm*(2 - cx - cy)
            s.inverse_symbol.data[x+y*w] = f32(normalization/symbol)
        }
    }
    cv.realloc(&s.k.active, h, w)
    for k in 0..<9 do cv.realloc(&s.k.coef[k], h, w)
    stencil.load_weighted(&s.k, s.navmap.data[:w*h], rate, decay)
    cv.fill(&s.field, 0)
}

@(private="file")
box_pcg :: proc(s: ^FFT_PCG, src, dst: ^cv.Mat(f32)) {
    copy(cv.pixels(&s.scratch), cv.pixels(src))
    execute(s.forward)
    for &value, i in cv.pixels(&s.spectrum) do value *= s.inverse_symbol.data[i]
    execute(s.inverse)
    copy(cv.pixels(dst), cv.pixels(&s.z))
}

@(private="file")
dot_masked_pcg :: proc(a, b, navmap: []f32) -> f32 {
    a0, a1, a2, a3: f32
    i := 0
    for ; i+4 <= len(a); i += 4 {
        if navmap[i] > 0 do a0 += a[i]*b[i]
        if navmap[i+1] > 0 do a1 += a[i+1]*b[i+1]
        if navmap[i+2] > 0 do a2 += a[i+2]*b[i+2]
        if navmap[i+3] > 0 do a3 += a[i+3]*b[i+3]
    }
    for ; i < len(a); i += 1 { if navmap[i] > 0 do a0 += a[i]*b[i] }
    return (a0+a1)+(a2+a3)
}

fft_pcg_solve :: proc(s: ^FFT_PCG, goal: ^cv.Mat(f32), max_iter := 600, tol := f32(1e-6)) {
    n := int(s.field.rows*s.field.cols)
    nav := s.navmap.data[:n]
    for i in 0..<n {
        s.field.data[i] = 0
        s.r.data[i] = nav[i] > 0 ? goal.data[i] : 0
        s.p.data[i] = 0
    }
    box_pcg(s, &s.r, &s.z)
    copy(s.p.data[:n], s.z.data[:n])
    rz := dot_masked_pcg(s.r.data[:n], s.z.data[:n], nav)
    gg := dot_masked_pcg(s.r.data[:n], s.r.data[:n], nav)
    threshold := tol*tol*gg
    if gg <= 0 do return
    for iter in 0..<max_iter {
        rr := dot_masked_pcg(s.r.data[:n], s.r.data[:n], nav)
        if rr <= threshold do break
        stencil.apply(&s.k, &s.p, &s.ap)
        denom := dot_masked_pcg(s.p.data[:n], s.ap.data[:n], nav)
        if denom == 0 do break
        alpha := rz / denom
        for i in 0..<n {
            if nav[i] <= 0 do continue
            s.field.data[i] += alpha * s.p.data[i]
            s.r.data[i] -= alpha * s.ap.data[i]
        }
        box_pcg(s, &s.r, &s.z)
        rz_new := dot_masked_pcg(s.r.data[:n], s.z.data[:n], nav)
        beta := rz_new / rz
        for i in 0..<n {
            if nav[i] <= 0 { s.p.data[i] = 0; continue }
            s.p.data[i] = s.z.data[i] + beta*s.p.data[i]
        }
        rz = rz_new
    }
    for i in 0..<n { if nav[i] <= 0 do s.field.data[i] = 0 }
}

fft_pcg_destroy :: proc(s: ^FFT_PCG) {
    sync.mutex_lock(&fft_planner_pcg)
    if s.forward != nil do destroy_plan(s.forward)
    if s.inverse != nil do destroy_plan(s.inverse)
    sync.mutex_unlock(&fft_planner_pcg)
    s.forward, s.inverse = nil, nil
    if s.k.coef[1].data != nil {
        for k in 0..<9 { if s.k.coef[k].data != nil do cv.mat_destroy(&s.k.coef[k]) }
        cv.mat_destroy(&s.k.active)
    }
}
