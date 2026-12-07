package heat

import "core:math"
import "core:sync"
import c "core:c"
import cv "procimg:odin-opencv"
import "procimg:stencil"

Face :: struct { a, b: int }

// FDCT + capacitance matrix (no PDE iteration).
//
// A0 is the open-box operator diagonalized by DCT (cosine transform).
// Walls are removed as edge couplings: A = A0 - arm*B^T*B, where B is the
// signed difference across each open-wall edge.
// Capacitance matrix: C = I - arm*B*G*B^T, G=A0^{-1} applied by FDCT.
// Solve C*q = B*u0 (small dense system), reconstruct x = u0 + arm*G*B^T*q.
FFT_Capacitance :: struct {
    field, spectrum, inverse_symbol, scratch, col: cv.Mat(f32),
    navmap: cv.Mat(f32),
    forward, inverse: rawptr,
    faces: [dynamic]Face,
    cmat: []f32, // m x m dense capacitance matrix
    q, rhs: []f32,
    arm: f32,
    matrix_free: bool,
    cg: []f32, // residual, direction, product, reciprocal preconditioner diagonal
    last_iterations: int,
}

@(private)
fft_planner_cap: sync.Mutex

fft_cap_init :: proc(s: ^FFT_Capacitance, navmap: cv.Mat(f32), rate, decay: f32, matrix_free := false) {
    w, h := int(navmap.cols), int(navmap.rows)
    fft_cap_destroy(s)
    cv.realloc(&s.field, h, w)
    cv.realloc(&s.spectrum, h, w)
    cv.realloc(&s.inverse_symbol, h, w)
    cv.realloc(&s.scratch, h, w)
    cv.realloc(&s.col, h, w)
    cv.realloc(&s.navmap, h, w)
    copy(s.navmap.data[:w*h], navmap.data[:w*h])

    REDFT10 :: 5
    REDFT01 :: 4
    ESTIMATE :: 64
    sync.mutex_lock(&fft_planner_cap)
    s.forward = plan_r2r_2d(c.int(h), c.int(w), &s.scratch.data[0], &s.spectrum.data[0], REDFT10, REDFT10, ESTIMATE)
    s.inverse = plan_r2r_2d(c.int(h), c.int(w), &s.spectrum.data[0], &s.col.data[0], REDFT01, REDFT01, ESTIMATE)
    sync.mutex_unlock(&fft_planner_cap)
    assert(s.forward != nil && s.inverse != nil, "could not create FFTW plans (capacitance)")

    normalization := 1 / f64(4*w*h)
    keep := 1 - f64(clamp(decay, 0, 1))
    arm := keep * f64(clamp(rate, 0, 1)) / 4
    s.arm = f32(arm)
    for y in 0..<h {
        cy := math.cos(math.PI * f64(y)/f64(h))
        for x in 0..<w {
            cx := math.cos(math.PI * f64(x)/f64(w))
            symbol := f64(decay) + 2*arm*(2 - cx - cy)
            s.inverse_symbol.data[x+y*w] = f32(normalization/symbol)
        }
    }

    // Open-wall edges (all 4 directions).
    s.faces = {}
    for y in 0..<h {
        for x in 0..<w {
            i := x + y*w
            if navmap.data[i] <= 0 do continue
            if x > 0   && navmap.data[i-1] <= 0 do append(&s.faces, Face{i, i-1})
            if x+1 < w && navmap.data[i+1] <= 0 do append(&s.faces, Face{i, i+1})
            if y > 0   && navmap.data[i-w] <= 0 do append(&s.faces, Face{i, i-w})
            if y+1 < h && navmap.data[i+w] <= 0 do append(&s.faces, Face{i, i+w})
        }
    }

    m := len(s.faces)
    s.q = make([]f32, m)
    s.rhs = make([]f32, m)
    s.matrix_free = matrix_free
    if matrix_free {
        s.cg = make([]f32, 4*m)
        for f, j in s.faces {
            // Approximate G by the inverse diagonal of A0. This makes
            // setup local, without probing each face with a transform.
            da := box_diagonal(f.a, w, h, decay, s.arm)
            db := box_diagonal(f.b, w, h, decay, s.arm)
            s.cg[3*m+j] = 1 / max(1 - s.arm*(1/da + 1/db), f32(0.05))
        }
    } else {
        s.cmat = make([]f32, m*m)
        fft_cap_build(s)
    }
    cv.fill(&s.field, 0)
}

@(private)
box_diagonal :: proc(i, w, h: int, decay, arm: f32) -> f32 {
    x, y := i%w, i/w
    degree := int(x > 0) + int(x+1 < w) + int(y > 0) + int(y+1 < h)
    return decay + arm*f32(degree)
}

@(private)
box_to_col :: proc(s: ^FFT_Capacitance) {
    execute(s.forward)
    for &value, i in cv.pixels(&s.spectrum) do value *= s.inverse_symbol.data[i]
    execute(s.inverse) // -> s.col
}

@(private)
fft_cap_build :: proc(s: ^FFT_Capacitance) {
    w, h := int(s.navmap.cols), int(s.navmap.rows)
    n := w*h
    m := len(s.faces)
    // zero cmat
    for i in 0..<m*m do s.cmat[i] = 0
    for i in 0..<m do s.cmat[i*m+i] = 1
    // C_ij -= arm * (G*(e_aj-e_bj))[ai] - (G*(e_aj-e_bj))[bi]
    for j in 0..<m {
        for i in 0..<n do s.scratch.data[i] = 0
        f := s.faces[j]
        s.scratch.data[f.a] = 1
        if f.b >= 0 && f.b < n do s.scratch.data[f.b] = -1
        box_to_col(s)
        for i in 0..<m {
            g := s.faces[i]
            gb: f32 = 0
            if g.b >= 0 && g.b < n do gb = s.col.data[g.b]
            val := s.col.data[g.a] - gb
            s.cmat[i*m + j] -= s.arm * val
        }
    }
}

@(private)
solve_dense :: proc(C: []f32, b, x: []f32, m: int) {
    // Gaussian elimination with partial pivoting (small system).
    A := make([]f32, m*m, context.temp_allocator)
    copy(A, C)
    rhs := make([]f32, m, context.temp_allocator)
    copy(rhs, b)
    for k in 0..<m {
        // pivot
        piv := k
        maxv := abs(A[k*m+k])
        for i in k+1..<m {
            v := abs(A[i*m+k])
            if v > maxv { maxv = v; piv = i }
        }
        if piv != k {
            for j in k..<m { A[k*m+j], A[piv*m+j] = A[piv*m+j], A[k*m+j] }
            rhs[k], rhs[piv] = rhs[piv], rhs[k]
        }
        diag := A[k*m+k]
        if abs(diag) < 1e-20 do continue
        for i in k+1..<m {
            f := A[i*m+k] / diag
            if f == 0 do continue
            for j in k+1..<m { A[i*m+j] -= f * A[k*m+j] }
            rhs[i] -= f * rhs[k]
        }
    }
    for ii in 0..<m {
        i := m-1-ii
        s := rhs[i]
        for j in i+1..<m { s -= A[i*m+j] * x[j] }
        diag := A[i*m+i]
        x[i] = abs(diag) > 1e-20 ? s/diag : 0
    }
}

fft_cap_solve :: proc(s: ^FFT_Capacitance, goal: ^cv.Mat(f32), max_iter := 600, tol := f32(1e-6),
    source_spectrum: []f32 = nil, box_spectrum: []f32 = nil, corrected_spectrum: []f32 = nil,
) {
    w, h := int(s.navmap.cols), int(s.navmap.rows)
    n := w*h
    m := len(s.faces)
    s.last_iterations = 0
    // u0 = G*goal (FDCT solve on open box)
    for i in 0..<n do s.scratch.data[i] = s.navmap.data[i] > 0 ? goal.data[i] : 0
    execute(s.forward)
    copy(source_spectrum, cv.pixels(&s.spectrum))
    for &value, i in cv.pixels(&s.spectrum) do value *= s.inverse_symbol.data[i]
    copy(box_spectrum, cv.pixels(&s.spectrum))
    copy(corrected_spectrum, cv.pixels(&s.spectrum))
    execute(s.inverse) // -> s.col
    copy(s.field.data[:n], s.col.data[:n]) // u0 in field temporarily

    if m == 0 {
        for i in 0..<n { if s.navmap.data[i] <= 0 do s.field.data[i] = 0 }
        return
    }

    // rhs = B*u0
    for i in 0..<m {
        f := s.faces[i]
        fb: f32 = 0
        if f.b >= 0 && f.b < n do fb = s.field.data[f.b]
        s.rhs[i] = s.field.data[f.a] - fb
        s.q[i] = 0
    }

    // Solve the same system in either representation.
    if s.matrix_free {
        s.last_iterations = solve_cap_pcg(s, max_iter, tol)
    } else {
        solve_dense(s.cmat, s.rhs, s.q, m)
    }

    // reconstruction: x = u0 + arm*G*B^T*q
    scatter_cap_faces(s, s.q, s.arm)
    execute(s.forward)
    for &value, i in cv.pixels(&s.spectrum) do value *= s.inverse_symbol.data[i]
    for &value, i in corrected_spectrum[:min(len(corrected_spectrum), n)] do value += s.spectrum.data[i]
    execute(s.inverse) // -> s.col = G*B^T*q*arm
    for i in 0..<n {
        s.field.data[i] = s.field.data[i] + s.col.data[i]
        if s.navmap.data[i] <= 0 do s.field.data[i] = 0
    }
}

@(private)
scatter_cap_faces :: proc(s: ^FFT_Capacitance, v: []f32, scale: f32) {
    cv.fill(&s.scratch, 0)
    for f, j in s.faces {
        d := scale*v[j]
        s.scratch.data[f.a] += d
        s.scratch.data[f.b] -= d
    }
}

@(private)
solve_cap_pcg :: proc(s: ^FFT_Capacitance, max_iter: int, tol: f32) -> int {
    m := len(s.faces)
    r, p, ap, inv := s.cg[:m], s.cg[m:2*m], s.cg[2*m:3*m], s.cg[3*m:]
    copy(r, s.rhs)
    rr, rz: f64
    for v, j in r {
        p[j] = inv[j]*v
        rz += f64(v)*f64(p[j])
        rr += f64(v)*f64(v)
    }
    threshold := f64(tol)*f64(tol)*rr
    for iter in 0..<max_iter {
        if rr <= threshold || !(rz > 0) do return iter
        scatter_cap_faces(s, p, s.arm)
        box_to_col(s)
        pap: f64
        for f, j in s.faces {
            ap[j] = p[j] - (s.col.data[f.a] - s.col.data[f.b])
            pap += f64(p[j])*f64(ap[j])
        }
        if !(pap > 0) do return iter
        alpha := f32(rz/pap)
        next_rz: f64
        rr = 0
        for _, j in r {
            s.q[j] += alpha*p[j]
            r[j] -= alpha*ap[j]
            r_sq := f64(r[j])*f64(r[j])
            rr += r_sq
            next_rz += r_sq*f64(inv[j])
        }
        beta := f32(next_rz/rz)
        for v, j in r do p[j] = inv[j]*v + beta*p[j]
        rz = next_rz
    }
    return max_iter
}

fft_cap_destroy :: proc(s: ^FFT_Capacitance) {
    sync.mutex_lock(&fft_planner_cap)
    if s.forward != nil do destroy_plan(s.forward)
    if s.inverse != nil do destroy_plan(s.inverse)
    sync.mutex_unlock(&fft_planner_cap)
    s.forward, s.inverse = nil, nil
    if s.cmat != nil do delete(s.cmat)
    if s.q != nil do delete(s.q)
    if s.rhs != nil do delete(s.rhs)
    if s.cg != nil do delete(s.cg)
    if s.faces != nil do delete(s.faces)
    mats := [?]^cv.Mat(f32){&s.field, &s.spectrum, &s.inverse_symbol, &s.scratch, &s.col, &s.navmap}
    for mat in mats {
        if mat.data != nil do cv.mat_destroy(mat)
    }
    s^ = {}
}
