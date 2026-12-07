package heat_cuda

import cv "procimg:odin-opencv"
import cuda "procimg:odin-opencv/cuda"

// Matrix-free capacitance on wall faces. Only scalar reductions return to
// the host; the PCG vectors, face maps, transforms and field stay on CUDA.
FFT_Capacitance :: struct {
    box: FFT_Potential,
    field, mask, grid_source: cuda.GpuMat,
    a, b, inv, q, r, p, ap, z, tmp: cuda.GpuMat,
    faces, last_iterations: int,
    arm: f32,
}

fft_cap_init :: proc(s: ^FFT_Capacitance, navmap: cv.Mat(f32), rate, decay: f32) {
    fft_cap_destroy(s)
    w, h := int(navmap.cols), int(navmap.rows)
    nav := navmap
    fft_potential_init(&s.box, w, h, rate, decay, &nav)
    s.field = cuda.gpu_mat_new(navmap.rows, navmap.cols, 5)
    s.mask = cuda.gpu_mat_new(navmap.rows, navmap.cols, 5)
    s.grid_source = cuda.gpu_mat_new(navmap.rows, navmap.cols, 5)
    cuda.gpu_mat_threshold(&s.box.navmap, &s.mask, 0, 1, 0)
    s.arm = (1-clamp(decay, 0, 1))*clamp(rate, 0, 1)/4

    edges: [dynamic][2]int
    defer delete(edges)
    for c, i in cv.pixels(navmap) {
        if c <= 0 do continue
        x, y := i%w, i/w
        if x > 0 && navmap.data[i-1] <= 0 do append(&edges, [2]int{i, i-1})
        if x+1 < w && navmap.data[i+1] <= 0 do append(&edges, [2]int{i, i+1})
        if y > 0 && navmap.data[i-w] <= 0 do append(&edges, [2]int{i, i-w})
        if y+1 < h && navmap.data[i+w] <= 0 do append(&edges, [2]int{i, i+w})
    }
    m := len(edges)
    s.faces = m
    if m == 0 do return

    a, b: cv.Mat(i32)
    inv: cv.Mat(f32)
    cv.realloc(&a, 1, m)
    cv.realloc(&b, 1, m)
    cv.realloc(&inv, 1, m)
    defer cv.mat_destroy(&a)
    defer cv.mat_destroy(&b)
    defer cv.mat_destroy(&inv)
    for edge, j in edges {
        a.data[j], b.data[j] = i32(edge[0]), i32(edge[1])
        da := cap_box_diag(edge[0], w, h, decay, s.arm)
        db := cap_box_diag(edge[1], w, h, decay, s.arm)
        inv.data[j] = 1/max(1-s.arm*(1/da+1/db), f32(0.05))
    }
    s.a = cuda.gpu_mat_new(1, i32(m), 4)
    s.b = cuda.gpu_mat_new(1, i32(m), 4)
    cuda.gpu_mat_upload(s.a, &a)
    cuda.gpu_mat_upload(s.b, &b)
    vectors := [?]^cuda.GpuMat{&s.inv, &s.q, &s.r, &s.p, &s.ap, &s.z, &s.tmp}
    for v in vectors do v^ = cuda.gpu_mat_new(1, i32(m), 5)
    cuda.gpu_mat_upload(s.inv, &inv)
}

@(private)
cap_box_diag :: proc(i, w, h: int, decay, arm: f32) -> f32 {
    x, y := i%w, i/w
    degree := int(x > 0) + int(x+1 < w) + int(y > 0) + int(y+1 < h)
    return decay + arm*f32(degree)
}

@(private)
cap_dot :: proc(s: ^FFT_Capacitance, a, b: ^cuda.GpuMat) -> f64 {
    return cuda.dot(a^, b^, s.faces)
}

@(private)
cap_apply_faces :: proc(s: ^FFT_Capacitance, v: cuda.GpuMat, solution_spectrum: ^cv.Mat(f32) = nil) {
    cuda.gpu_mat_setTo(&s.grid_source, 0)
    cuda.cap_scatter(s.a, s.b, v, s.grid_source, s.arm, s.box.w, s.faces)
    fft_potential_solve(&s.box, s.grid_source, solution_spectrum = solution_spectrum)
}

fft_cap_solve :: proc(s: ^FFT_Capacitance, goals: cuda.GpuMat, max_iter := 1200, tol := f32(1e-6),
    source_spectrum: ^cv.Mat(f32) = nil, box_spectrum: ^cv.Mat(f32) = nil,
    corrected_spectrum: ^cv.Mat(f32) = nil,
) -> int {
    g := goals
    cuda.gpu_mat_multiply(&g, &s.mask, &s.grid_source)
    assert(corrected_spectrum == nil || box_spectrum != nil)
    fft_potential_solve(&s.box, s.grid_source, source_spectrum, box_spectrum)
    cuda.gpu_mat_copyTo(&s.box.field, &s.field)
    s.last_iterations = 0
    if s.faces == 0 {
        if corrected_spectrum != nil do copy(cv.pixels(corrected_spectrum), cv.pixels(box_spectrum))
        return 0
    }

    // Solve (I − arm B G Bᵀ)q = B u₀ on the faces.
    cuda.cap_gather(s.a, s.b, s.field, {}, s.r, s.box.w, s.faces)
    cuda.gpu_mat_setTo(&s.q, 0)
    cuda.gpu_mat_multiply(&s.r, &s.inv, &s.z)
    cuda.gpu_mat_copyTo(&s.z, &s.p)
    rz := cap_dot(s, &s.r, &s.z)
    rr := cap_dot(s, &s.r, &s.r)
    limit := f64(tol)*f64(tol)*rr
    for iter in 0..<max_iter {
        if rr <= limit || !(rz > 0) do break
        cap_apply_faces(s, s.p)
        cuda.cap_gather(s.a, s.b, s.box.field, s.p, s.ap, s.box.w, s.faces)
        pap := cap_dot(s, &s.p, &s.ap)
        if !(pap > 0) do break
        alpha := rz/pap
        cuda.axpy(s.q, s.p, s.q, alpha, s.faces)
        cuda.axpy(s.r, s.ap, s.r, -alpha, s.faces)
        s.last_iterations = iter+1
        rr = cap_dot(s, &s.r, &s.r)
        if rr <= limit do break
        cuda.gpu_mat_multiply(&s.r, &s.inv, &s.z)
        next_rz := cap_dot(s, &s.r, &s.z)
        beta := next_rz/rz
        cuda.xpay(s.p, s.z, s.p, beta, s.faces)
        rz = next_rz
    }
    cap_apply_faces(s, s.q, corrected_spectrum)
    if corrected_spectrum != nil do cv.add(box_spectrum, corrected_spectrum, corrected_spectrum)
    cuda.gpu_mat_add(&s.field, &s.box.field, &s.field)
    cuda.gpu_mat_multiply(&s.field, &s.mask, &s.field)
    return s.last_iterations
}

fft_cap_destroy :: proc(s: ^FFT_Capacitance) {
    fft_potential_destroy(&s.box)
    mats := [?]cuda.GpuMat{s.field, s.mask, s.grid_source, s.a, s.b, s.inv, s.q, s.r, s.p, s.ap, s.z, s.tmp}
    for m in mats do if m.ptr != nil do cuda.gpu_mat_destroy(m)
    s^ = {}
}
