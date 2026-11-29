package heat

import "core:math"
import cv "../odin-opencv"

solve_steady :: proc(s: ^HeatSolver, source: ^cv.Mat(f32), max_iter := 5000, tol := f32(1e-2)) -> int {
    assert(source.rows == s.field.rows && source.cols == s.field.cols)

    n := int(s.field.rows * s.field.cols)
    for i in 0..<len(s.scratch) {
        cv.fill(&s.scratch[i], 0)
    }
    b := s.scratch[0].data[:n]
    v := s.scratch[1].data[:n]
    r := s.scratch[2].data[:n]
    z := s.scratch[3].data[:n]
    p := s.scratch[4].data[:n]
    q := s.scratch[5].data[:n]

    for i in 0..<n {
        inv := s.inv_sqrt.data[i]
        if inv == 0 {
            continue
        }
        b[i] = source.data[i] / inv
        v[i] = s.field.data[i] / inv
    }

    bnorm := math.sqrt(vec_dot(s, b, b))
    if bnorm == 0 {
        cv.fill(&s.field, 0)
        return 0
    }

    apply_op(s, v, q)
    copy(r, b)
    vec_axpy(s, r, -1, q)
    mg_precondition(s.mg[:], r, z)
    copy(p, z)
    rz := vec_dot(s, r, z)

    iterations := max_iter
    for iter in 0..<max_iter {
        if math.sqrt(vec_dot(s, r, r)) <= tol * bnorm {
            iterations = iter
            break
        }

        apply_op(s, p, q)
        alpha := rz / vec_dot(s, p, q)
        vec_axpy(s, v, alpha, p)
        vec_axpy(s, r, -alpha, q)

        mg_precondition(s.mg[:], r, z)
        rz_next := vec_dot(s, r, z)
        beta := rz_next / rz
        vec_scale_add(s, p, beta, z)
        rz = rz_next
    }

    for i in 0..<n {
        s.field.data[i] = s.inv_sqrt.data[i] * v[i]
    }
    return iterations
}

@(private)
apply_op :: proc(s: ^HeatSolver, v, out: []f32) {
    w := int(s.field.cols)
    h := int(s.field.rows)
    vm := cv.view(v, h, w)
    om := cv.view(out, h, w)

    cv.mul(&s.inv_sqrt, &vm, &s.work_a)
    cv.filter_2d(&s.work_a, &s.work_b, &s.kernel)
    cv.mul(&s.inv_sqrt, &s.work_b, &om)
    cv.convert_to(&om, &om, cv.mat_type_of(f32), -1)
    cv.add(&vm, &om, &om)
}

@(private)
vec_dot :: proc(s: ^HeatSolver, a, b: []f32) -> f32 {
    w := int(s.field.cols)
    h := int(s.field.rows)
    am := cv.view(a, h, w)
    bm := cv.view(b, h, w)
    cv.mul(&am, &bm, &s.work_c)
    return f32(cv.sum(&s.work_c))
}

@(private)
vec_axpy :: proc(s: ^HeatSolver, y: []f32, alpha: f32, x: []f32) {
    w := int(s.field.cols)
    h := int(s.field.rows)
    xm := cv.view(x, h, w)
    ym := cv.view(y, h, w)
    cv.convert_to(&xm, &s.work_c, cv.mat_type_of(f32), f64(alpha))
    cv.add(&ym, &s.work_c, &ym)
}

@(private)
vec_scale_add :: proc(s: ^HeatSolver, y: []f32, beta: f32, x: []f32) {
    w := int(s.field.cols)
    h := int(s.field.rows)
    xm := cv.view(x, h, w)
    ym := cv.view(y, h, w)
    cv.convert_to(&ym, &ym, cv.mat_type_of(f32), f64(beta))
    cv.add(&ym, &xm, &ym)
}
