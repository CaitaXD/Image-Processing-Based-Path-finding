package heat

import "core:math"
import "procimg:multigrid/jacobi"
import cv "procimg:odin-opencv"

solve :: proc(s: ^HeatSolver, source: ^cv.Mat(f32), max_iter := 5000, tol := f32(1e-2)) -> int {
    assert(source.rows == s.field.rows && source.cols == s.field.cols)

    n := int(s.field.rows * s.field.cols)
    cv.fill(&s.cg.b, 0)
    cv.fill(&s.cg.v, 0)
    cv.fill(&s.cg.r, 0)
    cv.fill(&s.cg.z, 0)
    cv.fill(&s.cg.p, 0)
    cv.fill(&s.cg.q, 0)
    b := s.cg.b.data[:n]
    v := s.cg.v.data[:n]
    r := s.cg.r.data[:n]
    z := s.cg.z.data[:n]
    p := s.cg.p.data[:n]
    q := s.cg.q.data[:n]

    normalize(s, source, b, v)

    bnorm := math.sqrt(vec_dot(s, &s.cg.b, &s.cg.b))
    if bnorm == 0 {
        cv.fill(&s.field, 0)
        return 0
    }

    apply(s, &s.cg.v, &s.cg.q)
    copy(r, b)
    vec_axpy(s, &s.cg.r, -1, &s.cg.q)
    jacobi.precondition(&s.mg, s.stencil[:], s.jacobi[:], s.config, r, z)
    copy(p, z)
    rz := vec_dot(s, &s.cg.r, &s.cg.z)

    iterations := max_iter
    for iter in 0..<max_iter {
        if math.sqrt(vec_dot(s, &s.cg.r, &s.cg.r)) <= tol * bnorm {
            iterations = iter
            break
        }

        apply(s, &s.cg.p, &s.cg.q)
        alpha := rz / vec_dot(s, &s.cg.p, &s.cg.q)
        vec_axpy(s, &s.cg.v, alpha, &s.cg.p)
        vec_axpy(s, &s.cg.r, -alpha, &s.cg.q)

        jacobi.precondition(&s.mg, s.stencil[:], s.jacobi[:], s.config, r, z)
        rz_next := vec_dot(s, &s.cg.r, &s.cg.z)
        beta := rz_next / rz
        vec_scale_add(s, &s.cg.p, beta, &s.cg.z)
        rz = rz_next
    }

    denormalize(s, v)
    return iterations
}

@(private)
vec_dot :: proc(s: ^HeatSolver, a, b: ^cv.Mat(f32)) -> f32 {
    cv.mul(a, b, &s.work.a)
    return f32(cv.sum(&s.work.a))
}

@(private)
vec_axpy :: proc(s: ^HeatSolver, y: ^cv.Mat(f32), alpha: f32, x: ^cv.Mat(f32)) {
    cv.convert_to(x, &s.work.a, cv.mat_type_of(f32), f64(alpha))
    cv.add(y, &s.work.a, y)
}

@(private)
vec_scale_add :: proc(s: ^HeatSolver, y: ^cv.Mat(f32), beta: f32, x: ^cv.Mat(f32)) {
    cv.convert_to(y, y, cv.mat_type_of(f32), f64(beta))
    cv.add(y, x, y)
}
