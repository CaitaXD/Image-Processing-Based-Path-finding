package heat

import "core:math"
import stencil "procimg:multigrid/stencil"
import cv "procimg:odin-opencv"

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

    bnorm := math.sqrt(vec_dot(s, &s.scratch[0], &s.scratch[0]))
    if bnorm == 0 {
        cv.fill(&s.field, 0)
        return 0
    }

    apply_op(s, &s.scratch[1], &s.scratch[5])
    copy(r, b)
    vec_axpy(s, &s.scratch[2], -1, &s.scratch[5])
    stencil.precondition(&s.mg, r, z)
    copy(p, z)
    rz := vec_dot(s, &s.scratch[2], &s.scratch[3])

    iterations := max_iter
    for iter in 0..<max_iter {
        if math.sqrt(vec_dot(s, &s.scratch[2], &s.scratch[2])) <= tol * bnorm {
            iterations = iter
            break
        }

        apply_op(s, &s.scratch[4], &s.scratch[5])
        alpha := rz / vec_dot(s, &s.scratch[4], &s.scratch[5])
        vec_axpy(s, &s.scratch[1], alpha, &s.scratch[4])
        vec_axpy(s, &s.scratch[2], -alpha, &s.scratch[5])

        stencil.precondition(&s.mg, r, z)
        rz_next := vec_dot(s, &s.scratch[2], &s.scratch[3])
        beta := rz_next / rz
        vec_scale_add(s, &s.scratch[4], beta, &s.scratch[3])
        rz = rz_next
    }

    for i in 0..<n {
        s.field.data[i] = s.inv_sqrt.data[i] * v[i]
    }
    return iterations
}

@(private)
apply_op :: proc(s: ^HeatSolver, vm, om: ^cv.Mat(f32)) {
    cv.mul(&s.inv_sqrt, vm, &s.work_a)
    cv.filter_2d(&s.work_a, &s.work_b, &s.kernel)
    cv.mul(&s.inv_sqrt, &s.work_b, om)
    cv.convert_to(om, om, cv.mat_type_of(f32), -1)
    cv.add(vm, om, om)
}

@(private)
vec_dot :: proc(s: ^HeatSolver, a, b: ^cv.Mat(f32)) -> f32 {
    cv.mul(a, b, &s.work_c)
    return f32(cv.sum(&s.work_c))
}

@(private)
vec_axpy :: proc(s: ^HeatSolver, y: ^cv.Mat(f32), alpha: f32, x: ^cv.Mat(f32)) {
    cv.convert_to(x, &s.work_c, cv.mat_type_of(f32), f64(alpha))
    cv.add(y, &s.work_c, y)
}

@(private)
vec_scale_add :: proc(s: ^HeatSolver, y: ^cv.Mat(f32), beta: f32, x: ^cv.Mat(f32)) {
    cv.convert_to(y, y, cv.mat_type_of(f32), f64(beta))
    cv.add(y, x, y)
}
