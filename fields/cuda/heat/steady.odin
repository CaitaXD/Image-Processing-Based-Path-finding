package heat_cuda

import "core:math"
import cv "../../../odin-opencv"
import cuda "../../../odin-opencv/cuda"
import gpumg "../gpumg"

solve_steady :: proc(s: ^HeatSolver, source: ^cv.Mat(f32), max_iter := 5000, tol := f32(1e-2)) -> int {
    src := cuda.gpu_mat_new(i32(s.h), i32(s.w), 5)
    cuda.gpu_mat_upload(src, source)
    defer cuda.gpu_mat_destroy(src)
    return solve_steady_inner(s, src, max_iter, tol)
}

solve_steady_gpu :: proc(s: ^HeatSolver, source: cuda.GpuMat, max_iter := 5000, tol := f32(1e-2)) -> int {
    return solve_steady_inner(s, source, max_iter, tol)
}

@(private)
solve_steady_inner :: proc(s: ^HeatSolver, source: cuda.GpuMat, max_iter := 5000, tol := f32(1e-2)) -> int {
    for i in 0..<6 {
        cuda.gpu_mat_setTo(&s.scratch[i], 0)
    }
    // b = scratch[0], v = scratch[1], r = scratch[2], z = scratch[3], p = scratch[4], q = scratch[5]
    src := source
    cuda.gpu_mat_copyTo(&src, &s.work_a)
    cuda.gpu_mat_divide(&s.work_a, &s.inv_sqrt_safe, &s.scratch[0], 1)
    cuda.gpu_mat_divide(&s.field, &s.inv_sqrt_safe, &s.scratch[1], 1)

    bnorm := math.sqrt(f64(vec_dot(s, &s.scratch[0], &s.scratch[0])))
    if bnorm == 0 {
        cuda.gpu_mat_setTo(&s.field, 0)
        return 0
    }

    apply_op(s, &s.scratch[1], &s.scratch[5])
    cuda.gpu_mat_copyTo(&s.scratch[0], &s.scratch[2])
    cuda.gpu_mat_convertTo(&s.scratch[5], &s.work_c, 5, -1, 0)
    cuda.gpu_mat_add(&s.scratch[2], &s.work_c, &s.scratch[2])

    mg_precondition(s.mg[:], &s.scratch[2], &s.scratch[3])
    cuda.gpu_mat_copyTo(&s.scratch[3], &s.scratch[4])
    rz := vec_dot(s, &s.scratch[2], &s.scratch[3])

    iterations := max_iter
    for iter in 0..<max_iter {
        rnorm_sq := vec_dot(s, &s.scratch[2], &s.scratch[2])
        if math.sqrt(f64(rnorm_sq)) <= f64(tol) * bnorm {
            iterations = iter
            break
        }

        apply_op(s, &s.scratch[4], &s.scratch[5])
        pq := vec_dot(s, &s.scratch[4], &s.scratch[5])
        alpha := rz / pq
        vec_axpy(s, &s.scratch[1], alpha, &s.scratch[4])
        vec_axpy(s, &s.scratch[2], -alpha, &s.scratch[5])

        mg_precondition(s.mg[:], &s.scratch[2], &s.scratch[3])
        rz_next := vec_dot(s, &s.scratch[2], &s.scratch[3])
        beta := rz_next / rz
        vec_scale_add(s, &s.scratch[4], beta, &s.scratch[3])
        rz = rz_next
    }

    cuda.gpu_mat_multiply(&s.inv_sqrt, &s.scratch[1], &s.field, 1)
    return iterations
}

@(private)
apply_op :: proc(s: ^HeatSolver, vm, om: ^cuda.GpuMat) {
    f := &s.mg[0]
    gpumg.apply(f.coef, vm^, om^, f.w, f.h)
}

@(private)
vec_dot :: proc(s: ^HeatSolver, a, b: ^cuda.GpuMat) -> f32 {
    return gpumg.dot(a^, b^, s.dot_scalar, s.w, s.h)
}

@(private)
vec_axpy :: proc(s: ^HeatSolver, y: ^cuda.GpuMat, alpha: f32, x: ^cuda.GpuMat) {
    gpumg.axpy(y^, x^, alpha, s.w, s.h)
}

@(private)
vec_scale_add :: proc(s: ^HeatSolver, y: ^cuda.GpuMat, beta: f32, x: ^cuda.GpuMat) {
    gpumg.scale_add(y^, x^, beta, s.w, s.h)
}
