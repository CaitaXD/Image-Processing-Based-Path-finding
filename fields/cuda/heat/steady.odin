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
    // scalars: [0]=bnorm^2, [1]=rnorm^2, [2]=rz, [3]=pq, [4]=rz_next,
    //          [5]=alpha, [6]=beta
    src := source
    cuda.gpu_mat_copyTo(&src, &s.work_a)
    cuda.gpu_mat_divide(&s.work_a, &s.inv_sqrt_safe, &s.scratch[0], 1)
    cuda.gpu_mat_divide(&s.field, &s.inv_sqrt_safe, &s.scratch[1], 1)

    gpumg.dot_device(s.scratch[0], s.scratch[0], s.scalars, 0, s.w, s.h)
    bnorm_sq := gpumg.read_float(s.scalars, 0)
    if bnorm_sq <= 0 {
        cuda.gpu_mat_setTo(&s.field, 0)
        return 0
    }

    apply_op(s, &s.scratch[1], &s.scratch[5], nil)
    cuda.gpu_mat_copyTo(&s.scratch[0], &s.scratch[2])
    cuda.gpu_mat_convertTo(&s.scratch[5], &s.work_c, 5, -1, 0)
    cuda.gpu_mat_add(&s.scratch[2], &s.work_c, &s.scratch[2])

    mg_precondition_stream(s, s.mg[:], &s.scratch[2], &s.scratch[3], nil)
    cuda.gpu_mat_copyTo(&s.scratch[3], &s.scratch[4])
    gpumg.dot_device(s.scratch[2], s.scratch[3], s.scalars, 2, s.w, s.h)
    cuda.gpu_mat_setTo(&s.control, 0)

    iterations := 0
    if s.graph_enabled && s.mg_graph != nil {
        cuda.gpu_mat_setTo(&s.control, 0)
        cuda.gpu_mat_setTo(&s.iteration, 0)
        gpumg.conditional_launch(s.mg_graph)
        iterations = int(gpumg.read_int(s.iteration))
    } else {
        for iterations < max_iter {
            conjugate_gradient_iteration(s, nil, tol)
            iterations += 1
            if gpumg.read_int(s.control) != 0 do break
        }
    }

    cuda.gpu_mat_multiply(&s.inv_sqrt, &s.scratch[1], &s.field, 1)
    return iterations
}

@(private)
conjugate_gradient_step :: proc(s: ^HeatSolver, stream: rawptr) {
    f := &s.mg[0]
    gpumg.apply_dot(f.coef, s.scratch[4], s.scratch[5], s.scalars, 3, s.w, s.h, stream)
    gpumg.conjugate_gradient_update_vr(s.scratch[1], s.scratch[2], s.scratch[4], s.scratch[5],
                       s.scalars, s.control, f.x, s.w, s.h, stream)

    mg_precondition_stream(s, s.mg[:], &s.scratch[2], &s.scratch[3], stream, false)
    gpumg.dot_device(s.scratch[2], s.scratch[3], s.scalars, 4, s.w, s.h, stream)
    gpumg.conjugate_gradient_update_p(s.scratch[4], s.scratch[3], s.scalars, s.control, s.w, s.h, stream)
}

@(private)
conjugate_gradient_iteration :: proc(s: ^HeatSolver, stream: rawptr, tol: f32) {
    conjugate_gradient_step(s, stream)
    // Decide whether another iteration is needed after updating the residual.
    gpumg.dot_device(s.scratch[2], s.scratch[2], s.scalars, 1, s.w, s.h, stream)
    gpumg.conjugate_gradient_check(s.scalars, s.control, tol, stream)
}

@(private)
apply_op :: proc(s: ^HeatSolver, vm, om: ^cuda.GpuMat, stream: rawptr) {
    f := &s.mg[0]
    gpumg.apply(f.coef, vm^, om^, f.w, f.h, stream)
}

// Graph segments used by the single-frame simulation graph.
capture_setup :: proc(s: ^HeatSolver, source: cuda.GpuMat, stream: rawptr) {
    src := source
    cuda.gpu_mat_divide(&src, &s.inv_sqrt_safe, &s.scratch[0], 1, stream)
    cuda.gpu_mat_divide(&s.field, &s.inv_sqrt_safe, &s.scratch[1], 1, stream)
    f := &s.mg[0]
    gpumg.residual_dot(f.coef, s.scratch[1], s.scratch[0], s.scratch[2], s.scalars, 0, s.w, s.h, stream)
    mg_precondition_stream(s, s.mg[:], &s.scratch[2], &s.scratch[3], stream)
    gpumg.copy_dot(s.scratch[3], s.scratch[4], s.scratch[2], s.scalars, 2, s.w, s.h, stream)
    cuda.gpu_mat_setTo(&s.control, 0, stream)
    cuda.gpu_mat_setTo(&s.iteration, 0, stream)
}

capture_finalize :: proc(s: ^HeatSolver, stream: rawptr) {
    cuda.gpu_mat_multiply(&s.inv_sqrt, &s.scratch[1], &s.field, 1, stream)
}
