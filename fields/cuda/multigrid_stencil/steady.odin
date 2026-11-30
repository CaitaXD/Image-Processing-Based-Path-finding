package multigrid_stencil

import "core:math"
import cv "../../../odin-opencv"
import cuda "../../../odin-opencv/cuda"
import gpumg "../gpumg"

// Generic solve: solves A x = b using conjugate gradient with multigrid
// preconditioning. b and x are already in the operator's transformed space.
// Returns number of iterations.
solve :: proc(s: ^Solver, b, x: cuda.GpuMat, max_iter := 5000, tol := f32(1e-2)) -> int {
    bb := b
    xx := x
    for i in 0..<6 {
        cuda.gpu_mat_setTo(&s.scratch[i], 0)
    }
    cuda.gpu_mat_copyTo(&bb, &s.scratch[0])
    cuda.gpu_mat_copyTo(&xx, &s.scratch[1])

    gpumg.dot_device(s.scratch[0], s.scratch[0], s.scalars, 0, s.w, s.h)
    bnorm_sq := gpumg.read_float(s.scalars, 0)
    if bnorm_sq <= 0 {
        cuda.gpu_mat_setTo(&xx, 0)
        cuda.gpu_mat_copyTo(&xx, &s.scratch[1])
        return 0
    }

    apply_op(s, &s.scratch[1], &s.scratch[5], nil)
    cuda.gpu_mat_copyTo(&s.scratch[0], &s.scratch[2])
    cuda.gpu_mat_convertTo(&s.scratch[5], &s.scratch[3], 5, -1, 0)
    cuda.gpu_mat_add(&s.scratch[2], &s.scratch[3], &s.scratch[2])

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

    cuda.gpu_mat_copyTo(&s.scratch[1], &xx)
    return iterations
}

@(private)
apply_op :: proc(s: ^Solver, vm, om: ^cuda.GpuMat, stream: rawptr) {
    f := &s.mg[0]
    gpumg.apply(f.coef, vm^, om^, f.w, f.h, stream)
}

@(private)
conjugate_gradient_step :: proc(s: ^Solver, stream: rawptr) {
    f := &s.mg[0]
    gpumg.apply_dot(f.coef, s.scratch[4], s.scratch[5], s.scalars, 3, s.w, s.h, stream)
    gpumg.conjugate_gradient_update_vr(s.scratch[1], s.scratch[2], s.scratch[4], s.scratch[5],
                       s.scalars, s.control, f.x, s.w, s.h, stream)

    mg_precondition_stream(s, s.mg[:], &s.scratch[2], &s.scratch[3], stream, false)
    gpumg.dot_device(s.scratch[2], s.scratch[3], s.scalars, 4, s.w, s.h, stream)
    gpumg.conjugate_gradient_update_p(s.scratch[4], s.scratch[3], s.scalars, s.control, s.w, s.h, stream)
}

@(private)
conjugate_gradient_iteration :: proc(s: ^Solver, stream: rawptr, tol: f32) {
    conjugate_gradient_step(s, stream)
    gpumg.dot_device(s.scratch[2], s.scratch[2], s.scalars, 1, s.w, s.h, stream)
    gpumg.conjugate_gradient_check(s.scalars, s.control, tol, stream)
}
