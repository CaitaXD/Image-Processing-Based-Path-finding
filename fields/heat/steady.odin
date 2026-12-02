package heat

import "procimg:jacobi"
import cv "procimg:odin-opencv"

solve :: proc(s: ^HeatSolver, source: ^cv.Mat(f32), max_iter := 5000, tol := f32(1e-2)) -> int {
    assert(source.rows == s.field.rows && source.cols == s.field.cols)
    solution := cv.pixels(&s.solution)
    normalize(s, source, cv.pixels(&s.rhs), solution)
    iterations := jacobi.cg_solve(&s.mg, s.stencil[:], s.jacobi[:], s.config, &s.cg, &s.rhs, &s.solution, max_iter, warm = true, tol = tol)
    denormalize(s, solution)
    return iterations
}
