package heat

import "procimg:jacobi"
import cv "procimg:odin-opencv"

solve :: proc(s: ^HeatSolver, source: ^cv.Mat(f32), max_iter := 5000, tol := f32(1e-2)) -> int {
    return solve_with(s, source, .Multigrid, max_iter, tol)
}

// Same 3x3 operator, PCG with only the diagonal preconditioner. This is the
// "kernel vs PDE" step: multigrid is not involved.
solve_diagonal :: proc(s: ^HeatSolver, source: ^cv.Mat(f32), max_iter := 5000, tol := f32(1e-2)) -> int {
    return solve_with(s, source, .Diagonal, max_iter, tol)
}

@(private)
solve_with :: proc(s: ^HeatSolver, source: ^cv.Mat(f32), pre: jacobi.Preconditioner, max_iter: int, tol: f32) -> int {
    assert(source.rows == s.field.rows && source.cols == s.field.cols)
    solution := cv.pixels(&s.solution)
    normalize(s, source, cv.pixels(&s.rhs), solution)
    config := s.config
    config.preconditioner = pre
    iterations := jacobi.cg_solve(&s.mg, s.stencil[:], s.jacobi[:], config, &s.cg, &s.rhs, &s.solution, max_iter, warm = true, tol = tol)
    denormalize(s, solution)
    return iterations
}
