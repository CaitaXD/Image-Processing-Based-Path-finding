package multigrid

import "core:testing"

@(test)
cycle_uses_caller_types_and_operations :: proc(t: ^testing.T) {
    // No matrices, stencil, or Jacobi settings are needed by the driver.
    Scalar_Level :: struct {rhs, guess, error: int}
    Policy :: struct(
        $smooth_before, $residual, $zero, $coarse_solve, $smooth_after: proc(^Scalar_Level, int),
        $restrict, $prolong_add: proc(^Scalar_Level, ^Scalar_Level, int),
    ) {}
    smooth_before :: proc(l: ^Scalar_Level, amount: int) { l.guess += amount }
    residual :: proc(l: ^Scalar_Level, _: int) { l.error = l.rhs - l.guess }
    restrict :: proc(f, c: ^Scalar_Level, _: int) { c.rhs = f.error }
    zero :: proc(l: ^Scalar_Level, _: int) { l.guess = 0 }
    coarse_solve :: proc(l: ^Scalar_Level, _: int) { l.guess += l.rhs }
    prolong_add :: proc(f, c: ^Scalar_Level, _: int) { f.guess += c.guess }
    smooth_after :: proc(l: ^Scalar_Level, amount: int) { l.guess *= amount }
    Ops :: Policy(smooth_before, residual, zero, coarse_solve, smooth_after, restrict, prolong_add)
    m := Multigrid(Ops, Scalar_Level, int){config = 2}
    defer delete(m.levels)
    append(&m.levels, Scalar_Level{rhs = 8, guess = 1}, Scalar_Level{guess = 100})
    vcycle(&m)

    testing.expect(t, m.levels[0].error == 5)
    testing.expect(t, m.levels[1].guess == 5)
    testing.expect(t, m.levels[0].guess == 16)
}
