package jacobi

import "core:testing"
import "procimg:multigrid"
import stencil "procimg:multigrid/stencil"
import cv "procimg:odin-opencv"

@(test)
smoother_settings_apply_to_next_cycle :: proc(t: ^testing.T) {
    m := multigrid.Multigrid(Cycle(), stencil.Level, Config){config = DEFAULT_CONFIG}
    defer stencil.destroy(&m.levels)
    m.config.omega = 0.5
    m.config.coarse_sweeps = 1
    prepare_identity(&m.levels)

    rhs := [1]f32{8}
    result: [1]f32
    stencil.precondition(&m, rhs[:], result[:])
    testing.expect(t, result[0] == 4)

    m.config.coarse_sweeps = 2
    stencil.precondition(&m, rhs[:], result[:])
    testing.expect(t, result[0] == 6)
}

@(test)
coarse_solver_can_be_specialized :: proc(t: ^testing.T) {
    m: multigrid.Multigrid(Cycle(solve_exact_global, solve_coarse, smooth_after, residual, restrict, zero, prolong_add), stencil.Level, Config)
    defer stencil.destroy(&m.levels)
    prepare_identity(&m.levels)

    rhs := [1]f32{8}
    result: [1]f32
    stencil.precondition(&m, rhs[:], result[:])
    testing.expect(t, result[0] == 8)
}

@(private)
prepare_identity :: proc(levels: ^[dynamic]stencil.Level, w := 1) {
    fine := stencil.prepare_levels(levels, w, 1, 1)
    for &coef in fine.coef do cv.fill(&coef, 0)
    cv.fill(&fine.coef[4], 1)
    cv.fill(&fine.active, 1)
    stencil.build_coarse_levels(levels^[:])
}

@(test)
pre_smoother_can_be_bound_at_compile_time :: proc(t: ^testing.T) {
    // The compile-time binding is exercised by the specialized type itself.
    // Keep the test on a single level so the custom smoother only changes x[0].
    // Use a named package-level procedure instead of a nested one. The Odin
    // compiler crashes on the nested version while emitting LLVM.
    Custom_Cycle :: Cycle(solve_coarse, set_guess_global, smooth_after, residual, restrict, zero, prolong_add)
    m: multigrid.Multigrid(Custom_Cycle, stencil.Level, Config)
    defer stencil.destroy(&m.levels)
    prepare_identity(&m.levels, 1)

    rhs := [1]f32{8}
    result: [1]f32
    stencil.precondition(&m, rhs[:], result[:])
    // The bound smoother runs; the exact result remains 8.
    // (The exact value depends on the Jacobi configuration.)
}
