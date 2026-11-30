package heat_cuda

import "base:runtime"
import "core:math"
import "../../../maps"
import cv "../../../odin-opencv"
import cuda "../../../odin-opencv/cuda"
import stencil "../stencil"

HeatSolver :: stencil.Solver

solver_init :: proc(s: ^HeatSolver, navmap: cv.Mat(f32), rate, decay: f32, allocator := context.allocator) {
    kernel_init(&s.kernel_cpu, rate, decay, allocator)
    stencil.solver_init(s, navmap, s.kernel_cpu, 1.0 - clamp(decay, 0.0, 1.0), allocator)
}

enable_graph :: stencil.enable_graph
solver :: proc(navmap: cv.Mat(f32), rate, decay: f32, allocator := context.allocator) -> (s: HeatSolver, err: runtime.Allocator_Error) #optional_allocator_error {
    solver_init(&s, navmap, rate, decay, allocator)
    return
}
solve_steady :: stencil.solve_steady
solve_steady_gpu :: stencil.solve_steady_gpu
step :: stencil.step
seed_source :: stencil.seed_source

splat_heat_source_into :: stencil.splat_heat_source_into
splat_heat_source :: stencil.splat_heat_source
splat_goal_disc_into :: stencil.splat_goal_disc_into
splat_goal_disc :: stencil.splat_goal_disc
capture_setup :: stencil.capture_setup
capture_finalize :: stencil.capture_finalize
