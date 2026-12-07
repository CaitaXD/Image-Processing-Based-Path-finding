package heatmethod_cuda

import heat "procimg:fields/cuda/heat"
import cpu "procimg:fields/heatmethod"
import cv "procimg:odin-opencv"
import cuda "procimg:odin-opencv/cuda"

Solver :: struct {
    diffusion, poisson: heat.HeatSolver,
    gx, gy, rhs, field: cuda.GpuMat,
    poisson_scale: f32,
    solved: bool,
    tuning: cpu.Tuning,
}

init :: proc(s: ^Solver, navmap: cv.Mat(f32), tuning := cpu.DEFAULT_TUNING, respect_cost := true) {
    destroy(s)
    w, h := int(navmap.cols), int(navmap.rows)
    cost := navmap
    uniform: cv.Mat(f32)
    if !respect_cost {
        cv.realloc(&uniform, int(navmap.rows), int(navmap.cols))
        nav := navmap
        cv.threshold(&nav, &uniform, 0, 1, .BINARY)
        cost = uniform
    }
    defer if !respect_cost do cv.mat_destroy(&uniform)
    length := max(1, f32(max(w, h))*tuning.screen_fraction)
    rate :: f32(0.8)
    heat.init(&s.diffusion, cost, rate, 1/(1+4*length*length/rate), coarsest = 4)
    extent := f32(max(w, h))
    mass := 1/(extent*extent)
    decay := mass/(4+mass)
    // Use the weighted heat stencil scaled by arm: decay*I + arm*L
    // is arm*(mass*I + L). Scaling the RHS gives the original Poisson solve.
    s.poisson_scale = (1-decay)/4
    heat.init(&s.poisson, cost, 1, decay, coarsest = 4)
    s.gx = cuda.gpu_mat_new(navmap.rows, navmap.cols, 5)
    s.gy = cuda.gpu_mat_new(navmap.rows, navmap.cols, 5)
    s.rhs = cuda.gpu_mat_new(navmap.rows, navmap.cols, 5)
    s.field = cuda.gpu_mat_new(navmap.rows, navmap.cols, 5)
    s.tuning = tuning
    reset(s)
}

reset :: proc(s: ^Solver) {
    s.solved = false
    cuda.gpu_mat_setTo(&s.diffusion.field, 0)
    cuda.gpu_mat_setTo(&s.poisson.field, 0)
    cuda.gpu_mat_setTo(&s.field, 0)
}

solve :: proc(s: ^Solver, goals: cuda.GpuMat) -> int {
    input := goals
    cuda.gpu_mat_threshold(&input, &s.rhs, 0, 1, 0)
    cuda.gpu_mat_multiply(&s.rhs, &s.diffusion.walkable, &s.rhs)
    if cuda.gpu_mat_sum(&s.rhs) == 0 {
        reset(s)
        return 0
    }
    h := &s.diffusion

    heat_steps := heat.solve_steady_gpu(h, s.rhs, s.solved ? s.tuning.heat_corrections : 24,
                                       s.solved ? f32(1e-3) : f32(1e-6))
    cuda.nav_central_diff(h.field, h.navmap, s.gx, 1, 0, h.w, h.h)
    cuda.nav_central_diff(h.field, h.navmap, s.gy, 0, 1, h.w, h.h)
    cuda.heat_method_divergence(h.field, h.navmap, s.gx, s.gy, s.rhs, s.poisson_scale, h.w, h.h)
    assert(s.poisson.rhs.ptr != nil, "poisson rhs nil")
    assert(s.poisson.solution.ptr != nil, "poisson solution nil")
    assert(s.rhs.ptr != nil, "hm rhs nil before poisson solve")
    phi_steps := heat.solve_steady_gpu(&s.poisson, s.rhs, s.solved ? s.tuning.poisson_corrections : 16,
                                      1e-2, w_cycle = true)
    lo := min(0, cuda.gpu_mat_min(s.poisson.field))
    cuda.gpu_mat_convertTo(&s.poisson.field, &s.field, 5, 1, -lo)
    cuda.gpu_mat_multiply(&s.field, &h.walkable, &s.field)
    s.solved = true
    return heat_steps + phi_steps
}

destroy :: proc(s: ^Solver) {
    heat.destroy(&s.diffusion)
    heat.destroy(&s.poisson)
    mats := [?]cuda.GpuMat{s.gx, s.gy, s.rhs, s.field}
    for m in mats do if m.ptr != nil do cuda.gpu_mat_destroy(m)
    s^ = {}
}
