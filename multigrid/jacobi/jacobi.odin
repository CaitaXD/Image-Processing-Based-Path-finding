package jacobi

import "procimg:multigrid/stencil"
import cv "procimg:odin-opencv"

Config :: struct {
    omega:         f32,
    pre_sweeps:    int,
    post_sweeps:   int,
    coarse_sweeps: int,
}

DEFAULT_CONFIG :: Config{
    omega         = 0.7,
    pre_sweeps    = 2,
    post_sweeps   = 2,
    coarse_sweeps = 40,
}

smooth :: proc(f: ^stencil.Level, sweeps: int, omega: f32) {
    for _ in 0..<sweeps {
        stencil.residual(f)
        cv.mul(&f.r, &f.inv_diag, &f.r)
        cv.convert_to(&f.r, &f.r, cv.mat_type_of(f32), f64(omega))
        cv.add(&f.x, &f.r, &f.x)
    }
}

@(private)
smooth_before :: proc(f: ^stencil.Level, config: Config) {
    smooth(f, config.pre_sweeps, config.omega)
}

// Package-level hooks for tests that bind a different smoother or coarse solver.
set_guess_global :: proc(f: ^stencil.Level, _: Config) {
    f.x.data[0] = 3
}

solve_exact_global :: proc(f: ^stencil.Level, _: Config) {
    cv.mat_copy_to(&f.b, &f.x)
}

@(private)
smooth_after :: proc(f: ^stencil.Level, config: Config) {
    smooth(f, config.post_sweeps, config.omega)
}

@(private)
solve_coarse :: proc(f: ^stencil.Level, config: Config) {
    smooth(f, config.coarse_sweeps, config.omega)
}

// Bind the smoother procedures by value at compile time. ICycle checks
// the resulting type when it is passed into Multigrid.
Cycle :: struct(
    $coarse_solve:  proc(^stencil.Level, Config) = solve_coarse,
    $smooth_before: proc(^stencil.Level, Config) = smooth_before,
    $smooth_after:  proc(^stencil.Level, Config) = smooth_after,
    $residual      := residual,
    $restrict      := restrict,
    $zero          := zero,
    $prolong_add   := prolong_add,
) {}

@(private)
residual :: proc(f: ^stencil.Level, _: Config) {
    stencil.residual(f)
}

@(private)
restrict :: proc(f, c: ^stencil.Level, _: Config) {
    stencil.restrict(f, c)
}

@(private)
zero :: proc(f: ^stencil.Level, _: Config) {
    stencil.zero(f)
}

@(private)
prolong_add :: proc(f, c: ^stencil.Level, _: Config) {
    stencil.prolong_add(f, c)
}
