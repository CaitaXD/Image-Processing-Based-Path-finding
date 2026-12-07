package heatmethod

import "core:math"
import "procimg:fields/heat"
import cv "procimg:odin-opencv"
import "procimg:jacobi"
import "procimg:stencil"

Tuning :: struct {
    screen_fraction: f32,
    heat_corrections, poisson_corrections: int,
}

DEFAULT_TUNING :: Tuning{
    screen_fraction = 0.25,
    heat_corrections = 4,
    poisson_corrections = 3,
}

HeatMethodSolver :: struct {
    diffusion: heat.HeatSolver,
    field: cv.Mat(f32),
    navmap: cv.Mat(f32),
    walkable: cv.Mat(f32),
    gx, gy, phi, rhs: cv.Mat(f32),
    poisson: [dynamic]stencil.Kernel,
    poisson_ws: [dynamic]jacobi.Workspace,
    solved: bool,
    tuning: Tuning,
}

init :: proc(s: ^HeatMethodSolver, navmap: cv.Mat(f32), tuning := DEFAULT_TUNING, respect_cost := true) {
    assert(tuning.screen_fraction > 0 && tuning.heat_corrections > 0 && tuning.poisson_corrections > 0)
    s.tuning = tuning
    w, h := int(navmap.cols), int(navmap.rows)
    cv.realloc(&s.field, h, w)
    cv.realloc(&s.navmap, h, w)
    cv.realloc(&s.walkable, h, w)
    cv.realloc(&s.gx, h, w)
    cv.realloc(&s.gy, h, w)
    cv.realloc(&s.phi, h, w)
    cv.realloc(&s.rhs, h, w)
    cv.fill(&s.field, 0)
    s.solved = false
    // Passability gates the source and the gradient; traversal cost still
    // shapes both the diffusion and the Poisson operator unless disabled.
    copy(s.navmap.data[:w*h], navmap.data[:w*h])
    nav := navmap
    cv.threshold(&nav, &s.walkable, 0, 1, .BINARY)
    if !respect_cost {
        copy(s.navmap.data[:w*h], s.walkable.data[:w*h])
    }

    // On a uniform grid, the regular heat stencil has mass = decay and
    // off-diagonal conductance = (1 - decay)*rate/4.
    length := max(1, f32(max(w, h))*tuning.screen_fraction)
    rate :: f32(0.8)
    decay := 1 / (1 + 4*length*length/rate)
    heat.init(&s.diffusion, s.navmap, rate, decay)
    stencil.realloc(&s.poisson, &s.diffusion.mg)
    jacobi.ensure(&s.poisson_ws, &s.diffusion.mg)

    // No goal pin is needed: movement uses differences, and the flux RHS
    // already balances on each component. A small shift makes the otherwise
    // singular Neumann operator positive definite for CG.
    extent := f32(max(w, h))
    build_poisson(s, 1/(extent*extent))
}

@(private)
build_poisson :: proc(s: ^HeatMethodSolver, mass: f32) {
    w, h := int(s.walkable.cols), int(s.walkable.rows)
    walkable := s.walkable.data
    cost := s.navmap.data
    k := &s.poisson[0]
    k.used = {1, 3, 4, 5, 7}
    for c in 0..<9 do cv.fill(&k.coef[c], 0)
    for y in 0..<h {
        for x in 0..<w {
            i := x + y*w
            if walkable[i] == 0 {
                k.active.data[i] = 0
                k.coef[4].data[i] = 1
                continue
            }
            k.active.data[i] = 1
            total := f32(0)
            if x > 0 {
                e := stencil.edge_weight(cost[i], cost[i-1])
                k.coef[3].data[i] = -e
                total += e
            }
            if x+1 < w {
                e := stencil.edge_weight(cost[i], cost[i+1])
                k.coef[5].data[i] = -e
                total += e
            }
            if y > 0 {
                e := stencil.edge_weight(cost[i], cost[i-w])
                k.coef[1].data[i] = -e
                total += e
            }
            if y+1 < h {
                e := stencil.edge_weight(cost[i], cost[i+w])
                k.coef[7].data[i] = -e
                total += e
            }
            k.coef[4].data[i] = mass + total
        }
    }
    mg := &s.diffusion.mg
    stencil.coarsen(mg, s.poisson[:])
    for i in 0..<len(mg.levels) do jacobi.level_init(mg, s.poisson[:], s.poisson_ws[:], i)
}

@(private)
face_flux :: proc(normal, tangent: f32) -> f32 {
    mag := math.sqrt(normal*normal + tangent*tangent)
    return mag > 1e-20 ? normal / mag : 0
}

@(private)
reconstruct_rhs :: proc(s: ^HeatMethodSolver) {
    w, h := int(s.walkable.cols), int(s.walkable.rows)
    u := s.diffusion.field.data
    open := s.walkable.data
    gx, gy := s.gx.data, s.gy.data
    for y in 0..<h {
        for x in 0..<w {
            i := x + y*w
            if open[i] == 0 do continue
            l := x > 0   && open[i-1] > 0 ? u[i-1] : u[i]
            r := x+1 < w && open[i+1] > 0 ? u[i+1] : u[i]
            t := y > 0   && open[i-w] > 0 ? u[i-w] : u[i]
            b := y+1 < h && open[i+w] > 0 ? u[i+w] : u[i]
            gx[i], gy[i] = (r-l)*0.5, (b-t)*0.5
        }
    }

    rhs := &s.rhs
    cv.fill(rhs, 0)
    for y in 0..<h {
        for x in 0..<w {
            i := x + y*w
            if open[i] == 0 do continue
            // Accumulate each shared face once, with opposite signs in the
            // two cells. Wall and outer faces carry no flux.
            if x+1 < w && open[i+1] > 0 {
                j := i+1
                flux := face_flux(u[i]-u[j], (gy[i]+gy[j])*0.5)
                rhs.data[i] += flux
                rhs.data[j] -= flux
            }
            if y+1 < h && open[i+w] > 0 {
                j := i+w
                flux := face_flux(u[i]-u[j], (gx[i]+gx[j])*0.5)
                rhs.data[i] += flux
                rhs.data[j] -= flux
            }
        }
    }
}

solve :: proc(s: ^HeatMethodSolver, goal: ^cv.Mat(f32)) -> int {
    assert(goal.cols == s.walkable.cols && goal.rows == s.walkable.rows)
    n := int(s.walkable.cols)*int(s.walkable.rows)
    sources := 0
    for i in 0..<n {
        active := s.walkable.data[i] > 0 && goal.data[i] > 0
        if active do sources += 1
        s.rhs.data[i] = active ? 1 : 0
    }
    if sources == 0 {
        s.solved = false
        cv.fill(&s.field, 0)
        cv.fill(&s.diffusion.field, 0)
        return 0
    }
    // Goals move by at most one cell per axis per frame. Reuse the previous
    // solutions. Give moving goals several corrections, stopping early
    // when the residual is already small.
    heat_iters := s.solved ? s.tuning.heat_corrections : 24
    phi_iters := s.solved ? s.tuning.poisson_corrections : 16
    heat_tol: f32 = s.solved ? 1e-3 : 1e-6
    heat_steps := heat.solve(&s.diffusion, &s.rhs, heat_iters, tol = heat_tol)

    reconstruct_rhs(s)
    // Revisit coarse levels to reduce Poisson's broad errors.
    config := jacobi.DEFAULT_CONFIG
    config.cycle = .W
    phi_steps := jacobi.cg_solve(&s.diffusion.mg, s.poisson[:], s.poisson_ws[:], config, &s.diffusion.cg, &s.rhs, &s.phi, phi_iters, s.solved, tol = 1e-2)
    s.solved = true

    // The solve integrates a potential that increases toward the goal.
    phi := s.phi.data
    lo: f32 = 0
    for i in 0..<n do lo = min(lo, phi[i])
    for i in 0..<n do s.field.data[i] = s.walkable.data[i] > 0 ? phi[i]-lo : 0
    return heat_steps + phi_steps
}
