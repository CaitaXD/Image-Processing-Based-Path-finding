package heat

import "base:runtime"
import "core:math"
import "procimg:maps"
import "procimg:multigrid"
import "procimg:multigrid/jacobi"
import stencil "procimg:multigrid/stencil"
import cv "procimg:odin-opencv"

HeatSolver :: struct {
    navmap:   cv.Mat(f32),
    field:    cv.Mat(f32),
    coverage: cv.Mat(f32),
    kernel:   cv.Mat(f32),
    inv_sqrt: cv.Mat(f32),
    work_a:   cv.Mat(f32),
    work_b:   cv.Mat(f32),
    work_c:   cv.Mat(f32),
    scratch:  [6]cv.Mat(f32),
    keep:     f32,
    rate:     f32,
    decay:    f32,

    mg:          multigrid.Multigrid(jacobi.Cycle(), stencil.Level, jacobi.Config),
    mg_coarsest: int,
}

solver_init :: proc(s: ^HeatSolver, navmap: cv.Mat(f32), rate, decay: f32, allocator := context.allocator) {
    s.rate   = rate
    s.decay  = decay
    s.keep   = 1.0 - clamp(decay, 0.0, 1.0)

    w := int(navmap.cols)
    h := int(navmap.rows)

    cv.realloc(&s.field, h, w, allocator)
    cv.realloc(&s.navmap, h, w, allocator)
    cv.realloc(&s.coverage, h, w, allocator)
    kernel_init(&s.kernel, rate, decay, allocator)

    copy(s.navmap.data[:w * h], navmap.data[:w * h])

    filter := s.kernel

    cv.filter_2d(&s.navmap, &s.coverage, &filter)
    cv.convert_to(&s.coverage, &s.coverage, cv.mat_type_of(f32), f64(1 / max(s.keep, f32(1e-6))))

    cv.threshold(&s.navmap, &s.field, 0, 1e-6, .BINARY_INV)
    cv.add(&s.coverage, &s.field, &s.coverage)
    cv.fill(&s.field, 0)

    cv.realloc(&s.inv_sqrt, h, w, allocator)
    for i in 0..<w * h {
        s.inv_sqrt.data[i] = 0
        if s.navmap.data[i] == maps.WALKABLE {
            s.inv_sqrt.data[i] = 1 / math.sqrt(s.coverage.data[i])
        }
    }

    cv.realloc(&s.work_a, h, w, allocator)
    cv.realloc(&s.work_b, h, w, allocator)
    cv.realloc(&s.work_c, h, w, allocator)
    for i in 0..<len(s.scratch) {
        cv.realloc(&s.scratch[i], h, w, allocator)
    }

    if s.mg_coarsest == 0 do s.mg_coarsest = 4
    if s.mg.config == (jacobi.Config{}) do s.mg.config = jacobi.DEFAULT_CONFIG
    fine := stencil.prepare_levels(&s.mg.levels, w, h, s.mg_coarsest, allocator)
    fill_fine_stencil(s, fine)
    stencil.build_coarse_levels(s.mg.levels[:])
}

@(private)
fill_fine_stencil :: proc(s: ^HeatSolver, f: ^stencil.Level) {
    w, h := f.w, f.h
    for k in 0..<9 {
        cv.fill(&f.coef[k], 0)
    }
    cv.fill(&f.active, 0)

    for y in 0..<h {
        for x in 0..<w {
            i := x + y * w
            inv := s.inv_sqrt.data[i]
            if inv == 0 {
                f.coef[4].data[i] = 1
                continue
            }
            f.active.data[i] = 1
            f.coef[4].data[i] = 1 - inv * inv * s.kernel.data[4]
            for k in 0..<9 {
                if k == 4 do continue
                nx := x + k % 3 - 1
                ny := y + k / 3 - 1
                if nx < 0 || ny < 0 || nx >= w || ny >= h do continue
                j := nx + ny * w
                f.coef[k].data[i] = -inv * s.kernel.data[k] * s.inv_sqrt.data[j]
            }
        }
    }
}

solver :: proc(navmap: cv.Mat(f32), rate, decay: f32, allocator := context.allocator) -> (s: HeatSolver, err: runtime.Allocator_Error) #optional_allocator_error {
    solver_init(&s, navmap, rate, decay, allocator)
    return
}

step :: proc(s: ^HeatSolver, source: ^cv.Mat(f32), substeps: int) {
    assert(source == nil || (source.rows == s.field.rows && source.cols == s.field.cols))

    if substeps <= 0 {
        return
    }

    for _ in 0..<substeps {
        diffuse(s)
        if source != nil {
            copy(s.work_c.data[:int(s.field.rows*s.field.cols)], source.data[:int(source.rows*source.cols)])
            cv.add(&s.field, &s.work_c, &s.field)
        }
    }
}

splat_heat_source_into :: proc(src: ^cv.Mat(f32), navmap: cv.Mat(f32), pos: [2]int, sigma, strength: f32, allocator := context.allocator) {
    cv.realloc(src, int(navmap.rows), int(navmap.cols), allocator)
    cv.fill(src, 0)
    if strength <= 0 do return

    splat_clipped(src, navmap, pos, sigma)
    total := f32(cv.sum(src))
    if total <= 0 do return

    cv.convert_to(src, src, cv.mat_type_of(f32), f64(strength / total))
}

splat_heat_source :: proc(navmap: cv.Mat(f32), pos: [2]int, sigma, strength: f32, allocator := context.allocator) -> (src: cv.Mat(f32), err: runtime.Allocator_Error) #optional_allocator_error {
    splat_heat_source_into(&src, navmap, pos, sigma, strength, allocator)
    return
}

splat_goal_disc_into :: proc(src: ^cv.Mat(f32), walls: cv.Mat(f32), pos: [2]int, radius: f32, allocator := context.allocator) {
    cv.realloc(src, int(walls.rows), int(walls.cols), allocator)
    cv.fill(src, 0)
    if radius <= 0 do return

    peak := splat_clipped(src, walls, pos, radius)
    cutoff := f64(peak) * 0.6065306597126334 * (1 - 1e-3)
    cv.threshold(src, src, cutoff, 1, .BINARY)
}

splat_goal_disc :: proc(walls: cv.Mat(f32), pos: [2]int, radius: f32, allocator := context.allocator) -> (src: cv.Mat(f32), err: runtime.Allocator_Error) #optional_allocator_error {
    splat_goal_disc_into(&src, walls, pos, radius, allocator)
    return
}

seed_source :: proc(s: ^HeatSolver, source: cv.Mat(f32)) {
    assert(source.cols == s.field.cols && source.rows == s.field.rows)

    n := int(s.field.rows * s.field.cols)
    copy(s.work_c.data[:n], source.data[:n])
    src := s.work_c

    if s.decay > 0 {
        cv.convert_to(&src, &s.field, cv.mat_type_of(f32), f64(1 / s.decay))
    } 
    else {
        cv.convert_to(&src, &s.field, cv.mat_type_of(f32))
    }
}

@(private)
diffuse :: proc(s: ^HeatSolver) {
    cv.filter_2d(&s.field, &s.field, &s.kernel)
    cv.div(&s.field, &s.coverage, &s.field)
    cv.mul(&s.field, &s.navmap, &s.field)
}

@(private)
splat_clipped :: proc(img: ^cv.Mat(f32), navmap: cv.Mat(f32), pos: [2]int, sigma: f32) -> (peak: f32) {
    x := clamp(pos[0], 0, int(img.cols) - 1)
    y := clamp(pos[1], 0, int(img.rows) - 1)
    splat(img, x, y, sigma)
    peak = cv.at(img, x, y)^
    walkable := navmap
    cv.mul(img, &walkable, img)
    return
}

@(private)
splat :: proc(img: ^cv.Mat(f32), x, y: int, sigma: f32) {
    cv.at(img, x, y)^ = 1

    size := i32(math.ceil(f64(sigma) * 6))
    if size % 2 == 0 {
        size += 1
    }
    cv.gaussian_blur(img, img, {size, size}, {f64(sigma), f64(sigma)}, cv.BorderType.CONSTANT)
}
