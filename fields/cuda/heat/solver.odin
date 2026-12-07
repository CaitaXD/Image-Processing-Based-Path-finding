package heat_cuda

import "base:runtime"
import "core:math"
import cv "procimg:odin-opencv"
import cuda "procimg:odin-opencv/cuda"
import mg "procimg:stencil/cuda"
import cpush "procimg:stencil"
import jacobi "procimg:jacobi/cuda"
import stencil "procimg:stencil"

HeatSolver :: struct {
    stencil:     mg.Stencil,
    jacobi:      jacobi.Jacobi,
    w, h:         int,

    navmap:        cuda.GpuMat,
    walkable:      cuda.GpuMat,
    field:         cuda.GpuMat,
    coverage:      cuda.GpuMat,
    inv_sqrt:      cuda.GpuMat,
    inv_sqrt_safe: cuda.GpuMat,
    diffuse_input, diffuse_apply: cuda.GpuMat,
    rhs, solution: cuda.GpuMat,

    inv_sqrt_cpu: cv.Mat(f32),
    kernel_cpu:   cv.Mat(f32),
    navmap_cpu:   cv.Mat(f32),
    filter:       cuda.Filter,

    rate:         f32,
    decay:        f32,
}

kernel_init :: proc(k: ^cv.Mat(f32), rate, decay: f32, allocator := context.allocator) {
    cv.realloc(k, 3, 3, allocator)

    keep := 1.0 - clamp(decay, 0.0, 1.0)
    mix := clamp(rate, 0.0, 1.0)
    arm := keep * mix / 4.0
    center := keep * (1.0 - mix)

    values := [9]f32{
        0.0, arm, 0.0,
        arm, center, arm,
        0.0, arm, 0.0,
    }
    copy(k.data[:9], values[:])
}

init :: proc(s: ^HeatSolver, navmap: cv.Mat(f32), rate, decay: f32, allocator := context.allocator, coarsest := 16) {
    destroy(s)
    s.rate = rate
    s.decay = decay

    w := int(navmap.cols)
    h := int(navmap.rows)
    s.w, s.h = w, h

    kernel_init(&s.kernel_cpu, rate, decay, allocator)

    navmap_cpu := navmap
    cv.realloc(&s.navmap_cpu, h, w, allocator)
    copy(s.navmap_cpu.data[:w*h], navmap_cpu.data[:w*h])
    cv.realloc(&s.inv_sqrt_cpu, h, w, allocator)

    s.filter = cuda.gpu_create_linear_filter(5, 5, &s.kernel_cpu, -1, -1, 0)

    s.navmap = cuda.gpu_mat_new(i32(h), i32(w), 5)
    s.walkable = cuda.gpu_mat_new(i32(h), i32(w), 5)
    s.field = cuda.gpu_mat_new(i32(h), i32(w), 5)
    s.coverage = cuda.gpu_mat_new(i32(h), i32(w), 5)
    s.inv_sqrt = cuda.gpu_mat_new(i32(h), i32(w), 5)
    s.diffuse_input = cuda.gpu_mat_new(i32(h), i32(w), 5)
    s.diffuse_apply = cuda.gpu_mat_new(i32(h), i32(w), 5)
    s.rhs = cuda.gpu_mat_new(i32(h), i32(w), 5)
    s.solution = cuda.gpu_mat_new(i32(h), i32(w), 5)

    cuda.gpu_mat_upload(s.navmap, &navmap_cpu)

    // Traversal cost is carried by the stencil coefficients (A = decay*I +
    // arm*L_w). The diagonal scaling is now only a walkability mask.
    mask_cpu: cv.Mat(f32)
    cv.realloc(&mask_cpu, h, w, allocator)
    defer cv.mat_destroy(&mask_cpu)
    for i in 0..<w*h {
        mask_cpu.data[i] = navmap_cpu.data[i] > 0 ? 1 : 0
        s.inv_sqrt_cpu.data[i] = mask_cpu.data[i]
    }
    cuda.gpu_mat_upload(s.walkable, &mask_cpu)
    cuda.gpu_mat_setTo(&s.coverage, 0)
    cuda.gpu_mat_setTo(&s.field, 0)
    cuda.gpu_mat_upload(s.inv_sqrt, &s.inv_sqrt_cpu)

    inv_safe_cpu: cv.Mat(f32)
    cv.realloc(&inv_safe_cpu, h, w, allocator)
    defer cv.mat_destroy(&inv_safe_cpu)
    for i in 0..<w*h {
        inv_safe_cpu.data[i] = s.inv_sqrt_cpu.data[i]
        if inv_safe_cpu.data[i] == 0 do inv_safe_cpu.data[i] = 1
    }
    s.inv_sqrt_safe = cuda.gpu_mat_new(i32(h), i32(w), 5)
    cuda.gpu_mat_upload(s.inv_sqrt_safe, &inv_safe_cpu)

    fine: cpush.Kernel
    cv.realloc(&fine.active, h, w, allocator)
    for k in 0..<9 { cv.realloc(&fine.coef[k], h, w, allocator) }
    mg_fill_fine(s, &fine)
    mg.init(&s.stencil, &fine, w, h, allocator, coarsest)
    // destroy fine (data copied inside init)
    for k in 0..<9 { if fine.coef[k].data != nil do cv.mat_destroy(&fine.coef[k]) }
    if fine.active.data != nil do cv.mat_destroy(&fine.active)
    jacobi.workspace_init(&s.jacobi, &s.stencil, allocator)
    // upload inv_diag from stencil (computed on CPU) into jacobi levels
    for i in 0..<len(s.stencil.levels) {
        w2, h2 := s.stencil.mg.levels[i].w, s.stencil.mg.levels[i].h
        cuda.gpu_mat_upload(s.jacobi.levels[i].inv_diag, &s.stencil.inv_diag_cpu[i])
        _ = w2; _ = h2
    }
}

// Any frame graph capturing these matrices must be destroyed first.
destroy :: proc(s: ^HeatSolver) {
    if s.field.ptr == nil do return
    jacobi.workspace_destroy(&s.jacobi)
    mg.destroy(&s.stencil)
    mats := [?]cuda.GpuMat{s.navmap, s.walkable, s.field, s.coverage, s.inv_sqrt, s.inv_sqrt_safe,
                          s.diffuse_input, s.diffuse_apply, s.rhs, s.solution}
    for m in mats do cuda.gpu_mat_destroy(m)
    cuda.gpu_filter_destroy(s.filter)
    cv.mat_destroy(&s.inv_sqrt_cpu)
    cv.mat_destroy(&s.kernel_cpu)
    cv.mat_destroy(&s.navmap_cpu)
    s^ = {}
}

// heat-specific fine operator construction
@(private)
mg_fill_fine :: proc(s: ^HeatSolver, f: ^cpush.Kernel) {
    cpush.load_weighted(f, s.navmap_cpu.data[:s.w*s.h], s.rate, s.decay)
}

solver :: proc(navmap: cv.Mat(f32), rate, decay: f32, allocator := context.allocator) -> (s: HeatSolver, err: runtime.Allocator_Error) #optional_allocator_error {
    init(&s, navmap, rate, decay, allocator)
    return
}

step :: proc(s: ^HeatSolver, source: ^cv.Mat(f32), substeps: int) {
    assert(source == nil || (source.rows == i32(s.h) && source.cols == i32(s.w)))

    if substeps <= 0 {
        return
    }

    for _ in 0..<substeps {
        diffuse(s)
        if source != nil {
            cuda.gpu_mat_upload(s.diffuse_input, source)
            cuda.gpu_mat_add(&s.field, &s.diffuse_input, &s.field)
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
    assert(source.cols == i32(s.w) && source.rows == i32(s.h))

    field_cpu: cv.Mat(f32)
    cv.realloc(&field_cpu, s.h, s.w)
    defer cv.mat_destroy(&field_cpu)
    n := s.w * s.h
    for i in 0..<n {
        inv := s.inv_sqrt_cpu.data[i]
        if inv == 0 { continue }
        if s.decay > 0 {
            field_cpu.data[i] = source.data[i] / (inv * inv * s.decay)
        } else {
            field_cpu.data[i] = source.data[i] / (inv * inv)
        }
    }
    cuda.gpu_mat_upload(s.field, &field_cpu)
}

@(private)
diffuse :: proc(s: ^HeatSolver) {
    // H_(k+1) = H_k - A H_k, with A the same weighted operator used by the
    // steady solve. diffuse_input is free here: step uploads the source into
    // it only after diffuse returns.
    cuda.gpu_mat_copyTo(&s.field, &s.diffuse_apply)
    mg.apply(&s.stencil.levels[0], s.diffuse_apply, s.diffuse_input, nil)
    cuda.gpu_mat_multiply(&s.diffuse_input, &s.diffuse_input, &s.diffuse_input, -1)
    cuda.gpu_mat_add(&s.diffuse_apply, &s.diffuse_input, &s.field)
}

@(private)
splat_clipped :: proc(img: ^cv.Mat(f32), navmap: cv.Mat(f32), pos: [2]int, sigma: f32) -> (peak: f32) {
    x := clamp(pos[0], 0, int(img.cols) - 1)
    y := clamp(pos[1], 0, int(img.rows) - 1)
    splat(img, x, y, sigma)
    peak = cv.at(img, x, y)^
    nav := navmap
    walkable, _ := cv.mat_new(f32, int(navmap.rows), int(navmap.cols), context.temp_allocator)
    cv.threshold(&nav, &walkable, 0, 1, .BINARY)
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

solve_steady :: proc(s: ^HeatSolver, source: ^cv.Mat(f32), max_iter := 5000, tol := f32(1e-2)) -> int {
    cuda.gpu_mat_upload(s.diffuse_input, source)
    return solve_steady_gpu(s, s.diffuse_input, max_iter, tol)
}

solve_steady_gpu :: proc(s: ^HeatSolver, source: cuda.GpuMat, max_iter := 5000, tol := f32(1e-2),
    w_cycle := false, diagonal := false,
) -> int {
    transform_inputs(s, source, nil)
    iters := jacobi.solve(&s.stencil, &s.jacobi, s.rhs, s.solution, max_iter, tol, w_cycle, diagonal)
    capture_finalize(s, nil)
    return iters
}

@(private)
transform_inputs :: proc(s: ^HeatSolver, source: cuda.GpuMat, stream: rawptr) {
    src := source

    cuda.gpu_mat_divide(&src, &s.inv_sqrt_safe, &s.rhs, 1, stream)
    cuda.gpu_mat_divide(&s.field, &s.inv_sqrt_safe, &s.solution, 1, stream)
}

capture_setup :: proc(s: ^HeatSolver, source: cuda.GpuMat, tol: f32, stream: rawptr) {
    transform_inputs(s, source, stream)
    jacobi.prepare(&s.stencil, &s.jacobi, s.rhs, s.solution, tol, stream)
}

capture_finalize :: proc(s: ^HeatSolver, stream: rawptr) {
    cuda.gpu_mat_multiply(&s.inv_sqrt, &s.solution, &s.field, 1, stream)
    cuda.gpu_mat_multiply(&s.field, &s.walkable, &s.field, 1, stream)
}

capture_iterations :: proc(s: ^HeatSolver, max_iter: int, tol: f32) -> rawptr {
    return jacobi.capture_iterations(&s.stencil, &s.jacobi, s.solution, max_iter, tol)
}

graph_status :: proc(s: ^HeatSolver) -> (iterations: i32, converged: bool) {
    return jacobi.graph_status(&s.jacobi)
}
