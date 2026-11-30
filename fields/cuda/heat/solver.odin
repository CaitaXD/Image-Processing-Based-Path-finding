package heat_cuda

import "base:runtime"
import "core:math"
import "../../../maps"
import cv "../../../odin-opencv"
import cuda "../../../odin-opencv/cuda"
import gpumg "../gpumg"
import mg "../multigrid_stencil"

HeatSolver :: struct {
    using solver: mg.Solver,

    navmap:       cuda.GpuMat,
    field:        cuda.GpuMat,
    coverage:     cuda.GpuMat,
    kernel:       cuda.GpuMat,
    inv_sqrt:     cuda.GpuMat,
    inv_sqrt_safe: cuda.GpuMat,
    work_a:       cuda.GpuMat,
    work_b:       cuda.GpuMat,
    work_c:       cuda.GpuMat,

    inv_sqrt_cpu: cv.Mat(f32),
    kernel_cpu:   cv.Mat(f32),
    filter:       cuda.Filter,

    keep:         f32,
    rate:         f32,
    decay:        f32,
    n:            int,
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

solver_init :: proc(s: ^HeatSolver, navmap: cv.Mat(f32), rate, decay: f32, allocator := context.allocator) {
    s.rate   = rate
    s.decay  = decay
    s.keep   = 1.0 - clamp(decay, 0.0, 1.0)

    w := int(navmap.cols)
    h := int(navmap.rows)
    s.n = w * h

    kernel_init(&s.kernel_cpu, rate, decay, allocator)

    mg.solver_init(&s.solver, w, h, allocator)

    navmap_cpu: cv.Mat(f32)
    coverage_cpu: cv.Mat(f32)
    cv.realloc(&navmap_cpu, h, w, allocator)
    cv.realloc(&coverage_cpu, h, w, allocator)
    cv.realloc(&s.inv_sqrt_cpu, h, w, allocator)
    copy(navmap_cpu.data[:w*h], navmap.data[:w*h])

    if s.filter.ptr != nil {
        cuda.gpu_filter_destroy(s.filter)
    }
    s.filter = cuda.gpu_create_linear_filter(5, 5, &s.kernel_cpu, -1, -1, 0)

    s.navmap = cuda.gpu_mat_new(i32(h), i32(w), 5)
    s.field = cuda.gpu_mat_new(i32(h), i32(w), 5)
    s.coverage = cuda.gpu_mat_new(i32(h), i32(w), 5)
    s.inv_sqrt = cuda.gpu_mat_new(i32(h), i32(w), 5)
    s.work_a = cuda.gpu_mat_new(i32(h), i32(w), 5)
    s.work_b = cuda.gpu_mat_new(i32(h), i32(w), 5)
    s.work_c = cuda.gpu_mat_new(i32(h), i32(w), 5)

    navmap_g := s.navmap
    cuda.gpu_mat_upload(navmap_g, &navmap_cpu)

    cuda.gpu_filter_apply(s.filter, s.navmap, s.coverage)
    cuda.gpu_mat_convertTo(&s.coverage, &s.coverage, 5, f64(1 / max(s.keep, f32(1e-6))), 0)

    cuda.gpu_mat_threshold(&s.navmap, &s.field, 0, 1e-6, 1)
    cuda.gpu_mat_add(&s.coverage, &s.field, &s.coverage)
    cuda.gpu_mat_setTo(&s.field, 0)

    cuda.gpu_mat_download(s.coverage, &coverage_cpu)
    for i in 0..<w*h {
        s.inv_sqrt_cpu.data[i] = 0
        if navmap_cpu.data[i] == maps.WALKABLE {
            s.inv_sqrt_cpu.data[i] = 1 / math.sqrt(coverage_cpu.data[i])
        }
    }
    cuda.gpu_mat_upload(s.inv_sqrt, &s.inv_sqrt_cpu)

    inv_safe_cpu: cv.Mat(f32)
    cv.realloc(&inv_safe_cpu, h, w, allocator)
    for i in 0..<w*h {
        inv_safe_cpu.data[i] = s.inv_sqrt_cpu.data[i]
        if inv_safe_cpu.data[i] == 0 do inv_safe_cpu.data[i] = 1
    }
    s.inv_sqrt_safe = cuda.gpu_mat_new(i32(h), i32(w), 5)
    cuda.gpu_mat_upload(s.inv_sqrt_safe, &inv_safe_cpu)

    cuda.gpu_mat_setTo(&s.field, 0)

    // Build MG levels (heat-specific fine operator + generic coarsening/upload)
    cpu: [dynamic]mg.MG_Level_CPU
    count := 0
    cw := w
    ch := h
    for {
        append(&cpu, mg.MG_Level_CPU{})
        mg.mg_level_cpu_ensure(&cpu[count], cw, ch, allocator)
        count += 1
        if cw <= mg.MG_COARSEST && ch <= mg.MG_COARSEST {
            break
        }
        cw = (cw + 1) / 2
        ch = (ch + 1) / 2
    }

    mg_fill_fine(s, &cpu[0])
    for i in 0..<count - 1 {
        mg.mg_coarsen(&cpu[i], &cpu[i + 1])
    }

    mg.upload_levels(&s.solver, cpu[:])

    // alias scratch[2]=mg[0].b, scratch[3]=mg[0].x
    cuda.gpu_mat_destroy(s.mg[0].b)
    s.mg[0].b = s.scratch[2]
    cuda.gpu_mat_destroy(s.scratch[3])
    s.scratch[3] = s.mg[0].x
}

// heat-specific fine operator construction
mg_fill_fine :: proc(s: ^HeatSolver, f: ^mg.MG_Level_CPU) {
    w := f.w
    h := f.h
    for k in 0..<9 {
        for i in 0..<w * h {
            f.coef[k].data[i] = 0
        }
    }
    for i in 0..<w * h {
        f.active.data[i] = 0
    }

    for y in 0..<h {
        for x in 0..<w {
            i := x + y * w
            inv := s.inv_sqrt_cpu.data[i]
            if inv == 0 {
                f.coef[4].data[i] = 1
                f.inv_diag.data[i] = 1
                continue
            }
            f.active.data[i] = 1
            f.coef[4].data[i] = 1 - inv * inv * s.kernel_cpu.data[4]
            f.inv_diag.data[i] = 1 / f.coef[4].data[i]
            for k in 0..<9 {
                if k == 4 do continue
                nx := x + k % 3 - 1
                ny := y + k / 3 - 1
                if nx < 0 || ny < 0 || nx >= w || ny >= h do continue
                j := nx + ny * w
                f.coef[k].data[i] = -inv * s.kernel_cpu.data[k] * s.inv_sqrt_cpu.data[j]
            }
        }
    }
}

enable_graph :: mg.enable_graph

solver :: proc(navmap: cv.Mat(f32), rate, decay: f32, allocator := context.allocator) -> (s: HeatSolver, err: runtime.Allocator_Error) #optional_allocator_error {
    solver_init(&s, navmap, rate, decay, allocator)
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
            cuda.gpu_mat_upload(s.scratch[0], source)
            cuda.gpu_mat_add(&s.field, &s.scratch[0], &s.field)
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
    cuda.gpu_mat_copyTo(&s.field, &s.work_a)
    cuda.gpu_filter_apply(s.filter, s.work_a, s.field)
    cuda.gpu_mat_divide(&s.field, &s.coverage, &s.field, 1)
    cuda.gpu_mat_multiply(&s.field, &s.navmap, &s.field, 1)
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

solve_steady :: proc(s: ^HeatSolver, source: ^cv.Mat(f32), max_iter := 5000, tol := f32(1e-2)) -> int {
    src := cuda.gpu_mat_new(i32(s.h), i32(s.w), 5)
    cuda.gpu_mat_upload(src, source)
    defer cuda.gpu_mat_destroy(src)
    return solve_steady_gpu(s, src, max_iter, tol)
}

solve_steady_gpu :: proc(s: ^HeatSolver, source: cuda.GpuMat, max_iter := 5000, tol := f32(1e-2)) -> int {
    // transformed solve via generic solver
    src := source
    cuda.gpu_mat_divide(&src, &s.inv_sqrt_safe, &s.scratch[0], 1)
    cuda.gpu_mat_divide(&s.field, &s.inv_sqrt_safe, &s.scratch[1], 1)
    iters := mg.solve(&s.solver, s.scratch[0], s.scratch[1], max_iter, tol)
    cuda.gpu_mat_multiply(&s.inv_sqrt, &s.scratch[1], &s.field, 1)
    return iters
}

capture_setup :: proc(s: ^HeatSolver, source: cuda.GpuMat, stream: rawptr) {
    src := source
    cuda.gpu_mat_divide(&src, &s.inv_sqrt_safe, &s.scratch[0], 1, stream)
    cuda.gpu_mat_divide(&s.field, &s.inv_sqrt_safe, &s.scratch[1], 1, stream)
    f := &s.mg[0]
    gpumg.residual_dot(f.coef, s.scratch[1], s.scratch[0], s.scratch[2], s.scalars, 0, s.w, s.h, stream)
    mg.mg_precondition_stream(&s.solver, s.mg[:], &s.scratch[2], &s.scratch[3], stream)
    gpumg.copy_dot(s.scratch[3], s.scratch[4], s.scratch[2], s.scalars, 2, s.w, s.h, stream)
    cuda.gpu_mat_setTo(&s.control, 0, stream)
    cuda.gpu_mat_setTo(&s.iteration, 0, stream)
}

capture_finalize :: proc(s: ^HeatSolver, stream: rawptr) {
    cuda.gpu_mat_multiply(&s.inv_sqrt, &s.scratch[1], &s.field, 1, stream)
}
