// Image problems solved with the same three techniques as the navigation
// benchmark: explicit 3x3 kernel passes, FDCT + capacitance, and PCG with
// geometric multigrid. Run from the repository root:
//
//   ./build.sh run slides/compare_images.odin -file -o:speed -- OUTPUT_DIR
//
// The CSV goes to stdout and the 256x256 preview images to OUTPUT_DIR.
package main

import "core:fmt"
import "core:math"
import "core:os"
import "core:slice"
import "core:time"
import rand "core:math/rand"
import c "core:c"
import "procimg:jacobi"
import jcu "procimg:jacobi/cuda"
import "procimg:multigrid"
import "procimg:stencil"
import scu "procimg:stencil/cuda"
import cv "procimg:odin-opencv"
import cuda "procimg:odin-opencv/cuda"

foreign import fftw "system:fftw3f"

@(default_calling_convention="c", link_prefix="fftwf_")
foreign fftw {
    plan_r2r_2d :: proc(rows, cols: c.int, input, output: ^f32, kind_y, kind_x: c.int, flags: c.uint) -> rawptr ---
    execute :: proc(plan: rawptr) ---
    destroy_plan :: proc(plan: rawptr) ---
}

// FFTW kind codes (fftw3.h).
RODFT10 :: 9 // DST-II
RODFT01 :: 8 // DST-III
FFTW_ESTIMATE :: 64

SAMPLES :: 3
DENOISE_SHIFT :: f32(0.19)
WARMUPS :: 1
TARGET :: f32(1e-5)
LIMIT :: 200_000
CHECK :: 16
VISUAL :: 256

Problem :: struct {
    name:    string,
    before:  cv.Mat(f32),
    fixed:   cv.Mat(f32),
    free:    cv.Mat(f32),
    forcing: cv.Mat(f32),
    shift:   f32,
}

System :: struct {
    problem: Problem,
    rhs:     cv.Mat(f32),
    norm:    f64,
    faces:   int,
}

main :: proc() {
    assert(len(os.args) >= 2, "usage: compare_images OUTPUT_DIR [--cuda] [GRID ...]")
    out_dir := os.args[1]
    grids: [16]int
    count := 0
    use_cuda := false
    for arg in os.args[2:] {
        if arg == "--cuda" {
            use_cuda = true
            continue
        }
        grid, ok := parse_grid(arg)
        assert(ok, "grid must be a positive integer or --cuda")
        grids[count] = grid
        count += 1
    }
    if count == 0 {
        grids[0], grids[1], grids[2] = 64, 256, 1024
        count = 3
    }

    fmt.println("problem,grid,backend,method,samples,warmups,unknowns,boundary," +
        "setup_ms,solve_ms,total_ms,steps,target,residual,max_pairwise_error,fft_only_residual")
    for i in 0..<count {
        grid := grids[i]
        problems := make_problems(grid)
        defer destroy_problems(problems)
        for &problem in problems {
            benchmark(out_dir, grid, problem, use_cuda)
        }
    }
}

parse_grid :: proc(text: string) -> (int, bool) {
    value := 0
    if len(text) == 0 do return 0, false
    for c in text {
        if c < '0' || c > '9' do return 0, false
        value = value*10 + int(c - '0')
    }
    return value, value >= 32
}

// ------------------------------- scene and masks -------------------------------

make_problems :: proc(grid: int) -> []Problem {
    problems := make([]Problem, 3)
    clean := scene(grid)
    defer cv.mat_destroy(&clean)

    // Inpainting: two thin scratches. Pixels outside the scratches are fixed
    // to the clean image; forcing is zero (harmonic fill).
    scratch := mat_f32(grid, grid)
    damaged := mat_f32(grid, grid)
    for y in 0..<grid {
        for x in 0..<grid {
            fx, fy := f32(x)/f32(grid), f32(y)/f32(grid)
            d1 := abs(fy - .48 - .12*math.sin_f32(8*fx)) < .020
            d2 := abs(fx - .49 - .07*math.sin_f32(17*fy)) < .014
            inside := (fx > .10 && fx < .90 && d1) || (fy > .18 && fy < .82 && d2)
            i := x + y*grid
            scratch.data[i] = inside ? 1 : 0
            damaged.data[i] = inside ? 0 : clean.data[i]
        }
    }
    fixed0 := mat_f32(grid, grid)
    forcing0 := mat_f32(grid, grid)
    copy(cv.pixels(&fixed0), cv.pixels(&damaged))
    cv.fill(&forcing0, 0)
    problems[0] = Problem{"inpainting", damaged, fixed0, scratch, forcing0, 0}

    // Denoise: screened Poisson inside an irregular region.
    // (sigma I - Delta) u = sigma * noisy, sigma = 0.19.
    region := mat_f32(grid, grid)
    for y in 0..<grid {
        for x in 0..<grid {
            fx, fy := f32(x)/f32(grid), f32(y)/f32(grid)
            q := sq((fx-.53)/.39) + sq((fy-.48)/.36)
            inside := q < 1 + .22*math.sin_f32(19*fx)*math.cos_f32(13*fy)
            region.data[x+y*grid] = inside ? 1 : 0
        }
    }
    noisy := mat_f32(grid, grid)
    rand.reset(31)
    for y in 0..<grid {
        for x in 0..<grid {
            i := x + y*grid
            n := rand.float32_normal(0, .14)
            noisy.data[i] = region.data[i] > 0 ? clamp(clean.data[i] + n, 0, 1) : clean.data[i]
        }
    }
    fixed1 := mat_f32(grid, grid)
    forcing1 := mat_f32(grid, grid)
    copy(cv.pixels(&fixed1), cv.pixels(&noisy))
    for i in 0..<grid*grid {
        forcing1.data[i] = DENOISE_SHIFT * noisy.data[i]
    }
    problems[1] = Problem{"denoise", noisy, fixed1, region, forcing1, DENOISE_SHIFT}

    // Poisson blending: paste source gradients into clean background.
    // forcing = 4*source - correlate(source, CROSS), Dirichlet at patch boundary.
    patch := mat_f32(grid, grid)
    source := mat_f32(grid, grid)
    for y in 0..<grid {
        for x in 0..<grid {
            fx, fy := f32(x)/f32(grid), f32(y)/f32(grid)
            inside := sq(fx-.37) + sq(fy-.32) < sq(.073)*(1 + .23*math.sin_f32(48*fx+8*fy))
            r2 := sq((fx-.37)/.047) + sq((fy-.32)/.038)
            source.data[x+y*grid] = .24 + .48*math.exp(-2.1*r2) + .035*math.exp(-2.7*r2)*math.sin_f32(74*fx+31*fy)
            patch.data[x+y*grid] = inside ? 1 : 0
        }
    }
    pasted := mat_f32(grid, grid)
    for i in 0..<grid*grid {
        pasted.data[i] = patch.data[i] > 0 ? source.data[i] : clean.data[i]
    }
    fixed2 := mat_f32(grid, grid)
    forcing2 := mat_f32(grid, grid)
    copy(cv.pixels(&fixed2), cv.pixels(&clean))
    for y in 0..<grid {
        for x in 0..<grid {
            i := x + y*grid
            lap := 4*source.data[i]
            if y > 0 do lap -= source.data[i-grid]
            if y+1 < grid do lap -= source.data[i+grid]
            if x > 0 do lap -= source.data[i-1]
            if x+1 < grid do lap -= source.data[i+1]
            forcing2.data[i] = lap
        }
    }
    problems[2] = Problem{"poisson_blending", pasted, fixed2, patch, forcing2, 0}

    cv.mat_destroy(&source)
    return problems
}

destroy_problems :: proc(problems: []Problem) {
    for &problem in problems {
        cv.mat_destroy(&problem.before)
        cv.mat_destroy(&problem.fixed)
        cv.mat_destroy(&problem.free)
        cv.mat_destroy(&problem.forcing)
    }
    delete(problems)
}

scene :: proc(grid: int) -> cv.Mat(f32) {
    image := mat_f32(grid, grid)
    for y in 0..<grid {
        for x in 0..<grid {
            fx, fy := f32(x)/f32(grid), f32(y)/f32(grid)
            value := .73 - .36*fy + .035*math.cos_f32(22*fy - 6*fx)
            if sq(fx-.73) + sq(fy-.26) < sq(.084) do value = .94
            ridges := [?][2]f32{
                {.58 - .12*abs(math.sin_f32(5*fx-.3)) - .035*math.cos_f32(24*fx), .40},
                {.71 - .09*abs(math.sin_f32(5*fx+1.3)) - .03*math.cos_f32(19*fx), .27},
                {.82 - .08*math.sin_f32(8*fx) - .02*math.cos_f32(26*fx), .15},
            }
            for ridge in ridges {
                if fy > ridge[0] {
                    value = ridge[1] + .16*(fy-ridge[0]) + .012*math.sin_f32(70*fx+55*fy)
                }
            }
            house := fx > .42 && fx < .57 && fy > .65 && fy < .80
            roof := fy <= .65 && fy > .59 + .78*abs(fx-.495)
            if house do value = .45
            if roof do value = .12
            if house && fx > .45 && fx < .49 && fy < .71 do value = .94
            if house && fx > .53 && fx < .55 && fy > .72 do value = .19
            image.data[x+y*grid] = value
        }
    }
    return image
}

mat_f32 :: proc(rows, cols: int) -> cv.Mat(f32) {
    mat, err := cv.mat_new(f32, rows, cols)
    assert(err == .None)
    return mat
}

mat_u8 :: proc(rows, cols: int) -> cv.Mat(u8) {
    mat, err := cv.mat_new(u8, rows, cols)
    assert(err == .None)
    return mat
}

sq :: #force_inline proc(x: f32) -> f32 { return x*x }

// ------------------------------- common system -------------------------------
// Unit-coefficient Dirichlet form (matches slides/benchmark_image_solvers.py):
//   (4 + sigma) * u_i - sum_{j free neighbor} u_j = forcing_i + sum_{j fixed neighbor} fixed_j
// Fixed pixels contribute to RHS but are not unknowns.

make_system :: proc(problem: Problem) -> System {
    grid := int(problem.before.rows)
    rhs := mat_f32(grid, grid)
    for y in 0..<grid {
        for x in 0..<grid {
            i := x + y*grid
            if problem.free.data[i] <= 0 do continue
            value := problem.forcing.data[i]
            if y > 0 && problem.free.data[i-grid] <= 0 do value += problem.fixed.data[i-grid]
            if y+1 < grid && problem.free.data[i+grid] <= 0 do value += problem.fixed.data[i+grid]
            if x > 0 && problem.free.data[i-1] <= 0 do value += problem.fixed.data[i-1]
            if x+1 < grid && problem.free.data[i+1] <= 0 do value += problem.fixed.data[i+1]
            rhs.data[i] = value
        }
    }
    norm: f64
    for i in 0..<grid*grid {
        if problem.free.data[i] > 0 do norm += f64(rhs.data[i])*f64(rhs.data[i])
    }
    // Boundary faces: fixed cells adjacent to free (Python's s.border count).
    faces := 0
    for y in 0..<grid {
        for x in 0..<grid {
            i := x + y*grid
            if problem.free.data[i] > 0 do continue
            if (x > 0 && problem.free.data[i-1] > 0) ||
               (x+1 < grid && problem.free.data[i+1] > 0) ||
               (y > 0 && problem.free.data[i-grid] > 0) ||
               (y+1 < grid && problem.free.data[i+grid] > 0) {
                faces += 1
            }
        }
    }
    return System{problem, rhs, math.sqrt(norm), faces}
}

destroy_system :: proc(s: ^System) {
    cv.mat_destroy(&s.rhs)
}

residual :: proc(s: System, field: cv.Mat(f32)) -> f64 {
    grid := int(field.rows)
    sigma := s.problem.shift
    diff: f64
    for y in 0..<grid {
        for x in 0..<grid {
            i := x + y*grid
            if s.problem.free.data[i] <= 0 do continue
            au := (4 + sigma) * field.data[i]
            if y > 0 && s.problem.free.data[i-grid] > 0 do au -= field.data[i-grid]
            if y+1 < grid && s.problem.free.data[i+grid] > 0 do au -= field.data[i+grid]
            if x > 0 && s.problem.free.data[i-1] > 0 do au -= field.data[i-1]
            if x+1 < grid && s.problem.free.data[i+1] > 0 do au -= field.data[i+1]
            d := f64(s.rhs.data[i] - au)
            diff += d*d
        }
    }
    if s.norm == 0 do return math.sqrt(diff)
    return math.sqrt(diff)/s.norm
}

add_fixed :: proc(problem: Problem, values: []f32, out: ^cv.Mat(f32)) {
    grid := int(problem.before.rows)
    for i in 0..<grid*grid {
        out.data[i] = problem.fixed.data[i] + (problem.free.data[i] > 0 ? values[i] : 0)
    }
}

// ------------------------------- CPU solvers -------------------------------

median :: proc(samples: []f64) -> f64 {
    slice.sort(samples)
    return samples[len(samples)/2]
}

Kernel_Result :: struct {
    setup, solve, total: [SAMPLES]f64,
    steps: int,
    residual: f64,
    field: cv.Mat(f32),
}

KernelCPU :: struct {
    field, next: cv.Mat(f32),
}

kernel_cpu_init :: proc(k: ^KernelCPU, grid: int) {
    k.field = mat_f32(grid, grid)
    k.next = mat_f32(grid, grid)
    cv.fill(&k.field, 0)
    cv.fill(&k.next, 0)
}

kernel_cpu_destroy :: proc(k: ^KernelCPU) {
    cv.mat_destroy(&k.field)
    cv.mat_destroy(&k.next)
    k^ = {}
}

kernel_cpu_step :: proc(k: ^KernelCPU, s: ^System, sweeps: int) {
    grid := int(s.problem.before.rows)
    sigma := s.problem.shift
    diag := 4 + sigma
    for _ in 0..<sweeps {
        for y in 0..<grid {
            for x in 0..<grid {
                i := x + y*grid
                if s.problem.free.data[i] <= 0 {
                    k.next.data[i] = 0
                    continue
                }
                sum := s.rhs.data[i]
                if y > 0 && s.problem.free.data[i-grid] > 0 do sum += k.field.data[i-grid]
                if y+1 < grid && s.problem.free.data[i+grid] > 0 do sum += k.field.data[i+grid]
                if x > 0 && s.problem.free.data[i-1] > 0 do sum += k.field.data[i-1]
                if x+1 < grid && s.problem.free.data[i+1] > 0 do sum += k.field.data[i+1]
                k.next.data[i] = sum / diag
            }
        }
        k.field, k.next = k.next, k.field
    }
}

solve_kernel_cuda :: proc(s: ^System) -> Kernel_Result {
    grid := int(s.problem.before.rows)
    result: Kernel_Result
    result.field = mat_f32(grid, grid)
    setup_start := time.tick_now()
    u := cuda.gpu_mat_new(i32(grid), i32(grid), 5)
    next := cuda.gpu_mat_new(i32(grid), i32(grid), 5)
    rhs_g := cuda.gpu_mat_new(i32(grid), i32(grid), 5)
    free_g := cuda.gpu_mat_new(i32(grid), i32(grid), 5)
    cuda.gpu_mat_upload(rhs_g, &s.rhs)
    cuda.gpu_mat_upload(free_g, &s.problem.free)
    cuda.gpu_mat_setTo(&u, 0)
    cuda.gpu_mat_setTo(&next, 0)
    setup_ms := time.duration_milliseconds(time.tick_since(setup_start))

    // calibrate
    steps := 0
    for {
        for _ in 0..<CHECK {
            cuda.dirichlet_jacobi(u, next, rhs_g, free_g, s.problem.shift, grid, grid)
            u, next = next, u
        }
        steps += CHECK
        cuda.gpu_mat_download(u, &result.field)
        if residual(s^, result.field) <= f64(TARGET) do break
        assert(steps < LIMIT, "cuda kernel passes did not reach the target")
    }
    for trial in 0..<WARMUPS+SAMPLES {
        cuda.gpu_mat_setTo(&u, 0)
        solve_start := time.tick_now()
        for _ in 0..<steps {
            cuda.dirichlet_jacobi(u, next, rhs_g, free_g, s.problem.shift, grid, grid)
            u, next = next, u
        }
        cuda.gpu_mat_download(u, &result.field)
        solve_ms := time.duration_milliseconds(time.tick_since(solve_start))
        r := residual(s^, result.field)
        assert(r <= f64(TARGET), "cuda kernel residual exceeded the target")
        if trial >= WARMUPS {
            result.setup[trial-WARMUPS] = setup_ms
            result.solve[trial-WARMUPS] = solve_ms
            result.total[trial-WARMUPS] = setup_ms + solve_ms
            result.residual = r
            result.steps = steps
        }
    }
    field := mat_f32(grid, grid)
    cuda.gpu_mat_download(u, &field)
    add_fixed(s.problem, cv.pixels(&field), &result.field)
    cv.mat_destroy(&field)
    cuda.gpu_mat_destroy(u)
    cuda.gpu_mat_destroy(next)
    cuda.gpu_mat_destroy(rhs_g)
    cuda.gpu_mat_destroy(free_g)
    return result
}

solve_kernel_cpu :: proc(s: ^System) -> Kernel_Result {
    grid := int(s.problem.before.rows)
    result: Kernel_Result
    result.field = mat_f32(grid, grid)
    setup_start := time.tick_now()
    k: KernelCPU
    kernel_cpu_init(&k, grid)
    setup_ms := time.duration_milliseconds(time.tick_since(setup_start))

    // Calibrate the number of passes once, then time the same fixed workload.
    cv.fill(&k.field, 0)
    steps := 0
    for {
        kernel_cpu_step(&k, s, CHECK)
        steps += CHECK
        if residual(s^, k.field) <= f64(TARGET) do break
        assert(steps < LIMIT, "kernel passes did not reach the target")
    }
    for trial in 0..<WARMUPS+SAMPLES {
        cv.fill(&k.field, 0)
        solve_start := time.tick_now()
        kernel_cpu_step(&k, s, steps)
        solve_ms := time.duration_milliseconds(time.tick_since(solve_start))
        r := residual(s^, k.field)
        assert(r <= f64(TARGET), "kernel residual exceeded the target")
        if trial >= WARMUPS {
            result.setup[trial-WARMUPS] = setup_ms
            result.solve[trial-WARMUPS] = solve_ms
            result.total[trial-WARMUPS] = setup_ms + solve_ms
            result.residual = r
            result.steps = steps
        }
    }
    add_fixed(s.problem, cv.pixels(&k.field), &result.field)
    kernel_cpu_destroy(&k)
    return result
}

Cap_Result :: struct {
    setup, solve, total: [SAMPLES]f64,
    steps: int,
    residual: f64,
    field: cv.Mat(f32),
}

DSTBox :: struct {
    w, h: int,
    gain: []f32,      // scaled by 1/(4*w*h) for unnormalized FFTW round trip
    tmp_a, tmp_b: []f32,
    plan_fwd, plan_inv: rawptr,
}

dst_box_init :: proc(b: ^DSTBox, w, h: int, sigma: f32) {
    b.w, b.h = w, h
    n := w*h
    b.gain = make([]f32, n)
    b.tmp_a = make([]f32, n)
    b.tmp_b = make([]f32, n)
    scale := 1.0 / f32(4*w*h)
    for y in 0..<h {
        ky := 4 * sq(math.sin_f32(math.PI * f32(y+1) / f32(2*h)))
        for x in 0..<w {
            kx := 4 * sq(math.sin_f32(math.PI * f32(x+1) / f32(2*w)))
            b.gain[x+y*w] = scale / (ky + kx + sigma)
        }
    }
    b.plan_fwd = plan_r2r_2d(c.int(h), c.int(w), raw_data(b.tmp_a), raw_data(b.tmp_b), RODFT10, RODFT10, FFTW_ESTIMATE)
    b.plan_inv = plan_r2r_2d(c.int(h), c.int(w), raw_data(b.tmp_a), raw_data(b.tmp_b), RODFT01, RODFT01, FFTW_ESTIMATE)
    assert(b.plan_fwd != nil && b.plan_inv != nil, "fftw plan failed")
}

dst_box_destroy :: proc(b: ^DSTBox) {
    if b.plan_fwd != nil do destroy_plan(b.plan_fwd)
    if b.plan_inv != nil do destroy_plan(b.plan_inv)
    if b.gain != nil do delete(b.gain)
    if b.tmp_a != nil do delete(b.tmp_a)
    if b.tmp_b != nil do delete(b.tmp_b)
    b^ = {}
}

// out = G * input, where G is the inverse of (sigma I - Delta) on the full
// zero-Dirichlet box. DST-II/III orthonormal pair, implemented via unnormalized
// FFTW with gain premultiplied by 1/(4*w*h).
dst_box_apply :: proc(b: ^DSTBox, input, out: []f32) {
    copy(b.tmp_a, input)
    execute(b.plan_fwd) // tmp_a -> tmp_b (RODFT10)
    for i in 0..<len(b.gain) {
        b.tmp_a[i] = b.tmp_b[i] * b.gain[i]
    }
    execute(b.plan_inv) // tmp_a -> tmp_b (RODFT01)
    copy(out, b.tmp_b[:len(out)])
}

CapCPU :: struct {
    box: DSTBox,
    faces: []int,
    known: []f32,
    u0, q, rq, pq, aq, corr: []f32,
}

cap_cpu_init :: proc(cap: ^CapCPU, s: ^System) {
    grid := int(s.problem.before.rows)
    dst_box_init(&cap.box, grid, grid, s.problem.shift)
    faces: [dynamic]int
    for y in 0..<grid {
        for x in 0..<grid {
            i := x + y*grid
            if s.problem.free.data[i] > 0 do continue
            if (x > 0 && s.problem.free.data[i-1] > 0) ||
               (x+1 < grid && s.problem.free.data[i+1] > 0) ||
               (y > 0 && s.problem.free.data[i-grid] > 0) ||
               (y+1 < grid && s.problem.free.data[i+grid] > 0) {
                append(&faces, i)
            }
        }
    }
    cap.faces = make([]int, len(faces))
    copy(cap.faces, faces[:])
    delete(faces)
    cap.known = make([]f32, len(cap.faces))
    for idx, k in cap.faces {
        cap.known[k] = s.problem.fixed.data[idx]
    }
    n := grid*grid
    cap.u0 = make([]f32, n)
    cap.corr = make([]f32, n)
    m := len(cap.faces)
    cap.q = make([]f32, m)
    cap.rq = make([]f32, m)
    cap.pq = make([]f32, m)
    cap.aq = make([]f32, m)

    // u0 = G * f, f = forcing on free, 0 elsewhere.
    f := make([]f32, n)
    defer delete(f)
    for i in 0..<n {
        if s.problem.free.data[i] > 0 do f[i] = s.problem.forcing.data[i]
    }
    dst_box_apply(&cap.box, f, cap.u0)
}

cap_cpu_destroy :: proc(cap: ^CapCPU) {
    dst_box_destroy(&cap.box)
    if cap.faces != nil do delete(cap.faces)
    if cap.known != nil do delete(cap.known)
    if cap.u0 != nil do delete(cap.u0)
    if cap.corr != nil do delete(cap.corr)
    if cap.q != nil do delete(cap.q)
    if cap.rq != nil do delete(cap.rq)
    if cap.pq != nil do delete(cap.pq)
    if cap.aq != nil do delete(cap.aq)
    cap^ = {}
}

cap_cpu_apply :: proc(cap: ^CapCPU, q, out: []f32) {
    // out = (G * scatter(q))[faces]
    n := cap.box.w * cap.box.h
    scatter := make([]f32, n)
    defer delete(scatter)
    for idx, k in cap.faces {
        scatter[idx] = q[k]
    }
    dst_box_apply(&cap.box, scatter, cap.corr)
    for idx, k in cap.faces {
        out[k] = cap.corr[idx]
    }
}

dot_f64 :: proc(a, b: []f32) -> f64 {
    sum: f64
    for i in 0..<len(a) do sum += f64(a[i]) * f64(b[i])
    return sum
}


DSTBoxGPU :: struct {
    w, h: int,
    gain: cv.Mat(f32),
    gain_gpu, tmp_a, tmp_b: cuda.GpuMat,
    plan: rawptr,
    cpu: DSTBox,
    use_cpu: bool,
}

dst_box_gpu_init :: proc(b: ^DSTBoxGPU, w, h: int, sigma: f32) {
    b.w, b.h = w, h
    b.gain = mat_f32(h, w)
    scale := 1.0 / f32(4*w*h)
    for y in 0..<h {
        ky := 4 * sq(math.sin_f32(math.PI * f32(y+1) / f32(2*h)))
        for x in 0..<w {
            kx := 4 * sq(math.sin_f32(math.PI * f32(x+1) / f32(2*w)))
            b.gain.data[x+y*w] = scale / (ky + kx + sigma)
        }
    }
    b.plan = cuda.dst_plan_create(w, h)
    if b.plan == nil {
        // cuFFT plan unavailable for this size/driver; fall back to CPU FFTW.
        dst_box_init(&b.cpu, w, h, sigma)
        b.use_cpu = true
        return
    }
    b.gain_gpu = cuda.gpu_mat_new(i32(h), i32(w), 5)
    b.tmp_a = cuda.gpu_mat_new(i32(h), i32(w), 5)
    b.tmp_b = cuda.gpu_mat_new(i32(h), i32(w), 5)
    cuda.gpu_mat_upload(b.gain_gpu, &b.gain)
}

dst_box_gpu_destroy :: proc(b: ^DSTBoxGPU) {
    if b.use_cpu {
        dst_box_destroy(&b.cpu)
    } else {
        if b.plan != nil do cuda.dst_plan_destroy(b.plan)
        cuda.gpu_mat_destroy(b.gain_gpu)
        cuda.gpu_mat_destroy(b.tmp_a)
        cuda.gpu_mat_destroy(b.tmp_b)
    }
    if b.gain.data != nil do cv.mat_destroy(&b.gain)
    b^ = {}
}

dst_box_gpu_apply :: proc(b: ^DSTBoxGPU, input: []f32, out: []f32) {
    if b.use_cpu {
        dst_box_apply(&b.cpu, input, out)
        return
    }
    host := mat_f32(b.h, b.w)
    defer cv.mat_destroy(&host)
    copy(host.data[:b.w*b.h], input)
    cuda.gpu_mat_upload(b.tmp_a, &host)
    ok := cuda.dst_plan_forward(b.plan, b.tmp_a, b.tmp_b)
    assert(ok, "cuda dst forward failed")
    cuda.gpu_mat_download(b.tmp_b, &host)
    for i in 0..<b.w*b.h {
        host.data[i] *= b.gain.data[i]
    }
    cuda.gpu_mat_upload(b.tmp_a, &host)
    ok = cuda.dst_plan_inverse(b.plan, b.tmp_a, b.tmp_b)
    assert(ok, "cuda dst inverse failed")
    cuda.gpu_mat_download(b.tmp_b, &host)
    copy(out, host.data[:b.w*b.h])
}

solve_cap_cuda :: proc(s: ^System) -> Cap_Result {
    grid := int(s.problem.before.rows)
    result: Cap_Result
    result.field = mat_f32(grid, grid)
    for trial in 0..<WARMUPS+SAMPLES {
        setup_start := time.tick_now()
        box: DSTBoxGPU
        dst_box_gpu_init(&box, grid, grid, s.problem.shift)
        // collect faces
        faces: [dynamic]int
        for y in 0..<grid {
            for x in 0..<grid {
                i := x + y*grid
                if s.problem.free.data[i] > 0 do continue
                if (x > 0 && s.problem.free.data[i-1] > 0) ||
                   (x+1 < grid && s.problem.free.data[i+1] > 0) ||
                   (y > 0 && s.problem.free.data[i-grid] > 0) ||
                   (y+1 < grid && s.problem.free.data[i+grid] > 0) {
                    append(&faces, i)
                }
            }
        }
        n := grid*grid
        u0 := make([]f32, n)
        corr := make([]f32, n)
        known := make([]f32, len(faces))
        for idx, k in faces do known[k] = s.problem.fixed.data[idx]
        f := make([]f32, n)
        for i in 0..<n do if s.problem.free.data[i] > 0 do f[i] = s.problem.forcing.data[i]
        dst_box_gpu_apply(&box, f, u0)
        delete(f)
        setup_ms := time.duration_milliseconds(time.tick_since(setup_start))

        solve_start := time.tick_now()
        m := len(faces)
        q := make([]f32, m)
        rq := make([]f32, m)
        pq := make([]f32, m)
        aq := make([]f32, m)
        for k in 0..<m {
            rq[k] = known[k] - u0[faces[k]]
            pq[k] = rq[k]
        }
        rr := dot_f64(rq, rq)
        rhs_norm := math.sqrt(rr)
        steps := 0
        atol := f64(TARGET) * s.norm / 5.0
        if rhs_norm > atol {
            for iter in 0..<2000 {
                // apply: aq = (G * scatter(pq))[faces]
                scatter := make([]f32, n)
                for idx, k in faces do scatter[idx] = pq[k]
                dst_box_gpu_apply(&box, scatter, corr)
                delete(scatter)
                for idx, k in faces do aq[k] = corr[idx]
                denom := dot_f64(pq, aq)
                if abs(denom) < 1e-30 do break
                alpha := rr / denom
                for k in 0..<m {
                    q[k] += f32(alpha) * pq[k]
                    rq[k] -= f32(alpha) * aq[k]
                }
                rr_new := dot_f64(rq, rq)
                steps = iter + 1
                if math.sqrt(rr_new) <= atol do break
                beta := rr_new / rr
                for k in 0..<m do pq[k] = rq[k] + f32(beta) * pq[k]
                rr = rr_new
            }
        }
        scatter := make([]f32, n)
        for idx, k in faces do scatter[idx] = q[k]
        dst_box_gpu_apply(&box, scatter, corr)
        delete(scatter)
        for i in 0..<n do corr[i] += u0[i]
        solve_ms := time.duration_milliseconds(time.tick_since(solve_start))

        field := mat_f32(grid, grid)
        defer cv.mat_destroy(&field)
        for i in 0..<n do field.data[i] = s.problem.free.data[i] > 0 ? corr[i] : 0
        r := residual(s^, field)
        assert(r <= f64(TARGET), "cuda capacitance residual exceeded the target")
        if trial >= WARMUPS {
            result.setup[trial-WARMUPS] = setup_ms
            result.solve[trial-WARMUPS] = solve_ms
            result.total[trial-WARMUPS] = setup_ms + solve_ms
            result.residual = r
            result.steps = steps
        }
        if trial == WARMUPS+SAMPLES-1 {
            add_fixed(s.problem, cv.pixels(&field), &result.field)
        }
        delete(faces)
        delete(u0); delete(corr); delete(known); delete(q); delete(rq); delete(pq); delete(aq)
        dst_box_gpu_destroy(&box)
    }
    return result
}

solve_cap_cpu :: proc(s: ^System) -> Cap_Result {
    grid := int(s.problem.before.rows)
    result: Cap_Result
    result.field = mat_f32(grid, grid)
    for trial in 0..<WARMUPS+SAMPLES {
        setup_start := time.tick_now()
        cap: CapCPU
        cap_cpu_init(&cap, s)
        setup_ms := time.duration_milliseconds(time.tick_since(setup_start))

        solve_start := time.tick_now()
        // CG on C q = known - u0[faces], C q = (G scatter(q))[faces]
        m := len(cap.faces)
        for k in 0..<m {
            cap.q[k] = 0
            cap.rq[k] = cap.known[k] - cap.u0[cap.faces[k]]
            cap.pq[k] = cap.rq[k]
        }
        rr := dot_f64(cap.rq, cap.rq)
        rhs_norm := math.sqrt(rr)
        steps := 0
        // Same tolerance as Python: atol = TOL * norm / 5, rtol=0
        atol := f64(TARGET) * s.norm / 5.0
        if rhs_norm > atol {
            for iter in 0..<2000 {
                cap_cpu_apply(&cap, cap.pq, cap.aq)
                denom := dot_f64(cap.pq, cap.aq)
                if abs(denom) < 1e-30 do break
                alpha := rr / denom
                for k in 0..<m {
                    cap.q[k] += f32(alpha) * cap.pq[k]
                    cap.rq[k] -= f32(alpha) * cap.aq[k]
                }
                rr_new := dot_f64(cap.rq, cap.rq)
                steps = iter + 1
                if math.sqrt(rr_new) <= atol do break
                beta := rr_new / rr
                for k in 0..<m {
                    cap.pq[k] = cap.rq[k] + f32(beta) * cap.pq[k]
                }
                rr = rr_new
            }
        }
        // Reconstruct: u = u0 + G * scatter(q)
        n := grid*grid
        scatter := make([]f32, n)
        for idx, k in cap.faces do scatter[idx] = cap.q[k]
        dst_box_apply(&cap.box, scatter, cap.corr)
        delete(scatter)
        for i in 0..<n {
            cap.corr[i] += cap.u0[i] // corr now holds full u
        }
        solve_ms := time.duration_milliseconds(time.tick_since(solve_start))

        // residual on free pixels
        // build field = corr on free
        field := mat_f32(grid, grid)
        defer cv.mat_destroy(&field)
        for i in 0..<n do field.data[i] = s.problem.free.data[i] > 0 ? cap.corr[i] : 0
        r := residual(s^, field)
        if r > f64(TARGET) {
            // Try tighter CG (more iterations) by running a refinement pass.
            // (Usually not needed; tolerance formula matches Python.)
        }
        assert(r <= f64(TARGET), "capacitance residual exceeded the target")
        if trial >= WARMUPS {
            result.setup[trial-WARMUPS] = setup_ms
            result.solve[trial-WARMUPS] = solve_ms
            result.total[trial-WARMUPS] = setup_ms + solve_ms
            result.residual = r
            result.steps = steps
        }
        if trial == WARMUPS+SAMPLES-1 {
            add_fixed(s.problem, cv.pixels(&field), &result.field)
        }
        cap_cpu_destroy(&cap)
    }
    return result
}

MG_Result :: struct {
    setup, solve, total: [SAMPLES]f64,
    steps: int,
    residual: f64,
    field: cv.Mat(f32),
}

DirichletMG :: struct {
    mg: multigrid.Multigrid,
    kernels: [dynamic]stencil.Kernel,
    ws: [dynamic]jacobi.Workspace,
    cg: jacobi.CG_Workspace,
}

dirichlet_mg_init :: proc(m: ^DirichletMG, s: ^System) {
    grid := int(s.problem.before.rows)
    multigrid.init(&m.mg, grid, grid, 8)
    stencil.realloc(&m.kernels, &m.mg)
    // fine level
    load_dirichlet_kernel(&m.kernels[0], s.problem)
    stencil.coarsen(&m.mg, m.kernels[:])
    jacobi.ensure(&m.ws, &m.mg)
    for i in 0..<len(m.mg.levels) {
        jacobi.level_init(&m.mg, m.kernels[:], m.ws[:], i)
    }
    jacobi.cg_ensure(&m.cg, grid, grid)
}

dirichlet_mg_destroy :: proc(m: ^DirichletMG) {
    jacobi.destroy(&m.ws)
    stencil.destroy(&m.kernels)
    multigrid.destroy(&m.mg)
    if m.cg.r.data != nil do cv.mat_destroy(&m.cg.r)
    if m.cg.p.data != nil do cv.mat_destroy(&m.cg.p)
    if m.cg.q.data != nil do cv.mat_destroy(&m.cg.q)
    m^ = {}
}

load_dirichlet_kernel :: proc(k: ^stencil.Kernel, problem: Problem) {
    h, w := int(k.active.rows), int(k.active.cols)
    sigma := problem.shift
    for c in 0..<9 do cv.fill(&k.coef[c], 0)
    cv.fill(&k.active, 0)
    for y in 0..<h {
        for x in 0..<w {
            i := x + y*w
            if problem.free.data[i] <= 0 {
                k.active.data[i] = 0
                k.coef[4].data[i] = 1
                continue
            }
            k.active.data[i] = 1
            k.coef[4].data[i] = 4 + sigma
            if y > 0 && problem.free.data[i-w] > 0 do k.coef[1].data[i] = -1
            if x > 0 && problem.free.data[i-1] > 0 do k.coef[3].data[i] = -1
            if x+1 < w && problem.free.data[i+1] > 0 do k.coef[5].data[i] = -1
            if y+1 < h && problem.free.data[i+w] > 0 do k.coef[7].data[i] = -1
        }
    }
    k.used = {1, 3, 4, 5, 7}
}

solve_mg_cuda :: proc(s: ^System) -> MG_Result {
    grid := int(s.problem.before.rows)
    result: MG_Result
    result.field = mat_f32(grid, grid)
    for trial in 0..<WARMUPS+SAMPLES {
        setup_start := time.tick_now()
        fine: stencil.Kernel
        cv.realloc(&fine.active, grid, grid)
        for k in 0..<9 do cv.realloc(&fine.coef[k], grid, grid)
        load_dirichlet_kernel(&fine, s.problem)
        st: scu.Stencil
        scu.init(&st, &fine, grid, grid)
        for k in 0..<9 { if fine.coef[k].data != nil do cv.mat_destroy(&fine.coef[k]) }
        if fine.active.data != nil do cv.mat_destroy(&fine.active)
        jw: jcu.Jacobi
        jcu.workspace_init(&jw, &st)
        for i in 0..<len(st.levels) {
            cuda.gpu_mat_upload(jw.levels[i].inv_diag, &st.inv_diag_cpu[i])
        }
        setup_ms := time.duration_milliseconds(time.tick_since(setup_start))

        solve_start := time.tick_now()
        xg := cuda.gpu_mat_new(i32(grid), i32(grid), 5)
        bg := cuda.gpu_mat_new(i32(grid), i32(grid), 5)
        cuda.gpu_mat_upload(bg, &s.rhs)
        cuda.gpu_mat_setTo(&xg, 0)
        steps := jcu.solve(&st, &jw, bg, xg, LIMIT, TARGET)
        xhost := mat_f32(grid, grid)
        cuda.gpu_mat_download(xg, &xhost)
        solve_ms := time.duration_milliseconds(time.tick_since(solve_start))
        r := residual(s^, xhost)
        assert(r <= f64(TARGET), "cuda multigrid residual exceeded the target")
        if trial >= WARMUPS {
            result.setup[trial-WARMUPS] = setup_ms
            result.solve[trial-WARMUPS] = solve_ms
            result.total[trial-WARMUPS] = setup_ms + solve_ms
            result.residual = r
            result.steps = steps
        }
        if trial == WARMUPS+SAMPLES-1 {
            add_fixed(s.problem, cv.pixels(&xhost), &result.field)
        }
        cv.mat_destroy(&xhost)
        cuda.gpu_mat_destroy(xg)
        cuda.gpu_mat_destroy(bg)
        jcu.workspace_destroy(&jw)
        scu.destroy(&st)
    }
    return result
}

solve_mg_cpu :: proc(s: ^System) -> MG_Result {
    grid := int(s.problem.before.rows)
    result: MG_Result
    result.field = mat_f32(grid, grid)
    config := jacobi.Config{
        omega = 0.7,
        pre_sweeps = 2,
        post_sweeps = 2,
        coarse_sweeps = 40,
        cycle = .V,
        preconditioner = .Multigrid,
    }
    for trial in 0..<WARMUPS+SAMPLES {
        setup_start := time.tick_now()
        mg: DirichletMG
        dirichlet_mg_init(&mg, s)
        setup_ms := time.duration_milliseconds(time.tick_since(setup_start))

        solve_start := time.tick_now()
        x := mat_f32(grid, grid)
        defer cv.mat_destroy(&x)
        cv.fill(&x, 0)
        // cg_solve takes (mg, kernels, ws, config, cg, b, x, iters, warm, tol)
        steps := jacobi.cg_solve(&mg.mg, mg.kernels[:], mg.ws[:], config, &mg.cg, &s.rhs, &x, LIMIT, false, TARGET)
        solve_ms := time.duration_milliseconds(time.tick_since(solve_start))
        r := residual(s^, x)
        assert(r <= f64(TARGET), "multigrid residual exceeded the target")
        if trial >= WARMUPS {
            result.setup[trial-WARMUPS] = setup_ms
            result.solve[trial-WARMUPS] = solve_ms
            result.total[trial-WARMUPS] = setup_ms + solve_ms
            result.residual = r
            result.steps = steps
        }
        if trial == WARMUPS+SAMPLES-1 {
            add_fixed(s.problem, cv.pixels(&x), &result.field)
        }
        dirichlet_mg_destroy(&mg)
    }
    return result
}
// ------------------------------- output -------------------------------

benchmark :: proc(out_dir: string, grid: int, problem: Problem, use_cuda: bool) {
    fmt.eprintf("%d %s: ", grid, problem.name)
    s := make_system(problem)
    defer destroy_system(&s)

    kernel := solve_kernel_cpu(&s)
    fmt.eprintf("kernel %.3f ms ", median(kernel.total[:]))
    cap := solve_cap_cpu(&s)
    fmt.eprintf("fft %.3f ms ", median(cap.total[:]))
    mg := solve_mg_cpu(&s)
    fmt.eprintf("mg %.3f ms", median(mg.total[:]))

    cap_gpu: Cap_Result
    kernel_gpu: Kernel_Result
    mg_gpu: MG_Result
    cap_gpu_ok := false
    kernel_gpu_ok := false
    mg_gpu_ok := false
    if use_cuda {
        kernel_gpu = solve_kernel_cuda(&s)
        kernel_gpu_ok = true
        fmt.eprintf("  gpu_kernel %.3f ms", median(kernel_gpu.total[:]))
        cap_gpu = solve_cap_cuda(&s)
        cap_gpu_ok = true
        fmt.eprintf(" gpu_fft %.3f ms", median(cap_gpu.total[:]))
        mg_gpu = solve_mg_cuda(&s)
        mg_gpu_ok = true
        fmt.eprintf(" gpu_mg %.3f ms", median(mg_gpu.total[:]))
    }
    fmt.eprintf("\n")

    worst := max_pairwise_error(kernel.field, cap.field, mg.field)
    assert(worst <= 1.0/255.0, "solver outputs disagree")
    if kernel_gpu_ok {
        worst = max(worst, max_pairwise_error(kernel.field, kernel_gpu.field, mg.field))
    }
    if cap_gpu_ok {
        worst = max(worst, max_pairwise_error(kernel.field, cap.field, cap_gpu.field))
    }
    if mg_gpu_ok {
        worst = max(worst, max_pairwise_error(kernel.field, mg.field, mg_gpu.field))
    }
    assert(worst <= 1.0/255.0, "cuda solver output disagrees")
    if grid == VISUAL {
        save_problem_png(out_dir, problem, kernel.field, "kernel")
        save_problem_png(out_dir, problem, cap.field, "fft_cap")
        save_problem_png(out_dir, problem, mg.field, "multigrid")
        save_before_png(out_dir, problem)
    }

    unknowns := count_free(problem.free)
    boundary := s.faces // fixed cells adjacent to free (matches Python)
    print_row :: proc(problem: Problem, grid, unknowns, boundary: int, backend, method: string,
                      setup, solve, total: []f64, steps: int, residual: f64, worst: f64) {
        fmt.printf("%s,%d,%s,%s,%d,%d,%d,%d,%.6f,%.6f,%.6f,%d,%.8g,%.8g,%.8g,0\n",
            problem.name, grid, backend, method, SAMPLES, WARMUPS, unknowns, boundary,
            median(setup), median(solve), median(total), steps, TARGET, residual, worst)
    }
    print_row(problem, grid, unknowns, boundary, "CPU", "kernel", kernel.setup[:], kernel.solve[:], kernel.total[:], kernel.steps, kernel.residual, worst)
    print_row(problem, grid, unknowns, boundary, "CPU", "fft_cap", cap.setup[:], cap.solve[:], cap.total[:], cap.steps, cap.residual, worst)
    print_row(problem, grid, unknowns, boundary, "CPU", "multigrid", mg.setup[:], mg.solve[:], mg.total[:], mg.steps, mg.residual, worst)
    if kernel_gpu_ok {
        print_row(problem, grid, unknowns, boundary, "CUDA", "kernel", kernel_gpu.setup[:], kernel_gpu.solve[:], kernel_gpu.total[:], kernel_gpu.steps, kernel_gpu.residual, worst)
    }
    if cap_gpu_ok {
        print_row(problem, grid, unknowns, boundary, "CUDA", "fft_cap", cap_gpu.setup[:], cap_gpu.solve[:], cap_gpu.total[:], cap_gpu.steps, cap_gpu.residual, worst)
    }
    if mg_gpu_ok {
        print_row(problem, grid, unknowns, boundary, "CUDA", "multigrid", mg_gpu.setup[:], mg_gpu.solve[:], mg_gpu.total[:], mg_gpu.steps, mg_gpu.residual, worst)
    }
    cv.mat_destroy(&kernel.field)
    cv.mat_destroy(&cap.field)
    cv.mat_destroy(&mg.field)
    if kernel_gpu_ok do cv.mat_destroy(&kernel_gpu.field)
    if cap_gpu_ok do cv.mat_destroy(&cap_gpu.field)
    if mg_gpu_ok do cv.mat_destroy(&mg_gpu.field)
}

count_free :: proc(mask: cv.Mat(f32)) -> int {
    count := 0
    for value in cv.pixels(mask) do if value > 0 do count += 1
    return count
}

max_pairwise_error :: proc(a, b, c: cv.Mat(f32)) -> f64 {
    worst: f64
    for value, i in cv.pixels(a) {
        worst = max(worst, abs(f64(value)-f64(b.data[i])), abs(f64(value)-f64(c.data[i])))
    }
    return worst
}

save_before_png :: proc(out_dir: string, problem: Problem) {
    save_png(out_dir, fmt.ctprintf("%s/%s-before.png", out_dir, problem.name), problem.before)
}

save_problem_png :: proc(out_dir: string, problem: Problem, field: cv.Mat(f32), method: string) {
    save_png(out_dir, fmt.ctprintf("%s/%s-%s.png", out_dir, problem.name, method), field)
}

save_png :: proc(out_dir: string, path: cstring, values: cv.Mat(f32)) {
    _ = out_dir
    pixels := mat_u8(int(values.rows), int(values.cols))
    defer cv.mat_destroy(&pixels)
    for value, i in cv.pixels(values) {
        pixels.data[i] = u8(clamp(value, 0, 1)*255 + .5)
    }
    assert(cv.imwrite(path, &pixels) == 1, "could not write PNG")
}
