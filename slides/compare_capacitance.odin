// source cuda_env.sh
// ./build.sh run slides/compare_capacitance.odin -file -o:speed > slides/demos/fdct_capacitance_comparison.csv
package main

import "core:fmt"
import "core:math"
import "core:slice"
import "core:time"
import heat "procimg:fields/heat"
import heat_cuda "procimg:fields/cuda/heat"
import "procimg:maps"
import cv "procimg:odin-opencv"
import cuda "procimg:odin-opencv/cuda"
import "procimg:stencil"

TRIALS :: 3
WARMUP :: 1
RATE :: f32(0.8)
DECAY :: f32(1e-4)

main :: proc() {
    fmt.println("method,backend,grid,faces,samples,warmups,setup_ms,solve_ms,total_ms,residual,iterations,difference_vs_dense,difference_vs_cpu")
    compare(64, true)
    compare(256, false)
    compare(1024, false)
}

compare :: proc(grid: int, with_dense: bool) {
    navmap, goal, au, result: cv.Mat(f32)
    ws: maps.Automata_Workspace
    maps.generate(&navmap, {grid, grid}, 42, &ws, .CAVERNS)
    cv.realloc(&goal, grid, grid)
    cv.realloc(&au, grid, grid)
    cv.realloc(&result, grid, grid)
    cv.fill(&goal, 0)
    targets := [?][2]f32{{0.78, 0.28}, {0.76, 0.68}, {0.50, 0.20}}
    for xy in targets {
        x, y := int(xy[0]*f32(grid)), int(xy[1]*f32(grid))
        best, at := max(int), -1
        for v, i in cv.pixels(navmap) {
            if v <= 0 || goal.data[i] > 0 do continue
            dx, dy := i%grid-x, i/grid-y
            d := dx*dx+dy*dy
            if d < best do best, at = d, i
        }
        assert(at >= 0)
        goal.data[at] = 1
    }
    reference := make([]f32, grid*grid)
    defer delete(reference)
    cpu_pcg := make([]f32, grid*grid)
    defer delete(cpu_pcg)
    a: stencil.Kernel
    a.used = {1, 3, 4, 5, 7}
    cv.realloc(&a.active, grid, grid)
    for k in a.used do cv.realloc(&a.coef[k], grid, grid)
    stencil.load_weighted(&a, cv.pixels(navmap), RATE, DECAY)

    event := cuda.event_create()
    defer cuda.event_destroy(event)
    g := cuda.gpu_mat_new(i32(grid), i32(grid), 5)
    defer cuda.gpu_mat_destroy(g)
    cuda.gpu_mat_upload(g, &goal)
    for mode in 0..<3 {
        matrix_free := mode > 0
        use_cuda := mode == 2
        if !matrix_free && !with_dense do continue
        setup, solve, total: [TRIALS]f64
        faces, iterations: int
        residual, diff, cpu_diff: f64
        for i in 0..<WARMUP+TRIALS {
            start, ready, end: time.Tick
            if use_cuda {
                s: heat_cuda.FFT_Capacitance
                defer heat_cuda.fft_cap_destroy(&s)
                start = time.tick_now()
                heat_cuda.fft_cap_init(&s, navmap, RATE, DECAY)
                cuda.event_record(event)
                cuda.event_sync(event)
                ready = time.tick_now()
                iterations = heat_cuda.fft_cap_solve(&s, g)
                cuda.event_record(event)
                cuda.event_sync(event)
                end = time.tick_now()
                faces = s.faces
                cuda.gpu_mat_download(s.field, &result)
            } else {
                s: heat.FFT_Capacitance
                defer heat.fft_cap_destroy(&s)
                start = time.tick_now()
                heat.fft_cap_init(&s, navmap, RATE, DECAY, matrix_free)
                ready = time.tick_now()
                heat.fft_cap_solve(&s, &goal, max_iter = 1200, tol = 1e-6)
                end = time.tick_now()
                faces, iterations = len(s.faces), s.last_iterations
                copy(cv.pixels(result), cv.pixels(s.field))
            }
            if i >= WARMUP {
                setup[i-WARMUP] = time.duration_milliseconds(time.tick_diff(start, ready))
                solve[i-WARMUP] = time.duration_milliseconds(time.tick_diff(ready, end))
                total[i-WARMUP] = time.duration_milliseconds(time.tick_diff(start, end))
            }
            stencil.apply(&a, &result, &au)
            residual = relative(cv.pixels(au), cv.pixels(goal))
            assert(residual < 1e-3, "capacitance solve did not reproduce the masked heat operator")
            if !matrix_free {
                copy(reference, cv.pixels(result))
            } else if with_dense {
                diff = relative(cv.pixels(result), reference)
                assert(diff < 1e-3, "matrix-free and dense fields disagree")
            }
            if mode == 1 do copy(cpu_pcg, cv.pixels(result))
            if use_cuda {
                cpu_diff = relative(cv.pixels(result), cpu_pcg)
                assert(cpu_diff < 0.005, "matrix-free CUDA and CPU fields disagree")
            }
        }
        slice.sort(setup[:])
        slice.sort(solve[:])
        slice.sort(total[:])
        fmt.printf("%s,%s,%d,%d,%d,%d,%.6f,%.6f,%.6f,%.8g,%d,%.8g,%.8g\n",
            matrix_free ? "matrix-free" : "dense", use_cuda ? "CUDA" : "CPU", grid, faces, TRIALS, WARMUP,
            setup[TRIALS/2], solve[TRIALS/2], total[TRIALS/2], residual, iterations,
            with_dense ? diff : -1, cpu_diff)
    }
}

relative :: proc(field, reference: []f32) -> f64 {
    diff, norm: f64
    for v, i in reference {
        d := f64(field[i]) - f64(v)
        diff += d*d
        norm += f64(v)*f64(v)
    }
    return math.sqrt(diff/norm)
}
