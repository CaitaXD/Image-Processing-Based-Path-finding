// source cuda_env.sh
// ./build.sh run slides/compare_fields.odin -file -o:speed -- 256 BLUR_STEPS_FROM_CPU_BENCHMARK
package main

import "core:fmt"
import "core:math"
import "core:os"
import "core:slice"
import "core:strconv"
import "core:time"
import heat "procimg:fields/heat"
import gpu_heat "procimg:fields/cuda/heat"
import gpu_wf "procimg:fields/cuda/wavefront"
import "procimg:maps"
import cv "procimg:odin-opencv"
import cuda "procimg:odin-opencv/cuda"
import sim "procimg:simulation"
import "procimg:stencil"

SAMPLES :: 3
WARMUPS :: 1
SWEEPS :: 128
TARGET :: f32(1e-3)
CHECK_EVERY :: 128
LIMIT :: 100000

main :: proc() {
    assert(len(os.args) == 3, "usage: compare_fields GRID BLUR_STEPS_FROM_CPU_BENCHMARK")
    grid, ok := strconv.parse_int(os.args[1])
    assert(ok && grid >= 16)
    blur_steps, blur_ok := strconv.parse_int(os.args[2])
    assert(blur_ok && blur_steps >= SWEEPS && blur_steps <= LIMIT)
    d := i32(grid)
    nav, g: cv.Mat(f32)
    workspace: maps.Automata_Workspace
    maps.generate(&nav, {grid, grid}, 42, &workspace, .CAVERNS)
    cv.realloc(&g, grid, grid)
    cv.fill(&g, 0)
    targets := [?][2]f32{{0.78,0.28}, {0.76,0.68}, {0.50,0.20}}
    for xy in targets {
        x, y := int(xy[0]*f32(grid)), int(xy[1]*f32(grid))
        best, selected := max(int), -1
        for v, i in cv.pixels(nav) {
            if v <= 0 || g.data[i] != 0 do continue
            dx, dy := i%grid-x, i/grid-y
            dist := dx*dx+dy*dy
            if dist < best do best, selected = dist, i
        }
        assert(selected >= 0)
        g.data[selected] = 1
    }

    wf := sim.Simulation{navmap = nav, goal = g}
    cv.realloc(&wf.goal_dist, grid, grid)
    cv.realloc(&wf.goal_queue, grid, grid)
    cv.realloc(&wf.heat.field, grid, grid)
    blur: heat.Blur_Potential
    heat.blur_potential_init(&blur, nav, sim.HEAT_RATE, sim.HEAT_DECAY)
    fft: heat.FFT_Potential
    heat.fft_potential_init(&fft, grid, grid, sim.HEAT_RATE, sim.HEAT_DECAY)
    defer heat.fft_potential_destroy(&fft)
    device_blur: gpu_heat.BlurSolver
    gpu_heat.blur_init(&device_blur, nav, sim.HEAT_RATE, sim.HEAT_DECAY)
    device_fft: gpu_heat.FFT_Potential
    gpu_heat.fft_potential_init(&device_fft, grid, grid, sim.HEAT_RATE, sim.HEAT_DECAY)
    defer gpu_heat.fft_potential_destroy(&device_fft)
    gn, gg, gf := cuda.gpu_mat_new(d,d,5), cuda.gpu_mat_new(d,d,5), cuda.gpu_mat_new(d,d,5)
    cuda.gpu_mat_upload(gn, &nav)
    cuda.gpu_mat_upload(gg, &g)
    dist, next := cuda.gpu_mat_new(1,d*d,4), cuda.gpu_mat_new(1,d*d,4)
    count, done := cuda.gpu_mat_new(1,1,4), cuda.gpu_mat_new(1,1,4)
    event := cuda.event_create()
    defer cuda.event_destroy(event)

    fmt.println("method,backend,map,grid,samples,warmups,median_ms,steps,residual")
    methods := [?]string{"wavefront", "heat-blur", "heat-fft"}
    for method, mode in methods {
        for device in 0..<2 {
            samples: [SAMPLES]f64
            for i in 0..<WARMUPS+SAMPLES {
                if mode == 1 {
                    if device == 0 {
                        cv.fill(&blur.field, 0)
                    } else {
                        cuda.gpu_mat_setTo(&device_blur.field, 0)
                        cuda.event_record(event)
                        cuda.event_sync(event)
                    }
                }
                start := time.tick_now()
                if device == 0 {
                    switch mode {
                    case 0: sim.wavefront_field(&wf)
                    case 1: heat.blur_potential_step(&blur, &g, SWEEPS)
                    case 2: heat.fft_potential_solve(&fft, &g)
                    }
                } else {
                    switch mode {
                    case 0: gpu_wf.field(gn, gg, gf, dist, next, count, done, grid, grid)
                    case 1: gpu_heat.blur_step(&device_blur, gg, SWEEPS)
                    case 2: gpu_heat.fft_potential_solve(&device_fft, gg)
                    }
                    cuda.event_record(event)
                    cuda.event_sync(event)
                }
                if i >= WARMUPS do samples[i-WARMUPS] = time.duration_milliseconds(time.tick_since(start))
            }
            slice.sort(samples[:])
            fmt.printf("%s,%s,caverns,%d,%d,%d,%.6f,0,0\n",
                method, device == 0 ? "CPU" : "CUDA", grid, SAMPLES, WARMUPS, samples[SAMPLES/2])
        }
    }

    au: cv.Mat(f32)
    cv.realloc(&au, grid, grid)
    a: stencil.Kernel
    a.used = {1, 3, 4, 5, 7}
    cv.realloc(&a.active, grid, grid)
    for i in a.used do cv.realloc(&a.coef[i], grid, grid)
    stencil.load_weighted(&a, cv.pixels(nav), sim.HEAT_RATE, sim.HEAT_DECAY)
    sync := proc(event: rawptr) {
        cuda.event_record(event)
        cuda.event_sync(event)
    }

    // Use the CPU sweep count as a calibration hint, but verify independently
    // on the CUDA field before using it for the timing.
    cuda.gpu_mat_setTo(&device_blur.field, 0)
    gpu_heat.blur_step(&device_blur, gg, blur_steps)
    for verify(device_blur.field, &wf.heat.field, &a, &au, &g) > f64(TARGET) {
        assert(blur_steps+CHECK_EVERY <= LIMIT, "CUDA Heat Blur did not reach the benchmark tolerance")
        gpu_heat.blur_step(&device_blur, gg, CHECK_EVERY)
        blur_steps += CHECK_EVERY
    }
    samples: [SAMPLES]f64
    for i in 0..<WARMUPS+SAMPLES {
        cuda.gpu_mat_setTo(&device_blur.field, 0)
        sync(event)
        start := time.tick_now()
        gpu_heat.blur_step(&device_blur, gg, blur_steps)
        sync(event)
        if i >= WARMUPS do samples[i-WARMUPS] = time.duration_milliseconds(time.tick_since(start))
    }
    residue := verify(device_blur.field, &wf.heat.field, &a, &au, &g)
    assert(residue <= f64(TARGET), "CUDA Heat Blur did not reach the benchmark tolerance")
    report_equilibrium("heat-blur-equilibrium", grid, blur_steps, residue, samples[:])

    for diagonal in ([2]bool{true, false}) {
        solver: gpu_heat.HeatSolver
        gpu_heat.init(&solver, nav, sim.HEAT_RATE, sim.HEAT_DECAY, coarsest = diagonal ? grid : 4)
        defer gpu_heat.destroy(&solver)
        if diagonal do assert(len(solver.stencil.levels) == 1)
        steps: int
        for i in 0..<WARMUPS+SAMPLES {
            cuda.gpu_mat_setTo(&solver.field, 0)
            sync(event)
            start := time.tick_now()
            steps = gpu_heat.solve_steady_gpu(&solver, gg, 4000, TARGET*0.99, diagonal = diagonal)
            sync(event)
            if i >= WARMUPS do samples[i-WARMUPS] = time.duration_milliseconds(time.tick_since(start))
        }
        residue = verify(solver.field, &wf.heat.field, &a, &au, &g)
        assert(residue <= f64(TARGET), "CUDA PCG did not reach the benchmark tolerance")
        report_equilibrium(diagonal ? "heat-pde" : "heat-pde-mg", grid, steps, residue, samples[:])
    }
}

verify :: proc(field: cuda.GpuMat, host: ^cv.Mat(f32), a: ^stencil.Kernel, au, g: ^cv.Mat(f32)) -> f64 {
    cuda.gpu_mat_download(field, host)
    stencil.apply(a, host, au)
    err, norm: f64
    for v, i in cv.pixels(g) {
        r := f64(v)-f64(au.data[i])
        err += r*r
        norm += f64(v)*f64(v)
    }
    return math.sqrt(err/norm)
}

report_equilibrium :: proc(method: string, grid, steps: int, residue: f64, samples: []f64) {
    slice.sort(samples)
    fmt.printf("%s,CUDA,caverns,%d,%d,%d,%.6f,%d,%.8g\n", method,
        grid, SAMPLES, WARMUPS, samples[SAMPLES/2], steps, residue)
}
