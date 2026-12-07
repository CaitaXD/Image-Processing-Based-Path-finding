// source cuda_env.sh
// ./build.sh run slides/compare_cost.odin -file -o:speed -- 256
package main

import "core:fmt"
import "core:math"
import "core:os"
import "core:slice"
import "core:strconv"
import "core:time"
import "procimg:fields/heatmethod"
import hm_cuda "procimg:fields/cuda/heatmethod"
import wf_cuda "procimg:fields/cuda/wavefront"
import "procimg:maps"
import cv "procimg:odin-opencv"
import cuda "procimg:odin-opencv/cuda"
import sim "procimg:simulation"

GRID: int = 256
SAMPLES :: 3
WARMUP :: 1

main :: proc() {
    if len(os.args) > 1 {
        size, ok := strconv.parse_int(os.args[1])
        assert(ok && size >= 16)
        GRID = size
    }
    dim := i32(GRID)
    m: cv.Mat(f32)
    ws: maps.Automata_Workspace
    maps.generate(&m, {GRID, GRID}, 42, &ws, .SWAMP)
    g: cv.Mat(f32)
    cv.realloc(&g, GRID, GRID)
    cv.fill(&g, 0)
    targets := [?][2]int{{195, 71}, {194, 174}, {128, 51}}
    for xy in targets {
        idx := xy[0]*GRID/256+(xy[1]*GRID/256)*GRID
        assert(m.data[idx] > 0)
        g.data[idx] = 1
    }
    fmt.println("method,backend,map,grid,samples,warmups,median_ms,p95_ms")

    hm: heatmethod.HeatMethodSolver
    heatmethod.init(&hm, m)
    times: [SAMPLES]f64
    for i in 0..<WARMUP+SAMPLES {
        // Measure a fresh field, not the cheaper moving-goal correction path.
        hm.solved = false
        cv.fill(&hm.diffusion.field, 0)
        stamp := time.tick_now()
        heatmethod.solve(&hm, &g)
        if i >= WARMUP do times[i-WARMUP] = time.duration_milliseconds(time.tick_since(stamp))
    }
    assert(hm.field.data[targets[0][0]*GRID/256+(targets[0][1]*GRID/256)*GRID] > 0)
    report("heat-method", "CPU", times[:])

    wave := sim.Simulation{navmap = m, goal = g}
    cv.realloc(&wave.goal_dist, GRID, GRID)
    cv.realloc(&wave.goal_queue, GRID, GRID)
    cv.realloc(&wave.heat.field, GRID, GRID)
    for i in 0..<WARMUP+SAMPLES {
        stamp := time.tick_now()
        sim.wavefront_field(&wave)
        if i >= WARMUP do times[i-WARMUP] = time.duration_milliseconds(time.tick_since(stamp))
    }
    for v in cv.pixels(wave.heat.field) do assert(v > 0, "wavefront did not fill the open swamp")
    report("wavefront-ponderado", "CPU", times[:])

    gn, gg, gf: cuda.GpuMat
    gn = cuda.gpu_mat_new(dim, dim, 5)
    gg = cuda.gpu_mat_new(dim, dim, 5)
    gf = cuda.gpu_mat_new(dim, dim, 5)
    cuda.gpu_mat_upload(gn, &m)
    cuda.gpu_mat_upload(gg, &g)
    dist := cuda.gpu_mat_new(1, dim*dim, 4)
    next := cuda.gpu_mat_new(1, dim*dim, 4)
    count := cuda.gpu_mat_new(1, 1, 4)
    done := cuda.gpu_mat_new(1, 1, 4)
    event := cuda.event_create()
    defer cuda.event_destroy(event)

    device_heat: hm_cuda.Solver
    hm_cuda.init(&device_heat, m)
    defer hm_cuda.destroy(&device_heat)
    for i in 0..<WARMUP+SAMPLES {
        hm_cuda.reset(&device_heat)
        stamp := time.tick_now()
        hm_cuda.solve(&device_heat, gg)
        cuda.event_record(event)
        cuda.event_sync(event)
        if i >= WARMUP do times[i-WARMUP] = time.duration_milliseconds(time.tick_since(stamp))
    }
    result: cv.Mat(f32)
    cv.realloc(&result, GRID, GRID)
    cuda.gpu_mat_download(device_heat.field, &result)
    error_sq, norm_sq: f64
    for v, i in cv.pixels(hm.field) {
        d := f64(result.data[i])-f64(v)
        error_sq += d*d
        norm_sq += f64(v)*f64(v)
    }
    rel := math.sqrt(error_sq/norm_sq)
    fmt.eprintf("heat-method CPU↔CUDA field relative L2: %.6g\n", rel)
    assert(rel < 0.02, "Heat Method CUDA field disagrees with CPU")
    report("heat-method", "CUDA", times[:])

    for i in 0..<WARMUP+SAMPLES {
        stamp := time.tick_now()
        wf_cuda.field(gn, gg, gf, dist, next, count, done, GRID, GRID)
        cuda.event_record(event)
        cuda.event_sync(event)
        if i >= WARMUP do times[i-WARMUP] = time.duration_milliseconds(time.tick_since(stamp))
    }
    cuda.gpu_mat_download(gf, &wave.heat.field)
    for v in cv.pixels(wave.heat.field) do assert(v > 0, "CUDA wavefront did not fill the open swamp")
    report("wavefront-ponderado", "CUDA", times[:])
}

report :: proc(method, backend: string, times: []f64) {
    slice.sort(times)
    p95 := (95*SAMPLES+99)/100 - 1
    fmt.printf("%s,%s,swamp,%d,%d,%d,%.6f,%.6f\n",
        method, backend, GRID, SAMPLES, WARMUP, times[SAMPLES/2], times[p95])
}
