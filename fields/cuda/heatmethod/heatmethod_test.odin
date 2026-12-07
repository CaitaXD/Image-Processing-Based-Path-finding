package heatmethod_cuda

import "base:runtime"
import "core:math"
import "core:testing"
import cpu "procimg:fields/heatmethod"
import cv "procimg:odin-opencv"
import cuda "procimg:odin-opencv/cuda"

@(test)
weighted_heat_method_matches_cpu :: proc(t: ^testing.T) {
    runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
    context.allocator = context.temp_allocator
    w, h :: 38, 24
    nav, goals, result: cv.Mat(f32)
    cv.realloc(&nav, h, w)
    cv.realloc(&goals, h, w)
    cv.realloc(&result, h, w)
    cv.fill(&nav, 1)
    cv.fill(&goals, 0)
    for y in 0..<h {
        for x in 11..<16 do nav.data[y*w+x] = 0.25
    }
    for y in 3..<h-3 do nav.data[y*w+19] = 0
    goals.data[8*w+6], goals.data[18*w+30] = 1, 1
    reference: cpu.HeatMethodSolver
    cpu.init(&reference, nav)
    cpu.solve(&reference, &goals)

    gpu: Solver
    init(&gpu, nav)
    defer destroy(&gpu)
    source := cuda.gpu_mat_new(h, w, 5)
    defer cuda.gpu_mat_destroy(source)
    cuda.gpu_mat_upload(source, &goals)
    testing.expect(t, solve(&gpu, source) > 0)
    cuda.gpu_mat_download(gpu.field, &result)
    err_sq, norm_sq: f64
    for v, i in cv.pixels(reference.field) {
        d := f64(result.data[i])-f64(v)
        err_sq += d*d
        norm_sq += f64(v)*f64(v)
        if nav.data[i] == 0 do testing.expect(t, result.data[i] == 0)
    }
    rel := math.sqrt(err_sq/norm_sq)
    testing.expectf(t, rel < 0.02, "CPU/CUDA field relative error: %g", rel)
    cuda.gpu_mat_setTo(&source, 0)
    testing.expect(t, solve(&gpu, source) == 0 && !gpu.solved)
    cuda.gpu_mat_download(gpu.field, &result)
    for v in cv.pixels(result) do testing.expect(t, v == 0)
}
