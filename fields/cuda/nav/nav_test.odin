package nav_cuda

import "base:runtime"
import "core:math"
import "core:testing"
import cv "../../../odin-opencv"
import cuda "../../../odin-opencv/cuda"
import "../../../maps"
import nav "../../../nav"

@(test)
native_flow_matches_cpu :: proc(t: ^testing.T) {
    runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
    context.allocator = context.temp_allocator

    w, h := 64, 64
    walls: cv.Mat(f32)
    field: cv.Mat(f32)
    cv.realloc(&walls, h, w)
    cv.realloc(&field, h, w)
    for y in 0..<h {
        for x in 0..<w {
            walls.data[x + y*w] = ((x + y*3) % 7 == 0) ? maps.OBSTACLE : maps.WALKABLE
            field.data[x + y*w] = f32(x*x + y*y) / 100
        }
    }

    cpu := nav.make(walls)
    nav.update(&cpu, field)

    gpu: FlowField
    flow_init(&gpu, walls)
    gpu_field := cuda.gpu_mat_new(i32(h), i32(w), 5)
    cuda.gpu_mat_upload(gpu_field, &field)
    update(&gpu, gpu_field)

    got: cv.Mat([2]f32)
    cv.realloc(&got, h, w)
    cuda.gpu_mat_download(gpu.field, &got)

    max_diff := f32(0)
    for i in 0..<w*h {
        max_diff = max(max_diff, abs(got.data[i][0] - cpu.field.data[i][0]))
        max_diff = max(max_diff, abs(got.data[i][1] - cpu.field.data[i][1]))
    }
    assert(max_diff < 1e-5, "native CUDA flow must match CPU flow")
}
