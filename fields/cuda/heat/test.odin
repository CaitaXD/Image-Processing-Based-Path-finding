package heat_cuda

import "base:runtime"
import "core:fmt"
import "core:testing"
import "procimg:maps"
import cv "procimg:odin-opencv"
import cuda "procimg:odin-opencv/cuda"

@(private)
make_walls :: proc(w, h: int) -> cv.Mat(f32) {
    g, err := cv.mat_new(f32, h, w, context.temp_allocator)
    assert(err == .None)
    for i in 0..<int(g.rows * g.cols) {
        g.data[i] = maps.WALKABLE
    }
    return g
}

@(private)
field_cpu :: proc(s: ^HeatSolver) -> cv.Mat(f32) {
    m: cv.Mat(f32)
    cv.realloc(&m, s.h, s.w, context.temp_allocator)
    cuda.gpu_mat_download(s.field, &m)
    return m
}

@(test)
isolated_cell_decays :: proc(t: ^testing.T) {
    runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
    context.allocator = context.temp_allocator
    walls := make_walls(3, 3)
    for i in 0..<int(walls.rows * walls.cols) {
        walls.data[i] = maps.OBSTACLE
    }
    cv.at(&walls, 1, 1)^ = maps.WALKABLE

    s, err := solver(walls, 0.5, 0.1, context.temp_allocator)
    assert(err == .None)
    defer solver_destroy(&s)
    // set field via CPU mirror upload
    initial: cv.Mat(f32)
    cv.realloc(&initial, s.h, s.w)
    cv.fill(&initial, 0)
    cv.at(&initial, 1, 1)^ = 1
    cuda.gpu_mat_upload(s.field, &initial)

    step(&s, nil, 1)

    m := field_cpu(&s)
    assert(abs(cv.at(&m, 1, 1)^ - 0.9) < 1e-5, fmt.tprintf("got %v", cv.at(&m, 1, 1)^))
}

@(test)
walls_block :: proc(t: ^testing.T) {
    runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
    context.allocator = context.temp_allocator
    walls := make_walls(48, 48)
    for y in 0..<int(walls.rows) {
        cv.at(&walls, 24, y)^ = maps.OBSTACLE
    }

    s, err := solver(walls, 0.5, 0.01, context.temp_allocator)
    assert(err == .None)
    defer solver_destroy(&s)

    source, err_source := splat_heat_source(walls, [2]int{12, 24}, 3, 1, context.temp_allocator)
    assert(err_source == .None)
    // seed source into solver field via seed_source
    seed_source(&s, source)

    for _ in 0..<50 {
        step(&s, &source, 1)
    }

    m := field_cpu(&s)
    for y in 0..<int(m.rows) {
        for x in 25..<int(m.cols) {
            assert(cv.at(&m, x, y)^ == 0, "heat leaked through wall")
        }
    }
}
