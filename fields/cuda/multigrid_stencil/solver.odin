package multigrid_stencil

import "base:runtime"
import cv "../../../odin-opencv"
import cuda "../../../odin-opencv/cuda"
import gpumg "../gpumg"

Solver :: struct {
    w, h: int,

    mg:           [dynamic]MG_Level,
    scalars:      cuda.GpuMat,
    control:      cuda.GpuMat,
    iteration:    cuda.GpuMat,
    scratch:      [6]cuda.GpuMat,

    mg_stream:    rawptr,
    mg_graph:     rawptr,
    mg_exec:      rawptr,
    graph_enabled: bool,
    graph_tol: f32,
}

solver_init :: proc(s: ^Solver, w, h: int, allocator := context.allocator) {
    s.w = w
    s.h = h

    s.scalars = cuda.gpu_mat_new(1, 7, 5)
    s.control = cuda.gpu_mat_new(1, 1, 4)
    s.iteration = cuda.gpu_mat_new(1, 1, 4)
    cuda.gpu_mat_setTo(&s.scalars, 0)
    cuda.gpu_mat_setTo(&s.control, 0)
    for i in 0..<6 {
        s.scratch[i] = cuda.gpu_mat_new(i32(h), i32(w), 5)
    }
}

upload_levels :: proc(s: ^Solver, cpu: []MG_Level_CPU, allocator := context.allocator) {
    if s.mg_graph != nil do gpumg.conditional_destroy(s.mg_graph)
    if s.mg_stream != nil do gpumg.stream_destroy(s.mg_stream)
    s.mg_graph = nil
    s.mg_stream = nil
    s.mg_exec = nil
    s.graph_enabled = false

    resize(&s.mg, len(cpu))
    for i in 0..<len(cpu) {
        mg_upload_level(&s.mg[i], &cpu[i])
    }
}

enable_graph :: proc(s: ^Solver, tol: f32, max_iter: int) {
    if s.graph_enabled do return
    s.graph_tol = tol
    mg_capture(s, max_iter)
    s.graph_enabled = true
}

solver :: proc(w, h: int, allocator := context.allocator) -> (s: Solver, err: runtime.Allocator_Error) #optional_allocator_error {
    solver_init(&s, w, h, allocator)
    return
}
