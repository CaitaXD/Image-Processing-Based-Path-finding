package simulation_cuda

import "base:runtime"
import "core:math"
import "core:testing"
import cv "../odin-opencv"
import cuda "../odin-opencv/cuda"
import gpumg "../fields/cuda/gpumg"

unit_mass :: proc(units: cv.Mat(f32)) -> f64 {
    mass := f64(0)
    n := int(units.rows * units.cols)
    for value in units.data[:n] {
        mass += f64(value)
    }
    return mass
}

@(test)
routing_advances_units :: proc(t: ^testing.T) {
    runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
    context.allocator = context.temp_allocator
    s: Simulation
    pipeline_headless_fill(&s, SEED, 100)
    s.movement = .HEAT
    assert(s.heat.mg_graph != nil, "heat must use the parent frame graph")

    before: cv.Mat(f32)
    after: cv.Mat(f32)
    flow_a: cv.Mat([2]f32)
    flow_b: cv.Mat([2]f32)
    heat_before: cv.Mat(f32)
    heat_after: cv.Mat(f32)
    cv.realloc(&before, s.dims[1], s.dims[0])
    cv.realloc(&after, s.dims[1], s.dims[0])
    cv.realloc(&flow_a, s.dims[1], s.dims[0])
    cv.realloc(&flow_b, s.dims[1], s.dims[0])
    cv.realloc(&heat_before, s.dims[1], s.dims[0])
    cv.realloc(&heat_after, s.dims[1], s.dims[0])

    cuda.gpu_mat_download(s.units, &before)
    cuda.gpu_mat_download(s.heat.field, &heat_before)
    initial_mass := unit_mass(before)
    n := s.dims[0] * s.dims[1]

    for frame in 0..<4 {
        pipeline_step(&s)
        cuda.gpu_mat_download(s.units, &after)

        changed := 0
        for i in 0..<n {
            if before.data[i] != after.data[i] do changed += 1
        }
        assert(changed > 0, "each graph launch must advance routing")
        assert(math.abs(unit_mass(after) - initial_mass) < 1e-4, "graph routing must conserve mass")

        if frame == 0 {
            cuda.gpu_mat_download(s.pipe.goal_flow, &flow_a)
            cuda.gpu_mat_download(s.heat.field, &heat_after)
            heat_changed := false
            for i in 0..<n {
                if heat_before.data[i] != heat_after.data[i] {
                    heat_changed = true
                    break
                }
            }
            assert(heat_changed, "the conditional solve must update the heat field")
        } else {
            cuda.gpu_mat_download(s.pipe.goal_flow, &flow_b)
            flow_changed := false
            for i in 0..<n {
                if flow_a.data[i] != flow_b.data[i] {
                    flow_changed = true
                    break
                }
            }
            assert(flow_changed, "goal flow must be recomputed inside the frame graph")
        }

        copy(before.data[:n], after.data[:n])
    }

    assert(s.frame == 4, "the parent graph must advance the simulation frame")
    iterations := gpumg.read_int(s.heat.iteration)
    assert(iterations > 0, "the conditional heat graph must execute")
    assert(iterations <= HEAT_STEADY_MAX_ITER, "conditional heat must respect its iteration cap")

    rebuild(&s)
    assert(s.heat.mg_graph != nil, "rebuild must recapture the parent frame graph")
    pipeline_step(&s)
    cuda.gpu_mat_download(s.units, &after)
    assert(math.abs(unit_mass(after) - initial_mass) < 1e-4, "routing after rebuild must conserve mass")
}
