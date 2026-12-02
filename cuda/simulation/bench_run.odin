package simulation_cuda

import "core:time"
import cv "procimg:odin-opencv"
import cuda "procimg:odin-opencv/cuda"

Bench_Result :: struct {
    setup_seconds: f64,
    frame_seconds: f64,
    frame_count:  int,
    mass:         f32,
    profile:      Frame_Profile,
}

run_bench :: proc(movement: Movement, unit_count: int, frames: int, warmup: int = 5) -> Bench_Result {
	assert(movement == .HEAT || movement == .TROPICAL || movement == .HEAT_STENCIL, "CUDA supports HEAT, HEAT_STENCIL and TROPICAL")

	s: Simulation
	setup_start := time.tick_now()
	pipeline_headless_fill(&s, SEED, unit_count)
	setup_seconds := time.duration_seconds(time.tick_since(setup_start))
	s.movement = movement

	start_event := cuda.event_create()
	end_event := cuda.event_create()
	defer cuda.event_destroy(start_event)
	defer cuda.event_destroy(end_event)

	for _ in 0..<warmup {
		pipeline_step(&s)
	}
	cuda.event_record(end_event)
	cuda.event_sync(end_event)

	cuda.event_record(start_event)
	for _ in 0..<frames {
		pipeline_step(&s)
	}
	cuda.event_record(end_event)
	cuda.event_sync(end_event)
	frame_seconds := f64(cuda.event_elapsed(start_event, end_event)) / 1000
	profile := pipeline_profile(&s)

	units: cv.Mat(f32)
	cv.realloc(&units, s.dims[1], s.dims[0])
	cuda.gpu_mat_download(s.units, &units)
	mass := f64(0)
	n := s.dims[0] * s.dims[1]
	for value in units.data[:n] {
		mass += f64(value)
	}
	return Bench_Result{
		setup_seconds = setup_seconds,
		frame_seconds = frame_seconds,
		frame_count = frames,
		mass = f32(mass),
		profile = profile,
	}
}
