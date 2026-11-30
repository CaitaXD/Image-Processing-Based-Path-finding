package simulation

import "core:time"

Bench_Result :: struct {
    setup_seconds: f64,
    frame_seconds: f64,
    frame_count:  int,
    mass:         f32,
}

run_bench :: proc(movement: Movement, unit_count: int, frames: int, warmup: int = 5) -> Bench_Result {
	assert(movement != .TROPICAL, "tropical is CUDA-only")
	s: Simulation

	setup_start := time.tick_now()
	pipeline_headless_fill(&s, SEED, unit_count)
	setup_seconds := time.duration_seconds(time.tick_since(setup_start))
	s.movement = movement

	for _ in 0..<warmup {
		pipeline_step(&s)
	}

	frame_start := time.tick_now()
	for _ in 0..<frames {
		pipeline_step(&s)
	}
	frame_seconds := time.duration_seconds(time.tick_since(frame_start))

	n := int(s.navmap.rows * s.navmap.cols)
	mass := f32(0)
	for v in s.units.data[:n] {
		mass += v
	}
	return Bench_Result{
		setup_seconds = setup_seconds,
		frame_seconds = frame_seconds,
		frame_count = frames,
		mass = mass,
	}
}
