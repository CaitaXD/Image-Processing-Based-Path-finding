package simulation

run_bench :: proc(movement: Movement, unit_count, frames: int) -> f32 {
	assert(movement != .TROPICAL, "tropical is CUDA-only")
	s: Simulation
	pipeline_headless_fill(&s, SEED, unit_count)
	s.movement = movement
	n := int(s.navmap.rows * s.navmap.cols)

	for _ in 0..<frames {
		pipeline_step(&s)
	}

	mass := f32(0)
	for v in s.units.data[:n] {
		mass += v
	}
	return mass
}
