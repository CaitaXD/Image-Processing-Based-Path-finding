package simulation_cuda
import cuda "../odin-opencv/cuda"

run_bench :: proc(movement: Movement, unit_count, frames: int) -> f32 {
	assert(movement == .HEAT || movement == .TROPICAL, "CUDA supports HEAT and TROPICAL; bfs and greedy are CPU-only")

	s: Simulation
	pipeline_headless_fill(&s, SEED, unit_count)
	s.movement = movement
	n := int(s.navmap.rows * s.navmap.cols)

	for _ in 0..<frames {
		pipeline_step(&s)
	}

	return f32(cuda.gpu_mat_sum(&s.units))
}
