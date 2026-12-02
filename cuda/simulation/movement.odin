package simulation_cuda

import cv "procimg:odin-opencv"
import cuda "procimg:odin-opencv/cuda"
import tropical "procimg:fields/cuda/tropical"

Movement :: enum {
	HEAT,
	BFS,
	GREEDY,
	TROPICAL,
	HEAT_METHOD,
	HEAT_STENCIL,
	HEAT_FFT,
}

tropical_field :: proc(s: ^Simulation) {
	p := s.pipe
	tropical.field(s.heat.navmap, s.goal, s.heat.field, p.trop_dist, p.trop_next, p.bfs_count, p.bfs_done, s.dims[0], s.dims[1])
}

greedy_move :: proc(s: ^Simulation, target: ^cuda.GpuMat) {
	assert(false, "greedy is not implemented on CUDA")
}
