package simulation_cuda

import cv "../odin-opencv"
import cuda "../odin-opencv/cuda"
import geodesic "../fields/cuda/geodesic"
import tropical "../fields/cuda/tropical"

Movement :: enum {
	HEAT,
	GEODESIC,
	GREEDY,
	TROPICAL,
}

geodesic_field :: proc(s: ^Simulation) {
	p := s.pipe
	geodesic.field(s.heat.navmap, s.goal, s.heat.field, p.dist, p.frontier_a, p.frontier_b, p.bfs_count, s.dims[0], s.dims[1])
}

tropical_field :: proc(s: ^Simulation) {
	p := s.pipe
	tropical.field(s.heat.navmap, s.goal, s.heat.field, p.trop_dist, p.trop_next, p.bfs_count, s.dims[0], s.dims[1])
}

greedy_move :: proc(s: ^Simulation, target: ^cuda.GpuMat) {
	assert(false, "greedy is not implemented on CUDA")
}
