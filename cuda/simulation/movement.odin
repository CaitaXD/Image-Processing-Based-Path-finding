package simulation_cuda

import cv "procimg:odin-opencv"
import cuda "procimg:odin-opencv/cuda"
import wavefront_field "procimg:fields/cuda/wavefront"

Movement :: enum {
	HEAT,
	WAVEFRONT,
	WAVEFRONT_UNIFORM,
	GREEDY,
	HEAT_METHOD,
	HEAT_METHOD_UNIFORM,
	HEAT_BLUR,
	HEAT_FFT,
	HEAT_FFT_CAP,
	HEAT_PDE,
}

movement_supported :: proc(m: Movement) -> bool {
    return m == .HEAT || m == .WAVEFRONT || m == .WAVEFRONT_UNIFORM || m == .HEAT_BLUR ||
           m == .HEAT_FFT || m == .HEAT_FFT_CAP || m == .HEAT_METHOD || m == .HEAT_METHOD_UNIFORM || m == .HEAT_PDE
}

wavefront_field :: proc(s: ^Simulation) {
	p := s.pipe
	wavefront_field.field(s.heat.navmap, s.goal, s.heat.field, p.wf_dist, p.wf_next, p.wf_count, p.wf_done, s.dims[0], s.dims[1])
}

greedy_move :: proc(s: ^Simulation, target: ^cuda.GpuMat) {
	assert(false, "greedy is not implemented on CUDA")
}
