package simulation_cuda

import cv "../odin-opencv"
import cuda "../odin-opencv/cuda"
import "core:math"
import heat_cuda "../fields/cuda/heat"
import "../maps"
import "../nav"
import nav_cuda "../fields/cuda/nav"


Pipeline :: struct {
	goal_scratch: cuda.GpuMat,
	goal_flow:    cuda.GpuMat,
	claimed:      cuda.GpuMat,
	moved:        cuda.GpuMat,
	dist:         cuda.GpuMat,
	frontier_a:   cuda.GpuMat,
	frontier_b:   cuda.GpuMat,
	bfs_count:    cuda.GpuMat,
	trop_dist:    cuda.GpuMat,
	trop_next:    cuda.GpuMat,
}

pipeline_setup :: proc(s: ^Simulation) {
	if s.pipe == nil {
		s.pipe = new(Pipeline)
	}
	p := s.pipe
	w := s.dims[0]
	h := s.dims[1]

	make_gpu :: proc(m: ^cuda.GpuMat, h, w: int) {
		m^ = cuda.gpu_mat_new(i32(h), i32(w), 5)
	}
	make_gpu(&p.goal_scratch, h, w)
	p.goal_flow = cuda.gpu_mat_new(i32(h), i32(w), 13)
	p.claimed = cuda.gpu_mat_new(i32(h), i32(w), 4)
	p.moved = cuda.gpu_mat_new(i32(h), i32(w), 0)
	p.dist = cuda.gpu_mat_new(1, i32(w*h), 4)
	p.frontier_a = cuda.gpu_mat_new(1, i32(w*h), 4)
	p.frontier_b = cuda.gpu_mat_new(1, i32(w*h), 4)
	p.bfs_count = cuda.gpu_mat_new(1, 1, 4)
	p.trop_dist = cuda.gpu_mat_new(1, i32(w*h), 4)
	p.trop_next = cuda.gpu_mat_new(1, i32(w*h), 4)

}

pipeline_heat :: proc(s: ^Simulation) {
	s.last_heat_iterations = heat_cuda.solve_steady_gpu(&s.heat, s.goal, HEAT_STEADY_MAX_ITER, HEAT_STEADY_TOL)
}

pipeline_flow :: proc(s: ^Simulation) {
	nav_cuda.update(&s.flow, s.heat.field)
}

resample_units :: proc(units: ^cuda.GpuMat, scratch: ^cuda.GpuMat, navmap: cuda.GpuMat, flow: cuda.GpuMat, p: ^Pipeline) {
	w := int(cuda.gpu_mat_cols(navmap))
	h := int(cuda.gpu_mat_rows(navmap))
	cuda.scatter_units(units^, navmap, flow, scratch^, p.claimed, p.moved, w, h)
	units^, scratch^ = scratch^, units^
}

advect_goals :: proc(s: ^Simulation) {
	s.frame += 1
	p := s.pipe
	w := s.dims[0]
	h := s.dims[1]
	t := f32(s.frame) * 0.03
	cuda.goal_flow(s.heat.navmap, p.goal_flow, w, h, f64(t))
	resample_units(&s.goal, &p.goal_scratch, s.heat.navmap, p.goal_flow, p)
}

move_units :: proc(s: ^Simulation, target: ^cuda.GpuMat) {
	p := s.pipe
	resample_units(target, &s.units_next, s.heat.navmap, s.flow.field, p)
}

pipeline_heat_step :: proc(s: ^Simulation, target: ^cuda.GpuMat) {
	advect_goals(s)
	pipeline_heat(s)
	pipeline_flow(s)
	move_units(s, target)
}

pipeline_geodesic_step :: proc(s: ^Simulation, target: ^cuda.GpuMat) {
	advect_goals(s)
	geodesic_field(s)
	pipeline_flow(s)
	move_units(s, target)
}

pipeline_tropical_step :: proc(s: ^Simulation, target: ^cuda.GpuMat) {
	advect_goals(s)
	tropical_field(s)
	pipeline_flow(s)
	move_units(s, target)
}

pipeline_greedy_step :: proc(s: ^Simulation, target: ^cuda.GpuMat) {
	assert(false, "greedy is not implemented on CUDA")
}

pipeline_step :: proc(s: ^Simulation, units: ^cuda.GpuMat = nil) {
	target := units
	if target == nil {
		target = &s.units
	}

	switch s.movement {
	case .HEAT:
		pipeline_heat_step(s, target)
	case .GEODESIC:
		pipeline_geodesic_step(s, target)
	case .GREEDY:
		pipeline_greedy_step(s, target)
	case .TROPICAL:
		pipeline_tropical_step(s, target)
	}
}

pipeline_headless_fill :: proc(s: ^Simulation, seed: u64, unit_count := UNIT_COUNT) {
    context.allocator = context.temp_allocator
	s.dims = {W, H}
	s.generation = 0
	maps.cellular_automata(&s.navmap, s.dims, seed, &s.automata)
	heat_cuda.solver_init(&s.heat, s.navmap, HEAT_RATE, HEAT_DECAY)

	units_cpu: cv.Mat(f32)
	units_comb_filter(&units_cpu, s.navmap, seed, unit_count, SPAWN_FRACTION)
	s.units = cuda.gpu_mat_new(i32(s.dims[1]), i32(s.dims[0]), 5)
	cuda.gpu_mat_upload(s.units, &units_cpu)
	s.units_next = cuda.gpu_mat_new(i32(s.dims[1]), i32(s.dims[0]), 5)
	cuda.gpu_mat_setTo(&s.units_next, 0)

	cv.realloc(&s.goal_dist, s.dims[1], s.dims[0])
	cv.realloc(&s.goal_queue, s.dims[1], s.dims[0])
	goal_cpu: cv.Mat(f32)
	cv.realloc(&goal_cpu, s.dims[1], s.dims[0])
	cv.fill(&goal_cpu, 0)
	goal_units_buf, _ := cv.mat_new(f32, int(units_cpu.rows), int(units_cpu.cols), context.temp_allocator)
	copy(goal_units_buf.data[:int(units_cpu.rows*units_cpu.cols)], units_cpu.data[:int(units_cpu.rows*units_cpu.cols)])
	for g in 0..<GOAL_COUNT {
		goal_pos := goal_cell(s.navmap, goal_units_buf, seed + u64(g)*97, GOAL_SAMPLES, &s.goal_dist, &s.goal_queue)
		if goal_pos[0] >= 0 && goal_pos[1] >= 0 {
			goal_units_buf.data[goal_pos[0] + goal_pos[1]*int(s.navmap.cols)] = 1
			goal_cpu.data[goal_pos[0] + goal_pos[1]*int(s.navmap.cols)] = 1
		}
	}
	s.goal = cuda.gpu_mat_new(i32(s.dims[1]), i32(s.dims[0]), 5)
	cuda.gpu_mat_upload(s.goal, &goal_cpu)
	s.rng_state = seed

	heat_cuda.solve_steady_gpu(&s.heat, s.goal, HEAT_STEADY_MAX_ITER, HEAT_STEADY_TOL)
	nav_cuda.flow_init(&s.flow, s.navmap)
	pipeline_setup(s)
}
