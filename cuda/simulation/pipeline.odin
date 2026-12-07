package simulation_cuda

import cv "procimg:odin-opencv"
import cuda "procimg:odin-opencv/cuda"
import "core:math"
import heat_cuda "procimg:fields/cuda/heat"
import hm_cuda "procimg:fields/cuda/heatmethod"
import "procimg:maps"
import "procimg:nav"
import nav_cuda "procimg:fields/cuda/nav"
import gpumg "procimg:multigrid/cuda"


PROFILE_FRAME :: #config(BENCH_PROFILE, 0) != 0

Frame_Profile :: struct {
	goal_ms:   f64,
	setup_ms:  f64,
	cg_ms:     f64,
	final_ms:  f64,
	nav_ms:    f64,
	route_ms:  f64,
	total_ms:  f64,
	cg_iterations: i32,
	cg_converged:  i32,
}

Pipeline :: struct {
	goal_scratch: cuda.GpuMat,
	goal_flow:    cuda.GpuMat,
	claimed:      cuda.GpuMat,
	moved:        cuda.GpuMat,
	wf_count:    cuda.GpuMat,
	wf_done:     cuda.GpuMat,
	wf_dist:    cuda.GpuMat,
	wf_next:    cuda.GpuMat,
	goal_time:    cuda.GpuMat,
	frame_graph:  rawptr,
	pre_graph:    rawptr,
	setup_graph:  rawptr,
	final_graph:  rawptr,
	nav_graph:    rawptr,
	route_graph:  rawptr,
	profile_clock: cuda.GpuMat,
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
	p.goal_flow = cuda.gpu_mat_new(i32(h), i32(w), 37)
	p.claimed = cuda.gpu_mat_new(i32(h), i32(w), 4)
	p.moved = cuda.gpu_mat_new(i32(h), i32(w), 0)
	p.wf_count = cuda.gpu_mat_new(1, 1, 4)
	p.wf_done = cuda.gpu_mat_new(1, 1, 4)
	p.wf_dist = cuda.gpu_mat_new(1, i32(w*h), 4)
	p.wf_next = cuda.gpu_mat_new(1, i32(w*h), 4)
	p.goal_time = cuda.gpu_mat_new(1, 1, 5)
	cuda.gpu_mat_setTo(&p.goal_time, 0)
	if PROFILE_FRAME {
		p.profile_clock = cuda.gpu_mat_new(1, 7, 10)
		cuda.gpu_mat_setTo(&p.profile_clock, 0)
	}
	if s.movement == .HEAT do frame_graph_capture(s)
}

pipeline_heat :: proc(s: ^Simulation) {
	if s.movement == .HEAT_METHOD || s.movement == .HEAT_METHOD_UNIFORM {
		s.last_heat_iterations = hm_cuda.solve(&s.hm, s.goal)
		return
	}
	if s.movement == .HEAT_FFT_CAP {
		s.last_heat_iterations = heat_cuda.fft_cap_solve(&s.cap_heat, s.goal)
		return
	}
	if s.movement == .HEAT_FFT {
		heat_cuda.fft_potential_solve(&s.fft_heat, s.goal)
		s.last_heat_iterations = 1
		return
	}
	s.last_heat_iterations = heat_cuda.solve_steady_gpu(&s.heat, s.goal, HEAT_STEADY_MAX_ITER, HEAT_STEADY_TOL,
	                                                   diagonal = s.movement == .HEAT_PDE)
}

pipeline_flow :: proc(s: ^Simulation) {
	nav_cuda.update(&s.flow, field_gpu(s))
}

resample_units :: proc(units: ^cuda.GpuMat, scratch: ^cuda.GpuMat, navmap: cuda.GpuMat, flow: cuda.GpuMat, p: ^Pipeline) {
	w := int(cuda.gpu_mat_cols(navmap))
	h := int(cuda.gpu_mat_rows(navmap))
	cuda.scatter_units(units^, navmap, flow, scratch^, p.claimed, p.moved, w, h)
	units^, scratch^ = scratch^, units^
}

navmap_gpu :: proc(s: ^Simulation) -> cuda.GpuMat {
	if s.movement == .HEAT_BLUR do return s.blur_heat.navmap
	if s.movement == .HEAT_FFT do return s.fft_heat.navmap
	if s.movement == .HEAT_FFT_CAP do return s.cap_heat.box.navmap
	if s.movement == .HEAT_METHOD || s.movement == .HEAT_METHOD_UNIFORM do return s.hm.diffusion.navmap
	return s.heat.navmap
}

field_gpu :: proc(s: ^Simulation) -> cuda.GpuMat {
	if s.movement == .HEAT_BLUR do return s.blur_heat.field
	if s.movement == .HEAT_FFT do return s.fft_heat.field
	if s.movement == .HEAT_FFT_CAP do return s.cap_heat.field
	if s.movement == .HEAT_METHOD || s.movement == .HEAT_METHOD_UNIFORM do return s.hm.field
	return s.heat.field
}

advect_goals :: proc(s: ^Simulation) {
	s.frame += 1
	p := s.pipe
	w := s.dims[0]
	h := s.dims[1]
	nav := navmap_gpu(s)
	cuda.advance_time(p.goal_time)
	cuda.goal_flow(nav, p.goal_flow, p.goal_time, w, h)
	resample_units(&s.goal, &p.goal_scratch, nav, p.goal_flow, p)
}

move_units :: proc(s: ^Simulation, target: ^cuda.GpuMat) {
	p := s.pipe
	resample_units(target, &s.units_next, navmap_gpu(s), s.flow.field, p)
}

pipeline_heat_step :: proc(s: ^Simulation, target: ^cuda.GpuMat) {
	p := s.pipe
	if p.frame_graph != nil {
		s.frame += 1
		gpumg.conditional_launch(p.frame_graph)
		if target != &s.units {
			gpumg.copy(s.units, target^, s.dims[0], s.dims[1])
		}
		return
	}
	advect_goals(s)
	pipeline_heat(s)
	pipeline_flow(s)
	move_units(s, target)
}

pipeline_wavefront_step :: proc(s: ^Simulation, target: ^cuda.GpuMat) {
	advect_goals(s)
	wavefront_field(s)
	pipeline_flow(s)
	move_units(s, target)
}

pipeline_blur_step :: proc(s: ^Simulation, target: ^cuda.GpuMat) {
	advect_goals(s)
	heat_cuda.blur_step(&s.blur_heat, s.goal, HEAT_BLUR_SWEEPS)
	s.last_heat_iterations = HEAT_BLUR_SWEEPS
	nav_cuda.update(&s.flow, s.blur_heat.field)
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
	case .HEAT_BLUR:
		pipeline_blur_step(s, target)
	case .WAVEFRONT, .WAVEFRONT_UNIFORM:
		pipeline_wavefront_step(s, target)
	case .HEAT_FFT, .HEAT_FFT_CAP, .HEAT_METHOD, .HEAT_METHOD_UNIFORM, .HEAT_PDE:
		pipeline_heat_step(s, target)
	case .GREEDY:
		assert(false, "greedy is not implemented on CUDA")
	}
}

pipeline_headless_fill :: proc(s: ^Simulation, seed: u64, unit_count := UNIT_COUNT) {
    context.allocator = context.temp_allocator
	s.dims = {W, H}
	s.generation = 0
	maps.cellular_automata(&s.navmap, s.dims, seed, &s.automata)
	heat_cuda.init(&s.heat, s.navmap, HEAT_RATE, HEAT_DECAY)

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

	switch s.movement {
	case .HEAT, .HEAT_PDE, .WAVEFRONT, .WAVEFRONT_UNIFORM, .HEAT_BLUR, .HEAT_FFT, .HEAT_FFT_CAP:
		heat_cuda.solve_steady_gpu(&s.heat, s.goal, HEAT_STEADY_MAX_ITER, HEAT_STEADY_TOL)
	case .HEAT_METHOD, .HEAT_METHOD_UNIFORM:
		hm_cuda.solve(&s.hm, s.goal)
	case .GREEDY:
	}
	nav_cuda.flow_init(&s.flow, s.navmap)
	pipeline_setup(s)
}

profile_record :: proc(s: ^Simulation, index: int, stream: rawptr) {
	if PROFILE_FRAME {
		cuda.clock_stamp(s.pipe.profile_clock, index, stream)
	}
}

capture_pre_graph :: proc(s: ^Simulation, p: ^Pipeline) -> rawptr {
	stream := gpumg.stream_create()
	gpumg.capture_begin(stream)
	profile_record(s, 0, stream)
	cuda.advance_time(p.goal_time, stream)
	cuda.goal_flow(s.heat.navmap, p.goal_flow, p.goal_time, s.dims[0], s.dims[1], stream)
	cuda.scatter_units(s.goal, s.heat.navmap, p.goal_flow, p.goal_scratch,
	                   p.claimed, p.moved, s.dims[0], s.dims[1], stream)
	gpumg.copy(p.goal_scratch, s.goal, s.dims[0], s.dims[1], stream)
	profile_record(s, 1, stream)
	graph := gpumg.capture_end(stream)
	gpumg.stream_destroy(stream)
	return graph
}

capture_setup_graph :: proc(s: ^Simulation) -> rawptr {
	stream := gpumg.stream_create()
	gpumg.capture_begin(stream)
	heat_cuda.capture_setup(&s.heat, s.goal, HEAT_STEADY_TOL, stream)
	profile_record(s, 2, stream)
	graph := gpumg.capture_end(stream)
	gpumg.stream_destroy(stream)
	return graph
}

capture_final_graph :: proc(s: ^Simulation) -> rawptr {
	stream := gpumg.stream_create()
	gpumg.capture_begin(stream)
	profile_record(s, 3, stream)
	heat_cuda.capture_finalize(&s.heat, stream)
	profile_record(s, 4, stream)
	graph := gpumg.capture_end(stream)
	gpumg.stream_destroy(stream)
	return graph
}

capture_nav_graph :: proc(s: ^Simulation) -> rawptr {
	stream := gpumg.stream_create()
	gpumg.capture_begin(stream)
	nav_cuda.update(&s.flow, s.heat.field, stream)
	profile_record(s, 5, stream)
	graph := gpumg.capture_end(stream)
	gpumg.stream_destroy(stream)
	return graph
}

capture_route_graph :: proc(s: ^Simulation, p: ^Pipeline) -> rawptr {
	stream := gpumg.stream_create()
	gpumg.capture_begin(stream)
	cuda.scatter_units(s.units, s.heat.navmap, s.flow.field, s.units_next,
	                   p.claimed, p.moved, s.dims[0], s.dims[1], stream)
	gpumg.copy(s.units_next, s.units, s.dims[0], s.dims[1], stream)
	profile_record(s, 6, stream)
	graph := gpumg.capture_end(stream)
	gpumg.stream_destroy(stream)
	return graph
}

pipeline_graph_destroy :: proc(s: ^Simulation) {
	if s.pipe == nil do return
	p := s.pipe
	if p.frame_graph != nil do gpumg.conditional_destroy(p.frame_graph)
	p.frame_graph = nil
	if PROFILE_FRAME && p.profile_clock.ptr != nil {
		cuda.gpu_mat_destroy(p.profile_clock)
		p.profile_clock = {}
	}
	if p.pre_graph != nil do gpumg.graph_destroy(nil, p.pre_graph)
	if p.setup_graph != nil do gpumg.graph_destroy(nil, p.setup_graph)
	if p.final_graph != nil do gpumg.graph_destroy(nil, p.final_graph)
	if p.nav_graph != nil do gpumg.graph_destroy(nil, p.nav_graph)
	if p.route_graph != nil do gpumg.graph_destroy(nil, p.route_graph)
	p.pre_graph = nil
	p.setup_graph = nil
	p.final_graph = nil
	p.nav_graph = nil
	p.route_graph = nil
}

frame_graph_capture :: proc(s: ^Simulation) {
	p := s.pipe
	assert(p.frame_graph == nil)
	p.frame_graph = heat_cuda.capture_iterations(&s.heat, HEAT_STEADY_MAX_ITER, HEAT_STEADY_TOL)
	if p.pre_graph != nil do gpumg.graph_destroy(nil, p.pre_graph)
	if p.setup_graph != nil do gpumg.graph_destroy(nil, p.setup_graph)
	if p.final_graph != nil do gpumg.graph_destroy(nil, p.final_graph)
	if p.nav_graph != nil do gpumg.graph_destroy(nil, p.nav_graph)
	if p.route_graph != nil do gpumg.graph_destroy(nil, p.route_graph)
	p.pre_graph = capture_pre_graph(s, p)
	p.setup_graph = capture_setup_graph(s)
	p.final_graph = capture_final_graph(s)
	p.nav_graph = capture_nav_graph(s)
	p.route_graph = capture_route_graph(s, p)
	gpumg.conditional_add_before(p.frame_graph, p.setup_graph)
	gpumg.conditional_add_before(p.frame_graph, p.pre_graph)
	gpumg.conditional_add_after(p.frame_graph, p.final_graph)
	gpumg.conditional_add_after(p.frame_graph, p.nav_graph)
	gpumg.conditional_add_after(p.frame_graph, p.route_graph)
	gpumg.conditional_reinstantiate(p.frame_graph)
}

pipeline_profile :: proc(s: ^Simulation) -> Frame_Profile {
	if !PROFILE_FRAME do return {}
	stamps: cv.Mat(u64)
	cv.realloc(&stamps, 1, 7)
	cuda.gpu_mat_download(s.pipe.profile_clock, &stamps)
	frequency := cuda.clock_frequency()
	elapsed := proc(a, b: u64, frequency: f64) -> f64 {
		return f64(b - a) * 1000 / frequency
	}
	iterations, converged := heat_cuda.graph_status(&s.heat)
	return Frame_Profile{
		goal_ms = elapsed(stamps.data[0], stamps.data[1], frequency),
		setup_ms = elapsed(stamps.data[1], stamps.data[2], frequency),
		cg_ms = elapsed(stamps.data[2], stamps.data[3], frequency),
		final_ms = elapsed(stamps.data[3], stamps.data[4], frequency),
		nav_ms = elapsed(stamps.data[4], stamps.data[5], frequency),
		route_ms = elapsed(stamps.data[5], stamps.data[6], frequency),
		total_ms = elapsed(stamps.data[0], stamps.data[6], frequency),
		cg_iterations = iterations,
		cg_converged = i32(converged),
	}
}
