package simulation

import cv "procimg:odin-opencv"
import "core:math"
import "procimg:fields/heat"
import heatmethod "procimg:fields/heatmethod"
import "procimg:maps"
import "procimg:nav"

Pipeline :: struct {
	board:      cv.Mat(u8),
	walkable:   cv.Mat(u8),
	beyond:     cv.Mat(u8),
	goal_inv:   cv.Mat(u8),
	units_mask: cv.Mat(u8),
	goal_mask:  cv.Mat(u8),
	wall_mask:  cv.Mat(u8),

	goal_scratch: cv.Mat(f32),
	goal_flow:    cv.Mat([2]f32),
	goal_previous: cv.Mat(i32),
	route_goal:   cv.Mat(f32),
	no_free_goal: bool,
	heat_units:   Heat_Method_Units,

	map_x:    cv.Mat(f32),
	map_y:    cv.Mat(f32),

	occupied: []bool,
	reserved: []bool,
}

pipeline_setup :: proc(s: ^Simulation) {
	if s.pipe == nil {
		s.pipe = new(Pipeline)
	}
	p := s.pipe
	w := s.dims[0]
	h := s.dims[1]

	cv.realloc(&p.board, h, w)
	cv.realloc(&p.walkable, h, w)
	cv.realloc(&p.beyond, h, w)
	cv.realloc(&p.goal_inv, h, w)
	cv.realloc(&p.units_mask, h, w)
	cv.realloc(&p.goal_mask, h, w)
	cv.realloc(&p.wall_mask, h, w)

	cv.realloc(&p.map_x, h, w)
	cv.realloc(&p.map_y, h, w)

	cv.realloc(&p.goal_scratch, h, w)
	cv.realloc(&p.goal_flow, h, w)
	if s.movement == .HEAT_METHOD || s.movement == .HEAT_METHOD_UNIFORM {
		cv.realloc(&p.goal_previous, h, w)
		cv.fill(&p.goal_previous, 0)
		if s.map_gray == nil && s.preset == .CAVERNS do cv.realloc(&p.route_goal, h, w)
	}
	p.no_free_goal = false
	p.heat_units.view = nil


	if p.occupied == nil {
		p.occupied = make_slice([]bool, w * h)
		p.reserved = make_slice([]bool, w * h)
	}
}

pipeline_masks :: proc(s: ^Simulation) {
	p := s.pipe
	for i in 0..<int(p.board.rows * p.board.cols) {
		if s.navmap.data[i] <= 0 {
			p.board.data[i] = 0
			continue
		}
		if s.goal.data[i] > 0 {
			p.board.data[i] = 3
			continue
		}
		if s.units.data[i] > 0 {
			p.board.data[i] = 2
			continue
		}
		p.board.data[i] = 1
	}

	cv.threshold(&p.board, &p.walkable, 0.0, 1, cv.THRESH_BINARY)
	cv.threshold(&p.board, &p.beyond, 1.0, 1, cv.THRESH_BINARY)
	cv.threshold(&p.board, &p.goal_mask, 2.0, 1, cv.THRESH_BINARY)
	cv.threshold(&p.board, &p.goal_inv, 2.0, 1, cv.THRESH_BINARY_INV)
	cv.threshold(&p.board, &p.wall_mask, 0.0, 1, cv.THRESH_BINARY_INV)
	cv.and(&p.beyond, &p.goal_inv, &p.units_mask)
}

pipeline_heat :: proc(s: ^Simulation, units: ^cv.Mat(f32) = nil) {
	switch s.movement {
	case .HEAT_METHOD, .HEAT_METHOD_UNIFORM:
		source := &s.goal
		if s.map_gray == nil && s.preset == .CAVERNS {
			// A held goal cannot accept another unit. Don't make the
			// rest of the cavern queue for it if a different goal is free.
			target := units == nil ? &s.units : units
			p := s.pipe
			p.no_free_goal = true
			for g, i in cv.pixels(&s.goal) {
				free := g > 0 && target.data[i] <= 0 && s.navmap.data[i] > 0
				p.route_goal.data[i] = free ? g : 0
				if free do p.no_free_goal = false
			}
			if p.no_free_goal {
				s.last_heat_iterations = 0
				return
			}
			source = &p.route_goal
		}
		s.last_heat_iterations = heatmethod.solve(&s.hm, source)
	case .HEAT:
		s.last_heat_iterations = heat.solve(&s.heat, &s.goal, HEAT_STEADY_MAX_ITER, HEAT_STEADY_TOL)
	case .HEAT_PDE:
		s.last_heat_iterations = heat.solve_diagonal(&s.heat, &s.goal, HEAT_STEADY_MAX_ITER, HEAT_STEADY_TOL)
	case .HEAT_BLUR:
		heat.blur_potential_step(&s.blur_heat, &s.goal, HEAT_BLUR_SWEEPS)
		s.last_heat_iterations = HEAT_BLUR_SWEEPS
	case .HEAT_FFT:
		heat.fft_potential_solve(&s.fft_heat, &s.goal)
	case .HEAT_FFT_CAP:
		heat.fft_cap_solve(&s.fft_cap_heat, &s.goal)
		s.last_heat_iterations = 0
	case .WAVEFRONT, .WAVEFRONT_UNIFORM:
		wavefront_field(s)
	case .GREEDY:
	}
}

potential :: proc(s: ^Simulation) -> cv.Mat(f32) {
	switch s.movement {
	case .HEAT_METHOD, .HEAT_METHOD_UNIFORM: return s.hm.field
	case .HEAT_BLUR: return s.blur_heat.field
	case .HEAT_FFT: return s.fft_heat.field
	case .HEAT_FFT_CAP: return s.fft_cap_heat.field
	case .HEAT, .HEAT_PDE, .WAVEFRONT, .WAVEFRONT_UNIFORM, .GREEDY: return s.heat.field
	}
	return {}
}

pipeline_flow :: proc(s: ^Simulation) {
	nav.update(&s.flow, potential(s))
}

@(private)
waiting_source :: proc(i, w: int, map_x, map_y: ^cv.Mat(f32)) -> bool {
	return map_x.data[i] == f32(i%w) && map_y.data[i] == f32(i/w)
}

@(private)
flow_destination :: proc(x, y, w, h: int, navmap: cv.Mat(f32), mapped: ^cv.Mat(f32), dir: [2]f32, avoid := -1) -> int {
	if dir == {0, 0} do return -1
	dx, dy := int(math.round(dir[0])), int(math.round(dir[1]))
	if dx == 0 && dy == 0 {
		if abs(dir[0]) >= abs(dir[1]) {
			dx = dir[0] > 0 ? 1 : -1
		} else {
			dy = dir[1] > 0 ? 1 : -1
		}
	}
	candidates := [?][2]int{{dx, dy}, {dx, 0}, {0, dy}}
	for c in candidates {
		if c[0] == 0 && c[1] == 0 do continue
		nx, ny := x + c[0], y + c[1]
		if nx < 0 || ny < 0 || nx >= w || ny >= h do continue
		j := nx + ny*w
		if j != avoid && navmap.data[j] > 0 && mapped.data[j] < 0 do return j
	}
	best, dest := f32(-2), -1
	sides := [?][2]int{{1, 0}, {-1, 0}, {0, 1}, {0, -1}}
	for c in sides {
		nx, ny := x + c[0], y + c[1]
		if nx < 0 || ny < 0 || nx >= w || ny >= h do continue
		j := nx + ny*w
		if j == avoid || navmap.data[j] <= 0 || mapped.data[j] >= 0 do continue
		along := f32(c[0])*dir[0] + f32(c[1])*dir[1]
		if along > best {
			best, dest = along, j
		}
	}
	return dest
}

resample_units :: proc(
	units: ^cv.Mat(f32),
	scratch: ^cv.Mat(f32),
	navmap: cv.Mat(f32),
	flow: ^nav.FlowField,
	map_x, map_y: ^cv.Mat(f32),
	previous: ^cv.Mat(i32) = nil,
) {
	w := int(navmap.cols)
	h := int(navmap.rows)

	// Leave empty destinations at x=-1: the constant border supplies zero
	// even on maps with no wall cell to use as a fill source.
	cv.fill(map_x, -1)
	cv.fill(map_y, 0)
	sources := make_dynamic_array_len_cap([dynamic]int, 0, min(w*h, UNIT_COUNT))
	defer delete(sources)
	for i in 0..<w * h {
		if units.data[i] > 0 && navmap.data[i] > 0 {
			map_x.data[i] = f32(i % w)
			map_y.data[i] = f32(i / w)
			append(&sources, i)
		}
	}

	for _ in 0..<8 {
		moved := 0
		for i in sources {
			if !waiting_source(i, w, map_x, map_y) do continue
			x, y := i % w, i / w
			avoid := previous == nil ? -1 : int(previous.data[i])-1
			dest := flow_destination(x, y, w, h, navmap, map_x, flow.field.data[i], avoid)
			if dest < 0 do continue
			map_x.data[i] = -1
			map_x.data[dest], map_y.data[dest] = f32(x), f32(y)
			moved += 1
		}
		if moved == 0 do break
	}

	if previous != nil {
		// Record each goal's origin. A goal that stays clears the guard,
		// so a genuine dead end can reverse after waiting one frame.
		for source_x, i in cv.pixels(map_x) {
			origin := source_x < 0 ? -1 : int(source_x)+int(map_y.data[i])*w
			previous.data[i] = origin == i ? 0 : i32(origin+1)
		}
	}
	cv.resample(units, scratch, map_x, map_y, cv.INTER_NEAREST)
	units^, scratch^ = scratch^, units^
}

advect_goals :: proc(s: ^Simulation) {
	s.frame += 1
	p := s.pipe
	w := int(s.navmap.cols)
	h := int(s.navmap.rows)

	t := f32(s.frame) * 0.03
	for y in 0..<h {
		for x in 0..<w {
			i := x + y * w
			// Resampling only reads the flow at the original marker cells.
			if s.goal.data[i] <= 0 || s.navmap.data[i] <= 0 do continue
			fx := f32(x)
			fy := f32(y)
			cx := fx - f32(w) / 2
			cy := fy - f32(h) / 2
			angle := math.sin(fx/25.0 + t) * math.cos(fy/25.0 - t) * math.PI
			angle += math.atan2(cy, cx) * 0.6
			angle += t * 0.5
			p.goal_flow.data[i] = {math.cos(angle), math.sin(angle)}
		}
	}
	gf := nav.FlowField{navmap = s.navmap, field = p.goal_flow}
	previous := (s.movement == .HEAT_METHOD || s.movement == .HEAT_METHOD_UNIFORM) ? &p.goal_previous : nil
	resample_units(&s.goal, &p.goal_scratch, s.navmap, &gf, &p.map_x, &p.map_y, previous)
}

move_units :: proc(s: ^Simulation, target: ^cv.Mat(f32)) {
	p := s.pipe
	if s.movement == .HEAT_METHOD || s.movement == .HEAT_METHOD_UNIFORM {
		move_heat_method_units(s, target)
	} else {
		resample_units(target, &s.units_next, s.navmap, &s.flow, &p.map_x, &p.map_y)
	}
}

pipeline_heat_step :: proc(s: ^Simulation, target: ^cv.Mat(f32)) {
	advect_goals(s)
	pipeline_heat(s, target)
	pipeline_flow(s)
	move_units(s, target)
}

pipeline_wavefront_step :: proc(s: ^Simulation, target: ^cv.Mat(f32)) {
	advect_goals(s)
	wavefront_field(s)
	pipeline_flow(s)
	move_units(s, target)
}

pipeline_greedy_step :: proc(s: ^Simulation, target: ^cv.Mat(f32)) {
	advect_goals(s)
	greedy_move(s, target)
}

pipeline_step :: proc(s: ^Simulation, units: ^cv.Mat(f32) = nil) {
	target := units
	if target == nil {
		target = &s.units
	}

	switch s.movement {
	case .HEAT, .HEAT_PDE, .HEAT_METHOD, .HEAT_METHOD_UNIFORM, .HEAT_BLUR, .HEAT_FFT, .HEAT_FFT_CAP:
		pipeline_heat_step(s, target)
	case .WAVEFRONT, .WAVEFRONT_UNIFORM:
		pipeline_wavefront_step(s, target)
	case .GREEDY:
		pipeline_greedy_step(s, target)
	}
}
