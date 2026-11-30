package simulation

import cv "../odin-opencv"
import "core:math"
import "../fields/heat"
import "../maps"
import "../nav"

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


	if p.occupied == nil {
		p.occupied = make_slice([]bool, w * h)
		p.reserved = make_slice([]bool, w * h)
	}
}

pipeline_masks :: proc(s: ^Simulation) {
	p := s.pipe
	for i in 0..<int(p.board.rows * p.board.cols) {
		if s.navmap.data[i] != maps.WALKABLE {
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

pipeline_heat :: proc(s: ^Simulation) {
	s.last_heat_iterations = heat.solve_steady(&s.heat, &s.goal, HEAT_STEADY_MAX_ITER, HEAT_STEADY_TOL)
}

pipeline_flow :: proc(s: ^Simulation) {
	nav.update(&s.flow, s.heat.field)
}

resample_units :: proc(
	units: ^cv.Mat(f32),
	scratch: ^cv.Mat(f32),
	navmap: cv.Mat(f32),
	flow: ^nav.FlowField,
	map_x, map_y: ^cv.Mat(f32),
) {
	w := int(navmap.cols)
	h := int(navmap.rows)

	trash := 0
	for i in 0..<w * h {
		if navmap.data[i] != maps.WALKABLE {
			trash = i
			break
		}
	}
	for i in 0..<int(map_x.rows * map_x.cols) {
		map_x.data[i] = -1
		map_y.data[i] = 0
	}

	for i in 0..<w * h {
		if units.data[i] > 0 && navmap.data[i] == maps.WALKABLE {
			map_x.data[i] = f32(i % w)
			map_y.data[i] = f32(i / w)
		}
	}

	for _ in 0..<8 {
		moved := 0
		for y in 0..<h {
			for x in 0..<w {
				i := x + y * w
				if units.data[i] <= 0 || navmap.data[i] != maps.WALKABLE {
					continue
				}
				if map_x.data[i] != f32(x) || map_y.data[i] != f32(y) {
					continue
				}
				dir := flow.field.data[i]
				if dir[0] == 0 && dir[1] == 0 {
					continue
				}
				dx := int(math.round(dir[0]))
				dy := int(math.round(dir[1]))
				if dx == 0 && dy == 0 {
					ax := dir[0]
					if ax < 0 {
						ax = -ax
					}
					ay := dir[1]
					if ay < 0 {
						ay = -ay
					}
					if ax >= ay {
						if dir[0] > 0 {
							dx = 1
						} else {
							dx = -1
						}
					} else {
						if dir[1] > 0 {
							dy = 1
						} else {
							dy = -1
						}
					}
				}
				dest := -1
				candidates := [3][2]int{{dx, dy}, {dx, 0}, {0, dy}}
				for c in candidates {
					if c[0] == 0 && c[1] == 0 {
						continue
					}
					nx := x + c[0]
					ny := y + c[1]
					if nx < 0 || ny < 0 || nx >= w || ny >= h {
						continue
					}
					j := nx + ny * w
					if navmap.data[j] != maps.WALKABLE || map_x.data[j] >= 0 {
						continue
					}
					dest = j
					break
				}
				if dest < 0 {
					best := f32(-2)
					sides := [4][2]int{{1, 0}, {-1, 0}, {0, 1}, {0, -1}}
					for c in sides {
						nx := x + c[0]
						ny := y + c[1]
						if nx < 0 || ny < 0 || nx >= w || ny >= h {
							continue
						}
						j := nx + ny * w
						if navmap.data[j] != maps.WALKABLE || map_x.data[j] >= 0 {
							continue
						}
						along := f32(c[0]) * dir[0] + f32(c[1]) * dir[1]
						if along > best {
							best = along
							dest = j
						}
					}
				}
				if dest < 0 {
					continue
				}
				map_x.data[i] = -1
				map_x.data[dest] = f32(x)
				map_y.data[dest] = f32(y)
				moved += 1
			}
		}
		if moved == 0 {
			break
		}
	}

	for i in 0..<int(map_x.rows * map_x.cols) {
		if map_x.data[i] < 0 {
			map_x.data[i] = f32(trash % w)
			map_y.data[i] = f32(trash / w)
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
			if s.navmap.data[x + y * w] != maps.WALKABLE {
				p.goal_flow.data[x + y * w] = {0, 0}
				continue
			}
			fx := f32(x)
			fy := f32(y)
			cx := fx - f32(w) / 2
			cy := fy - f32(h) / 2
			angle := math.sin(fx/25.0 + t) * math.cos(fy/25.0 - t) * math.PI
			angle += math.atan2(cy, cx) * 0.6
			angle += t * 0.5
			p.goal_flow.data[x + y * w] = {math.cos(angle), math.sin(angle)}
		}
	}
	gf := nav.FlowField{navmap = s.navmap, field = p.goal_flow}
	resample_units(&s.goal, &p.goal_scratch, s.navmap, &gf, &p.map_x, &p.map_y)
}

move_units :: proc(s: ^Simulation, target: ^cv.Mat(f32)) {
	p := s.pipe
	resample_units(target, &s.units_next, s.navmap, &s.flow, &p.map_x, &p.map_y)
}

pipeline_heat_step :: proc(s: ^Simulation, target: ^cv.Mat(f32)) {
	advect_goals(s)
	pipeline_heat(s)
	pipeline_flow(s)
	move_units(s, target)
}

pipeline_geodesic_step :: proc(s: ^Simulation, target: ^cv.Mat(f32)) {
	advect_goals(s)
	geodesic_field(s)
	pipeline_flow(s)
	move_units(s, target)
}

pipeline_tropical_step :: proc(s: ^Simulation, target: ^cv.Mat(f32)) {
	advect_goals(s)
	tropical_field(s)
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
