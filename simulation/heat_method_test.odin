package simulation

import "base:runtime"
import "core:testing"
import heatmethod "procimg:fields/heatmethod"
import "procimg:nav"
import cv "procimg:odin-opencv"

@(private)
heat_method_headless :: proc(w, h: int) -> (s: Simulation) {
	s.dims = {w, h}
	s.movement = .HEAT_METHOD
	cv.realloc(&s.navmap, h, w)
	cv.realloc(&s.units, h, w)
	cv.realloc(&s.units_next, h, w)
	cv.realloc(&s.goal, h, w)
	cv.fill(&s.navmap, 1)
	cv.fill(&s.units, 0)
	cv.fill(&s.goal, 0)
	pipeline_setup(&s)
	return
}

@(test)
heat_method_enters_and_holds_the_goal :: proc(t: ^testing.T) {
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	context.allocator = context.temp_allocator
	s := heat_method_headless(7, 7)
	cv.realloc(&s.hm.field, 7, 7)
	cv.fill(&s.hm.field, 0)
	cv.realloc(&s.hm.diffusion.field, 7, 7)
	cv.fill(&s.hm.diffusion.field, 0)
	s.units.data[0] = 1
	s.units.data[2] = 2
	s.goal.data[1] = 1

	move_units(&s, &s.units)
	arrival := s.units.data[1]
	testing.expect(t, arrival > 0, "an adjacent goal must win even when the field is flat")
	testing.expect(t, unit_mass(s.units) == 3 && unit_support(s.units) == 2, "two units competing for one goal must not merge or duplicate")
	move_units(&s, &s.units)
	testing.expect(t, s.units.data[1] == arrival, "an arrived unit must hold its cell while the goal stays there")
}

@(test)
heat_method_goal_does_not_override_a_wall :: proc(t: ^testing.T) {
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	context.allocator = context.temp_allocator
	s := heat_method_headless(3, 3)
	cv.realloc(&s.hm.field, 3, 3)
	cv.realloc(&s.hm.diffusion.field, 3, 3)
	cv.fill(&s.hm.field, 0)
	cv.fill(&s.hm.diffusion.field, 0)
	s.units.data[0] = 1
	s.navmap.data[1], s.navmap.data[3] = 0, 0
	s.goal.data[1], s.goal.data[4] = 1, 1

	move_units(&s, &s.units)
	testing.expect(t, s.units.data[0] == 1 && unit_mass(s.units) == 1, "goal entry must not cross a wall or cut a corner")
}

@(test)
heat_method_releases_a_long_queue_in_one_step :: proc(t: ^testing.T) {
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	context.allocator = context.temp_allocator
	w, h := 30, 3
	s := heat_method_headless(w, h)
	s.heat_method_spacing = CAVERN_UNIT_SPACING
	cv.fill(&s.navmap, 0)
	cv.realloc(&s.hm.field, h, w)
	cv.realloc(&s.hm.diffusion.field, h, w)
	cv.fill(&s.hm.field, 0)
	cv.fill(&s.hm.diffusion.field, 0)
	for x in 0..<w {
		i := x+w
		s.navmap.data[i] = 1
		s.hm.field.data[i] = f32(x)*0.1
		s.hm.diffusion.field.data[i] = s.hm.field.data[i]
	}
	last := 24
	for x in 1..=last do s.units.data[x+w] = f32(x)
	occupied := last+w
	s.goal.data[occupied] = 1
	move_units(&s, &s.units)
	for x in 1..=last {
		testing.expect(t, s.units.data[x+w] == f32(x), "a genuinely blocked queue should hold position")
	}

	s.goal.data[occupied], s.goal.data[occupied+1] = 0, 1
	s.hm.diffusion.field.data[occupied+1] = 0 // The goal moved before the heat caught up.
	move_units(&s, &s.units)
	testing.expect(t, s.units.data[1+w] == 0 && unit_support(s.units) == last)
	for x in 1..=last {
		testing.expectf(t, s.units.data[x+1+w] == f32(x), "unit %d should advance on the first clear frame", x)
	}
}

@(test)
heat_method_preserves_overlapping_units_until_there_is_room :: proc(t: ^testing.T) {
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	context.allocator = context.temp_allocator
	w, h := 9, 5
	s := heat_method_headless(w, h)
	cv.fill(&s.navmap, 0)
	cv.realloc(&s.hm.field, h, w)
	cv.realloc(&s.hm.diffusion.field, h, w)
	left, above := 2+2*w, 3+w
	junction, neck, ahead, side := 3+2*w, 4+2*w, 5+2*w, 5+3*w
	cells := [?]int{left, above, junction, neck, ahead, 4+3*w, side, 6+2*w, 7+2*w}
	slope := [?]f32{0, 0, 1, 2, 3, 0.5, 2.5, 4, 5}
	for cell, i in cells {
		s.navmap.data[cell] = 1
		s.hm.field.data[cell], s.hm.diffusion.field.data[cell] = slope[i], slope[i]
	}
	s.units.data[left], s.units.data[above] = 1, 2
	s.goal.data[7+2*w] = 1

	move_units(&s, &s.units)
	a := &s.pipe.heat_units
	testing.expect(t, len(a.cells) == 2 && a.count[junction] == 2 && s.units.data[junction] == 3,
		"the narrow junction should carry both unit identities")

	move_units(&s, &s.units)
	testing.expect(t, a.count[neck] == 1 && a.count[junction] == 1 && unit_mass(s.units) == 3,
		"one unit should advance and the other use the newly vacated cell")
	move_units(&s, &s.units)
	testing.expect(t, a.count[ahead] == 1 && a.count[neck] == 1 && unit_mass(s.units) == 3,
		"both separated units should resume advancing without waiting")
}

@(test)
heat_method_separates_into_another_legal_step :: proc(t: ^testing.T) {
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	context.allocator = context.temp_allocator
	w, h := 7, 3
	s := heat_method_headless(w, h)
	cv.realloc(&s.hm.field, h, w)
	cv.realloc(&s.hm.diffusion.field, h, w)
	cv.fill(&s.hm.field, 0)
	cv.fill(&s.hm.diffusion.field, 0)
	left, right, contested, alternate := 2+w, 4+w, 3+w, 4
	s.units.data[left], s.units.data[right] = 1, 2
	s.goal.data[6+w] = 1
	s.hm.field.data[contested], s.hm.field.data[alternate] = 4, 2
	copy(cv.pixels(&s.hm.diffusion.field), cv.pixels(&s.hm.field))

	move_units(&s, &s.units)
	testing.expect(t, s.units.data[contested] == 1 && s.units.data[alternate] == 2 && unit_mass(s.units) == 3,
		"one unit should keep the contested step and the other take a legal alternative from its starting cell")
}

@(test)
heat_method_separates_units_when_a_goal_moves_under_them :: proc(t: ^testing.T) {
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	context.allocator = context.temp_allocator
	w, h := 5, 3
	s := heat_method_headless(w, h)
	cv.fill(&s.navmap, 0)
	cv.realloc(&s.hm.field, h, w)
	cv.realloc(&s.hm.diffusion.field, h, w)
	left, middle, right, far := 1+w, 2+w, 3+w, 4+2*w
	for cell in ([?]int{left, middle, right, far}) do s.navmap.data[cell] = 1
	s.hm.field.data[middle], s.hm.diffusion.field.data[middle] = 1, 1
	s.units.data[left], s.units.data[right] = 1, 2
	s.goal.data[far] = 1
	move_units(&s, &s.units)
	a := &s.pipe.heat_units
	testing.expect(t, a.count[middle] == 2)

	s.goal.data[far], s.goal.data[middle] = 0, 1
	move_units(&s, &s.units)
	holders := 0
	for held in a.held {
		if held do holders += 1
	}
	holder := s.units.data[middle]
	testing.expect(t, holders == 1 && a.count[middle] == 1 && unit_mass(s.units) == 3)
	s.frame += 1
	move_units(&s, &s.units)
	testing.expect(t, s.units.data[middle] == holder, "the incumbent should keep the goal across frames")
}

@(test)
heat_method_spacing_never_vetoes_a_clear_step :: proc(t: ^testing.T) {
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	context.allocator = context.temp_allocator
	w, h := 7, 5
	s := heat_method_headless(w, h)
	imported := [1]u8{1}
	s.map_gray = imported[:]
	s.heat_method_spacing = CAVERN_UNIT_SPACING
	cv.realloc(&s.hm.field, h, w)
	cv.realloc(&s.hm.diffusion.field, h, w)
	cv.fill(&s.hm.field, 0)
	cv.fill(&s.hm.diffusion.field, 0)
	start, step, occupied := 2+2*w, 3+2*w, 4+w
	s.units.data[start], s.units.data[occupied] = 1, 2
	s.goal.data[occupied], s.goal.data[6+2*w] = 1, 1
	s.hm.field.data[step], s.hm.diffusion.field.data[step] = 0.1, 0.1

	move_units(&s, &s.units)
	testing.expect(t, s.units.data[step] == 1 && s.units.data[occupied] == 2,
		"spacing should not delay a forward step that brings the unit closer to a neighbor")
}

@(test)
heat_method_a_held_goal_does_not_attract_the_cavern_queue :: proc(t: ^testing.T) {
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	context.allocator = context.temp_allocator
	w, h := 21, 5
	s := heat_method_headless(w, h)
	held, open := 6+2*w, 18+2*w
	s.units.data[held] = 1
	s.goal.data[held] = 1
	heatmethod.init(&s.hm, s.navmap)
	pipeline_heat(&s)
	testing.expect(t, s.pipe.no_free_goal, "a goal already occupied by a unit cannot accept another")

	s.goal.data[open] = 1
	pipeline_heat(&s)
	testing.expect(t, !s.pipe.no_free_goal && s.pipe.route_goal.data[open] == 1 && s.pipe.route_goal.data[held] == 0,
		"the solver should steer the queue only toward the free goal")
	testing.expect(t, s.goal.data[held] == 1 && s.units.data[held] == 1)
}

@(test)
heat_method_goal_does_not_reverse_on_the_next_frame :: proc(t: ^testing.T) {
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	context.allocator = context.temp_allocator
	s := heat_method_headless(4, 1)
	cv.fill(&s.navmap, 0)
	s.navmap.data[1], s.navmap.data[2] = 1, 1
	s.goal.data[1] = 1
	p := s.pipe
	p.goal_flow.data[1], p.goal_flow.data[2] = {1, 0}, {-1, 0}
	flow := nav.FlowField{navmap = s.navmap, field = p.goal_flow}

	resample_units(&s.goal, &p.goal_scratch, s.navmap, &flow, &p.map_x, &p.map_y, &p.goal_previous)
	testing.expect(t, s.goal.data[2] == 1)
	resample_units(&s.goal, &p.goal_scratch, s.navmap, &flow, &p.map_x, &p.map_y, &p.goal_previous)
	testing.expect(t, s.goal.data[2] == 1, "a blocked goal should not immediately bounce back")
	resample_units(&s.goal, &p.goal_scratch, s.navmap, &flow, &p.map_x, &p.map_y, &p.goal_previous)
	testing.expect(t, s.goal.data[1] == 1, "a goal may reverse after a one-frame pause")
}

@(test)
heat_method_reaches_stationary_goal :: proc(t: ^testing.T) {
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	context.allocator = context.temp_allocator
	w, h := 96, 65
	for terrain in 0..<3 {
		s := heat_method_headless(w, h)
		// A wall requires a detour. The same strip with positive ease
		// must still allow the unit to reach the goal.
		if terrain != 0 {
			for y in 18..<h {
				for x in 40..<56 {
					s.navmap.data[x+y*w] = terrain == 1 ? 0 : 0.06
				}
			}
		}
		s.units.data[8+35*w] = 1
		goal := 87+35*w
		s.goal.data[goal] = 1
		heatmethod.init(&s.hm, s.navmap)
		pipeline_heat(&s)
		for _ in 0..<w+h {
			move_units(&s, &s.units)
			testing.expect(t, unit_mass(s.units) == 1, "remap must preserve unit mass")
			if terrain == 1 {
				entered_strip := false
				for y in 18..<h {
					for x in 40..<56 {
						if s.units.data[x+y*w] > 0 do entered_strip = true
					}
				}
				if !testing.expect(t, !entered_strip, "route must detour around the wall") do break
			}
			if s.units.data[goal] == 1 do break
		}
		position, _ := unit_centroid(s.units)
		testing.expectf(t, s.units.data[goal] == 1, "unit stopped at %v on terrain case %d", position, terrain)
	}
}

@(test)
heat_method_cost_shapes_both_solves_and_movement :: proc(t: ^testing.T) {
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	context.allocator = context.temp_allocator
	w, h := 41, 27
	plain, weighted := heat_method_headless(w, h), heat_method_headless(w, h)
	imported := [1]u8{1}
	plain.map_gray, weighted.map_gray = imported[:], imported[:]
	start := 13+13*w
	goal := 29+13*w
	plain.units.data[start], weighted.units.data[start] = 1, 1
	plain.goal.data[goal], weighted.goal.data[goal] = 1, 1
	// The straight-ahead step is expensive; diagonals still make progress.
	weighted.navmap.data[start+1] = 0.02
	heatmethod.init(&plain.hm, plain.navmap)
	heatmethod.init(&weighted.hm, weighted.navmap)
	pipeline_heat(&plain)
	pipeline_heat(&weighted)

	different := false
	for i in 0..<w*h {
		if abs(plain.hm.field.data[i] - weighted.hm.field.data[i]) > 1e-6 ||
		   abs(plain.hm.diffusion.field.data[i] - weighted.hm.diffusion.field.data[i]) > 1e-6 {
			different = true
			break
		}
	}
	testing.expect(t, different, "traversal cost must shape both the diffusion and the Poisson solve")
	move_units(&plain, &plain.units)
	move_units(&weighted, &weighted.units)
	testing.expect(t, plain.units.data[start+1] == 1, "without a penalty, the unit should step straight toward the goal")
	testing.expect(t, weighted.units.data[start+1] == 0 && weighted.units.data[start] == 0 && unit_mass(weighted.units) == 1,
		"the unit should choose a cheaper step without stalling")
	for _ in 0..<w {
		move_units(&weighted, &weighted.units)
		if weighted.units.data[goal] == 1 do break
	}
	testing.expect(t, weighted.units.data[goal] == 1, "the cost-aware route must still reach the goal")
}

@(test)
heat_method_catches_a_moving_goal :: proc(t: ^testing.T) {
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	context.allocator = context.temp_allocator
	w, h := 49, 33
	s := heat_method_headless(w, h)
	s.units.data[7+15*w] = 1
	s.goal.data[31+15*w] = 1
	heatmethod.init(&s.hm, s.navmap)
	nav.flow_init(&s.flow, s.navmap)
	for _ in 0..<60 {
		pipeline_step(&s)
		testing.expect(t, unit_mass(s.units) == 1 && unit_mass(s.goal) == 1, "moving markers must not duplicate")
		if unit_goal_mass(s.units, s.goal) == 1 do return
	}
	testing.expect(t, false, "unit did not catch the advected goal")
}
