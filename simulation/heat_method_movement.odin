package simulation

import "core:slice"
import cv "procimg:odin-opencv"

@(private)
HEAT_METHOD_STEPS :: [8][2]int{{1, 0}, {-1, 0}, {0, 1}, {0, -1}, {1, 1}, {1, -1}, {-1, 1}, {-1, -1}}

@(private)
HEAT_METHOD_SEPARATION_PASSES :: 2

@(private)
GOAL_RESIDENT :: u32(1) << 30

@(private)
GOAL_HOLDER :: u32(1) << 31

// The unit index is stable across frames. The image is only a raster of the
// agents, since more than one agent can occupy an ordinary cell.
@(private)
Heat_Method_Units :: struct {
	cells, proposed, alternate: [dynamic]i32,
	marker: [dynamic]f32,
	held:   [dynamic]bool,
	count:  [dynamic]i32,
	claims, alternate_claims: [dynamic]u32,
	view: ^cv.Mat(f32),
	view_data: [^]f32,
}

@(private)
Heat_Method_Routing :: struct {
	nav: cv.Mat(f32),
	goal, field, guide: ^cv.Mat(f32),
	count: []i32,
	w, h: int,
	spacing: f32,
}

@(private)
seed_heat_method_units :: proc(a: ^Heat_Method_Units, view: ^cv.Mat(f32)) {
	clear(&a.cells)
	clear(&a.marker)
	pixels := cv.pixels(view)
	resize(&a.count, len(pixels))
	resize(&a.claims, len(pixels))
	resize(&a.alternate_claims, len(pixels))
	slice.zero(a.count[:])
	for value, i in pixels {
		if value <= 0 do continue
		append(&a.cells, i32(i))
		append(&a.marker, value)
		a.count[i] = 1
	}
	resize(&a.proposed, len(a.cells))
	resize(&a.alternate, len(a.cells))
	resize(&a.held, len(a.cells))
	slice.zero(a.held[:])
	a.view, a.view_data = view, view.data
}

@(private)
heat_method_neighbor :: proc(i, x, y: int, route: Heat_Method_Routing, d: [2]int) -> int {
	dx, dy := d[0], d[1]
	nx, ny := x+dx, y+dy
	if nx < 0 || ny < 0 || nx >= route.w || ny >= route.h do return -1
	j := nx+ny*route.w
	if route.nav.data[j] <= 0 do return -1
	if dx != 0 && dy != 0 && (route.nav.data[i+dx] <= 0 || route.nav.data[i+dy*route.w] <= 0) do return -1
	return j
}

@(private)
heat_method_contacts :: proc(i, origin: int, route: Heat_Method_Routing) -> int {
	x, y := i%route.w, i/route.w
	count := int(route.count[i])
	if i == origin do count -= 1
	for d in HEAT_METHOD_STEPS {
		j := heat_method_neighbor(i, x, y, route, d)
		if j >= 0 && route.count[j] > (j == origin ? 1 : 0) do count += 1
	}
	return count
}

@(private)
heat_method_step :: proc(i: int, route: Heat_Method_Routing, avoid: []u32 = nil) -> int {
	x, y := i%route.w, i/route.w
	best, best_heat := f32(0), f32(0)
	dest, fallback := -1, -1
	contacts := route.spacing > 0 ? heat_method_contacts(i, i, route) : 0
	for d in HEAT_METHOD_STEPS {
		j := heat_method_neighbor(i, x, y, route, d)
		if j < 0 || route.goal.data[j] > 0 || (avoid != nil && avoid[j] != 0) do continue
		heat_gain := route.guide.data[j]-route.guide.data[i]
		if !(heat_gain > 0) do continue

		// Occupancy only ranks moves, never rejects a forward proposal.
		relief := route.spacing > 0 ? contacts-heat_method_contacts(j, i, route) : 0
		multiplier := relief >= 0 ? 1+route.spacing*f32(relief) : 1/(1-route.spacing*f32(relief))
		if d[0] != 0 && d[1] != 0 do multiplier *= 0.70710678
		multiplier *= route.nav.data[j]
		gain := (route.field.data[j]-route.field.data[i])*multiplier
		heat_gain *= multiplier
		if gain > best do best, dest = gain, j
		if heat_gain > best_heat do best_heat, fallback = heat_gain, j
	}
	return dest >= 0 ? dest : fallback
}

@(private)
heat_method_alternate :: proc(origin, proposed: int, route: Heat_Method_Routing, claims: []u32) -> int {
	dest := heat_method_step(origin, route, claims)
	if dest >= 0 do return dest

	// Try a sideways move without taking a second step or undoing a
	// forward move. A non-holder under a goal can also step off it.
	x, y := origin%route.w, origin/route.w
	best: f32 = -3.4e38
	for d in HEAT_METHOD_STEPS {
		j := heat_method_neighbor(origin, x, y, route, d)
		if j < 0 || route.goal.data[j] > 0 || claims[j] != 0 do continue
		gain := route.guide.data[j]-route.guide.data[origin]
		if proposed != origin && gain < 0 do continue
		cost := route.nav.data[j]
		if d[0] != 0 && d[1] != 0 do cost *= 0.70710678
		score := gain >= 0 ? gain*cost : gain/cost
		if dest < 0 || score > best do dest, best = j, score
	}
	// Don't cancel a newly contested move. For an existing stack,
	// however, one agent can leave a one-cell gap in a narrow corridor.
	if dest < 0 && proposed != origin && route.count[origin] > 1 &&
	   route.goal.data[origin] <= 0 && claims[origin] == 0 {
		return origin
	}
	return dest
}

@(private)
heat_method_goal_intent :: proc(i: int, route: Heat_Method_Routing) -> int {
	if route.goal.data[i] > 0 do return i
	x, y := i%route.w, i/route.w
	for d in HEAT_METHOD_STEPS {
		j := heat_method_neighbor(i, x, y, route, d)
		if j >= 0 && route.goal.data[j] > 0 && route.count[j] == 0 do return j
	}
	return -1
}

@(private)
heat_method_claim_key :: proc(id, turn, count: int) -> u32 {
	// Unique ranks that rotate between frames, without sorting agents.
	return u32(count-(id+turn)%count)
}

@(private)
heat_method_goal_key :: proc(a: ^Heat_Method_Units, id, turn, dest: int) -> u32 {
	key := heat_method_claim_key(id, turn, len(a.cells))
	if int(a.cells[id]) == dest {
		key |= GOAL_RESIDENT
		if a.held[id] do key |= GOAL_HOLDER
	}
	return key
}

@(private)
move_heat_method_units :: proc(s: ^Simulation, view: ^cv.Mat(f32)) {
	a := &s.pipe.heat_units
	if a.view != view || a.view_data != view.data do seed_heat_method_units(a, view)
	n := len(a.cells)
	if n == 0 do return
	assert(n < int(GOAL_RESIDENT))
	turn := int(s.frame%u64(n))
	route := Heat_Method_Routing{
		nav = s.navmap, goal = &s.goal, field = &s.hm.field, guide = &s.hm.diffusion.field,
		count = a.count[:], w = int(s.navmap.cols), h = int(s.navmap.rows), spacing = s.heat_method_spacing,
	}
	free_goal := false
	for g, i in cv.pixels(route.goal) {
		if g > 0 && route.count[i] == 0 && route.nav.data[i] > 0 {
			free_goal = true
			break
		}
	}

	// Goal claims are a separate reduction. An incumbent outranks a
	// newcomer, and only the winning agent is allowed to hold the goal.
	slice.zero(a.claims[:])
	for cell, id in a.cells {
		goal := heat_method_goal_intent(int(cell), route)
		a.alternate[id] = i32(goal)
		if goal >= 0 do a.claims[goal] = max(a.claims[goal], heat_method_goal_key(a, id, turn, goal))
	}
	for cell, id in a.cells {
		goal := int(a.alternate[id])
		a.held[id] = goal >= 0 && a.claims[goal] == heat_method_goal_key(a, id, turn, goal)
		if a.held[id] {
			a.proposed[id] = i32(goal)
		} else {
			step := free_goal ? heat_method_step(int(cell), route) : -1
			a.proposed[id] = step >= 0 ? i32(step) : cell
		}
	}

	// Each loop below can be a kernel. Only max reductions share writes;
	// all proposals read the same snapshot and commits write one slot.
	for _ in 0..<HEAT_METHOD_SEPARATION_PASSES {
		slice.zero(a.claims[:])
		for cell, id in a.proposed {
			key := heat_method_claim_key(id, turn, n) | (a.held[id] ? GOAL_HOLDER : 0)
			a.claims[cell] = max(a.claims[cell], key)
		}

		slice.zero(a.alternate_claims[:])
		for cell, id in a.proposed {
			a.alternate[id] = -1
			key := heat_method_claim_key(id, turn, n)
			if a.held[id] || a.claims[cell] == key do continue
			alt := heat_method_alternate(int(a.cells[id]), int(cell), route, a.claims[:])
			if alt < 0 do continue
			a.alternate[id] = i32(alt)
			a.alternate_claims[alt] = max(a.alternate_claims[alt], key)
		}
		for cell, id in a.alternate {
			if cell >= 0 && a.alternate_claims[cell] == heat_method_claim_key(id, turn, n) {
				a.proposed[id] = cell
			}
		}
	}

	// If there was no legal space for a loser, it keeps its proposal.
	// Rendering and goal masking see the aggregate, not agent ownership.
	// These two raster writes are atomic adds in a parallel implementation.
	copy(a.cells[:], a.proposed[:])
	cv.fill(view, 0)
	slice.zero(a.count[:])
	for cell, id in a.cells {
		a.count[cell] += 1
		view.data[cell] += a.marker[id]
	}
}
