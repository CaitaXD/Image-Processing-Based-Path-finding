package simulation

import heat "../fields/heat"
import geodesic "../fields/geodesic"
import tropical "../fields/tropical"
import "../maps"
import cv "../odin-opencv"

Movement :: enum {
	HEAT,
	GEODESIC,
	GREEDY,
	TROPICAL,
}

geodesic_field :: proc(s: ^Simulation) {
	n := int(s.navmap.rows * s.navmap.cols)
	dist := s.goal_dist.data[:n]
	geodesic.distance(s.navmap, s.goal, dist, s.goal_queue.data[:n])
	far := i32(0)
	for i in 0..<n {
		if dist[i] > far do far = dist[i]
	}
	for i in 0..<n {
		if dist[i] < 0 {
			s.heat.field.data[i] = 0
		} else {
			s.heat.field.data[i] = f32(far + 1 - dist[i])
		}
	}
}

tropical_field :: proc(s: ^Simulation) {
	n := int(s.navmap.rows * s.navmap.cols)
	dist := s.goal_dist.data[:n]
	next := s.goal_queue.data[:n]
	tropical.distance(s.navmap, s.goal, dist, next)
	far := i32(0)
	for i in 0..<n {
		if dist[i] > far do far = dist[i]
	}
	for i in 0..<n {
		if dist[i] < 0 {
			s.heat.field.data[i] = 0
		} else {
			s.heat.field.data[i] = f32(far + 1 - dist[i])
		}
	}
}

greedy_move :: proc(s: ^Simulation, target: ^cv.Mat(f32)) {
	p := s.pipe
	w := int(s.navmap.cols)
	h := int(s.navmap.rows)
	n := w * h
	dist := s.goal_dist.data[:n]
	geodesic.distance(s.navmap, s.goal, dist, s.goal_queue.data[:n])

	occupied := p.occupied
	reserved := p.reserved
	out := s.units_next.data[:n]
	for i in 0..<n {
		occupied[i] = target.data[i] > 0
		reserved[i] = false
		out[i] = 0
	}

	dxs := [4]int{1, -1, 0, 0}
	dys := [4]int{0, 0, 1, -1}
	for i in 0..<n {
		if !occupied[i] do continue
		x := i % w
		y := i / w
		best := i
		best_d := dist[i]
		for d in 0..<4 {
			nx := x + dxs[d]
			ny := y + dys[d]
			if nx < 0 || ny < 0 || nx >= w || ny >= h do continue
			j := nx + ny * w
			if s.navmap.data[j] != maps.WALKABLE || occupied[j] || reserved[j] || dist[j] < 0 do continue
			if best_d < 0 || dist[j] < best_d {
				best = j
				best_d = dist[j]
			}
		}
		reserved[best] = true
		out[best] = 1
	}
	copy(target.data[:n], out)
}
