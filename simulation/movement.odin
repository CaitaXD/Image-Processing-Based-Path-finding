package simulation

import heat "procimg:fields/heat"
import bfs "procimg:fields/bfs"
import cv "procimg:odin-opencv"

Movement :: enum {
	HEAT,
	BFS,
	GREEDY,
	TROPICAL, // CUDA-only; rejected by the CPU pipeline
	HEAT_METHOD,
	HEAT_STENCIL,
	HEAT_FFT,
}

parse_movement :: proc(name: string) -> (Movement, bool) {
	switch name {
	case "heat", "heat-mg": return .HEAT, true
	case "heat-stencil": return .HEAT_STENCIL, true
	case "heat-fft": return .HEAT_FFT, true
	case "bfs", "wavefront": return .BFS, true
	case "greedy": return .GREEDY, true
	case "tropical": return .TROPICAL, true
	case "heatmethod", "heat-method": return .HEAT_METHOD, true
	}
	return .HEAT, false
}

bfs_field :: proc(s: ^Simulation) {
	n := int(s.navmap.rows * s.navmap.cols)
	dist := s.goal_dist.data[:n]
	bfs.distance(s.navmap, s.goal, dist, s.goal_queue.data[:n])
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
	bfs.distance(s.navmap, s.goal, dist, s.goal_queue.data[:n])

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
			if s.navmap.data[j] <= 0 || occupied[j] || reserved[j] || dist[j] < 0 do continue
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
