package geodesic

import "../../maps"
import cv "../../odin-opencv"

distance :: proc(navmap: cv.Mat(f32), goal: cv.Mat(f32), dist, queue: []i32) {
	w := int(navmap.cols)
	h := int(navmap.rows)
	for i in 0..<w * h {
		dist[i] = -1
	}
	tail := 0
	for i in 0..<w * h {
		if goal.data[i] > 0 {
			dist[i] = 0
			queue[tail] = i32(i)
			tail += 1
		}
	}
	head := 0
	for head < tail {
		i := int(queue[head])
		head += 1
		x := i % w
		y := i / w
		d := dist[i] + 1
		if x > 0 && dist[i - 1] < 0 && navmap.data[i - 1] == maps.WALKABLE {
			dist[i - 1] = d
			queue[tail] = i32(i) - 1
			tail += 1
		}
		if x + 1 < w && dist[i + 1] < 0 && navmap.data[i + 1] == maps.WALKABLE {
			dist[i + 1] = d
			queue[tail] = i32(i) + 1
			tail += 1
		}
		if y > 0 && dist[i - w] < 0 && navmap.data[i - w] == maps.WALKABLE {
			dist[i - w] = d
			queue[tail] = i32(i) - i32(w)
			tail += 1
		}
		if y + 1 < h && dist[i + w] < 0 && navmap.data[i + w] == maps.WALKABLE {
			dist[i + w] = d
			queue[tail] = i32(i) + i32(w)
			tail += 1
		}
	}
}

