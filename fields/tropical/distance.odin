package tropical

import "../../maps"
import cv "../../odin-opencv"

// Repeated min-plus convolution with a 3x3 cross kernel.
distance :: proc(navmap: cv.Mat(f32), goal: cv.Mat(f32), dist, next: []i32) {
	w := int(navmap.cols)
	h := int(navmap.rows)
	n := w * h
	INF :: i32(1_000_000_000)
	a, b := dist, next
	for i in 0..<n {
		if navmap.data[i] != maps.WALKABLE {
			a[i] = -1
			b[i] = -1
		} else if goal.data[i] > 0 {
			a[i] = 0
			b[i] = 0
		} else {
			a[i] = INF
			b[i] = INF
		}
	}
	for _ in 0..<(w + h) {
		changed := false
		for i in 0..<n {
			if navmap.data[i] != maps.WALKABLE {
				b[i] = -1
				continue
			}
			x := i % w
			y := i / w
			best := a[i]
			if x > 0 && a[i - 1] >= 0 do best = min(best, a[i - 1] + 1)
			if x + 1 < w && a[i + 1] >= 0 do best = min(best, a[i + 1] + 1)
			if y > 0 && a[i - w] >= 0 do best = min(best, a[i - w] + 1)
			if y + 1 < h && a[i + w] >= 0 do best = min(best, a[i + w] + 1)
			b[i] = best
			if best != a[i] do changed = true
		}
		tmp := a
		a = b
		b = tmp
		if !changed do break
	}
	for i in 0..<n {
		if a[i] >= INF do a[i] = -1
	}
	copy(dist, a)
}

