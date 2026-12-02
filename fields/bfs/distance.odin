package bfs

import cv "procimg:odin-opencv"

@(private="file")
Workspace :: struct {
	rows, cols: int,
	kernel:     cv.Mat(u8),
	passable:   cv.Mat(f32),
	unvisited:  cv.Mat(f32),
	front:      cv.Mat(f32),
	dilated:    cv.Mat(f32),
	new_front:  cv.Mat(f32),
	distance:   cv.Mat(f32),
	mask_u8:    cv.Mat(u8),
}

@(private="file")
ws: Workspace

@(private="file")
ensure_workspace :: proc(rows, cols: int) {
	if ws.rows == rows && ws.cols == cols && ws.kernel.rows == 3 {
		return
	}
	if ws.kernel.rows == 0 {
		ws.kernel = cv.mat_new(u8, 3, 3)
		cv.fill(&ws.kernel, 0)
		ws.kernel.data[1*3 + 1] = 1
		ws.kernel.data[0*3 + 1] = 1
		ws.kernel.data[2*3 + 1] = 1
		ws.kernel.data[1*3 + 0] = 1
		ws.kernel.data[1*3 + 2] = 1
	}
	if ws.rows != rows || ws.cols != cols {
		cv.realloc(&ws.passable, rows, cols)
		cv.realloc(&ws.unvisited, rows, cols)
		cv.realloc(&ws.front, rows, cols)
		cv.realloc(&ws.dilated, rows, cols)
		cv.realloc(&ws.new_front, rows, cols)
		cv.realloc(&ws.distance, rows, cols)
		cv.realloc(&ws.mask_u8, rows, cols)
		ws.rows, ws.cols = rows, cols
	}
}

// distance computes 4-neighborhood wavefront distance from goal cells using
// tropical/morphological convolution (dense dilation of the front), like a
// brushfire transform. dist gets -1 for unreachable cells, else shortest-path
// distance in grid steps. queue is kept for API compatibility and unused.
distance :: proc(navmap: cv.Mat(f32), goal: cv.Mat(f32), dist, queue: []i32) {
	w := int(navmap.cols)
	h := int(navmap.rows)
	n := w * h
	if n <= 0 {
		return
	}
	ensure_workspace(h, w)

	nav := navmap
	g := goal
	cv.mat_threshold(&nav, &ws.passable, 0, 1, .BINARY)
	cv.fill(&ws.distance, -1)
	cv.mat_mul(&g, &ws.passable, &ws.front)
	cv.mat_convert_to(&ws.front, &ws.mask_u8, i32(cv.DepthType.D8U))
	cv.mat_set_to(&ws.distance, 0, &ws.mask_u8)

	for k := f32(1); ; k += 1 {
		cv.mat_dilate(&ws.front, &ws.dilated, &ws.kernel, 1)
		cv.mat_threshold(&ws.distance, &ws.unvisited, -0.5, 1, .BINARY_INV)
		cv.mat_mul(&ws.dilated, &ws.passable, &ws.dilated)
		cv.mat_mul(&ws.dilated, &ws.unvisited, &ws.new_front)

		if cv.mat_sum(&ws.new_front) == 0 {
			break
		}

		cv.mat_convert_to(&ws.new_front, &ws.mask_u8, i32(cv.DepthType.D8U))
		cv.mat_set_to(&ws.distance, f64(k), &ws.mask_u8)
		ws.front, ws.new_front = ws.new_front, ws.front
	}

	for i in 0..<n {
		d := ws.distance.data[i]
		dist[i] = d < 0 ? -1 : i32(d)
	}
}
