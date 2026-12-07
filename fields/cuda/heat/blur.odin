package heat_cuda

import cv "procimg:odin-opencv"
import cuda "procimg:odin-opencv/cuda"
import stcu "procimg:stencil/cuda"
import "procimg:stencil"

// Explicit, locally reflecting heat update on GPU.
// H_(k+1) = keep * (I - rate/4 * L_mask) H_k + source.
BlurSolver :: struct {
	field, next, source, goal, navmap: cuda.GpuMat,
	kernel: stcu.Kernel,
	w, h:   int,
}

blur_init :: proc(s: ^BlurSolver, navmap: cv.Mat(f32), rate, decay: f32) {
	blur_destroy(s)
	w, h := int(navmap.cols), int(navmap.rows)
	s.w, s.h = w, h

	fine: stencil.Kernel
	cv.realloc(&fine.active, h, w)
	for k in 0..<9 do cv.realloc(&fine.coef[k], h, w)
	defer {
		for k in 0..<9 do cv.mat_destroy(&fine.coef[k])
		cv.mat_destroy(&fine.active)
	}

	stencil.load_weighted_iteration(&fine, navmap.data[:w*h], rate, decay)

	s.kernel.used = {1, 3, 4, 5, 7}
	s.kernel.active = cuda.gpu_mat_new(i32(h), i32(w), 5)
	for k in 0..<9 {
		s.kernel.coef[k] = cuda.gpu_mat_new(i32(h), i32(w), 5)
	}
	for k in 0..<9 {
		cuda.gpu_mat_upload(s.kernel.coef[k], &fine.coef[k])
	}
	cuda.gpu_mat_upload(s.kernel.active, &fine.active)

	s.field  = cuda.gpu_mat_new(i32(h), i32(w), 5)
	s.next   = cuda.gpu_mat_new(i32(h), i32(w), 5)
	s.source = cuda.gpu_mat_new(i32(h), i32(w), 5)
	s.goal   = cuda.gpu_mat_new(i32(h), i32(w), 5)
	s.navmap = cuda.gpu_mat_new(i32(h), i32(w), 5)
	nav := navmap
	cuda.gpu_mat_upload(s.navmap, &nav)
	cuda.gpu_mat_setTo(&s.field, 0)
	cuda.gpu_mat_setTo(&s.next, 0)
	cuda.gpu_mat_setTo(&s.source, 0)
	cuda.gpu_mat_setTo(&s.goal, 0)
}

blur_destroy :: proc(s: ^BlurSolver) {
	if s.field.ptr == nil do return
	for k in 0..<9 {
		if s.kernel.coef[k].ptr != nil do cuda.gpu_mat_destroy(s.kernel.coef[k])
	}
	if s.kernel.active.ptr != nil do cuda.gpu_mat_destroy(s.kernel.active)
	mats := [?]cuda.GpuMat{s.field, s.next, s.source, s.goal, s.navmap}
	for m in mats {
		if m.ptr != nil do cuda.gpu_mat_destroy(m)
	}
	s^ = {}
}

blur_step :: proc(s: ^BlurSolver, goal: cuda.GpuMat, sweeps: int) {
	// source = goal * active (mask walls)
	g := goal
	cuda.gpu_mat_multiply(&g, &s.kernel.active, &s.source, 1)
	for _ in 0..<sweeps {
		stcu.apply(&s.kernel, s.field, s.next)
		cuda.gpu_mat_add(&s.next, &s.source, &s.next)
		s.field, s.next = s.next, s.field
	}
}

blur_step_upload :: proc(s: ^BlurSolver, goal: ^cv.Mat(f32), sweeps: int) {
	cuda.gpu_mat_upload(s.goal, goal)
	blur_step(s, s.goal, sweeps)
}
