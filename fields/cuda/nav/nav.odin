package nav_cuda

import cv "../../../odin-opencv"
import cuda "../../../odin-opencv/cuda"

FlowField :: struct {
    navmap:    cuda.GpuMat,
    field:     cuda.GpuMat,
    gx:        cuda.GpuMat,
    gy:        cuda.GpuMat,
    mag:       cuda.GpuMat,
    wall_mask: cuda.GpuMat,
    lo:        cuda.GpuMat,
    hi:        cuda.GpuMat,
    tmp:       cuda.GpuMat,
    lo_wall:   cuda.GpuMat,
    hi_wall:   cuda.GpuMat,
    edge_px:   cuda.GpuMat,
    edge_nx:   cuda.GpuMat,
    edge_py:   cuda.GpuMat,
    edge_ny:   cuda.GpuMat,
    restore:   cuda.GpuMat,
    w, h:      int,
}

flow_init :: proc(f: ^FlowField, walls: cv.Mat(f32)) {
    f.navmap = cuda.gpu_mat_new(i32(walls.rows), i32(walls.cols), 5)
    wm := walls
    cuda.gpu_mat_upload(f.navmap, &wm)
    f.w = int(walls.cols)
    f.h = int(walls.rows)

    f.field = cuda.gpu_mat_new(i32(f.h), i32(f.w), 13)
    f.gx = cuda.gpu_mat_new(i32(f.h), i32(f.w), 5)
    f.gy = cuda.gpu_mat_new(i32(f.h), i32(f.w), 5)
    f.mag = cuda.gpu_mat_new(i32(f.h), i32(f.w), 5)
    f.wall_mask = cuda.gpu_mat_new(i32(f.h), i32(f.w), 5)
    f.lo = cuda.gpu_mat_new(i32(f.h), i32(f.w), 5)
    f.hi = cuda.gpu_mat_new(i32(f.h), i32(f.w), 5)
    f.tmp = cuda.gpu_mat_new(i32(f.h), i32(f.w), 5)
    f.lo_wall = cuda.gpu_mat_new(i32(f.h), i32(f.w), 5)
    f.hi_wall = cuda.gpu_mat_new(i32(f.h), i32(f.w), 5)

    cuda.gpu_mat_threshold(&f.navmap, &f.wall_mask, 0.5, 1, 1)

    f.edge_px = cuda.gpu_mat_new(i32(f.h), i32(f.w), 5)
    f.edge_nx = cuda.gpu_mat_new(i32(f.h), i32(f.w), 5)
    f.edge_py = cuda.gpu_mat_new(i32(f.h), i32(f.w), 5)
    f.edge_ny = cuda.gpu_mat_new(i32(f.h), i32(f.w), 5)
    f.restore = cuda.gpu_mat_new(i32(f.h), i32(f.w), 5)
    edge: cv.Mat(f32)
    cv.realloc(&edge, f.h, f.w)
    for name in 0..<4 {
        cv.fill(&edge, 0)
        switch name {
        case 0: for y in 0..<f.h { edge.data[y * f.w] = 1 }
        case 1: for y in 0..<f.h { edge.data[y * f.w + f.w - 1] = 1 }
        case 2: for x in 0..<f.w { edge.data[x] = 1 }
        case 3: for x in 0..<f.w { edge.data[(f.h - 1) * f.w + x] = 1 }
        case:
        }
        m := cuda.gpu_mat_new(i32(f.h), i32(f.w), 5)
        cuda.gpu_mat_upload(m, &edge)
        switch name {
        case 0: f.edge_px = m
        case 1: f.edge_nx = m
        case 2: f.edge_py = m
        case 3: f.edge_ny = m
        case:
        }
    }
}

update :: proc(f: ^FlowField, field: cuda.GpuMat) {
    central_diff(f, field, 1, 0, &f.gx)
    central_diff(f, field, 0, 1, &f.gy)
    cuda.gpu_mat_magnitude(&f.gx, &f.gy, &f.mag)
    cuda.gpu_mat_max_scalar(&f.mag, &f.mag, 1e-30)
    cuda.gpu_mat_divide(&f.gx, &f.mag, &f.lo, 1)
    cuda.gpu_mat_divide(&f.gy, &f.mag, &f.hi, 1)
    cuda.gpu_mat_merge(&f.lo, &f.hi, &f.field)
}

@(private)
central_diff :: proc(f: ^FlowField, u: cuda.GpuMat, dx, dy: int, out: ^cuda.GpuMat) {
    src := u
    cuda.gpu_mat_copyTo(&src, &f.lo)
    cuda.gpu_mat_shift_copy(&src, &f.lo, i32(dx), i32(dy))
    cuda.gpu_mat_setTo(&f.lo_wall, 0)
    cuda.gpu_mat_shift_copy(&f.wall_mask, &f.lo_wall, i32(dx), i32(dy))
    edge := dx > 0 ? f.edge_px : (dx < 0 ? f.edge_nx : (dy > 0 ? f.edge_py : f.edge_ny))
    cuda.gpu_mat_add(&f.lo_wall, &edge, &f.restore)
    cuda.gpu_mat_threshold(&f.restore, &f.restore, 0.5, 1, 0)
    cuda.gpu_mat_copy_to_masked(&src, &f.lo, &f.restore)

    cuda.gpu_mat_copyTo(&src, &f.hi)
    cuda.gpu_mat_shift_copy(&src, &f.hi, -i32(dx), -i32(dy))
    cuda.gpu_mat_setTo(&f.hi_wall, 0)
    cuda.gpu_mat_shift_copy(&f.wall_mask, &f.hi_wall, -i32(dx), -i32(dy))
    edge2 := dx > 0 ? f.edge_nx : (dx < 0 ? f.edge_px : (dy > 0 ? f.edge_ny : f.edge_py))
    cuda.gpu_mat_add(&f.hi_wall, &edge2, &f.restore)
    cuda.gpu_mat_threshold(&f.restore, &f.restore, 0.5, 1, 0)
    cuda.gpu_mat_copy_to_masked(&src, &f.hi, &f.restore)

    cuda.gpu_mat_convertTo(&f.lo, &f.tmp, 5, -1, 0)
    cuda.gpu_mat_add(&f.hi, &f.tmp, &f.tmp)
    cuda.gpu_mat_convertTo(&f.tmp, out, 5, 0.5, 0)
    cuda.gpu_mat_set_to_masked(out, &f.wall_mask, 0)
}
