package nav_cuda

import cv "../../../odin-opencv"
import cuda "../../../odin-opencv/cuda"

FlowField :: struct {
    navmap: cuda.GpuMat,
    field:  cuda.GpuMat,
    w, h:   int,
}

flow_init :: proc(f: ^FlowField, walls: cv.Mat(f32)) {
    f.navmap = cuda.gpu_mat_new(i32(walls.rows), i32(walls.cols), 5)
    wm := walls
    cuda.gpu_mat_upload(f.navmap, &wm)
    f.w = int(walls.cols)
    f.h = int(walls.rows)
    f.field = cuda.gpu_mat_new(i32(f.h), i32(f.w), 37)
}

update :: proc(f: ^FlowField, field: cuda.GpuMat, stream: rawptr = nil) {
    cuda.nav_update(field, f.navmap, f.field, f.w, f.h, stream)
}
