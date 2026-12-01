package tropical_cuda

import cuda "procimg:odin-opencv/cuda"

field :: proc(navmap, goal, field, dist, next, count, done: cuda.GpuMat, w, h: int) {
    cuda.tropical_field(navmap, goal, field, dist, next, count, done, w, h)
}
