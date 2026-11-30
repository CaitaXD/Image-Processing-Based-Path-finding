package tropical_cuda

import cuda "../../../odin-opencv/cuda"

field :: proc(navmap, goal, field, dist, next, count, done: cuda.GpuMat, w, h: int) {
    cuda.tropical_field(navmap, goal, field, dist, next, count, done, w, h)
}
