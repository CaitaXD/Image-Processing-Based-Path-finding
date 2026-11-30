package geodesic_cuda

import cuda "../../../odin-opencv/cuda"

field :: proc(navmap, goal, field, dist, frontier_a, frontier_b, count: cuda.GpuMat, w, h: int) {
    cuda.geodesic_field(navmap, goal, field, dist, frontier_a, frontier_b, count, w, h)
}
