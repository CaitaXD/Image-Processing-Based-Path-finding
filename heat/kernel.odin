package heat

import "../odin-opencv/buffers"
import cv "../odin-opencv"

kernel_init :: proc(k: ^cv.Mat(f32), rate, decay: f32, allocator := context.allocator) {
    buffers.resize(k, 3, 3, allocator)

    keep := 1.0 - clamp(decay, 0.0, 1.0)
    mix := clamp(rate, 0.0, 1.0)
    arm := keep * mix / 4.0
    center := keep * (1.0 - mix)

    values := [9]f32{
        0.0, arm, 0.0,
        arm, center, arm,
        0.0, arm, 0.0,
    }
    copy(k.data[:9], values[:])
}
