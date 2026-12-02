package heat

import stencil "procimg:stencil"
import cv "procimg:odin-opencv"

@(private)
apply :: proc(s: ^HeatSolver, vm, om: ^cv.Mat(f32)) {
    stencil.apply(&s.stencil[0], vm, om)
}

normalize :: proc(s: ^HeatSolver, source: ^cv.Mat(f32), b, v: []f32) {
    n := len(b)
    for i in 0..<n {
        inv := s.inv_sqrt.data[i]
        if inv == 0 {
            continue
        }
        b[i] = source.data[i] / inv
        v[i] = s.field.data[i] / inv
    }
}

denormalize :: proc(s: ^HeatSolver, v: []f32) {
    n := len(v)
    for i in 0..<n {
        s.field.data[i] = s.inv_sqrt.data[i] * v[i]
    }
}
