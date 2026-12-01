package heat

import cv "procimg:odin-opencv"

@(private)
apply :: proc(s: ^HeatSolver, vm, om: ^cv.Mat(f32)) {
    cv.mul(&s.inv_sqrt, vm, &s.work.a)
    cv.filter_2d(&s.work.a, &s.work.b, &s.kernel)
    cv.mul(&s.inv_sqrt, &s.work.b, om)
    cv.convert_to(om, om, cv.mat_type_of(f32), -1)
    cv.add(vm, om, om)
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
